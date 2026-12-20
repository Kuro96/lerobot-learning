# 流式训练：按回合读取、视频缓存与采样顺序恢复

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/data/index|数据与标注卷]] · [[architecture/data/reading|上一章：多模态时间窗]] · [[architecture/data/mixtures|下一章：合并、划分与配方]]

LeRobot 0.7.2 的流式读取器按回合（episode）复用 v3 默认布局中的帧表和压缩视频片段，以单帧为锚点组装多模态时间窗。设置 `dataset.streaming=True` 后，训练工厂 `make_dataset` 创建 `StreamingLeRobotDataset`，传入选定的回合、策略时间窗、随机种子、采样池配置和字节预算（[factory.py#L177](../../../lerobot/src/lerobot/datasets/factory.py#L177)）。采样池决定锚点顺序，工作进程（worker）并行读取和解码，按任务提交顺序返回训练样本。

## 1. 系统边界与状态所有权

在 30 Hz 的示范数据中，一个训练样本可以同时包含两帧历史图像和未来 50 步动作。若按行顺序读取远端数据，组装动作窗口需要等待后续行到达，打乱锚点后还要回溯历史图像。以回合为单位读取后，同一回合内的锚点可以共享帧表和压缩视频，解码器只需按窗口请求还原画面。

> [!NOTE] 训练读取与录制编码的适用范围
> `dataset.streaming` 控制训练时对帧表和视频的读取方式。录制配置中的 `streaming_encoding` 决定是否在采集期间持续编码相机画面（详见 [[architecture/data/storage|写入与编码生命周期]]）。远端 Lance 数据集采用 [[architecture/data/reading|批量随机访问]]，由相应的读取器组装时间窗。

数据集在构造时确定所选回合和源文件索引路径。每轮迭代开始时，`__iter__` 调用 `_iter_once`，当前 worker 为分配到的回合建立范围表、创建读取器和线程池，并生成本轮的采样计划。各层状态的共享范围与更新时机如下（[streaming_dataset.py#L501](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L501)）：

| 状态所有者 | 持有的数据与资源 | 生命周期与共享范围 |
|---|---|---|
| 数据集实例 | 元数据 `meta`、所选回合、时间窗、源文件索引路径 | 在构造时确定，供各轮迭代使用 |
| 文件级索引缓存 | 每个源 MP4 的样本表与编解码描述（sidecar） | 同一来源的索引可跨进程复用 |
| worker 内的采样池 `ExactCoveragePool` | 驻留回合、待选回合与各回合尚未消费的帧号 | 每轮独立生成，随锚点抽取而更新 |
| worker 内的读取器与视频缓存 | 回合与相机的范围表、帧表、已下载的压缩片段和已打开的解码器 | 由本轮迭代持有，回合可在迭代期间被淘汰 |
| worker 内的线程池与结果队列 | 读取和解码任务、等待按序返回的样本 | 本轮迭代结束时随上下文释放 |

```mermaid
flowchart TD
    M[全局元数据] --> S[按源文件建立 MP4 sidecar]
    M --> P[按轨迹长度分给数据并行 rank 和 worker]
    P --> V[worker 的 episode 与相机范围表]
    S --> V
    V --> Q[ExactCoveragePool 决定锚点顺序]
    Q --> F[驻留轨迹与预取候选]
    F --> A[Parquet 线程池取列和行组]
    F --> B[视频线程池取范围并合成 MP4]
    A --> D[解码线程池组装样本]
    B --> D
    Q --> D
    D --> O[按提交顺序取结果]
    O --> T[组成训练批次]
```

以全局行 148 为例，回合 1 占据帧表的半开区间 `[90,150)`，因此该行在回合内的帧号为 `148 - 90 = 58`，采样池只需返回锚点 `(1,58)`。读取器从第 58 行开始，在 `[0,60)` 内展开动作窗口。偏移 `[0,1,2]` 的最后一项越界，读取器用末帧补齐，得到行号 `[58,59,59]` 和掩码 `pad.time.action = [False,False,True]`。

图像窗口以目标行的时间戳为依据，先定位画面在源 MP4 中的展示时刻，再换算为本地合成片段中的解码请求时刻。样本组装完成后，读取器核对 `episode_index`，并检查 `index == dataset_from_index + frame_index`，使训练批次保留锚点在全数据集中的身份（[streaming_dataset.py#L945](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L945)）。

## 2. 数据源定位与文件级索引

### 2.1 帧表与视频的来源

元数据给出帧表和视频的相对路径，`streaming_data_root` 优先采用直接指向数据集的显式 `data_root`。若未指定该参数，bucket 使用元数据记录的 URL，显式指定的本地仓库根目录则与 `subfolder` 拼接（[streaming_sidecar.py#L63](../../../lerobot/src/lerobot/datasets/streaming_sidecar.py#L63)）。其余 Hub 数据集优先使用元数据快照目录中的提交号，或将指定的分支、标签解析为固定提交，使帧表和视频来自同一版本（[location.py#L119](../../../lerobot/src/lerobot/streaming/location.py#L119)）。

没有 `video` 键时，索引入口直接返回 `None`，帧表读取器一并读取内嵌图像和数值列（[streaming_sidecar.py#L261](../../../lerobot/src/lerobot/datasets/streaming_sidecar.py#L261)）。存在外部视频时，`make_sidecar_spec` 对完整数据集调用 `video_file_groups`，按实际 MP4 路径归并各回合的引用。每个源文件只需解析一次，生成的 sidecar 保存各视频样本的时间、大小、偏移、同步样本位置和编解码描述，压缩画面仍保存在源文件中（[manifest.py#L75](../../../lerobot/src/lerobot/streaming/manifest.py#L75)）。

> [!NOTE] 本地目录与首次索引的覆盖范围
> 若本地目录仅含 `meta/`，将它设为普通 `root` 会使读取器在同一目录下查找帧表和视频。分开存放时，应以 `data_root` 指明实际数据位置。即使训练只选一个回合，首次构建文件级索引仍需访问元数据引用的全部源 MP4；各 worker 在索引就绪后才按分配到的回合选取记录。

### 2.2 来源标识与索引复用

索引缓存以格式版本、仓库、`revision` 和来源标识的摘要命名。固定到提交的 Hub 仓库可以先用路径表示预期文件集合；bucket 批量查询对象大小和 `xet_hash`；本地文件记录大小以及纳秒级的修改时间和状态变更时间；其他文件系统则尝试使用 ETag、版本或修改时间（[streaming_sidecar.py#L96](../../../lerobot/src/lerobot/datasets/streaming_sidecar.py#L96)）。匹配缓存时，读取器还会核对根目录、路径集合和已知文件大小（[sidecar_utils.py#L126](../../../lerobot/src/lerobot/streaming/sidecar_utils.py#L126)）。

索引准备由 `ensure_mp4_sidecar` 协调。进程先查询本地缓存，未命中时获取文件锁并再次查询，以复用其他进程在等待期间安装的索引。锁内优先下载已发布的索引，若索引缺失或验证失败，则在本地构建。候选文件写入唯一的临时路径，通过验证后才替换目标文件（[sidecar.py#L72](../../../lerobot/src/lerobot/streaming/sidecar.py#L72)）。并行构建时，构建器限制同时保留的解析结果数，按文件解析完成的先后顺序处理结果（[manifest.py#L274](../../../lerobot/src/lerobot/streaming/manifest.py#L274)）。

> [!WARNING] 重复构建与文件锁超时
> 当存储后端无法提供稳定标识时，索引会使用随机值标识来源，后续启动很难命中原缓存。文件锁默认等待 1800 秒。超时后应先确认其他进程是否仍在构建索引，再检查目录权限和磁盘余量。验证器会直接报告权限不足、文件系统只读、配额耗尽和空间不足等错误（[manifest.py#L420](../../../lerobot/src/lerobot/streaming/manifest.py#L420)）。

Hub 仓库在独立分支 `lerobot-sidecars` 的 `meta/mp4-sidecars/` 目录中发布索引，文件名与源提交绑定；bucket 在自身路径下查找索引。集中构建时，构建脚本的 `--push` 选项要求发布的索引覆盖完整数据集。常规训练自动构建的索引只安装到本地缓存（[lerobot_build_mp4_sidecar.py#L80](../../../lerobot/src/lerobot/scripts/lerobot_build_mp4_sidecar.py#L80)）。

### 2.3 本地内存映射与版本替换

传输用的 `.npz` 索引在本机首次使用时转换为可内存映射的文件。转换器检查数组维度和类型，按取值范围缩减整数位宽，并将数据按 8 字节对齐（[sidecar_utils.py#L332](../../../lerobot/src/lerobot/streaming/sidecar_utils.py#L332)）。除同步样本表外，取值恒定的整型列只需存储一个元素，读取时通过步幅为 0 的视图还原列长。索引的存储开销随视频样本数增长，与解码后的像素数无关（[sidecar_utils.py#L439](../../../lerobot/src/lerobot/streaming/sidecar_utils.py#L439)）。

> [!NOTE] 并发读取期间的索引替换
> 不同源版本使用各自的派生文件。替换索引时，已启动的 worker 仍通过原有的只读映射访问旧版本内容，后续打开新索引的 worker 则读取新版本。两者可以同时使用各自版本的样本表（[test_streaming_sidecar.py#L505](../../../lerobot/tests/test_streaming_sidecar.py#L505)）。

## 3. 从回合时间窗到可解码的视频片段

### 3.1 视频样本表与展示时间

文件级索引的解析入口 `fetch_mp4_index` 默认从文件头读取 512 KiB，前缀探测上限默认为 64 MiB。若已读数据只覆盖某个 MP4 结构块（box）的一部分，解析器根据该块声明的长度将探测范围扩展到块末端附近，以取得完整的索引结构（[mp4.py#L242](../../../lerobot/src/lerobot/streaming/mp4.py#L242)）。

> [!NOTE] 索引块位于媒体数据之后
> 若先遇到媒体数据块 `mdat`，尚未找到索引块 `moov`，解析器会根据 `mdat` 声明的结束位置探测文件尾部，跳过中间的大段媒体数据。若仍找不到完整索引块，解析器会报错。将 `moov` 放在文件头部的 `faststart` 布局可以减少尾部探测（[mp4.py#L288](../../../lerobot/src/lerobot/streaming/mp4.py#L288)）。

视频轨以压缩样本（sample）为单位描述媒体数据，一个样本通常对应一幅画面。训练锚点指定回合内的某一帧，而解码该帧可能需要从更早的同步样本开始。解析器从以下表项恢复展示时间、解码依赖的起点以及各样本在文件中的字节位置（[mp4.py#L364](../../../lerobot/src/lerobot/streaming/mp4.py#L364)）：

| 表项 | 复原的量 | 这一量解决的问题 |
|---|---|---|
| `stts`、`mdhd` | 每个样本的解码时长、媒体时基 | 得到按解码顺序的起点 |
| `ctts`、`elst` | 展示相对解码的偏移、编辑时间平移 | 处理 B 帧重排与编码器延迟 |
| `stsz`、`stsc`、`stco/co64` | 样本长度、chunk 到样本的对应、块字节地址 | 把样本编号落到文件字节 |
| `stss`、`stsd` | 同步样本位置、编解码描述 | 从可解码位置开始并重建本地视频头 |

设第 $i$ 个样本的时长为 $d_i$，展示相对解码的偏移为 $c_i$，媒体时间尺度为每秒 $S$ 个刻度。按解码顺序累加此前各样本的时长，可得到当前样本的解码起点。将解码起点与展示偏移相加，换算为秒，再加上以秒计的编辑偏移 $e$，即得到展示时间戳（PTS）：

$$
\mathrm{PTS}_i=\frac{\sum_{j<i}d_j+c_i}{S}+e.
$$

> [!WARNING] 编辑列表的时基与兼容范围
> 解析器支持的 `elst` 包含一段速率为 1 的媒体编辑，前面可有一段空白。若空白长度为 $D$ 个电影时间刻度、媒体起点为 $M$ 个媒体时间刻度，两者须分别按各自的时基换算，得到 $e=D/S_{\rm movie}-M/S$。重复或变速编辑无法用一个常量平移表示，解析器会拒绝此类文件（[mp4.py#L667](../../../lerobot/src/lerobot/streaming/mp4.py#L667)，[test_streaming_mp4_timing.py#L296](../../../lerobot/tests/datasets/test_streaming_mp4_timing.py#L296)）。

### 3.2 同步样本与字节范围

以源 MP4 中占据 `[3,5)` 秒的回合为例，`sample_slice` 先在两端各留出 $p=\max(0.1,\ 0.05(5-3))=0.1$ 秒的余量，将展示时间的搜索范围扩展到约 `[2.9,5.1]` 秒。展示顺序与解码顺序一致时，可在有序 PTS 上二分查找；存在展示重排时，则扫描满足时间条件的样本，取解码顺序中覆盖这些样本的区间（[mp4.py#L140](../../../lerobot/src/lerobot/streaming/mp4.py#L140)）。

为了从可独立解码的位置开始读取，解析器沿解码顺序向前查找同步帧，要求其样本编号和展示时刻同时满足区间起点的约束。存在展示重排时，某些较早展示的画面可能排在较晚解码的位置，因此区间尾部还要延伸到下一个同步样本之前，若没有后续同步样本则延伸到文件末尾。

> [!NOTE] 解码区间与训练锚点的端点约定
> 设视频足够长，帧率为 30 Hz，每 15 帧一个关键帧，且无展示重排。2.9 秒对应样本 87，之前的关键帧为样本 75，即 2.5 秒。上端搜索包含边界，理想情况下可取到样本 153。此时 `sample_lo=75`、`sample_hi=153`，两端均计入，合成片段共有 79 个样本。帧表的 `dataset_to_index` 是半开区间的右端点，回合内可作训练锚点的仍只有 60 帧。

解码顺序中的相邻样本在文件内可能分散存放，样本之间也可能留有间隙。连续读取需要覆盖所有样本占据的字节。设样本的起始字节与长度分别为 $o_i,s_i$，选中的解码范围为 $[l,h]$，则读取起点、右端点和长度分别为：

$$
O=\min_{l\le i\le h}o_i,\qquad E=\max_{l\le i\le h}(o_i+s_i),\qquad L=E-O.
$$

> [!NOTE] 字节重排与 HTTP 范围的右端点
> 读取器接收 `offset=O,length=L`，对应半开区间 `[O,E)`；HTTP 范围请求的末字节则为 `E-1`。例如三个样本的起点和长度依次为 `(1000,200)`、`(1500,100)`、`(1200,100)`，有效长度之和为 400 字节，覆盖全部样本的连续区间为 `[1000,1600)`，一次需读取 600 字节（[test_episode_video_streaming.py#L78](../../../lerobot/tests/datasets/test_episode_video_streaming.py#L78)）。

回合范围表由 `EpisodeVideoManifest.build` 构建，按 `[全局 episode 编号,相机编号]` 寻址。`first_pts` 和 `last_pts` 保存元数据给出的原始时间边界，`source_start_pts` 记录实际选中的起始样本的展示时刻，`frame_count` 则计入为解码额外选取的帧（[manifest.py#L163](../../../lerobot/src/lerobot/streaming/manifest.py#L163)）。

每个 worker 只填写自己负责的回合，但数组第一维仍等于全数据集的回合数。每个回合与相机的组合占用四个 `int32` 字段和五个 8 字节字段，合计约 56 字节。对于包含十万个回合、三台相机的数据集，每个 worker 的范围表数组约占 16 MiB，源文件索引与构建期间的临时列还需另外计入。

### 3.3 局部 MP4 合成与时间原点

视频缓存核对实际读取长度与索引记录后，将字节传给 `synthesize_mp4`（[episode_cache.py#L430](../../../lerobot/src/lerobot/streaming/episode_cache.py#L430)）。合成器从各样本偏移中减去 $O$，检查读取范围是否覆盖全部样本，并截取对应的时长、展示偏移和同步样本表。重建文件时，先构造一次 `moov` 以确定头部长度，再将实际 `mdat` 起点加回偏移，形成 `ftyp + moov + mdat`。每个样本重建为一个 chunk，偏移超过 32 位时使用 `co64`，压缩画面保持原样（[mp4.py#L419](../../../lerobot/src/lerobot/streaming/mp4.py#L419)）。

合成片段的时间表保留原有展示顺序，以首个关键帧的展示时刻为局部零点（[mp4.py#L823](../../../lerobot/src/lerobot/streaming/mp4.py#L823)）。帧表中的行时间以回合起点为零点，定位画面需要两次平移。读取器先将行时间加上回合在源文件中的起始时刻，再减去片段首个关键帧在源文件中的展示时刻，得到局部时间：

$$
t_{\rm local}=t_{\rm row}+t_{\rm episode\ in\ file}-t_{\rm source\ start}.
$$

上例中，回合内帧号 6 的行时间为 0.2 秒，换算到源文件为 3.2 秒，局部解码时刻为 $3.2-2.5=0.7$ 秒。直接使用 0.2 秒会读到回合开始前的画面。RGB 路径由视频缓存完成第二次平移；深度路径对内存中的 MP4 执行相同的时间换算，再用 PyAV 读取高位深平面并反量化（[episode_cache.py#L286](../../../lerobot/src/lerobot/streaming/episode_cache.py#L286)，[streaming_dataset.py#L923](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L923)）。

> [!WARNING] 开放式 GOP 中的内部寻址点
> 在开放式图像组（GOP）中，按解码顺序排在内部关键帧之后的画面，展示时刻可能早于该关键帧。若解码器从这个关键帧开始寻址，可能跳过所需画面。重建同步样本表时，合成器会剔除这类不安全的内部寻址点（[mp4.py#L789](../../../lerobot/src/lerobot/streaming/mp4.py#L789)）。

## 4. 帧表与视频的并行读取

### 4.1 帧表投影与回合校验

帧表读取器 `EpisodeParquetReader` 接收相对文件路径、回合编号和由元数据推算的行数 `expected_rows`。读取列由元数据中的帧表特征确定，通常包含除外部视频外的所有已声明列（[streaming_dataset.py#L458](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L458)）。读取器确保投影包含 `episode_index`，先按该列在各行组中的最小值和最大值排除无关行组，再按回合编号逐行筛选并核对行数（[episode_parquet.py#L87](../../../lerobot/src/lerobot/streaming/episode_parquet.py#L87)）。

> [!NOTE] 混排行组与缺失统计
> 若第 0 组只含回合 4，第 1 组含回合 4 和 5，第 2 组缺少统计信息，读取回合 5 时须保留第 1、2 组。旧文件中的混排行组会增加读取量，筛选后缺行则会报错。若帧表含 `frame_index`，长度为 `L` 的回合还须严格按 `0..L-1` 排列，乱序同样会触发错误（[test_episode_parquet_reader.py#L71](../../../lerobot/tests/datasets/test_episode_parquet_reader.py#L71)，[test_episode_parquet_reader.py#L217](../../../lerobot/tests/datasets/test_episode_parquet_reader.py#L217)）。

帧表加载到 worker 后，固定形状的数值列按整个回合一次性转换为数组，可空列和复杂列沿用帧表变换路径（[streaming_dataset.py#L804](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L804)）。`_EpisodeData` 按需复制样本行和时间窗，隔离单个样本的原地增强操作。窗口查询只访问目标列，因此批量读取动作时可以复用数值数组，省去反复展开其他相机列的开销（[streaming_dataset.py#L89](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L89)）。

### 4.2 文件句柄与视频范围请求

帧表通过文件系统接口打开，由读取器按列和行组筛选数据。视频读取器已经从回合范围表取得字节起点与长度，可以直接请求源文件中的连续区间。`StorageLocation.range_backend` 根据视频的存储位置选择范围读取后端（[location.py#L98](../../../lerobot/src/lerobot/streaming/location.py#L98)）：

| 存储位置 | 读取方式与并发边界 | 源码 |
|---|---|---|
| 本地与通用文件系统 | `ThreadLocalRangeFetcher` 为每个取数线程维护独立句柄，默认每线程至多 8 个，避免多个线程同时移动同一文件游标 | [range_fetch.py#L71](../../../lerobot/src/lerobot/streaming/range_fetch.py#L71) |
| `hf://` 视频 | `NativeHTTPRangeFetcher` 先用 HEAD 解析源对象的 URL 和大小，再发送 Range GET；跨源重定向时移除 Hub 授权头 | [range_fetch.py#L238](../../../lerobot/src/lerobot/streaming/range_fetch.py#L238) |

原生 HTTP 后端以 `streaming_native_http_subranges` 限制单次请求可拆分的区间数，默认值为 1。每段至少按 8 MiB 估算，因此即使将上限设为 4，20 MiB 的请求最多也只拆成两段，返回结果按字节顺序拼接；小于 16 MiB 的请求仍按单段读取（[range_fetch.py#L290](../../../lerobot/src/lerobot/streaming/range_fetch.py#L290)）。

> [!WARNING] Hub 帧表重试与视频响应校验
> Hub 帧表读取器对打开文件的操作加锁，遇到 `FileNotFoundError` 时使目录缓存失效，随后退避重试（[episode_parquet.py#L109](../../../lerobot/src/lerobot/streaming/episode_parquet.py#L109)）。视频范围请求收到 401 或 403 时会刷新一次已解析的 URL。最终响应必须为 206；若代理以 200 返回整份文件，状态校验会失败。返回字节不足时，合成前的长度校验会拦截短读（[range_fetch.py#L306](../../../lerobot/src/lerobot/streaming/range_fetch.py#L306)）。

## 5. 回合分片与采样池调度

### 5.1 数据并行 rank 与 worker 的两级分片

流式数据集按完整回合分片，使每个锚点的时间窗都能在所属进程内取全。训练脚本显式传入数据并行组的 `rank` 和数据并行规模，二者优先于进程环境变量（[lerobot_train.py#L404](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L404)）。由于数据集内部已完成分配，流式训练加载器跳过 `prepare` 对训练数据的再次分片（[lerobot_train.py#L730](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L730)）。

分配器先按回合长度降序排列，长度相同时按回合编号升序排列，再依次将每个回合分给累计帧数最少的 rank。若多个 rank 的帧数相同，则选择编号最小者。每个 rank 内部按相同规则将本地回合分给各 worker（[streaming_dataset.py#L113](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L113)）。

例如，将长度为 `[100,80,60,40,20]` 的五个回合分给两个 rank，依次分配到 `0,1,1,0,0`，两个 rank 分别得到 160 帧和 140 帧。若每个 rank 有两个 worker，rank 0 的 `[100,40,20]` 会进一步分为 `[100]` 和 `[40,20]`。

> [!NOTE] 分片大小与读取耗时
> 训练脚本将每个 rank 的 worker 数限制在本地回合数以内，遇到空分片时直接报错。上述贪心分配以帧数衡量负载。即使两个分片的总帧数接近，图像分辨率、相机数量和 GOP 结构的差异仍可能使两者的读取与解码耗时相差很大。

### 5.2 每个 worker 的资源份额

训练工厂根据配置确定并发上限，数据集再按实际运行的 worker 数 `W` 分配资源。视频字节预算在同一 rank 内分摊，显式指定的回合槽数、解码线程数和结果队列容量则分别作用于每个 worker。下表以配置的 4 个 worker 均已启动、每个回合含 3 路视频为例，其余参数采用训练默认值（[factory.py#L185](../../../lerobot/src/lerobot/datasets/factory.py#L185)，[streaming_dataset.py#L742](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L742)，[default.py#L63](../../../lerobot/src/lerobot/configs/default.py#L63)）：

| 项目 | 代码的分配方式 | 例中每个 worker |
|---|---|---|
| episode 槽 | 未显式指定时 `max(1,round(32/W))`；显式值直接给每个 worker | 8 个；若显式设 32 则各 32 个 |
| 预取候选 | 每个 worker 独立取待选前缀 | 8 条 |
| 视频字节预算 | `max(1,rank_bytes//W)` | 2 GiB |
| 解码器数 | 未指定时为本地池容量乘相机数；显式上限按 worker 分摊，至少 1 个 | 24 个 |
| 表格及视频取数线程 | 两套线程池，各自上限 `min(max_num_shards, max(1,槽数+预取条数))` | 各 4 个 |
| 解码线程、按序结果队列 | 两项配置都直接用于每个 worker | 2 个线程、8 个样本 |

> [!NOTE] 取数线程与 HTTP 连接的上限
> 训练工厂将 `max_num_shards` 设为 `max(1,cfg.num_workers)`，运行时减少实际 worker 数不会改变已传入的值。HTTP 连接数的实际分配与配置注释有差异：连接数原样传给每个 worker 的缓存，各 worker 独立创建客户端，默认上限为 `max(8,取数线程数)`。估算总并发连接数时，须累加各进程的客户端上限（[streaming_dataset.py#L873](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L873)，[range_fetch.py#L370](../../../lerobot/src/lerobot/streaming/range_fetch.py#L370)）。

### 5.3 驻留回合的槽位与字节预算

采样池 `ExactCoveragePool` 决定当前可以从哪些回合抽取锚点。视频缓存 `EpisodeByteCache` 还需保留已退出采样池但仍在解码的回合，并可提前读取后续回合。两者都以同一回合各相机合成 MP4 的大小之和估算所需字节数：

$$
B_e=\sum_{c\in\text{相机}}\operatorname{synthesized\_mp4\_size}(e,c).
$$

每路视频的大小估计包括局部文件头、时间表和媒体字节范围。相邻回合即使引用同一源 MP4 中重叠的 GOP，也各自保存局部文件（[mp4.py#L453](../../../lerobot/src/lerobot/streaming/mp4.py#L453)）。采样池同时约束驻留回合数和压缩字节数：回合数不得超过槽数，驻留回合的 $\sum B_e$ 不得超过当前 worker 的预算。

采样池按顺序扫描待选列表，选择第一个所需字节数不超过剩余额度的回合（[episode_pool.py#L120](../../../lerobot/src/lerobot/streaming/episode_pool.py#L120)）。例如，设池中有 3 个槽，预算为 100 MiB，待选回合 A、B、C、D 分别占 60、55、35、25 MiB。A 入池后剩余 40 MiB，采样池跳过需要 55 MiB 的 B，选入 C。此时只剩 5 MiB，第三个槽保持空闲。

> [!NOTE] 字节预算对采样顺序的影响
> 若 A 的锚点先耗尽，B 可与 C 同时驻留，合计占用 90 MiB；若 C 先耗尽，B 仍无法与 A 同时驻留，此时入池的是 D，A 与 D 合计占用 85 MiB。调整字节预算可能改变可选回合的集合，即使随机种子相同，后续锚点顺序也可能发生变化。若单个回合所需的空间已经超过 worker 的全部预算，采样池会在初始化时拒绝该配置（[episode_pool.py#L101](../../../lerobot/src/lerobot/streaming/episode_pool.py#L101)）。

### 5.4 回合内采样与轮次推进

采样池用 `[seed,epoch]` 初始化随机流，先将排序后的回合编号打乱，再在每个回合入池时打乱其局部帧号。抽取锚点时，采样池从所选回合预先排列的帧号数组末端移除一项，待该回合的帧号耗尽后才将其替换。一次有限迭代中，每个 worker 恰好访问其分片内的每个选定锚点一次（[episode_pool.py#L85](../../../lerobot/src/lerobot/streaming/episode_pool.py#L85)）。

两种采样策略采用不同的回合选择规则。默认的 `remaining` 以各驻留回合尚未消费的帧数为权重抽取回合。`round_robin` 在每次轮转开始时打乱当前驻留的回合，从每个回合各取一帧。轮转期间新入池的回合从下一次轮转开始参与抽取（概率分析与证明详见 [[algorithms/training/sampling|有限池里的无放回采样]]）。

直接构造 `StreamingLeRobotDataset` 时，默认只迭代一轮（[streaming_dataset.py#L212](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L212)）。训练工厂显式启用 `repeat=True`，每个 worker 在本地分片耗尽时独立开始下一轮。分片长度不同时，较短分片中的锚点可能在其他分片完成首轮遍历之前再次出现。

> [!NOTE] 固定轮次与关闭打乱的区别
> 当 `cfg.seed=None` 时，训练工厂采用流式种子 42。设置 `shuffle=False` 后，`_iter_once` 将用于采样的 `epoch` 固定为 0，采样池仍会打乱回合与局部帧号。其结果是各轮重复同一套采样计划，样本顺序仍可能与帧表行序不同（[streaming_dataset.py#L503](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L503)）。

## 6. 视频缓存、并行解码与按序交付

### 6.1 回合预取与缓存淘汰

每轮迭代中，`_iter_once` 先为驻留回合和待选列表前缀中的回合提交帧表读取任务，再尝试预取视频。两类任务分别由独立的线程池执行，帧表的 `Future` 可以在视频字节预留成功前就绪。即使视频缓存暂时没有足够额度，已提交的帧表任务仍会继续执行（[streaming_dataset.py#L587](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L587)）。

| 缓存阶段 | 字节与引用的管理规则 | 源码 |
|---|---|---|
| 预留与抓取 | `submit_prefetch` 先为整个回合的所有相机预留额度，再为每路创建或复用一个 `Future`。推测性预取额度不足时返回 `False`，可稍后重试 | [episode_cache.py#L136](../../../lerobot/src/lerobot/streaming/episode_cache.py#L136) |
| 合成完成 | `reserved_bytes` 包含传输中的数据，`resident_bytes` 只统计已完成的压缩内容。各路实际合成字节数之和须小于等于预留值 | [episode_cache.py#L403](../../../lerobot/src/lerobot/streaming/episode_cache.py#L403) |
| 驻留与解码 | `retain_episode` 为每个驻留回合保留引用。每个已提交的样本单独增加一次引用，由任务完成回调释放 | [streaming_dataset.py#L640](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L640) |
| 淘汰 | 预留新空间时只淘汰引用数为零且所有抓取均已结束的回合，同时移除压缩字节、`Future` 与解码器 | [episode_cache.py#L359](../../../lerobot/src/lerobot/streaming/episode_cache.py#L359) |

> [!WARNING] 最后一个锚点提交后的缓存生命周期
> 采样池发出回合 A 的最后一个锚点后即可移除 A，此时解码线程可能仍在读取 A 的视频。已提交样本持有的独立引用会阻止缓存提前淘汰 A。若新回合必须入池而剩余空间不足，预留操作可以等待旧任务完成并释放引用（[test_streaming_byte_budget.py#L153](../../../lerobot/tests/datasets/test_streaming_byte_budget.py#L153)）。

### 6.2 解码器复用与时间校验

视频缓存以 `(episode_index,camera_key)` 为键管理解码器，采用最近最少使用（LRU）淘汰策略。每个解码器通过独立的锁串行处理请求，不同回合或不同相机的解码器可以并行工作（[episode_cache.py#L203](../../../lerobot/src/lerobot/streaming/episode_cache.py#L203)）。PyAV 路径还通过引用计数管理容器的生命周期。若容器被淘汰时仍有线程在使用，最后一个使用者释放引用后才会关闭容器（[episode_cache.py#L551](../../../lerobot/src/lerobot/streaming/episode_cache.py#L551)）。

> [!WARNING] 解码器回退与 PTS 偏差
> TorchCodec 打开合成视频失败时，缓存会尝试使用 PyAV，并记录回退次数。若视频已成功打开，解码结果仍须通过 PTS 校验。即使请求的帧索引已裁剪至合法范围，展示时间偏差超出容许范围时仍会直接报错（[episode_cache.py#L304](../../../lerobot/src/lerobot/streaming/episode_cache.py#L304)）。

### 6.3 样本队列与迭代结束

采样池每选出一个锚点，worker 就将相应装配任务的 `Future` 追加到 `decoded_futures`。解码线程等待所需帧表就绪后组装样本，消费者始终从队列左端调用 `popleft().result()`。即使第 2、3 项先完成，也要等第 1 项返回。较慢的网络请求会引起队头等待，样本仍按锚点的提交顺序交付（[test_streaming_production.py#L74](../../../lerobot/tests/datasets/test_streaming_production.py#L74)）。

> [!NOTE] 随机增强的执行位置
> 当 `num_workers=0` 时，RGB 变换移至按序返回样本的消费者线程执行。启用 worker 后，样本装配线程可以直接执行变换。因此复现训练输入时，除了核对锚点顺序，还应单独核查随机增强的执行位置与随机状态（[streaming_dataset.py#L670](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L670)，[test_streaming_production.py#L281](../../../lerobot/tests/datasets/test_streaming_production.py#L281)）。

采样与读取资源的生命周期以当前 worker 的一次迭代为界。提前退出迭代时，`ExitStack` 按注册的逆序结束解码和帧表读取任务，随后关闭视频缓存。缓存关闭时会唤醒仍在等待的线程，释放抓取线程和文件句柄；下一轮迭代重新建立本地资源（[episode_cache.py#L109](../../../lerobot/src/lerobot/streaming/episode_cache.py#L109)）。

> [!NOTE] 压缩字节预算与进程内存
> `streaming_byte_budget_gb` 只覆盖合成视频的压缩字节。若每个样本取 3 路 RGB 图像，每路 2 帧，分辨率为 `640×480`，则 `uint8` 像素占用 $3\times2\times3\times640\times480=5\,529\,600$ 字节。4 个 worker 的队列各排满 8 个样本时，仅像素就约占 169 MiB，改为 `float32` 后约占 675 MiB。
>
> 进程内存超出视频预算时，应分别核算结果队列中已解码的图像、帧表、预取期间临时拼接的字节、解码器内部缓冲以及 `DataLoader` 已经组好的批次。估算内存峰值时，须计入这些对象与压缩视频同时驻留期间的总占用。

## 7. 断点恢复与一致性排查

### 7.1 从训练消费位置恢复各分片

数据集的 `state_dict` 描述当前迭代器的交付位置。启用进程预取后，worker 可能已经返回了尚未参与训练的批次（[streaming_dataset.py#L968](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L968)）。恢复时，训练脚本核对检查点保存的批大小和数据并行规模，再从已完成的步数推算本 rank 实际消费的样本数，按 `epoch=0, offset=step*batch_size` 载入进度（[lerobot_train.py#L423](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L423)）。

以每个 rank 的批大小为 4、已训练 5 步、3 个 worker 无限重复迭代为例，本 rank 已消费 20 个样本。按批次轮转重放这 5 步，3 个 worker 分别提供了 `[2,2,1]` 个批次，对应样本偏移 `[8,8,4]`，下一批应由原 worker 2 负责（[streaming_dataset.py#L142](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L142)）。

恢复时，数据集轮换 worker 与分片的映射，使新启动的 worker 0 先接管原 worker 2 的分片（[streaming_dataset.py#L725](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L725)）。随后各 worker 用 `divmod` 将各自的样本偏移除以本分片的帧数，得到已经完成的轮数和当前轮内的偏移。在首次网络预取之前，worker 只推进采样计划，跳过已消费的锚点（[streaming_dataset.py#L537](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L537)）。

### 7.2 采样顺序与图像差异的定位

复现锚点顺序要求源数据、回合筛选、随机种子、采样策略、池大小、字节预算、worker 数和分片拓扑保持一致。即使帧表内容相同，重新压缩视频也可能改变局部 MP4 的大小，使某个回合无法按原顺序入池。排查时可根据恢复前后首次出现差异的位置区分原因。

> [!WARNING] 整批错位与图像差异
> 多 worker 恢复要求样本偏移对应整数个批次。若首次错位出现在整批边界，应先按已完成的步数核算各分片消费的批次数，再确认恢复后的首个 worker 接管了下一批应读的分片（[test_streaming_workers.py#L142](../../../lerobot/tests/datasets/test_streaming_workers.py#L142)）。若回合编号和帧号完全一致而图像不同，则核对增强随机状态，并依次检查行时间到源文件时间、源文件时间到局部片段时间的两次平移。
