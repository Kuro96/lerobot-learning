# 按 episode 流式训练：范围读取、缓存与可复现顺序
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/data/mixtures|下一章：合并、划分与配方]]

假设训练要在 30 Hz 的演示里取两帧历史图像和未来 50 步动作。若只把远端行依次送到训练进程，遇到未来动作就得等，打乱后又难以找到前一帧。LeRobot 选择把**一整条 episode 的表格与压缩视频片段**作为复用单位；仍然逐帧选锚点，按需解码窗口。它把“下一次应该交给训练器哪一帧”和“哪条网络请求先完成”交给两个独立的机制。

入口在 [make_dataset](../../../lerobot/src/lerobot/datasets/factory.py#L177)。`dataset.streaming=True` 使训练工厂创建 `StreamingLeRobotDataset`，传入选中轨迹、策略时间窗、种子、池与预算，并打开 `repeat=True`。普通构造的[默认值](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L212)是只走一轮。录制时的 `streaming_encoding` 管相机是否边采边编码，见 [[architecture/data/storage|写入与编码生命周期]]。本章讨论 v3 默认布局的训练读取；远端 Lance 走 [[architecture/data/reading|批量随机访问]]。

## 先沿一个样本找出各层的所有者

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

构造时，数据集持有 `meta`、选中轨迹、时间窗和源文件索引路径。`__iter__` 进入 [_iter_once](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L501) 后，当前 worker 才创建自己这一轮的范围表、视频字节缓存、表读取器、线程池和抽样计划。相机文件的索引可以跨进程重用；已下载的片段、已打开的解码器和解码后的样本都属于各自 worker 的这一次迭代。重新开始一轮时，旧资源随上下文释放。

以全局行 148 为例，假设它属于 `[90,150)` 的轨迹 1。池只需要发出 `(1,58)`。读取器取第 58 行并在 `[0,60)` 内展开窗口；动作偏移 `[0,1,2]` 变成 `[58,59,59]`，`pad.time.action` 为 `[False,False,True]`。图像根据这些局部行的时间列，先进入原 MP4 的时间轴，再转换到本地合成片段的时间轴。最后[核对 `episode_index` 和 `index == dataset_from_index + frame_index`](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L945)，把全局身份带回训练批次。

## 冷启动：为什么只选一条轨迹也可能要索引许多视频

### 元数据根和负载根分开解析

[streaming_data_root](../../../lerobot/src/lerobot/datasets/streaming_sidecar.py#L63) 优先使用显式 `data_root`，它直接指向数据集；bucket 使用元数据给出的 URL；显式本地仓库根会拼接 `subfolder`。其余 Hub 数据集优先取元数据快照目录里的提交号，或将指定分支、标签[固定到提交](../../../lerobot/src/lerobot/streaming/location.py#L119)。这样读取帧表与视频时可以使用同一份源。把只有 `meta/` 的本地目录作为普通 `root`，程序也会从这里找负载；元数据与负载分开存放时应明确给出负载位置。

没有 `video` 键时，[索引入口直接返回 `None`](../../../lerobot/src/lerobot/datasets/streaming_sidecar.py#L261)，内嵌图像与数值都由帧表路径负责。存在视频时，`make_sidecar_spec` 对**全数据集**调用 [video_file_groups](../../../lerobot/src/lerobot/streaming/manifest.py#L75)，按不同的实际 MP4 路径分组。即使工厂只选少量 episode，第一次建立这份文件级索引仍会涉及元数据中引用的全部源文件。随后 worker 才按自己的轨迹选所需记录。

### sidecar 保存的是文件索引

同一个 MP4 可能被许多轨迹引用。sidecar 把一次解析得到的每个视频样本的时间、大小、偏移、同步样本位置及编解码描述保存下来。训练时可以由它计算任意 episode 所需的字节范围。压缩帧本身仍在源 MP4 中。

[来源身份](../../../lerobot/src/lerobot/datasets/streaming_sidecar.py#L96)随存储而变。对固定提交的 Hub 仓库，期望文件集合可以先只含路径；bucket 批量获取大小和对象的 `xet_hash`；本地文件记录大小及纳秒级修改和状态变更时间；其他文件系统尝试 ETag、版本、修改时间等。没有稳定标识时会生成随机值，跨次启动就很难命中原缓存。缓存文件名包含格式版本、仓库、revision 与来源身份摘要；[匹配判断](../../../lerobot/src/lerobot/streaming/sidecar_utils.py#L126)还核对根位置、路径集合和已知大小。

[ensure_mp4_sidecar](../../../lerobot/src/lerobot/streaming/sidecar.py#L72) 先检查本地缓存，未命中再取文件锁并复查。锁内先尝试下载已发布的索引，若不存在或未通过验证则本地构建。候选写到唯一临时路径，验证成功才替换目标。锁默认等 1800 秒；超时要区分另一进程仍在建索引、目录权限问题与磁盘不足。[验证器](../../../lerobot/src/lerobot/streaming/manifest.py#L420)对权限、只读文件系统、配额和空间等错误直接报告。构建环节[限制同时保留的解析结果数量](../../../lerobot/src/lerobot/streaming/manifest.py#L274)，哪个文件先完成就先处理哪个。

Hub 仓库的已发布索引从独立的 `lerobot-sidecars` 分支下 `meta/mp4-sidecars/` 查找，名字绑定源提交；bucket 则在自身路径下查找。要集中准备，可以从[构建脚本](../../../lerobot/src/lerobot/scripts/lerobot_build_mp4_sidecar.py#L80)追踪 `--push` 分支，发布要求覆盖完整数据集。普通训练中的自动构建只安装到本地缓存。

还有一层面向本机读取的缓存。传输用的 `.npz` 首次被[转换为可内存映射的索引](../../../lerobot/src/lerobot/streaming/sidecar_utils.py#L332)。转换器检查数组维度和类型、收紧整数位宽、按 8 字节对齐，除同步样本表外的常量整型列可以只存一个元素，读取时用[步幅为 0 的视图](../../../lerobot/src/lerobot/streaming/sidecar_utils.py#L439)还原长度。不同源版本使用不同的派生文件；旧 worker 持有的只读映射在替换期间仍有自己的内容，可对照[索引替换案例](../../../lerobot/tests/test_streaming_sidecar.py#L505)。这里的存储成本随视频样本数增长，和解码后的像素数无关。

## 从两个秒数推导出可以解码的字节区间

### 解析 MP4 的时间表与位置表

[fetch_mp4_index](../../../lerobot/src/lerobot/streaming/mp4.py#L242) 默认从文件头探测 512 KiB，前缀探测上限默认 64 MiB。若只拿到半个 box，按声明长度取到该 box 的末端附近；若先看到 `mdat` 而没有 `moov`，利用媒体块声明的末端去[探测文件尾](../../../lerobot/src/lerobot/streaming/mp4.py#L288)。这样可以跳过中间大量媒体负载。找不到完整索引块时明确报错；把 `moov` 放在头部的 `faststart` 布局可减少尾部定位工作。

解析器在[视频轨的样本表](../../../lerobot/src/lerobot/streaming/mp4.py#L364)中复原以下信息。这里的 sample 指一个 MP4 压缩样本，通常对应一幅画面，和训练锚点的含义不同。

| 表项 | 复原的量 | 这一量解决的问题 |
|---|---|---|
| `stts`、`mdhd` | 每个样本的解码时长、媒体时基 | 得到按解码顺序的起点 |
| `ctts`、`elst` | 展示相对解码的偏移、编辑时间平移 | 处理 B 帧重排与编码器延迟 |
| `stsz`、`stsc`、`stco/co64` | 样本长度、chunk 到样本的对应、块字节地址 | 把样本编号落到文件字节 |
| `stss`、`stsd` | 同步样本位置、编解码描述 | 从可解码位置开始并重建本地视频头 |

令第 $i$ 个样本时长为 $d_i$，展示偏移为 $c_i$，媒体时间尺度为 $S$，编辑偏移为 $e$ 秒。代码计算

$$
\mathrm{PTS}_i=\frac{\sum_{j<i}d_j+c_i}{S}+e.
$$

`elst` 允许一段速率为 1 的媒体编辑，前面可带一段空白。若空白长度为 $D$ 个电影时间刻度、媒体起点为 $M$ 个媒体刻度，则 $e=D/S_{\rm movie}-M/S$。复杂重复或变速编辑无法由一个常量表示，[解析器会拒绝](../../../lerobot/src/lerobot/streaming/mp4.py#L667)。[时间线案例](../../../lerobot/tests/datasets/test_streaming_mp4_timing.py#L296)可用来分辨两种时基。

### 从时间窗扩大到关键帧

设 episode 在源 MP4 上占 `[3,5)` 秒。[sample_slice](../../../lerobot/src/lerobot/streaming/mp4.py#L140) 先取余量 $p=\max(0.1,\ 0.05(5-3))=0.1$ 秒，搜索约 `[2.9,5.1]` 的展示范围。若无展示重排，用有序 PTS 二分；有重排时扫描满足条件的样本，取覆盖它们的解码顺序范围。再向前找同时满足样本位置和展示起点条件的同步帧；若存在展示重排，还把尾部延伸到下一个同步样本之前或文件末尾。

假设 30 Hz、每 15 帧一个关键帧、无展示重排、视频足够长。2.9 秒对应样本 87，之前的关键帧是 75，即 2.5 秒。上端按包含边界搜索，理想情况下到 153。此时 `sample_lo=75`、`sample_hi=153`，合成片段有 79 个样本，真正可作训练锚点的仍只有 60 帧。`sample_hi` 在这里是**含端点**的编号，和帧表半开区间的 `dataset_to_index` 约定不同。

字节地址也有单独的边界语义。令样本起始字节与长度分别为 $o_i,s_i$，选中的解码范围为 $[l,h]$，则

$$
O=\min_{l\le i\le h}o_i,\qquad E=\max_{l\le i\le h}(o_i+s_i),\qquad L=E-O.
$$

传给读取器的是 `offset=O,length=L`，对应 `[O,E)`；HTTP 的末端要写 `E-1`。取最小和最大值可以容纳文件中重排或夹有间隙的块。例如三项 `(1000,200)`、`(1500,100)`、`(1200,100)` 的有效字节长度之和是 400，但一次连续读取需 600 字节。[重排案例](../../../lerobot/tests/datasets/test_episode_video_streaming.py#L78)专门区分了这两个数。

[EpisodeVideoManifest.build](../../../lerobot/src/lerobot/streaming/manifest.py#L163) 将这些结果存成按 `[全局 episode 编号,相机编号]` 寻址的数组。`first_pts/last_pts` 保存元数据给出的原始时间边界，`source_start_pts` 保存实际选中起始样本的展示时刻，`frame_count` 包含额外解码帧。每个 worker 只填自己轨迹对应的位置；数组第一维仍为全数据集轨迹数。规模估算时，四个 `int32` 和五个 8 字节字段合计每对约 56 字节，十万条轨迹、三台相机约 16 MiB 的数组空间，另有源文件索引和临时列。

### 合成一个局部 MP4，重新建立时间原点

[读取与合成](../../../lerobot/src/lerobot/streaming/episode_cache.py#L430)确认返回长度与索引一致，再把字节传给 [synthesize_mp4](../../../lerobot/src/lerobot/streaming/mp4.py#L419)。它对偏移减去 $O$，检查所有样本均被覆盖，截取对应时长、展示偏移和同步表。先构造一次 `moov` 取得头长，再把真实 `mdat` 起点加回偏移，形成 `ftyp + moov + mdat`。每个样本按一个 chunk 重建；当偏移超过 32 位时使用 `co64`。压缩画面保持原样。

[重建时间表](../../../lerobot/src/lerobot/streaming/mp4.py#L823)保留展示顺序，并把首关键帧设为局部零点。若内部开放 GOP 的关键帧后面还存在展示时间早于它的画面，[安全同步样本筛选](../../../lerobot/src/lerobot/streaming/mp4.py#L789)会去掉可能造成跳帧的内部寻址点。恢复帧时要经过两次平移：

$$
t_{\rm local}=t_{\rm row}+t_{\rm episode\ in\ file}-t_{\rm source\ start}.
$$

上例中，轨迹第 6 帧的行时间为 0.2 秒，源时间为 3.2 秒，本地解码时刻为 $3.2-2.5=0.7$ 秒。直接用 0.2 秒会取到轨迹开始前的画面。[RGB 缓存](../../../lerobot/src/lerobot/streaming/episode_cache.py#L286)负责第二次平移；[深度分支](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L923)直接对内存里的 MP4 做同样的减法，再用 PyAV 读取高位深平面并反量化。

## 表格与视频并行到达，怎么确保还属于同一条轨迹

帧表走 [EpisodeParquetReader](../../../lerobot/src/lerobot/streaming/episode_parquet.py#L87)。输入为相对文件路径、episode 编号和元数据推导的 `expected_rows`。读取器保证投影含 `episode_index`，根据行组中该列的最小值和最大值排除不可能的组。若第 0 组只含轨迹 4，第 1 组含 4 和 5，第 2 组没有统计，读 5 时保留组 1、2。读完后再按编号逐行筛选，核对行数，若带 `frame_index` 还要求正好为 `0..L-1`。因此旧文件混排行组只会放大读取量，真正的缺行、乱序会报错。参见[混排行组](../../../lerobot/tests/datasets/test_episode_parquet_reader.py#L71)和[缺失统计](../../../lerobot/tests/datasets/test_episode_parquet_reader.py#L217)。

投影列来自[元数据生成的帧表特征](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L458)，通常包括所有已声明的非外部视频列。加载到 worker 后，[固定形状的数值列](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L804)按整条轨迹一次转换，保留为数组；可空或复杂列回到帧表变换路径。`_EpisodeData` [按需复制行和窗口](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L89)，避免一个样本的原地增强改动后续样本。时间窗访问只读目标列，批量查动作不会反复展开其他相机。

帧表和 MP4 走不同的网络路径。帧表经文件系统接口打开，Hub 路径对打开操作加锁，`FileNotFoundError` 时[使目录缓存过期并退避重试](../../../lerobot/src/lerobot/streaming/episode_parquet.py#L109)。视频按 [StorageLocation.range_backend](../../../lerobot/src/lerobot/streaming/location.py#L98) 选择：

- 本地和通用文件系统由 [ThreadLocalRangeFetcher](../../../lerobot/src/lerobot/streaming/range_fetch.py#L71) 给每个取数线程独立句柄，默认每线程至多 8 个，避免两个线程同时移动同一文件游标。
- `hf://` 视频经 [NativeHTTPRangeFetcher](../../../lerobot/src/lerobot/streaming/range_fetch.py#L238) 先用 HEAD 解析源对象 URL 和大小，再发 Range GET。重定向目标与源站不同会去掉 Hub 授权头；401/403 会刷新一次已解析 URL。最后要求 206，若代理返回整文件的 200，会在[状态检查](../../../lerobot/src/lerobot/streaming/range_fetch.py#L306)失败。短读还会在合成前被长度检查拦截。
- `streaming_native_http_subranges` 默认 1。若设置成 4，长度 20 MiB 的请求因[每段至少按 8 MiB 估算](../../../lerobot/src/lerobot/streaming/range_fetch.py#L290)，实际最多拆成两段，结果按字节顺序拼回；小于 16 MiB 的请求仍走单段。

## 两道容量限制和三类仍在使用的数据

`ExactCoveragePool` 只决定当前哪些轨迹有资格抽取。`EpisodeByteCache` 则要容纳已经决定却仍在解码的旧样本，还可能提前抓取未来轨迹。二者使用同一条轨迹的预算估计：

$$
B_e=\sum_{c\in\text{相机}}\operatorname{synthesized\_mp4\_size}(e,c).
$$

[大小估计](../../../lerobot/src/lerobot/streaming/mp4.py#L453)把局部头、时间表、媒体范围都计入。相邻 episode 即便引用同一个 MP4 的重叠 GOP，也各自保存局部文件。规划器要求当前驻留条数小于等于槽数，且 $\sum B_e$ 在 worker 的预算内。若单条超限，[初始化就拒绝](../../../lerobot/src/lerobot/streaming/episode_pool.py#L101)。若下一条暂时装不下，则[从待选列表找第一条能装下的轨迹](../../../lerobot/src/lerobot/streaming/episode_pool.py#L120)。

举例：3 个槽，100 MiB，待选顺序 A、B、C、D，分别占 60、55、35、25 MiB。先放 A；B 比剩余 40 大，跳到 C；剩余 5，第三个槽空着。若 A 先耗尽，C 和 B 合计 90；若 C 先耗尽，则 A 和 D 合计 85。即使种子相同，修改字节限额也会改变可选集合，继而改变锚点顺序。

物理缓存多了三个时间状态：

1. **正在抓取。** [submit_prefetch](../../../lerobot/src/lerobot/streaming/episode_cache.py#L136)会先为整个 episode 的所有相机预留额度，再为每路创建或复用一个 Future。`reserved_bytes` 包括传输中的数据，`resident_bytes` 只计已完成的压缩内容。如果推测性预取暂时放不下，返回 `False`，随后可重试。
2. **驻留和解码中。** 每个驻留 episode 都被 `retain_episode` 引用；每个已经提交的样本还会[单独增加引用，完成回调再释放](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L640)。即使规划器刚发出 A 的最后一个锚点就从池里删掉 A，线程仍能读取对应视频。新轨迹的强制入池可以等待旧任务释放空间。
3. **可淘汰。** [预留函数](../../../lerobot/src/lerobot/streaming/episode_cache.py#L359)仅淘汰无人引用且抓取均已结束的 episode，一起移除字节、Future 与解码器。真正合成的各路总字节还要[小于等于预留值](../../../lerobot/src/lerobot/streaming/episode_cache.py#L403)。对应边界见[最后一次解码尚未结束时换轨迹](../../../lerobot/tests/datasets/test_streaming_byte_budget.py#L153)。

解码器另有按 `(episode_index,camera_key)` 管理的 [LRU](../../../lerobot/src/lerobot/streaming/episode_cache.py#L203)。同一个解码器用自己的锁串行访问；不同键可以并行。TorchCodec 打开合成视频失败时会尝试 PyAV 并计数。成功打开后的 [PTS 校验](../../../lerobot/src/lerobot/streaming/episode_cache.py#L304)若失败则直接报错，索引裁剪也不会掩盖偏差。PyAV 路径用[引用计数延后关闭](../../../lerobot/src/lerobot/streaming/episode_cache.py#L551)，防止淘汰关闭仍在使用的容器。

## 进程、线程和预取队列怎样组合

训练脚本[显式传入数据并行组的 rank 和组大小](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L404)，优先于进程环境变量。它还限制每个 rank 的 worker 数不超过本地轨迹数，空分片会报错。分配算法[先按长度降序、编号升序排序](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L113)，逐条放到当前帧数最少的分片，平手选编号较小者。在 rank 内对 worker 再执行一遍。

长度 `[100,80,60,40,20]` 分给两个 rank，依次落在 `0,1,1,0,0`，两边 160 与 140 帧。这样时间窗永远能在所属进程里取全。若两边各有两个 worker，rank 0 的 `[100,40,20]` 又会分成 `[100]` 和 `[40,20]`。这种贪心分配追求帧数接近；同样的帧数若分辨率、相机数、GOP 差异很大，读取时间仍可能不同。

[工厂参数](../../../lerobot/src/lerobot/datasets/factory.py#L185)与[每个 worker 的实际份额](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L742)要一起看。举例：配置 4 个 worker，实际都能启动，3 路视频，其他保持[训练默认值](../../../lerobot/src/lerobot/configs/default.py#L63)。

| 项目 | 代码的分配方式 | 例中每个 worker |
|---|---|---|
| episode 槽 | 未显式指定时 `max(1,round(32/W))`；显式值直接给每个 worker | 8 个；若显式设 32 则各 32 个 |
| 预取候选 | 每个 worker 独立取待选前缀 | 8 条 |
| 视频字节预算 | `max(1,rank_bytes//W)` | 2 GiB |
| 解码器数 | 未指定时为本地池容量乘相机数；显式上限按 worker 分摊，至少 1 个 | 24 个 |
| 表格及视频取数线程 | 两套线程池，各自上限 `min(max_num_shards, max(1,槽数+预取条数))` | 各 4 个 |
| 解码线程、按序结果队列 | 两项配置都直接用于每个 worker | 2 个线程、8 个样本 |

`max_num_shards` 在训练工厂取 `max(1,cfg.num_workers)`；运行时减少实际 worker 不会自动改变传入的这个值。还有一处与配置注释有差异：HTTP 连接数[原样传入每个 worker 的缓存](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L873)，各自[创建客户端](../../../lerobot/src/lerobot/streaming/range_fetch.py#L370)，默认 `max(8,取数线程数)`。估算并发连接上限时要把各进程的客户端相加。

字节预算只覆盖合成视频的压缩字节。若每项取三路、两帧、`640×480`、RGB `uint8`，一项像素为 $3\times2\times3\times640\times480=5\,529\,600$ 字节。四个 worker 各排满 8 项就有约 169 MiB，改成 `float32` 约 675 MiB。还要另计帧表、预取过程中临时拼接的字节、解码器内部缓冲及 DataLoader 已组好的批次。进程内存超出 `streaming_byte_budget_gb` 时，应先区分这些对象。

### 交付顺序与完成顺序

[_iter_once](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L587) 对驻留轨迹和待选前缀先提交表格工作，再尝试视频预取。表格 Future 可先于视频预留成功，视频额度不足也不会把已提交的表格任务撤回。每次取一个锚点就把装配任务追加到 `decoded_futures`，解码线程等到所需表格就绪再组装。消费者固定从左端 `popleft().result()`；假设第 2、3 项先完成，仍要等第 1 项。慢请求会造成队头等待，却不会因网络快慢改变训练顺序。

`num_workers=0` 时，RGB 变换[移到按序交付的消费者线程](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L670)。启用 worker 时，样本装配线程可以直接应用变换。锚点可复现与随机增强可复现要分开核对。[并行解码案例](../../../lerobot/tests/datasets/test_streaming_production.py#L74)和[进程内随机变换案例](../../../lerobot/tests/datasets/test_streaming_production.py#L281)分别关注这两个边界。提前退出时 `ExitStack` 按注册的逆序收拢解码和表格工作，再关闭视频缓存；[缓存关闭](../../../lerobot/src/lerobot/streaming/episode_cache.py#L109)会唤醒等待者并释放抓取线程和句柄。

## 确定性具体覆盖哪一段

`ExactCoveragePool` 用 `[seed,epoch]` 初始化随机流，对排过序的轨迹编号打乱，入池时再打乱该轨迹的局部帧号。默认 `remaining` 按未消费帧数抽轨迹；`round_robin` 每轮打乱当时驻留的轨迹，每条各出一帧，新入池的等下一轮。两种方式都从预先排列的数组末端移除帧，耗尽才换轨迹。概率差异和证明见 [[algorithms/training/sampling|有限池里的无放回采样]]。

一次有限迭代覆盖本 worker 每个选中锚点一次。`repeat=True` 让每个 worker 在自己耗尽时独立开启下一轮，较短的分片可能在其他分片走完前再次出现。`shuffle=False` 在[_iter_once 的 epoch 选择](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L503)中固定为 0，池内仍有[轨迹和帧号打乱](../../../lerobot/src/lerobot/streaming/episode_pool.py#L85)，结果是每一轮重复同一套计划。训练工厂在 `cfg.seed=None` 时回到流式种子 42。

恢复训练时，工作进程可能已经产出尚未参与训练的批次。训练脚本[从完成的步数推算本 rank 已消费的样本数](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L423)，载入 `epoch=0, offset=step*batch_size`，同时检查保存的批大小与数据并行规模。流式训练加载器[跳过训练数据的再次分片](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L730)，避免重复划分。

例如每个 rank 的批大小为 4，训练已走 5 步，三个 worker 无限重复。rank 已消费 20 项，[重放批次轮转](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L142)得到各自批次数 `[2,2,1]`，即样本偏移 `[8,8,4]`。下一批轮到原 worker 2，恢复时[旋转 worker 到分片的映射](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L725)，使新启动的 worker 0 先承担它。每个 worker 再按本分片帧数用 `divmod` 跳到相应轮次，在发出首次网络预取前[只推进规划器](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L537)略过已消费的锚点。多 worker 偏移必须对应整数个批次。

复现相同锚点还需要相同的源数据、筛选、种子、策略、池大小、字节预算、worker 数和分片拓扑。压缩格式改变后，片段大小也可能改变入池次序。`state_dict` 描述当前迭代器的交付位置；[其注释](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L968)区分了进程预取与训练实际消费的位置。若恢复前后首次错位出现在整批边界，可先对照[多 worker 恢复案例](../../../lerobot/tests/datasets/test_streaming_workers.py#L142)核算轮转；若帧号完全一致而图像不同，再核对增强随机状态及两次时间平移。
