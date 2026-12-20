# 一条轨迹怎样写进 LeRobotDataset v3
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/data/reading|下一章：多模态时间窗]]

机器人以 30 Hz 抓取一次物体，录了 90 帧。下一次抓取只用 60 帧。训练时第二条轨迹的第 0 帧应当对应全局第 90 行、局部时刻 0 秒；在正面相机的 MP4 里，它却可能出现在第 3 秒，在腕部相机的新 MP4 里又从 0 秒开始。**一条轨迹有一组行地址和每路相机各自的时间地址。** 写入器要让这些地址在文件合并、续录、剪掉坏轨迹以后仍然指向同一件事。

从 [[architecture/hardware/recording|录制循环]] 传进来的字典出发，下面跟踪默认存储格式。读者可以在 [LeRobotDataset.create](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L818) 和 [DatasetWriter.add_frame](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L202) 各设一个断点，分别观察数据集级和帧级状态。包版本 0.7.2 对应的[数据格式版本常量](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L66)是 `v3.0`。

## 从目录反推数据模型

假设正面相机叫 `observation.images.front`，腕部相机叫 `observation.images.wrist`。一份可能的目录如下；此次录制恰好只有腕部相机换了文件。

```text
root/
  meta/
    info.json
    tasks.parquet
    stats.json
    episodes/chunk-000/file-000.parquet
  data/chunk-000/file-000.parquet
  videos/
    observation.images.front/chunk-000/file-000.mp4
    observation.images.wrist/chunk-000/file-000.mp4
    observation.images.wrist/chunk-000/file-001.mp4
```

`info.json` 记录 `fps`、机器人类型、特征描述、总量、划分、数据和视频路径模板等。`features` 规定列的类型与形状，`image` 对应嵌入帧表的图像，`video` 对应外部媒体。创建时将用户定义与默认特征合并；`use_videos=False` 遇上已经声明的 `video` 键会报错。`tasks.parquet` 把自然语言映射到 `task_index`，一条轨迹可以有多条指令。`stats.json` 保存全局统计，单条轨迹的统计则展开成 `stats/<特征>/<统计量>` 列。常规加载 episode 表会[去掉这些统计列](../../../lerobot/src/lerobot/datasets/io_utils.py#L213)，编辑工具需要时再[从对应的物理文件读取](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L90)。

参见 [创建元数据](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L870)、[特征到帧表的映射](../../../lerobot/src/lerobot/datasets/feature_utils.py#L44) 和 [目录模板](../../../lerobot/src/lerobot/datasets/utils.py#L180)。`images/<key>/episode-xxxxxx/frame-xxxxxx.png` 与深度的 `.tiff` 是编码或嵌入前的暂存文件，生命周期比这棵目录短。

把上面的例子写成 episode 表，省略均为 0 的 chunk 编号。表中的秒数假定编码完整、帧率恒定。

| `episode_index` | `length` | 全局行 `[dataset_from_index,dataset_to_index)` | `data/file_index` | front 文件及秒区间 | wrist 文件及秒区间 |
|---:|---:|---|---:|---|---|
| 0 | 90 | `[0,90)` | 0 | 0，`[0,3)` | 0，`[0,3)` |
| 1 | 60 | `[90,150)` | 0 | 0，`[3,5)` | 1，`[0,2)` |

数据文件由 `data/chunk_index` 和 `data/file_index` 寻址，视频字段的前缀为 `videos/<key>/`，后接 `chunk_index`、`file_index`、`from_timestamp`、`to_timestamp`。episode 表还有指向自身文件的 `meta/episodes/*`。读取器用[两套路径解析方法](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L339)分别代入模板。不要用 `episode_index // chunks_size` 找文件：`chunks_size` 管的是一个目录中的文件个数，一份文件能装多条轨迹。

对一条长度 $L$、起始全局行 $a$ 的轨迹，写入成功且未丢帧时可做四项核对：

1. `dataset_to_index` 为 $a+L$，顺序追加时下一条从这里开始。
2. 帧表 `index` 为 $a,\ldots,a+L-1$，`frame_index` 为 $0,\ldots,L-1$；`episode_index` 在这段内恒定。
3. 帧表的 `timestamp` 为 $j/f$，$j$ 是 `frame_index`，$f$ 是 `fps`。每路相机在文件中的查询时刻还要加该路 `from_timestamp`。
4. 恒定帧率下用 `round(to_timestamp*f) - round(from_timestamp*f)` 核对 $L$。最后一帧位于结束边界前一个帧周期。剪辑代码在[截取部分视频时](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L944)就检查这个等式。

第 1 条轨迹的最后一帧是全局行 149，front 的查询时刻为 $3+59/30$ 秒。传入 5 秒会越过右端点。这里的 `timestamp` 来自录制序号；真实控制周期的抖动需要从采集端的时钟记录分析。

## 三个对象各管哪部分状态

```mermaid
sequenceDiagram
    participant C as 采集循环
    participant D as LeRobotDataset
    participant W as DatasetWriter
    participant V as 图像或视频编码器
    participant M as LeRobotDatasetMetadata
    C->>D: create 或 resume
    D->>M: 建表或读取已有目录
    D->>W: 传入元数据与编码配置
    loop 同一条轨迹
        C->>D: add_frame
        D->>W: 校验并加入缓冲
        W->>V: 写暂存图像或入队
    end
    C->>D: save_episode
    D->>W: 提交这一条
    W->>M: 登记任务
    W->>W: 写帧表行组
    W->>V: 即时编码路径收集视频
    W->>M: 缓冲 episode 行并更新总量与统计
    C->>D: finalize
    D->>W: 清空待处理工作并关闭帧表
    W->>M: 写出余行并关闭 episode 表
```

`LeRobotDataset` 管模式。普通构造走读取；`create` 要求目标目录尚未存在；`resume` [要求显式本地 root](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L1017)，用已有总帧数初始化写入器，避免写进共享快照。写入期间 `_ensure_reader()` 拒绝取样；结束后 `_require_writer()` 拒绝继续追加。`finalize()` 可以重复调用。用同一对象读新建数据时，读者会在需要时加载 episode 表。续录时 `meta.episodes` 可能已经持有续录前的表，[ensure_readable](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L235) 只在它为空时重载。要核对新追加的范围，建议结束后重新打开本地目录。参见[模式检查](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L410)。

`DatasetWriter` 管尚未保存的 `episode_buffer`、帧表的 Parquet writer、最近写入的帧和文件起点。`LeRobotDatasetMetadata` 单独维护另一个 Parquet writer、`latest_episode`、待写的 episode 行、任务表及全局统计。这解释了两个常见现象：能看见新增的总帧数时，磁盘上的 episode 表还可能少几行；视频文件已经存在时，读者还可能打不开帧表。

### `add_frame` 做了哪些不可逆的输入变换

写入器先把传入字典中的 Tensor 换成 NumPy 表示，再[检查用户特征与 `task`](../../../lerobot/src/lerobot/datasets/feature_utils.py#L254)。`size` 提供本条轨迹的 `frame_index`，`timestamp` 随之得到。`frame.pop("task")` 会改变调用方字典；循环复用同一个对象时要重新填入任务。深度首帧若缺单位，写入器按 dtype 把单位记入特征信息。后续每帧应沿用这个单位，混用整数毫米和浮点米会让该列的统计失去共同尺度。

普通数值追加到列表。图像和待离线编码的视频保存路径；视频使用实时编码器时，列表里只追加占位值，像素交给该相机的队列。异步写图时，`_wait_image_writer()` 在计算统计前等待工作完成。外部若要弃掉一次失败抓取，应在提交之前调用 [clear_episode_buffer](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L593)：取消当前实时编码、等候并清理本条轨迹的暂存目录、按当前 `total_episodes` 重建缓冲。

[AsyncImageWriter](../../../lerobot/src/lerobot/datasets/image_writer.py#L218) 在进程数为零时启动一组线程；启用多进程时，每个子进程再启动指定数量的线程。入队的是图像对象、目标路径和压缩级别。线程模式下没有额外复制数组，若驱动复用同一帧缓冲，交给写入器之前应先取得独立快照。另一个故障点是 [write_image](../../../lerobot/src/lerobot/datasets/image_writer.py#L160) 捕获写图异常并记录日志，线程随后仍会标记队列项完成。等待结束只能说明队列已处理完；若出现写入错误，还要核对暂存帧编号是否连续。[离线编码器](../../../lerobot/src/lerobot/datasets/video_utils.py#L526)会排序实际存在的文件，缺一张时可能产生缩短的视频。

### `save_episode` 怎样把一条轨迹拆成几次写入

[提交入口](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L271)检查长度、键和待写 episode 编号，取出 `size` 和逐帧任务，按 `total_frames` 生成连续 `index`，把单个 `episode_index` 展成长度 $L$ 的列。去重后的任务交给 [save_episode_tasks](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L570)，新任务按现有表长度继续编号。去重使用 `set`，同批新任务的编号顺序不适合作为跨数据集语义约定。帧表依原始逐帧文本反查 `task_index`。

数值序列经 `stack` 形成 `[L,D]`。声明为 `(1,)` 的普通数值列会展平为 `[L]` 以适配标量列。随后等待图像写入、计算统计、[嵌入图像并写帧表](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L441)。写入器给 `write_table` 设置这条轨迹的行数作为 `row_group_size`，使通常的一条轨迹对应一个行组，便于 [[architecture/data/streaming|流式范围读取]] 只取所需列块。行组对齐是布局优化；处理外部转换数据时仍要按真实行组边界求交。

默认逐条编码和实时编码在取得各路视频地址后调用 [meta.save_episode](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L670)。它把统计展开，同寻址字段一起放入元数据缓冲，再更新 `total_episodes`、`total_frames`、`total_tasks` 和 `train` 划分，写 `info.json`，合并并写 `stats.json`。默认每 10 条[集中写 episode 行](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L164)，后续批次会重排到首批的列顺序。控制批量的 `metadata_buffer_size` 与视频的 `batch_encoding_size` 分属不同对象。

## 为什么同一时间三份文件会分别换号

默认每个 chunk 最多 1000 份文件，数据目标大小 100，视频目标大小 200，配置名为 `*_size_in_mb`，实际[按字节除以 $1024^2$](../../../lerobot/src/lerobot/datasets/io_utils.py#L91)。[换号函数](../../../lerobot/src/lerobot/datasets/utils.py#L335)先推进文件号，到达目录容量才推进 chunk 并把文件号归零。

帧表在新轨迹开始写入前，利用当前文件已写入的 $n$ 帧及大小 $S$ 估计新大小：

$$
\widehat S_{\mathrm{next}}=S+\frac{S}{n}L.
$$

若 $S=80$ MiB、$n=4000$、$L=1000$，估计正好 100 MiB，[判断使用 `>=`](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L471)，因此整条进新文件。首条超长轨迹、图像压缩率骤变都会让实际大小偏离目标。episode 元数据文件有[独立的估计与关闭逻辑](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L639)，其中估计分母来自最近的 `episode_index`。两套编号即使起初相同，也没有同步轮换的约定。

[视频写入](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L525)拿到临时 MP4 的实际大小和时长。当前大小加新片段达到阈值时直接移动到新地址，起点归零；否则按前一段 `to_timestamp` 续接，调用 [concatenate_video_files](../../../lerobot/src/lerobot/datasets/video_utils.py#L746) 重新封装压缩包，输出 `faststart` 文件。每路相机独立决策。反复向同一个大 MP4 拼接会反复读写已有片段，调大上限可减少文件数，也会增加这部分工作。

续录的首条数据分别从已有帧表、episode 表和每路视频的最后文件号推进一位。它们各自打开新文件，沿用旧的全局行终点，片内时间重新计。若旧 `info.total_frames` 和末条 `dataset_to_index` 已经分叉，`index` 的起点与元数据推导的起点会不同；应先核对末条完整记录。

## 编码路径决定了何时还可以丢弃或重试

录制配置的 [video_encoding_batch_size](../../../lerobot/src/lerobot/configs/dataset.py#L59) 在[创建数据集时](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L463)传成 `batch_encoding_size`。RGB 默认配置使用 `libsvtav1`、`yuv420p`、`g=2`、`crf=30`；[深度配置](../../../lerobot/src/lerobot/configs/video.py#L292)使用 HEVC、`gray12le` 和无损编码参数。选择 `vcodec="auto"` 时，[解析器](../../../lerobot/src/lerobot/configs/video.py#L179)按顺序探测硬件编码器，无可用项再选软件编码。随后由 [PyAV 参数检查](../../../lerobot/src/lerobot/datasets/pyav_utils.py#L215)验证像素格式、通道和编码选项。缩短 GOP 通常能缩短随机查帧所需的前向解码距离，代价是需要更多独立编码的关键帧。

**逐条离线编码。** 默认 `batch_encoding_size=1`、`streaming_encoding=False`。先写 PNG 或 TIFF，保存时编码。多路相机且 `parallel_encoding=True` 时，[每路提交一个进程任务](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L341)，按完成顺序收集结果，再按相机键顺序更新元数据。工人异常会传给调用方。`encoder_threads` 还控制编码器内部并行度，给每路大量线程时应把进程数一起计算。

**实时编码。** [start_episode](../../../lerobot/src/lerobot/datasets/video_utils.py#L988) 为每路创建工作线程、帧队列、结果队列和临时文件。[feed_frame](../../../lerobot/src/lerobot/datasets/video_utils.py#L1065) 复制数组，避免驱动复用缓冲破坏已入队内容。默认队列容量 30；默认投递等 0.1 秒仍满则按相机记丢帧并告警。Python 的 `create` 和 `resume` 接受 `encoder_drop_on_full=False`，使生产者每秒重试并检查线程存活，适合可以等待的转换任务。[录制脚本](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L467)传入队列容量，丢帧选项沿用默认值。[编码线程](../../../lerobot/src/lerobot/datasets/video_utils.py#L878)以实际收到的帧数设置 PTS，同时缩小图像做在线统计。`finish_episode` 投递结束标记，等待线程并读取结果，错误状态会抛出；[超时或无结果分支](../../../lerobot/src/lerobot/datasets/video_utils.py#L1117)仍可能返回路径和空统计。

假设第 20 帧在 front 队列丢失，帧表仍有 90 行，编码器收到 89 帧。原第 21 帧会获得 PTS 20。即使查询能返回第 20 个时间点的画面，画面也已经比动作提前一帧。检查时应对比每路实际帧数、PTS 和 `length`，再回查丢帧记录。放宽解码容差无法恢复丢失的画面。[队列拥塞案例](../../../lerobot/tests/datasets/test_streaming_video_encoder.py#L468)分别说明了丢弃与等待的行为。

**延后批量编码。** `batch_encoding_size>1` 会在保存后累计条数，凑满后或结束时尝试补视频字段。成功保存后的清理只删 `image` 暂存目录，因为后续编码还要读 `video` 文件；[已有案例](../../../lerobot/tests/datasets/test_dataset_writer.py#L241)检查的是第一条保存后暂存图仍在。这里有一个具体兼容风险：[批量回填函数](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L405)直接索引 `self._meta.episodes[start_episode]`，还用 `data/*` 文件号寻找 episode 表。新建时 `episodes` 初始化为 `None`，元数据缓冲刷新只更新 `latest_episode`，此处可能在第一次回填就失败。另一个风险是[实时编码完成后仍会进入批量计数](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L377)。对本版本的新录制，建议保留 `batch_encoding_size=1`，再按允许的停顿和丢帧风险选实时或逐条编码。

## 统计如何保存，哪些量能重算

[离线统计](../../../lerobot/src/lerobot/datasets/compute_stats.py#L539)跳过字符串与结构化语言；向量沿时间轴归约，图像抽样后沿帧、高、宽归约，保留 `[C,1,1]`。RGB 的统计除以 255，深度保留输入单位。离线图像 `count` 回写为路径数；实时路径把每幅缩小图中的像素当作向量送入统计器，保存时保留统计器的 `count`。若跨录制方式合并图像统计，应核对这个权重差异。

对同一特征，各段有计数 $n_i$、均值 $\mu_i$、总体标准差 $\sigma_i$。[合并逻辑](../../../lerobot/src/lerobot/datasets/compute_stats.py#L610)保留段内与段间的方差：

$$
N=\sum_i n_i,\qquad
\mu=\frac{\sum_i n_i\mu_i}{N},\qquad
\sigma^2=\frac{\sum_i n_i\left[\sigma_i^2+(\mu_i-\mu)^2\right]}{N}.
$$

若 90 帧的某关节恒为 0，60 帧恒为 1，则两段标准差都为 0，合并均值为 0.4，方差为 0.24。只平均标准差会错误地把这个关节当成常量。分位数无法这样合并。本实现对所有输入都有的 `qXX`，在 `XX<=50` 时取各段最小值，超过 50 时取最大值。例中 `q50` 为 0；交换两段长度仍会得到 0，而合并样本的中位数已变为 1。用分位数作归一化前，先分清数据来自全量扫描还是这类边界合并，详见 [[algorithms/training/normalization|归一化]]。

## 中断、剪辑与修复的次序

`save_episode()` 依次改任务表、帧表、视频和元数据，各步没有共同的回滚事务。典型失败是帧行组已经写出，第二路相机编码报错。此时新任务可能已登记，而 `total_episodes` 尚未增加。清空内存缓冲只适用于提交前放弃抓取；[部署录制策略也把提交失败视为必须停止的情况](../../../lerobot/src/lerobot/rollout/strategies/sentry.py#L203)。

正常结束时先明确保存或放弃最后一条，再调用 [finalize](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L689)。它等待并停止图像写入、刷新待编码工作、关闭帧表写入器、刷新并关闭元数据写入器，最后标记完成。关闭才会写全 Parquet 尾部。录制脚本用 [VideoEncodingManager](../../../lerobot/src/lerobot/datasets/video_utils.py#L1348) 管理退出；异常时会取消活动实时编码，或在结束后清理未完成轨迹的临时图像。进程被强制终止时可能根本走不到退出逻辑。

建议在独立副本上按以下依赖顺序处理异常目录：

1. **确定可读范围。** 分别核对帧表与 episode 表能否读到尾部，比较 `info` 总量、实际行数、末条区间和各相机帧数。若文件缺尾部，优先从已关闭的完整文件、原始采集或备份重建。`resume` 需要已有可读元数据；它会沿当前记录继续编号。
2. **剔除有问题的完整轨迹。** 对元数据仍可正常打开的数据，[delete_episodes](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L145) 构造旧编号到新编号的映射，重写帧索引、视频时间窗和 episode 行。完整保留的 MP4 可以复制。部分保留时，[快速剪切](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L707)要求两端在文件末尾或可独立解码的关键帧边界，且前面所有展示时间小于边界、后面所有展示时间不早于边界。开放 GOP 即使标了关键帧也可能失败，随后[转入重编码](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L777)。参见[开放 GOP 案例](../../../lerobot/tests/datasets/test_dataset_tools.py#L1269)。
3. **重建派生量。** 删除或拆分后从保留的 episode 统计聚合。若原统计已坏，[recompute_stats](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1856) 会遍历数据文件、按 episode 组装数值列，缺失的新统计从旧值补入，再写 `stats.json`。即使把图像加入候选特征，实际构造 `episode_data` 的循环仍只收集 `numeric_keys`。修复视觉统计要另行读取像素；全局重算也不会刷新原 episode 表内所有 `stats/*` 列。
4. **复核映射。** 对新目录的开头、每个换文件处、末条末帧按上面四项关系核对；抽取一个跨边界的动作窗，观察 [[architecture/data/reading|读取器如何填充并生成掩码]]。若重编码了 MP4，旧字节偏移已失效，应重建依赖旧布局的流式索引。涉及帧分数时还要按新的 `index` 重新关联，参见 [[architecture/training/rewards|奖励与评分]]。

若要从原始数值和像素估计整体分位数，[compute_quantile_stats_for_dataset](../../../lerobot/src/lerobot/scripts/augment_dataset_quantile_stats.py#L173)让每个特征在各条轨迹间共享一组直方图。它[读取全部数值行，默认按轨迹对图像和视频抽帧](../../../lerobot/src/lerobot/scripts/augment_dataset_quantile_stats.py#L120)，将图像整理为 `[N×H×W,C]` 更新统计，再把 `count` 设为所读帧数。外层 [augment_dataset_with_quantile_stats](../../../lerobot/src/lerobot/scripts/augment_dataset_quantile_stats.py#L251) 写回统计后还会推送到 Hub 并更新格式标签。仅在本地核对统计时，应停在计算函数的返回值。

若问题来自编码兼容性，[reencode_dataset](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L2201)会按相机比较旧配置与对应的 RGB 或深度目标配置，跳过没有目标或配置相同的键。单个文件[先写临时 MP4 再移动到目标](../../../lerobot/src/lerobot/datasets/video_utils.py#L629)，所有任务结束后才[刷新视频信息并保留深度量化参数](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L2241)。中途失败可能留下同一路相机部分文件已经更换、`info` 仍描述旧编码的状态。排查这类故障应逐文件核对，`update_video_info` 默认只探测每路的[第一个文件](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L748)。

编辑命令的覆盖行为因操作而异。[删除和移除特征的路径处理](../../../lerobot/src/lerobot/scripts/lerobot_edit_dataset.py#L400)在原地编辑时会移走原目录，先删除同名 `_old`；[重算统计](../../../lerobot/src/lerobot/scripts/lerobot_edit_dataset.py#L711)和[重编码](../../../lerobot/src/lerobot/scripts/lerobot_edit_dataset.py#L772)对原地覆盖要求明确授权。建议输出到独立的新目录，避免把 `_old` 当成多版本备份。

还有一类故障来自格式代际。[版本检查](../../../lerobot/src/lerobot/datasets/utils.py#L419)默认拒绝不同主版本，遇到更新的同主版本会告警。v2.1 的迁移路径是[转换任务、合并帧文件、逐路拼接视频、再生成 episode 元数据](../../../lerobot/src/lerobot/scripts/convert_dataset_v21_to_v30.py#L517)。迁移器[核对各相机的轨迹数与编号](../../../lerobot/src/lerobot/scripts/convert_dataset_v21_to_v30.py#L289)，正是因为改写版本号本身无法生成行区间和片内时间。
