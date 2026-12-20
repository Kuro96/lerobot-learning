# LeRobotDataset v3：回合存储、视频寻址与中断恢复

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/data/index|数据与标注卷]] · [[architecture/hardware/recording|上一章：采集与回放]] · [[architecture/data/reading|下一章：多模态时间窗]]

LeRobotDataset 将 [[architecture/hardware/recording|录制循环]] 传入的帧字典按回合保存，供训练时按索引读取。写入器维护帧缓冲，元数据对象记录全局行号与各路视频时间戳的映射。LeRobot 0.7.2 采用 `v3.0` 格式，创建数据集与写入单帧的入口分别为 `LeRobotDataset.create` 和 `DatasetWriter.add_frame`（[dataset_metadata.py#L66](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L66)，[lerobot_dataset.py#L818](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L818)，[dataset_writer.py#L202](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L202)）。

## 1. 回合的存储结构与寻址契约

### 1.1 帧表、回合表与媒体文件

一条示范轨迹在数据集中对应一个回合（episode）。帧表每行记录一个采样时刻的观测、动作与索引，回合表每行描述一条轨迹在帧表和各路视频中的存储范围。多个回合可以共用一个文件，各路相机也可以在不同的回合边界切换文件。合并文件、续录或删除轨迹后，每一行的动作与对应的各路画面仍须指向同一采样时刻。

以 30 Hz 连续录制两次抓取为例，两个回合分别包含 90 帧和 60 帧。两者共用一份帧表文件，正面相机 `observation.images.front` 的画面写入同一个 MP4，腕部相机 `observation.images.wrist` 则从第二个回合起写入新文件。按默认路径模板组织的目录如下（[utils.py#L180](../../../lerobot/src/lerobot/datasets/utils.py#L180)）：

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

| 存储位置 | 记录粒度 | 内容与用途 |
|---|---|---|
| `meta/info.json` | 数据集 | 帧率 `fps`、机器人类型、特征描述、各项总量、数据划分以及数据和视频的路径模板 |
| `meta/tasks.parquet` | 任务 | 将自然语言指令映射到 `task_index`，同一回合的不同帧可以对应不同指令 |
| `meta/stats.json` | 数据集 | 各特征的全局统计量 |
| `meta/episodes/` | 回合 | 回合长度、全局行区间、文件地址、各路视频时间区间及展开为 `stats/<特征>/<统计量>` 的统计列 |
| `data/` | 帧 | 数值列、索引、回合内时间戳和嵌入帧表的图像 |
| `videos/<key>/` | 相机 | 按相机键分别存放的外部视频文件 |

创建数据集时，元数据对象将用户定义与默认特征合并为 `features`，其中每项规定一列的类型与形状。视觉特征的类型还决定了像素的存储方式：`image` 的图像直接嵌入帧表，`video` 的画面则由回合表指向外部媒体文件（[dataset_metadata.py#L870](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L870)，[feature_utils.py#L44](../../../lerobot/src/lerobot/datasets/feature_utils.py#L44)）。

> [!NOTE] 特征声明与暂存文件
> 若特征中已声明 `video` 键，设置 `use_videos=False` 会在创建数据集时报错。采用离线写图路径时，`images/<key>/episode-xxxxxx/frame-xxxxxx.png` 和深度图的 `.tiff` 文件只在嵌入帧表或编码视频前暂存，完成相应写入后即可清理。

### 1.2 全局行号与片内时间

读取器根据回合表中的 `data/chunk_index` 和 `data/file_index` 代入帧表路径模板。每路相机在 `videos/<key>/` 下分别记录 `chunk_index`、`file_index`、`from_timestamp` 和 `to_timestamp`，前两项代入视频路径模板，后两项限定片内时间区间。回合表还用 `meta/episodes/*` 记录自身所在的文件（[dataset_metadata.py#L339](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L339)）。

在上述示例中，所有 `chunk_index` 均为 0。假定帧率恒定且编码完整，第一个回合占用两路视频各 3 秒，第二个回合占用各 2 秒。第二个回合的第 0 帧对应全局行号 90，回合内时刻为 0 秒，正面相机的查询时刻为 3 秒，腕部相机的查询时刻则为新文件的 0 秒。

| `episode_index` | `length` | 全局行 `[dataset_from_index,dataset_to_index)` | `data/file_index` | front 文件及秒区间 | wrist 文件及秒区间 |
|---:|---:|---|---:|---|---|
| 0 | 90 | `[0,90)` | 0 | 0，`[0,3)` | 0，`[0,3)` |
| 1 | 60 | `[90,150)` | 0 | 0，`[3,5)` | 1，`[0,2)` |

设一个回合从全局行号 $a$ 开始，共有 $L$ 帧，帧率 $f$ 取自 `fps`。帧表与视频都采用左闭右开区间，因此 `episode_index` 为 1 的回合末帧位于全局行号 149，正面相机的查询时刻为 $3+59/30$ 秒。5 秒已是区间右端点，恰好比末帧晚一个帧周期。完整写入且未丢帧时，四项对应关系如下：

| 核查项 | 帧表、回合表与视频之间的关系 |
|---|---|
| 全局行区间 | `dataset_to_index` 为 $a+L$，顺序追加时下一回合从该行开始 |
| 帧编号 | `index` 依次为 $a,\ldots,a+L-1$，`frame_index` 依次为 $0,\ldots,L-1$，区间内 `episode_index` 恒定 |
| 查询时刻 | 局部帧号 `frame_index` 为 $j$ 时，`timestamp` 为 $j/f$；查询视频时再加上该路相机的 `from_timestamp` |
| 视频帧数 | 恒定帧率下，`round(to_timestamp*f) - round(from_timestamp*f)` 应等于 $L$；剪辑工具在截取部分视频时也会核查这一关系（[dataset_tools.py#L944](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L944)） |

> [!NOTE] 文件编号与采集时钟的解释范围
> `chunks_size` 限定每个目录容纳的文件数，一个文件可包含多个回合，因此用 `episode_index // chunks_size` 推算文件地址会出错。帧表中的 `timestamp` 由录制序号和标称帧率计算，分析实际控制周期的抖动还需查阅采集端的时钟记录。

## 2. 写入对象与回合生命周期

数据集的打开方式决定了可用的读写接口。普通构造进入读取模式；`create` 在尚不存在的目标目录中创建数据集；`resume` 要求显式指定本地 `root`，并以已有总帧数初始化写入器，以免将新数据写入共享快照。两种写入方式都由数据集对象将元数据和编码配置传给写入器（[lerobot_dataset.py#L1017](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L1017)）。

| 状态所有者 | 持有的状态 | 更新与释放时机 |
|---|---|---|
| `LeRobotDataset` | 读写模式、读取器与写入器的引用 | 写入期间 `_ensure_reader()` 拒绝取样；结束后 `_require_writer()` 拒绝继续追加（[lerobot_dataset.py#L410](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L410)） |
| `DatasetWriter` | 未提交的 `episode_buffer`、帧表的 Parquet 写入器、最近写入的帧与当前文件起点 | 逐帧更新缓冲，按回合写入帧表，切换文件或结束写入时关闭当前文件 |
| `LeRobotDatasetMetadata` | 回合表的 Parquet 写入器、`latest_episode`、待写回合行、任务表和全局统计量 | 提交时登记任务并更新总量与统计，分批写出回合行，结束时刷新余行并关闭文件 |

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

### 2.1 逐帧写入与异步图像缓冲

写入器在 `add_frame` 中先将输入字典里的 Tensor 替换为 NumPy 数组，再校验用户特征与 `task`。缓冲区当前的 `size` 就是新帧的 `frame_index`，据此可以计算 `timestamp`。写入器通过 `frame.pop("task")` 取出指令，采集循环若复用同一个字典，每帧都要重新填入任务（[feature_utils.py#L254](../../../lerobot/src/lerobot/datasets/feature_utils.py#L254)）。

帧缓冲按列累积数据。普通数值直接追加到列表，嵌入式图像和待离线编码的视频帧记录暂存路径。实时编码时，视频列只追加占位值，像素送入对应相机的队列。若决定放弃本次抓取，采集端可在提交前调用 `clear_episode_buffer`，取消当前实时编码，等待写图结束并清理本回合的暂存目录，再按当前 `total_episodes` 重建缓冲（[dataset_writer.py#L593](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L593)）。

异步图像写入器 `AsyncImageWriter` 将图像对象、目标路径和压缩级别一起放入队列。进程数为 0 时，由当前进程的一组线程处理队列；启用多进程时，每个子进程再启动指定数量的线程。提交回合时，写入器通过 `_wait_image_writer()` 等待这些任务结束，随后读取暂存图像计算统计量（[image_writer.py#L218](../../../lerobot/src/lerobot/datasets/image_writer.py#L218)）。

> [!WARNING] 输入缓冲复用与深度单位
> 线程模式下，异步图像写入器不会额外复制数组。若驱动反复使用同一块帧缓冲，采集端须先取得独立快照，避免后续采集改写队列中的画面。首帧深度特征缺少单位时，写入器按 `dtype` 将单位记入特征信息；后续帧若混用整数毫米和浮点米，该列的统计量就会失去统一尺度。

> [!WARNING] 写图异常与队列完成状态
> `write_image` 捕获写图异常并记录日志后，工作线程仍会将队列项标为完成。离线编码器按文件名排序实际存在的图像，缺少一张图就可能使视频缩短。因此，日志中出现写入错误时，队列处理完后还须核查暂存帧编号是否连续（[image_writer.py#L160](../../../lerobot/src/lerobot/datasets/image_writer.py#L160)，[video_utils.py#L526](../../../lerobot/src/lerobot/datasets/video_utils.py#L526)）。

### 2.2 回合提交与元数据刷新

回合提交从 `save_episode` 开始。写入器校验回合长度、字段键和待写回合编号，取出 `size` 与逐帧任务，从 `total_frames` 起生成连续的 `index`，并将单个 `episode_index` 展开为长度 $L$ 的列。任务登记由 `save_episode_tasks` 完成，新任务从已有任务表的长度起继续编号，帧表再按每帧原始文本反查 `task_index`（[dataset_writer.py#L271](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L271)，[dataset_metadata.py#L570](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L570)）。

数值序列经 `stack` 形成 `[L,D]` 数组，声明为 `(1,)` 的普通数值列会展平为 `[L]`，以适配标量列。写入器等待图像写入完成，计算回合统计量，再将图像嵌入帧表。调用 `write_table` 时，写入器将 `row_group_size` 设为本回合的行数，使一个回合通常对应一个行组，便于 [[architecture/data/streaming|流式范围读取]] 只加载所需的列块（[dataset_writer.py#L441](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L441)）。

逐回合离线编码与实时编码都在取得各路视频地址后调用 `meta.save_episode`。元数据对象将回合统计量展开为列，与寻址字段一同写入缓冲，随后更新 `total_episodes`、`total_frames`、`total_tasks` 和 `train` 划分，写出 `info.json`，最后合并全局统计量并写出 `stats.json`（[dataset_metadata.py#L670](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L670)）。

回合表默认每积累 10 个回合写入一次，后续批次按首批的列顺序重排。元数据对象的 `metadata_buffer_size` 控制回合表的写入批量，写入器的 `batch_encoding_size` 控制视频编码批量。由于总帧数按回合更新，而回合表分批写入，`info.json` 中的总帧数可能已经增加，磁盘上的回合表却仍缺少最近几行（[dataset_metadata.py#L164](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L164)）。

> [!NOTE] 跨数据集的任务编号与行组边界
> 任务登记前使用 `set` 去重，同批新任务的编号顺序可能因数据集而异。合并数据时，应根据任务文本核查编号映射。外部工具转换的数据也可能将一个回合拆入多个行组，读取时须将目标行区间与文件中的实际行组区间求交。

### 2.3 关闭写入器与重新读取

正常结束录制时，采集端先保存或放弃最后一个回合，再调用 `finalize()`。写入器等待并停止图像写入，处理尚待编码的视频，关闭帧表写入器，刷新并关闭回合表写入器，最后将状态设为已完成。`finalize()` 可以重复调用。由于 Parquet 文件在关闭时才写全尾部，视频文件已经存在时，读取器仍可能无法打开帧表（[dataset_writer.py#L689](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L689)）。

> [!NOTE] 续录后的回合表缓存
> 用同一对象读取新建数据集时，读取器会按需加载回合表。续录时，`meta.episodes` 可能仍持有续录前的表，而 `ensure_readable` 只在该属性为空时重新加载。核查新增回合范围时，宜在结束写入后重新打开本地目录（[dataset_metadata.py#L235](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L235)）。

## 3. 帧表、回合表与视频的独立分片

每个分片目录（chunk）默认最多容纳 1000 个文件。文件切换时先递增文件号，到达目录容量后才递增 `chunk_index` 并将文件号归零。大小配置项以 `*_size_in_mb` 命名，实际按字节数除以 $1024^2$ 换算，因此数据文件和视频文件的默认目标大小分别为 100 MiB 和 200 MiB（[utils.py#L335](../../../lerobot/src/lerobot/datasets/utils.py#L335)，[io_utils.py#L91](../../../lerobot/src/lerobot/datasets/io_utils.py#L91)）。

帧表写入器在追加每个回合前估算文件大小，以便将整条轨迹写入同一文件。设当前文件已写入 $n$ 帧，大小为 $S$。假定新回合与已有数据的平均每帧大小相同，将该均值乘以新回合的帧数，再加上当前文件大小，即可估计追加后的文件大小：

$$
\widehat S_{\mathrm{next}}=S+\frac{S}{n}L.
$$

例如，取 $S=80$ MiB、$n=4000$、$L=1000$，预计追加后恰好达到 100 MiB。由于切换条件使用 `>=`，整个新回合将写入下一个文件。首个回合过长或图像压缩率突变都可能使实际大小偏离目标。回合表独立估算文件大小并决定关闭时机，估计时的分母取自最近的 `episode_index`，因此两张表的文件号即使起初相同，随后也可能分开（[dataset_writer.py#L471](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L471)，[dataset_metadata.py#L639](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L639)）。

视频写入器按相机分别读取临时 MP4 的实际大小和时长。当前文件与新片段的大小之和达到阈值时，写入器将临时文件移至新地址，片内起点归零。否则，新片段从上一段的 `to_timestamp` 开始，由 `concatenate_video_files` 重新封装压缩数据包，输出 `faststart` 文件。提高大小上限可减少文件数，但每次拼接都要重新读写已有片段（[dataset_writer.py#L525](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L525)，[video_utils.py#L746](../../../lerobot/src/lerobot/datasets/video_utils.py#L746)）。

> [!WARNING] 续录起点的一致性
> 续录首个回合时，帧表、回合表和每路视频都从各自最后的文件号推进一位，分别打开新文件。全局行号从原有区间终点继续，片内时间从零开始。若旧 `info.total_frames` 与末条记录的 `dataset_to_index` 有差异，帧表 `index` 和回合表推导的起点就会错开，续录前须先核查最后一条完整记录。

## 4. 视频编码方式与并发边界

录制脚本创建数据集时，将配置项 `video_encoding_batch_size` 传给写入器的 `batch_encoding_size`。这个参数决定离线编码前积累的回合数。实时编码时，采集端逐帧将像素送入各路相机的队列，编码线程从队列中取帧。队列满时的投递策略决定采集端的等待时间与丢帧行为（[dataset.py#L59](../../../lerobot/src/lerobot/configs/dataset.py#L59)，[lerobot_record.py#L463](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L463)）。

RGB 默认使用 `libsvtav1`、`yuv420p`、`g=2` 和 `crf=30`，深度图使用 HEVC、`gray12le` 和无损编码参数。选择 `vcodec="auto"` 时，配置解析器依次探测硬件编码器，均不可用时再选软件编码器。随后，PyAV 参数检查会验证像素格式、通道与编码选项。缩短图像组（GOP）通常能缩短随机查帧时的前向解码距离，代价是需要独立编码更多关键帧（[video.py#L292](../../../lerobot/src/lerobot/configs/video.py#L292)，[video.py#L179](../../../lerobot/src/lerobot/configs/video.py#L179)，[pyav_utils.py#L215](../../../lerobot/src/lerobot/datasets/pyav_utils.py#L215)）。

### 4.1 逐回合离线编码与实时编码

默认配置为 `batch_encoding_size=1`、`streaming_encoding=False`。采集期间先写 PNG 或 TIFF，保存回合时再编码。多路相机启用 `parallel_encoding=True` 后，写入器为每路相机提交一个进程任务，按完成顺序收集结果，再按相机键顺序更新元数据。子进程异常会传回调用方。由于 `encoder_threads` 还控制编码器内部的线程数，规划并行度时应同时计入进程数与每路线程数（[dataset_writer.py#L341](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L341)）。

实时编码按相机维护独立的工作线程和队列。每路编码器根据实际收到的帧数分配显示时间戳（PTS），帧表则按采集端提交的帧数生成索引。正常情况下，两者在回合内逐帧对应。下表列出从创建队列到收集结果的状态变化。

| 阶段 | 每路相机的操作 | 源码 |
|---|---|---|
| 开始回合 `start_episode` | 创建工作线程、帧队列、结果队列和临时视频文件 | [video_utils.py#L988](../../../lerobot/src/lerobot/datasets/video_utils.py#L988) |
| 投递帧 `feed_frame` | 复制图像数组再入队，避免驱动复用缓冲时改写已入队的像素 | [video_utils.py#L1065](../../../lerobot/src/lerobot/datasets/video_utils.py#L1065) |
| 编码与统计 | 按收到的帧序号设置 PTS，同时缩小图像以更新在线统计量 | [video_utils.py#L878](../../../lerobot/src/lerobot/datasets/video_utils.py#L878) |
| 结束回合 `finish_episode` | 投递结束标记，等待线程结束并读取结果；收到错误状态时抛出异常，超时或没有结果时仍可能返回路径和空统计量 | [video_utils.py#L1117](../../../lerobot/src/lerobot/datasets/video_utils.py#L1117) |

> [!NOTE] 队列满时的丢帧与等待策略
> 默认每路队列容量为 30 帧。投递等待 0.1 秒后队列仍满时，写入器按相机记录丢帧并告警。录制脚本传入队列容量，丢帧选项沿用默认值。对于允许等待的转换任务，可在 Python 的 `create` 或 `resume` 中设置 `encoder_drop_on_full=False`，使生产者每秒重试并检查工作线程是否存活（[lerobot_record.py#L467](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L467)）。

> [!WARNING] 丢帧引起的画面与动作错位
> 若正面相机 `front` 的队列丢失第 20 帧，帧表仍有 90 行，编码器却只收到 89 帧。原第 21 帧将获得 PTS 20，按第 20 帧的时间查询仍可返回画面，但画面已比动作提前一帧。排查时应逐路比较实际帧数、PTS 与回合的 `length`，再核查丢帧记录。放宽解码容差无法恢复丢失的画面（丢弃与等待两种行为见 [test_streaming_video_encoder.py#L468](../../../lerobot/tests/datasets/test_streaming_video_encoder.py#L468)）。

### 4.2 延后批量编码与视频地址回填

设置 `batch_encoding_size>1` 时，写入器在每次保存后累计回合数，达到指定批量或结束录制时再尝试编码并回填视频字段。由于后续编码还要读取 `video` 对应的暂存帧，成功保存回合后只清理 `image` 的暂存目录。现有测试核查了第一个回合保存后待编码图像仍然存在这一条件（[test_dataset_writer.py#L241](../../../lerobot/tests/datasets/test_dataset_writer.py#L241)）。

> [!WARNING] LeRobot 0.7.2 的批量回填条件
> 回填函数直接访问 `self._meta.episodes[start_episode]`。新建数据集时，`episodes` 初始化为 `None`，元数据缓冲刷新只更新 `latest_episode`，首次回填就可能因索引失败而中断。回填函数还用 `data/*` 的文件号查找回合表，帧表和回合表独立切换文件后，该编号可能指向错误的文件（[dataset_writer.py#L405](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L405)）。
>
> 实时编码完成后，写入器仍会进入批量计数分支。因此，本版本新录制的数据集宜保留 `batch_encoding_size=1`。若允许在保存回合时停顿，可采用逐回合离线编码；若需缩短提交时的等待，则可采用实时编码，并监测各路队列的丢帧情况（[dataset_writer.py#L377](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L377)）。

## 5. 回合统计量与全局统计量

### 5.1 归约维度与合并权重

离线统计跳过字符串和结构化语言。数值向量沿时间轴归约，图像先抽帧，再沿帧、高、宽三个维度归约，保留形状为 `[C,1,1]` 的逐通道统计量。RGB 统计量除以 255，深度统计量沿用输入单位。每个回合的统计量写入回合表，后续可按保留的回合重新汇总（[compute_stats.py#L539](../../../lerobot/src/lerobot/datasets/compute_stats.py#L539)）。

> [!NOTE] 两种编码路径的图像计数
> 离线统计将图像的 `count` 回写为路径数。实时编码则将每幅缩小图像中的像素作为向量送入统计器，保存时沿用统计器的 `count`。合并不同录制方式的图像统计量时，须先核查计数单位，否则帧数相同的两段视频可能获得不同的合并权重。

对同一特征，设各回合的计数为 $n_i$、均值为 $\mu_i$、总体标准差为 $\sigma_i$。全局均值按计数加权，全局方差则同时包含两部分：各回合内部的方差，以及各回合均值偏离全局均值所产生的方差。给定这三项回合统计量，就可以直接合并得到全局结果（[compute_stats.py#L610](../../../lerobot/src/lerobot/datasets/compute_stats.py#L610)）：

$$
N=\sum_i n_i,\qquad
\mu=\frac{\sum_i n_i\mu_i}{N},\qquad
\sigma^2=\frac{\sum_i n_i\left[\sigma_i^2+(\mu_i-\mu)^2\right]}{N}.
$$

仍以两个抓取回合为例，若某个关节在前 90 帧恒为 0，后 60 帧恒为 1，则两个回合的标准差都为 0，合并后的均值为 0.4，方差为 0.24。这里的方差全部来自两个回合均值之间的差异，直接平均标准差会把这个关节误判为常量。

### 5.2 分位数的合并与重新估计

分位数的合并规则与均值、方差不同。对所有输入都含有的 `qXX`，合并函数在 `XX<=50` 时取各回合的最小值，超过 50 时取最大值。上例合并所得的 `q50` 为 0；交换两个回合的长度后，这一规则仍给出 0，而全部样本的中位数已变为 1。用分位数做 [[algorithms/training/normalization|归一化]] 前，应核查统计量来自全量扫描还是各回合分位数的合并。

从原始数值和像素估计整体分位数时，`compute_quantile_stats_for_dataset` 为每个特征维护一组跨回合共享的直方图。计算过程读取全部数值行，默认按回合对图像和视频抽帧，将图像整理为 `[N×H×W,C]` 后更新统计量，再将 `count` 设为实际读取的帧数（[augment_dataset_quantile_stats.py#L173](../../../lerobot/src/lerobot/scripts/augment_dataset_quantile_stats.py#L173)，[augment_dataset_quantile_stats.py#L120](../../../lerobot/src/lerobot/scripts/augment_dataset_quantile_stats.py#L120)）。

> [!NOTE] 本地核查与发布
> 仅在本地核查统计量时，读取 `compute_quantile_stats_for_dataset` 的返回值即可。外层 `augment_dataset_with_quantile_stats` 会将统计量写回数据集，随后推送到 Hub 并更新格式标签（[augment_dataset_quantile_stats.py#L251](../../../lerobot/src/lerobot/scripts/augment_dataset_quantile_stats.py#L251)）。

## 6. 中断恢复、数据编辑与格式兼容

### 6.1 回合提交的失败边界

`save_episode()` 依次更新任务表、帧表、视频和元数据，这些写入没有共同的回滚事务。例如，帧表行组写出后，第二路相机编码失败，此时新任务可能已经登记，`total_episodes` 却尚未增加。清空帧缓冲只适用于提交前放弃回合，无法撤销这些写入。部署录制策略因此在回合提交失败时停止录制（[sentry.py#L203](../../../lerobot/src/lerobot/rollout/strategies/sentry.py#L203)）。

录制脚本通过 `VideoEncodingManager` 管理退出过程。发生异常时，管理器会取消正在进行的实时编码，或在结束写入后清理未完成回合的临时图像。若进程被强制终止，退出逻辑可能没有执行，回合表的缓冲行和已写入帧表的行组便可能处于不同的持久化阶段（[video_utils.py#L1348](../../../lerobot/src/lerobot/datasets/video_utils.py#L1348)）。

> [!WARNING] 原地编辑与备份覆盖
> 原地删除回合或移除特征时，编辑命令会先删除同名 `_old` 目录，再移走原目录，因此 `_old` 只能保留一次编辑前的副本。原地重算统计量和重编码均要求显式授权覆盖。处理异常数据时，宜在独立副本上操作并将结果写入新目录（[lerobot_edit_dataset.py#L400](../../../lerobot/src/lerobot/scripts/lerobot_edit_dataset.py#L400)，[lerobot_edit_dataset.py#L711](../../../lerobot/src/lerobot/scripts/lerobot_edit_dataset.py#L711)，[lerobot_edit_dataset.py#L772](../../../lerobot/src/lerobot/scripts/lerobot_edit_dataset.py#L772)）。

### 6.2 可读范围、轨迹剪辑与索引重建

若能重现录制故障，可分别在 `LeRobotDataset.create` 和 `DatasetWriter.add_frame` 设置断点，先检查数据集的特征定义与初始计数，再观察单帧写入时的帧编号、任务与缓冲内容。若只保留了中断后的目录，则应从帧表、回合表与各路视频共同覆盖的范围入手，按以下顺序修复：

1. **确定可读范围。** 分别检查帧表和回合表能否读到文件尾部，比较 `info` 中的总量、帧表实际行数、末条回合的行区间和各路相机的帧数。文件缺少尾部时，优先从已关闭的完整文件、原始采集记录或备份重建。`resume` 要求已有元数据可读，并会沿当前记录继续编号。
2. **按回合剔除异常轨迹。** 元数据仍可正常打开时，`delete_episodes` 先建立旧回合编号到新编号的映射，再重写帧索引、视频时间窗和回合表中的记录。若一个 MP4 中的回合全部保留，可直接复制该文件；若只保留部分回合，则须按保留区间剪辑（[dataset_tools.py#L145](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L145)）。
3. **重建统计量。** 删除或拆分回合后，先从保留的回合统计量重新聚合。常规加载回合表时会去掉统计列，编辑工具按需从对应的物理文件读取这些列。若原统计量已损坏，可按特征类型分别重算数值统计量和视觉统计量（[io_utils.py#L213](../../../lerobot/src/lerobot/datasets/io_utils.py#L213)，[dataset_tools.py#L90](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L90)）。
4. **核查帧与视频的映射。** 在新目录的起始帧、每个文件切换处和最后一个回合的末帧，按第 1 节核查全局行区间、帧编号、查询时刻和视频帧数。抽取跨回合边界的动作窗，观察 [[architecture/data/reading|读取器如何填充并生成掩码]]。若 MP4 经过重编码，旧字节偏移已失效，须重建依赖原文件布局的流式索引。帧分数也须按新的 `index` 重新关联（详见 [[architecture/training/rewards|奖励与评分]]）。

> [!WARNING] 开放 GOP 的剪切边界
> 快速剪切要求区间两端分别落在文件末尾或可独立解码的关键帧边界。对每个边界，前面所有帧的显示时间都须早于边界，后面所有帧的显示时间都须大于或等于边界。开放 GOP 即使有关键帧标志也可能不满足这些条件，剪辑工具此时会转入重编码（[dataset_tools.py#L707](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L707)，[dataset_tools.py#L777](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L777)，[test_dataset_tools.py#L1269](../../../lerobot/tests/datasets/test_dataset_tools.py#L1269)）。

> [!NOTE] 全局重算的特征范围
> `recompute_stats` 遍历数据文件，按回合组装数值列，以旧值补齐本次计算缺失的统计量，再写入 `stats.json`。即使候选特征包含图像，构造 `episode_data` 的循环仍只收集 `numeric_keys`。修复视觉统计量需另行读取像素，全局重算也不会刷新原回合表中的所有 `stats/*` 列（[dataset_tools.py#L1856](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1856)）。

### 6.3 视频重编码与数据格式迁移

处理编码兼容问题时，`reencode_dataset` 按相机比较旧配置与对应的 RGB 或深度目标配置，跳过没有目标配置或配置相同的键。每个任务先写临时 MP4，再将其移至目标路径。所有任务结束后，编辑工具才刷新视频信息，并保留深度量化参数（[dataset_tools.py#L2201](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L2201)，[video_utils.py#L629](../../../lerobot/src/lerobot/datasets/video_utils.py#L629)，[dataset_tools.py#L2241](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L2241)）。

> [!WARNING] 重编码中断后的文件检查
> 中途失败时，同一路相机可能只有部分视频已替换，`info` 仍描述旧编码。由于 `update_video_info` 默认只探测每路相机的第一个文件，恢复时须逐文件核查实际编码配置，再与该路相机的元数据比对（[dataset_metadata.py#L748](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L748)）。

数据格式的版本检查默认拒绝主版本不同的数据集，遇到主版本相同但更新的格式时会发出告警。从 v2.1 迁移至 v3.0 时，迁移器先转换任务、合并帧文件，再逐路拼接视频并生成回合元数据。迁移过程中须核查各相机的回合数与编号，才能为同一回合建立正确的全局行区间与片内时间区间，单独修改版本号无法生成这些映射（[utils.py#L419](../../../lerobot/src/lerobot/datasets/utils.py#L419)，[convert_dataset_v21_to_v30.py#L517](../../../lerobot/src/lerobot/scripts/convert_dataset_v21_to_v30.py#L517)，[convert_dataset_v21_to_v30.py#L289](../../../lerobot/src/lerobot/scripts/convert_dataset_v21_to_v30.py#L289)）。
