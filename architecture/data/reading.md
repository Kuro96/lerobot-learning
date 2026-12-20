# 从一行索引读出多模态时间窗
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/data/streaming|下一章：流式训练]]

只选第 1 条轨迹，取 `dataset[0]`，为什么样本里的 `index` 却是 90？给动作和视频都传入 `[0.0]`，为什么动作多了一维，视频仍是三维？这两个现象来自不同层：第一个来自筛选后的行坐标，第二个来自解码后的维度处理。读懂这两处就能沿着数据往前追到 [[architecture/data/storage|v3 文件布局]]，往后追到 [[architecture/core/processors|处理器]] 收到的字典。

## 构造阶段先决定数据住在哪里

[LeRobotDataset 的普通构造函数](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L52)接收数据源、episode 范围、时间偏移、解码和变换选项。元数据比帧表先到：`LeRobotDatasetMetadata` 从已有目录读取 `info`、任务、episode 和统计，缺文件时解析 revision、下载 `meta/`。传入 `subfolder` 时，`root` 是仓库根，元数据和负载都要加同一个子目录前缀。构造函数在[这里](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L275)缩放深度统计，随后可把 `episode_filter` 谓词应用到候选 episode 行；没有命中的谓词会触发错误。

`meta.storage_format` 决定实例化哪套读取器。所有后端接受[相同的取样契约](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L50)：暴露选中的 episode、帧数、绝对到相对索引映射，按相对下标返回完整样本，允许批量优化。以下几条分支决定了磁盘与网络开销。

| 来源与模式 | 首次访问的主要工作 | 哪个对象负责后续取帧 |
|---|---|---|
| 默认 `lerobot`，本地或 Hub 快照 | 检查本地帧表与视频；不足时按选中轨迹下载所需文件 | `DatasetReader` |
| 默认布局，按 episode 流式训练 | 读元数据，建立每条轨迹的物理范围，按需取字节 | `StreamingLeRobotDataset` |
| `lance`，本地表或远端存储 | 解析存储位置，准备本地元数据，构造视频行映射 | `LanceDatasetReader` |
| 注册的其他 `storage_format` | 查找提供模块，交给其 `DATASET_READER` | 对应插件 |

默认格式在 map-style 模式下需要本地文件。若默认格式放在 HF Storage Bucket，训练工厂要求 [[architecture/data/streaming|流式读取]]；`lance` 则经自己的远程随机读取路径，工厂[拒绝把非默认格式传给流式读取器](../../../lerobot/src/lerobot/datasets/factory.py#L148)。`subfolder` 在此版本只支持默认布局。注册新后端时，[发现逻辑](../../../lerobot/src/lerobot/datasets/storage.py#L78)收集各插件声明，已注册的格式优先；同一新名字有多个不同模块时，[解析会列出冲突](../../../lerobot/src/lerobot/datasets/storage.py#L173)，可以显式指定提供者。读取器对象需要可序列化，工作进程才能自行打开连接。

### 一次缓存检查究竟保证什么

[try_load](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L175) 按元数据生成帧表 schema；[load_nested_dataset](../../../lerobot/src/lerobot/datasets/io_utils.py#L64) 排序 `data/*/*.parquet`，将 `episode_index in selected` 作为谓词读入。读取器还会检查一个实际文件的 schema 中是否存在元数据遗漏的结构化语言列。漏报会在加载时抛错；修改标注后应同步 [[architecture/data/language|语言特征声明]]。

[缓存充足性](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L252)要求帧表非空、覆盖所需 episode 编号，且每个引用的视频路径存在。这个检查的粒度是 episode 编号和文件存在性：若一份文件少了末尾几行但仍包含各个编号，问题可能到时间窗查询时才暴露。缓存不足或要求强制同步时，[下载路径](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L769)去重所选轨迹的帧文件和视频文件，忽略 `scores/`。因多条轨迹共享文件，只选一条也可能下载同文件的其余内容。缺省 `root` 会进入按 revision 解析的快照，指定 `root` 则写入本地目录并同步阅读器的根路径。

`download_videos=False` 控制下载过滤器。若打算只分析动作，可用 [select_columns 或 get_raw_item](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L637) 读取底层帧表；普通取样仍会按声明的 `video_keys` 解码，缺少 MP4 时会失败。`get_raw_item` 省去时间窗、外部视频和用户图像变换，仍经过帧表已有的类型转换。`hf_dataset` 是[默认读取器特有的属性](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L506)，要通用地支持其他后端，应从完整样本接口入手。

## 三种行编号，一次时间窗展开

沿用两条长度为 90、60 的轨迹，帧率为 30 Hz。指定 `episodes=[1]` 后，读取器用筛出的 `index` 列建立[绝对行到相对位置的字典](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L197)。筛选视图第 0 行指向全局行 90；视图第 58 行指向 148；其轨迹内序号也为 58。若再加入另一条较早的轨迹，视图位置会变，原始 `index` 和 `frame_index` 保持不变。

| 名称 | 示例 | 在哪里用 |
|---|---:|---|
| `idx`，相对行下标 | 58 | `__getitem__` 的参数，指向当前加载视图 |
| `index`，数据集绝对行 | 148 | 在 episode 的全局半开区间里求时间窗，与逐帧评分对齐 |
| `frame_index`，轨迹内序号 | 58 | 定位当前轨迹的局部进度 |
| `episode_index` | 1 | 查 episode 表、媒体偏移和任务背景 |

[resolve_episode_indices](../../../lerobot/src/lerobot/datasets/utils.py#L113) 对越界编号告警后忽略，排除列表再从候选中剔除。它保留候选列表顺序；后续帧表使用集合成员谓词，实际行序来自存储顺序。给 `[3,1,3]` 不能实现“先读 3，再读 1，再重复 3”。需要重复曝光时，改变 [[algorithms/training/sampling|采样分布]]。

### 从策略声明回到数据集键

训练链路先调用 [resolve_delta_timestamps](../../../lerobot/src/lerobot/datasets/factory.py#L64)。它遍历磁盘上的键 $k$，用 `rename_map` 得到策略看到的名字，决定该取哪些帧。动作、奖励使用各自的 `*_delta_indices`，图像与状态可以分别覆盖公共的 `observation_delta_indices`。结果字典仍用原始键 $k$，每个整数偏移 $d$ 被写成秒数 $d/f$。若策略显式请求多帧图像但没有一个键在重命名后符合图像前缀，工厂会报错。

人工传入 `delta_timestamps` 时，读取器[先验证再取整](../../../lerobot/src/lerobot/datasets/feature_utils.py#L215)。给定秒数 $\delta$ 和容差 $\epsilon$：

$$
d=\operatorname{round}(\delta f),\qquad
\frac{|\delta f-d|}{f}\leq\epsilon.
$$

30 Hz 时，0.1 秒正好对应 3 帧；0.05 秒介于两帧之间，与最近帧差约 0.0167 秒，超过普通构造默认的 $10^{-4}$ 秒。这里检查的是时间偏移能否落到帧网格上。解码时还有一次独立检查，会拿真实视频展示时刻与请求时刻比对。

### 先记录越界，再裁剪索引

锚点绝对行为 $i$，所属轨迹区间 $[a,b)$。对每个键 $k$ 的第 $j$ 项，[delta_window](../../../lerobot/src/lerobot/datasets/utils.py#L152) 同时生成行号和布尔掩码：

$$
r_{kj}=i+d_{kj},\qquad
m_{kj}=\mathbf 1[r_{kj}<a\ \lor\ r_{kj}\ge b],\qquad
q_{kj}=\min(b-1,\max(a,r_{kj})).
$$

以 $i=148$、$[a,b)=[90,150)$ 为例，状态宽度 6，动作宽度 7。front 视频在文件的第 3 秒开始。

| 键 | 帧偏移 | 查询绝对行 | `pad.time.<键>` | 单样本形状 |
|---|---|---|---|---|
| `observation.state` | `[-2,0]` | `[146,148]` | `[F,F]` | `[2,6]` |
| `action` | `[0,1,2,3]` | `[148,149,149,149]` | `[F,F,T,T]` | `[4,7]` |
| `observation.images.front` | `[-1,0]` | `[147,148]` | `[F,F]` | `[2,3,H,W]` |

动作查询经 `_to_relative` 变成 `[58,59,59,59]`。后三个数值来自同一行，只有第一份是真实目标。掩码的前缀是 [PAD_TIME](../../../lerobot/src/lerobot/utils/constants.py#L37)，`True` 标记补出来的位置。若按重复值判断填充，会误删机器人真实的静止段。损失如何利用掩码由策略决定，可对照 [[algorithms/imitation/act|ACT 的动作块]]。

视频查询先从行 147、148 的 `timestamp` 列读出 $57/30$、$58/30$，再加上 front 的起点，得到 $4.9$ 和约 $4.93333$ 秒。这里使用的是实际存储的时间列。外部导入的轨迹若有非均匀时间戳，行偏移依然按帧计算，视频会按这些行的实存时间进行匹配。

## 一批样本只读哪些列

```mermaid
flowchart TD
    A[一批相对行] --> B[一次获取锚点行]
    B --> C[按轨迹边界算各键行号和掩码]
    C --> D[非视频键按列对行去重]
    C --> E[按行去重查询 timestamp]
    D --> F[按原次序堆叠数值或内嵌图像]
    E --> G[各相机加片内起点]
    G --> H[逐样本解码 各相机可并行]
    F --> I[合并字典]
    H --> I
    I --> J[RGB 变换 深度单位转换 任务查表]
```

[整数访问](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L465)直接复用 `get_items([idx])[0]`。上层 `__getitems__` 会把一批下标一起转发，切片却[逐项调用整数接口](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L629)。要分析实际批量读取性能，应追到 `get_items` 的批大小。

[批量执行](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L504)先取所有基础行；对时间窗新增的非视频行，[按键分别去重](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L403)，读单列后按每项的原始顺序和重复次数还原。例如锚点 147 和 148 的四步动作窗共 8 个位置，裁剪后只需要额外查动作列的 147、148、149 三行。若基础行中有三台内嵌相机，读动作列时可以避开再次解码这三台相机。[列视图缓存](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L336)绑定底层数据对象及其变换；换掉变换会使缓存失效。[对应案例](../../../lerobot/tests/datasets/test_dataset_reader.py#L651)检查了实际送给变换的列。

视频时间戳的[批量查询同样去重](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L365)，没有时间窗的相机直接取锚点时间。默认读取器接下来逐样本解码，同一样本的多路相机用线程池并行。代码在 [_query_videos](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L430) 明确提醒：启用多进程数据加载时，又在主进程对同一视频读取路径取样存在段错误风险。排查解码异常时，可以独立进程单独重放相同行号。

还有一个容易漏掉的维度差异：非视频键的显式窗口用 `stack`，长度 1 也保留时间轴；视频键在[解码后调用 `squeeze(0)`](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L448)。因此同为 `[0]`，动作是 `[1,D]`，视频是 `[C,H,W]`，其掩码仍是 `[1]`。同一相机从内嵌图像换为视频时，尤其要检查单帧窗口的批次形状。

## 视频的第二次时间检查

`decode_video_frames` [按后端和模态分派](../../../lerobot/src/lerobot/datasets/video_utils.py#L148)。RGB 视频有两条主要路径。

- [PyAV 路径](../../../lerobot/src/lerobot/datasets/video_utils.py#L222)把最早查询时刻除以 `stream.time_base`、取整后再减一个时间基刻度，向前寻找关键帧，顺序解码到覆盖最晚请求。每帧以 `pts * time_base` 得到展示时刻；没有 PTS 的帧跳过。对各查询找到距离最近的展示帧，按请求顺序重排。两端相隔很远的稀疏窗口仍可能解码中间的大量画面。
- [TorchCodec 路径](../../../lerobot/src/lerobot/datasets/video_utils.py#L440)按 `round(ts * average_fps)` 直接构造帧号，读取后比较返回的 `pts_seconds` 与查询值。可变帧率、非零起点或错误拼接偏移都可能使平均帧率推算偏离真实时间。按文件路径维护的 [VideoDecoderCache](../../../lerobot/src/lerobot/datasets/video_utils.py#L355) 同时持有解码器和文件句柄，最近使用的移到队尾，淘汰时关闭句柄。默认上限 100，可由[环境变量](../../../lerobot/src/lerobot/datasets/video_utils.py#L292)调整；默认布局的普通构造函数[拒收 `video_decoder_cache_size`](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L345)。

两者都按 `distance <= tolerance_s` 接受，超出时抛出 `FrameTimestampError`。例如帧表在第 2 条轨迹开始突然出现固定 3 秒偏差，先核对该相机的 `from_timestamp`；误差随轨迹内帧号线性增长，则先对比帧表 `fps`、视频实际 PTS 间隔和导入时的时间单位。两种问题用同一套大容差都会掩盖错配。

普通构造默认把 RGB 视频转为 `[0,1]` 的浮点数；[训练工厂](../../../lerobot/src/lerobot/datasets/factory.py#L161)直接传 `return_uint8=True`，预处理时[将仍为 `uint8` 的相机列转成 `float32` 并除以 255](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L164)。内嵌 RGB 图像走 [pil_to_chw_tensor](../../../lerobot/src/lerobot/datasets/io_utils.py#L256)，常规 8 位图像已转到浮点范围。检查批次时应按特征看实际 dtype 和数值范围。启用 `use_imagenet_stats` 时，工厂还会[覆盖非深度相机的对应统计](../../../lerobot/src/lerobot/datasets/factory.py#L219)。

## 深度：先恢复物理量，再谈归一化

深度语义由[特征标记](../../../lerobot/src/lerobot/configs/video.py#L323)判定，标准位置是 `info.is_depth_map`，兼容旧的 `video.is_depth_map`。内嵌 `uint16` 图像直接转成 `[1,H,W]` 浮点张量以保留原始量级；若有 `depth_unit`，读取器按所选单位乘或除 1000。RGB 增强跳过深度键。涉及同步几何变换时，应检查处理器是否对齐了同一场景中的彩色与深度空间坐标。

深度视频通过 PyAV 取 `gray12le` 平面，再用记录的编码配置反量化。[默认参数](../../../lerobot/src/lerobot/configs/video.py#L59)为 $a=0.01$ 米、$b=10$ 米、平移量 $s=3.5$ 米、最大码值 $Q=4095$。自动单位推断把浮点输入当米，其余当毫米。以下统一用米写出[编码](../../../lerobot/src/lerobot/datasets/depth_utils.py#L124)与[解码](../../../lerobot/src/lerobot/datasets/depth_utils.py#L207)：

$$
R=\log\frac{b+s}{a+s},\qquad
q=\operatorname{clip}_{[0,Q]}\left(\operatorname{round}
\left[\frac Q R\log\frac{z+s}{a+s}\right]\right),\qquad
\hat z=(a+s)e^{qR/Q}-s.
$$

相邻码值间距约为 $(z+s)R/Q$，在 1 米处约 1.48 毫米，在 8 米处约 3.78 毫米。关闭 `use_log` 后用线性插值，步长为 $(b-a)/Q$，约 2.44 毫米。若原始传感器把 0 用作缺测标记，按默认对数范围编码会饱和到码值 0，再解回约 10 毫米。即使视频编码器无损保存了码值，这次量化仍然丢失了缺测语义；应在进入该变换前保留有效性信息。

`depth_output_unit="mm"` 的张量路径把恢复的米数乘 1000 后取整，返回浮点张量；`"m"` 保留浮点米数。元数据对象也会[在内存里缩放除 `count` 以外的深度统计](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L443)。若缺少记录单位，内嵌深度与统计会跳过换算，而视频仍按编码参数和所请求单位反量化。此时应核查原始采集的单位再补元数据，否则可能出现帧以米表示、统计仍以毫米表示的偏差。[帧和统计一起换单位的案例](../../../lerobot/tests/datasets/test_depth.py#L301)提供了核查位置。

## Lance 怎样用一个批次摊薄远程开销

`frames` 表存帧列，`videos` 表一行描述一份 MP4 和相应 blob。远端还要从 `meta` 表[本地化元数据](../../../lerobot/src/lerobot/datasets/lance_utils.py#L310)。缓存路径区分源、revision 和影响路由的存储选项。[初始化](../../../lerobot/src/lerobot/datasets/lance_backend.py#L231)拒绝内嵌 `image`；只要声明了视频就检查 TorchCodec 可用性，即便后面深度解码另走 PyAV。所有 episode 必须连续覆盖 `[0,total_frames)`，`frames` 行数也要一致。读者依赖表的物理行位置对应绝对 `index`；仅核对总行数发现不了乱序导入。

在百万帧的稀疏筛选视图上，逐帧索引字典可能很大。Lance 的 [子集映射](../../../lerobot/src/lerobot/datasets/lance_backend.py#L125)只保存入选区间及累计长度。假设选中 `[90,150)` 与 `[350,390)`，累计终点为 `[60,100]`。视图第 64 行搜索到第二段，算出 $350+(64-60)=354$。反向查询 200 会落在段间空隙而失败。索引空间随选中轨迹数增长，每次查找做二分。

帧列在两套布局中的拼写也要转换。[to_lance_column](../../../lerobot/src/lerobot/datasets/lance_utils.py#L274) 把点换成下划线，例如 `observation.state` 读取 `observation_state`。转换前应排查同名冲突：若源表同时有这两个键，它们会映射到同一列。[读回时](../../../lerobot/src/lerobot/datasets/lance_backend.py#L525)按原始键组装数组，数值高阶特征在构建样本时按记录的形状重排，语言行中的字符串工具调用则解析回结构化对象。

[构造时](../../../lerobot/src/lerobot/datasets/lance_backend.py#L319)一次扫描视频表的三元组 `(video_key,chunk_index,file_index)` 得到物理行 ID，核对所有引用。每个工作进程在[首次取样](../../../lerobot/src/lerobot/datasets/lance_backend.py#L363)建立自己的帧表连接，视频任务另有一个预取线程和最多 16 个解码线程。对象序列化时清除已打开的连接、线程池和解码缓存，保留映射。

一个批次经过四步：

1. [规划每项的行与掩码](../../../lerobot/src/lerobot/datasets/lance_backend.py#L472)，合并出所有唯一帧行。对每路视频，用 `round(from_timestamp*fps) - episode_start` 将窗口粗略平移到文件帧号，深度起点再提前一帧。
2. [并行读取帧列和准备视频范围](../../../lerobot/src/lerobot/datasets/lance_backend.py#L430)。新文件先取文件头探测区、`moov`、首关键帧附近数据。索引列记录 `file_size`、`moov_offset`、`moov_size`、`kf_indices` 和 `kf_positions`。对帧窗 `[first,last]`，[向左找不晚于 first 的关键帧，向右找晚于 last 的关键帧](../../../lerobot/src/lerobot/datasets/lance_backend.py#L904)，加读余量后合并范围。若关键帧为 0、12、24、36，请求 13 到 25，预取从 12 的文件位置读至 36 的文件位置再留余量。
3. [稀疏 blob 源](../../../lerobot/src/lerobot/datasets/lance_utils.py#L184)向解码器提供带位置的读取；若出现未预取范围，按需从当前位置读到下一块缓存之前。每个 worker 的解码 LRU 默认按 256 个条目和 2 GiB 已缓冲字节控制，淘汰时[至少留一个条目](../../../lerobot/src/lerobot/datasets/lance_utils.py#L229)。这项预算只计入登记的缓存字节，解码输出和批次张量另占内存。
4. 拿到真实 `timestamp` 后按文件分组。RGB 的单个请求直接解码；同文件多请求[对重叠帧去重，分块解码并按原位置还原](../../../lerobot/src/lerobot/datasets/lance_backend.py#L590)，逐请求检查 PTS。多请求分块同时参考 64 帧、64 MiB 和输出 dtype；假设 `640×480×3`，同时估算 1 字节原图和 4 字节浮点值，则每帧约 4.39 MiB，单块上限缩到 14 帧。深度按[相近时间范围合并](../../../lerobot/src/lerobot/datasets/lance_backend.py#L795)，还会限制解码跨度。可对照[交叠窗口案例](../../../lerobot/tests/datasets/test_lance_backend.py#L300)与[分块还原后 PTS 错位案例](../../../lerobot/tests/datasets/test_lance_backend.py#L363)。

## 跨集取样时哪一个 `index` 才唯一

`MultiLeRobotDataset` 可以在 Python 中把若干子集看成连续行空间。它[分别建立子读取器并求特征键交集](../../../lerobot/src/lerobot/datasets/multi_dataset.py#L60)，汇总各自的统计；[取样时](../../../lerobot/src/lerobot/datasets/multi_dataset.py#L199)按子集累计长度定位，减去前面的帧数再访问子集，补上 `dataset_index` 并移除禁用键。假设 A 选中 60 帧、B 选中 40 帧，外部下标 62 访问 B 的视图第 2 行。若 B 从绝对行 350 开始，样本 `index` 为 352，可靠的来源坐标是 `(dataset_index=1,index=352)`。

交集只按名字算，`fps` 属性也直接取首个子集。两个 `action` 键可能分别是 6 维关节增量与 7 维绝对位姿；即使形状碰巧相同，轴顺序、单位、控制含义也需要逐项对齐。训练工厂的 `repo_id` 列表分支[在构造此类之前就抛出 `NotImplementedError`](../../../lerobot/src/lerobot/datasets/factory.py#L205)。要决定如何真正合库、如何从多个来源选轨迹，以及哪些配置能接入训练，下一章看 [[architecture/data/mixtures|跨集与 recipe]]。
