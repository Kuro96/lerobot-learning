# 多模态时间窗：帧索引、批量读取与视频对齐

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/data/index|数据与标注卷]] · [[architecture/data/storage|上一章：数据集 v3 存储]] · [[architecture/data/streaming|下一章：流式训练]]

LeRobot 0.7.2 的索引式读取（map-style）以 `LeRobotDataset` 为入口，围绕采样器指定的锚点帧组织状态、动作和图像的多模态时间窗（[lerobot_dataset.py#L52](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L52)）。读取器依据 [[architecture/data/storage|v3 文件布局]] 中的回合边界确定各列的查询范围，再结合帧表时间戳与各路视频的片段起点定位图像。下游 [[architecture/core/processors|处理器]] 接收的样本字典包含各模态的取值，以及为显式时间窗生成的补齐掩码。

## 1. 取样接口与读取器装配

普通构造函数接收数据源、回合（episode）范围、时间偏移、视频解码选项和图像变换。各索引式后端遵循同一取样契约：读取器提供入选回合、可见帧数以及绝对行号到相对下标的映射，按相对下标返回完整样本。批量接口允许后端合并多个样本的读取请求，再按请求顺序返回各个样本（[dataset_reader.py#L50](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L50)）。

装配时先加载元数据，再打开帧表。`LeRobotDatasetMetadata` 从已有目录读取 `info`、任务表、回合表和统计量；缺少文件时，先解析仓库版本（`revision`），再下载 `meta/`。构造函数按输出单位缩放深度统计量，随后将可选的 `episode_filter` 谓词应用于候选回合。存储格式 `meta.storage_format` 与读取模式共同决定后续的取帧路径（[lerobot_dataset.py#L275](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L275)）。

| 来源与模式 | 首次访问的主要工作 | 后续取帧的责任方 |
|---|---|---|
| 默认 `lerobot`，本地或 Hub 快照 | 检查本地帧表与视频；不足时按选中轨迹下载所需文件 | `DatasetReader` |
| 默认布局，按 episode 流式训练 | 读元数据，建立每条轨迹的物理范围，按需取字节 | `StreamingLeRobotDataset` |
| `lance`，本地表或远端存储 | 解析存储位置，准备本地元数据，构造视频行映射 | `LanceDatasetReader` |
| 注册的其他 `storage_format` | 查找提供模块，交给其 `DATASET_READER` | 对应插件 |

插件发现机制汇总各模块声明的存储格式，优先使用已注册的格式。若多个模块为同一个新格式提供读取器，解析器会列出冲突的模块，调用方可显式指定提供者。为支持多进程加载，插件的读取器对象必须可序列化，以便各工作进程自行建立存储连接（[storage.py#L78](../../../lerobot/src/lerobot/datasets/storage.py#L78)，[storage.py#L173](../../../lerobot/src/lerobot/datasets/storage.py#L173)）。

> [!NOTE] 存储位置与读取模式的约束
> 默认布局的索引式读取依赖本地文件。数据位于 HF Storage Bucket 时，训练工厂要求默认布局使用 [[architecture/data/streaming|流式读取]]。Lance 自行实现远程随机访问，训练工厂会拒绝将 Lance 等非默认格式传给流式读取器（[factory.py#L148](../../../lerobot/src/lerobot/datasets/factory.py#L148)）。
>
> LeRobot 0.7.2 仅在默认布局下支持 `subfolder`。指定该参数后，`root` 仍指向仓库根目录。读取器定位 `meta/` 中的元数据、帧表和视频文件时，都须在相对于仓库根目录的路径前加上同一个子目录前缀。

## 2. 默认布局的本地缓存与索引坐标

### 2.1 帧表加载与文件下载

默认读取器在 `try_load` 中按元数据生成帧表的字段定义（schema）。加载函数 `load_nested_dataset` 先对 `data/*/*.parquet` 文件排序，再以 `episode_index in selected` 为筛选条件读取入选回合的行。因此，回合列表决定哪些行可见，帧表的存储顺序决定这些行在当前视图中的排列（[dataset_reader.py#L175](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L175)，[io_utils.py#L64](../../../lerobot/src/lerobot/datasets/io_utils.py#L64)）。

缓存可用的条件是帧表非空、覆盖全部所需回合编号，且每个引用的视频文件都存在。缓存不足或要求强制同步时，下载器按选中回合汇总帧表与视频文件，去重后下载，忽略 `scores/`。由于多个回合可以共享同一文件，即使只选一个回合，也可能下载文件内其他回合的数据（[dataset_reader.py#L252](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L252)，[lerobot_dataset.py#L769](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L769)）。

下载位置由 `root` 决定：省略时使用按 `revision` 解析的仓库快照，显式指定时写入本地目录，并将读取器的根路径同步到该目录。下载完成后，可通过默认读取器特有的 `hf_dataset` 属性访问底层帧表。需要兼容其他存储后端的调用方应使用完整样本接口（[lerobot_dataset.py#L506](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L506)）。

> [!WARNING] 缓存检查的粒度与语言列声明
> 若帧表文件缺少末尾几行，却仍包含所有入选回合的编号，缓存检查可能通过，直到查询回合末尾的时间窗时才暴露缺行。加载时，读取器还会核查一个实际文件的 schema；若其中包含元数据漏报的结构化语言列，加载会直接报错。修改标注后应同步更新 [[architecture/data/language|语言特征声明]]。

> [!NOTE] 仅分析动作列时的读取接口
> `download_videos=False` 只控制下载过滤器。普通取样仍按 `video_keys` 解码，缺少对应 MP4 时会失败。仅分析动作时，可用 `select_columns` 或 `get_raw_item` 访问底层帧表。后者保留帧表已有的类型转换，跳过时间窗展开、外部视频解码和用户图像变换（[lerobot_dataset.py#L637](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L637)）。

### 2.2 筛选视图、绝对行号与回合内序号

设回合 0 和回合 1 分别含 90 帧和 60 帧，帧率均为 30 Hz。指定 `episodes=[1]` 后，默认读取器根据筛选结果的 `index` 列建立从绝对行号到相对下标的字典。此时 `dataset[0]` 返回的 `index` 为 90，视图第 58 行对应绝对行 148。若将回合 0 重新纳入视图，同一帧的相对下标随之改变，原始 `index` 和 `frame_index` 保持不变（[dataset_reader.py#L197](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L197)）。

| 名称 | 示例 | 坐标含义与用途 |
|---|---:|---|
| `idx`，相对行下标 | 58 | `__getitem__` 的参数，指向当前加载视图 |
| `index`，数据集绝对行 | 148 | 在 episode 的全局半开区间里求时间窗，与逐帧评分对齐 |
| `frame_index`，轨迹内序号 | 58 | 定位当前轨迹的局部进度 |
| `episode_index` | 1 | 查 episode 表、媒体偏移和任务背景 |

> [!NOTE] 回合筛选与重复采样
> `resolve_episode_indices` 对越界编号告警后予以忽略，再移除排除列表中的回合。若 `episode_filter` 未选中任何候选回合，构造函数会报错。编号解析保留候选顺序，但帧表按集合成员关系筛选，因此传入 `[3,1,3]` 无法按指定顺序读取回合 3、1 并重复回合 3。若要提高某些回合的出现频率，应调整 [[algorithms/training/sampling|采样分布]]（[utils.py#L113](../../../lerobot/src/lerobot/datasets/utils.py#L113)）。

## 3. 时间偏移与回合边界

### 3.1 策略声明与帧率换算

训练工厂通过 `resolve_delta_timestamps` 遍历数据集的原始键 $k$，按 `rename_map` 得到策略使用的键名，据此选择时间偏移。动作与奖励各用自己的 `*_delta_indices`，图像与状态可分别覆盖公共的 `observation_delta_indices`。设数据集帧率为 $f$，工厂将每个整数帧偏移 $d$ 换算为 $d/f$ 秒，仍以原始键 $k$ 向读取器请求相应的列（[factory.py#L64](../../../lerobot/src/lerobot/datasets/factory.py#L64)）。

直接传入 `delta_timestamps` 时，调用方以秒为单位指定偏移。读取器先校验每个偏移能否在给定容差内对应到整数帧，再将通过校验的偏移转换为帧数。设请求的时间偏移为 $\delta$，允许的时间误差为 $\epsilon$，则最近的整数帧偏移及其接受条件为（[feature_utils.py#L215](../../../lerobot/src/lerobot/datasets/feature_utils.py#L215)）：

$$
d=\operatorname{round}(\delta f),\qquad
\frac{|\delta f-d|}{f}\leq\epsilon.
$$

> [!WARNING] 图像键匹配与时间偏移校验
> 若策略显式请求多帧图像，重命名后却没有任何键符合图像前缀，工厂会报错。键名匹配后还须检查偏移：在 30 Hz 下，0.1 秒恰好对应 3 帧，0.05 秒则落在两帧之间，与最近帧相差约 0.0167 秒，超过普通构造函数默认的 $10^{-4}$ 秒容差。此处校验的是帧率与偏移的关系，视频解码时还会独立校验实际展示时刻。

### 3.2 查询行与时间补齐掩码

设锚点的绝对行号为 $i$，所属回合在帧表中占据半开区间 $[a,b)$。对键 $k$ 的第 $j$ 个偏移，`delta_window` 先计算原始请求行 $r_{kj}$，据此记录越界标志 $m_{kj}$，再把请求限制在该回合的首帧与末帧之间，得到实际查询行 $q_{kj}$（[utils.py#L152](../../../lerobot/src/lerobot/datasets/utils.py#L152)）：

$$
r_{kj}=i+d_{kj},\qquad
m_{kj}=\mathbf 1[r_{kj}<a\ \lor\ r_{kj}\ge b],\qquad
q_{kj}=\min(b-1,\max(a,r_{kj})).
$$

沿用上一节的筛选视图，取 $i=148$、$[a,b)=[90,150)$，设状态维度为 6、动作维度为 7，前置相机 `front` 的本回合视频从文件第 3 秒开始。各键可以请求不同长度的时间窗。掩码键的前缀由 `PAD_TIME` 定义，表中 `F` 表示原始请求在回合内，`T` 表示用边界帧补齐（[constants.py#L37](../../../lerobot/src/lerobot/utils/constants.py#L37)）。

| 键 | 帧偏移 | 查询绝对行 | `pad.time.<键>` | 单样本形状 |
|---|---|---|---|---|
| `observation.state` | `[-2,0]` | `[146,148]` | `[F,F]` | `[2,6]` |
| `action` | `[0,1,2,3]` | `[148,149,149,149]` | `[F,F,T,T]` | `[4,7]` |
| `observation.images.front` | `[-1,0]` | `[147,148]` | `[F,F]` | `[2,3,H,W]` |

动作窗的原始请求为 `[148,149,150,151]`，其中后两行已超出回合末尾。裁剪后的绝对行经 `_to_relative` 转为 `[58,59,59,59]`。后三项虽然都读取视图第 59 行，但只有首次出现的那一项对应真实的末帧动作，其余两项的 `pad.time.action` 均为 `True`。策略据此决定哪些时间步参与损失计算（详见 [[algorithms/imitation/act|ACT 的动作块]]）。

视频帧的定位还需要从回合内时间换算到文件内时间。读取器从绝对行 147 和 148 的 `timestamp` 列分别取得 $57/30$ 秒和 $58/30$ 秒，加上 `front` 的片段起点 3 秒，得到文件内的两个查询时刻：$4.9$ 秒和约 $4.93333$ 秒。

> [!NOTE] 静止动作与非均匀时间戳
> 机器人静止时，相邻的真实动作也可能完全相同，按数值是否重复判断补齐会误删静止段。外部导入的回合若含非均匀时间戳，读取器仍按帧偏移选择行，再按这些行实际存储的时间匹配视频。此时相同的行间距可以对应不同的物理时长。

## 4. 默认读取器的批量取样流程

整数访问与批量访问共用 `get_items`。读取器以 `get_items([idx])[0]` 实现单行取样，上层 `__getitems__` 则一次转发整批下标。切片会逐项调用整数接口，因此评估批量读取性能时，应核查每次传入 `get_items` 的实际批大小（[dataset_reader.py#L465](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L465)，[lerobot_dataset.py#L629](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L629)）。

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

读取器一次取得整批锚点行，再按特征键分别汇总时间窗所需的非视频行号。每列只查询去重后的行，随后按各样本的原始顺序和重复次数堆叠结果。例如，锚点 147 和 148 的四步动作窗共有 8 个位置，按回合边界裁剪后，额外的动作列查询只涉及 147、148、149 三行（[dataset_reader.py#L504](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L504)，[dataset_reader.py#L403](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L403)）。

按列查询还限定了图像解码的范围。若锚点行包含三路内嵌相机图像，读取动作窗时只需将动作列送入变换函数，从而避免再次解码三路图像。读取器缓存的列视图同时绑定底层数据对象及其变换，更换变换后原缓存失效。相应的测试用例核查了变换函数实际收到的列（[dataset_reader.py#L336](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L336)，[test_dataset_reader.py#L651](../../../lerobot/tests/datasets/test_dataset_reader.py#L651)）。

视频查询同样按行号去重，整批读取 `timestamp` 列；未指定时间窗的相机直接使用锚点时间。默认读取器为每路相机的查询时刻加上相应的片段起点，随后逐样本解码，同一样本的多路视频由线程池并行处理。视频帧与帧表字段合并为样本字典后，读取器再执行 RGB 变换、深度单位换算和任务查表（[dataset_reader.py#L365](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L365)）。

> [!WARNING] 多进程加载期间的视频访问
> 启用多进程数据加载后，若主进程也通过同一视频读取路径取样，`_query_videos` 可能触发段错误。排查时可记录出错样本的行号和相机键，在独立进程中重放相同行号，将解码本身的错误与并发访问引起的故障区分开来（[dataset_reader.py#L430](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L430)）。

> [!NOTE] 显式单帧时间窗的形状
> 动作和视频都请求 `[0.0]` 秒时，帧偏移均为 `[0]`。非视频键通过 `stack` 保留长度为 1 的时间轴，动作形状为 `[1,D]`；视频解码后调用 `squeeze(0)`，图像形状为 `[C,H,W]`，对应掩码仍为 `[1]`。同一相机由内嵌图像改为视频时，应核查单帧窗口的批次形状（[dataset_reader.py#L448](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L448)）。

## 5. 视频时间戳校验与 RGB 数值范围

读取器算出文件内的查询时刻后，`decode_video_frames` 按模态和解码后端分派请求。两条 RGB 路径采用不同的帧定位方法，但都用视频帧的展示时间戳（PTS）校验结果。实际展示时刻与请求时刻之间的绝对误差须满足 `distance <= tolerance_s`，超出容差时抛出 `FrameTimestampError`（[video_utils.py#L148](../../../lerobot/src/lerobot/datasets/video_utils.py#L148)）。

| RGB 解码后端 | 帧定位与返回顺序 | 性能或时间误差来源 | 源码 |
|---|---|---|---|
| PyAV | 将最早查询时刻除以 `stream.time_base`，取整后减一个时间基刻度，回溯至关键帧，再顺序解码至覆盖最晚请求。跳过缺少 PTS 的帧，以 `pts * time_base` 计算展示时刻，为每个请求选取最近帧并按请求顺序返回 | 稀疏窗口的首尾相距较远时，仍需解码中间的大量帧 | [video_utils.py#L222](../../../lerobot/src/lerobot/datasets/video_utils.py#L222) |
| TorchCodec | 以 `round(ts * average_fps)` 估算帧号，按帧号读取后，逐项比较返回的 `pts_seconds` 与请求时刻 | 可变帧率、非零起点或错误的拼接偏移均可能使估算帧号偏离目标时刻 | [video_utils.py#L440](../../../lerobot/src/lerobot/datasets/video_utils.py#L440) |

> [!NOTE] TorchCodec 解码缓存的配置入口
> `VideoDecoderCache` 按文件路径缓存解码器和文件句柄。每次访问都会将相应条目移至队尾，淘汰条目时同时关闭文件句柄。缓存默认最多保留 100 个条目，上限由环境变量调节。默认布局的普通构造函数会拒绝 `video_decoder_cache_size` 参数（[video_utils.py#L355](../../../lerobot/src/lerobot/datasets/video_utils.py#L355)，[video_utils.py#L292](../../../lerobot/src/lerobot/datasets/video_utils.py#L292)，[lerobot_dataset.py#L345](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L345)）。

> [!WARNING] 固定时间偏差与累积误差
> 若从第 2 条轨迹开始，视频展示时刻与帧表换算出的查询时刻突然出现 3 秒的固定偏差，先核对该相机的 `from_timestamp`。若误差随回合内帧号线性增长，则应比对帧表的 `fps`、视频实际 PTS 间隔与导入时的时间单位。直接放宽容差可能使这两类错配都通过校验。

RGB 图像转为浮点数的时机随读取路径而异。普通构造函数默认将 RGB 视频帧转换为 `[0,1]` 范围的浮点数；训练工厂传入 `return_uint8=True`，由训练预处理步骤将仍为 `uint8` 的相机列转为 `float32` 并除以 255。已经转为浮点数的图像保留原有尺度（[factory.py#L161](../../../lerobot/src/lerobot/datasets/factory.py#L161)，[lerobot_train.py#L164](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L164)）。

内嵌 RGB 图像在读取帧表时经过 `pil_to_chw_tensor`，常规 8 位图像在此阶段就已转换为浮点数。启用 `use_imagenet_stats` 后，工厂还会覆盖非深度相机的对应统计量。因此，核查同一批次中各路图像的尺度时，应逐个特征检查实际数据类型、数值范围和所用统计量（[io_utils.py#L256](../../../lerobot/src/lerobot/datasets/io_utils.py#L256)，[factory.py#L219](../../../lerobot/src/lerobot/datasets/factory.py#L219)）。

## 6. 深度图的量化与单位换算

读取器根据 `info.is_depth_map` 识别深度特征，并兼容旧字段 `video.is_depth_map`。内嵌的 `uint16` 深度图直接转换为 `[1,H,W]` 浮点张量，保留原始数值量级。若特征声明了 `depth_unit`，读取器再按目标单位将数值乘以或除以 1000，完成米与毫米之间的换算（[video.py#L323](../../../lerobot/src/lerobot/configs/video.py#L323)）。

深度视频的解码分为两步：PyAV 先读出 `gray12le` 平面的码值，再按记录的编码参数反量化。编码时若自动推断单位，浮点输入按米解释，其余输入按毫米解释。默认深度范围的下限为 $a=0.01$ 米、上限为 $b=10$ 米，平移量为 $s=3.5$ 米，最大码值为 $Q=4095$。以米表示原始深度 $z$ 和恢复深度 $\hat z$，对数编码与解码的关系为（[video.py#L59](../../../lerobot/src/lerobot/configs/video.py#L59)，[depth_utils.py#L124](../../../lerobot/src/lerobot/datasets/depth_utils.py#L124)，[depth_utils.py#L207](../../../lerobot/src/lerobot/datasets/depth_utils.py#L207)）：

$$
R=\log\frac{b+s}{a+s},\qquad
q=\operatorname{clip}_{[0,Q]}\left(\operatorname{round}
\left[\frac Q R\log\frac{z+s}{a+s}\right]\right),\qquad
\hat z=(a+s)e^{qR/Q}-s.
$$

对数编码下，相邻码值对应的深度间距约为 $(z+s)R/Q$，随距离增大而增大。在 1 米处，间距约为 1.48 毫米；在 8 米处，间距约为 3.78 毫米。关闭 `use_log` 后，编解码改用线性插值，整个深度范围内的量化步长均为 $(b-a)/Q$，约 2.44 毫米。

> [!WARNING] 缺测值在量化时的语义损失
> 若传感器用 0 表示缺测，默认对数编码会将其裁剪到码值 0，与深度下限共用同一码值。反量化后两者都约为 10 毫米。即使视频编码器无损保存了全部码值，解码端也无法区分这两类像素，因此须在量化前保留深度有效性信息。

当 `depth_output_unit="mm"` 时，视频解码的张量路径将恢复的米数乘以 1000 后取整，仍返回浮点张量；选择 `"m"` 时保留浮点米数。为使帧值和归一化统计量采用相同单位，元数据对象在内存中同步缩放除 `count` 以外的深度统计量（[dataset_metadata.py#L443](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L443)，[test_depth.py#L301](../../../lerobot/tests/datasets/test_depth.py#L301)）。

> [!NOTE] 深度统计量与空间坐标的核查
> 缺少原始单位声明时，内嵌深度图与统计量会跳过换算，视频仍按编码参数和请求单位反量化，因而可能出现视频帧以米表示、统计量仍以毫米表示的情况。应先核查采集单位再补全元数据。RGB 增强会跳过深度键，若任务要求同步几何变换，还须核查处理器是否对齐同一场景的彩色与深度图坐标。

## 7. Lance 的批量随机读取

### 7.1 表布局与子集索引

Lance 将逐帧特征存放在 `frames` 表中，`videos` 表的每一行描述一份 MP4 文件及其二进制数据（blob）。读取远端数据时，读取器先从 `meta` 表将元数据缓存到本地。缓存路径按数据源、仓库版本 `revision` 和影响请求路由的存储选项区分，以便后续访问复用相应的元数据（[lance_utils.py#L310](../../../lerobot/src/lerobot/datasets/lance_utils.py#L310)）。

> [!WARNING] Lance 初始化与物理行顺序
> 读取器拒绝内嵌 `image` 特征；只要声明了视频，初始化时就会检查 TorchCodec 是否可用，即使深度视频随后由 PyAV 解码。所有回合必须连续覆盖 `[0,total_frames)`，且 `frames` 表的行数须与总帧数一致。读取器按绝对 `index` 访问物理行，乱序导入仍可能满足行数检查，导入时须逐项核对物理行位置与 `index` 的对应关系（[lance_backend.py#L231](../../../lerobot/src/lerobot/datasets/lance_backend.py#L231)）。

在百万帧数据集中，逐帧保存稀疏子集的索引映射会占用大量内存。Lance 只保存入选回合的区间和累计长度，索引占用的空间随入选回合数增长，每次查询采用二分查找。例如，选中 `[90,150)` 与 `[350,390)` 后，累计终点为 `[60,100]`。视图第 64 行落在第二段，对应绝对行 $350+(64-60)=354$；反向查询绝对行 200 时，该行位于两段之间，查找失败（[lance_backend.py#L125](../../../lerobot/src/lerobot/datasets/lance_backend.py#L125)）。

读取帧列时，`to_lance_column` 将原始键中的点号替换为下划线，例如 `observation.state` 对应物理列 `observation_state`。读取器按原始键组装数组，在构造样本时按记录的形状重排高阶数值特征，并将语言行中以字符串存储的工具调用解析回结构化对象（[lance_utils.py#L274](../../../lerobot/src/lerobot/datasets/lance_utils.py#L274)，[lance_backend.py#L525](../../../lerobot/src/lerobot/datasets/lance_backend.py#L525)）。

> [!WARNING] 列名转换冲突
> 若源表同时包含 `observation.state` 和 `observation_state`，两个键经转换后将指向同一物理列。由于读取时按原始键恢复字段名，仅检查样本字典中的键名可能遗漏冲突。转换前应核查所有原始键对应的物理列名是否唯一。

### 7.2 工作进程的资源与批量读取时序

Lance 读取器在构造时建立视频文件与物理行之间的映射，工作进程首次取样时才打开帧表连接。各进程可以复用相同的文件定位信息，同时独立调度视频预取与解码。读取器序列化时对行映射、存储连接和解码缓存分别处理：

| 状态 | 持有者与生命周期 | 源码 |
|---|---|---|
| 视频行映射 | 读取器在构造时扫描一次 `videos` 表，将 `(video_key,chunk_index,file_index)` 映射到物理行 ID，核对全部视频引用；序列化时保留映射 | [lance_backend.py#L319](../../../lerobot/src/lerobot/datasets/lance_backend.py#L319) |
| 帧表连接、线程池与解码缓存 | 每个工作进程首次取样时建立自己的连接，视频任务使用 1 个预取线程和最多 16 个解码线程；读取器序列化时清除已打开的连接、线程池和解码缓存 | [lance_backend.py#L363](../../../lerobot/src/lerobot/datasets/lance_backend.py#L363) |
| 解码器与已缓冲字节 | 每个工作进程独立维护最近最少使用（LRU）缓存，默认上限为 256 个条目和 2 GiB 已缓冲字节，淘汰时至少保留 1 个条目 | [lance_utils.py#L229](../../../lerobot/src/lerobot/datasets/lance_utils.py#L229) |

一个批次的读取分为四个阶段。读取器先根据行号和帧率估算文件内的帧号，结合关键帧索引确定预取范围，使远端视频预取与帧列读取并行。待帧表返回实际 `timestamp` 后，读取器再按文件汇总精确的时间请求，解码并将结果还原到各样本的原始位置。

| 阶段 | 操作与数据依赖 | 源码 |
|---|---|---|
| 1. 规划帧行 | 为各样本计算查询行与掩码，合并所有唯一帧行。每路视频以 `round(from_timestamp*fps) - episode_start` 为偏移量，将窗口平移到估算的文件帧号，深度窗口的起点再提前一帧 | [lance_backend.py#L472](../../../lerobot/src/lerobot/datasets/lance_backend.py#L472) |
| 2. 并行读取与预取 | 读取帧列的同时准备视频字节范围。首次访问文件时先取文件头探测区、`moov` 和首个关键帧附近的数据，再依据关键帧索引合并预取范围 | [lance_backend.py#L430](../../../lerobot/src/lerobot/datasets/lance_backend.py#L430) |
| 3. 按位置访问视频 | 稀疏 blob 数据源按解码器指定的位置提供字节。遇到尚未预取的区间时，从当前位置按需读取至下一块缓存之前 | [lance_utils.py#L184](../../../lerobot/src/lerobot/datasets/lance_utils.py#L184) |
| 4. 按文件解码与还原 | 同一文件只有一个 RGB 请求时直接解码；有多个请求时，对重叠帧去重、分块解码、按原位置还原并逐请求核查 PTS。深度请求按相近时间范围合并，同时限制解码跨度 | [lance_backend.py#L590](../../../lerobot/src/lerobot/datasets/lance_backend.py#L590)，[lance_backend.py#L795](../../../lerobot/src/lerobot/datasets/lance_backend.py#L795) |

视频索引列记录 `file_size`、`moov_offset`、`moov_size`、`kf_indices` 和 `kf_positions`。对于帧窗 `[first,last]`，读取器向左找不晚于 `first` 的最近关键帧，向右找严格晚于 `last` 的首个关键帧，增加读取余量后合并区间。例如，关键帧为 0、12、24、36 时，请求第 13 至 25 帧，预取范围从第 12 帧的文件位置延伸到第 36 帧的文件位置并留出余量（[lance_backend.py#L904](../../../lerobot/src/lerobot/datasets/lance_backend.py#L904)）。

> [!NOTE] 解码分块与缓存预算
> 多个 RGB 请求合并后，分块大小同时受 64 帧、64 MiB 和输出数据类型约束。以 `640×480×3` 图像为例，原图与浮点输出的每个分量分别占 1 字节和 4 字节，合计每帧约 4.39 MiB，单块最多容纳 14 帧。工作进程的 LRU 预算只计入已登记的缓存字节，解码输出与批次张量另占内存。
>
> 排查交叠窗口中的帧错位时，应分别核查去重后的帧号和分块还原后每个请求对应的 PTS。相关用例分别覆盖交叠窗口复用和分块还原后 PTS 错位两种情况（[test_lance_backend.py#L300](../../../lerobot/tests/datasets/test_lance_backend.py#L300)，[test_lance_backend.py#L363](../../../lerobot/tests/datasets/test_lance_backend.py#L363)）。

## 8. 跨数据集取样与特征兼容性

在 Python 中，`MultiLeRobotDataset` 将多个子集的可见行拼接为连续的索引空间。构造时，它分别建立子读取器，计算特征键的交集并汇总各子集的统计量。取样时，读取器按累计长度定位目标子集，从外部下标中减去前面各子集的可见帧数，再按所得相对下标访问子集，补入 `dataset_index` 并移除禁用键（[multi_dataset.py#L60](../../../lerobot/src/lerobot/datasets/multi_dataset.py#L60)，[multi_dataset.py#L199](../../../lerobot/src/lerobot/datasets/multi_dataset.py#L199)）。

例如，子集 A 选中 60 帧，子集 B 选中 40 帧，外部下标 62 对应 B 的视图第 2 行。若 B 的可见行从绝对行 350 连续排列，返回样本的 `index` 为 352。由于各子集保留自己的绝对行号，跨集追踪样本来源时应使用组合坐标 `(dataset_index=1,index=352)`。

> [!WARNING] 同名特征与训练工厂的接入限制
> 读取器计算特征交集时只比较键名，`fps` 属性也直接取自首个子集。两个子集中的 `action` 可能分别表示 6 维关节增量和 7 维绝对位姿。即使动作张量的形状相同，仍须逐项对齐轴顺序、单位和控制含义，并核查各子集的帧率。
>
> LeRobot 0.7.2 的训练工厂在 `repo_id` 为列表时，会在构造 `MultiLeRobotDataset` 之前抛出 `NotImplementedError`。数据集合并、多来源回合筛选与可接入训练的配置详见 [[architecture/data/mixtures|跨集与 recipe]]（[factory.py#L205](../../../lerobot/src/lerobot/datasets/factory.py#L205)）。
