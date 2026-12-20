# 特征契约：分量顺序、时间窗与批次形状

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/core/index|核心契约卷]] · [[architecture/core/contracts|上一章：一帧的五种表示]] · [[architecture/core/processors|下一章：处理器]]

特征契约规定设备的具名读数和控制指令如何组成数据集的一帧，以及这些字段在训练与推理时如何映射到策略张量。数据集元数据保存分量顺序与单帧布局，读取器按回合边界生成时间窗和补齐掩码，策略配置声明网络的输入与输出。LeRobot 0.7.2 的主要入口是录制脚本 `lerobot_record.py`、数据集工厂的 `resolve_delta_timestamps` 和策略工厂的 `make_policy`。

## 1. 特征描述的层次与职责

两台机械臂分别按“肩、肘”和“肘、肩”的顺序返回关节位置，两组读数都能通过形状为 `(2,)` 的输入检查。要将读数还原为具体的关节位置，需要按分量顺序找到对应的关节，再按约定的物理单位解释数值。下表列出了采集、训练与部署各环节维护的特征描述。

| 责任方 | 特征表示 | 维护的约定 |
|---|---|---|
| 设备与采集处理器 | `robot.observation_features`、`robot.action_features`，按 `PipelineFeatureType` 分组 | 设备提供的具名标量与相机，以及各处理步骤新增或删除的字段 |
| 数据集 | 每列的 `dtype`、`shape`、`names` 与可选的 `info` | 单帧存储类型与形状、向量第 $i$ 个分量的名称、图像各轴的含义 |
| 策略 | `input_features`、`output_features` 中的 `PolicyFeature(type, shape)` | 视觉、状态、环境状态和动作的分类，以及网络建层所需的形状 |
| 动作块服务接口 | `FeatureSpec(name, shape, dtype, kind, names, semantics)` | 传输数组的布局、数值类型、模态、分量顺序与语义 |

采集流水线按数据流向将字段分为 `OBSERVATION` 和 `ACTION` 两组，同一观测组可以同时包含 `FeatureType.VISUAL` 与 `FeatureType.STATE`。策略侧的 `PolicyFeature` 仅保留类型和形状，因此按名称匹配关节时，还需从数据集元数据、策略专用配置或服务描述中读取分量名（[types.py#L29](../../../lerobot/src/lerobot/configs/types.py#L29)，[types.py#L43](../../../lerobot/src/lerobot/configs/types.py#L43)）。

## 2. 采集时的列定义、组帧与回合写入

### 2.1 从设备声明推导数据集列

以两个关节和一台前置相机为例，设备依次声明 `shoulder.pos: float`、`elbow.pos: float` 和 `front: (480,640,3)`，动作也包含这两个关节。假设处理器保持特征不变，采集入口便可在读取第一帧之前，根据设备声明确定状态向量与动作向量的分量顺序。

| 推导阶段 | 字段处理规则 | 源码 |
|---|---|---|
| 初始化分组 | 采集入口将 `robot.action_features` 传给遥操作动作流水线，将 `robot.observation_features` 传给机器人观测流水线。`create_initial_features` 始终为两组建立字典，缺省的一组为空字典 | [lerobot_record.py#L403](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L403)，[pipeline_features.py#L26](../../../lerobot/src/lerobot/datasets/pipeline_features.py#L26) |
| 变换与筛选 | `aggregate_pipeline_dataset_features` 先调用 `transform_features`，再按三维元组或图像键识别图像。`exclude_images` 控制是否排除图像，`patterns` 对其余键做正则搜索。筛选后才移除 `action.`、`observation.state.`、`observation.images.` 等前缀 | [pipeline_features.py#L97](../../../lerobot/src/lerobot/datasets/pipeline_features.py#L97) |
| 构造列 | `hw_to_dataset_features` 按字典遍历顺序排列标量，每个 `float` 或非视觉 `PolicyFeature` 键占一个分量。相机形状为三元组，末轴的通道数须为 1 或 3 | [utils/feature_utils.py#L69](../../../lerobot/src/lerobot/utils/feature_utils.py#L69) |
| 合并列 | `combine_feature_dicts` 对同名的一维具名数值列按分量名首次出现的顺序去重，重新计算向量维度，数值类型冲突时报错。图像等其他同名列采用最后写入的定义 | [utils/feature_utils.py#L201](../../../lerobot/src/lerobot/utils/feature_utils.py#L201) |

启用视频存储后，两个关节的观测值合并为 `observation.state`，控制目标合并为 `action`，前置相机独占一个视频列。下表只列出业务数据。其中，两个数值列的 `names` 规定逐项取值的顺序，视频列的 `names` 则按顺序标明高度、宽度与通道三个轴。

| 键 | `dtype` | `shape` | `names` |
|---|---|---|---|
| `observation.state` | `float32` | `(2,)` | `shoulder.pos, elbow.pos` |
| `observation.images.front` | `video` | `(480,640,3)` | `height, width, channels` |
| `action` | `float32` | `(2,)` | `shoulder.pos, elbow.pos` |

> [!WARNING] 通道数与分量重名
> 硬件特征转换按通道数识别深度图，普通单通道灰度相机也会被标为深度相机。双臂设备若都用 `elbow.pos` 表示肘关节，合并同一数值列时只会保留一个分量。左右臂的关节须在合并前分别命名，才能在组帧时独立取值。

### 2.2 按列定义组帧与选择动作监督值

录制循环分别处理观测和动作，再用预先推导的列定义组帧。对于数值列，`build_dataset_frame` 按 `names` 逐项查值。即使设备字典依次返回 `elbow.pos=7`、`shoulder.pos=12`，写入的状态向量仍是 `[12,7]`。对于图像列，组帧时去掉 `observation.images.` 前缀，以 `front` 取出相机帧（[utils/feature_utils.py#L128](../../../lerobot/src/lerobot/utils/feature_utils.py#L128)）。

```mermaid
flowchart TD
    D["设备特征声明"] --> C["流水线变换、筛选与合并"]
    C --> F["数据集列定义"]
    O["设备观测"] --> P["机器人观测处理器"]
    P --> B["按列定义组帧"]
    F --> B
    T["遥操作指令"] --> H["遥操作动作处理器"]
    H --> R["机器人动作处理器"]
    R --> S["驱动发送命令：send_action"]
    H -->|record_sent_action 关闭| A["记录值 action_values"]
    S -->|record_sent_action 开启，取返回值| A
    A --> B
    B --> W["校验并写入回合"]
```

录制循环先将遥操作处理器的输出赋给 `action_values`，发送给驱动的命令还要经过机器人动作处理器。驱动启用 `record_sent_action` 后，录制循环用 `send_action` 的返回值替换记录值。若遥操作目标为 30，驱动限幅到 25 并返回 25，默认记录的监督值为 30，启用该选项后为 25。两种来源都须满足同一份动作列定义（[lerobot_record.py#L305](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L305)，详见 [[architecture/hardware/recording|采集循环]]）。

> [!WARNING] 处理器改名须同步更新特征声明
> 采集前的 `transform_features` 决定组帧时使用的字段名。若某一步只在处理实际观测时将 `elbow.pos` 改名，列定义中的 `names` 仍保留旧名，组帧函数就会因查不到 `elbow.pos` 而失败。

### 2.3 单帧校验与物理存储

写入前，`validate_frame` 要求调用方提交的字段恰好包括 `task` 和全部用户定义的特征，并逐列检查数值数组的类型与形状。写入器负责生成 `timestamp`、`frame_index`、`episode_index`、`index`、`task_index` 五个保留字段，按 `frame_index / fps` 计算时间戳，保存回合时将任务文本转换为任务索引（[帧校验](../../../lerobot/src/lerobot/datasets/feature_utils.py#L254)，[数组校验](../../../lerobot/src/lerobot/datasets/feature_utils.py#L347)，[回合写入](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L218)）。

> [!NOTE] 单关节数据的末轴
> 列定义中的 `shape` 描述单帧逻辑值。映射到表格时，普通 `(1,)` 数值列存为标量 `Value`，较长的一维列存为定长序列，图像列使用专用存储类型，视频帧由视频文件提供。写入器将每帧一个数的列整理为长度等于回合帧数的一维数组。单关节数据读出后须核查末轴是否仍有显式的 `1`，因为 `[B]` 与 `[B,1]` 在添加批次轴时会进入不同分支（[表格字段映射](../../../lerobot/src/lerobot/datasets/feature_utils.py#L56)，[回合数组整理](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L303)）。

## 3. 策略特征的推导与重命名

### 3.1 存储类型、键名与策略输入

策略工厂通过 `make_policy` 从数据集元数据推导特征，缺少元数据时则从环境配置取得特征。工厂先对原始字段分类，再按 `rename_map` 重命名。传入数据集时，工厂按 `ACTION` 类型重建 `output_features`，保留配置中已有的非空 `input_features`。若配置提供 `action_feature_names`，工厂还会单独写入动作分量名，供相对动作处理器匹配夹爪等关节（[策略工厂](../../../lerobot/src/lerobot/policies/factory.py#L329)，[环境特征转换](../../../lerobot/src/lerobot/envs/utils.py#L148)）。

数据集特征的分类由 `dataset_to_policy_features` 完成。它先按 `dtype` 识别 `image` 和 `video`，要求图像形状为三维；若 `names[2]` 是 `channel` 或 `channels`，则将 `(H,W,C)` 改记为 `(C,H,W)`。其余列依次按环境状态专用键、`observation` 前缀和 `action` 前缀识别为环境状态、状态和动作，未匹配的列略过（[utils/feature_utils.py#L158](../../../lerobot/src/lerobot/utils/feature_utils.py#L158)）。

前置相机在数据集中的形状为 `(480,640,3)`，策略特征表中对应的描述为 `PolicyFeature(VISUAL,(3,480,640))`。工厂在此处只改写形状描述。实际像素数组的通道排列由读取路径决定，分别在表格图像转换或视频解码时完成（[io_utils.py#L283](../../../lerobot/src/lerobot/datasets/io_utils.py#L283)，[dataset_reader.py#L437](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L437)）。

> [!WARNING] 分类阶段略过的数值列
> 名为 `image` 的图像列可凭 `dtype` 进入策略特征表，名为 `state` 的普通数值列却会在分类时被略过。随后将 `state` 映射到 `observation.state` 可以改写运行时批次，但无法恢复特征表中缺失的列。依赖工厂推导输入时，应对照原始列的分类结果和最终的 `input_features`，必要时采用规范列名或显式声明策略输入。

### 3.2 历史帧、模型、统计量与批次的键名映射

假设原始视频列名为 `image`，策略期望的键名为 `observation.images.front`。读取器按原名查询数据集，策略与归一化处理器按新名查找张量和统计量。两套名称之间的映射贯穿时间窗请求、模型构建、处理器装配与批次转换四个阶段。

| 阶段 | 键名及用途 | 源码 |
|---|---|---|
| 请求历史帧 | `resolve_delta_timestamps` 用新名识别图像，再以原名 `image` 向读取器请求历史帧 | [datasets/factory.py#L73](../../../lerobot/src/lerobot/datasets/factory.py#L73) |
| 建立模型 | 策略特征表以 `observation.images.front` 为键 | [policies/factory.py#L343](../../../lerobot/src/lerobot/policies/factory.py#L343) |
| 装配处理器 | 统计量字典以 `observation.images.front` 为键 | [lerobot_train.py#L654](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L654) |
| 送入策略 | 批次中的 `image` 与 `pad.time.image` 分别改为 `observation.images.front` 与 `pad.time.observation.images.front` | [lerobot_train.py#L164](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L164) |

键名转换时，`rename_keys` 优先匹配完整键，再识别 `pad.time.` 前缀和 `_padding_mask` 后缀，保留掩码与原字段的对应关系。若两个源键映射到同一目标键，转换会抛出 `ValueError`，以免后写入的值覆盖已有字段（[rename_processor.py#L99](../../../lerobot/src/lerobot/processor/rename_processor.py#L99)）。

> [!NOTE] 批次重命名与字段分组的先后顺序
> 批次转换为过渡数据（transition）后，重命名步骤只处理观测和附加数据。`image` 这类缺少 `observation.` 前缀的键须先在外层批次中改名，分组时才能归入观测字典（[重命名步骤](../../../lerobot/src/lerobot/processor/rename_processor.py#L49)，[分组前改名的两个用例](../../../lerobot/tests/processor/test_rename_processor.py#L68)，详见 [[architecture/core/processors|转换器的字段选择]]）。

## 4. 时间窗、批次形状与补齐掩码

### 4.1 相对帧下标与时间精度

策略以当前帧为锚点声明相对帧下标。图像和状态可以分别指定历史下标，未单独指定的模态沿用通用观测下标。数据集工厂将下标除以 `fps`，得到各原始列对应的秒数。例如，π₀.₅ 的用例在 10 Hz 下取 3 帧，相邻两次采样间隔 5 帧，原始相机键对应的时间偏移为 `[-1.0,-0.5,0.0]` 秒（[test_pi05_memory.py#L47](../../../lerobot/tests/policies/pi0_pi05/test_pi05_memory.py#L47)）。

读取器将秒数还原为整数帧偏移时，先检查请求时刻与最近采样点之间的时间差。设采样频率为 $f$，允许的秒数误差 `tolerance_s` 为 $\epsilon$，则每个时间偏移 $\tau$ 都须满足 $\lvert\tau f-\operatorname{round}(\tau f)\rvert/f\leq\epsilon$。这一步校验采样网格，视频解码还须匹配文件内的时间戳（[datasets/feature_utils.py#L215](../../../lerobot/src/lerobot/datasets/feature_utils.py#L215)）。

> [!WARNING] 历史帧请求的两类错误
> 显式请求多帧图像历史时，若重命名后找不到匹配的图像键，工厂会报错（[datasets/factory.py#L94](../../../lerobot/src/lerobot/datasets/factory.py#L94)）。即使列名匹配，读取器仍会拒绝超出时间容差的请求。例如在 10 Hz 下，`0.14` 秒与最近的采样点 `0.1` 秒相差 `0.04` 秒，超过了 `0.01` 秒的容差。

### 4.2 回合边界与补齐位置

设当前回合占全局行 `[10,15)`，动作偏移为 `[0,1,2]`。对于锚点 $i$ 和偏移 $\delta$，`delta_window` 先根据候选行 $j=i+\delta$ 是否越界生成掩码，再将实际查询行限制在 `[10,14]` 内。因而锚点位于末帧 14 时，三次读取都指向第 14 行，只有第一次对应真实的采样时刻（[datasets/utils.py#L152](../../../lerobot/src/lerobot/datasets/utils.py#L152)）。

| 锚点 | 未限制的行 | 实际读取 | `pad.time.action` |
|---|---|---|---|
| 12 | `[12,13,14]` | `[12,13,14]` | `[False,False,False]` |
| 14 | `[14,15,16]` | `[14,14,14]` | `[False,True,True]` |

> [!NOTE] 掩码依据与局部行号
> `True` 表示该时间步越界，读取器用边界帧补齐。连续两条真实命令也可能取值相同，因此须依据掩码区分有效步与补齐步。只加载部分回合时，读取器先按全局行号计算窗口，再映射到已加载表内的局部行号。边界用例覆盖回合开头、结尾和局部行号映射（[dataset_reader.py#L297](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L297)，[test_dataset_utils.py#L228](../../../lerobot/tests/datasets/test_dataset_utils.py#L228)）。

### 4.3 从单个窗口到训练批次

沿用两个关节和一台相机的示例，令 [[algorithms/imitation/act|ACT]] 的 `chunk_size=3`、`n_action_steps=2`。策略只取当前观测，常规推理时从每个预测块中取前 2 步供执行，训练时按 `range(chunk_size)` 请求完整的 3 步动作。将锚点 12 和 14 的样本组成一个批次后，动作张量的形状为 `[B,T,D]`，三个轴依次表示批大小 2、时间步数 3 和动作维度 2（[configuration_act.py#L169](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L169)）。

| 键 | 单样本 | 批次 |
|---|---|---|
| `observation.state` | `[2]` | `[2,2]` |
| `observation.images.front` | `[3,480,640]` | `[2,3,480,640]` |
| `action` | `[3,2]` | `[2,3,2]` |
| `pad.time.action` | `[3]` | `[2,3]` |
| `task` | 单条字符串 | 长度 2 的字符串列表 |

> [!NOTE] 显式请求单帧时的时间轴
> 表格列按查询顺序堆叠，即使显式指定的偏移只有 `[0]`，仍保留长度为 1 的时间轴。视频读取路径对第 0 轴执行 `squeeze(0)`，只有一帧时会移除该轴，多帧相机的批次形状通常为 `[B,T,C,H,W]`。接入单帧模型时应分别核对两类列的形状（[表格窗口](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L426)，[视频窗口](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L452)）。同一样本内各历史帧共享增强参数的机制见 [[algorithms/training/normalization|图像增强与尺度]]。

### 4.4 时间掩码在损失与注意力中的作用

ACT 计算 L1 损失时，将 `pad.time.action` 取反并在末尾增加一轴，使有效掩码从 `[2,3]` 变为 `[2,3,1]`，再广播到两个动作分量。锚点 12 提供 3 个有效步，锚点 14 提供 1 个，归约分母为 $4\times2=8$。若这 4 步各自的两维绝对误差之和依次为 `1,2,3,2`，则 L1 为 $(1+2+3+2)/8=1$（[modeling_act.py#L148](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L148)）。

两个补齐步即使各有 100 的误差，也不计入损失的分子和分母。启用 VAE 时，同一份动作掩码还用于编码器：编码器将它拼接在前缀掩码之后，使注意力跳过补齐的动作，避免重复的边界值参与动作序列的编码（[modeling_act.py#L439](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L439)）。

> [!NOTE] 时间、动作维度与语言序列的补齐
> 时间掩码描述某个采样时刻是否有效。将动作维度从 2 补到 32 时，模型通常在末轴补零，并在输出或计算损失时裁回原有维度。语言分词产生的 `attention_mask` 则按 token 序列确定长度，有效项的布尔取值遵循语言处理器的约定（详见 [[architecture/data/language|语言消息与监督位置]]）。

## 5. 单帧推理的批次轴与设备放置

原始观测进入推理流程时，`prepare_observation_for_inference` 将数组转换为张量。对于键名含 `image` 的字段，函数按 HWC 布局读取图像，将 `uint8` 像素转为浮点数并除以 255，再把通道轴移到最前。随后各项统一增加批次轴，示例中的状态和图像形状分别为 `[1,2]` 与 `[1,3,480,640]`（[policies/utils.py#L144](../../../lerobot/src/lerobot/policies/utils.py#L144)）。

处理器流水线中的 `AddBatchDimensionProcessorStep` 按字段名和张量维数判断是否需要增加批次轴。单帧状态和图像经处理后形成批大小为 1 的输入。若上游已将两者转换为 `[1,2]` 和 `[1,3,480,640]`，处理器会保留这两个形状（[batch_processor.py#L235](../../../lerobot/src/lerobot/processor/batch_processor.py#L235)）。

| 字段 | 增加批次轴的条件与处理方式 | 源码 |
|---|---|---|
| 动作 | 一维动作向量 `[D]` 扩展为 `[1,D]` | [batch_processor.py#L49](../../../lerobot/src/lerobot/processor/batch_processor.py#L49) |
| 标准状态与相机 | 状态和环境状态为一维时加轴，标准相机图像为三维时加轴 | [batch_processor.py#L102](../../../lerobot/src/lerobot/processor/batch_processor.py#L102) |
| 附加数据 | 将任务字符串包装为列表，为标量索引张量加轴，在单样本消息列表外增加一层列表 | [batch_processor.py#L159](../../../lerobot/src/lerobot/processor/batch_processor.py#L159) |

> [!WARNING] 通道轴重复置换与历史序列缺少批次轴
> 若原始观测入口收到的图像已是 CHW 布局，按 HWC 再做一次轴置换会将 `(3,480,640)` 排成 `(640,3,480)`。批次处理器则会原样保留尚未组成批次的 `[T,D]` 动作块和 `[T,C,H,W]` 图像历史。调用方须为单样本序列显式构造 `[1,T,…]`，以区分批次轴与时间轴。

设备迁移由 `DeviceProcessorStep` 负责，范围包括动作、奖励、回合结束标志等顶层张量，以及观测和附加数据字典中直接作为值的张量。嵌套消息列表保留 Python 结构。`float_dtype` 只转换浮点值，token 编号和布尔掩码保持原类型。若张量已在 CUDA 设备上且目标也是 CUDA，处理器会保留现有卡号，沿用分布式进程的设备分配（[张量迁移](../../../lerobot/src/lerobot/processor/device_processor.py#L141)，[设备选择](../../../lerobot/src/lerobot/processor/device_processor.py#L97)）。

## 6. 视觉特征兼容性与动作块服务校验

当 `rename_map` 为空时，策略工厂在装配末尾比较数据与策略的视觉键集合，只要一个集合包含另一个集合，检查就会通过。动作块服务的默认校验要求输入键集合完全一致，并逐项检查模态和形状。两处校验分别作用于策略构建和服务接入阶段（[policies/factory.py#L470](../../../lerobot/src/lerobot/policies/factory.py#L470)，[policies/utils.py#L260](../../../lerobot/src/lerobot/policies/utils.py#L260)）。

> [!WARNING] 视觉键集合的包含关系
> 假设策略需要 `{front,wrist}`，数据只提供 `{front}`，此时工厂的视觉一致性检查可以通过。具体策略在读取 `wrist` 时仍可能失败，也可能自行填充缺失视角。若数据提供 `{front,side}`，两边各有一个独有的键，工厂检查就会失败。

| 服务校验阶段 | 默认契约 | 源码 |
|---|---|---|
| 声明 `FeatureSpec` | `semantics` 须为非空语义说明，`rgb` 须为三通道 HWC `uint8`。一维向量若提供分量名，各名称须唯一且数量与向量维度一致 | [feature_spec.py#L34](../../../lerobot/src/lerobot/utils/feature_spec.py#L34) |
| 检查传输数组 | `validate_array` 将约定的前导轴加在特征形状之前，检查完整形状与数值类型，并拒绝非有限浮点值 | [feature_spec.py#L64](../../../lerobot/src/lerobot/utils/feature_spec.py#L64) |
| 匹配策略输入 | 逐键核对模态和形状，将模型的 CHW 布局与服务的 HWC 布局对应起来。能调整尺寸或显式屏蔽缺失输入的策略可覆盖默认校验方法 | [pretrained.py#L425](../../../lerobot/src/lerobot/policies/pretrained.py#L425) |

新增腕部相机时，先核对采集键与存储轴名，再检查历史帧请求、训练时的键名映射和统计量字典，最后将部署侧的 `(H,W,3)` 与模型的 `(3,H,W)` 逐轴对照。调整关节顺序时，张量形状可能全程保持不变，此时须沿 `names` 逐项核对状态列、动作列与物理关节的对应关系，并确认 [[algorithms/training/actions|动作参考坐标]]。
