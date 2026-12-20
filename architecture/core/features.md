# 特征契约：从关节名到批次、时间窗与补齐掩码
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/core/processors|下一章：处理器]]

两台机械臂都报告两个数，模型也接受宽度为 2 的向量。如果一个按“肩、肘”排列，另一个按“肘、肩”排列，形状检查照样通过。追踪特征时要把键名、分量顺序、单位、每帧形状和额外的批次轴、时间轴一起对上。LeRobot 在不同位置保存这些信息；越靠近模型，能从张量本身找回的信息越少。

## 哪份描述回答哪个问题

| 所在边界 | 表示 | 能回答的问题 |
|---|---|---|
| 设备与采集处理器 | `robot.observation_features`、`robot.action_features`；流水线按 `PipelineFeatureType` 分组 | 设备产出哪些具名标量、哪些相机？步骤会新增或删除什么？ |
| 数据集 | 每列有 `dtype`、`shape`、`names`，可有 `info` | 单帧怎样存？向量第 $i$ 项、图像每个轴各表示什么？ |
| 策略 | `input_features`、`output_features` 中的 `PolicyFeature(type, shape)` | 哪些是视觉、状态、环境状态和动作？网络按什么形状建层？ |
| 动作块服务接口 | `FeatureSpec(name, shape, dtype, kind, names, semantics)` | 传输的数组应是什么布局、数值类型和语义？ |

[`PipelineFeatureType`](../../../lerobot/src/lerobot/configs/types.py#L29) 只有 `OBSERVATION` 与 `ACTION` 两组。一个观测组里可以同时有 `FeatureType.VISUAL` 和 `FeatureType.STATE`。策略的 [`PolicyFeature`](../../../lerobot/src/lerobot/configs/types.py#L43) 只保留类型和形状；分量名字要从数据集元数据、策略专用配置或服务描述中另取。

## 从采集前推导的列名走到第一帧

以两个关节和一台相机为例，假设设备按顺序声明 `shoulder.pos: float`、`elbow.pos: float` 和 `front: (480,640,3)`，动作也有这两个关节，处理器保持特征不变。

1. [采集入口](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L403)把 `robot.action_features` 传给遥操作动作流水线，把 `robot.observation_features` 传给机器人观测流水线。[`create_initial_features`](../../../lerobot/src/lerobot/datasets/pipeline_features.py#L26) 为两组都准备字典，即使其中一组为空。
2. [`aggregate_pipeline_dataset_features`](../../../lerobot/src/lerobot/datasets/pipeline_features.py#L97) 先调用流水线的 `transform_features`。它按三维元组或图像键识别图像，`exclude_images` 控制是否丢弃图像，`patterns` 对其余键做正则搜索。通过筛选才去掉 `action.`、`observation.state.`、`observation.images.` 等前缀。
3. [`hw_to_dataset_features`](../../../lerobot/src/lerobot/utils/feature_utils.py#L69) 按字典遍历顺序收拢标量。`float` 或非视觉 `PolicyFeature` 每个键占一项；相机用三元组表示，最后一维为 1 或 3。此转换把单通道标成深度图，普通灰度相机沿这条路径也会得到深度标记。
4. [`combine_feature_dicts`](../../../lerobot/src/lerobot/utils/feature_utils.py#L201) 对同名的一维数值列按首次出现顺序合并分量名称，去重后重算宽度，类型冲突时报错。图像等其他同名定义以后写入的为准。双臂若都用了 `elbow.pos`，合并时只能留下一个同名分量，应在合并前给左右臂各自命名。

启用视频时得到以下三列，表内只列出业务数据：

| 键 | `dtype` | `shape` | `names` |
|---|---|---|---|
| `observation.state` | `float32` | `(2,)` | `shoulder.pos, elbow.pos` |
| `observation.images.front` | `video` | `(480,640,3)` | `height, width, channels` |
| `action` | `float32` | `(2,)` | `shoulder.pos, elbow.pos` |

真正在循环里采一帧时，[`build_dataset_frame`](../../../lerobot/src/lerobot/utils/feature_utils.py#L128) 按上表的 `names` 逐个查值。即使设备字典按 `elbow.pos=7`、`shoulder.pos=12` 的顺序返回，写入向量仍是 `[12,7]`。图像则去掉键名前缀后按 `front` 取值。若某一步在运行时把 `elbow.pos` 改名，却让 `transform_features` 保留原名，组帧会在查旧键时失败。

记录的动作还要看[发送分支](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L305)。`action_values` 先取遥操作处理后的值，发给机器人的命令再经过机器人动作处理器。驱动启用 `record_sent_action` 时，用 `send_action` 的返回值替换记录值。若遥操作想发 30、驱动限幅到 25，且返回值报告 25，这个开关决定监督列取 30 还是 25。两条路径需要满足同一份动作列定义。参见 [[architecture/hardware/recording|采集循环]]。

### 写入校验和物理存储

[`validate_frame`](../../../lerobot/src/lerobot/datasets/feature_utils.py#L254) 要求 `task` 及用户定义的特征，保留的 `timestamp`、`frame_index`、`episode_index`、`index`、`task_index` 由写入侧生成。数值数组[逐项检查类型和形状](../../../lerobot/src/lerobot/datasets/feature_utils.py#L347)。[写入器](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L218)按 `frame_index / fps` 计算时间戳，保存回合时把任务文本换成任务索引。

`shape` 描述单帧逻辑值。转成[表格字段](../../../lerobot/src/lerobot/datasets/feature_utils.py#L56)时，普通 `(1,)` 落到标量 `Value`，较长的一维列落到定长序列，图像列有自己的存储类型，视频帧由视频文件提供。写入器还会把[每帧一个数的列](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L303)整理成长度为回合帧数的一维数组。接入单关节数据时，应在读出后检查末轴是否仍有显式的 `1`；`[B]` 与 `[B,1]` 在后续加批次轴时会走不同分支。

## 策略工厂如何解释同一份元数据

[`dataset_to_policy_features`](../../../lerobot/src/lerobot/utils/feature_utils.py#L158) 先按存储 `dtype` 识别 `image/video`，要求三维形状。若 `names[2]` 为 `channel` 或 `channels`，会把 `(H,W,C)` 改记成 `(C,H,W)`。随后依次识别环境状态专用键、`observation` 开头的状态、`action` 开头的动作，忽略其余列。例中的前摄像头因此成为 `PolicyFeature(VISUAL,(3,480,640))`。这个函数只变换描述，图像值由[表格图像转换](../../../lerobot/src/lerobot/datasets/io_utils.py#L283)或[视频解码](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L437)实际排列。

[`make_policy`](../../../lerobot/src/lerobot/policies/factory.py#L329) 有数据集元数据时使用上述结果，否则从[环境配置](../../../lerobot/src/lerobot/envs/utils.py#L148)取得特征。它先完成分类再改键名。传入数据集时按 `ACTION` 类型重建输出特征；已有的非空 `input_features` 则会保留。带 `action_feature_names` 的配置还会单独接收动作分量名字，供相对动作匹配夹爪等用途。

这个顺序能解释一类接入问题：叫 `image` 的图像靠 `dtype` 可以进入转换结果；叫 `state` 的普通数值列在分类时会被略过。稍后把 `state` 映射到 `observation.state` 能改运行时批次，却无法在已过滤的特征表中找回这列。若策略靠工厂自动推导输入，应检查原始列的分类结果和最终 `input_features`，必要时用规范列名或显式声明策略输入。

### 重命名要同时核对四处

假设原始视频列名是 `image`，模型期望 `observation.images.front`。

| 阶段 | 当前应该看到的名字 | 代码依据 |
|---|---|---|
| 请求历史帧 | 用新名判断是否是图像，再以原名 `image` 交给读取器查询 | [`resolve_delta_timestamps`](../../../lerobot/src/lerobot/datasets/factory.py#L73) |
| 建立模型 | 策略特征表中的键是 `observation.images.front` | [工厂改名](../../../lerobot/src/lerobot/policies/factory.py#L343) |
| 组装处理器 | 统计字典中的这一项也使用新名 | [重命名统计](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L654) |
| 送入策略 | 批次键和 `pad.time.image` 同步改为新名及 `pad.time.observation.images.front` | [训练批次转换](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L164) |

[`rename_keys`](../../../lerobot/src/lerobot/processor/rename_processor.py#L99) 优先匹配完整键，其次识别 `pad.time.` 前缀和 `_padding_mask` 后缀。两个来源映射到同一名字会报 `ValueError`。在已经分组的 transition 内，[重命名步骤](../../../lerobot/src/lerobot/processor/rename_processor.py#L49)处理观测和附加数据。对于 `image` 这种缺少 `observation.` 前缀的键，外层批次改名必须发生在分组前，参见[对应的两个用例](../../../lerobot/tests/processor/test_rename_processor.py#L68)和 [[architecture/core/processors|转换器的字段选择]]。

## 一次时间窗查询如何变成有掩码的批次

策略声明相对帧下标，数据集工厂除以 `fps` 得到秒。图像和状态可各自声明历史下标，否则共用观测下标。若显式请求多帧图像历史却找不到匹配的图像键，[工厂会报错](../../../lerobot/src/lerobot/datasets/factory.py#L94)。[π₀.₅ 的一个用例](../../../lerobot/tests/policies/pi0_pi05/test_pi05_memory.py#L47)在 10 Hz 下取 3 帧，间隔 5 帧，原始相机键对应 `[-1.0,-0.5,0.0]` 秒。

读取器[校验并恢复整数偏移](../../../lerobot/src/lerobot/datasets/feature_utils.py#L215)。设采样频率为 $f$，允许的秒数误差 `tolerance_s` 为 $\epsilon$，则每个秒数 $\tau$ 必须满足 $\lvert\tau f-\operatorname{round}(\tau f)\rvert/f\leq\epsilon$。例如 10 Hz 下 `0.14` 秒离最近可表示时间 `0.1` 秒差 `0.04` 秒，容差为 `0.01` 时会被拒绝。这里是在检查取样网格，视频解码还要匹配文件内的时间戳。

设当前回合占全局行 `[10,15)`，动作偏移 `[0,1,2]`。对锚点 $i$ 与偏移 $\delta$，[`delta_window`](../../../lerobot/src/lerobot/datasets/utils.py#L152) 先标记候选行 $j=i+\delta$ 是否越界，再把查询行限制到 `[10,14]`：

| 锚点 | 未限制的行 | 实际读取 | `pad.time.action` |
|---|---|---|---|
| 12 | `[12,13,14]` | `[12,13,14]` | `[False,False,False]` |
| 14 | `[14,15,16]` | `[14,14,14]` | `[False,True,True]` |

`True` 表示为了补齐而重复的边界位置。两次连续的真实命令也可能数值相同，所以不能从值是否重复推断掩码。若只加载了部分回合，[读取器](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L297)先按全局行号求窗口，再把它们映射到已加载表内的行号。[边界用例](../../../lerobot/tests/datasets/test_dataset_utils.py#L228)覆盖回合开头、结尾和局部行号。

沿用前面的两个关节和一台相机，选 [[algorithms/imitation/act|ACT]]，假设 `chunk_size=3,n_action_steps=2`。它[只取当前观测，动作取 `range(chunk_size)`](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L169)。将表中两个锚点拼成一个批次：

| 键 | 单样本 | 批次 |
|---|---|---|
| `observation.state` | `[2]` | `[2,2]` |
| `observation.images.front` | `[3,480,640]` | `[2,3,480,640]` |
| `action` | `[3,2]` | `[2,3,2]` |
| `pad.time.action` | `[3]` | `[2,3]` |
| `task` | 单条字符串 | 长度 2 的字符串列表 |

[表格窗口](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L426)按查询顺序堆叠，即使显式偏移只有 `[0]` 也产生长度为 1 的窗口。该读取器的[视频路径](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L452)会对第 0 轴执行 `squeeze(0)`，只有一帧时会去掉这一轴。因此单帧模型接入新数据时，要分别核对表格列和视频列。多帧相机一般得到 `[B,T,C,H,W]`。图像增强按样本共享历史帧参数的机制见 [[algorithms/training/normalization|图像增强与尺度]]。

### 掩码最终如何改变损失

ACT 的 [L1 项](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L148) 对 `pad.time.action` 取反并在末尾加轴，从 `[2,3]` 得到 `[2,3,1]`，广播到两维动作。上例有效时间步一共 4 个，分母是 $4\times2=8$。若四个有效位置的两维绝对误差之和依次为 `1,2,3,2`，则 L1 为 $(1+2+3+2)/8=1$。两个补齐步即使各有 100 的误差，也不计入分子和分母。启用 VAE 时，[编码器还把动作掩码拼到前缀之后](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L439)，阻止注意力读取补齐的动作。

这与把动作宽度从 2 补到 32 是两种不同操作。时间掩码标记某个时刻是否有效；宽度补齐通常由模型在末轴补零并在输出或损失上裁回。语言分词的 `attention_mask` 又有自己的长度和真假约定，见 [[architecture/data/language|语言消息与监督位置]]。

## 单帧推理为何有时会多一个轴

[`prepare_observation_for_inference`](../../../lerobot/src/lerobot/policies/utils.py#L144) 从原始数组建张量，对名称含 `image` 的项按 HWC 输入做通道前移，若为 `uint8` 则除以 255，随后给每一项加批次轴。上例输出是 `[1,2]` 和 `[1,3,480,640]`。若入口已经是 CHW，这次轴置换会把 `(3,480,640)` 排成 `(640,3,480)`。

流水线的 [`AddBatchDimensionProcessorStep`](../../../lerobot/src/lerobot/processor/batch_processor.py#L235) 则看键名与秩：[动作](../../../lerobot/src/lerobot/processor/batch_processor.py#L49)和标准状态为一维时才加轴，[标准相机](../../../lerobot/src/lerobot/processor/batch_processor.py#L102)为三维时才加轴。已有批次的常规输入因此保持原状。直接交给它一条未拼批的 `[T,D]` 动作块或 `[T,C,H,W]` 历史时，它也会保持原状；单样本历史需要调用者明确形成 `[1,T,…]`。任务字符串、标量索引和消息列表由[附加数据分支](../../../lerobot/src/lerobot/processor/batch_processor.py#L159)分别处理。

设备迁移同样有明确范围。[`DeviceProcessorStep`](../../../lerobot/src/lerobot/processor/device_processor.py#L141) 取动作、奖励、结束标记等顶层张量，以及观测、附加数据字典中的直接张量值。嵌套的消息列表保留 Python 结构。`float_dtype` 只转换浮点值，令牌编号和布尔掩码保持各自类型。若张量已在某张 CUDA 卡且目标也是 CUDA，[实现保留现有卡号](../../../lerobot/src/lerobot/processor/device_processor.py#L97)，以配合分布式进程已完成的放置。

## 从训练成功到服务接入，还差哪次校验

[工厂末尾](../../../lerobot/src/lerobot/policies/factory.py#L470)在 `rename_map` 为空时调用[视觉一致性检查](../../../lerobot/src/lerobot/policies/utils.py#L260)，比较视觉键集合，只要任一集合包含另一集合就通过。例如策略要 `{front,wrist}`，数据只给 `{front}`，该检查允许；数据若给 `{front,side}`，双方都各有独占项，就会失败。具体策略仍可能在取 `wrist` 时失败，或自行填充缺失视角。

动作块服务的默认规则更严格。[`FeatureSpec`](../../../lerobot/src/lerobot/utils/feature_spec.py#L34) 要求非空语义说明，`rgb` 为三通道 HWC `uint8`，一维向量的分量名若提供则须唯一且与宽度匹配。[`validate_array`](../../../lerobot/src/lerobot/utils/feature_spec.py#L64) 把约定的前导轴接到形状前检查，并拒绝非有限浮点值。[策略的默认校验](../../../lerobot/src/lerobot/policies/pretrained.py#L425)逐个比较键集合、模态、形状，把模型 CHW 与服务 HWC 对应起来。会调整尺寸或显式屏蔽缺失输入的策略可以覆盖此方法。

因此新增腕部相机时，先对齐采集键和存储轴名，再核对历史帧、训练改名和统计键，最后拿部署侧的 `(H,W,3)` 对照模型的 `(3,H,W)`。若改动的是关节顺序，形状可以全程不变，应再追踪 `names`、状态列与动作列的映射和 [[algorithms/training/actions|动作参考坐标]]。
