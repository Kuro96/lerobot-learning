# 处理器流水线：数据转换、状态管理与恢复

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/core/index|核心契约卷]] · [[architecture/core/features|上一章：特征契约]] · [[architecture/core/policies|下一章：策略工厂]]

处理器流水线负责在数据集、策略与机器人之间转换观测和动作。训练时，预处理器将观测和动作目标转换到模型使用的坐标系；在线推理时，后处理器将预测动作还原到执行端使用的坐标系。LeRobot 0.7.2 通过 `make_pre_post_processors` 成对装配策略的前后处理器，由 `DataProcessorPipeline` 按序调用各步骤，各步骤分别管理自身的配置与状态。

## 1. 流水线的调用契约与字段映射

策略流水线 `PolicyProcessorPipeline` 与机器人流水线 `RobotProcessorPipeline` 都是 `DataProcessorPipeline` 的类型别名。每个实例持有有序的 `steps`、两个转换函数和两组钩子。转换函数规定调用者传入和取回的数据类型，各步骤则统一接收并返回 `EnvTransition`（[pipeline.py#L1985](../../../lerobot/src/lerobot/processor/pipeline.py#L1985)）。

```mermaid
flowchart LR
    I["调用者输入"] --> C["to_transition"]
    C --> T["EnvTransition"]
    T --> B["before_step_hooks"]
    B --> S["steps[i]"]
    S --> A["after_step_hooks"]
    A -->|还有步骤| B
    A -->|执行完毕| O["to_output"]
    O --> R["调用者输出"]
```

一次调用从 `__call__` 开始。入口函数 `to_transition` 将外部输入转换为 `EnvTransition`，随后 `_forward` 在每个步骤执行前后分别调用对应的钩子，向其传入从 0 开始的步骤索引和当时的 `EnvTransition` 对象。只有步骤的返回值会替换当前对象，最后由 `to_output` 提取调用者需要的结果（[pipeline.py#L323](../../../lerobot/src/lerobot/processor/pipeline.py#L323)）。

### 1.1 调用场景与输入输出类型

同一策略的预处理器和后处理器采用不同的外部接口：预处理器接收包含多个字段的批次，标准后处理器只接收动作张量。若机器人动作步骤需要读取当前关节位置，调用者可以同时传入动作和观测。强化学习环境若已持有完整的 `EnvTransition`，则可在两端保留全部分量（[processor/factory.py#L163](../../../lerobot/src/lerobot/processor/factory.py#L163)，[processor/factory.py#L55](../../../lerobot/src/lerobot/processor/factory.py#L55)，[gym_manipulator.py#L533](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L533)）。

| 调用场景 | 入口转换 `to_transition` | 出口转换 `to_output` |
|---|---|---|
| 策略预处理 | `batch_to_transition` 将扁平字典按键分组 | `transition_to_batch` 将各分量重新合并为扁平字典 |
| 标准策略后处理 | `policy_action_to_transition` 要求输入为动作张量 | `transition_to_policy_action` 取出动作张量 |
| 机器人动作 | `robot_action_observation_to_transition` 将 `(动作字典, 观测字典)` 拆为动作与观测两个分量 | `transition_to_robot_action` 检查并取出动作字典 |
| 已有完整 `EnvTransition` 的环境 | `identity_transition` 原样传入 | `identity_transition` 保留各分量 |

> [!NOTE] 机器人动作的关节名与单位
> 机器人动作步骤可以依据同一次调用中的关节观测计算目标值。出口转换器 `transition_to_robot_action` 只检查动作分量是否为字典并将其返回，因此各关节的命名和单位映射都须在调用出口转换器之前完成（[converters.py#L302](../../../lerobot/src/lerobot/processor/converters.py#L302)）。

### 1.2 批次字段的分组与合并

批次入口 `batch_to_transition` 按 `observation.` 前缀选取观测，按 `pad.time.` 前缀和固定的字段名单收集附加数据，再通过 `create_transition` 建立包含八个分量的 `EnvTransition`。下表以一个含六个输入键的样本为例，方括号内的数值表示张量内容（[converters.py#L381](../../../lerobot/src/lerobot/processor/converters.py#L381)，[converters.py#L176](../../../lerobot/src/lerobot/processor/converters.py#L176)，[converters.py#L207](../../../lerobot/src/lerobot/processor/converters.py#L207)）。

| 输入键和值 | `EnvTransition` 中的分量与取值 |
|---|---|
| `observation.state = [12, 7]` | `observation` 字典，保留完整键名 |
| `action = [14, 3]` | `action`；非空时须为张量 |
| `task = "提起"`、`pad.time.action = [False]` | `complementary_data` |
| 缺省的 `next.reward`、`next.done`、`next.truncated`、`info` | `reward = 0.0`、`done = False`、`truncated = False`、`info = {}` |
| 缺省的 `prediction` | `prediction = None` |
| `camera0`、`sample_weight` | 两个自定义顶层键均未匹配分组规则，入口转换时丢弃 |

出口 `transition_to_batch` 先写入 `action` 和表中的四个默认字段，再按需写入 `prediction`，最后依次合并附加数据和观测。即使步骤列表为空，这两次转换仍会改变字段集合：上例的六个输入键中有四个得到保留，另补入四个默认字段，共输出八个键。若输入仅含观测，输出中仍会出现 `action=None`（[converters.py#L437](../../../lerobot/src/lerobot/processor/converters.py#L437)）。

> [!WARNING] 重命名时机与同名字段覆盖
> 若数据集用 `camera0` 表示前置相机，训练入口须在批次进入流水线前将其重命名为 `observation.images.front`。一旦入口分组丢弃了原键，流水线内的重命名步骤便无法读取该图像。出口合并时若不同分量含有同名键，后合入的值会覆盖先写入的值（[lerobot_train.py#L157](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L157)）。

## 2. ACT 的处理器装配与数值变换

ACT 通过默认工厂构造前后处理器，装配前须从策略配置中解析出 `device`、`input_features` 和 `output_features`。预处理器的归一化步骤同时持有输入与输出特征，因此能分别处理观测和训练目标。后处理器只需还原预测动作，其反归一化步骤仅使用输出特征（[processor_act.py#L50](../../../lerobot/src/lerobot/policies/act/processor_act.py#L50)，[processor/factory.py#L189](../../../lerobot/src/lerobot/processor/factory.py#L189)）。

沿用上一节的样本，设 `observation.state` 的均值为 `[10, 5]`、标准差为 `[2, 4]`，`action` 的均值为 `[10, 5]`、标准差为 `[4, 2]`。在 ACT 默认的 `MEAN_STD` 模式下，归一化动作值 `1` 表示该分量比动作均值高一个标准差。下表忽略分母中 $10^{-8}$ 对显示末位的影响（[configuration_act.py#L88](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L88)）。

| 阶段 | 变换 | 样本的形状或取值 |
|---|---|---|
| 预处理第 0 步 | `rename_observations` 按映射重命名观测 | 初始映射为空，保留 `observation.state` |
| 预处理第 1 步 | 为两个一维向量添加批次轴 | 状态与动作形状均为 `[1, 2]`，任务变为 `["提起"]` |
| 预处理第 2 步 | 将张量迁移到 `device` 指定的设备 | 批次中唯一一行的状态为 `[12, 7]`，动作目标为 `[14, 3]` |
| 预处理第 3 步 | 分别使用状态与动作的统计量归一化 | 同一行的状态变为 `[1, 0.5]`，动作目标变为 `[1, -1]` |
| 推理后处理 | 假设策略预测 `[0.5, -1]`，先反归一化，再将动作移至 CPU | `[0.5×4+10, -1×2+5] = [12, 3]` |
| 同步推理输出 | 引擎去掉大小为 1 的批次轴 | 返回一维动作向量 `[12, 3]` |

训练循环取到批次后，将预处理后的观测和动作目标一同传入模型计算损失。实际训练中的 ACT 动作块比表中的单步动作多一个时间轴，归一化步骤仍沿末轴匹配各动作分量的统计量，同一组均值和标准差可广播到整个时间窗（[lerobot_train.py#L854](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L854)，数值边界详见 [[algorithms/training/normalization|统计量和归一化]]）。

在线推理时，`SyncInferenceEngine.get_action` 先准备观测并执行预处理，再调用策略的 `select_action`。输出转换函数 `policy_output_to_transition` 既接受单个动作张量，也接受带 `prediction` 的策略输出。引擎单独取出动作进行后处理，若有额外预测，再将其与还原后的动作一起返回（[sync.py#L121](../../../lerobot/src/lerobot/inference/sync.py#L121)，[converters.py#L359](../../../lerobot/src/lerobot/processor/converters.py#L359)）。

## 3. 处理器配置与张量状态的保存和恢复

### 3.1 配置文件、步骤状态与附属文件

模型权重与处理器状态分别保存。对每条流水线，`get_config` 记录重建步骤所需的构造信息，`state_dict` 汇总各步骤需要恢复的张量。写入检查点时，`_save_pretrained` 还会收集步骤声明的外部文件，并将相对路径写入配置，以便加载时定位这些文件（[pipeline.py#L465](../../../lerobot/src/lerobot/processor/pipeline.py#L465)，[pipeline.py#L572](../../../lerobot/src/lerobot/processor/pipeline.py#L572)）。

| 内容 | 保存方式 | 恢复条件 |
|---|---|---|
| 名称、步骤顺序、构造参数 | JSON 中的 `name` 和有序 `steps`；每步记录注册名或完整类路径及 `config` | 运行环境能解析步骤，参数与构造函数兼容 |
| 非空张量状态 | 每个有状态的步骤单独写入一份 `.safetensors`，JSON 用 `state_file` 指向该文件 | 文件名、步骤索引及步骤内部的张量键相互对应 |
| 附属文件或目录 | `save_artifacts` 返回配置键到相对路径的映射，同步写入 `config` 和 `artifacts` | 路径在保存位置存在；绝对路径或含 `..` 的路径会被拒绝 |
| 转换函数、钩子、运行时缓存和对象引用 | 由调用者、工厂或步骤在运行时建立 | 重新装配输入输出转换函数、跨步骤引用及运行时状态 |

默认 ACT 预处理器名为 `policy_preprocessor`。当第 3 步持有归一化统计量时，`policy_preprocessor.json` 中该步的 `state_file` 为 `policy_preprocessor_step_3_normalizer_processor.safetensors`。若在归一化之前插入一个步骤，重新保存时索引变为 4，配置与状态文件须一起更新（[pipeline.py#L379](../../../lerobot/src/lerobot/processor/pipeline.py#L379)）。

内存中的状态字典用两级键定位统计量。一级键取自状态文件名，去掉 `.safetensors` 扩展名后标识步骤；二级键由特征名与统计量名组成。特征名本身可以含点，因此归一化步骤从最后一个点拆分 `observation.state.mean`，得到完整特征名 `observation.state` 和统计量名 `mean`（[normalize_processor.py#L227](../../../lerobot/src/lerobot/processor/normalize_processor.py#L227)）。

### 3.2 工厂选择与参数覆盖顺序

新建流水线时，`make_pre_post_processors` 根据策略类型查找 `make_{type}_pre_post_processors`。指定检查点后，工厂优先尝试该策略的 `make_{type}_pre_post_processors_from_pretrained`。若策略未提供专用加载函数，或该函数未返回处理器对，工厂便按下表所列顺序执行通用加载流程（[policies/factory.py#L196](../../../lerobot/src/lerobot/policies/factory.py#L196)）。

| 阶段 | 解析与装配规则 | 源码 |
|---|---|---|
| 1. 定位配置 | `from_pretrained` 从本地目录中的指定 JSON、单个文件或 Hub 读取并校验配置，在构造步骤前解析已声明的附属路径 | [pipeline.py#L768](../../../lerobot/src/lerobot/processor/pipeline.py#L768)、[pipeline.py#L1105](../../../lerobot/src/lerobot/processor/pipeline.py#L1105) |
| 2. 解析步骤类型 | 优先按 `registry_name` 查找已注册的步骤；使用 `class` 时按模块路径导入，并检查该类是否为 `ProcessorStep` 的子类 | [pipeline.py#L1214](../../../lerobot/src/lerobot/processor/pipeline.py#L1214) |
| 3. 合并构造参数 | 注册条目按注册名匹配覆盖参数，类路径条目按类的短名匹配；同名步骤使用同一份覆盖参数 | [pipeline.py#L1303](../../../lerobot/src/lerobot/processor/pipeline.py#L1303) |
| 4. 读取张量状态 | 加载器逐步读取 `state_file`，由各步骤决定如何合并构造参数与文件中的张量 | [pipeline.py#L1384](../../../lerobot/src/lerobot/processor/pipeline.py#L1384) |

> [!WARNING] 旧配置、注册名与外部类
> 通用加载器按 JSON 记录的顺序构造步骤，因此修改新建流水线的步骤顺序后，旧检查点仍可能沿用原顺序。加载器识别到需要迁移的旧策略时会报告 `ProcessorMigrationError`。使用注册名时，相应模块须事先完成注册，重复注册同一名称会失败。若按类路径动态导入 `lerobot` 以外的类，即使配置来自本地文件，也须由调用者明确授权（[pipeline.py#L101](../../../lerobot/src/lerobot/processor/pipeline.py#L101)）。

> [!NOTE] 构造参数覆盖与状态文件读取
> 构造参数按顶层键覆盖。例如，传入新的 `rename_map` 字典会替换整个映射；加载结束时若仍有未匹配的覆盖键，会抛出 `KeyError`。归一化步骤优先保留显式传入的非空统计量，但加载器仍会读取配置声明的状态文件，本地文件缺失时会抛出 `FileNotFoundError`（[normalize_processor.py#L220](../../../lerobot/src/lerobot/processor/normalize_processor.py#L220)，[test_pipeline_from_pretrained_helpers.py#L165](../../../lerobot/tests/processor/test_pipeline_from_pretrained_helpers.py#L165)）。

### 3.3 内存配置与训练入口的恢复策略

配置已在内存中时，可先用 `from_config` 构造步骤，再由 `load_state_dict` 载入张量。构造过程保留原配置中的状态文件名，因此初始状态为空的步骤也能接收张量。恢复时，状态字典的一级键必须与配置声明的状态文件逐一对应，缺少或多出一级键都会导致加载失败（[pipeline.py#L835](../../../lerobot/src/lerobot/processor/pipeline.py#L835)，[pipeline.py#L541](../../../lerobot/src/lerobot/processor/pipeline.py#L541)）。

构造参数与张量状态的区别可以从两个恢复示例看出。第一个示例中，步骤构造时的状态为空，载入状态字典后张量值恢复为 `13`。第二个示例在构造时将 `scale` 覆盖为 `5`，随后仍从状态字典中恢复出值为 `17` 的张量（[test_pipeline.py#L827](../../../lerobot/tests/processor/test_pipeline.py#L827)）。

训练入口根据训练任务选择语言配方和归一化统计量。指定语言配方且未续训时，入口按当前配置重建处理器；普通策略微调可加载已保存的流水线，用本次数据集的统计量覆盖原值。断点续训则保留检查点中的统计量，以免用原始向量替换策略已补齐的统计向量，导致维度不匹配（[lerobot_train.py#L641](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L641)，详见 [[architecture/training/checkpoints|检查点与续训]]）。

## 4. 运行时状态的所有权与并发边界

相对动作的还原依赖预处理时使用的参考观测。即使机器人在执行动作块期间已经移动，后处理器仍须依据生成该块时的关节状态还原其余动作。恢复流水线时，成对加载器负责连接前后处理步骤，部署入口则通过绑定策略动作队列，使这份参考状态在整块动作执行完毕前保持有效（推导详见 [[algorithms/training/actions|动作坐标和参考状态]]）。

| 状态或引用 | 责任方 | 建立与失效时机 | 源码 |
|---|---|---|---|
| 输入输出转换函数与跨步骤引用 | 通用成对加载器 | 加载时为前后处理器分别指定批次和动作转换器，再将尚未连接的 `AbsoluteActionsProcessorStep` 指向预处理器中的 `RelativeActionsProcessorStep` | [processor/factory.py#L209](../../../lerobot/src/lerobot/processor/factory.py#L209) |
| 动作块的参考状态 | 预处理器的相对动作步骤持有，后处理器的绝对动作步骤读取 | 同步部署入口绑定策略队列，使整个动作块在执行期间使用同一参考状态 | [context.py#L654](../../../lerobot/src/lerobot/rollout/context.py#L654) |
| 当前 `EnvTransition` | 观测步骤实例 | 每次调用时存入实例，字典仅作浅复制；流水线切片复用原步骤对象 | [pipeline.py#L2004](../../../lerobot/src/lerobot/processor/pipeline.py#L2004)、[pipeline.py#L1720](../../../lerobot/src/lerobot/processor/pipeline.py#L1720) |
| 回合内的策略与处理器状态 | 同步推理引擎协调，策略和各步骤分别维护 | 切换回合时，引擎的 `reset()` 同时重置策略和前后处理器；流水线的 `reset()` 逐步调用各步骤自己的重置逻辑 | [sync.py#L85](../../../lerobot/src/lerobot/inference/sync.py#L85)、[pipeline.py#L1836](../../../lerobot/src/lerobot/processor/pipeline.py#L1836) |

> [!WARNING] 独立加载前后处理器
> 分别加载两个 JSON 时，两条流水线的默认转换函数都面向批次。调用者须为后处理器指定动作转换函数，并将绝对动作步骤连接到对应的相对动作步骤。同步执行动作块时，还须绑定策略队列，否则后续观测可能提前更新当前块的参考状态。

> [!WARNING] 多个控制循环共享步骤实例
> 若循环 A 在预处理结束后暂停，循环 B 随即通过同一个相对动作步骤写入另一台机器人的关节状态，A 恢复执行时就可能依据 B 的参考值还原动作。独立控制循环应分别构造处理器对；必须共享实例时，应将从写入参考状态到完成相应动作还原的整段调用串行执行。

## 5. 字段、数值与输出类型的排查

排查处理前后的差异时，可固定同一个样本，先核查入口转换后保留的键，再逐步对比张量形状、所在设备和两三个具体数值，最后核查出口转换返回的类型。若新增的是随样本传递的监督信号，还应依次检查拼批结果、入口收集的附加字段和使用该信号的步骤（消息与监督索引的传递过程详见 [[architecture/data/language|语言消息与模板]]）。

| 核查目标 | 观察方法与适用范围 | 源码 |
|---|---|---|
| 定位首次出现偏差的步骤 | `step_through` 先返回入口转换结果，再依次返回每步的 `EnvTransition`。ACT 的四个预处理步骤共返回五次结果，跳过钩子和 `to_output` | [pipeline.py#L357](../../../lerobot/src/lerobot/processor/pipeline.py#L357)、[test_pipeline.py#L351](../../../lerobot/tests/processor/test_pipeline.py#L351) |
| 单独检查观测或动作 | `process_observation` 和 `process_action` 用单个分量创建 `EnvTransition`，执行包含钩子的完整 `_forward` 后取回该分量。若步骤同时依赖动作与关节观测，须从能传入两者的入口执行 | [pipeline.py#L1888](../../../lerobot/src/lerobot/processor/pipeline.py#L1888) |
| 核查采集前的字段规格 | `transform_features` 深复制初始特征描述，逐步推导列名和形状；实际张量经 `__call__` 处理，两者的对应关系见 [[architecture/core/features\|特征、批次与补齐]] | [pipeline.py#L1865](../../../lerobot/src/lerobot/processor/pipeline.py#L1865) |

若逐步检查结果正确，偏差只在正式调用中出现，应核查钩子与出口转换。钩子接收当前对象本身，就地修改张量会改变后续步骤读到的值。若错误发生在标准策略后处理器入口，则应确认传入的是动作张量；直接传入含 `prediction` 的完整策略输出会导致张量类型检查失败。
