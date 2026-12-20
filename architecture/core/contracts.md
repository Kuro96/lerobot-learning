# 一帧数据的五种表示：字段映射、时间窗与动作语义

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/core/index|核心契约卷]] · [[architecture/core/configuration|上一章：配置解析、覆盖与恢复]] · [[architecture/core/features|下一章：特征推导]]

数据契约规定了硬件读数如何组成数据集中的一帧、训练样本如何引用多帧数据，以及策略输出如何还原为执行器指令。数据集元数据保存分量名称与排列顺序，读取器根据回合边界确定有效时间步，执行端负责从预测动作块中选取当前动作。LeRobot 0.7.2 中，组帧、批次转换与策略输出转换的入口分别是 `build_dataset_frame`、`batch_to_transition` 和 `policy_output_to_transition`。

## 1. 五种表示与状态所有权

硬件观测 `RobotObservation`、数据集单帧、训练批次、处理器内部的 `EnvTransition` 和推理协议中的数组都可以用 Python 字典组织。以一台按 30 Hz 采集和控制的机械臂为例，每帧记录两个关节的读数和一幅 480×640 的 RGB 图像，策略每次预测 4 步动作，执行端依次执行其中 2 步。下表用 `B` 表示批大小，`H`、`W`、`C` 分别表示图像的高度、宽度和通道数。

| 表示 | 图像 | 状态或动作 | 时间语义与责任方 |
|---|---|---|---|
| 硬件接口 | `front`，一幅 HWC 图像 | 两个具名标量 | 硬件驱动返回本轮采集的读数 |
| 数据集规格 | `observation.images.front`，`(480,640,3)` | `observation.state` 和 `action` 各为 `(2,)`，分别保留 `names` | 录制管线为每行记录索引和时间戳 |
| 训练批次 | `[B,3,480,640]` | 当前状态 `[B,2]`，动作 `[B,4,2]` | 读取器以一帧为锚点，按各字段的时间窗索引一行或多行 |
| 处理器内部 | `transition["observation"]` 下保留完整图像键 | `transition["action"]` 保存动作，`complementary_data` 保存补充信息 | 处理器随批次传递时间掩码，区分实际采样与补齐的时间步 |
| 推理与执行 | 服务接口可传输 HWC `uint8` 图像 | 模型输出 `[B,4,2]`，逐步接口返回 `[B,2]`，本机按动作名还原标量 | 执行端按控制周期下发指令，执行 2 步约需 66.7 ms |

离线训练和在线执行对同一个 `action` 键有不同的约定。训练批次可以把当前观测与从该帧起连续 4 步的示范动作配对，具体模型的前向路径决定哪些计算会读取动作真值。在线推理时，策略根据决策时刻已有的观测预测动作块，执行端再按控制周期逐步取用，未来的示范动作并不随当前观测传入。

```mermaid
flowchart TD
    O["本轮硬件观测"] --> F["按特征规格组帧"]
    A["示范动作"] --> F
    F --> D["按回合存储观测与动作"]
    D --> B["按锚点读取观测、动作时间窗与补齐掩码"]
    B --> T["批次转换与预处理"]
    T --> L["训练前向与损失计算"]
    O --> I["在线观测预处理"]
    I --> P["策略预测 4 步动作"]
    P --> E["选取其中 2 步"]
    E --> R["每个控制周期取出 1 步，按名称还原并执行"]
    R --> O
```

> [!NOTE] 动作采样时刻与执行区间
> 在 30 Hz 下，一个控制周期约为 33.3 ms。第 1 步与第 4 步的起始时刻之间相隔 3 个周期，即 100 ms；从第 1 步开始到第 4 步执行完毕则经过 4 个周期，约为 133.3 ms。同理，前 2 步的起始时刻仅相隔 33.3 ms，执行完这两步共需约 66.7 ms。

## 2. 组帧顺序与策略特征推导

组帧时，数据集的特征规格决定硬件读数在向量中的顺序。`build_dataset_frame` 遍历规格，跳过系统字段，仅处理带有指定前缀的键。对于一维 `float32` 特征，组帧函数按 `names` 的顺序逐项取值；对于图像或视频，则移除相应的图像前缀，例如用 `observation.images.front` 中的 `front` 查找硬件帧（[feature_utils.py#L111](../../../lerobot/src/lerobot/utils/feature_utils.py#L111)）。

录制管线另行为每帧补充五个默认系统字段。`timestamp` 和 `frame_index` 分别记录采样时间与回合内的帧序号，`episode_index` 标识所属回合，`index` 标识该帧在整个数据集中的位置，`task_index` 则将该帧关联到任务表中的条目（[constants.py#L112](../../../lerobot/src/lerobot/utils/constants.py#L112)）。

> [!WARNING] 等长向量的关节顺序可能不同
> 若状态按 `[elbow,gripper]` 排列，动作按 `[gripper,elbow]` 排列，直接计算 `action - state` 就会用夹爪目标减去肘关节读数，用肘关节目标减去夹爪读数。计算相对动作前须按物理分量配对，并指定哪些维度保留绝对值。反归一化只能恢复数值尺度，无法纠正先前的配对错误（详见 [[algorithms/training/actions|相对动作的参考系]]）。

策略配置通过 `dataset_to_policy_features` 从数据集元数据推导输入和输出规格。转换器依次识别图像与视频、环境状态、具有观测前缀的字段和具有动作前缀的字段。图像规格须为三维；若第三个轴名为 `channel` 或 `channels`，转换器将 HWC 规格 `(480,640,3)` 改写为 CHW 规格 `(3,480,640)`（[feature_utils.py#L157](../../../lerobot/src/lerobot/utils/feature_utils.py#L157)）。

推导所得的 `PolicyFeature` 仅保存特征类型和形状。例如，形状 `(2,)` 表明状态向量有两个分量，具体哪个分量对应肘关节，仍须查阅数据集元数据中的 `names`。处理器在按关节配对状态和动作时需要保留这份映射（[types.py#L42](../../../lerobot/src/lerobot/configs/types.py#L42)）。

> [!WARNING] 图像规格与像素排列
> 特征推导只改写元数据中的形状描述，读取实际图像时仍须解码并排列像素。若第三个轴的名称有误，转换器可能保留原来的 HWC 规格。按 CHW 解释该规格的模型会把图像高度当作通道数，因此在第一幅图像解码前，模型配置就可能已经出错。

> [!NOTE] 新增字段的识别条件
> `FeatureType` 包含语言和奖励类型，但上述转换器不会自动将任意同名列归入这两类。策略配置中的 `robot_state_feature` 和 `action_feature` 除了核对类型，还分别要求键名为 `observation.state` 和 `action`。新增字段时，应沿转换路径核查最终使用该字段的组件所要求的类型和键名（[policies.py#L143](../../../lerobot/src/lerobot/configs/policies.py#L143)）。

## 3. 训练批次与处理器之间的字段映射

处理器以 `EnvTransition` 组织一次处理所需的数据。容器要求八个键全部存在，部分字段的值可以为 `None`。批次进入处理器时，`batch_to_transition` 按键名和前缀提取字段，再由 `create_transition` 补齐默认值并构造完整容器（[lerobot_types.py#L86](../../../lerobot/src/lerobot/lerobot_types.py#L86)，[converters.py#L381](../../../lerobot/src/lerobot/processor/converters.py#L381)，[converters.py#L207](../../../lerobot/src/lerobot/processor/converters.py#L207)）。

| 批次字段 | `EnvTransition` 中的位置 | 映射规则 |
|---|---|---|
| `observation.*` | `observation` 字典 | 保留完整键名，例如 `observation.images.front` |
| `action` | `action` | 在批次转换入口，非空动作必须是张量 |
| `next.reward`、`next.done`、`next.truncated` | `reward`、`done`、`truncated` | 缺失时分别取 `0.0`、`False`、`False` |
| `prediction`、`info` | `prediction`、`info` | 分别保存可供展示的预测结果和附加信息 |
| `task`、各索引、`timestamp`、语义语言列、查询、`pad.time.*` | `complementary_data` | 按明确列出的键名和时间掩码前缀筛选（[converters.py#L176](../../../lerobot/src/lerobot/processor/converters.py#L176)） |

> [!WARNING] 批次往返转换中的字段丢失与覆盖
> 若在批次顶层添加 `quality_hint`，该键既没有观测前缀，也不在补充字段名单中，默认转换会将其丢弃。转回批次时，`transition_to_batch` 会写入原先可能缺失的奖励、终止和截断字段，再依次合并补充信息与观测。后合并的同名键会覆盖先前的值，因此自定义补充字典时须核查键名冲突（[converters.py#L437](../../../lerobot/src/lerobot/processor/converters.py#L437)）。

强化学习的经验回放还要求将动作与执行前后的状态配对。处理器的 `EnvTransition` 只组织当前处理所需的内容，回放使用的 `Transition` 则显式保存 `state`、`next_state` 和可选的 `complementary_info`。构造回放样本时，须将当前动作与其对应的下一状态对齐，才能用后者计算自举目标（[transition.py#L22](../../../lerobot/src/lerobot/utils/transition.py#L22)，详见 [[algorithms/rl/replay|回放]]）。

## 4. 回合边界与动作损失的归约

读取器以样本锚点为起点，按每个特征键的时间偏移和所属回合的起止索引分别计算查询索引与补齐掩码。若从第 98 帧起读取连续 4 步动作，而本回合的末帧是第 99 帧，只有第 98、99 帧提供有效标签。后两个时间步虽已补齐，`pad.time.action` 仍为 `[False,False,True,True]`，其中 `True` 表示该步超出回合边界（[dataset_reader.py#L303](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L303)）。

ACT 计算动作重建损失时，先对 `pad.time.action` 取反，用所得掩码筛选绝对误差，再以全批有效时间步数乘以动作维度作为分母，分母下限为 1。若单独计算上述样本，动作维度为 2，有效绝对误差之和为 8，则平均误差为 $8/(2\times 2)=2$。若把补齐的两步也计入分母，结果就会降为 $8/(4\times 2)=1$（[modeling_act.py#L148](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L148)）。

> [!NOTE] 各类掩码的适用范围
> 时间掩码说明指定时刻是否有真实采样。相机是否存在、机器人是否具备某个关节、语言 token 是否参与损失计算，则分别由对应的掩码描述。即使这些序列恰好等长，各掩码所筛选的元素仍有不同的物理或监督含义，归约时须按训练目标选取有效元素（详见 [[algorithms/foundations/objectives|训练目标的分母]]）。

## 5. 策略输出、服务协议与动作还原

策略可以直接返回动作张量，也可以返回包含 `action` 和可选 `prediction` 的 `PolicyOutput`。两种输出都由 `policy_output_to_transition` 转换为 `EnvTransition`，后处理器因而可以从同一字段读取动作，并将额外的预测结果分别传给使用它们的组件（[lerobot_types.py#L60](../../../lerobot/src/lerobot/lerobot_types.py#L60)，[converters.py#L359](../../../lerobot/src/lerobot/processor/converters.py#L359)）。

附加预测按其描述的对象组织：预测图像按观测键索引，语言按注释类型索引，检测框按相机的图像键索引。检测框坐标 `[x1,y1,x2,y2]` 表示两个角点相对于图像宽高的比例。对于语言预测，若仅展示预测的子任务，下一轮仍沿用原指令；若执行端将预测结果写回任务指令，下一轮策略就会以新的子任务为条件选择动作。

远端推理的传输协议通过 `FeatureSpec` 显式声明每项特征的语义 `semantics`、类别 `kind` 和数据类型 `dtype`。类别须为 `tensor` 或 `rgb`，数据类型须在协议允许的范围内，其中 RGB 图像固定采用三通道 HWC `uint8`。若提供分量名，特征须为一维向量，名称须唯一且数量与向量长度一致（[feature_spec.py#L23](../../../lerobot/src/lerobot/utils/feature_spec.py#L23)）。

> [!WARNING] 数组校验与物理单位
> 接收端通过 `validate_array` 核对数组形状、数据类型和约定的可选前导维度，并检查所有浮点值是否有限。这些检查可发现 NaN 和维度错位，但以度和弧度表示的关节角可以具有完全相同的形状和数据类型。排查动作幅度异常时，应核对收发双方对 `semantics` 中角度单位的约定（[feature_spec.py#L64](../../../lerobot/src/lerobot/utils/feature_spec.py#L64)）。

单机器人执行端按动作规格中的 `names` 将向量还原为具名标量。以本章的双关节机械臂为例，逐步接口在批大小为 1 时返回 `[1,2]`，辅助函数移除大小为 1 的首维后，按名称顺序逐项取出两个标量。组帧与动作还原都依赖分量名称，因此从模型输出到关节指令的最后一步仍须保留动作规格（[utils.py#L210](../../../lerobot/src/lerobot/policies/utils.py#L210)）。

> [!WARNING] 单步动作与多环境批次
> 若直接传入完整动作块 `[1,4,2]`，移除首维后仍有时间轴；若传入多个环境的单步动作 `[B,2]` 且 `B > 1`，批次轴也会保留。此时按首维索引得到的是向量，无法逐关节取出标量。执行端应先选定环境与当前时间步，或交由支持相应批次和时间轴的执行器处理（详见 [[architecture/core/processors|处理器]] 与 [[architecture/runtime/inference|推理引擎]]）。
