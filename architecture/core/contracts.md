# 一帧数据的五种表示：名称、维度、时间与语义

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/core/features|下一章：特征推导]]

一个容易漏掉的架构事实是：相同的 Python 字典可能遵守完全不同的规则。`RobotObservation`、数据集的一帧、训练批次、`EnvTransition`、推理协议中的数组都能装入字典。判断转换是否正确，要同时跟踪结构、语义和时间。

## 一条样本从相机到执行器

考虑一台 30 Hz 的机械臂。为便于计算，只取两个关节、一幅 480×640 RGB 图，策略预测 4 步、执行 2 步。以下维度是算例。

| 位置 | 图像 | 状态或动作 | 时间语义 |
|---|---|---|---|
| 硬件接口 | `front`，一幅 HWC 图 | 两个带名字的标量 | 本轮采集到的读数 |
| 数据集规格 | `observation.images.front`，`(480,640,3)` | `observation.state`、`action` 各 `(2,)`，保留 `names` | 每个存储行有索引和时间 |
| 训练批次 | `[B,3,480,640]` | 当前状态 `[B,2]`，动作 `[B,4,2]` | 一个锚点可以索引多行 |
| 处理器内部 | `transition["observation"]` 下的完整图像键 | `transition["action"]`，另有补充信息 | 掩码说明哪些时间点真实存在 |
| 推理与执行 | 服务边界可使用 HWC `uint8` | 模型给 `[B,4,2]`；逐步接口取 `[B,2]`，本机按名字拆回标量 | 执行两步约占 66.7 ms |

用这张表能发现两个常见错误。第一，控制周期为 33.3 ms 时，四个动作的首尾时间差是 100 ms，四个完整执行区间占 133.3 ms。第二，训练时的动作真值出现在批次中，不表示推理时也能看到这些将来的动作。是否访问真值由具体模型的前向路径决定。

## 1. 标量何时排列成向量

[build_dataset_frame](../../../lerobot/src/lerobot/utils/feature_utils.py#L111) 遍历数据规格，跳过系统字段，选择指定前缀。对一维 `float32`，按 `names` 逐个取值并组成向量。对图像或视频，按键移去对应的图像前缀去找硬件帧。默认一帧还会带有 [timestamp、frame_index、episode_index、index、task_index](../../../lerobot/src/lerobot/utils/constants.py#L112)。

设状态顺序为 `[elbow,gripper]`，动作顺序为 `[gripper,elbow]`。二者都长 2，直接执行 `action-state` 就会跨关节相减。正确变换必须先按物理维度配对，还要指定哪些维度保持绝对值。后面即使能完美反归一化，也修复不了先前的错配。详见 [[algorithms/training/actions|相对动作的参考系]]。

## 2. 规格何时丢失物理信息

[dataset_to_policy_features](../../../lerobot/src/lerobot/utils/feature_utils.py#L157) 依次识别图片与视频、环境状态、观测前缀、动作前缀。图像要求三维；在第三个轴名为 `channel` 或 `channels` 时转换为 CHW 规格。这一步处理的是**元数据**。真正的数据仍需解码与排列。若元数据已经错误，模型配置可能在看到第一张图片前就带有错误通道数。

[PolicyFeature](../../../lerobot/src/lerobot/configs/types.py#L42) 只有类型和形状。`FeatureType` 包含语言和奖励，并不意味着上述转换器会把任意同名列自动分类。尤其 `robot_state_feature` 与 `action_feature` [还检查规范键名](../../../lerobot/src/lerobot/configs/policies.py#L143)。对新增字段，必须追到最终消费者。

## 3. 批次怎样进入处理器

[EnvTransition](../../../lerobot/src/lerobot/lerobot_types.py#L86) 定义八个必备键，允许某些值为空。[create_transition](../../../lerobot/src/lerobot/processor/converters.py#L207) 创建完整容器。[batch_to_transition](../../../lerobot/src/lerobot/processor/converters.py#L381) 的映射决定哪些字段能穿过默认管线：

| 批次字段 | 所在位置 | 细节 |
|---|---|---|
| `observation.*` | `observation` 字典 | 保留完整键名 |
| `action` | `action` | 此入口要求非空动作是张量 |
| `next.reward`、`next.done`、`next.truncated` | `reward`、`done`、`truncated` | 缺失时分别为 0、假、假 |
| `prediction`、`info` | 各自字段 | 供展示或补充信息使用 |
| `task`、各索引、语义语言列、查询、`pad.time.*` | `complementary_data` | 由[明确名单和前缀](../../../lerobot/src/lerobot/processor/converters.py#L176)筛选 |

**往返反例。** 向批次顶层添加实验字段 `quality_hint`，走一次默认转换再转回。该名字没有观测前缀，也不在补充名单里，因而会丢失。反向函数还会填充原本没有的奖励和结束键，最后依次合并补充信息与观测，见 [transition_to_batch](../../../lerobot/src/lerobot/processor/converters.py#L437)。若自行构造补充字典，避免与已有键冲突。

另一个同名概念出现在 [RL 使用的 Transition](../../../lerobot/src/lerobot/utils/transition.py#L22)。它显式含 `state`、`next_state` 与 `complementary_info`。这适合计算自举目标。处理器用的 `EnvTransition` 只携带当前处理所需的内容。要构造经验回放，必须明确相邻状态如何对齐，见 [[algorithms/rl/replay|回放]]。

## 4. 掩码有各自的分母

以从第 98 帧取 4 步动作、回合末帧为 99 为例。有效标签只有 98 和 99。即便时间窗填充了另外两个槽，`pad.time.action` 仍应为 `[False,False,True,True]`。[读取器](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L303) 按每个键和回合边界计算掩码。[ACT](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L148) 取反后按有效时间步数乘动作维度作为分母。若动作维度为 2、有效绝对误差之和为 8，此样本单独计算得到 2。把所有槽都计入分母会变成 1。

这与相机是否存在、机器人是否有某个关节、语言 token 是否参与损失是四种问题。序列长度相同也不能共用一张掩码。相关算法见 [[algorithms/foundations/objectives|训练目标的分母]]。

## 5. 多输出与服务协议

策略可以返回裸动作，也可以返回含 `action` 和可选 `prediction` 的 [PolicyOutput](../../../lerobot/src/lerobot/lerobot_types.py#L60)。预测图像按观测键、语言按注释类型、检测框按相机索引。框坐标是 `[x1,y1,x2,y2]` 的图像比例。[policy_output_to_transition](../../../lerobot/src/lerobot/processor/converters.py#L359) 把两类结果统一起来。展示一条子任务预测与把它写回下一条任务指令，会产生不同的控制效果。

传输层使用更严格的 [FeatureSpec](../../../lerobot/src/lerobot/utils/feature_spec.py#L23)。它要求显式的 `semantics`、合法的 `kind` 和 dtype；RGB 固定为三通道 HWC `uint8`。若提供分量名，它们必须唯一且与一维形状等长。[validate_array](../../../lerobot/src/lerobot/utils/feature_spec.py#L64) 还检查可选的前导维度和浮点有限性。这样的验证能发现 NaN 和维度错位，但同为角度的“度”和“弧度”仍需双方对语义达成一致。

最终，[单机器人辅助函数](../../../lerobot/src/lerobot/policies/utils.py#L210) 压掉大小为 1 的首维，按动作名字逐项取值。若直接塞入完整动作块或多环境批次，它就无法按原假设取标量。最后一段转换应交给匹配的执行器。继续读 [[architecture/core/processors|处理器]]、[[architecture/runtime/inference|推理引擎]]。
