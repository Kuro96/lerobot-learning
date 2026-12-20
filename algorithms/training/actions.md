# 动作表示：绝对目标、相对轨迹与逐步增量

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|数据、优化与微调卷]] · [[algorithms/training/optimization|下一章：优化与精度]]

动作表示规定了策略的训练标签与执行器目标命令之间的对应关系。绝对目标直接给出目标位置，相对轨迹以动作块起点为共同参照，逐步增量则从第二步起记录相邻目标之差。LeRobot 0.7.2 通过 `RelativeActionsProcessorStep` 与 `AbsoluteActionsProcessorStep` 转换关节动作，涉及末端位姿时还需根据平移和旋转所用的坐标系选择合成方式。

## 1. 动作块的参考状态与误差传播

### 1.1 三种表示的编码与还原

记生成动作块的时刻为 $t$，此时的关节位置为 $s_t$，块内第 $k$ 步的绝对目标为 $a_k$，其中 $k$ 从 0 开始。约定 $a_{-1}=s_t$，则第一步增量也以起点为参照。以单关节为例，设当前实测位置为 10，随后三个控制周期的目标依次为 11、13、16，三种表示与还原规则如下（[UMI 动作表示说明](../../../lerobot/docs/source/action_representations.mdx#L93)）：

| 表示 | 训练标签 | 三步取值 | 第三个目标的还原过程 |
|---|---|---|---|
| 绝对目标 | $a_k$ | `11, 13, 16` | 直接取 `16` |
| 相对轨迹 | $r_k=a_k-s_t$ | `1, 3, 6` | `10 + 6 = 16` |
| 逐步增量 | $d_k=a_k-a_{k-1}$ | `1, 2, 3` | `10 + 1 + 2 + 3 = 16` |

相对轨迹的第三项 6 已经包含从起点到第三个目标的全部位移。若将三项偏移逐步累加，前两段运动会被重复计入，第三个目标变为 `10 + 1 + 3 + 6 = 20`。反过来，逐步增量的第三项 3 只描述从 13 到 16 的位移，直接加到起点上只能得到 `10 + 3 = 13`。

> [!NOTE] `delta` 的三种含义
> 数据集中的 `action_delta_indices` 指定相对于当前帧的采样时间偏移。通用相对动作处理器从块内各步目标中减去同一参考状态；遥操作中的 `delta_x` 则是沿某一坐标轴的控制输入，还需按步长换算为实际位移。

### 1.2 参考状态误差与预测误差

以真实起点 $s_t$ 构造三种表示的理想标签，记模型在第 $k$ 步相对于所用标签的预测误差为 $e_k$。设解码时测得的起点为 $s_t+b$，其中 $b$ 为加性偏置。相对轨迹的还原只用到本步偏移，逐步增量的还原则需从第 0 步累加到第 $k$ 步。忽略控制器的跟踪误差，解码目标 $\widehat a_k$ 与真实目标之差为：

$$
\widehat a_k-a_k =
\begin{cases}
e_k & \text{绝对目标}\\
b+e_k & \text{共用起点}\\
b+\sum_{j=0}^{k}e_j & \text{逐步累加}
\end{cases}
$$

若各步预测误差相互独立、均值为零且方差均为 $\sigma^2$，固定 $b$ 后，逐步累加的目标误差方差为 $(k+1)\sigma^2$，共用起点时则始终为 $\sigma^2$。若每步预测都偏大 0.1，三步累加就会多出 0.3。共用起点时，各步只保留自身的预测误差，但起点的测量偏置会使整块轨迹平移相同的距离。

> [!NOTE] 闭环增量控制
> 上式的逐步累加以上一步解码出的目标为参照。若控制器在每一步都重新测量关节位置，再加上本步增量，下一步的起点就包含机械臂的实际跟踪偏差与新的测量误差。此时，单靠各步预测误差的方差已无法确定目标误差的方差。

### 1.3 参考状态与目标分布

相对表示能否使训练标签更集中，取决于起点与目标的相关性。固定预测步 $k$，将不同示范中同一关节的绝对目标和起点分别记为随机变量 $a$ 与 $s$。相减会消去两者共同的变化，同时也会把起点本身的波动引入标签。展开差值的方差可得：

$$
\operatorname{Var}(a-s)=\operatorname{Var}(a)+\operatorname{Var}(s)-2\operatorname{Cov}(a,s).
$$

由上式可知，当 $2\operatorname{Cov}(a,s)>\operatorname{Var}(s)$ 时，相对目标的方差更小。例如，若关节需从当前位置再移动两度，目标随起点同步变化，理想情况下差值恒为两度。若关节需从任意起点回到零位，绝对目标恒为 0，相对目标却为 $-s$。选择表示时宜按预测步分别比较两种标签的离散程度，并确认部署端能按训练时的采样时序和坐标系取得参考状态。

## 2. 关节坐标变换与夹爪排除掩码

### 2.1 逐维变换与时间轴广播

记批大小为 $B$，动作块长度为 $H$，动作维度为 $D_a$，状态维度为 $D_s$。同一动作向量可以同时包含关节偏移和夹爪的绝对开合目标。长度为 $M$ 的布尔掩码 $m$ 指定各列的表示方式，`True` 对应 1，表示该列采用相对值。动作张量的下标 $b,k,i$ 依次表示批内样本、预测步和动作列。对 $i<M$，正向与逆向变换分别为：

$$
r_{b,k,i}=a_{b,k,i}-m_i s_{b,i},\qquad
a_{b,k,i}=r_{b,k,i}+m_i s_{b,i}.
$$

参考状态 $s_{b,i}$ 没有预测步下标，因此同一样本的所有目标都使用同一行状态。正向与逆向变换先将状态的设备和数据类型与动作对齐，再沿时间轴广播参考值。两者均在动作副本上运算，区别仅在于减去还是加回参考值（[relative_action_processor.py#L44](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L44)，[relative_action_processor.py#L73](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L73)）。

| 变换阶段 | 张量形状 | 操作 |
|---|---|---|
| 读取当前状态 | `observation.state` 为 `[B,D_s]` | 每个样本提供一个起点 |
| 计算参考值 | `[B,M]` | 取状态的前 $M$ 列，逐列乘以掩码 |
| 变换动作块 | `[B,1,M]` 广播至 `[B,H,M]` | 为参考值插入时间轴；对形状为 `[B,H,D_a]` 的 `action`，更新其前 $M$ 列 |
| 变换单步动作 | `[B,M]` | 直接更新 `[B,D_a]` 的对应列，省去插入时间轴的操作 |

> [!WARNING] 多帧观测中的当前帧
> 对形状为 `[B,T_obs,D_s]` 的观测历史，通用函数取 `state[:,0]`，约定第 0 帧为当前帧。若历史从旧到新排列，首帧为 7、末帧为 10，目标 11 的偏移就会从 1 变成 4。G0.5 的专用步骤先取最后一帧本体状态，再调用通用函数（[processor_g05.py#L462](../../../lerobot/src/lerobot/policies/g05/processor_g05.py#L462)，[通用多帧用例](../../../lerobot/tests/policies/test_relative_actions.py#L99)，[G0.5 历史用例](../../../lerobot/tests/policies/g05/test_g05.py#L2094)）。

### 2.2 从动作名称构造夹爪排除掩码

夹爪的开合目标常以绝对值表示，此时应将对应列的掩码置零。策略工厂从数据集元数据提取动作名称，按组存储的名称列表会依次展开。随后，`_build_mask` 将 `action_names` 与 `exclude_joints` 做不区分大小写的子串匹配，因此 `gripper` 也能匹配 `left_gripper.pos`（[factory.py#L351](../../../lerobot/src/lerobot/policies/factory.py#L351)，[relative_action_processor.py#L125](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L125)）。

取 `B=1,H=3,D_a=3`，动作名称依次为 `["shoulder.pos","elbow.pos","gripper.pos"]`，排除列表为 `["gripper"]`。起点状态 `[10,20,80]` 与掩码 `[1,1,0]` 逐项相乘，得到 `[10,20,0]`。三步目标均减去这个向量，肩、肘两列转换为偏移，夹爪列保留原来的开合目标：

| 预测步 | 绝对目标 | 归一化前的动作 | 名称缺失时的动作 |
|---|---|---|---|
| 0 | `[11,19,80]` | `[1,-1,80]` | `[1,-1,0]` |
| 1 | `[13,18,0]` | `[3,-2,0]` | `[3,-2,-80]` |
| 2 | `[16,21,0]` | `[6,1,0]` | `[6,1,-80]` |

> [!WARNING] 名称列表与掩码长度
> 动作名称缺失或排除列表为空时，所有列都转换为相对值，上例的夹爪列会变为 `[0,-80,-80]`。名称数量不足时，`_build_mask` 也会用 `True` 将掩码补至动作维度。只有直接向变换函数传入短掩码时，超出掩码长度的尾部各列才会原样保留。
>
> 排除一列仅将该列的参考值置零。由于处理器先截取状态再乘掩码，状态仍需提供与掩码逐列对应的数据。上例中，掩码 `[1,1,0]` 虽然只含两个 1，状态向量仍须为夹爪保留第三列。缺列、关节错序或度与弧度混用都会破坏这种对应关系。

### 2.3 关节顺序、单位与零点

逐列相减要求每对数值描述同一关节，且方向、单位和零点一致。关节重排步骤 `JointReorderProcessorStep` 可分别对观测和动作的末轴取索引，使两者按相同顺序排列。关节仿射变换再按列将原坐标 $x$ 映射为 $y=cx+b$，其中 $c$ 是非零比例系数，$b$ 是零点偏置，逆变换为 $(y-b)/c$（[joint_reorder_processor.py#L43](../../../lerobot/src/lerobot/processor/joint_reorder_processor.py#L43)，[joint_affine_processor.py#L60](../../../lerobot/src/lerobot/processor/joint_affine_processor.py#L60)）。

第 1.2 节的测量偏置只出现在解码起点上，而坐标变换的零点偏置同时作用于动作和状态，因而在相减时抵消：$(ca+b)-(cs+b)=c(a-s)$。例如 $c=-2,b=5$，状态 10 和目标 11 分别映射为 $-15,-17$，差值为 $-2$。若对原差值 1 施加完整仿射变换，就会多加一次零点，得到 3。还原时先加回参考值 $-15$，再做逆变换，得到 $(-17-5)/(-2)=11$。

> [!NOTE] 从单步向量到关节命令
> 动作桥接器按 `motor_names` 的顺序将向量各项写入 `名称.pos`，并用 `len(action)` 检查电机数量。对带有批次轴和时间轴的动作块，应先选出目标机器人所在的批次行及待执行的时间步，再传入一维向量（[policy_robot_bridge.py#L65](../../../lerobot/src/lerobot/processor/policy_robot_bridge.py#L65)）。

## 3. 训练标签与归一化统计量

### 3.1 相对变换与归一化的顺序

以 [[algorithms/vla/pi0|π0]] 为例，启用相对动作后，预处理先在原始坐标中按掩码计算偏移，再分别归一化状态与动作。状态仍表示机器人在观测时刻的实际位置。后处理沿相反顺序还原目标：先对模型输出做反归一化，再按掩码加回原始参考状态。下表列出与这一过程相关的默认配置（[configuration_pi0.py#L37](../../../lerobot/src/lerobot/policies/pi0/configuration_pi0.py#L37)，[processor_pi0.py#L127](../../../lerobot/src/lerobot/policies/pi0/processor_pi0.py#L127)）。

| 参数 | 默认值 | 含义 |
|---|---|---|
| `use_relative_actions` | `False` | 默认使用绝对目标 |
| `relative_exclude_joints` | `["gripper"]` | 启用相对动作后，名称匹配的夹爪列保留绝对值 |
| `chunk_size` | `50` | 每个训练窗口和预测块的步数 |
| `n_action_steps` | `50` | 每次规划后进入普通执行队列的步数 |
| `max_action_dim` | `32` | 模型输入端的动作补齐维度 |

沿用肩关节偏移 `[1,3,6]`，设相对动作的均值和标准差均为 2。按 `MEAN_STD` 归一化后，监督目标约为 `[-0.5,0.5,2]`。若误用绝对动作的均值 12 和标准差 2，目标就会变为 `[-5.5,-4.5,-3]`。对同一个模型输出 `0.5`，两套统计量分别还原出偏移 3 和 13；加回起点 10，正确命令为 `3+10=13`，误用时则为 `13+10=23`。

### 3.2 完整动作块的统计窗口

启用 `relative_action` 且数据集含有 `action` 与 `observation.state` 列时，`recompute_stats` 按动作块重算统计量。数据按回合连续排列时，统计函数遍历长度为 $H$ 的窗口，保留首尾回合号相同的窗口。各窗口以自身首帧为起点，长度为 $L$ 的回合共贡献 $H\max(0,L-H+1)$ 行（[dataset_tools.py#L1833](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1833)，[compute_stats.py#L678](../../../lerobot/src/lerobot/datasets/compute_stats.py#L678)）。

设一个回合的状态序列为 `[10,11,13,16]`，目标序列为 `[11,13,16,17]`。取 $H=2$ 时，第二帧的目标 13 同时出现在前两个窗口中：在第一个窗口中，它相对于起点 10 的偏移为 3；在第二个窗口中，它相对于起点 11 的偏移为 2。重叠窗口因此既改变各目标出现的次数，也改变每次计算偏移时的参考值。

| 窗口长度 | 各窗口起点 | 计入统计的偏移 | 合并均值 |
|---|---|---|---|
| $H=2$ | `10, 11, 13` | `[1,3]`、`[2,5]`、`[3,4]` | $18/6=3$ |
| $H=1$ | `10, 11, 13, 16` | `[1,2,3,1]` | $7/4=1.75$ |

> [!NOTE] 回合边界与统计量写回
> 即使训练允许在回合末尾补齐动作，统计时也只计入完整窗口。因此，长度小于 $H$ 的回合对统计量没有贡献。若整个数据集都找不到合法窗口，统计函数会抛出 `RuntimeError`（[compute_stats.py#L760](../../../lerobot/src/lerobot/datasets/compute_stats.py#L760)）。
>
> 重算入口默认排除 `gripper`，直接调用 `compute_relative_action_stats` 时，`exclude_joints=None` 则按空列表处理。重算时应使关节顺序、名称匹配规则和窗口长度与训练一致。写回时替换 `action` 的统计量，数据集中的原始动作仍为绝对目标（[dataset_tools.py#L1881](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1881)；合并方法见 [[algorithms/training/normalization|归一化与反变换]]）。

### 3.3 预测长度、执行步数与动作维度

预测长度决定每块包含多少个监督目标，执行步数决定本轮采用其中多少步，动作维度决定每步包含多少个控制量。设批大小为 2，每次预测 3 步、执行前 2 步，真实动作维度为 3，模型将动作补齐至 32 维。第三步若为有效目标，仍参与训练，但本轮执行完第二步后就会重新规划。

| 阶段 | 张量形状 | 操作 |
|---|---|---|
| 训练输入 | `[2,3,3]` → `[2,3,32]` | `prepare_action` 沿末轴右侧补零（[modeling_pi0.py#L1066](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1066)） |
| 损失计算 | `[2,3,32]` → `[2,3,3]` | 先裁回真实动作维度，再按 `[2,3]` 的 `pad.time.action` 屏蔽补齐步（[modeling_pi0.py#L1142](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1142)） |
| 整块推理 | `[2,3,32]` → `[2,3,3]` | `predict_action_chunk` 在采样后裁回真实动作维度（[modeling_pi0.py#L1108](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1108)） |
| 逐步执行 | `[2步,2样本,3维]` → `[2,3]` | `select_action` 取前两步，将时间轴转至首位后入队，每次弹出一步（[modeling_pi0.py#L1071](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1071)） |

> [!NOTE] 补齐维度与损失分母
> 若两条样本分别有 3 步和 1 步有效，默认标量损失的分母为 $(3+1)\times3=12$，逐样本归约时的分母分别为 9 和 3。对于输入维度超过 32 的动作，`pad_vector` 默认原样返回，模型投影层的输入维度仍需与之相容（[vla_utils.py#L116](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L116)）。

## 4. 动作队列的锚点绑定与重规划

### 4.1 逐步出队时的参考状态

生成动作块时的参考状态称为该块的**锚点**。预处理步骤 `RelativeActionsProcessorStep` 先处理状态缓存，再检查动作是否存在，因此仅凭观测就能建立锚点。配对的 `AbsoluteActionsProcessorStep` 通过对象引用读取缓存，按同一掩码还原目标（[relative_action_processor.py#L144](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L144)，[relative_action_processor.py#L214](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L214)）。

控制循环在每个周期都会处理新观测，而队列中的偏移仍以生成该块时的状态为参照。为使缓存与动作块同步，`bind_relative_anchor` 将启用的相对动作处理步骤绑定到策略的 `count_queued_actions`。预处理时若队列为空，就以当前状态建立新锚点；若队列仍有待执行动作，就沿用原锚点（[relative_action_processor.py#L243](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L243)，[pretrained.py#L397](../../../lerobot/src/lerobot/policies/pretrained.py#L397)）。

沿用第 1 节的单关节示例，这次将三步偏移全部入队。假设每次观测时关节均已到达上一步的正确目标。若处理器未绑定队列，每次读到新状态都会刷新锚点。为单独考察这一变化的影响，表中两种解码方式使用相同的实测序列；若实际下发最后一列的错误命令，后续观测也会随之改变。

| 预处理前队列长度 | 实测位置 | 本步偏移 | 缓存锚点 | 固定块内锚点 | 每步改用实测位置 |
|---|---|---|---|---|---|
| 0 | 10 | 1 | 10 | `10 + 1 = 11` | `10 + 1 = 11` |
| 2 | 11 | 3 | 10 | `10 + 3 = 13` | `11 + 3 = 14` |
| 1 | 13 | 6 | 10 | `10 + 6 = 16` | `13 + 6 = 19` |
| 0 | 16 | 下一块首项 | 16 | 从 16 重新计算 | 从 16 重新计算 |

> [!WARNING] 检查点恢复与批量执行
> 从检查点恢复后，需重新建立两个处理步骤之间的对象引用，使后处理读取当前预处理步骤所缓存的锚点。启用绝对动作还原时，若缺少配对步骤或尚未缓存状态，后处理会抛出 `RuntimeError`（见 [[architecture/core/processors|处理器流水线]]）。
>
> 队列用例验证了空队列建立锚点、队列非空时保持锚点、再次清空后更新锚点的过程。评估循环中，每个环境各有一行参考状态，但整批环境共用一条动作队列，因此各行须在同一控制周期补充新块（[test_relative_actions.py#L419](../../../lerobot/tests/policies/test_relative_actions.py#L419)，[lerobot_eval.py#L287](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L287)）。

### 4.2 实时动作分块中的参考状态变换

在 [[algorithms/control/rtc|实时动作分块]]（RTC）中，旧块尚未执行的目标可以作为新一轮推理的动作前缀。此时要保持的是这些目标的绝对位置。推理端调用 `reanchor_relative_rtc_prefix`，按掩码从旧块剩余的绝对目标中减去当前原始状态，再根据模型需要归一化（[prediction.py#L102](../../../lerobot/src/lerobot/inference/prediction.py#L102)，[relative.py#L32](../../../lerobot/src/lerobot/policies/rtc/relative.py#L32)）。

例如，目标 16 在旧锚点 10 下的偏移为 6。继续执行旧队列时，应保留锚点 10，用 `10 + 6 = 16` 还原目标。若在关节到达 13 时重新规划，同一目标在新块中的偏移就应改为 `16 - 13 = 3`。这两种操作都保持了目标位置，因为 `10 + 6 = 13 + 3 = 16`。

## 5. 末端位姿的坐标变换

### 5.1 局部坐标系中的相对位姿

末端执行器的局部坐标轴会随自身姿态转动。因此，即使局部位移相同，它在世界坐标系中的方向也可能不同。GR00T N1.7 按动作组选择解码规则：相对 `non_eef` 组逐项加回对应状态；格式为 `xyz+rot6d` 的相对 `eef` 组则通过刚体变换将局部位姿与参考位姿合成（[processor_groot.py#L2376](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L2376)）。

每个位姿的前三项表示位置，后六项构成两个三维向量。正交化时先将第一个向量归一化，再从第二个向量中减去它在第一个向量上的投影，将所得向量归一化。两者构成旋转矩阵的前两行，叉乘得到第三行。记齐次变换为 $T$，旋转矩阵为 $R$，平移向量为 $p$。形状为 `[B,9]` 的参考位姿沿时间轴与 `[B,H,9]` 的相对动作块逐步合成（[utils.py#L189](../../../lerobot/src/lerobot/policies/groot/utils.py#L189)）：

$$
T_{\rm abs}=T_{\rm ref}T_{\rm rel},\quad
R_{\rm abs}=R_{\rm ref}R_{\rm rel},\quad
p_{\rm abs}=p_{\rm ref}+R_{\rm ref}p_{\rm rel}.
$$

平移项中的 $R_{\rm ref}$ 将局部位移旋转到世界坐标系。设参考位置为 `(1,2,0)`，参考姿态相对于世界坐标系绕 $z$ 轴正转 90°，则局部 $x$ 轴指向世界 $y$ 轴的正方向。沿局部 $x$ 轴移动 0.1 后，世界坐标为 `(1,2.1,0)`，直接逐列相加却得到 `(1.1,2,0)`。同理，直接对九维位姿向量逐列做差也无法得到上述局部相对位姿。

### 5.2 逆运动学分支中的增量控制

强化学习环境的逆运动学分支将单步平移输入沿参考位置所在坐标系的各轴换算为位移，再直接加到参考位置上。该环境关闭参考位姿锁定，优先用已有的逆运动学解计算当前位姿；若没有可用的逆解，则用观测到的关节位置做正运动学计算（[gym_manipulator.py#L503](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L503)）。

| 步骤 | 输入与变换规则 |
|---|---|
| 拆分动作 | 单步向量的前三项依次为 `delta_x`、`delta_y`、`delta_z`，启用夹爪时再取第四项作为 `gripper`（[delta_action_processor.py#L44](../../../lerobot/src/lerobot/processor/delta_action_processor.py#L44)） |
| 判断是否启用运动 | 原始平移的欧氏范数严格大于 `noise_threshold`（默认 `0.001`）时启用。随后将各分量乘以 `position_scale`（默认 `1.0`），三个角输入均置零（[delta_action_processor.py#L96](../../../lerobot/src/lerobot/processor/delta_action_processor.py#L96)） |
| 合成目标位姿 | 运动启用时，`EEReferenceAndDelta` 将缩放后的分量乘以各轴步长，再加到参考位置上。增量旋转矩阵 $R_{\Delta}$ 按 $R_{\Delta}R_{\rm ref}$ 左乘参考旋转矩阵（[robot_kinematic_processor.py#L119](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L119)） |

例如，平移输入 `(0.003,0.004,0)` 的欧氏范数为 `0.005`，高于默认阈值 `0.001`。取 `position_scale=1`，设 $x$、$y$ 轴每单位输入的步长分别为 0.1 米和 0.2 米，则加到参考位置上的位移为 `(0.0003,0.0008,0)` 米。由于角输入为零，目标姿态与参考姿态相同。后续的工作空间边界检查与逆解计算见 [[algorithms/control/kinematics|运动学]]。

> [!WARNING] 关闭夹爪时的字段依赖
> 若拆分动作时设置 `use_gripper=False`，输出字典会省略 `gripper`。紧接着的动作映射步骤会在判断平移是否超过阈值之前读取该键，因此两步直接相连时会触发 `KeyError`，即使平移输入为零也会如此。

## 6. 动作表示的选择与误差诊断

选择动作表示时，可先用一段已知示范检查从训练标签到执行器命令的完整变换。对于关节目标，逐步比较还原值与同帧下发的命令，并单独保留电机回读作为参考状态。对于末端位姿，可选取局部坐标轴与世界坐标轴方向不同的姿态，检验位移方向、单位和旋转的乘法顺序。下表结合本章算例列出各类偏差的判别依据。

| 观测到的偏差 | 优先检查的量 | 判别依据 |
|---|---|---|
| 首步正确，后续目标逐渐偏离 | 偏移的累加方式、每步出队前的锚点 | 固定观测序列为 `10, 11, 13`，第三个目标应为 16；重复累加偏移得到 20，逐步改用实测位置得到 19 |
| 仅夹爪开合目标异常 | 动作名称、排除掩码与统计量 | 检查夹爪列在归一化前是否仍为 `[80,0,0]`，以及重算统计量时是否排除了同一列 |
| 整块目标出现相同偏移 | 参考帧、零点和归一化均值 | 依次比较缓存起点、反归一化后的偏移与加回起点后的命令，定位偏置首次出现的步骤 |
| 末端位移方向随姿态改变 | 平移分量所在的坐标系 | 绕世界 $z$ 轴正转 90° 后，局部 $x$ 方向的位移应落在世界 $y$ 轴上 |
