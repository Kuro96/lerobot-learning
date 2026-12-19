# 动作表示：绝对目标、相对轨迹与逐步增量
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|方法卷]] · [[algorithms/training/optimization|下一章：优化与精度]]

假设一个关节当前读数是 10，接下来三个控制周期的目标是 11、13、16。三种表示都只占三个数。给解码器的参照物不同，同一串数就会驱动出不同轨迹。

| 表示 | 存下的三个数 | 如何恢复第 3 个目标 |
|---|---|---|
| 绝对目标 | `11, 13, 16` | 直接取 `16` |
| 相对动作块起点的轨迹 | `1, 3, 6` | `10 + 6 = 16` |
| 相邻目标的逐步增量 | `1, 2, 3` | `10 + 1 + 2 + 3 = 16` |

这里约定第一步增量相对当前实测值，后两步相对上一个目标。把相对轨迹误作逐步增量，第三步得到 `10 + 1 + 3 + 6 = 20`。反过来逐项加起点，第三步只到 13。[仓库对 UMI 表示的说明](../../../lerobot/docs/source/action_representations.mdx#L93)给出了这一区分。读实现时要追踪参考值来自哪里，尤其是带 `delta` 的名称：数据集的 `action_delta_indices` 表示取样时间偏移，通用相对动作步骤做整块减法，遥操作的 `delta_x` 又是控制输入。

## 误差从哪一步开始传播

对起点 $s_t$，第 $k$ 个绝对目标记为 $a_k$。相对轨迹 $r_k=a_k-s_t$，逐步增量 $d_k=a_k-a_{k-1}$，取 $a_{-1}=s_t$。设参考状态的测量误差为 $b$，模型在第 $k$ 个输出上的误差为 $e_k$。忽略控制器跟踪误差，解码后的目标误差为

$$
\widehat a_k-a_k =
\begin{cases}
e_k & \text{绝对目标}\\
b+e_k & \text{共用起点}\\
b+\sum_{j=0}^{k}e_j & \text{逐步累加}
\end{cases}
$$

若各步误差独立、零均值且方差均为 $\sigma^2$，固定 $b$ 后，逐步累加项的方差是 $(k+1)\sigma^2$。若每步都多 0.1，三步后累加偏差就是 0.3。共用起点避免了这个求和，但起点偏差会平移整块轨迹。闭环执行中每步重新测量、再加一个增量，是另一种反馈机制，误差还受机械臂跟踪和测量影响。

为什么值得学习相对值？对单个关节有

$$
\operatorname{Var}(a-s)=\operatorname{Var}(a)+\operatorname{Var}(s)-2\operatorname{Cov}(a,s).
$$

若任务是“从当前位置再移两度”，$a$ 与 $s$ 高度相关，相减后可能只剩很窄的分布。若任务是“无论从哪出发都回到零位”，绝对目标恒为 0，相对目标却是 $-s$。选择表示前，可按预测步长分别比较两种目标的离散程度，并确认部署端能取得同一参考状态。

## 通用实现：按末轴逐维相减

令批次大小为 $B$，动作块长度为 $H$，动作宽度为 $D_a$，状态宽度为 $D_s$。以 `action = [B,H,D_a]`、`observation.state = [B,D_s]` 为例。在[正向](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L44)和[逆向](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L73)函数中，掩码 $m$ 的长度为 $M$，`True` 表示换成相对值。对 $i<M$：

$$
r_{b,k,i}=a_{b,k,i}-m_i s_{b,i},\qquad
a_{b,k,i}=r_{b,k,i}+m_i s_{b,i}.
$$

实现先把状态对齐到动作的设备和数据类型。状态前 $M$ 列乘掩码后得到 `[B,M]`，插入时间轴成为 `[B,1,M]`，广播到所有预测步。动作先复制再改前 $M$ 列。直接调用函数时短掩码可让尾部维度保持原值。单步动作 `[B,D_a]` 则省去插入时间轴的操作。

**状态的时间顺序也是接口的一部分。** 通用函数对 `[B,T_obs,D_s]` 取 `state[:,0]`，假定第 0 帧就是当前帧。若历史按从旧到新排列，首帧为 7、末帧为 10，对目标 11 算出的偏移会从 1 变成 4。[G0.5 的专用步骤](../../../lerobot/src/lerobot/policies/g05/processor_g05.py#L462)先取最后一个本体状态再调用通用函数。可对照[通用多帧用例](../../../lerobot/tests/policies/test_relative_actions.py#L99)和 [G0.5 的历史用例](../../../lerobot/tests/policies/g05/test_g05.py#L2094)。

### 夹爪为什么会跟着相减

[`_build_mask`](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L125) 根据 `action_names` 和 `exclude_joints` 生成与动作等宽的掩码。它忽略大小写，用子串匹配，`gripper` 能匹配 `left_gripper.pos`。缺少名称或排除列表为空时全部转换；名称过短时，余下位置也填 `True`。[策略工厂](../../../lerobot/src/lerobot/policies/factory.py#L351) 从数据集元数据提取动作名称，遇到按组保存的列表会按组展开。

举例，`B=1,H=3,D_a=3`，名称为 `["shoulder.pos","elbow.pos","gripper.pos"]`，排除 `["gripper"]`。状态 `[10,20,80]` 乘 `[1,1,0]` 得到 `[10,20,0]`：

| 时间 | 绝对目标 | 送往归一化的数 |
|---|---|---|
| 0 | `[11,19,80]` | `[1,-1,80]` |
| 1 | `[13,18,0]` | `[3,-2,0]` |
| 2 | `[16,21,0]` | `[6,1,0]` |

若名称丢失，末列将变成 `[0,-80,-80]`。即使排除了夹爪，函数仍先切出整段状态再乘掩码，因此要确保状态有与掩码逐列对应的宽度。排除某列只把减数置零；缺列、错序、度与弧度混用需要分别解决。

### 先对齐关节顺序和单位

[`JointReorderProcessorStep` 的索引操作](../../../lerobot/src/lerobot/processor/joint_reorder_processor.py#L43) 分别选择观测和动作的末轴。[关节仿射变换](../../../lerobot/src/lerobot/processor/joint_affine_processor.py#L60)按列做 $y=cx+b$，逆向用 $(y-b)/c$。若动作和状态用同一变换，差值里零点 $b$ 会抵消：$(ca+b)-(cs+b)=c(a-s)$。若先做差再把完整仿射变换施加于差值，就多加了一次零点。

例如 $c=-2,b=5$，状态 10、动作 11 分别变成 $-15,-17$，正确差值是 $-2$；把差值 1 当绝对值映射会得到 3。恢复时先加回 $-15$，再逆变换，得到 $(-17-5)/(-2)=11$。发给关节字典时，[动作桥接器](../../../lerobot/src/lerobot/processor/policy_robot_bridge.py#L65)按 `motor_names` 的顺序把单步向量写入 `名称.pos`。它按 `len(action)` 检查数量，调用者要先选出时间步和机器人对应的批次行。

## 训练：用同一坐标计算标签和统计量

以 [[algorithms/vla/pi0|π₀]] 为例。[默认配置](../../../lerobot/src/lerobot/policies/pi0/configuration_pi0.py#L37)中 `use_relative_actions=False`，`chunk_size=50`、`n_action_steps=50`、`max_action_dim=32`。启用相对动作后，[预处理顺序](../../../lerobot/src/lerobot/policies/pi0/processor_pi0.py#L127)是先计算原始动作与状态之差，再分别归一化。反向先反归一化，后加参考状态。状态本身保留其观测含义。

取第一列偏移 `[1,3,6]`，假定相对动作的均值为 2、标准差为 2。按 `MEAN_STD`，模型目标约为 `[-0.5,0.5,2]`。若误用绝对动作均值 12、标准差 2，目标变成 `[-5.5,-4.5,-3]`。即便输出形状完全一致，已有模型的输出 `0.5` 用后者解码会得到 `13+10=23`，正确值是 `3+10=13`。

统计量从哪些窗口来？[`recompute_stats`](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1833) 在启用 `relative_action` 且存在标准动作和状态列时，走[完整动作块统计](../../../lerobot/src/lerobot/datasets/compute_stats.py#L678)。以按回合连续排列的数据为前提，保留首尾回合号相同的长度 $H$ 窗口，每个窗口只使用起点状态。对长度 $L$ 的单个回合，计入 $H\max(0,L-H+1)$ 行。

例如状态 `[10,11,13,16]`，目标 `[11,13,16,17]`，$H=2$。三个窗口分别得到 `[1,3]`、`[2,5]`、`[3,4]`，合并均值为 $18/6=3$。若改为 $H=1$，统计样本变成 `[1,2,3,1]`，均值 $7/4=1.75$。重叠窗口会重复计入中间目标，每次参考值可以不同。训练端即使允许回合末尾补齐，统计函数也只取完整窗口；全数据没有合法窗口时[抛出 `RuntimeError`](../../../lerobot/src/lerobot/datasets/compute_stats.py#L760)。

重算入口默认排除 `gripper`，直接调用底层 `compute_relative_action_stats` 时 `exclude_joints=None` 会变为空列表。应使实际的关节顺序、名称匹配、窗口长度与训练一致。[写回操作](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1881)替换 `action` 的统计量，原始动作列仍是绝对目标。统计量如何合并见 [[algorithms/training/normalization|归一化与反变换]]。

### 三个长度分别控制什么

设策略预测 3 步，每次执行 2 步，真实动作宽度 3，模型宽度 32，批次大小 2：

1. 训练侧 `[2,3,3]` 经 [`prepare_action`](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1066) 右补为 `[2,3,32]`。[`pad_vector`](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L116) 默认对过宽输入原样返回，模型投影宽度仍需与输入相容。
2. [训练损失](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1142) 先裁回 3 个真实维度，再按 `[2,3]` 的 `pad.time.action` 去掉补齐步的贡献。若两个样本各有 3、1 个有效步，默认标量损失分母是 $(3+1)\times3=12$；逐样本分母分别为 9、3。
3. 推理时 [`predict_action_chunk`](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1108) 采样后裁回 `[2,3,3]`。普通 [`select_action`](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1071) 只把前两步转置成 `[2步,2样本,3维]` 入队，每次弹出 `[2,3]`。第三步仍参与训练，但本轮控制不会执行它。

## 推理：参考状态何时更新

`RelativeActionsProcessorStep` [先缓存状态，再检查是否有动作](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L144)。所以线上只提供观测也能为后处理准备参考值。启用的 [`AbsoluteActionsProcessorStep`](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L214) 通过对象引用读它；缺少配对或从未缓存时都会报错。检查点恢复要先把两者接回，见 [[architecture/processors|处理器流水线]]。

若同一动作块逐步出队，预处理还会在每个控制周期执行。[`bind_relative_anchor`](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L243) 把启用的步骤连到策略的 [`count_queued_actions`](../../../lerobot/src/lerobot/policies/pretrained.py#L397)。下面按开头的三步例子，假设截至每次观测时，关节已到达前一个正确目标：

| 预处理前队列长度 | 实测位置 | 本步偏移 | 缓存起点 | 正确命令 | 若每次改用实测位置 |
|---|---|---|---|---|---|
| 0 | 10 | 1 | 10 | 11 | 11 |
| 2 | 11 | 3 | 10 | 13 | 14 |
| 1 | 13 | 6 | 10 | 16 | 19 |
| 0 | 16 | 下一块首项 | 16 | 从 16 重新计算 | 从 16 重新计算 |

最后一列用同一段观测隔离参考值的影响。若错误命令真的被执行，后续观测还会跟着变。[现有队列用例](../../../lerobot/tests/policies/test_relative_actions.py#L419)验证了从空队列、队列非空到再次清空的状态变化。[评估循环](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L287)把整批环境和同一条动作队列绑定，假定各行同步补充动作块。

[[algorithms/control/rtc|实时动作分块]] 要解决的是另一时刻的问题：新一轮推理要在新状态下表达旧块余下的绝对目标。[推理端](../../../lerobot/src/lerobot/inference/prediction.py#L102)调用 [`reanchor_relative_rtc_prefix`](../../../lerobot/src/lerobot/policies/rtc/relative.py#L32)，拿绝对目标减当前原始状态，再按需归一化。旧目标 16 在起点 10 下偏移为 6；新状态 13 下，送回模型的偏移应为 3。旧块继续执行要保持原参考，新块吸收旧目标要换参考。

## 末端坐标：相加还是乘变换矩阵

同样的 `x,y,z` 还要指明表达在哪个坐标系。[GR00T N1.7 解码器](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L2376)按动作组处理：相对 `non_eef` 组加对应状态；相对 `eef` 且格式为 `xyz+rot6d` 时，[将两组三维向量正交化为旋转矩阵的前两行](../../../lerobot/src/lerobot/policies/groot/utils.py#L189)，叉乘构成第三行。每个 `[B,H,9]` 动作与 `[B,9]` 参考位姿按下式合成：

$$
T_{\rm abs}=T_{\rm ref}T_{\rm rel},\quad
R_{\rm abs}=R_{\rm ref}R_{\rm rel},\quad
p_{\rm abs}=p_{\rm ref}+R_{\rm ref}p_{\rm rel}.
$$

参考位置为 `(1,2,0)`，绕世界 z 轴正转 90°。局部 x 方向走 0.1，世界坐标结果是 `(1,2.1,0)`；直接逐列相加则得到 `(1.1,2,0)`。这也是为何对含旋转的九维向量逐列做差，无法实现这里的局部位姿变换。

另一条路径在[强化学习环境的逆运动学分支](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L503)。[张量拆分](../../../lerobot/src/lerobot/processor/delta_action_processor.py#L44)取单个动作的前三项为 `delta_x/y/z`，启用夹爪时再取第四项。[下一步](../../../lerobot/src/lerobot/processor/delta_action_processor.py#L96)先用原始平移的欧氏范数与 `noise_threshold` 严格比较，再乘 `position_scale`，角输入设为零。它无条件取 `gripper` 键，若上一步关闭夹爪且两步直接相连，此处会缺键。

设平移输入 `(0.003,0.004,0)`，范数为 `0.005`，高于默认阈值 `0.001`。取 `position_scale=1`，假设 x、y 每单位步长分别为 0.1、0.2 米，[`EEReferenceAndDelta`](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L119) 加到参考位置的是 `(0.0003,0.0008,0)` 米。这里直接给参考位置加平移，旋转按 $R_{\Delta}R_{\rm ref}$ 左乘。该环境关闭参考位姿锁定，优先用已有的逆解求当前位姿，否则用观测关节。后续边界与逆解见 [[algorithms/control/kinematics|运动学]]。判断动作含义时，同时核对参考时刻、坐标轴方向、单位与执行器接口，才能从一个张量复原实际目标。
