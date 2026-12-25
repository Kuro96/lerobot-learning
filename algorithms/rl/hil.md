# HIL-SERL：人工接管、奖励判定与经验回放

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/rl/index|强化学习卷]] · [[algorithms/reward/index|下一卷：奖励与数据质量]]

HIL-SERL 是一种面向机器人操作的在线强化学习方法，利用完整示范学习任务轨迹，并用成功与失败图像训练二分类奖励模型（[Luo 等，2024](https://arxiv.org/abs/2410.21845)，[项目页](https://hil-serl.github.io/)）。当策略进入示范很少覆盖的困难状态时，操作员可接管机器人，价值网络则根据随后的观测与奖励估计纠正动作的价值。LeRobot 0.7.2 通过 `rl.gym_manipulator` 处理动作选择、环境交互与示范录制，通过 `rl.actor` 采集在线经验。

## 1. 接管事件与高层动作选择

在实机控制中，策略和操作员都可以给出末端平移量与夹爪命令。记第 $t$ 步的策略建议为 $a_t^\pi$，手柄命令为 $a_t^h$，接管标志为 $I_t$。策略建议的连续分量在进入动作处理器前已经过后处理。当手柄提供有效命令时，本步选定的高层动作为：

$$
a_t^{\rm selected}=
\begin{cases}
a_t^h & I_t=1,\\
a_t^\pi & I_t=0.
\end{cases}
$$

手柄命令描述期望的运动，接管事件决定控制权归属。两者独立读取，即便三个平移分量均为零，操作员仍可以接管机械臂，让末端保持上一目标位置。任务成功也由独立事件标记，因此操作员可以先将控制权交还策略，再确认任务成功。

| 处理顺序 | 字段与取值规则 |
|---|---|
| 读取命令 | `GamepadTeleop.get_action` 返回 `delta_x, delta_y, delta_z` 和可选的 `gripper`，先写入附加数据（[teleop_gamepad.py#L100](../../../lerobot/src/lerobot/teleoperators/gamepad/teleop_gamepad.py#L100)，[hil_processor.py#L131](../../../lerobot/src/lerobot/processor/hil_processor.py#L131)） |
| 读取事件 | `get_teleop_events` 返回接管、成功、终止与重录标志，随后将这些事件合入 `info`（[teleop_gamepad.py#L149](../../../lerobot/src/lerobot/teleoperators/gamepad/teleop_gamepad.py#L149)，[hil_processor.py#L171](../../../lerobot/src/lerobot/processor/hil_processor.py#L171)） |
| 选择动作 | `InterventionActionProcessorStep` 在接管开启且命令非 `None` 时替换策略建议。字典按 $x,y,z$ 顺序打包，缺失轴补 0（[hil_processor.py#L514](../../../lerobot/src/lerobot/processor/hil_processor.py#L514)） |
| 编码夹爪 | 启用夹爪时，动作维度从 3 增至 4。第 4 个分量取 0、1、2，依次表示闭合、保持、张开，缺失时补 1（[teleop_gamepad.py#L37](../../../lerobot/src/lerobot/teleoperators/gamepad/teleop_gamepad.py#L37)） |

选定的高层动作会写回 `complementary_data["teleop_action"]`，供录制器和在线采集端读取。由于自主步也有这个字段，统计接管步数时应读取 `TeleopEvents.IS_INTERVENTION`（[hil_processor.py#L556](../../../lerobot/src/lerobot/processor/hil_processor.py#L556)）。

以一个包含三步的回合为例，约定沿第一轴向右移动为正方向。设启用夹爪，`terminate_on_success=True`，环境基础奖励为 0，且未配置奖励分类器和时间限制。第 1 步操作员反向移动末端并保持夹爪位置，第 2 步策略恢复控制，操作员标记任务成功。

| 步 | 策略建议 | 手柄命令与事件 | 写入回放的高层动作 | `reward, done` |
|---|---|---|---|---|
| 0 | `(0.2,0,0,1)` | 无接管 | `(0.2,0,0,1)` | `0, False` |
| 1 | `(0.4,0,0,0)` | 接管，`delta_x=-0.3`，保持 | `(-0.3,0,0,1)` | `0, False` |
| 2 | `(0,0,0,0)` | 解除接管，标记成功 | `(0,0,0,0)` | `1, True` |

若第 1 步的输入观测为 $s_1$，纠正后的观测为 $s_2$，则这一步的状态转移为 $(s_1,(-0.3,0,0,1),0,s_2)$。若保留策略建议 `(0.4,0,0,0)`，价值网络就会把向左移动并保持夹爪位置的结果归给向右移动并闭合夹爪的动作。

> [!NOTE] 接管动作覆写与离策略信用分配
> 在离策略强化学习中，价值网络 $Q(s,a)$ 拟合的是实际驱动状态转移（$s_t\to s_{t+1}$）的执行动作，不要求该动作由当前策略 $\pi$ 采样。接管时必须用 $a_t^h$ 覆写回放动作，以保持状态转移与动作在物理因果上一致。覆写并不为策略损失引入行为克隆项，策略仍经由价值网络对比 $a_t^h$ 与策略采样动作的估值间接受益（见第 4 节）。

## 2. 实机与仿真的单步执行

环境配置 `HILSerlRobotEnvConfig` 的注册类型为 `gym_manipulator`，其中 `name` 决定执行分支。实机需要同时配置机器人与遥操作器，仿真分支 `name="gym_hil"` 则要求二者均为空。环境工厂 `make_robot_env` 统一返回 `(env, teleop_device)`，仿真时第二项为 `None`（[configs.py#L308](../../../lerobot/src/lerobot/envs/configs.py#L308)，[gym_manipulator.py#L307](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L307)）。

两条路径共用 `step_env_and_process_transition`。实机在步进前保存高层动作，再按配置将它转换为关节目标；Gym-HIL 接收数组形式的动作，步进后可通过 `info` 返回实际采用的动作。单步交互与采集端的记录过程如下（[gym_manipulator.py#L561](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L561)，[gym_manipulator.py#L381](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L381)）：

```text
旧观测 ← 步进前的观测
初始动作 ← 在线策略建议或录制时的中性动作
若为实机：
    teleop_action ← 根据接管事件在初始动作与手柄命令之间选择
    环境输入 ← 按配置将 teleop_action 转换为关节目标，或直接使用该动作
若为 Gym-HIL：
    teleop_action ← 初始动作
    环境输入 ← 将动作张量转换为数组
新观测、环境奖励、终止、截断、info ← env.step(环境输入)
合并环境与动作处理器给出的奖励、终止、截断和事件
若仿真环境报告了实际采用的动作，用它更新 teleop_action
按配置处理新观测、时限、夹爪成本与奖励
用旧观测、teleop_action 和本步结果录制一帧，或连同新观测追加一条在线经验
```

### 2.1 从末端增量到关节目标

实机环境 `RobotEnv` 按总线电机顺序构造 `agent_pos`，同时保留按关节名索引的位置和相机图像 `pixels`。每次步进也按电机顺序发送关节目标，随后读取新观测，返回基础奖励 0 和两个值为 `False` 的结束标志（[gym_manipulator.py#L258](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L258)）。

配置 `inverse_kinematics` 后，实机动作处理器将高层动作转换为电机所需的关节目标。以第 1 节的纠正动作为例，若 $x$ 方向步长为 0.02 米，则输入分量 $-0.3$ 对应的期望位移为 $-0.006$ 米，实际下发的目标还受工作空间和相邻目标间距的约束（[gym_manipulator.py#L494](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L494)）。

| 阶段 | 变换与参数 |
|---|---|
| 分离平移与夹爪 | 取前三个分量计算平移向量的范数，严格大于 $10^{-3}$ 时置 `enabled=True`。该标志只控制平移，与接管事件独立（[delta_action_processor.py#L44](../../../lerobot/src/lerobot/processor/delta_action_processor.py#L44)，[delta_action_processor.py#L96](../../../lerobot/src/lerobot/processor/delta_action_processor.py#L96)） |
| 计算末端目标 | `EEReferenceAndDelta` 优先取上一轮 `IK_solution`，缺失时取关节反馈，经正运动学得到参考位姿。启用平移时按各轴步长缩放并叠加增量，否则保持上一目标（[robot_kinematic_processor.py#L119](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L119)） |
| 限制目标位置 | `EEBoundsAndSafety` 先将目标裁剪到工作空间，再计算相邻目标间的距离。默认上限为 0.05 米，且默认 `raise_on_jump=True`，越限时抛出异常（[robot_kinematic_processor.py#L233](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L233)） |
| 计算夹爪目标 | 记类别为 $k$、位置上限为 $P_{\max}$。`GripperVelocityToJoint` 将 $-(k-1)P_{\max}$ 乘以速度因子 1，加到末关节当前位置，再裁剪到允许范围（[robot_kinematic_processor.py#L439](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L439)） |
| 求解关节目标 | 逆运动学首次以关节反馈为初值，随后沿用上一次的解。各关节目标与夹爪目标按电机顺序排列（[robot_kinematic_processor.py#L330](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L330)） |

例如，夹爪当前位置为 25、上限为 100 时，闭合、保持和张开对应的目标位置依次为 100、25、0。回放仍保存平移分量与夹爪类别。若末端已抵达工作空间边界，继续向外移动的命令可能被裁剪，不同幅度的越界命令会对应相同的零位移结果，实际位移需由步进前后的观测确定（详见 [[algorithms/control/kinematics|末端与关节之间的变换]]）。

> [!WARNING] 实机动作维度与夹爪字段
> 未配置逆运动学时，`RobotEnv.step` 仍按电机顺序读取动作，直接传入末端四元组通常会造成维度或单位不匹配。若已配置逆运动学但设置 `use_gripper=False`，拆分步骤会省略 `gripper`，下一步调用 `pop("gripper")` 时会触发缺键错误（[delta_action_processor.py#L102](../../../lerobot/src/lerobot/processor/delta_action_processor.py#L102)）。

### 2.2 Gym-HIL 的动作与事件回传

仿真环境返回的 `info` 中，字符串键 `is_intervention` 经 `GymHILInfoAdapterStep` 映射为事件枚举。执行动作 `teleop_action` 与夹爪成本 `discrete_penalty` 经 `GymHILTeleopDataAdapterStep` 复制到附加数据，随后动作数组转回张量（[hil_processor.py#L325](../../../lerobot/src/lerobot/processor/hil_processor.py#L325)，[gym_action_processor.py#L95](../../../lerobot/src/lerobot/processor/gym_action_processor.py#L95)）。

> [!NOTE] 仿真器的接管记录
> 环境报告的 `teleop_action` 会覆盖步进前保存的建议。接入其他仿真器时，应在同一次步进的 `info` 中返回接管标志与实际采用的动作。若只返回接管标志，采集端可能将策略原先的建议作为人工纠正动作写入回放。

## 3. 奖励合并与回合边界

实机动作处理器将命令侧奖励 `reward` 设为 `float(success)`。手柄上的失败和重录事件都会置位 `terminate_episode`，而成功事件是否同时结束回合由 `terminate_on_success` 决定。命令侧的终止标志为：

$$
d_{\rm command}=\text{terminate\_episode}\lor(\text{terminate\_on\_success}\land\text{success}).
$$

环境步进后，单步函数将环境奖励与命令侧奖励相加，并对两端的 `done` 和 `truncated` 分别做逻辑或。合并 `info` 时，以环境返回的字典为基础，再用动作处理器中的 `TeleopEvents` 枚举键覆盖对应条目（[gym_manipulator.py#L566](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L566)）。

> [!WARNING] 回合终止与硬件急停
> 即使动作处理器已经将终止标志置为真，单步函数仍会调用本次 `env.step`，待环境返回后才合并结束标志。因此，操作员发出失败或重录事件时，本步选定的命令仍会下发。需要立即停止硬件运动时，应使用独立的急停机制。

### 3.1 观测处理与视觉成功判定

实机可通过 `reward_classifier.pretrained_path` 加载成功奖励分类器。分类器依据自身配置中的图像键选取步进后的观测，调用时机在图像裁剪与缩放之后、整批观测移至目标设备之前（[gym_manipulator.py#L448](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L448)）。各类观测的处理方式如下：

| 观测 | 形状与处理规则 |
|---|---|
| 相机图像 | 将单帧 `uint8` 图像转换为形状 `[1,C,H,W]`、取值范围 `[0,1]` 的浮点张量，后三维依次为通道、高度和宽度（[observation_processor.py#L71](../../../lerobot/src/lerobot/processor/observation_processor.py#L71)） |
| 关节与末端状态 | 可追加关节速度、电流与末端位姿。记关节位置为 $q_t$，首帧速度置零，后续按 $(q_t-q_{t-1})/\Delta t$ 计算。即使控制周期超时，仍使用设定间隔 $\Delta t=1/\text{fps}$（[joint_observations_processor.py#L67](../../../lerobot/src/lerobot/rl/joint_observations_processor.py#L67)） |
| 图像裁剪与缩放 | 按相机键和 `(top,left,height,width)` 裁剪；若指定 `resize_size`，则缩放所有图像，包括未裁剪的视角（[hil_processor.py#L217](../../../lerobot/src/lerobot/processor/hil_processor.py#L217)） |

二分类模型仅在成功概率**严格大于阈值**时返回 1，多分类模型则返回概率最大的类别编号。外层处理器将接近 1 的返回值视为成功，此时用 `success_reward` **覆盖**已合并的奖励，并在 `terminate_on_success=True` 时置 `done=True`。若未判为成功，奖励和终止标志均保持原值（[modeling_classifier.py#L290](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L290)，[hil_processor.py#L644](../../../lerobot/src/lerobot/processor/hil_processor.py#L644)）。

> [!NOTE] `terminate_on_success` 对回报与价值尺度的影响
> 开启 `terminate_on_success` 时，判定成功同步置 `done=True`，该步目标仅为单次 `success_reward`；关闭后 `done` 仍为 `False`，价值网络继续自举。若此后连续 10 步均触发 `success_reward=1`（$\gamma=0.99$），单次成功的折扣累计回报将达 $\sum_{k=0}^{9}0.99^k\approx 9.56$，显著放大 Q 值尺度。

例如，设分类阈值为 0.8，`success_reward=2`，环境奖励为 0，操作员已标记成功。分类概率恰为 0.8 时，人工标记产生的奖励 1 得以保留；概率为 0.81 时，最终奖励为 2。若关闭 `terminate_on_success`，连续多帧判为成功可重复获得奖励，此时累计回报与单次成败的含义不同。

> [!NOTE] 分类器输入的设备
> 奖励分类器与策略各自处理输入。分类器加载后会移至指定设备，而 `predict_reward` 直接接收当前观测中的图像。若模型位于加速器上，应在调用处核对图像与模型所在的设备（[hil_processor.py#L611](../../../lerobot/src/lerobot/processor/hil_processor.py#L611)）。二分类模型的训练见 [[algorithms/reward/classifier|成功奖励分类器]]。

### 3.2 时间限制与复位观测

配置 `reset` 后，两条路径的计数上限均为 $\lfloor\texttt{control\_time\_s}\times\texttt{fps}\rfloor$。复位会重置两个处理器，再将首帧送入环境处理器。此时 `truncated` 默认为 `False`，时限计数先加一，再与上限比较（[gym_manipulator.py#L609](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L609)，[converters.py#L207](../../../lerobot/src/lerobot/processor/converters.py#L207)，[hil_processor.py#L298](../../../lerobot/src/lerobot/processor/hil_processor.py#L298)）。

> [!NOTE] 首次步进前的计数
> 设控制时长为 2 秒、频率为 10 Hz，计数上限为 20。复位观测已占用第 1 次计数，若期间没有其他结束信号，第 19 次 `env.step` 返回后计数便达到 20，触发截断。分析回合长度时应区分处理过的观测数与实际执行的动作数。

### 3.3 夹爪成本与离散价值更新

实机仅在提供夹爪配置、启用夹爪且 `max_gripper_pos` 非空时计算夹爪成本。处理器将步进后的原始夹爪位置和处理后动作的最后一个分量分别除以位置上限。仅当一个比值小于 0.1、另一个大于 0.9 时，才将配置的惩罚值写入 `discrete_penalty`，其余情况写入 0（[gym_manipulator.py#L462](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L462)，[hil_processor.py#L431](../../../lerobot/src/lerobot/processor/hil_processor.py#L431)）。

例如，目标位置与位置上限均为 100 时，若反馈仍为 5，则两个比值为 1 和 0.05，触发惩罚；若反馈已达 95，则两个比值为 1 和 0.95，成本为零。因此，即使开合指令次数相同，反馈时刻的差异也会改变成本。要确定该成本是否进入 [[algorithms/rl/sac|离散 Bellman 目标]]，还需核对以下三个环节：

| 环节 | 默认配置与作用 |
|---|---|
| 环境配置 | `GripperConfig.gripper_penalty=0.0`，覆盖成本处理步骤自身的默认值（[configs.py#L276](../../../lerobot/src/lerobot/envs/configs.py#L276)） |
| 经验回放 | `discrete_penalty` 作为附加字段单独保存，回合累计奖励只汇总 `reward` |
| SAC 更新 | 仅额外的价值网络更新会将附加字段传给离散分支。默认 `utd_ratio=1` 时，唯一的更新批次省略该字段（[sac_algorithm.py#L220](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L220)） |

> [!NOTE] 夹爪惩罚的触发意图与作用边界
> 由于 `GripperVelocityToJoint` 将闭合与张开映射到位置上下限两端，一侧小于 0.1、另一侧大于 0.9 的条件实质上只惩罚开合切换指令，而放行保持原状或重复同向指令。此外，`discrete_penalty` 仅在配置非零且 `utd_ratio>1` 时进入离散 Q 目标，既不计入回合累计奖励，也不影响连续平移分支的价值估计。

## 4. 示范录制与在线学习

示范录制与在线采集都将步进前的观测、选定的高层动作及步进后的奖励配成一条记录。两条路径在初始动作、回合边界和重录处理上有所区别。其中，终止与截断的存储方式直接决定了 SAC 在计算目标值时是否保留后继状态的价值估计。

| 比较项 | 示范录制 `control_loop` | 在线采集 `act_with_policy` |
|---|---|---|
| 接管前的动作 | 零平移，启用夹爪时附加保持命令 1（[gym_manipulator.py#L707](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L707)） | 当前策略根据观测给出的建议 |
| 单步记录 | 保存旧观测、选定动作和新奖励；动作按轴顺序排列，夹爪启用时增加第 4 列并另存惩罚（[test_gym_manipulator.py#L96](../../../lerobot/tests/rl/test_gym_manipulator.py#L96)） | 同时保存旧观测和新观测，附加信息包括夹爪惩罚与接管标志（[actor.py#L359](../../../lerobot/src/lerobot/rl/actor.py#L359)） |
| 回合结束 | 写入 `next.done = terminated or truncated` | 分别保存 `done` 与 `truncated`，任一为真即发送整回合经验 |
| 手柄重录事件 | 清空当前回合缓存，重新录制（[gym_manipulator.py#L761](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L761)） | 结束当前回合，所采集的经验仍会发送给训练端 |

以第 3 节的超时步为例，若 `done=False` 且 `truncated=True`，在线 SAC 仍从后继状态自举，即在即时奖励之外保留折扣后的后继价值。录制器则会把同一步写成 `next.done=True`，训练时按终止步处理，目标值中只保留即时奖励。

> [!NOTE] `terminated` 与 `truncated` 的自举语义差异
> MDP 中，`terminated=True` 表示任务到达无后续收益的吸收终态，须由 $1-d=0$ 截断后继价值；`truncated=True` 仅因时限切分回合，状态仍有后续价值，故在线 SAC 保留 $d=0$ 自举。示范录制将其合并为 `next.done=True` 后，超时步若 $r=0,\gamma=0.99,V_{\rm soft}(s')=0.8$，目标值会由 $0.792$ 降至 $0$，形成人为价值断崖。

训练端将全部有效转移写入在线池。若已配置示范数据集，还会将接管步另写入示范池。因此，第 1 节的三步回合为在线池增加 3 条记录，为已有示范池增加 1 条记录。人工接管既改变了策略随后访问的状态，也使纠正动作有机会从两个回放池中被抽取，增加其参与价值回归的频率（[learner.py#L983](../../../lerobot/src/lerobot/rl/learner.py#L983)）。

> [!NOTE] 纠正动作在 SAC 中的作用
> SAC 计算策略损失时，会在采样状态上按当前策略重新采样动作，损失中没有针对 `is_intervention` 的行为克隆项。若示范池只追加接管步，相邻记录可能来自不同时间段；用下一条记录恢复后继观测时就可能发生错配（详见 [[algorithms/rl/replay|双池采样与错配反例]]）。

## 5. 自主成功率与评估条件

采集端分别统计一个回合内是否发生过接管，以及接管步数占总步数的比例。第 1 节的三步回合中，只有第 1 步由操作员接管，因此 `Episode intervention=1`、`Intervention rate=1/3`。虽然累计奖励为 1，且最后一步由策略独立完成，这次成功仍包含人工纠正的贡献（[actor.py#L341](../../../lerobot/src/lerobot/rl/actor.py#L341)）。

干预率也无法反映接管动作对任务成败的重要程度。例如，在一个 100 步的回合中，若操作员只在第 99 步夹紧物体，干预率仅为 1%，但抓取能否成功可能就取决于这一步。比较自主能力时，应在相同评估条件下单列全程无干预的成功回合，并同时记录接管步数、回合长度和结束原因。

> [!NOTE] 异步采集与参数同步带来的生效延迟
> 采集端在单个回合内固定使用本地权重，回合结束时先检查参数队列并装载最新快照，随后才序列化上传本回合经验（详见 [[architecture/training/reinforcement|在线强化学习架构]]）。因此第 $k$ 回合的人工纠正无法影响第 $k+1$ 回合，即便学习端及时更新并下发，新权重最早也在第 $k+2$ 回合生效；在线日志曲线始终滞后于学习端最新参数，评估自主能力须单独固定权重测试。

### 5.1 图像裁剪与回合对齐

在线处理器按相机键裁剪图像，设置 `resize_size` 后会缩放所有视角。离线转换工具 `crop_dataset_roi` 则只对裁剪参数中列出的图像键执行裁剪与缩放。比较离线分类结果与在线奖励时，应先核对各视角的裁剪区域及输出尺寸，再检查回合首尾图像与奖励行的对应关系（[crop_dataset_roi.py#L220](../../../lerobot/src/lerobot/rl/crop_dataset_roi.py#L220)）。

> [!WARNING] 离线裁剪时的回合错位
> 离线转换先追加当前帧，再检查回合编号是否切换。因此，原本分属两个回合的 `A0,A1 / B0,B1` 可能被写成 `A0,A1,B0 / B1`。若异常集中在回合边界，应先检查下一回合首帧是否误入上一回合，再判断奖励分类器是否误判（[crop_dataset_roi.py#L230](../../../lerobot/src/lerobot/rl/crop_dataset_roi.py#L230)）。

### 5.2 评估入口与动作执行顺序

教程示例先执行策略动作，再读取接管事件，并将刚才的策略动作写入记录。实机采集路径则在环境步进前完成动作替换。比较两条路径的接管数据时，应将同一步的策略建议、手柄命令和记录动作逐项对齐，确认奖励所对应的动作（[hilserl_example.py#L156](../../../lerobot/examples/tutorial/rl/hilserl_example.py#L156)）。

> [!WARNING] LeRobot 0.7.2 的评估入口
> 评估入口 `rl.eval_policy.main` 访问了环境配置未声明的 `pretrained_policy_name_or_path`，还将 `make_robot_env` 返回的二元组整体传给了评估循环。复用时需明确策略权重来源，解包后将环境对象传入循环，并沿用采集端的观测处理、动作转换与成功判定规则（[eval_policy.py#L57](../../../lerobot/src/lerobot/rl/eval_policy.py#L57)，[eval_policy.py#L39](../../../lerobot/src/lerobot/rl/eval_policy.py#L39)）。通信协议与权重生效时机见 [[architecture/training/reinforcement|在线强化学习架构]]。
