# 人工干预如何进入强化学习：从接管动作到 HIL-SERL
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/rl/index|强化学习卷]] · [[algorithms/reward/index|下一卷：奖励与数据质量]]

策略正把夹爪向右送，人接管后把它向左移开，随后任务成功。训练样本该写“向右”还是“向左”？如果写策略原始输出，价值网络就会把人纠正后的结果归给导致危险的动作。LeRobot 的实机路径在动作处理器里完成选择，同时保存选中的高层动作；随后才进行运动学变换、执行和奖励判定。

[Luo 等的 HIL-SERL 论文](https://arxiv.org/abs/2410.21845) 和[作者项目页](https://hil-serl.github.io/) 区分三种人提供的信息：成功与失败图像训练二分类奖励模型，完整示范给出解决任务的轨迹，在线接管补充策略实际会到达的困难状态。下文沿本地 `gym_manipulator` 和 `rl.actor` 两条调用路径，看它们分别如何进入学习。

## 先把动作、控制权和任务结果分开

设策略给出连续分量经过后处理后的动作 $a_t^\pi$，人提供 $a_t^h$，接管事件为 $I_t$。在手柄提供有效命令的实机分支中，

$$
a_t^{\rm selected}=
\begin{cases}
a_t^h & I_t=1,\\
a_t^\pi & I_t=0.
\end{cases}
$$

[`GamepadTeleop.get_action`](../../../lerobot/src/lerobot/teleoperators/gamepad/teleop_gamepad.py#L100) 读出 `delta_x, delta_y, delta_z` 和可选夹爪；[get_teleop_events](../../../lerobot/src/lerobot/teleoperators/gamepad/teleop_gamepad.py#L149) 单独读取是否接管和回合结束事件。实机动作链先把[命令写进附加数据](../../../lerobot/src/lerobot/processor/hil_processor.py#L131)，再把[事件合入 info](../../../lerobot/src/lerobot/processor/hil_processor.py#L171)。是否接管由事件决定，手柄位移为零也可以表示人主动要求停住。

[`InterventionActionProcessorStep`](../../../lerobot/src/lerobot/processor/hil_processor.py#L514) 在接管开启且命令非 `None` 时替换动作。字典按 $x,y,z$ 顺序打包，缺失轴补零，启用夹爪时缺失类别补 1。[夹爪约定](../../../lerobot/src/lerobot/teleoperators/gamepad/teleop_gamepad.py#L37) 是 `0=闭合，1=保持，2=张开`。然后处理器把选中的向量再[写回附加数据](../../../lerobot/src/lerobot/processor/hil_processor.py#L556) `complementary_data["teleop_action"]`。因此自主步也有 `teleop_action`；计算干预率要读 `TeleopEvents.IS_INTERVENTION`。

以下是进入动作处理器后的手算例。设启用夹爪、`terminate_on_success=True`，环境基础奖励为零，暂不接分类器和时间限制。

| 步 | 策略建议 | 手柄与事件 | 留给学习的动作 | 奖励、结束 |
|---|---|---|---|---|
| 0 | `(0.2,0,0,1)` | 无接管 | `(0.2,0,0,1)` | `0, False` |
| 1 | `(0.4,0,0,0)` | 接管，`delta_x=-0.3`，保持 | `(-0.3,0,0,1)` | `0, False` |
| 2 | `(0,0,0,0)` | 解除接管，标记成功 | `(0,0,0,0)` | `1, True` |

若第 1 步输入观测是 $s_1$，纠正后观察到 $s_2$，核心训练记录是 $(s_1,(-0.3,0,0,1),0,s_2)$。这个回合 `Episode intervention=1`，`Intervention rate=1/3`，累计奖励为 1。[采集端](../../../lerobot/src/lerobot/rl/actor.py#L341) 分别维护“本回合是否发生过接管”和“有多少步在接管”。回合成功与自主成功应分开统计，否则人完成最后一个关键动作也会得到同样的回报。

## 同一个控制向量，到底在哪一层执行

[`HILSerlRobotEnvConfig`](../../../lerobot/src/lerobot/envs/configs.py#L308) 的类型是 `gym_manipulator`，`name` 决定实际环境。[`make_robot_env`](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L307) 返回 `(env, teleop_device)`。实机需要机器人和遥操作器，`name="gym_hil"` 的仿真分支要求两者都为空。两条路径在 [`step_env_and_process_transition`](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L561) 汇合：

```mermaid
flowchart TD
    P[策略建议或录制时的中性动作] --> T[动作处理器选择控制向量]
    H[实机遥操作命令与事件] --> T
    T --> U[保存选中的高层动作]
    T --> X[可选运动学、工作空间限制、关节目标]
    X --> E[环境执行并返回观测]
    E --> M[合并奖励、终止、截断和事件]
    U --> M
    M --> O[环境处理器：观测、时限、可选奖励]
    O --> R[录制一帧或追加一条在线经验]
```

**实机。** `RobotEnv` 从总线电机顺序构造 `agent_pos`，同时保留具名关节位置和相机 `pixels`。`step` [按电机顺序发送关节目标](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L258)，再读观测，基础奖励为 0，两个结束标记都为假。要把手柄四元组转成这些目标，需要看[实机处理链的构造条件](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L494)。

1. 配置 `inverse_kinematics` 时，先[拆平移与夹爪](../../../lerobot/src/lerobot/processor/delta_action_processor.py#L44)，再用[位移范数大于 $10^{-3}$](../../../lerobot/src/lerobot/processor/delta_action_processor.py#L96) 判断是否启用平移。这里的 `enabled` 是运动阈值，与接管事件独立。
2. `EEReferenceAndDelta` 优先用上一轮 `IK_solution`，否则读关节反馈，做正运动学得到参考位姿。启用时[按各轴步长缩放](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L119)，未启用时保持上一个目标。若 $x$ 方向步长设为 0.02 米，上例的 $-0.3$ 给出 $-0.006$ 米期望位移。
3. `EEBoundsAndSafety` 先裁到工作空间，再[比较相邻目标位移](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L233)。默认上限 0.05 米且 `raise_on_jump=True`，越限会抛错。`GripperVelocityToJoint` 把类别 $k$ 转成 $-(k-1)P_{\max}$，在这条链中速度因子为 1，加到末关节并[裁到位置范围](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L439)。若当前位置为 25、上限 100，三个类别对应目标 100、25、0。
4. [逆运动学](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L330) 使用前一次解作为后续初值。最终动作改为电机顺序的关节目标；附加数据里仍保留平移与夹爪类别。抵达边界时，回放中的高层命令与实测位移可以不同，判断是否真的移动要看新观测。

两个开关组合尤其容易误用。实机没有配置逆运动学时，动作链跳过上述转换，而 `RobotEnv.step` 仍按电机取值；末端四元组通常与关节目标宽度、单位都不匹配。启用逆运动学但设置 `use_gripper=False` 时，拆分步骤省略 `gripper`，下一步却[直接 pop 该键](../../../lerobot/src/lerobot/processor/delta_action_processor.py#L102)，会触发缺键错误。更多运动学细节见 [[algorithms/methods/kinematics|末端与关节之间的变换]]。

**Gym-HIL。** [仿真处理链](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L381) 把动作转为数组传给环境，环境返回后，`GymHILInfoAdapterStep` 把字符串 `is_intervention` 映射为事件枚举，`GymHILTeleopDataAdapterStep` 把 `info` 中的 `teleop_action`、`discrete_penalty` [复制到附加数据](../../../lerobot/src/lerobot/processor/hil_processor.py#L325)，再[转回张量](../../../lerobot/src/lerobot/processor/gym_action_processor.py#L95)。这时环境报告的执行动作可以覆盖步进前的建议。接入其他仿真器时，动作与事件必须来自同一步；只报告接管标志会让采集端仍可能保存原建议。

## 奖励、结束和超时由谁决定

动作处理器先将 `reward` 设为 `float(success)`，并写入

$$
d_{\rm command}=\text{terminate\_episode}\lor(\text{terminate\_on\_success}\land\text{success}).
$$

手柄上的失败和重录都会触发 `terminate_episode`。即使处理器已写入结束标志，[单步函数仍先调用 env.step](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L566)，然后把环境奖励和命令奖励相加，对两端 `done`、`truncated` 分别做逻辑或。停止回合的事件本身不提供硬件急停语义。合并 `info` 时先保留环境字典，再让动作处理器里的 `TeleopEvents` 枚举键覆盖对应条目。

### 成功分类器看到哪张图

[基础观测转换](../../../lerobot/src/lerobot/processor/observation_processor.py#L71) 把相机 `uint8` 图像转成 `[1,C,H,W]`、范围 `[0,1]`。实机可添加[关节速度和电流](../../../lerobot/src/lerobot/rl/joint_observations_processor.py#L67)、末端位姿，再按相机键[裁剪和缩放](../../../lerobot/src/lerobot/processor/hil_processor.py#L217)。关节速度首帧为零，随后按 $(q_t-q_{t-1})/\Delta t$ 计算；这里 $\Delta t=1/\text{fps}$，控制周期超时时用的是设定间隔。

配置 `reward_classifier.pretrained_path` 后，实机环境处理器会在[裁剪之后、最终设备搬运之前](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L448) 调用奖励分类器。分类器从自己的配置按图像键取输入，二分类时按[严格大于阈值](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L290) 判成功；多分类时返回最大类别，外层把[接近 1 的返回值](../../../lerobot/src/lerobot/processor/hil_processor.py#L644) 当成功。判成功会把奖励**覆盖为** `success_reward`，并可置 `done=True`；判失败保留先前的奖励和终止位。

例如阈值 0.8，`success_reward=2`，操作员已标成功，环境奖励为 0。分类概率恰为 0.8 时先前的 1 保留；概率 0.81 时结果为 2。若关闭 `terminate_on_success`，多帧连续判成功可反复获得奖励，此时回合总回报不再是一次成败指示量。分类器输入与策略预处理各有路径；若模型已移至加速器，要检查送入 `predict_reward` 的图像设备，因为[该步骤](../../../lerobot/src/lerobot/processor/hil_processor.py#L611) 直接传入图像，后面的设备处理器尚未执行。二分类训练见 [[algorithms/reward/classifier|成功奖励分类器]]。

### 时间限制连复位观测也计数

配置 `reset` 后，两个环境分支都安装时限步骤，上限为 $\lfloor\texttt{control\_time\_s}\times\texttt{fps}\rfloor$。[复位函数](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L609) 清空两个处理器后立即把首个观测送过环境处理器。新建 transition 的 [`truncated` 默认是 False](../../../lerobot/src/lerobot/processor/converters.py#L207)，因此也会触发[时限计数加一](../../../lerobot/src/lerobot/processor/hil_processor.py#L298)。例如 2 秒、10 Hz，上限 20；若没有其他结束信号，复位观测计 1，第 19 次 `env.step` 后计到 20 并截断。

### 夹爪成本与成功奖励在哪里分流

实机仅在有夹爪配置、启用夹爪且给出 `max_gripper_pos` 时[添加成本步骤](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L462)。它拿步进后的原始夹爪位置与处理后动作的最后一项，各除以位置上限。若一者小于 0.1、另一者大于 0.9，才把配置成本写为 `discrete_penalty`。例如目标 100、上限 100，反馈仍为 5 时触发，反馈已到 95 时为零。这个信号取决于反馈时刻，和简单地数开关指令不同。参见[判定式](../../../lerobot/src/lerobot/processor/hil_processor.py#L431)。

环境 [GripperConfig](../../../lerobot/src/lerobot/envs/configs.py#L276) 默认惩罚为 0.0，会覆盖处理步骤类本身的默认值。惩罚随附加字段进入回放，独立于回合累计奖励。SAC 仅在额外的 critic 更新中把它传给离散分支；默认 `utd_ratio=1` 时唯一一批[省略附加字段](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L220)。所以要核查夹爪学习，应同时看环境成本值、回放字段、更新批次与[[algorithms/rl/sac|离散 Bellman 目标]]。

## 同一段纠正如何进入两种数据源

**示范录制。** [`control_loop`](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L707) 每步先保留旧观测，用零平移和可选的夹爪保持作为中性动作，再经过接管与环境处理。记录由旧观测、选中动作、新奖励、`next.done = terminated or truncated` 组成；若启用夹爪还记录惩罚。选择重录会[清空当前回合缓存](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L761)。已有[录制样例](../../../lerobot/tests/rl/test_gym_manipulator.py#L96) 展示了按轴顺序打包以及可选第四列。

**在线学习。** [`act_with_policy`](../../../lerobot/src/lerobot/rl/actor.py#L359) 使用策略建议作为起点，将 `done` 与 `truncated` 分开记录，任一为真就推送整个列表。在线代码没有录制器的重录清空分支；用手柄发重录事件会结束该回合，经验仍会进入发送路径。learner [把所有有效步写入在线池，把接管步另写入已有示范池](../../../lerobot/src/lerobot/rl/learner.py#L983)。上表三步中，在线池增加 3 条，示范池增加 1 条。超时步若只有 `truncated=True`，在线 SAC 仍自举；录制器写出的同一超时步则作为终止处理。

人影响策略的路径因此有两条：直接改变后续访问到的状态，同时让纠正动作在价值回归中出现得更频繁。当前 SAC 的策略损失在采样状态上重新采动作，没有针对 `is_intervention` 的行为克隆项。只把纠正步追加到示范池还可能破坏后继相邻性，详见 [[algorithms/rl/replay|双池采样与错配反例]]。

## 排查“回报提高了，自主表现却没有改善”

- **先分解回报。** 联合看成功、接管步数、回合长度与结束原因。一个 100 步回合只在第 99 步由人夹紧，干预率仅 1%，仍可能由人决定成败。比较自主能力时，建议单列全程无干预的成功回合和评估条件。
- **再对齐画面与轨迹。** 在线裁剪的参数顺序是 `(top,left,height,width)`。离线 [`crop_dataset_roi`](../../../lerobot/src/lerobot/rl/crop_dataset_roi.py#L220) 按键裁剪；在线若指定 `resize_size`，会缩放所有图像。离线转换还在[追加当前帧后才检测 episode 切换](../../../lerobot/src/lerobot/rl/crop_dataset_roi.py#L230)，例如原本 `A0,A1 / B0,B1` 可能被写成 `A0,A1,B0 / B1`。检查裁剪后的回合首尾及奖励行，可以区分视觉误判和时间对齐错误。
- **核对评估入口。** [教程示例](../../../lerobot/examples/tutorial/rl/hilserl_example.py#L156) 先执行策略动作，再读接管事件并记录该动作；实机主路径在步进前已完成替换。[`rl.eval_policy.main`](../../../lerobot/src/lerobot/rl/eval_policy.py#L57) 还会访问当前环境配置未声明的 `pretrained_policy_name_or_path`，并把 `make_robot_env` 的二元返回值整体当环境传给[评估循环](../../../lerobot/src/lerobot/rl/eval_policy.py#L39)。复用这段代码需要明确策略权重来源、解包环境，并对齐采集端的观测、动作和成功判定处理链。协议与权重生效时机见 [[architecture/reinforcement|在线强化学习架构]]。
