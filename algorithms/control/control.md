# 真机控制：目标跟踪、反馈与控制周期

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/control/index|推理调度与真机控制卷]] · [[algorithms/control/kinematics|上一章：运动学与旋转]]

在 LeRobot 0.7.2 中，真机控制以各机型的 `send_action()` 为入口，将策略或遥操作器提交的目标转换为电机命令。以每秒提交 30 个目标为例，SO 从臂在每次调用时直接写入关节位置，YAM 则由独立线程以默认 100 Hz 根据反馈跟踪最近的目标。Unitree G1 还可通过步行或全身控制器，结合实时姿态与输入历史生成关节命令。

## 1. 关节目标的相对限幅与绝对限位

策略输出的动作需要按训练时的参考系还原为关节目标（见 [[algorithms/training/index|数据、优化与微调卷]]）。即使相邻动作块已通过 [[algorithms/control/rtc|实时动作分块（RTC）]] 平滑衔接，同一个目标在连续两个控制周期内仍可能产生不同的命令，因为驱动会根据最新的实测位置重新确定允许的运动范围。

设单个关节的实测位置为 $q$，上层请求的目标为 $r$，允许命令偏离实测位置的最大距离为 $d$。相对限幅以本次测量值为中心，将位置误差限制在 $[-d,d]$ 内。记限幅后的命令为 $u$，则 `ensure_safe_goal_position` 对每个关节分别计算（[utils.py#L141](../../../lerobot/src/lerobot/robots/utils.py#L141)）：

$$
u=q+\operatorname{clip}(r-q,-d,d).
$$

> [!NOTE] 相对步进限幅与速率限制的区分
> 上式以当前实测位置 $q$ 为中心按每步固定距离 $d$ 裁剪，属于步进限幅而非时间尺度无关的速率限制。因此，相同的 $d$ 在控制频率加倍时对应加倍的理论角速度；同时因命令始终锚定在 $q\pm d$ 内，关节受阻时不会产生误差积分累积（windup）。后文第 2.2 节则将按时间步长缩放的速率限制与跟踪误差带结合使用。

例如，取 $r=40^\circ$、$q=10^\circ$、$d=5^\circ$，首轮命令为 15°。若下一轮关节只到达 11°，新命令为 16°；若关节卡在 10°，后续命令始终为 15°。只有在关节每轮都能跟上命令且距目标至少还有 5° 时，每步 5° 的推进量在 30 Hz 和 60 Hz 下才分别对应 150°/s 和 300°/s。

> [!NOTE] 限幅上限的单位与关节名称
> 浮点数表示各关节共用的非负上限，字典则须与本次参与限幅的目标具有相同的键集合。上限沿用驱动对外提供的单位，例如 SO 的臂关节可用度，夹爪则用 0 到 100 的行程值。若限幅前后的目标相差超过 $10^{-4}$，驱动会记录警告。
>
> 按关节设置上限时，应以传入限幅函数的名称为准。SO 从臂在限幅前去掉 `.pos` 后缀，LeKiwi 则同时保留 `arm_` 前缀与 `.pos` 后缀，因此两者的上限字典采用不同的键名（[so_follower.py#L206](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L206)，[lekiwi.py#L369](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi.py#L369)）。

绝对限位将目标约束在关节允许的角度范围内。当实测位置已经越界时，这个范围可能与相对限幅区间完全分离。设关节上限为 90°、实测位置为 100°、请求目标为 80°、相对上限为 3°，则相对限幅区间为 97° 至 103°。此时两项约束无法同时满足，最后施加的约束决定了输出（[openarm_follower.py#L283](../../../lerobot/src/lerobot/robots/openarm_follower/openarm_follower.py#L283)，[rebot_b601_follower.py#L325](../../../lerobot/src/lerobot/robots/rebot_b601_follower/rebot_b601_follower.py#L325)）。

| 机型 | 第一次裁剪 | 第二次裁剪 | 最终命令的含义 |
|---|---|---|---|
| OpenArm | 绝对限位后仍为 80° | 相对限幅至 97° | 允许关节从越界位置逐步返回 |
| reBot B601 | 相对限幅至 97° | 绝对限位至 90° | 优先将目标置于绝对范围内 |

## 2. MIT 模式下的力矩与轨迹跟踪

在 MIT 模式下，每条 `MitCommand` 包含电机的目标位置、目标速度、反馈增益与前馈力矩。记目标角度和角速度为 $q_d,\dot q_d$，实测值为 $q,\dot q$，角度用 rad，角速度用 rad/s。在下一条命令到达前，电机持续根据两项跟踪误差和前馈项计算请求力矩 $\tau$，单位为 N·m（[mit_control.py#L50](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L50)）：

$$
\tau=\tau_{\rm ff}+K_p(q_d-q)+K_d(\dot q_d-\dot q).
$$

> [!NOTE] MIT 模式中 $K_p$、$K_d$ 与 $\tau_{\rm ff}$ 的物理含义
> MIT 模式在电机固件内高频运行局部弹簧-阻尼闭环：$K_p$（N·m/rad）为虚拟扭转刚度，$K_d$（N·m·s/rad）为虚拟阻尼，当 $\dot q_d=0$ 时 $-K_d\dot q$ 用于耗散动能、抑制超调。前馈项 $\tau_{\rm ff}$ 抵消已知负载；若缺少重力前馈，按 1.962 N·m 重力矩与 $K_p=80$ 计算，关节须下垂约 $0.0245$ rad（1.41°）才能输出等量保持力矩。

位置增益 $K_p$ 决定单位角度偏差产生的回复力矩，速度增益 $K_d$ 抑制速度偏差，前馈项 $\tau_{\rm ff}$ 用于补偿可预估的负载。取 $K_p=80$、$K_d=5$，若位置误差为 0.05 rad，目标速度为零，实测速度为 0.2 rad/s，前馈为 2 N·m，则请求力矩为 $2+4-1=5$ N·m。驱动量化、执行器限流和机械接触还会影响实际输出。

> [!WARNING] OpenArm 的速度与力矩字段
> `use_velocity_and_torque=True` 会在动作声明中增加 `.vel` 和 `.torque`，但 `send_action` 只提取 `.pos`。增益按关节索引选取，可用 `custom_kp/custom_kd` 按名称覆盖。核对下发元组 `(kp, kd, 目标角度, 0, 0)` 可见，目标速度与前馈力矩均为零，角度由 Damiao 驱动在编码时换算（[openarm_follower.py#L303](../../../lerobot/src/lerobot/robots/openarm_follower/openarm_follower.py#L303)，[damiao.py#L439](../../../lerobot/src/lerobot/motors/damiao/damiao.py#L439)）。

### 2.1 YAM 与 Metal 的目标更新

YAM 与 Metal 将目标更新和轨迹跟踪分在两个线程中。上层按名称提供六个关节和一个夹爪的完整目标，驱动将各项转换为内部单位，检查数值是否有限，再按关节限位与夹爪行程裁剪。`set_target()` 将结果提交给控制线程，`send_action()` 返回这份裁剪后的目标（[yam_follower.py#L484](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L484)，[metal_follower.py#L436](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L436)）。

控制线程分别保存实测状态 `state`、最近的目标 `_target` 和当前周期的命令 `_command`。一次目标更新后，控制线程可以连续多次读取反馈，逐步将命令移向目标。因此，即使两台机械臂采用相同的控制频率，关节的推进速度与跟踪误差仍可分别设置（[config_yam_follower.py#L45](../../../lerobot/src/lerobot/robots/yam_follower/config_yam_follower.py#L45)，[config_metal_follower.py#L47](../../../lerobot/src/lerobot/robots/metal_follower/config_metal_follower.py#L47)）。

| 参数 | YAM 默认值 | Metal 默认值 |
|---|---:|---:|
| 控制频率 | 100 Hz | 100 Hz |
| 关节命令推进速度上限 | 17°/s | 90°/s |
| 夹爪推进速度上限（每秒全行程数） | 12 | 2.4 |
| 关节跟踪误差带 | ±8.5° | ±8.5° |
| 单次反馈超时 / 目标超时 | 0.2 s / 1.0 s | 0.3 s / 1.0 s |
| 使能前六轴相对零位的允许偏差 | ±11.5° | ±11.5° |
| 前三轴 $K_p$ | 80、80、80 | 100、100、100 |

> [!NOTE] 位置和速度的单位
> 启用 `use_degrees` 时，前六轴的位置在度与弧度之间转换，夹爪开度在百分比与全行程比例之间转换，速度也按相同系数换算。关闭该选项后，接口直接以 rad 表示关节角，以 0 到 1 表示夹爪开度，相应速度单位为 rad/s 和每秒全行程数（[yam_follower.py#L113](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L113)）。

### 2.2 控制周期与命令推进量

连接时，初始零位只用于使能前的姿态检查。控制器将首次测得的位置同时作为起始目标和保持命令，使关节从实际姿态开始跟踪。随后每轮控制先读取电机反馈，按当前姿态计算重力补偿，再在锁的保护下更新状态并生成命令，最后逐个电机发送（[mit_control.py#L622](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L622)，[mit_control.py#L657](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L657)）。

记本轮与上轮开始时刻为 $t,t_{\rm prev}$，上一步命令为 $u_{t-1}$，关节上、下限为 $h,l$，最大推进速度为 $v_{\max}$，跟踪误差带的半宽为 $b$。每轮先限制用于计算步长的时间间隔，再以旧命令为起点向目标推进，最后按本轮反馈修正命令。`_track_step` 的计算顺序为（[mit_control.py#L379](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L379)）：

$$
\begin{aligned}
\Delta t &= \min(t-t_{\rm prev},0.05\ {\rm s}),\qquad r'=\operatorname{clip}(r,l,h),\\
u' &= u_{t-1}+\operatorname{clip}(r'-u_{t-1},-v_{\max}\Delta t,v_{\max}\Delta t),\\
u'' &= \operatorname{clip}(u',q-b,q+b),\\
u_t &= \operatorname{clip}(u'',\min(l,q),\max(h,q)).
\end{aligned}
$$

> [!NOTE] 时间步长截断与越界安全区间
> 将 $\Delta t$ 上限截断为 0.05 s，是为了在宿主线程因调度抖动延迟（如 120 ms）时防止推进量 $v_{\max}\Delta t$ 瞬间放大。末行裁剪区间取 $[\min(l,q),\max(h,q)]$ 而非固定 $[l,h]$：当实测位置 $q$ 已超出上限 $h$ 时，区间上界临时放宽至 $q$，既阻止命令继续向外越界，又避免命令一步跳回 $h$ 造成力矩冲击。

中间量 $u'$ 限制命令向目标推进的速度，$u''$ 将命令约束在实测位置附近。最后一步允许已经越界的关节逐步返回，同时避免命令比实测位置越界更远。夹爪同样按速度上限推进，随后只将开度裁剪到 $[0,1]$，接触时的夹持力由独立的受阻检测与限力机制调节。

| YAM 的运行条件 | 起作用的约束 | 命令变化 |
|---|---|---|
| 正常周期为 10 ms | 以 17°/s 推进 | 单轮最多向目标推进 0.17° |
| 调度延迟使间隔增至 120 ms | 计算步长时最多计入 50 ms | 单轮最多向目标推进 0.85° |
| 关节卡在 0°，持续请求 30° | 跟踪误差带为 ±8.5° | 命令逐步增至 8.5° 后保持不变 |

> [!WARNING] 外力扰动与反馈越界
> 外力突然推开机械臂时，误差带会随实测位置移动。将命令拉回误差带的修正量可能很大，使最终命令的变化量超过本轮的推进步长。若关节角的越界幅度大于 0.15 rad，或夹爪开度超出标定范围的幅度大于全行程的 10%，读取反馈时即会报错（[mit_control.py#L313](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L313)）。

### 2.3 重力补偿与空闲模式

对于固定基座机械臂，重力补偿估算维持当前姿态所需的静态关节力矩。以质量为 1 kg、质心距转轴 0.2 m 的单连杆为例，连杆水平时重力矩幅值约为 $1\times9.81\times0.2=1.962$ N·m，垂直时则接近零。在远端加装相机会改变质量分布，因此即使关节角保持不变，所需的补偿力矩也会改变。

重力补偿函数 `GravityCompensation.torques` 接收以弧度表示的关节角及额外的模型关节位置，更新运动学状态后，按指定的关节名称顺序返回静态补偿力矩。为了计入夹爪开合引起的质量分布变化，YAM 将开度映射到模型中的两个夹爪关节，每个关节的最大位移为 0.0475 m（[kinematics.py#L202](../../../lerobot/src/lerobot/model/kinematics.py#L202)，[yam_follower.py#L504](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L504)）。

> [!NOTE] 各轴补偿力矩的上限
> 控制器将各轴力矩乘以 `gravity_factors` 后限幅。YAM 的上限为 25 N·m（[mit_control.py#L436](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L436)，[yam_follower.py#L64](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L64)）。Metal 六轴的上限依次为 1、25、10、3、1、0.5 N·m。为使缩放后的力矩满足各轴限制，Metal 将各上限除以对应系数（分母最小取 $10^{-6}$），用所得范围预先裁剪模型力矩（[metal_follower.py#L67](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L67)，[metal_follower.py#L466](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L466)）。

上层目标超过 `command_timeout_s` 未更新时，控制器将目标和当前命令都设为实测位置。`hold` 模式继续跟踪该位置；`float` 模式将臂关节的 $K_p$ 置零，保留较小的阻尼、重力补偿及按配置启用的库仑摩擦补偿 $\tau_c\operatorname{sign}(\dot q)$。若操作者移动了浮动的机械臂，恢复跟踪时命令从新的实测位置开始推进（[mit_control.py#L420](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L420)，[mit_control.py#L612](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L612)）。

## 3. 夹爪限力与阻抗控制

### 3.1 基于位置偏差的夹持力调节

夹爪接触物体后，继续减小目标开度会增大位置误差，进而增大电机力矩。YAM 与 Metal 利用这一关系，通过调节位置目标间接控制夹持力。控制器对最近 0.1 s 内的力矩先求均值再取绝对值，结合电机转速判断夹爪是否受阻。进入和解除受阻状态采用不同的力矩阈值，形成滞回，减少临界点附近的反复切换（[mit_control.py#L171](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L171)）。

| 状态变化 | 判定条件 | 控制方式 |
|---|---|---|
| 进入受阻状态 | 力矩均值的绝对值大于 0.5 N·m，且电机速度幅值小于 0.3 rad/s | 按夹持力上限调整位置目标 |
| 解除受阻状态 | 目标开度大于当前开度，或力矩均值的绝对值小于 0.2 N·m | 恢复跟踪开度命令 |

设目标夹持力为 $F$，手指行程为 $L$，电机角行程为 $S$。将夹持力换算为电机力矩并加上 0.3 N·m 的摩擦补偿，得到 $\tau_{\lim}=FL/|S|+0.3$。例如，取 $F=50$ N、$L=0.096$ m、$|S|=4$ rad，力矩上限为 1.5 N·m。Metal 的旋转夹爪在换算中令两个行程相互抵消，最终采用配置的保持力矩（[metal_follower.py#L102](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L102)）。

受阻期间，记电机实测力矩为 $\tau_{\rm measured}$。按静止时 MIT 控制律 $\tau\approx K_p(q_d-q)$，沿运动方向先从上次位置目标减去 $|\tau_{\rm measured}|/K_p$，即可估算电机力矩为零时的接触位置，再加上 $\tau_{\lim}/K_p$，得到使虚拟弹簧平衡力矩等于 $\tau_{\lim}$ 的新目标。为避免目标突变，控制器以系数 0.1 做一阶滤波，逐步接近该目标，最后将结果限制在标定行程内。

### 3.2 reBot B601 的夹爪阻抗控制

reBot B601 的两类电机都将对外提供的夹爪角度限制在 −270° 至 0°，但驱动采用的控制模式和角度方向约定有所不同。以 RS 电机为例，目标角度从外部坐标转换到电机坐标时要先反号，再由度换算为弧度，因此 −90° 对应电机侧的 $+\pi/2$ rad（[motor_family.py#L80](../../../lerobot/src/lerobot/robots/rebot_b601_follower/motor_family.py#L80)，[motor_family.py#L127](../../../lerobot/src/lerobot/robots/rebot_b601_follower/motor_family.py#L127)）。

| 电机系列 | 默认夹爪模式 | 默认参数 |
|---|---|---|
| DM | `FORCE_POS` | 速度 900°/s，力矩比例 0.07 |
| RS | `MIT_IMPEDANCE` | 角度方向系数 −1，运动与保持力矩上限分别为 3.5 和 1.0 N·m |

RS 阻抗控制根据相邻目标角度之差与时间间隔估计目标速度，将本轮估计值的 0.3 倍与上轮滤波值的 0.7 倍相加，再将结果限制到 ±3 rad/s。记处理后的目标速度为 $\dot r_f$，反馈包中的电机速度为 $\dot q$，当前力矩上限为 $\tau_{\max}$。在此控制律中，$\tau_c$ 表示上层计算的夹爪力矩命令（[rebot_b601_follower.py#L410](../../../lerobot/src/lerobot/robots/rebot_b601_follower/rebot_b601_follower.py#L410)）：

$$
\tau_c=\operatorname{clip}\bigl(K_p(r-q)+K_d(\dot r_f-\dot q),-\tau_{\max},\tau_{\max}\bigr).
$$

选择力矩上限时，控制器另用相邻两次**实测位置之差**除以时间间隔来估计速度，首帧差分速度取零。速度幅值大于 0.25 rad/s 时使用运动上限，否则使用保持上限。例如，取默认夹爪增益 $K_p=12$，位置误差为 0.2 rad，速度项为零，则裁剪前的力矩为 2.4 N·m，静止时实际请求的力矩为 1.0 N·m。

> [!WARNING] 上层阻抗计算与电机增益
> RS 通过位置差分选择力矩上限，阻尼项则使用反馈包中的速度。由于上层已计算位置误差产生的力矩，下发时电机侧的位置增益为零，另设阻尼为 1.5，并传入上式的力矩命令。若读取反馈失败，驱动会先尝试将夹爪力矩置零并关闭全臂扭矩，再向上层传递异常（[rebot_b601_follower.py#L379](../../../lerobot/src/lerobot/robots/rebot_b601_follower/rebot_b601_follower.py#L379)）。

## 4. 双臂执行时序与故障处理

双臂交接物体时，同一帧的左右臂目标可能先后生效。BiSO、BiOpenArm 和 BiRebotB601 按左右前缀拆分动作，依次调用两台从臂。若左臂命令已发出而右臂通信失败，左臂仍可能按新目标运动。单个数据集帧号无法反映这一时差，分析交接误差时需分别记录两条总线的发送时刻（[bi_so_follower.py#L138](../../../lerobot/src/lerobot/robots/bi_so_follower/bi_so_follower.py#L138)，[bi_openarm_follower.py#L146](../../../lerobot/src/lerobot/robots/bi_openarm_follower/bi_openarm_follower.py#L146)，[bi_rebot_b601_follower.py#L138](../../../lerobot/src/lerobot/robots/bi_rebot_b601_follower/bi_rebot_b601_follower.py#L138)）。

BiYam 和 BiMetal 为两臂的控制线程设置共享故障事件。任一臂报告故障后，两个线程都会在循环入口或向下一台电机发送命令前检测到该事件，停止后续发送。正常运行时，两臂仍分别接收目标，各自依据反馈与控制周期生成命令，因此故障联动和同步执行是两项独立的要求（[bi_yam_follower.py#L59](../../../lerobot/src/lerobot/robots/bi_yam_follower/bi_yam_follower.py#L59)，[bi_metal_follower.py#L59](../../../lerobot/src/lerobot/robots/bi_metal_follower/bi_metal_follower.py#L59)）。

> [!NOTE] 共享故障事件的清除时机
> 两臂连接完成后，驱动先清除一次共享故障事件，再准备并启动两个控制器。第一条线程一旦启动，就可能在第二条线程启动前检测到反馈异常。若此时再次清除事件，第一臂刚报告的故障就会丢失，第二臂也就失去了停止发送的依据。

### 4.1 反馈超时与控制线程监测

单次总线读取会检查电机反馈是否及时到达。除此之外，每次读取状态或设置新目标时，驱动还会检查控制线程上次更新反馈的时刻。设单次反馈超时为 $t_{\rm feedback}$，控制频率为 $f_{\rm control}$。若距上次更新已超过 $2t_{\rm feedback}+1/f_{\rm control}$，驱动会设置故障事件并报错（[mit_control.py#L637](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L637)）。

| 监测对象 | YAM 默认阈值 | Metal 默认阈值 | 超时后的行为 |
|---|---:|---:|---|
| 上层目标更新 | 1.0 s | 1.0 s | 线程继续发送保持或浮动命令 |
| 单次电机反馈 | 0.2 s | 0.3 s | 读取失败，触发控制线程的故障处理 |
| 控制线程更新反馈 | 0.41 s | 0.61 s | 读取状态或设置目标时报告线程故障 |

### 4.2 电机失联与断开连接

YAM 在使能前检查每台电机的 CAN 超时设置，要求计数大于零且不超过 8000。每个计数单位为 50 µs，因此允许的最长超时为 400 ms。控制线程因故障停止发送后，电机依靠自身的超时机制关闭扭矩。若仅有上层目标超时，控制线程仍在周期性发送命令，电机的 CAN 超时计时会持续刷新（[yam_follower.py#L517](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L517)）。

Metal 电机在通信中断后可能继续执行最后一条命令。启用 `HOLD_WHEN_UNSAFE` 时，故障处理程序会根据最新反馈确认哪些关节仍处于使能状态，尝试向这些关节发送当前位置保持命令，并将夹爪增益置零。对于缺少近期反馈、无法确认状态的关节，原命令仍可能生效（[metal_follower.py#L233](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L233)）。

> [!WARNING] Metal 断开连接后的保持力矩
> 正常断开时，六轴以 30°/s 与配置速度中的较小值为上限返回零位。控制器须连续五次收到六轴的新反馈，且每次各轴距零位均不超过 3°、速度幅值均不超过 5°/s，才确认已静止。若无法确认，默认继续保持，交互终端需明确输入 `RELEASE` 才会在此时释放扭矩。即使 CAN 已关闭，电机仍可能施加保持力矩（[metal_follower.py#L499](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L499)）。

## 5. LeKiwi 的车体速度与三轮运动学

### 5.1 平移与旋转命令的合成

LeKiwi 的全向底盘接收两个平移速度分量和一个旋转角速度。键盘分别控制两个平移轴，手柄则限制平移合速度。因而即使两者在单轴上都能请求 0.3 m/s，斜向运动时的速度幅值也会不同。平移与旋转叠加后，这一差异还会改变各轮达到速度上限的时刻（[keyboard_base_processor.py#L70](../../../lerobot/src/lerobot/processor/keyboard_base_processor.py#L70)，[gamepad_base_processor.py#L45](../../../lerobot/src/lerobot/processor/gamepad_base_processor.py#L45)）。

| 输入方式 | 平移规则 | 默认平移速度 | 默认旋转速度 |
|---|---|---|---|
| 键盘 | 调速键由松开转为按下时切换档位，各轴分别将正向与反向按键值相减 | 三档为 0.1、0.2、0.3 m/s，最高档斜向可达 $0.3\sqrt 2$ m/s | 三档为 30、60、90°/s |
| 手柄 | 两个摇杆分量 $x,y$ 同除以 $\max(1,\sqrt{x^2+y^2})$，再按速度上限缩放 | 合速度上限为 0.3 m/s | 独立限制在 ±40°/s |

记车体平移速度为 $v_x,v_y$，将 `theta.vel` 从度每秒换算为 rad/s 后记为 $\omega$。底盘逆运动学按左、后、右轮排列，轮半径 $r=0.05$ m，底盘半径 $R=0.125$ m。将平移速度分别投影到方向角为 $150^\circ,-90^\circ,30^\circ$ 的三个滚动方向，再为每轮加上旋转产生的线速度 $R\omega$，可得原始轮速计数向量 $c$（[lekiwi.py#L229](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi.py#L229)）：

$$
c=\frac{4096}{2\pi r}
\begin{bmatrix}
-\sqrt{3}/2&1/2&R\\
0&-1&R\\
\sqrt{3}/2&1/2&R
\end{bmatrix}
\begin{bmatrix}v_x\\v_y\\\omega\end{bmatrix}.
$$

> [!NOTE] 三轮全向运动学矩阵的几何来源与可逆性
> 矩阵第 $i$ 行 $[\cos\alpha_i,\sin\alpha_i,R]$ 对应滚动角 $\alpha_i\in\{150^\circ,-90^\circ,30^\circ\}$：全向轮允许垂直方向自由滑移，轮缘线速度等于平移投影加旋转项 $R\omega$。系数 $4096/(2\pi r)$ 按轮周长将线速度换算为每秒计数；三轮 $120^\circ$ 对称排布使行列式为 $\frac{3\sqrt 3}{2}R\approx 0.325\ne 0$，矩阵可逆以反算车体速度。

### 5.2 轮速饱和与速度回读

若任一分量的幅值超过 3000，驱动先将三个分量同时乘以 $3000/\max_i|c_i|$，再四舍五入为整数。由于车体速度与轮速之间是线性映射，统一缩放可以在取整前保持平移与旋转的比例。式中的 4096 表示速度换算所用的每圈计数，串口位置与角度换算采用的分母则为 4095。

| 车体运动请求 | 缩放前的轮速计数（近似值） | 下发计数（左、后、右） | 理想无滑移速度 |
|---|---|---|---|
| 纯前进 0.1 m/s | $(-1129,0,1129)$ | $(-1129,0,1129)$ | 约 0.1 m/s |
| 纯前进 0.3 m/s | $(-3387,0,3387)$ | $(-3000,0,3000)$ | 约 0.266 m/s |
| 纯旋转 90°/s | $(2560,2560,2560)$ | $(2560,2560,2560)$ | 90°/s |

回读时，驱动将 `Present_Velocity` 换算为轮缘线速度，再乘以上式中三阶矩阵的逆矩阵，将结果中的角速度转回度每秒。由此估计的是当前轮速对应的车体速度。若车轮打滑，对该速度积分得到的轨迹仍会偏离底盘的实际运动轨迹（[lekiwi.py#L284](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi.py#L284)）。

> [!NOTE] 速度请求与驱动返回值
> `send_action()` 先写入机械臂位置，再写入轮速。返回字典中的底盘字段沿用输入的车体速度，因此在上例中，返回的 `x.vel` 仍可为 0.3 m/s，而由饱和后的轮速反算只能得到约 0.266 m/s。判断速度偏差的来源时，应同时比较请求值、下发计数与轮速回读值（[lekiwi.py#L381](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi.py#L381)）。

> [!WARNING] 远程控制的停车时机
> 主机看门狗只在收到命令且成功调用驱动后刷新计时。若间隔超过默认的 500 ms，主机调用 `stop_base()` 将轮速置零，机械臂的扭矩释放须单独处理。由于超时检查在主机循环中执行，循环阻塞会推迟检查和停车时刻（[lekiwi_host.py#L79](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi_host.py#L79)，[config_lekiwi.py#L79](../../../lerobot/src/lerobot/robots/lekiwi/config_lekiwi.py#L79)）。

## 6. Unitree G1 的步行与全身控制

Unitree G1 可以在上层动作与关节命令之间加入学习得到的控制器。LeRobot 按类名选择控制器，加载上游导出的 ONNX 模型，在本地构造输入、维护历史并解码关节目标。其中，GR00T 步行控制器根据摇杆和机身状态控制腿与腰，处理图像、语言与操作动作的模型另见 [[algorithms/vla/groot|GR00T 操作策略]]（[unitree_g1.py#L102](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L102)）。

底层状态的采集周期与控制器的推理周期可以不同。设备默认每 4 ms 轮询一次底层状态，只有收到新消息才更新 29 个电机的状态、惯性测量单元（IMU）读数和无线遥控数据。控制器按各自的 `control_dt` 读取状态与输入快照，据此计算并发布下一组关节目标（[unitree_g1.py#L222](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L222)）。

| 控制器 | 目标频率 | 单次网络输入 | 发布的关节目标 |
|---|---:|---|---|
| GR00T | 50 Hz | 6 帧观测，每帧 86 维 | 腿与腰共 15 轴 |
| Holosoma | 200 Hz | 100 维，含上次输出与左右步态相位 | 腿与腰共 15 轴 |
| SONIC | 50 Hz | 64 维连续 token 与 10 帧历史，共 994 维 | 全身 29 轴 |

> [!WARNING] 单位姿态下的四元数顺序歧义
> 重力方向的计算采用 `wxyz` 顺序。单位姿态 `(1,0,0,0)` 得到 `(0,0,-1)`，误传 `xyzw` 顺序的 `(0,0,0,1)` 恰好也得到相同结果。验证时可改用绕 $x$ 轴旋转 90° 的姿态：令 $a=\sqrt{2}/2$，正确输入 $(a,a,0,0)$ 得到 $(0,-1,0)$，误传 $(a,0,0,a)$ 则得到 $(0,0,-1)$（[g1_utils.py#L73](../../../lerobot/src/lerobot/robots/unitree_g1/g1_utils.py#L73)）。

### 6.1 GR00T 的平衡与步行模型切换

步行控制器 `GrootLocomotionController` 将摇杆输入组合为三维命令 $c=(ly,-lx,-rx)$，依次表示前后平移、左右平移和转向。高度命令默认为 0.74，按住按钮 0 或 4 时，每个控制周期分别增加或减少 0.001，并限制在 0.50 至 1.00。单帧输入按以下顺序排列（[gr00t_locomotion.py#L141](../../../lerobot/src/lerobot/controllers/unitree_g1/gr00t_locomotion.py#L141)）。

| 切片 | 维度 | 输入及缩放方式 |
|---|---:|---|
| `0:7` | 3 + 1 + 3 | 按 `(2,2,0.25)` 缩放的摇杆命令、高度、三维朝向命令 |
| `7:13` | 3 + 3 | 乘以 0.25 的机身角速度、重力方向 |
| `13:71` | 29 + 29 | 各关节相对默认角的偏差、乘以 0.05 的关节速度 |
| `71:86` | 15 | 上一轮网络输出 |

六帧观测按从旧到新的顺序拼成 `(1,516)`，重置时历史帧补零。模型选择依据**缩放前**的命令范数：$\|c\|<0.05$ 时使用平衡模型，达到或超过阈值时使用步行模型。例如 $c=(0.03,0.04,0)$ 在数学上恰好位于切换点。网络输出乘以 0.25 后加上前 15 轴的默认角，得到腿与腰的 `.q` 目标。手臂虽由其他命令驱动，其实测运动仍参与步行推理（[gr00t_locomotion.py#L193](../../../lerobot/src/lerobot/controllers/unitree_g1/gr00t_locomotion.py#L193)）。

> [!NOTE] 人形控制器的残差动作、重力投影与历史回传
> 本节及后文的 Holosoma、SONIC 均预测相对默认站姿的缩放残差（如乘以 0.25 加默认角），交由底层关节 PD 环执行：相比 50 Hz 直接出力矩，位置残差配合高频 PD 更易吸收触地冲击且输出零中心化。输入中的重力方向是机身系下的单位重力投影，提供与偏航无关的倾角信息；回传上一轮输出则帮助策略感知滞后并平滑过渡。

### 6.2 Holosoma 的步态相位与手臂反馈

Holosoma 以 `CONTROL_DT=0.005` 设定控制周期，每轮显式更新左右步态相位。站立时两侧相位均为 $\pi$，从站立转为行走时重设为 $(0,\pi)$，持续行走时每轮推进 $2\pi\times0.005/0.5=0.02\pi$。由于增量按循环次数累积，若实际控制频率持续低于 200 Hz，真实时间内的步态周期就会延长（[holosoma_locomotion.py#L47](../../../lerobot/src/lerobot/controllers/unitree_g1/holosoma_locomotion.py#L47)）。

摇杆的三个控制轴分别设有死区，幅值不超过 0.1 的分量归零，两个平移分量再限制到 ±0.3。例如，只有 `ly=0.08` 时，GR00T 已选择步行模型，Holosoma 仍将该轴置零。为减少手臂遥操作对步行的干扰，Holosoma 还将手臂位置替换为默认角、速度置零，使输入中的手臂位置偏差和速度均为零（[holosoma_locomotion.py#L151](../../../lerobot/src/lerobot/controllers/unitree_g1/holosoma_locomotion.py#L151)）。

| 输入切片 | 维度 | 按拼接顺序排列的特征 |
|---|---:|---|
| `0:29` | 29 | 上一轮网络输出 |
| `29:35` | 3 + 1 + 2 | 机身角速度、转向命令、平移命令 |
| `35:37` | 2 | 左右步态相位的余弦 |
| `37:95` | 29 + 29 | 关节角偏差、关节速度 |
| `95:100` | 3 + 2 | 重力方向、左右步态相位的正弦 |

> [!NOTE] 模型选择与输出维度
> 加载函数提供 `fastsac` 与 `ppo` 两种模型文件，构造器默认选择 `fastsac`，并从模型元数据读取控制增益。网络接收 100 维输入，输出裁剪至 ±100 后保留全部 29 项供下一轮使用。生成关节目标时，控制器将输出乘以 0.25 再加上默认角，只发布前 15 项（[holosoma_locomotion.py#L90](../../../lerobot/src/lerobot/controllers/unitree_g1/holosoma_locomotion.py#L90)，[holosoma_locomotion.py#L195](../../../lerobot/src/lerobot/controllers/unitree_g1/holosoma_locomotion.py#L195)）。

### 6.3 SONIC 的连续动作 token 与全身解码

全身控制器 `SonicWholeBodyController` 接收的 `motion_token.0.pos` 至 `motion_token.63.pos` 共同表示一个 64 维连续潜变量。`observation_state()` 返回最近一次解码的 token，首轮使用模型元数据中的 `neutral_token`。初始化、保持与回零时应沿用这一约定，全零向量会解码出不同的姿态（[sonic_whole_body.py#L127](../../../lerobot/src/lerobot/controllers/unitree_g1/sonic_whole_body.py#L127)）。

同一个 token 在不同姿态下可以产生不同的关节目标，因为每次解码还要读取最近 10 帧的历史。每帧包含 3 维机身角速度、29 维关节相对位置、29 维关节速度、29 维上次输出和 3 维重力方向。将各组历史与当前 token 拼接后，解码器的输入维度为（[sonic_whole_body.py#L191](../../../lerobot/src/lerobot/controllers/unitree_g1/sonic_whole_body.py#L191)）：

$$
64+10(3+29+29+29)+10\times3=994.
$$

| 输入切片 | 维度 | 内容 |
|---|---:|---|
| `0:64` | 64 | 当前动作 token |
| `64:94` | 10 × 3 | 机身角速度 |
| `94:384` | 10 × 29 | 关节相对默认角的位置偏差 |
| `384:674` | 10 × 29 | 关节速度 |
| `674:964` | 10 × 29 | 各帧对应的上一次网络输出 |
| `964:994` | 10 × 3 | 重力方向 |

> [!WARNING] 历史帧与关节的排列顺序
> 缓存将最新帧放在首位，构造输入时则按物理量分组，每组内部从旧到新排列。逐帧拼接全部物理量也会得到 `(1,994)`，但网络会将部分速度分量误作位置等其他量。输入关节按 `MUJOCO_TO_ISAACLAB` 取索引，输出残差按逆置换 `ISAACLAB_TO_MUJOCO` 恢复关节顺序，再逐轴乘以 `action_scale` 并加上 `default_angles`。

### 6.4 关节命令的发布与复位

启用控制器后，`send_action()` 更新共享输入，并从动作中提取手臂的 `.q` 字段直接发布。若动作中没有手臂目标，更新输入后即可返回，控制器线程会按自身周期发布相应的关节目标。直接发布手臂命令时，若启用了重力补偿，计算臂力矩所用的姿态由本轮目标角和未指定关节的原有命令共同组成（[unitree_g1.py#L583](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L583)，[unitree_g1.py#L361](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L361)）。

复位与启动分别处理两段运动：复位使机器人从实测姿态回到默认姿态，启动则使直接发布的关节命令从原有值平滑过渡到上层给出的新目标。复位期间，设备持有控制锁，避免控制器线程同时发布目标；完成后清理控制器内部历史，并为启动插值做好准备（[unitree_g1.py#L663](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L663)，[unitree_g1.py#L713](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L713)）。

| 阶段 | 起点与目标 | 默认时序 |
|---|---|---|
| 真机复位 | 实测关节位置向默认姿态线性插值 | 3 s，每步 4 ms，共 750 步，权重从 0 到 $749/750$ |
| 仿真复位 | 复位环境并直接发布默认姿态 | 跳过真机的复位插值 |
| 启动插值 | 各关节原有命令向本轮目标过渡 | 从第一条进入直接发布分支的动作开始计时，持续 2 s |

> [!WARNING] 共享输入跨周期保留
> 单独调用 SONIC 的 `run_step` 时，只有 64 个键齐全才会替换 token。设备层的 `_update_controller_action` 则逐键更新共享字典。收到过完整向量后，局部更新会使新旧分量组成一个键齐全的向量；省略此前非零的摇杆键也会使旧值继续生效。`controller.reset()` 重置的是控制器内部历史，排查新回合的首个动作时还应检查设备层保留的输入快照（[unitree_g1.py#L620](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L620)）。

## 7. 目标保持与人工接管

### 7.1 保持命令与实际运动

部署层的 `ThreadSafeRobot` 用同一把锁串行执行观测读取、动作发送与保持操作。若驱动声明 `supports_command_hold`，`configure_hold()` 将后续保持操作委托给机身的 `hold()`。否则，驱动须声明 `supports_position_hold`，动作键集合须非空且所有键均以 `.pos` 结尾（[robot_wrapper.py#L27](../../../lerobot/src/lerobot/rollout/robot_wrapper.py#L27)，[robot_wrapper.py#L108](../../../lerobot/src/lerobot/rollout/robot_wrapper.py#L108)）。

首次发送命令之前，位置保持从最近的观测缓存中提取各执行器的位置，要求字段完整且数值有限。发送过命令后，保持操作会重发驱动上次返回的目标，其中也包括夹爪。由于目标与实测状态之间可能仍有偏差，判断机器人在保持期间是否继续运动，需要明确各机型保留的动作含义（[robot_wrapper.py#L139](../../../lerobot/src/lerobot/rollout/robot_wrapper.py#L139)）。

| 控制对象 | 保持或停车时的输入 | 对实际运动的影响 |
|---|---|---|
| YAM | 重发上次提交的裁剪后目标 | 刷新目标超时计时，关节仍可继续接近远处的目标 |
| G1 的 SONIC 控制器 | 保留最近的连续 token | 内层按不断更新的历史解码，关节目标仍可变化 |
| LeKiwi 底盘 | 明确发送零速度 | 动作中包含速度键，单纯保持臂关节位置无法停车 |

### 7.2 主从臂的姿态对齐

人工接管时，主臂与从臂的初始姿态差会直接反映在第一条遥操作命令中。平滑交接根据主臂的反馈特征和扭矩接口选择对齐方向：若主臂提供非空的反馈特征且支持启用和关闭扭矩，可驱动主臂靠近给定姿态；否则，可驱动从臂逐步靠近操作者给出的目标（[control_utils.py#L191](../../../lerobot/src/lerobot/common/control_utils.py#L191)，[control_utils.py#L221](../../../lerobot/src/lerobot/common/control_utils.py#L221)，[control_utils.py#L246](../../../lerobot/src/lerobot/common/control_utils.py#L246)）。

> [!NOTE] 平滑交接的物理动机与对齐方向选择
> 若策略交由人工接管时直接下发主臂当前位姿，两者姿态差 $u_1-u_0$ 会作为阶跃输入进入 PD 或 MIT 闭环，产生 $K_p(u_1-u_0)$ 量级的力矩尖峰或触发跳变保护。优先驱动有源主臂对齐从臂，可在交接期间保持任务侧从臂静止、避免碰撞工作空间物体；仅当主臂无主动扭矩接口时，才退而由从臂经插值缓慢移向操作者姿态。

两条路径都采用线性插值。设过渡时长为 $T$，发送频率为 $f$，则插值区间数为 $n=\max(\lfloor Tf\rfloor,1)$。第 $i$ 步的命令为 $u_i=(1-i/n)u_0+(i/n)u_1$，等号右侧的 $u_0$ 和 $u_1$ 分别表示起点和终点。步号 $i$ 从 0 取到 $n$，因此发送序列包含两个端点。完整切换过程见 [[architecture/runtime/rollout|策略执行与接管]]。

> [!WARNING] 对齐期间的从臂超时
> 两种插值都会阻塞调用线程。驱动主臂对齐时，该线程只向主臂发送反馈。若从臂也依靠同一线程刷新命令，插值期间的发送间隔可能超过从臂的超时阈值。排查接管时的意外停顿，应比较从臂最后一次成功接收命令的时刻、对齐持续时间与设备的目标超时设置。

### 7.3 执行偏差的定位

定位执行偏差时，可按时间分别记录上层请求、驱动返回值、实际下发命令与传感器反馈，找出偏差首次出现的环节。上层目标本身已有偏差时，可沿 [[algorithms/control/kinematics|运动学与逆解]] 检查双臂目标的生成过程；目标正确而下发值异常时，应先对照 [[architecture/hardware/embodiment|机器人和遥操作器]] 核实字段、单位及各机型的控制方式。

| 现象 | 优先比较的量 | 判别依据 |
|---|---|---|
| 加快目标更新后关节推进仍慢 | 相邻实测位置、命令与目标之差、控制周期间隔 | 相对限幅随实测位置移动，独立控制线程还会限制每轮推进量 |
| 双臂在交接时错位 | 两臂各自的发送时间与反馈时间 | 同一帧的目标可能先后到达两条总线 |
| 底盘速度低于请求值 | 缩放前的最大轮速计数、下发计数与回读速度 | 计数饱和会使三轮共同减速；轮速与实际位移不符时再检查打滑 |
| 保持或复位后仍有运动 | 最近的位置目标、控制器输入快照与新反馈 | 位置跟踪可能尚未结束，保留的摇杆命令或 token 也可能继续参与解码 |
