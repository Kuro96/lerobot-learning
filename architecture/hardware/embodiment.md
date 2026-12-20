# 机器人与遥操作器：从动作字典到不同机身
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/hardware/recording|下一章：采集与回放]]

同样叫 `gripper.pos`，SO 的 50 表示校准行程的一半，OpenArm Mini 会把这个读数换成 −32.5°，reBot B601 的公开范围则是 −270° 到 0°。仅让字段名对上，很容易得到一条能发送、但运动方向或幅度错误的控制链。配对时应当分别核对**名字、单位和方向、更新时机、反馈含义**。

## 两个设备接口和中间的处理器

[Robot](../../../lerobot/src/lerobot/robots/robot.py#L104) 声明 `observation_features` 与 `action_features`，分别描述 `get_observation()` 输出和 `send_action()` 输入。[Teleoperator](../../../lerobot/src/lerobot/teleoperators/teleoperator.py#L95) 声明 `action_features` 与 `feedback_features`，分别描述 `get_action()` 输出和 `send_feedback()` 输入。标量通常声明为 `float`，图像用 `(高,宽,通道)`。特征在设备连接前就要可用，动作与观测的列数可以不同。

```mermaid
flowchart LR
    R["机器人"] -->|"原始观测"| O["观测处理器"]
    R -->|"观测供参考"| A["遥操作动作处理器"]
    T["主臂、手柄或手机"] -->|"原始动作"| A
    A -->|"记录用目标"| P["机器人动作处理器"]
    R -->|"实测关节"| P
    P -->|"硬件命令"| R
    R -.->|"按控制流程选择反馈"| T
```

[机器人工厂](../../../lerobot/src/lerobot/robots/utils.py#L28) 与 [遥操作器工厂](../../../lerobot/src/lerobot/teleoperators/utils.py#L36) 对常用机型按 `config.type` 显式分派，余下的调用 [make_device_from_device_class](../../../lerobot/src/lerobot/utils/import_utils.py#L201)，去掉配置类名末尾的 `Config`，在候选模块中寻找设备类。例如 `AsimovConfig` 对应 `Asimov`；`RebotArm102LeaderTeleopConfig` 与实际类名不满足这种简单拼法，工厂有专门分支。加新机型时还要确保配置已被入口导入并注册，参见 [[architecture/operations/extensions|扩展机制]]。

[teleop_loop](../../../lerobot/src/lerobot/scripts/lerobot_teleoperate.py#L217) 每轮都取原始观测，两条动作管线都能使用它。只有开启显示才运行显示用的观测管线。可视化收到遥操作处理后的动作，终端打印的是送入驱动前的字典，`send_action()` 的返回值在这里被丢弃。采集时则另有选择标签的分支，详见 [[architecture/hardware/recording|采集与回放]]。

## 六个同名的位置字段，三种串口机械臂

SO、Koch、OMX 都能给出 `shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll`、`gripper` 六个 `.pos`。假设按这个顺序收到向量 `(0,20,-15,0,10,50)`，要解释第二项，应先看下面的差异。

| 主从组合 | 关节读数与方向 | 从臂的工作模式与边界 |
|---|---|---|
| SO-100 / SO-101 | [主臂](../../../lerobot/src/lerobot/teleoperators/so_leader/so_leader.py#L63)和[从臂](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L72)均为六个 STS3215，ID 1–6。前五轴[主端](../../../lerobot/src/lerobot/teleoperators/so_leader/config_so_leader.py#L30)和[从端](../../../lerobot/src/lerobot/robots/so_follower/config_so_follower.py#L42)默认用度，夹爪为 0–100。 | [位置模式](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L149)，默认 P/I/D 寄存器值 16/0/32；夹爪另设最大扭矩、保护电流与过载扭矩。`max_relative_target` 启用时再读一次位置。 |
| Koch | [主臂](../../../lerobot/src/lerobot/teleoperators/koch_leader/koch_leader.py#L49)用 XL330-M077，臂轴为 −100 到 100，夹爪为 0–100；[校准时反转肘轴](../../../lerobot/src/lerobot/teleoperators/koch_leader/koch_leader.py#L91)。[从臂](../../../lerobot/src/lerobot/robots/koch_follower/koch_follower.py#L55)前两轴 XL430-W250，其余 XL330-M288，默认臂轴也用[行程范围](../../../lerobot/src/lerobot/robots/koch_follower/config_koch_follower.py#L39)。 | [肩部水平转动和腕滚转按整圈校准](../../../lerobot/src/lerobot/robots/koch_follower/koch_follower.py#L121)。臂用扩展位置，夹爪用电流限制的位置控制；肘部另设增益。 |
| OMX | [主臂](../../../lerobot/src/lerobot/teleoperators/omx_leader/omx_leader.py#L50) ID 1–6，[从臂](../../../lerobot/src/lerobot/robots/omx_follower/omx_follower.py#L57) ID 11–16，前三轴 XL430-W250。主臂前五轴为 −100 到 100，[夹爪反向并设置偏移 100](../../../lerobot/src/lerobot/teleoperators/omx_leader/omx_leader.py#L95)。 | [从臂校准](../../../lerobot/src/lerobot/robots/omx_follower/omx_follower.py#L127)写零偏移和完整编码器范围，运行时臂轴用扩展位置。[下发](../../../lerobot/src/lerobot/robots/omx_follower/omx_follower.py#L218)可先设绝对 `joint_limits` 再限相对偏差，默认绝对限幅[关闭](../../../lerobot/src/lerobot/robots/omx_follower/config_omx_follower.py#L42)。 |

上例中的 20 在默认 SO 是 20°，在 Koch 和 OMX 是中点往正端走五分之一的半行程。即使从臂支持 `use_degrees=True`，也要查主臂有没有同步转换。尤其在扩展位置模式，串口[工作模式说明](../../../lerobot/src/lerobot/motors/motors_bus.py#L612)明确指出电机忽略单圈上下限寄存器；完整编码器范围也无法描述连杆的机械干涉。

SO 的[配置注册](../../../lerobot/src/lerobot/robots/so_follower/config_so_follower.py#L56)把两个名字绑到一个配置类，实现末尾的 [SO100Follower 与 SO101Follower](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L228) 也指向同一个类。`robot_type` 源于实例 `name="so_follower"`，区分具体设备要靠 `id`、校准文件与实际装配。[主臂配置](../../../lerobot/src/lerobot/teleoperators/so_leader/so_leader.py#L116)平时释放扭矩，另有使能、禁用以及写回 `Goal_Position` 的反馈入口，支持主动对齐。Koch 和 OMX 主臂能使夹爪产生回弹力，但各自的 `feedback_features` 为空，通用交接助手不会据此驱动整条主臂。

## 从一条不同结构的主臂得到目标

### OpenArm 与 OpenArm Mini：方向、编号和反馈是成对变换

[OpenArm 从臂](../../../lerobot/src/lerobot/robots/openarm_follower/openarm_follower.py#L53) 按关节的发送 ID、接收 ID、型号建立 Damiao 总线，默认七轴加夹爪，[开启 CAN FD](../../../lerobot/src/lerobot/robots/openarm_follower/config_openarm_follower.py#L62)。校准将自然下垂、夹爪合拢的姿态设为电机零点，文件为每个电机记录 [−90° 到 90°](../../../lerobot/src/lerobot/robots/openarm_follower/openarm_follower.py#L194)。实际控制使用 `config.joint_limits`；指定 `side` 会[替换为对应侧的预设](../../../lerobot/src/lerobot/robots/openarm_follower/openarm_follower.py#L72)，`None` 则保留配置值。拿校准文件中的范围解释每个被截断的动作会找错位置。

[同型主臂](../../../lerobot/src/lerobot/teleoperators/openarm_leader/openarm_leader.py#L165) 在手动模式下关闭扭矩，批量读状态，能额外带出速度与力矩。若两端都开 `use_velocity_and_torque`，单臂的特征声明可从 8 扩到 24 项；[从臂命令实现](../../../lerobot/src/lerobot/robots/openarm_follower/openarm_follower.py#L335)仍用位置目标、零目标速度和零前馈力矩。相应地，驱动在这个配置下关闭通用位置保持能力。

[OpenArm Mini](../../../lerobot/src/lerobot/teleoperators/openarm_mini/openarm_mini.py#L36) 用八个串口舵机。它把 `joint_6` 与 `joint_7` 对调，按**原始**电机名查左右侧反号表，夹爪读数乘 −0.65。左侧 `joint_6=12`、`gripper=50` 经 [get_action](../../../lerobot/src/lerobot/teleoperators/openarm_mini/openarm_mini.py#L210) 得到 `joint_7.pos=-12`、`gripper.pos=-32.5`。反馈时 [write_goal_positions](../../../lerobot/src/lerobot/teleoperators/openarm_mini/openarm_mini.py#L227) 先从目标名找回主臂名，再按主臂名反号，夹爪除以 −0.65。右侧反号表不含 `joint_6`，相同读数会给出正的 `joint_7.pos`。

### reBot Arm 102 与 B601：先去整圈，再乘有符号比例

[102 主臂](../../../lerobot/src/lerobot/teleoperators/rebot_102_leader/rebot_102_leader.py#L141) 解锁串口舵机、重置多圈计数，通过 `sync_monitor` 取角度。设期望的从臂区间为 $[a,b]$，有符号比例为 $d$。原始角度应先绕中心 $c=(a+b)/(2d)$ 去掉多余整圈，才映射到从臂：

$$
u=\operatorname{clip}\!\left(d\left[x-360\,\operatorname{round}\!\left(\frac{x-c}{360}\right)\right],a,b\right).
$$

[默认夹爪](../../../lerobot/src/lerobot/teleoperators/rebot_102_leader/config_rebot_102_leader.py#L53) 的 $d=-6$，区间为 $[-270,0]$，原始中心 22.5°。原始 380° 去一圈后为 20°，目标为 −120°。若只根据 $d$ 的符号求中心，会把缩放比例丢掉。主臂[读数异常](../../../lerobot/src/lerobot/teleoperators/rebot_102_leader/rebot_102_leader.py#L180)时记录紧急提示并沿用上次原始角度，初始缓存为零；持续返回同一目标时要核对串口状态。

[B601 从臂](../../../lerobot/src/lerobot/robots/rebot_b601_follower/rebot_b601_follower.py#L146) 另按 `motor_family` 和 `can_adapter` 建立 MotorBridge 控制器。DM 和 RS 在型号、回复地址、方向、夹爪控制上都有差别。上述 −120° 先处于统一的公开坐标，进入 RS 配置后还要[按电机方向翻转](../../../lerobot/src/lerobot/robots/rebot_b601_follower/rebot_b601_follower.py#L272)，反馈再做逆变换。臂轴可用 MIT 或 `POS_VEL`，后者需要各轴速度配置；夹爪有独立的[模式和必需参数检查](../../../lerobot/src/lerobot/robots/rebot_b601_follower/rebot_b601_follower.py#L121)。

[B601 配置展开](../../../lerobot/src/lerobot/robots/rebot_b601_follower/config_rebot_b601_follower.py#L75)先按电机系列选整套默认表。`mit_kp`、`mit_kd` 和 `pos_vel_velocity` 若传单个数，会扩展到全部关节；若传字典，则与型号默认值合并。`joint_limits` 同样支持局部覆盖。`motor_can_ids` 只在整项为空时才复制默认表。因此只写一个关节的增益与只写一个关节的地址，产生的配置完整度不同。

### YAM 和 Metal：七个目标，后台控制器负责追踪

[YAM](../../../lerobot/src/lerobot/robots/yam_follower/config_yam_follower.py#L25) 用 `joint_1` 到 `joint_6` 加 `gripper`，[Metal](../../../lerobot/src/lerobot/robots/metal_follower/config_metal_follower.py#L26) 用解剖位置命名，含独立 `wrist_yaw`。两者开启速度与力矩后都能把电机观测扩为 21 项，动作仍是七个位置。YAM [从控制线程取快照并读取彩色图](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L452)，图像最大年龄指定为 200 ms。Metal 还在[图像读取中处理深度](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L405)。

YAM [只测夹爪两端](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L368)，每端取十个样本，间隔约 20 ms。极差超过 0.03 rad 会中止保存；取中位数、换成度并取整，检查总行程，再由两端次序确定方向。控制器尚未启动时，即使总线已经连接，读取策略观测仍会报错。Metal 的零位保存在电机内，[主臂](../../../lerobot/src/lerobot/teleoperators/metal_leader/metal_leader.py#L44)复用一台从臂，配置为[空闲浮动、夹爪位置增益为零](../../../lerobot/src/lerobot/teleoperators/metal_leader/config_metal_leader.py#L52)，只读出动作特征对应的实测值。浮动依靠重力补偿和阻尼，仍然需要控制线程。

### Homunculus 和 Hope Jr：传感器数量与驱动结构

[Homunculus Arm](../../../lerobot/src/lerobot/teleoperators/homunculus/homunculus_arm.py#L275) 后台取串口最新完整行，要求 21 项，按索引 `19,18,20,17,16,1,0` 重排为肩部三轴、肘和腕部三轴。按关节校准归一化后再做指数滑动平均，系数为 [2/51](../../../lerobot/src/lerobot/teleoperators/homunculus/homunculus_arm.py#L64)。[Hope Jr Arm](../../../lerobot/src/lerobot/robots/hope_jr/hope_jr_arm.py#L49) 的肩俯仰是 SM8512BL，其余六个为 STS3250；[读取时](../../../lerobot/src/lerobot/robots/hope_jr/hope_jr_arm.py#L137)先批读其余六轴，再单读肩俯仰。按名字配对可以避免这处顺序差落到关节上。

[手套](../../../lerobot/src/lerobot/teleoperators/homunculus/homunculus_glove.py#L80)有 16 个信号，先对原始读数做系数 $2/11$ 的指数滑动平均、取整数，再[按行程归一化](../../../lerobot/src/lerobot/teleoperators/homunculus/homunculus_glove.py#L295)。拇指四项直通，其余手指要把屈曲量 $f$ 和外展量 $a$ 混合成桡侧与尺侧两个牵引目标：[转换函数](../../../lerobot/src/lerobot/teleoperators/homunculus/joints_translation.py#L15)给出 $(1-s)f+sa$ 与 $(1-s)f-sa$。食指、中指、无名指 $s=0.3$，小指 $s=0.5$。食指 $f=60,a=20$ 时得到 48 和 36，远端输入另送 `index_pip_dip.pos`。这解释了为什么手套声明里的 `index_mcp_abduction.pos` 在 [get_action 返回前](../../../lerobot/src/lerobot/teleoperators/homunculus/homunculus_glove.py#L332)已变成另一组键。[Hope Jr Hand](../../../lerobot/src/lerobot/robots/hope_jr/hope_jr_hand.py#L74) 的 16 个 SCS0009 才是这组键的目标。

## 双臂如何拆分动作和资源

[BimanualMixin](../../../lerobot/src/lerobot/utils/bimanual.py#L42) 负责公共生命周期：连接左臂再连接右臂，两端都连接才就绪，两端都校准才视为已校准；部分连接失败时尝试清理。断开左臂即使抛错，仍会尝试断开右臂。特征声明与动作路由由具体机型实现。

以 [BiSOFollower](../../../lerobot/src/lerobot/robots/bi_so_follower/bi_so_follower.py#L45) 为例，顶层 ID 为 `pair` 时，两个子臂用 `pair_left`、`pair_right` 分开存校准。每臂六个位置组成 12 个动作。下发时按 `left_`、`right_` 拆字典并去前缀，先后调用两臂，再把返回目标加回前缀。[BiOpenArm](../../../lerobot/src/lerobot/robots/bi_openarm_follower/bi_openarm_follower.py#L146) 还会把同一组可选增益字典传给两臂；[BiRebotB601](../../../lerobot/src/lerobot/robots/bi_rebot_b601_follower/bi_rebot_b601_follower.py#L138) 让每一端按自己的电机配置执行。

相机的所有权和观测命名需要分开看。假设顶层有 `scene`，两臂各有一台 `wrist`。BiSO 让左臂管理 `scene`，拒绝顶层与任一臂的相机同名。[特征声明](../../../lerobot/src/lerobot/robots/bi_so_follower/bi_so_follower.py#L103)和[运行时观测](../../../lerobot/src/lerobot/robots/bi_so_follower/bi_so_follower.py#L124)会产生 `scene`、`left_wrist`、`right_wrist`。另有两个容易漏掉的后果：

- 兼容属性 `robot.cameras` 直接合并两个原始字典。同名 `wrist` 只保留一项，`len(robot.cameras)` 为 2，而观测有三路图像。[按相机数分配写入线程](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L453)时用的是前一个数。
- 若顶层 `scene` 还开启深度，子臂产生 `scene_depth`。前缀判断检查整个键是否属于顶层配置名集合，所以常见配置下派生键变成 `left_scene_depth`。改相机布局时要同时对照配置名、实际观测和训练列。

主臂侧，[BiSOLeader](../../../lerobot/src/lerobot/teleoperators/bi_so_leader/bi_so_leader.py#L102) 同时提供双端扭矩开关和按侧回写；[BiOpenArmMini](../../../lerobot/src/lerobot/teleoperators/bi_openarm_mini/bi_openarm_mini.py#L48) 固定子臂 `side` 并拆分反馈，但双臂包装类没有公开单臂的那对扭矩开关。[BiOpenArmLeader](../../../lerobot/src/lerobot/teleoperators/bi_openarm_leader/bi_openarm_leader.py#L87) 和 [BiRebot102Leader](../../../lerobot/src/lerobot/teleoperators/bi_rebot_102_leader/bi_rebot_102_leader.py#L77) 合并左右读数、反馈特征为空。因此判断可否自动对齐，要看传给[交接助手](../../../lerobot/src/lerobot/common/control_utils.py#L191)的最外层对象。

[BiYam](../../../lerobot/src/lerobot/robots/bi_yam_follower/bi_yam_follower.py#L110) 和 [BiMetal](../../../lerobot/src/lerobot/robots/bi_metal_follower/bi_metal_follower.py#L105) 改写连接流程：先开两条总线、完成必要的校准和相机连接，检查两臂初始位置后再启动控制器。两条线程共享故障事件。[BiMetalLeader](../../../lerobot/src/lerobot/teleoperators/bi_metal_leader/bi_metal_leader.py#L40) 则复用一套浮动的双臂。两端如何停机以及保持力是否持续，见 [[algorithms/control/control|真机控制与安全边界]]。

## 键盘、手柄和手机：原始输入由谁解释

`keyboard` 返回[按下的键到 `None` 的映射](../../../lerobot/src/lerobot/teleoperators/keyboard/teleop_keyboard.py#L130)，释放 Esc 断开后给空字典。因按键集合随时变化，访问其[静态动作特征](../../../lerobot/src/lerobot/teleoperators/keyboard/teleop_keyboard.py#L69)会抛 `NotImplementedError`。`keyboard_ee` [把方向键和左右 Shift 映射为三维增量](../../../lerobot/src/lerobot/teleoperators/keyboard/teleop_keyboard.py#L191)，Ctrl 控制夹爪，还能报告干预等事件。`keyboard_rover` 则直接生成 `linear_velocity` 与 `angular_velocity`。把任一键盘输入直接交给只提取 `.pos` 的从臂，都缺少必要的语义转换。

[GamepadTeleop](../../../lerobot/src/lerobot/teleoperators/gamepad/teleop_gamepad.py#L80) 按 `hidapi_fallback` 在两种读取后端间选择，`get_action()` 更新设备后给出 `delta_x/y/z` 和可选离散夹爪。普通后端[默认死区 0.1、失联回零](../../../lerobot/src/lerobot/teleoperators/gamepad/gamepad_utils.py#L322)，HID 后端[单独处理原始轴](../../../lerobot/src/lerobot/teleoperators/gamepad/gamepad_utils.py#L470)。[事件通道](../../../lerobot/src/lerobot/teleoperators/gamepad/teleop_gamepad.py#L153)把干预、失败或重录引发的终止、成功分开编码，便于 [[algorithms/rl/hil|人工干预学习]] 决定如何切换。

`keyboard_rover` 还有一个容易被忽略的区别。[默认参数](../../../lerobot/src/lerobot/teleoperators/keyboard/configuration_keyboard.py#L62)下，单按 A 或 D 转向会附加 0.3 倍的正向速度；Q 和 E 把线速度清零，原地旋转。X 会覆盖当前的两项速度。[速度调整](../../../lerobot/src/lerobot/teleoperators/keyboard/teleop_keyboard.py#L386)在计算当轮命令之后更新内部幅度，默认每次增加 0.1 线速度幅度、0.06 角速度幅度。按键保持期间会反复进入调整分支。

### 组合遥操作器的一轮执行

以键盘驾驶 LeKiwi、SO 主臂控制机械臂为例：

1. [工厂](../../../lerobot/src/lerobot/teleoperators/utils.py#L40)构造底盘设备与可选臂设备，为底盘查找同名映射。`LeKiwi.arm_action_prefix` 为 `arm_`。手柄当底盘输入时要求关闭夹爪，未指定右摇杆轴时改取横轴；单独用手柄默认取纵轴。
2. [CompositeTeleoperator](../../../lerobot/src/lerobot/teleoperators/composite.py#L86) 合并各子设备输出，重名会立即报错。假设输入有 `w: None`、`arm_elbow_flex.pos: 15`。[键盘映射](../../../lerobot/src/lerobot/processor/keyboard_base_processor.py#L70)只消费值为 `None` 的按键，按默认 QWERTY 最低档生成 `x.vel=0.1`、`y.vel=0`、`theta.vel=0`，保留臂目标。
3. [默认处理器工厂](../../../lerobot/src/lerobot/processor/factory.py#L68)把底盘映射插到已有步骤之前，把 [HoldUncommandedJointsProcessorStep](../../../lerobot/src/lerobot/processor/hold_joints_processor.py#L36) 放在最后。缺少某个位置目标时，它记住**第一次缺失时**的实测值。若肩部先读到 20、后来因负载下垂到 18，仍命令 20。显式目标优先，之后再次缺失仍可能使用原缓存，直到 `reset()`。观测每轮都需要提供对应键。
4. 若有反馈，[组合器按各设备的 `feedback_features` 筛选并去掉前缀](../../../lerobot/src/lerobot/teleoperators/composite.py#L154)。任一设备仍连接就视作还有资源要清理，断开按连接逆序执行。这与双臂必须全部就绪的判断不同。

[手机接口](../../../lerobot/src/lerobot/teleoperators/phone/teleop_phone.py#L509)在 iOS、Android 实现之间分派，输出位置、旋转、使能和夹爪输入。手机示例把这些输入先转换为末端目标，再做逆解。另一个 [Isaac Teleop XR 示例](../../../lerobot/examples/isaac_teleop_to_so101/common.py#L371) 在重新握紧时用实测关节正解重设位置参考，并重置限步与逆解状态；[方向参考](../../../lerobot/examples/isaac_teleop_to_so101/isaac_teleop/clutch.py#L87)沿用上次命令。松开后返回 `None`，由[示例自己的采集循环](../../../lerobot/examples/isaac_teleop_to_so101/record.py#L158)锁存保持姿态，保存的是关节动作。两套示例可得到完全不同的监督标签，具体坐标推导见 [[algorithms/control/kinematics|运动学、旋转与逆解]]。

## 移动平台：同样能转向，命令含义不同

### LeKiwi 的车体速度与网络代理

[LeKiwi](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi.py#L57) 把六个臂舵机和三个轮电机挂在同一串口。校准时只测臂，轮子用整圈范围，配置时分别进入[位置和速度模式](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi.py#L162)。动作与观测的低维部分均为六个臂位置和车体 `x.vel`、`y.vel`、`theta.vel`，单位为 m/s、m/s、°/s。驱动要求三个速度键齐全，深度相机配置会在构造时被拒绝。

[远程主机](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi_host.py#L101)把状态和相机顺序 `_cams` 写入 JSON 首帧，后跟每台相机的原始 JPEG 字节。[客户端](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi_client.py#L168)排空已到消息，只留最后一条，按 `_cams` 严格配对。这个协议与 [[architecture/hardware/devices|ZMQCamera 的图像服务]] 不同。默认轮询 15 ms；[无新消息或整体解析失败](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi_client.py#L235)时沿用上次状态和图像，单张 JPEG 解码失败则该图可能从本次结果中缺失。有效头部缺少状态键时补零。客户端[发送返回值](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi_client.py#L298)由本地输入按固定顺序重建，主机轮速饱和、执行失败等情况要通过主机侧和后续观测排查。

### EarthRover 与 Asimov 的失败处理

[EarthRover Mini Plus](../../../lerobot/src/lerobot/robots/earthrover_mini_plus/robot_earthrover_mini_plus.py#L335) 收两个约定在 −1 到 1 的速度量，缺轴补零。[Rover 键盘](../../../lerobot/src/lerobot/teleoperators/keyboard/teleop_keyboard.py#L390)按 A/D 单独转向时会加一点前进量，Q/E 原地转向，X 覆盖为零。持续按加速键会逐轮增加速度，当前发送函数直接转浮点并提交，缺少最后一道范围裁剪。HTTP [提交助手](../../../lerobot/src/lerobot/robots/earthrover_mini_plus/robot_earthrover_mini_plus.py#L545)用布尔值表达成功，外层仍返回输入。前后摄像头由 HTTP 接口获取，[失败时沿用缓存或全零图](../../../lerobot/src/lerobot/robots/earthrover_mini_plus/robot_earthrover_mini_plus.py#L421)，[遥测](../../../lerobot/src/lerobot/robots/earthrover_mini_plus/robot_earthrover_mini_plus.py#L501)也有缓存与默认值。这里的 `robot.cameras` 为空仍有图像列。

双足 [Asimov](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L92) 同样接受三轴车体速度，但姿态控制与校准由机载系统负责。它要求[固定顺序的 25 个关节](../../../lerobot/src/lerobot/robots/asimov/constants.py#L17)，再加 10 个 IMU 标量及 `mode`、`faulted`，共 37 个非图像观测。连接时按是否有机载视频选择 UDP 或混合连接，并[核对关节次序和首份状态](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L161)。这里 `is_connected` 表示仍持有客户端或相机资源，实际链路在每次读取状态前重新检查。

[状态年龄默认上限 0.5 s](../../../lerobot/src/lerobot/robots/asimov/config_asimov.py#L44)，观测可等 1 s 获取新状态；若机载相机最近一帧超时而改为阻塞取新帧，[恢复后会重读机身状态](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L235)。发送动作时直接要求新鲜状态、无故障且模式为 `MOVE`，拒绝未知键和非有限速度。单条速度命令默认保持 0.25 s，缺失轴归零。与 EarthRover 对比，查示范里连续不变的状态时，先区分设备返回旧值、等待新值和主动报错这三条路径。

## Unitree G1：观测线程、控制线程与外骨骼

[机身表](../../../lerobot/src/lerobot/robots/unitree_g1/g1_embodiments.py#L73) 把 `g1_29` 与 `g1_23` 分开。后者仍按 [29 槽中的稀疏编号](../../../lerobot/src/lerobot/robots/unitree_g1/g1_utils.py#L136) 使用 23 个关节，其中臂部十轴。`kp`、`kd` 和默认角必须含 29 个有限值，闲置槽必须为零。[配置检查](../../../lerobot/src/lerobot/robots/unitree_g1/config_unitree_g1.py#L74)拒绝在 23 轴机身上开 SONIC 或重力补偿，连接时还会[拒绝该机身的仿真模式](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L383)。写入命令时会主动清零非活动槽。

仿真分支选择 SDK 通道并在订阅线程里推进环境；真机分支用 [socket 适配层](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_sdk2_socket.py#L124)，以 PUSH 发送命令、SUB 接收状态，两者都保留最近消息。[机端转发器](../../../lerobot/src/lerobot/robots/unitree_g1/run_g1_server.py#L128)重建底层命令，重算 CRC，按主题写回 DDS。

设备启动订阅线程并连接相机，再[最多等首份状态 10 s](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L422)。增益优先取控制器提供的 `kp`、`kd`，否则沿用配置。驱动[把初始命令角设为实测值](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L443)。有 `default_angles` 的控制器会触发复位，之后才启动控制线程。机身的 [calibrate()](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L376) 是空实现，[is_calibrated](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L629) 固定返回真。下文的外骨骼校准由遥操作器单独管理。

| 路径 | 状态所有权与可见字段 |
|---|---|
| [订阅线程](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L222) | 构造完整 `G1LowState` 后在锁内替换快照。`get_observation()` 展开关节 `.q/.dq/.tau`、IMU、可用的无线遥控字节和相机；默认特征表只取关节 `.q` 与相机。 |
| [控制线程](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L340) | 复制输入字典，用最新底层状态运行 `run_step`。与复位共用控制锁，另用命令锁串行写底层消息。普通步行控制器负责腿和腰，SONIC 负责全身。 |
| [外层 send_action](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L583) | 无控制器时直接发布；有控制器时合并共享输入，另外即时发送臂 `.q`。底层[复用命令消息](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L270)，只更新本次出现的活动关节。 |

[动作声明](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L315) 随控制器而变。无控制器时是所有活动 `.q`；GR00T 或 Holosoma 时是臂 `.q` 加四个摇杆轴和 16 个按键，29 轴机身共 34 项，23 轴机身共 30 项；SONIC 用自己的 64 项 `motion_token.*.pos` 覆盖动作和低维观测声明。底层读取的原始字段仍可用于控制，写入数据集时才按声明筛选。控制器的历史拼接和解码见 [[algorithms/control/control|三个 G1 控制器]]。

[G1 遥操作器](../../../lerobot/src/lerobot/teleoperators/unitree_g1/unitree_g1.py#L131) 要求两侧外骨骼串口一起配置或一起留空。留空时只返回 20 项无线遥控数据。两侧启用时，[串口读取](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_serial.py#L43)取最近的有效 16 通道样本，一份样本同时供正逆解和摇杆使用。摇杆按[静止中心与半量程](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_serial.py#L149)归一化，缺样本沿用上次摇杆值。无线轴任一幅值超过 $10^{-3}$ 或有按键时，[优先选无线源](../../../lerobot/src/lerobot/teleoperators/unitree_g1/unitree_g1.py#L234)。臂逆解默认按上次目标和实际间隔限速 2 rad/s，间隔上限 0.1 s；相隔 20 ms 时每轴最多改 0.04 rad，第一轮没有旧目标。

这里 `send_feedback()` 的作用是[解码 `wireless_remote` 并更新缓存](../../../lerobot/src/lerobot/teleoperators/unitree_g1/unitree_g1.py#L283)。普通[遥操作循环](../../../lerobot/src/lerobot/scripts/lerobot_teleoperate.py#L220)先送反馈再取动作；[采集循环](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L301)先取动作再送反馈，同一份无线输入通常要到下一轮才参与选源。

把 G1 遥操作器接到步行控制器时，有两种不同的动作维度问题：

- **只有无线遥控器**时，20 项输入足以更新摇杆和按键。通用采集却会按机器人声明的 [34 或 30 个名字组帧](../../../lerobot/src/lerobot/utils/feature_utils.py#L133)，取不到臂关节目标就会抛 `KeyError`。需要在采集管线明确提供这些目标，或让动作列与输出一致。
- **双侧外骨骼接 G1-23** 时，[逆解助手](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_ik.py#L355)仍按 G1-29 输出 14 个臂关节。机身按 [G1-23 臂关节表](../../../lerobot/src/lerobot/robots/unitree_g1/g1_utils.py#L123)筛选出十轴，每侧只保留腕滚转，舍去腕俯仰与腕偏航。即使 30 项记录齐全，14 轴模型算出的手部位姿也可能与十轴执行结果有差异。

[真机断开](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L477)时先置停止事件，最多等控制线程 2 s，再尝试[发送零增益、零前馈命令](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L470)，最后等待订阅线程并关闭相机。零增益会失去主动支撑。若等待超时，程序记警告后继续执行，尚在计算的控制线程仍有可能随后发出带增益的命令。判断是否已进入被动状态时还要查最后一次发布及机身反馈。[is_connected](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L633) 只检查是否已有底层快照，连接时的 10 s 限制只针对首份状态。

## 用仿真接口隔离动作契约

[SimRobot](../../../lerobot/src/lerobot/robots/sim_robot/sim_robot.py#L133) 从环境描述取动作名字，严格检查键集合，按名字组出 `(1,A)` 的 `float32` 数组。每发一次动作推进环境一步，已终止或截断时停止推进；`hold()` 只需保持环境停在当前步。它的 [频率检查](../../../lerobot/src/lerobot/robots/utils.py#L110) 要求 `fps × multiplier` 与仿真控制频率一致。G1 自带的仿真则在订阅线程里推进，不能套用“外层不发动作就静止”的假设。两种运行方式与环境描述的关系见 [[architecture/runtime/simulation|仿真架构]]。
