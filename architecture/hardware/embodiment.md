# 机器人与遥操作器：动作映射、状态管理与控制时序

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/hardware/index|硬件与采集卷]] · [[architecture/hardware/devices|上一章：电机与相机]] · [[architecture/hardware/recording|下一章：采集与回放]]

LeRobot 0.7.2 通过 `Robot` 与 `Teleoperator` 两个接口，将机身驱动和操作设备接入遥操作与示范采集循环。机器人负责读取传感器并向执行器发送命令，遥操作器负责采集操作输入并接收反馈。遥操作入口 `teleop_loop` 将同一份机身观测传给两级动作处理器，依次把原始输入转换为可供记录的目标和驱动所需的命令。

## 1. 设备接口与控制周期

### 1.1 特征声明与数据流向

设备在连接前就应能提供特征声明，供采集程序确定数据列。标量通常声明为 `float`，图像以 `(高,宽,通道)` 描述形状，动作与观测的列数可以不同。两类设备都声明 `action_features`，但它在遥操作器一侧描述读出的动作，在机器人一侧描述写入的命令。

| 接口 | 读取方法与输出规格 | 写入方法与输入规格 | 设备持有的状态 | 源码 |
|---|---|---|---|---|
| 机器人 `Robot` | `get_observation()` → `observation_features` | `send_action()` ← `action_features` | 机身连接、关节校准、传感读数与控制器状态 | [robot.py#L104](../../../lerobot/src/lerobot/robots/robot.py#L104) |
| 遥操作器 `Teleoperator` | `get_action()` → `action_features` | `send_feedback()` ← `feedback_features` | 主臂校准、按键或摇杆状态、反馈缓存 | [teleoperator.py#L95](../../../lerobot/src/lerobot/teleoperators/teleoperator.py#L95) |

字段名只确定了数据的对应关系。以 `gripper.pos` 为例，SO 的读数 50 表示夹爪校准行程的一半，OpenArm Mini 将同一读数换算为 −32.5°，reBot B601 对外接受的夹爪角度则为 −270° 到 0°。主从设备配对时，除了核对字段名，还须逐项核对单位、正方向、数值的更新时机和反馈含义。

### 1.2 设备装配与动作处理

机器人工厂和遥操作器工厂按 `config.type` 为常用机型选择构造分支。其余机型由 `make_device_from_device_class` 根据配置类名查找实现：去掉末尾的 `Config`，再到候选模块中查找同名设备类（[robots/utils.py#L28](../../../lerobot/src/lerobot/robots/utils.py#L28)，[teleoperators/utils.py#L36](../../../lerobot/src/lerobot/teleoperators/utils.py#L36)，[import_utils.py#L201](../../../lerobot/src/lerobot/utils/import_utils.py#L201)）。

> [!NOTE] 配置注册与类名匹配
> 按上述规则，`AsimovConfig` 可以直接解析为 `Asimov`。而 `RebotArm102LeaderTeleopConfig` 去掉后缀后仍比设备类名 `RebotArm102Leader` 多出 `Teleop`，因此遥操作器工厂为它设置了专门分支。新增机型还须由入口导入配置类，使其在解析配置前完成注册（详见 [[architecture/operations/extensions|扩展机制]]）。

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

每个遥操作周期都从读取原始观测开始。两级动作处理器直接使用这份观测，只有开启显示时才运行观测处理器。可视化界面呈现第一级输出的遥操作目标，终端打印第二级送入驱动的动作字典。遥操作循环丢弃 `send_action()` 的返回值；采集循环则另有分支选择写入数据集的动作标签（[lerobot_teleoperate.py#L217](../../../lerobot/src/lerobot/scripts/lerobot_teleoperate.py#L217)，详见 [[architecture/hardware/recording|采集与回放]]）。

## 2. 单臂的关节坐标与反馈

### 2.1 SO、Koch 与 OMX 的位置单位

三种串口机械臂都以 `.pos` 表示位置。按 `shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll`、`gripper` 排列时，向量 `(0,20,-15,0,10,50)` 的第二项都对应肩部抬升。按默认配置，SO 的 20 表示 20°，Koch 和 OMX 的 20 则表示关节位于从行程中点到正端的五分之一处。

| 主从组合 | 关节读数与方向 | 从臂的工作模式与边界 | 源码 |
|---|---|---|---|
| SO-100 / SO-101 | 主从臂各有六个 STS3215，ID 均为 1–6。两端前五轴默认以度计，夹爪行程为 0–100。 | 位置模式下 P/I/D 寄存器默认值为 16/0/32。夹爪另设最大扭矩、保护电流与过载扭矩。启用 `max_relative_target` 后，发送前再读一次位置。 | [主臂电机](../../../lerobot/src/lerobot/teleoperators/so_leader/so_leader.py#L63)、[从臂电机](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L72)、[主臂单位](../../../lerobot/src/lerobot/teleoperators/so_leader/config_so_leader.py#L30)、[从臂单位](../../../lerobot/src/lerobot/robots/so_follower/config_so_follower.py#L42)、[位置控制](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L149) |
| Koch | 主臂用 XL330-M077，臂轴范围为 −100 到 100，夹爪为 0–100，校准时反转肘轴。从臂前两轴用 XL430-W250，其余用 XL330-M288，臂轴默认也按行程归一化。 | 肩部水平转动和腕滚转按整圈校准。臂轴采用扩展位置模式，肘部单独设增益；夹爪采用带电流限制的位置控制。 | [主臂电机](../../../lerobot/src/lerobot/teleoperators/koch_leader/koch_leader.py#L49)、[肘轴方向](../../../lerobot/src/lerobot/teleoperators/koch_leader/koch_leader.py#L91)、[从臂电机](../../../lerobot/src/lerobot/robots/koch_follower/koch_follower.py#L55)、[从臂单位](../../../lerobot/src/lerobot/robots/koch_follower/config_koch_follower.py#L39)、[整圈校准](../../../lerobot/src/lerobot/robots/koch_follower/koch_follower.py#L121) |
| OMX | 主臂 ID 为 1–6，前五轴范围为 −100 到 100，夹爪反向并设偏移 100。从臂 ID 为 11–16，前三轴用 XL430-W250。 | 校准时将零位偏移设为 0，写入完整编码器范围。臂轴采用扩展位置模式。发送时先按 `joint_limits` 限制绝对位置，再限制相对偏差；绝对限幅默认关闭。 | [主臂电机](../../../lerobot/src/lerobot/teleoperators/omx_leader/omx_leader.py#L50)、[夹爪方向](../../../lerobot/src/lerobot/teleoperators/omx_leader/omx_leader.py#L95)、[从臂电机](../../../lerobot/src/lerobot/robots/omx_follower/omx_follower.py#L57)、[从臂校准](../../../lerobot/src/lerobot/robots/omx_follower/omx_follower.py#L127)、[限幅次序](../../../lerobot/src/lerobot/robots/omx_follower/omx_follower.py#L218)、[默认限位](../../../lerobot/src/lerobot/robots/omx_follower/config_omx_follower.py#L42) |

> [!WARNING] 扩展位置模式下的机械限位
> 将从臂切换到 `use_degrees=True` 时，须核对主臂是否同步改用角度。扩展位置模式允许电机跨圈转动，电机会忽略单圈位置上下限寄存器。完整编码器范围只描述可读的位置区间，连杆之间的机械干涉还须结合实际装配和关节限位检查（[motors_bus.py#L612](../../../lerobot/src/lerobot/motors/motors_bus.py#L612)）。

SO-100 与 SO-101 的从臂注册名共用一个配置类，`SO100Follower` 与 `SO101Follower` 也指向同一实现。由于 `robot_type` 取自实例的 `name="so_follower"`，定位一台具体设备时，需要将其 `id`、对应的校准文件与实际机械装配关联起来（[config_so_follower.py#L56](../../../lerobot/src/lerobot/robots/so_follower/config_so_follower.py#L56)，[so_follower.py#L228](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L228)）。

主臂能否在控制权交接时主动对齐，取决于它能接收哪些反馈、能否控制扭矩。SO 主臂在手动操作时释放扭矩，交接时可使能扭矩、回写 `Goal_Position`，再禁用扭矩。Koch 和 OMX 主臂的夹爪虽有回弹力，但两者的 `feedback_features` 均为空，通用交接助手无法据此驱动整条主臂（[so_leader.py#L116](../../../lerobot/src/lerobot/teleoperators/so_leader/so_leader.py#L116)）。

### 2.2 OpenArm 的关节限位与 OpenArm Mini 的双向映射

OpenArm 从臂默认由七个臂轴和一个夹爪组成。驱动按各关节的发送 ID、接收 ID 和电机型号建立 Damiao 总线，默认启用 CAN FD。同型主臂在手动模式下关闭扭矩，批量读取关节位置，还可以同时读取速度和力矩（[openarm_follower.py#L53](../../../lerobot/src/lerobot/robots/openarm_follower/openarm_follower.py#L53)，[config_openarm_follower.py#L62](../../../lerobot/src/lerobot/robots/openarm_follower/config_openarm_follower.py#L62)，[openarm_leader.py#L165](../../../lerobot/src/lerobot/teleoperators/openarm_leader/openarm_leader.py#L165)）。

| 环节 | 数据与控制含义 | 源码 |
|---|---|---|
| 电机校准 | 以手臂自然下垂、夹爪合拢的姿态为零点，校准文件为各电机记录 −90° 到 90° 的范围。 | [零点与校准范围](../../../lerobot/src/lerobot/robots/openarm_follower/openarm_follower.py#L194) |
| 运行时限位 | 驱动按 `config.joint_limits` 裁剪目标。指定左侧或右侧 `side` 时，对应侧预设会覆盖传入的限位；`side` 为 `None` 时保留配置值。 | [按侧选择限位](../../../lerobot/src/lerobot/robots/openarm_follower/openarm_follower.py#L72) |
| 命令下发 | 两端均启用 `use_velocity_and_torque` 时，单臂电机特征从 8 项扩至 24 项。从臂仍按位置目标控制，目标速度和前馈力矩均为零，此时驱动关闭通用位置保持功能。 | [从臂命令](../../../lerobot/src/lerobot/robots/openarm_follower/openarm_follower.py#L335) |

OpenArm Mini 用八个串口舵机控制同一组从臂关节。主臂与从臂的第六、第七关节编号互换，左右侧的正方向约定也有差异。反号表始终以**主臂的原始电机名**为索引：读出动作时用改名前的电机名查表，写回反馈时则须先从目标名还原出主臂电机名（[openarm_mini.py#L36](../../../lerobot/src/lerobot/teleoperators/openarm_mini/openarm_mini.py#L36)）。

| 转换方向 | 关节编号与符号 | 夹爪换算 | 源码 |
|---|---|---|---|
| 读取 `get_action()` | 交换 `joint_6` 与 `joint_7` 的目标名，按原名查反号表。`joint_6=12` 在左侧得到 `joint_7.pos=-12`；右侧反号表不含 `joint_6`，故 `joint_7.pos` 为正 12。 | 读数乘 −0.65，`gripper=50` 得到 `gripper.pos=-32.5`。 | [动作映射](../../../lerobot/src/lerobot/teleoperators/openarm_mini/openarm_mini.py#L210) |
| 回写 `write_goal_positions()` | 从目标关节名还原主臂名，再按该侧方向表反号。左侧目标 −12 还原为主臂第六关节的 12。 | 目标角度除以 −0.65，将 −32.5° 还原为 50。 | [反馈映射](../../../lerobot/src/lerobot/teleoperators/openarm_mini/openarm_mini.py#L227) |

### 2.3 reBot Arm 102 与 B601 的多圈角度换算

reBot Arm 102 主臂在配置阶段解锁串口舵机并重置多圈计数，随后通过 `sync_monitor` 读取原始角度。设从臂目标区间为 $[a,b]$，主从臂之间的有符号比例为 $d$。将目标区间的中点换算到主臂坐标，可得中心 $c=(a+b)/(2d)$。对原始角度先减去相对该中心多出的整圈，再缩放并裁剪到从臂区间（[rebot_102_leader.py#L141](../../../lerobot/src/lerobot/teleoperators/rebot_102_leader/rebot_102_leader.py#L141)）：

$$
u=\operatorname{clip}\!\left(d\left[x-360\,\operatorname{round}\!\left(\frac{x-c}{360}\right)\right],a,b\right).
$$

式中，$x$ 为主臂原始角度，$u$ 为从臂公开坐标下的目标角度。默认夹爪配置取 $d=-6$，目标区间为 $[-270,0]$。将区间中点 −135° 除以 −6，得到原始角度中心 22.5°。原始读数 380° 减去一整圈后为 20°，乘以 −6 得到 −120°。若只取 $d$ 的符号，忽略缩放比例，就会把中心误算为 135°（[config_rebot_102_leader.py#L53](../../../lerobot/src/lerobot/teleoperators/rebot_102_leader/config_rebot_102_leader.py#L53)）。

> [!WARNING] 主臂读数异常时的目标重复
> 读取串口失败时，主臂记录紧急停机提示，并用上一次成功读取的原始角度继续计算目标；首次成功读取前，缓存值为零。若操作员移动主臂后目标仍持续不变，应先核查紧急提示和串口状态，确定本轮参与角度换算的读数是否已经更新（[rebot_102_leader.py#L180](../../../lerobot/src/lerobot/teleoperators/rebot_102_leader/rebot_102_leader.py#L180)）。

B601 从臂按 `motor_family` 和 `can_adapter` 建立 MotorBridge 控制器。DM 和 RS 系列各自定义电机型号、回复地址、关节方向与夹爪控制方式。因此，上例的 −120° 到达 RS 驱动后，还要按夹爪电机的方向反号；读取反馈时，驱动再做逆变换，将实测角度还原到公开坐标（[rebot_b601_follower.py#L146](../../../lerobot/src/lerobot/robots/rebot_b601_follower/rebot_b601_follower.py#L146)，[坐标转换#L272](../../../lerobot/src/lerobot/robots/rebot_b601_follower/rebot_b601_follower.py#L272)）。

| B601 配置项 | 展开与校验规则 | 源码 |
|---|---|---|
| 臂轴与夹爪模式 | 臂轴可用 MIT 或 `POS_VEL`，后者要求逐轴配置速度。夹爪独立校验控制模式及其必需参数。 | [模式校验](../../../lerobot/src/lerobot/robots/rebot_b601_follower/rebot_b601_follower.py#L121) |
| 增益、速度和限位 | 先按电机系列选择默认表。`mit_kp`、`mit_kd` 和 `pos_vel_velocity` 的标量值扩展至全部关节，字典值与默认表合并。`joint_limits` 也支持局部覆盖。 | [配置展开](../../../lerobot/src/lerobot/robots/rebot_b601_follower/config_rebot_b601_follower.py#L75) |

> [!NOTE] CAN 地址表的覆盖范围
> `motor_can_ids` 仅在整项为 `None` 时复制该电机系列的默认地址表。若只指定一个关节的增益，其余关节仍可沿用默认增益；若只指定一个关节的地址，配置中就只保留这一项。更换单个电机地址时，需要同时保留其余关节的地址。

### 2.4 YAM 与 Metal 的后台控制器

YAM 与 Metal 都由后台控制器跟踪六个臂轴和一个夹爪的位置目标。启用速度与力矩观测后，每个电机提供位置、速度和力矩，电机观测由 7 项扩至 21 项，动作仍为七个位置。两种机型的差异主要在于关节命名、零位的保存位置以及控制线程向上层提供的观测。

| 机型 | 关节与观测 | 控制状态 | 源码 |
|---|---|---|---|
| YAM | 位置键由 `joint_1` 至 `joint_6` 和 `gripper` 派生。电机读数取自控制线程的最新快照，彩色图像的采集时间距读取时刻不得超过 200 ms。 | 总线连接后还须启动控制器；控制器尚未运行时，读取策略观测会报错。 | [关节表](../../../lerobot/src/lerobot/robots/yam_follower/config_yam_follower.py#L25)、[快照与图像](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L452) |
| Metal | 按关节的解剖位置命名，含独立的 `wrist_yaw`，图像读取还支持深度数据。 | 零位保存在电机内。主臂复用从臂驱动，仅读出动作特征对应的实测值。 | [关节表](../../../lerobot/src/lerobot/robots/metal_follower/config_metal_follower.py#L26)、[深度观测](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L405)、[主臂封装](../../../lerobot/src/lerobot/teleoperators/metal_leader/metal_leader.py#L44) |

YAM 的校准只测量夹爪闭合与张开两个端点，每端采集十个样本，间隔约 20 ms。任一端的样本极差超过 0.03 rad 就中止保存。测量稳定时，驱动取各端的中位数，换算成度并取整，检查总行程后，再依据张开与闭合角度的大小关系确定运动方向（[yam_follower.py#L368](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L368)）。

> [!NOTE] 浮动模式下的控制线程
> Metal 主臂将从臂的空闲模式设为浮动，夹爪位置增益设为零，操作者可以直接移动主臂。此时控制器仍需根据当前姿态计算重力补偿并施加阻尼，因此即使上层只读取关节位置，后台控制线程也须持续运行（[config_metal_leader.py#L52](../../../lerobot/src/lerobot/teleoperators/metal_leader/config_metal_leader.py#L52)）。

### 2.5 Homunculus 与 Hope Jr 的传感器和关节映射

Homunculus 的臂部传感器与手套采用不同的信号处理顺序。臂部先按关节校准结果归一化，再平滑关节位置；手套先平滑原始信号，再按行程归一化。映射到 Hope Jr 时，臂部按关节名对应各轴，手指还要将传感器测得的屈曲和外展转换为两侧的牵引目标。

| 设备 | 读取与转换顺序 | 源码 |
|---|---|---|
| Homunculus Arm | 后台读取串口最新的完整行，要求包含 21 项。按索引 `19,18,20,17,16,1,0` 重排为肩部三轴、肘部一轴和腕部三轴，归一化后做系数为 $2/51$ 的指数滑动平均。 | [串口与索引](../../../lerobot/src/lerobot/teleoperators/homunculus/homunculus_arm.py#L275)、[平滑系数](../../../lerobot/src/lerobot/teleoperators/homunculus/homunculus_arm.py#L64) |
| Hope Jr Arm | 先批量读取六个 STS3250，再单独读取肩俯仰轴的 SM8512BL。按关节名配对可消除该读取顺序与主臂输出顺序的差异。 | [电机型号](../../../lerobot/src/lerobot/robots/hope_jr/hope_jr_arm.py#L49)、[分组读取](../../../lerobot/src/lerobot/robots/hope_jr/hope_jr_arm.py#L137) |
| Homunculus 手套 | 对 16 个原始信号做系数为 $2/11$ 的指数滑动平均，取整数后按行程归一化。 | [信号定义](../../../lerobot/src/lerobot/teleoperators/homunculus/homunculus_glove.py#L80)、[平滑与归一化](../../../lerobot/src/lerobot/teleoperators/homunculus/homunculus_glove.py#L295) |
| Hope Jr Hand | 16 个 SCS0009 接收手套转换后的动作。拇指四项直接传递，其余各指分别接收桡侧、尺侧及远端目标。 | [手部电机](../../../lerobot/src/lerobot/robots/hope_jr/hope_jr_hand.py#L74) |

设屈曲量为 $f$，外展量为 $a$，桡侧和尺侧的牵引目标分别为 $(1-s)f+sa$ 与 $(1-s)f-sa$。食指、中指和无名指取 $s=0.3$，小指取 $s=0.5$。例如食指 $f=60,a=20$ 时，两侧共享的屈曲分量为 42，外展分量为 6，因而两侧目标分别为 48 和 36（[joints_translation.py#L15](../../../lerobot/src/lerobot/teleoperators/homunculus/joints_translation.py#L15)）。

> [!NOTE] 手套声明与动作返回值的键名
> 手套声明中的 `index_mcp_abduction.pos` 表示食指外展量。`get_action()` 返回前，这一分量已参与计算 `index_radial_flexor.pos` 和 `index_ulnar_flexor.pos`，远端输入另送至 `index_pip_dip.pos`。核对手部驱动的输入时，应使用转换后的键名（[homunculus_glove.py#L332](../../../lerobot/src/lerobot/teleoperators/homunculus/homunculus_glove.py#L332)）。

## 3. 双臂的动作路由与资源管理

### 3.1 连接顺序与分侧执行

双臂设备通过 `BimanualMixin` 统一管理两条机械臂的生命周期。默认流程先连接左臂，再连接右臂，两侧都连接后才就绪，两侧都完成校准后才标记为已校准。若连接中途失败，设备会尝试释放已占用的资源；即使断开左臂时发生异常，仍会尝试断开右臂（[bimanual.py#L42](../../../lerobot/src/lerobot/utils/bimanual.py#L42)）。

各机型自行声明特征并分派动作。以 `BiSOFollower` 为例，顶层 `id` 为 `pair` 时，两臂分别以 `pair_left` 和 `pair_right` 保存校准结果。每臂六个位置合成 12 项动作，顶层按 `left_` 和 `right_` 拆分字典、移除前缀，先后调用左右臂，再为两侧返回的目标恢复前缀并合并（[bi_so_follower.py#L45](../../../lerobot/src/lerobot/robots/bi_so_follower/bi_so_follower.py#L45)）。

| 机型 | 双臂设备负责的操作 | 各侧持有或共享的状态 | 源码 |
|---|---|---|---|
| BiOpenArm | 按前缀拆分位置目标，合并两臂返回的动作。 | 两臂接收同一组可选增益字典 `custom_kp` 和 `custom_kd`。 | [动作与增益](../../../lerobot/src/lerobot/robots/bi_openarm_follower/bi_openarm_follower.py#L146) |
| BiRebotB601 | 按前缀将目标分派给两个从臂。 | 每侧按自己的电机配置完成坐标转换与下发。 | [分侧执行](../../../lerobot/src/lerobot/robots/bi_rebot_b601_follower/bi_rebot_b601_follower.py#L138) |
| BiYam、BiMetal | 先打开两条总线，完成必要的校准和相机连接，检查两臂初始位置后才启动控制器。 | 各臂有独立控制线程，两条线程共享故障事件。 | [BiYam 连接](../../../lerobot/src/lerobot/robots/bi_yam_follower/bi_yam_follower.py#L110)、[BiMetal 连接](../../../lerobot/src/lerobot/robots/bi_metal_follower/bi_metal_follower.py#L105) |

### 3.2 相机所有权与观测命名

BiSO 将顶层相机交给左臂管理，观测中的前缀则由相机的配置层级决定。例如，顶层配置一台 `scene`，两臂各配置一台 `wrist`，特征声明与运行时观测都会产生 `scene`、`left_wrist` 和 `right_wrist`。两臂可以使用相同的局部相机名，顶层相机与任一臂的相机重名时则会在构造阶段报错（[特征声明#L103](../../../lerobot/src/lerobot/robots/bi_so_follower/bi_so_follower.py#L103)，[观测组装#L124](../../../lerobot/src/lerobot/robots/bi_so_follower/bi_so_follower.py#L124)）。

> [!WARNING] 相机计数与深度图键名
> 为兼容既有调用，`robot.cameras` 直接合并两臂的原始相机字典。两个同名的 `wrist` 只保留一项，因此 `len(robot.cameras)` 为 2，观测却有三路图像。录制脚本按相机数分配写入线程时，采用的是字典中的计数 2（[lerobot_record.py#L453](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L453)）。
>
> 若顶层 `scene` 还启用了深度，左臂会生成 `scene_depth`。前缀判断将整个键与顶层配置名逐一匹配，通常只有 `scene` 能匹配，派生的深度键因而变为 `left_scene_depth`。调整相机布局时，应同时核对配置名、实际观测键与训练数据列。

### 3.3 主臂反馈与控制权交接

通用交接助手在最外层遥操作器上检查三项条件：`feedback_features` 非空，并且同时提供 `enable_torque()` 与 `disable_torque()`。单臂具备的接口须由双臂对象公开，交接助手才能调用。对于共享故障事件的双臂，还需分别核查两侧控制线程的退出顺序和停机后保持力是否持续（[control_utils.py#L191](../../../lerobot/src/lerobot/common/control_utils.py#L191)，详见 [[algorithms/control/control|真机控制与安全边界]]）。

| 双臂遥操作器 | 读数、反馈与扭矩控制 | 源码 |
|---|---|---|
| BiSOLeader | 统一控制两端的扭矩开关，按侧拆分并回写位置反馈，支持主动对齐。 | [扭矩控制与回写](../../../lerobot/src/lerobot/teleoperators/bi_so_leader/bi_so_leader.py#L102) |
| BiOpenArmMini | 为子臂固定 `side`，并按侧拆分反馈。双臂对象没有公开单臂的两个扭矩开关，无法通过通用交接检查。 | [子臂装配与反馈](../../../lerobot/src/lerobot/teleoperators/bi_openarm_mini/bi_openarm_mini.py#L48) |
| BiOpenArmLeader、BiRebot102Leader | 合并左右臂读数，两种设备的反馈特征均为空。 | [BiOpenArmLeader](../../../lerobot/src/lerobot/teleoperators/bi_openarm_leader/bi_openarm_leader.py#L87)、[BiRebot102Leader](../../../lerobot/src/lerobot/teleoperators/bi_rebot_102_leader/bi_rebot_102_leader.py#L77) |
| BiMetalLeader | 复用一套处于浮动模式的双臂，从两侧实测状态提取动作。 | [双臂封装](../../../lerobot/src/lerobot/teleoperators/bi_metal_leader/bi_metal_leader.py#L40) |

## 4. 遥操作输入与组合遥操作器

### 4.1 键盘与手柄的动作和事件

键盘输入可以表示当前按键集合、末端位移增量或底盘速度。若从臂只提取以 `.pos` 结尾的关节目标，这三种表示都需要先经过动作转换。手柄还将连续运动与回合事件分开输出，使控制循环能够独立处理运动、人工干预与回合结束（详见 [[algorithms/rl/hil|人工干预学习]]）。

| 输入接口 | 动作与事件 | 更新规则 | 源码 |
|---|---|---|---|
| `keyboard` | 返回从当前按键到 `None` 的映射。 | 释放 Esc 断开后返回空字典。按键集合动态变化，访问静态 `action_features` 会抛出 `NotImplementedError`。 | [按键读取](../../../lerobot/src/lerobot/teleoperators/keyboard/teleop_keyboard.py#L130)、[静态特征](../../../lerobot/src/lerobot/teleoperators/keyboard/teleop_keyboard.py#L69) |
| `keyboard_ee` | 输出末端三维增量和夹爪控制量，还可报告干预等事件。 | 方向键和左右 Shift 控制三个平移方向，Ctrl 控制夹爪。 | [末端映射](../../../lerobot/src/lerobot/teleoperators/keyboard/teleop_keyboard.py#L191) |
| `keyboard_rover` | 直接输出 `linear_velocity` 与 `angular_velocity`。 | 先按当前速度幅度计算本轮命令，再按调速键更新下一轮的幅度。 | [速度更新](../../../lerobot/src/lerobot/teleoperators/keyboard/teleop_keyboard.py#L386) |
| `GamepadTeleop` 动作 | `get_action()` 更新设备后返回 `delta_x/y/z` 和可选的离散夹爪命令。 | `hidapi_fallback` 选择读取后端。普通后端默认死区为 0.1，失联时增量归零；HID 后端单独处理原始轴值。 | [后端选择](../../../lerobot/src/lerobot/teleoperators/gamepad/teleop_gamepad.py#L80)、[普通后端](../../../lerobot/src/lerobot/teleoperators/gamepad/gamepad_utils.py#L322)、[HID 后端](../../../lerobot/src/lerobot/teleoperators/gamepad/gamepad_utils.py#L470) |
| `GamepadTeleop` 事件 | 分别报告干预、终止、成功与重录。 | 失败或重录都会触发终止，成功由独立标志表示。 | [事件编码](../../../lerobot/src/lerobot/teleoperators/gamepad/teleop_gamepad.py#L153) |

### 4.2 组合遥操作器的装配与单次控制周期

以键盘驾驶 LeKiwi、SO 主臂控制机械臂为例，遥操作器工厂先构造底盘输入设备，按设备名查找对应的底盘映射，再按需构造主臂。`LeKiwi.arm_action_prefix` 为 `arm_`，组合遥操作器据此为主臂字段添加前缀，使底盘按键和关节目标可以在同一字典中传递（[teleoperators/utils.py#L40](../../../lerobot/src/lerobot/teleoperators/utils.py#L40)）。

| 阶段 | 数据变换与状态归属 | 源码 |
|---|---|---|
| 装配处理器 | 默认处理器工厂将底盘映射插在已有步骤之前，最后追加 `HoldUncommandedJointsProcessorStep`，负责补齐机器人声明的 `.pos` 目标。 | [步骤顺序](../../../lerobot/src/lerobot/processor/factory.py#L68) |
| 合并输入 | `CompositeTeleoperator` 合并各子设备输出，添加前缀后若仍有重名键就立即报错。本例合并后包含 `w: None` 和 `arm_elbow_flex.pos: 15`。 | [字典合并](../../../lerobot/src/lerobot/teleoperators/composite.py#L86) |
| 映射底盘速度 | 键盘映射只处理值为 `None` 的按键。默认 QWERTY 布局的最低档将 W 转为 `x.vel=0.1`、`y.vel=0`、`theta.vel=0`，肘部目标仍为 15。 | [键盘映射](../../../lerobot/src/lerobot/processor/keyboard_base_processor.py#L70) |
| 补齐关节目标 | 保持步骤按关节缓存首次缺少目标时的实测位置。显式给出的目标在当轮优先使用。 | [位置保持](../../../lerobot/src/lerobot/processor/hold_joints_processor.py#L36) |
| 分发反馈 | 组合遥操作器按各设备的 `feedback_features` 筛选反馈字段，去掉前缀后传回对应设备。 | [按设备分发](../../../lerobot/src/lerobot/teleoperators/composite.py#L154) |

> [!WARNING] 关节保持值的更新时机
> 若肩部首次缺少目标时实测为 20，随后因负载下垂到 18，保持步骤仍发送 20。中途给出显式目标只会覆盖当轮命令，之后再次缺少目标时仍会使用原缓存，直到 `reset()` 清空缓存。即使已经缓存了位置，每轮补齐时仍须从观测中取得对应的关节键。

> [!NOTE] 底盘手柄配置与组合设备的断开条件
> 改用手柄驾驶底盘时，须关闭手柄的夹爪控制。若未指定右摇杆轴，组合设备取横轴，单独使用手柄时默认取纵轴。组合设备只要还有一个子设备连接，`is_connected` 就为真，以便按连接的逆序释放剩余资源；双臂设备则要求两侧都连接才就绪。

### 4.3 手机与 XR 的末端参考系

手机接口按操作系统选择 iOS 或 Android 实现，输出位置、旋转、使能状态和夹爪输入。手机示例先将这些输入转换为末端目标，再通过逆运动学求出关节目标。采集程序选择在哪一步记录动作，决定了示范中的监督标签表达末端运动还是关节位置（[teleop_phone.py#L509](../../../lerobot/src/lerobot/teleoperators/phone/teleop_phone.py#L509)，详见 [[algorithms/control/kinematics|运动学、旋转与逆解]]）。

Isaac Teleop XR 示例在操作者重新握紧手柄时，根据实测关节位置做正运动学计算，以当前末端位置重设平移参考，同时重置步长限制和逆解状态。方向参考沿用上次命令。松开手柄后，计算函数返回 `None`，示例的采集循环锁存并保持关节姿态，写入数据集的是关节动作（[common.py#L371](../../../lerobot/examples/isaac_teleop_to_so101/common.py#L371)，[clutch.py#L87](../../../lerobot/examples/isaac_teleop_to_so101/isaac_teleop/clutch.py#L87)，[record.py#L158](../../../lerobot/examples/isaac_teleop_to_so101/record.py#L158)）。

## 5. 移动底盘与双足机器人的速度接口

速度命令的物理含义由机身驱动定义。LeKiwi 和 Asimov 接收车体坐标系内两个方向的线速度和一个角速度，EarthRover Mini Plus 则接收两个约定了取值范围的速度量。即使本轮只改变转向，处理器也须按各机型的要求决定是否显式提供其余速度分量。

| 机型 | 动作与观测规格 | 速度命令的约束 | 源码 |
|---|---|---|---|
| LeKiwi 全向底盘与单臂 | 低维观测与动作均含六个臂关节位置及 `x.vel`、`y.vel`、`theta.vel`，三个速度的单位依次为 m/s、m/s、°/s。 | 机身驱动要求三个速度键齐全。 | [电机与特征](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi.py#L57) |
| EarthRover Mini Plus | `linear_velocity` 与 `angular_velocity` 分别表示线速度和角速度，约定范围均为 −1 到 1。 | 缺失轴补零，发送前将数值转换为浮点数。 | [速度提交](../../../lerobot/src/lerobot/robots/earthrover_mini_plus/robot_earthrover_mini_plus.py#L335) |
| Asimov 双足机器人 | 动作为三轴车体速度。固定顺序的 25 个关节位置、10 个 IMU 标量及 `mode`、`faulted` 构成 37 项非图像观测。 | 缺失轴归零，拒绝未知键和非有限速度。姿态控制与校准由机载系统负责。 | [特征声明](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L92)、[关节顺序](../../../lerobot/src/lerobot/robots/asimov/constants.py#L17) |

### 5.1 LeKiwi 的机身驱动与远程观测

LeKiwi 的六个臂舵机和三个轮电机共用一个串口。校准时只测量机械臂的关节行程，连续旋转的车轮使用整圈编码器范围。配置完成后，臂舵机按位置模式运行，轮电机按速度模式运行，驱动在车体速度与三轮转速之间进行换算（[lekiwi.py#L162](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi.py#L162)）。

远程主机将机身状态和相机顺序 `_cams` 写入消息的 JSON 首帧，后续各帧依次存放每台相机的原始 JPEG 字节。客户端默认轮询 15 ms，读完已到达的消息后只保留最后一条，严格按 `_cams` 将相机名与图像逐一配对。该协议将状态与彩色图像一起传输，与 [[architecture/hardware/devices|ZMQCamera 的图像服务]] 不同（[lekiwi_host.py#L101](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi_host.py#L101)，[lekiwi_client.py#L168](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi_client.py#L168)）。

> [!WARNING] 整条消息与单张图像的失败处理
> LeKiwi 在构造时拒绝启用深度的相机配置。运行中若没有新消息或整条消息解析失败，客户端沿用上次的状态和图像。若消息头有效但缺少某个状态键，该分量补零；若只有一张 JPEG 解码失败，本轮观测可能缺少对应的图像键（[lekiwi_client.py#L235](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi_client.py#L235)）。

### 5.2 EarthRover 的转向与调速

在 `keyboard_rover` 的默认配置下，单按 A 或 D 时，车辆一边转向，一边以当前设定线速度的 0.3 倍前进。Q 或 E 将线速度清零，使车辆原地旋转。X 则覆盖已有命令，将两项速度都置零。调速发生在本轮命令计算之后，持续按住加速键时，线速度和角速度的设定值每轮默认分别增加 0.1 和 0.06（[configuration_keyboard.py#L62](../../../lerobot/src/lerobot/teleoperators/keyboard/configuration_keyboard.py#L62)，[teleop_keyboard.py#L390](../../../lerobot/src/lerobot/teleoperators/keyboard/teleop_keyboard.py#L390)）。

> [!WARNING] 速度范围与发送返回值
> 持续加速可能使 EarthRover 的输入超出 −1 到 1 的约定范围，驱动在 HTTP 提交前不会再做限幅。提交助手用布尔值表示请求是否成功，外层 `send_action()` 仍返回输入速度。LeKiwi 客户端也按固定顺序从本地输入重建返回值；排查轮速饱和或执行失败时，应结合主机记录和后续观测（[HTTP 提交#L545](../../../lerobot/src/lerobot/robots/earthrover_mini_plus/robot_earthrover_mini_plus.py#L545)，[LeKiwi 客户端#L298](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi_client.py#L298)）。

EarthRover 直接通过 HTTP 获取前后摄像头图像，因此即使 `robot.cameras` 为空，观测中仍有图像列。图像请求失败时，驱动沿用缓存帧或返回全零图像；遥测请求也有独立的缓存和默认值。两类请求分别回退，同一轮中的图像与遥测可能来自不同的采样时刻（[图像获取#L421](../../../lerobot/src/lerobot/robots/earthrover_mini_plus/robot_earthrover_mini_plus.py#L421)，[遥测读取#L501](../../../lerobot/src/lerobot/robots/earthrover_mini_plus/robot_earthrover_mini_plus.py#L501)）。

### 5.3 Asimov 的状态时效与发送条件

Asimov 在配置机载视频时使用混合连接，否则使用 UDP。建立连接后，驱动先核对机身报告的关节顺序，再检查首份状态。`is_connected` 表示驱动仍持有客户端或相机资源，即使链路中断也需要清理这些资源，因此每次读取状态前还会重新检查实际连接（[asimov.py#L161](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L161)）。

> [!WARNING] 读取观测与发送动作的等待条件
> 机身状态距当前时刻默认不得超过 0.5 s，读取观测时可等待最多 1 s 获取新状态。若机载相机的最近一帧超时，驱动会阻塞等待新帧，并在图像恢复后重读机身状态，避免将新图像与等待前的关节位置配对。发送动作时则立即检查状态时效、故障标志和运行模式，只有状态有效、无故障且处于 `MOVE` 模式时才发送，单条速度命令默认保持 0.25 s（[config_asimov.py#L44](../../../lerobot/src/lerobot/robots/asimov/config_asimov.py#L44)，[asimov.py#L235](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L235)）。

## 6. 人形机器人 Unitree G1 的控制线程与反馈时序

### 6.1 机身规格与连接流程

G1 的机身规格表分别定义 `g1_29` 和 `g1_23` 的活动关节及臂部关节。两种机身共用 29 个底层通信槽位。G1-23 沿用原有的稀疏编号，在其中启用 23 个关节，双臂合计十轴。驱动按机身规格选择活动关节，写入命令时将所有非活动槽清零（[g1_embodiments.py#L73](../../../lerobot/src/lerobot/robots/unitree_g1/g1_embodiments.py#L73)，[g1_utils.py#L136](../../../lerobot/src/lerobot/robots/unitree_g1/g1_utils.py#L136)）。

> [!WARNING] G1-23 的配置与仿真限制
> 两种机身的 `kp`、`kd` 和默认关节角数组都须按槽位顺序提供 29 个有限值，非活动槽必须为零。G1-23 的限制分两阶段检查：配置阶段拒绝 SONIC 控制器和重力补偿，建立连接时再检查并拒绝该机身的仿真模式（[config_unitree_g1.py#L74](../../../lerobot/src/lerobot/robots/unitree_g1/config_unitree_g1.py#L74)，[unitree_g1.py#L383](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L383)）。

仿真分支使用 SDK 通道，由订阅线程推进环境。真机分支通过 socket 适配层以 PUSH 发送命令、以 SUB 接收状态，两个通道均只保留最近一条消息。机端转发器根据收到的内容重建底层命令，重新计算 CRC，再按主题写回 DDS（[unitree_sdk2_socket.py#L124](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_sdk2_socket.py#L124)，[run_g1_server.py#L128](../../../lerobot/src/lerobot/robots/unitree_g1/run_g1_server.py#L128)）。

| 阶段 | 状态建立与生效条件 | 源码 |
|---|---|---|
| 校准 | 机身的 `calibrate()` 为空实现，`is_calibrated` 固定返回真。外骨骼的校准由遥操作器单独管理。 | [校准入口](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L376)、[校准标志](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L629) |
| 等待首份状态 | 先启动订阅线程并连接相机，再等待首份底层状态，超时上限为 10 s。 | [首帧等待](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L422) |
| 初始化命令 | 优先使用控制器提供的 `kp`、`kd`，否则沿用配置。将各活动关节的初始命令角设为实测值。若控制器提供 `default_angles`，先复位，再启动控制线程。 | [初始目标与复位](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L443) |
| 运行中查询连接 | `is_connected` 只检查是否已有底层快照。连接阶段的 10 s 超时仅约束首份状态，后续快照的时效需单独核查。 | [连接标志](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L633) |

### 6.2 状态快照、命令写入与特征声明

订阅线程、控制线程与外层循环以各自的节拍运行。订阅线程发布完整的机身快照，外层循环更新控制器输入，控制线程据此计算下一条命令。由于控制线程和外层循环都可能写入同一条底层消息，驱动分别用锁保护状态快照、控制器输入以及最终的命令写入。

| 路径 | 状态所有权与可见字段 | 源码 |
|---|---|---|
| 订阅线程 | 构造完整的 `G1LowState` 后在锁内替换快照。`get_observation()` 展开关节 `.q/.dq/.tau`、IMU、可用的无线遥控字节和相机图像。默认观测特征只取关节 `.q` 与相机。 | [状态订阅](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L222) |
| 控制线程 | 复制共享输入字典，结合最新底层状态运行 `run_step`。控制步与复位共用控制锁，底层写入另由命令锁串行化。普通步行控制器负责腿和腰，SONIC 负责全身。 | [控制循环](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L340) |
| 外层 `send_action()` | 无控制器时直接发布；有控制器时将动作合并到共享输入，若有臂部 `.q` 目标则即时发送。底层复用命令消息，在活动关节中只更新本次出现的目标，其余活动关节保留原值。 | [动作分派](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L583)、[命令写入](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L270) |

控制器还决定采集程序使用的特征声明。底层控制可以访问完整读数，写入数据集时才按声明筛选字段。例如，步行控制器可从底层状态读取关节速度和 IMU 数据，而采集程序默认只记录关节位置和相机图像。各控制器的动作维度及低维观测如下（[unitree_g1.py#L315](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L315)，历史拼接与解码详见 [[algorithms/control/control|三个 G1 控制器]]）。

| 控制器 | 动作组成 | G1-29 动作维度 | G1-23 动作维度 | 低维观测声明 |
|---|---|---:|---:|---|
| 无 | 所有活动关节的 `.q` | 29 | 23 | 活动关节位置 |
| GR00T 或 Holosoma | 臂部 `.q`、4 个摇杆轴、16 个按键 | $14 + 20 = 34$ | $10 + 20 = 30$ | 活动关节位置 |
| SONIC | 64 项 `motion_token.*.pos` | 64 | 不支持 | 用运动 token 的 64 个分量替换关节位置 |

### 6.3 外骨骼采样与无线反馈

G1 遥操作器要求两侧外骨骼串口同时配置或同时留空。留空时只返回 20 项无线遥控数据；两侧启用时，每侧从串口取最近一份有效的 16 通道样本，供运动学正解、逆解和摇杆读取共同使用。摇杆读数减去静止中心后按半量程归一化，缺少样本时沿用上次的摇杆值（[遥操作器配置#L131](../../../lerobot/src/lerobot/teleoperators/unitree_g1/unitree_g1.py#L131)，[串口采样#L43](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_serial.py#L43)，[摇杆归一化#L149](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_serial.py#L149)）。

启用外骨骼时，若无线遥控器任一轴的幅值超过 $10^{-3}$，或有任一按键按下，遥操作器优先采用无线输入，否则使用外骨骼摇杆。臂部逆解另以上次目标为基准，默认按 2 rad/s 限速，实际时间间隔最多按 0.1 s 计算。相邻两次计算间隔为 20 ms 时，每轴最多改变 0.04 rad；首轮尚无旧目标，直接采用逆解结果（[动作选择与限速#L234](../../../lerobot/src/lerobot/teleoperators/unitree_g1/unitree_g1.py#L234)）。

无线遥控数据随机器人观测返回，由遥操作器的 `send_feedback()` 解码 `wireless_remote` 并更新缓存。普通遥操作循环先发送反馈，再调用 `get_action()`，本轮即可使用新输入。采集循环先取动作再发送反馈，同一份无线输入通常要到下一轮才参与选择（[反馈解码#L283](../../../lerobot/src/lerobot/teleoperators/unitree_g1/unitree_g1.py#L283)，[遥操作循环#L220](../../../lerobot/src/lerobot/scripts/lerobot_teleoperate.py#L220)，[采集循环#L301](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L301)）。

```mermaid
sequenceDiagram
    participant R as G1 驱动
    participant L as 外层循环
    participant T as G1 遥操作器
    L->>R: get_observation()
    R-->>L: 含 wireless_remote 的观测
    alt 普通遥操作
        L->>T: send_feedback(obs)
        L->>T: get_action()
        T-->>L: 本轮可使用刚更新的无线输入
    else 示范采集
        L->>T: get_action()
        T-->>L: 按更新前的无线缓存选择输入
        L->>T: send_feedback(obs)
        Note over L,T: 本轮无线输入通常在下一轮参与选择
    end
```

### 6.4 步行控制器的采集兼容性与停机顺序

> [!WARNING] 仅用无线遥控器时缺少臂部目标
> 无线遥控器的 20 项输入足以更新摇杆和按键。通用采集程序按机器人声明的 34 或 30 个名字逐项组帧，缺少臂关节目标时会抛出 `KeyError`。采集管线须明确提供这些目标，或将动作列调整为与遥操作器的实际输出一致（[feature_utils.py#L133](../../../lerobot/src/lerobot/utils/feature_utils.py#L133)）。

> [!WARNING] 双侧外骨骼与 G1-23 的腕部自由度
> 外骨骼逆解仍按 G1-29 模型输出 14 个臂关节目标，G1-23 按自身关节表筛选出十轴。每侧腕部只保留滚转，舍去俯仰与偏航。因此，即使采集记录的 30 项动作齐全，14 轴模型算出的手部位姿也可能与十轴实际执行的结果有差异（[exo_ik.py#L355](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_ik.py#L355)，[g1_utils.py#L123](../../../lerobot/src/lerobot/robots/unitree_g1/g1_utils.py#L123)）。

真机断开时，驱动先设置停止事件，最多等待控制线程 2 s，再尝试以实测关节角为目标，发送零增益、零前馈力矩命令，最后等待订阅线程退出并关闭相机。这一步的顺序直接关系到关节能否保持被动状态，因为控制线程在每个控制步结束时仍有命令发布权（[断开流程#L477](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L477)，[零增益命令#L470](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L470)）。

> [!WARNING] 退出超时与最后一条命令
> 零增益命令生效后，机身会失去主动支撑。若控制线程在 2 s 内未退出，驱动记录警告后仍继续断开流程。此时尚在计算的控制步可能在零增益命令之后再次发布带增益的命令。判断机身是否已进入被动状态时，须核查最后一次发布的命令及机身反馈。

## 7. 仿真步进与控制偏差排查

`SimRobot` 从环境描述中取得动作名称，严格检查输入键集合，再按声明的顺序将各分量排成形状为 `(1,A)` 的 `float32` 数组，其中 `A` 为动作维度。每次发送动作推进环境一步，回合终止或截断后停止推进。频率检查要求 `fps × multiplier` 与仿真控制频率一致（[sim_robot.py#L133](../../../lerobot/src/lerobot/robots/sim_robot/sim_robot.py#L133)，[robots/utils.py#L110](../../../lerobot/src/lerobot/robots/utils.py#L110)）。

`SimRobot` 由外层循环驱动，调用 `hold()` 时环境停在当前步，因而可以在同一状态下核查字段映射。G1 自带仿真由订阅线程推进，即使外层暂停发送动作，仿真状态仍可能变化。比较连续两次观测时，须先确定由哪个线程推进环境（详见 [[architecture/runtime/simulation|仿真架构]]）。

| 现象 | 优先核查的边界 | 判别依据 |
|---|---|---|
| 同名关节的方向或幅度异常 | 主臂读数、处理后目标、从臂限幅 | 核对角度与归一化行程、左右侧反号表和运行时限位。OpenArm 的实际裁剪范围取自 `config.joint_limits`。 |
| 示范中的状态连续多帧相同 | 驱动缓存、状态时间与读取结果 | 区分 LeKiwi 或 EarthRover 返回旧值、Asimov 等待新值以及等待超时后主动报错三条路径。 |
| 显示目标与实际运动不符 | 可视化动作、驱动输入、发送返回值和下轮实测值 | 先定位目标在哪一步发生转换或裁剪，再结合主机侧的执行记录与机身反馈核查实际运动。 |
| 无线干预比预期晚一轮 | 遥操作器缓存的更新时间 | 对照 `send_feedback()` 与 `get_action()` 的先后顺序，确定该次无线输入首次参与动作选择的周期。 |
