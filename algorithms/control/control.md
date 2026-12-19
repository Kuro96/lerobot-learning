# 真机控制：目标、反馈与控制周期
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|方法卷]] · [[algorithms/control/rtc|下一章：实时分块]]

策略每秒给 30 个目标，电机每秒收到多少条命令？SO 的从臂在调用 `send_action()` 时写位置；YAM 让独立线程追踪最近的目标；Unitree G1 还可以让另一个策略结合实时姿态生成下肢或全身命令。判断一台机器人会如何响应，先找**命令由谁生成、用什么反馈更新、输入停更时谁接手**。

## 每次限幅和每秒限速

设实测关节位置为 $q$，上层请求为 $r$，允许的单次偏离量为 $d$。[ensure_safe_goal_position](../../../lerobot/src/lerobot/robots/utils.py#L141) 逐关节计算

$$
u=q+\operatorname{clip}(r-q,-d,d).
$$

传入浮点数时所有关节共用上限，传入字典时键集合必须与本次目标一致。目标被改动超过 $10^{-4}$ 时会记警告。值的单位沿用驱动的公开单位，调用者要给出有意义的非负上限。例如 SO 的臂关节可以用度，夹爪则用 0 到 100 的行程值。[SO 下发](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L206)先去掉 `.pos` 后缀；[LeKiwi](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi.py#L369) 在限幅时保留 `arm_` 与 `.pos`。按关节传字典时要在调用点核对名字。

设 $r=40^\circ$、$q=10^\circ$、$d=5^\circ$。首轮返回 15°，若下一轮实际只到 11°，新目标是 16°；若机械臂卡住，连续目标仍是 15°。只有在每次都能跟上的理想情况下，30 Hz 对应每秒推进 150° 的目标，60 Hz 对应 300°。这个限制直接约束的是命令与实测之差。

绝对关节限位与相对限幅的先后次序也有影响。[OpenArm](../../../lerobot/src/lerobot/robots/openarm_follower/openarm_follower.py#L283) 先夹进关节范围再限相对距离；[reBot B601](../../../lerobot/src/lerobot/robots/rebot_b601_follower/rebot_b601_follower.py#L325) 先限相对距离再夹进关节范围。假设上限 90°、实测已到 100°、目标 80°、相对上限 3°。前一种计算返回 97°，后一种返回 90°。当两个允许区间没有交集时，一个保留小步回归，另一个优先保证目标在绝对范围内。

## MIT 模式：电机如何从位置误差得到力矩

按 [MitCommand 的控制约定](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L50)，电机侧根据位置、速度反馈计算

$$
\tau=\tau_{\rm ff}+K_p(q_d-q)+K_d(\dot q_d-\dot q).
$$

其中角度用 rad，角速度用 rad/s，力矩用 N·m。$K_p$ 决定偏离目标时的回复力，$K_d$ 抑制速度差，$\tau_{\rm ff}$ 补偿可预估的负载。例如 $K_p=80$、$K_d=5$、位置误差 0.05 rad、目标速度为零、实测速度 0.2 rad/s、前馈为 2 N·m，代入得到 $2+4-1=5$ N·m。这是控制律给出的请求值；驱动量化、执行器限流和机械接触还会改变真实输出。

[OpenArm 的批量控制](../../../lerobot/src/lerobot/robots/openarm_follower/openarm_follower.py#L303) 按关节索引选增益，可用 `custom_kp/custom_kd` 按名字覆盖。最终每个元组为 `(kp, kd, 目标角度, 0, 0)`，角度换算在 [Damiao 编码](../../../lerobot/src/lerobot/motors/damiao/damiao.py#L439) 内完成。虽然 `use_velocity_and_torque=True` 会把 `.vel` 和 `.torque` 也放入动作声明，当前 `send_action` 只挑 `.pos`，目标速度和前馈始终传零。若要检查模型的力矩输出有没有生效，应追踪到这个元组。

### YAM 和 Metal：线程里还有一层轨迹生成

[YAM](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L484) 与 [Metal](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L436) 先按七个名字取完整目标，转成内部单位，验证有限值、裁剪关节和夹爪范围，然后 `set_target()`。返回给上层的是这份裁剪后的目标。后台线程另存 `state`、`_target`、`_command`，分别表示反馈、意图和此刻要发的命令。位置和速度在 [use_degrees 开启时](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L113) 将前六轴在度与弧度之间转换，最后一项在百分比与整段行程比例之间转换；关闭后直接用 rad 和 0 到 1。

| 参数 | [YAM 默认值](../../../lerobot/src/lerobot/robots/yam_follower/config_yam_follower.py#L45) | [Metal 默认值](../../../lerobot/src/lerobot/robots/metal_follower/config_metal_follower.py#L47) |
|---|---:|---:|
| 控制频率 | 100 Hz | 100 Hz |
| 关节目标推进速度 | 17°/s | 90°/s |
| 夹爪推进速度 | 12 段行程/s | 2.4 段行程/s |
| 关节跟踪误差带 | ±8.5° | ±8.5° |
| 反馈超时 / 目标超时 | 0.2 s / 1.0 s | 0.3 s / 1.0 s |
| 前三轴 $K_p$ | 80、80、80 | 100、100、100 |

连接时两者默认要求六个关节在初始零位附近 11.5° 内。这个值是使能前的姿态检查，起始保持命令来自[实际测量](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L622)。跟踪时，[控制循环](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L657) 读取反馈、计算当前重力补偿，拿锁更新状态和命令，再逐电机发送。设上一步命令为 $u_{t-1}$，关节上、下限为 $h,l$，误差带为 $b$。按 [_track_step](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L379) 的先后次序：

$$
\begin{aligned}
\Delta t &= \min(t-t_{\rm prev},0.05\ {\rm s}),\qquad r'=\operatorname{clip}(r,l,h),\\
u' &= u_{t-1}+\operatorname{clip}(r'-u_{t-1},-v_{\max}\Delta t,v_{\max}\Delta t),\\
u'' &= \operatorname{clip}(u',q-b,q+b),\\
u_t &= \operatorname{clip}(u'',\min(l,q),\max(h,q)).
\end{aligned}
$$

第一层限制目标推进，第二层把命令拉回实测附近，第三层让已越界的关节可以逐步回到范围内。外力突然推开机械臂时，第二层可能让命令改变量超过第一层给出的步长。夹爪也参与第一层，后面只夹到 $[0,1]$，另走受阻检测。

以 YAM 为例，正常 10 ms 内命令最多向目标推进 0.17°；一轮间隔因调度延长到 120 ms，计算步长仍按 50 ms，推进量最多 0.85°。若关节卡在 0°，持续要求 30°，误差带会把命令挡在 8.5°。若反馈本身超出关节限位 0.15 rad 以上，或夹爪超出标定行程 10% 以上，[读反馈](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L313) 就会报错。

### 重力、浮动与夹持

固定基座上，重力补偿可以理解为用模型估算保持当前姿态需要的关节力矩。若单连杆质量 1 kg、质心距轴 0.2 m，连杆水平时重力矩幅值约 $1\times9.81\times0.2=1.962$ N·m，垂直时接近零。把相机装在远端会改变这一项。[GravityCompensation.torques](../../../lerobot/src/lerobot/model/kinematics.py#L202) 接受弧度和额外模型关节位置，更新运动学，按关节名返回静态补偿。YAM [把夹爪开度映射到两个模型关节](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L504)，每个最大位移 0.0475 m。

共用控制器把补偿乘各轴 `gravity_factors`，[再限制幅值](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L436)。YAM 上限为 [25 N·m](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L64)。Metal 先将[各轴上限 1、25、10、3、1、0.5 N·m](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L67)除以相应缩放系数，分母最低取 $10^{-6}$，用所得范围[预先裁剪模型结果](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L466)。这样乘系数后仍在各轴范围内。

当命令超过 `command_timeout_s` 没有更新，控制器把目标与当前命令都切到实测位置。`hold` 继续位置跟踪；[float](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L420) 把臂关节 $K_p$ 置零，以较小阻尼配合重力补偿和配置的库仑摩擦补偿 $\tau_c\operatorname{sign}(\dot q)$。从浮动恢复时，[新命令从实测处起步](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L612)。

[夹爪限力](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L171) 记录最近 0.1 秒的力矩，取**均值的绝对值**。它超过 0.5 N·m 且电机速度幅值小于 0.3 rad/s 时，判定夹爪受阻；开度目标大于当前位置或该统计量降到 0.2 N·m 以下时解除。两个阈值形成滞回，减轻临界点附近反复切换。

受阻后，将目标夹力 $F$ 按手指行程 $L$ 和电机角行程 $S$ 换成 $\tau_{\lim}=FL/|S|+0.3$。沿运动方向，先从上次目标减去 $|\tau_{\rm measured}|/K_p$ 估算零力矩位置，再加 $\tau_{\lim}/K_p$；用系数 0.1 的一阶滤波逐步接近该目标，最后限制在校准行程内。例如假设 $F=50$ N、$L=0.096$ m、$|S|=4$ rad，结果是 1.5 N·m。该控制器通过位置偏差间接调力。Metal 的旋转夹爪让两个行程在公式中抵消，[直接按配置的保持力矩](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L102)控制。

### B601 的另一种夹爪阻抗控制

reBot B601 的 [DM 配置](../../../lerobot/src/lerobot/robots/rebot_b601_follower/motor_family.py#L80) 默认用 `FORCE_POS`，夹爪速度参数为 900°/s、力矩比例为 0.07。[RS 配置](../../../lerobot/src/lerobot/robots/rebot_b601_follower/motor_family.py#L127) 则默认用 `MIT_IMPEDANCE`，对外角度到电机角度的方向系数为 −1。例子中公开夹爪目标 −90° 在 RS 电机侧为 $+\pi/2$ rad。两套配置都将公开夹爪角限制在 −270° 到 0°。

[RS 阻抗分支](../../../lerobot/src/lerobot/robots/rebot_b601_follower/rebot_b601_follower.py#L410) 用时间差估计目标速度，以 0.3 倍新值加 0.7 倍旧值滤波，再夹到 ±3 rad/s。设滤波后的速度为 $\dot r_f$，反馈包里的速度为 $\dot q$，上层计算

$$
\tau_c=\operatorname{clip}\bigl(K_p(r-q)+K_d(\dot r_f-\dot q),-\tau_{\max},\tau_{\max}\bigr).
$$

选择 $\tau_{\max}$ 用的是**两次位置反馈之差除以时间差**。其绝对值大于 0.25 rad/s 时默认上限 3.5 N·m，否则用保持上限 1.0 N·m；首帧差分为零。以默认夹爪 $K_p=12$、速度项为零、误差 0.2 rad 为例，未截断值 2.4 N·m，静止时只能请求 1.0 N·m。[下发](../../../lerobot/src/lerobot/robots/rebot_b601_follower/rebot_b601_follower.py#L379)时位置增益为零，另给电机阻尼 1.5 和上式力矩。反馈读取失败会尝试把夹爪力矩置零并关闭全臂扭矩，再传出异常。这里的受阻判断依据、输出变量都与 YAM 不同。

## 双臂：共同停止和同时执行是两种要求

[BiSO](../../../lerobot/src/lerobot/robots/bi_so_follower/bi_so_follower.py#L138)、[BiOpenArm](../../../lerobot/src/lerobot/robots/bi_openarm_follower/bi_openarm_follower.py#L146)、[BiRebotB601](../../../lerobot/src/lerobot/robots/bi_rebot_b601_follower/bi_rebot_b601_follower.py#L138) 都拆开左右前缀，依次调用两台从臂。若左臂已发出命令，右臂此时通信失败，左臂仍可能按新目标运动。双臂交接时，单个数据集帧号无法表达两条总线之间的时差。

[BiYam](../../../lerobot/src/lerobot/robots/bi_yam_follower/bi_yam_follower.py#L59) 和 [BiMetal](../../../lerobot/src/lerobot/robots/bi_metal_follower/bi_metal_follower.py#L59) 各为两条控制线程提供同一个故障事件。两臂连接后先清一次事件，再准备和启动控制器；若在两次启动之间再清，可能抹掉第一臂刚报出的故障。线程在循环入口和逐电机发送前检查该事件。目标更新仍是分别给两臂设置，硬件执行时序由各自反馈与循环决定。

另一个时间尺度是[控制线程是否还有进展](../../../lerobot/src/lerobot/robots/yam_follower/mit_control.py#L637)。读取状态或下新目标时，若反馈更新时间距今超过 $2t_{\rm feedback}+1/f_{\rm control}$，会置故障事件并报错。按默认值 YAM 为 0.41 s，Metal 为 0.61 s。这里监控的是线程更新时间；单次总线读取本身也会检查反馈。底层失联后的处理尤其不同：

- YAM [检查每个电机的 CAN 超时](../../../lerobot/src/lerobot/robots/yam_follower/yam_follower.py#L517)，要求非零且不超过 8000 个 50 µs 单位，即 400 ms。线程故障后停止更新命令，依靠电机超时关扭矩。正常的上层目标超时则仍由线程持续发保持或浮动命令。
- Metal 电机可能继续执行最后一条命令。[故障处理](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L233)在 `HOLD_WHEN_UNSAFE` 开启时尝试给有新鲜使能反馈的关节发送当前位置保持，夹爪零增益；未确认的关节可能保留原命令。[正常断开](../../../lerobot/src/lerobot/robots/metal_follower/metal_follower.py#L499)以不超过 30°/s 和配置速度的较小者回到零位，要求六轴连续五次有新反馈、距零位不超过 3°、速度不超过 5°/s。若无法验证，默认保持，交互终端需明确输入 `RELEASE` 才在该处释放。关闭 CAN 后仍可能存在保持力。

## LeKiwi：把平面速度投影到三个轮子

[键盘映射](../../../lerobot/src/lerobot/processor/keyboard_base_processor.py#L70) 以新按键边沿切换速度档位，默认平移 0.1、0.2、0.3 m/s，转动 30、60、90°/s。两个平移轴分别相减，因此最高档斜向速度可达 $0.3\sqrt 2$ m/s。[手柄映射](../../../lerobot/src/lerobot/processor/gamepad_base_processor.py#L45) 则用 $\max(1,\sqrt{x^2+y^2})$ 除两个平移轴，默认合速度上限 0.3 m/s，旋转独立限到 ±40°/s。输入方式不同，轮子饱和的时机就会不同。

[LeKiwi 的逆运动学](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi.py#L229) 按左、后、右轮排列，轮半径 $r=0.05$ m，底盘半径 $R=0.125$ m。先把 `theta.vel` 转成 rad/s，记为 $\omega$。轮子沿滚动方向的单位向量来自 $150^\circ,-90^\circ,30^\circ$；纯旋转给三个轮子都加上 $R\omega$。由此得到原始速度计数

$$
c=\frac{4096}{2\pi r}
\begin{bmatrix}
-\sqrt{3}/2&1/2&R\\
0&-1&R\\
\sqrt{3}/2&1/2&R
\end{bmatrix}
\begin{bmatrix}v_x\\v_y\\\omega\end{bmatrix}.
$$

若最大幅值超过 3000，三个分量都乘 $3000/\max_i|c_i|$ 后再四舍五入。共同缩放保持车体平移、旋转之间的比例。纯前进 0.1 m/s 对应约 $(-1129,0,1129)$，请求 0.3 m/s 则约为 $(-3387,0,3387)$，缩放后为 $(-3000,0,3000)$，理想无滑移速度仅约 0.266 m/s。纯旋转 90°/s 则是 $(2560,2560,2560)$。这里速度的每圈计数是 4096，和串口位置角度换算中的 4095 分母用途不同。

[回读](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi.py#L284) 把 `Present_Velocity` 换算回轮缘线速度，再乘同一矩阵的逆，角速度转回度每秒。它估计的是轮速对应的车体速度；打滑会使实际位移偏离积分轨迹。[send_action](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi.py#L381) 先写臂位置再写轮速，返回字典的底盘字段仍取输入车体速度。上例返回的 `x.vel` 可以是 0.3，轮速反算却只有 0.266。

远程模式还多了[主机看门狗](../../../lerobot/src/lerobot/robots/lekiwi/lekiwi_host.py#L79)。只有接收命令并成功调用驱动后才刷新时间；超过[默认 500 ms](../../../lerobot/src/lerobot/robots/lekiwi/config_lekiwi.py#L79) 时调用 `stop_base()` 将轮速置零。检查发生在主机循环里，循环阻塞会推迟检查。停底盘与释放机械臂是分开的操作。

## Unitree G1：三个控制器，三种输入历史

[控制器工厂](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L102) 按类名选择三种控制器。它们加载上游导出的 ONNX 模型，在本地组织输入、维护历史并解码关节目标。GR00T 步行控制器根据摇杆和机身状态控制腿和腰，[[algorithms/vla/groot|GR00T 操作策略]] 则处理视觉、语言和动作。

G1 默认每 4 ms [轮询一次底层状态](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L222)，收到消息才更新 29 个电机槽、IMU 和无线遥控数据。控制器另按自己的 `control_dt` 取状态和输入快照，计算并发布目标。四元数使用 `wxyz`，[重力方向](../../../lerobot/src/lerobot/robots/unitree_g1/g1_utils.py#L73)在单位姿态 `(1,0,0,0)` 下为 `(0,0,-1)`。若把 `xyzw` 格式的单位姿态 `(0,0,0,1)` 直接传入，重力方向恰好也相同。可改用绕 $x$ 轴转 90° 的姿态：令 $a=\sqrt{2}/2$，正确输入 $(a,a,0,0)$ 得到 $(0,-1,0)$，误传 $(a,0,0,a)$ 则得到 $(0,0,-1)$。

### GR00T：先选平衡还是步行

[GrootLocomotionController](../../../lerobot/src/lerobot/controllers/unitree_g1/gr00t_locomotion.py#L141) 以 50 Hz 运行。摇杆组成 $c=(ly,-lx,-rx)$，按钮 0、4 每轮分别把高度加、减 0.001，默认高度 0.74，范围 0.50 到 1.00。单帧按下列次序构成 86 个数：

| 切片 | 输入 |
|---|---|
| `0:7` | 按 `(2,2,0.25)` 缩放的三维命令、高度、三维朝向命令 |
| `7:13` | 乘 0.25 的角速度与重力方向 |
| `13:71` | 29 个相对默认角的位置、29 个乘 0.05 的速度 |
| `71:86` | 上一轮网络的 15 个输出 |

六帧由旧到新拼成 `(1,516)`，重置时补零。[切换条件](../../../lerobot/src/lerobot/controllers/unitree_g1/gr00t_locomotion.py#L193) 是**缩放前** $\|c\|<0.05$ 走平衡模型，等于或超过阈值走步行模型。若 $c=(0.03,0.04,0)$，数学上恰在切换点。输出乘 0.25 再加前 15 轴默认姿态，返回腿与腰的 `.q`。臂的实测运动仍出现在这个策略的输入中。

### Holosoma：显式步态相位，屏蔽手臂扰动

[Holosoma](../../../lerobot/src/lerobot/controllers/unitree_g1/holosoma_locomotion.py#L47) 的 `CONTROL_DT=0.005`，目标 200 Hz。加载函数提供 `fastsac` 与 `ppo` 文件，构造器默认取 `fastsac`，并[从元数据取增益](../../../lerobot/src/lerobot/controllers/unitree_g1/holosoma_locomotion.py#L90)。[三个参与控制的摇杆轴](../../../lerobot/src/lerobot/controllers/unitree_g1/holosoma_locomotion.py#L151)绝对值不超过 0.1 时归零，两个平移轴另截到 ±0.3。它把臂位置替换成默认角、速度置零，使臂的位置偏差和速度输入都为零。

站立时左右相位都为 $\pi$；离开站立时重设为 $(0,\pi)$；持续行走每轮推进 $2\pi\times0.005/0.5=0.02\pi$。若循环持续落后，按轮数推进的步态也会在真实时间上变慢。[100 维输入](../../../lerobot/src/lerobot/controllers/unitree_g1/holosoma_locomotion.py#L195)依次为上次输出 29、角速度 3、转向 1、平移 2、相位余弦 2、关节偏差 29、关节速度 29、重力 3、相位正弦 2。网络输出夹到 ±100 后保留全部 29 项供下轮使用，乘 0.25 加默认角后只发布前 15 项。相同 `ly=0.08` 会让 GR00T 选择步行，Holosoma 却把该轴置零。

### SONIC：64 维动作同时也是回读状态

[SonicWholeBodyController](../../../lerobot/src/lerobot/controllers/unitree_g1/sonic_whole_body.py#L127) 以 50 Hz 对全身 29 轴解码。上层给 `motion_token.0.pos` 到 `motion_token.63.pos`，这 64 维是连续潜变量。`observation_state()` 回显上次解码的向量，首轮使用模型元数据中的 `neutral_token`。初始化、保持与回零都要保留这个语义；全零向量会解码成不同姿态。

[解码器输入](../../../lerobot/src/lerobot/controllers/unitree_g1/sonic_whole_body.py#L191)由 64 项当前向量与 10 帧历史组成：

$$
64+10(3+29+29+29)+10\times3=994.
$$

缓存按最新在前更新；拼接时依次放十帧角速度、十帧关节相对位置、十帧关节速度、十帧上次输出，最后十帧重力方向，每组内部按旧到新。若改成每帧的全部量连放，形状仍为 `(1,994)`，网络却会把速度当作位置等其他量。输入关节按 `MUJOCO_TO_ISAACLAB` 取索引，输出残差按逆置换 `ISAACLAB_TO_MUJOCO` 恢复，再逐轴乘 `action_scale`、加 `default_angles`。

独立调用 `run_step` 时要求 64 个键齐全才换向量。但设备层的 [_update_controller_action](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L620) 逐键合并到长期字典。一旦接过完整向量，之后只更新一部分也能让控制线程看到完整键集，内容却跨了两次输入。`controller.reset()` 会重置控制器内部历史；检查新一段的起始动作时，还应查设备层保留的输入快照。

## 当命令停更或控制权交接

G1 真机有两段不同的插值。[复位](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L663)持有控制锁，从实测关节向默认姿态做 3 s 线性插值。默认间隔 4 ms，共 750 步，权重从 0 到 $749/750$。随后清理控制器内部历史并准备下一段插值。仿真分支则直接复位环境、发布默认姿态。

有控制器时，[send_action](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L583) 更新共享输入，另把臂 `.q` 字段挑出来直接发布；没有臂目标就返回，由控制线程负责输出。直接发送的关节可经过[启动插值](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L713)，默认从第一条进入此分支的动作开始计时，在 2 s 内从各关节原有命令过渡到本轮目标。打开重力补偿时，臂力矩用目标角和未给出关节的旧命令计算。控制器线程[另行发布](../../../lerobot/src/lerobot/robots/unitree_g1/unitree_g1.py#L361)自己的字段。控制器输入若保留了非零摇杆，后续省略该键会让它持续生效。

部署层的 [ThreadSafeRobot](../../../lerobot/src/lerobot/rollout/robot_wrapper.py#L27) 用同一把锁串行读观测、发动作和保持。调用 [configure_hold()](../../../lerobot/src/lerobot/rollout/robot_wrapper.py#L108) 时，若驱动声明 `supports_command_hold`，就委托给机身的 `hold()`。否则，驱动须声明 `supports_position_hold`，动作键集合非空且全部以 `.pos` 结尾。

[位置保持](../../../lerobot/src/lerobot/rollout/robot_wrapper.py#L139)在首次命令前取最近观测缓存中完整且有限的位置值，之后重发上次驱动返回的目标，包括夹爪。若 YAM 还在追踪远处目标，重发它仍然允许机械臂继续靠近目标，也刷新了目标超时计时。SONIC 保持的是潜变量，内层仍按不断更新的历史解码；LeKiwi 还有速度键，停车要明确发送零速度。

在人工接管时，[平滑交接助手](../../../lerobot/src/lerobot/common/control_utils.py#L191)通过反馈特征和扭矩接口识别可驱动主臂。可驱动时让[主臂靠近给定姿态](../../../lerobot/src/lerobot/common/control_utils.py#L221)，否则可使[从臂靠近操作者的目标](../../../lerobot/src/lerobot/common/control_utils.py#L246)。两者都按 $u_i=(1-i/n)u_0+(i/n)u_1$ 插值，$n=\max(\lfloor Tf\rfloor,1)$，含两个端点。两条路径都阻塞调用线程；主臂对齐期间只给主臂发反馈，若从臂依靠同一线程刷新命令，就可能触发自身的超时保护。完整的切换路径见 [[architecture/rollout|策略执行与接管]]，双臂目标的生成见 [[algorithms/control/kinematics|运动学与逆解]]，各类机器人对外的字段见 [[architecture/embodiment|机器人和遥操作器]]。
