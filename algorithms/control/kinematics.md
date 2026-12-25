# 运动学与旋转：末端位姿与关节逆解

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/control/index|推理调度与真机控制卷]] · [[algorithms/control/control|下一章：真机控制]]

正运动学由关节角计算末端位姿，逆运动学则根据目标位姿求取关节角。当机械臂的自由度不足以满足全部位姿要求时，求解器需要权衡位置误差与姿态误差。LeRobot 0.7.2 中，SO 系列通过 `RobotKinematics` 在固定基座上求解单臂运动，Unitree G1 则通过 `G1_29_ArmIK` 在关节上下限内联合求解双臂的 14 个关节角。

## 1. 末端坐标系与正运动学

### 1.1 运动链与工具偏移

末端位姿描述工具坐标系 $E$ 相对于世界坐标系 $W$ 的位置和朝向。设 $p$ 为工具原点在世界系中的位置，旋转矩阵 $R$ 的三列分别表示工具的三个坐标轴在世界系中的方向。对同一点，记其在两系中的坐标为 $x_E$ 和 $x_W$，则从 $E$ 到 $W$ 的齐次变换 $T_{WE}$ 满足

$$
T_{WE}=\begin{bmatrix}R&p\\0&1\end{bmatrix},\qquad x_W=Rx_E+p.
$$

> [!NOTE] 齐次变换矩阵的复合与闭式求逆
> 将旋转 $R$ 与平移 $p$ 拼为 $4\times 4$ 齐次矩阵后，运动链上相邻连杆的仿射变换可直接通过矩阵连乘复合：$T_{AC}=T_{AB}T_{BC}$ 同时完成 $R_{AC}=R_{AB}R_{BC}$ 与 $p_{AC}=R_{AB}p_{BC}+p_{AB}$。此外，刚体变换的逆无需通用矩阵求逆，其旋转块直接为 $R^\top$、平移块为 $-R^\top p$，既省去计算开销又避免数值漂移。

机器人描述文件（URDF）给出关节轴、固定偏移和连杆的父子关系。给定关节角向量 $q$，将基座到工具的运动链上各段变换依次相乘，即得正运动学映射 $T_{WE}=F(q)$。例如，夹爪沿自身的 $x$ 轴前移 2 cm 时，这段位移在世界系中的方向由 $R$ 的第一列决定；沿基座或手机的 $x$ 轴移动同样的距离，通常会得到不同的目标位置。

工具长度也按同一规则参与变换。若工具尖端沿腕部局部 $x$ 轴伸出 0.05 m，这一段对世界系位置的贡献为 $R_{\rm wrist}(0.05,0,0)^\top$，其中 $R_{\rm wrist}$ 为腕部朝向。腕部从与世界系对齐的姿态绕世界 $z$ 轴转过 90° 后，工具偏移转向世界 $y$ 轴。因此，误用腕关节坐标系作为工具尖端坐标系时，位置误差的方向会随手腕转动。

### 1.2 SO 关节读数与末端字段

SO 系列的正解计算先按电机名读取关节位置，再由模型计算目标坐标系在世界系中的位姿。以五个臂关节和一个夹爪为例，六个电机读数最终转换为七个标量：三项位置、三项旋转和一项夹爪开度。由于末端位姿的六个分量由五个臂关节共同决定，这些分量之间存在几何约束。

| 阶段 | 输入与输出 | 变换及单位 |
|---|---|---|
| 建立模型 | URDF → 固定基座模型 | 固定浮动基座，为 `target_frame_name` 建立末端任务，默认目标为 `gripper_frame_link`（[kinematics.py#L61](../../../lerobot/src/lerobot/model/kinematics.py#L61)） |
| 计算正解 | $J$ 个关节角 → `4×4` 变换 | $J$ 为 `joint_names` 的长度。取输入前 $J$ 项，由度转为弧度，逐名写入关节并更新运动学状态（[kinematics.py#L88](../../../lerobot/src/lerobot/model/kinematics.py#L88)） |
| 转换字段 | 6 个 `.pos` → 7 个 `ee.*` 标量 | 按 `motor_names` 取值并删除对应键，写入 `ee.x/y/z`（米）、`ee.wx/wy/wz`（旋转向量，弧度）和 `ee.gripper_pos`（行程值）（[robot_kinematic_processor.py#L464](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L464)） |

> [!NOTE] 关节单位与模型状态
> `ee.wx/wy/wz` 中的 `w` 表示旋转向量的分量，不表示角速度。SO 的 `use_degrees` 仅改变臂关节的单位，夹爪仍用 0 到 100 的行程值（见 [[architecture/hardware/devices|校准与单位]]）。每次正解都会改写模型中的关节状态，多个处理步骤共用同一实例时，调用顺序决定了模型保留的是哪一次输入。

> [!WARNING] 夹爪与目标坐标系的关系
> 若 `joint_names` 只列出臂关节，逆解会保留输入中第 $J$ 项之后的值。手机示例传入整条总线的电机名，模型须识别各名称，所有列出的值都会参与角度换算。下发时处理器另用夹爪开度覆盖 `gripper` 的指令；若 URDF 中夹爪关节的转动会改变目标坐标系，求解时采用的夹爪值仍会影响末端位姿（[kinematics.py#L150](../../../lerobot/src/lerobot/model/kinematics.py#L150)，[record.py#L70](../../../lerobot/examples/phone_to_so100/record.py#L70)）。

## 2. 旋转表示与增量的参考系

### 2.1 旋转向量、四元数与旋转距离

旋转向量 $\omega=\theta u$ 以单位向量 $u$ 指定转轴，以向量长度 $\theta$ 表示转角。SO 的末端字段采用这种表示，旋转的复合与转换则可借助单位四元数完成。记四元数为 $q_{\rm rot}$，按 `xyzw` 顺序排列，前三项为向量部分，末项 $w$ 为标量部分。它与轴角的关系为

$$
q_{\rm rot}=\left(u\sin\frac{\theta}{2},\ \cos\frac{\theta}{2}\right).
$$

四元数 $q_{\rm rot}$ 与 $-q_{\rm rot}$ 表示同一旋转。把四元数转回旋转向量时，若 $w<0$，`as_rotvec` 先将四个分量整体变号，再取主值角。这样得到的转角至多为 $\pi$，但在跨越 $\pi$ 时，表示同一连续运动的旋转向量可能反向（[rotation.py#L152](../../../lerobot/src/lerobot/utils/rotation.py#L152)）。

> [!NOTE] 四元数双覆盖、符号跳变与 6D 连续表示
> 半角 $\theta/2$ 使旋转 $0$ 与 $2\pi$ 分别对应 $(0,0,0,1)$ 与 $(0,0,0,-1)$，即 $q_{\rm rot}$ 与 $-q_{\rm rot}$ 双覆盖同一姿态，直接欧氏平均会退化为零向量。三维旋转向量与欧拉角在 $SO(3)$ 上同样存在边界跳变，因此神经网络常预测旋转矩阵的前两列（6D 连续表示）再经 Gram–Schmidt 正交化还原，运动学模块则用四元数或矩阵完成复合与测地距离计算。

例如，绕同一轴从 179° 转至 181°，旋转向量在该轴上的分量可能从 +179° 变为 −179°。直接相减得到的变化幅度为 358°，而实际只转过 2°。给定前后两次姿态 $R_1,R_2$，可先求相对旋转，再由 $\|\log(R_2 R_1^\top)^\vee\|$ 得到这段最短转角，其中 $\vee$ 将反对称矩阵还原为三维向量。

> [!NOTE] 单个旋转的构造与数值稳定性
> `Rotation` 要求输入四元数的形状为 `(4,)`，范数有限且非零，随后将其单位化。由旋转向量构造四元数时，若 $\theta<10^{-8}$，`from_rotvec` 使用 $(\omega/2,1)$ 近似，避免为求单位轴而除以极小的转角（[rotation.py#L29](../../../lerobot/src/lerobot/utils/rotation.py#L29)，[rotation.py#L51](../../../lerobot/src/lerobot/utils/rotation.py#L51)）。
>
> 由旋转矩阵恢复四元数时，`from_matrix` 先检查矩阵的迹。转角接近 $\pi$ 时，标量部分 $w$ 接近零，以它为分母会放大计算误差。因此，当迹非正时，转换过程选取较大的对角元素，先求相应的向量分量，再恢复其余分量（[rotation.py#L82](../../../lerobot/src/lerobot/utils/rotation.py#L82)）。

### 2.2 世界系左乘与工具系右乘

旋转复合遵循列向量的变换顺序：`A * B` 先施加 $B$，再施加 $A$。设当前工具朝向为 $R$，增量为 $\Delta R$。若增量的转轴以世界系表示，点先经 $R$ 变换到世界系，再绕给定轴旋转，结果为 $\Delta R\,R$；若转轴以工具系表示，则先在局部坐标中旋转，结果为 $R\,\Delta R$（[rotation.py#L260](../../../lerobot/src/lerobot/utils/rotation.py#L260)）。

以 $R=R_z(90^\circ)$、增量 $R_x(90^\circ)$ 为例，初始时工具的局部 $x$ 轴指向世界 $y$ 轴。左乘会绕世界 $x$ 轴将这一方向转到世界 $z$ 轴；右乘则绕工具自身的 $x$ 轴旋转，该轴仍指向世界 $y$ 轴。若初始姿态取单位矩阵，两种乘法给出的结果相同，因而无法用这个初始姿态检验乘法顺序。

> [!NOTE] 左乘固定系与右乘动系的代数对应
> 设当前工具朝向为 $R$。若在工具局部坐标系中施加增量 $\Delta R$，将该旋转变换到世界坐标系下表达为相似变换 $R\,\Delta R\,R^\top$，再左乘于当前朝向 $R$ 即得 $(R\,\Delta R\,R^\top)R=R\,\Delta R$。因此，绕世界固定轴旋转对应左乘 $\Delta R\,R$，绕工具自身动轴旋转对应右乘 $R\,\Delta R$；两者的差异只在 $R\ne I$ 时显现。

| 批量变换 | 输入与输出形状 | 计算约定 |
|---|---|---|
| 对点施加旋转 | `(3,)` 或 `(N,3)` → 同形状，$N$ 为点数 | `apply` 将行向量右乘 $R^\top$，等价于列向量形式 $Rx$；`inverse=True` 施加逆旋转（[rotation.py#L195](../../../lerobot/src/lerobot/utils/rotation.py#L195)） |
| 四元数转矩阵 | `(...,4)` → `(...,3,3)` | `quat_xyzw_to_matrix` 沿最后一维归一化，`_raw` 版本直接使用输入分量（[rotation.py#L340](../../../lerobot/src/lerobot/utils/rotation.py#L340)） |
| 欧拉角转四元数 | 展平为 `(-1,3)` → 每组 4 个分量 | 按 $R_z(\mathrm{yaw}) R_y(\mathrm{pitch}) R_x(\mathrm{roll})$ 复合（[rotation.py#L299](../../../lerobot/src/lerobot/utils/rotation.py#L299)） |
| 旋转矩阵转欧拉角 | `(-1,3,3)` → `(-1,3)` | 依次返回 roll、pitch、yaw，俯仰接近直角时采用固定的角度分解（[rotation.py#L401](../../../lerobot/src/lerobot/utils/rotation.py#L401)） |

> [!WARNING] 归一化与欧拉角的非唯一性
> 对输入 `(0,0,0,2)`，归一化后得到单位矩阵 $I$，直接使用原始分量则得到 $4I$。批量归一化直接除以范数，须在输入端处理零四元数。欧拉角逆转换在 $|\cos(\mathrm{pitch})|\le10^{-6}$（即俯仰接近 $\pm 90^\circ$ 的万向锁奇异处，roll 与 yaw 转轴共线，旋转矩阵仅取决于两角之差或之和）时把 roll 固定为零，将剩余旋转归入 yaw。此时应比较重建的旋转矩阵，逐项比较欧拉角可能高估姿态误差。

## 3. 手机遥操作与 SO 末端目标

### 3.1 手机校准与机械臂参考位姿

手机遥操作涉及两次坐标变换。第一次将手机位姿表示在校准坐标系中，第二次把手机的位移和旋转映射到机器人基座坐标系，再相对于机械臂的参考位姿生成目标。两个参考系的更新时刻决定了重新按下使能键时，哪些分量回到零点，以及保持手机静止时机械臂是否继续移动。

手机的跟踪位置包含相机相对于手机原点的偏移。记这一局部偏移为 $c_{\rm cam}$，当前朝向为 $R_{\rm raw}$，从跟踪位置中减去 $R_{\rm raw}c_{\rm cam}$ 即得手机原点的位置 $p_{\rm raw}$。设校准原点和朝向分别为 $p_0$ 和 $R_0$，则 `BasePhone` 输出的相对位姿为（[teleop_phone.py#L115](../../../lerobot/src/lerobot/teleoperators/phone/teleop_phone.py#L115)）：

$$
p_c=R_0^\top(p_{\rm raw}-p_0),\qquad R_c=R_0^\top R_{\rm raw}.
$$

> [!NOTE] 平台输入与重新使能
> iOS 将四元数从 `wxyz` 重排为 `xyzw`，Android 从齐次矩阵中提取旋转，两者都先校正相机偏移。iOS 缺少有效姿态时返回空字典，若直接传给映射步骤，读取 `phone.enabled` 时会触发键错误（[teleop_phone.py#L283](../../../lerobot/src/lerobot/teleoperators/phone/teleop_phone.py#L283)，[teleop_phone.py#L422](../../../lerobot/src/lerobot/teleoperators/phone/teleop_phone.py#L422)）。
>
> 两个平台都在使能键由松开转为按下时重设位置原点 $p_0$，保留首次校准的 $R_0$。因此，若在松开按键期间转动手机，重新按下时 $p_c$ 归零，$R_c$ 仍包含相对于初始校准方向的旋转（[teleop_phone.py#L309](../../../lerobot/src/lerobot/teleoperators/phone/teleop_phone.py#L309)，[teleop_phone.py#L464](../../../lerobot/src/lerobot/teleoperators/phone/teleop_phone.py#L464)）。

使能后，手机的位移和旋转轴都要换算到机器人基座坐标系中。`MapPhoneActionToRobotAction` 先将 $R_c$ 转为旋转向量，再对这个向量和位移 $p_c$ 分别作 $(x,y,z)\mapsto(y,-x,z)$ 的换轴变换，得到 $\omega_{\rm mapped}$ 和 $p_{\rm mapped}$（[phone_processor.py#L59](../../../lerobot/src/lerobot/teleoperators/phone/phone_processor.py#L59)）。

机械臂的参考位姿由使能时的关节角决定。默认情况下，`EEReferenceAndDelta` 在使能上升沿锁存机械臂的正解 $T_r$，从中取出参考位置 $p_r$ 和参考朝向 $R_r$。在本次使能期间，每帧的目标位置 $p_d$ 和目标朝向 $R_d$ 均相对于这一参考位姿计算（[robot_kinematic_processor.py#L119](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L119)）：

$$
p_d=p_r+\operatorname{diag}(s_x,s_y,s_z)\,p_{\rm mapped},\qquad R_d=\exp([\omega_{\rm mapped}]_\times)R_r.
$$

在固定基座模型中，换轴后的位移沿世界系的三个坐标轴分别缩放，再与参考位置相加。三个步长 $s_x,s_y,s_z$ 只缩放平移。旋转增量同样在世界系中给出，因而左乘参考朝向。其中 $[\omega]_\times$ 为表示叉乘的反对称矩阵，矩阵指数将其转换为旋转矩阵。

> [!NOTE] 矩阵指数与有限旋转的不可交换性
> $[\omega]_\times$ 是与向量 $\omega$ 对应的 $3\times 3$ 反对称矩阵，矩阵指数 $\exp([\omega]_\times)$ 由罗德里格斯公式将其精确映射为旋转矩阵。之所以构造 $\exp([\omega_{\rm mapped}]_\times)R_r$ 而不是直接将增量旋转向量与当前旋转向量相加，是因为三维有限旋转不满足交换律，直接向量相加仅在极小转角的一阶近似下成立。

例如，锁存时 $p_r=(0.20,0.05,0.12)$ m，随后手机在校准坐标系中的位移为 $(0.02,0.04,-0.01)$ m。换轴后位移为 $(0.04,-0.02,-0.01)$ m，取手机示例的三个步长均为 0.5，得到目标位置 $(0.22,0.04,0.115)$ m。只要参考位姿保持锁存，手机静止时目标就保持在该处。

| 使能状态与配置 | 参考位姿 | 相同输入在连续控制周期中的作用 |
|---|---|---|
| 使能，`use_latched_reference=True`（默认） | 按下时的正解 | 相同的位移和旋转对应同一目标 |
| 使能，`use_latched_reference=False` | 每轮重新计算的正解 | 参考位姿随机械臂更新，持续输入同一非零增量会反复推进目标 |
| 松开使能键 | 沿用上一次计算的目标位姿；初次即禁用时锁存当时的正解 | 维持该位姿，继续传递 `gripper_vel` |

### 3.2 位置边界、单步位移与夹爪行程

末端安全处理分两步进行。`EEBoundsAndSafety` 先将目标位置逐轴限制在工作空间长方体内，再计算它与**上一条通过该步骤的位置命令**之间的欧氏距离。第一帧没有历史命令，只施加空间边界；各帧的三个旋转分量均原样传递（[robot_kinematic_processor.py#L230](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L230)）。

| 参数 | 默认值 | 位置差为 $(0.06,0.08,0)$ m 时的处理 |
|---|---|---|
| `max_ee_step_m` | 0.05 m | 位移范数为 0.10 m，超过默认上限；手机采集示例将上限设为 0.20 m，此时该位移在限值内 |
| `raise_on_jump` | `True` | 按默认上限，抛出异常并保留旧参考点；设为 `False` 时，沿原方向将位移缩至 $(0.03,0.04,0)$ m，并缓存限步后的位置 |

> [!WARNING] 松开使能键后的运动
> 参考步骤缓存的是安全处理前的目标，限步步骤缓存的是已经通过检查的位置命令。若 `raise_on_jump=False` 且两者尚有距离，松开使能键后，后续控制周期仍可能逐步接近缓存目标。同时，夹爪指令独立传递，夹爪仍可开合。

> [!WARNING] 工作空间包围盒与可达性
> 关节与末端范围采集在预热后逐项更新最小值和最大值。若平面臂的最大伸展半径为 0.3 m，即使分别到过 $(0.3,0)$ 和 $(0,0.3)$，包围盒角点 $(0.3,0.3)$ 距原点约 0.424 m，仍超出臂长。位置可达性、目标姿态、连杆碰撞和关节变化量需要分别检查（[lerobot_find_joint_limits.py#L171](../../../lerobot/src/lerobot/scripts/lerobot_find_joint_limits.py#L171)）。

夹爪控制以当前观测中的最后一个 `.pos` 为行程值 $g$，在此基础上加上输入 $v$ 与步长系数 $s$ 的乘积，再将结果限制在行程上下限 $g_{\min},g_{\max}$ 内。每次调用 `GripperVelocityToJoint` 都按下式计算目标 $g_d$，增量不乘以两次调用之间的秒数（[robot_kinematic_processor.py#L417](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L417)）：

$$
g_d=\operatorname{clip}(g+s\,v,g_{\min},g_{\max}).
$$

| 输入模式 | 参数与换算 | 计算示例 |
|---|---|---|
| 连续输入（默认） | `speed_factor` 默认 $s=20$，行程范围为 0 到 100 | $g=92,v=0.6$ 时，$92+20\times0.6=104$，裁剪后为 100 |
| 离散输入 | 类别 $k$ 转为 $v=(1-k)g_{\max}$；手柄将 0、1、2 分别定义为关闭、保持、打开（[teleop_gamepad.py#L37](../../../lerobot/src/lerobot/teleoperators/gamepad/teleop_gamepad.py#L37)） | 取 $s=1$、行程范围为 0 到 100，三个类别依次给出 100、当前位置、0。实际开合方向须结合夹爪标定与两种输入的符号约定核对 |

## 4. SO 单臂逆运动学与动作标签

### 4.1 多解与局部线性化

同一末端位置可能对应多组关节角，增加姿态要求后，可行解的数量还会改变。以平面两连杆机械臂为例，设两段连杆长度 $l_1,l_2$ 均为 0.1 m，第一关节角 $q_1$ 相对于基座，第二关节角 $q_2$ 相对于第一段连杆。目标位置为 $(x,y)=(0.1,0.1)$ m，由余弦定理可得

$$
\cos q_2=\frac{x^2+y^2-l_1^2-l_2^2}{2l_1l_2}=0.
$$

两组关节角 $(q_1,q_2)=(0^\circ,90^\circ)$ 和 $(90^\circ,-90^\circ)$ 都能到达目标，但末端朝向分别为 90° 和 0°。当两段连杆完全伸直时，任一关节的微小转动都只能在一阶近似下产生切向位移，径向位移的一阶变化为零。因此，在这一奇异位置附近，微小的径向目标误差就可能引起较大的关节角变化。

数值逆解可从当前关节角附近的局部线性化来理解。记待补偿的位置误差和旋转误差为 $e_p$ 和 $e_R$，相应的雅可比矩阵为 $J_p,J_R$。对小的关节增量 $\Delta q$，两种末端变化可分别近似为 $J_p\Delta q$ 和 $J_R\Delta q$。引入位置权重 $w_p$ 和姿态权重 $w_R$ 后，局部近似问题可写为

$$
\min_{\Delta q}\;w_p\|J_p\Delta q-e_p\|^2+w_R\|J_R\Delta q-e_R\|^2.
$$

五个臂关节通常无法独立满足三项位置和三项姿态要求。若任务只要求工具尖端到达指定位置，可将姿态权重设为零；若还希望工具尽量保持指定朝向，可将姿态权重设为较小的非零值。上式说明两类误差之间的权衡，具体的权重处理与矩阵分解由 Placo 实现（[kinematics.py#L100](../../../lerobot/src/lerobot/model/kinematics.py#L100)）。

> [!NOTE] 奇异点与阻尼最小二乘（DLS）保护
> 接近奇异位形时，雅可比矩阵的最小奇异值 $\sigma_{\min}\to 0$，无阻尼伪逆按 $1/\sigma_i$ 放大误差。以上述两连杆臂在 $q_2=0.01$ rad 为例，$\sigma_2\approx 4.5\times 10^{-4}$，1 mm 径向误差即导致约 $2.24$ rad 的关节跳变。阻尼最小二乘加入 $\lambda^2\|\Delta q\|^2$，将逆因子改为 $\sigma_i/(\sigma_i^2+\lambda^2)$；取 $\lambda=0.05$ 时 $\|\Delta q\|$ 降至约 $2\times 10^{-4}$ rad，以可控残差换取平滑。

### 4.2 求解参数与初始关节角

SO 的逆解处理器先将目标位置和旋转向量还原为 `4×4` 齐次变换，再以 `q_curr` 为初猜调用 `RobotKinematics.inverse_kinematics`。求解器将末端位姿设为软任务，交替执行求解与运动学更新，最后按关节名称取回结果并将弧度转为度（[robot_kinematic_processor.py#L317](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L317)，[kinematics.py#L136](../../../lerobot/src/lerobot/model/kinematics.py#L136)）。

| 参数 | 默认值 | 对求解的影响 |
|---|---|---|
| `position_weight` | 1 | 设定位置任务的权重 |
| `orientation_weight` | 0.01 | 将姿态作为软约束；设为 0 时只追踪位置。0.01 不表示角度误差为 1% |
| `max_iters` | 8 | 固定执行 8 轮求解与更新，返回前没有按末端残差筛选结果 |
| `initial_guess_current_joints` | `True` | 每帧以实测关节角为初猜；设为 `False` 时仅首次从观测初始化，此后沿用上次逆解 |

以实测关节角为初猜时，求解从机械臂实际到达的姿态出发，适合跟踪存在执行滞后的真机。沿用上次逆解有助于在多组可行解之间保持连续，但执行器限幅后，初猜可能逐渐偏离实测值。回合切换时，`InverseKinematicsEEToJoints.reset()` 清空初猜，参考位姿和跳变检查的历史位置则由各自的 `reset()` 清空。

> [!WARNING] 双臂观测中的关节顺序
> 正解按 `motor_names` 逐名取值，参考步骤按观测遍历顺序筛选指定电机，逆解初猜按遍历顺序取全部 `.pos`，夹爪步骤再取末项。双臂观测直接传给单臂处理器时，右臂夹爪值可能被当作左臂夹爪值。应先按手臂拆分观测，按模型关节顺序构造字典，为两臂分别维护参考位姿、逆解初猜和末端限步状态。

### 4.3 采集、学习与下发时的动作表示

动作标签的含义取决于采集时在哪一步记录动作。采用末端标签做监督学习时，策略可直接预测位置、旋转向量和夹爪开度共七个标量，向关节驱动器下发前再做逆解。如果工作空间裁剪发生在记录之后，标签表示的末端位置就可能与实际送入求解器的目标不同。

| 调用路径 | 记录或学习的量 | 目标处理与逆解 |
|---|---|---|
| 手机遥操作采集 | 记录换轴、末端边界检查和夹爪转换后的目标，关节观测另做正解 | 下发前以实测关节角为初猜计算逆解（[record.py#L77](../../../lerobot/examples/phone_to_so100/record.py#L77)） |
| SO 主从臂末端采集 | 主臂正解作为动作，从臂正解作为观测 | 下发时再检查末端边界并求逆解，边界处理可能改变已记录的动作目标（[record.py#L80](../../../lerobot/examples/so100_to_so100_EE/record.py#L80)） |
| 带人工干预的强化学习 | 经干预选择的增量动作，按配置附带离散夹爪指令 | 启用逆解时，依次转换增量、逐步更新参考、限制目标、换算夹爪、求取逆解（[gym_manipulator.py#L494](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L494)） |

> [!NOTE] 逆解的复用与旧接口迁移
> 强化学习路径中的 `AddIKSolutionStep` 将解复制到 `complementary_data["IK_solution"]`。设置 `use_ik_solution=True` 且该字段存在时，参考步骤优先用这组关节角计算正解，否则从观测读取关节位置（[robot_kinematic_processor.py#L386](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L386)）。
>
> LeRobot 0.7.2 按动作、观测和附加数据拆分处理步骤。旧入口 `ForwardKinematicsJointsToEE` 和 `InverseKinematicsRLStep` 会抛出带迁移提示的异常（[robot_kinematic_processor.py#L552](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L552)）。标签选择见 [[architecture/hardware/recording|采集与回放]]，训练时的相对动作变换见 [[algorithms/training/index|数据、优化与微调卷]] 的 [[algorithms/training/actions|动作表示]]。

## 5. G1 外骨骼校准与双臂逆运动学

### 5.1 从双通道采样到关节角

G1 外骨骼每臂有五组关节信号，分别对应肩部三轴、肘屈伸和腕滚转。每个关节由两路信号共同测量，理想的余弦和正弦采样点随关节转动描出单位圆。通道偏置、增益和轴间差异会使轨迹偏移或变为椭圆，若直接由两路读数求角度，两轴缩放不一致就会引入随关节转动而周期性变化的误差（[exo_calib.py#L47](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_calib.py#L47)）。

校准时先筛选采样点并拟合椭圆，再保存中心 $c$ 以及由半轴长度 $a,b$ 和主轴旋转矩阵 $R$ 构成的校正矩阵。运行时，按余弦、正弦的顺序将两路原始读数各减去 2047.5，组成二维采样点 $p$。把椭圆平移到原点、旋回主轴并分别除以半轴长度，即可得到单位圆上的坐标 $z$（[exo_calib.py#L185](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_calib.py#L185)，[exo_calib.py#L403](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_calib.py#L403)）。

$$
z=\operatorname{diag}(1/a,1/b)R^\top(p-c),\quad
\alpha=\theta_0-\operatorname{atan2}(z_y,z_x),\quad
q_{\rm exo}=\operatorname{atan2}(\sin\alpha,\cos\alpha).
$$

其中 $\theta_0$ 为零位偏移，$\alpha$ 为按外骨骼关节正方向换算的角度。`joint_z_and_angle` 通过最后一次 `atan2` 将关节角 $q_{\rm exo}$ 归入 $[-\pi,\pi]$。例如，当 $z=(0,1)$ 且零偏为零时，采样点的极角为 $\pi/2$，按零偏减去极角的约定，关节角为 $-\pi/2$（[exo_calib.py#L131](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_calib.py#L131)）。

> [!WARNING] 零位采样跨越角度分界
> 校准程序用零位角度样本的算术平均值估计 $\theta_0$。若样本跨过 $-\pi/\pi$ 分界，例如两组等量样本分别集中在 +179° 和 −179°，实际方向只相差约 2°，算术均值却接近 0°。这会使后续每次关节角换算都带有错误的零偏（[exo_calib.py#L322](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_calib.py#L322)）。

### 5.2 双手目标与有界优化

外骨骼与 G1 的每臂关节数不同，两者通过末端位姿建立对应关系。外骨骼正解先给出各腕的位置和朝向，再在世界系中为左右腕位置分别加上 $(0.6,\pm0.3,0)$ m 的偏移，左侧取正号，右侧取负号。由此得到左右手各一个 `4×4` 目标变换（[exo_ik.py#L245](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_ik.py#L245)，[exo_ik.py#L126](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_ik.py#L126)）。

> [!NOTE] 单侧目标缺失时的补全
> 外骨骼处理器维护内部关节角 `q_g1`，初值为模型中立位，随后由逆解更新。若缺少一侧目标，处理器用 `q_g1` 计算该侧当前末端位姿并补入目标；若补全后仍缺少任一侧目标，则返回空字典（[exo_ik.py#L326](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_ik.py#L326)）。

机器人侧锁定下肢、腰部和手指，每臂保留七个关节，决策变量为 $q\in\mathbb R^{14}$。两个末端坐标系分别位于腕部 yaw 关节沿局部 $x$ 轴向前 0.05 m 处。与外骨骼目标的世界系偏移不同，这段工具偏移会随手腕转动（[g1_kinematics.py#L105](../../../lerobot/src/lerobot/robots/unitree_g1/g1_kinematics.py#L105)，[g1_kinematics.py#L139](../../../lerobot/src/lerobot/robots/unitree_g1/g1_kinematics.py#L139)）。

对每只手，以正解位置减去目标位置，以 $\log(R(q)R_d^\top)^\vee$ 表示从目标朝向到正解朝向的旋转误差。按左右顺序拼接后，位置误差 $e_p$ 与旋转误差 $e_R$ 各有六维。记本次求解的初猜为 $q_{\rm last}$，关节上下限为 $q_{\min},q_{\max}$，联合优化问题为（[g1_kinematics.py#L198](../../../lerobot/src/lerobot/robots/unitree_g1/g1_kinematics.py#L198)）：

$$
\begin{aligned}
\min_q\quad&50\|e_p\|^2+\|e_R\|^2+0.02\|q\|^2+0.1\|q-q_{\rm last}\|^2\\
\text{满足}\quad&q_{\min}\le q\le q_{\max}.
\end{aligned}
$$

前两项衡量双手的跟踪误差。单手 2 cm 的平移误差对代价的贡献为 $50(0.02)^2=0.02$，而 0.1 rad 的姿态误差贡献为 0.01。第三项使解偏向较小的关节角，第四项惩罚关节角偏离初猜的程度。两臂共用同一个优化问题，显式约束只有关节上下限，代价中也未计入双臂之间的距离。

> [!NOTE] 7 自由度冗余臂与两项正则的几何作用
> 单臂 7 个关节对应 6 自由度末端位姿，存在 1 维零空间（常见为肘部绕肩腕连线摆动），仅约束位姿误差无法唯一确定关节角。代价中的 $0.1\|q-q_{\rm last}\|^2$ 起到近端阻尼作用，抑制相邻帧的解分支跳变与奇异点剧烈摆动；$0.02\|q\|^2$ 则在零空间内将肘部姿态温和拉向适中关节角，避免长期漂移至限位边缘。

### 5.3 求解结果与最终关节指令

双臂逆解还要经过滑窗滤波、冻结关节恢复和关节速度限制。滑窗作用于整组关节角，连续两次完全相同的向量只计入一次；窗口未满时直接输出最新值。窗口填满后，历史解在输出中所占的权重高于最新解，因此即使优化已跟踪到目标，滤波后的末端位姿仍可能滞后。

| 阶段 | 参数或条件 | 输出与状态变化 |
|---|---|---|
| 数值优化 | IPOPT，最多 50 轮，容差 $10^{-6}$ | 求解双臂 14 维关节角 |
| 加权滑窗 | 窗口长 4，由旧到新依次加权 0.4、0.3、0.2、0.1 | 某关节依次为 0、0.1、0.2、0.3 rad 时，第四次输出 $0.4\times0+0.3\times0.1+0.2\times0.2+0.1\times0.3=0.1$ rad（[g1_kinematics.py#L34](../../../lerobot/src/lerobot/robots/unitree_g1/g1_kinematics.py#L34)） |
| 求解成功 | 关节速度、加速度均取零 | 对滤波后的关节角计算逆动力学前馈力矩；外骨骼处理器以 `self.q_g1, _ = ...` 仅接收关节角 |
| 冻结关节 | 求解前保存指定关节的旧值 | 求解后将这些关节恢复到旧值，再生成 `.q` 字典（[exo_ik.py#L346](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_ik.py#L346)） |
| 限制关节速度 | 启用限速且已有上一条指令 | 遥操作器按经过的时间限制各关节相对上一条指令的变化量（[unitree_g1.py#L253](../../../lerobot/src/lerobot/teleoperators/unitree_g1/unitree_g1.py#L253)） |

> [!WARNING] 求解失败后的内部状态
> 求解失败时，求解器先取出调试解，按同一规则更新滑窗，将滤波结果写入 `init_data`，随后返回调用方传入的当前关节角和零力矩。因此，即便本次返回的关节角保持原值，进入滑窗的调试解仍可能影响后续输出（[g1_kinematics.py#L241](../../../lerobot/src/lerobot/robots/unitree_g1/g1_kinematics.py#L241)）。

> [!NOTE] 电机顺序与模型顺序
> 单独调用 `solve_tau` 时，关节角先从电机顺序置换到模型顺序，计算出的力矩再按相反方向置换。外骨骼处理器生成 `.q` 字典时则直接按电机枚举顺序读取数组。更换 URDF 后，应按关节名逐一核对数组索引与电机的对应关系（[g1_kinematics.py#L270](../../../lerobot/src/lerobot/robots/unitree_g1/g1_kinematics.py#L270)）。

## 6. 末端跟踪误差的定位

关节轨迹平滑时，末端仍可能偏离目标。定位偏差时，可在同一控制周期内保留求解前的目标位姿、各处理阶段的关节角和实测关节角，使用相同的机器人模型与工具坐标系分别计算正解。位置偏差用两点间的距离衡量，姿态偏差用相对旋转的主值角衡量。若偏差主要出现在最终指令与实测位姿之间，可进一步检查 [[algorithms/control/control|增益、前馈与控制周期]]。

| 比较对象 | 偏差出现时优先检查的因素 |
|---|---|
| 期望的工具运动与求解前目标 | 手机校准与换轴、旋转增量的乘法顺序、参考位姿的更新时刻，以及工作空间裁剪 |
| 求解前目标与求解器输出关节角对应的位姿 | 工具坐标系、目标可达性、奇异位置、初猜和两类误差的权重 |
| 原始逆解、滤波后与限幅后的末端位姿 | G1 滑窗中历史解的权重、冻结关节恢复和关节限速各自引入的偏移 |
| 最终下发关节角的正解与实测位姿 | 对齐指令与回读的时刻，比较指令变化后各关节的响应延迟与跟踪误差 |
