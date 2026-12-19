# 运动学与旋转：从手里的位姿到关节逆解
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|方法卷]] · [[algorithms/control/control|下一章：真机控制]]

让夹爪向前移动 2 cm，首先要确定“前”指手机、机器人基座还是夹爪自身的朝向。接着要决定哪几个关节承担这段位移、是否保持姿态、遇到够不到的目标怎么办。LeRobot 里有两条可对照的实现：SO 系列把工作分解成若干处理步骤和一个固定基座求解器，Unitree G1 把两只手放进同一个有界优化问题。

## 位姿里究竟有几个数

设 $T_{WE}$ 把末端坐标系 $E$ 的点转换到世界系 $W$。它包含一个旋转矩阵 $R$ 和一个平移向量 $p$：

$$
T_{WE}=\begin{bmatrix}R&p\\0&1\end{bmatrix},\qquad x_W=Rx_E+p.
$$

机器人描述文件 URDF 给出各关节的轴、固定偏移及父子关系。沿基座到工具的链把变换相乘，得到正运动学 $T_{WE}=F(q)$。若最后一段工具沿腕部局部 $x$ 轴长 0.05 m，它对世界坐标的贡献是 $R_{\rm wrist}(0.05,0,0)^\top$。腕部绕世界 $z$ 轴转 90° 后，这一段沿世界 $y$ 轴。目标帧选成腕关节而非工具尖端时，位置偏差会跟着腕部转动。

[RobotKinematics](../../../lerobot/src/lerobot/model/kinematics.py#L61) 加载 URDF，固定浮动基座，为 `target_frame_name` 建立任务。默认目标名为 `gripper_frame_link`。给定长度为 $J$ 的 `joint_names`，[正解](../../../lerobot/src/lerobot/model/kinematics.py#L88)取输入前 $J$ 项，度转弧度，逐名写到模型，更新后返回 `4×4` 的世界系变换。这一实例会改写模型关节状态，多个步骤共用它时要注意调用顺序。

[SO 正解处理](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L464) 按 `motor_names` 取 `.pos`，删除对应键，写出三项 `ee.x/y/z`、三项 `ee.wx/wy/wz` 与 `ee.gripper_pos`。于是五个控制末端的转动关节加一个夹爪，能变成七个标量。后三个旋转分量表示**旋转向量，单位为弧度**，字母 `w` 在这里没有时间导数的含义。夹爪开度单独传递。SO 的 `use_degrees` 只改变臂关节，夹爪仍用 0 到 100 的行程值，见 [[architecture/devices|校准与单位]]。

若 `joint_names` 只列出参与运动学的关节，逆解包装器会[保留输入尾部](../../../lerobot/src/lerobot/model/kinematics.py#L150)；若像[手机示例](../../../lerobot/examples/phone_to_so100/record.py#L70)一样传整条总线的名字，模型必须识别这些名字，且包装器会对列出的每一项做角度换算。最终发给名为 `gripper` 的电机的值由处理器另行覆盖。这两个层次要分开核对，尤其当 URDF 中夹爪关节会改变目标帧时。

## 旋转的三种表示和两种乘法顺序

本地 [Rotation](../../../lerobot/src/lerobot/utils/rotation.py#L29) 单个对象内部保存 `xyzw` 四元数，构造时要求形状 `(4,)`、范数有限且非零，然后单位化。设旋转向量 $\omega=\theta u$，$u$ 为单位轴。它对应的四元数是

$$
q=\left(u\sin\frac{\theta}{2},\ \cos\frac{\theta}{2}\right).
$$

当 $\theta<10^{-8}$，[from_rotvec](../../../lerobot/src/lerobot/utils/rotation.py#L51) 使用 $(\omega/2,1)$ 近似，避免小角度除法。[from_matrix](../../../lerobot/src/lerobot/utils/rotation.py#L82) 先看矩阵迹；迹非正时选较大的对角元素来恢复分量，避免转角接近 $\pi$ 时除以很小的 $w$。[as_rotvec](../../../lerobot/src/lerobot/utils/rotation.py#L152) 先将 $w<0$ 的四元数整体翻号，再取主值角。$q$ 与 $-q$ 表示同一旋转，绕同一轴从 179° 走到 181°，输出向量却可能从 +179° 跳到 −179°。若把两个三维数组直接相减，会算出 358° 的变化。更合适的旋转距离是 $\|\log(R_2 R_1^\top)^\vee\|$，此例为 2°，其中 $\vee$ 表示把反对称矩阵还原成三维向量。

对象乘法 [A * B](../../../lerobot/src/lerobot/utils/rotation.py#L260) 先施加 $B$ 再施加 $A$。对世界系增量用左乘 $\Delta R\,R$，对工具系增量用右乘 $R\,\Delta R$。例如初始 $R=R_z(90^\circ)$，再转 $R_x(90^\circ)$。对局部 $x$ 轴，左乘结果是世界 $z$，右乘结果是世界 $y$。只用初始姿态为单位矩阵的算例，发现不了左右乘颠倒。

批量数据还有另一组入口：

- [apply](../../../lerobot/src/lerobot/utils/rotation.py#L195) 接收 `(3,)` 或 `(N,3)`，把行向量右乘 $R^\top$，与列向量公式 $Rx$ 相同。`inverse=True` 使用逆旋转。
- [quat_xyzw_to_matrix](../../../lerobot/src/lerobot/utils/rotation.py#L340) 先按最后一维归一化，`_raw` 版本直接使用分量。例如 `(0,0,0,2)` 经普通版得到单位矩阵，原始版得到 $4I$。批量归一化直接除范数，要在数据入口处理零向量。
- [欧拉角转换](../../../lerobot/src/lerobot/utils/rotation.py#L299) 将输入展成 `(-1,3)`，按 $R_z(\mathrm{yaw}) R_y(\mathrm{pitch}) R_x(\mathrm{roll})$ 组合。[逆转换](../../../lerobot/src/lerobot/utils/rotation.py#L401) 在 $|\cos(\mathrm{pitch})|\le10^{-6}$ 时固定 roll 为零，把剩余旋转归入 yaw。俯仰接近直角时，应比较重建的旋转矩阵。

## 手机到 SO：两次设参考点

第一处参考在手机。iOS [把 `wxyz` 调成 `xyzw`](../../../lerobot/src/lerobot/teleoperators/phone/teleop_phone.py#L283)，Android [从齐次矩阵取旋转](../../../lerobot/src/lerobot/teleoperators/phone/teleop_phone.py#L422)。二者都先扣掉随手机旋转的相机偏移 $Rc$。给定校准时的方向 $R_0$ 和位置 $p_0$，[BasePhone](../../../lerobot/src/lerobot/teleoperators/phone/teleop_phone.py#L115) 输出

$$
p_c=R_0^\top(p_{\rm raw}-p_0),\qquad R_c=R_0^\top R_{\rm raw}.
$$

这里 $p_{\rm raw}$ 已扣除相机偏移。每次从松开到按下使能键，[iOS](../../../lerobot/src/lerobot/teleoperators/phone/teleop_phone.py#L309) 与 [Android](../../../lerobot/src/lerobot/teleoperators/phone/teleop_phone.py#L464) 都只重设位置原点。若松手时旋转手机，重新按下后位移归零，方向仍相对最初的旋转校准。iOS 无有效姿态时返回空字典；直接交给需要 `phone.enabled` 的处理器会在取键处失败。

第二处参考在机械臂。[MapPhoneActionToRobotAction](../../../lerobot/src/lerobot/teleoperators/phone/phone_processor.py#L59) 把位置和旋转向量都按 $(x,y,z)\mapsto(y,-x,z)$ 换轴。[EEReferenceAndDelta](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L119) 在使能上升沿锁存当前正解 $T_r$，然后计算

$$
p_d=p_r+\operatorname{diag}(s_x,s_y,s_z)\,p_{\rm mapped},\qquad R_d=\exp([\omega_{\rm mapped}]_\times)R_r.
$$

$[\omega]_\times$ 是表示叉乘的反对称矩阵。代码按世界系加平移，旋转左乘；三个步长只缩放平移。假设锁存时 $p_r=(0.20,0.05,0.12)$ m，之后手机校准坐标位移为 $(0.02,0.04,-0.01)$ m，示例步长均为 0.5。换轴后位移为 $(0.04,-0.02,-0.01)$，目标是 $(0.22,0.04,0.115)$ m。只要手机保持不动，目标就保持在这里。

`use_latched_reference=False` 时每轮以新正解为起点，持续输入相同增量会反复推进。松开使能键时，步骤沿用上一次计算的位姿，初次处于禁用状态则用当下正解。它缓存的是后续安全处理前的目标；`gripper_vel` 仍会传递。这个细节解释了为什么松手后夹爪仍能运动，也解释了为什么限步模式下机械臂可能继续接近缓存目标。

### 位置、跳变、夹爪各有不同的限制

[EEBoundsAndSafety](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L230) 先把位置逐轴夹进工作空间长方体，再和**上一条通过该步骤的位置命令**比较。假设两点之差为 $(0.06,0.08,0)$ m，范数为 0.10 m。默认上限 0.05 m，默认 `raise_on_jump=True` 会抛出异常，旧参考点保留。改成 `False` 会按方向同比例缩到 $(0.03,0.04,0)$ m 并更新缓存。第一帧没有前一目标，只有空间边界；姿态三项原样传递。

长方体可以从各坐标单独的极值估计。[关节与末端范围采集](../../../lerobot/src/lerobot/scripts/lerobot_find_joint_limits.py#L171)在预热后逐项更新最小和最大值。若平面臂最远只能到半径 0.3 m，分别到过 $(0.3,0)$ 和 $(0,0.3)$，包围盒角点 $(0.3,0.3)$ 离原点约 0.424 m，仍在臂长之外。可达性、姿态、连杆碰撞和关节变化量需要分别判断。

[GripperVelocityToJoint](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L417) 取观测里最后一个 `.pos`，执行 $g_d=\operatorname{clip}(g+s\,v,g_{\min},g_{\max})$。默认 $s=20$，$g=92,v=0.6$ 给出 100。该步按次累加，没有乘经过的秒数。离散分支取 $v=(1-k)g_{\max}$；[手柄枚举](../../../lerobot/src/lerobot/teleoperators/gamepad/teleop_gamepad.py#L37) 把 0、1、2 命名为关闭、保持、打开。按实际公式，若 $s=1$、范围为 0 到 100，三者分别导向 100、当前位置、0。判断实物开合需要结合夹爪标定方向，尤其要检查连续与离散输入的符号约定。

## SO 逆解：初猜、权重与可达性

正解容易求值，反过来可能有多个解，也可能没有精确解。看一个可手算的平面例子：两段连杆都长 0.1 m，目标为 $(0.1,0.1)$ m。由余弦定理，

$$
\cos q_2=\frac{x^2+y^2-l_1^2-l_2^2}{2l_1l_2}=0.
$$

于是 $(q_1,q_2)=(0^\circ,90^\circ)$ 和 $(90^\circ,-90^\circ)$ 都到达目标，末端朝向却分别为 90° 与 0°。若目标恰好在完全伸直处，微小的径向位移难以由关节一阶变化产生，这就是奇异位置附近逆解对误差敏感的原因。

用局部线性化理解数值逆解：令位姿误差分成位置 $e_p$ 和旋转 $e_R$，雅可比矩阵 $J_p,J_R$ 描述关节微动对它们的影响。一个解释权重作用的近似问题是

$$
\min_{\Delta q}\;w_p\|J_p\Delta q-e_p\|^2+w_R\|J_R\Delta q-e_R\|^2.
$$

本地 [RobotKinematics.inverse_kinematics](../../../lerobot/src/lerobot/model/kinematics.py#L100) 把软任务交给 Placo，默认位置权重为 1、方向权重为 0.01，执行 [8 轮求解与运动学更新](../../../lerobot/src/lerobot/model/kinematics.py#L136)，然后取回关节角并转成度。上式说明局部几何关系；矩阵分解、求解器如何解释权重等细节由底层实现。包装器这里按固定次数迭代，返回前没有按末端残差筛选结果。五个臂关节通常无法独立满足六维位姿，`orientation_weight=0` 可只追位置；较小非零权重保留软姿态偏好。权重 0.01 也没有“角度误差 1%”的含义。

[InverseKinematicsEEToJoints](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L317) 还有一份状态 `q_curr`。`initial_guess_current_joints=True` 每帧使用实测关节；设为 `False` 时，首次从观测初始化，随后沿用上次逆解。前者适合跟随有滞后的真机，后者可以维持解的连续性，却会在执行器限幅后逐渐偏离实测。`reset()` 清掉初猜；参考位姿和跳变检查各自另有 `reset()`。

一个容易忽略的形状问题：正解助手按名字取值，参考步骤按观测遍历顺序筛选指定电机，逆解初猜却按观测遍历顺序收集**所有** `.pos`，夹爪步骤再取末项。若把双臂观测直接送入单臂步骤，即使数量足够，也可能把右臂夹爪当左臂夹爪。建议先按单臂切分，按模型关节顺序构造字典，再分别保留各臂的参考、初猜和末端限步状态。

### 同一个求解器在三条路径上的位置

| 调用方 | 学习或记录的量 | 逆解发生在哪里 |
|---|---|---|
| [手机采集](../../../lerobot/examples/phone_to_so100/record.py#L77) | 手机映射、末端边界和夹爪转换后的目标；观测另做正解 | 下发前用实测关节作初猜。 |
| [SO 主从臂末端采集](../../../lerobot/examples/so100_to_so100_EE/record.py#L80) | 主臂正解为动作，从臂正解为观测 | 末端边界检查和逆解都在下发管线；边界修改可能在动作标签之后发生。 |
| [带人工干预的强化学习](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L494) | 干预选择后的增量输入，按配置带离散夹爪 | 动作管线先转增量、逐步更新参考、限制目标、换算夹爪，再逆解。[AddIKSolutionStep](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L386) 拷贝解到 `complementary_data`；参考步骤在 `use_ik_solution=True` 且该字段存在时优先使用它。 |

这些变换发生在数据采集或执行阶段。用末端标签做监督学习时，策略可以直接预测七个量；发往关节驱动之前仍须恢复逆解步骤。旧资料中的 `ForwardKinematicsJointsToEE` 与 `InverseKinematicsRLStep` 在本地是[抛出迁移提示的入口](../../../lerobot/src/lerobot/robots/so_follower/robot_kinematic_processor.py#L552)，实际步骤按动作、观测和附加数据拆分。标签的选择见 [[architecture/recording|采集与回放]]，相对动作的训练变换见 [[algorithms/training/actions|动作表示]]。

## G1：从外骨骼的椭圆信号到两只手的联合优化

G1 外骨骼的[每臂五组信号](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_calib.py#L47)覆盖肩部三轴、肘屈伸、腕滚转。每个关节有两路采样；理想正余弦会画出圆，偏置、增益和轴间差异可使其成为椭圆。校准时先[筛选样本并拟合椭圆](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_calib.py#L185)，再存中心 $c$、半轴 $a,b$ 和主轴旋转 $R$ 构成的[校正矩阵](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_calib.py#L403)。运行时两路原值按代码顺序取余弦、正弦，先各减 2047.5，再计算

$$
z=\operatorname{diag}(1/a,1/b)R^\top(p-c),\quad
\alpha=\theta_0-\operatorname{atan2}(z_y,z_x),\quad
q=\operatorname{atan2}(\sin\alpha,\cos\alpha).
$$

这里的符号可在 [joint_z_and_angle](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_calib.py#L131) 直接核对。例如校正后 $z=(0,1)$、零偏为零，关节角为 $-\pi/2$。若两轴缩放不一致就直接取角，误差会随关节转动而周期性变化。另一个边界是[用普通算术平均估零](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_calib.py#L322)：零位样本若跨过 $-\pi/\pi$，例如 ±179°，算术均值会靠近 0°。

[外骨骼正解](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_ik.py#L245) 得到腕部方向和位置，世界系位置再加上[左、右偏移](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_ik.py#L126) $(0.6,\pm0.3,0)$。缺一侧目标时，[助手](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_ik.py#L326)用内部 `q_g1` 的该侧正解补齐；仍缺目标就返回空字典。这个内部姿态从模型中立位开始，随后由逆解更新。

机器人侧的 [G1_29_ArmIK](../../../lerobot/src/lerobot/robots/unitree_g1/g1_kinematics.py#L105) 锁定下肢、腰和手指，保留每臂七关节。在两个腕 yaw 关节局部 $x$ 轴前方 0.05 m [增加末端帧](../../../lerobot/src/lerobot/robots/unitree_g1/g1_kinematics.py#L139)。左右目标各为 `4×4`，决策变量 $q\in\mathbb R^{14}$。将两手的位置误差拼成六维向量 $e_p$，各自的 $\log(R(q)R_d^\top)^\vee$ 拼成六维 $e_R$。[显式代价和约束](../../../lerobot/src/lerobot/robots/unitree_g1/g1_kinematics.py#L198) 是

$$
\begin{aligned}
\min_q\quad&50\|e_p\|^2+\|e_R\|^2+0.02\|q\|^2+0.1\|q-q_{\rm last}\|^2\\
\text{满足}\quad&q_{\min}\le q\le q_{\max}.
\end{aligned}
$$

第三项偏向较小关节角，第四项惩罚偏离初猜。单手 2 cm 平移误差贡献 $50(0.02)^2=0.02$，0.1 rad 姿态误差贡献 0.01。两手共用一个优化问题，但这里列出的约束只有关节上下限；双臂之间的距离没有进入代价。求解配置为 IPOPT，最多 50 轮、容差 $10^{-6}$。

返回路径还有三个会影响真实轨迹的细节：

1. [加权滑窗](../../../lerobot/src/lerobot/robots/unitree_g1/g1_kinematics.py#L34) 忽略与上次完全相同的向量；窗口未满时返回最新值。满四项后，队列由旧到新分别乘 0.4、0.3、0.2、0.1。某关节依次为 0、0.1、0.2、0.3 rad，第四次输出 0.1 rad，最旧的解权重最高。
2. [求解失败分支](../../../lerobot/src/lerobot/robots/unitree_g1/g1_kinematics.py#L241) 会取调试解，先更新滑窗和 `init_data`，随后返回传入的当前关节和零力矩。因此一次失败也可能影响后续滑窗。成功时对滤波后的解用零速度、零加速度计算逆动力学前馈；外骨骼助手在 `self.q_g1, _ = ...` 处丢弃这项力矩。
3. [冻结关节](../../../lerobot/src/lerobot/teleoperators/unitree_g1/exo_ik.py#L346) 是求解后恢复相应旧值，之后[遥操作器](../../../lerobot/src/lerobot/teleoperators/unitree_g1/unitree_g1.py#L253)再按时间限制变化量。两者都会改变优化结果。单独的 [solve_tau](../../../lerobot/src/lerobot/robots/unitree_g1/g1_kinematics.py#L270) 显式在电机顺序和模型顺序之间双向置换；外骨骼助手生成 `.q` 字典时直接枚举数组。换 URDF 后应逐名核对索引。

如果关节看起来平滑而手的位置偏离预期，建议先将最终下发角度按相同模型做正解，分别比较优化前目标、滤波后位姿、限幅后位姿与实测位姿。前两者的差异定位几何和求解问题，后两者则引向 [[algorithms/control/control|增益、前馈与控制周期]]。
