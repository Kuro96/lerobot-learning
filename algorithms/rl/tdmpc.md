# TD-MPC：潜空间短程规划与时序差分学习

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/rl/index|强化学习卷]] · [[algorithms/rl/sac|下一章：SAC]]

TD-MPC（[Hansen 等，ICML 2022](https://proceedings.mlr.press/v162/hansen22a.html)）将时序差分学习与模型预测控制（MPC）结合，在潜空间中预测短期奖励，用末端价值估计后续回报。LeRobot 0.7.2 的策略入口 `TDMPCPolicy`（注册名 `tdmpc`）采用 [FOWM](https://arxiv.org/abs/2310.16029) 的估值方法（[modeling_tdmpc.py#L17](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L17)）。训练 Q 时，用**真实下一观测上的 V** 构造目标；规划时，用**预测末状态上的 Q** 估计候选轨迹的后续回报。

## 1. 输入输出与数据契约

设规划长度为 $H$（`horizon`，默认 5）。在第 $t$ 步，机器人根据观测 $o_t$ 执行动作 $a_t$，获得奖励 $r_t$ 并接收下一观测 $o_{t+1}$。为了给每次转移提供起点和终点，训练窗口需要 $H+1$ 帧观测，帧偏移为 $0,\dots,H$；动作与 `next.reward` 记录在同一行，帧偏移均为 $0,\dots,H-1$（[configuration_tdmpc.py#L197](../../../lerobot/src/lerobot/policies/tdmpc/configuration_tdmpc.py#L197)）。

数据集按帧率将帧偏移换算为时间偏移。以 $H=5$、采样频率 10 Hz 为例，最后一个动作及其结果奖励位于距起点 0.4 秒的数据行，末帧观测则位于 0.5 秒处。推理时只需当前一帧观测（`n_obs_steps=1`），后续状态由动力学模型逐步预测（[factory.py#L73](../../../lerobot/src/lerobot/datasets/factory.py#L73)）。

记批大小为 $B$，动作维度为 $A$，潜空间维度为 $Z$，Q 头数为 $E$，本体状态和环境状态的维度分别为 $S,P$。取 $B=8,A=3,Z=50,E=5$，其中后两项为默认值。训练时，`forward` 将多维张量的批次轴与时间轴互换，得到下表中的形状（[modeling_tdmpc.py#L325](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L325)）：

| 字段 | 时间轴在前的形状 | 含义 |
|---|---|---|
| `observation.state` | `[6, 8, S]` | 起始本体状态及 5 步后继本体状态 |
| `observation.environment_state`（可选） | `[6, 8, P]` | 与本体状态逐帧对齐的环境状态，如目标物体坐标 |
| `observation.image`（可选） | `[6, 8, C, W, W]` | 单路正方形图像，通道数为 $C$，边长为 $W$ |
| `action` | `[5, 8, 3]` | 每次转移对应一个动作向量 |
| `next.reward` | `[5, 8]` | 每次转移对应一个标量奖励；向各 Q 头复制目标时要求奖励张量恰有两个轴 |
| `index` | `[8]` | 每个样本一个索引 |
| `pad.time.observation.state` | `[6, 8]` | 本体状态的时间补齐掩码，`True` 表示补齐 |
| `pad.time.action`、`pad.time.next.reward` | 各 `[5, 8]` | 分别标识补齐的动作和奖励 |

> [!WARNING] 无图像训练时的环境状态
> 训练批次的大小取自 `batch["index"].shape[0]`，窗口长度则从后继图像的时间轴读取，无图像时改读 `observation.environment_state`。因此，即使编码器能单独处理关节状态，只含 `observation.state` 的训练批次仍会触发键错误。无图像时可同时提供本体状态和目标物体坐标（[modeling_tdmpc.py#L347](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L347)）。

图像和状态默认保留原尺度，动作必须按各维极值做 `MIN_MAX` 归一化，映射到 $[-1,1]$。若某轴的命令范围为 $[-0.02,0.02]$ 米，规划值 0.5 经后处理还原为 0.01 米。该轴的取值范围越大，相同的搜索噪声对应的实际位移就越大（[configuration_tdmpc.py#L157](../../../lerobot/src/lerobot/policies/tdmpc/configuration_tdmpc.py#L157)，[processor_tdmpc.py#L57](../../../lerobot/src/lerobot/policies/tdmpc/processor_tdmpc.py#L57)，[normalize_processor.py#L367](../../../lerobot/src/lerobot/processor/normalize_processor.py#L367)）。

## 2. 模型结构与信息流

任务导向的潜空间动力学模型 `TDMPCTOLD` 将窗口起点的观测编码为 $z_0=h_\theta(o_0)$。图像逐帧经过四层步幅为 2 的卷积，再展平并线性投影；本体状态和环境状态分别由独立的多层感知机（MLP）编码。各分支均以 LayerNorm 和 Sigmoid 结束，输出相同维度的向量（[modeling_tdmpc.py#L522](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L522)）。

多模态融合对各分支的输出逐坐标取算术平均。默认情况下，即使同时输入图像、本体状态和环境状态，融合后的潜变量仍为 50 维。此时每个分支的权重为三分之一，若只保留两个分支，每个分支的权重就变为二分之一。因此，模态的增减或某一路输入分布的变化都会改变融合结果（[modeling_tdmpc.py#L750](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L750)）。

训练时，模型从 $z_0$ 出发，依次将数据集中记录的动作 $a_t$ 与当前潜变量 $z_t$ 拼接，用两个独立网络预测下一潜变量和即时奖励。第 $j$ 个动作价值头还以同一对状态和动作为输入，估计执行该动作后的回报；状态价值头则只根据当前潜变量估计回报。记在线模型的参数为 $\theta$，则单步计算为：

$$
z_{t+1}=f_\theta(z_t,a_t),\qquad
\hat r_t=R_\theta(z_t,a_t),\qquad
q_{jt}=Q_{\theta,j}(z_t,a_t),\quad v_t=V_\theta(z_t).
$$

| 分支 | 单步输入形状 | 示例窗口的输出形状 | 输出含义 |
|---|---|---|---|
| 动力学 $f_\theta$ | `[B, Z+A]` | `z_preds`：`[6, 8, 50]` | 起点编码与 5 次经 Sigmoid 的潜状态预测 |
| 奖励 $R_\theta$ | `[B, Z+A]` | `reward_preds`：`[5, 8]` | 与动作逐步对齐的无界标量 |
| 动作价值 $Q_{\theta,j}$ | `[B, Z+A]` | `q_preds_ensemble`：`[5, 5, 8]` | 三个轴依次为 Q 头、时间、批次；此例恰有 $E=H=5$ |
| 状态价值 $V_\theta$ | `[B, Z]` | `v_preds`：`[5, 8]` | 每个动作执行前的状态价值 |
| 策略 $\pi_\theta$ | `[B, Z]` | `[5, 8, 3]` | 从 $z_t$ 预测动作，末层用 Tanh 限制输出范围 |

多步预测的关键在于保留相邻时间步之间的依赖。例如，第二步的预测为 $z_2=f_\theta(f_\theta(h_\theta(o_0),a_0),a_1)$，真实观测 $o_1,o_2$ 用于构造监督目标。由于相邻两步之间没有截断梯度，第二步的误差能沿动力学模型回传到第一步。若每步都用真实观测的编码替换预测状态，训练就无法反映连续规划时的误差累积。

> [!NOTE] 表征学习与初始化
> 动力学、奖励和各 Q 头的输入维度为 $Z+A$，策略与 V 头的输入维度为 $Z$。初始化时，奖励头与所有 Q 头的末层权重和偏置均置零。训练通过下一潜变量的一致性、奖励与价值预测来约束表征，损失中没有像素重建项（[modeling_tdmpc.py#L604](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L604)）。

## 3. 训练目标与损失细节

### 3.1 潜状态与价值函数的监督目标

训练开始时，目标模型由在线模型深拷贝得到。其参数不参与梯度计算，后续通过指数移动平均（EMA）更新。用上横线表示目标模型，$\operatorname{sg}$ 表示停止梯度，$\gamma$ 表示回报折扣因子（`discount`，默认 0.9）。先考虑没有补齐的时间步，以下三个目标均在同一无梯度区间内构造（[modeling_tdmpc.py#L80](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L80)，[modeling_tdmpc.py#L366](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L366)）：

$$
\begin{aligned}
z^*_{t+1}&=\bar h(o_{t+1}),\\
y^Q_t&=r_t+\gamma V_\theta\big(h_\theta(o_{t+1})\big),\\
y^V_t&=\min_{j\in J}\bar Q_j(\operatorname{sg}(z_t),a_t).
\end{aligned}
$$

同一帧真实后继观测有两种用途。目标编码器给出动力学预测应接近的潜状态，在线编码器和在线 V 则提供 Q 的时序差分目标 $y^Q$ 中的后续回报。原始 TD-MPC 用策略生成下一动作，再以 $Q(z,\pi(z))$ 估值。这里沿用 [Implicit Q-Learning](https://arxiv.org/abs/2110.06169) 的思路，直接估计状态价值，避免在构造训练目标时对数据集中未出现的下一动作做价值外推。

> [!NOTE] 无像素重建时的潜空间坍缩防护
> 仅最小化预测与编码的一致性误差 $\|f_\theta(z_t,a_t)-\bar h(o_{t+1})\|^2$ 时，将所有观测映射为同一常向量 $z\equiv c$ 即可使该项归零。防止坍缩依赖两层约束：目标编码器 $\bar h$ 经停止梯度与 EMA 慢速更新，阻断单步梯度双向拉近；同一潜状态 $z_t$ 同时承担奖励 $R_\theta$ 与价值 $Q_\theta,V_\theta$ 预测，常向量无法区分回报不同的状态。

V 的监督目标 $y^V$ 来自目标 Q 头，它们在预测的潜状态上评估数据中记录的动作。记参与取最小值的头索引为 $J$。当 $E>2$ 时，`Qs(return_min=True)` 有放回地随机抽取两个头，取二者估值的较小值，因此两次可能抽到同一个头；当 $E\le 2$ 时，直接取所有头的最小值（[modeling_tdmpc.py#L682](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L682)）。

### 3.2 一致性、奖励与价值回归

对单条轨迹的一个时间步，潜状态一致性误差沿潜空间维度取均值，奖励误差直接对两个标量作差后平方，Q 误差则沿各头求和。因此，在各头平均误差不变时，增大 `q_ensemble_size` 会提高 Q 项在总损失中的相对权重，同时改变规划时用于估计分歧的头数（[modeling_tdmpc.py#L387](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L387)）：

$$
\ell_z=\frac{\|z_{t+1}-z^*_{t+1}\|^2}{Z},\qquad
\ell_r=(\hat r_t-r_t)^2,\qquad
\ell_Q=\sum_{j=1}^E(q_{jt}-y^Q_t)^2.
$$

同一状态下，数据集中不同动作的回报可能相差很大。为了使 V 更接近高回报动作的价值，状态价值回归采用非对称平方损失，即期望分位数回归（expectile regression）。令 $\delta_t=y^V_t-v_t$，当预测低于目标时赋予权重 $\tau$，否则赋予权重 $1-\tau$（[modeling_tdmpc.py#L435](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L435)）：

$$
\ell_V=
\begin{cases}
\tau\delta_t^2 & \delta_t>0,\\
(1-\tau)\delta_t^2 & \delta_t\le 0 .
\end{cases}
$$

以默认的 `expectile_weight` 即 $\tau=0.9$ 为例，设同一状态下等概率出现 0 和 1 两个目标。对任意预测值 $0<v<1$，期望损失为 $[0.1v^2+0.9(1-v)^2]/2$，对 $v$ 求导得 $v-0.9$。最优预测为 $v=0.9$，高于算术平均值 0.5。这个偏向高回报动作的估计又通过 $y^Q$ 传递到前一步。

> [!NOTE] 期望分位数回归如何替代动作最大化
> $Q$ 的自举目标 $y^Q$ 依赖 $V$，$V$ 的监督目标 $y^V$ 又取自数据集中已记录动作的 $\bar Q$。若 $\tau=0.5$，$\ell_V$ 退化为均方误差，$V(z)$ 仅逼近行为策略的平均回报；取 $\tau=0.9$ 后，低估高回报动作的惩罚权重为高估时的 9 倍，使 $V(z)$ 贴近数据支撑集内 $\bar Q(z,a)$ 的上分位，从而无需查询分布外动作即可近似 $\max_a Q$。

### 3.3 策略的优势加权回归

策略的回归目标是数据中记录的动作。动作相对于状态价值基线的优势 $A_t$ 越大，该动作的预测误差在策略损失中占的权重就越高。令 $\tilde z_t=\operatorname{sg}(z_t)$，以目标 Q 头的较小估值减去在线 V 得到优势，再对缩放后的优势取指数，将权重上限设为 100（[modeling_tdmpc.py#L455](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L455)）：

$$
\begin{aligned}
A_t&=\min_{j\in J'}\bar Q_j(\tilde z_t,a_t)-V_\theta(\tilde z_t),\\
w_t&=\min(100,\exp(\beta A_t)),\\
\ell_\pi&=\operatorname{sg}(w_t)\|\pi_\theta(\tilde z_t)-a_t\|^2.
\end{aligned}
$$

默认的优势缩放系数 `advantage_scaling` 为 $\beta=3$。当两个动作的优势分别为 $0.5$ 和 $-0.5$ 时，权重约为 4.48 和 0.223，同等大小的动作误差对损失的贡献相差约 20 倍。由于输入潜变量和回归权重均已停止梯度，这一项只更新策略头。

> [!NOTE] 优势估计与回归尺度
> 计算优势时会重新抽取 Q 头，索引 $J'$ 可能与计算 V 目标时的 $J$ 不同。对于各维独立且方差固定为 1 的高斯分布，动作的负对数似然等于各维平方误差之和的一半再加常数。这里省略常数，将系数交由 `pi_coeff` 控制，动作维度上的误差仍按求和归约。

### 3.4 时间掩码与损失归约

将各 `pad.time.*` 掩码取反，得到起始本体状态、当前动作、当前奖励和后继本体状态的有效标志，依次记为 $m_0$、$m_{a,t}$、$m_{r,t}$、$m_{o,t+1}$。五项损失都乘以公共掩码 $m_0m_{a,t}$ 和时间衰减因子 $\rho^t$。其中 $\rho$ 由 `temporal_decay_coeff` 指定，控制远期预测误差在训练中的权重，与回报折扣因子 $\gamma$ 的作用不同。

| 损失 | 额外乘入的有效标志 | 时间与批次归约 | 系数及默认值 |
|---|---|---|---|
| 潜状态一致性 | $m_{o,t+1}$ | 时间求和，批次取均值 | `consistency_coeff=20` |
| 奖励 | $m_{r,t}$ | 时间求和，批次取均值 | `reward_coeff=0.5` |
| 动作价值 Q | $m_{r,t}m_{o,t+1}$ | 时间求和，批次取均值 | `value_coeff=0.1` |
| 状态价值 V | 无 | 时间求和，批次取均值 | `value_coeff=0.1` |
| 策略 | 无 | 时间与批次一起取均值 | `pi_coeff=0.5` |

> [!WARNING] 回合结束与后继观测补齐
> 若动作和奖励仍有效，但下一观测因跨越回合边界而补齐，该步只保留奖励、V 和策略损失。一致性和 Q 误差均归零，终点奖励也不会单独成为该步的 Q 目标。反之，若数据行已标记回合结束而下一观测仍有效，Q 目标仍含折扣后的 V，因为公式中没有 `1-done` 因子（[dataset_reader.py#L309](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L309)）。

补齐位置的误差置零后仍计入均值的分母。记五项归约结果为 $L_z,L_r,L_Q,L_V,L_\pi$，前四项的分母均为批大小 $B$，策略项的分母为 $HB$。将各项与默认系数相乘后相加，得到用于反向传播的标量损失（[configuration_tdmpc.py#L133](../../../lerobot/src/lerobot/policies/tdmpc/configuration_tdmpc.py#L133)，[modeling_tdmpc.py#L479](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L479)）：

$$
L=20L_z+0.5L_r+0.1(L_Q+L_V)+0.5L_\pi,\qquad \rho=0.5 .
$$

以 $H=5$ 为例，若所有时间步均有效，且每步的五项原始误差均为 1，前四项分别得到时间权重之和 $1+0.5+0.25+0.125+0.0625$，即 $1.9375$。策略项还需除以 5，得到 $0.3875$。因此，即使各项系数保持不变，延长规划视界也会降低策略项相对于其余四项的权重。

> [!NOTE] 时间衰减 $\rho^t$ 与回报折扣 $\gamma^t$ 的分工
> 折扣因子 $\gamma$ 属于 MDP 回报定义，决定未来奖励在 $y^Q$ 与 $G(\Gamma)$ 中的现值；时间衰减 $\rho$ 则是训练期多步展开的优化权重。因 $z_{t+1}$ 从 $z_0$ 自回归展开而不重置，远期步累积误差更大，取 $\rho=0.5$ 使 $t=4$ 步仅占首步权重的 $1/16$；且级数和 $\sum_{t=0}^{H-1}0.5^t<2$ 有上界，导致按 $H$ 归约的策略损失权重随 $H$ 近似按 $1/H$ 下降。

## 4. 推理与闭环执行

### 4.1 候选轨迹的回报与估值分歧

短程规划可以用于奖励延迟出现的任务。例如，抓取过程中，悬停和逐步对准夹爪这两种动作序列在前五步的奖励可能都为零，但五步之后，夹爪与物体的相对位置已经不同。通过估计从各自末状态继续行动的回报，规划器可以在首次获得抓取奖励之前区分两条轨迹。

给定候选动作序列 $\Gamma=(a_0,\dots,a_{H-1})$，在线动力学模型逐步预测潜状态，奖励头估计各步奖励。到达预测末状态 $z_H$ 后，策略再生成一个带少量噪声的动作 $a_H$，供在线 Q 头估值。记各头对同一状态和动作的估值标准差为 $s_Q(z,a)$。当分歧惩罚系数 $\lambda>0$ 时，`estimate_value` 计算的得分为（[modeling_tdmpc.py#L272](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L272)）：

$$
G(\Gamma)=\sum_{t=0}^{H-1}\gamma^t
\left[R_\theta(z_t,a_t)-\lambda s_Q(z_t,a_t)\right]
+\gamma^H\left[\min_{j\in J}Q_{\theta,j}(z_H,a_H)-\lambda s_Q(z_H,a_H)\right].
$$

规划时，V 不参与候选排序。末端估值沿用第 3.1 节的选取规则：当 $E>2$ 时，随机抽取两个在线 Q 头并取较小值，分歧仍由全部头计算。FOWM 引入分歧惩罚，以降低离线数据分布之外的动作因估值偏高而被选中的风险。若各头一致高估，标准差仍可能很小，因此分歧只能反映各头估值的差异。当 $\lambda\le0$ 时，逐步奖励和末端价值两处都跳过惩罚。

> [!NOTE] 训练用 $V$ 自举与规划用 $Q$ 展开的分工
> 训练期用真实后继观测上的 $V_\theta$ 构造 $y^Q$，是为了在离线拟合中避开未见动作的估值外推。规划期则是在潜空间开环搜索候选轨迹，必须识别偏离数据支撑的高估路径；单一 $V$ 头无法度量集成不确定性，故末端改由策略采样 $a_H$ 并调用在线 $Q$ 集合，同时给出保守下界 $\min_{j\in J}Q_{\theta,j}$ 与分歧惩罚 $s_Q(z_H,a_H)$。

以两步规划为例，取 $\gamma=0.9,\lambda=1$，两条轨迹末端所选 Q 的最小值均为 0.5。计划甲的得分为 $0.1+0.9\times0.2+0.81\times0.5=0.685$。计划乙在第二步多获得 0.2 的奖励，同时多承担 0.3 的分歧惩罚，折扣后比甲少得 0.09。关闭惩罚后，两条轨迹的排序反转：

| 计划 | 两步奖励 | 第一步、第二步、末端的分歧 | 启用惩罚的得分 | 关闭惩罚的得分 |
|---|---|---|---:|---:|
| 甲 | $(0.1,0.2)$ | 0，0，0 | $0.685$ | $0.685$ |
| 乙 | $(0.1,0.4)$ | 0，0.3，0 | $0.595$ | $0.865$ |

### 4.2 交叉熵法与候选轨迹搜索

规划器将模型预测路径积分（MPPI）的回报加权与交叉熵法（CEM）的精英筛选结合起来。设每个环境有 $N$ 条候选轨迹，候选张量的形状为 `[H, N, B, A]`。每个并行环境独立地沿候选轴筛选高分轨迹，保留每条轨迹的完整时间序列。下表列出 `plan` 使用的默认参数（[modeling_tdmpc.py#L183](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L183)，[configuration_tdmpc.py#L121](../../../lerobot/src/lerobot/policies/tdmpc/configuration_tdmpc.py#L121)）：

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `cem_iterations` | 6 | 每次规划的迭代轮数 |
| `n_gaussian_samples` | 512 | 每轮从当前高斯分布中新采样的轨迹数 |
| `n_pi_samples` | 51 | 每次规划由策略 $\pi$ 生成、各轮复用的轨迹数 |
| `n_elites` | 50 | 每个环境每轮保留的高分轨迹数 |
| `max_std` | 2 | 高斯采样的初始标准差及上限 |
| `min_std` | 0.05 | 高斯采样标准差的下限，也是策略候选与末端动作的噪声标准差 |
| `uncertainty_regularizer_coeff` | 1 | 分歧惩罚系数 $\lambda$ |
| `elite_weighting_temperature` | 0.5 | 精英得分差的乘数 $\kappa$ |
| `gaussian_mean_momentum` | 0.1 | 更新采样均值时保留的旧均值权重 |

```text
plan(z₀):
    用带噪声的策略和动力学模型生成 51 条长度为 H 的轨迹
    将各时间步、各动作坐标的均值 μ 初始化为 0，标准差 σ 初始化为 2
    若上一次规划的均值已缓存：
        将其第 2 步至末步前移一格，作为 μ 的前 H−1 步，末步保留 0
    重复 6 轮：
        按 μ 和 σ 采样 512 条高斯轨迹，将动作裁剪到 [−1, 1]
        与固定的 51 条策略轨迹合并，计算全部 563 条轨迹的得分 G
        每个环境保留得分最高的 50 条轨迹，按得分计算归一化权重
        逐时间步、逐动作坐标计算加权均值和标准差，更新 μ 和 σ
    缓存更新后的 μ，供下次规划使用
    按末轮权重为每个环境随机抽取一条完整的精英轨迹并返回
```

设第 $i$ 条精英轨迹为 $\Gamma_i$，得分为 $G_i$，本轮最高分为 $G_{\max}$。在同一环境内，精英权重满足 $w_i\propto\exp[\kappa(G_i-G_{\max})]$，归一化后总和为 1。由于 $\kappa$ 直接乘以分差，取值越大，权重越集中于高分轨迹。若仅有两条精英轨迹，分差为 2 且 $\kappa=0.5$，较优者的权重约为 0.731。

每轮先计算 $\hat\mu=\sum_iw_i\Gamma_i$ 和 $\hat\sigma=\sqrt{\sum_iw_i(\Gamma_i-\hat\mu)^2}$，再按 EMA 将均值更新为 $0.1\mu+0.9\hat\mu$，将标准差直接裁剪到 $[0.05,2]$。末轮均值用于下次规划的热启动，实际返回的轨迹按权重随机抽取，因此相同观测也可能产生不同计划（[modeling_tdmpc.py#L247](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L247)）。

> [!NOTE] 策略先验、温度方向与末轮抽样
> 仅靠高斯采样在 $H\times A$ 维空间迭代 6 轮易遗漏狭窄高回报区，混入 51 条策略轨迹相当于为搜索提供高质量锚点；参数 $\kappa$ 直接乘以得分差，与常见 softmax 温度方向相反，$\kappa$ 越大权重越集中于最优精英。末轮按权重抽样单条完整精英而非返回加权均值 $\hat\mu$，可避免两条反向高分轨迹被平均为不可行动作。

### 4.3 动作队列与重规划间隔

每个控制周期，单步接口 `select_action` 都会更新观测队列，仅在动作队列为空时调用 `predict_action_chunk`，随后弹出一个形状为 `[B, A]` 的动作。默认开启 MPC，整段计划按时间轴在前的顺序返回 `[H, B, A]`；设为 `use_mpc=False` 时，策略直接输出无额外噪声的 $\pi(z)$，返回形状为 `[1, B, A]`（[modeling_tdmpc.py#L136](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L136)）。

假设本次规划给出 $(a,b,c,d,e)$。重复执行首个动作和依次执行计划中的前两个动作，都使下一次规划推迟到两个控制周期之后，但第二个周期的命令不同。若要连续执行多步计划，配置要求开启 MPC、执行步数不超过 $H$，且重复次数为 1（[configuration_tdmpc.py#L153](../../../lerobot/src/lerobot/policies/tdmpc/configuration_tdmpc.py#L153)）：

| 执行方式 | `n_action_repeats` | `n_action_steps` | 重规划前的命令 |
|---|---:|---:|---|
| 重复首个动作（默认） | 2 | 1 | $a,a$ |
| 依次执行计划的前两步 | 1 | 2 | $a,b$ |

> [!NOTE] 观测队列与热启动
> `predict_action_chunk` 从内部队列堆叠观测，若在队列尚空时直接调用，会因缺少输入而失败。两种执行方式都在动作队列耗尽后重规划，热启动时缓存的均值始终只前移一格。新回合开始时应调用 `reset()` 清空观测队列、动作队列和旧均值（[modeling_tdmpc.py#L110](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L110)，[modeling_tdmpc.py#L90](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L90)）。

## 5. 实现细节、局限与实验对照

### 5.1 训练入口与目标模型更新

论文 [Finetuning Offline World Models in the Real World（FOWM）](https://arxiv.org/abs/2310.16029) 涵盖在线微调。LeRobot 0.7.2 的强化学习算法工厂分派的是 SAC，TD-MPC 则通过策略自身的 `forward` 计算损失。通用训练器仅在梯度同步且优化器实际完成参数更新时调用 `policy.update()` 更新目标模型（[factory.py#L62](../../../lerobot/src/lerobot/rl/algorithms/factory.py#L62)，[lerobot_train.py#L289](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L289)）。

> [!NOTE] EMA 与损失日志
> 目标模型的默认动量 `target_model_momentum` 为 0.995，每次更新执行 $\bar\theta\leftarrow0.995\bar\theta+0.005\theta$。训练时 `forward` 返回的损失为 $L$，日志中的 `sum_loss` 则为 $H L$。比较不同规划长度的实验时，应先将该日志值除以相应的 $H$（[modeling_tdmpc.py#L514](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L514)）。

> [!WARNING] 逐样本损失接口
> 通用训练器启用样本加权后，会额外传入 `reduction="none"`，要求策略返回每个样本的损失。当前 `TDMPCPolicy.forward` 只接受 `batch`，因此启用该分支会触发参数错误（[lerobot_train.py#L237](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L237)）。

### 5.2 图像输入与候选动作的边界

> [!WARNING] 图像键名与训练增强
> 配置至多允许一路正方形图像。训练和推理均使用 `observation.image` 别名。若配置键为 `observation.images.front`，训练增强只作用于别名，编码器按原键读取原图；推理时只传别名，因而缺键。配置和批次应统一使用 `observation.image`（[configuration_tdmpc.py#L183](../../../lerobot/src/lerobot/policies/tdmpc/configuration_tdmpc.py#L183)，[modeling_tdmpc.py#L319](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L319)，[modeling_tdmpc.py#L117](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L117)）。

> [!WARNING] 候选数量与动作裁剪
> 高斯候选在评分前已裁剪到 $[-1,1]$。策略函数 `pi` 在 Tanh 之后叠加噪声，生成的候选在评分时可能越界，直到 `predict_action_chunk` 返回所选计划时才统一裁剪。调整采样数量时，`n_gaussian_samples` 必须为正；若 `n_elites` 超过候选总数，`topk` 将无法选足指定数量的轨迹（[modeling_tdmpc.py#L654](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L654)）。

### 5.3 规划开销与策略对照

默认 $H=5$ 时，每个环境单次规划的候选评分相当于 $6\times563\times5=16890$ 次单步动力学预测，各条候选并行求值。若要在候选总数相同的条件下考察策略候选的贡献，可设 `n_pi_samples=0`、`n_gaussian_samples=563`。此时末端估值仍会调用策略生成动作。若要直接执行策略，则设 `use_mpc=False`（[modeling_tdmpc.py#L295](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L295)）。

采用 TD-MPC 需要带奖励的连续训练窗口，并为多轮候选评估预留足够的控制时间。若主要需求是在线接管、混合动作和低延迟单步采样，可对比阅读 [[algorithms/rl/sac|高斯策略与 SAC]]。若训练中出现回合末尾的有效步数异常，或动作与结果奖励错位，可按 [[architecture/data/reading|数据读取]] 中的帧索引与跨回合补齐规则检查时间窗口。
