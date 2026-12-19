# 潜空间里的短程规划：TD-MPC 怎样估计计划之外的收益
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/rl/index|强化学习卷]] · [[algorithms/rl/sac|下一章：SAC]]

抓取任务里，靠近物体的前五步都可能得零分。若只把五步预测奖励相加，“悬停”和“对准夹爪”很难分出优劣。TD-MPC 用短程模型判断动作会把机器人带到哪一种状态，再用价值函数估计从那里继续行动的收益。规划长度于是可以短于任务完成所需的时间。

[Hansen 等，ICML 2022](https://proceedings.mlr.press/v162/hansen22a.html) 提出了这种组合。LeRobot 的策略名仍为 `tdmpc`，[文件开头](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L17) 同时指向 [Finetuning Offline World Models in the Real World（FOWM）](https://arxiv.org/abs/2310.16029)。识别这条实现的关键是观察两个位置：训练 Q 时用**真实下一观测上的 V**，规划时用**预测末状态上的 Q**。两种估值承担不同的外推风险。

## 训练窗口比规划动作多一帧

记规划长度为 $H$，批量为 $B$，动作宽度为 $A$，潜空间宽度为 $Z$，Q 头数为 $E$。[配置的时间索引](../../../lerobot/src/lerobot/policies/tdmpc/configuration_tdmpc.py#L197) 给观测请求 $0,\dots,H$，给动作和 `next.reward` 请求 $0,\dots,H-1$。[数据集工厂](../../../lerobot/src/lerobot/datasets/factory.py#L73) 除以帧率得到时间偏移。以 $H=5$、10 Hz 为例，窗口末观测在起点之后 0.5 秒，最后一个动作和它的结果奖励在第 0.4 秒对应的数据行。`n_obs_steps=1` 指推理时只看一个当前观测。

[`forward`](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L325) 把多维张量的前两轴交换，随后只编码起点来展开预测轨迹。下面取 $B=8,A=3,Z=50,E=5$，表中形状均为交换之后的形状：

| 张量 | 形状 | 读法 |
|---|---|---|
| `observation.state`、可选 `observation.environment_state` | `[6,8,S]`、`[6,8,P]` | 每条窗口有 6 个状态，$S,P$ 分别是两类状态宽度 |
| 可选 `observation.image` | `[6,8,C,W,W]` | 每一帧独立过视觉主干 |
| `action`、`next.reward` | `[5,8,3]`、`[5,8]` | 每步一个向量和一个标量；Q 目标的复制表达式要求奖励有两个轴 |
| `z_preds`、`reward_preds` | `[6,8,50]`、`[5,8]` | 初始编码加五次动力学预测；奖励按动作对齐 |
| `q_preds_ensemble`、`v_preds` | `[5,5,8]`、`[5,8]` | Q 的前两轴恰好同为 5，依次代表独立的头和时间 |

数据还须带逐样本 `index` 及 `pad.time.observation.state`、`pad.time.action`、`pad.time.next.reward`。实现从 `batch["index"].shape[0]` 取批量，先用图像、无图时用环境状态取窗口长度（[第 347–359 行](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L347)）。因此，即使编码器能处理关节状态，只有 `observation.state` 的训练批仍会在读 `observation.environment_state` 时失败。一个清楚的无图例子是同时提供自身状态和目标物体坐标。

## 模型只须预测与控制有关的量

[`TDMPCTOLD`](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L522) 将观测编码为 $z_0=h_\theta(o_0)$。图像经四层步幅为 2 的卷积、展平和线性投影；两类状态各过自己的 MLP。每条支路以 LayerNorm 和 Sigmoid 结束，[对各模态向量逐坐标取平均](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L750)。因此三模态仍输出 50 维。若某种模态缺失或分布改变，平均得到的同一坐标也随之变化。

把每一步的**数据动作** $a_t$ 拼到预测潜变量 $z_t$ 上：

$$
z_{t+1}=f_\theta(z_t,a_t),\qquad
\hat r_t=R_\theta(z_t,a_t),\qquad
q_{jt}=Q_{\theta,j}(z_t,a_t),\quad v_t=V_\theta(z_t).
$$

动力学与奖励是两个独立网络，共用输入 `[B,Z+A]`；潜变量经 Sigmoid，奖励输出无界标量。策略 $\pi_\theta$ 从 $z_t$ 预测动作，末尾用 Tanh。Q 头和 V 头分别接收 $Z+A$ 和 $Z$ 维输入。模型初始时[把奖励和所有 Q 的末层置零](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L604)，没有像素重建项。这里的动力学学到的是服务于奖励、价值和下一潜变量的表征。

注意 $z_2=f_\theta(f_\theta(h_\theta(o_0),a_0),a_1)$。第二步输入继续用模型上一步的预测；真实 $o_1,o_2$ 用来构造监督目标。这样，多步误差能经未截断的动力学链回传到较早的状态。若每步都重新编码真实观测再预测下一步，训练就看不到连续规划时的误差积累。

## 五项损失各自约束什么

用横线表示[初始化时深拷贝且关闭梯度的目标模型](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L80)，$\operatorname{sg}$ 表示停止梯度。先忽略窗口补齐。前三个目标在 [同一个无梯度区间](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L366) 构造：

$$
\begin{aligned}
z^*_{t+1}&=\bar h(o_{t+1}),\\
y^Q_t&=r_t+\gamma V_\theta\big(h_\theta(o_{t+1})\big),\\
y^V_t&=\min_{j\in J}\bar Q_j(\operatorname{sg}(z_t),a_t).
\end{aligned}
$$

其中 $y^Q$ 用在线编码器和在线 V，整个目标停止梯度。它避免在训练目标里询问一个数据集中没出现过的下一动作，沿用了 [Implicit Q-Learning](https://arxiv.org/abs/2110.06169) 的思路。$y^V$ 则在预测得到的潜状态上给已记录动作估值。若 $E>2$，[`Qs(return_min=True)`](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L682) 随机抽两个头取较小值，允许重复；否则取现有头的最小值。

**一致性、奖励与 Q。** 对一条轨迹的一个时间点，前三个误差为

$$
\ell_z=\frac{\|z_{t+1}-z^*_{t+1}\|^2}{Z},\qquad
\ell_r=(\hat r_t-r_t)^2,\qquad
\ell_Q=\sum_{j=1}^E(q_{jt}-y^Q_t)^2.
$$

潜变量按维度求均值，Q 按头求和。增加 `q_ensemble_size` 既改变后续规划的分歧估计，也改变训练损失中 Q 项的相对尺度。详见 [三项误差及其掩码](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L387)。

**V 的非对称平方损失。** 令 $\delta_t=y^V_t-v_t$，用期望分位数回归（expectile regression）偏向较好动作：

$$
\ell_V=
\begin{cases}
\tau\delta_t^2 & \delta_t>0,\\
(1-\tau)\delta_t^2 & \delta_t\le 0 .
\end{cases}
$$

默认 $\tau=0.9$。若同一状态下等概率观察到两个目标 0 和 1，且 $0<v<1$，则期望损失为 $[0.1v^2+0.9(1-v)^2]/2$。求导得 $v-0.9$，最优值 $v=0.9$，高于普通均值 0.5。V 因而能从同一批有好有坏的动作中提供偏向高回报的下一状态估计。[实现](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L435) 对低估和高估分别乘这两个系数。

**策略的优势加权回归。** 观察到的动作比 V 给出的基线好多少，决定模仿力度。令 $\tilde z_t=\operatorname{sg}(z_t)$：

$$
\begin{aligned}
A_t&=\min_{j\in J'}\bar Q_j(\tilde z_t,a_t)-V_\theta(\tilde z_t),\\
w_t&=\min(100,\exp(\beta A_t)),\\
\ell_\pi&=\operatorname{sg}(w_t)\|\pi_\theta(\tilde z_t)-a_t\|^2.
\end{aligned}
$$

[策略分支](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L455) 重新调用一次选头函数，$J'$ 可能与计算 V 目标时的 $J$ 不同。默认 $\beta=3$，优势分别为 $0.5$ 和 $-0.5$ 时，权重约为 4.48 和 0.223，相同动作误差的贡献相差约 20 倍。固定单位方差高斯的负对数似然等于一半平方误差加常数；这里去掉常数并把尺度交给 `pi_coeff`。潜变量和权重都已截断梯度，策略回归只训练策略头。

### 窗口末尾究竟还学哪几项

定义 $m_0$、$m_{a,t}$、$m_{r,t}$、$m_{o,t+1}$ 为起始自身状态、动作、奖励、后继自身状态的有效指示量，即相应 `pad.time.*` 的反值。每项都乘 $m_0m_{a,t}$ 和 $\rho^t$。一致性再乘 $m_{o,t+1}$，奖励再乘 $m_{r,t}$，Q 再乘两者，V 和策略沿用公共掩码。

例如某行仍有真实动作、真实奖励，但下一观测由[跨界补齐](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L309) 产生，这一行保留奖励、V、策略，去掉一致性和 Q。`y^Q` 公式没有乘 `1-done`：若数据行标记结束而下一观测仍有效，代码仍计算折扣 V；若下一观测被掩掉，则整项 Q 误差归零，连终点奖励也不会单独成为该行的 Q 目标。

前四项按时间求和再按批求均值，策略项对时间和批次一起取均值，补齐位置置零后仍占分母。记结果为 $L_z,L_r,L_Q,L_V,L_\pi$，按[默认系数](../../../lerobot/src/lerobot/policies/tdmpc/configuration_tdmpc.py#L133)：

$$
L=20L_z+0.5L_r+0.1(L_Q+L_V)+0.5L_\pi,\qquad \rho=0.5 .
$$

若所有步的原始误差都为 1，且均有效，$H=5$ 时前四项各得 $1.9375$，策略项得 $0.3875$。改变 $H$ 会改变策略相对权重。[返回值](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L479) 是 $L$，日志 `sum_loss` 却是 $H L$。通用训练器在[实际完成优化的同步步](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L289) 调用 `policy.update()`，按[目标模型动量](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L514) 做 $\bar\theta\leftarrow0.995\bar\theta+0.005\theta$。该 `forward` 只接受 `batch`，通用训练器[要求逐样本损失的分支](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L237) 会额外传 `reduction="none"`，与本接口不兼容。

## 规划时怎样比较两条候选轨迹

设候选为 $\Gamma=(a_0,\dots,a_{H-1})$。用在线动力学和奖励头向前走，计算所有 Q 头对同一状态动作的标准差 $s_Q(z,a)$。末端动作 $a_H$ 由带小量噪声的策略给出。按 [`estimate_value`](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L272)，分数为

$$
G(\Gamma)=\sum_{t=0}^{H-1}\gamma^t
\left[R_\theta(z_t,a_t)-\lambda s_Q(z_t,a_t)\right]
+\gamma^H\left[\min_{j\in J}Q_{\theta,j}(z_H,a_H)-\lambda s_Q(z_H,a_H)\right].
$$

当 $\lambda\le0$，实现跳过两处正则项。$E>2$ 时末端最小值从随机两个头取，标准差仍用全部头。这里是在线 Q；训练时指导 Q 的 V 没有参与排序。分歧惩罚体现 [FOWM 对离线分布外动作的顾虑](https://arxiv.org/abs/2310.16029)。若所有头一起高估，分歧仍会很小，因此它只能衡量模型间的意见差异。

手算一个两步例子。取 $\gamma=0.9,\lambda=1$。计划甲的奖励为 $(0.1,0.2)$，各步和末端分歧都为 0，末端所选 Q 的最小值为 0.5，得分 $0.1+0.9\times0.2+0.81\times0.5=0.685$。计划乙奖励为 $(0.1,0.4)$，末端估值同为 0.5，第二步分歧 0.3，其余为 0，得分 $0.595$。关闭分歧惩罚后乙得 $0.865$，排序反转。

### 交叉熵法（CEM）怎样搜索动作序列

规划器在归一化动作空间工作。[配置](../../../lerobot/src/lerobot/policies/tdmpc/configuration_tdmpc.py#L157) 强制动作使用 `MIN_MAX`。[处理器](../../../lerobot/src/lerobot/policies/tdmpc/processor_tdmpc.py#L57) 用每一维的统计量做[正向与反向映射](../../../lerobot/src/lerobot/processor/normalize_processor.py#L367)。例如某轴的命令范围为 $[-0.02,0.02]$ 米，规划给出的 0.5 经后处理才是 0.01 米。统计量改变时，同一搜索噪声也对应不同的实机位移。

[`plan`](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L183) 把模型预测路径积分（MPPI）的回报加权与 CEM 的精英筛选结合起来。候选张量是 `[H,N,B,A]`，候选轴与并行环境轴分开。按[默认规划参数](../../../lerobot/src/lerobot/policies/tdmpc/configuration_tdmpc.py#L121)，先用 $\pi$ 加标准差 0.05 的噪声，在模型中展开 51 条轨迹，**整次规划只生成一次**。接下来执行 6 轮：

1. 从逐时刻、逐坐标高斯分布抽 512 条新轨迹并裁到 $[-1,1]$。初始标准差为 2，初始均值为零；若有上一份均值，把其第 2 步至末步前移一格，最后一格留零。
2. 拼入固定的 51 条策略轨迹，对 563 条候选分别打分。对每个环境沿候选轴取最高的 50 条；时间轴完整保留。对默认 $H=5$，仅评估候选的动力学就相当于每个环境 $6\times563\times5=16890$ 个单步预测，实际按候选并行。
3. 对精英的分数做 $w_i\propto\exp[\kappa(G_i-G_{\max})]$ 并归一化。`elite_weighting_temperature` 是乘数 $\kappa$，越大越集中。若只有两条精英，分差 2、$\kappa=0.5$，较好者权重约 0.731。
4. 逐时刻、逐坐标算 $\hat\mu=\sum_iw_i\Gamma_i$ 和 $\hat\sigma=\sqrt{\sum_iw_i(\Gamma_i-\hat\mu)^2}$。均值更新为 $0.1\mu+0.9\hat\mu$，标准差直接裁到 $[0.05,2]$，供下一轮采样。

最后[缓存更新后的均值，再按末轮权重随机选中一条完整精英轨迹](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L247)。因此，相同观测也可能产生不同计划。另一个边界是 [`pi`](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L654) 在 Tanh 后加噪声，策略候选打分时可能越界；`predict_action_chunk` 在最终返回时才统一裁剪。调整候选数时要保持 `n_elites` 不超过总候选数，否则 `topk` 无法取足。将 `n_pi_samples` 设为 0 会去掉策略生成的候选，但[末端打分](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L295) 仍会调用策略。

## 计划和执行之间还有队列

[`select_action`](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L136) 更新观测队列，只在动作队列耗尽时调用 `predict_action_chunk`。后者从内部队列读输入，返回时间在前的 `[H,B,A]`；`use_mpc=False` 时直接取无额外噪声的 $\pi(z)$，返回 `[1,B,A]`。裸调用此方法前若队列尚空，[堆叠观测](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L110) 就缺少输入。

若规划给出 $(a,b,c,d,e)$，默认 `n_action_repeats=2` 时实际先执行 $a,a$。改成 `n_action_repeats=1,n_action_steps=2` 才会执行 $a,b$。[校验条件](../../../lerobot/src/lerobot/policies/tdmpc/configuration_tdmpc.py#L153) 要求多步执行开启 MPC、步数不超过 $H$ 且重复数为 1。两种模式下都要等队列清空才重新规划，而热启动均值始终只前移一格。新回合应调用 [reset](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L90) 清空动作与旧均值。

视觉输入还要核对键名。[配置检查](../../../lerobot/src/lerobot/policies/tdmpc/configuration_tdmpc.py#L183) 限定至多一幅正方形图像。训练和推理会建立 `observation.image` 别名，但编码器按配置中的原键查找。若原键为 `observation.images.front`，训练增强只改了[别名](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L319)，推理的[编码字典](../../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L117) 又只传别名，可能出现训练读原图、推理缺键。让配置和实际批都使用 `observation.image` 能避开这处差异。

选择这条路线需要带奖励的连续窗口，以及允许多轮候选评估的控制周期。若主问题是在线接管、混合动作和低延迟单步采样，可对照 [[algorithms/rl/sac|高斯策略与 SAC]]；若主问题是跨回合补齐和帧对齐，可先读 [[architecture/reading|数据读取]]。FOWM 论文涵盖在线微调，本地 [RL 工厂](../../../lerobot/src/lerobot/rl/algorithms/factory.py#L62) 分派的是 SAC；这里的 TD-MPC 训练入口是策略自身的 `forward` 与 `update`。
