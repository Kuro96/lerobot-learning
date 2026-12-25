# 高斯策略与 SAC：最大熵连续控制与离散夹爪决策

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/rl/index|强化学习卷]] · [[algorithms/rl/replay|下一章：经验回放]]

SAC（Soft Actor-Critic）将策略熵引入离策略学习目标，使连续控制策略在追求高回报的同时保持探索（[Haarnoja 等，ICML 2018](https://proceedings.mlr.press/v80/haarnoja18b.html)）。[后续论文](https://arxiv.org/abs/1812.05905)从熵约束推导出自动调节熵权重的方法。在 LeRobot 0.7.2 中，`GaussianActorPolicy` 用高斯策略生成连续位移，并可按离散 Q 值选择夹爪动作；`SACAlgorithm` 分别按 SAC 和 [Double DQN](https://arxiv.org/abs/1509.06461) 的规则更新两类价值网络。

## 1. 输入输出与数据契约

记批大小为 $B$，连续动作维度为 $D$，单个离散动作的类别数为 $K$，连续动作价值网络（critic）的数量为 $E$。以末端移动到杯沿并夹紧的任务为例，三维位移与夹爪的闭合、保持、张开三种选择对应 $D=3,K=3$。控制器在同一时刻执行位移和夹爪命令，回放也将两者保存在同一条动作记录中。

连续动作维度 $D$ 由 `output_features["action"].shape[0]` 指定。默认配置 `num_discrete_actions=None` 仅生成连续动作；设为 3 时，离散分支为每个样本输出三个 Q 值。策略沿类别轴取 `argmax`，将所得编号作为一列追加到位移向量末尾（[modeling_gaussian_actor.py#L60](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L60)，[modeling_gaussian_actor.py#L91](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L91)）。

| 接口 | 输入 | 输出与用途 |
|---|---|---|
| `policy.forward(batch)` | 扁平观测字典，或含 `state` 的训练批次 | 连续动作 `action` `[B,D]`、对数概率密度 `log_prob` `[B]`、压缩前均值 `action_mean` `[B,D]`（[modeling_gaussian_actor.py#L113](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L113)） |
| `policy.select_action(batch)` | 当前观测 | 单步动作；本例中离散 Q 值的形状为 `[B,3]`，选出的类别编号 `[B,1]` 与连续动作 `[B,3]` 按连续分量在前的顺序拼接为 `[B,4]` |
| `SACAlgorithm.update(iterator)` | 回放批次迭代器 | 分批计算损失，更新连续 Q、可选的离散 Q、策略和温度，返回损失与梯度范数等统计量（[sac_algorithm.py#L179](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L179)） |

> [!WARNING] 混合动作的维度
> 离散分支的输出维度 $K$ 表示可选类别数，回放末列存放选中的类别编号。三个类别只占一列，无需展开为三个 one-hot 分量。若将录制数据的四列全部配置为连续输出，再启用离散分支，策略会生成四个连续分量和一个类别编号，合计五列。

训练所用的每条转移包含当前观测 $s$、实际执行的动作、即时奖励 $r$、后继观测 $s'$ 和终止标志 $d$，依次对应 `state`、`action`、`reward`、`next_state` 和 `done`。训练器预处理当前与后继两组观测，保留回放中的动作数值。连续 Q 读取动作的前 $D$ 列，离散 Q 则用末列编号索引相应的估值（[trainer.py#L77](../../../lerobot/src/lerobot/rl/trainer.py#L77)）。

## 2. 模型结构与信息流

### 2.1 多相机观测与状态编码

观测编码器按 `observation.image` 前缀识别相机输入，以第一路图像的形状推算视觉主干的输出尺寸。前向计算时，各路图像沿批次轴拼接，共同经过一次视觉主干，再按相机拆分特征图。因此，各路输入的通道数、高度和宽度须一致（[modeling_gaussian_actor.py#L179](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L179)，[modeling_gaussian_actor.py#L288](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L288)）。

每台相机都有独立的空间权重和投影层。对特征图 $X$ 的每个通道，编码器用 $F$ 组可学习的权重分别对空间坐标求加权和，得到 $u_{bcf}=\sum_{h,w} X_{bchw}W_{chwf}$。结果的三个下标依次表示样本、通道和权重组。由于权重随坐标变化，即使图像尺寸相同，移动裁剪窗口也可能改变物体特征对汇聚结果的贡献（[modeling_gaussian_actor.py#L610](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L610)）。

以两路 `[B,3,128,128]` 图像和一组 `[B,6]` 关节状态为例，取默认的 `latent_dim=256`。两路图像和关节状态各贡献一个 256 维向量，拼接为观测表示 $z$。策略和离散 Q 以观测为条件，连续 Q 还需要给定待评价的位移，因此三者的输入维度分别为 768、768 和 771。

| 计算阶段 | 张量形状 | 运算与默认配置 |
|---|---|---|
| 共享视觉主干 | `[2B,3,128,128]` → 每路 `[B,32,6,6]` | `vision_encoder_name=None` 时，四层卷积的核大小依次为 7、5、3、3，步幅均为 2，单边尺寸为 $128\to61\to29\to14\to6$（[modeling_gaussian_actor.py#L509](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L509)） |
| 单路空间汇聚与投影 | `[B,32,6,6]` → `[B,32,8]` → `[B,256]` | 默认 $F=8$，展平后维度为 $32\times8=256$，再依次经过 Dropout、线性层、LayerNorm 和 Tanh |
| 关节状态编码 | `[B,6]` → `[B,256]` | 经线性层、LayerNorm 和 Tanh 映射至 `latent_dim` 维（[modeling_gaussian_actor.py#L218](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L218)） |
| 观测拼接与策略输出 | `[B,768]` → 两个 `[B,3]` | 由 $z$ 分别预测高斯分布的均值和裁剪前的对数方差 |
| 离散 Q | `[B,768]` → `[B,3]` | 每个夹爪类别对应一个标量估值 |
| 连续 Q 集合 | `[B,771]` → `[E,B]` | 将 $z$ 与三维位移拼接，每个价值头对每个样本输出一个标量，沿头维度堆叠（[sac_algorithm.py#L651](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L651)） |

> [!NOTE] 观测分支的配置条件
> 指定 `vision_encoder_name` 后，预训练主干仍须输出四维特征图。独立的 `observation.environment_state` 分支可再增加 `latent_dim` 维，默认为 256。输入至少须含图像或 `observation.state`，仅提供环境状态会在建模前报错（[预训练视觉主干](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L559)，[输入特征校验](../../../lerobot/src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py#L200)）。

### 2.2 高斯策略的重参数化与动作密度

策略与价值网络的多层感知机（MLP）默认各有两个 256 维隐藏层，在启用激活的层中先做 LayerNorm，再施加 SiLU 激活。记策略 MLP 的输出为 $h$，两个线性层分别将其映射为均值 $\mu$ 和对数方差 $\ell$。后者先取指数，再按默认上下限裁剪，得到各维方差 $v_i$（[MLP](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L358)，[Policy.forward](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L474)，[PolicyConfig](../../../lerobot/src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py#L76)）：

$$
v_i=\operatorname{clip}(\exp\ell_i,10^{-5},10),\qquad
u_i=\mu_i+\sqrt{v_i}\,\epsilon_i,\qquad
a_i=\tanh u_i,\quad \epsilon_i\sim\mathcal N(0,1).
$$

> [!NOTE] 方差与标准差的数值关系
> 变量 `std` 经 `diag_embed(scale_diag)` 构成 `MultivariateNormal` 的第二个位置参数，即协方差矩阵，故对角元 $v$ 表示方差（[TanhMultivariateNormalDiag](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L663)，[PyTorch 构造签名](https://docs.pytorch.org/docs/stable/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal)）。若裁剪后方差为 $0.25$，则标准差为 $0.5$；取 $\mu=0,\epsilon=1$，得 $a=\tanh(0.5)\approx0.462$。

重参数化将随机性集中在独立的标准高斯噪声 $\epsilon$ 中。固定一次噪声采样后，动作是策略参数 $\theta$ 的可微函数，Q 值的梯度便可经动作回传至策略。双曲正切将高斯样本 $u_i$ 压缩至 $(-1,1)$，且 $da_i/du_i=1-a_i^2$，故动作的概率密度等于原高斯密度除以变换的雅可比行列式，取对数得：

$$
\log\pi_\theta(a\mid s)=
-\frac12\sum_{i=1}^D\left[\log(2\pi v_i)+\frac{(u_i-\mu_i)^2}{v_i}\right]
-\sum_{i=1}^D\log(1-a_i^2).
$$

当动作接近区间端点时，同样大小的高斯样本变化只引起很小的动作变化，因而密度修正项也随之增大。变换分布的 `rsample()` 返回形状为 `[B,D]` 的动作，`log_prob()` 对各维的对数密度求和，返回 `[B]`。后续熵计算使用这一联合对数密度，`action_mean` 则保留压缩前的高斯均值 $\mu$。

> [!NOTE] 雅可比修正项的符号、数值稳定性与负微分熵
> 因 $a_i=\tanh u_i\in(-1,1)$，有 $-\log(1-a_i^2)\ge0$。压缩将长尾概率挤向端点使局部密度升高，如 $u_i=2$（$a_i\approx0.964$）时修正项约为 $+2.65$；因此 $\log\pi$ 可为正、微分熵可为负，这正是第 3.2 节目标熵取负值的原因。此外，单精度下 $|u_i|>9.1$ 时 $\tanh u_i$ 已饱和为 $\pm1$，实现通常直接按 $2(\log2-u_i-\operatorname{softplus}(-2u_i))$ 计算以防 $\log 0$。

## 3. 训练目标与损失细节

### 3.1 最大熵目标与连续动作价值

在给定状态下，当多个动作的预期回报接近时，保留多种选择有助于策略继续探索。SAC 将这一偏好写入优化目标，利用负对数概率密度在动作分布 $\pi_\theta$ 下的期望来表示策略的微分熵。记 $\gamma$ 为折扣因子，$\alpha$ 为调节熵权重的温度，$t$ 为环境时间步，则策略最大化以下期望：

$$
\mathbb E_{\pi}\sum_{t\ge0}\gamma^t
\left[r_t-\alpha\log\pi_\theta(a_t\mid s_t)\right].
$$

给定当前动作 $a$ 后，后续各步的奖励与熵贡献可归入后继状态的软价值 $V(s')=\mathbb E_{a'\sim\pi}[Q(s',a')-\alpha\log\pi(a'\mid s')]$。将其代入贝尔曼方程 $Q(s,a)=\mathbb E[r+\gamma(1-d)V(s')]$，即可用即时奖励和下一步的价值估计构造当前动作的学习目标。

连续分支在 $s'$ 上按当前策略采样一次 $a'$ 来近似动作期望，并取多个目标价值头 $\bar Q_j$ 的最小值以抑制过高估值。记 $S$ 为参与取最小值的头的集合，$\eta$ 为 `use_backup_entropy` 对应的开关，启用时取 1，关闭时取 0。以回放中实际执行的连续动作 $a_b^{\rm replay}$ 训练各在线头，目标值与损失为：

$$
\begin{aligned}
y &= r+\gamma(1-d)\left[\min_{j\in S}\bar Q_j(s',a')-\eta\alpha\log\pi_\theta(a'\mid s')\right],\\
L_Q &= \sum_{j=1}^{E}\frac1B\sum_{b=1}^{B}
\left[Q_j(s_b,a_b^{\rm replay})-\operatorname{sg}(y_b)\right]^2 .
\end{aligned}
$$

其中 $\operatorname{sg}$ 表示停止梯度。目标网络先计算全部 Q 值；若设置了 `num_subsample_critics`，再随机抽取指定数量的头，整批样本共用同一集合 $S$。所有在线头都拟合同一个目标，平方误差先按样本求均值，再按头求和。因此，在各头误差相近时，增加头数会相应增大总损失（[sac_algorithm.py#L282](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L282)）。

**计算示例**：设 $r=0,d=0,\gamma=0.99$，两个目标 Q 值为 $0.6,0.8$，且 $\alpha=0.1,\log\pi=-2$。计入熵项后，后继状态的软价值估计为 $0.6-0.1\times(-2)=0.8$，折扣后得 $y=0.792$。关闭熵项后，目标值降为 $0.594$。若 $d=1$，两种设置下的目标值均为即时奖励。

> [!NOTE] 双 Critic 取最小与后继熵项的制衡
> 策略梯度会主动搜寻价值估值最高的动作，易系统性利用单个 Critic 的正误差并经贝尔曼自举放大。对多头取平均只能降低方差，取最小值则引入保守下偏以抑制过估计；同时，启用 `use_backup_entropy` 时 $-\alpha\log\pi(a'\mid s')$ 在高熵状态为正，使软价值偏好后续仍保留多种可行动作的状态。

### 3.2 策略改进与自动温度调节

价值网络学习估计回放动作的价值。策略更新时，保留回放中的状态，重新采样动作 $a_\theta$，以全部在线 Q 的最小值评价该动作，并通过熵项抑制分布过度集中。更新策略后，再从新分布采样 $\tilde a$ 来估计熵。令 $\lambda=\log\alpha$，$\mathcal H_*$ 为目标熵，两项损失分别为（[sac_algorithm.py#L393](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L393)，[sac_algorithm.py#L410](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L410)）：

$$
\begin{aligned}
L_\pi &=\mathbb E\left[\alpha\log\pi_\theta(a_\theta\mid s)-\min_j Q_j(s,a_\theta)\right],\\
L_\lambda &=-\mathbb E\left[e^\lambda\,\operatorname{sg}\big(\log\pi_\theta(\tilde a\mid s)+\mathcal H_*\big)\right].
\end{aligned}
$$

记批内估计熵为 $\hat{\mathcal H}=-\operatorname{mean}(\log\pi)$。由于温度更新时固定了采样得到的对数密度，对 $\lambda$ 求导得 $\partial L_\lambda/\partial\lambda=\alpha(\hat{\mathcal H}-\mathcal H_*)$。当估计熵低于目标时，梯度为负，梯度下降使温度升高，下一次策略更新便赋予探索更大的权重；反之，温度下降。

以 $\lambda=\log\alpha$ 参数化既保证 $\alpha>0$，又使跨量级调节按乘性步长进行；单维 $[-1,1]$ 均匀分布的微分熵为 $\ln2\approx0.693$，而零均值、标准差 $0.1$ 的压缩高斯微分熵约为 $-0.89$，因而负目标熵对应适度集中的连续分布。

> [!NOTE] 混合动作的目标熵
> 当 `target_entropy=None` 时，默认目标熵为 $-(D+\mathbf1_{\text{有离散头}})/2$。本例中，三维连续位移加上一列夹爪编号，目标熵为 $-2$。离散分支只使计入目标的维度增加 1，与类别数 $K$ 无关；用于估计熵的 `log_prob` 仍全部来自连续分布（[sac_algorithm.py#L115](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L115)）。

### 3.3 离散夹爪的动作选择与估值

记观测 $s$ 下夹爪类别 $k$ 的价值为 $G(s,k)$。回放动作末列先舍入到最近的整数，再转为整型，作为 `gather` 的下标 $k_{\rm replay}$，范围为 $0,\ldots,K-1$。在后继观测上，先由在线网络 $G$ 选择估值最高的类别，再从目标网络 $\bar G$ 的输出中取出该类的估值。批次中若有夹爪惩罚 $p$，仅计入离散分支的即时奖励（[sac_algorithm.py#L335](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L335)）：

$$
k^*=\arg\max_kG(s',k),\qquad
y_g=r+p+\gamma(1-d)\bar G(s',k^*),\qquad
L_g=\mathbb E\left[(G(s,k_{\rm replay})-y_g)^2\right].
$$

> [!NOTE] 离散分支采用 Double DQN 且不含熵项的原因
> 普通 DQN 取 $\max_k\bar G(s',k)$，由同一套带噪参数同时选动作与估值，易产生高估；改由在线网络选 $k^*$、目标网络估值 $\bar G(s',k^*)$，在离散分支上起到了与连续多头取最小类似的作用。该分支推理时执行确定性贪心，故 $y_g$ 不含熵项；夹爪惩罚 $p$ 仅加在 $y_g$ 上，可将防抖约束隔离于夹爪头，但连续 Q 无法直接感知夹爪切换代价。

**计算示例**：设在线网络输出 $(0.3,0.5,0.4)$，目标网络输出 $(0.8,0.2,0.1)$。按从 0 开始的编号，在线网络选择第 1 类，故应从目标向量中取出该类的 $0.2$，即使目标网络给第 0 类的估值更高。若 $r=0,p=-0.02,d=0$，离散分支的目标值为 $-0.02+0.99\times0.2=0.178$。

> [!WARNING] 离散价值头的配置一致性
> 在线头由 `policy.discrete_critic_network_kwargs` 配置，目标头由 `algorithm.discrete_critic_network_kwargs` 配置。目标头构造完成后立即从在线头复制权重。自定义隐藏维度时，两处配置须保持一致，否则复制权重时会发生张量形状不匹配（[sac_algorithm.py#L103](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L103)）。

### 3.4 批次采样与参数更新顺序

价值网络按批次更新，策略与温度按 `SACAlgorithm.update` 的调用次数安排更新。正整数 $U$ 表示每次调用从回放迭代器取出的批次数，正整数 $f$ 表示策略更新的间隔。记进入函数时的优化步为 `step`，从第 0 步起，每隔 $f$ 步，策略与温度在该步的最后一批上连续更新 $f$ 次（[sac_algorithm.py#L199](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L199)）。

```text
update(iterator):
    重复 U − 1 次：
        取一批转移，保留 complementary_info
        更新连续 Q；若启用离散分支，再更新离散 Q
        更新目标网络
    取最后一批转移，省略 complementary_info
    更新连续 Q；若启用离散分支，再更新离散 Q
    若 step 能被 f 整除：
        在最后一批上重复 f 次：
            更新策略，再按新策略采样并更新温度
    更新目标网络
    step ← step + 1
    返回最后一批的训练统计量
```

目标网络采用指数滑动平均（EMA）。记在线参数为 $\phi$、目标参数为 $\bar\phi$，每轮按 $\bar\phi\leftarrow(1-\tau)\bar\phi+\tau\phi$ 更新。若在线头暂时固定，经过 $U$ 次更新后，原目标参数的权重为 $(1-\tau)^U$。因此，增大每次调用的批次数也会加快目标头在一次调用内向在线头靠近的速度（[sac_algorithm.py#L422](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L422)）。

> [!NOTE] 提高 UTD 比率的样本效率收益与代价
> 真机交互采集昂贵，提高 `utd_ratio`（如 $U=4$ 或 $20$）可在不增加采集步数的前提下多次从回放池抽批更新价值网络以提升样本效率，配合延迟策略更新可避免策略追逐未收敛估值。但每轮 Critic 更新后均执行 EMA：默认 $\tau=0.005$ 时，$U=4$ 使单次调用的目标保留权重由 $0.995$ 降至 $0.995^4\approx0.980$，追踪速度接近 4 倍；数据多样性不足时，过高的 $U$ 易引发价值过拟合。

| 算法参数 | 默认值 | 作用 |
|---|---|---|
| `discount` | $\gamma=0.99$ | 后继价值的折扣因子 |
| `use_backup_entropy` | `True` | 在连续 Q 的目标值中计入熵项 |
| `num_critics`、`num_subsample_critics` | $E=2$、`None` | 默认取全部目标头的最小值 |
| `critic_target_update_weight` | $\tau=0.005$ | 每轮 EMA 中在线参数的权重 |
| `utd_ratio`、`policy_update_freq` | $U=f=1$ | 每次调用的批次数、策略与温度的更新间隔 |
| `actor_lr`、`critic_lr`、`temperature_lr` | 均为 $3\times10^{-4}$ | 策略、价值网络和温度的学习率 |
| `grad_clip_norm` | 40 | 梯度范数上限 |
| `temperature_init`、`target_entropy` | 1.0、`None` | 温度初值与按动作维度计算的目标熵 |

> [!NOTE] 默认温度与人工干预任务的初值
> LeRobot 0.7.2 的算法配置将温度初值设为 1.0，HIL 教程建议从 $10^{-2}$ 开始尝试。两者相差两个数量级，在相同的奖励尺度下，较高的初始温度使策略在训练初期更偏向探索（[configuration_sac.py#L44](../../../lerobot/src/lerobot/rl/algorithms/sac/configuration_sac.py#L44)，[hilserl.mdx#L981](../../../lerobot/docs/source/hilserl.mdx#L981)）。

> [!WARNING] 末批更新省略夹爪惩罚
> 末批设置 `include_complementary_info=False`，前向输入会省略 `discrete_penalty`。当 $U=1$ 时，唯一一批就是末批，上例的目标值由 $0.178$ 变为 $0.198$。当 $U=4$ 时，只有前三次离散更新能使用惩罚，记录的损失仍来自末批（[末批取样](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L221)，[前向输入构造](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L450)）。混合在线与离线数据时，还需核对 [[algorithms/rl/replay|两池拼接后惩罚的长度]]。

## 4. 推理与闭环执行

采集端需要根据当前观测立即选择夹爪动作，因此在线离散 Q 与连续策略都由 `GaussianActorPolicy` 持有。算法端维护连续 Q 集合、连续与离散目标网络以及对数温度 `log_alpha`。同步给采集端的参数快照只包含连续策略和启用的在线离散 Q（[sac_algorithm.py#L501](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L501)；同步过程见 [[architecture/training/reinforcement|采集与学习协议]]）。

每个控制周期都由 `select_action` 根据最新观测生成一步动作。即使切换到 `eval()` 模式，连续分支仍从变换后的高斯分布采样，离散分支则选择 Q 值最大的类别。因此，重复输入完全相同的观测时，末端位移仍可能变化。动作块接口 `predict_action_chunk` 会抛出 `NotImplementedError`（[modeling_gaussian_actor.py#L84](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L84)）。

```text
每个控制周期：
    预处理当前观测 s
    若策略与价值网络共享编码器且观测含图像，预先提取一次图像特征
    从连续策略采样位移 a
    若启用离散分支，将 argmax G(s, k) 对应的类别编号追加至动作末列
    仅对连续分量做反归一化，保留离散类别编号
    执行策略命令或人工接管命令
    将实际执行的动作、前后观测、奖励和终止标志写入转移记录
```

> [!NOTE] 连续动作的压缩开关
> 在 LeRobot 0.7.2 中，策略保存了 `use_tanh_squash` 的配置值，但前向计算始终构造带 Tanh 变换的分布。将该选项设为 `False` 后，采样动作仍经过双曲正切压缩，`action_mean` 仍对应压缩前的均值（[modeling_gaussian_actor.py#L442](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L442)）。

> [!WARNING] 回放动作与策略动作的量纲
> 采集端对连续动作做反归一化后，人工接管还可能替换原命令。若后处理将 $a=0$ 映射为环境命令 $0.5$，且该命令实际执行并原样写入回放，在线 Q 在拟合回放时读到 $0.5$，在评价同一策略输出时却读到 $0$。两者采用相同量纲时可直接比较；若存在非恒等映射，应同时核对示范、接管和自主动作的单位（[actor.py#L308](../../../lerobot/src/lerobot/rl/actor.py#L308)；见 [[algorithms/rl/hil|人工干预与奖励]]）。

## 5. 实现细节、局限与实验对照

### 5.1 编码器共享与目标网络的更新范围

默认配置 `shared_encoder=True` 使策略与价值网络引用同一观测编码器。策略前向在图像投影后执行 `detach`，状态分支仍参与计算。策略优化器排除共享编码器的参数，而连续与离散 Q 各自的优化器均包含完整模块的参数，因此两个优化器可以先后更新同一编码器中的可训练参数（[编码器构造](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L131)，[策略参数筛选](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L70)，[优化器配置](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L486)）。

在线与目标价值网络之间还有一层独立的共享关系。即使策略使用独立编码器，在线和目标价值网络仍引用同一个 `encoder_critic`。对共享参数做 EMA 时，公式中的 $\phi$ 与 $\bar\phi$ 是同一个参数，混合后数值不变。因此，EMA 只使独立的目标价值头滞后于在线头，编码器的更新会立即反映在目标估值中（[sac_algorithm.py#L71](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L71)）。

> [!NOTE] 视觉主干的冻结与批内缓存
> 默认的 `freeze_vision_encoder=True` 会冻结图像主干，包括未加载预训练权重的默认卷积网络，空间汇聚与投影层仍可训练。训练时，只有指定了 `vision_encoder_name` 且冻结主干，才会由策略主干预先提取当前和后继观测的图像特征。该缓存条件没有额外检查 `shared_encoder`（[sac_algorithm.py#L577](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L577)）。

### 5.2 更新频率与状态覆盖

以默认配置 $\tau=0.005,\gamma=0.99,E=2,U=f=1$ 为基准，每步取一批新样本，更新一次策略和温度。仅将间隔改为 $f=2$ 时，第 0、2、4 步各更新两次策略和温度，第 1、3 步跳过。长期平均更新次数相同，但连续两次更新使用同一组状态。比较两种设置时，应同时记录参与策略更新的批次数。每条新增经验对应的实际更新次数还取决于采集与训练各自的吞吐量。

### 5.3 连续与离散动作的耦合限制

当夹爪动作可由当前观测独立判断时，分开估值便于为夹爪单独设置惩罚。若同一观测下“继续向前并保持夹爪状态”和“停下并闭合夹爪”都可行，两个分支却可能选出“继续向前并闭合夹爪”。这是因为 $Q(s,a)$ 的输入缺少夹爪类别，$G(s,k)$ 的输入缺少本次采样的位移。共享观测为两者提供了共同的上下文，仍不足以评价每个动作组合。若任务需要比较整段动作序列的未来收益，可参见 [[algorithms/rl/tdmpc|潜空间规划]]。

> [!NOTE] 独立分支隐含的可加性假设与工程边界
> 分别优化位移 $a$ 与夹爪 $k$，隐含了联合价值在给定观测下可分（如 $Q_{\text{joint}}(s,a,k)\approx Q(s,a)+G(s,k)$）的假设。当任务存在清晰预抓取状态、仅凭观测即可决定夹爪开合时，解耦实现简洁且稳定；一旦出现“边逼近边提前闭合”等耦合失误，单靠加大惩罚 $p$ 难以根治，需增强观测可辨识度（如腕部视角或触觉）或改用联合条件决策。
