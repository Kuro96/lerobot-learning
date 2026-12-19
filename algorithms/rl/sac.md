# 高斯策略与 SAC：连续移动和离散夹爪怎样一起学
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/rl/index|强化学习卷]] · [[algorithms/rl/replay|下一章：经验回放]]

在“移动到杯沿并夹紧”的任务里，末端平移适合用连续向量，夹爪则常用闭合、保持、张开三个类别。LeRobot 在同一个观测上做两次决策：高斯策略采样位移，离散价值网络选夹爪。两者共享部分表示，将动作拼在一起执行，学习时又拆开。理解这个拆分，才能解释为什么多加一列动作会改变网络宽度、温度目标和奖励的去向。

[Haarnoja 等，ICML 2018](https://proceedings.mlr.press/v80/haarnoja18b.html) 将最大熵目标与离策略 actor-critic 结合；[后续论文](https://arxiv.org/abs/1812.05905) 从熵约束引出自动温度调节。LeRobot 的连续分支使用目标 Q 网络直接构造软价值，夹爪另走 [Double DQN](https://arxiv.org/abs/1509.06461) 式的选择与估值分离。下文用 $B$ 表示批量，$D$ 表示连续动作维度，$K$ 表示单个离散动作的类别数，$E$ 表示连续 critic 数。

## 策略和算法分别持有什么

[`GaussianActorPolicy`](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L60) 从 `output_features["action"].shape[0]` 读取 **$D$**。设 $D=3,K=3$，连续策略只输出 `[B,3]`；开启 `num_discrete_actions=3` 后，[`select_action`](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L91) 对 `[B,3]` 的离散 Q 值取 `argmax` 得 `[B,1]`，最终输出 `[B,4]`。把录制数据的四列全部写为连续输出，再开启离散头，会得到五列。混合动作的最后一列是类别编号，不能按三个 one-hot 分量计算宽度。

| 调用 | 输出与用途 |
|---|---|
| `policy.forward(batch)` | 接受扁平观测或含 `state` 的字典；返回连续 `action`、`log_prob`、`action_mean`，见 [forward](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L113) |
| `policy.select_action(batch)` | 单步推理，连续部分仍然采样，可拼接离散动作；[动作块接口](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L84) 会抛出 `NotImplementedError` |
| `SACAlgorithm.update(iterator)` | 多次取批，计算连续 Q、可选离散 Q、策略和温度的损失；真正的梯度更新在[算法层](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L179) |

推理要选夹爪，所以在线离散 Q 归策略所有。连续 Q 集合、目标 Q、目标离散 Q 和 `log_alpha` 归算法所有。采集端收到的[参数快照](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L501) 只有策略网络和可选在线离散 Q。两端如何同步见 [[architecture/reinforcement|采集与学习协议]]。

## 从多相机输入推到每个网络的宽度

设输入有两幅 `[B,3,128,128]` 图像和一组 `[B,6]` 关节状态，`latent_dim=256`。编码器以 `observation.image` 前缀识别图像。[构造时](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L179) 用第一幅图的形状计算特征图尺寸；[前向时](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L288) 把各视角沿批次轴拼成 `[2B,3,128,128]`，一次经过视觉主干，再拆回各个视角。各视角需要一致的通道数、宽和高。

1. 未指定 `vision_encoder_name` 时，[默认卷积](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L509) 的核依次为 7、5、3、3，步幅均为 2。单边尺寸依次为 $128\to61\to29\to14\to6$，默认每幅得到 `[B,32,6,6]`。指定名称时走[预训练视觉分支](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L559)，后续仍要求四维特征图。
2. 每台相机独有一组可学习的空间权重和投影层。[空间汇聚](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L610) 计算 $u_{bcf}=\sum_{h,w} X_{bchw}W_{chwf}$。默认 $F=8$，展平后宽 $32\times8=256$，再经过 Dropout、线性层、LayerNorm 和 Tanh。它能给画面不同位置不同权重，因此裁剪窗口的位置也属于输入约定。
3. [状态编码器](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L218) 把关节状态映射成 256 维。若另有 `observation.environment_state`，再加一个独立的 256 维分支。实际宽度取 `latent_dim`。配置[特征检查](../../../lerobot/src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py#L200) 要求至少有图像或 `observation.state`，仅配置环境状态会在建模前被拒绝。
4. 本例合并表示 $z$ 为 `[B,768]`。策略和离散 Q 的输入宽度都是 768；[连续 Q 集合](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L651) 拼入连续动作，输入宽 771，每头输出一个标量，堆叠为 `[E,B]`。默认两层隐藏层均为 256，[MLP](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L358) 在启用激活的层使用 LayerNorm 和默认 SiLU。

有两种不同的共享关系。`shared_encoder=True` 时，[策略和 critic 引用同一编码器](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L131)，策略优化器[排除编码器参数](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L70)。`detach` 在图像投影后执行；状态分支仍参与前向计算。连续和离散 critic 的[两个优化器](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L486) 都从各自完整模块取得参数，两者可分别更新同一个可训练的 critic 编码器。

另一层共享发生在[目标网络构造](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L71)：即使策略编码器独立，在线和目标 critic 仍指向同一 `encoder_critic`。后文的指数滑动平均能延迟独立价值头；同一参数与自身混合仍是自身。`freeze_vision_encoder=True` 作用于图像主干，连未加载预训练权重的默认卷积也会被冻结，空间汇聚与投影仍可训练。[批内缓存](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L577) 在指定视觉模型且冻结时用策略主干预取两组图像特征；代码没有额外检查 `shared_encoder`。

## 高斯输出到底是哪一个量

令 $h$ 为策略 MLP 的输出。两个线性层产生 $\mu$ 和 $\ell$。按 [Policy.forward](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L474) 和 [PolicyConfig](../../../lerobot/src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py#L76)，默认先取指数，再裁剪：

$$
v_i=\operatorname{clip}(\exp\ell_i,10^{-5},10),\qquad
u_i=\mu_i+\sqrt{v_i}\,\epsilon_i,\qquad
a_i=\tanh u_i,\quad \epsilon_i\sim\mathcal N(0,1).
$$

平方根来自一个容易漏读的形参。变量名叫 `std`，但 [`TanhMultivariateNormalDiag`](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L663) 把 `diag_embed(scale_diag)` 作为 `MultivariateNormal` 的第二个位置参数。按 [PyTorch 构造签名](https://docs.pytorch.org/docs/stable/distributions.html#torch.distributions.multivariate_normal.MultivariateNormal)，这是协方差矩阵，所以这里用 $v$ 表示方差。若该层输出经指数和裁剪后为 $0.25$，实际高斯标准差为 $0.5$。取 $\mu=0,\epsilon=1$，得到 $a=\tanh(0.5)\approx0.462$。

重参数化把随机性放在独立的 $\epsilon$ 中，使梯度可以从 Q 经动作回传。因为 $da_i/du_i=1-a_i^2$，动作密度要除以变换的雅可比行列式：

$$
\log\pi_\theta(a\mid s)=
-\frac12\sum_{i=1}^D\left[\log(2\pi v_i)+\frac{(u_i-\mu_i)^2}{v_i}\right]
-\sum_{i=1}^D\log(1-a_i^2).
$$

实现通过变换分布的 `rsample()` 和 `log_prob()` 得到 `[B,D]` 与 `[B]`。`action_mean` 返回的是压缩前的 $\mu$。`use_tanh_squash` [被保存为成员](../../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L442)，但当前前向总是构造带 Tanh 的分布。`eval()` 也仍走这次采样；连续动作具有随机性，离散动作取最大值。

## 从最大熵目标到三项连续损失

希望每一步兼顾任务收益和探索，可以最大化

$$
\mathbb E_{\pi}\sum_{t\ge0}\gamma^t
\left[r_t-\alpha\log\pi_\theta(a_t\mid s_t)\right].
$$

把当前动作之后的期望收益写成 $V(s')=\mathbb E_{a'\sim\pi}[Q(s',a')-\alpha\log\pi(a'\mid s')]$，代回 $Q(s,a)=\mathbb E[r+\gamma(1-d)V(s')]$。代码用一次新采样近似这个期望，用多个目标头的最小值抑制过高估值。$d$ 是回放里的 `done`，$\eta$ 对应 `use_backup_entropy`，$S$ 是全部头或随机抽取的头：

$$
\begin{aligned}
y &= r+\gamma(1-d)\left[\min_{j\in S}\bar Q_j(s',a')-\eta\alpha\log\pi_\theta(a'\mid s')\right],\\
L_Q &= \sum_{j=1}^{E}\frac1B\sum_{b=1}^{B}
\left[Q_j(s_b,a_b^{\rm replay})-\operatorname{sg}(y_b)\right]^2 .
\end{aligned}
$$

`sg` 表示该项停止梯度。[critic 更新](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L282) 先计算全部目标 Q，再按 `num_subsample_critics` 选头，整批共用一次选择。所有在线头都学习，损失按样本求均值、按头求和。增加头数也会增加总损失的量级。若 $r=0,d=0,\gamma=0.99$，两个目标值为 $0.6,0.8$，$\alpha=0.1,\log\pi=-2$，则 $y=0.792$；关掉备份中的熵项时为 $0.594$。若 $d=1$，两者都只剩即时奖励。

策略使用回放里的**状态**重新采样 $a_\theta$，让高估值、足够分散的动作更有利。令 $\lambda=\log\alpha$，$\mathcal H_*$ 为目标熵，代码计算：

$$
\begin{aligned}
L_\pi &=\mathbb E\left[\alpha\log\pi_\theta(a_\theta\mid s)-\min_j Q_j(s,a_\theta)\right],\\
L_\lambda &=-\mathbb E\left[e^\lambda\,\operatorname{sg}\big(\log\pi_\theta(\tilde a\mid s)+\mathcal H_*\big)\right].
\end{aligned}
$$

[策略损失](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L393) 用全部在线 Q 的最小值；更新策略后，[温度损失](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L410) 再抽一次 $\tilde a$。令估计熵为 $\hat{\mathcal H}=-\operatorname{mean}(\log\pi)$，则 $\partial L_\lambda/\partial\lambda=\alpha(\hat{\mathcal H}-\mathcal H_*)$。熵低于目标时，梯度下降会增大温度。[缺省目标](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L115) 是 $-(D+\mathbf1_{\text{有离散头}})/2$，本例为 $-2$。离散类别虽使目标多算一维，`log_prob` 仍只来自连续分布。

## 夹爪从哪里得到学习信号

设离散 Q 为 $G(s,k)$。回放动作末列先四舍五入再转整数，作为 `gather` 下标，合法范围为 $0,\ldots,K-1$。连续 Q 在输入前剥掉这列。下一个类别由在线 $G$ 选，再由目标 $\bar G$ 估值；若当前批保留夹爪惩罚 $p$，它只加到离散分支的即时奖励上：

$$
k^*=\arg\max_kG(s',k),\qquad
y_g=r+p+\gamma(1-d)\bar G(s',k^*),\qquad
L_g=\mathbb E\left[(G(s,k_{\rm replay})-y_g)^2\right].
$$

例如在线向量为 $(0.3,0.5,0.4)$，目标向量为 $(0.8,0.2,0.1)$，使用的是第 1 类的 $0.2$。若 $r=0,p=-0.02,d=0$，目标为 $-0.02+0.99\times0.2=0.178$。详见 [离散分支](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L335)。在线头通过 `policy.discrete_critic_network_kwargs` 构造，目标头读取 `algorithm.discrete_critic_network_kwargs` 后[立即复制权重](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L103)，自定义宽度时要同时对齐。

这个分解适合动作含义清楚、夹爪决策能从当前观测判断的任务。若同一观测下“继续向前配保持”和“停下配闭合”都好，两个分支分别选动作可能组合出“继续向前配闭合”。$Q(s,a)$ 看不到夹爪类别，$G(s,k)$ 看不到这次采样的位移；共享观测只能提供共同上下文，无法直接给每个动作组合打分。需要按整串动作比较未来收益时，可对照 [[algorithms/rl/tdmpc|潜空间规划]]。

## 一次 update 实际做了几步

按 [SACAlgorithm.update](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L199)，用 $U$ 表示 `utd_ratio`，$f$ 表示 `policy_update_freq`，两者取正整数。`step` 为本次进入函数时的优化步：

```text
重复 U−1 次：
    取新批，保留 complementary_info
    更新连续 Q、可选离散 Q，再更新目标网络
取最后一批，省略 complementary_info
更新连续 Q、可选离散 Q
若 step 能被 f 整除：
    在最后一批上重复 f 次：更新策略，再更新温度
更新目标网络，step 加一
```

这解释了两个容易被日志掩盖的现象。

- 当 $U=1$，唯一一批在 [第 221 行](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L221) 设置 `include_complementary_info=False`。[构造前向字典](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L450) 时丢掉了 `discrete_penalty`，上例实际目标为 $0.198$。当 $U=4$，只有前三次离散更新能读到它，记录的损失来自最后一批。还需核对 [[algorithms/rl/replay|两池拼接后惩罚的长度]]。
- 当 $f=2$，第 0、2、4 步各做两次策略和温度更新，第 1、3 步跳过。在相同批次上连续更新和每步用新批更新，即使平均次数相同，也有不同的状态覆盖。`utd_ratio` 控制一次训练调用的批次数，实际每条新经验对应几次更新还取决于采集和训练吞吐。

每轮目标更新都按 $\bar\phi\leftarrow(1-\tau)\bar\phi+\tau\phi$ [混合参数](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L422)。若在线头暂时固定，$U$ 次后原目标权重占比为 $(1-\tau)^U$。[默认配置](../../../lerobot/src/lerobot/rl/algorithms/sac/configuration_sac.py#L44) 为 $\tau=0.005,\gamma=0.99,E=2,U=f=1$，三类学习率均为 $3\times10^{-4}$，梯度范数上限 40。温度初值默认 1.0；[HIL 教程](../../../lerobot/docs/source/hilserl.mdx#L981) 建议从 $10^{-2}$ 尝试，两者对应不同探索强度。

最后检查动作量纲。采集端[反归一化连续动作](../../../lerobot/src/lerobot/rl/actor.py#L308) 后，可能又由人接管；训练器[只预处理两组观测](../../../lerobot/src/lerobot/rl/trainer.py#L77)。若后处理把 $a=0$ 映射成环境命令 $0.5$，回放会把 $0.5$ 交给在线 Q，而策略优化时 Q 看到的仍是 $0$。当两边本来就在同一范围时可直接对照；有非恒等映射时，应同时检查示范、接管与自主动作的单位。动作进入控制器的过程见 [[algorithms/rl/hil|人工干预与奖励]]。
