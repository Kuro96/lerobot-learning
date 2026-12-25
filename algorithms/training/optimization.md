# 训练优化：学习率调度、混合精度、随机舍入与 EMA

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|数据、优化与微调卷]] · [[algorithms/training/adaptation|下一章：冻结与适配]]

策略训练通过反向传播计算任务损失的梯度，优化器再结合历史梯度与各参数组的学习率，确定参数的更新方向和幅度。低精度训练中，损失缩放用于减轻反向传播时的小梯度下溢，随机舍入与误差补偿则用于保留写回权重时可能丢失的微小位移。在 LeRobot 0.7.2 的离线训练入口 `update_policy` 中，学习率按微批调度，指数移动平均（EMA）仅在训练器判定更新成功后递推（[lerobot_train.py#L217](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L217)）。

## 1. 梯度累积与更新计数

每个进程在一次前向和反向传播中处理的样本构成一个微批。设每个进程已处理 $s$ 个微批，每累积 $K$ 个微批同步一次梯度，损失缩放器在同步时共跳过 $q$ 次更新。记训练器判定成功的更新次数为 $u$，第 $i$ 个参数实际参与更新的次数为 $t_i$。从空梯度开始连续训练时，三种计数满足：

$$
u=\lfloor s/K\rfloor-q,\qquad t_i\leq u.
$$

以 4 个进程、每进程批大小为 8、$K=3$ 为例，每次同步汇总 96 条样本的梯度。处理完第 12 个微批时，名义样本数为 $12\times4\times8=384$。若仅第 6 个微批发生溢出，4 次同步中有 3 次更新成功。若某个条件专家只在其中两次获得梯度，按参数计步的优化器此时对它做第 2 次偏差修正。

训练器对每个微批都调用优化器的 `step` 和 `zero_grad`，由包装器在同步前保留累积梯度。设置 `step_scheduler_with_optimizer=False` 后，训练器独立推进学习率调度器（[accelerator.py#L413](../../../lerobot/src/lerobot/configs/accelerator.py#L413)）。下列伪代码用 `prepared` 表示经 `accelerator.prepare` 包装的对象，输入的组织与损失计算见 [[architecture/training/training|训练主循环]]。

```text
对每个微批：
    在梯度累积上下文中：
        在自动混合精度上下文中计算局部标量损失 loss
        backward(loss)                    # 引擎处理累积步数折算与 fp16 损失缩放
        若到达同步点且裁剪阈值为正：按全局范数裁剪梯度
        prepared_optimizer.step()
        prepared_optimizer.zero_grad()
        skipped ← 到达同步点 且 缩放器报告溢出
        若有学习率调度器：推进一个微批
    若到达同步点且 skipped 为假：
        若模型实现了 update()：更新模型内部状态
        若启用 EMA：用当前参数更新平均值
```

> [!NOTE] 更新时的学习率与日志读数
> 记已处理 $s$ 个微批时的学习率倍率为 $\lambda(s)$，新训练从 $\lambda(0)$ 开始。上例中第 3 个微批结束时，首次更新使用 $\lambda(2)$，随后调度器切换到 $\lambda(3)$。日志读取切换后第 0 组的学习率，再按窗口求均值。还原某次更新时需同时对齐组号、微批位置和日志窗口（[lerobot_train.py#L283](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L283)）。

## 2. 参数分组与优化器预设

优化器只更新它持有且满足更新条件的参数，参数分组决定哪些权重共享学习率和衰减系数。新训练默认启用 `use_policy_training_preset`，配置校验时 `TrainPipelineConfig.validate` 用训练对象的优化器和调度器预设替换顶层配置，因此单独修改 `optimizer` 可能无效。续训时则沿用恢复的配置（[train.py#L368](../../../lerobot/src/lerobot/configs/train.py#L368)）。

启用预设时，优化器从 `policy.get_optim_params()` 取得参数，策略可以按组件分组或保留参数名。关闭预设后，训练器要求同时指定优化器和调度器，并改用 `policy.parameters()` 提供普通参数序列。此时即使优化器类型相同，原先由策略指定的分组也可能消失（[factory.py#L41](../../../lerobot/src/lerobot/optim/factory.py#L41)）。

> [!NOTE] 参数分组如何与学习率调度器耦合
> PyTorch 调度器按 `param_groups` 的组序号施加倍率；策略预设借 `get_optim_params()` 按模块分组，赋予不同的基础学习率、衰减系数或独立倍率曲线。关闭预设改用 `policy.parameters()` 后，全部参数并入单组，组间差异随之消失，依赖组序号的调度器（如第 4.4 节）也会统一按第 0 组处理。

| 参数的组织形式 | 优化器的构造方式 | 对更新的影响 |
|---|---|---|
| 普通参数序列 | 所有参数归入同一组 | 共享基础学习率、权重衰减和动量或矩估计的超参数 |
| 含 `params` 的参数组列表 | 各组分别指定学习率或权重衰减 | 调度器可按组序号选择不同曲线 |
| 参数名到参数的字典 | XVLA 按名称匹配可训练参数 | 改名或冻结参数可能改变组成员，空组会被移除 |
| 组件名到参数序列的字典 | `MultiAdamConfig` 为每个组件构造独立的 Adam，组内 `eps` 默认取 $10^{-5}$ | 调用方分别控制各组件的损失与更新频率（[optimizers.py#L270](../../../lerobot/src/lerobot/optim/optimizers.py#L270)） |

常用优化器的配置类给出基础默认值，策略预设可以按任务覆盖这些值。下表以 ACT 和 XVLA 为例，列出预设与通用配置的差异。表中的裁剪阈值由训练器使用，构造通用优化器时会从传入的参数中移除 `grad_clip_norm`（[optimizers.py#L91](../../../lerobot/src/lerobot/optim/optimizers.py#L91)）。

| 配置来源 | 基础学习率 | 动量或矩系数 | 权重衰减 | 裁剪阈值 |
|---|---:|---|---:|---:|
| `SGDConfig` | $10^{-3}$ | 动量为 0 | 0 | 10 |
| `AdamConfig` | $10^{-3}$ | $(0.9,0.999)$ | 0 | 10 |
| `AdamWConfig` | $10^{-3}$ | $(0.9,0.999)$ | $10^{-2}$ | 10 |
| ACT 的 AdamW 预设（[configuration_act.py#L125](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L125)） | 两组均为 $10^{-5}$ | $(0.9,0.999)$ | $10^{-4}$ | 10 |
| XVLA 的 AdamW 预设（[configuration_xvla.py#L142](../../../lerobot/src/lerobot/policies/xvla/configuration_xvla.py#L142)） | $10^{-4}$ | $(0.9,0.99)$ | 0 | 10 |

> [!NOTE] ACT 的恒定学习率
> ACT 把 `model.backbone` 以外的可训练参数放入第 0 组，视觉主干单列为第 1 组，学习率由 `optimizer_lr_backbone` 指定。调度器预设为 `None`，两组均保持各自的初始学习率。若关闭预设后只提供 AdamW 配置，训练校验会因缺少调度器配置而报错（[modeling_act.py#L75](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L75)）。

> [!NOTE] 多个参数组与多个优化器
> 离线训练的 `update_policy` 直接使用单个优化器的 `step`、`zero_grad` 和 `param_groups`，分片训练的配置校验也会拒绝多优化器配置。SAC 有独立的优化器构造入口，各项损失分别触发相应的更新，高斯策略的预设也注明了这一调用路径（[sac_algorithm.py#L463](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L463)，[sac_algorithm.py#L224](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L224)，[configuration_gaussian_actor.py#L181](../../../lerobot/src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py#L181)）。

## 3. 梯度裁剪、矩估计与权重衰减

### 3.1 同步后的全局范数裁剪

设 $P$ 个进程的局部批大小相同，进程 $r$ 在第 $j$ 个微批上计算的损失 $L_{r,j}$ 为样本损失的均值。各微批在总体均值中所占的权重相同，因此可先对所有微批的梯度求平均，再按全体参数 $\theta$ 的梯度范数统一缩放。记同步后的梯度为 $g$，裁剪阈值为 $c>0$，分母中的 $\epsilon_c$ 用于避免除零，则裁剪后的梯度 $\tilde g$ 为：

$$
g=\frac1{PK}\sum_{r=1}^{P}\sum_{j=1}^{K}\nabla_\theta L_{r,j},
\qquad
\tilde g=g\min\left(1,\frac{c}{\lVert g\rVert_2+\epsilon_c}\right).
$$

裁剪系数随梯度范数而变，因此交换裁剪与求平均的顺序可能改变更新方向。设两个等大微批的标量梯度分别为 10 和 $-2$，忽略数值保护项。先求平均得到 4，再按阈值 1 裁剪，结果为 1；若分别裁剪为 1 和 $-1$ 再求平均，结果为 0。训练器仅在同步点且阈值为正时，对全体参数执行裁剪（[lerobot_train.py#L265](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L265)）。

### 3.2 SGD 的动量与 Adam 的偏差修正

记当前参数组的学习率为 $\eta$。在动量和权重衰减均为零时，SGD 直接沿负梯度更新，即 $\theta\leftarrow\theta-\eta\tilde g$。引入动量后，过去的梯度也参与当前方向的估计。[Adam](https://arxiv.org/abs/1412.6980) 进一步利用梯度的二阶原点矩，按各分量历史梯度的大小调节步长。

以第 $i$ 个参数为例，令 $t=t_i$，记第 $t$ 次进入矩估计的梯度为 $h_t$。一阶矩 $m_t$ 与二阶矩 $v_t$ 从零开始，分别以 $\beta_1$ 和 $\beta_2$ 为衰减系数。为消除零初始化引入的偏差，先对两个矩分别作修正，再用二阶矩估计的平方根和数值保护项 $\epsilon$ 归一化一阶矩，逐元素得到更新方向 $d_t$：

$$
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)h_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)h_t^2,\\
\hat m_t&=m_t/(1-\beta_1^t),\qquad
\hat v_t=v_t/(1-\beta_2^t),\\
d_t&=\hat m_t/(\sqrt{\hat v_t}+\epsilon).
\end{aligned}
$$

若 $h_t$ 恒为 $h$，对几何级数求和可得 $m_t=(1-\beta_1^t)h$，因此第一次修正就能恢复 $h$，二阶矩同理。分母中的指数 $t$ 必须与该参数累积历史的次数一致。例如第 1 节中的条件专家只参与了两次更新，若用训练器的计数 3 代替 2，两个修正分母都会偏大。

设首次更新没有权重衰减，$\tilde g=0.2$，$\beta_1=0.9,\beta_2=0.999$，则 $m_1=0.02,v_1=0.00004$，修正后 $d_1\approx1$。此时把损失放大 10 倍，分子和分母中的梯度尺度近似相消，位移不会随之放大 10 倍。一般情况下，裁剪阈值、$\epsilon$、历史矩以及各梯度分量的相对大小都会影响位移。

> [!NOTE] 零梯度与缺失梯度
> 即使 `grad` 是全零张量，历史矩仍会按各自的衰减系数递推，先前积累的动量也可能使权重继续变化。若 `grad is None`，Praxis AdamW 会跳过该参数，其更新计数和两个矩均保持原值。分析条件专家的偏差修正时，应检查该参数实际参与更新的次数。

### 3.3 AdamW 的解耦衰减与 XVLA 的分组倍率

权重衰减的作用取决于它是否参与矩估计。记衰减系数为 $\rho$，常见的耦合方式将 $h_t=\tilde g_t+\rho\theta_{t-1}$ 代入上式，衰减项也会受到历史矩的归一化。[AdamW](https://arxiv.org/abs/1711.05101) 将两项分开处理：用 $h_t=\tilde g_t$ 估计更新方向，同时按学习率和衰减系数的乘积收缩原权重：

$$
\theta_t=(1-\eta\rho)\theta_{t-1}-\eta d_t.
$$

设首次更新的梯度为显式零张量，$\theta_0=2,\rho=0.1,\eta=0.01$。耦合方式将 0.2 计入矩估计，归一化后的方向约为 1，更新后权重约为 1.99。解耦方式下两个矩仍为零，权重仅按比例收缩，得到 1.998。因此，在衰减系数相同的情况下，学习率较小的组每步收缩的比例也较小。

XVLA 按名称划分可训练参数。`XVLAAdamWConfig.build` 将名称转为小写，依次匹配 `vlm` 和 `soft_prompt`，其余参数归入 `other`。VLM 组的学习率和衰减系数各乘 0.1，故启用非零衰减时，该组的 $\eta\rho$ 仅为普通组的 1%。默认衰减为 0 时，两组都没有这一收缩项（[modeling_xvla.py#L338](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L338)，[optimizers.py#L188](../../../lerobot/src/lerobot/optim/optimizers.py#L188)）。

> [!NOTE] 软提示的初始倍率与预热曲线
> 软提示组的初始倍率取 `soft_prompt_lr_scale`，若指定 `soft_prompt_warmup_lr_scale` 则改用后者。两者分别设为 1 和 0.1 时，预设调度器对所有组应用同一余弦倍率，软提示组与普通组的非零学习率之比始终为 0.1。要使该比值逐渐升至 1，须为两组指定不同的倍率曲线。冻结 VLM 后，空组会被移除，日志中第 0 组的含义也可能改变（[configuration_xvla.py#L249](../../../lerobot/src/lerobot/policies/xvla/configuration_xvla.py#L249)）。

## 4. 学习率调度的起点与衰减区间

训练总长度 $T$（`cfg.steps`）与预热长度 $W$ 均以微批为单位。已处理的微批数 $s$ 即从 0 开始的调度位置。若参数 $i$ 所在组的基础学习率为 $\eta_{i,0}$，倍率为 $\lambda_i(s)$，则当前学习率为 $\eta_i(s)=\eta_{i,0}\lambda_i(s)$。最后一次更新最晚使用 $\lambda(T-1)$，处理完最后一个微批后才得到 $\lambda(T)$。

### 4.1 线性预热与余弦退火

线性预热使学习率在训练初期随微批数均匀上升。LingBot-VA 采用 `constant_with_warmup`，在 $s<W$ 时取倍率 $s/W$，预热结束后保持为 1。若 $W=0$，则从第一个微批起就使用该组的基础学习率（[schedulers.py#L87](../../../lerobot/src/lerobot/optim/schedulers.py#L87)，[configuration_lingbot_va.py#L167](../../../lerobot/src/lerobot/policies/lingbot_va/configuration_lingbot_va.py#L167)）。

EVO1 的 `cosine_annealing_with_warmup` 采用相同的预热方式，随后在剩余训练区间内执行余弦退火。当 $T>W$ 时，余弦相位从预热终点的 0 增至训练终点的 $\pi$，学习率倍率相应地从 1 降至 0（[schedulers.py#L109](../../../lerobot/src/lerobot/optim/schedulers.py#L109)，[configuration_evo1.py#L251](../../../lerobot/src/lerobot/policies/evo1/configuration_evo1.py#L251)）：

$$
\lambda(s)=\frac{1+\cos(\pi(s-W)/\max(1,T-W))}{2},\quad W\le s\le T.
$$

延续第 1 节的例子，取 $T=12,W=3,K=3$。四次同步分别发生在第 3、6、9、12 个微批结束时，对应 $s=2,5,8,11$，倍率依次约为 $0.667,0.883,0.413,0.030$。若第 6 个微批发生溢出，倍率 0.883 就没有用于更新。调度器仍按微批推进，第 9 个微批同步时使用 $s=8$ 处的倍率 0.413。

> [!NOTE] 微批计步下梯度累积对预热与退火的影响
> LeRobot 的 `cfg.steps` 与预热步数 $W$ 均按微批数 $s$ 而非更新次数 $u$ 计量。当 $K>1$ 且保持 $T,W$ 不变时，总更新次数缩为 $\lfloor T/K\rfloor$，相邻同步间跳过 $K-1$ 个位置；例如上例 $T=12,W=3$ 改用 $K=4$ 时，首次同步落于 $s=3$（$\lambda=1$），直接越过预热期。调整 $K$ 时需同步换算 $T$ 与 $W$。

### 4.2 余弦衰减的下限与相位

π0、XVLA 和 Praxis 共用 `cosine_decay_with_warmup`。记原定衰减终点为 $D_0$，预热长度为 $W_0$，下限倍率为 $a=\texttt{decay\_lr}/\texttt{peak\_lr}$。实际终点为 $D=\min(T,D_0)$。若 $T<D_0$，预热缩短至 $\lfloor W_0 T/D_0\rfloor$，否则 $W=W_0$（[schedulers.py#L131](../../../lerobot/src/lerobot/optim/schedulers.py#L131)）：

$$
\lambda(s)=
\begin{cases}
(s+1)/(W+1), & 0\le s<W,\\
a+(1-a)\dfrac{1+\cos(\pi\min(s,D)/D)}{2}, & s\ge W.
\end{cases}
$$

这条曲线按绝对位置 $s$ 计算余弦相位，预热结束时倍率未必等于 1。取 $T=10,D_0=20,W_0=4,a=0.1$，实际有 $W=2,D=10$。前两项为 $1/3,2/3$，第三项已进入余弦分支，取值为 $0.1+0.9(1+\cos(0.2\pi))/2\approx0.914$。若 $W$ 缩短为 0，则从第一个微批起就使用余弦分支。

LaWAM 与 MolmoAct2 各自在策略目录中注册调度器，均从预热结束处计算余弦进度 $p$。设 $0<W<D$，两者预热后都按 $\lambda=a+(1-a)(1+\cos(\pi p))/2$ 衰减。下表将三种曲线的实际参数统一为 $W=2,D=10,a=0.1$，比较 $s=0,1,2$ 时的倍率。即使基础学习率相同，首次非零更新也可能出现在不同的微批。

| 调度方式 | 预热倍率 | 余弦进度与终点 | 前三个倍率（近似值） |
|---|---|---|---|
| π0、XVLA、Praxis | $(s+1)/(W+1)$ | 按绝对位置取 $\min(s,D)/D$ | `[0.333,0.667,0.914]` |
| LaWAM | $s/W$ | 从 $s=W$ 起，将 $(s-W)/(D-W)$ 限制在 $[0,1]$ 内（[configuration_lawam.py#L31](../../../lerobot/src/lerobot/policies/lawam/configuration_lawam.py#L31)） | `[0,0.5,1]` |
| MolmoAct2 | 令 $z=s+1$，当 $z<W$ 时取 $z/W$ | 当 $W\le z<D$ 时取 $p=(z-W)/(D-W)$，此后倍率保持为 $a$（[configuration_molmoact2.py#L250](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L250)） | `[0.5,1,0.966]` |

> [!NOTE] 缩短训练时的衰减终点与学习率下限
> LaWAM 与 MolmoAct2 都保留预设的衰减终点。LaWAM 忽略传入的 `num_training_steps`；MolmoAct2 将预热长度限制在 $D$ 以内，并沿用参考训练器先递增计数再求倍率的顺序。按 MolmoAct2 的默认配置训练 3,000 个微批时，只会使用原曲线的前 3,000 个位置。
>
> | 策略 | 默认调度参数 | 学习率下限 |
> |---|---|---|
> | LaWAM | 预热 1,500 个微批，衰减终点为 25,000 | 基础学习率为 $10^{-4}$ 时，下限为 $5\times10^{-7}$（[configuration_lawam.py#L165](../../../lerobot/src/lerobot/policies/lawam/configuration_lawam.py#L165)） |
> | MolmoAct2 | $W=200,D=24000,a=0.1$ | 各组基础学习率的 10%（[configuration_molmoact2.py#L374](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L374)） |
>
> 三种调度方式都以 `decay_lr` 除以 `peak_lr` 得到下限倍率 $a$。到达衰减终点时，各组的实际学习率等于该组的基础学习率乘以 $a$。当下限为正时，只有基础学习率等于 `peak_lr` 的组，其最终学习率才等于 `decay_lr`。

### 4.3 VQ-BeT 的两阶段调度

动作离散化与动作预测对应 [[algorithms/imitation/vqbet|VQ-BeT]] 的两个训练阶段。调度器 `VQBeTSchedulerConfig` 在前 $V=\texttt{num\_vqvae\_training\_steps}$ 个微批保持倍率 1。进入第二阶段后，以 $z=s-V$ 表示该阶段的微批位置，先按 $z/W$ 预热，再按下式衰减。这里的 $c$ 表示余弦周期数（[schedulers.py#L64](../../../lerobot/src/lerobot/optim/schedulers.py#L64)）：

$$
\lambda(s)=\max\left(0,\frac{1+\cos(2\pi c\,(z-W)/\max(1,T-W))}{2}\right),
$$

周期数 `num_cycles` 默认为 $c=0.5$。当 $W>0$ 时，第二阶段的起点 $s=V$ 对应倍率 0。余弦进度的分子扣除了第一阶段和预热阶段的长度，分母仍按 $T-W$ 计算。例如 $T=100,V=20,W=10$ 时，到达 $s=100$ 的余弦进度仅为 $70/90$，倍率约为 0.117。

> [!WARNING] 离散化进度与调度位置可能不同步
> 模型按 `discretized` 选择阶段。每次调用离散化函数都会递增 `optimized_steps`，达到阈值后冻结码本。梯度累积和溢出都可能使调用次数超过实际更新次数。由于该分支没有 `self.training` 条件，第一阶段的留出验证也会推进计数（[modeling_vqbet.py#L165](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L165)，[modeling_vqbet.py#L476](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L476)）。
>
> 阶段标志 `discretized` 注册为模型缓冲区，`optimized_steps` 则是普通整数。若在离散化完成前中断训练，恢复时应分别核对离散化调用次数、码本冻结状态与学习率调度位置，以确定第二阶段的预热是否与模型切换同步（[modeling_vqbet.py#L783](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L783)）。

### 4.4 FLUX 3 Action 的分组预热

FLUX 3 Action 可以先训练新加入的动作头，再逐步提高主干的学习率。调度器 `frozen_warmup_constant` 将第 0 组视为主干，其余组视为头部。设主干冻结长度为 $F$，主干和头部的预热长度分别为 $W_b,W_h$。下表以 $F=2,W_b=2,W_h=1$ 为例，给出关闭衰减和冷却时各组的倍率（[schedulers.py#L197](../../../lerobot/src/lerobot/optim/schedulers.py#L197)）。

| 参数组 | 冻结与预热规则 | 位置 0 至 4 的倍率 |
|---|---|---|
| 主干 | 若 $F$ 或 $W_b$ 为正，$s\le F$ 时取 0；此后按 $\min(1,(s-F)/W_b)$ 预热 | `[0,0,0,0.5,1]` |
| 头部 | 从第一个微批起按 $\min(1,(s+1)/(W_h+1))$ 预热 | `[0.5,1,1,1,1]` |

若某组的预热长度为零，满足冻结期结束条件后，该组的预热倍率直接取 1。启用长度为 $D$ 的线性衰减时，主干以 $s-F$、头部以 $s$ 为进度步数，分别计算 $\max(0,1-\text{进度步数}/D)$。末尾冷却按全局位置计算。预热、衰减和冷却的倍率相乘，因此这些阶段可以重叠。

> [!NOTE] 零学习率冻结与策略预设
> 零学习率使主干权重保持原值，梯度和历史矩仍可能累积。FLUX 3 Action 的策略预设将冻结、预热、衰减和冷却长度都设为 0，覆盖调度器类的默认值。主干基础学习率为 $10^{-4}$，头部默认为其 5 倍。只有头部参数非空时才追加第 1 组；关闭预设并把所有参数合为一组后，全组都使用主干曲线（[configuration_flux3.py#L167](../../../lerobot/src/lerobot/policies/flux3/configuration_flux3.py#L167)，[modeling_flux3.py#L224](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L224)）。

### 4.5 预热、稳定与衰减三阶段调度

三阶段调度器 `warmup_stable_decay` 分别指定预热、稳定和衰减的长度，其中 $D$ 表示衰减阶段的长度。预热与衰减可以独立选择 `linear`、`cosine` 或 `1-sqrt`。以阶段内的相对进度 $p$ 为例，平方根预热取 $1-\sqrt{1-p}$，衰减取 $1-\sqrt p$（[schedulers.py#L275](../../../lerobot/src/lerobot/optim/schedulers.py#L275)）。

设最低倍率 `min_lr_ratio` 为 $m$，预热与衰减的阶段函数 $f$ 经 $m+(1-m)f$ 映射到实际倍率，稳定期保持 1，衰减结束后保持 $m$。Cosmos3 将稳定长度显式设为 0，默认预热 500 个微批，目标结束位置为 16,000，扣除预热后，线性衰减跨越 15,500 个微批（[configuration_cosmos3.py#L540](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L540)）。

> [!WARNING] 自动推导的稳定长度可能为负
> 省略稳定长度时，调度器用 $T-W-D$ 计算剩余区间。若 $T<W+D$，预热长度和衰减长度仍保留原值，推算出的衰减起点便早于预热终点。实际从预热切换到衰减时，进度可能已经大于零，因而会跳过衰减曲线的起始部分。

扩散策略还可通过 `diffuser` 配置调用外部调度器，将曲线名称、预热长度和训练总步数传给 `get_scheduler`。这里的时间变量是训练所用的微批位置，曲线控制优化器的学习率；生成动作时的去噪时间表描述的是采样过程，详见 [[algorithms/imitation/diffusion|扩散策略]]（[schedulers.py#L51](../../../lerobot/src/lerobot/optim/schedulers.py#L51)，[configuration_diffusion.py#L224](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L224)）。

## 5. 混合精度与损失缩放

### 5.1 算子、梯度归约与权重存储的精度

前向算子、梯度归约和权重存储可采用不同的浮点格式。`AcceleratorConfig` 的 `mixed_precision` 可选 `no`（默认）、`bf16` 或 `fp16`。单进程与分布式数据并行（DDP）训练由引擎控制自动混合精度；FSDP2 还可通过 `MixedPrecisionPolicyConfig` 分项配置（[accelerator.py#L335](../../../lerobot/src/lerobot/configs/accelerator.py#L335)，[accelerator.py#L45](../../../lerobot/src/lerobot/configs/accelerator.py#L45)）。

| FSDP2 配置字段 | 默认值 | 作用范围 |
|---|---|---|
| `param_dtype` | `None` | 收集各分片后用于前向与反向传播的参数类型 |
| `reduce_dtype` | `None` | 跨进程归约梯度时的计算类型 |
| `output_dtype` | `None` | 每个分片单元的浮点输出类型 |
| `cast_forward_inputs` | `True` | 是否将前向的浮点输入转换为 `param_dtype` |

> [!WARNING] 混合精度配置的校验条件
> 上表各项均取默认值时，引擎根据顶层配置推导分片精度。显式替换分片精度策略且开启混合精度时，必须指定 `param_dtype`。三个类型字段中只要有一个设为 float16，顶层就须选择 `fp16` 以启用损失缩放。若训练设备为 CPU，配置校验会拒绝 `fp16`（[train.py#L434](../../../lerobot/src/lerobot/configs/train.py#L434)）。

### 5.2 损失缩放与梯度裁剪的顺序

在 fp16 反向传播中，过小的梯度可能下溢为零。设损失为 $L$，梯度为 $g$，缩放因子为 $S_g$。对 $S_gL$ 反向传播得到 $S_gg$，使小梯度更容易落在可表示的范围内。更新前再除以同一个因子，便能恢复原有尺度。由于裁剪阈值针对原始梯度，训练器通过引擎先还原梯度再裁剪，跨精度对照也比较还原后的范数（[test_multigpu_training.py#L770](../../../lerobot/tests/distributed/test_multigpu_training.py#L770)）。

> [!NOTE] fp16 需要损失缩放而 bf16 通常无需缩放的数值机制
> 差异源于指数位宽决定的动态范围。IEEE 754 `fp16` 仅有 5 位指数，最小正正规数为 $2^{-14}\approx 6.10\times 10^{-5}$，小梯度极易下溢为零，故需 `GradScaler` 先放大损失再还原；`bf16` 与 `fp32` 同为 8 位指数（最小正正规数 $2^{-126}\approx 1.18\times 10^{-38}$），无需缩放，代价是尾数仅 7 位而更易吞掉微小权重更新（见第 6 节）。

设梯度范数为 0.25，裁剪阈值为 1，缩放因子为 65,536。反向传播得到的梯度范数为 16,384。先还原梯度时，范数恢复为 0.25，低于阈值，裁剪不改变梯度。若颠倒顺序，先把 16,384 裁剪至 1，再除以 65,536，最后的范数仅约为 $1.53\times10^{-5}$。

放大损失也会增加溢出的风险，原本有限的梯度乘以 65,536 后可能超出 fp16 的表示范围。动态缩放器在检测到溢出时跳过本次更新并减小缩放因子；连续多次更新没有溢出时，再逐步增大缩放因子。下表列出 `GradScalerConfig` 的默认值（[accelerator.py#L204](../../../lerobot/src/lerobot/configs/accelerator.py#L204)）。

| 设置 | 默认值 | 对缩放因子的影响 |
|---|---:|---|
| 初始值 | `init_scale=65536` | 首次反向传播将损失放大 65,536 倍 |
| 回退因子 | 0.5 | 从初始值连续溢出两次后，缩放因子降至 16,384 |
| 增长因子 | 2 | 达到增长间隔时，缩放因子翻倍 |
| 增长间隔 | 2,000 | 连续 2,000 次更新未溢出后提高缩放因子 |

> [!NOTE] 梯度范数的日志窗口
> 缩放器跳过更新时，学习率调度器仍会前进，模型的 `update()` 和 EMA 暂停一次，训练器也会略过本次无穷大或 NaN 的梯度范数。若某个日志窗口缺少有效的 `grad_norm`，可先确认是否启用了全局裁剪、窗口内是否有同步点，再检查 `grad_scale` 是否因溢出而下降。

## 6. Praxis AdamW 的随机舍入

### 6.1 bfloat16 的表示间距与舍入概率

即使梯度完全保留，更新后的权重也可能与原值舍入到同一个浮点数。bfloat16 在 $[1,2)$ 内相邻数的间距为 $2^{-7}$，在 $[0.5,1)$ 内则为 $2^{-8}$。从 1 减去 $3\times10^{-6}$，候选值落在 $a=1-2^{-8}$ 与 $b=1$ 之间，按最近值舍入后仍为 1。由于损失缩放在计算位移前已被还原，提高缩放因子无法缩小权重的表示间距。

Praxis AdamW 在写回 bfloat16 权重时采用随机舍入，使候选值越接近某个端点，写回该端点的概率越大。设 $a,b$ 是相邻的两个可表示数，$x$ 是以 FP32 计算的候选值。对于 $a\le x\le b$，按下式给随机变量 $Q(x)$ 分配概率（[praxis_adamw.py#L15](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L15)）：

$$
\Pr(Q(x)=a)=\frac{b-x}{b-a},\qquad
\Pr(Q(x)=b)=\frac{x-a}{b-a}.
$$

由两端点的加权和可得 $\mathbb E[Q(x)]=x$，方差为 $(x-a)(b-x)$。忽略构造候选值时的 FP32 舍入，上例中向下移动一个间距的概率约为 $3\times10^{-6}\times256=0.000768$。在一百万个相同的候选值中，预计约有 768 个向下移动，其余仍为 1。尽管单个权重在这次更新中很可能保持原值，其位移的期望仍为 $-3\times10^{-6}$。

> [!NOTE] 浮点数低位与进位概率
> 随机舍入函数 `round_stochastic_` 将 FP32 的位模式视为整数，设其低 16 位的值为 $l$。加上从 $[0,2^{16})$ 均匀抽取的整数后清除低 16 位，进位的概率为 $l/2^{16}$。进位时结果移向远离零的相邻数，最后还原 NaN。位运算能适应不同指数下的表示间距，直接在数值上叠加固定幅度的均匀噪声则会忽略这种差异（[praxis_adamw.py#L84](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L84)）。

### 6.2 矩估计与权重写回

Praxis 的微调预设将策略自身的 `seed` 传给优化器，用于生成舍入所需的随机数。策略预设与直接构造底层 AdamW 时的默认学习率不同；两条路径所用的矩系数、数值保护项和权重衰减相同。裁剪由外层训练器负责（[configuration_praxis.py#L181](../../../lerobot/src/lerobot/policies/praxis/configuration_praxis.py#L181)，[configuration_praxis.py#L360](../../../lerobot/src/lerobot/policies/praxis/configuration_praxis.py#L360)，[praxis_adamw.py#L126](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L126)）。

| 构造方式 | 默认学习率 | 矩系数 | 数值保护项 | 权重衰减 | 裁剪阈值 |
|---|---:|---|---|---:|---|
| Praxis 策略预设 | $3\times10^{-6}$ | $\beta=(0.9,0.95)$ | $\epsilon=10^{-8}$ | $10^{-4}$ | 1 |
| 直接构造底层 AdamW | $5\times10^{-5}$ | $\beta=(0.9,0.95)$ | $\epsilon=10^{-8}$ | $10^{-4}$ | 由调用方设置 |

优化器在 FSDP2 对模型分片之前就已构造。若此时为全模型分配两份矩张量，各进程都要承担完整的存储开销。LeRobot 将分配推迟到参数首次获得梯度时，由 `_update` 创建计数器 `step`，并按参数的分片布局创建 `exp_avg` 和 `exp_avg_sq`。每次更新先递增该参数的计数，再按局部块计算（[praxis_adamw.py#L157](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L157)）。

| 步骤 | 本次计算 | 结果的精度与用途 |
|---|---|---|
| 1. 更新矩 | 将梯度与旧矩转换到 FP32，计算新矩 $m,v$ | 两个矩按参数自身的类型写回 |
| 2. 修正偏差 | 按该参数的 `step` 修正刚计算的两个矩 | 用 FP32 中间值求本次更新方向 $d_t$ |
| 3. 计算候选值 | 原权重先乘 $(1-\eta\rho)$，再减去 $\eta d_t$ | 候选值暂存为 FP32 |
| 4. 写回权重 | 仅对 bfloat16 参数执行随机舍入 | 将结果复制回原参数 |

> [!WARNING] 随机舍入的无偏性仅针对候选值
> 当 $\eta\rho$ 低于约 $3\times10^{-8}$ 时，FP32 中的 $1-\eta\rho$ 会舍入为 1。策略默认峰值学习率与衰减系数的乘积只有 $3\times10^{-10}$，因此计算候选值时这项衰减已经消失。后续随机舍入无法恢复该项，两个矩以低精度存储引入的误差也会传至下一步（[praxis_adamw.py#L115](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L115)）。

### 6.3 参数分片与舍入噪声

为使同一元素在改变分片方式后仍取得相同的舍入噪声，Praxis 用元素在全局张量中的展平索引定位随机数。设全局形状为 `[10,4]`，沿第 0 维分成 3 片，每片最多 $\lceil10/3\rceil=4$ 行。每行有 4 个元素，因此各片的展平起点等于全局起始行号乘以 4：

| 分片编号 | 局部形状 | 全局展平起点 | 对应的随机数切片 |
|---|---|---:|---|
| 0 | `[4,4]` | 0 | `[0:16]` |
| 1 | `[4,4]` | 16 | `[16:32]` |
| 2 | `[2,4]` | 32 | `[32:40]` |

随机数按全局索引分块生成，每块最多包含 `SR_BLOCK` 即 $2^{24}$ 个元素。设 $e$ 为第 $i$ 个参数中某元素的全局展平索引。在该参数的第 $t_i$ 次更新中，策略种子、参数更新次数、参数编号和全局块号共同确定该元素所在块的随机种子（[praxis_adamw.py#L177](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L177)）：

$$
\operatorname{derive\_seed}\left(\text{seed},t_i,i,
\left\lfloor e/2^{24}\right\rfloor\right).
$$

各进程先生成所在全局块的完整序列，再切取本地元素对应的区间。上例中第三片从长度为 40 的序列中取 `[32:40]`。重新分片后，全局索引为 35 的元素仍使用序列中索引为 35 的随机数。混合分片数据并行（HSDP）中同一分片的副本也获得相同噪声，代价是多个进程可能重复生成同一块的序列。

> [!NOTE] 分片布局与随机数的可重复性
> 局部展平函数 `_local_flat` 接受普通张量，也接受满足以下条件的 DTensor：恰有一个设备网格维度沿张量第 0 维分片，其余网格维度均为复制。相同分片的各副本具有相同的全局起点（[praxis_adamw.py#L52](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L52)）。
>
> 参数编号按参数组及组内参数的遍历顺序递增，本次没有梯度的参数也占一个编号，因此重排参数组会改变舍入噪声。窗口损失另用一组随机数，其种子还包含训练前向次数、进程编号（rank）和批内位置。即使舍入噪声相同，改变并行规模仍可能改变训练样本的随机扰动（[modeling_praxis.py#L918](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L918)）。

## 7. MolmoAct2 的分组裁剪与误差补偿

### 7.1 按组件限制梯度范数

全局裁剪时，一个组件的梯度过大也会使其他组件的梯度缩小。MolmoAct2 将训练器的 `grad_clip_norm` 设为 0，把策略的裁剪阈值传给 `group_grad_clip_norm`。优化器在 `step` 中对视觉、语言、连接器和动作专家各组有梯度的参数分别裁剪（[configuration_molmoact2.py#L490](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L490)，[configuration_molmoact2.py#L176](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L176)）。

设两组梯度的范数分别为 3 和 0.4，裁剪阈值为 1。逐组裁剪只缩小第一组，结果为 1 和 0.4。若改用全局裁剪，两组的范数都要除以 $\sqrt{3^2+0.4^2}$，第二组的范数随之降至约 0.132。训练器的 `grad_norm` 记录全局裁剪时的范数，无法反映优化器内部的分组裁剪。

> [!WARNING] 优化器内部跳过更新时的 EMA 计数
> 若任一组的梯度范数为无穷大或 NaN，各进程对异常标志做最大值归约，随后统一清空梯度并提前返回，历史矩和参数计数保持原值。优化器没有向训练器传递这次跳过的标志。若缩放器也未报告溢出，外层仍可能执行 EMA，因此训练器计数 $u$ 可能超过参数实际写回的次数（[configuration_molmoact2.py#L160](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L160)）。

### 7.2 用残差累积写回误差

MolmoAct2 对非 bfloat16 参数使用原生 AdamW，对有梯度的 bfloat16 参数则保留低精度矩，并额外维护与参数同形的 bfloat16 残差 $r$。每次更新先将上次残差加回权重，再施加权重衰减和 Adam 更新。记所得 FP32 临时值为 $x$，用 $Q_{\rm bf16}$ 表示向 bfloat16 的舍入，则本次写回的权重与残差分别为（[configuration_molmoact2.py#L123](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L123)）：

$$
x_t=(\theta_{t-1}+r_{t-1})(1-\eta\rho)-\eta d_t,\quad
\theta_t=Q_{\rm bf16}(x_t),\quad
r_t=Q_{\rm bf16}(x_t-\theta_t).
$$

仍以从 1 减去 $3\times10^{-6}$ 为例。若写回后权重仍为 1，残差约为 $-3\times10^{-6}$，下次更新便从略小于 1 的有效权重开始。连续同向的小位移可以借助残差逐步累积，累积精度则受残差自身的 bfloat16 表示间距限制。各组件的精度与可训练范围见 [[algorithms/training/adaptation|微调方法]]。

| 写回方式 | 保留微小位移的机制 | 显存与续训要求 |
|---|---|---|
| Praxis 随机舍入 | 按相邻数的距离分配概率，使写回值的期望等于候选值 | 分块生成噪声；重现舍入序列需保持种子、参数编号和更新计数一致 |
| MolmoAct2 误差补偿 | 显式记录本次写回误差，下一步先加回该误差 | 每个参与更新的 bfloat16 参数多存一份同形残差；续训时须随两个矩一同恢复 `compensation` |

> [!NOTE] 随机舍入与残差补偿的精度边界
> 两种机制在方差、显存与有效步长下界上各有取舍。对 $w=1$、步长 $-3\times 10^{-6}$，随机舍入无额外权重级状态且无偏，但单步标准差约 $1.08\times 10^{-4}$（步长的 36 倍），需跨步平均消噪；残差补偿无随机噪声但多存一份 `bf16` 残差，当 $|r_t|$ 进入 $[2^{-10},2^{-9})$ 时，其半间距达 $2^{-18}\approx 3.81\times 10^{-6}$，更小的恒定步长仍会停滞。

## 8. EMA 的衰减系数与历史权重

学习率和优化器决定本次参数位移，EMA 则在优化器更新后维护一套用于评估的平均权重。训练入口默认设置 `ema=None`。启用 EMA 后，记训练器判定第 $u$ 次更新成功时的实时权重为 $\theta_u$，平均权重为 $\bar\theta_u$。衰减系数 $d_u$ 决定上一次平均值的保留比例，新权重的贡献为 $1-d_u$：

$$
\bar\theta_u=d_u\bar\theta_{u-1}+(1-d_u)\theta_u.
$$

为避免最初几次更新长期受初始值支配，`EMA.step` 先递增 `num_updates`，再计算 $k=u-\texttt{update\_after\_step}$。当 $k\le1$ 时取 $d_u=0$，即直接复制实时权重。例如设 `update_after_step=2`，前 3 次均复制当前权重，第 4 次才按指定的衰减方式混合新旧权重（[ema.py#L151](../../../lerobot/src/lerobot/optim/ema.py#L151)）。

| 衰减方式 | $k>1$ 时的保留比例 | 默认值与约束 |
|---|---|---|
| 常数 `constant` | 固定为 $d$ | $d=0.999$（[ema.py#L92](../../../lerobot/src/lerobot/optim/ema.py#L92)） |
| 预热 `warmup` | 将 $1-(1+(k-1)/\texttt{inv\_gamma})^{-\texttt{power}}$ 限制在 `min_decay` 与 `max_decay` 之间 | `inv_gamma` 为 1，`power` 为 0.75，下限为 0，上限为 0.9999（[ema.py#L63](../../../lerobot/src/lerobot/optim/ema.py#L63)） |
| 幂函数 `power` | 按有效更新次数计算 $d_k=(1-1/k)^{\gamma+1}$ | $\sigma=\texttt{sigma\_rel}$ 默认为 0.1，要求 $0<\sigma\le1/\sqrt{12}$（[ema.py#L108](../../../lerobot/src/lerobot/optim/ema.py#L108)） |

常数衰减下，每经过一次更新，先前权重的贡献就乘以 $d$。稳态下，距今 $j$ 次更新的权重所占比例为 $(1-d)d^j$。取默认值 $d=0.999$，贡献的半衰期为 $\ln(0.5)/\ln(d)\approx693$ 次成功更新。若改取 $d=0.9$，从第一次更新起依次输入权重 2、4、8，平均值便依次为 2、2.2、2.78。

> [!NOTE] 常数衰减的等效平均窗口与短程滞后
> 稳态下常数衰减 $d$ 的平均滞后为 $d/(1-d)$，Kish 等效窗口为 $(1+d)/(1-d)$；默认 $d=0.999$ 时两者分别为 999 与 1,999 次更新，最近 1,000 次更新累计占约 63.2% 权重。若短程微调仅有 1,000 次更新，初始快照仍占 $0.999^{999}\approx 36.8\%$ 权重而拖慢跟随，这正是下文引入预热与幂函数衰减的原因。

预热衰减使平均值在训练初期更快地跟随实时权重。以默认参数为例，第 2 次有效更新时 $d\approx0.405$，新权重约占 59.5%；常数衰减取 0.999 时，新权重只占 0.1%。随着更新次数增加，预热衰减逐渐提高历史平均值的占比，直至达到配置的上限。

幂函数衰减沿用 [EDM2](https://arxiv.org/abs/2312.02696) 的加权方式。给定 $\sigma$，取系数为 $(1,7,16-\sigma^{-2},12-\sigma^{-2})$ 的三次多项式各根中最大的实部作为 $\gamma$。从第 $j+1$ 次到第 $k$ 次的保留比例连乘时，相邻因子的分子分母依次约去，得到 $(j/k)^{\gamma+1}$。因此，只要 $j/k$ 相同，历史平均值的保留比例就相同，有效平均区间会随训练历史增长。

> [!NOTE] 平均权重的保存范围
> EMA 在模型经训练引擎准备完毕后建立，仅跟踪此时 `requires_grad=True` 的命名参数。平均值以 FP32 保存，分片布局与对应参数一致。冻结参数、普通缓冲区和随后加入的参数需按模型自身的保存方式恢复。优化器、调度器和 EMA 状态的恢复流程见 [[architecture/training/checkpoints|检查点与续训]]。

## 9. 更新诊断与评估对照

若某个权重在相邻两次同步后取值相同，可先比较训练器的成功更新次数 $u$ 与该参数的更新次数 $t_i$。若 $u$ 未增加，先检查缩放器的溢出记录。若 $u$ 增加而 $t_i$ 保持原值，应检查参数是否获得梯度，以及优化器是否提前返回。若两者均增加，再核对该组更新时的学习率，并比较 FP32 候选值与写回值，区分零学习率冻结和低精度舍入。

比较策略表现时，还需同时确定评估所用的权重与计算精度。启用 EMA 后，训练中的留出集损失与环境成功率可能分别来自两套权重。独立评估则由加载的检查点和策略配置共同决定，下表列出各入口在 LeRobot 0.7.2 中的选择。

> [!NOTE] 训练期评估的权重切换边界
> 启用 EMA 后，优化器只更新实时权重，EMA 在每次成功更新后以 FP32 副本单独递推。因此训练中的留出集损失沿用实时权重，而环境闭环评估时临时拷入 EMA 权重、结束后恢复实时权重，不影响后续梯度与优化器状态；两项指标分歧时应先区分所用权重。

| 入口 | 评估或发布的权重 | 精度设置或发布位置 |
|---|---|---|
| 训练中的留出集前向 | 实时权重 | 使用 `accelerator.autocast()`（[lerobot_train.py#L903](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L903)） |
| 训练中的环境评估 | 临时换入 EMA 权重，评估结束后恢复实时权重（[lerobot_train.py#L962](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L962)） | 使用 `accelerator.autocast()`（[lerobot_train.py#L966](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L966)） |
| 独立评估 | 从指定的模型目录载入权重 | 由 `cfg.policy.use_amp` 决定是否启用 `torch.autocast`（[lerobot_eval.py#L936](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L936)） |
| 训练结束后发布 | 同时发布 EMA 权重和实时权重 | `main` 保存 EMA 权重，`live` 保存实时权重（[train_utils.py#L734](../../../lerobot/src/lerobot/common/train_utils.py#L734)） |

> [!NOTE] 模型内部的精度设置
> 评估入口的自动混合精度设置只规定外层计算环境，模型内部还可为特定算子选择精度。例如 Praxis 的权重可以存为 bfloat16，计算窗口损失时却会关闭外层自动混合精度，使路由计算保持 FP32，反向传播也采用相应的数值设置（[modeling_praxis.py#L911](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L911)）。

要测量 EMA 对闭环行为的影响，可选取同一个检查点，固定策略处理器、任务、环境随机种子与评估精度，分别加载 `pretrained_model/` 和 `pretrained_model_ema/`，比较两组的闭环成功率。若还需考察预测误差，可对两套权重使用同一留出集分别计算任务损失，从而将权重平滑的影响与评估指标的差异分开。
