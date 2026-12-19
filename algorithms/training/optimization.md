# 从损失到权重：学习率、混合精度、随机舍入与 EMA
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|方法卷]] · [[algorithms/training/adaptation|下一章：冻结与适配]]

假设一个权重当前为 1，优化器准备把它调小 $3\times10^{-6}$。若权重存储为 bfloat16，按最近值舍入后它还会是 1。再看一组梯度：若把损失放大 65,536 倍，原来正常的数值可能溢出，整个更新被跳过。两种情况下权重看起来都没动，但一次发生在写回，另一次发生在更新之前。提高损失缩放比例只会作用于其中一条路径。

本文沿 [`update_policy`](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L217) 研究一次更新，从可训练参数的选择走到权重写回，再看哪些权重参与评估。模型如何组织输入和计算任务损失，见 [[architecture/training|训练主循环]]；哪些对象必须一起恢复，见 [[architecture/checkpoints|检查点与续训]]。

## 给每一个“步”标上单位

用 $s$ 表示已经消费的微批数，$K$ 是每次累积的批数，$u$ 是训练器判定成功的优化器更新数，$t_i$ 是第 $i$ 个参数实际参加更新的次数。从空梯度开始连续训练，若同步时缩放器总共跳过 $q$ 次更新，则有

$$
u=\lfloor s/K\rfloor-q,\qquad t_i\leq u.
$$

例如每进程 8 条样本，4 个进程，$K=3$，第 6 批溢出。到第 12 批，名义消费 384 条，成功更新 3 次。若一个条件专家只有两次带梯度参与，按参数独立记步的优化器对它做第二次偏差修正。若 `grad` 是全零张量，优化器仍可能更新历史矩；若 `grad is None`，Praxis AdamW 则跳过该参数。

下面是训练器对状态的操作顺序，省略计时和日志。`prepared` 指通过 `accelerator.prepare` 的对象；累积中间步由该包装器保留梯度。

```text
每个微批：
    在累积上下文和自动精度范围内计算局部标量损失
    backward(loss)                 # 累积缩放及 fp16 损失缩放由引擎处理
    若到同步点且裁剪阈值为正：按全局范数裁剪
    prepared_optimizer.step()
    prepared_optimizer.zero_grad()
    skipped ← 同步点 且 本次溢出跳过
    若有调度器：调度器前进一步
    若到同步点且未跳过：
        若模型有 update：更新模型自己的状态
        若启用 EMA：将本次参数混入平均值
```

[`step_scheduler_with_optimizer=False`](../../../lerobot/src/lerobot/configs/accelerator.py#L413)让脚本自己安排调度。用 $\lambda(s)$ 表示学习率倍率，令新训练开始时的倍率为 $\lambda(0)$。第 3 个微批结束时第一次可能执行的更新使用 $\lambda(2)$，随后调度器切到 $\lambda(3)$。[日志读取的是切换之后第 0 组的学习率](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L283)，再按日志窗口平均。用日志曲线重演一次参数更新时，要把窗口、组号和这个一步差都还原出来。

## 优化器看到的是怎样一组参数

[`TrainPipelineConfig.validate`](../../../lerobot/src/lerobot/configs/train.py#L368)默认在新训练时采用训练对象提供的优化器和调度器预设。此时改顶层 `optimizer` 字段，可能在校验中被预设替换。续训沿用恢复出来的配置；显式关闭 `use_policy_training_preset` 时，两份配置都要给齐。还有一个更深的差别：[工厂](../../../lerobot/src/lerobot/optim/factory.py#L41)随之从 `policy.get_optim_params()` 切换为 `policy.parameters()`。这会同时改变参数分组。

| 参数入口 | 如何交给优化器 | 调整时最容易忽略的量 |
|---|---|---|
| 普通参数序列 | 共享基础学习率、衰减和矩配置 | 只有被优化器持有且满足更新条件的参数才会变化 |
| 带 `params` 的组列表 | 每组可覆盖学习率或权重衰减 | 调度器可以按组序号选不同曲线 |
| 参数名到参数的字典 | XVLA 根据名字决定组别 | 改名、冻结或空组会改变组成员和第 0 组含义 |
| 组件名到参数序列的字典 | `MultiAdamConfig` 返回多个独立优化器 | 更新频率与损失由使用方分别控制 |

[ACT](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L75)先分出其他参数与 `model.backbone`，后者指定 `optimizer_lr_backbone`。两者[默认都是 $10^{-5}$](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L125)，使用 AdamW、衰减 $10^{-4}$，调度器预设为 `None`。这解释了为什么预设路径可以保持恒定学习率，而关闭预设后只填一个 AdamW 配置会被校验拦截。

[`MultiAdamConfig`](../../../lerobot/src/lerobot/optim/optimizers.py#L270)按组件构造多个 Adam，组内未指定 `eps` 时取 $10^{-5}$。离线 `update_policy` 直接操作单个优化器的 `step`、`zero_grad` 和 `param_groups`，分片校验也明确拒绝多优化器。要看真正分开更新的例子，可以读 [SAC 自己的优化器工厂](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L463)和[各损失的更新分支](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L224)。高斯策略的[预设说明](../../../lerobot/src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py#L181)也注明了这条独立路径。

## 梯度、动量和权重衰减怎样合成一次更新

考虑每个进程局部批量相同、损失取样本均值的情形。$P$ 个进程各累积 $K$ 批，记每批的局部标量为 $L_{r,j}$，则同步后的梯度和裁剪结果可写为

$$
g=\frac1{PK}\sum_{r=1}^{P}\sum_{j=1}^{K}\nabla_\theta L_{r,j},
\qquad
\tilde g=g\min\left(1,\frac{c}{\lVert g\rVert_2+\epsilon_c}\right).
$$

上式第二项只针对阈值 $c>0$，$\epsilon_c$ 表示数值保护。脚本在同步点调用[全参数裁剪](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L265)，其余时候跳过。先裁剪单批会改变优化目标：两个等大微批只含一个标量梯度，值为 10 与 $-2$，先平均得 4，再按阈值 1 裁剪得 1；各自先裁剪到 1 与 $-1$ 再平均就成了 0。

[`SGDConfig`、`AdamConfig`、`AdamWConfig`](../../../lerobot/src/lerobot/optim/optimizers.py#L91)构造前都删去 `grad_clip_norm`，因为裁剪已经由训练器管理。三者配置类的基础学习率均为 $10^{-3}$，裁剪阈值均为 10；实际策略预设经常会覆盖它们。SGD 默认动量为零，此时无衰减的更新为 $\theta\leftarrow\theta-\eta\tilde g$。带动量时，过去的方向也会参与当前位移。

对 [Adam](https://arxiv.org/abs/1412.6980)，先考虑无衰减、从零矩开始的一个参数。令 $h_t$ 为进入矩估计的梯度，逐元素计算

$$
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)h_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)h_t^2,\\
\hat m_t&=m_t/(1-\beta_1^t),\qquad
\hat v_t=v_t/(1-\beta_2^t),\\
d_t&=\hat m_t/(\sqrt{\hat v_t}+\epsilon).
\end{aligned}
$$

若 $h_t$ 恒为 $h$，几何级数给出 $m_t=(1-\beta_1^t)h$，因此第一次修正后就能恢复 $h$；二阶矩同理。两项修正使用的 $t$ 必须与这个参数积累历史的次数匹配。初始 $\tilde g=0.2$，$\beta_1=0.9,\beta_2=0.999$ 时，$m_1=0.02,v_1=0.00004$，修正后 $d_1\approx1$。所以把损失乘十，在 Adam 的第一次更新中未必把位移也乘十；裁剪阈值、$\epsilon$、过去的矩和不同分量的比例都会改变结果。

[AdamW](https://arxiv.org/abs/1711.05101)把权重衰减从矩估计里分离。用 $\rho$ 表示衰减，$\eta$ 表示当前组的学习率，常见耦合方式将 $h_t=\tilde g_t+\rho\theta_{t-1}$ 送入上式；AdamW 使用 $h_t=\tilde g_t$，再计算

$$
\theta_t=(1-\eta\rho)\theta_{t-1}-\eta d_t.
$$

设首次更新有显式零梯度，$\theta_0=2,\rho=0.1,\eta=0.01$。耦合方式把 0.2 送入矩，得到约 1.99；解耦方式矩仍为零，权重变成 1.998。这个算例还说明“小学习率组”在解耦衰减下会自然获得更小的每步收缩量。

### XVLA：十倍学习率差可能对应百倍收缩差

[XVLA 返回带名称的可训练参数](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L338)，[`XVLAAdamWConfig.build`](../../../lerobot/src/lerobot/optim/optimizers.py#L188)依次匹配小写名称中的 `vlm`、`soft_prompt`，剩余项进入 `other`。VLM 的学习率和衰减各乘 0.1，所以非零衰减时 $\eta\rho$ 只有普通组的 1%。[策略默认](../../../lerobot/src/lerobot/policies/xvla/configuration_xvla.py#L142)衰减是 0，学习率 $10^{-4}$，两个矩的系数为 $(0.9,0.99)$。

软提示组先使用 `soft_prompt_lr_scale`，若 `soft_prompt_warmup_lr_scale` 非空，后者直接替代前者作为该组初始倍率。[预设调度器](../../../lerobot/src/lerobot/policies/xvla/configuration_xvla.py#L249)对所有组共享同一个余弦倍率。若设两者分别为 1 和 0.1，软提示组与普通组的非零学习率之比会持续为 0.1。要逐渐从 0.1 过渡到 1，需要一条随时间改变组间比例的曲线。空参数组会被滤掉；冻结 VLM 后，日志中的第 0 组也可能随之变化。

## 阅读学习率曲线：看起点、相位和分母

下面用 $T$ 表示传给调度器的 `cfg.steps`，$s$ 为从 0 开始的微批位置，$W$ 为预热长度。参数组 $i$ 的学习率是 $\eta_i(s)=\eta_{i,0}\lambda_i(s)$。注意 $\lambda(T)$ 是最后一轮调整之后的倍率，最后一次更新能用到的至多是 $\lambda(T-1)$。

### 线性预热、余弦退火与带下限的余弦衰减

[`constant_with_warmup`](../../../lerobot/src/lerobot/optim/schedulers.py#L87) 在 $s<W$ 时取 $s/W$，以后为 1，$W=0$ 时从 1 开始。[LingBot-VA](../../../lerobot/src/lerobot/policies/lingbot_va/configuration_lingbot_va.py#L167)选用这条曲线。用于 [EVO1](../../../lerobot/src/lerobot/policies/evo1/configuration_evo1.py#L251) 的 [`cosine_annealing_with_warmup`](../../../lerobot/src/lerobot/optim/schedulers.py#L109)也从零预热，随后用整个剩余区间退火：

$$
\lambda(s)=\frac{1+\cos(\pi(s-W)/\max(1,T-W))}{2},\quad W\le s\le T.
$$

当 $T=12,W=3,K=3$ 时，四次更新机会使用的是 $s=2,5,8,11$，倍率约为 $0.667,0.883,0.413,0.030$。若第 6 批溢出，第二个倍率会被越过；第 9 批仍使用 $s=8$ 的倍率。

π0、XVLA 和 Praxis 等采用 [`cosine_decay_with_warmup`](../../../lerobot/src/lerobot/optim/schedulers.py#L131)。设原衰减总长度为 $D_0$，原预热长度 $W_0$，$a=\texttt{decay\_lr}/\texttt{peak\_lr}$。在正常的正长度配置下，代码先令 $D=\min(T,D_0)$；若 $T<D_0$，还把 $W$ 缩成 $\lfloor W_0 T/D_0\rfloor$，否则 $W=W_0$。将源码里的预热代数式展开得到

$$
\lambda(s)=
\begin{cases}
(s+1)/(W+1), & 0\le s<W,\\
a+(1-a)\dfrac{1+\cos(\pi\min(s,D)/D)}{2}, & s\ge W.
\end{cases}
$$

这里余弦使用绝对位置 $s$。若 $T=10,D_0=20,W_0=4,a=0.1$，实际 $W=2,D=10$，前两项为 $1/3,2/3$，第三项直接是 $0.1+0.9(1+\cos(0.2\pi))/2\approx0.914$。它在切换处没有强制经过 1。若 $W$ 缩成 0，直接进入余弦分支。`peak_lr` 在这段函数中只参与倍率之比，只有当组的基础学习率等于 `peak_lr` 时，尾部绝对值才等于 `decay_lr`。

### LaWAM 与 MolmoAct2：余弦时间从预热结束算起

有两种调度器直接注册在策略目录里。两者都保留配置指定的结束位置 $D$，短实验也沿用原曲线。设 $0<W<D$，预热之后都按 $\lambda=a+(1-a)(1+\cos(\pi p))/2$ 衰减，差异在于位置编号。

- [LaWAM](../../../lerobot/src/lerobot/policies/lawam/configuration_lawam.py#L31) 丢弃传入的 `num_training_steps`，先用 $s/W$，从 $s=W$ 起把 $(s-W)/(D-W)$ 限制到 $[0,1]$ 得到 $p$。默认[预热 1,500 步，结束于 25,000 步](../../../lerobot/src/lerobot/policies/lawam/configuration_lawam.py#L165)，基础学习率 $10^{-4}$，下限 $5\times10^{-7}$。
- [MolmoAct2](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L250) 取 $z=s+1$，以适配参考训练器先加计数再求倍率的顺序。$z<W$ 用 $z/W$，$W\le z<D$ 用 $p=(z-W)/(D-W)$，此后保持 $a$。代码还把预热长度限制在 $D$ 之内。[默认配置](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L374)为 $W=200,D=24000,a=0.1$，即使只运行 3,000 批，曲线也只走到原来的第 3,000 批附近。

把前面的小算例统一成 $W=2,D=10,a=0.1$，在 $s=0,1,2$，LaWAM 给出 `[0,0.5,1]`，MolmoAct2 约为 `[0.5,1,0.966]`，共享的 π0 曲线约为 `[0.333,0.667,0.914]`。即使三份训练配置写着相同的预热长度、衰减长度和学习率，第一次真正改变权重的更新也可能错开。

### VQ-BeT：模型换阶段时，倍率突然回到零

[`VQBeTSchedulerConfig`](../../../lerobot/src/lerobot/optim/schedulers.py#L64)在前 $V=\texttt{num\_vqvae\_training\_steps}$ 个微批保持倍率 1。之后设 $z=s-V$，先按 $z/W$ 预热，再取

$$
\lambda(s)=\max\left(0,\frac{1+\cos(2\pi c\,(z-W)/\max(1,T-W))}{2}\right),
$$

其中 `num_cycles` 默认 $c=0.5$。当 $W>0$，第一个后续位置 $s=V$ 的倍率为 0。分母仍是 $T-W$；假设 $T=100,V=20,W=10$，走到 $s=100$，余弦进度只有 $70/90$，倍率约为 0.117。

这里还有一个独立状态。[模型选择阶段](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L165)看 `discretized`，而[离散化函数](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L476)每次调用就递增 `optimized_steps`，达到阈值后冻结码本。累积、溢出都可能使这个计数多于实际更新数，且该分支没有 `self.training` 条件，在第一阶段进行留出验证也会触发。`discretized` [注册为缓冲区，`optimized_steps` 则是普通整数](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L783)。若在离散化结束前中断，恢复模型时应特别核对阶段进度和已恢复的学习率位置。算法背景见 [[algorithms/imitation/vqbet|VQ-BeT]]。

### FLUX 3 Action：新头与主干的两个起点

[`frozen_warmup_constant`](../../../lerobot/src/lerobot/optim/schedulers.py#L197)把第 0 组当主干，余下各组当头部。设冻结长度为 $F$，主干与头部预热长度为 $W_b,W_h$。只要 $F$ 或 $W_b$ 为正，主干在 $s\le F$ 时取零；之后使用 $\min(1,(s-F)/W_b)$。头部从 $\min(1,(s+1)/(W_h+1))$ 起步。对应预热长度为零时，越过冻结判断后直接取 1。

若启用线性衰减，主干按 $s-F$、头部按 $s$ 分别计算 $\max(0,1-\text{进度步数}/D)$。末尾冷却另按全局位置算倍率。预热、衰减、冷却三项相乘，可以重叠。比如 $F=2,W_b=2,W_h=1$，关闭另两项，位置 0 到 4 的主干倍率是 `[0,0,0,0.5,1]`，头部是 `[0.5,1,1,1,1]`。这段冻结通过零学习率实现，仍可能累积梯度和矩。

要区分调度器类的默认值与[策略实际预设](../../../lerobot/src/lerobot/policies/flux3/configuration_flux3.py#L167)。后者把这些阶段长度都设成 0，主干基础率 $10^{-4}$，头部默认 5 倍。[参数组装配](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L224)只在头部集合非空时才追加第二组。若关闭策略预设并把所有参数放到同一组，调度器只会应用主干曲线。

### 预热、稳定、衰减与外部调度器

[`warmup_stable_decay`](../../../lerobot/src/lerobot/optim/schedulers.py#L275)接收预热、稳定、衰减三段长度，稳定长度留空时用 $T-W-D$。预热和衰减分别可以选 `linear`、`cosine`、`1-sqrt`。以局部进度 $p$ 为例，平方根预热取 $1-\sqrt{1-p}$，衰减取 $1-\sqrt p$。阶段函数 $f$ 再映射为 $m+(1-m)f$，$m$ 是 `min_lr_ratio`，阶段结束后保持 $m$。若 $T<W+D$，自动推导的稳定长度为负，切到衰减时可能已经有一段进度；该类没有上一种余弦衰减的自动缩短逻辑。

[Cosmos3 的配置](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L540)显式指定稳定长度 0，衰减长度是目标结束位置减去预热长度，选择线性衰减。默认预热 500，目标结束位置 16,000，所以实际衰减跨 15,500 个微批。另一个 [`diffuser`](../../../lerobot/src/lerobot/optim/schedulers.py#L51) 配置将名字、预热和总步数交给 `get_scheduler`，用于如 [Diffusion Policy 的学习率预设](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L224)。这条曲线决定优化器的学习率；生成动作时的去噪时间表另见 [[algorithms/imitation/diffusion|扩散策略]]。

## 混合精度要分开看算子、梯度和权重

[`AcceleratorConfig`](../../../lerobot/src/lerobot/configs/accelerator.py#L335)接受 `no`、`bf16` 和 `fp16`。单进程和 DDP 使用引擎的自动混合精度；分片路径还要看 [FSDP2 的 `MixedPrecisionPolicyConfig`](../../../lerobot/src/lerobot/configs/accelerator.py#L45)。`param_dtype` 决定收集后的参数类型，`reduce_dtype` 对应梯度归约，`output_dtype` 对应单元输出，`cast_forward_inputs` 控制浮点输入转换。保留默认配置时交给引擎推导；显式替换且开启混合精度时必须给出 `param_dtype`。任何一个相关字段要求 float16 时，顶层也要求 `fp16` 以启用损失缩放。

fp16 的主要风险之一是小梯度下溢。令缩放值为 $S_g$，反传 $S_gL$ 会产生 $S_gg$，更新前再除以同一个因子。这样小梯度在反传中更容易保留；若发生溢出，就要跳过本次更新并降低比例。假设原梯度范数为 0.25，裁剪阈值 1，缩放值 65,536。缩放后的范数是 16,384，若此时先裁剪，再还原，结果约为 $1.53\times10^{-5}$；正确顺序会保留 0.25。因此脚本使用引擎的裁剪入口，[现有跨精度对照](../../../lerobot/tests/distributed/test_multigpu_training.py#L770)也专门比较还原后的范数。

[`GradScalerConfig`](../../../lerobot/src/lerobot/configs/accelerator.py#L204)默认 `init_scale=65536`、回退因子 0.5、增长因子 2、增长间隔 2,000。连续两次溢出可把比例降到 16,384。跳过时，脚本仍推进调度器，却会跳过模型的 `update()`、EMA 和无穷大或 NaN 的范数记录。若某个窗口没有记录到有效范数，先查裁剪是否开启、窗口是否经过同步点，再看 `grad_scale`。CPU 配置请求 fp16 会在[训练校验](../../../lerobot/src/lerobot/configs/train.py#L434)被拒绝。

`mixed_precision` 也不能单独描述模型内部数值。例如 [Praxis 计算窗口损失](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L911)时主动关掉外层 autocast，保留路由的 FP32 运算，并为反传设置相应的数值环境。策略权重本身可以是 bfloat16。复核评估精度时还要区分入口：[训练中的环境评估](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L966)用 `accelerator.autocast()`，[独立评估](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L936)则按 `cfg.policy.use_amp` 选择是否进入 `torch.autocast`。两条路径都要再看具体模型内部的精度设置。

## Praxis AdamW：一次微小更新如何留在 bfloat16 中

本地 [Praxis AdamW](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L15)沿用 Praxis 微调实现的随机舍入。[策略预设](../../../lerobot/src/lerobot/policies/praxis/configuration_praxis.py#L181)采用学习率 $3\times10^{-6}$、$\beta=(0.9,0.95)$、$\epsilon=10^{-8}$、权重衰减 $10^{-4}$、裁剪阈值 1；[参数传递](../../../lerobot/src/lerobot/policies/praxis/configuration_praxis.py#L360)还使用策略自身的 `seed`。直接构造[底层 AdamW 类](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L126)时，学习率形参的默认值却是 $5\times10^{-5}$。

### 从一个标量算出舍入概率

bfloat16 在 $[1,2)$ 的间距是 $2^{-7}$，在 $[0.5,1)$ 的间距是 $2^{-8}$。从 1 向下走 $3\times10^{-6}$，两侧可表示的数是 $a=1-2^{-8}$ 和 $b=1$。若每次都舍入到最近值，写回的仍是 1。对 $a\le x\le b$，随机变量 $Q(x)$ 取值为

$$
\Pr(Q(x)=a)=\frac{b-x}{b-a},\qquad
\Pr(Q(x)=b)=\frac{x-a}{b-a}.
$$

代入便有 $\mathbb E[Q(x)]=x$，方差为 $(x-a)(b-x)$。忽略构造候选值时的 FP32 舍入，例子中向下走一格的概率约为 $3\times10^{-6}\times256=0.000768$。若有一百万个同样的候选值，预计约 768 个向下移动一格。单个权重在某次更新后保持原值很常见；期望保持针对的是送入舍入函数的候选值。

[`round_stochastic_`](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L84)用位操作实现这条规则。把 FP32 位模式看成整数，低 16 位为 $l$，加上 $[0,2^{16})$ 内均匀整数，再清掉低 16 位。发生进位的概率是 $l/2^{16}$，进位使幅值向远离零的相邻数移动。函数最后还原 NaN 标记。这里处理的是浮点数的低位；直接在数值域加固定幅度的均匀噪声会忽略指数不同带来的格距变化。

### 看一次参数更新的完整数据流

[`_update`](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L157)首次见到有梯度的参数才创建 `step`、`exp_avg` 和 `exp_avg_sq`。这处本地改动很重要：优化器建立早于 FSDP2 分片，若在构造时就分配两份整模型矩，就会失去分片后的内存收益。随后针对每个局部块：

1. 把梯度和旧矩提升到 FP32，计算新的 $m,v$。矩按参数自身的类型写回；本次方向仍使用刚算出的 FP32 中间值。
2. 用该参数自己的 `step` 做偏差修正，先乘 $(1-\eta\rho)$，再减去修正后的梯度方向。
3. 仅对 bfloat16 参数执行上述随机舍入；最后复制回参数。由此可见平均意义下保留的是本次参数写回，矩的低精度存储误差仍会传到下一步。

还有一个比 bfloat16 格距更早发生的舍入。[源码指出](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L115)当 $\eta\rho$ 低于约 $3\times10^{-8}$ 时，FP32 中的 $1-\eta\rho$ 会舍入成 1。默认峰值对应的积只有 $3\times10^{-10}$，这条乘法里的衰减在该精度下消失。后面的随机舍入无法恢复一个在候选值形成前已经消失的项。

### 分片改变后，怎样给同一个元素同一份噪声

[`_local_flat`](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L52)只接受普通张量，或恰有一个网格维沿张量第 0 维分片、其余维复制的 DTensor。设全局形状 `[10,4]`，三个分片按每片最多 $\lceil10/3\rceil=4$ 行分配，本地行数依次为 4、4、2，扁平起点为 0、16、32。HSDP 中同一片的副本具有相同起点。

[分块生成噪声](../../../lerobot/src/lerobot/optim/praxis_adamw.py#L177)按全局位置而非进程编号确定。块上限 `SR_BLOCK` 为 $2^{24}$ 个元素，第 $i$ 个参数的第 $t_i$ 次更新，元素 $e$ 所在块的种子由以下四个量推导：

$$
\operatorname{derive\_seed}\left(\text{seed},t_i,i,
\left\lfloor e/2^{24}\right\rfloor\right).
$$

各进程生成所在全局块的序列，再切取覆盖本地元素的区间。上例中第三片取完整 40 元素序列的 `[32:40]`。这样重新切片时，元素 35 仍取序列中的第 35 号位置。代价是同一块可能由多个进程重复生成。参数编号按组内遍历顺序递增，连本次没有梯度的参数也占位置；重排组会改变后续编号。另一个独立随机源是 [Praxis 窗口损失](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L918)，种子包含训练前向次数、rank 和批内位置。即使舍入噪声保持一致，改并行规模仍可能改变训练样本的随机扰动。

## MolmoAct2：把上一次没写进去的位移带到下一步

[MolmoAct2 的优化器预设](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L490)把公共的 `grad_clip_norm` 设为 0，把策略设置的阈值传入 `group_grad_clip_norm`。它在[自己的 `step` 中](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L176)逐组裁剪有梯度的参数，视觉、语言、连接器、动作专家因而能各自限制范数。若两组的梯度范数是 3 和 0.4，阈值为 1，逐组裁剪后是 1 和 0.4；全局裁剪会让第二组也缩小到约 0.132。公共训练器的 `grad_norm` 没有覆盖这次组内裁剪。

若任一组范数非有限，[各进程用最大值归约异常标记](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L160)，清空梯度并提前返回，矩和参数计数保持原位。这个内部返回没有把跳过标志传给训练器。在没有缩放器报告溢出的路径上，外层可能仍执行 EMA，因而本章开头的 $u$ 与真实参数写回次数还会产生差距。

其余更新按参数类型分流。非 bfloat16 参数沿用原生 AdamW；对有梯度的 bfloat16 参数，[补偿分支](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L123)保留低精度矩，并额外维护同形的 bfloat16 残差 $r$。把应用衰减和 Adam 方向的 FP32 临时结果记为 $x$，简写为

$$
x_t=(\theta_{t-1}+r_{t-1})(1-\eta\rho)-\eta d_t,\quad
\theta_t=Q_{\rm bf16}(x_t),\quad
r_t=Q_{\rm bf16}(x_t-\theta_t).
$$

如从 1 减去 $3\times10^{-6}$，参数仍是 1 时，残差约为 $-3\times10^{-6}$，下次先把它加回来。Praxis 通过概率保留候选值的期望；这里通过额外状态积累舍入误差，残差自身也受存储精度约束。两种实现都保留了低精度权重，但对随机性、显存和检查点的要求不同。若要精确恢复该优化器，应把 `compensation` 与两个矩一同保留。模型各组件的精度和可训练范围见 [[algorithms/training/adaptation|微调方法]]。

## EMA：推理时选择哪一段训练历史

EMA 在优化器之后维护一套可训练参数的平均值。设成功更新后的实时权重为 $\theta_u$，平均值为 $\bar\theta_u$，则

$$
\bar\theta_u=d_u\bar\theta_{u-1}+(1-d_u)\theta_u.
$$

[`EMA.step`](../../../lerobot/src/lerobot/optim/ema.py#L151)先递增 `num_updates`，再令 $k=u-\texttt{update\_after\_step}$。$k\le1$ 时取 $d_u=0$，等价于直接复制。若 `update_after_step=2`，前 3 次都复制，第 4 次才真正混合。平均对象在准备后的模型上建立，只追踪当时 `requires_grad=True` 的命名参数，保留 FP32 和对应的分片布局。冻结参数、普通缓冲区和后续才加入的参数需要另查它们自己的保存方式。

三种衰减对早期权重的记忆不同：

- [常数 `constant`](../../../lerobot/src/lerobot/optim/ema.py#L92) 默认 $d=0.999$，稳态下距今 $j$ 步的贡献为 $(1-d)d^j$，半衰期 $\ln(0.5)/\ln(d)\approx693$ 次成功更新。若 $d=0.9$，起始三次权重为 2、4、8，则平均值依次为 2、2.2、2.78。
- [预热 `warmup`](../../../lerobot/src/lerobot/optim/ema.py#L63) 使用 $1-(1+(k-1)/\texttt{inv\_gamma})^{-\texttt{power}}$，再夹在 `min_decay` 与 `max_decay` 之间。默认参数为 1、0.75、0、0.9999。第 2 次就有 $d\approx0.405$，对快速变化的早期权重比常数 0.999 更敏感。
- [幂函数 `power`](../../../lerobot/src/lerobot/optim/ema.py#L108) 沿用 [EDM2](https://arxiv.org/abs/2312.02696) 的平均轮廓，$d_k=(1-1/k)^{\gamma+1}$。令 $\sigma=\texttt{sigma\_rel}$，代码求系数为 $(1,7,16-\sigma^{-2},12-\sigma^{-2})$ 的三次多项式各根，取最大实部为 $\gamma$。从 $j+1$ 到 $k$ 的连续保留倍率相乘，恰好约去中间项，得到 $(j/k)^{\gamma+1}$。记忆跨度会随训练历史增长。配置限制 $0<\sigma\le1/\sqrt{12}$，默认 0.1。

训练入口默认 `ema=None`。启用后，[留出集前向](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L903)仍使用实时权重，[环境评估](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L962)则临时交换成平均权重。训练完成时，[发布逻辑](../../../lerobot/src/lerobot/common/train_utils.py#L734)将 EMA 放在 `main`，实时权重放在 `live`。要判断平滑是否改善行为，可在同一个检查点上固定策略处理器、任务和环境随机种子，分别评估 `pretrained_model/` 与 `pretrained_model_ema/`。若差异来自训练任务损失与闭环成功率的口径，单独比较两条训练曲线很难把它分离出来。
