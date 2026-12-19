# 从采样概率到梯度：一帧演示究竟占多大权重
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|方法卷]] · [[algorithms/training/normalization|下一章：统计与归一化]]

两条轨迹分别有 100 帧和 10 帧。若每条各抽一次，再从中均匀选帧，短轨迹的每帧比长轨迹的每帧容易出现十倍。若把 110 帧打乱，每帧机会相同，长轨迹却贡献约 91% 的锚点。若每个锚点还要监督未来 50 步动作，末端那几帧又可能在几十个不同的窗口里反复出现。

训练数据的统计单位至少有三种：**锚点、动作目标、损失项**。把它们放在同一个式子里，可以解释调大动作块、修改采样池、启用逐样本加权分别改变了什么。

设 $i$ 为数据集全局帧号，$p_i$ 是抽到锚点 $i$ 的概率，$w_i$ 为送入训练的样本权重。令 $m_{ij}$ 表示时间窗位置 $j$ 有效，$D$ 为动作维度。对先在每个样本内归约、再对样本求均值的目标，理想化地写成

$$
\ell_i(\theta)=
\frac{\sum_{j,d}m_{ij}\,\ell_{ijd}(\theta)}
{\max(1,D\sum_j m_{ij})},
\qquad
J(\theta)=\sum_i p_i w_i\ell_i(\theta).
$$

这里 $m=1$ 表示有效，代码里恰好是 `~pad.time.action`。若流式池的可选集合随步骤变化，$p_i$ 还要带上当前状态。若模型先对整个批次的有效元素归约，分母也要改成全批有效元素数。下面逐层把数学对象对应到实现。

## 先枚举哪些时刻有资格成为锚点

设轨迹 $e$ 的绝对区间为 $[a_e,b_e)$，长度 $L_e=b_e-a_e$。策略要求跳过开头 $f$ 帧、末尾 $l$ 帧。对选中轨迹，合法起点集合与大小为

$$
\mathcal A_e=\{i:a_e+f\le i<b_e-l\},\qquad
n_e=\max(0,L_e-f-l),\qquad N=\sum_e n_e.
$$

[EpisodeAwareSampler](../../../lerobot/src/lerobot/datasets/sampler.py#L68) 检查截去的数量非负、两列边界等长，以布尔数组筛出入选轨迹。空掉的轨迹告警后跳过；若一帧也不剩则报错。训练脚本在[所有 map-style 训练数据上构造这个采样器](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L345)，从当前训练对象的配置读取 `drop_n_first_frames` 和 `drop_n_last_frames`，缺省为 0。外层 DataLoader 关闭自身 shuffle，由采样器打乱。

### 从累计长度恢复绝对与相对行号

只保留起始行 $s_e=a_e+f$ 和累计长度 $C_e=\sum_{k\le e}n_k$。给定打乱前的逻辑编号 $u\in[0,N)$，用二分查找第一个使 $C_e>u$ 的轨迹，设 $C_{-1}=0$：

$$
i=s_e+(u-C_{e-1}).
$$

例如原区间为 `[0,5)`、`[5,12)`、`[12,21)`，只选第一、三条；$f=1,l=2$。合法的绝对行是 `[1,2]` 和 `[13,14,15,16,17,18]`，累计长度 `[2,8]`。逻辑位置 2 恰好等于第一个累计终点，所以[必须向右搜索](../../../lerobot/src/lerobot/datasets/sampler.py#L134)，结果是第 3 条的第一项 13。筛选后的视图去掉了中间 7 帧，`absolute_to_relative_idx[13]` 给出下标 6。读回来的样本仍带 `index=13`，因此能对齐原始逐帧评分。

构造这两列的额外空间随轨迹数增长，查一次是 $O(\log E)$，其中 $E$ 为保留下来的轨迹数。启用打乱后，[每轮 `randperm(N)`](../../../lerobot/src/lerobot/datasets/sampler.py#L149)还要保存 $N$ 个排列位置。默认读取器对筛选视图另有逐行映射。估算内存时需要把这两项和采样器的边界数组分开，见 [[architecture/reading|读取器的索引映射]]。

一轮完整排列下，每一项都出现一次；随机看一个位置，有

$$
P(e)=\frac{n_e}{N},\qquad P(i\mid e)=\frac1{n_e},\qquad P(i)=\frac1N.
$$

开头的 100 帧与 10 帧如果都丢尾 7 帧，可用量变成 93 和 3。短轨迹曝光率从 $10/110\approx9.09\%$ 降到 $3/96=3.125\%$。若所有短轨迹都恰好是成功的快速演示，统一丢尾就会改变成功案例在训练中的占比。

## 完整时间窗、边界复制与目标重复

一个键要求偏移集 $\mathcal D$，想让所有位置都来自真实行，必须对所有 $d\in\mathcal D$ 满足 $a_e\le i+d<b_e$。跨所有要求完整窗口的键取偏移并集，可得最小的首尾裁剪量：

$$
f_{\min}=\max(0,-\min \mathcal D),\qquad
l_{\min}=\max(0,\max \mathcal D).
$$

这是从完整窗口条件推出的设计值。训练脚本读取策略配置给出的实际值，读取器对越界位置[复制首尾并生成掩码](../../../lerobot/src/lerobot/datasets/utils.py#L152)。策略可以有理由多丢一帧，或保留部分带填充的窗口。

| 路径 | 源码声明 | 对有效锚点的影响 |
|---|---|---|
| [Flux3 历史条件](../../../lerobot/src/lerobot/policies/flux3/configuration_flux3.py#L381) | 历史动作从 `-n_obs_steps` 起，图像到 `+chunk_size` 为止 | [丢头 `n_obs_steps`、丢尾 `chunk_size`](../../../lerobot/src/lerobot/policies/flux3/configuration_flux3.py#L292)，首个历史差分也有前一条命令 |
| [Praxis](../../../lerobot/src/lerobot/policies/praxis/configuration_praxis.py#L403) | 长度 $H$ 的窗口偏移为 $0,\ldots,H-1$，按原训练窗口取整的约定丢尾 $H$ | 长度 $L$ 的最后起点是 $L-H-1$，比纯粹防越界多留一帧 |
| [Diffusion 默认配置](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L104) | `n_obs_steps=2,horizon=64,n_action_steps=32`，实际 `drop_n_last_frames=7` | [动作偏移](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L251)是 `-1..62`；仍可能在两端补帧 |

Diffusion 是核对代码与配置注释的好例子。字段旁的表达式 `horizon - n_action_steps - n_obs_steps + 1` 代入当前默认值得 31，字段本身写的是 7。取长度 100 的轨迹，采样器可选 `0..92`，共 93 个；完全位于轨迹内要满足 $1\le i\le37$，只有 37 个。最后一个锚点 92 请求 `91..154`，其中只有 9 个位置有真实动作。`do_mask_loss_for_padding` [默认关闭](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L156)，[损失分支](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L405)默认会把复制出的动作也纳入均方误差。修改预测长度时要同时查看裁剪和损失掩码。

### 每帧恰好做一次锚点，为什么末帧仍可能过重

考虑长度 $L=5$、前向动作窗 $H=3$，保留所有锚点。下表用星号标出越界复制。

| 锚点 | 三个目标 |
|---:|---|
| 0 | `0,1,2` |
| 1 | `1,2,3` |
| 2 | `2,3,4` |
| 3 | `3,4,4*` |
| 4 | `4,4*,4*` |

若全部 15 项等权，目标 4 出现 6 次，占 40%。若消掉复制位置再按全体有效项平均，真实项共 12 个，目标 4 出现 3 次，占 25%。若先在各锚点内平均有效项，再平均五个锚点，目标 4 的系数为

$$
\frac{1/3+1/2+1}{5}=\frac{11}{30}\approx36.7\%.
$$

一般地，当 $L\ge H$ 且不裁剪时，忽略填充后，第 $t$ 个真实动作被 $\min(t+1,H)$ 个不同的窗口覆盖。若要求窗口完整，只取 $0\le i\le L-H$，覆盖数变为

$$
c_t=\max\bigl(0,\min(t,L-H)-\max(0,t-H+1)+1\bigr).
$$

代回上例，完整窗口的真实目标计数为 `[1,2,3,2,1]`。短窗口越多，按锚点平均和按元素平均之间的差距越大。这个算例只计算各项前的系数；同一动作在不同历史条件下的预测误差和梯度也会不同。

## 流式池的两种抽法

流式训练走 [sampler=None 的分支](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L399)。本地池接收每条轨迹的[完整帧数](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L537)，这里没有转用策略的首尾裁剪量。需要完整窗口的策略切到流式训练前要核对边界。例如 [Praxis 的运行检查](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1041)发现窗口掩码中任何一项为真就报错。对这类策略，默认流式计划会轮到它拒绝的轨迹末端。

为把内存和 I/O 限制纳入抽样，`ExactCoveragePool` 按种子与轮次打乱轨迹，选择能装入当前剩余槽位和字节预算的轨迹，为每条生成局部帧号的随机排列。设当前驻留集合为 $S$，各轨迹还剩 $r_e$ 帧，$R=\sum_{e\in S}r_e$。

### `remaining`：在当前驻留帧中等概率

[默认分支](../../../lerobot/src/lerobot/streaming/episode_pool.py#L179)从 `[0,R)` 抽一个整数，把它落到按剩余帧数分配的区间，再从对应轨迹的排列尾部取一帧。把尚未揭示的排列视为均匀随机，则条件于当前可选集合和已经消费的帧，

$$
P(e\mid S)=\frac{r_e}{R},\qquad
P(i\mid e,S)=\frac1{r_e},\qquad
P(i\mid S)=\frac1R.
$$

若 A、B 各剩 8、2 帧，首帧来自 B 的概率为 0.2；若已抽走 B 一帧，下一帧来自 B 的概率为 $1/9$。只要所有轨迹一开始就能同时入池，这等价于当前 worker 内对全部帧做均匀无放回抽取。

容量改变了条件集合。若池大小只有 1，A、B 入池次序均匀，首帧来自 B 的概率就变成 0.5。B 中任意一帧成为首帧的概率是 $1/2\times1/2=1/4$，A 中任意一帧则是 $1/2\times1/8=1/16$。即使默认分支按剩余量抽取，这条路径也不会生成全局均匀排列。压缩片段大小不同时，[寻找第一条能放下的轨迹](../../../lerobot/src/lerobot/streaming/episode_pool.py#L120)还会使入池顺序与视频大小有关。

### `round_robin`：让同一轮中的轨迹各贡献一次

[轮转分支](../../../lerobot/src/lerobot/streaming/episode_pool.py#L173)在每轮开始时复制当前驻留轨迹编号并打乱，然后逐个弹出，每条贡献一个未用锚点。中途补进来的轨迹等下一轮。仍取 A、B 各剩 8、2 帧，且无待入池轨迹。前四个位置必定包含 A 两帧、B 两帧；`remaining` 下前四个位置中 B 的期望只有 $4\times2/10=0.8$ 帧。

两种策略共享相同的覆盖机制：每次必从一个局部排列永久移除一项，耗尽才删轨迹，待入池的轨迹每条只加入一次。设势函数为“待入池帧数加驻留未用帧数”，入池使它保持不变，交付计划中的一个锚点使它减一。只要每条非空轨迹都能单独放入预算，驻留池空时便能继续纳入至少一条。因此走完一轮时，所有入选帧都恰好充当过一次锚点。[覆盖案例](../../../lerobot/tests/datasets/test_exact_coverage_pool.py#L43)和[轮转案例](../../../lerobot/tests/datasets/test_exact_coverage_pool.py#L168)分别对应总量与前缀的性质。

实际训练要再加一层时间尺度。`repeat=True` 下各 worker 独立重复各自分片，训练按批轮流消费。若两个 worker 分别持有 100 和 60 帧，每批 10 帧，走完 20 批时每个 worker 各交付 100 帧。第二个 worker 已重复了 40 个锚点。长期按同样频率取批时，在各自分片内均匀观察，第二个分片的单帧曝光约为第一个的 $100/60$ 倍。帧数均衡分片可缓解这种差异；具体并发和恢复顺序见 [[architecture/streaming|流式训练]]。

## 采样器怎样从一个训练步数恢复

map-style 采样器用 `[seed,epoch]` 生成独立的轮次种子，再生成整个排列。`__iter__` [在返回迭代器时就推进轮次](../../../lerobot/src/lerobot/datasets/sampler.py#L142)，并把下一轮的 `start_index` 清零。单看正在运行的 sampler 状态，无法读出这一轮已经提交到优化器的确切行号。训练脚本用已完成的循环步数反推排列中的位置。

在代码采用的整批分片与补齐假设下，设 $B$ 是单个数据并行 rank 的批大小，$P$ 是数据并行规模，$s$ 是训练循环步数。[compute_sampler_state](../../../lerobot/src/lerobot/datasets/sampler.py#L162) 计算

$$
K=\left\lceil\frac{\lceil N/B\rceil}{P}\right\rceil,\qquad
e=\left\lfloor\frac{s}{K}\right\rfloor,\qquad
u=\min\bigl((s\bmod K)BP,N\bigr).
$$

若 $N=23,B=4,P=2$，每轮每 rank 有 $K=3$ 批。走完 5 步，恢复到轮次 1、逻辑位置 16；第 6 步结束再恢复，则进入轮次 2、位置 0。每轮全局有 24 个批次槽位而只有 23 个有效锚点，补齐时会有重复。公式定位原始排列的位置；要复现末批中具体重复的样本，还需核对实际分片器从何处取补齐项。`len(sampler)` 在恢复的半轮中依然返回完整 $N$。

这里的 $s$ 每取一次微批就[递增一次](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L872)。梯度累积步数 $G$ 使一次完整优化器更新对应名义上的 $BPG$ 项，但从循环计数推算取样位置时不再乘 $G$。恢复时脚本[优先读取检查点中的批大小与数据并行规模](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L374)，变更这些参数时 map-style 会告警，流式路径会拒绝已有记录与当前不一致的恢复。两条路径都依赖相同的数据版本和候选集合。更多状态见 [[architecture/checkpoints|检查点]]。

## 消息分配和样本加权怎样进入目标

从有资格的锚点中抽出一帧后，消息配方还可以决定这帧做什么任务。以 [subtask_mem_vqa_speech](../../../lerobot/src/lerobot/configs/recipes/subtask_mem_vqa_speech.yaml#L4) 为例，匹配到有效 VQA 的帧先被问答路径接收，其余帧才按普通组件权重的相对长度分配。令 $v_i$ 表示锚点 $i$ 是否命中有效问答，$g(i)$ 为确定性的普通组件选择。则抽到问答的概率为

$$
P(\mathrm{VQA})=\sum_i p_i v_i,
\qquad
P(\text{普通分支 }k)=\sum_i p_i(1-v_i)\,\mathbf1[g(i)=k].
$$

映射 $g$ 由实际全局编号和组件声明次序决定，见[普通选择函数](../../../lerobot/src/lerobot/datasets/language_render.py#L265)。对稀疏的小数据集，按真实下标计数比直接套用标称权重更准确。若随后还有回退或过滤，应在[渲染处理器保留的下标](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L174)上重算分母，详见 [[architecture/mixtures|配方与跨集划分]]。

### 重采样和乘权重什么时候有相同期望

假设想把均匀帧分布 $p$ 改成目标分布 $q$。若 $q_i>0$ 的位置都有 $p_i>0$，且损失逐项可分，取 $w_i=q_i/p_i$，则

$$
\mathbb E_{i\sim p}[w_i\nabla\ell_i]=\sum_i q_i\nabla\ell_i.
$$

以 9000 帧 A、1000 帧 B 为例，若要每个来源各占目标的 50%，且各来源内部均匀，A 的权重应为 $0.5/0.9=5/9$，B 为 $0.5/0.1=5$。每抽 10 帧，B 的期望出现次数仍是 1。一个完全没有 B 的批次，任何权重都无法产生 B 的梯度。若在 10000 帧中均匀无放回取 10 帧，完全没有 B 的概率是

$$
\frac{\binom{9000}{10}}{\binom{10000}{10}}\approx0.3485.
$$

需要每批都有某种任务时，直接设计批次组成更合适。上述来源权重是重要性加权的推导示例；本地 [make_sample_weighter](../../../lerobot/src/lerobot/utils/sample_weighting.py#L120)实际提供 `uniform` 与 `rabc` 两个选项。RA-BC 根据任务进度调整目标，没有按来源逆频率校正这一步。

## RA-BC：从评分行到训练张量的完整算例

RA-BC（Reward-Aligned Behavior Cloning）在已抽到的批次上做损失加权。其[实现](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L48)将原始权重的分段规则对应到 [SARM 论文](https://arxiv.org/abs/2509.25358) 的式 8–9。下面把本地训练还会执行的分数对齐、边界截断、缺项回退和按数据集均值缩放分别写出。奖励模型的训练机制可接着读 [[algorithms/reward/sarm|SARM]] 与 [[algorithms/reward/weighting|奖励加权]]。

### 选择什么分数，向前看几帧

[训练脚本](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L754)把解包后的策略交给权重工厂，从 `policy.config.chunk_size` 取得前瞻量 $H$，并要求 `score_name` 和 `signal_name`。`H` 表示比较 $i$ 与 $i+H$ 的进度。若动作块的目标是 $i,\ldots,i+H-1$，完整前瞻的评分点恰好是动作块之后的第一个时刻。把它换成 `n_action_steps` 会改变所衡量的进度长度。

[加载器](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L93)要求信号声明 `greater_is_better=True`、数值类型且无无穷值；分数读取[按当前视图筛选 episode 并校验全局行](../../../lerobot/src/lerobot/datasets/scores.py#L519)。NaN 行保留其 episode 归属，进度查找表中跳过该值。评分文件[允许一条轨迹只记录部分帧](../../../lerobot/src/lerobot/datasets/scores.py#L298)。

对 episode $e$，令 $b_e^{\rm score}$ 是该 episode 在评分表中的最大 `index` 加一。实现用[评分表范围](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L135)约束未来点：

$$
j_i=\min(i+H,b_e^{\rm score}-1),\qquad
r_i=P(j_i)-P(i).
$$

若端点缺进度值，`_compute_delta` 返回 NaN。比如真实轨迹为 `[0,100)`，评分只有 `0,10,20,30`，$H=15$。行 0 查 15，属于内部缺项；行 20 查 35 超出评分范围，截到 30，能算出十帧的差值。缺项不会自动插值。最后一个有分数的时刻若也是评分表最后一行，差值为 0。可对照[边界实现](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L244)和[跨轨迹案例](../../../lerobot/tests/utils/test_sample_weighting.py#L368)。

### 原始分数先过分段函数

先对评分视图所有有效差值计算总体均值与标准差。[全局统计](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L164)把均值下限设为 0，标准差下限设为 $\epsilon$；没有有效差值时也取这两个下限。令 $V$ 为有效差值集合，默认 $\kappa=0.01,\epsilon=10^{-6}$：

$$
\mu=\max(0,\operatorname{mean}_{i\in V}r_i),\qquad
\sigma=\max(\epsilon,\operatorname{std}_{i\in V}r_i),\qquad
s_i=\operatorname{clip}_{[0,1]}\frac{r_i-\mu+2\sigma}{4\sigma+\epsilon}.
$$

对通常的非负阈值，[分段实现](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L280)为

$$
u_i=
\begin{cases}
u_{\rm fallback}, & r_i\text{ 缺失},\\
0, & r_i<0,\\
s_i, & 0\le r_i\le\kappa,\\
1, & r_i>\kappa.
\end{cases}
$$

等于阈值仍走软权重，零进度也可能有正权重。若所有进度完全不变，$\mu=0,\sigma=\epsilon$，每个有效原始权重都为 $2/5$；再经过统一缩放，所有训练权重恢复为 1。这种信号无法区分示范质量。

### 算到 `backward` 前的那个标量

取一条 4 帧轨迹，进度 `[0,0.2,0.2,0]`，$H=2$。四个差值的平均为 $-0.05$，程序将 $\mu$ 设为 0；标准差仍按原差值的实际均值计算，为 $\sqrt{0.0275}\approx0.16583$。

| $i$ | $j_i$ | $r_i$ | 原始 $u_i$ | 缩放后 $w_i$，约值 |
|---:|---:|---:|---:|---:|
| 0 | 2 | 0.2 | 1 | $8/3$ |
| 1 | 3 | −0.2 | 0 | 0 |
| 2 | 3 | −0.2 | 0 | 0 |
| 3 | 3 | 0 | 约 0.5 | $4/3$ |

最后一列来自预先算好的常数。若 $I$ 是本次视图内评分表包含的全局行号集合，

$$
\bar u=\max\left(\epsilon,\frac1{|I|}\sum_{i\in I}u_i\right),\qquad
w_i=u_i/\bar u.
$$

空评分集合时常数取 1。表中含 NaN 的已记录行按回退值加入该均值；完全没有出现在评分表的行不会进入这个分母，但取到它时仍会使用回退值再除以 $\bar u$。默认回退原始值为 1，本例约会变成 $8/3$。若整个批次丢失 `index` 键，[另一个分支直接返回全 1](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L202)。`mean_weight`、`num_zero_weight`、`num_full_weight` [都按缩放前的数值统计](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L228)。

取批次 `[0,1]`，模型给出的逐样本损失为 `[3,9]`。此时日志里的原始平均权重是 0.5，训练张量约为 `[8/3,0]`，[实际训练归约](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L237)得到

$$
\mathcal L_B=\frac1B\sum_{i\in B}w_i\ell_i
\approx\frac{(8/3)\times3+0\times9}{2}=4.
$$

若改成除以批内权重之和，结果会是 3。固定的全局缩放使同一行的权重不随同批其他行改变；全部权重为 0 的批次会得到零加权损失。数据集均值约为 1 的结论适用于有正权重且均值未被下限截断的评分行集合；经首尾裁剪、稀疏过滤或短前缀取样后，实际曝光集合上的均值可能不同。

## 为什么全 1 权重也可能改变目标

不配置 `sample_weighting` 时训练调用 `policy(batch)`。显式配置 `uniform` 时，工厂返回全 1 张量，训练改调 `policy(batch,reduction="none")`，要求损失和权重均为 `[B]`。这两条路径等价需要两个条件：策略接受这个参数，且默认归约等于逐样本损失的简单平均。

[ACT 的 `forward`](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L140)只接收 `batch`。内部虽然计算了未归约的 L1 误差，随后立即按全批有效元素数归约，再按配置加 KL 项。即使能从 ACT 配置读到 `chunk_size`，通用加权训练调用到这里也会遇到不支持的参数。

[π0.5 支持两种归约](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L140)。它先[合并 RTC 干净前缀与尾部填充掩码](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1593)。在有掩码时，`mean` 分母是全批有效元素数，`none` 为每项各算一个分母。假设两个样本分别有 1 和 3 个有效标量，平均误差分别为 4 和 0。默认损失为 $4/(1+3)=1$；全 1 加权路径得到 $(4+0)/2=2$。做加权消融时，先比较同一 `reduction="none"` 路径上的 `uniform` 与 `rabc`，可以把权重变化和分母变化区分开。

固定缩放还有分布式收益。若每个 rank 每个微批的有效样本数都是 $B$，各 rank 和各微批均值再等权平均，就等价于全部 $BPG$ 个样本的加权和除以 $BPG$。[分布式对照案例](../../../lerobot/tests/scripts/test_distributed_sample_weighting.py#L130)比较了这两种参数更新。若稀疏语言过滤使两个 rank 实际保留 1 和 3 项，直接平均两个局部均值则给了前者单项三倍的系数。排查这种差异时要记录渲染后的批大小。

## 训练、离线验证和运行时各自回答什么问题

离线验证先按任务留出轨迹，细节见 [[architecture/mixtures|训练与验证划分]]。如果策略要求首尾裁剪，[验证加载器](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L480)用同样的有效范围，保持顺序。设置 `max_eval_samples>0` 且可访问底层帧表时，按帧的 `task_index` 分组，每组取最前面的 $\max(1,\lfloor M/T\rfloor)$ 行，$M$ 是配置值，$T$ 是任务数。若 $M=2,T=3$，三个任务各至少一行，合计可达到 3；若某个任务很短，未用名额也不会重新分配。

[验证循环](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L903)调用默认 `policy(eval_batch)`，先平均本地各批的损失标量，再跨 rank 取均值。一个 4 项批次和一个 1 项尾批对本地平均值的系数相同。`eval_loss` 因此可能同时受留出任务构成、尾批、默认归约和训练加权的差异影响。若要判断动作执行是否改善，还需要观察 [[architecture/evaluation|环境评估]] 的轨迹结果。

部署时策略接收实时观测。例如 [ACT 推理](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L113)在关闭时间集成时，把预测块的前 `n_action_steps` 步放入队列，每次调用取下一条命令；开启时间集成后每步重新预测并融合。训练中的采样概率、消息路由频率和 RA-BC 权重通过学到的参数影响行为；实际下发多少步、何时重新规划由推理路径决定。实验中若只改变 `n_action_steps`，应先检查它是否也参与该策略的窗口或裁剪配置，再决定是否需要重新统计训练曝光。
