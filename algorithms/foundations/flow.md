# 流匹配：连续动作块的速度场与时间约定

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/foundations/index|基础卷]] · [[algorithms/foundations/attention|下一章：注意力]]

条件流匹配学习给定观测和指令时连续动作块的条件分布。与直接回归整段动作的策略相比，流匹配策略预测带噪动作块随流时间变化的速度，推理时从随机噪声出发，沿学得的速度场积分生成动作。LeRobot 0.7.2 的公共实现以 `make_flow_matching_inputs` 构造训练样本，以 `euler_integrate` 完成数值积分（[flow_matching.py#L188](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L188)，[flow_matching.py#L256](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L256)）。

## 1. 动作块的条件生成与边际速度场

扩散模型与流匹配都将整段动作视为一个随机变量。在相同的观测条件下，采样器从不同的初始噪声出发，可以生成不同的动作轨迹。两类方法的训练目标有所区别：[[algorithms/imitation/diffusion|Diffusion Policy]] 默认预测加到示范动作上的噪声，采样器据此逐步去噪；本章讨论的流匹配在噪声与示范动作之间做线性插值，以插值路径对时间的导数作为速度预测的监督信号。

记动作块长度为 $H$，每步的动作维度为 $D$。将整段示范动作展平后，便得到 $\mathbb R^{HD}$ 中的一个点 $a$。给定观测和指令 $c$，从示范中取出相应的动作块，再独立采样噪声 $\epsilon$ 和流时间 $t\in[0,1]$。流时间描述整段动作的生成进度，块内的 $H$ 步则对应机器人依次执行命令的物理时刻。

先约定 $t=0$ 对应干净动作，$t=1$ 对应纯噪声。此时 $t$ 就是噪声在插值中的权重。固定一对端点后，带噪动作块 $x_t$ 沿直线变化，路径上各点的速度 $u_t$ 都等于两端之差（见 [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)）：

$$
x_t=(1-t)a+t\epsilon,\qquad
u_t=\frac{\partial x_t}{\partial t}=\epsilon-a.
$$

训练时，已知两个端点就能直接计算监督速度。模型的输入只有中间点 $x_t$、流时间 $t$ 和条件 $c$，同一个中间点可能来自多组不同的端点配对。记模型预测的速度为 $v_\theta(x_t,t,c)$，对示范、噪声和流时间取期望，得到平方误差目标：

$$
\mathcal L=\mathbb E_{a,\epsilon,t,c}
\left[\left\|v_\theta(x_t,t,c)-u_t\right\|_2^2\right].
$$

固定输入 $z=(x_t,t,c)$，记条件平均速度为 $m(z)=\mathbb E[u_t\mid x_t,t,c]$。将预测误差写成 $[v_\theta(z)-m(z)]+[m(z)-u_t]$。给定 $z$ 时，第一项为常量，第二项的条件期望为零，因而展开平方并取条件期望后，交叉项消失：

$$
\mathbb E\!\left[\|v_\theta(z)-u_t\|_2^2\mid z\right]
=\|v_\theta(z)-m(z)\|_2^2
+\mathbb E\!\left[\|u_t-m(z)\|_2^2\mid z\right].
$$

右侧第二项与模型参数无关，因此最优预测为 $v^*(x_t,t,c)=\mathbb E[u_t\mid x_t,t,c]$。将各对端点的速度按给定输入下的条件分布加权平均，就得到**边际速度场**。每对端点之间的插值速度恒定，但随着位置和时间改变，经过该点的插值路径及其权重也会改变，因而沿边际速度场积分得到的生成轨迹可以是曲线。

> [!NOTE] 为何平方误差下的条件期望不再导致多模态塌缩
> 直接回归仅以观测 $c$ 为条件，平方误差的最优解 $\mathbb E[a\mid c]$ 只能输出跨模式的单一平均。流匹配的速度场以 $(x_t,t,c)$ 为条件：在接近纯噪声时速度确实指向整体均值，但随着积分推进，不同初始噪声进入不同的 $x_t$ 区域，后验 $p(a\mid x_t,t,c)$ 迅速集中到局部可行模式，使各条轨迹分离并发生弯曲。

## 2. 两种流时间约定与干净动作估计

π0 将噪声端设在 1，GR00T N1.7 将噪声端设在 0。两种约定描述同一条插值路径。若第一种约定下的时间为 $t$，则同一点在第二种约定下的时间为 $s=1-t$。由链式法则，$dx/ds=-dx/dt$，所以变换时间坐标时，速度也要反号。下表分别用 $t$ 表示各自约定下的流时间。

| 时间约定 | 中间点 $x_t$ | 训练目标 $u_t=\partial x_t/\partial t$ | 生成方向 | 干净动作估计 |
|---|---|---|---|---|
| `NOISE_AT_ONE` | $(1-t)a+t\epsilon$ | $\epsilon-a$ | $1\to0$ | $x_t-t v_\theta$ |
| `NOISE_AT_ZERO` | $(1-t)\epsilon+ta$ | $a-\epsilon$ | $0\to1$ | $x_t+(1-t)v_\theta$ |

沿当前速度向干净端做直线外推，即可得到表中最后一列。以 `NOISE_AT_ONE` 为例，从 $t$ 到干净端的时间增量是 $-t$，代入配对速度便有 $x_t-tu_t=a$。对等式两侧取条件期望，再代入最优预测 $v^*$ 的定义，可得 $x_t-tv^*=\mathbb E[a\mid x_t,t,c]$。这一估计会随中间点改变，积分时需要在新位置重新计算速度。

> [!NOTE] 已有干净端外推公式，为何仍需多步积分
> 在噪声端 $t=1$ 处，$x_1=\epsilon$ 与动作独立，单步外推 $x_1-v^*(x_1,1,c)=\mathbb E[a\mid c]$ 会退回多模态均值。多步积分逐步更新 $x_t$，使中间点携带区分模式的信息，让 $\mathbb E[a\mid x_t,t,c]$ 随 $t\to0$ 收束至单条可行轨迹；仅在单峰确定目标（如下例单对端点）下，单步外推才准确。

**标量示例**：设干净动作 $a=2$，噪声 $\epsilon=8$。在第一种约定下，取 $t=0.75$，此时 $x_t=6.5$。同一点在第二种约定下对应 $s=0.25$，噪声的权重仍为 $0.75$。假设模型准确预测了这对端点的速度，两种约定给出的干净动作估计相同：

| 时间约定 | 中间点 | 速度标签 | 向干净端外推 |
|---|---|---:|---|
| `NOISE_AT_ONE` | $0.25\times2+0.75\times8=6.5$ | $6$ | $6.5-0.75\times6=2$ |
| `NOISE_AT_ZERO` | $0.75\times8+0.25\times2=6.5$ | $-6$ | $6.5+0.75\times(-6)=2$ |

> [!WARNING] 复用采样器时的时间变换
> 训练样本构造函数与积分器分别接收时间约定，公共实现不会自动核对两者。若把按第一种约定训练的模型接入第二种采样器，在 $s=0.25$ 处应向模型传入 $t=0.75$，并将返回的速度取负。仅改变步长方向会使时间嵌入对应错误的噪声水平。

## 3. 训练样本的构造与采样分布

记批大小为 $B$。在没有已知动作前缀时，每条示范只采样一个流时间，块内所有动作步和坐标共享同一插值权重，各坐标的噪声则可独立采样。公共构造函数将时间沿动作步和动作维度广播，一次返回带噪动作块、全块速度目标和传给模型的流时间（[flow_matching.py#L236](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L236)）。

| 张量 | 形状 | 用途 |
|---|---|---|
| 示范动作 `actions` | $[B,H,D]$ | 提供干净端点 |
| 噪声 `noise` | 通常为 $[B,H,D]$ | 提供噪声端点，形状须能广播到动作块 |
| 流时间 `time` | $[B]$ | 插值时扩展为 $[B,1,1]$ |
| 带噪动作 `x_t` 与速度目标 `velocity_target` | 各为 $[B,H,D]$ | 分别用作模型输入和回归目标 |
| 模型时间 `model_time` | $[B]$ | 同一样本内的所有动作步共享一个时间条件 |

流时间的采样密度决定不同噪声水平在训练中出现的频率。公共采样器 `sample_beta` 返回原始 Beta 样本，具体策略决定是否取补数、缩放或截断，以及何时转换精度。若只需仿射变换，可直接使用 `sample_time_beta`（[flow_matching.py#L105](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L105)，[flow_matching.py#L167](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L167)）。

设 $T\sim\mathrm{Beta}(\alpha,\beta)$，用 $\mathtt{s}$ 和 $b$ 分别表示采样器的缩放系数 `scale` 和偏移量 `offset`。在 `NOISE_AT_ONE` 下，噪声的平均插值权重为 $\mathbb E[t]$；在 `NOISE_AT_ZERO` 下，该权重为 $1-\mathbb E[t]$。由期望的线性性质，变换后的流时间及其均值为：

$$
t=\mathtt{s}T+b,\qquad
\mathbb E[t]=\mathtt{s}\alpha/(\alpha+\beta)+b.
$$

> [!NOTE] 非均匀 Beta 采样与避开干净端点的动机
> 相比均匀采样，偏斜 Beta 分布可将训练预算集中到高噪定型阶段：例如 π0 在 `NOISE_AT_ONE` 下取 $\mathrm{Beta}(1.5,1)$，有 $\mathbb E[T]=0.6$、$\Pr(T>0.5)\approx64.6\%$。避开干净端点（如 `offset=0.001`）则因 Euler 推理不在干净端求值，并避免与干净前缀时间或离散时间桶上界冲突。

| 采样项 | 公共函数默认值 | 策略示例 |
|---|---|---|
| Beta 样本 | `sample_beta` 在 CPU 上以 `float32` 采样，$\alpha,\beta$ 由调用方传入 | WALL-X 使用设备端随机数生成器 |
| 时间变换 | `sample_time_beta` 取 `scale=1.0`、`offset=0.0` | π0 取 `scale=0.999`、`offset=0.001` |
| 初始噪声 | `sample_noise` 以 `float32` 采样标准正态噪声（[flow_matching.py#L137](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L137)） | Evo1 按动作的数据类型在 $[-1,1)$ 上均匀采样 |

> [!NOTE] 噪声尺度与复现实验
> 区间 $[-1,1)$ 上的均匀噪声每维方差为 $1/3$。换成标准正态噪声后，初始动作块的均方半径 $\mathbb E\|\epsilon\|_2^2$ 从 $HD/3$ 增至 $HD$，是原来的三倍。即使随机种子相同，CPU 与设备端的随机数序列也可能不同；先采样再转为低精度与直接按低精度采样也会产生差异。验证两种实现是否等价时，应固定实际的噪声张量与时间点。

## 4. 显式 Euler 积分与生成误差

推理时，策略从噪声端出发，将生成区间划分为 $N$ 步。记第 $k$ 个网格点的流时间为 $t_k$，该点的数值解为 $x_k$。显式 Euler 法在每一步的起点计算速度，以相邻网格点的时间差作为有符号步长，同时更新动作块中的全部 $H$ 步：

$$
x_{k+1}=x_k+(t_{k+1}-t_k)\,v_\theta(x_k,t_k,c).
$$

```text
输入：初始噪声 ε，观测与指令 c，积分步数 N，时间约定
若为 NOISE_AT_ONE：t₀ ← 1，dt ← −1/N
若为 NOISE_AT_ZERO：t₀ ← 0，dt ←  1/N
x ← ε
for k = 0, …, N − 1:
    t ← t₀ + k × dt
    v ← vθ(x, t, c)
    x ← x + dt × v
返回 x
```

沿用第 2 节的标量示例，从 8 出发分两步积分，并假定每一步都能准确预测配对速度。第一种约定取 $dt=-0.5$、速度为 $6$，第二种约定取 $dt=0.5$、速度为 $-6$。两者每步的位移都是 $-3$，因而都经过 `8 → 5 → 2`（此处配对速度恒定故无离散误差；积分第 1 节所述弯曲的边际速度场时才会引入下表中的离散误差）。若第一种约定误用正步长，轨迹就会变成 `8 → 11 → 14`，而输出形状、数值有限性和积分步数仍然正常。

| 误差来源 | 形成机制 | 对增加积分步数的响应 |
|---|---|---|
| 速度场估计误差 | 示范不足、观测条件不完整或模型容量有限，使预测速度偏离条件平均速度 | 缩短步长无法直接修正学得的速度场 |
| 离散误差 | 每个区间只用起点速度近似连续变化的速度 | 对足够光滑且积分稳定的场，均匀网格上 Euler 法的全局误差通常随最大步长一阶下降 |
| 实现误差 | 时间桶索引、半精度舍入或显式时间网格改变了模型使用的时间条件 | 增加网格点可能改变时间桶的分配，需核对实际传入的时间与步号 |

> [!WARNING] 离散时间桶与显式时间网格
> 启用 `step_aware` 后，模型直接接收整数步号，可避免从浮点时间反推索引时落入相邻时间桶。显式 `time_grid` 必须是一维张量，至少含两个点；若同时指定 $N$，网格长度须为 $N+1$。积分器按相邻点之差更新，时间顺序及首尾端点由调用方保证（[flow_matching.py#L325](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L325)）。

在闭环控制中，将 Euler 步数翻倍也会使速度场求值次数翻倍，离散误差的减小能否提高任务成功率，还取决于新增的控制延迟。比较不同积分器的成本时，应先统计生成一个动作块需要多少次速度场求值，再乘以每次求值所需的条件与无条件前向次数之和。

以四阶 Runge–Kutta 法为例，每个区间需要在起点、两个中间估计点和终点各求一次速度（见 [[algorithms/imitation/multitask|Multi-Task DiT 的多次求值]]）。相比之下，[[algorithms/world/flux|FLUX.3 Action 的二阶 UniPC]] 保留先前的干净端估计，到达下一网格点时，复用该点的一次速度求值来校正刚完成的积分步。

> [!NOTE] 无条件前向与不同积分器的求值预算对比
> “条件与无条件前向”指无分类器引导（CFG）：每次速度求值需分别以条件 $c$ 和空条件各跑一次前向，使单步开销翻倍。对 $N$ 个积分区间，显式 Euler 需 $N$ 次求值，UniPC 复用下一网格点求值约需 $N$ 次，而 RK4 需 $4N$ 次——同等计算预算下，4 步 RK4 与 16 步 Euler 前向次数相同，因此闭环实时控制常优先选用低步数 Euler 或多步复用积分器。

## 5. 已知动作前缀与推理引导

当控制器已确定要执行前 $K$ 步动作时，新生成的后续动作需要与这段前缀连续。若将前缀作为已知条件，模型在同一次前向中就会同时看到干净的前缀和带噪的后续动作。此时每条样本的单个流时间不足以描述所有动作步，需要为前缀各步单独指定干净端的时间。

| 阶段 | 动作与时间条件的处理 |
|---|---|
| 训练构造 | 以形状为 $[B,H]$ 的 `prefix_mask` 选中前缀，`model_time` 从 $[B]$ 扩展为 $[B,H]$。前缀时间在 `NOISE_AT_ONE` 下为 0，在 `NOISE_AT_ZERO` 下为 1 |
| 推理求速度前 | 按 `hard_prefix_mask` 将 `hard_prefix` 写入当前动作块，并把对应位置的时间设到干净端，使其余动作步能以干净前缀为条件预测速度（[flow_matching.py#L370](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L370)） |
| 推理更新后 | 再次写入已知动作，消除本次积分对前缀的改动，保证最后一步返回的前缀也与给定值一致（[flow_matching.py#L410](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L410)） |

> [!NOTE] 前缀监督与更新缩放
> 训练时，`prefix_mask` 改变带噪输入和时间条件，构造函数仍返回全块速度目标。前缀是否参与损失计算，由具体策略的损失掩码决定。推理时，`velocity_scale` 逐元素乘在更新量上，控制各位置每步移动的距离。将某处的系数设为 0 只会冻结该处的当前值；若初值是随机噪声，该处就会保留噪声。

若模型未接受上述前缀条件训练，推理时还可以通过 `RTCProcessor` 引导采样，在不修改训练流程的前提下使新动作块与上一块尚未执行的动作衔接。引导器统一采用 `NOISE_AT_ONE` 约定。对于 `NOISE_AT_ZERO` 策略，积分器向引导器传入 `1-time`，将模型的原始速度取负后用于引导，再将引导后的速度取负，按策略自身的步长更新动作（推导见 [[algorithms/control/rtc|RTC]]）。

> [!NOTE] RTC 调试记录的时间方向
> 调试记录中的时间和速度统一采用 `NOISE_AT_ONE` 约定。对 `NOISE_AT_ZERO` 策略，日志中的速度与积分器实际用于更新动作的速度符号相反。启用引导后，日志记录的是修正后的速度，因此即使换算到同一时间方向，数值也可能与模型的原始输出不同。

## 6. 策略实现差异与误差诊断

时间约定决定插值公式、速度符号和积分方向。即使采用同一约定，各策略仍可使用不同的噪声分布、时间编码和观测条件。比较两套实现时，可先根据下表确定噪声端，再沿各自的训练入口检查动作、时间和条件在进入模型前的对应关系。

| 噪声端 | 策略 | 实现差异 |
|---|---|---|
| 1 | π0、SmolVLA、EO-1 | 图文条件进入动作预测分支的方式，以及时间嵌入与动作特征的融合方式（[π0](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L609)，[SmolVLA](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L751)，[EO-1](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L491)） |
| 1 | π0.5 | 启用干净前缀时，各动作步按各自的流时间调制特征（[π0.5](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L880)） |
| 1 | G0.5、LingBot-VLA v2 | 样本重复方式及其与噪声、时间和条件批次的对应关系（[G0.5](../../../lerobot/src/lerobot/policies/g05/modeling_g05.py#L1492)，[LingBot-VLA v2](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L999)） |
| 0 | GR00T N1.7、Evo1、WALL-X | 离散时间桶的索引、噪声分布、插值与回归的计算精度，以及随机数来源（[GR00T N1.7](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L598)，[Evo1](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L379)，[WALL-X](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L199)） |
| 0 | VLA-JEPA | 动作头通过交叉注意力读取具身动作表示，世界模型分支另行计算特征预测损失（[VLA-JEPA 动作头](../../../lerobot/src/lerobot/policies/vla_jepa/action_head.py#L303)） |

验证两套实现是否等价时，先固定条件 $c$、干净动作 $a$ 和噪声 $\epsilon$，在两种时间约定下构造同一个中间点。核对速度标签和模型实际接收的时间后，从同一噪声张量出发，依次比较换算到同一时间方向的首步速度（或等价地比较在两种约定下步长与速度同时反号、乘积不变的单步位移 $\Delta t\cdot v_\theta$）、积分结束时的动作块和反归一化后的物理命令。

| 首次出现差异的位置 | 优先检查项 |
|---|---|
| 中间点相同，首步位移方向相反 | 核对模型的时间嵌入，比较有符号步长与预测速度的乘积，再按第 2 节的标量示例验证干净端估计 |
| 首步一致，后续积分结果逐渐分离 | 逐步比较时间网格、离散时间桶和各轮复用的 KV 缓存 |
| 模型坐标下的动作一致，物理命令不同 | 检查动作统计量及逆变换，参见 [[algorithms/training/normalization\|归一化]] |
| 仅启用干净前缀后出现差异 | 核对前缀覆盖范围、各动作步的时间条件与注意力可见性，参见 [[algorithms/foundations/attention\|逐位置条件与掩码]] |
