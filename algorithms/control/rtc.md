# 实时动作分块（RTC）：异步重规划中的动作前缀约束

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/control/index|推理调度与真机控制卷]] · [[algorithms/control/scheduling|下一章：动作调度]]

实时动作分块（Real-Time Chunking，RTC）将推理期间预计会执行的旧动作作为新动作块的前缀，以减小异步重规划时的轨迹跳变。[Guided RTC](https://www.physicalintelligence.company/research/real_time_chunking)（`guided`）在采样时根据前缀偏差修正速度场；[Trained RTC](https://arxiv.org/abs/2512.05964)（`trained`）在训练时学习给定前缀下的后续轨迹分布，采样时固定这段前缀。在 LeRobot 0.7.2 中，推理引擎通过 `predict_action_chunk` 向策略传入动作前缀和预计延迟。

## 1. 异步重规划与动作前缀

从采集观测到新动作块返回，控制器仍在执行旧轨迹。例如，推理耗时为 80 ms，期间控制器又提交了 4 个动作，跳过新块的前 4 步即可对齐时间。然而，若两条轨迹分别从杯子的左侧和右侧绕行，即使从采集观测时的姿态出发都可行，新块的第 5 步也可能与刚提交的第 4 个动作相距很远。

### 1.1 前缀长度与预计延迟

RTC 在生成阶段就引入这段重叠轨迹。记单次预测长度为 $P$，动作维度为 $A$，发起预测时旧队列中尚未提交的 $R$ 个动作为 $p_0,\ldots,p_{R-1}$。`execution_horizon` 指定可传给策略的前缀长度 $H$，`inference_delay` 则给出等待期间预计提交的动作步数 $d$。下标从 0 开始，区间左闭右开。取 $P=8,R=6,H=5,d=2$，两种模式的约束如下：

| 新块中的相对步 $i$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 旧块尚未提交的动作 | $p_0$ | $p_1$ | $p_2$ | $p_3$ | $p_4$ | $p_5$ | — | — |
| 传给策略的动作前缀 | $p_0$ | $p_1$ | $p_2$ | $p_3$ | $p_4$ | — | — | — |
| `guided` 的 `LINEAR` 权重 | 1 | 1 | 0.75 | 0.50 | 0.25 | 0 | 0 | 0 |
| `trained` 固定的动作 | $p_0$ | $p_1$ | — | — | — | — | — | — |

预计等待期间将提交 $p_0$ 和 $p_1$，因此新块中第一个可能执行的动作下标为 $i=2$。在这一时刻，通用 `guided` 仍以 0.75 的权重引导新轨迹接近 $p_2$，随后逐步减小旧动作的影响。`trained` 只固定前 $d$ 步，从 $i=2$ 起即可根据新观测和已确定的动作重新规划。返回后实际跳过的步数由控制器确定，详见 [[algorithms/control/scheduling|延迟估计、队列合并与插值]]。

> [!NOTE] 为何 Guided RTC 仍对未执行的 $[d,H)$ 施加软权重
> `guided` 复用未经前缀条件训练的速度场，推理期若只约束 $[0,d)$，难以保证边界 $i=d$ 处自然衔接，容易在首个新执行步出现跳变。在 $[d,H)$ 上设置递减软权重，相当于以新观测响应略慢为代价换取新旧轨迹平顺过渡；而 `trained` 在训练期已显式学习给定前 $d$ 步后的条件分布，因此只需固定 $[0,d)$ 即可从 $i=d$ 起自由重规划。

### 1.2 前缀的坐标与张量形状

动作前缀与图像、指令组成的 Transformer 前缀各有独立的长度、掩码和更新频率。对于相对动作，同一个绝对目标在两次观测下对应的位移可能不同，因此推理引擎须先以新观测中的机器人状态为锚点，重新计算旧目标在模型坐标系中的表示（动作参考系与归一化见 [[algorithms/training/index|数据、优化与微调卷]]）。

记批大小为 $B$。推理引擎先用 `_prepare_continuation` 确定传入策略的动作序列，通用引导处理器 `RTCProcessor.denoise_step` 再将其与当前带噪动作块对齐。下表以模型内部和实际动作维度均为 $A$ 的情形为例（[prediction.py#L77](../../../lerobot/src/lerobot/inference/prediction.py#L77)，[modeling_rtc.py#L172](../../../lerobot/src/lerobot/policies/rtc/modeling_rtc.py#L172)）。

| 阶段 | 张量形状 | 处理规则 |
|---|---|---|
| 读取旧队列 | `[R,A]` | 模型坐标下的动作不带批次维。$R=0$ 时返回 `None`，此时只接受零延迟，首次预测采用普通采样 |
| 构造动作前缀 | `[H,A]` | $R\ge H$ 时截取前 $H$ 行；$0<R<H$ 时重复末行，直至补足 $H$ 行 |
| 对齐带噪动作块 | `[P,A]` 或 `[B,P,A]` | 二维输入临时增加批次维，前缀补零至 `[B,P,A]`，返回时恢复输入的维数 |
| 广播时间权重 | `[1,P,1]` | 沿批次维和动作维广播，时间窗口外各行的权重为零 |

> [!NOTE] 重复末行与补零的作用
> 重复末行使引导窗口内的每一步都有参考动作，`trained` 校验延迟时仍以真实的 $R$ 为准。若绕过推理引擎，直接传入短于 $H$ 的前缀，引导处理器会先缩短有效窗口，再补零以匹配噪声张量。若模型内部的动作维度大于 $A$，补零的额外列也参与权重广播。

## 2. Guided RTC：基于前缀残差的速度修正

### 2.1 干净动作估计与引导方向

π0、π0.5 和 SmolVLA 采用 `NOISE_AT_ONE` 时间约定。记干净动作块为 $a$，噪声为 $\epsilon$，观测条件为 $o$。训练时的插值路径为 $x_t=(1-t)a+t\epsilon$，目标速度为 $\epsilon-a$。采样从 $t=1$ 向 $0$ 积分，步长 $\Delta t<0$。沿当前速度 $v_\theta(x_t,t,o)$ 外推至干净端，可得到动作估计 $\hat a$ 及其相对于旧动作前缀 $p$ 的加权残差 $e$：

$$
\hat a=x_t-t v_\theta,\qquad e=W\odot(p-\hat a).
$$

其中 $W$ 决定各动作步对残差的贡献。由于残差定义在干净端，而积分更新作用于当前的 $x_t$，引导方向由向量–雅可比积 $c=(\partial\hat a/\partial x_t)^\top e$ 给出。令 $\tau=1-t$，在 $0<t<1$ 内，随流时间变化的引导权重 $g(t)$ 与修正后的速度 $v'$ 可写为（[modeling_rtc.py#L216](../../../lerobot/src/lerobot/policies/rtc/modeling_rtc.py#L216)）：

$$
g(t)=\min\left(g_{\max},\,\frac{t}{\tau}\frac{t^2+\tau^2}{t^2}\right)
=\min\left(g_{\max},\,\frac{t}{1-t}+\frac{1-t}{t}\right),
\qquad v'=v_\theta-g(t)c.
$$

代入 Euler 更新式 $x_{t+\Delta t}=x_t+\Delta t\,v'$，引导项对动作的增量为 $-\Delta t\,g(t)c$。由于步长为负，正的修正分量会使更新后的动作值高于原速度给出的结果。实现中用 `nan_to_num` 处理端点处的奇异值，再按 `max_guidance_weight` 限制引导强度，默认 $g_{\max}=10$。

> [!NOTE] 速度减号方向与 $g(t)$ 的端点截断区间
> 在 `NOISE_AT_ONE` 约定下，目标速度 $\epsilon-a$ 指向噪声端，采样沿 $\Delta t<0$ 反向积分；令 $v'=v_\theta-g(t)c$ 后，Euler 增量 $-\Delta t\,g(t)c$ 与残差 $p-\hat a$ 同号，从而将 $x_t$ 拉向旧前缀。系数 $\frac{t}{1-t}+\frac{1-t}{t}$ 关于 $t=0.5$ 对称且最小值为 2，约在 $t<0.092$ 或 $t>0.908$ 区间内触及默认上限 $g_{\max}=10$ 并被截断，防止两端奇异值过度放大单步修正。

以单个动作分量为例，取 $t=0.5,x_t=0.6,v=0.4,p=0.8,W=0.5$，得到 $\hat a=0.4,e=0.2,g=2$。取 $c=e$，则 $v'=0$。当 $\Delta t=-0.1$ 时，引导后的动作值保持为 $0.6$，按原速度更新则为 $0.56$。即使 $W=1$，每次积分也只施加有限的修正，采样结果仍可能与给定前缀有偏差。

> [!NOTE] LeRobot 0.7.2 的计算图与速度符号
> 若梯度经过速度网络，干净动作估计的雅可比矩阵为 $I-t\,\partial v_\theta/\partial x_t$。本地实现先对输入执行 `clone().detach()`，算出 `v_t` 后才为 `x_t` 启用梯度，并将分离后的 `err` 作为 `grad_outputs`。此时求导将速度视作常量，矩阵只剩恒等项，故 $c=e$（[modeling_rtc.py#L177](../../../lerobot/src/lerobot/policies/rtc/modeling_rtc.py#L177)，[modeling_rtc.py#L216](../../../lerobot/src/lerobot/policies/rtc/modeling_rtc.py#L216)）。
>
> 为允许处理器在局部启用梯度并调用 `autograd.grad`，`guided` 的外层推理上下文关闭了 `inference_mode`。函数说明中的干净端外推式使用加号，实际执行的第 220 行使用减号，与上述负步长约定一致（[prediction.py#L51](../../../lerobot/src/lerobot/inference/prediction.py#L51)）。

### 2.2 动作步的权重分布

引导强度 $g(t)$ 随去噪进度变化，$W_i$ 则随动作在块内的相对步 $i$ 变化。设有效窗口的终点为 $h=\min(H,\text{传入前缀行数})$，过渡段起点为 $s=\min(d,h)$。在 $[0,s)$ 内权重均为 1，在 $[h,P)$ 内均为 0。对过渡段 $s\le i<h$，取等距网格去掉两个端点后的值 $u_i=(h-i)/(h-s+1)$。

| `prefix_attention_schedule` | 过渡段 $W_i$ | 当 $s=2,h=5$ |
|---|---|---|
| `ZEROS` | $0$ | 0，0，0 |
| `ONES` | $1$ | 1，1，1 |
| `LINEAR`（默认） | $u_i$ | 0.75，0.5，0.25 |
| `EXP` | $u_i(\exp(u_i)-1)/(e-1)$ | 约 0.488，0.189，0.041 |

> [!NOTE] 过渡段分母加 1 与 `EXP` 衰减更快的含义
> 过渡段 $[s,h)$ 共含 $h-s$ 步，其左侧 $i=s-1$ 权重已为 1、右侧 $i=h$ 权重已为 0。按 $h-s+1$ 等分并去掉两端，使 $u_i$ 严格落在 $(0,1)$ 内（如 $s=2,h=5$ 时取 $3/4,2/4,1/4$），避免端点重复取 1 或 0 而等效改写窗口边界。在 $(0,1)$ 上 `EXP` 恒低于 `LINEAR`（首步由 0.75 降至约 0.488），可更快释放旧前缀约束以响应新观测。

尽管参数名中含有 `attention`，这些权重直接乘在动作残差上，Transformer 的注意力矩阵保持不变。当 $d>0$ 时，`ZEROS` 仍保留前 $s$ 行的单位权重；`ONES` 也只覆盖到 $h$ 之前。当 $d\ge h$ 时，过渡段为空，四种方案等价。若没有动作前缀，处理器直接调用原去噪器（[modeling_rtc.py#L255](../../../lerobot/src/lerobot/policies/rtc/modeling_rtc.py#L255)）。

> [!WARNING] 流时间与速度的方向须同时转换
> Evo1 将噪声端设在 $t=0$，以正步长积分。为复用通用引导处理器，共享积分器以 $1-t$ 和 $-v$ 调用 RTC，再将返回的速度取负，恢复原来的积分方向。若只翻转时间，外推得到的干净动作估计就会偏向相反方向（[evo1/flow_matching.py#L451](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L451)，[common/flow_matching.py#L382](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L382)）。

## 3. Trained RTC：以干净动作前缀为条件的流匹配

Training-Time Action Conditioning 将等待期间已确定的动作与当前观测共同作为生成条件。训练时，[[algorithms/vla/pi05|π0.5]] 从示范轨迹中随机选取一段前缀，保留其干净动作，只对后缀加噪。这样，同一条示范可以对应多种等待时长，模型学习的是给定观测和已确定动作后，剩余轨迹的条件分布。

### 3.1 逐动作步的流时间与损失归约

训练参数 `policy.rtc_training_max_delay` 指定最大延迟 $D$，配置要求 $0\le D<P$，默认 $D=0$。推理模式由 `rtc.mode` 单独选择。训练时，设 $b$ 为样本下标，$i$ 为动作步下标，π0.5 的 `forward` 按下表构造前缀掩码和逐步流时间（[configuration_pi05.py#L77](../../../lerobot/src/lerobot/policies/pi05/configuration_pi05.py#L77)）。

| 阶段 | 形状 | 计算与含义 |
|---|---|---|
| 采样前缀长度 | `[B]` → `[B,P]` | 独立抽取 $d_b\sim\mathrm{Uniform}\{0,\ldots,D\}$，令 $M_{bi}=[i<d_b]$。采样包含 0 和 $D$；若 $D=0$，直接返回 `None`（[modeling_pi05.py#L126](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L126)） |
| 采样流时间 | `[B]` | 默认 $t_b=0.999\,\mathrm{Beta}(1.5,1)+0.001$，每条轨迹的后缀共享一个流时间（[configuration_pi05.py#L62](../../../lerobot/src/lerobot/policies/pi05/configuration_pi05.py#L62)） |
| 构造带噪动作 | `[B,P]` → `[B,P,1]` | 有掩码时令 $t_{bi}=(1-M_{bi})t_b$，沿动作维广播后得到 $x_{bi}=(1-t_{bi})a_{bi}+t_{bi}\epsilon_{bi}$（[flow_matching.py#L232](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L232)） |
| 编码时间条件 | 每个动作步一组条件 | 对 $t_{bi}$ 做正弦嵌入和 MLP 映射，得到动作专家的 AdaRMS 条件。前缀的零时间表明该步输入为干净示范动作（[modeling_pi05.py#L824](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L824)） |

速度预测仍以 $\epsilon-a$ 为目标，先计算逐元素平方误差。策略层将误差张量裁回真实动作维度 $A$，再用 `prefix_mask | pad.time.action` 排除干净前缀和超出回合末尾的补帧。记 $V_{bi}$ 为剩余有效步的指示量，$k$ 为动作分量下标，默认损失按全批有效标量数归约（[modeling_pi05.py#L926](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L926)，[modeling_pi05.py#L1587](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1587)）：

$$
\mathcal L=\frac{\sum_{b,i,k} V_{bi}\left(v_{\theta,bik}-(\epsilon_{bik}-a_{bik})\right)^2}
{\max(1,A\sum_{b,i}V_{bi})}.
$$

> [!NOTE] 前缀步为何同时置零流时间并排除出损失
> 将前缀步流时间设为 $t_{bi}=0$，使输入直接等于干净示范 $x_{bi}=a_{bi}$，同时通过逐动作步 AdaRMS 告知动作专家这些位置属于已确定的条件而非待去噪状态。由于噪声 $\epsilon_{bi}$ 未进入前缀输入、且推理期前缀会被直接覆写，若继续用 $\epsilon_{bi}-a_{bi}$ 监督前缀步，模型只能拟合不可观测的随机噪声；用 `prefix_mask` 屏蔽前缀可使梯度集中在噪声后缀的条件速度场上。

设 $B=2,P=5,A=2,D=2$，两条样本抽到的前缀长度为 $(2,0)$。第一条样本末尾另有一步补帧，只有下标为 2、3 的动作有效，共 4 个标量；第二条样本的 5 步均有效，共 10 个标量。若两条样本中每个有效元素的平方误差分别为 4 和 1，默认损失为 $(4\times4+10\times1)/14=13/7$。

若设置 `reduction="none"`，逐样本归约返回 `[4,1]`，再等权平均得到 2.5。此时第一条样本的权重从 $4/14$ 增至 $1/2$。因此，采用样本加权训练时，即使给各样本指定相同的权重，短后缀对损失的贡献也可能高于默认归约。归约分母的下限为 1，全部动作步都被排除的样本在逐样本结果中取零（[modeling_pi05.py#L140](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L140)）。

### 3.2 推理时的硬前缀约束

推理时，`PI05Pytorch.sample_actions` 按 `rtc_config.mode` 选择采样路径。`trained` 要求检查点经过相应训练。当 $d>0$ 时，布尔掩码只选中 $i<d$ 的动作步。为使前缀在每次速度求值时都与训练条件一致，采样器在 Euler 更新前后各写入一次给定动作（[modeling_pi05.py#L977](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L977)，[flow_matching.py#L370](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L370)）：

```text
x ← 初始噪声
对每个 Euler 步 (t, Δt)：
    x[:, :d, :] ← p[:, :d, :]
    前 d 步的流时间设为 0，其余动作步的流时间设为 t
    v ← 根据观测、x 和逐动作步的流时间预测条件速度
    x ← x + Δt · v
    x[:, :d, :] ← p[:, :d, :]
返回 x
```

最后一次覆盖保证返回块的前 $d$ 行与给定动作完全一致。这条采样路径省去了引导所需的梯度计算，`max_guidance_weight` 和四种过渡权重仅用于通用 `guided` 分支。例如，当 $D=2$ 且 $P\ge9$ 时，将 $H$ 从 5 增至 7 仍满足下节的窗口限制。只要保持 $d=2$，固定的仍是前两行。

> [!NOTE] 硬前缀的形状校验
> 构造掩码前，`_prepare_trained_rtc_prefix` 会检查前缀数值是否有限、批大小是否匹配、行数是否足以覆盖 $d$，以及动作维度是否超过模型内部维度。批大小为 1 的前缀可扩展到整个批次，模型额外的动作列用零补齐（[modeling_pi05.py#L76](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L76)）。

### 3.3 部署窗口与延迟上限

训练配置只要求最长前缀短于动作块；部署时还须在前缀窗口内外各保留至少 $D$ 步。因此，训练配置有效并不保证存在可用的部署窗口。例如，$P=8,D=5$ 满足训练条件，部署时却要求 $H$ 同时不小于 5 且不大于 3。推理引擎在以下三个阶段分别检查这些约束：

> [!NOTE] 为何部署窗口同时要求 $H\ge D$ 与 $H\le P-D$
> 下界 $H\ge D$ 保证延迟达到训练上限 $D$ 时，前缀窗口仍足以向策略提供完整的前 $D$ 步旧动作；上界 $H\le P-D$ 则确保前缀窗口之外仍保留至少 $D$ 步新规划动作，用于推进执行并为下一轮异步推理留出缓冲（本地 rollout 同时要求 `queue_threshold` $\ge D$）。两项边界合立导出 $P\ge 2D$，是仅校验 $D<P$ 的训练阶段不会自动保证的部署条件。

| 阶段 | `trained` 的约束 | 依据 |
|---|---|---|
| 部署配置 | 本地和服务端均要求 $D>0,\ D\le H\le P-D$，可行窗口存在的条件为 $P\ge2D$ | 本地 rollout 还要求 `queue_threshold` 至少为 $D$（[configuration_rtc.py#L29](../../../lerobot/src/lerobot/policies/rtc/configuration_rtc.py#L29)，[context.py#L119](../../../lerobot/src/lerobot/rollout/context.py#L119)） |
| 发起预测 | $0\le d\le\min(D,R,H)$ | 复制末行可补足形状，实际可用的旧动作仍只有 $R$ 步（[prediction.py#L145](../../../lerobot/src/lerobot/inference/prediction.py#L145)） |
| 接收结果 | 有旧动作时，实测耗时折算的步数和实际提交步数均须小于或等于 $\min(d,D)$ | 取两者的较大值校验，越界即丢弃返回块（[execution.py#L476](../../../lerobot/src/lerobot/inference/execution.py#L476)） |

> [!WARNING] 实际提交步数超过条件长度
> 若预计等待 2 步，实际却提交了 3 步，模型生成新块时仍可自由选择第 3 步。此时即使旧动作充足，返回块也会被丢弃。增大 $H$ 只能扩展可提供的前缀；若实际延迟持续超过训练上限 $D$，应缩短推理周转时间、降低策略频率，或改用策略支持的 `guided` 模式。

## 4. 不同策略的前缀处理方式

推理引擎依据策略声明协商 `rtc_guided` 和 `rtc_trained` 两种执行模式。`rtc_guided` 统一了传入动作前缀和预计延迟的接口，各策略对前缀的处理方式仍有差异。判断时间权重是否有效，关键在于采样器是否调用了第 2 节的通用速度修正过程（[pretrained.py#L474](../../../lerobot/src/lerobot/policies/pretrained.py#L474)）。

| 策略 | 采样路径与适用条件 |
|---|---|
| π0、π0.5、SmolVLA、Evo1 | 共用 Euler 积分器和通用速度修正，π0.5 另支持第 3 节的 `trained` 路径（[modeling_pi0.py#L704](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L704)，[modeling_smolvla.py#L812](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L812)） |
| FineART-VLA | 继承 π0.5 的采样机制，含语言因果标记的分支也将 RTC 参数传回父类采样器（[modeling_fineart_vla.py#L1601](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1601)，[modeling_fineart_vla.py#L248](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L248)） |
| LingBot-VLA v2 | 启用 RTC 且有前缀时，绕过整段 CUDA 图回放，在逐步去噪循环中冻结参数、单独调用引导，再将速度转回原精度（[modeling_lingbot_vla_v2.py#L1178](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1178)） |
| MolmoAct2 | 仅连续动作模式声明支持 RTC，声明的预测长度为 `n_action_steps`。独立采样循环自行转换时间与速度方向（[modeling_molmoact2.py#L635](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L635)，[modeling_molmoact2.py#L1883](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1883)） |

> [!NOTE] FineART-VLA 的训练分支
> 只有在批次中同时缺少 `text_labels` 和 `predict_actions`，且未启用 FAST 动作损失时，训练才直接调用 π0.5 的 `forward`。为判断检查点是否接受过硬前缀训练，需结合训练批次的字段与损失配置，确认实际采用的训练分支（[modeling_fineart_vla.py#L791](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L791)）。

### 4.1 GR00T N1.7 的逐步速度缩放

GR00T N1.7 将有效前缀末尾的 $h$ 步复制到新块开头，以此初始化重叠区。冻结步数由预计延迟 $d$ 截断到 $[0,h]$ 得到，冻结区的速度乘以 0，重叠区以外的速度乘以 1。设重叠区内尚有 $m$ 步未冻结，令 $r$ 为 `rtc_ramp_rate`（默认值为 6），则过渡段中第 $j=1,\dots,m$ 步的速度乘以下列系数（[groot_n1_7.py#L677](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L677)）：

$$
\frac{1-\exp(-rj/(m+1))}{\max(1-\exp(-r),10^{-8})},
$$

其中，越靠近冻结区的动作步，速度缩放系数越小，初始复制的动作在积分过程中保留得越多。随着 $j$ 增大，系数逐渐增大，模型可以对旧动作作更大幅度的调整。通用 `guided` 的 `EXP` 权重则沿过渡段递减，逐步减弱旧轨迹残差对速度的修正。

> [!WARNING] 尾部全零动作与相对动作
> GR00T N1.7 在确定重叠长度 $h$ 前会忽略尾部全零行。若合法轨迹恰好以全零动作结束，这些动作也会被当作填充而略去。此外，原生相对动作依赖旧观测锚点和逐时间步的归一化统计量，直接复用可能使动作方向出错，因此该分支关闭原生前缀约束（[modeling_groot.py#L368](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L368)）。

### 4.2 NAT-VLA 的离散动作前缀

NAT-VLA 在动作维度不超过 `group_width` 时声明支持 RTC。每个潜变量（latent）对应一段连续动作，因此整块预测时，策略将 $d$ 向上取整到最近的完整潜变量边界。所得前缀须短于目标块，且传入的旧动作必须足以覆盖这段前缀，否则生成过程从空前缀开始（[modeling_nat_vla.py#L173](../../../lerobot/src/lerobot/policies/nat_vla/modeling_nat_vla.py#L173)，[nat_tokenizer.py#L50](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L50)）。

例如，完整潜变量的边界依次为 8、16、24、32 步，延迟为 9 步时，最短可用前缀为 16 步。即使旧队列还有 20 步动作，若推理引擎只传入 $H=10$ 步，策略仍无法取得 16 步前缀。取得足够的动作后，分词器重复末行补足整块，重新编码并只保留前缀对应的 token（[nat_tokenizer.py#L101](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L101)）。

在训练阶段，NAT-VLA 采用动作 token 的交叉熵与 z-loss，推理时根据已有 token 续写离散序列（[modeling_nat_vla.py#L139](../../../lerobot/src/lerobot/policies/nat_vla/modeling_nat_vla.py#L139)）。相比之下，π0.5 在连续动作空间中以干净前缀为条件学习速度场。除整块预测外，NAT-VLA 的 `select_action` 还支持按固定的 `rtc_steps` 进行双流预取，详见 [[algorithms/vla/nat|NAT 的流式解码]]。

> [!NOTE] 离散动作前缀的量化粒度与回退条件
> 连续流匹配可按单步掩码精确约束前 $d$ 步，而离散自回归策略只能在已编码的 token 边界处续写；每个潜变量对应一整段连续动作（如 8 步），故 $d$ 必须向上取整到完整边界，并先将旧动作重复末行补足整块再经分词器重编码，才可截取前缀 token。若 $H$ 或旧队列剩余步数 $R$ 短于取整后的边界（如 $d=9$ 需 16 步而 $H=10$），生成会直接回退为空前缀，使新旧轨迹失去衔接约束。

## 5. 模式选择与衔接误差诊断

已有普通流匹配权重且允许前缀存在少量偏差时，可先检查 `supports_rtc()` 的返回值和 `predict_action_chunk` 的参数签名，再选用 `guided`。若任务要求前几步严格固定，适合采用 `trained`。此时需确认检查点实际经过干净前缀训练，并用部署时的等待步数分布检验训练上限和前缀窗口是否足够。

| 适用路径 | 参数 | 默认值 | 对前缀约束的作用 |
|---|---|---|---|
| 通用 `guided` | `prefix_attention_schedule` | `LINEAR` | 控制各动作步的残差权重，过渡段为空时四种方案等价 |
| 通用 `guided` | `max_guidance_weight` | 10 | 限制各积分步的引导强度，仅当引导权重受到截断时，提高上限才会改变该步的修正量 |
| π0.5 训练 | `policy.rtc_training_max_delay` | 0 | 指定训练时采样的最大前缀长度；默认关闭干净前缀训练 |
| GR00T N1.7 | `rtc_ramp_rate` | 6 | 控制重叠区内速度缩放系数的增长快慢，冻结步数由预计延迟和重叠长度决定 |

> [!NOTE] 策略的 RTC 能力声明
> 策略基类的 `supports_rtc()` 默认返回 `False`。例如，π0-FAST 的配置中虽有 `rtc_config` 字段，初始化处理器时也会读取该配置，但策略仍沿用基类的能力声明。选择执行模式时应以策略实际声明的能力为准（[pretrained.py#L414](../../../lerobot/src/lerobot/policies/pretrained.py#L414)，[modeling_pi0_fast.py#L977](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L977)）。

若轨迹在衔接处跳变，先将模型收到的前缀按当前关节状态还原为绝对目标，与旧队列中对应时刻的目标逐步比较，再核对本次预计延迟 $d$ 与实际提交步数。若前缀已发生坐标错位，增大引导权重会使新轨迹进一步靠近错误目标。两套动作坐标的转换过程见 [[architecture/runtime/inference|推理引擎与动作块契约]]。

确认坐标和时间对齐后，可启用通用 `guided` 的调试跟踪。对同一动作步，先检查 `weights` 是否符合预期的过渡曲线，再观察每次去噪时的加权残差 `err` 和修正方向 `correction`，最后结合 `guidance_weight` 判断速度修正的实际幅度（[modeling_rtc.py#L242](../../../lerobot/src/lerobot/policies/rtc/modeling_rtc.py#L242)）。
