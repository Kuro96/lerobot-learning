# 实时动作分块：让新轨迹接上正在执行的动作
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|方法卷]] · [[algorithms/control/scheduling|下一章：动作调度]]

机器人正从杯子左侧绕过去。此时拍照，模型用 80 ms 算出新轨迹，控制器在这段时间里又提交了四个动作。即使新轨迹从照片里的姿态出发完全可行，它也可能选择从右侧绕行。直接跳过新轨迹的前四步，只校正了时间，两个方案在第五步仍会分叉。

Real-Time Chunking（RTC）把**等待期间预计会执行的旧动作**交给模型，让它在生成新轨迹时就看到这段约束。这个问题有两个层次：模型怎样利用前缀，本章推导；动作实际走了几步、返回结果从哪一行开始播，见 [[algorithms/control/scheduling|延迟估计、队列合并与插值]]。

## 一张时间表，两种前缀

设每次预测 $P$ 步，动作宽度为 $A$，旧队列在发起预测时还有 $R$ 步。$H$ 是 `execution_horizon`，即本次可提供的前缀长度；$d$ 是 `inference_delay`，即估计的等待步数。下标从零开始，区间右端开。取 $P=8,R=6,H=5,d=2$：

```text
新块的相对位置        0   1   2   3   4   5   6   7
旧块未提交部分       p0  p1  p2  p3  p4  p5
发送给策略的前缀     p0  p1  p2  p3  p4
guided，LINEAR 权重   1   1  .75 .50 .25  0   0   0
trained，固定值      p0  p1   ·   ·   ·   ·   ·   ·
```

`guided` 的连续流模型在采样时逐步修正速度；`trained` 的 PI0.5 在训练时学会从给定的干净动作续写，采样时只固定前 $d$ 行。这里的前缀都是动作。图像、指令组成的 Transformer 上下文也叫 prefix，两者长度、掩码和更新频率各自独立。

[调用边界 `_prepare_continuation`](../../../lerobot/src/lerobot/inference/prediction.py#L77) 接受未加批次维的模型坐标 `[R,A]`。相对动作须先按新观测重锚。`R=0` 时返回 `None`，非零延迟会被拒绝；`0<R<H` 时重复末行至 $H$，再取前 $H$ 行。`trained` 仍按真实 $R$ 校验 $d$。这和模型内部为了匹配噪声张量而做的零填充是两个步骤：前者决定有意义的时间窗口，后者对齐计算形状。首次预测没有历史，走普通采样。

## Guided：从干净端残差推回速度

以 PI0、PI0.5 和 SmolVLA 用的 `NOISE_AT_ONE` 为例。$a$ 是干净动作，$\epsilon$ 是噪声，训练路径为 $x_t=(1-t)a+t\epsilon$，目标速度为 $\epsilon-a$。从 $t=1$ 往 $0$ 积分，步长 $\Delta t<0$。若把当前速度 $v_\theta(x_t,t,o)$ 一直外推到干净端，得到

$$
\hat a=x_t-t v_\theta,\qquad e=W\odot(p-\hat a).
$$

这里 $p$ 为上一块的剩余动作。`RTCProcessor.denoise_step` 接受 `[P,A]` 或 `[B,P,A]`，对齐前缀到 `[B,P,A]`，再让 `[1,P,1]` 的 $W$ 沿批次和动作列广播。若直接传入比 $H$ 短的前缀，处理器会先缩短有效窗口。补到模型内部宽度的额外列也参加广播，时间窗口外的行权重为零。见 [实际形状与补齐](../../../lerobot/src/lerobot/policies/rtc/modeling_rtc.py#L172)。

沿着减小前缀偏差的方向，可以用向量–雅可比积 $c=(\partial\hat a/\partial x_t)^\top e$ 修正速度。令 $\tau=1-t$，在 $0<t<1$ 内，[权重和返回值](../../../lerobot/src/lerobot/policies/rtc/modeling_rtc.py#L216) 可化为

$$
g(t)=\min\left(g_{\max},\,\frac{t}{\tau}\frac{t^2+\tau^2}{t^2}\right)
=\min\left(g_{\max},\,\frac{t}{1-t}+\frac{1-t}{t}\right),
\qquad v'=v_\theta-g(t)c.
$$

源码用 `nan_to_num` 处理奇异值并取上限，默认 $g_{\max}=10$。Euler 更新 $x_{t+\Delta t}=x_t+\Delta t\,v'$。由于步长为负，正残差会把更新推向较大的动作值。比如某列 $t=0.5,x_t=0.6,v=0.4,p=0.8,W=0.5$，有 $\hat a=0.4,e=0.2,g=2$。取 $c=e$，则 $v'=0$；若 $\Delta t=-0.1$，本步保留 $0.6$，原速度会走到 $0.56$。即使 $W=1$，这也只是一次有限修正。

**为什么算例取 $c=e$？** [原始 RTC 工作](https://www.physicalintelligence.company/research/real_time_chunking) 的引导思路可以写成上面的雅可比积。若对整个速度网络求导，矩阵包含 $I-t\,\partial v_\theta/\partial x_t$。本地 0.7.2 [先 `clone().detach()`](../../../lerobot/src/lerobot/policies/rtc/modeling_rtc.py#L177)，[先算 `v_t`，随后才给 `x_t` 开梯度](../../../lerobot/src/lerobot/policies/rtc/modeling_rtc.py#L216)，并把 `err` 分离后作为 `grad_outputs`。按这条执行顺序，通常的去噪器没有记录从该输入到 `v_t` 的梯度路径，雅可比只剩显式的恒等项。计算图仍要支持 `autograd.grad`，因此 [guided 的外层上下文](../../../lerobot/src/lerobot/inference/prediction.py#L51) 特意关掉 `inference_mode`，保留内部局部启用梯度的能力。阅读函数说明时还要核对符号：说明中的加号与第 220 行实际执行的减号不同。

### 四种时间权重

设有效终点 $h=\min(H,\text{传入前缀行数})$，起点 $s=\min(d,h)$。在 $[0,s)$ 内权重均为 1，在 $[h,P)$ 内均为 0。过渡段 $s\le i<h$ 令 $u_i=(h-i)/(h-s+1)$，它取等距网格去掉两个端点后的值。

| `prefix_attention_schedule` | 过渡段 $W_i$ | 当 $s=2,h=5$ |
|---|---|---|
| `ZEROS` | $0$ | 0，0，0 |
| `ONES` | $1$ | 1，1，1 |
| `LINEAR`（默认） | $u_i$ | 0.75，0.5，0.25 |
| `EXP` | $u_i(\exp(u_i)-1)/(e-1)$ | 约 0.488，0.189，0.041 |

[权重生成实现](../../../lerobot/src/lerobot/policies/rtc/modeling_rtc.py#L255) 把权重乘在动作残差上。调这个配置不会改变 Transformer 的注意力矩阵。`ZEROS` 在 $d>0$ 时仍保留最前面 $s$ 行，`ONES` 也只覆盖到 $h$。若 $d\ge h$，过渡段消失，四种选择相同；若没有传入前缀，处理器直接调用原去噪器。

时间方向也要成对转换。Evo1 的噪声在 $t=0$，其 [采样器](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L451) 进入 [共享积分器](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L382) 后，以 $1-t$ 和 $-v$ 调用 RTC，再把返回速度取负，按自己的正步长积分。只翻转时间会使干净端估计指错方向。

## Trained：把等待时间放进训练分布

[Training-Time Action Conditioning](https://arxiv.org/abs/2512.05964) 的关键问题是：能否让网络直接看到等待期间已确定的动作，并学习剩余轨迹的条件分布？本地实现可从 [[algorithms/vla/pi05|PI0.5]] 的 `forward` 追踪到逐动作时间条件和损失归约。训练开关是 **`policy.rtc_training_max_delay`**，记为 $D$；推理时另选 `rtc.mode`。默认 $D=0$，配置要求 $0\le D<P$，见 [PI05Config](../../../lerobot/src/lerobot/policies/pi05/configuration_pi05.py#L77)。

1. 对每个样本独立抽 $d_b\sim\mathrm{Uniform}\{0,\ldots,D\}$，构造 $M_{bi}=[i<d_b]$。`D=0` 直接返回空掩码（`None`）。[采样实现](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L126) 包含最大值 $D$，也保留无前缀样本。
2. PI0.5 [默认时间分布](../../../lerobot/src/lerobot/policies/pi05/configuration_pi05.py#L62) 为 $t_b=0.999\,\mathrm{Beta}(1.5,1)+0.001$。有掩码时，时间从 `[B]` 展开为 `[B,P]`，$t_{bi}=(1-M_{bi})t_b$。以 `[B,P,1]` 广播得到 $x_{bi}=(1-t_{bi})a_{bi}+t_{bi}\epsilon_{bi}$。前缀直接取示范动作，后缀同一条轨迹共享一个噪声时间。见 [流匹配输入](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L232)。
3. [动作专家](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L824) 对时间做正弦嵌入和 MLP 映射，得到按位置变化的 AdaRMS 条件。模型既读到前缀数值，又通过零时间知道这些位置是干净的。[逐元素均方误差](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L926) 仍以 $\epsilon-a$ 为目标。
4. [策略层](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1587) 先裁回真实动作宽度 $A$，再用 `prefix_mask | pad.time.action` 排除干净前缀和越过 episode 末尾的补帧。记有效位置为 $V_{bi}$，默认损失为

$$
\mathcal L=\frac{\sum_{b,i,k} V_{bi}\left(v_{\theta,bik}-(\epsilon_{bik}-a_{bik})\right)^2}
{\max(1,A\sum_{b,i}V_{bi})}.
$$

设 $B=2,P=5,A=2,D=2$，本次抽到 $(2,0)$，第一条末尾另有一步补帧。第一条有效位置为 2、3，第二条五步全有效。若每个有效元素误差平方分别为 4 和 1，默认结果为 $(4\times4+10\times1)/14=13/7$。`reduction="none"` 则给出 `[4,1]`，再对样本等权平均是 2.5。两种归约对短后缀的权重不同，接样本加权训练时应明确选哪一个。[归约源码](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L140) 把分母下限设为 1，全被排除的样本在逐样本结果中贡献零。

### 推理时的硬约束

[PI05Pytorch.sample_actions](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L977) 按 `rtc_config.mode` 分支。`trained` 要求兼容检查点，调用 [`_prepare_trained_rtc_prefix`](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L76) 检查有限值、批次、长度和列数，必要时扩展单批次、给模型的额外列补零。只有 $i<d$ 的行进入布尔掩码。每个 [Euler 步](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L370) 都执行以下操作：

```text
把 x 的前 d 行覆盖为 p
把对应的模型时间设为干净端 0，其余行使用当前时间
计算普通条件速度 v，令 x ← x + Δt · v
再次把 x 的前 d 行覆盖为 p
```

最后一次覆盖保证采样结果也满足约束。这个分支省去了引导的梯度计算。把 $H$ 从 5 提到 7 而保持 $d=2$，固定的仍是两行；`max_guidance_weight` 和四种过渡权重只参与通用 `guided` 分支。

部署还有三道界限：

- [本地和服务端共用的准入条件](../../../lerobot/src/lerobot/policies/rtc/configuration_rtc.py#L29) 是 $D>0,\ D\le H\le P-D$。需要 $P\ge2D$ 才存在这样的窗口。比如 $P=8,D=5$ 能通过训练配置，部署无可行窗口。本地 rollout [另查 `queue_threshold` 至少为 $D$](../../../lerobot/src/lerobot/rollout/context.py#L119)。
- [单次预测](../../../lerobot/src/lerobot/inference/prediction.py#L145) 要求 $0\le d\le\min(D,R,H)$。复制末行无法增加真实覆盖量。
- [接收结果](../../../lerobot/src/lerobot/inference/execution.py#L476) 时，若有旧动作，实测耗时折算步数和实际提交步数都须落在本次条件长度与训练上限内。估计两步却实际走了三步，第三步在生成时是自由变量，返回块会被丢弃。提高 $H$ 只能改善前缀容量；持续超出 $D$ 时要缩短周转时间、降低策略频率，或改用兼容的 guided 模式。

## 同一个执行模式，模型怎样读前缀

引擎依据 [策略声明](../../../lerobot/src/lerobot/policies/pretrained.py#L474) 协商 `rtc_guided` 和 `rtc_trained`。`rtc_guided` 约定了调用参数，具体如何利用前缀由策略决定。比较以下实现，可以判断调权重是否有效。

| 策略 | 进入采样器后的路径 |
|---|---|
| [PI0](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L704)、[SmolVLA](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L812)、PI0.5、Evo1 | 共享 Euler 积分与通用速度修正。PI0.5 另有前述 `trained` 路径。 |
| [FineART-VLA](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1601) | 继承 PI0.5，含语言因果标记的分支也把 RTC 参数传回 [父类采样器](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L248)。[训练](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L791) 仅在没有 `text_labels`、`predict_actions` 且未启用 FAST 损失时直接用父类 `forward`。判断检查点的硬前缀训练经历时要查实际训练分支。 |
| [LingBot-VLA v2](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1178) | 有前缀且启用 RTC 时绕过整段 CUDA 图回放，在逐步循环中冻结参数、单独调用引导，并转回原精度。 |
| [MolmoAct2](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L635) | 仅连续动作模式声明 RTC。其 [独立循环](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1883) 自行翻时间和速度；声明的预测长度是 `n_action_steps`。 |

另有两类策略从生成过程本身约束前缀：

**GR00T N1.7：从旧动作初始化，再控制每行的更新速度。** [包装器](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L368) 忽略尾部全零行，限制重叠长度 $h$，把冻结长度截到 $[0,h]$。原生相对动作分支因旧锚点和逐时间步统计量的差异而关闭原生前缀。全零恰好是合法结尾时，按值识别填充也会把这些行略去。[动作头](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L677) 把旧动作尾部复制到开头，冻结区的速度乘 0，区外乘 1。中间 $m$ 行第 $j=1,\dots,m$ 行乘

$$
\frac{1-\exp(-rj/(m+1))}{\max(1-\exp(-r),10^{-8})},
$$

其中 `rtc_ramp_rate` 默认 6。这里逐渐放开的是速度更新幅度，和 `EXP` 对旧轨迹残差逐渐减权的含义不同。

**NAT-VLA：把已确定动作编码成生成前缀。** [直接预测](../../../lerobot/src/lerobot/policies/nat_vla/modeling_nat_vla.py#L173) 要求动作宽度不超过 `group_width` 才声明 RTC。它在 [完整 latent 边界](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L50) 中找第一个覆盖 $d$ 的长度；该长度要短于目标块且能从传入前缀取出，否则从空前缀开始。例如可选边界为 8、16、24、32，延迟 9 步会选择 16。即使有 20 步旧动作，若外层只传 $H=10$ 步，策略仍凑不出 16 步前缀。取到前缀后，分词器 [重复末行、重编码并保留对应 token](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L101)。`select_action` 另有固定 `rtc_steps` 的双流预取，见 [[algorithms/vla/nat|NAT 的流式解码]]。该路径的训练信号来自 [动作 token 交叉熵与 z-loss](../../../lerobot/src/lerobot/policies/nat_vla/modeling_nat_vla.py#L139)，和 PI0.5 的干净前缀流匹配分属两种机制。

## 选择与定位

已有普通流匹配权重、能接受柔性衔接时，先查 `supports_rtc()` 和 `predict_action_chunk` 签名，再用 guided。只有 `rtc_config` 字段的策略也可能沿用 [默认的 `supports_rtc=False`](../../../lerobot/src/lerobot/policies/pretrained.py#L414)，例如 [PI0-FAST 的处理器初始化](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L977) 并未给它声明 RTC 能力。要让前几步严格固定，应先确认兼容权重的训练路径和实际等待分布，再选 trained。

如果轨迹在衔接处跳变，先对照模型收到的前缀、当前关节状态与旧绝对目标；再查本次 $d$ 和实际提交步数。通用 guided 可开 [调试跟踪](../../../lerobot/src/lerobot/policies/rtc/modeling_rtc.py#L242)，逐步看 `weights`、`err`、`correction` 和 `guidance_weight`。若输入前缀本身已错位，增大引导会加强错误目标。追踪两套动作坐标如何产生，见 [[architecture/inference|推理引擎与动作块契约]]。
