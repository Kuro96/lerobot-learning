# VQ-BeT：动作块的残差向量量化与连续修正

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/imitation/index|模仿学习卷]] · [[algorithms/imitation/multitask|下一章：Multi-Task DiT]]

VQ-BeT 将多模态示教中的动作块回归分解为离散选码与连续修正（[Behavior Generation with Latent Actions，ICML 2024](https://arxiv.org/abs/2403.03181) 第 3.2、3.3 节）。模型先用两层残差向量量化将动作块编码为一对编号，再训练因果 Transformer 根据观测历史预测码对和逐步偏移（[两阶段示意图](https://sjlee.cc/vq-bet/)）。LeRobot 0.7.2 的训练入口为 `VQBeTPolicy.forward`（[modeling_vqbet.py#L160](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L160)）。

## 1. 输入输出与数据契约

记当前帧为 $t$，批大小为 $B$，单步动作维度为 $D$。LeRobot 0.7.2 要求每帧观测包含且仅包含一路相机图像，并提供机器人本体状态 `observation.state`。默认预处理保留图像原有的像素取值范围，按各维的最小值和最大值归一化状态与动作（[configuration_vqbet.py#L154](../../../lerobot/src/lerobot/policies/vqbet/configuration_vqbet.py#L154)，[modeling_vqbet.py#L324](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L324)）。

| 时间参数 | 符号 | 默认值 | 含义 |
|---|---:|---:|---|
| `n_obs_steps` | $O$ | 5 | 观测历史长度，含当前帧 |
| `n_action_pred_token` | $P$ | 3 | 从当前帧起的动作查询数，含当前查询和 $P-1$ 个未来查询 |
| `action_chunk_size` | $W$ | 5 | 每个查询预测的动作步数，也是一次入队的步数 |

每个动作查询对应一个以该时刻为起点、长度为 $W$ 的窗口。除当前和未来的 $P$ 个查询外，训练时还为前 $O-1$ 个历史时刻各设置一个查询。相邻窗口的起点相隔一帧，因此每增加一个查询只需追加一帧动作。取默认值 $O=5,P=3,W=5$，查询总数 $Q$ 与所需动作序列长度 $L$ 分别为（[configuration_vqbet.py#L82](../../../lerobot/src/lerobot/policies/vqbet/configuration_vqbet.py#L82)）：

$$
Q=O+P-1=7,\qquad L=Q+W-1=11.
$$

默认观测覆盖 $t-4$ 到 $t$，示教动作覆盖 $t-4$ 到 $t+6$。从 0 开始编号，窗口 $i$ 的第 $j$ 步对应动作序列的第 $i+j$ 帧。模型预存形状为 $[Q,W]$ 的索引表 $I_{ij}=i+j$，据此将 $[B,11,D]$ 的动作序列展开为 $[B,7,5,D]$，相邻窗口共享 4 步动作（[configuration_vqbet.py#L177](../../../lerobot/src/lerobot/policies/vqbet/configuration_vqbet.py#L177)，[modeling_vqbet.py#L338](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L338)）。

| 查询下标 | 动作帧相对 $t$ 的偏移 | 最晚可见的观测偏移 | 窗口用途 |
|---|---|---|---|
| 0 | $-4,-3,-2,-1,0$ | $-4$ | 历史监督 |
| 1、2、3 | 分别从 $-3,-2,-1$ 开始的 5 步 | 各自的起点 | 历史监督 |
| 4 | $0,1,2,3,4$ | $0$ | 当前监督，推理时整段进入动作队列 |
| 5 | $1,2,3,4,5$ | $0$ | 未来监督 |
| 6 | $2,3,4,5,6$ | $0$ | 未来监督 |

> [!WARNING] 窗口重叠与回合边界的重复计数
> 展开后，11 帧动作依次出现 $1,2,3,4,5,5,5,4,3,2,1$ 次，合计 35 次。例如，当前动作同时参与窗口 0 至 4 的重建与回归。两个阶段均未用 `pad.time.action` 排除回合边界处复制的动作。若回合末尾夹爪长时间闭合，可按窗口起点在回合中的位置统计补齐帧数，估计重复计数对闭合模式频率的影响（[modeling_vqbet.py#L459](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L459)，[modeling_vqbet.py#L406](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L406)）。

## 2. 模型结构与信息流

### 2.1 动作块的编码与残差向量量化

第一阶段的 VQ-VAE 学习用一对编号重建一个完整动作块。将各窗口沿批维度拼接为 $[BQ,W,D]$，记一批中的窗口总数为 $M=BQ$。每个窗口展平为 $WD$ 维向量 $a$，经多层感知机 $\phi$ 编码为潜向量 $r_0=\phi(a)$。以 $D=7$、$W=5$ 为例，编码与解码的维度变化如下（[modeling_vqbet.py#L783](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L783)）：

| 模块 | 每个窗口的特征维度 | 批量输出 |
|---|---|---|
| 编码器 $\phi$ | $35\to128\to128\to256$ | $[M,256]$ |
| 两层残差向量量化 | 每层从独立码本中选取一个 256 维向量 | 编号 $[M,2]$，向量之和 $[M,256]$ |
| 解码器 $\psi$ | $256\to128\to128\to35$ | $[M,35]$，还原为 $[M,5,7]$ |

残差向量量化（Residual VQ）先用第一层码向量近似 $r_0$，再用第二层近似第一层留下的残差。LeRobot 固定使用两层，每层默认含 $C=16$ 个码向量。记第 $g$ 层的第 $c$ 个向量为 $e^{(g)}_c$，选中的编号为 $i_g$，$\operatorname{sg}$ 表示前向保留原值、反向停止梯度的操作。逐层选码和动作重建可写为（[vqbet_utils.py#L489](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L489)）：

$$
\begin{aligned}
i_g &= \arg\min_{c}\|r_{g-1}-e^{(g)}_c\|_2^2,\quad g=1,2,\\
z_g &= r_{g-1}+\operatorname{sg}(e^{(g)}_{i_g}-r_{g-1}),\\
r_g &= r_{g-1}-\operatorname{sg}(z_g),\qquad
\tilde a=\psi(z_1+z_2).
\end{aligned}
$$

前向计算中 $z_g$ 在数值上恒等于选中的码向量 $e^{(g)}_{i_g}$，写成 $r_{g-1}+\operatorname{sg}(e^{(g)}_{i_g}-r_{g-1})$ 是为了在反向传播时绕过不可导的最近邻选择、将梯度直通回传给 $r_{g-1}$（详见第 3.1 节）。

两张各含 16 行的码表最多可组成 $16^2=256$ 对编号。逐层贪心搜索只需在每张表中各查找一次最近邻，但结果可能偏离联合搜索的最优解。例如，设标量 $r_0=0.49$，两层候选分别为 $0,1$ 和 $-0.51,0.2$。逐层搜索先取 0，再取 0.2，绝对误差为 0.29；联合搜索则能以 $1-0.51=0.49$ 精确表示目标。因此，码对的理论容量可能高于示教实际使用的组合数。

> [!NOTE] 示教编码与策略采样
> 示教编码以负距离为分数。虽然选码函数名为 `gumbel_sample`，默认配置 `stochastic_sample_codes=False` 使其直接选取分数最大的最近邻。策略预测时的随机性来自分类头对编号的采样（[vqbet_utils.py#L1406](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L1406)，[vqbet_utils.py#L981](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L981)）。

### 2.2 观测历史与因果注意力

第二阶段的行为策略根据观测历史预测动作。以从左侧或右侧接近同一抓取点为例，连续几帧的图像和本体状态可以提供当前运动方向的信息。视觉分支先用 ResNet 提取特征图，再通过 SpatialSoftmax 计算 32 个关键点的二维坐标，得到 64 维特征。视觉特征与本体状态分别投影为 512 维 token（[modeling_vqbet.py#L708](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L708)）。

| 分支 | 默认处理方式 | 输出形状 |
|---|---|---|
| 单路图像 | 训练时随机裁剪至 $84\times84$，评估时中心裁剪；ResNet-18 与 SpatialSoftmax 提取特征后再投影 | $[B,O,64]\to[B,O,512]$ |
| 机器人状态 | 每帧状态独立投影 | $[B,O,512]$ |
| 动作查询 | 将同一可学习向量复制到各查询处 | $[B,Q,512]$ |
| 因果 Transformer（GPT） | 8 层、8 个注意力头，隐藏维度为 512 | $[B,17,512]$，提取查询后为 $[B,7,512]$ |

记 $s$ 为相对当前帧的时间偏移，$I_s$、$S_s$、$Q_s$ 分别表示该时刻的图像、状态和动作查询 token。每帧观测后紧接一个查询，序列末尾再追加 $P-1$ 个未来查询。默认序列共含 $3O+P-1=17$ 个 token，第二行给出各查询在完整序列中的下标（[modeling_vqbet.py#L320](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L320)，[modeling_vqbet.py#L358](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L358)）：

```text
I₋₄ S₋₄ Q₋₄ | I₋₃ S₋₃ Q₋₃ | I₋₂ S₋₂ Q₋₂ | I₋₁ S₋₁ Q₋₁ | I₀ S₀ Q₀ | Q₁ Q₂
        2             5             8             11          14   15 16
```

所有 $Q_s$ 共享同一个初始向量，位置嵌入区分各查询的时刻，因果掩码则将可见范围限制在该查询及其之前的 token。历史查询只能读取截至当时的观测和先前的查询，示教动作仅用于构造监督标签。例如，当前查询 $Q_0$ 在完整序列中的下标为 14，在提取出的 7 个查询中下标为 4（[vqbet_utils.py#L203](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L203)，[vqbet_utils.py#L130](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L130)）。

> [!NOTE] 为何输入不含历史示教动作，以及历史查询的监督作用
> 与文本 GPT 将上一步真实词元喂回输入不同，这里的查询位 $Q_s$ 始终填入同一个固定可学习向量，序列中不出现任何历史示教动作。这使推理时无需自回归展开，一次前向即可输出当前预测；而对历史查询 $Q_{-4}$ 至 $Q_{-1}$ 施加监督，使不同长度的观测前缀在训练时都能获得梯度信号（包括回合起始观测尚短的阶段）。

未来查询 $Q_1,Q_2$ 与当前查询共享截至 $t$ 的观测，序列中没有对应未来时刻的新图像或状态。由于 $Q_0$ 无法读取这两个查询，未来窗口的监督通过训练时共享参数的梯度影响当前预测。推理时一次前向即可并行计算全部查询，无需逐个生成未来动作再将其作为输入。

> [!WARNING] 自定义输入与查询下标
> 历史和当前查询的提取步长为 `len(input_features)+1`。若仅在配置中增加一个环境状态键，实际序列仍按图像、机器人状态、查询三项交错排列，索引步长却从 3 变为 4，可能选错 token 或越界。调整输入时应同时检查张量形状和各列所对应的观测类型。

### 2.3 码对的条件分布与连续偏移

记每个查询的 GPT 输出为 $h$。动作头将批维度和查询维度 $B,Q$ 合并为 $M$，为每层码本预测一组分类分数，并为每个编号预测一条完整的修正轨迹。取 $D=7$、$W=5$ 时，每个查询对应 35 个动作标量。默认并行分类头与偏移头的输出规模如下：

| 输出 | 形状 | 每个查询的标量数 |
|---|---|---:|
| 两层分类分数 | $[M,2,C]$ | $2\times16=32$ |
| 候选偏移表 | $[M,2,C,WD]$ | $2\times16\times35=1120$ |
| 选中并相加后的偏移 | $[M,W,D]$ | $5\times7=35$ |

设第 $g$ 层的分类分数向量为 $l_g$。策略从 $\operatorname{softmax}(l_g/\tau)$ 给出的多项分布中采样，默认温度 $\tau=0.1$。并行模式（`sequentially_select=False`）下，给定 $h$ 后两次采样相互独立，联合分布为 $p(i_1\mid h)p(i_2\mid h)$（[modeling_vqbet.py#L535](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L535)）。

顺序模式（`sequentially_select=True`）先采样主码，再将其独热向量与 $h$ 拼接，用于预测次码。联合分布相应变为 $p(i_1\mid h)p(i_2\mid h,i_1)$。训练时次码分类头同样以采样得到的主码为条件。两种模式在评估时均保留采样，因此相同观测可能产生不同的码对（[modeling_vqbet.py#L503](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L503)）。

> [!NOTE] 并行独立采样为何会产生跨模式组合错误
> 设同一观测下左、右绕行各占 $0.5$，分别对应码对 $(A,1)$ 与 $(B,2)$。并行模式按边际独立采样 $p(i_1\mid h)p(i_2\mid h)$，即便两层均准确学出边际概率 $0.5$，仍有 $50\%$ 概率抽到无效组合 $(A,2)$ 或 $(B,1)$（见第 5.2 节边际命中率对照）。顺序模式以采样主码为条件预测次码，消除了跨峰错配，但训练更依赖采样主码。

设采样结果为 $\hat i_1,\hat i_2$，第 $g$ 层编号 $c$ 对应的连续偏移为 $\Delta_{g,c}(h)$。策略先在潜空间将两个码向量相加，经解码器得到基础动作块，再从偏移表中取出这两个编号对应的修正量，逐步加到解码结果上（[modeling_vqbet.py#L547](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L547)）：

$$
\hat a=\underbrace{\psi(e^{(1)}_{\hat i_1}+e^{(2)}_{\hat i_2})}_{\text{先在潜空间相加，再解码}}
+\underbrace{\Delta_{1,\hat i_1}(h)+\Delta_{2,\hat i_2}(h)}_{\text{在动作空间修正}}.
$$

解码器 $\psi$ 含有非线性变换，因此分别解码两个向量再相加通常会改变结果。偏移表则按层相加，在动作块长度和动作维度固定时，输出层的参数量随 $2C$ 线性增长。相应的限制是，给定同一个 $h$，若调整某个主码的偏移，所有共用该主码的组合都会受到影响，难以单独修正一个特定码对。

> [!NOTE] 两层 $16$ 码加分层偏移与单层 $256$ 码的规模对比
> 相同 $256$ 组合容量下，若改用单层 $256$ 码或为每个码对分配独立偏移，分类头输出会从 $32$ 增至 $256$，偏移表输出从 $2\times 16\times 35=1120$ 增至 $256\times 35=8960$（放大 $8$ 倍），且冷门码对很少被抽中更新。两层残差量化与按层相加偏移将输出规模从 $C^2$ 压降至 $2C$，并让共用同一主码或次码的样本共享偏移梯度，换取更高的数据利用率。

## 3. 训练目标与损失细节

### 3.1 第一阶段：动作重建与承诺损失

当 `discretized=False` 时，策略先组装图像，再将动作序列传入 `discretize`。这一阶段的损失只依赖示教动作。重建项度量解码结果 $\tilde a$ 与原动作块 $a$ 的差异，承诺损失（commitment loss）则约束每层输入残差接近所选码向量。两项共同构成 `VqVae.vqvae_forward` 的训练目标（[modeling_vqbet.py#L845](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L845)）：

$$
\mathcal L_{\rm VQ}
=\operatorname{mean}|a-\tilde a|
+5\sum_{g=1}^2
\operatorname{mean}\!\left[\left(r_{g-1}-\operatorname{sg}(e^{(g)}_{i_g})\right)^2\right].
$$

每个窗口包含 $WD$ 个动作标量，重建项对全批 $MWD$ 个标量取平均绝对误差。承诺损失先在每层内对窗口和潜向量的各维取均方误差，再将两层结果相加，乘以系数 5。式中不含常见的码本梯度项 $\|\operatorname{sg}(r_{g-1})-e^{(g)}_{i_g}\|^2$，因为码向量改由下文所述的指数移动平均直接更新，承诺项则防止编码器输出相对码本持续漂移。日志中的 `recon_l1_error` 仅记录重建项，反映了给定示教动作时编码器、码本与解码器的联合重建精度。

**计算示例**：设编码器与解码器均为标量恒等映射，$a=0.78$，两张码表分别为 $\{0,1\}$ 和 $\{-0.2,0.1\}$。第一层取 1，残差为 $-0.22$；第二层取 $-0.2$，重建值为 0.8。此时 `recon_l1_error` 为 0.02，两层承诺损失之和为 $0.22^2+0.02^2=0.0488$，总损失为 $0.02+5\times0.0488=0.264$。

最近邻选择对输入的导数几乎处处为零，因此训练时采用直通估计。第 2.1 节中的 $z_g$ 在前向计算时等于选中的码向量，反向传播时对输入残差的局部导数取单位矩阵 $I$。更新残差时还需对减去的 $z_g$ 停止梯度，否则直接对 $r_0-z_1$ 求导将得到 $I-I=0$，第二层的梯度便无法沿残差传回编码器（[vqbet_utils.py#L786](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L786)）。

> [!NOTE] 码本的指数移动平均（EMA）
> 每个编号分别维护命中次数与所分配向量之和的 EMA，默认衰减系数为 0.8。更新时以向量和的移动平均除以平滑后的计数，得到新的码向量。这里的 EMA 作用于聚类统计量，与训练器可额外维护的整套模型权重 EMA 相互独立（[vqbet_utils.py#L1420](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L1420)，[vqbet_utils.py#L552](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L552)）。

### 3.2 阶段切换与学习率调度

每次离散化前向先计算本次 VQ 损失，再执行 `optimized_steps += 1`。计数达到 `n_vqvae_training_steps` 的默认阈值 20,000 时，模型将 `discretized` 和 `freeze_codebook` 均设为 `True`，冻结码本统计量。**下一次前向**才开始训练行为策略（[modeling_vqbet.py#L470](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L470)）；由于切换前行为策略分支尚未参与梯度更新，下表在达到阈值时将学习率倍率重置为 0，作为第二阶段的独立预热。

| 配置或调度阶段 | 默认值与作用 |
|---|---|
| 优化器参数分组 | VQ-VAE 的基础学习率为 $10^{-3}$，其余参数为 $10^{-4}$（[modeling_vqbet.py#L69](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L69)） |
| 调度步数低于阈值 | 学习率倍率保持为 1 |
| 调度步数达到阈值 | 从相对步 0 开始，学习率倍率降至 0，经 500 步线性预热后进入余弦调度（[schedulers.py#L71](../../../lerobot/src/lerobot/optim/schedulers.py#L71)） |

> [!WARNING] 前向次数、参数更新与训练预算
> 若每累积 4 个微批的梯度才更新一次参数，连续 20,000 次训练前向只对应 5,000 次同步更新机会。第一阶段的分支只检查 `discretized`，额外调用 `forward` 验证也会推进计数。若预算恰好在切换时耗尽，执行入口虽已停止提示需要预训练 RVQ，GPT、分类头和偏移头仍缺少行为训练（[lerobot_train.py#L263](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L263)）。

> [!NOTE] 中途恢复训练
> `discretized` 与 `freeze_codebook` 是随模型状态保存的注册缓冲区，`optimized_steps` 则是普通整数。在第一阶段中途重建模型并加载权重时，离散化次数从零开始，可能与已恢复的学习率进度错开。排查时可同时检查阶段标志、调度步数和前向返回的指标名（[modeling_vqbet.py#L784](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L784)，[vqbet_utils.py#L378](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L378)，[pretrained.py#L187](../../../lerobot/src/lerobot/policies/pretrained.py#L187)）。

### 3.3 第二阶段：码对分类与动作回归

第二阶段用固定的编码器和码本重新编码每个示教窗口，得到主码与次码的分类标签。记 $p_g$ 为对第 $g$ 层**未经温度缩放**的分类分数应用 softmax 后，分配给真实编号的概率。两层分类均采用 Focal Loss，聚焦参数为 2，按 $M$ 个窗口取均值。默认加权目标为（[modeling_vqbet.py#L609](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L609)，[modeling_vqbet.py#L884](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L884)，[modeling_vqbet.py#L614](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L614)）：

$$
F_g=\operatorname{mean}\big[-(1-p_g)^2\log p_g\big],\qquad
\mathcal L_{\rm BeT}=5F_1+0.5F_2+10000\,\operatorname{mean}|a-\hat a|.
$$

**计算示例**：沿用 $a=0.78$ 的示例，若采样码对解码为 0.8，两层偏移分别为 $0.02,-0.05$，则最终动作为 0.77。修正后的绝对误差为 0.01，乘以 10,000 后对总损失的贡献为 100。若 $p_1=0.8,p_2=0.5$，加权分类项约为 $5(0.04)(0.2231)+0.5(0.25)(0.6931)=0.1313$。

> [!NOTE] 三项系数悬殊与 Focal 聚焦因子的设计动机
> 主码决定粗粒度模式、次码负责细部残差，因此 $F_1$ 与 $F_2$ 取 $10:1$ 权重以优先保证模式正确；Focal 因子 $(1-p_g)^2$ 压低高频易分码的梯度（如 $p_1=0.8$ 时缩至 $0.04$），缓解码频不均。偏移项因归约分母含 $WD$ 且量化残差极小，以 $10000$ 放大补偿梯度量级；且如下段所述，该项不流经分类头，仅在共享特征处竞争。

动作误差通过选中的偏移分支传回共享特征。由于离散采样的索引不可导，主码和次码的分类头分别由两项分类损失直接监督。目标码的提取与采样码对的解码均在无梯度条件下进行，码本统计量由冻结标志控制。降低温度会改变各偏移分支被选中的概率，也会影响顺序模式下次码分类头接收的主码，但分类损失的计算公式保持不变。

> [!NOTE] 日志中损失项的权重
> `classification_loss` 已包含主码和次码的权重 5 与 0.5。`offset_loss` 记录的是修正后动作与示教动作之间的平均绝对误差，衡量的是最终预测精度，而非偏移量本身的大小。比较两项对总损失的贡献时，需将 `offset_loss` 乘以 10,000。

## 4. 推理与闭环执行

推理时，策略从全部查询中取出下标 $O-1=4$ 的当前查询，将其预测还原为 $[B,5,D]$ 的动作块。单步接口 `select_action` 每帧更新观测历史，仅在动作队列为空时调用 `predict_action_chunk` 重新规划。默认配置下，从 $t$ 到 $t+4$ 依次执行同一动作块中的 5 步，下一次规划发生在 $t+5$（[modeling_vqbet.py#L397](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L397)，[modeling_vqbet.py#L134](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L134)）。

```text
回合开始：调用 reset() 清空观测历史与动作队列
select_action(当前观测):
    更新最近 O 帧图像和状态，首帧重复填满历史
    若动作队列为空：
        堆叠观测历史，构造图像、状态和动作查询 token
        计算 Q 个查询的码对、解码结果与连续偏移
        取下标 O - 1 的预测，恢复为 [B, W, D]
        按时间顺序将 W 步动作加入队列
    弹出并返回队首动作 [B, D]
```

这一执行方式将未来监督的范围与重规划间隔分开。固定 $W$ 时，增大 $P$ 会增加未来查询和监督窗口，进入队列的仍只有当前窗口。改变 $W$ 则同时改变每次规划后连续执行的步数、动作编码器的输入维度 $WD$ 以及偏移头的输出维度 $2CWD$。队列中尚有动作时，策略仍逐帧更新观测历史，下次规划时使用最近 $O$ 帧观测。

> [!WARNING] 整块预测依赖内部观测历史
> `predict_action_chunk` 直接堆叠策略内部队列中的观测。刚调用 `reset()` 时，图像和状态队列均为空，即使传入当前帧也无法直接构造完整历史。标准执行流程先调用 `select_action` 填充队列，再由它触发整块预测。

## 5. 实现细节、局限与实验对照

### 5.1 论文消融与目标条件

原论文比较了残差量化、偏移头、动作分段、两码预测顺序和分类权重。作者报告，改用单层量化或对两层分类赋予相同权重都会降低表现。顺序预测在 Kitchen 上使表现下降，却对论文中的真实机器人实验很重要。这项消融改变的是次码对主码的依赖关系，GPT 沿观测时间的因果注意力保持不变（[ICML 论文第 4.6 节、图 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/lee24y/lee24y.pdf#page=7)）。

论文还讨论了可选的目标条件。LeRobot 0.7.2 的行为网络将单机位图像、本体状态和动作查询组织成输入序列。若两个任务具有相同的观测历史，仅由文字指令指定不同目标，这一输入序列便缺少区分目标的依据。语言条件的引入方式可参见 [[algorithms/imitation/multitask|多任务 DiT 的语言条件]]。

### 5.2 表示误差、选码误差与连续修正

第一阶段的 `recon_l1_error` 衡量用示教本身选码后的重建误差，第二阶段的 `vq_action_error` 则衡量用观测预测并采样码对后的解码误差。即使解码器完全相同，阶段切换时两项指标也可能相差很大。为了区分表示能力、选码准确性与偏移修正的作用，可分别进行以下三组对照。

| 对照实验 | 固定条件与变量 | 观测指标与解释 |
|---|---|---|
| 码本容量 | 固定 $W$、示教分布与训练预算，改变 $C$ 后重新训练 | 以相同批大小统计两层各自出现的不同编号数之和 `n_different_codes`（默认最多 32）及不同码对数 `n_different_combinations`（默认最多 256），再比较留出示教的重建误差。单批只有 $M$ 个窗口，码对数还受 $M$ 限制 |
| 主码与次码的依赖 | 固定第一阶段权重，分别训练并行与顺序分类头 | 对比真实码对与采样码对的频率分布，分别统计向左和向右绕行的成功率。`equal_primary_code_rate` 和 `equal_secondary_code_rate` 分别记录两层的采样命中率，两个边际命中率都较高时仍可能出现组合错误（[modeling_vqbet.py#L633](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L633)） |
| 连续修正 | 在同一批采样结果上，按主码是否命中分组 | 比较修正前的 `vq_action_error` 与修正后的 `offset_action_error`。若修正后误差大幅下降，说明偏移补偿了选码或量化误差；若仅在主码错误时修正失败，优先检查观测能否区分左右路径 |

> [!NOTE] 多模态任务中 `vq_action_error` 为何不能直接当作失败信号
> `recon_l1_error` 以当前示教动作本身选码，是码本与解码器重建能力的下界；而 `vq_action_error` 与 `offset_action_error` 在离线批次中只能与单条示教动作比对。当同一观测下左右两条路径均合理时，策略即便正确采中另一条可行路径对应的码对，其逐样本 $L_1$ 误差依然很大，因此上表第三行需按主码是否命中分组后再评估偏移修正效果。

与 [[algorithms/imitation/act|ACT 的连续回归]] 和 [[algorithms/imitation/diffusion|扩散策略的反复去噪]] 比较时，应同时记录生成一个动作块的延迟和每个动作块实际执行的步数。前一项衡量单次规划的计算开销，后一项决定两次规划之间相隔多少个控制周期。即使生成动作块的延迟相近，执行步数较多的策略也要等更久才能根据新观测修正轨迹。
