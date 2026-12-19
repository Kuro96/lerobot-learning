# VQ-BeT：十一帧动作有七个预测窗口，机器人执行哪一个？
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/imitation/index|模仿学习卷]] · [[algorithms/imitation/multitask|下一章：Multi-Task DiT]]

对同一个抓取点，示教者可以从左侧接近，也可以从右侧接近。VQ-BeT 先学会把一小段动作压成两个离散编号，再从观测历史预测编号，并给整段动作加连续修正。这样可以分开追问三个问题：码本能否还原示教？策略能否选对动作模式？选中一种模式后，夹爪还差多少才能对准？

这个分解也决定了训练日志的读法。第一阶段的 `recon_l1_error` 用示教本身选码；第二阶段的 `vq_action_error` 用策略抽到的码。即使解码器完全相同，两条曲线也可能在阶段切换时出现很大的落差。

## 先数清动作、窗口和查询

记 $O$ 为 `n_obs_steps`，$P$ 为 `n_action_pred_token`，$W$ 为 `action_chunk_size`，$D$ 为动作维数。[默认值](../../../lerobot/src/lerobot/policies/vqbet/configuration_vqbet.py#L82)为 $O=5,P=3,W=5$。$P$ 包含当前查询，额外的未来查询只有 $P-1$ 个。还要为前 $O-1$ 个历史时刻各设一个查询，总数为

$$
Q=O+P-1=7,\qquad L=Q+W-1=11.
$$

为什么只需要 11 个动作作为 7 段、每段 5 步的答案？相邻窗口平移一帧，共用 4 个动作。[数据偏移](../../../lerobot/src/lerobot/policies/vqbet/configuration_vqbet.py#L177)取观测 $t-4$ 到 $t$，动作 $t-4$ 到 $t+6$。[模型构造时预存](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L338)一个 $[Q,W]$ 索引表 $I_{ij}=i+j$，据此把 $[B,11,D]$ 展开为 $[B,7,5,D]$。

| 查询下标 | 对应的动作帧（相对 $t$） | 最晚能看到的观测 | 执行时的用途 |
|---|---|---|---|
| 0 | $-4,-3,-2,-1,0$ | $-4$ | 历史监督 |
| 1、2、3 | 分别从 $-3,-2,-1$ 开始的 5 步 | 各自的起点 | 历史监督 |
| 4 | $0,1,2,3,4$ | $0$ | 整段进入动作队列 |
| 5 | $1,2,3,4,5$ | $0$ | 额外的未来监督 |
| 6 | $2,3,4,5,6$ | $0$ | 额外的未来监督 |

从这个表可以读出一种隐含权重：11 个动作在展开后分别出现 $1,2,3,4,5,5,5,4,3,2,1$ 次，合计 35 次。中心动作参与更多重建与回归项。两阶段的[滑窗拼接](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L459)和[目标索引](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L406)都直接使用动作值，没有用 `pad.time.action` 排除回合边界的复制项。若末帧夹爪长期闭合，先按回合内位置统计这些重复窗口，再解释闭合模式的高频率。

## 第一阶段：让短轨迹拥有可组合的编号

[VQBeTPolicy.forward](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L160) 在 `discretized=False` 时先组装图像，再把动作交给 `discretize`。损失的计算只依赖动作。窗口沿批轴拼成 $[BQ,W,D]$；每一段压平为 $WD$ 个数，经[编码 MLP](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L783)映射到潜空间。以 $D=7$ 为例，宽度依次是 $35\to128\to128\to256$，解码网络反向展开。

### 第二本码本学的是第一本留下的误差

设 $a$ 是压平的动作，$r_0=\phi(a)$。本地固定用两层残差向量量化（Residual VQ），每层有独立的 $C=16$ 个 256 维向量。用 $\operatorname{sg}$ 表示前向取值相同、反向停止梯度的操作：

$$
\begin{aligned}
i_g &= \arg\min_{c}\|r_{g-1}-e^{(g)}_c\|_2^2,\quad g=1,2,\\
z_g &= r_{g-1}+\operatorname{sg}(e^{(g)}_{i_g}-r_{g-1}),\\
r_g &= r_{g-1}-\operatorname{sg}(z_g),\qquad
\tilde a=\psi(z_1+z_2).
\end{aligned}
$$

第一层解释粗略运动，第二层在剩余误差上再选一次。前向只需查两张 16 行的表，最多有 $16^2=256$ 对编号。逐层贪心和对全部 256 对做联合最近邻可能得出不同答案。例如标量 $r_0=0.49$，第一层候选为 $0,1$，第二层为 $-0.51,0.2$。贪心先取 0，再取 0.2，误差 0.29；联合搜索可以用 $1-0.51=0.49$ 精确表示。增加可组合的编号数，并不保证每对都能被示教选中。

代码可从 [ResidualVQ 的逐层相减与相加](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L489) 追到[负距离选码](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L1406)。函数虽名为 `gumbel_sample`，默认 `stochastic_sample_codes=False`，所以这里[按最大分数取最近邻](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L981)。策略阶段的随机抽码发生在别处。

### 最近邻没有常规导数，梯度怎样回到编码器

上式 $z_g$ 的前向值等于码向量，对输入残差的局部导数按单位矩阵处理。这是[直通估计](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L786)。更新残差时又对被减项停止梯度，因此第二层的梯度仍能抵达第一层的输入。若直接对带直通梯度的 $r_0-z_1$ 求导，就会得到 $I-I=0$。

[VqVae.vqvae_forward](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L845) 的训练目标为

$$
\mathcal L_{\rm VQ}
=\operatorname{mean}|a-\tilde a|
+5\sum_{g=1}^2
\operatorname{mean}\!\left[\left(r_{g-1}-\operatorname{sg}(e^{(g)}_{i_g})\right)^2\right].
$$

重建项对窗口和动作标量取平均；后两项分别对窗口和潜维取均方，再按层求和。它们把编码结果拉向已选码，称为承诺损失（commitment loss）。默认码本自身通过[指数移动平均](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L1420)更新：分别累计每个编号的命中数和所分配向量之和，对计数做平滑后相除。默认[衰减系数为 0.8](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L552)。这里平均的是聚类统计，和训练器额外维护的整套模型权重平均是两件事。

**手算一段。** 为便于复算，设编码、解码均为标量恒等映射，$a=0.78$，两张码表为 $\{0,1\}$ 和 $\{-0.2,0.1\}$。第一层取 1，余量 $-0.22$；第二层取 $-0.2$，重建为 0.8。L1 是 0.02，两项均方之和为 $0.22^2+0.02^2=0.0488$，总损失为 $0.02+5\times0.0488=0.264$。日志中的 `recon_l1_error` 只显示 0.02。

### 何时开始训练行为策略

默认阈值为 20,000。[阶段切换](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L470)发生在一次离散化前向结束时：先算本次 VQ 损失，再令 `optimized_steps += 1`。达到阈值时设置 `discretized` 和 `freeze_codebook`，下一次策略前向才走第二阶段。若预算正好用完，得到的是刚学完离散表示的模型。此时即使执行入口不再发出“需要预训练 RVQ”的警告，GPT 和偏移头仍缺少行为训练。

三个时间细节会改变复现结果：

- 计数器在前向中递增。按[训练器的梯度累积规则](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L263)，若每 4 个微批更新一次，连续 20,000 次训练前向对应 5,000 次同步更新机会。第一阶段额外调用 `forward` 做验证也会推进计数，因为该分支只判断 `discretized`。
- [优化器分组](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L69)给 VQ-VAE 的默认学习率是 $10^{-3}$，其余为 $10^{-4}$。[专用调度器](../../../lerobot/src/lerobot/optim/schedulers.py#L71)在阈值前返回倍率 1，随后从相对步 0 开始预热，默认持续 500 步，再进入余弦段。切换点附近学习率降到零有明确的调度来源。
- `discretized` 与 [`freeze_codebook`](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L378) 是注册缓冲区，`optimized_steps` 是[普通整数](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L784)。标准[模型状态保存路径](../../../lerobot/src/lerobot/policies/pretrained.py#L187)保留两个标志。第一阶段中途重建模型并加载权重时，已经消耗的离散化次数不会随权重恢复，可能与已恢复的学习率进度错开。诊断时同时查看阶段标志、调度步数和实际返回的指标名。

## 第二阶段：因果 Transformer 看到哪些历史

本地配置要求[恰好一台相机](../../../lerobot/src/lerobot/policies/vqbet/configuration_vqbet.py#L154)和[机器人状态](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L324)。默认图像保持原尺度，状态与动作按最小值和最大值归一化。视觉分支默认在训练时随机裁 $84\times84$，评估时中心裁剪，经 ResNet 和[空间坐标池化](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L708)得到 64 维，再投影成 512 维。状态也投影为 512 维。

令 $I_s$ 表示图像特征，$S_s$ 表示状态，$Q_s$ 表示查询。默认序列按时间交错排列：

```text
I₋₄ S₋₄ Q₋₄ | I₋₃ S₋₃ Q₋₃ | I₋₂ S₋₂ Q₋₂ | I₋₁ S₋₁ Q₋₁ | I₀ S₀ Q₀ | Q₁ Q₂
         2           5           8          11          14    15 16
```

序列共 $3O+P-1=17$ 个位置，动作查询位于下标 `2,5,8,11,14,15,16`。所有 $Q_s$ 复用[同一个可学习向量](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L320)，由[位置嵌入](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L203)和[因果掩码](../../../lerobot/src/lerobot/policies/vqbet/vqbet_utils.py#L130)区分。历史查询读到的是截至当时的观测和先前查询；示教动作只用于构造标签。额外的 $Q_1,Q_2$ 看不到新图像，当前的 $Q_0$ 也看不到它们。未来查询通过共享参数的训练梯度影响当前预测，线上无需逐个生成未来符号再回填。

[抽取查询的索引公式](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L358)用 `len(input_features)+1` 作为步长，而组装的内容是各图像、机器人状态和查询。若自定义配置额外塞入一个环境状态键，却沿用现有组装逻辑，计算出的步长会从 3 变为 4，可能选中错误位置或越界。核对张量形状时也要核对每一列的含义。

## 两次抽码，连续偏移加在哪里

GPT 为每个查询输出向量 $h$。把 $B,Q$ 合并为 $M=BQ$，默认并行头产生 $[M,2,C]$ 的分类分数和 $[M,2,C,WD]$ 的偏移表。$D=7$ 时每个查询有 32 个分类分数、$2\times16\times35=1120$ 个偏移数。每层每个编号对应一条完整的修正轨迹。

[并行路径](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L535)从两组 $\operatorname{softmax}(l_g/\tau)$ 分别抽样，给定 $h$ 时联合分布分解为 $p(i_1\mid h)p(i_2\mid h)$。打开 [`sequentially_select`](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L503) 后先抽主码，把它的独热向量接到 $h$ 后预测次码，变成 $p(i_1\mid h)p(i_2\mid h,i_1)$。训练时第二个头也接收抽到的主码。两种路径都使用多项分布采样，默认温度 $\tau=0.1$；评估模式仍可能抽到不同编号。

设抽到的码为 $\hat i_1,\hat i_2$。[输出的合成](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L547)分两次求和：

$$
\hat a=\underbrace{\psi(e^{(1)}_{\hat i_1}+e^{(2)}_{\hat i_2})}_{\text{先在潜空间相加，再解码}}
+\underbrace{\Delta_{1,\hat i_1}(h)+\Delta_{2,\hat i_2}(h)}_{\text{在动作空间修正}}.
$$

偏移表按层可加，参数规模随 $2C$ 增长；若想单独修正一个特定码对，其他共用其中一个编号的组合也会受同一偏移分量影响。解码器本身可以是非线性的，故先分别解码再相加会改变结果。

[监督码](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L609)从真实动作重新编码得到。令 $p_g$ 是**未经温度缩放**的分类分数经 softmax 后分给真实编号的概率。[Focal Loss](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L884)和[默认加权目标](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L614)为

$$
F_g=\operatorname{mean}\big[-(1-p_g)^2\log p_g\big],\qquad
\mathcal L_{\rm BeT}=5F_1+0.5F_2+10000\,\operatorname{mean}|a-\hat a|.
$$

这里的 `offset_loss` 是加完偏移后的动作误差。延续前例，假设抽到的码解码为 0.8，两层偏移为 $0.02,-0.05$，最终为 0.77。相对目标 0.78 的误差 0.01，乘权重后贡献 100；若 $p_1=0.8,p_2=0.5$，分类项约为 $5(0.04)(0.2231)+0.5(0.25)(0.6931)=0.1313$。看日志必须把权重乘回去。

动作误差通过被选中的偏移分支回传到共享特征，离散索引本身没有可导的选码路径。分类头由两项分类损失直接监督。取目标码与解码样本都在无梯度区域中完成，码本统计另由冻结标志锁定。若降低温度，分类公式保持原样，但选中了哪些偏移、顺序模式下第二个头看到了哪个主码，都会变化。

## 执行与消融：把选码失误和修正不足分开

[执行分支](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L397)取查询下标 $O-1=4$ 的单个窗口，恢复为 $[B,5,D]$。[select_action](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L134)每帧更新历史，队列空时才预测并逐步弹出；`predict_action_chunk` 直接堆叠内部历史，刚重置时要先通过 `select_action` 填充。默认每五步重算一次，扩大 $P$ 只会增加监督窗口，改变 $W$ 才会同时改变执行长度、编码器输入和偏移头宽度。

[ICML 论文第 4.6 节、图 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/lee24y/lee24y.pdf#page=7)比较了残差量化、偏移头、动作分段、两码预测顺序与分类权重。作者报告，换成单层量化或给两层分类相同权重都会降低表现；顺序预测在 Kitchen 上反而变差，在其真实机器人实验中却很重要。这里的“顺序”指主码、次码之间的依赖，和 GPT 沿观测时间使用因果注意力是两种不同的约束。

可以按下面的顺序设计对照实验：

1. **表示容量。** 保持 $W$、示教分布与训练预算不变，改变 $C$ 重训。按相同批量统计 `n_different_codes`（两层不同编号数相加，默认最多 32）和 `n_different_combinations`（不同码对数，默认最多 256），再看留出示教的重建误差。单批只有 $M$ 个窗口，码对计数上限还受 $M$ 限制。
2. **两码依赖。** 固定同一份第一阶段权重，分别训练并行与顺序分类头。比较真实码对与采样码对的频率、左右绕行成功率。`equal_primary_code_rate` 和 `equal_secondary_code_rate` 是[采样命中率](../../../lerobot/src/lerobot/policies/vqbet/modeling_vqbet.py#L633)，两个边际都高仍可能组合错误。
3. **连续修正。** 对同一批抽样比较 `vq_action_error` 与 `offset_action_error`，再按主码是否命中分组。前者大、后者小，说明偏移在补偿选码或量化误差；若只在主码错误时修正失败，优先检查观测能否区分左右。对照 [[algorithms/imitation/act|ACT 的连续回归]] 与 [[algorithms/imitation/diffusion|扩散策略的反复去噪]] 时，同时记录单段延迟和每段执行步数。

机制来源见 [Behavior Generation with Latent Actions，ICML 2024](https://arxiv.org/abs/2403.03181) 第 3.2、3.3 节和[项目页的两阶段示意图](https://sjlee.cc/vq-bet/)。论文讨论可选的目标条件；本地行为网络组装的是单机位图像、状态和动作查询。若同一场景靠文字指定不同目标，可继续阅读 [[algorithms/imitation/multitask|多任务 DiT 的语言条件]]。
