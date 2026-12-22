# π0：双专家视觉语言动作模型与连续流匹配

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/pi05|下一章：π0.5]]

π0（[Black 等，2024](https://arxiv.org/abs/2410.24164) 第 IV 节及附录 A）将预训练视觉语言模型（VLM）的语义理解能力与高频连续机器人控制结合在统一架构中。针对直接回归轨迹在多模态示范下易收敛至不可行条件均值的问题（详见 [[algorithms/foundations/objectives|训练目标与多模态回归]]），π0 采用条件流匹配（Conditional Flow Matching），将学习目标从“直接预测整段动作”转化为“给定观测条件与带噪动作块，预测指向干净动作的速度场”。推理时从不同随机噪声出发沿速度场积分，即可生成连贯的多模态动作块。

在结构上，π0 由两组共享注意力空间的 Transformer 专家组成：较大的 VLM 主干负责编码图像与语言指令，较小的动作专家（Action Expert）负责处理机器人状态与带噪动作序列。LeRobot 0.7.2 中的外层策略入口为 `PI0Policy`（[modeling_pi0.py#L761](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L761)），底层网络封装于 `PI0Pytorch`（[modeling_pi0.py#L411](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L411)）。

## 1. 输入输出与数据契约

理解 π0 的推理与闭环开销，首先应区分三个独立的长度参数（[configuration_pi0.py#L32](../../../lerobot/src/lerobot/policies/pi0/configuration_pi0.py#L32)，[configuration_pi0.py#L178](../../../lerobot/src/lerobot/policies/pi0/configuration_pi0.py#L178)）：

| 参数 | 符号 | 默认值 | 含义与作用 |
|---|---:|---:|---|
| `chunk_size` | $H$ | 50 | 单次联合建模的动作步数，也是训练样本的未来监督窗口 |
| `n_action_steps` | $K$ | 50 | 单步执行接口每次入队的动作步数（要求 $K \le H$） |
| `num_inference_steps` | $N$ | 10 | 每生成一块动作所需的速度场求值次数，每次并行更新全部 $H$ 步 |

例如，在 25 Hz 控制器上设置 $H=50, K=5, N=10$，表示每次前向规划未来 2 秒轨迹、执行 0.2 秒后即根据最新观测重规划，且每次重规划仍需计算 10 次速度场。缩短 $K$ 会提高单位时间的规划频率，减少 $N$ 才直接降低单次规划的积分步数。

以批大小 $B=2$、双相机（每路 256 个视觉 token）、状态维度 8、动作维度 $D=7$ 为例，一次训练调用依次经过四步数据变换：

1. **文本与数值预处理**：处理器先为任务指令补齐换行符并用 PaliGemma 分词器编码（默认右补齐至 48 个 token），随后对状态和动作做均值-标准差归一化（[processor_pi0.py#L127](../../../lerobot/src/lerobot/policies/pi0/processor_pi0.py#L127)）。若开启相对动作，预处理先以当前状态为参考转换指定关节再归一化，后处理按相反顺序反归一化并还原为绝对目标（坐标与参照时刻见 [[algorithms/training/actions|动作表示]]）。
2. **多相机图像规范化**：图像预处理按配置顺序收集可用相机，经等比缩放、居中补边后，以 $2I-1$ 将 `[0, 1]` 像素线性映射到 `[-1, 1]`（[modeling_pi0.py#L996](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L996)）。缺失相机在末尾追加全 `-1` 图像与 `False` 掩码，若全部相机缺失则报错。需注意原始 0–255 像素若仅转浮点而不除以 255，会破坏亮度分布。
3. **维度补齐与采样准备**：策略层将状态补零至 `[2, 32]`、动作补零至 `[2, 50, 32]`（以固定 32 维跨本体接口复用预训练投影层），按补齐后形状采样标准高斯噪声，并为每条样本抽取一个流时间标量（[modeling_pi0.py#L1131](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1131)）。底层补齐工具默认保留超宽输入（[vla_utils.py#L116](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L116)），因此若机器人关节数超过 32 而投影层仍为 32 维，异常将在后续矩阵乘法处抛出。
4. **联合前向与误差输出**：底层网络构造带噪动作、前后缀嵌入、二维注意力掩码与位置编号，执行联合前向后截取末尾 50 个动作位置投影回 32 维，返回 `[2, 50, 32]` 的逐元素误差交由策略层按掩码归约（[modeling_pi0.py#L607](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L607)）。

## 2. 模型结构与信息流

从代码复用拓扑看，π0、π0.5 与 π0-FAST 共用 `PaliGemmaModelWithPiGemma` 和 `PiGemmaModel` 来统一语言解码层的条件归一化、位置编码与 KV 缓存接口（[pi_gemma.py#L354](../../../lerobot/src/lerobot/policies/pi_gemma.py#L354)，[pi_gemma.py#L207](../../../lerobot/src/lerobot/policies/pi_gemma.py#L207)）；与此同时，π0、π0.5 与 [[algorithms/vla/smolvla|SmolVLA]] 共用公共流匹配插值与积分模块（[flow_matching.py#L188](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L188)，[flow_matching.py#L256](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L256)）。因此，修改流时间约定会波及多条连续策略，而修改 PiGemma 缓存接口还会影响离散策略。

### 2.1 双专家如何共享同一注意力空间

两组 Gemma 专家的隐藏维度与前馈宽度各不相同，但**每层的注意力头空间完全对齐**（[modeling_pi0.py#L156](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L156)）：

| 专家分支 | 隐藏维度 | 前馈宽度 | 层数 | 查询头数 / KV 头数 / 头宽 | 负责序列片段 |
|---|---:|---:|---:|---|---|
| VLM 主干（前缀） | 2048 | 16384 | 18 | 8 / 1 / 256 | 视觉与语言 token |
| 动作专家（后缀） | 1024 | 4096 | 18 | 8 / 1 / 256 | 状态与带噪动作 token（已移除词嵌入表，见 [modeling_pi0.py#L237](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L237)） |

> [!NOTE] 动作专家为何打破“隐藏维度等于总头宽”的常规
> 为对齐预训练 VLM 的 `8/1/256` 多查询头空间，动作专家将 $Q$ 投影从 1024 维升至 2048 维、输出投影再压回 1024 维，同时残差减半、前馈缩至四分之一。计入每层 4 个注意力投影与 3 个门控前馈矩阵，动作专家 18 层权重约 3.11 亿（VLM 约 19.8 亿，前馈缩至 $1/8$、总层权重约 $15.7\%$），保证多步去噪轻量。

延续前文 $B=2$ 示例，两段嵌入的构造方式如下：

- **前缀（Prefix）**：按相机顺序拼接 SigLIP 视觉特征与文本嵌入，长度为 $P = 2 \times 256 + 48 = 560$，张量形状为 `[2, 560, 2048]`（[modeling_pi0.py#L507](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L507)）。
- **后缀（Suffix）**：当前状态线性投影为单个 `[2, 1, 1024]` token；每个带噪动作步 $x_{t,h}$ 先线性投影至 1024 维，与广播后的正弦流时间嵌入 $\phi(t)$（维度 $w=1024$，由 $w/2$ 个几何级数分布在 $[0.004, 4]$ 的周期正余弦构成；[vla_utils.py#L41](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L41)）拼接为 2048 维，再经两层线性变换与 SiLU 压缩回 1024 维（[modeling_pi0.py#L544](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L544)）：

$$
e_h = W_3 \, \mathrm{SiLU}\!\bigl(W_2 [W_1 x_{t,h}; \phi(t)]\bigr).
$$

上式省略偏置。将状态与 50 步动作嵌入拼接后，后缀形状为 `[2, 51, 1024]`。需明确区分两种“时间”的编码载体：正弦嵌入 $\phi(t)$ 表示去噪流时间进度，而动作块内部的时间步顺序 $h$ 由位置编号和 RoPE 表达，二者不可互换。

在联合训练的每一层中，前向按三步执行（[modeling_pi0.py#L73](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L73)）：
1. 前缀与后缀各自使用独立的归一化层及 $Q, K, V$ 投影，再沿序列维拼接，得到统一头空间的 $Q \in \mathbb{R}^{2 \times 8 \times 611 \times 256}$ 与 $K, V \in \mathbb{R}^{2 \times 1 \times 611 \times 256}$。
2. 对拼接后的 $Q, K$ 施加 RoPE，各查询头在共享键值头上计算带掩码的注意力 $\mathrm{softmax}(QK^\top/\sqrt{256} + M)V$。
3. 将注意力输出按原长度切回 560 与 51，分别送入各自的输出投影、残差连接、归一化与前馈层。π0 在残差连接处采用常规相加分支，而 [[algorithms/vla/pi05|π0.5]] 在同一接口上引入了时间门控（[pi_gemma.py#L55](../../../lerobot/src/lerobot/policies/pi_gemma.py#L55)）。

### 2.2 分块因果掩码与有效位置编号

取两个图文位置 $p_1, p_2$、一个状态位置 $q$ 和三个动作位置 $a_1, a_2, a_3$ 为例。传入掩码构造函数的分段标志为 `[0, 0, 1, 1, 0, 0]`，累加后得到组号 $g = [0, 0, 1, 2, 2, 2]$（[vla_utils.py#L60](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L60)）。设 $m_i \in \{0, 1\}$ 为有效掩码，则查询 $i$ 可读取键 $j$ 当且仅当 $m_i m_j = 1$ 且 $g_j \le g_i$：

```text
查询 \ 键   p1 p2  q a1 a2 a3
p1          1  1  0  0  0  0
p2          1  1  0  0  0  0
q           1  1  1  0  0  0
a1          1  1  1  1  1  1
a2          1  1  1  1  1  1
a3          1  1  1  1  1  1
```

该掩码同时决定了两项关键性质：其一，前缀（图文）完全看不到后缀（状态与动作），保证图文 KV 缓存在多步去噪中严格不变；其二，动作块内部双向可见，使早期接近姿态可参考后续带噪抓取姿态进行全局协调。这与自回归预测真实动作 token 的 [[algorithms/vla/fast|π0-FAST]] 不同，后者若采用双向动作掩码会导致目标泄漏。

> [!NOTE] 状态 token 为何独占中间块而非并入动作块
> 状态独占 $g=1$ 施加了两道单向隔离：前缀（$g=0$）不可读状态，避免未见过的状态 token 扰动预训练 VLM；状态不可读带噪动作（$g=2$），使其各层键值与流时间 $t$ 及噪声严格无关。这正是原论文附录 A 能连同状态一并缓存键值的结构前提（见第 4.1 节；而 [[algorithms/vla/pi05|π0.5]] 则直接将状态迁入前缀）。

在位置编号方面，模型通过 `cumsum(pad_masks) - 1` 计算有效位置索引而非直接取物理列号。例如，当两路图像共占 512 位、有效文本为 12 个 token（右补齐至 48）时，状态的 RoPE 位置编号是 $512 + 12 = 524$，尽管其物理槽位在 560。增量缓存解码若误用物理长度作为 RoPE 偏移，会在右补齐样本上引入位置错位。

## 3. 训练目标与损失细节

### 3.1 流时间方向与速度场目标

记归一化的示范动作块为 $A = (a_k, \ldots, a_{k+H-1})$，观测条件为 $c = (I, \ell, q)$。π0 原论文采用时间 $\tau$ 从噪声指向数据的方向：

$$
X^\tau = (1-\tau)\epsilon + \tau A, \qquad \frac{dX^\tau}{d\tau} = A - \epsilon.
$$

LeRobot 公共流匹配模块对 π0 采用 `NOISE_AT_ONE` 约定（[flow_matching.py#L49](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L49)），令 $t = 1 - \tau$（$t=1$ 为纯噪声，$t=0$ 为干净动作）。由链式法则，时间与目标速度同时反号：

$$
x_t = (1-t)A + t\epsilon, \qquad u_t = \frac{dx_t}{dt} = \epsilon - A, \qquad \epsilon \sim \mathcal{N}(0, I).
$$

训练构造样本时，每个样本独立抽取一个流时间标量 $t = 0.001 + 0.999 z$，其中 $z \sim \mathrm{Beta}(1.5, 1)$，再广播至 `[B, 1, 1]`（[flow_matching.py#L236](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L236)，[modeling_pi0.py#L483](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L483)）。同一动作块内各步共享相同的噪声比例 $t$，但各坐标采样独立高斯噪声。由于 $\Pr(z > 0.5) = 1 - 0.5^{1.5} \approx 0.646$，训练样本更偏重高噪声区间；推理阶段则采用均匀时间网格。

忽略补齐位置时，理想训练目标为速度场均方误差：

$$
\mathcal{L} = \mathbb{E}_{A, c, t, \epsilon} \left[ \frac{1}{HD} \sum_{h=1}^{H} \sum_{d=1}^{D} \bigl(v_\theta(x_t, t, c)_{hd} - (\epsilon - A)_{hd}\bigr)^2 \right].
$$

固定 $(x_t, t, c)$ 展开条件平方误差可知，最优速度预测为条件期望 $v^*(x_t, t, c) = \mathbb{E}[\epsilon - A \mid x_t, t, c]$。与直接回归 $\mathbb{E}[A \mid c]$ 不同，流匹配在每个带噪中间状态上估计局部平均速度；不同初始噪声经过不同中间位置，所获速度场随之分化，从而允许单次采样收敛至不同可行模式（实际能否覆盖多模态仍取决于示范分布与模型容量）。

### 3.2 有效掩码与两种归约分母

实际计算损失时，策略层先将误差张量截回真实动作维度 $D$，再利用 `[B, H]` 的有效步标志 $m_{bh}$（`~pad.time.action`）过滤时间补齐位置（[modeling_pi0.py#L1145](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1145)）。记 $E_{bhd}$ 为逐元素平方误差，默认标量归约为全批有效元素均值：

$$
L_{\mathrm{element}} = \frac{\sum_{b,h} \sum_{d=1}^{D} m_{bh} E_{bhd}}{\max\!\bigl(1, D \sum_{b,h} m_{bh}\bigr)}.
$$

当传入 `reduction="none"` 时，模型改为在每个样本内部各自按有效元素平均并返回 `[B]` 向量。若批内各样本有效长度不等，两者的等价性会打破：例如 $D=1$、两样本有效误差分别为 `[1, 1, 1]` 与 `[9]` 时，全批有效元素均值为 $12/4 = 3$，而逐样本均值 `[1, 9]` 再等权平均得 $5$。因此，在对比常规训练与 [[algorithms/reward/weighting|RA-BC 等样本加权]] 方案时，即使权重全为 1，两种归约路径也会给出不同损失尺度（完整分析见 [[algorithms/foundations/objectives|训练目标与损失归约]]）。此外，时间补齐仅在损失端屏蔽，后缀有效掩码仍覆盖全部 $H$ 个动作槽位（[modeling_pi0.py#L594](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L594)），补齐尾步在自注意力中仍可被其他动作位置读取。

> [!NOTE] 维度补零与时间补齐为何只在损失端屏蔽
> 动作补零至 32 维旨在固定跨本体投影形状；因损失裁回前 $D$ 维，单机体微调时其余 $32-D$ 维输出行无梯度，但推理积分 `x ← x - v / N` 仍会更新并回灌全部 32 维。时间补齐在后缀注意力中保持可见，则因部署时不知回合长度、始终在满长 $H$ 步上双向交互，且越界补齐复制末帧而非填零，仅在损失端屏蔽即可避免重复末帧放大梯度。

## 4. 推理与闭环执行

### 4.1 前缀 KV 缓存与 Euler 反向积分

底层模型根据传入嵌入元组 `[prefix, suffix]` 自动分流：训练期同时传入两段执行联合前向；推理期先传入 `[prefix, None]` 完成单次前缀预填充，随后在 $N$ 步去噪循环中仅传入 `[None, suffix]` 复用图文 KV 缓存（[modeling_pi0.py#L319](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L319)，[modeling_pi0.py#L686](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L686)）。在 `NOISE_AT_ONE` 约定下，显式 Euler 积分从 $x_1 = \epsilon$ 出发，沿 $t_j = 1 - j/N$（$j=0, \ldots, N-1$）以负步长更新（[flow_matching.py#L338](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L338)）：

$$
x_{t_j - 1/N} = x_{t_j} - \frac{1}{N} v_\theta(x_{t_j}, t_j, c).
$$

**一维验证示例**：设干净动作 $A=0.2$、初始噪声 $\epsilon=1.2$，则在 $t=0.6$ 处 $x_t = 0.8$，监督速度 $u_t = \epsilon - A = 1$。若预测准确且 $N=10$，下一步更新为 $0.8 - 0.1 \times 1 = 0.7$，沿直线外推 $x_t - t v = 0.2$ 恰好回到目标。若混用了论文正速度标签 $A - \epsilon = -1$ 却保留本地负步长，下一步会移向 $0.9$ 而发散（两种时间约定的系统对比见 [[algorithms/foundations/flow|流匹配时间约定]]）。

完整推理流程如下：

```text
sample_actions(图像, 文本, 状态):
    前缀预填充一次 → 得到 18 层图文 KV 缓存与有效掩码
    x ← 标准高斯噪声 [B, H, 32]
    for j = 0, ..., N - 1:
        t ← 1 - j / N
        用状态、当前 x 与 t 构造后缀嵌入 [B, H+1, 1024]
        浅拷贝图文 KV 缓存，拼接后缀查询对应的注意力掩码
        v ← 动作专家末尾 H 个位置的输出投影
        x ← x - v / N
    return x[:, :, :D]
```

相比原论文附录 A 讨论的“同时缓存状态键值”，LeRobot 本地实现仅预填充并缓存图文前缀，每轮去噪都会重新嵌入状态（后缀注意力掩码形状为 `[2, 1, 51, 611]`；[modeling_pi0.py#L729](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L729)）。每步通过 `clone_past_key_values` 复制前缀缓存，防止上一流时间步写入的动作键值污染下一轮去噪（[vla_utils.py#L104](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L104)）。

仅计每层每头的注意力分数矩阵元素数，当 $P=560, H+1=51, N=10$ 时，缓存前缀使计算量从 $10 \times 611^2$ 降至 $560^2 + 10 \times 51 \times 611$，约为原来的 16.8%（实际端到端耗时还包含视觉塔、投影层、缓存拷贝与显存访存；增加相机数仍会令前缀预填充呈 $P^2$ 增长）。此外，多相机视觉编码在推理且分辨率一致时合批送入视觉塔以提升吞吐，而在训练期逐相机计算以控制激活显存峰值（[modeling_pi0.py#L493](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L493)）。

> [!NOTE] 流匹配缓存的覆写逻辑与双专家下的真实算力占比
> 不同于自回归逐词增长的缓存，去噪每步以新噪声态替换全部 51 个后缀槽位，故须浅拷贝前缀缓存容器，防止上步临时动作键值残留。计入注意力投影与门控前馈乘加，缓存后总计算降至未缓存的约 $11.3\%$，且 10 步动作专家去噪合计仅占单次 VLM 预填充的约 $14.3\%$；MQA 单 KV 头亦使每样本 `bf16` 前缀缓存仅约 9.8 MiB。

### 4.2 动作队列与重规划节拍

与多数动作块策略一致，`predict_action_chunk` 返回整块 `[B, H, D]`（[modeling_pi0.py#L1089](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1089)），而 `select_action` 仅在队列为空时触发规划、每次弹出单步 `[B, D]`（[modeling_pi0.py#L1072](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1072)），回合切换前需调用 `reset()` 清空队列（[modeling_pi0.py#L973](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L973)）。在动态场景中，一旦队列尚有未执行步骤，新观测无法即时修正轨迹；应优先依据可接受的反馈延迟设定 $K$，若需在执行旧块的同时异步计算新块，则应配合整块接口与 [[algorithms/control/rtc|实时动作分块（RTC）]]。

## 5. 实现细节、局限与实验对照

> [!WARNING] 检查点加载的静默回退风险
> 模型构造器仅按配置初始化网络结构（[modeling_pi0.py#L201](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L201)），权重载入发生在独立的加载入口（[modeling_pi0.py#L797](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L797)）。若 `model.safetensors` 读取或解析失败，π0、π0.5 与 π0-FAST 的加载入口均可能仅打印日志提示并返回随机初始化的新建模型（[modeling_pi0.py#L856](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L856)，[modeling_pi05.py#L1171](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1171)，[modeling_pi0_fast.py#L884](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L884)）。执行微调（特别是冻结 VLM 主干）前，务必核对实际加载的权重文件路径与参数匹配报告。

**微调与故障定位建议**：
- **冻结策略选择**：若新任务的相机视角与语义接近预训练分布、主要变化在控制维度或末端动力学，可先开启冻结 VLM 选项，仅训练动作专家与状态/动作投影层（[modeling_pi0.py#L266](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L266)）；若新视角的目标物体在冻结视觉特征中难以区分，则需放开视觉或语言适配参数。
- **整段幅值偏差排查**：若输出动作块整体幅值成比例偏大或偏移，优先核查归一化统计量以及绝对/相对动作变换约定，而不是盲目增加 Euler 积分步数 $N$（积分仅在归一化空间内逼近速度场轨迹，后处理的反归一化与坐标还原错配会直接缩放或平移整段输出）。
