# 多模态注意力：哪些信息可见，哪些计算可以缓存

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/foundations/index|基础卷]] · [[algorithms/foundations/comparisons|下一章：范式对照]]

把相机图像、语言、机器人状态和一段加噪动作接在一起，最关键的设计是决定每一行查询能看见哪些键。这个选择同时决定监督信息会不会泄漏，以及去噪的下一步能否复用前缀计算。

## 1. 用五个位置手算掩码

仓库的 [make_att_2d_masks](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L60) 接受两组不同信号。记 $p_i$ 为当前位置有效，$b_i$ 为是否从这里开始新块，$g_i=\sum_{k\le i}b_k$。则查询 $i$ 可访问键 $j$ 的条件是

$$
M_{ij}=p_i\land p_j\land(g_j\le g_i).
$$

假设两个视觉位置 `I₁ I₂`、一个文本位置 `L`、两个动作位置 `A₁ A₂`，全部有效。块标记 `[0,0,1,1,0]` 累加为 `[0,0,1,2,2]`。按行读查询，按列读键：

```text
       I₁ I₂  L A₁ A₂
I₁      1  1  0  0  0
I₂      1  1  0  0  0
L       1  1  1  0  0
A₁      1  1  1  1  1
A₂      1  1  1  1  1
```

两个动作可以相互看见。对于联合去噪，这允许轨迹各段共同协调。若把相同矩阵用于逐个预测真实动作 token，第一行目标位置可能看到未来答案。自回归路径还要处理输入与目标错一位的问题。将所有 $b_i$ 设为 1 会得到逐位置因果关系；视觉与文本同属前缀时也可让它们位于同一块。

无效相机对应的 $p_j=0$ 会屏蔽该键，也会屏蔽其查询行。这里 `True` 表示有效，而 `pad.time.action=True` 表示补齐。只凭变量名中的 `mask` 猜测真值含义非常容易把整个批次颠倒。

## 2. 从可见性到加法偏置

注意力的一般形式是

$$
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+B\right)V.
$$

[prepare_attention_masks_4d](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L92) 给布尔矩阵加一个可广播的头维，把可见位置映射到 0，其余位置映射到[很大的负常量](../../../lerobot/src/lerobot/utils/constants.py#L127)。这一步适配接收加法偏置的实现。若把 0 和 1 的布尔矩阵直接作为数值偏置传入，原本要屏蔽的位置仍可能进入 softmax。

还要处理无效查询。若整行被屏蔽，仅靠一个相同的有限负数无法定义“该行输出必须为零”。有效性要一直传到下游读取和损失层。否则排除填充键后，平均池化依然可能使用填充查询的结果。

## 3. 位置 ID、时间和模态各自表达什么

[π0 的联合前向](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L623) 将前缀和后缀掩码拼起来，用有效位置的累积和减一生成位置 ID。对 `[1,1,0,1]` 得 `[0,1,1,2]`。第三位没有消耗后续有效位置编号。它与前面累计的**可见性块号**是两个不同量。

扩散或流匹配还有独立的连续时间 $t$。公共[正弦嵌入](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L41)用对数均匀的周期 $P_k=P_{\min}(P_{\max}/P_{\min})^{f_k}$，生成

$$
\phi(t)=\left[\sin(2\pi t/P_k),\cos(2\pi t/P_k)\right]_k.
$$

输出宽度必须为偶数。传 `[B]` 表示每个样本一个噪声水平，传 `[B,H]` 表示每个动作位置一个时间。动作的位置编码说明“这是第几步”，噪声时间说明“这一步离干净动作多远”。两者都不同于相机曝光时间。

## 4. 两套参数如何共享注意力

[π0 的 `compute_layer_complete`](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L73) 是理解双分支模型的入口。每个分支保留自己的归一化、投影和后续变换。只要投影出的注意力表示维度兼容，就能沿 token 轴一起做注意力，再按长度拆回。视觉语言主干和动作专家可以拥有不同隐藏宽度。

这与显式交叉注意力的选择有关。若动作仅需访问已经编码好的上下文，可以让动作端发查询，前缀提供键和值。若两端联合计算，可见性矩阵决定哪一边接收另一边的信息。判断实际耦合强度时应分开问：

- 前向中，动作能否读取语言，语言能否读取动作？
- 反向中，动作损失的梯度能否沿键和值进入语言主干？
- 优化器是否包含这些参数，它们是否被冻结？

前缀在前向中看不到后缀，动作损失仍可通过读取前缀的路径影响主干。只有结合参数冻结、梯度截断和优化器参数组，才能判断训练时哪些知识会改变。参见 [[algorithms/vla/fineart|FineART-VLA]] 与 [[algorithms/methods/adaptation|参数适配]]。

## 5. 为什么可以只算一次前缀

若图像和文本在整次积分中保持不变，且前缀位置看不到动作后缀，则每层前缀的 K、V 都与当前动作噪声无关。第一次编码后可以缓存，后续只重算后缀。具体分支见 [π0 推理](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L686) 与[缓存复制](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L104)。

设前缀长 $P$，后缀长 $S$，迭代 $K$ 次。忽略头数、隐藏宽度和投影，仅数稠密注意力分数矩阵元素：

$$
C_\text{full}=K(P+S)^2,\qquad
C_\text{cache}=P^2+KS(P+S).
$$

取 $P=512,S=64,K=10$，两者为 3,317,760 和 630,784，相差约 5.26 倍。这是分数矩阵的理论工作量比。缓存读写、视觉编码、前馈网络、内核选择和设备带宽都会改变端到端时间。若每个元素占 $b$ 字节、层数 $L$、KV 头数 $h$、每头宽 $d$，仅前缀 KV 约需 $2BLPhdb$ 字节。

**复用范围。** 同一动作块内的去噪迭代可共享条件。新的相机帧、文本改写、有效长度、位置编号或前缀可见性改变，都可能使缓存失效。若缓存对象允许追加，又把上一步的临时后缀留在里面，下一次计算会多看到一段历史，且内存随积分步数增长。

## 6. 条件归一化何时进入残差

[PiGemmaRMSNorm](../../../lerobot/src/lerobot/policies/pi_gemma.py#L86) 先用 float32 计算均方，再做

$$
\bar x=x/\sqrt{\operatorname{mean}(x^2)+\varepsilon},\quad
(\gamma,\beta,g)=Wc+b,\quad
y=(1+\gamma)\odot\bar x+\beta.
$$

调制之后，[门控残差](../../../lerobot/src/lerobot/policies/pi_gemma.py#L55) 把分支结果乘以 $g$ 再加回主路径。普通二维条件全序列广播；三维条件逐 token 调制，[长度检查和拆分](../../../lerobot/src/lerobot/policies/pi_gemma.py#L131) 保证位置一一对应。这样模型可以让动作前缀处于干净端，后缀仍处于去噪中间态。线性层的权重在这里被初始化为零，源码没有在同一行清零偏置，因此不宜直接假设每个初始门值恰好为零。

带着这六个问题再读 [[algorithms/vla/pi0|π0]]、[[algorithms/vla/pi05|π0.5]]、[[algorithms/vla/fast|FAST]] 和 [[algorithms/world/longwam|Long-WAM]]，就能区分它们到底在序列、时间还是状态复用上做了不同选择。
