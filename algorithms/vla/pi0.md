# π0：图文模型怎样生成一整段连续动作
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/pi05|下一章：π0.5]]

假设夹爪要绕过杯子去拿抹布。示范里有的从左绕，有的从右绕。若直接对同一观测回归一条轨迹，逐点平方误差的最优解是条件均值，可能恰好穿过杯子。π0 也用平方误差，却让网络回答另一个问题：**给定图像、指令、关节状态和一整块带噪动作，此时要沿哪个方向移动这块动作？** 推理时从不同的初始噪声出发，可以沿不同路径得到连贯的动作块。

[Black 等人的 π0 论文](https://arxiv.org/abs/2410.24164)第 IV 节和附录 A 把这个问题拆成两部分：让预训练视觉语言模型（VLM）解释场景，让一组较小的 Transformer 权重处理机器人状态和连续动作。LeRobot 的入口是 [PI0Policy](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L761)，核心是 [PI0Pytorch](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L411)。要理解推理开销，先分清三个长度。

| 量 | 配置默认值 | 具体改变了什么 |
|---|---:|---|
| $H$，`chunk_size` | 50 | 一次联合建模的动作步数，也是训练样本要取的未来窗口 |
| $K$，`n_action_steps` | 50 | 单步接口每次向队列放多少步，要求 $K\le H$ |
| $N$，`num_inference_steps` | 10 | 每块求多少次速度场，每次同时更新全部 $H$ 步 |

在假设的 25 Hz 控制器上，$H=50,K=5,N=10$ 表示规划 2 秒，执行 0.2 秒就根据新观测重新规划。一次规划仍要做 10 次速度预测。缩短 $K$ 会提高每秒请求的块数，减少 $N$ 才直接减少每块的积分次数。参见 [PI0Config](../../../lerobot/src/lerobot/policies/pi0/configuration_pi0.py#L32) 和[动作采样偏移](../../../lerobot/src/lerobot/policies/pi0/configuration_pi0.py#L178)。

## 跟踪一次训练调用

取批量 $B=2$，两台相机，状态宽度 8、动作宽度 $D=7$。假设每路图像输出 256 个视觉 token，文本按默认值右补齐到 48。以下长度都含物理占位；哪些位置可见由掩码另行决定。

1. [处理器](../../../lerobot/src/lerobot/policies/pi0/processor_pi0.py#L127)给任务文本补换行，再用 PaliGemma 词表编码。默认状态和动作按均值、标准差归一化。启用相对动作时，先以状态为参照转换指定关节，再归一化；输出依次反归一化、还原绝对动作。两端共享同一个 `relative_step`。关节名和参照时刻见 [[algorithms/methods/actions|动作表示]]。
2. [图像预处理](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L996)按配置顺序收集存在的相机，必要时等比缩放、居中补边，再以 $2I-1$ 把 `[0,1]` 映到 `[-1,1]`。缺失的相机在末尾追加全为 −1 的图像和假掩码；全部缺失会报错。把原始 0–255 像素只改成浮点数会破坏亮度分布。
3. [PI0Policy.forward](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1131)把状态补到 `[2,32]`，动作补到 `[2,50,32]`，按补齐后的形状生成标准高斯噪声，每个样本抽一个流时间。实际调用的 [pad_vector](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L116) 默认保留超宽输入；若有 36 个关节而投影层仍接收 32 维，错误会出现在矩阵乘法处。
4. [PI0Pytorch.forward](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L607)创建带噪动作、前后缀嵌入、注意力掩码和位置编号，做一次联合前向，取最后 50 个位置投影回 32 维。返回 `[2,50,32]` 的逐元素误差，策略层再决定哪些元素参与平均。

## 流时间为什么从 1 走到 0

把控制时刻记为 $k$，归一化的示范块记为 $A=(a_k,\ldots,a_{k+H-1})$，条件记为 $c=(I,\ell,q)$。论文的流时间 $\tau$ 从噪声走向数据：

$$
X^\tau=(1-\tau)\epsilon+\tau A,\qquad
\frac{dX^\tau}{d\tau}=A-\epsilon .
$$

本地 [FlowConvention.NOISE_AT_ONE](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L49) 令 $t=1-\tau$。代入后，链式法则同时改变时间和速度的符号：

$$
x_t=(1-t)A+t\epsilon,\qquad
u_t=\frac{dx_t}{dt}=\epsilon-A,\qquad
\epsilon\sim\mathcal N(0,I).
$$

[构造训练输入](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L236)时，`time` 从 `[B]` 广播成 `[B,1,1]`。同一块的各步共享噪声比例，各个动作坐标有自己的噪声值。[时间采样](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L483)默认取 $t=0.001+0.999z,\ z\sim\mathrm{Beta}(1.5,1)$。例如 $\Pr(z>0.5)=1-0.5^{1.5}\approx0.646$，较多训练样本落在噪声较大的一侧。推理用均匀时间网格。

忽略补位时，训练目标为

$$
\mathcal L=\mathbb E_{A,c,t,\epsilon}\frac{1}{HD}
\sum_{h=1}^H\sum_{d=1}^D
\left(v_\theta(x_t,t,c)_{hd}-(\epsilon-A)_{hd}\right)^2 .
$$

固定 $x_t,t,c$，将条件平方误差展开为预测值到条件均值的平方距离加条件方差，可得最优速度 $v^*=\mathbb E[\epsilon-A\mid x_t,t,c]$。这解释了开头的绕行例子：网络在每个带噪位置估计一个局部平均速度。不同初值经过不同位置，后续速度随整块轨迹改变；直接回归 $\mathbb E[A\mid c]$ 则没有这条随采样状态改变的路径。是否学到两种绕法仍取决于示范和模型。

[Euler 积分](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L338)令 $x_1=\epsilon$，第 $j$ 次求值的时间为 $t_j=1-j/N$，其中 $j=0,\ldots,N-1$，再做

$$
x_{t_j-1/N}=x_{t_j}-\frac{1}{N}v_\theta(x_{t_j},t_j,c).
$$

手算一维：$A=0.2,\epsilon=1.2$，在 $t=0.6$ 时 $x_t=0.8$，监督速度为 $1$。若预测精确，$N=10$ 时下一步是 $0.7$，直线外推 $x_t-tv=0.2$。若移植了论文的速度标签却保留本地负步长，下一步会变成 $0.9$，恰好远离目标。真实推理只有初始噪声和条件，每一步都要重新估计速度。两种时间约定的其他实例见 [[algorithms/foundations/objectives|训练目标]]。

## 两种宽度怎样共用一次注意力

从代码复用关系看，π0、π0.5 和 π0-FAST 都通过 [PaliGemmaModelWithPiGemma](../../../lerobot/src/lerobot/policies/pi_gemma.py#L354) 把语言部分换成 [PiGemmaModel](../../../lerobot/src/lerobot/policies/pi_gemma.py#L207)，它把条件归一化、位置和键值缓存传入解码层。另一条复用关系贯穿 π0、π0.5 和 [[algorithms/vla/smolvla|SmolVLA]]：三者共用[训练插值](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L188)和[推理积分](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L256)。因此修改时间方向会牵涉不同骨干上的连续策略，而修改 PiGemma 的缓存接口还会牵涉离散策略。

[默认两组 Gemma 参数](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L156)的残差宽度分别是 2048 和 1024，前馈层宽度分别是 16384 和 4096。两边都有 18 层、8 个查询头、1 个键值头，头宽 256。**对齐的是每层的注意力头空间。** 每个 token 所走的权重由其所属片段固定，动作向量直接投影，专家的词嵌入表已[移除](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L237)。

- [前缀](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L507)按相机顺序拼接 SigLIP 图像特征和文本嵌入，得到 `[2,560,2048]`，其中 $P=2\times256+48=560$。
- [后缀](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L544)先把状态投影为一个 `[2,1,1024]` token。带噪动作逐步投影到 1024 维，和广播后的时间嵌入拼成 2048 维，经两层线性变换与中间的 SiLU 回到 1024 维。拼上状态，后缀为 `[2,51,1024]`。

记 $w=1024$，时间编码的 $w/2$ 个周期在 $0.004$ 到 $4$ 间按几何级数取值。用每个周期的正弦、余弦表征同一个 $t$，得到

$$
e_h=W_3\,\mathrm{SiLU}\!\left(W_2[W_1x_{t,h};\phi(t)]\right).
$$

上式省略偏置。[正弦时间嵌入](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L41)描述去噪进度，序列中第几个动作则由位置编号和旋转位置编码（RoPE）表达。交换两者会让模型把动作先后误解成噪声强弱。

训练时，[compute_layer_complete](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L73) 依次执行：

1. 两段各用自己的归一化和 $Q,K,V$ 投影。按序列维拼接后，$Q$ 为 `[2,8,611,256]`，$K,V$ 各为 `[2,1,611,256]`。
2. 对拼好的 $Q,K$ 施加 RoPE。各查询头读取共享的键值头，在允许的位置上计算 $\mathrm{softmax}(QK^\top/\sqrt{256}+M)V$。
3. 按原段长切回 560 和 51，各自执行输出投影、残差、归一化和前馈层。[PiGemma 的残差函数](../../../lerobot/src/lerobot/policies/pi_gemma.py#L55)在 π0 中走普通相加分支。[[algorithms/vla/pi05|π0.5]] 在这里引入时间门控。

### 把掩码展开到六个位置

取两个图文位置 $p_1,p_2$、一个状态 $q$、三个动作 $a_1,a_2,a_3$。送给 [make_att_2d_masks](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L60) 的分段标志为 `[0,0,1,1,0,0]`，累加得到组号 $g=[0,0,1,2,2,2]$。设 $m_i$ 表示位置有效，则查询 $i$ 能读键 $j$ 当且仅当 $m_i m_j=1$ 且 $g_j\le g_i$。

```text
查询 \ 键   p1 p2  q a1 a2 a3
p1          1  1  0  0  0  0
p2          1  1  0  0  0  0
q           1  1  1  0  0  0
a1          1  1  1  1  1  1
a2          1  1  1  1  1  1
a3          1  1  1  1  1  1
```

动作之间双向可见，所以前一步能根据后续的带噪抓取姿态调整接近角度。整块的输入在推理第一步就存在，来自高斯噪声。换成逐 token 预测真实动作标签的 [[algorithms/vla/fast|π0-FAST]] 时，沿用这个动作块会泄露答案。

另一次累加 `cumsum(pad_masks)-1` 计算的是有效位置编号。例如文本实际只有 12 个 token，两路图均有效，状态位置编号是 $512+12=524$，物理槽位却是 560。缓存解码若用物理长度当作 RoPE 偏移，会在右补齐的样本上引入偏差。

## 推理时缓存哪些值

[PaliGemmaWithExpertModel.forward](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L319) 根据传入的两段嵌入分流。训练同时传入两段并逐层联合计算；推理先传 `[prefix,None]`，后续每步传 `[None,suffix]`。上面的掩码保证第一块的输出与动作无关，因此在一次规划内可直接复用。

```text
sample_actions(图像，文本，状态)
  前缀编码一次 → 每层的图文 K,V 和有效位
  x ← 初始噪声
  对 j = 0,…,N-1：
      t ← 1 - j/N
      从状态、x、t 重新构造后缀
      复制图文缓存，拼出后缀查询能看的列
      v ← 专家最后 H 个位置的输出投影
      x ← x - v/N
  返回 x 的真实动作维
```

[预填充](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L686)只缓存图文。论文附录 A 还讨论了缓存状态的键值；本地 [denoise_step](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L729) 每轮重新嵌入状态，后缀查询的掩码形状为 `[2,1,51,611]`。每轮用 [clone_past_key_values](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L104) 复制前缀缓存，避免把上一个流时间的动作历史带到下一轮。新观测触发新规划时会重算图文。

只数注意力分数矩阵的元素，每个头每层从 $10\times611^2$ 变成 $560^2+10\times51\times611$，约为原来的 16.8%。这个估计省略了投影、视觉编码、缓存复制和显存访问。若继续增加相机，前缀预填充仍含 $P^2$ 项。[多相机编码](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L493)在推理且形状一致时合批送入视觉塔，训练时逐相机计算以控制激活峰值。

## 为什么损失和单步执行都值得单独检查

[策略层的损失归约](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1145)先截到 `output_features[ACTION]` 的真实宽度，再用 `[B,H]` 的 `pad.time.action` 去掉时间补位。若 $m_{bh}$ 为有效动作标志，$E$ 是逐元素平方误差，默认标量为

$$
L=\frac{\sum_{b,h}\sum_{d=1}^{D}m_{bh}E_{bhd}}
{\max(1,D\sum_{b,h}m_{bh})}.
$$

`reduction="none"` 则为每个样本单独算分母。取 $D=1$，第一条有效误差为 `[1,1,1]`，第二条仅 `[9]`，标量是 $12/4=3$；逐样本结果为 `[1,9]`，再等权平均是 5。比较 [[algorithms/reward/weighting|按样本加权]] 和常规训练时，这个差异即使权重全为 1 也会出现。时间补位过滤发生在损失端；[后缀有效位](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L594)仍覆盖全部动作，受补位影响的尾部输入也能被其他动作读取。

[predict_action_chunk](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1089) 返回整块 `[B,H,D]`；[select_action](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1072) 仅在队列为空时重新规划，每次弹出 `[B,D]`。若夹爪开始闭合后物体被移走，队列中尚未执行的动作仍来自旧图像。对快速变化的场景，优先按可接受的反馈间隔选 $K$，再评估计算预算；需要重叠规划时走整块接口和 [[algorithms/methods/rtc|实时动作分块]]。每轮任务开始用 [reset](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L973) 清空队列。

最后分清结构与权重。[构造器](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L201)按配置创建网络，[加载入口](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L797)才读取训练好的策略。这里有个会掩盖训练起点的失败分支：若 `model.safetensors` 解析或读取失败，[π0](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L856)、[π0.5](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1171) 和 [π0-FAST](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L884) 的各自加载入口都可能打印提示并返回刚构造的模型。微调前应核对实际加载的文件和参数匹配结果，尤其是在准备冻结骨干时。

在视角和语义接近、控制维度变化较大的任务上，可先尝试[冻结 VLM](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L266)训练专家和投影；若新相机的关键物体在视觉特征中已难分辨，冻结整条视觉语言路径会限制适应能力。若症状是整段动作幅度一致地偏大，应先查归一化统计和绝对、相对动作约定，再考虑调整积分步数。
