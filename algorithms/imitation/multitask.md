# 多任务 DiT：语言条件调制与动作块生成

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/imitation/index|模仿学习卷]] · [[algorithms/imitation/dagger|下一章：DAgger]]

多任务 DiT（Multi-Task DiT）用一套策略学习多项任务，以语言指令区分相同观测下的操作目标。模型沿用 [TRI 原论文](https://arxiv.org/abs/2507.05331)的扩散 Transformer，通过自适应层归一化（AdaLN）将指令、图像和机器人状态作为条件引入每一层。LeRobot 0.7.2 的策略入口为 `MultiTaskDiTPolicy`，在扩散目标之外还支持流匹配（[modeling_multi_task_dit.py#L84](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L84)）。

## 1. 输入输出与数据契约

### 1.1 观测窗口与动作对齐

记当前帧为 $t$，批大小为 $B$，机器人状态维度为 $S$，动作维度为 $D$。训练时，观测序列与目标动作块从同一帧开始，当前帧对应观测序列的末项。因此，若观测窗口包含历史帧，生成的动作块开头也包含与这些历史帧对齐的动作（[configuration_multi_task_dit.py#L33](../../../lerobot/src/lerobot/policies/multi_task_dit/configuration_multi_task_dit.py#L33)，[configuration_multi_task_dit.py#L254](../../../lerobot/src/lerobot/policies/multi_task_dit/configuration_multi_task_dit.py#L254)）。

| 参数 | 含义 | 默认值 | 张量形状 | 相对当前帧的默认偏移 |
|---|---|---:|---|---|
| `n_obs_steps` | 观测长度 $O$ | 2 | 状态 $[B,O,S]$ | $[-1,0]$ |
| `horizon` | 生成长度 $H$ | 32 | 目标或生成动作块 $[B,H,D]$ | $[-1,0,\ldots,30]$ |
| `n_action_steps` | 执行长度 $R$ | 24 | 入队动作 $[B,R,D]$ | $[0,1,\ldots,23]$ |

从 0 开始编号，当前帧对应动作块的第 $O-1$ 项，策略从这一项起截取连续 $R$ 步。默认 $O=2,H=32,R=24$，完整动作块的形状为 $[B,32,D]$，第 0 项对应 $t-1$。因此 `predict_action_chunk` 从 $O-1=1$ 开始，返回切片 `[:,1:25]`，覆盖 $t$ 到 $t+23$（[modeling_multi_task_dit.py#L135](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L135)）。生成但未执行的头尾步并非冗余：首步 $t-1$ 使动作块与观测历史起点对齐，尾部 $t+24$ 至 $t+30$ 在双向自注意力中为前 $R$ 步提供后续运动约束，而提前截断执行可减少开环尾部的误差累积。

> [!NOTE] 回合末尾的训练起点
> 若未指定 `drop_n_last_frames`，配置会按执行段之后剩余的动作步数计算该值，默认为 $H-R-O+1=7$。采样器据此丢弃回合末尾的 7 个训练起点，最后一个保留起点对应的动作块仍可能需要补齐。[[algorithms/imitation/diffusion|一维 U-Net 扩散策略]]的同名参数默认固定为 7，调整窗口长度后两者可能不同（[configuration_multi_task_dit.py#L117](../../../lerobot/src/lerobot/policies/multi_task_dit/configuration_multi_task_dit.py#L117)）。

### 1.2 任务文本去重与样本索引

同一批次中的多条轨迹可以共享一条指令。添加批维度后，`DedupTaskTokenizerProcessorStep` 从补充数据中读取任务字符串，按首次出现的顺序去重，并为每条轨迹保存文本行号。分词后，处理器将批次移至目标设备，对图像做均值-标准差归一化，对状态和动作做最小值-最大值归一化（[processor_multi_task_dit.py#L125](../../../lerobot/src/lerobot/policies/multi_task_dit/processor_multi_task_dit.py#L125)，[tokenizer_processor.py#L124](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L124)）。

设批次中有 $U$ 条不同的指令，默认每条指令截断或向右补齐至 77 个 token。以 $B=4$、$U=2$ 为例，`observation.language.tokens` 与 `attention_mask` 的形状均为 $[2,77]$，`observation.language.row_index` 的形状为 $[4]$。各样本与文本行的对应关系如下（[configuration_multi_task_dit.py#L89](../../../lerobot/src/lerobot/policies/multi_task_dit/configuration_multi_task_dit.py#L89)）：

```text
任务       = [拿红杯, 拿蓝杯, 拿红杯, 拿红杯]
去重任务   = [拿红杯, 拿蓝杯]
row_index  = [0, 1, 0, 0]
```

处理器按字符串缓存 token 编号与注意力掩码，每批仍由文本编码器处理 $U$ 行输入。上例中，三条“拿红杯”的轨迹共用第 0 行文本特征，各自的动作误差分别计入损失，梯度在共享的文本投影层汇总——只要文本编码与投影无随机丢弃，这在梯度上与逐条重复编码 $B$ 份文本完全等价，仅将文本侧计算量缩减至 $U/B$。因此，打乱轨迹顺序时应同步重排 `row_index`，直接用四条轨迹的索引重排两行 token 会造成索引越界或指令错配。

> [!WARNING] 跨批次缓存的序列长度
> 处理器只对缓存中缺失的字符串分词，随后直接堆叠各条指令的缓存结果。若将默认的 `max_length` 改为 `longest`，不同批次首次出现的指令可能补齐到不同长度，日后在同一批次中便无法堆叠。固定补齐长度可使各批次的缓存行等长（[processor_multi_task_dit.py#L65](../../../lerobot/src/lerobot/policies/multi_task_dit/processor_multi_task_dit.py#L65)）。

## 2. 模型结构与信息流

### 2.1 多模态观测编码

文本与图像默认由 [CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16/blob/main/config.json) 分别编码。冻结的文本模型输出 512 维 `pooler_output`，可训练的线性层将其映射至动作网络的隐藏维度 $d_{\mathrm h}=512$。按 `row_index` 还原样本顺序后，指令向量沿时间轴广播，两帧观测共享当前指令（[modeling_multi_task_dit.py#L248](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L248)，[modeling_multi_task_dit.py#L396](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L396)）。

设 $N$ 台相机的图像尺寸均为 $H_I\times W_I$。默认共享视觉编码器时，输入从 $[B,O,N,3,H_I,W_I]$ 展平为 $[BON,3,H_I,W_I]$；独立编码时，每个编码器处理 $BO$ 张图像。图像按需缩放后，训练时随机裁剪，评估时居中裁剪。各路特征按机位顺序拼接（[modeling_multi_task_dit.py#L317](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L317)，[modeling_multi_task_dit.py#L367](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L367)）。

视觉编码器取 `last_hidden_state[:,0]`，每幅图仅保留一个 $V=768$ 维的 `[CLS]` 向量。图像块与文本 token 均已在各自的编码器内汇总，因此增加相机或延长指令时，动作 Transformer 的序列长度仍为 $H$。延续上例，取 $N=2$、$S=7$、$D=7$，各阶段的张量形状如下（[modeling_multi_task_dit.py#L230](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L230)）：

| 中间张量 | 本例形状 | 生成方式 |
|---|---|---|
| 指令投影 | $[2,512]$ | 每条不同的指令对应一行 |
| 每帧文本特征 | $[4,512] \to [4,2,512]$ | 按行号还原至 4 条轨迹，再沿时间轴广播 |
| 图像 `[CLS]` | $[16,768]$ | 4 条轨迹 × 2 帧 × 2 台相机 |
| 每帧视觉特征 | $[4,2,1536]$ | 两台相机沿特征维拼接 |
| 每帧联合条件 | $[4,2,2055]$ | $7+1536+512$，顺序为状态、视觉、文本 |
| 观测条件 $c$ | $[4,4110]$ | 合并观测时间轴与特征轴 |
| 调制条件 $f$ | $[4,4366]$ | 在 $c$ 前拼接 256 维生成时间嵌入 |
| 动作隐藏序列 | $[4,32,512]$ | 每步动作由 7 维线性投影至 512 维 |

> [!NOTE] 单向量压缩与文本沿时间轴重复的取舍
> 每幅图仅保留单个 `[CLS]` 向量，使动作 Transformer 序列长度固定为 $H$，不随相机数 $N$ 或文本长度增长，代价是丢失特征图的空间位置信息（见第 5 节与 ACT 对照）。静态指令 `[4,512]` 广播为 `[4,2,512]` 再展平入 $c$，便于按帧统一拼接，但也使指令在 $c$ 中重复 $O$ 次并增加调制权重。

观测条件 $c$ 的维度为 $O(S+NV+d_{\mathrm h})$。即使共享视觉主干，增加一台相机也会使每层调制输入增加 $OV$ 维。默认 6 层各输出 $6d_{\mathrm h}$ 个调制系数，本例 6 层调制线性层本身已含 $6\times4366\times(6\times512)=80\,474\,112$ 个权重，每多一台相机就再新增 $6\times(2\times768)\times(6\times512)=28\,311\,552$ 个权重（约增 35%）。比较共享与独立视觉主干时应固定机位数（[modeling_multi_task_dit.py#L345](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L345)）。

> [!WARNING] 缺少任务描述或机器人状态
> 调制层的输入维度在构造时已计入文本特征。若绕过处理器且省略文本 token，`encode` 会跳过文本拼接，导致调制层的输入维度不足。即使只训练单一任务，也应为每条样本提供一致的任务描述。状态字段则在 `encode` 入口就由 `batch[OBS_STATE]` 直接读取，缺失时会触发键错误（见 [[architecture/data/language|语言输入与处理器]]）。

### 2.2 生成时间与自适应层归一化

位置编码用动作序号 $j$ 表示轨迹中各步的先后次序。生成时间 $\tau$ 描述整个动作块所处的噪声等级或流匹配进度，经正弦嵌入与多层感知机（MLP）映射为 256 维向量，再与 $c$ 拼接为 $f$。生成一个动作块时，观测条件 $c$ 保持固定，调制条件 $f$ 则随 $\tau$ 逐次更新（[modeling_multi_task_dit.py#L600](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L600)）。

每个 Transformer 块的调制层独立地对 $f$ 施加 SiLU 激活和线性变换，输出六个形状为 $[B,d_{\mathrm h}]$ 的向量。自注意力分支与前馈分支各使用一组偏移、缩放和门控向量，分别以下标 $a$ 和 $m$ 区分。对输入隐藏序列 $X$，记带偏移 $b$ 和缩放增量 $s$ 的层归一化为（[modeling_multi_task_dit.py#L561](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L561)）：

$$
M(X;b,s)=(1+s)\odot\operatorname{LN}(X)+b,
$$

其中 $\odot$ 表示逐元素乘法。缩放写作 $1+s$ 而非直接乘以 $s$，是为了在后文的零初始化（$s=b=0$）下使 $M(X;0,0)$ 退化为 $\operatorname{LN}(X)$ 而非零张量，从而保证注意力与前馈分支的初始输出非零、门控参数在首次反向传播时能获得有效梯度。偏移与缩放作用于归一化后的分支输入，门控向量 $g_a,g_m$ 则控制各分支输出对残差更新的贡献。六个向量都沿 $H$ 个动作步广播，因此同一条指令可以同时影响整段轨迹。两个分支依次更新隐藏序列：

$$
\begin{aligned}
X'&=X+g_a\odot\operatorname{Attn}(M(X;b_a,s_a)),\\
X''&=X'+g_m\odot\operatorname{MLP}(M(X';b_m,s_m)).
\end{aligned}
$$

各动作步共享调制系数，但每一步都可以通过双向自注意力读取其他步的动作特征。例如，第 1 步的接近方向可以参考第 20 步的候选抓取姿态。训练时，网络读取整段带噪轨迹；推理时，每次迭代也同时更新全部 $H$ 步，因而可以在生成过程中协调接近与抓取两个阶段。

> [!NOTE] AdaLN-Zero 初始化与首次反向传播
> 初始化时，各调制线性层的权重和偏置均为零。此时 $g_a=g_m=0$，每个 Transformer 块都是恒等映射，但输入与输出投影仍在起作用，全网的初始预测通常非零。固定带噪输入时，单独改变指令或生成时间会得到相同输出。首次反向传播可依据分支输出更新门控参数，而零门控使分支内部参数的梯度为零。因此应使用训练后的权重评估指令的作用（[modeling_multi_task_dit.py#L640](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L640)）。

### 2.3 动作序列的位置编码

默认的 RoPE 将每个注意力头的前后两半分量配对，按动作序号旋转查询与键。因此每头维度须为偶数，默认 8 个头，每头 $512/8=64$ 维。记 $R_i$ 为序号 $i$ 对应的旋转矩阵，则在同一频率下，查询与键的内积满足 $(R_iq)^\top(R_jk)=q^\top R_{j-i}k$，注意力分数由此包含两步之间的相对间距（[modeling_multi_task_dit.py#L438](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L438)）。

> [!WARNING] 绝对位置编码与 RoPE 的开关相互独立
> 使用文档称启用绝对位置编码会关闭 RoPE，LeRobot 0.7.2 的构造器实际分别读取 `use_positional_encoding` 和 `use_rope`。两者同时开启时，模型先将可学习的绝对位置向量加到动作投影上，再在注意力层中旋转查询与键（[multi_task_dit.mdx#L151](../../../lerobot/docs/source/multi_task_dit.mdx#L151)，[modeling_multi_task_dit.py#L612](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L612)）。
>
> 若要单独评估绝对位置编码，应在开启 `use_positional_encoding` 的同时显式设置 `use_rope=False`。若两者均关闭，各动作步共享同一条件且缺少显式的顺序信息。此时在评估模式下重排输入动作，输出会按相同方式重排。

## 3. 训练目标与损失细节

### 3.1 预测目标与有效元素归约

策略在初始化时按 `objective` 选择训练目标。训练入口 `forward` 先将预处理后的多路图像沿机位轴堆叠，再通过 `ObservationEncoder.encode` 构造观测条件 $c$，最后由所选目标计算损失。两种目标使用相同的预测器结构，带噪动作块与网络输出的形状均为 $[B,H,D]$，但输出所表示的物理量不同（[modeling_multi_task_dit.py#L201](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L201)）。

| `objective` | 生成时间 | 监督目标 $Y$ | 默认推理方法 |
|---|---|---|---|
| `diffusion`（默认） | 离散噪声等级 $k$，共 100 级 | 默认预测噪声 `epsilon`，也可预测干净动作 `sample` | DDPM，`num_inference_steps=None` 时沿用 100 步 |
| `flow_matching` | 连续时间 $\tau$，默认按反转后的 Beta 分布采样 | 沿插值路径的速度 | Euler，`num_integration_steps=100` |

记 $A$ 为归一化后的示教动作块，$\epsilon$ 为同形的标准高斯噪声，$X_\tau$ 为生成时间 $\tau$ 对应的带噪动作块。以 $f_\theta$ 表示预测器，下标 $b,j,d$ 分别索引样本、动作步和动作分量。若 $m_{bj}$ 表示该步是否计入损失，两种目标均按下式计算逐元素均方误差：

$$
\mathcal L=\frac{\sum_{b,j,d}m_{bj}\big(f_\theta(X_\tau,\tau,c)_{bjd}-Y_{bjd}\big)^2}
{\max(1,D\sum_{b,j}m_{bj})}.
$$

默认 `do_mask_loss_for_padding=False`，所有 $m_{bj}$ 均为 1，损失按全部元素取均值（回合末尾越界补齐的动作也按同等权重参与监督）。只有开启该选项且批次含有 `pad.time.action` 时，才以 `~pad.time.action` 作为有效步掩码。此时分母为全批有效步数乘以动作维度 $D$，下限为 1（[modeling_multi_task_dit.py#L717](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L717)，[modeling_multi_task_dit.py#L785](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L785)）。

> [!WARNING] 缺少时间掩码时的损失
> 设一条标量动作序列的逐步平方误差为 $[1,4,9]$，末步为补齐项。启用掩码且提供有效的时间字段时，仅前两步参与归约，损失为 $(1+4)/2=5/2$。若批次缺少 `pad.time.action`，即使已开启掩码选项，损失仍为 $(1+4+9)/3=14/3$。

### 3.2 扩散目标

扩散目标 `DiffusionObjective` 默认从 0 到 99 的整数中为每条轨迹独立、均匀地抽取一个噪声等级 $k$。同一动作块的所有步共享该等级，预测器只需做一次前向计算。记 $\bar\alpha_k$ 为调度器的累计保留系数，则带噪输入及 `prediction_type` 对应的监督目标为（[modeling_multi_task_dit.py#L698](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L698)）：

$$
X_k=\sqrt{\bar\alpha_k}A+\sqrt{1-\bar\alpha_k}\epsilon,\quad
Y=\begin{cases}
\epsilon & \text{epsilon，默认},\\
A & \text{sample}.
\end{cases}
$$

> [!NOTE] 预测目标的隐式加权与时间方向约定
> `epsilon` 与 `sample` 可由前向加噪公式互换，但换算到干净动作误差时，`epsilon` 损失会额外乘以系数 $\bar\alpha_k/(1-\bar\alpha_k)$：前者侧重低噪声细调，后者对各步动作误差等权（见 [[algorithms/imitation/diffusion|Diffusion Policy]]）。此外，此处 $k=0$ 为干净动作、$k=99$ 为强噪声，推理逆向去噪；下节流匹配的时间方向恰好相反。

### 3.3 流匹配目标

当 `objective=flow_matching` 时，生成时间 $\tau$ 从噪声端的 0 增至数据端的 1。记 $\sigma=\text{sigma\_min}$ 为终点保留的噪声系数，训练时为每条轨迹采样一个连续时间，并沿动作步和动作维度广播。对插值路径求导即可得到速度目标（[modeling_multi_task_dit.py#L775](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L775)）：

$$
X_\tau=\tau A+[1-(1-\sigma)\tau]\epsilon,\qquad
Y=\frac{dX_\tau}{d\tau}=A-(1-\sigma)\epsilon.
$$

路径起点为 $X_0=\epsilon$，终点为 $X_1=A+\sigma\epsilon$，默认 $\sigma=0$ 时终点恰为示教动作。对给定的一对示教与噪声，沿直线的速度恒定。训练时，多条轨迹可以经过相近的带噪状态，均方误差下的最优预测是给定当前位置、时间和观测的条件平均速度。沿这一速度场生成的轨迹通常会弯曲，因而推理仍需要数值积分。

**标量示例**：取 $A=0.7,\epsilon=-0.5,\sigma=0.1,\tau=0.4$。带噪输入为 $0.28+0.64(-0.5)=-0.04$，速度目标为 $0.7-0.9(-0.5)=1.15$。沿这条直线继续积分 $0.6$ 个时间单位，得到 $-0.04+0.6\times1.15=0.65$，恰好等于 $A+\sigma\epsilon$。

训练时，生成时间的采样分布决定了插值路径上各段接受监督的频率。默认先抽取 $u\sim\operatorname{Beta}(1.5,1)$，再取 $\tau=0.999(1-u)$。由于 $u$ 的分布偏向较大的取值，反转后训练样本更集中于噪声起点一侧，生成时间的期望为（[modeling_multi_task_dit.py#L763](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L763)）：

$$
\mathbb E[\tau]=0.999\left(1-\frac{1.5}{1.5+1}\right)=0.3996.
$$

> [!NOTE] 反转 Beta 采样与 0.999 上界的动机
> $v=1-u\sim\operatorname{Beta}(1,1.5)$，密度 $1.5(1-v)^{0.5}$ 在噪声端最大，使 $1-0.5^{1.5}\approx64.6\%$ 的样本落在高噪声前半段，强化网络早期依据 $c$ 决定轨迹方向的能力。系数 $0.999$ 避开 $\tau=1$：$\sigma=0$ 时 $X_1=A$ 已无噪声，但目标 $A-\epsilon$ 仍含不可消除的噪声方差。

### 3.4 编码器与动作网络的学习率

多任务训练保留预训练文本模型的语义表征，通过可训练的投影层调整文本特征与动作网络的对应关系。视觉编码器则以较小的学习率适应机器人相机的画面。优化器分组时跳过冻结参数，并将视觉编码器的学习率设为基础学习率与 `vision_encoder_lr_multiplier` 的乘积（[modeling_multi_task_dit.py#L113](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L113)，[configuration_multi_task_dit.py#L71](../../../lerobot/src/lerobot/policies/multi_task_dit/configuration_multi_task_dit.py#L71)）。

| 参数组 | 默认更新方式 | 学习率 |
|---|---|---:|
| CLIP 文本模型 | 冻结 | — |
| 文本投影层与动作网络 | 使用基础学习率 `optimizer_lr` | $2\times10^{-5}$ |
| 视觉编码器 | 默认乘数为 0.1 | $2\times10^{-6}$ |

> [!NOTE] 文本冻结与视觉低学习率的不对称更新
> 机器人数据集的指令数通常远少于图像帧数，冻结 CLIP 文本主干仅训练线性投影，可避免在有限指令集上过拟合并保留语义泛化。预训练于网络图文对的视觉主干则需适应机械臂视角与几何细节，以 0.1 倍学习率微调可在迁移的同时避免训练初期破坏表征。

## 4. 推理与闭环执行

### 4.1 反向扩散与速度场积分

两种生成方法都从形状为 $[B,H,D]$ 的噪声开始，在固定的观测条件 $c$ 下迭代更新整段动作。扩散分支按调度器给出的反向时间表逐级去噪，每次先由预测器估计噪声或干净动作，再由调度器计算 `prev_sample`，用它替换当前动作块（[modeling_multi_task_dit.py#L727](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L727)）。

> [!NOTE] 指令对照实验中的随机性
> 默认 DDPM 在反向扩散过程中还会引入随机噪声。即使为两条指令传入相同的初始 `noise`，采样过程中的随机差异仍可能改变轨迹。若要分离指令变化的影响，可使用 DDIM 或流匹配，在相同的评估模式、观测历史和初始噪声下成对比较。

流匹配训练可将 `timestep_sampling_strategy` 从默认的 `beta` 改为 `uniform`，直接均匀抽取时间。两种训练方式只改变各时刻在损失中的采样权重，不改变每个 $(\tau,x,c)$ 处最优条件速度场的定义，因此推理均在 0 到 1 的等距网格上积分。记 `num_integration_steps` 为 $n$，默认 $n=100$，则步长 $h=1/n$（[modeling_multi_task_dit.py#L796](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L796)）。

记当前动作块为 $x$，预测速度场为 $v$。Euler 法在每步起点调用一次网络，按 $x\leftarrow x+h\,v(x,\tau,c)$ 更新。四阶 Runge–Kutta 法（RK4）分别在起点、两个中间状态估计以及终点估计处求值，每步共调用四次网络，再对四个速度加权平均（[modeling_multi_task_dit.py#L841](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L841)）：

$$
\begin{aligned}
k_1&=v(x,\tau,c),& k_2&=v(x+hk_1/2,\tau+h/2,c),\\
k_3&=v(x+hk_2/2,\tau+h/2,c),& k_4&=v(x+hk_3,\tau+h,c),\\
x_{\rm next}&=x+\tfrac h6(k_1+2k_2+2k_3+k_4).
\end{aligned}
$$

**固定预测器调用次数的示例**：设 $v(x,\tau)=\tau^2$，初值为 $-0.5$，从 0 积分至 1。同样调用预测器 4 次，Euler 法可积分 4 步，RK4 可积分 1 步。该例中速度只随时间变化，RK4 的两个中间估计虽然对应不同的状态，却都在 $\tau=0.5$ 处求值，因而速度均为 $0.25$。

| 求解器 | 求值时刻 | 积分终点 |
|---|---|---|
| Euler，4 步 | $0,0.25,0.5,0.75$ | $-0.5+(0+0.25^2+0.5^2+0.75^2)/4=-0.28125$ |
| RK4，1 步 | $0,0.5,0.5,1$ | $-0.5+(0+2\times0.25+2\times0.25+1)/6=-1/6$，恰好等于解析解 |

上例中 $v(\tau)=\tau^2$ 是精确且光滑的低次多项式，误差仅来自数值离散，故四阶的 RK4 优势显著。实际推理的误差还包含神经网络的速度场拟合误差，且 RK4 在末步的 $k_4$ 会在 $\tau=1$ 处求值（落在 Beta 采样 $[0,0.999]$ 的边界之外），因此在固定预测器调用次数下两者孰优需结合实测验证（见第 5 节对照表）。

> [!NOTE] 流匹配的终点与动作尺度
> 若 $\sigma>0$，训练路径的终点仍含噪声。LeRobot 的流匹配积分器直接返回积分终点，扩散调度器的 `clip_sample` 对该分支不起作用。若生成动作的幅值偏离示教范围，应结合终点噪声系数和 [[algorithms/training/normalization|归一化与逆变换]] 检查动作尺度。

### 4.2 动作队列与指令切换

单步接口 `select_action` 每个控制周期都更新状态与图像历史，仅当动作队列为空时才调用 `predict_action_chunk`。预测时，策略进入评估模式，用堆叠的历史观测替换批次中的状态和图像，并保留当前批次的语言字段。因此，指令首次参与动作生成的时刻由队列耗尽的时刻决定（[modeling_multi_task_dit.py#L183](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L183)）。

```text
select_action(当前批次):
    组装多路图像，更新最近 O 帧状态与图像历史
    若动作队列为空:
        用观测历史和当前指令构造条件 c
        从噪声出发，经反向扩散或速度场积分生成 [B, H, D] 动作块
        从第 O-1 项起截取 R 步，按时间顺序入队
    弹出并返回队首动作 [B, D]
```

以 30 Hz 控制频率为例，默认每 $R=24$ 帧重新规划一次，间隔约为 0.8 秒。设第 0 帧的指令为“拿红杯”，第 5 帧切换为“拿蓝杯”，此后保持新指令并连续调用 `select_action`。若中途未重置，状态与图像历史逐帧更新，而新指令到第 24 帧才首次参与生成。

| 控制帧 | 观测历史 | 采样与执行 |
|---|---|---|
| 0 | `[0,0]` | 复制首帧填满历史，以“拿红杯”生成动作块，执行首步后余 23 步 |
| 5 | `[4,5]` | 指令变为“拿蓝杯”，仍执行第 0 帧生成的命令 |
| 23 | `[22,23]` | 执行原队列的最后一步 |
| 24 | `[23,24]` | 用两帧观测和当前指令“拿蓝杯”重新生成动作块 |

> [!WARNING] 短暂指令与重置后的观测历史
> 语言字段不进入历史队列。若“拿蓝杯”仅在第 5 帧出现，第 24 帧重规划时就无法读取这条指令。切换任务时调用 `reset()` 可以丢弃旧命令，但也会重新创建状态、动作及可选的图像队列（[modeling_multi_task_dit.py#L149](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L149)）。
>
> 重置后应先通过 `select_action` 填充观测历史；立即调用 `predict_action_chunk` 会尝试堆叠空队列。首次填充会重复当前帧，因此新动作块虽可立即使用新指令，却失去了由相邻两帧变化提供的短时速度线索（[utils.py#L39](../../../lerobot/src/lerobot/policies/utils.py#L39)）。

## 5. 实现细节、局限与实验对照

TRI 在 *A Careful Examination of Large Behavior Models for Multitask Dexterous Manipulation* 中采用 AdaLN 调制扩散 Transformer。据 [TRI 项目页](https://www.tri.global/research/careful-examination-large-behavior-models-multitask-dexterous-manipulation)所述，该系统一次预测 16 步，覆盖 1.6 秒。LeRobot 0.7.2 默认生成 32 步，其中仅 24 步进入执行队列。

> [!NOTE] 论文与 LeRobot 的训练目标
> LeRobot 的扩散实现源自上述研究，流匹配是另行加入的训练目标，本地文档引用了 [Boston Dynamics 与 TRI 的技术文章](https://bostondynamics.com/blog/large-behavior-models-atlas-find-new-footing/)介绍其原理。复现 32 步动作块的生成过程时，应按本地配置与目标类分别确定扩散调度器的去噪步数和流匹配求解器的积分步数（[multi_task_dit.mdx#L198](../../../lerobot/docs/source/multi_task_dit.mdx#L198)）。

在 [TRI 的实验](https://www.tri.global/research/careful-examination-large-behavior-models-multitask-dexterous-manipulation)中，多任务预训练后针对下游任务微调能持续带来收益；直接使用多任务预训练权重执行时，相对于从头训练的单任务策略，优势并不稳定——多任务联合训练需在固定参数容量内平衡多类任务梯度，直接部署时单任务精度可能被稀释，而下游微调则能在保留跨任务视觉-运动先验的同时将全部容量集中到目标任务上。因此，评估任务混合的影响时，应保留单任务基线，分别报告直接执行和微调后的结果，再通过以下对照区分指令、执行时机与生成方法的影响。

| 对照因素 | 控制条件与操作 | 观测指标与解释 |
|---|---|---|
| 语言与目标位置 | 让红杯和蓝杯同时可见。两次均从空队列开始，固定观测历史、评估模式和初始噪声，用 DDIM 或流匹配分别执行两条指令，再对调两杯的位置 | 记录首次靠近和最终拿起的杯子，以及两条轨迹首次出现方向差异的帧。对调位置后可区分颜色与固定桌面位置的作用 |
| 指令切换与执行长度 | 固定模型与生成参数，在回合中同一时刻切换指令，改变 $R$ | 分别记录切换至首次重采样、重采样至转向的间隔。前者随队列余量变化，后者反映生成结果与运动响应 |
| 训练目标与时间采样 | 固定数据、权重初始化方案、归一化、执行切片和预测器调用次数，分别训练扩散与流匹配策略。比较 Beta 与均匀时间采样时也要分别训练 | 各目标的训练损失量纲不同，统一比较分任务成功率、错误目标率和延迟 |
| 积分方法 | 复用同一份速度场权重，比较 Euler 40 步与 RK4 10 步，两者均调用预测器 40 次 | 比较端点偏差、相邻动作块衔接处的跳变与单块生成延迟。实际轨迹误差还包含速度场拟合误差 |

若错误集中在尺寸小、间距近的目标上，应先检查裁剪后的图像能否同时保留两件物体及其区分特征。若目标仍清晰可见，可进一步考察每幅图仅保留一个 `[CLS]` 向量对定位精度的影响。作为对照，[[algorithms/imitation/act|ACT 的空间特征序列]]保留了特征图上不同区域的位置信息，供动作解码器分别读取。
