# π0-FAST：把高频动作压成可逐词预测的序列
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/nat|下一章：NAT-VLA]]

录一秒 50 Hz、7 维的机械臂动作，可以得到 350 个标量。逐维分箱再按时间串起来，模型常能靠重复前一帧猜中大部分标签，却可能错过夹爪闭合的瞬间。[FAST 论文](https://arxiv.org/abs/2501.09747)把压缩放在预测之前：先找出整段动作的主要变化，再让语言模型预测这些变化的离散编码。

这里有两次学习。**训练动作 tokenizer** 时，从示范中学哪些量化系数组合适合合并。**训练 π0-FAST** 时，固定这套字典，让 PaliGemma 根据图像、指令、状态和已知动作 token 预测下一个 token。前者决定什么细节还能恢复，后者决定在当前场景生成哪条序列。要定位一次错误抓取，可以先把真实示范直接做编解码，再检查策略生成的序列。

## 从时间轴到频率轴

令归一化动作块 $A\in\mathbb R^{H\times D}$，$H$ 是控制步数，$D$ 是动作维度。对每个维度 $d$ 单独沿时间轴做正交归一化的离散余弦变换（DCT）：

$$
C_{k,d}=\alpha_k\sum_{h=0}^{H-1} A_{h,d}
\cos\!\left(\frac{\pi}{H}(h+\tfrac12)k\right),\quad
\alpha_0=\frac{1}{\sqrt H},\quad
\alpha_{k>0}=\sqrt{\frac{2}{H}}.
$$

$C_{0,d}=\sqrt H\,\overline A_d$ 描述整段的平均位置，低频描述缓慢移动，高频能刻画快速变化。DCT 本身可逆，系数个数还是 $HD$。压缩的关键是随后两步：

1. 给定 `scale` $s$，计算整数 $Q_{k,d}=\mathrm{round}(sC_{k,d})$。当 $|C|<1/(2s)$ 时量化为零。平滑轨迹往往在高频产生很长的零串。
2. 先按频率、再按动作维度展开 $Q$：`[Q₀₀,Q₀₁,…,Q₁₀,Q₁₁,…]`。把整数变成字符，再用字节对编码（BPE）合并常见的相邻符号。于是同一频率下各关节的系数相邻，最先生成的一段能同时约束多个关节的低频运动。每个 BPE token 覆盖的系数个数可变。

这解释了论文选择低频优先的原因。若按关节依次写完整个频谱，在已经写完肩关节的高频细节时，夹爪的平均开度可能还没有出现。反过来，低频优先也意味着序列意外截断时，最先受损的通常是快速变化。

### 两步、两维的完整算例

设第一维保持位置，第二维发生开合，$H=2,D=2,s=10$。长度为 2 的正交 DCT 就是分别求和、求差，再除以 $\sqrt2$：

$$
A=\begin{bmatrix}0.5&0.5\\0.5&-0.5\end{bmatrix},\qquad
C=\begin{bmatrix}1/\sqrt2&0\\0&1/\sqrt2\end{bmatrix},\qquad
Q=\begin{bmatrix}7&0\\0&7\end{bmatrix}.
$$

按频率展开得 `[7,0,0,7]`。以[一份固定版本的默认动作 tokenizer 配置](https://huggingface.co/lerobot/fast-action-tokenizer/blob/3d4d8dd847c5333f1cb0f54d00074ba22b14a5b7/processor_config.json)为例，`min_token=-354`，减去它得到字符码点 `[361,354,354,361]`。BPE 将这串字符编码为自己的词表 ID。码点、BPE ID、送入 PaliGemma 的 ID 分属三层，后两层还取决于具体词表。

若完整解码回四个整数，除以 10 再逆变换，恢复的非零幅值为 $0.7/\sqrt2\approx0.495$。若最后一个系数丢失并以零填充，第二维两步都变成 0，开合动作完全消失。这个例子说明为什么要分开统计量化误差和生成不完整造成的误差。

设只有舍入误差，字符和 BPE 往返无损，且没有系数裁剪。由正交性，时域和频域的平方误差总和相等：

$$
\operatorname{RMSE}(A,\hat A)=
\frac{\|C-Q/s\|_F}{\sqrt{HD}}\le \frac{1}{2s}.
$$

$s=10$ 时上界为归一化单位里的 0.05。增大 $s$ 能保留更小变化，但通常会减少连续零、扩大系数取值范围，给固定词表和解码预算带来压力。该界适用于整块均方根误差；夹爪切换时刻和单维峰值还应单独看。

## 训练 tokenizer：窗口和统计量先决定词表看到了什么

本地 [TokenizerTrainingConfig](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L73) 默认 `action_horizon=10`、`sample_fraction=0.1`、`encoded_dims="0:6,7:23"`、`normalization_mode="QUANTILES"`、`scale=10`、`vocab_size=1024`。论文的实验按一秒切块；本地参数单位是帧。10 步在 10 Hz 下覆盖约一秒的控制指令，在 50 Hz 下只有 0.2 秒。同样的动作会产生不同的频谱和词频。

### 训练脚本实际走过的路径

1. [process_episode](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L191) 根据 `dataset_from_index`、`dataset_to_index` 读取原始帧，按 episode 独立滑窗。长度 $L\ge H$ 时有 $L-H+1$ 个完整窗口，短于 $H$ 的 episode 跳过。若 $L=30,H=10$，有 21 个候选，默认按 `max(1,int(21×0.1))` 抽 2 个，按 episode 索引设随机种子，无放回抽取。
2. 开启 `use_relative_transform` 且指定 `relative_dims` 时，[每个窗口](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L249)使用**窗口起点**的状态作为所有未来动作的参照。例：起点为 10，未来指令 `[11,13,12]` 变成 `[1,3,2]`。若指定的 `state_key` 缺失，脚本会用零向量代替，实质上保留了绝对动作。
3. [拼接所选维度](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L464)按左闭右开的区间执行。默认范围跳过第 6 维，且要求统计量覆盖到索引 22 才能完整提取。对 7 维机械臂，若要编码所有关节和夹爪，范围应是 `0:7`。相对变换在这次选维之前完成，`relative_dims` 用原始维度编号。
4. 脚本从 `dataset.meta.stats[ACTION]` 取相同维度的统计量。[分位归一化分支](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L168)先裁到 $[q_{01},q_{99}]$ 再映到 $[-1,1]$。缺统计量、无法选出统计量或归一化抛出 `ValueError` 时，[脚本可继续使用原值](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L475)。相对动作的统计量也须与表示一致；脚本直接读取元数据，窗口内做了减法并不会重估统计量。
5. [train_fast_tokenizer](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L313) 把 `[N,H,D]` 拆成 $N$ 个 `[H,D]` 矩阵，调用外部处理器的 `fit`，传入实际 $H,D$、尺度和词表大小。拟合后[保存 tokenizer 和 metadata.json](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L540)。元数据记录配置的归一化模式；要确认输入实际经过归一化，还要核对上一步的统计量和警告。

### 哪部分由外部处理器完成

以 [UniversalActionProcessor 的固定版本](https://huggingface.co/lerobot/fast-action-tokenizer/blob/3d4d8dd847c5333f1cb0f54d00074ba22b14a5b7/processing_action_tokenizer.py)为例，`fit` 对每个 `[H,D]` 在轴 0 做 DCT，舍入后统计整个训练集的最小、最大系数 $m,M$。若 $M-m$ 大于词表预算，拟合会触发断言。初始字符表覆盖 `0…M−m`，每条样本把 $Q-m$ 逐项转成字符。BPE 训练器以 `min_frequency=2` 学常见组合，返回保存了 `scale`、`min_token`、词表和形状信息的处理器。

实际编码接收批量 `[B,H,D]`，时间轴变成 1，负方向越界值按 $\max(Q-m,0)$ 转成码点。若新数据中某个系数比训练最小值更小，它会被压至 $m$；这时前述纯舍入误差界已不适用。上述固定版本的预训练词表配置是 2048，本地脚本新拟合时默认预算为 1024。

[压缩统计](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L340)从已收集的块中最多抽 1000 个，计算 $HD/\overline L_{\rm code}$、平均长度、P99、最小值和最大值。这里的长度只数动作编码，分子按标量个数算，既没有按字节换算，也没有计入语言模型的格式符。选词表时，建议再用独立 episode 检查逆变换后的逐关节误差、夹爪过阈值的时刻和最长序列。[[algorithms/vla/fineart|FineArt]] 的[重建检查](../../../lerobot/src/lerobot/policies/fineart_vla/fit_fast_tokenizer.py#L199)给出了另一条实现路径。

默认动作处理器含自定义代码。拟合脚本在加载时直接指定 `trust_remote_code=True`；[策略初始化](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L773)和[已保存处理器的加载](../../../lerobot/src/lerobot/policies/pi0_fast/processor_pi0_fast.py#L169)则读取调用方的授权。采用外部 tokenizer 前应审查代码，并分别记录策略、动作词表、文本词表版本；`repo@revision` 可固定策略端加载的文件及代码。[本地说明](../../../lerobot/docs/source/pi0fast.mdx#L91)列出了三者的加载参数。

## 训练策略：一个动作块如何变成下一词标签

[PI0FastConfig](../../../lerobot/src/lerobot/policies/pi0_fast/configuration_pi0_fast.py#L37) 的默认 `chunk_size` 和 `n_action_steps` 都是 50，文本上限 200，训练动作序列上限 `max_action_tokens=256`。这里有三处容易与 tokenizer 拟合脚本错配。

| 要对齐的量 | 拟合端 | 策略端 |
|---|---|---|
| 时间窗口 | `action_horizon`，默认 10 | 训练取 `chunk_size` 步，推理解码使用 `n_action_steps` |
| 维度与顺序 | 选定的 `encoded_dims` | 处理器编码收到的整块动作，解码按 `output_features[ACTION]` 的真实维度重排 |
| 数值分布 | 默认分位数且裁剪 | [实际默认映射](../../../lerobot/src/lerobot/policies/pi0_fast/configuration_pi0_fast.py#L76)是状态、动作均用 `MEAN_STD`；即使改用 `QUANTILES`，[共用归一化器](../../../lerobot/src/lerobot/processor/normalize_processor.py#L389)也只做线性映射 |

同一个关节值若在两端用不同量纲表示，会落到不同的系数区间。尤其要核对裁剪、相对动作和被排除的夹爪维度。`metadata.json` 里存有配置，策略的处理器由[自己的配置和统计量](../../../lerobot/src/lerobot/policies/pi0_fast/processor_pi0_fast.py#L138)构造。

### 语言和动作共用一张嵌入表

[状态提示](../../../lerobot/src/lerobot/policies/pi0_fast/processor_pi0_fast.py#L64)把归一化后的各维状态按 256 个边界离散化，构成 `Task: pick plate, State: 0 128 192;\n`。[[algorithms/vla/pi05|π0.5]] 把 `Action: ` 放在输入提示末尾；π0-FAST 把这几个字符放在要学习生成的动作段。

[ActionTokenizerProcessorStep](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L425) 在训练时逐样本把动作送到 CPU 编码，缺少示范动作的推理输入会跳过这一步。每个 FAST ID $f$ 用 PaliGemma 文本 tokenizer 的词表大小 $V$ 和 `fast_skip_tokens` $r$ 映射：

$$
p=V-1-r-f,\qquad f=V-1-r-p.
$$

默认 $r=128$。例如设 $V=257152$，则 $f=7$ 对应 $p=257016$。公式取的是[文本 tokenizer 的 `vocab_size`](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L438)，迁移时应核对该值。若只替换 BPE 文件，即使新旧词表大小相同，编号 7 所代表的系数组合也可能改变。

按[动作段组装代码](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L491)，送入模型的末段为：

```text
[BOS] [encode("Action: ", 不加特殊符)] [映射后的 FAST IDs] [encode("|")] [右补零]
```

`action.token_mask` 覆盖全部非补位位置，`action.code_token_mask` 仅覆盖 FAST 编码本身。`encode("|")` 使用此处配置为添加 EOS 的文本 tokenizer。确定预算时应数实际编码长度。若上限为 256，格式占 $F$ 个位置，则纯动作容量只有 $256-F$。[默认允许截断](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L513)，先丢末尾的结束标记，再继续超长就会丢系数。推理时反复生成到上限，可能源于训练时很少见到结束标记。

### 分段注意力与交叉熵

[图像预处理](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L1005)按配置收集可用相机，等比缩放、居中补边并映射到 `[-1,1]`，为缺失相机追加不可见位置。[embed_prefix_fast](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L322) 按图像、语言、动作的顺序拼接，语言和动作 ID 查同一张嵌入表。尽管成员名为 `paligemma_with_expert`，[PI0FastPaliGemma](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L107) 创建的是 PaliGemma；[训练前向](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L468)只传 `[input_embs,None]`，由 `lm_head` 输出词表 logits。这里的动作生成沿 token 序号推进，没有连续流时间、噪声采样或 Euler 积分。

设图像和语言共 $P$ 个位置，动作段含补位共 $L$ 个位置。[掩码](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L371)是下面的分块矩阵，再与行、列的有效位相交：

$$
M=\begin{bmatrix}
\mathbf 1_{P\times P} & \mathbf 0_{P\times L}\\
\mathbf 1_{L\times P} & \operatorname{tril}(\mathbf 1_{L\times L})
\end{bmatrix}.
$$

图文可互读，动作可读全部有效图文与先前及当前动作 token。训练把真实动作段一次送入，以当前位置预测下一位置，因而对角线可见。若两路图像各 256 个位置，文本 200、动作 256，则输入长度为 968；只取最后 256 个隐状态过词表头，移位后每条有 255 个候选监督位置。

令 $y_0$ 为 BOS，$m_j$ 为 `action.token_mask`，则[损失](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L479)为

$$
\mathcal L=-\frac{\sum_b\sum_{j=1}^{L-1}m_{bj}\log p_\theta(y_{bj}\mid I_b,\ell_b,q_b,y_{b,<j})}
{\max(1,\sum_b\sum_{j=1}^{L-1}m_{bj})}.
$$

[PI0FastPolicy.forward](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L1288) 读取的是完整动作段掩码，因此 `Action: ` 和结束符也参与预测。两个样本分别有 9 和 29 个有效目标时，分母是 38，长序列占更大权重。这里也没有像 [[algorithms/vla/pi0|π0]] 那样在逐动作损失上剔除 `pad.time.action`。若一个窗口包含 episode 尾部的重复动作，它们已经混入整块频谱，删掉最后几个 BPE token 无法等价地删掉这些时间步。

## 推理：增长的键值缓存与固定形状输出

[整块接口](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L1249)依据 `use_kv_cache` 分流，显式传入 `max_decoding_steps` 和 `temperature`。默认缓存开启、温度为 0、最多生成 256 个 token。训练容量和生成上限是两个配置项。

1. 两个推理分支都在语言输入后接 BOS，再调用 `embed_prefix_fast`。因此推理预填充把 BOS 归入双向语言段；训练的 BOS 位于因果动作段首位。这一处可见性差异值得在比对训练和生成 logits 时优先检查。
2. [缓存分支](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L642)一次计算图文和 BOS，用最后位置的 logits 生成首个 token。随后[每轮只送入上一个新 token](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L699)，位置取有效长度减一，查询掩码为 `[B,1,1,当前长度]`，每层 $K,V$ 随序列增长。与 π0 每轮复用相同的图文缓存相比，这里已经生成的动作 token 也要保存。
3. 温度为 0 时选最大 logit，[全批都出现 `|` 后才停](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L741)。先结束的行仍可能继续生成，解析时只保留首个 `|` 之前的内容。返回张量保持固定宽度，早停后的空位为零。温度大于 0 时按缩放的 softmax 分布抽样，运行满预算以保持后续随机序列一致。
4. [关闭缓存](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L554)时，每次扩展注意力矩阵，重算已有嵌入序列上的语言模型前向，执行满解码上限。设初始长度为 $P'$、生成 $G$ 个 token，无缓存每头的注意力分数规模为 $\sum_{j=0}^{G-1}(P'+j)^2$；有缓存则为 $P'^2+\sum_{j=1}^{G-1}(P'+j)$。缓存减少重复计算，逐 token 的串行依赖仍在。

## 从生成结果恢复控制量时的三个陷阱

[detokenize_actions](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L1159) 先将 ID 转回文本词元，默认断言前两个分别为 `Action`、`:`，在首个 `|` 截止，去掉匹配的 `Action: ` 子序列。其余 ID 逆映射成 FAST ID。[decode_actions_with_fast](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L1093) 自行调用 BPE 解码、取字符码点、加回 `min_token`、重排系数、除以 `scale`，沿轴 0 做正交逆 DCT。之后由处理器反归一化，并按需还原绝对动作。

**一，改变执行步数会改变逆变换。** [训练数据偏移](../../../lerobot/src/lerobot/policies/pi0_fast/configuration_pi0_fast.py#L172)取 `chunk_size`，而[推理解码长度](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L1273)直接取 `n_action_steps`。假设训练为 10 步，某维恒为 $a$，只含直流系数 $\sqrt{10}a$。若推理改成 5 步并保留该系数，忽略舍入，逆变换得到的常量是 $\sqrt{10/5}a=\sqrt2a$。想只执行前 5 步，应保持解码窗口与训练一致，再由整块接口的调用方截取已还原的时间序列。

**二，形状正确也可能丢失细节。** 本地默认宽松解码，把超出 $HD$ 的系数从右端截掉，缺少的在右端补零。若解码本身抛异常，捕获后会使用全零系数。在均值、标准差归一化下，零对应数据均值；相对动作还会叠加参照状态。遇到异常平直的轨迹，应检查结束符位置、解出的系数个数和解码警告，再看反归一化后的物理量。

**三，词序错误和轨迹误差的代价不同。** 交叉熵对每个有效目标使用相同权重，但一个高频小系数的偏差和首个低频组合的错误会造成不同的轨迹偏差。BPE 误选还可能改变展开长度，让后续系数落到别的关节。平滑、重复的高频动作适合优先评估 FAST；若任务依赖短促接触、快速切换，先核对真实示范往返后的事件时刻，再比较生成延迟和连续专家的控制效果。
