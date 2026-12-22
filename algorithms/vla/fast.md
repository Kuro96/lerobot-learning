# π0-FAST：动作块的频域压缩与自回归生成

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/nat|下一章：NAT-VLA]]

π0-FAST 采用 [FAST](https://arxiv.org/abs/2501.09747) 的离散余弦变换（DCT）、量化与字节对编码（BPE），将高频采样的连续动作块压缩为变长 token 序列。[[algorithms/vla/pi0|π0]] 由动作专家沿速度场积分生成轨迹，π0-FAST 则由 PaliGemma 自回归生成动作 token。LeRobot 0.7.2 通过 `lerobot_train_tokenizer.py` 拟合动作分词器，策略训练与推理的入口为 `PI0FastPolicy`。

## 1. 输入输出与数据契约

以 50 Hz 采样的 7 维机械臂动作为例，一秒内共有 350 个标量。若逐维分箱并按时间排列，平滑运动中相邻帧的标签往往相同，模型仅靠重复上一帧就能预测大部分标签，却可能错过夹爪闭合的时刻。FAST 利用整段轨迹的时间相关性，将多个控制周期内的变化共同编码为一组频率系数。

记批大小为 $B$，每个动作块含 $H$ 个控制步，动作维度为 $D$。拟合分词器时，BPE 从示范动作块中学习频繁出现的相邻量化系数组合。训练策略时，动作词表固定，模型根据图像、任务指令、机器人状态及先前的动作 token 预测下一个 token。推理时再将生成的序列还原为连续控制量。

### 1.1 动作窗口与归一化约定

FAST 论文的实验按一秒划分动作块，LeRobot 的窗口长度以帧为单位。以拟合脚本默认的 10 步为例，在 10 Hz 下可覆盖约一秒的控制指令，在 50 Hz 下只覆盖 0.2 秒。即使机器人执行相同的运动，窗口覆盖的时间不同，所得频谱和符号组合的出现频率也会随之改变（[lerobot_train_tokenizer.py#L73](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L73)，[configuration_pi0_fast.py#L37](../../../lerobot/src/lerobot/policies/pi0_fast/configuration_pi0_fast.py#L37)）。

| 数据约定 | 分词器拟合（`TokenizerTrainingConfig`） | 策略训练与推理（`PI0FastConfig`） |
|---|---|---|
| 时间窗口 | `action_horizon=10` | 训练取 `chunk_size=50` 步，推理按 `n_action_steps=50` 步解码 |
| 维度与顺序 | `encoded_dims="0:6,7:23"`，按所列区间顺序拼接 | 编码传入的整个动作块，解码按 `output_features[ACTION]` 的实际动作维度重排 |
| 相对动作 | `use_relative_transform=False`，启用时由 `relative_dims` 指定原始维度 | `use_relative_actions=False`，启用时默认保留夹爪的绝对指令 |
| 归一化 | `normalization_mode="QUANTILES"`，先裁剪再线性映射 | 状态与动作均默认采用 `MEAN_STD`（[configuration_pi0_fast.py#L76](../../../lerobot/src/lerobot/policies/pi0_fast/configuration_pi0_fast.py#L76)） |

> [!WARNING] 分位数归一化的裁剪差异
> 拟合脚本先将动作裁剪至 $[q_{01},q_{99}]$，再映射到 $[-1,1]$。策略处理器依据自身配置和统计量执行归一化，即使也选用 `QUANTILES`，共用归一化器仍只做线性映射。超出分位区间的关节值因而可能在两端产生不同的系数（[lerobot_train_tokenizer.py#L168](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L168)，[processor_pi0_fast.py#L138](../../../lerobot/src/lerobot/policies/pi0_fast/processor_pi0_fast.py#L138)，[normalize_processor.py#L389](../../../lerobot/src/lerobot/processor/normalize_processor.py#L389)）。

### 1.2 分词器拟合样本的构造

每个回合独立划分滑动窗口，窗口起点同时决定第一条目标命令和相对动作的参照状态。设回合长度为 $L_{\rm ep}$ 帧，抽样后共收集 $N$ 个动作块。为使动作坐标与统计量逐维对应，脚本先在原始坐标中完成相对变换，再依次选择维度、归一化并拟合词表。

| 步骤 | 处理规则与计算示例 |
|---|---|
| 逐回合取窗 | `process_episode` 按 `dataset_from_index` 与 `dataset_to_index` 读取原始帧。若 $L_{\rm ep}\ge H$，可取 $L_{\rm ep}-H+1$ 个完整窗口；跳过短于 $H$ 的回合（[lerobot_train_tokenizer.py#L191](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L191)） |
| 转换相对动作 | 开启 `use_relative_transform` 并指定 `relative_dims` 时，各步均减去窗口起点的状态。起点为 10 时，指令 `[11,13,12]` 变为 `[1,3,2]`（[lerobot_train_tokenizer.py#L249](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L249)） |
| 回合内抽样 | 默认 `sample_fraction=0.1`，按回合索引设定随机种子，无放回抽样。若 $L_{\rm ep}=30,H=10$，则从 21 个候选窗口中抽取 `max(1,int(21×0.1))`，即 2 个 |
| 选择维度 | 按左闭右开区间拼接。默认跳过索引 6，统计量须覆盖至索引 22；对包含夹爪在内共 7 维的机械臂，编码全部维度应设为 `0:7`（[lerobot_train_tokenizer.py#L464](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L464)） |
| 归一化与拟合 | 从 `dataset.meta.stats[ACTION]` 提取相同维度的统计量。`train_fast_tokenizer` 将 `[N,H,D]` 拆为 $N$ 个 `[H,D]` 矩阵，向外部处理器的 `fit` 传入实际的 $H,D$ 及默认参数 `scale=10`、`vocab_size=1024`（[lerobot_train_tokenizer.py#L313](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L313)） |

> [!WARNING] 相对动作与统计量缺失
> 若缺少 `state_key` 指定的状态，脚本以零向量作为参照，所得数值仍为绝对动作。即使状态齐全，窗口内的减法也不会触发统计量重估，因此相对动作应配套使用相对坐标下的统计量。若统计量缺失、无法提取所选维度或归一化抛出 `ValueError`，脚本会发出警告并继续使用归一化前的数值（[lerobot_train_tokenizer.py#L475](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L475)）。
>
> 拟合完成后，脚本同时保存分词器与 `metadata.json`。其中的归一化模式来自配置。检查拟合数据的实际尺度时，应结合所选维度的统计量和运行警告，尤其要确认夹爪是否参与编码、相对变换是否使用了预期的参照状态（[lerobot_train_tokenizer.py#L540](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L540)）。

## 2. 模型结构与信息流

### 2.1 动作块的频域表示

设归一化动作块为 $A\in\mathbb R^{H\times D}$，其中 $h$ 为块内时间步，$d$ 为动作维度索引。对于每一维动作，FAST 沿时间轴独立做正交归一化的离散余弦变换，将连续 $H$ 步的取值分解为一组余弦基函数的加权和。记第 $k$ 个频率分量的系数为 $C_{k,d}$，则

$$
C_{k,d}=\alpha_k\sum_{h=0}^{H-1} A_{h,d}
\cos\!\left(\frac{\pi}{H}(h+\tfrac12)k\right),\quad
\alpha_0=\frac{1}{\sqrt H},\quad
\alpha_{k>0}=\sqrt{\frac{2}{H}}.
$$

直流系数 $C_{0,d}=\sqrt H\,\overline A_d$ 由该维动作的时间均值决定，其余低频分量描述缓慢运动，高频分量刻画快速变化。DCT 可逆，变换后仍有 $HD$ 个系数。对于平滑轨迹，多数高频系数接近零，经量化后会形成连续的零值，因而可以用较少的 token 表示。

给定量化尺度 `scale` $s$，将各系数舍入为整数 $Q_{k,d}=\mathrm{round}(sC_{k,d})$。凡满足 $|C|<1/(2s)$ 的系数均量化为零。随后按频率从低到高逐行展开 $Q$，同一频率内按动作维度排列，得到 `[Q₀₀,Q₀₁,…,Q₁₀,Q₁₁,…]`。整数经字符映射后，BPE 将常见的相邻符号合并，每个 token 覆盖的系数个数可以不同。

按频率排列使序列开头的少量 token 就能同时约束多个关节的低频运动。若逐关节生成完整频谱，模型在预测肩关节的高频细节时，可能尚未给出夹爪的平均开度。低频优先的顺序也决定了截断误差的分布：从序列末尾丢失系数时，通常最先受损的是轨迹中的快速变化。

### 2.2 动作词表的拟合与编码

以固定版本的 [UniversalActionProcessor](https://huggingface.co/lerobot/fast-action-tokenizer/blob/3d4d8dd847c5333f1cb0f54d00074ba22b14a5b7/processing_action_tokenizer.py) 为例，拟合时对每个 `[H,D]` 矩阵沿轴 0 做 DCT，量化后统计整个训练集的最小系数 $m$ 与最大系数 $M_{\rm coef}$。将每条样本的 $Q-m$ 逐项转换为字符，初始字符表覆盖从 0 到 $M_{\rm coef}-m$ 的全部码点（因直流系数按 $\sqrt H$ 放大均值，窗口变长或未裁剪的异常值会撑大该跨度并挤占 BPE 合并配额）。若 $M_{\rm coef}-m$ 大于词表预算，拟合会触发断言。

BPE 训练器以 `min_frequency=2` 学习常见的符号组合，拟合得到的处理器保存词表、量化尺度 `scale`、最小系数 `min_token` 以及动作块形状。对批量输入 `[B,H,D]` 进行编码时，时间轴相应移至轴 1，同一词表可将各条轨迹编码为长度不同的 FAST ID 序列。

> [!NOTE] 预训练词表与系数下界
> 上述固定版本的预训练词表大小为 2048，LeRobot 脚本重新拟合时的默认预算为 1024。实际编码使用 $\max(Q-m,0)$ 作为字符码点，因此低于训练集最小值 $m$ 的新系数在解码后只能恢复为 $m$。此时重建误差还包含裁剪误差，可能超过仅由舍入误差推导的上界。

### 2.3 两步、两维动作的重建误差

设第一维保持位置，第二维表示夹爪开合，取 $H=2,D=2,s=10$。长度为 2 的正交 DCT 分别对每一维的两个取值求和、求差，再除以 $\sqrt2$。第一维的两步取值相同，仅直流系数非零；第二维的两步取值互为相反数，仅较高频率的系数非零：

$$
A=\begin{bmatrix}0.5&0.5\\0.5&-0.5\end{bmatrix},\qquad
C=\begin{bmatrix}1/\sqrt2&0\\0&1/\sqrt2\end{bmatrix},\qquad
Q=\begin{bmatrix}7&0\\0&7\end{bmatrix}.
$$

按频率展开后得到 `[7,0,0,7]`。[固定版本的默认动作分词器配置](https://huggingface.co/lerobot/fast-action-tokenizer/blob/3d4d8dd847c5333f1cb0f54d00074ba22b14a5b7/processor_config.json) 中 `min_token=-354`，每项减去该值得到字符码点 `[361,354,354,361]`。BPE 先将字符序列编码为动作词表中的 ID，策略再将其映射为 PaliGemma 的输入 ID。字符码点、BPE ID 和模型输入 ID 分属三个层次，后两种编号还取决于各自的词表。

若解码得到全部四个整数，除以 10 后做逆 DCT，恢复的非零幅值为 $0.7/\sqrt2\approx0.495$，与原幅值 0.5 的差异来自舍入。若生成序列缺失最后一个系数且解码时以零补齐，第二维的两个系数便同时为零，重建后的两步取值均为 0，夹爪开合动作随之消失。

设重建的动作块为 $\hat A$。当字符映射与 BPE 编解码无损、系数完整且未经裁剪时，每个系数反量化后的绝对误差至多为 $1/(2s)$。正交变换保持平方误差总和不变，因此时域均方根误差等于频域误差的 Frobenius 范数除以标量个数的平方根，其上界可由单个系数的误差界直接推出：

$$
\operatorname{RMSE}(A,\hat A)=
\frac{\|C-Q/s\|_F}{\sqrt{HD}}\le \frac{1}{2s}.
$$

当 $s=10$ 时，整块均方根误差在归一化坐标中的上界为 0.05。增大 $s$ 可以保留更细微的变化，但通常会缩短连续零值序列、扩大整数系数的取值范围，从而增加词表容量和解码长度的需求。对于依赖精确接触的任务，还应单独测量各维峰值误差与夹爪切换时刻的偏差。

> [!NOTE] 整块 RMSE 上界与单步峰值误差的差距
> 正交逆变换将单步误差写为 $H$ 个频率舍入误差与余弦基的内积。虽然 $|\Delta C_{k,d}|\le 1/(2s)$ 使整块 RMSE 上界恒为 $1/(2s)$（与 $H$ 无关），但多频误差在某一步同相叠加时，由柯西不等式可得松弛上界 $\sqrt{H}/(2s)$；在 $H=50,s=10$ 下，按实际余弦基幅值求和的紧确最坏单步误差仍达 $0.32$（松弛上界为 $0.35$），超 RMSE 上界 $0.05$ 的 6 倍。

### 2.4 图像、状态与动作的联合表示

图文前缀包含相机图像、任务指令与当前机器人状态。图像预处理按配置顺序收集可用视角，等比缩放、居中补边后将像素映射到 `[-1,1]`，并在末尾为缺失相机追加受掩码屏蔽的图像。状态则按维度归一化，再依据 256 个分箱边界离散化为整数，写入任务提示（[modeling_pi0_fast.py#L1005](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L1005)，[processor_pi0_fast.py#L64](../../../lerobot/src/lerobot/policies/pi0_fast/processor_pi0_fast.py#L64)）。

例如，提示文本可写作 `Task: pick plate, State: 0 128 192;\n`，默认右补齐至 `tokenizer_max_length=200` 个 token。[[algorithms/vla/pi05|π0.5]] 将 `Action: ` 置于输入提示末尾，π0-FAST 则将其置于动作段开头，因而模型还需学习在给定图文前缀后生成这段固定文本。

训练时，`ActionTokenizerProcessorStep` 在 CPU 上逐样本编码示范动作；推理时若无示范动作则跳过此步。设 PaliGemma 文本词表大小为 $V$，从表尾跳过 $r$ 个 token，则 FAST ID $f$ 与 PaliGemma ID $p$ 的双向映射为（[tokenizer_processor.py#L425](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L425)，[tokenizer_processor.py#L438](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L438)）：

$$
p=V-1-r-f,\qquad f=V-1-r-p.
$$

默认 `fast_skip_tokens=128`，即 $r=128$。若文本分词器的 `vocab_size` 为 $V=257152$，则 $f=7$ 对应 $p=257016$。改变文本词表大小会改变映射后的编号；若仅替换 BPE 文件，即使新旧动作词表大小相同，编号 7 所代表的系数组合也可能改变。

> [!NOTE] 为何从词表末端倒序映射并跳过 128 位
> 复用词表末尾行可直接沿用 PaliGemma 的嵌入表与 `lm_head` 形状，无需像 [[algorithms/vla/nat|NAT-VLA]] 那样扩容词表。倒序映射避开前端高频文本符号，且扩容动作词表时低编号位置不变；跳过末尾 128 个分割位后，1024 码表落入 `[256000,257024)` 的位置 token 区间，兼训空间定位会产生冲突（见 [[algorithms/vla/fineart|FineART-VLA]]）。

训练动作段由起始 token（BOS）、固定文本、映射后的 FAST ID 和结束部分组成。固定文本编码时关闭特殊 token，末尾的 `encode("|")` 则使用配置为添加 EOS 的文本分词器。因此，计算格式所占长度时应以实际编码结果为准（[tokenizer_processor.py#L491](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L491)）：

```text
[BOS] [encode("Action: ", 不加特殊符)] [映射后的 FAST IDs] [encode("|")] [右补零]
```

> [!WARNING] 训练动作段的截断
> 默认 `max_action_tokens=256`。若格式部分占 $F$ 个 token，留给 FAST 编码的容量只有 $256-F$。处理器默认允许从右端截断，超长时先丢失结束部分，随后才会丢失频率系数。若推理频繁达到生成上限，应检查训练样本经截断后仍保留结束符的比例（[tokenizer_processor.py#L513](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L513)）。

### 2.5 分段注意力与信息流

联合序列按图像、语言、动作的顺序拼接，其中语言与动作 ID 查询同一张嵌入表。训练时，`embed_prefix_fast` 一次接收完整的示范动作段。为避免预测目标通过注意力泄漏，同时使推理时图文前缀的键值缓存可在解码前一次预填充，图文前缀内各 token 双向可见，动作段则只能读取有效图文信息以及当前和先前的动作 token（[modeling_pi0_fast.py#L322](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L322)）。

设图文前缀长度为 $P$，含补齐部分的动作段长度为 $L$。以行表示查询、列表示键，1 表示允许读取，0 表示屏蔽。分块矩阵 $M$ 的右下角为含对角线的下三角矩阵，实际注意力掩码还需与查询、键两侧的有效掩码取交集（[modeling_pi0_fast.py#L371](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L371)）：

$$
M=\begin{bmatrix}
\mathbf 1_{P\times P} & \mathbf 0_{P\times L}\\
\mathbf 1_{L\times P} & \operatorname{tril}(\mathbf 1_{L\times L})
\end{bmatrix}.
$$

> [!NOTE] 动作生成分支
> 虽然成员名为 `paligemma_with_expert`，`PI0FastPaliGemma` 实际构造的是 PaliGemma。训练前向仅传入 `[input_embs,None]`，由 `lm_head` 将动作段隐状态投影为词表 logits。生成过程按 token 序号推进，无需连续流时间、噪声采样或 Euler 积分（[modeling_pi0_fast.py#L107](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L107)，[modeling_pi0_fast.py#L468](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L468)）。

## 3. 训练目标与损失细节

### 3.1 目标移位与有效掩码

在自回归训练中，第 $j-1$ 个隐状态用于预测第 $j$ 个 token，因此注意力允许读取对角线上的输入，目标仍位于可见范围之外。以两路相机各产生 256 个视觉 token、文本和动作分别补齐至 200 和 256 个 token 为例，模型仅对动作段计算词表 logits（[modeling_pi0_fast.py#L479](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L479)）。

| 阶段 | 每条样本的序列长度 | 参与计算的内容 |
|---|---:|---|
| 图文前缀 | $P=2\times256+200=712$ | 两路视觉特征、任务指令与离散状态 |
| 联合前向 | $P+L=712+256=968$ | 图文前缀与完整动作段 |
| 词表投影 | $L=256$ | 末尾 256 个隐状态 |
| 预测与目标对齐 | $L-1=255$ | 去掉最后一组 logits，目标与掩码均去掉首项 BOS，得到 255 个候选监督位置 |

动作段包含两种掩码：`action.token_mask` 覆盖全部非补齐 token，`action.code_token_mask` 仅覆盖 FAST 编码。训练入口 `PI0FastPolicy.forward` 采用完整动作段掩码，因此 `Action: ` 与结束符也参与预测。BOS 作为首个预测的条件，移位后从监督目标中移除（[modeling_pi0_fast.py#L1288](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L1288)）。

> [!NOTE] 为何训练不改用仅含动作码的掩码
> 与 [[algorithms/vla/nat|NAT-VLA]] 在固定步数内屏蔽非动作词表不同，π0-FAST 在 `BOS` 后直接在完整词表上自由解码，后处理依赖开头的 `Action:` 校验与首个 `|` 截断（见第 4 节）。若改用 `action.code_token_mask` 屏蔽格式段，模型将缺少输出开头标记与结束符的梯度，推理易触发格式失败或生成至上限。

### 3.2 按有效 token 归约的交叉熵

记单条样本的动作段为 $y_0,\ldots,y_{L-1}$，其中 $y_0$ 为 BOS，$m_j$ 为第 $j$ 个 token 的有效标志。以 $b$ 为样本索引，$I_b,\ell_b,q_b$ 分别表示图像、任务指令与机器人状态。给定这些观测及先前的动作段 $y_{b,<j}$，模型对下一 token 的条件分布为 $p_\theta$，全批交叉熵为

$$
\mathcal L=-\frac{\sum_b\sum_{j=1}^{L-1}m_{bj}\log p_\theta(y_{bj}\mid I_b,\ell_b,q_b,y_{b,<j})}
{\max(1,\sum_b\sum_{j=1}^{L-1}m_{bj})}.
$$

该损失对每个有效目标赋予相同权重。若两条样本分别有 9 和 29 个有效目标，归约分母为 38，较长序列占总权重的 $29/38$。即使两条示范覆盖的控制步数相同，BPE 合并程度较低、保留有效 token 较多的样本（通常是含快速变化或突变切换的片段）在损失中也会占据更大权重。

> [!WARNING] 时间补齐与 token 补齐
> π0 可用 `pad.time.action` 在逐步动作损失中排除回合末尾的补齐帧。π0-FAST 对整块动作做 DCT，若窗口末尾重复了最后一帧动作，这些取值已参与各频率系数的计算。交叉熵掩码只排除动作段的补齐 token，删除末尾几个 BPE token 会移除部分频率分量，无法等价地删除末尾的控制步。

## 4. 推理与闭环执行

### 4.1 自回归解码与 KV 缓存

整块接口 `predict_action_chunk` 根据 `use_kv_cache` 选择解码分支，并显式传入生成上限和采样温度。训练时的 `max_action_tokens` 限定含 BOS 和格式部分的动作段长度；推理时的 `max_decoding_steps` 则限定在 BOS 之后新生成的 token 数，两者可分别设置（[modeling_pi0_fast.py#L1249](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L1249)）。

| 推理参数 | 默认值 | 作用 |
|---|---:|---|
| `use_kv_cache` | `True` | 缓存图文前缀、BOS 及已处理的动作 token 在各层的键和值 |
| `temperature` | `0.0` | 温度为 0 时选择最大 logit 对应的 token；为正时按温度缩放后的 softmax 分布采样 |
| `max_decoding_steps` | 256 | 限定生成长度，默认返回形状为 `[B,256]` 的 ID 张量 |

启用 KV 缓存时，模型先对图像、语言和 BOS 做一次预填充，用末位 logits 生成首个 token。此后每轮仅输入上一轮生成的 token，并将其键和值追加到各层的 $\mathbf K,\mathbf V$ 矩阵。π0 的图文缓存在多步积分中保持不变，π0-FAST 的缓存则随动作序列逐步增长（[modeling_pi0_fast.py#L642](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L642)，[modeling_pi0_fast.py#L699](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L699)）。

```text
启用 KV 缓存的解码(图像, 语言, 生成上限, 温度):
    输出 ← 全零张量 [B, 生成上限]
    已结束 ← 全 False 向量 [B]
    有效掩码 ← 拼接图像、语言与 BOS 的有效标志
    logits, KV 缓存 ← 预填充(图像, 语言, BOS, 有效掩码)，取末位 logits
    for j = 0, ..., 生成上限 - 1:
        输出[:, j] ← 按温度从 logits 选择下一个 token
        若温度为 0:
            已结束 ← 已结束 或 (输出[:, j] 为 "|")，逐样本更新
            若全部样本均已结束: 退出循环
        若 j 为最后一步: 退出循环
        在有效掩码末尾追加一列 True
        位置编号 ← 各样本当前有效长度 - 1
        查询掩码 ← 将有效掩码扩展为 [B, 1, 1, 当前序列长度]
        logits, KV 缓存 ← 单步前向(输出[:, j], 位置编号, 查询掩码, KV 缓存)
    return 输出
```

缓存分支在贪心解码时按整批判断是否提前停止。先生成 `|` 的样本仍可能继续生成，解析时只保留首个 `|` 之前的内容；全批提前停止后，剩余列保持为零。温度大于 0 时，采样会执行至生成上限，以保持后续调用的随机数序列一致（[modeling_pi0_fast.py#L741](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L741)）。

> [!NOTE] 开启随机采样为何会取消提前停止
> 贪心解码（`temperature=0`）在全批生成 `|` 后即退出，实际步数远少于 `max_decoding_steps=256`。一旦设 `temperature>0`，每步采样都会推进随机数状态；为避免提前退出导致后续调用的随机数流错位，实现强制跑满全部生成上限，首个 `|` 之后的输出在解析时被丢弃，故开启采样时宜同步调小上限以控时延。

关闭缓存后，每轮都要扩展注意力矩阵，对完整嵌入序列重算语言模型前向，直至生成上限。设含 BOS 的初始长度为 $P'$，生成 $G$ 个 token 时，每层每头的注意力分数个数由无缓存时的 $\sum_{j=0}^{G-1}(P'+j)^2$ 降为启用缓存后的 $P'^2+\sum_{j=1}^{G-1}(P'+j)$（以第 3.1 节 $P'=713$、生成 $G=50$ 为例，注意力分数由约 $2.72\times10^7$ 降至 $5.45\times10^5$，缩减近 50 倍）。缓存减少了重复计算，逐 token 生成仍有串行依赖（[modeling_pi0_fast.py#L554](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L554)）。

> [!NOTE] 训练与推理中 BOS 的可见性
> 训练时，BOS 是因果动作段的首个 token，图文前缀无法读取它。推理时，两个解码分支都先在语言输入末尾追加 BOS，再调用 `embed_prefix_fast`，因而 BOS 属于双向可见的语言段。比较训练与生成阶段的首步 logits 时，应先核对这一处掩码差异。

### 4.2 连续动作重建与队列执行

从生成序列恢复控制量时，先由 `detokenize_actions` 解析文本格式并逆映射 ID，再由 `decode_actions_with_fast` 将 BPE 编码展开为频率系数。记推理解码步数 `n_action_steps` 为 $R$，则每条样本都需恢复 $RD$ 个系数，才能沿时间轴重建完整动作块（[modeling_pi0_fast.py#L1159](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L1159)，[modeling_pi0_fast.py#L1093](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L1093)）。

| 阶段 | 输入与输出 | 操作 |
|---|---|---|
| 格式解析 | PaliGemma ID → FAST ID | 将 ID 转回文本 token，默认断言前两个依次为 `Action`、`:`；在首个 `\|` 处截断，移除匹配的 `Action: ` 子序列，再对其余 ID 做逆映射 |
| 系数重排 | FAST ID → `[R,D]` | BPE 解码为字符，逐项读取码点并加回 `min_token`，按频率和动作维度重排 |
| 时域重建 | `[R,D]` → `[R,D]` | 各系数除以 `scale`，沿轴 0 做正交逆 DCT |
| 恢复控制量 | 归一化动作 → 物理指令 | 后处理器先反归一化，若启用相对动作，再按参照状态还原绝对目标 |

整块接口返回 `[B,R,D]` 的动作张量，单步接口 `select_action` 在队列为空时调用整块接口，将预测结果按时间顺序入队，每个控制周期取出一步 `[B,D]`。因此，队列中尚有动作时，新观测要到下一次规划才会参与预测。对于 π0-FAST，调整执行间隔还需考虑逆变换的长度。

> [!WARNING] 缩短解码窗口会改变轨迹幅值
> 训练按 `chunk_size` 取连续 $H$ 步，推理按 `n_action_steps` 确定逆 DCT 长度。若训练窗口为 10 步，某维动作恒为 $a$，则仅有直流系数 $\sqrt{10}a$。保留该系数并改用 5 步逆变换，忽略舍入后重建的常量为 $\sqrt{10/5}a=\sqrt2a$（[configuration_pi0_fast.py#L172](../../../lerobot/src/lerobot/policies/pi0_fast/configuration_pi0_fast.py#L172)，[modeling_pi0_fast.py#L1273](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L1273)）。
>
> 若目标是每执行 5 步就根据新观测重规划，应保持 `n_action_steps` 与训练窗口一致，由调用方通过 `predict_action_chunk` 解码完整的 10 步，再从还原后的时间序列中截取前 5 步执行。这样可以缩短执行间隔，同时保留原有的频率基函数与归一化系数。

## 5. 实现细节、局限与实验对照

### 5.1 分词器加载与解码边界

默认动作处理器包含自定义代码。拟合脚本加载时直接指定 `trust_remote_code=True`，策略初始化及已保存处理器的加载则采用调用方的授权。使用外部分词器前应审查代码，分别记录策略、动作词表与文本词表的版本，并通过 `repo@revision` 固定策略端加载的文件与代码（[modeling_pi0_fast.py#L773](../../../lerobot/src/lerobot/policies/pi0_fast/modeling_pi0_fast.py#L773)，[processor_pi0_fast.py#L169](../../../lerobot/src/lerobot/policies/pi0_fast/processor_pi0_fast.py#L169)，[pi0fast.mdx#L91](../../../lerobot/docs/source/pi0fast.mdx#L91)）。

> [!WARNING] 宽松解码下的异常平直轨迹
> 默认的宽松解码将系数个数调整为 $RD$，当 $R=H$ 时即为 $HD$。多余的系数从右端截去，不足时在右端补零。若 BPE 解码或系数重排抛出异常，解码器会记录警告并改用全零系数。在均值-标准差归一化下，零对应数据均值，相对动作还会叠加参照状态。轨迹异常平直时，应依次检查结束符位置、补齐前的系数个数、解码警告以及反归一化后的物理量。

### 5.2 压缩率与重建质量

拟合脚本从已收集的动作块中最多抽取 1000 个，统计纯动作编码长度的均值、P99、最小值和最大值。记平均长度为 $\overline L_{\rm code}$，则压缩率为 $HD/\overline L_{\rm code}$，表示每个 FAST token 平均对应的动作标量数。该指标按标量个数计量，未换算为字节，也未计入语言模型的格式部分（[lerobot_train_tokenizer.py#L340](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L340)）。

交叉熵对有效 token 等权，误选 token 对轨迹的影响则取决于它所覆盖的频率分量和系数幅值。首个低频组合出错可能改变整段轨迹的平均位置，单个高频系数的微小偏差则会在轨迹上叠加小幅振荡。若误选的 BPE token 展开长度发生改变，后续系数还可能被分配给其他关节。

> [!NOTE] 单个 BPE token 展开长度出错为何波及其他关节
> `decode_actions_with_fast` 将 BPE 展开后的整数流直接按频率优先顺序重排为 `[R,D]`。由于各 BPE token 展开的系数个数不同，若某步误选使展开长度增减 1 个整数，后续全部系数都会在展平流中整体错位，原属关节 $d$ 的系数会被填入相邻关节 $d\pm 1$，使交叉熵代价很小的单步错误同时破坏多维轨迹。

评估时可先在独立回合上直接编解码真实示范，测量词表与量化过程引入的误差，再用相同的观测条件评估策略生成的轨迹。这样可以区分编码时已经丢失的动作细节与模型预测错误造成的偏差。[[algorithms/vla/fineart|FineArt]] 也提供了示范重建的检查方法（[fit_fast_tokenizer.py#L199](../../../lerobot/src/lerobot/policies/fineart_vla/fit_fast_tokenizer.py#L199)）。

| 对照步骤 | 固定条件与观测量 | 结果解释 |
|---|---|---|
| 示范重建 | 固定示范窗口，记录逐关节重建误差、夹爪越过阈值的时刻和最长序列 | 若重建已丢失开合事件，先检查量化尺度、系数裁剪与序列截断 |
| 策略生成 | 固定观测与词表，对比示范编码和模型生成的序列，记录首个结束符、展开后的系数个数和各维轨迹 | 若示范重建准确而生成轨迹偏移，检查低频组合预测及 BPE 展开后的关节对应关系 |
| 闭环执行 | 固定任务和控制频率，比较 π0-FAST 与连续动作专家的生成延迟、夹爪切换时刻及接触结果 | 平滑、重复的高频采样轨迹适合优先评估 FAST；短促接触或快速切换任务应重点比较事件时刻的偏差 |
