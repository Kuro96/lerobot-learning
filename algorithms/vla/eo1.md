# EO-1：共享视觉语言主干的文本生成与连续动作预测

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/fineart|下一章：FineART-VLA]]

EO-1（[Qu 等，2025](https://arxiv.org/abs/2508.21112)）将图像、指令、机器人状态与动作块编入同一条序列，用 Qwen2.5-VL 主干联合学习文本生成与连续控制。与采用离散动作码的 [[algorithms/vla/nat|NAT-VLA]] 相比，EO-1 保留每步动作的连续表示，用文本头预测下一个 token，用动作头预测当前步的流匹配速度。LeRobot 0.7.2 的策略入口 `EO1Policy`（`eo1`）分别提供问答与动作生成接口（[modeling_eo1.py#L74](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L74)）。

## 1. 输入输出与数据契约

记批大小为 $B$，状态维度为 $D_s$，动作维度为 $D$，动作块长度为 $H$。每条样本包含当前帧的机器人状态、至少一路相机图像与任务指令。动作监督从当前帧开始，时间偏移依次为 $0,\ldots,H-1$。默认配置下，策略依据单帧观测预测 16 步动作，单次执行的步数可独立设置。

| 参数 | 默认值 | 含义与张量规格 |
|---|---:|---|
| `n_obs_steps` | 1 | 当前观测中的 `observation.state` 形状为 $[B,D_s]$ |
| `chunk_size` | 16 | 训练目标 `action` 与整块预测的形状均为 $[B,H,D]$ |
| `n_action_steps` | 16 | 每次从预测块中取出并加入执行队列的步数，上限为 $H$ |
| `max_state_dim`、`max_action_dim` | 各 32 | 状态与动作在投影前分别沿最后一维补零 |
| `image_min_pixels`、`image_max_pixels` | $64\times28^2$、$128\times28^2$ | 单幅图像的像素数下限与上限 |
| `tokenizer_max_length` | 1000 | 套用对话模板后整条多模态序列的 token 数上限 |

预处理依次运行推理和训练两种消息渲染器，再重命名观测字段、补充批次维度，并按均值和标准差归一化状态与动作。图像在归一化阶段保持原值，构造多模态消息时才将像素值裁剪至 $[0,1]$，乘以 255 后舍入并转为 `uint8`。最后，处理器套用 Qwen 对话模板，将所得张量移至策略所在设备（[processor_eo1.py#L381](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L381)）。

> [!NOTE] 图像像素预算与视觉 token 数量换算
> Qwen2.5-VL 以 $14\times14$ 切块并做 $2\times2$ 合并，每个视觉 token 对应 $(14\times2)^2=28^2$ 像素。因此 `image_min_pixels` 与 `image_max_pixels` 将每路视觉 token 限在 64 至 128 个（$64\times28^2=224^2$）。3 路图像即可占至多 384 个 token，须与上限 1000 一并核算（见 1.2 节）。

### 1.1 消息配方与监督范围

消息配方分别指定文本和动作的监督范围。`target` 指定需要预测正文的消息；只要样本中有一条消息的 `stream` 为 `low_level`，处理器就会追加动作块。默认配方中的系统提示、请求用语言描述下一步动作的用户消息和助手回答均属于 `low_level`。其中只有助手回答是文本目标，且仅在存在 `subtask` 标注时出现（[configuration_eo1.py#L47](../../../lerobot/src/lerobot/policies/eo1/configuration_eo1.py#L47)）。

训练时，渲染器依据时间戳、标注和配方生成消息列表 `messages_rendered`、各消息所属的流 `message_streams` 和目标索引 `target_message_indices`。缺少语言标注时，仍可用任务指令和示范动作进行低层监督。若当前帧的稀疏标注无法渲染，且没有可用的任务指令，则按相同索引剔除该帧的观测和动作（[render_messages_processor.py#L65](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L65)，参见 [[architecture/data/language|语言标注与消息]]）。

各视角图像和状态占位段位于第一条用户消息的开头。若配方中没有用户消息，处理器会插入一轮观测，并相应调整目标消息索引。以“把杯子放进托盘”为例，当夹爪位于杯子左侧、下一子任务标注为“移到杯口上方”时，省略部分模板分隔符后，包含两种监督的序列如下（[processor_eo1.py#L136](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L136)）：

```text
系统：系统提示
用户：[相机 1][相机 2]<|state_start|><|state_pad|><|state_end|> 把杯子放进托盘
      请用语言描述下一步动作。
助手：移到杯口上方
用户：把杯子放进托盘 <|vla|>
助手：<|action_start|> [<|action_pad|> × 16] <|action_end|>
```

在这条序列中，“移到杯口上方”既是文本头的预测目标，也是后续动作预测可以读取的条件。若另一条样本只有文本目标，且所有消息都不属于 `low_level`，则保留图像和状态，省去末尾的任务与动作两轮。两种样本可以组成同一批次，模型根据各行是否含有动作占位符选择参与流匹配的样本。

> [!NOTE] 仅监督文本时的批次字段
> 配置校验可以按默认维度补全状态与动作的特征描述，但 `EO1Policy.forward` 在选择监督分支之前就会读取 `observation.state` 和 `action`。因此，即使整批样本都只监督文本，训练入口仍要求提供这两个张量；仅提供 `action` 张量也不会触发流匹配损失（[modeling_eo1.py#L107](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L107)）。

### 1.2 序列补齐与文本标签

序列的补齐方向由批次中是否含有动作张量决定：有动作张量时向右补齐，缺少动作张量时向左补齐。模板编码结果包括 `input_ids`、`attention_mask`、`mm_token_type_ids`、像素张量 `pixel_values` 和图像网格 `image_grid_thw`。若批次中存在文本目标，处理器还会记录每个 token 对应的字符区间（[processor_eo1.py#L307](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L307)）。

> [!NOTE] 补齐方向随动作张量有无切换的原因
> `action` 张量的有无在此充当训练与推理判据。训练时主干单次前向，按 `action_token_mask` 跨行提取动作隐状态，不要求动作段列对齐，向右补齐即可兼容混合批次中的纯文本行。推理时 `generate_text` 须在右端续写，`sample_actions` 要求整批动作段对齐同一列 $p$ 以共享前缀缓存（见 4.1 节），故改为向左补齐。

文本标签按消息索引定位。处理器依次查找各轮的角色头与结束符 `<|im_end|>`，仅当有效 token 的字符区间与目标正文或其结束符相交时，才保留原始编号。其余标签均设为 `-100`，状态占位符、动作占位符和填充符也一律忽略。因此，即使同一句话分别出现在用户提问和助手回答中，也只有指定的回答参与文本损失计算（[processor_eo1.py#L442](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L442)）。

> [!WARNING] 多相机与长对话的截断风险
> 配置只要求 `tokenizer_max_length` 至少为 $H+1$，实际序列还须容纳视觉 token、状态占位段、角色头和结束符。若截断恰好移除了目标消息的结束符，标签生成就会失败；若截断发生在动作块内部，动作占位符数量将不足。排查时应检查套用模板后的 token 编号和掩码，原始文本长度无法反映视觉输入占用的空间（[configuration_eo1.py#L173](../../../lerobot/src/lerobot/policies/eo1/configuration_eo1.py#L173)）。

## 2. 模型结构与信息流

### 2.1 状态与连续动作的嵌入

动作占位符 `<|action_pad|>` 指定连续向量在序列中的写入位置。每个动作步的所有坐标共同投影为一个向量，因此动作维度从 7 增至 14 时，16 步动作块仍只需 16 个占位符。状态也采用相同的表示方式，整帧本体状态对应一个 `<|state_pad|>`。

设主干的隐藏维度为 $d$。前缀嵌入函数 `embed_prefix` 先按 token 编号查嵌入表，再将归一化并补零的状态线性投影到 $d$ 维，替换状态占位符的嵌入。图像特征由主干根据像素张量和图像网格写入对应的视觉序列。由此，状态、语言和各视角图像都能作为后续动作预测的条件（[modeling_eo1.py#L380](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L380)）。

动作嵌入还需表示当前的噪声水平。记流时间为 $t$，带噪动作块为 $x_t$，其中第 $i$ 步为 $x_{t,i}$。后缀嵌入函数 `embed_suffix` 将每步动作线性投影至 $d$ 维，再与周期范围为 $[0.004,4]$ 的正弦余弦时间嵌入 $e(t)$ 拼接。写入第 $i$ 个动作占位符的向量为（[modeling_eo1.py#L414](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L414)）：

$$
h_i=W_2\,\operatorname{SiLU}\!\left(W_1[W_a x_{t,i};e(t)]+b_1\right)+b_2,
$$

式中省略了动作输入投影的偏置，分号表示沿特征维度拼接。一个动作块内的各步共享同一个 $e(t)$，因此流时间描述整块轨迹的去噪进度。动作步索引 $i$ 则区分轨迹中的先后次序。两层线性映射与中间的 SiLU 激活将拼接后的 $2d$ 维向量映射回主干所需的 $d$ 维。

> [!NOTE] 流时间仅经动作输入嵌入注入的结构原因
> 与在动作专家各层加入自适应归一化（AdaLN）的策略不同，EO-1 让文本与连续动作复用未改动的 Qwen2.5-VL 主干层，层内归一化不含时间条件接口，因此流时间 $t$ 只能经由动作占位符的输入嵌入 $h_i$ 进入网络。将 $W_a x_{t,i}$ 与 $e(t)$ 拼接后再经两层 SiLU 映射，可在进入共享注意力层前完成带噪动作与噪声水平的非线性交互。

### 2.2 混合批次的张量形状

设批大小 $B=2$，两条序列均补齐至长度 $L$，动作块长度 $H=16$，原始状态为 8 维，动作为 7 维。第一条样本同时监督文本与动作，第二条仅监督文本。两条样本都经过主干，只有第一条参与动作加噪和速度预测。按默认配置 `max_state_dim=max_action_dim=32`，各阶段的张量形状如下：

| 阶段 | 张量形状 | 数据对应关系 |
|---|---|---|
| 状态与动作补零 | `[2, 32]`、`[2, 16, 32]` | 仅扩充最后一维，保留批次与时间维度 |
| 序列嵌入与状态投影 | `[2, L, d]`、`[2, d]` | 每条序列替换一个状态占位符的嵌入 |
| `action_token_mask` 与 `action_rows` | `[2, L]`、`[2]` | 两行分别有 16、0 个动作占位符，按行归约得到 `[True, False]` |
| 带噪动作与流时间 | `[1, 16, 32]`、`[1]` | 仅为第一条样本采样，16 步共享一个流时间 |
| 动作与时间嵌入拼接 | `[1, 16, 2d]` | 映射至 `[1, 16, d]` 后依次写入 16 个动作占位符 |
| 主干输出与动作隐状态 | `[2, L, d]`、`[16, d]` | 取出动作隐状态，投影至 `[16, 32]`，再恢复为 `[1, 16, 32]` |

> [!NOTE] 投影层的深度与精度
> `num_action_layers=2` 指动作输出投影中的线性层数，动作序列与文本序列共用同一组 Transformer 层。状态与动作投影的参数以 32 位浮点数创建，默认在这些投影中关闭自动混合精度，写入主干时再将投影结果转换为序列嵌入的数据类型（[modeling_eo1.py#L225](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L225)）。

> [!WARNING] 自定义模板中的动作占位符错位
> 训练时只校验全批动作占位符总数是否等于参与动作监督的样本数乘以 $H$，随后按展平顺序写入嵌入。若两条样本分别有 15 和 17 个占位符，总数仍为 32，第一条样本的第 16 步却会写入第二条样本的首个占位符。因此模板应为每条参与动作监督的样本保留完整的动作块（[modeling_eo1.py#L474](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L474)）。

## 3. 训练目标与损失细节

### 3.1 流时间与目标速度

记 $a$ 为归一化并补齐后的示范动作块，$\epsilon$ 为同形状的标准高斯噪声。训练时，每条含有动作占位符的样本独立采样一个流时间 $t$，再将其广播到整块动作的所有步与坐标。LeRobot 的 `NOISE_AT_ONE` 约定将数据端设为 $t=0$，噪声端设为 $t=1$，默认时间分布、插值路径和目标速度为（[flow_matching.py#L167](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L167)）：

$$
t=0.999\,z+0.001,\quad z\sim\operatorname{Beta}(1.5,1),\qquad
x_t=(1-t)a+t\epsilon,\qquad
u_t=\frac{\partial x_t}{\partial t}=\epsilon-a .
$$

目标速度沿流时间增大的方向定义，生成时则从 1 向 0 积分，因而更新步长为负。以一个归一化坐标为例，当 $a=0.4,\epsilon=-0.6,t=0.8$ 时，插值得到 $x_t=-0.4$，目标速度为 $u_t=-1$。若预测速度恰好等于目标速度，流时间减小 $0.1$ 后，该坐标更新为 $-0.4-0.1(-1)=-0.3$，向示范值靠近。

### 3.2 文本交叉熵与动作速度均方误差

一次主干前向即可为两个输出头提供隐状态。记第 $b$ 条序列中第 $j$ 个 token 的隐状态为 $H_{bj}$，对应的文本标签为 $y_{bj}$，有效文本标签的索引集合为 $\mathcal T$。记动作头预测的速度为 $v$，纳入均值的动作标量索引集合为 $\mathcal A$。两种监督同时存在时，损失分别为（[modeling_eo1.py#L523](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L523)）：

$$
L_{\rm text}=-\frac1{|\mathcal T|}\sum_{(b,j)\in\mathcal T}
\log\operatorname{softmax}(W_{\rm lm}H_{b,j-1})_{y_{bj}},\quad
L_{\rm flow}=\frac1{|\mathcal A|}\sum_{k\in\mathcal A}(v_k-u_k)^2 .
$$

文本预测需要将隐状态与标签错开一位：预测第 $j$ 个 token 时，模型只能利用此前的上下文。因此，文本头先按移位后的标签选出有效隐状态，再通过 $W_{\rm lm}$ 做词表投影，省去对全部视觉 token 计算词表分数的开销。动作占位符中写入的是带噪动作，监督目标是该步的速度，动作头可直接读取同一步的隐状态。

两项损失分别按有效文本 token 数和动作标量数求均值。`EO1Output.loss` 为未加权和，日志中的两个分项也保留原值。外层 `EO1Policy.forward` 默认返回 $L_{\rm flow}+0.01L_{\rm text}$。若流匹配损失为 0.32、文本交叉熵为 2.4，训练器使用的总损失为 $0.32+0.01\times2.4=0.344$（[modeling_eo1.py#L114](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L114)）；0.01 的默认系数将文本项占比压至约 7.0%，既抵消交叉熵相对归一化速度均方误差的量级差，也避免稀疏语言损失在共享主干微调中主导梯度。

> [!WARNING] 单项监督与零权重
> 若批次只产生一项损失，策略仍按该项的权重计算总损失；两项监督均缺失时，训练入口会报错。由于权重只在外层生效，将一项权重设为零仍会执行相应分支。若某一批次恰好只含这一项监督，该批次的总损失对模型参数的梯度为零。

### 3.3 动作维度补零与时间补齐

动作维度补零和回合末尾的时间补齐默认都参与监督。对于补零的坐标，虽然示范值为 0，目标速度仍是 $\epsilon$，因而这些坐标也会贡献误差。设置 `supervise_padding_action_dims=False` 时，模型将误差张量裁回原始动作维度 $D$，每个动作步只计入这 $D$ 个坐标的平方误差。

> [!NOTE] 补零维度参与监督对损失尺度与有效梯度的影响
> 补零坐标（$a=0$）满足 $x_t=t\epsilon$，目标 $u_t=x_t/t$ 可直接反推，误差很快趋近零。将其留在分母中会使真实坐标的梯度与 $L_{\rm flow}$ 按 $D/32$ 缩小（$D=7$ 时仅 $21.9\%$ 维度有效；加 4 步时间补齐后降至 $84/512\approx16.4\%$）。关闭后 $L_{\rm flow}$ 最高增至 $32/D\approx4.57$ 倍，并改变与 $0.01L_{\rm text}$ 的配比。

时间补齐还会影响主干的注意力。设置 `supervise_padding_actions=False` 时，批次须同时提供 `pad.time.action` 与 `attention_mask`。模型先将填充步对应的注意力掩码置零，再从均方误差中排除这些步。沿用第 2 节的混合批次，若第一条样本的最后 4 步为填充步，两项设置对流匹配损失分母的影响如下（[modeling_eo1.py#L502](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L502)）：

| `supervise_padding_action_dims` | `supervise_padding_actions` | 参与均值的动作标量数 |
|---|---|---:|
| `True` | `True`（默认两项均开启） | $16\times32=512$ |
| `False` | `True` | $16\times7=112$ |
| `True` | `False` | $12\times32=384$ |
| `False` | `False` | $12\times7=84$ |

> [!WARNING] 排除填充步后的空张量
> 若关闭时间补齐监督，而批次中所有含动作占位符的样本都没有有效动作步，筛选后的误差张量就会为空，最终的均值也随之失去定义。构造批次时应为动作监督保留有效步；仅提供文本监督的样本应省去动作占位段（[modeling_eo1.py#L575](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L575)）。

## 4. 推理与闭环执行

### 4.1 动作段对齐与前缀 KV 缓存

普通控制输入若没有预先渲染的消息，处理器就将图像、状态、任务指令和 `<|vla|>` 放在同一轮用户消息中，随后直接追加助手的动作占位段。以第 1 节的任务为例，此时模型只收到“把杯子放进托盘”这条指令。若动作预测还依赖“移到杯口上方”这一子任务，控制程序就需将其一并写入动作提示（[processor_eo1.py#L228](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L228)）。

动作采样接口 `sample_actions` 要求提供 `input_ids`、`attention_mask`、状态以及 `mm_token_type_ids`。默认每条序列须有恰好 16 个连续的动作占位符，且各行的动作段必须落在相同的列上。这样，整批样本才能在每轮去噪中共用同一段切片（[modeling_eo1.py#L603](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L603)）。

例如，两条序列的动作段前分别有 150 和 180 个 token，动作段后的模板等长。将第一条序列向左补齐 30 个 token 后，两条序列的动作段就都从第 180 列开始（从 0 计数）。若改为向右补齐，虽然两条序列的总长度相同，动作段的起始列仍分别为 150 和 180，因而无法通过推理时的逐行校验。

设首个动作占位符的列号为 $p$。模型先根据完整的 token 编号、图像网格、注意力掩码和多模态类型计算 RoPE 位置编号，再对前 $p$ 列执行一次主干前向，建立各层的 KV 缓存。前缀包含 `<|action_start|>`，动作占位符与尾部结束符均位于前缀之外。整个去噪过程中，图像、语言和状态条件保持不变（[modeling_eo1.py#L643](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L643)）。

> [!NOTE] 为何先按完整序列计算多模态 RoPE 再截取前缀
> Qwen2.5-VL 的三维多模态 RoPE 中，二维图像网格内的视觉 token 共享空间坐标块而非按 1D 计数递增，且左补齐的无效列不推进位置编号，因此首个动作占位符的物理列号 $p$ 通常不等于其 RoPE 位置编号。先对含动作占位段的完整序列一次性计算位置编号，再分别切片供前缀缓存与去噪段使用，可保证推理位置编码与单次前向训练完全一致。

### 4.2 动作块积分与执行队列

每轮去噪都根据当前动作块与流时间重建动作嵌入，只将这 16 步的嵌入和对应的位置编号送入主干。默认 `num_denoise_steps=10`，显式 Euler 积分每次按 $x_{t-0.1}=x_t-0.1v_\theta(x_t,t)$ 更新整块动作。式中省略了固定的观测条件。默认配置下的推理过程如下（[modeling_eo1.py#L676](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L676)，[flow_matching.py#L256](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L256)）：

```text
predict_action_chunk(观测, 任务):
    p ← 对齐后首个动作占位符的列号
    计算完整序列的 RoPE 位置编号，缓存前 p 列的键和值
    x ← 标准高斯噪声 [B, 16, 32]
    for n = 0, ..., 9:
        t ← 1 - 0.1 × n
        动作嵌入 ← embed_suffix(t, x)                  # [B, 16, d]
        将各层 KV 缓存裁回前缀长度 p
        隐状态 ← 主干(动作嵌入, 动作段位置编号, 前缀 KV 缓存, 注意力掩码)
        v ← 动作输出投影(隐状态)                       # [B, 16, 32]
        x ← x - 0.1 × v
    return 转为 32 位浮点数的 x[:, :, :D]
```

> [!NOTE] KV 缓存的逐层裁剪
> 每层的裁剪参数为 $p-\text{当前缓存长度}$。在仓库锁定的 Transformers 5.22.2 中，首次调用传入 0，保留完整前缀；其后通常传入 $-16$，从末尾移除上一轮产生的 16 步动作键值。若保留这些键值，当前动作就会同时读取同一轨迹在不同噪声水平下的表示（[uv.lock#L7782](../../../lerobot/uv.lock#L7782)，[KV 缓存裁剪说明](https://github.com/huggingface/transformers/blob/v5.22.2/docs/source/en/kv_cache.md)）。

整块接口 `predict_action_chunk` 返回 32 位浮点张量 $[B,H,D]$。单步接口 `select_action` 仅在队列为空时生成新块，将前 `n_action_steps` 步入队，每个控制周期取出一步，经反归一化后执行。若设为 4，模型每次仍对 16 步动作去噪，但每执行 4 步就依据新观测重新规划。新回合开始前需调用 `reset()` 清空队列（[modeling_eo1.py#L134](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L134)）。

### 4.3 问答与子任务生成

运行时的文本请求包含已渲染的消息，省去训练用的 `message_streams`。其中，`vqa` 直接保留用户的提问；`next_subtask` 以任务指令为输入，按检查点保存的配方重建子任务目标之前的提示，缺少配方时会报错。处理器随后在对话末尾添加助手生成提示（[render_messages_processor.py#L231](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L231)）。

文本接口 `generate_text` 复用图像条件和状态投影，最多生成 100 个新 token，仅解码提示之后的部分，并要求返回单条文本。生成温度默认为 0，只有在温度为正时才启用采样并传入温度与 `top_p`。若控制循环先请求下一子任务再执行动作，就需在两次调用之间用生成的文本更新动作提示（[modeling_eo1.py#L171](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L171)）。

## 5. 实现细节、局限与实验对照

原论文研究图文与动作在同一条长序列中多次交替出现的情形。若直接对各段动作同时加噪，后续预测读到的历史动作就可能仍处于去噪过程之中。为此，论文提出 *Interleaved Rectifying Sampling*，按连续动作段拆分训练子序列，使后续预测能够以先前的干净动作为条件。

> [!NOTE] 多段交错动作无法单次前向同时监督的原因
> 当一条长序列包含多段交替出现的动作块时，前序动作块在自身作为流匹配监督目标时须输入带噪嵌入（$t>0$），而在充当后续动作块的历史条件时又须以干净动作（$t=0$）出现。单次前向无法在同一批占位符位置同时提供带噪与干净两种表示，因此 *Interleaved Rectifying Sampling* 必须按动作段拆分子序列，使每条子序列仅对末尾动作段加噪。

LeRobot 0.7.2 的默认配方将一个动作块放在序列末尾，并从此前的消息中选择文本目标，适合使用带子任务标注的机器人轨迹微调。增大 `chunk_size` 只会延长末尾的同一个动作块。若要复现论文的多段交错预训练，还须规定历史动作的写入方式、每条子序列中需要加噪的动作段，以及各段的切片范围。

> [!NOTE] 微调时的权重来源
> 未指定 `pretrained_path` 时，策略加载 `vlm_base` 指定的 Qwen 权重，新建状态与动作投影层。指定路径后，策略先按配置构建网络，再由检查点恢复参数。两种初始化方式可使用相同的主干和 `chunk_size=16`；若需沿用交错预训练得到的动作头，可加载转换后的 `lerobot/eo1-base` 检查点（[eo1.mdx#L63](../../../lerobot/docs/source/eo1.mdx#L63)）。

当任务需要利用语言标注训练连续控制策略，同时保留直接问答能力时，EO-1 可以在一次主干前向中同时利用两种监督。推理时，即使复用了前缀 KV 缓存，每一轮去噪仍需由同一视觉语言主干处理动作段——虽然单轮仅输入 16 个动作 token，但每步仍须完整读取整个主干权重一次。若希望让独立的动作专家直接复用视觉语言模型各层的键和值，并单独控制动作专家的梯度，可对比阅读 [[algorithms/vla/molmoact2|MolmoAct2]]。
