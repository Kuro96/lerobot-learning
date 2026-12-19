# EO-1：同一条序列如何同时回答问题和预测连续动作
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/fineart|下一章：FineART-VLA]]

设相机看到夹爪在杯子左侧，任务是“把杯子放进托盘”，标注的下一子任务是“移到杯口上方”。训练可以同时问两个问题：这句话的下一个词是什么？从当前含噪的 16 步轨迹出发，应该沿什么方向去噪？EO-1 将两种问题放在同一条序列中，让同一个 Qwen2.5-VL 主干处理。区分二者的是**选哪些位置、读哪个输出头、监督是否错一位**。

文本头拿前一个位置的隐状态预测目标词。动作头直接读当前动作占位处的隐状态，输出整步的连续速度。动作占位符看起来像特殊词元，实际作用是给一个向量指定位置。与 [[algorithms/vla/nat|NAT-VLA 的动作码]] 对比，这里将每一步从 7 维换到 14 维并不会增加动作位置数。

## 先确定初始化和消息的含义

本地 `eo1` 有两种容易混淆的起点。[EO1Policy 构造函数](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L74)在没有 `pretrained_path` 时加载 `vlm_base` 的 Qwen 权重，再新建状态和动作投影。有路径时先按配置建出骨架，由检查点恢复参数。若希望沿用原模型训练过的动作头，[转换权重说明](../../../lerobot/docs/source/eo1.mdx#L63)指向 `lerobot/eo1-base`。只知道主干名称和 `chunk_size=16` 还无法区分这两种起点。

[默认配方](../../../lerobot/src/lerobot/policies/eo1/configuration_eo1.py#L47)包含系统消息、请求下一步语言描述的用户消息，以及有 `subtask` 时才出现的助手目标。三者都标成 `low_level`。这里的 `target` 指定文字监督，`stream` 决定是否追加动作。二者分开，才允许同一批中有不同的监督组合。

[处理管线](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L381)先运行两种消息渲染，再重命名、补批次、归一化、构造多模态消息、套用 Qwen 模板和移设备。状态与动作默认用均值和标准差，图像保持原范围，进消息时再把 $[0,1]$ 裁好、乘 255、舍入为字节。至少要有一个视觉特征。配置可以为缺失的状态和动作**描述**补上默认宽度；[策略训练入口](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L107)仍会直接取批中的 `observation.state` 和 `action`。

### 标注怎样进入多模态序列

沿着开头的例子，[训练渲染器](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L65)根据标注、时间和配方产生 `messages_rendered`、`message_streams` 与 `target_message_indices`。无语言标注但有动作和任务时，走任务级低层监督。稀疏标注无法渲染且无任务可回退时，批处理按同一索引筛选观测和动作。标注选择的上游规则见 [[architecture/language|语言标注与消息]]。

[EO1PrepareModelMessagesStep](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L136)把各视角和一个状态占位段插到第一条用户消息开头。如果配方没有用户轮，它补一轮观测，并据此重排目标消息索引。只要这行有一个 `low_level`，就追加一轮任务和一轮动作。省略模板分隔符后，实际结构可写成：

```text
系统：系统提示
用户：[相机 1][相机 2][状态起点][状态占位][状态终点] 任务 + 下一步语言请求
助手：移到杯口上方                         ← 标注文字
用户：把杯子放进托盘 <|vla|>
助手：<|action_start|> [动作占位 × 16] <|action_end|>
```

有三个分支会改变这张图：

- 训练行只有文字目标且没有 `low_level`：保留图像和状态，省去最后两轮。模型据动作占位是否出现来选行，批中携带动作张量本身不会触发流损失。
- 普通控制输入没有已渲染消息：[直接模板](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L228)把图像、状态、任务和 `<|vla|>` 放在同一用户轮，随后直接给出动作占位段。训练时存在的子任务答案可能在这里缺席；若策略依赖子任务，应明确谁在运行时生成并传入它。
- [运行时文字请求](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L231)有已渲染消息、无训练流。`vqa` 保留提问，`next_subtask` 用检查点配方中子任务目标之前的提示，缺配方会报错。处理器添加生成提示，随后调用 `generate_text`。

### 哪些文字进入损失

[EO1QwenProcessorStep](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L307) 在批中有动作张量时右补齐，无动作张量时左补齐，输出 `input_ids`、`attention_mask`、`mm_token_type_ids`、像素和 `image_grid_thw`。若有文字目标，还请求字符偏移。[标签生成](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L442)按消息顺序定位角色头和 `<|im_end|>`，让与目标正文及结束符相交的有效词元保留真实编号，其余位置填 `-100`。状态、动作占位和填充符也强制忽略。相同句子若在用户轮和助手轮各出现一次，靠消息索引和顺序区分。

默认单图像素上下限是 $64\times28^2$ 和 $128\times28^2$，整条模板默认截到 1000 个词元。[配置校验](../../../lerobot/src/lerobot/policies/eo1/configuration_eo1.py#L173)只要求长度至少是动作块长加一。多相机、长对话还要给视觉占位、状态、角色和闭合符留空间。若截断发生在目标消息末端，标签定位可能找不到闭合符；发生在动作段中间，动作位置计数会失败。先看模板化后的编号和掩码，比按原始字符串长度估算可靠。

## 从占位到连续速度场

设批量 $B=2$，每条序列补齐到 $L$，主干宽度 $d$，动作块长 $H=16$。假设第一条既有文字又有动作，第二条只监督文字，原始状态 8 维、动作 7 维。下表按默认 `max_state_dim=max_action_dim=32` 展开。

| 阶段 | 张量形状 | 对齐关系 |
|---|---|---|
| 状态和动作补零 | `[2,32]`、`[2,16,32]` | 只扩充最后一维 |
| 文本嵌入、状态投影 | `[2,L,d]`、`[2,d]` | 每条的一个状态位置换成对应投影 |
| `action_token_mask` 和 `action_rows` | `[2,L]`、`[2]` | 两行分别有 16、0 个动作位置，行选择为真、假 |
| 含噪动作和时间 | `[1,16,32]`、`[1]` | 仅第一行采样，一个时间值覆盖全部 16 步 |
| 动作与时间拼接 | `[1,16,2d]` | 两层映射后恢复 `[1,16,d]`，填回 16 个位置 |
| 主干输出、取出动作隐状态 | `[2,L,d]`、`[16,d]` | 投影至 `[16,32]`，再恢复 `[1,16,32]` |

[embed_prefix](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L380)先查嵌入表，再用状态线性投影替换 `<|state_pad|>`。图像仍由主干根据像素与网格注入。状态和动作头的参数按浮点 32 位创建，默认在这些投影周围关闭自动混合精度，填回主干时再转换成嵌入所用类型。动作输出层数 `num_action_layers=2` 控制[输出投影](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L225)深度；这里没有额外两层动作 Transformer。

### 训练时间和速度的符号

[训练分支](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L474)仅对有动作的行采样。设 $a$ 为补齐后的标准化动作，$\epsilon$ 为同形标准高斯噪声。按[公共流匹配实现](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L167)，本地采用 `NOISE_AT_ONE`：

$$
t=0.999\,z+0.001,\quad z\sim\operatorname{Beta}(1.5,1),\qquad
x_t=(1-t)a+t\epsilon,\qquad
u_t=\frac{\partial x_t}{\partial t}=\epsilon-a .
$$

时间沿数据到噪声方向定义，生成时从 1 退向 0。以一个标准化坐标为例，$a=0.4,\epsilon=-0.6,t=0.8$ 时 $x_t=-0.4$，目标速度 $u_t=-1$。若预测正好命中，向后走 $0.1$ 得 $-0.4-0.1(-1)=-0.3$，更接近数据端。

[embed_suffix](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L414) 将 $x_t$ 逐步线性投影，时间用周期范围 $[0.004,4]$ 的正弦余弦嵌入，再沿动作步复制。令 $e(t)$ 表示时间向量，写入第 $i$ 个占位的向量为

$$
h_i=W_2\,\operatorname{SiLU}\!\left(W_1[W_a x_{t,i};e(t)]+b_1\right)+b_2,
$$

式中省略输入投影偏置。训练时校验整批动作位置总数等于活动行数乘块长，再按展平顺序写入。因此自定义模板应逐行保持完整块：两条活动行分别有 15 和 17 个位置，总数仍是 32，展平写入会让行边界错位。推理对每行另做更严格的校验。

### 两个损失，两个分母

[一次主干前向](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L523)得到隐状态 $H_{bj}$。文字标签有效位置集合记为 $\mathcal T$；动作位置投影出的速度记为 $v$，纳入均值的动作标量集合为 $\mathcal A$。两项都有时，

$$
L_{\rm text}=-\frac1{|\mathcal T|}\sum_{(b,j)\in\mathcal T}
\log\operatorname{softmax}(W_{\rm lm}H_{b,j-1})_{y_{bj}},\quad
L_{\rm flow}=\frac1{|\mathcal A|}\sum_{k\in\mathcal A}(v_k-u_k)^2 .
$$

文本先错开标签，再挑有效隐状态过词表头，避免给每个视觉位置都计算完整词表。动作读同位置。外层 [EO1Policy.forward](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L114) 默认返回 $L_{\rm flow}+0.01L_{\rm text}$，只得到一项时只用该项。内层 `EO1Output.loss` 是未加权和，日志里两个分项也尚未乘权重。若流损失 0.32、文本交叉熵 2.4，训练器拿到 0.344。两项都缺失时抛错；权重只在外层乘，所以把一项权重设零仍会计算该分支，若这批恰好只有这一项，总梯度为零。

[填充处理](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L502)有两个独立开关，默认都监督：

- `supervise_padding_action_dims=False` 在求均值前把误差切回原始动作宽度。默认补零列的干净目标虽为 0，速度目标仍是 $\epsilon$。
- `supervise_padding_actions=False` 要求 `pad.time.action` 和注意力掩码同时存在。它把填充步对应的注意力位置置零，再从均方误差中筛掉这些步。

上例若最后 4 步填充，默认分母为 $16\times32=512$，只关列监督为 112，两者都关为 $12\times7=84$。筛选后若整批活动行都没有真实步，[末尾的均值](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L575)会作用于空张量；训练数据应保留有效动作，或让纯文字行省去动作占位。

## 推理时哪些内容只算一遍

[sample_actions](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L603) 要求编号、注意力掩码、状态和 `mm_token_type_ids`。每行必须恰有 16 个连续动作位置，且整批位置相同。设两行在动作前分别有 150、180 个位置，动作后的模板等长。左补 30 个位置后，两条动作段都从 180 开始；若右补，则无法用同一段切片更新整批。

1. 用完整编号、图像网格和掩码计算多模态位置编号。以首个动作位置 $p$ 为界，[只对前缀先跑一次主干](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L643)，缓存各层键值。动作开始标记在前缀中，动作占位和尾部关闭标记在切片外。
2. 从 `[B,16,32]` 噪声出发。每轮更新动作与时间嵌入，[逐层裁缓存](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L676)的参数为 $p-\text{当前缓存长度}$。首次是 0，随后通常是 $-16$，用来移走上轮的动作键值，保持相同前缀。这里采用[仓库锁定版本](../../../lerobot/uv.lock#L7782)的[缓存裁剪语义](https://github.com/huggingface/transformers/blob/v5.22.2/docs/source/en/kv_cache.md)：零保留序列，负值指定回退长度。
3. 本轮仅把 `[B,16,d]` 动作嵌入和对应位置送入主干。用[欧拉积分](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L256)默认做 10 次 $x_{t-0.1}=x_t-0.1v_\theta(x_t,t)$。同一条轨迹每轮都重算这些位置，旧动作的键值若留在缓存里，主干就会同时看到多个噪声水平的同一块。
4. [predict_action_chunk](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L134) 返回浮点 32 位、原始动作宽度的块。`select_action` 只在队列空时生成，截前 `n_action_steps` 步，按时间依次弹出，交后处理反归一化。设成 4 时仍去噪 16 步，每消费 4 步才重新采纳观测。新回合用 `reset` 清队列。

[generate_text](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L171) 复用状态投影和图像条件，走语言生成，最多新增 100 个词元。默认温度为零，正温度时才传温度和 `top_p`。它只解码提示之后的部分，接口要求单条文本结果。动作接口与问答接口分开调用，控制循环若希望依次问答和执行，需要在两次调用间安排子任务传递。

## 原论文的交错训练与本地控制路径

[Qu 等人的 EO-1 论文](https://arxiv.org/abs/2508.21112)讨论同一条长序列内多次交替出现图文与动作。其 *Interleaved Rectifying Sampling* 按连续动作段拆出训练子序列，让后续推理能读到先前干净的动作，避免把中途的去噪状态当作已经发生的历史。本地默认消息构造把一个动作块放在末尾，结合配方选择的文字目标。它保留了共享主干和两种监督，适合从带子任务标注的机器人轨迹微调。要复现多段交错预训练，还需设计历史动作如何写入、哪些段加噪以及各段如何切片；仅加长 `chunk_size` 只会延长末尾的同一个块。

若主要问题是让动作条件直接复用视觉语言模型各层的键和值，并单独控制动作专家的梯度，可接着看 [[algorithms/vla/molmoact2|MolmoAct2]]。EO-1 的成本来自每次去噪都用同一个主干处理动作段，适合把语言标注与连续控制一起优化、同时希望保留直接问答入口的场景。
