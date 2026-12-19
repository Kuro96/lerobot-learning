# WALL-X：同一条序列怎样既逐词生成，又同时看见整块动作？
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/wall05|下一章：WALL-OSS 0.5]]

把“先握住杯柄”作为语言答案时，预测“杯”不能提前看到“柄”。但要让夹爪在第 12 步闭合，前 11 步的轨迹最好能与后续位置一起调整。`wall_x` 在同一条 Qwen2.5-VL 序列里解决这两个要求：保留文字的因果关系，额外放开动作位置之间的注意力，再按 token 类型选择前馈专家。训练时每一行到底产生哪种梯度，还要看处理器在序列里放了什么。

[WALL-OSS 论文《Igniting VLMs toward the Embodied Space》](https://arxiv.org/abs/2509.11766)讨论动作、子任务和视觉定位等多模态训练。本章对应 LeRobot 0.7.2 的 `policy.type=wall_x` 和默认 [wall-oss-flow 权重](https://huggingface.co/x-square-robot/wall-oss-flow)。若检查点使用 26 维动作、独立动作注意力投影和干净动作重建损失，转到 [[algorithms/vla/wall05|WALL-OSS 0.5]]。

## 哪些占位符会被替换成连续向量

[`make_wall_x_pre_post_processors`](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L98) 先渲染运行时或训练消息，再整理任务、补批次轴、归一化状态和动作，最后生成提示并分词。以下是一个动作请求的结构，省略系统消息和角色边界：

```text
用户：Observation: front view: <|vision_start|><|image_pad|><|vision_end|>
      Instruction: pick up the cup.
      Predict the next action in robot action.
      Proprioception: <|propri|>
助手：<|action_fast|> 及其结束标记
      <|action|><|action|>… 共 T 个
```

`<|image_pad|>` 会按视觉网格展开；`<|propri|>` 是一个待替换的状态向量位置；`<|action|>` 是连续动作查询。`<|action_fast|>` 是离散动作序列的插入点。进入连续分支时，代码先删除 FAST 占位及紧随其后的结束标记。进入带动作标签的 FAST 分支时，则插入一串离散动作 token，删除所有连续查询。[原生提示](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L279) · [替换规则](../../../lerobot/src/lerobot/policies/wall_x/utils.py#L689)

### 哪些样本真的包含动作查询

`action` 张量存在，只说明批次携带目标。`WallXPromptProcessorStep` 再根据 `message_streams` 和 `target_message_indices` 决定每行放入哪些监督位置。可结合 [[architecture/language|语言标注与消息渲染]] 阅读。

| 输入条件 | 处理器生成的序列 | 连续模式下的监督 |
|---|---|---|
| 有动作和非空任务，缺少语言标注 | 共用渲染器回退到 `low_level`，生成原生动作提示 | 速度损失 |
| 默认配方匹配到 `subtask` | 用户与目标助手轮次都标为 `high_level` | 目标助手文本的交叉熵 |
| 自定义配方同时有目标消息与 `low_level` | 先放带目标的消息，再追加状态和动作查询 | 文本交叉熵和速度损失 |
| 运行时 `vqa` 或 `next_subtask` | 用户消息后追加助手起始标记 | 供 `generate_text` 续写 |

默认配方里的措辞含有 “Predict the next action in language”，真正控制分支的是 `stream`。无可用监督的稀疏帧若仍有任务，可退回动作监督；没有任务可用时，批处理器同步筛掉该行的观测和标签。[默认配方](../../../lerobot/src/lerobot/policies/wall_x/configuration_wall_x.py#L27) · [回退与筛选](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L164) · [低层流追加动作](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L234)

## 图像占位扩大以后，文字标签如何保持对齐

对每路 `[B,3,H,W]` 相机图像，浮点输入先乘 255 转 `uint8`，长边先缩放到 256，再按因子 28 做尺寸调整，最后按“样本优先、相机次之”恢复顺序。提示中的相机标签来自完整配置，图像列表来自实际存在的键。若配置两路、批次只有一路，后续占位数可能与视觉特征数不同。推理在[写入视觉特征之前](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1171)显式检查两者数量。[缩放与排序](../../../lerobot/src/lerobot/policies/wall_x/utils.py#L284) · [相机名映射](../../../lerobot/src/lerobot/policies/wall_x/utils.py#L604)

设图像处理器返回网格 $(g_t,g_h,g_w)$，空间合并倍率为 $m$。原来的一处占位需展开成 $g_tg_hg_w/m^2$ 个图像位置。举例，网格 `[1,18,18]`、$m=2$，产生 81 个位置。两路相同大小的相机共 162 个位置。`get_rope_index` 把每幅图排为 `1×9×9` 的时、高、宽坐标；文字的三行坐标同步递增，图后文字从前一段最大坐标加一继续。因此序列中经过 81 个位置，后续文字的旋转位置编号只需跨过这幅图的 9 个坐标值。[位置编号](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L683)

监督标签还要处理另一种位置：字符偏移。渲染器将目标正文及其结束标记标为目标，角色头和换行保留为上下文。分词前先换算 `<point>` 像素坐标，再累计各段的字符区间。每展开一处图像占位，后面的区间都要平移；目标区间与占位相交会报错。分词器返回 token 对应的字符区间，和目标区间有交集且有效的 token 才复制到 `labels`。动作查询、状态占位和补齐位置设为 `-100`；整批无标签则传 `None`。[目标区间](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L413) · [占位扩展与偏移](../../../lerobot/src/lerobot/policies/wall_x/utils.py#L136) · [标签生成](../../../lerobot/src/lerobot/policies/wall_x/utils.py#L226)

这里有两个容易漏掉的边界。其一，坐标换算使用[最后一路实际相机的尺寸](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L458)；若不同相机宽高比不同，需确认定位标注指向哪幅图。其二，默认 `tokenizer_max_length=768`，配置只校验至少能容纳 `chunk_size+1`。实际预算还包含图像、角色、指令和回答。若截断吃掉动作尾部，预测时 32 个动作嵌入将无法逐一写入剩下的查询位置。排查时逐行数 `moe_token_types` 中的真值，比只看批次长度更有用。

## 一张类型表控制两件不同的事

处理器做 `moe_token_types = input_ids == action_token_id`，形状 `[B,L]`。这意味着图片、文字、状态占位、FAST 离散 token 都属于类型 0，只有连续查询属于类型 1。[分词器输出](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L524)

第一件事是**决定能读哪些位置**。设 $a_i$ 表示第 $i$ 项为连续动作，忽略补齐和滑窗，默认全注意力层允许

$$
\operatorname{allow}(i,j)=(j\le i)\lor(a_i\land a_j).
$$

对三个上下文位置和两个动作位置，行表示查询，列表示键：

```text
          图  文  状  动0 动1
图         1   0   0   0   0
文         1   1   0   0   0
状         1   1   1   0   0
动0        1   1   1   1   1
动1        1   1   1   1   1
```

第一个动作可以读第二个动作，文字仍看不到未来动作。实现把两个位置都是动作的判断通过 `or_mask_function` 合入因果掩码。它只判类型；若自行拼接多个离散分隔的连续动作段，同一行内的动作仍会互相看见。[掩码构造](../../../lerobot/src/lerobot/policies/wall_x/qwen_model/qwen2_5_vl_moe.py#L304)

第二件事是**决定经过哪套前馈层**。共享自注意力之后，启用 `mlp_moe` 的解码层按类型收集隐藏向量，送入对应门控 MLP，再写回原位置。类型由输入确定，训练中无需学习路由概率。[解码层](../../../lerobot/src/lerobot/policies/wall_x/qwen_model/qwen2_5_vl_moe.py#L173) · [专家分派](../../../lerobot/src/lerobot/policies/wall_x/qwen_model/qwen2_5_vl_moe.py#L115)

以[公开 flow 配置](https://huggingface.co/x-square-robot/wall-oss-flow/blob/44e827683819957d8c574e8b746a1a97e77f518a/config.json)为例，文本主干 36 层，隐藏宽度 2048，16 个查询头、2 个键值头。两个专家都接收 2048 维，前馈中间宽度分别为 11008 和 2048。上游配置记录的 Transformers 版本为 4.41.2，本地[依赖范围](../../../lerobot/pyproject.toml#L165)为 `>=5.22.0,<5.23.0`，[兼容层](../../../lerobot/src/lerobot/policies/wall_x/qwen_model/configuration_qwen2_5_vl.py#L91)将旧的扁平字段映射到 `text_config`。本地[配置校验](../../../lerobot/src/lerobot/policies/wall_x/configuration_wall_x.py#L132)要求文本端 `eager`，以保留动作之间的显式可见关系。视觉端有独立开关，`auto` 在运行条件不满足时走 SDPA，[强制 `varlen` 会报告缺失条件](../../../lerobot/src/lerobot/policies/wall_x/qwen_model/vision_attention.py#L120)。

## 连续分支：缺失关节为什么会降低损失

默认 `prediction_mode="diffusion"` 走流匹配。状态和动作先按 `MEAN_STD` 归一化；分词器将 NaN 识别为无效值，填零并产生同形掩码，随后沿末轴补到模型宽度。给定 `[B,7]` 状态和 `[B,32,7]` 动作，得到：

| 送入动作头 | 形状 | 编码 |
|---|---|---|
| `proprioception` 与 `agent_pos_mask` | 各 `[B,1,20]` | 拼为 40 维，经线性层投影到 2048，填入状态位置 |
| `action_chunk` 与 `dof_mask` | 各 `[B,32,20]` | 加噪动作与掩码拼为 40 维，投影后与时间编码融合，填入 32 个动作位置 |
| `action_proj_back` 的输出 | `[B_a×32,20]` | 只收集含动作查询的 $B_a$ 行，预测每个动作分量的速度 |

推理没有动作标签时，掩码把 `output_features` 指定宽度的前缀置 1。真实零值与缺失值可由掩码区分；若数据只用 `pad.time.action` 标记重复的末帧，这里的 `~isnan` 会继续视这些数值为有效。[状态与自由度掩码](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L472) · [按行写入动作](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L934)

动作头从 $u\sim\mathrm{Beta}(1.5,1)$ 得到 $t=0.999(1-u)$，一行共享一次采时。设归一化动作是 $A$，则 $X_t=(1-t)\epsilon+tA$，目标为 $A-\epsilon$。写成网络运算，令 $M$ 为自由度掩码，$E(t)$ 为正弦时间编码：

$$
h_t=W_3\,\mathrm{SiLU}\!\left(W_2[W_1[X_t;M];E(t)]\right).
$$

这里方括号和分号表示沿特征轴拼接。[`ActionHead`](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L134) 的实际输入宽度由检查点 `dof_config` 和 `agent_pos_config` 各自求和，修改外层 `max_action_dim` 不会重建已加载的投影矩阵。

动作损失先乘掩码，随后直接 `.mean()`。若动作头宽度为 $D_m$，时间长为 $T$：

$$
\mathcal L_{\rm flow}=
\frac{\sum_{b,h,d} M_{bhd}\left(\hat v_{bhd}-(A-\epsilon)_{bhd}\right)^2}
{B_a T D_m}.
$$

假设一个批次有一行纯语言、一行动作，动作行 7 个有效维度的平方误差全为 1。分子 $32\times7=224$，分母 $1\times32\times20=640$，结果为 0.35。纯语言行已被筛走，13 个补齐维度仍计入分母。同样的数据按 [[algorithms/vla/groot|GR00T 的有效项归约]] 则接近 1。[逐项误差](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L241) · [流损失归约](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1006)

文字端把第 $i$ 个位置的 logits 与第 $i+1$ 个标签配对，对非 `-100` 位置取平均。批次有 `messages_rendered` 时，策略重新按配置组合可用项，默认 $\mathcal L=\mathcal L_{\rm flow}+0.01\mathcal L_{\rm text}$。上例若平均文本交叉熵为 2，则总损失为 0.37。无渲染消息时，标签按助手消息边界寻找，策略直接用内部 `outputs.loss`；这一路没有外层的 0.01 重加权。[移位交叉熵](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L980) · [包装层分支](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1906)

微调时，[策略初始化](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1826)会调用[选择性精度转换](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L476)，主体转成 BF16，动作头和指定归一化层保留 FP32。动作插值和逐项损失也走 FP32。默认 AdamW 学习率 $2\times10^{-5}$，权重衰减 0.01，梯度裁剪 1.0，预热 1000 步。[优化配置](../../../lerobot/src/lerobot/policies/wall_x/configuration_wall_x.py#L107)

## 生成动作、离散码或一句话

**连续动作。** 图像和状态预先写入嵌入，`predict` 从 `[B,32,20]` 高斯噪声开始。在每个时间点重新编码动作，覆盖查询位置，运行解码器，读出速度，按 $X_{k+1}=X_k+\hat v_k/N$ 推进。[积分循环](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1388)使用从 0 到 1 的均匀网格。[底层参数](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1090)默认 10 步，[策略调用](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1999)沿用该值；上游 flow 配置中 `noise_scheduler.num_inference_timesteps=5` 并未传入这条调用。输出裁到环境宽度，队列取前 `n_action_steps` 项，后处理按数据统计还原实际量纲。

**FAST 离散动作。** 这一路需要训练过对应词表的检查点。训练时 `replace_action_token` 取动作前 32 步、按首步有效通道编码，生成 `<|action_token_j|>` 序列；即使增大块长，这里仍只取前 32 步。解码时底层要求批量为 1，用首个助手起始标记截出前缀，自回归最多生成 100 个新 token，从词表起始索引还原动作码后解码。具体离散化原理见 [[algorithms/vla/fast|FAST 动作编码]]。[前缀切分](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1268) · [离散解码](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1350)

这里有两个实际限制。默认无语言标注的 `low_level` 回退行没有文本目标区间。若在这种行上启用 FAST，替换后连续查询也被删除，整批都如此时既无文本标签也无流损失，包装层会报错。需要核对离散动作码是否落入助手监督区间；`recipe=None` 的原生路径使用助手边界取标签。推理另有一处宽度风险：底层按实际 `action_dim` 请求解码，再用模型宽度的 `dof_mask[0,0]` 做布尔索引。若解码器返回 7 维而掩码长 20，索引会失败。它还把动作元素和恰好为零的结果判作解码失败，返回 `None`，外层继续切片时也会失败。

**语言回答。** 公共 [`generate_text`](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1952) 从已渲染的图文提示直接续写，去掉原提示后返回单条字符串。默认温度为 0，正温度才启用采样和 `top_p`。尽管模型在此入口过滤了动作和状态张量，前面的标准分词步骤仍要求任务批次、状态和图像。`vqa` 保留问题，`next_subtask` 则使用检查点配方中目标前的消息。[运行时渲染](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L231)

选择该版本的关键是已有权重、通道布局与监督格式能否配套。依赖组名为 [`wallx`](../../../lerobot/pyproject.toml#L226)，包括 Transformers、PEFT、SciPy 和 `qwen-vl-utils`；本地加载器[移除旧权重里的归一化统计项](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L398)，使用配套处理器的统计量。与[说明页中两种模式都加载动作分词器的描述](../../../lerobot/docs/source/walloss.mdx#L43)有一处差异：本地 `diffusion` 分支[显式清空动作分词器路径](../../../lerobot/src/lerobot/policies/wall_x/configuration_wall_x.py#L154)，FAST 才需额外加载对应资产。采用含自定义代码的分词器时，应先审查并固定其修订，再决定是否授权加载。
