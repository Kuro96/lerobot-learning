# 语言消息与模板：从时间标注到有监督的词元
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/training/training|下一章：一次训练步]]

机器人在 2.4 秒时看到杯子。任务是“收拾桌面”，当前子任务是“拿起杯子”。这两句文字可以同时出现在训练样本里：一句作为输入，另一句作为希望模型生成的答案。到推理时，模型应当只看到提问所需要的前文。要找到答案从哪里进入损失，得连续追踪三种下标：**数据行号、渲染后的消息序号、聊天模板展开后的词元位置**。

## 先选对调用链

LeRobot 中既有只把 `task` 当动作条件的策略，也有能在同一模型里训练文本和动作的策略。两类策略的外层都能接收带图像、状态和任务的字典，内部表示差异很大。

```mermaid
flowchart TD
    T["task 字符串"] --> P["策略构造提示文本"]
    P --> K["TokenizerProcessorStep"]
    K --> O["observation.language.tokens 与 attention_mask"]
    D["语言标注、时间戳、行号、任务"] --> R["RenderTrainingMessagesStep"]
    Q["query_kind 和 query_text"] --> U["RenderRuntimeMessagesStep"]
    R --> M["messages_rendered"]
    R --> S["message_streams 与 target_message_indices"]
    U --> M
    M --> F["策略插入图像与状态，套用聊天模板"]
    S --> F
    F --> Z["模型输入及按需生成的训练标签"]
```

图中两条渲染路径表示输入条件。采用这两个步骤的策略可以把它们依次装进同一条预处理器，例如 [EO-1 的实际顺序](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L400)是运行时渲染、训练渲染、重命名、加批次轴、归一化、构造模型消息、套用聊天模板、迁移设备。

### 只有任务字符串时：π₀ 与 π₀.₅

[π₀](../../../lerobot/src/lerobot/policies/pi0/processor_pi0.py#L69) 为每条任务补足末尾换行，再调用[通用分词步骤](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L189)。步骤从 `complementary_data` 取任务，按指定长度、截断与填充配置分词，将 `input_ids` 写到 `observation.language.tokens`，把注意力掩码转成布尔值写到 `observation.language.attention_mask`。假设两条文本含特殊词元后的有效长度分别为 3、5，右补到 6，两个输出都是 `[2,6]`，掩码分别为 `111000`、`111110`。这里的 1 表示有效位置，与 [[architecture/core/features|动作时间掩码]] 中 `True` 表示补齐相反。

[π₀.₅ 的顺序](../../../lerobot/src/lerobot/policies/pi05/processor_pi05.py#L142)先归一化，再[将状态离散化并放进提示文本](../../../lerobot/src/lerobot/policies/pi05/processor_pi05.py#L64)。用区间 $[-1,1]$ 的 256 个等距左边界分箱，步长 $2/256$。任务 `"  pick_cup\n"` 清理后是 `pick cup`，状态 `[-1,0,0.5,1]` 得到 `[0,128,192,255]`，文本为：

```text
"Task: pick cup, State: 0 128 192 255;\nAction: "
```

这里用 `\n` 表示换行，`Action:` 后有一个空格。输入有时间轴时这里取最后一帧。低于 $-1$ 的值会得到编号 `-1`，因为分箱结果还要减一，而通用分位数归一化允许区间外推。启用本体状态记忆时，`include_state_in_prompt` 关闭，提示只保留任务与动作前缀。两种策略的详细建模见 [[algorithms/vla/pi0|π₀]] 与 [[algorithms/vla/pi05|π₀.₅]]。

## 消息路径的原料：两种时间语义

[语言列定义](../../../lerobot/src/lerobot/datasets/language.py#L26)把同一帧能用的标注分为两个列表。每条记录都有 `role`、`content`、`style`、`camera`、`tool_calls`；持久标注额外有自己的 `timestamp`。

| 列 | 时间含义 | 典型 `style` |
|---|---|---|
| `language_persistent` | 记录从某时刻开始有效，可按时间查询当前、前一条或后一条 | `subtask`、`plan`、`memory`、`motion`、`task_aug` |
| `language_events` | 由所在帧给出发生时刻 | `interjection`、`vqa`、`trace`，以及未指定风格的事件 |

`vqa` 和 `trace` 描述特定视角，[校验函数](../../../lerobot/src/lerobot/datasets/language.py#L174)要求 `camera` 非空，其他风格要求 `camera=None`。例如顶视图和腕部相机都在当前帧标注了“杯子在哪”，仅用 `style=vqa, role=assistant` 可能得到两条答案。单条选择器[遇到歧义会报错](../../../lerobot/src/lerobot/datasets/language_render.py#L526)，配方应为问题和答案同时指定同一个 `camera`。标注如何生成见 [[architecture/data/annotations|语言标注]]。

假设传给渲染器的 `subtask` 列表依次有 `0.0 秒：靠近杯子`、`2.0 秒：拿起杯子`、`4.0 秒：放入盒中`。当前 `t=2.4`，四种查询的结果可以直接推算：

| 查询 | 结果 | 选择规则 |
|---|---|---|
| `active_at(t, style=subtask)` | 拿起杯子 | [取时间戳不晚于当前时刻的最新一条](../../../lerobot/src/lerobot/datasets/language_render.py#L51) |
| `emitted_at(t, style=subtask)` | 空 | [持久列匹配容差](../../../lerobot/src/lerobot/datasets/language_render.py#L69)为 0.1 秒；2.4 与 2.0 差 0.4 秒 |
| `nth_prev(t, style=subtask)` | 靠近杯子 | 从当前有效记录向前数一条 |
| `nth_next(t, style=subtask)` | 放入盒中 | 从当前有效记录向后数一条 |

[`nth_prev/nth_next`](../../../lerobot/src/lerobot/datasets/language_render.py#L457)按过滤后的记录排序，`offset` 以记录为单位。若传入的列表只含前两条，`nth_next` 就为空。`emitted_at` 对事件列[直接筛选当前帧的事件](../../../lerobot/src/lerobot/datasets/language_render.py#L104)。对持久列，它用绝对时间差，因此 `t=1.95` 已能匹配 2.0 的记录，而 `active_at` 仍返回 0.0 的记录。若要求提示词严格只引用过去的信息，应检查选择器及目标消息的位置。

## 配方决定说什么、监督哪一轮

[`TrainingRecipe`](../../../lerobot/src/lerobot/datasets/recipe.py#L121) 在 `messages` 和 `blend` 中二选一。单个配方用 `messages` 列出对话轮次。每轮指定 `role` 和 `stream`，`role` 可以是 `system/user/assistant/tool`，`stream` 可以是 `high_level/low_level`。`target` 标记文本监督，`if_present` 控制绑定缺失时是否跳过整轮。`tool_calls_from` 可从绑定记录复制工具调用。单个配方至少要有一个目标轮次或一条 `low_level` 消息。

下面用一份示例配方追踪 2.4 秒的样本。它采用[内建绑定](../../../lerobot/src/lerobot/datasets/recipe.py#L34)，其中 `subtask` 默认取 `active_at`。`next_subtask` 是部署时的查询名称，训练标签具体指哪一段仍由配方绑定决定。

```yaml
messages:
  - role: system
    stream: high_level
    content: "每次只给出一个子任务。"
  - role: user
    stream: high_level
    content: "已有进展：${memory}"
    if_present: memory
  - role: user
    stream: high_level
    content: "任务：${task}"
  - role: assistant
    stream: high_level
    content: "${subtask}"
    if_present: subtask
    target: true
```

任务取“收拾桌面”，假设没有 `memory`。[`render_message_turns`](../../../lerobot/src/lerobot/datasets/recipe.py#L276) 先检查 `if_present`，再用已经输出的消息数计算索引。结果为：

```text
messages_rendered:
  0  system     每次只给出一个子任务。
  1  user       任务：收拾桌面
  2  assistant  拿起杯子
message_streams:       [high_level, high_level, high_level]
target_message_indices: [2]
```

若补上记忆消息，目标索引从 2 变成 3。缺少绑定值时，[普通占位符](../../../lerobot/src/lerobot/datasets/recipe.py#L318)会展开为空字符串。删掉 `if_present: memory` 会留下“已有进展：”这一整轮；同理，缺少答案又漏写条件时，可能留下一个带 `target` 的空答案。未知绑定名则会在[配方校验](../../../lerobot/src/lerobot/datasets/recipe.py#L164)时失败。多模态内容可以用含 `type` 的块列表表示，渲染器替换块中字符串字段，图像张量的插入由策略负责。

### 同一帧如何选择任务改写与多份配方

[`_resolve_task`](../../../lerobot/src/lerobot/datasets/language_render.py#L343) 优先取显式传入的 `task`。训练步骤把数据集任务作为 `default_task` 传递，因而持久列里 `style=task_aug, role=user` 的改写有机会先被选中。实现用 `task_aug:` 加样本行号确定一个索引；没有可用改写才取样本任务，再取数据集上下文。相同索引与相同候选顺序会产生相同选择。手动构造样本时若一直省略 `index`，默认值 0 会使抽取缺少变化。

`blend` 中的子配方要有正权重，且[不能再嵌套 `blend`](../../../lerobot/src/lerobot/datasets/recipe.py#L184)。[`render_sample`](../../../lerobot/src/lerobot/datasets/language_render.py#L179) 先尝试 `route: vqa` 的可渲染分支，有多个可用视角才在其中按相对权重选择。没有可用路由时，[普通分支](../../../lerobot/src/lerobot/datasets/language_render.py#L265)按行号确定一个落在总权重区间内的值，再按累计权重选取。权重 3 和 1 对应 `[0,3)`、`[3,4)` 两段。

[现有 VQA 用例](../../../lerobot/tests/datasets/test_language_render.py#L408)里普通分支权重为 0.99，顶视问答只有 0.01。顶视问答可渲染时，它直接取得该帧。没有问答时，普通分支独自参与选择。要让稀疏问答准确触发，应对问题和答案加 `if_present`；路由依据是分支能否产出监督，若空答案仍是目标或分支总含 `low_level`，它也可能一直可渲染。

## 拼批后如何保持图像、动作与文字对齐

在[训练数据加载器](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L442)中，元数据声明语言列时才启用 [`lerobot_collate_fn`](../../../lerobot/src/lerobot/utils/collate.py#L25)。它先过滤 `None` 样本，若全部为空则返回 `None`。两个语言列、渲染消息、流标记和目标索引按样本保留为 Python 列表，其他键照常拼批。某个保留键只在部分样本中出现会报错；没有事件的帧可用空列表占位。

随后[批次转换器](../../../lerobot/src/lerobot/processor/converters.py#L176)把语言列、`task`、`timestamp`、`index` 和 `pad.time.*` 放入 `complementary_data`。[训练渲染步骤](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L70)按以下条件分流：

- 没有配方时原样通过。没有原始语言且没有动作目标的普通观测也通过；已渲染且没有原始语言的消息会保留。若原始标注与已有消息并存，训练路径按原始标注重新渲染。
- 有动作监督、没有原始标注时，可以[按任务生成一条 `low_level` 用户消息](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L319)，`target_message_indices=[]`。若整个任务列表里只有部分样本缺失，直接走这个批量回退分支会报错。
- 有原始标注的批次要求时间戳。两种语言列同时非空时其外层长度须一致。逐行渲染后，若既没有目标也没有 `low_level` 消息，先尝试用该行任务回退，再决定是否丢弃。全部不可用时，[批次分支报错](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L164)；单样本路径则可能返回 `None`。

仍用上面的纯文本示例配方。假设三行都没有可回退的任务，只有第二行有子任务，各行的动作包含两个时间步、一个关节：

| 原批次行号 | 关节状态 | 两步动作 | `pad.time.action` | 渲染结果 |
|---|---|---|---|---|
| 0 | 10 | `11,11` | `False,True` | 缺少子任务，丢弃 |
| 1 | 20 | `21,23` | `False,False` | 有子任务，保留 |
| 2 | 30 | `31,31` | `False,True` | 缺少子任务，丢弃 |

保留行号为 `[1]`。状态由 `[3,1]` 缩成 `[1,1]`，只剩 20；动作由 `[3,2,1]` 缩成 `[1,2,1]`，只剩 21、23，掩码也只剩 `False,False`。若没有记忆消息，保留行的目标消息序号仍为 2。这个序号指向该行对话中的第三轮。

这里有两层不同的筛选。[`_select_batch_indices`](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L290) 同步切观测、动作和附加数据，并对其中的列表检查批次长度；顶层 `reward/done` 等字段未进入该筛选。若扩展到同时消费这些字段的训练路径，需要同步对齐它们。[布尔掩码用例](../../../lerobot/tests/processor/test_render_messages_processor.py#L328)展示了为什么应按保留行号切片。渲染成功后，训练步骤移去原始语言列，留下三个对齐的消息字段。

## 从消息序号推到 EO-1 的损失

共享渲染只决定对话内容。以 [[algorithms/vla/eo1|EO-1]] 为例，[默认配方](../../../lerobot/src/lerobot/policies/eo1/configuration_eo1.py#L47)将系统、任务提问和可选的子任务回答都标为 `low_level`，回答另设 `target: true`。因此有子任务时可同时提供动作和文本监督。要算清哪些位置贡献了哪部分损失，可以分三步追踪。

### 第一步：为消息放入图像、状态和动作

[`EO1PrepareModelMessagesStep`](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L92) 检查任务列表与状态的批次长度，图像从 `[0,1]` 限幅后乘 255、取整成 `uint8`。它把图像块和状态占位符放入首个用户轮次。若原消息没有用户轮次，[会插入观测轮次并重新映射目标索引](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L171)。例如原来只有 `system, assistant`，目标为 `[1]`；补入用户观测后是 `system, user, assistant`，目标变为 `[2]`。

只要这一行有 `low_level` 消息，[模型消息构造器](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L195)再追加一轮用户动作请求和一轮包含 `chunk_size` 个动作占位符的助手消息。假设块长为 3，默认配方且子任务存在时，原来的三轮变成五轮，文本目标仍是第 2 轮，最后一轮有 3 个动作占位符。没有配方消息的普通动作输入则走[固定的三轮动作模板](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L228)。

### 第二步：把目标轮次映射到词元

[`EO1QwenProcessorStep`](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L311) 调用策略的聊天模板，产出 `input_ids`、`attention_mask`、图像像素、网格和模态信息。有动作张量时向右填充，无动作张量时向左填充。存在文本监督才请求词元偏移表。长度上限来自 `tokenizer_max_length`；截断若切掉消息结束标记，后续定位该轮时会失败。

[`_targeted_assistant_labels`](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L453) 先将整张标签表填成 `-100`，再按消息顺序在解码结果里寻找角色标记和 `<|im_end|>`。监督区间从角色标记之后开始，包含结束标记。若某个词元覆盖的字符区间为 $[a,b)$，目标区间为 $[s,e)$，该位置的 `attention_mask` 为 $m$，写入标签的条件是

$$
b>s\quad\land\quad a<e\quad\land\quad m=1.
$$

假设目标区间为 `[20,33)`，相邻五个词元的偏移为 `[18,20)`、`[20,22)`、`[22,23)`、`[23,33)`、`[33,34)`，编号为 `[7,41,42,9,8]`。若 9 为结束标记，五个位置都可见且都不是状态、动作或填充编号，则标签为 `[-100,41,42,9,-100]`。相邻区间仅接触边界，贡献为零。最后还会把状态、动作和填充编号对应的标签重置为 `-100`。[稀疏联合监督用例](../../../lerobot/tests/policies/eo1/test_eo1.py#L362)检查标签与输入等形状、动作占位符数等于块长、动作编号不进入文本标签。

### 第三步：文本与动作分别归约

[模型文本分支](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L554)把 `text_labels[:,1:]` 与 `hidden_states[:,:-1]` 对齐，只在标签不为 `-100` 的位置计算交叉熵。[动作分支](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L474)按动作占位符挑出参与流匹配的行，检查占位符总数与对应动作步数，按配置处理补齐步。

用[默认权重](../../../lerobot/src/lerobot/policies/eo1/configuration_eo1.py#L126)，若流匹配损失为 0.4、文本交叉熵为 2.0，[策略合并](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L107)后是 $1.0\times0.4+0.01\times2.0=0.42$。这里有个实际接入边界：共享渲染器允许有标注、无动作的文本样本，EO-1 外层 `forward` 仍会先读取并补齐 `batch["action"]`。[仅计算文本损失的用例](../../../lerobot/tests/policies/eo1/test_eo1.py#L260)提供了动作张量，通过移除该行的动作占位符来跳过流匹配。

换策略后，还要读它怎样消费同一组索引。例如 [G0.5 的目标提取](../../../lerobot/src/lerobot/policies/g05/processor_g05.py#L741)从选中的字符串里识别 `Subtask:` 和 `BBoxJSON:` 前缀。直接把示例中的“拿起杯子”原样放进去，缺少前缀，就提取不到相应子任务。共享消息解决了内容与索引对齐，策略仍定义自己的文本格式。

## 部署时怎样去掉答案

运行时还需确定从哪一轮取出指令。以 [G0.5 的处理器](../../../lerobot/src/lerobot/policies/g05/processor_g05.py#L1465) 为例，若已有 `messages_rendered` 且没有动作标签，它要求只有一个会话，并逆序查找最后一条有文本的 `user` 消息。[通用语言工具](../../../lerobot/src/lerobot/utils/language.py#L69)先区分一段对话和一批对话，再检查会话数；[文本查找](../../../lerobot/src/lerobot/utils/language.py#L98)跳过其他角色与空文本。如果最新的用户消息只有图像，取到的指令可能来自更早一轮。要解释策略执行了哪一句话，先保留渲染后的完整会话，再查看输入模型的实际文本。

推理引擎在准备好当前观测后[加上 `query_kind` 与 `query_text`](../../../lerobot/src/lerobot/inference/base.py#L787)。[`RenderRuntimeMessagesStep`](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L231) 要求文本为字符串，拒绝把查询和原始训练语言列混在一起。它有两条路径：

- `vqa`：把原问题放进一条用户消息。问题里即使含有字面量 `${task}` 也保持原文。
- `next_subtask`：用 `query_text` 绑定 `task`，从检查点配方中[找到首个监督 `subtask` 的助手目标轮次](../../../lerobot/src/lerobot/datasets/recipe.py#L210)，只渲染它之前的轮次。若为混合配方，按声明顺序查找。没有这样的助手目标就报错。

以示例配方和“收拾桌面”为查询，若运行时也没有 `memory`，得到 `system: 每次只给出一个子任务。` 与 `user: 任务：收拾桌面` 两轮。[前缀用例](../../../lerobot/tests/processor/test_render_messages_runtime.py#L62)对照同一配方的训练消息和请求消息。运行时渲染器消费两个查询字段，留下 `messages_rendered`。随后训练渲染器看见已有消息且没有原始语言列，就保留这些消息。EO-1 通过[有消息、缺少 `message_streams`](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L109)识别生成请求，交给聊天模板添加生成提示。[`generate_text`](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L171)使用处理后的输入和状态嵌入，只解码提示长度之后的新词元。

配方与分词器的恢复方式也不同。[配方覆盖逻辑](../../../lerobot/src/lerobot/datasets/recipe.py#L341)优先读取显式 YAML；旧路径失效时，有内联配方就使用内联值。渲染步骤[保存解析后的配方](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L60)。通用 `TokenizerProcessorStep` 则把[分词器另存到 `tokenizer` 目录](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L302)。带配方的新一轮微调从当前配置重建处理器，续训沿用保存的处理器，详见 [[architecture/core/processors|处理器序列化与恢复]]。

最后，语言请求和动作推理都可能读写处理器状态。[同步引擎](../../../lerobot/src/lerobot/inference/sync.py#L161)在控制线程上生成文本，先丢弃已排队的动作，生成后重新推理。[`PolicyRunner`](../../../lerobot/src/lerobot/inference/policy_runner.py#L149)则为语言请求隔离处理器实例，默认成对深复制，使相对动作与绝对动作步骤仍互相配对。这样一次问答就不会把正在执行的动作块的参考状态改成提问时的位置。两种执行路径见 [[architecture/runtime/inference|推理引擎]]。
