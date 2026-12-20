# 语言消息与模板：时间标注、对话渲染与 token 监督

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/data/index|数据与标注卷]] · [[architecture/data/annotations|上一章：语言与阶段标注]] · [[architecture/training/training|下一章：一次训练步]]

LeRobot 0.7.2 的语言处理器将任务文本与逐帧标注转换为策略输入，并在训练时区分对话上下文与预测目标。仅以语言为动作条件的策略通过 `TokenizerProcessorStep` 编码提示文本，多轮对话策略则通过 `RenderTrainingMessagesStep` 和 `RenderRuntimeMessagesStep` 分别构造训练消息与推理前缀。共享渲染器确定消息内容和监督轮次，策略负责插入图像与状态、应用聊天模板，并将目标轮次映射到参与损失计算的 token。

## 1. 语言输入路径与状态所有权

同一份包含图像、状态和 `task` 的观测字典可以用于动作预测，也可以用于文本与动作的联合训练。任务文本作为动作条件时，注意力掩码区分有效 token 与补齐的 token。联合训练还需指明哪些回答计入文本损失，因此渲染器在输出对话的同时，另行记录每轮消息所属的流和需要监督的消息序号。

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

图中两条消息渲染路径由输入字段区分，可以共用一条预处理器流水线。以 EO-1 为例，运行时渲染和训练渲染依次执行，随后是观测键重命名、增加批次轴、归一化、构造模型消息、应用聊天模板，最后将模型输入迁移到目标设备。其间，同一条标注要依次按数据行号、消息序号和 token 偏移定位（[processor_eo1.py#L400](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L400)）。

| 定位依据 | 负责维护的组件 | 字段与作用范围 |
|---|---|---|
| 数据行号 | 数据集与训练渲染器 | 数据集 `index` 用于选择任务改写与配方；批内行号用于同步筛选观测、动作和附加数据 |
| 消息序号 | 共享渲染器与策略的消息构造器 | `message_streams` 与 `messages_rendered` 逐轮对应；`target_message_indices` 指向单条会话中的目标轮次，插入新轮次时由策略重新映射 |
| token 偏移 | 策略的聊天模板处理器 | 分词器给出每个 token 覆盖的字符区间，策略结合目标消息的字符区间与注意力掩码生成文本标签 |

### 1.1 π₀ 的任务分词与注意力掩码

π₀ 先为每条任务补足末尾换行。通用分词步骤从 `complementary_data` 读取任务，按配置的长度上限、截断与填充规则分词，将 `input_ids` 写入 `observation.language.tokens`，再将注意力掩码转为布尔值，写入 `observation.language.attention_mask`（[processor_pi0.py#L69](../../../lerobot/src/lerobot/policies/pi0/processor_pi0.py#L69)，[tokenizer_processor.py#L189](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L189)）。

> [!NOTE] 语言与动作掩码的布尔语义
> 假设两条文本计入特殊 token 后的有效长度分别为 3 和 5，向右补齐到 6，两个输出张量的形状均为 `[2,6]`。两行注意力掩码分别为 `111000` 和 `111110`，其中 `1` 表示有效 token；[[architecture/core/features|动作时间掩码]] 中的 `True` 则表示该时间步由补齐产生。

### 1.2 π₀.₅ 的状态离散化与提示文本

π₀.₅ 先归一化本体状态，再用区间 $[-1,1]$ 上的 256 个等距左边界分箱，步长为 $2/256$。状态带有时间轴时只取最后一帧。例如，任务 `"  pick_cup\n"` 清理后为 `pick cup`，状态 `[-1,0,0.5,1]` 对应分箱编号 `[0,128,192,255]`。以下提示文本中，`\n` 表示换行，`Action:` 后保留一个空格（[processor_pi05.py#L142](../../../lerobot/src/lerobot/policies/pi05/processor_pi05.py#L142)，[processor_pi05.py#L64](../../../lerobot/src/lerobot/policies/pi05/processor_pi05.py#L64)）：

```text
"Task: pick cup, State: 0 128 192 255;\nAction: "
```

> [!NOTE] 分箱下界与本体状态记忆
> 通用分位数归一化允许区间外推。低于 $-1$ 的值落在首个左边界之前，分箱结果减一后得到编号 `-1`。启用本体状态记忆时，处理器关闭 `include_state_in_prompt`，提示文本只保留任务与动作前缀。两种策略的建模细节见 [[algorithms/vla/pi0|π₀]] 与 [[algorithms/vla/pi05|π₀.₅]]。

## 2. 时间标注与消息配方

### 2.1 持久标注与逐帧事件

数据集用两个列表保存一帧可用的语言标注。每条记录都含有 `role`、`content`、`style`、`camera` 和 `tool_calls`。持久标注还带有独立的 `timestamp`，用于确定指令从何时开始生效；事件的发生时刻则由所在帧给出。两类记录的生成过程见 [[architecture/data/annotations|语言标注]]（[language.py#L26](../../../lerobot/src/lerobot/datasets/language.py#L26)）。

| 列 | 时间含义 | 典型 `style` |
|---|---|---|
| `language_persistent` | 记录从某时刻开始有效，可按时间查询当前、前一条或后一条 | `subtask`、`plan`、`memory`、`motion`、`task_aug` |
| `language_events` | 由所在帧给出发生时刻 | `interjection`、`vqa`、`trace`，以及未指定风格的事件 |

> [!WARNING] 同一帧内的多视角歧义
> `vqa` 和 `trace` 描述特定视角，要求 `camera` 非空，其他风格要求 `camera=None`。若顶视相机与腕部相机在同一帧都标注了“杯子在哪”，仅按 `style=vqa, role=assistant` 筛选会匹配两条回答，要求返回单条记录的选择器将报错。配方应为问题和回答指定同一个 `camera`（[language.py#L174](../../../lerobot/src/lerobot/datasets/language.py#L174)，[language_render.py#L526](../../../lerobot/src/lerobot/datasets/language_render.py#L526)）。

以“收拾桌面”任务为例，假设传入渲染器的 `subtask` 列表依次记录了 `0.0 秒：靠近杯子`、`2.0 秒：拿起杯子`、`4.0 秒：放入盒中`。机器人在 `t=2.4` 秒时观测到杯子，此时“拿起杯子”已经生效了 0.4 秒。查询当前有效的子任务与查询当前帧刚发出的子任务，会得到不同的结果。

| 查询 | 结果 | 选择规则 | 源码 |
|---|---|---|---|
| `active_at(t, style=subtask)` | 拿起杯子 | 取时间戳不晚于当前时刻的最新一条 | [language_render.py#L51](../../../lerobot/src/lerobot/datasets/language_render.py#L51) |
| `emitted_at(t, style=subtask)` | 空 | 持久列的匹配容差为 0.1 秒；2.4 与 2.0 相差 0.4 秒 | [language_render.py#L69](../../../lerobot/src/lerobot/datasets/language_render.py#L69) |
| `nth_prev(t, style=subtask)` | 靠近杯子 | 从当前有效记录向前数一条 | [language_render.py#L457](../../../lerobot/src/lerobot/datasets/language_render.py#L457) |
| `nth_next(t, style=subtask)` | 放入盒中 | 从当前有效记录向后数一条 | 同上 |

> [!WARNING] 相邻记录与时间容差
> `nth_prev` 和 `nth_next` 先按条件筛选记录，再按时间排序，`offset` 以记录条数为单位。若传入的列表只含前两条记录，`t=2.4` 时 `nth_next` 返回空值。相对查询能访问的时间范围由传入的列表决定。
>
> `emitted_at` 直接筛选当前帧的事件，对持久标注则按绝对时间差匹配。因此在 `t=1.95` 秒时，它已经能选中 2.0 秒的记录，而 `active_at` 仍返回 0.0 秒的记录。若提示只能引用过去的信息，应同时核查选择器和目标消息在对话中的顺序（[language_render.py#L104](../../../lerobot/src/lerobot/datasets/language_render.py#L104)）。

### 2.2 消息模板与监督轮次

训练配方 `TrainingRecipe` 在 `messages` 和 `blend` 中二选一。单个消息配方用 `messages` 依次列出对话轮次，每轮都要指定角色 `role`（`system`、`user`、`assistant` 或 `tool`）与所属的流 `stream`（`high_level` 或 `low_level`）。配方至少要包含一个设有 `target: true` 的文本目标，或一条 `low_level` 消息（[recipe.py#L121](../../../lerobot/src/lerobot/datasets/recipe.py#L121)）。

消息正文可以通过占位符引用绑定值。`if_present` 指定的绑定缺失时，渲染器跳过整轮；`tool_calls_from` 可从绑定记录复制工具调用。多模态消息的 `content` 可以是内容块列表，每个块都要声明 `type`。渲染器替换各块字符串字段中的占位符，策略再插入实际的图像张量。

以下配方用“收拾桌面”作为输入，要求模型生成一条子任务。`next_subtask` 是部署时的查询名称，训练目标对应当前记录还是后一条记录，由配方绑定的选择器决定。内建绑定 `subtask` 默认执行 `active_at(t, style=subtask)`，因此 2.4 秒这帧的预测目标是“拿起杯子”（[recipe.py#L34](../../../lerobot/src/lerobot/datasets/recipe.py#L34)）。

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

渲染函数 `render_message_turns` 先检查 `if_present`，再以已输出的消息数作为当前消息的序号。若该帧缺少 `memory`，渲染器跳过“已有进展”这一轮，助手回答成为第三条消息，对应从 0 起算的目标序号 2。若补上记忆消息，同一回答的目标序号就变为 3（[recipe.py#L276](../../../lerobot/src/lerobot/datasets/recipe.py#L276)）。

```text
messages_rendered:
  0  system     每次只给出一个子任务。
  1  user       任务：收拾桌面
  2  assistant  拿起杯子
message_streams:       [high_level, high_level, high_level]
target_message_indices: [2]
```

> [!WARNING] 绑定值缺失与绑定名错误
> 已知绑定在当前帧缺少值时，普通占位符会展开为空字符串。若删去 `if_present: memory`，对话中仍会保留内容为“已有进展：”的用户消息；若助手回答也缺少条件约束，空回答仍可能带有 `target`。引用未知绑定名则会在配方校验阶段报错（[recipe.py#L318](../../../lerobot/src/lerobot/datasets/recipe.py#L318)，[recipe.py#L164](../../../lerobot/src/lerobot/datasets/recipe.py#L164)）。

### 2.3 任务改写与混合配方的选择顺序

任务解析函数 `_resolve_task` 优先使用显式传入的 `task`。训练步骤把数据集任务作为 `default_task` 传入，因而解析器会先从持久列中筛选 `style=task_aug, role=user` 的改写，再用 `task_aug:` 与样本行号 `index` 确定候选序号。若没有可用改写，解析器依次取样本的默认任务和数据集上下文中的任务（[language_render.py#L343](../../../lerobot/src/lerobot/datasets/language_render.py#L343)）。

混合配方 `blend` 中的每个子配方都须声明正权重，且不能再嵌套 `blend`。渲染函数 `render_sample` 先检查当前帧能否提供视觉问答（VQA）监督，再确定参与加权选择的分支。当候选分支、顺序和权重固定时，相同的样本行号会产生相同的选择（[recipe.py#L184](../../../lerobot/src/lerobot/datasets/recipe.py#L184)）。

| 选择顺序 | 候选范围 | 选择规则 | 源码 |
|---|---|---|---|
| 1. 视觉问答 | 当前帧能产生监督的 `route: vqa` 分支 | 只有一个可用视角时直接采用；多个视角可用时，仅在这些分支间按相对权重选择 | [language_render.py#L179](../../../lerobot/src/lerobot/datasets/language_render.py#L179) |
| 2. 普通配方 | 没有可用问答时，所有未指定路由的分支 | 用样本行号确定总权重区间内的一个值，再按累计权重选取。例如权重 3 和 1 分别对应 `[0,3)`、`[3,4)` | [language_render.py#L265](../../../lerobot/src/lerobot/datasets/language_render.py#L265) |

> [!WARNING] 稀疏问答的触发条件
> 例如，普通分支权重为 0.99，顶视问答权重为 0.01。有顶视问答监督时，渲染器直接采用问答分支；缺少问答时，仅普通分支参与选择。问题和回答都应设置 `if_present`。若空回答仍是目标，或分支始终包含 `low_level` 消息，渲染器就可能在每帧都选中问答分支（[test_language_render.py#L408](../../../lerobot/tests/datasets/test_language_render.py#L408)）。

> [!NOTE] 手动构造样本时的行号
> 若始终省略 `index`，渲染器会对每一行使用默认值 0。在候选内容与顺序固定的情况下，各行会反复选中同一条任务改写。排查任务改写缺少变化时，应核查传入渲染器的数据集行号以及持久列中 `task_aug` 记录的顺序。

## 3. 批次组装与跨模态对齐

各帧的事件数和对话轮数可以不同。训练数据加载器仅在元数据声明语言列时启用 `lerobot_collate_fn`，先过滤值为 `None` 的样本，再将两个原始语言列、渲染消息、消息流和目标序号按样本保留为 Python 列表。其余字段按常规方式组批（[lerobot_train.py#L442](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L442)，[collate.py#L25](../../../lerobot/src/lerobot/utils/collate.py#L25)）。

批次转换器将语言列、`task`、`timestamp`、`index` 和 `pad.time.*` 一并放入 `complementary_data`。训练渲染器据此区分已有会话、仅有动作监督的样本和带原始标注的样本。渲染成功后，原始语言列由 `messages_rendered`、`message_streams` 和 `target_message_indices` 三个相互对齐的字段取代（[converters.py#L176](../../../lerobot/src/lerobot/processor/converters.py#L176)）。

| 训练渲染器收到的输入 | 处理方式 | 源码 |
|---|---|---|
| 未配置配方，或收到显式运行时查询 | 原样返回，查询由运行时渲染器处理 | [render_messages_processor.py#L70](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L70) |
| 没有原始语言列，且满足以下任一条件：观测没有动作目标、会话已经渲染 | 保留原观测与已有消息 | 同上 |
| 有动作监督，缺少原始标注和已有消息 | 用任务生成一条 `low_level` 用户消息，`target_message_indices=[]`；无可用任务时原样返回 | [render_messages_processor.py#L319](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L319) |
| 有原始标注，包括同时已有消息的情况 | 按时间戳逐行重新渲染。若某行既无文本目标也无 `low_level` 消息，先尝试用该行任务回退，仍无监督才丢弃该行 | [render_messages_processor.py#L164](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L164) |

> [!WARNING] 空样本与部分缺失的处理边界
> 组批时，若全部样本均为 `None`，组批函数返回 `None`。若某个按列表保留的键只出现在部分样本中，组批函数会报错；没有事件的帧可用空列表占位。直接按整批任务回退时，若只有部分样本缺少任务，渲染器也会报错。
>
> 处理原始标注时，渲染器需要每行的 `timestamp` 来查询该帧的有效记录。若两个语言列均非空，它们的外层列表长度必须一致，每行内部的记录条数可以不同。逐行渲染和任务回退后，若整批都没有可用样本，批次路径会报错；单样本路径则可返回 `None`。

以第 2 节的纯文本配方为例，假设一批有三行数据，均无可供回退的任务，只有第二行带有子任务标注。每行记录一个关节的状态和两个时间步的动作。由于配方中的消息均为 `high_level`，缺少子任务的行在跳过助手回答后便失去了唯一的监督目标。

| 原批次行号 | 关节状态 | 两步动作 | `pad.time.action` | 渲染结果 |
|---|---|---|---|---|
| 0 | 10 | `11,11` | `False,True` | 缺少子任务，丢弃 |
| 1 | 20 | `21,23` | `False,False` | 有子任务，保留 |
| 2 | 30 | `31,31` | `False,True` | 缺少子任务，丢弃 |

保留的批内行号为 `[1]`。状态张量由 `[3,1]` 缩为 `[1,1]`，值为 20；动作张量由 `[3,2,1]` 缩为 `[1,2,1]`，值为 21、23，时间掩码同步缩为 `False,False`。筛选只改变批次轴。若该行没有记忆消息，其目标消息序号仍为 2，指向这条会话中的第三轮。

> [!WARNING] 批次筛选的字段范围
> `_select_batch_indices` 按保留行号同步切片观测、动作和附加数据，并检查其中列表的长度是否等于原批大小。布尔掩码也按行号切片。顶层的 `reward`、`done` 等字段仍保留原批次长度，扩展训练路径以使用这些字段时，须按同一组行号同步筛选（[render_messages_processor.py#L290](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L290)，[test_render_messages_processor.py#L328](../../../lerobot/tests/processor/test_render_messages_processor.py#L328)）。

## 4. EO-1 的多模态模板与联合监督

在 [[algorithms/vla/eo1|EO-1]] 的默认配方中，系统消息、用户的任务提问和可选的子任务回答都属于 `low_level`，其中助手回答还设有 `target: true`。因此，缺少子任务时，系统消息和提问仍可用于动作预测；有子任务时，同一行数据还可以提供文本监督（[configuration_eo1.py#L47](../../../lerobot/src/lerobot/policies/eo1/configuration_eo1.py#L47)）。

### 4.1 观测插入与目标序号重映射

模型消息构造步骤 `EO1PrepareModelMessagesStep` 先核对任务列表长度与状态张量的批大小，再将图像值限制在 `[0,1]`，乘以 255 后取整并转为 `uint8`。图像块和状态占位符放在首个用户轮次的开头。若对话中没有用户轮次，构造器会插入一轮用户观测，并重新映射目标消息序号（[processor_eo1.py#L92](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L92)，[processor_eo1.py#L171](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L171)）。

例如，原会话只有 `system, assistant` 两轮，文本目标为 `[1]`。插入观测后，顺序变为 `system, user, assistant`，同一回答的目标序号随之变为 `[2]`。若原会话已有用户轮次，观测直接写入该轮，后续消息的序号保持不变。

只要一行中有 `low_level` 消息，构造器就会在末尾追加一轮用户动作请求和一轮含 `chunk_size` 个动作占位符的助手消息。设块长为 3，默认配方在有子任务时由三轮扩展为五轮，文本目标序号仍为 2，最后一轮包含 3 个动作占位符。没有配方消息的普通动作输入则使用固定的三轮动作模板（[processor_eo1.py#L195](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L195)，[processor_eo1.py#L228](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L228)）。

### 4.2 目标消息与 token 标签的对齐

聊天模板处理步骤 `EO1QwenProcessorStep` 将多模态消息转换为 `input_ids`、`attention_mask`、图像像素、网格和模态信息。有动作张量时向右填充，无动作张量时向左填充。只有批内存在文本目标时，处理器才向分词器请求 token 偏移表，以便在模板展开后定位目标文本（[processor_eo1.py#L311](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L311)）。

标签构造函数 `_targeted_assistant_labels` 先将标签全部初始化为 `-100`，再按消息顺序在解码文本中查找角色前缀和结束符 `<|im_end|>`。目标区间从角色前缀之后开始，包含结束符。设某个 token 覆盖的字符区间为 $[a,b)$，目标区间为 $[s,e)$，对应的 `attention_mask` 值为 $m$，则将该 token 的 ID 写入标签的条件为（[processor_eo1.py#L453](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L453)）：

$$
b>s\quad\land\quad a<e\quad\land\quad m=1.
$$

设目标区间为 `[20,33)`，相邻五个 token 的偏移为 `[18,20)`、`[20,22)`、`[22,23)`、`[23,33)`、`[33,34)`，编号为 `[7,41,42,9,8]`，其中 9 是结束符。若五个 token 均可见，且均非状态、动作或填充 token，标签为 `[-100,41,42,9,-100]`。首尾两个区间只与目标区间的端点相接，对文本损失的贡献为零。

> [!WARNING] 模板截断与特殊 token
> 序列长度受 `tokenizer_max_length` 限制。若截断移除了消息结束符，标签构造函数在定位该轮时会报错。区间匹配后，状态、动作和填充 token 对应的标签统一重置为 `-100`。稀疏联合监督用例检查三项约束：标签与输入形状相同，动作占位符数等于块长，文本标签中不含动作编号（[test_eo1.py#L362](../../../lerobot/tests/policies/eo1/test_eo1.py#L362)）。

### 4.3 文本损失与动作损失的归约

| 分支 | 监督范围 | 对齐与归约方式 | 源码 |
|---|---|---|---|
| 文本交叉熵 | 标签值不为 `-100` 的 token | 将 `text_labels[:,1:]` 与 `hidden_states[:,:-1]` 对齐，用前一个 token 的隐藏状态预测下一个 token | [modeling_eo1.py#L554](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L554) |
| 动作流匹配 | 含动作占位符的样本行 | 核对占位符总数与所选行的动作步数，再按配置处理补齐步并归约损失 | [modeling_eo1.py#L474](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L474) |

两条分支分别选取有效监督并计算损失，策略再按配置加权求和。默认配置下，动作流匹配与文本交叉熵的权重分别为 1.0 和 0.01。若两项损失分别为 0.4 和 2.0，训练器收到的标量损失为 $1.0\times0.4+0.01\times2.0=0.42$（[configuration_eo1.py#L126](../../../lerobot/src/lerobot/policies/eo1/configuration_eo1.py#L126)，[modeling_eo1.py#L107](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L107)）。

> [!WARNING] 纯文本监督下的动作输入
> 共享渲染器可以接受有语言标注、无动作的文本样本，但 EO-1 外层 `forward` 仍会先读取并补齐 `batch["action"]`。仅计算文本损失的用例保留了动作张量，通过移除该行的动作占位符使流匹配分支跳过该行（[test_eo1.py#L260](../../../lerobot/tests/policies/eo1/test_eo1.py#L260)）。

## 5. 运行时查询与生成前缀

推理引擎准备好当前观测后，向附加数据写入 `query_kind` 和 `query_text`。运行时渲染步骤 `RenderRuntimeMessagesStep` 按查询类型构造对话，随后移除两个查询字段并写入 `messages_rendered`。由于此时已有渲染消息且没有原始语言列，后续训练渲染步骤会保留这段会话（[base.py#L787](../../../lerobot/src/lerobot/inference/base.py#L787)，[render_messages_processor.py#L231](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L231)）。

| `query_kind` | `query_text` 的用途 | 生成前缀的范围 |
|---|---|---|
| `vqa` | 原样作为用户问题，即使包含字面量 `${task}` 也保留原文 | 一条用户消息 |
| `next_subtask` | 作为 `task` 的绑定值 | 在检查点配方中找到首个监督 `subtask` 的助手目标轮次，只渲染该轮之前的消息；混合配方按声明顺序查找 |

沿用第 2 节的配方，以“收拾桌面”发起 `next_subtask` 查询。若运行时也没有 `memory`，前缀只含 `system: 每次只给出一个子任务。` 和 `user: 任务：收拾桌面` 两轮。训练时序号为 2 的助手回答“拿起杯子”不进入推理前缀，模型根据前两轮消息和当前观测生成回答（[test_render_messages_runtime.py#L62](../../../lerobot/tests/processor/test_render_messages_runtime.py#L62)）。

EO-1 根据 `messages_rendered` 存在且缺少 `message_streams` 这一条件识别文本生成请求。聊天模板在对话末尾添加生成提示，`generate_text` 使用处理后的模型输入和状态嵌入进行生成，只解码超出提示长度的新增 token（[processor_eo1.py#L109](../../../lerobot/src/lerobot/policies/eo1/processor_eo1.py#L109)，[modeling_eo1.py#L171](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L171)）。

> [!WARNING] 查询字段与检查点配方的约束
> `query_text` 必须是字符串，运行时查询与原始训练语言列同时出现会触发错误。`next_subtask` 还要求检查点配方中至少有一轮 `assistant` 消息设有 `target: true` 且内容引用 `${subtask}`。缺少配方或找不到这样的目标轮次时，前缀构造会失败（[recipe.py#L210](../../../lerobot/src/lerobot/datasets/recipe.py#L210)）。

## 6. 策略兼容性、处理器恢复与状态隔离

### 6.1 G0.5 的目标格式与指令提取

共享渲染器统一了对话内容与目标序号的对应关系，目标文本的格式由各策略规定。G0.5 从选中的字符串中识别 `Subtask:` 和 `BBoxJSON:` 前缀，分别提取子任务与边界框信息。若直接沿用示例中的“拿起杯子”，即使目标序号正确，提取器也会因缺少 `Subtask:` 前缀而忽略这条子任务（[processor_g05.py#L741](../../../lerobot/src/lerobot/policies/g05/processor_g05.py#L741)）。

> [!NOTE] 运行时指令来自最后一条带文本的用户消息
> G0.5 收到 `messages_rendered` 且没有动作标签时，先区分单条会话与一批会话，要求会话数为 1，再逆序查找 `user` 消息，跳过其他角色和空文本。若最新一轮用户消息只有图像，实际指令可能来自更早的一轮。排查指令偏差时，应保留完整的渲染会话，并与模型实际收到的文本比对（[processor_g05.py#L1465](../../../lerobot/src/lerobot/policies/g05/processor_g05.py#L1465)，[language.py#L69](../../../lerobot/src/lerobot/utils/language.py#L69)，[language.py#L98](../../../lerobot/src/lerobot/utils/language.py#L98)）。

### 6.2 配方与分词器的恢复

渲染步骤在配置中保存解析后的配方，通用 `TokenizerProcessorStep` 则将分词器单独保存到 `tokenizer` 目录。带配方的新一轮微调按当前配置重建处理器，断点续训沿用检查点保存的处理器。两种加载路径详见 [[architecture/core/processors|处理器序列化与恢复]]（[render_messages_processor.py#L60](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L60)，[tokenizer_processor.py#L302](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L302)）。

> [!NOTE] 迁移检查点后的配方路径
> 显式指定 YAML 路径时，加载器优先读取该文件。若检查点保留了训练机器上的旧路径，而部署机器上找不到对应文件，加载器会使用随配置保存的内联配方。若配置中也没有内联配方，文件缺失错误会继续向上传递（[recipe.py#L341](../../../lerobot/src/lerobot/datasets/recipe.py#L341)）。

### 6.3 文本生成期间的动作队列与参考状态

语言请求和动作推理都可能读写处理器状态。文本生成占用控制线程时，预先排队的动作会随等待时间增加而过期；两条路径若共用相对动作处理器，提问时的关节位置还可能覆盖当前动作块的参考状态。两种执行路径分别管理动作队列与处理器实例，具体调度见 [[architecture/runtime/inference|推理引擎]]。

| 执行路径 | 状态所有权与更新时机 | 源码 |
|---|---|---|
| 同步引擎 | 控制线程在生成文本前丢弃已排队的动作，生成结束后重新进行动作推理 | [sync.py#L161](../../../lerobot/src/lerobot/inference/sync.py#L161) |
| `PolicyRunner` | 语言请求使用独立的处理器实例。默认将前后处理器成对深复制，使绝对动作步骤仍引用同一副本中的相对动作步骤，保留动作推理原有的参考状态 | [policy_runner.py#L149](../../../lerobot/src/lerobot/inference/policy_runner.py#L149) |
