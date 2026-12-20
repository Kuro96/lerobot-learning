# 标注架构：语言事件与奖励阶段的时间对齐和持久化

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/data/index|数据与标注卷]] · [[architecture/data/mixtures|上一章：跨数据集合并与训练划分]] · [[architecture/data/language|下一章：消息与模板]]

LeRobot 0.7.2 的标注子系统从录制的示范中提取语言策略和阶段奖励模型所需的监督信息。`lerobot-annotate` 将持续指令和瞬时事件对齐到源帧，SARM 子任务标注工具则按回合记录阶段区间，并在整个数据集上统计各阶段的时长比例。奖励模型的预测结果由 `lerobot-score` 单独写入评分表。

## 1. 系统边界与标注契约

以“抓住积木，放入盒中”为例，构造语言策略的训练样本时，需要选出抓取完成时仍然有效的指令，并检查这一帧是否有用户插话。SARM 训练则需要根据回合内的帧号确定当前阶段，并计算该帧在阶段内的相对进度。两条路径都使用 `subtask` 一词，但各自采用不同的时间基准、索引和写入粒度。

| 入口 | 时间依据 | 持久化位置 | 下游用途 |
|---|---|---|---|
| [lerobot-annotate](../../../lerobot/src/lerobot/scripts/lerobot_annotate.py#L73) | 源帧时间戳、子任务边界、问答采样点 | `data/` 分片内 `language_persistent`、`language_events`，并更新 `meta/info.json` | 按时间、角色、样式和相机渲染消息 |
| [SARM 子任务标注工具](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L953) | 视频片段内的起止时间，按源帧率换算为局部帧号 | `meta/episodes/` 中列表类型的列及 `meta/temporal_proportions_*.json` | 按阶段词表生成分类和回归目标 |
| [lerobot-score](../../../lerobot/src/lerobot/scripts/lerobot_score.py#L117) | 模型专用窗口或前缀 | `scores/<名称>.parquet` | 回看曲线或给策略样本加权 |

三种结果可以保存在同一个数据集中。`language_persistent` 中 `style=subtask` 的记录描述当前要执行的动作，SARM 所需的全局阶段编号和时长比例由数据集的阶段词表及比例表确定。评分表中的预测阶段列记录模型对这些类别的估计，评分与样本加权的关系详见 [[architecture/training/rewards|奖励模型与评分表]]。

### 1.1 持续指令与瞬时事件

语言标注按信息的有效期分为两类。子任务指令从发布时刻起持续生效，直到同类指令更新；用户插话和视觉问答只在发生的帧上出现。因此，读取单帧样本时，持续指令需要按时间从回合记录中选择，瞬时事件则可直接从该帧的事件列表中提取。

| 存储列 | 每帧保存的记录 | 时间语义 |
|---|---|---|
| `language_persistent` | 同一回合完整且已排序的 `subtask`、`plan`、`memory`、`task_aug` 等列表 | 每个元素带 `timestamp`；`active_at` 选择不晚于当前时刻的最新匹配项 |
| `language_events` | 当前帧的 `interjection`、`vqa`、语音等 | 暂存时按精确时间戳分组，写入时去掉元素内的时间戳，由所在帧表示发生时刻 |

语言类型还包括持续样式 `motion` 和事件样式 `trace`。其中 `vqa` 与 `trace` 绑定相机，其余现有样式的相机字段为空。语音记录使用 `role=assistant`，`style` 和 `content` 均为空，语音文本保存在 `say(text=...)` 工具调用中（[language.py#L26](../../../lerobot/src/lerobot/datasets/language.py#L26)）。

### 1.2 训练样本的时间选择

训练时，`RenderTrainingMessagesStep` 根据时间、样本索引和配方渲染消息，必要时回退到任务级监督。若配方需要选择当前时刻发布的记录，`emitted_at` 对持续记录采用 0.1 秒的匹配容差，对事件则直接在当前帧中查找（[render_messages_processor.py#L87](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L87)，[language_render.py#L83](../../../lerobot/src/lerobot/datasets/language_render.py#L83)）。

> [!WARNING] 未来子任务泄漏与同帧问答配对
> 每帧都带有完整的持续记录列表，直接将其用于当前动作预测可能暴露后续子任务。写入器还会按样式、角色、相机对同帧事件排序，列表首项未必是用户问题。训练配方应按时间选择上下文，再按样式、相机和角色匹配问题与答案（详见 [[architecture/data/language|语言训练与渲染]] 与 [[architecture/core/processors|处理器管线]]）。

## 2. 语言标注的装配与生成流程

语言标注入口优先采用 `root` 指定的本地目录；仅提供 `repo_id` 时，入口将下载快照所在的目录作为数据集根目录。三个生成模块共享一个视觉语言模型（VLM）客户端和一个帧提供器。执行器 `Executor.run` 控制各阶段的运行顺序，负责校验回合暂存结果并组织最终写入（[lerobot_annotate.py#L65](../../../lerobot/src/lerobot/scripts/lerobot_annotate.py#L65)，[executor.py#L92](../../../lerobot/src/lerobot/annotations/steerable_pipeline/executor.py#L92)）。

```mermaid
flowchart TD
    D["data 帧行 + meta/tasks"] --> R["EpisodeRecord"]
    V["视频和回合视频偏移"] --> F["VideoFrameProvider"]
    R --> P["plan：任务变体、子任务、计划、记忆"]
    F --> P
    P --> I["interjections：插话与语音"]
    I --> U["plan_update：补缺失的计划"]
    U --> Q["vqa：按帧和相机生成问答"]
    F --> Q
    Q --> C["校验每个回合的暂存文件"]
    C --> W["按 data_path 分组重写分片"]
    W --> M["同步 meta/info.json"]
```

### 2.1 回合索引与时间坐标

读取器逐个扫描 `data/` 下的 Parquet 文件，将单个文件内 `episode_index` 相同的连续行组成一条 `EpisodeRecord`。记录保存源文件路径、行偏移、行数、帧号和源时间戳。回合任务由首行的任务索引确定，读取器据此查询 `meta/tasks.parquet` 中的任务表（[reader.py#L133](../../../lerobot/src/lerobot/annotations/steerable_pipeline/reader.py#L133)）。

> [!WARNING] 回合在源文件中的连续性
> 读取器按文件内的连续行识别回合，暂存目录却只按回合号区分。若自制数据将同一回合拆到多个文件，或在同一文件中分成几组不连续的行，读取器会生成多条指向同一暂存目录的记录。标注前应核查每个回合在源文件中的行范围。

帧提供器排除深度通道，默认选择第一路可用视频。它先将请求时刻对齐到最近的源帧时间戳，以 `(episode_index, camera_key, round(timestamp,6))` 为缓存键。由于同一视频文件可以串接多个回合，解码时还要加上该相机的回合起始偏移 `videos/<camera>/from_timestamp`（[frames.py#L158](../../../lerobot/src/lerobot/annotations/steerable_pipeline/frames.py#L158)）。

> [!NOTE] 模型窗口、回合与视频文件的时间换算
> 设回合在视频文件中从第 72 秒开始，VLM 在第二个 30 秒窗口中给出局部起点 2.01 秒。加上窗口偏移后，回合内起点为 32.01 秒。若最近的源帧时间戳为 32.00 秒，事件就以 32.00 秒为键，解码位置则为文件内的 104.00 秒。用文件时间查找回合帧会发生错位，按理论帧率重新计算浮点时间也可能使精确匹配失败。

### 2.2 子任务切分、计划与记忆

计划模块先解析回合任务。默认策略 `if_short` 在描述为空、按空白分词后少于 3 个词或文本为占位符时，尝试从视频推导任务，失败后沿用原文。没有空格的中文短句也会触发这一判断。替代描述只供计划模块使用，其他模块仍可读取 `record.episode_task`，任务的改写变体则以 `task_aug` 保存于首帧（[plan_subtasks_memory.py#L100](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L100)，[plan_subtasks_memory.py#L213](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L213)）。

计划模块默认每秒采样 2 帧，每次最多用 60 帧构成带时间标签的拼图。若按 `round(时长 × 采样率)+1` 估算的帧数超过上限，模块就把回合切成固定时长的窗口。模型先描述画面，再预测子任务片段。各窗口独立从零计时，合并片段时须给预测时间加上相应的窗口起点（[plan_subtasks_memory.py#L338](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L338)，[plan_subtasks_memory.py#L628](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L628)）。

> [!NOTE] 起点冲突与片段拼接
> 合并时，计划模块先将起点限制在回合范围内并按时间排序。若多个起点落在同一帧，后一个起点移至下一个空闲帧；到达回合末尾仍有冲突时，丢弃相应尾段。拼接时，第一段从首帧开始，每段结束于下一段的起点，最后一段延伸至回合末尾（[plan_subtasks_memory.py#L641](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L641)）。

每个片段只在起点保存一条 `subtask` 记录。计划 `plan` 按顺序列出从该边界起尚待执行的子任务编号，片段确定后即可直接枚举。记忆 `memory` 从第二段开始生成，每到一个新边界，模块都要把上一版记忆、刚完成的子任务和剩余步骤传给模型，请求更新摘要（[plan_subtasks_memory.py#L777](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L777)）。

### 2.3 插话、语音与计划更新

插话模块可在首帧生成开场语音，再从计划暂存文件重建片段。中途插话的候选时刻限于后续子任务的起点，默认排除回合的前 2 秒，至多抽取 3 次。随机采样由种子和回合号共同决定。模块默认在横跨边界的 2 秒窗口内取 4 帧，结合前一段动作和即将开始的动作生成用户请求与助手语音，两条文本齐备后才成对写入（[interjections_and_speech.py#L62](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/interjections_and_speech.py#L62)）。

执行器在 `plan_update` 阶段依次遍历含插话的回合，将插话时刻和文本传给计划模块。更新函数跳过已有计划的时间戳。由于插话通常落在已发布计划的子任务边界上，这一步往往只检查计划是否齐全。阶段摘要中的 `processed` 统计调用过更新函数的回合数（[executor.py#L228](../../../lerobot/src/lerobot/annotations/steerable_pipeline/executor.py#L228)，[plan_subtasks_memory.py#L415](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L415)）。

> [!NOTE] 离线合成指令与在线响应
> 离线生成插话时，模型可以看到边界之后已经录制的动作，在线响应时则只能使用当时可见的观测。即使某个插话时刻缺少计划，`_generate_plan` 也只按子任务起点筛选剩余动作，插话文本本身不会改变动作列表。评估在线响应能力时应区分这两种条件。

### 2.4 逐相机生成视觉问答

视觉问答（VQA）模块默认以 1 Hz 选择采样锚点，每次取最近的源帧（`K=1`）。增大 `K` 后，采样范围扩展至后续连续帧，并对重复帧去重。模块为每个锚点抽取一种问题类型，再遍历相机，也可用 `restrict_to_default_camera` 限定为默认相机。每个有效的帧与相机组合生成一条 `user` 问题和一条 `assistant` JSON 答案（[general_vqa.py#L104](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/general_vqa.py#L104)）。

> [!WARNING] 定位坐标的单位
> 边界框和点的坐标默认除以网格尺寸 1000；若模型返回像素坐标，则应将横、纵坐标分别除以图像宽、高。转换结果裁剪到 $[0,1]$ 并保留四位小数。若将像素坐标按 1000 网格解释，即使只检查一路相机，也会看到定位框系统性偏移（[general_vqa.py#L244](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/general_vqa.py#L244)）。

仓库标注文档列出了三类生成任务的研究背景：子任务与人机交互参考 [Hi Robot](https://arxiv.org/abs/2502.19417)，记忆摘要参考 [MEM](https://arxiv.org/abs/2603.03596)，视觉定位参考 [ECoT](https://arxiv.org/abs/2407.08693)。这些方法在标注流水线中主要体现为提示模板、采样时刻的选择和结构化输出的设计（[annotation_pipeline.mdx#L305](../../../lerobot/docs/source/annotation_pipeline.mdx#L305)，[prompts/__init__.py#L31](../../../lerobot/src/lerobot/annotations/steerable_pipeline/prompts/__init__.py#L31)）。

## 3. 语言标注的并发控制与分片写入

### 3.1 回合调度与请求并发

执行器按阶段组织生成任务。每个生成模块可以并行处理多个回合，待本阶段的回合全部处理完毕，执行器才进入下一阶段。共享的 VLM 客户端通过 OpenAI 兼容接口访问模型，可以复用现有服务或自动启动服务。各层分别管理线程池、视频缓存和请求分配状态。

| 责任方 | 管理的状态与并发范围 | 源码 |
|---|---|---|
| 执行器 | 模块阶段的回合线程池，`executor.episode_parallelism` 默认为 16；`plan_update` 顺序处理回合 | [executor.py#L179](../../../lerobot/src/lerobot/annotations/steerable_pipeline/executor.py#L179) |
| 帧提供器 | 缓存访问和视频解码分别加锁，并行回合在解码处仍需排队 | [frames.py#L298](../../../lerobot/src/lerobot/annotations/steerable_pipeline/frames.py#L298) |
| VLM 客户端 | 每批请求各有一个线程池，`client_concurrency` 默认为 16 | [vlm_client.py#L259](../../../lerobot/src/lerobot/annotations/steerable_pipeline/vlm_client.py#L259) |
| 客户端配置 | 服务启动就绪等待和单次请求超时各默认为 600 秒；创建连接客户端时传入 `request_max_retries=2` | [config.py#L164](../../../lerobot/src/lerobot/annotations/steerable_pipeline/config.py#L164)，[vlm_client.py#L278](../../../lerobot/src/lerobot/annotations/steerable_pipeline/vlm_client.py#L278) |
| 多端点请求分配 | 按请求轮流选择端点，锁只保护端点选择和计数器递增。请求在锁外执行，即使完成顺序不同，仍按提交顺序读取结果，保持图像与回答的对应关系 | [vlm_client.py#L310](../../../lerobot/src/lerobot/annotations/steerable_pipeline/vlm_client.py#L310) |

> [!NOTE] 两级并发的作用范围
> 多个回合同时进入 VQA 阶段时，每个回合都可提交一批请求，因此客户端的总并发数可能超过 16。增加回合线程数也可能延长解码等待时间。定位吞吐瓶颈时，应分别检查视频解码等待时间、模型服务的排队时间以及每次请求携带的图像数。

### 3.2 回合暂存与写入校验

回合暂存由 `EpisodeStaging` 管理。例如，回合 7 默认使用目录 `.annotate_staging/episode_000007/`，其中 `plan.jsonl`、`interjections.jsonl` 和 `vqa.jsonl` 分别保存计划、插话和问答。每份文件先写入同目录的临时文件，再单独替换目标文件（[staging.py#L45](../../../lerobot/src/lerobot/annotations/steerable_pipeline/staging.py#L45)）。

> [!WARNING] 复用暂存目录时的旧记录
> `read_all()` 按上述三个文件名逐一读取，缺失的文件按空列表处理。禁用某个模块只会跳过该模块的生成步骤，目录中已有的同名文件仍会参与本次校验和写入。更换模型、提示模板或模块组合时，应为新任务使用独立的暂存目录。

暂存校验器 `StagingValidator` 按回合核对样式与存储列的对应关系、相机归属、事件时间、插话与语音的配对关系、插话同刻的计划以及问答 JSON 的结构。每个 `(时间,相机,角色)` 组合只能有一条 VQA 记录，以便按帧和相机唯一确定问题与答案（[validator.py#L129](../../../lerobot/src/lerobot/annotations/steerable_pipeline/validator.py#L129)）。

> [!WARNING] 计划缺失与语音结构错误
> 记忆的发布时间偏离子任务边界会触发警告，插话时刻缺少计划则触发错误。因此，设置 `emit_plan=False` 并保留中途插话会导致校验失败。`skip_validation` 仅允许流水线越过校验报告中的阻断条件，写入器仍会核验语音结构（[writer.py#L152](../../../lerobot/src/lerobot/annotations/steerable_pipeline/writer.py#L152)）。

### 3.3 分片替换与元数据同步

写入器按所选回合的 `data_path` 分组，逐个读入完整的 Parquet 分片。重建时移除旧语言列和旧 `tools` 列，默认还移除 `subtask_index`，再根据暂存记录逐帧生成两列语言数据。每个文件按回合组织行组，写完后单独替换原文件（[writer.py#L215](../../../lerobot/src/lerobot/annotations/steerable_pipeline/writer.py#L215)）。

> [!WARNING] 局部重跑会清空同一分片中未选回合的语言列
> 写入器只加载入选回合的暂存记录，重建某行时若找不到对应回合，就给两列各写入一个空列表。例如，回合 7、8 共用一个文件，`only_episodes` 只选择回合 7，回合 8 原有的两列标注就会被清空。要保留原有标注，须先核对受影响分片内的全部回合，按完整分片准备待写数据（[writer.py#L265](../../../lerobot/src/lerobot/annotations/steerable_pipeline/writer.py#L265)）。

执行器在全部分片替换完成后，才将语言特征和 `say` 工具定义合并到 `meta/info.json`。回合暂存、分片替换和元数据更新各自独立完成，三者没有共同的提交点。因此，在分片写入与元数据更新之间，帧表中可能已经存在元数据尚未声明的语言列（详见 [[architecture/data/storage|数据集存储]]）。

## 4. SARM 的阶段区间与时长统计

### 4.1 阶段词表与回合分配

SARM 标注工具接收视频键和预先列出的子任务名称，粗粒度词表用于稀疏标注，细粒度词表用于稠密标注。省略粗粒度词表时，工具可自动构造覆盖整个回合的 `task` 阶段；`dense-only` 模式要求提供细粒度词表。若仅训练 `single_stage`，训练处理器可直接根据回合长度生成目标（[subtask_annotation.py#L1004](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L1004)）。

显式提供稀疏词表且启用多个工作进程时，主进程轮流向各工作进程分配回合。每个工作进程各自加载模型，同一进程内的粗、细粒度标注器可以复用模型权重。主进程汇总各回合的结果后，直接改写 `meta/episodes/` 下的元数据 Parquet 文件（[subtask_annotation.py#L1085](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L1085)）。

> [!WARNING] 视频选择与模型来源
> 标注工具要求数据集中存在视频键。若指定的键无效，工具会选用第一路视频，多相机数据集应先核对实际使用的视角。加载模型和处理器时，工具直接启用对远程代码的信任，因此还应在启动工作进程前核查模型来源（[subtask_annotation.py#L283](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L283)）。

### 4.2 视频片段与回合内帧号

标注工具按回合定位共享视频文件，依据所选相机的 `from_timestamp` 和 `to_timestamp` 截取片段。视频标注器每秒采样一帧，以指定词表提示本地模型生成各阶段的名称和起止时间，再将结果解析为 `SubtaskAnnotation`（[subtask_annotation.py#L883](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L883)，[subtask_annotation.py#L394](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L394)）。

每套标注在回合元数据中占用五列，稀疏列以 `sparse_` 为前缀，稠密列以 `dense_` 为前缀。每列保存一个列表，五个列表中下标相同的元素共同描述一个阶段的名称、片段内时间区间和回合内帧号范围。为兼容旧格式，稀疏结果还会复制到无前缀的旧列（[subtask_annotation.py#L756](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L756)）。

| 列名（省略前缀） | 保存的值 | 时间或索引基准 |
|---|---|---|
| `subtask_names` | 各阶段的名称 | 对应粒度的子任务词表 |
| `subtask_start_times`、`subtask_end_times` | 每段的起止时间，单位为秒 | 截取的回合视频片段起点 |
| `subtask_start_frames`、`subtask_end_frames` | 每段的起止帧号，按 `int(片段内秒数 × 数据集 fps)` 换算 | 回合首帧；查询全局帧号时再加 `dataset_from_index` |

> [!NOTE] 视频采样率与边界精度
> 假设数据集帧率为 30 Hz，模型给出的阶段从片段内第 2 秒持续到第 5 秒，回写的局部起止帧号分别为 60 和 150。换算采用源数据集帧率，但模型每秒只观察一帧，因此即使边界以整数帧号保存，阶段切换时刻的精度仍受视频采样间隔限制。

### 4.3 全数据集的类别顺序

时长统计先在各回合内部计算阶段的相对时长，再按阶段名称求平均并归一化。比例表只保留实际出现过的名称，排列顺序沿用输入词表。训练时，`meta/temporal_proportions_*.json` 确定分类头的类别顺序，回合元数据中的起止列确定当前帧匹配的阶段区间（[subtask_annotation.py#L120](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L120)，[subtask_annotation.py#L1167](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L1167)）。

> [!WARNING] 阶段编号与检查点兼容性
> 词表顺序改变后，同一类别编号可能指向不同的子任务。复用已训练的检查点时，应将回合标注中的名称、比例表中的类别顺序与检查点的分类头逐项核对。区间端点、阶段间空隙和缺标回合对损失的影响详见 [[algorithms/reward/sarm|SARM 的窗口与目标构造]]。

## 5. 失败定位、中断恢复与发布

### 5.1 标注缺失与阶段中断

语言标注缺失时，可先核对回合暂存文件。若暂存中已有预期记录，就检查分片中的实际列与元数据声明；若缺少记录，则回查视频帧、模型回答和请求异常。SARM 直接写入回合元数据，排查时应先确认视频片段能否提取，再检查模型生成的阶段区间。

| 现象 | 触发条件与处置 | 源码 |
|---|---|---|
| 已处理全部回合，问答行数仍为零 | 帧提供器初始化失败时可回退到空提供器；视频解码失败时首次告警并返回空列表。VQA 会跳过无相机或缺图的请求，先核查可用相机与解码结果 | [frames.py#L323](../../../lerobot/src/lerobot/annotations/steerable_pipeline/frames.py#L323) |
| 回答为空或生成阶段中断 | JSON 解析失败时追加一次纠正请求，再次解析失败则该结果为 `None`。请求本身抛出的异常可经 `future.result()` 传回执行器并中断阶段 | [vlm_client.py#L162](../../../lerobot/src/lerobot/annotations/steerable_pipeline/vlm_client.py#L162) |
| 语言列已写入，元数据缺少相应定义 | 读取 `info.json` 失败会使元数据更新提前返回。恢复时逐一核查回合暂存、各分片的实际列和 `info.json` 中的语言特征与工具定义 | [executor.py#L132](../../../lerobot/src/lerobot/annotations/steerable_pipeline/executor.py#L132) |
| SARM 缺少阶段区间 | 片段提取阶段会拒绝过小的视频片段；模型生成失败则在循环内重试。分别核查截取、生成和解析结果 | [subtask_annotation.py#L354](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L354) |

### 5.2 SARM 的续跑范围与回合索引

SARM 续跑时，`skip-existing` 依据已有稀疏标注过滤回合，稠密结果字典则从空开始构建。若稀疏标注已经完成而稠密标注中途停止，直接跳过已有回合会遗漏尚缺的稠密区间。若只补一部分回合，重写的稠密时长比例表还可能只反映本次处理的子集（[subtask_annotation.py#L1059](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L1059)）。

恢复时应分别核查稀疏列和稠密列覆盖的回合，以及参与两套时长统计的回合集合。回写元数据时，主进程通过 `file_df.at[ep_idx,...]` 按索引标签定位回合。若回合元数据分布在多个分片中，还须逐个文件确认表内索引标签与全局回合号一致。

### 5.3 本地写入与远端发布

语言标注始终写回入口解析出的本地目录。`new_repo_id` 只指定上传目的地，需要隔离原始数据时应先准备可写副本。上传时优先使用 `new_repo_id`，排除默认暂存路径，重建数据卡，再按元数据版本处理标签。若自定义暂存目录位于上传根目录内，发布前须核对排除规则（[lerobot_annotate.py#L152](../../../lerobot/src/lerobot/scripts/lerobot_annotate.py#L152)）。

远端语言标注作业要求提供 `repo_id`。提交时会剔除本机 `root` 等参数，作业启动后再以本地模式调用标注入口，在远端工作目录内生成并写回数据。若关闭上传，作业结束时标注结果会随工作目录一同清除（[jobs/annotate.py#L92](../../../lerobot/src/lerobot/jobs/annotate.py#L92)）。

> [!WARNING] SARM 的实际上传目标
> SARM 标注工具在打印发布信息时使用 `output_repo_id`，实际上传调用则使用数据集对象的 `self.repo_id`。若需将标注结果另存到其他仓库，发布前应核对数据集对象指向的仓库，以免将结果写回原仓库（[subtask_annotation.py#L1198](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L1198)，[lerobot_dataset.py#L724](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L724)）。
