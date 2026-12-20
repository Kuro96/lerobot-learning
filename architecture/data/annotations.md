# 标注架构：语言事件与奖励阶段怎样落到同一条演示
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/data/language|下一章：消息与模板]]

把同一条“抓住积木，放入盒中”的演示交给两个标注入口，都会看到 `subtask` 一词。训练语言策略时，问题是“此刻该读哪条指令，是否有人插话”；训练阶段奖励时，问题是“局部帧号属于哪一段，在这一段里走了多远”。这两个问题需要不同的键、时间单位和写入粒度。

| 入口 | 由谁决定时间 | 持久化位置 | 下游解释 |
|---|---|---|---|
| [lerobot-annotate](../../../lerobot/src/lerobot/scripts/lerobot_annotate.py#L73) | 源帧时间戳、子任务边界、问答采样点 | `data/` 分片内 `language_persistent`、`language_events`，并更新 `meta/info.json` | 按时间、角色、样式和相机渲染消息 |
| [SARM 子任务标注工具](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L953) | 视频片段内的起止时间，经源帧率转局部帧号 | `meta/episodes/` 的列表列及 `meta/temporal_proportions_*.json` | 按阶段词表生成分类和回归目标 |
| [lerobot-score](../../../lerobot/src/lerobot/scripts/lerobot_score.py#L117) | 模型专用窗口或前缀 | `scores/<名称>.parquet` | 回看曲线或给策略样本加权 |

三种产物可并存。`language_persistent` 中一条 `style=subtask` 的自然语言还没有给出 SARM 需要的全局阶段编号和时间比例；SARM 的预测阶段列则是对这些类别的估计。第三条路径详见 [[architecture/training/rewards|奖励模型与评分表]]。

## 语言标注：先按回合生成，再按文件重写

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

[主入口](../../../lerobot/src/lerobot/scripts/lerobot_annotate.py#L65)优先使用 `root`，只有 `repo_id` 时取下载快照路径；写回发生在解析出的本地目录。`new_repo_id` 是上传目的地，设置它不会另建本地工作副本。需要隔离原始数据时，建议从可写副本开始。入口创建一份 VLM 客户端和一份帧提供器，由三个生成模块共享。[Executor.run](../../../lerobot/src/lerobot/annotations/steerable_pipeline/executor.py#L92)持有阶段顺序、校验和最终写入权。

### 回合时间、文件时间和模型时间

[读取器](../../../lerobot/src/lerobot/annotations/steerable_pipeline/reader.py#L133)扫描 `data/` 下的 Parquet 文件，在**单文件内按连续的 `episode_index`** 切段。每个 `EpisodeRecord` 保存源文件、行偏移、行数、帧号、源时间戳和首行任务索引查出的任务。任务表来自 `meta/tasks.parquet`。这条路径依赖回合在源文件内连续：如果自制数据把同一回合拆到多个文件，读取器会产生多条记录，而暂存路径只按回合号区分。

[帧提供器](../../../lerobot/src/lerobot/annotations/steerable_pipeline/frames.py#L158)从视频键中排除深度通道，默认使用第一路可用视频。请求先吸附到最近的源时间戳，缓存键为 `(episode_index, camera_key, round(timestamp,6))`。实际[解码时间](../../../lerobot/src/lerobot/annotations/steerable_pipeline/frames.py#L298)还要加 `videos/<camera>/from_timestamp`，因为同一个视频文件可能串接多个回合。缓存访问和解码各有锁，增加回合线程数仍会在解码处排队。

例如视频文件里的回合从 72 秒开始，VLM 在第二个 30 秒窗口里返回局部起点 2.01 秒。先加窗口偏移得回合内 32.01 秒。假设最近的源帧时间戳为 32.00 秒，那么事件键用 32.00，读取该帧时对应文件内 104.00 秒。把文件时间写进事件列会找不到对应帧；照着理论帧率重算浮点时间也可能错过精确匹配。

### 三种生成任务的依赖关系

**计划与记忆。** [计划模块](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L100)先解析任务。默认 `if_short` 对空描述、少于 3 个空白分词或占位文本尝试从视频推导任务，失败回用原文。改写变体以 `task_aug` 落在首帧。这一替代描述属于计划模块；其他模块仍能直接读到 `record.episode_task`。中文短句若没有空格，也会触发[分词数判断](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L213)。

默认以每秒 2 帧、每次最多 60 帧建立[带时间标签的拼图](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L338)。按 `round(时长 × 采样率)+1` 估计超出预算时，切成固定窗口；模型先描述所见，再预测片段。各窗口以零为起点，[合并时加回窗口起点](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L628)。随后限幅、排序，将冲突的起点移到下一个空闲帧；已到末尾仍冲突就丢弃尾段。[拼接](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L641)把第一段拉到首帧，每段结束设为下一段起点，最后一段延伸到回合末尾。

最终每段只存一条 `subtask` 起点记录。`plan` 是从该边界起尚待执行的子任务编号列表；`memory` 从第二段开始，根据上一版记忆、刚完成的子任务、剩余步骤生成。[两者的生成函数](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L777)揭示了一个重要差别：计划由已有片段确定性枚举，记忆需要再次询问模型。

**插话与语音。** [插话模块](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/interjections_and_speech.py#L62)可在首帧生成开场语音，再从计划暂存文件重建片段。中途插话只从后续子任务起点中抽取，默认排除前 2 秒，至多 3 次。随机源含种子和回合号。默认跨边界的 2 秒窗口取 4 帧，结合上一段和即将开始的动作，生成用户请求与助手语音。两条文本齐备才成对写入。这样可以利用已发生的后续行为合成指令；评估真正在线响应时要区分这种离线标注条件。

[`plan_update`](../../../lerobot/src/lerobot/annotations/steerable_pipeline/executor.py#L228)顺序遍历带插话的回合，将时刻和文本交还计划模块。[更新函数](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/plan_subtasks_memory.py#L415)遇到已有计划的时间戳会跳过。由于插话通常就落在已发计划的边界，这一步常常只核对覆盖；即便需要补发，当前 `_generate_plan` 仍按起点筛选剩余动作，插话文字本身不改变列表。阶段摘要中的 `processed` 统计被调用的回合。

**逐相机问答。** [VQA](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/general_vqa.py#L104)按默认 1 Hz、每次 `K=1` 找最近源帧；增加 `K` 时扩展到后续连续帧并去重。每个锚点抽一种问题类型，再遍历相机；`restrict_to_default_camera` 可收窄范围。每个有效帧和相机形成一对 `user` 问题与 `assistant` JSON 答案。框和点按[坐标转换](../../../lerobot/src/lerobot/annotations/steerable_pipeline/modules/general_vqa.py#L244)除以默认 1000 网格尺寸，或按图像宽高分别归一化，裁到 $[0,1]$ 并保留四位小数。若模型回答的是像素却按 1000 网格解释，框在单一相机上便会系统性偏移。

模块的研究背景可沿[仓库标注文档](../../../lerobot/docs/source/annotation_pipeline.mdx#L305)回查：[Hi Robot](https://arxiv.org/abs/2502.19417) 对应子任务与人机交互，[MEM](https://arxiv.org/abs/2603.03596) 对应记忆摘要，[ECoT](https://arxiv.org/abs/2407.08693) 对应视觉定位。这些思路在本地主要体现为[提示模板](../../../lerobot/src/lerobot/annotations/steerable_pipeline/prompts/__init__.py#L31)、时间选择与结构化输出。

### 并发、降级与暂存

[模块阶段](../../../lerobot/src/lerobot/annotations/steerable_pipeline/executor.py#L179)在回合间使用线程池，同一阶段完成后才进入下一阶段。`executor.episode_parallelism` 默认 16。[VLM 客户端](../../../lerobot/src/lerobot/annotations/steerable_pipeline/vlm_client.py#L259)使用 OpenAI 兼容接口，可以复用或自动启动服务；多端点按请求轮转。`client_concurrency` 默认 16，作用于一次批请求内部的线程池。多个并行回合各自提交一批 VQA 请求时，总并发可能超过 16。判断瓶颈要分开看视频解码等待、服务排队和单请求的图像数。

[客户端配置](../../../lerobot/src/lerobot/annotations/steerable_pipeline/config.py#L164)把服务启动就绪等待和单请求超时分开，默认各 600 秒。客户端的 `request_max_retries=2` 在[创建连接客户端](../../../lerobot/src/lerobot/annotations/steerable_pipeline/vlm_client.py#L278)时传入。多端点时，[轮转锁](../../../lerobot/src/lerobot/annotations/steerable_pipeline/vlm_client.py#L310)只保护选端点和计数器递增，请求在锁外执行。即使后提交的请求先完成，返回列表仍按提交顺序读取结果，便于保持图像和回答的配对。

失败在不同层有不同后果：

- [JSON 解析失败](../../../lerobot/src/lerobot/annotations/steerable_pipeline/vlm_client.py#L162)会追加一次纠正请求；再失败则该结果为 `None`。请求本身抛出的异常可沿 `future.result()` 传回执行器。返回空候选与阶段中断需要分别排查。
- 帧提供器初始化失败可退到空提供器；[视频解码失败](../../../lerobot/src/lerobot/annotations/steerable_pipeline/frames.py#L323)首次告警后返回空列表。VQA 遇到没有相机或缺图的请求会跳过。即使阶段处理了所有回合，问答行数仍可能为零。
- [EpisodeStaging](../../../lerobot/src/lerobot/annotations/steerable_pipeline/staging.py#L45)默认在 `.annotate_staging/episode_000007/` 这类目录存 `plan.jsonl`、`interjections.jsonl`、`vqa.jsonl`。每份文件经同目录临时文件替换。缺文件读为空列表；`read_all()` 读取全部三个名字。禁用模块只会跳过执行，复用已有暂存目录时旧文件仍可能进入本次校验和写入。换模型、提示或模块组合时，建议使用独立暂存目录。

## 校验之后，哪部分会被覆盖

[StagingValidator](../../../lerobot/src/lerobot/annotations/steerable_pipeline/validator.py#L129)核对样式路由、相机归属、事件时间、插话和语音配对、同刻计划、问答 JSON 形状。`(时间,相机,角色)` 下的 VQA 必须唯一。插话缺少同刻计划是错误，记忆偏离子任务边界是警告。因此 `emit_plan=False` 同时保留中途插话会触发错误。`skip_validation` 仅越过报告的阻断条件，写入器仍会[核验语音结构](../../../lerobot/src/lerobot/annotations/steerable_pipeline/writer.py#L152)。

| 存储列 | 每帧实际持有的行 | 时间语义 |
|---|---|---|
| `language_persistent` | 同一回合完整且已排序的 `subtask`、`plan`、`memory`、`task_aug` 等列表 | 每个元素带 `timestamp`；`active_at` 找不晚于当前时刻的最新匹配项 |
| `language_events` | 当前帧的 `interjection`、`vqa`、语音等 | 暂存时用时间精确分桶，落盘去掉元素内时间戳，所在帧就是发生时刻 |

[语言类型定义](../../../lerobot/src/lerobot/datasets/language.py#L26)还允许持续样式 `motion` 和事件样式 `trace`。`vqa` 与 `trace` 绑定相机，其他现有样式的相机为空。语音以 `role=assistant`、空 `style` 和 `content`、`say(text=...)` 工具调用保存。写入器按样式、角色、相机排序同帧事件，因此取问答时要按字段匹配，不能假定列表第一条是用户问题。

读训练样本时，[RenderTrainingMessagesStep](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L87)根据时间、样本索引和配方渲染，必要时回退到任务级监督。[`emitted_at`](../../../lerobot/src/lerobot/datasets/language_render.py#L83)对持续行有 0.1 秒容差，事件行直接从当前帧匹配。由于每帧都带完整持续列表，若把列表原样送进当前动作预测，就可能暴露未来子任务。如何选择上下文和监督目标见 [[architecture/data/language|语言训练与渲染]]。

**局部重跑的覆盖范围是整个分片。** [写入器](../../../lerobot/src/lerobot/annotations/steerable_pipeline/writer.py#L215)按所选记录的 `data_path` 读整张表，只为入选回合加载暂存；重建每行时，查不到回合就[写两个空列表](../../../lerobot/src/lerobot/annotations/steerable_pipeline/writer.py#L265)。例如回合 7、8 共用文件，`only_episodes` 只选 7，回合 8 原有的两列会被清空。旧语言列、旧 `tools` 列及默认的 `subtask_index` 也会在重建时移除。要保留已有标注，应先核对物理分片中全部回合，按完整分片准备待写数据。

每个文件按回合生成行组并单独替换；全部写完才[合并语言特征与 `say` 工具定义](../../../lerobot/src/lerobot/annotations/steerable_pipeline/executor.py#L132)。读取 `info.json` 失败时会提前返回，已写分片可能与元数据不一致。中断恢复时要同时查暂存、各分片实际列和 `info.json`，三者没有共同提交点。分片和元数据关系见 [[architecture/data/storage|数据集存储]]。

[远端任务](../../../lerobot/src/lerobot/jobs/annotate.py#L92)将本机 `root` 等参数剔除，要求 `repo_id`，在作业内用本地模式再次调用入口。若关闭上传，作业结束时结果随工作目录消失。[语言标注上传](../../../lerobot/src/lerobot/scripts/lerobot_annotate.py#L152)优先选 `new_repo_id`，排除默认暂存路径，重建数据卡，再按元数据版本处理标签。自定义暂存目录若放在上传根内，应核对排除规则。

## SARM 标注：回合内区间和全数据集词表

[独立工具](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L1004)要求视频键；传入无效键时会选第一路视频。它接收预先列出的粗、细子任务名称。不给粗列表时可以自动构造覆盖回合的 `task`，`dense-only` 模式需要细列表。若只训练 `single_stage`，训练处理器已能直接用回合长度生成目标。

1. [按回合找视频片段](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L883)，用相机的 `from_timestamp` 与 `to_timestamp` 从共享文件截取。[视频标注器](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L394)以每秒一帧提供片段，用指定词表提示本地模型生成起止时间和名称；解析为 `SubtaskAnnotation`，生成失败时在循环内重试，提取阶段还会[拒绝过小的片段](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L354)。模型和处理器加载处[直接开启远程代码信任](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L283)，应事先核对模型来源。
2. [回写函数](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L756)按 `sparse_` 或 `dense_` 前缀写五列：`subtask_names`、`subtask_start_times`、`subtask_end_times`、`subtask_start_frames`、`subtask_end_frames`。后两者为 `int(片段内秒数 × 数据集 fps)`。如 30 Hz 下从 2 秒到 5 秒，写局部帧 60 和 150；查全局帧时再加 `dataset_from_index`。按秒取样并不会得到帧级边界精度。稀疏结果还复制到无前缀旧列。
3. [时长统计](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L120)先算各回合内部的相对时长，再按名称平均和归一化，依给定顺序保留实际出现的名称。[保存的 JSON](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L1167)决定训练头的类别顺序；回合列决定每次匹配的段起止。若换了词表顺序，应将回合标注、比例表与已训练检查点一起核对。

这个工具与语言流水线的恢复策略不同。`skip-existing` [依据稀疏标注过滤回合](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L1059)，稠密结果字典从空开始。若稀疏已完成而稠密中断，直接跳过已有回合会漏掉稠密缺口；仅补一部分稠密回合还可能使重写的比例表只反映本次子集。应分别检查两套列的覆盖与参与比例统计的回合集合。

显式提供稀疏列表且有多个工作进程时，[主进程轮流分配回合](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L1085)，工作进程各自加载模型，同一进程的粗细标注器可复用权重。主进程汇总后直接改写元数据 Parquet。写入用 `file_df.at[ep_idx,...]`，多分片时应检查文件内索引标签是否与全局回合号一致。发布前尤其要看[实际调用](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L1198)：`output_repo_id` 参与打印，上传调用使用[数据集对象的 `self.repo_id`](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L724)。需要另存仓库时应先确认对象指向的目标。

从写入后的回合列继续追踪，可以在 [[algorithms/reward/sarm|SARM 的窗口与目标构造]] 看到区间端点、空隙、缺标回合如何影响损失；从事件列继续追踪，则进入 [[architecture/core/processors|处理器管线]]。
