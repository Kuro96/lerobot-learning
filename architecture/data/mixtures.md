# 多源训练数据：数据集合并、回合划分与消息配方

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/data/index|数据与标注卷]] · [[architecture/data/streaming|上一章：流式训练]] · [[architecture/data/annotations|下一章：标注]]

在 LeRobot 0.7.2 中，多个来源的示范可通过 `merge_datasets` 合并为一份 v3 数据集，训练启动时再由 `make_train_eval_datasets` 按回合划分训练集与验证集。采样器从可用回合中选择锚点，预处理器依据 `TrainingRecipe` 将当前帧的任务与标注组织成消息。启用样本加权后，`SampleWeighter` 为批次中的每个样本提供权重，调节其对训练损失的贡献。

## 1. 数据来源与样本身份

数据集可以在磁盘上合并，也可以在运行时通过同一个下标访问多个子集。物理合并为帧、回合和任务分配全局编号，并将新的媒体地址写入目标目录。运行时拼接则保留各子集的编号，由外层视图区分来源。两种方式决定了后续划分、关联标注与查询分数时应使用的索引。

| 操作 | 输入 | 输出及持久性 | 决定的量 |
|---|---|---|---|
| `merge_datasets` | 若干标准布局目录 | 新目录、重编号的全局行与媒体地址 | 可用的数据全集 |
| `MultiLeRobotDataset` | 若干子集读取器 | 拼接的视图和来源编号 | 外层下标对应哪个来源 |
| `make_train_eval_datasets` | 一个训练数据源、episode 范围、划分比例 | 训练与验证视图 | 哪些轨迹可以被取到 |
| `EpisodeAwareSampler` 或流式池 | 可用轨迹 | 一串锚点 | 哪些帧以什么次序曝光 |
| `TrainingRecipe.blend` | 当前帧、标注与任务 | 消息、流、监督位置 | 同一帧生成哪一种训练输入 |
| `SampleWeighter` | 已组成批次的逐帧索引及分数 | `[B]` 权重 | 每项损失的贡献 |

运行时，`MultiLeRobotDataset` 取各子集特征键的交集并汇总统计量。每个子集仍持有自己的 `index`、`episode_index`、`task_index` 和统计量。外层视图为返回的样本增加 `dataset_index`，跨数据集关联标注时须用它与子集内的编号共同定位记录（[multi_dataset.py#L60](../../../lerobot/src/lerobot/datasets/multi_dataset.py#L60)，[multi_dataset.py#L213](../../../lerobot/src/lerobot/datasets/multi_dataset.py#L213)）。

设子集 A、B 的长度分别为 $N_A,N_B$。若从外层下标中均匀抽样，抽到 B 的概率为 $N_B/(N_A+N_B)$。例如，A 有 9000 帧抓取示范，B 有 1000 帧放置示范，放置样本只占 10%。要使放置样本占一半，可以先按来源抽样，再从选定的来源取帧，也可以预先构造符合这一比例的训练子集。

对已经选中的帧，若希望七成用于动作训练，其余用于子任务预测，可在消息配方中设置两个分支的相对权重。模板的 `weight` 只参与分支选择，因而不改变上述来源比例。若还希望降低任务进度倒退时对应样本对参数更新的影响，则需在计算损失时降低这些样本的权重（详见 [[algorithms/training/sampling|一帧对梯度的贡献]]）。

> [!WARNING] 标准训练入口对多数据集的限制
> `make_dataset` 的多仓库分支在构造 `MultiLeRobotDataset(...)` 前即抛出 `NotImplementedError`，RA-BC 工厂也显式拒绝该包装器。同构来源可先物理合并，再通过标准的单数据集入口训练。若示范来自不同机器人，须先对齐关节顺序、动作含义、时间尺度与相机视角（详见 [[architecture/core/features|特征与形状]]；[factory.py#L205](../../../lerobot/src/lerobot/datasets/factory.py#L205)，[sample_weighting.py#L164](../../../lerobot/src/lerobot/utils/sample_weighting.py#L164)）。

## 2. 物理合并的执行顺序与索引映射

### 2.1 输入目录与兼容性检查

物理合并以目录为单位。`merge_datasets` 只从各输入对象提取 `repo_id` 与 `root`，再由 `aggregate_datasets` 重新打开相应目录的元数据。合并完成后，新建的读取器沿用首个来源的图像变换、时间窗与容差。这些选项只在读取时生效，合并器写入帧数据时不应用这些变换（[dataset_tools.py#L307](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L307)，[aggregate.py#L415](../../../lerobot/src/lerobot/datasets/aggregate.py#L415)）。

> [!NOTE] 回合筛选与合并范围
> 若用 `episodes=[2,5]` 构造读取视图，再将它传给 `merge_datasets`，合并器仍会读取该目录的全部回合。若只需要编号为 2 和 5 的回合，应先用 `split_dataset` 将这两条轨迹写入独立目录，再以该目录作为合并来源。

元数据检查要求各来源的 `fps` 和 `robot_type` 相同。比较特征时，合并器先统一新旧布局与深度标记，再核对 `shape`、数据类型等属性，忽略单独记录的编码器字段和冗余的视频几何信息（[aggregate.py#L155](../../../lerobot/src/lerobot/datasets/aggregate.py#L155)，[feature_utils.py#L170](../../../lerobot/src/lerobot/datasets/feature_utils.py#L170)）。

> [!WARNING] 元数据检查之外的物理单位与码流兼容性
> 若两个来源的同名动作分别以弧度和角度表示，且特征描述均省略了单位，合并器仍可能判定这两个特征兼容。合并前应从两份示范中选取机器人处于同一姿态的帧，按关节名称逐项核对动作数值，确认两侧使用的物理尺度一致。
>
> 汇总编码器配置时，合并器逐字段保留一致的值，将有分歧的字段置空，`video.extra_options` 用空字典，视频后端记为 `pyav`。将两份 MP4 拼入同一文件时，还须检查宽、高、帧率、编解码器与像素格式，因此通过元数据检查后仍可能拼接失败（[aggregate.py#L109](../../../lerobot/src/lerobot/datasets/aggregate.py#L109)，[aggregate.py#L576](../../../lerobot/src/lerobot/datasets/aggregate.py#L576)）。

### 2.2 帧、回合与任务的重新编号

合并器先按首次出现的顺序为所有来源的唯一任务文本编号，再逐个处理来源。每个来源都依次写入视频、帧表和回合表（episode 表）。在回合表写完之前，累计帧数和回合数保持不变，因而帧表与回合表可以使用同一组起始偏移量。图中两条路径分别表示回合表所依赖的视频与帧表映射（[aggregate.py#L438](../../../lerobot/src/lerobot/datasets/aggregate.py#L438)）。

```mermaid
flowchart TD
    A[各源元数据] --> B[兼容性检查与统一任务表]
    B --> C[选择下一个源]
    C --> D[逐相机复制或拼接 MP4]
    C --> E[重写帧表编号与任务列]
    D --> F[视频文件映射和片内时间偏移]
    E --> G[帧表文件映射]
    F --> H[更新 episode 行和索引统计]
    G --> H
    H --> I[推进总帧数和总轨迹数]
    I -->|还有来源| C
    I -->|完成| J[写任务表 总量 统计]
```

例如，目标目录已写入 A 的 2 条轨迹，共 150 帧。A 的任务表为 `抓取→0`、`移到托盘→1`，B 的任务表为 `移到托盘→0`、`放置→1`。合并后的任务表为 `抓取→0`、`移到托盘→1`、`放置→2`。B 中编号为 1 的回合覆盖行区间 `[40,100)`，其中全局行 52 的 `task_index=1`。该帧及其所属回合的字段按下表更新：

| 字段 | 原值 | 新值与理由 |
|---|---|---|
| `episode_index` | 1 | $1+2=3$ |
| `index` | 52 | $52+150=202$ |
| `frame_index` | 12 | 12，仍在同一条演示内 |
| `dataset_from_index, dataset_to_index` | `[40,100)` | `[190,250)` |
| `task_index` | 1 | 按原表取出“放置”，再按目标表查得 2 |

帧表更新函数 `update_data_df` 对回合编号和全局行号直接加偏移量，对任务编号则先查出原文，再查目标任务表。若把 A 的任务数统一加到 B 的任务编号上，B 的“移到托盘”会被误标为任务 2，即“放置”。按文本查表也会使措辞不同的同义指令保留各自的编号，若希望将它们划入同组，应在划分回合前统一文本（[aggregate.py#L191](../../../lerobot/src/lerobot/datasets/aggregate.py#L191)）。

> [!WARNING] 按回合改写任务会覆盖回合内的指令变化
> `modify_tasks` 按优先级依次查找该回合的指定值、原 `tasks[0]` 的替换值、统一默认值和原首项。选定一个任务后，函数会重写该回合所有帧的 `task_index`。即使只替换一个词，多条指令也会合为一条。若需保留回合内的指令变化，应先逐帧核查原任务编号，再按每帧的任务关联转换文本（[dataset_tools.py#L1713](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1713)，[dataset_tools.py#L1750](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1750)）。

### 2.3 帧表文件与视频时间的独立映射

回合表分别记录帧表和各相机视频的地址。帧表写入时按回合划分行组，并在 `src_to_dst` 中记录各源文件实际写入的目标 `(chunk,file)`，供回合表更新寻址字段。若输入本身已合并过，多个源文件可能对应不同的目标文件，仅保留本轮最后一个文件号就会丢失先前回合的地址（[aggregate.py#L651](../../../lerobot/src/lerobot/datasets/aggregate.py#L651)，[test_aggregate.py#L888](../../../lerobot/tests/datasets/test_aggregate.py#L888)）。

视频还需将每个回合的起止时刻换算到目标文件的时间轴上。合并器为各相机的每个目标文件单独累计时长，按相机与源文件记录 `src_to_offset`。更新回合表时，合并器逐行查找原文件号，将对应的时间偏移量加到区间的两个端点。前置相机（front）与腕部相机（wrist）各自计算偏移量（[aggregate.py#L536](../../../lerobot/src/lerobot/datasets/aggregate.py#L536)，[aggregate.py#L284](../../../lerobot/src/lerobot/datasets/aggregate.py#L284)）。

例如，A 在目标 front 文件中已占 5 秒，B 的 front 文件 0 中某条轨迹占 `[1.3333,3.3333)` 秒。将文件 0 追加到 A 之后，该轨迹的区间变为约 `[6.3333,8.3333)` 秒。若文件大小限制使 B 的 front 文件 1 改写到新文件，该源文件的偏移量便从 0 开始；继续加 5 秒会使读取器定位到错误的画面（[test_aggregate.py#L648](../../../lerobot/tests/datasets/test_aggregate.py#L648)）。

> [!NOTE] 保留源文件边界
> 若要保留视频或帧表原有的文件边界，可以分别关闭 `concatenate_videos` 或 `concatenate_data`。关闭帧表拼接后，每份帧表仍需按目标目录的全局编号改写索引，回合表也仍需记录该回合对应的目标文件地址。

### 2.4 合并后的统计量与外部索引

回合表、全局统计量与外部评分使用的索引范围不同。合并时，`update_meta_data` 随回合表更新逐回合统计量，`finalize_aggregation` 则直接汇总各来源已有的 `stats`，并将全部回合归入 `train`。核查合并结果时，需要分别确认统计量的计算依据与外部记录引用的数据版本。

| 数据范围 | 更新规则 | 核查依据 | 源码 |
|---|---|---|---|
| 逐回合统计量 | `index` 和 `episode_index` 的极值、均值与指定分位数加上偏移量，标准差与计数保持不变；`task_index` 按回合行的 `tasks` 重新查号并计算统计量 | 两项任务分别占 90 帧和 10 帧时，`tasks` 只列两个唯一文本，按两个编号计算的均值可能与按帧加权的均值不同 | [aggregate.py#L326](../../../lerobot/src/lerobot/datasets/aggregate.py#L326) |
| 全局统计量 | 动作等取值未变的列可按统计计数合并；已重编号的列仍可能沿用源坐标 | 若两组 `index` 均为 0 到 99，合并两份 `max` 得 99，目标表最大行号却是 199。实际行范围以总帧数和回合区间为准 | [aggregate.py#L834](../../../lerobot/src/lerobot/datasets/aggregate.py#L834) |
| 外部评分与视频字节索引 | 主循环写入标准数据、视频与元数据，原 `scores/` 仍按原 `repo_id` 和行号关联 | 评分读取器会核验数据集身份、总量和帧位置。应为新目录重建评分与视频字节索引，尤其是在更换文件或重新编码后 | [scores.py#L519](../../../lerobot/src/lerobot/datasets/scores.py#L519) |

## 3. 离线划分与训练时留出

离线划分通过 `split_dataset` 将指定回合写入独立目录，接受回合编号列表或划分比例，并检查组内重复与跨组交叠。按比例划分时，先将各组应得的回合数取整，把余数分给最后一个正比例组。若某组比例为正却分到 0 条，则从最大组调入一条，最后按给定的组序依次分配连续编号（[dataset_tools.py#L208](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L208)，[dataset_tools.py#L510](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L510)）。

> [!NOTE] 比例之和小于 1 时的剩余回合
> 即使各组比例之和小于 1，剩余回合仍会分给最后一个比例为正的组。例如，将 10 条轨迹按 `0.6,0.2` 划分，第一组得到 6 条，第二组除按比例分得的 2 条外，还接收剩余的 2 条，最终得到 4 条。若要排除特定轨迹，可直接列出各组保留的回合编号。

训练时的留出比例 `r` 由 `eval_split` 指定。`r=0` 时，数据工厂直接返回原数据源；比例为正时，工厂按 `episode["tasks"][0]` 对候选回合分组，空任务列表归入空字符串组。对于含 $n_g$ 条轨迹的组，工厂保留候选顺序，将末尾 $\lceil n_g r\rceil$ 条留作验证。以抓取 8 条、放置 2 条、交接 1 条且 `r=0.2` 为例，划分结果如下（[factory.py#L238](../../../lerobot/src/lerobot/datasets/factory.py#L238)）：

| 分组 | 训练条数 | 验证条数 |
|---|---:|---:|
| 抓取 | 6 | 2 |
| 放置 | 1 | 1 |
| 交接 | 0 | 1 |
| 合计 | 7 | 4 |

各组分别向上取整后，验证集占全部回合的 4/11，约为 36.4%。交接组唯一的回合归入验证集，训练集只包含抓取与放置两项任务。工厂为两个视图分别创建读取器，验证读取器关闭训练图像增强，两者仍从同一目录读取统计量（[factory.py#L279](../../../lerobot/src/lerobot/datasets/factory.py#L279)）。

> [!WARNING] 任务分组与采集顺序引入的偏差
> 若每个任务只有一条轨迹，正的留出比例会使训练集为空，工厂随即报错。多任务回合的 `tasks` 在录制时通过集合去重，首项未必对应最早发生或持续最久的任务。若操作者在采集过程中逐渐熟练，按组留出末尾回合还可能使验证集偏向更成功的示范。解释验证损失前，应核查各组的任务文本、回合数、帧数和采集顺序（[dataset_writer.py#L284](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L284)）。
>
> 手工指定的候选列表若含重复编号，按列表位置划分可能使同一回合进入两侧。划分前应先去重，划分后再核查两侧回合编号的交集。若要求归一化参数仅来自训练回合，还应先将训练集写入独立目录，核实处理器使用的统计量来源。配置层禁止流式训练与非零 `eval_split` 联用（[default.py#L114](../../../lerobot/src/lerobot/configs/default.py#L114)）。

## 4. 批次装配与消息配方

含结构化语言列的样本由 `lerobot_collate_fn` 组成批次。语言行、渲染后的消息、流和目标位置按样本顺序保留为 Python 列表，其余字段按常规方式堆叠。若某个列表字段只出现在部分样本中，组批函数会拒绝该批次，以免语言内容与观测、动作错位（标注写入语言列的过程详见 [[architecture/data/language|持续标注与逐帧事件]]；[collate.py#L28](../../../lerobot/src/lerobot/utils/collate.py#L28)）。

训练循环取出批次后，将批次传入策略预处理器。消息模板在这一阶段才与各帧的标注结合，具体策略负责装配渲染步骤。例如，WALL-X 在处理器中构造 `RenderRuntimeMessagesStep` 与 `RenderTrainingMessagesStep`，分别处理运行时请求与训练样本（[lerobot_train.py#L845](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L845)，[processor_wall_x.py#L98](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L98)）。

`TrainingRecipe` 可以直接指定单个 `messages` 模板，也可以在 `blend` 下列出多个带 `weight` 的模板。各组件权重须为正，权重之和无需为 1，`blend` 禁止嵌套。每轮消息声明 `role` 与 `stream`，可选字段包括 `content`、`target`、`if_present` 和 `tool_calls_from`（[recipe.py#L121](../../../lerobot/src/lerobot/datasets/recipe.py#L121)）。

每个模板至少包含一轮由 `target` 指定的监督目标，或一项 `low_level` 流。后者允许样本在没有文本目标时仍提供动作监督。渲染器先根据当前帧的时刻与选择条件匹配标注，将匹配结果绑定到模板变量，再逐轮生成消息。持续标注与逐帧事件的时间匹配规则如下（[language_render.py#L104](../../../lerobot/src/lerobot/datasets/language_render.py#L104)）：

| 绑定表达式 | 选择规则 |
|---|---|
| `active_at` | 选择不晚于当前帧时刻的最新匹配项 |
| `nth_prev`、`nth_next` | 沿匹配的持续标注序列向前或向后移动指定项数 |
| `emitted_at` | 对持续标注使用当前时刻前后 0.1 秒的容差；对事件直接检查当前帧携带的行 |

> [!NOTE] 绑定的唯一性与可选消息
> 若同一个选择器命中多个候选项，渲染器会要求增加区分条件。例如，两台相机同时拍到杯子时，可分别指定 `camera`。若绑定为空，指向该绑定的 `if_present` 会使渲染器跳过整轮消息；对仍保留的消息，缺少绑定值的占位符会替换为空串（[language_render.py#L518](../../../lerobot/src/lerobot/datasets/language_render.py#L518)，[recipe.py#L276](../../../lerobot/src/lerobot/datasets/recipe.py#L276)）。

监督位置由渲染后保留的消息顺序决定。假设模板依次包含任务、上一条记忆、刚结束的子任务与当前记忆目标。若上一条记忆为空，该轮被跳过，`target_message_indices` 中最后一项目标的下标就从 3 变为 2。这里的 2 是消息下标，下游还需将该消息映射到相应的 token 区间，才能确定参与文本损失的 token。

## 5. 视觉问答的路由优先级与分支权重

### 5.1 可用标注决定视觉问答的覆盖率

以多视角问答配方为例，高层子任务、低层执行、记忆更新与插话回应四个普通分支的权重依次为 0.25、0.40、0.10 和 0.10。另有两条 `route: vqa` 路由，front 与 wrist 的权重各为 0.075。`render_sample` 优先尝试所有视觉问答（VQA）路由，逐一解析绑定、展开消息，只保留能产生目标消息或低层流的组件（[subtask_mem_vqa_speech.yaml#L4](../../../lerobot/src/lerobot/configs/recipes/subtask_mem_vqa_speech.yaml#L4)，[language_render.py#L228](../../../lerobot/src/lerobot/datasets/language_render.py#L228)）。

该配方为 VQA 的助手回答设置了 `if_present: vqa`，缺少回答的视角无法提供文本目标。若只有一个视角能回答，渲染器直接采用该视角；若两个视角都能回答，则按相对权重选择，各占一半的选择区间。仅当两者均不可用时，渲染器才从未声明 `route` 的普通分支中选择。普通分支的总权重为 0.85，低层执行占 $0.40/0.85=8/17$，约为 47.1%（[language_render.py#L265](../../../lerobot/src/lerobot/datasets/language_render.py#L265)）。

设 10000 个锚点中，300 个仅 front 能回答，100 个仅 wrist 能回答，另有 100 个两者都能回答。实际进入 VQA 的锚点共 500 个，占 5%。按散列值均匀分布估算，front 约分到 350 个，wrist 约分到 150 个。剩余 9500 个锚点进入普通分支，其中低层执行约分到 $9500\times 8/17\approx4471$ 个。

> [!NOTE] 路由权重与视觉问答样本数
> 同时将两条 VQA 路由的权重翻倍，只有一个视角可用时仍直接采用该视角，两个视角都可用时仍各占一半。整条轨迹若缺少有效回答，就会全部进入普通分支。要提高 VQA 在训练样本中的占比，可以扩大有效问答标注的覆盖范围，或在采样阶段提高这类帧被选为锚点的概率。

### 5.2 全局帧索引与分支选择的可复现性

批量渲染使用样本的全局 `index` 作为 `sample_idx`。对于普通分支，渲染器将 `str(sample_idx)` 转成字节，计算 8 字节的 BLAKE2b 摘要，再将摘要按大端序解释为整数，除以 $2^{64}$ 得到 $u$。渲染器按声明顺序累加各组件的权重，选择第一个累计权重大于 $u\sum_j w_j$ 的组件。

多视角问答以 `vqa:<sample_idx>` 作为散列输入，任务改写则使用 `task_aug:<sample_idx>`，并将摘要对应的整数对候选数取余。训练轮次、打乱顺序的随机种子与 worker 编号均不参与计算。以 `subtask.yaml` 为例，高层分支在前，权重为 0.30，低层分支权重为 0.70。若以下四帧都有有效子任务，分配结果如下（[language_render.py#L343](../../../lerobot/src/lerobot/datasets/language_render.py#L343)，[subtask.yaml#L4](../../../lerobot/src/lerobot/configs/recipes/subtask.yaml#L4)）：

| `index` | 8 字节摘要的十六进制表示 | $u$ 约值 | 分支 |
|---:|---|---:|---|
| 0 | `842b7d9d43cddf75` | 0.516 | 低层 |
| 1 | `f6fc42039fba3776` | 0.965 | 低层 |
| 2 | `1bf41ef6fd6f6f6c` | 0.109 | 高层 |
| 3 | `9e251905a6d98e01` | 0.618 | 低层 |

在这个示例中，即使将四行打乱十遍，仍只有行 2 进入高层分支。按回合筛选视图会保留原有的全局 `index`，同一帧在各轮训练中的分支选择因而保持一致。若将这些帧物理合并到另一份数据集，重新编号会改变散列输入，同一帧可能进入另一分支。比较配方时，应同时固定数据版本、组件顺序与回合划分。

## 6. 有效样本过滤与运行时边界

### 6.1 低层任务回退与批次同步过滤

VQA 在选择视角前逐一检查消息能否渲染，普通分支则在选定一个模板后才检查。若选中记忆模板而当前帧缺少 `current_memory`，单帧渲染器会返回 `None`，不再从其余分支中抽取。批量训练渲染器随后尝试用非空 `task` 生成一条低层用户消息，此时目标消息列表为空。仍无监督的样本会被排除，整批都无可用样本时则报错（[language_render.py#L413](../../../lerobot/src/lerobot/datasets/language_render.py#L413)，[render_messages_processor.py#L164](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L164)）。

以一批 4 个样本为例，位置 0 有问答，位置 1 缺少记忆但有任务，位置 2 同时缺少记忆与任务，位置 3 有子任务。渲染后保留的位置为 `[0,1,3]`，其中位置 1 提供低层任务输入。处理器按同一列表筛选观测、补充数据与动作，动作张量形状从 `[4,H,D]` 变为 `[3,H,D]`，批次中的 `index` 也只保留 3 个（[render_messages_processor.py#L290](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L290)）。

> [!NOTE] 评分关联与有效批大小
> 后续评分应按过滤后保留的 3 个全局索引匹配。若仍以原始批大小 4 统计有效样本，就会高估损失归约时的样本数，也会低估低层回退的占比。在本例中，回退样本有 1 个，占保留样本的三分之一，按原始批次计算则仅占四分之一。

### 6.2 联合监督与运行时请求

同一帧也可以同时提供文本与动作监督。`subtask_joint.yaml` 在一条低层序列中包含任务和可选的助手子任务目标，使动作预测可以利用同一样本中的子任务文本。配方将这种联合前缀限定在训练路径，运行时的消息内容由请求类型决定，不按训练分支权重抽取目标（[subtask_joint.yaml#L1](../../../lerobot/src/lerobot/configs/recipes/subtask_joint.yaml#L1)）。

通用运行时渲染器收到 VQA 请求时构造用户消息，收到 `next_subtask` 请求时则取首个匹配监督轮之前的消息作为前缀。部署时还需核查具体策略读取了哪些消息，以及生成的子任务通过何种接口传回动作分支（[render_messages_processor.py#L231](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L231)，[recipe.py#L216](../../../lerobot/src/lerobot/datasets/recipe.py#L216)）。

> [!NOTE] 微调与断点续训的处理器来源
> 使用配方微调时，训练脚本按当前生效的配置重建处理器。断点续训时，应核查检查点内已经序列化的处理步骤，确认其中的消息模板、分支顺序与目标设置是否符合预期，再结合保留的全局帧索引核查实际监督分布（[lerobot_train.py#L642](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L642)）。
