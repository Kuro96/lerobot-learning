# 跨数据集合并、训练划分与消息配方
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/data/annotations|下一章：标注]]

一组演示有 9000 帧抓取，另一组有 1000 帧放置。希望一半训练样本来自放置，动作训练占七成，其余训练子任务预测，还希望进度倒退时少更新参数。三个比例需要从三个地方控制：**选哪一行、给这一行组织什么监督、这一行的损失乘多少。** LeRobot 还把“多份数据合成一个新目录”和“运行时访问若干子集”分成了两套接口。把这些操作分开，才能解释训练日志里的实际比例。

| 操作 | 输入 | 输出及持久性 | 决定的量 |
|---|---|---|---|
| `merge_datasets` | 若干标准布局目录 | 新目录、重编号的全局行与媒体地址 | 可用的数据全集 |
| `MultiLeRobotDataset` | 若干子集读取器 | 拼接的视图和来源编号 | 外层下标对应哪个来源 |
| `make_train_eval_datasets` | 一个训练数据源、episode 范围、划分比例 | 训练与验证视图 | 哪些轨迹可以被取到 |
| `EpisodeAwareSampler` 或流式池 | 可用轨迹 | 一串锚点 | 哪些帧以什么次序曝光 |
| `TrainingRecipe.blend` | 当前帧、标注与任务 | 消息、流、监督位置 | 同一帧生成哪一种训练输入 |
| `SampleWeighter` | 已组成批次的逐帧索引及分数 | `[B]` 权重 | 每项损失的贡献 |

下文用两个例子贯穿：将两份演示并成一份可训练的 v3 数据集；让同一批帧按仓库自带配方训练动作、子任务和视觉问答。采样与加权的数学细节见 [[algorithms/training/sampling|一帧对梯度的贡献]]。

## 先决定是否需要重写全局身份

直接使用 [MultiLeRobotDataset](../../../lerobot/src/lerobot/datasets/multi_dataset.py#L60) 时，每个子集保留自己的 `index`、`episode_index`、`task_index` 和统计，外层取共同特征键并汇总统计。返回项[增加 `dataset_index`](../../../lerobot/src/lerobot/datasets/multi_dataset.py#L213)。跨集关联标注时需要带上这个来源编号。设子集长度分别为 $N_A,N_B$，均匀抽外层下标，则抽到 B 的概率为 $N_B/(N_A+N_B)$。开头的例子中只有 10%。改消息模板里的 `weight` 并不会改变这个分母。

实际训练还有入口限制。[make_dataset](../../../lerobot/src/lerobot/datasets/factory.py#L205) 的多 repo 分支先抛出 `NotImplementedError`，下面的 `MultiLeRobotDataset(...)` 当前不可达。[RA-BC 工厂](../../../lerobot/src/lerobot/utils/sample_weighting.py#L164)也显式拒绝这个包装器。要经标准单数据集训练入口使用同构来源，可以先物理合并；需要人为指定每个来源曝光比例时，则要另行设计来源抽样或构造符合目标比例的训练子集。对不同机器人，先把关节顺序、动作含义、时间尺度和相机视角对齐，详见 [[architecture/core/features|特征与形状]]。

### `merge_datasets` 实际读取了什么

[入口](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L307)只提取各对象的 `repo_id` 和 `root` 交给 `aggregate_datasets`。后者[重新打开这些目录的元数据](../../../lerobot/src/lerobot/datasets/aggregate.py#L415)。若先用 `episodes=[2,5]` 得到一个小视图，再把它传给 `merge_datasets`，合并仍会读取该目录的全部轨迹。要固定子集，先将目标轨迹用 `split_dataset` 输出到独立目录。合并完成后重新构造的阅读对象沿用首个来源的图像变换、时间窗与容差；这些运行时选项和写进新目录的帧数据是两回事。

[元数据检查](../../../lerobot/src/lerobot/datasets/aggregate.py#L155)要求 `fps`、`robot_type` 相同，特征按[规范化后的描述](../../../lerobot/src/lerobot/datasets/feature_utils.py#L170)比较。它统一新旧布局与深度标记，忽略单独记录的编码器字段和冗余视频几何信息，保留对 `shape`、类型等的比较。相同名字的动作若一侧用弧度、一侧用角度，而两边描述都没记录单位，比较仍可能通过。应在合并前抽取同一姿态下的数值核对物理尺度。

编码器配置允许部分不同。[汇总器](../../../lerobot/src/lerobot/datasets/aggregate.py#L109)逐字段保留一致部分，分歧字段置空，`video.extra_options` 用空字典，并把视频后端记为 `pyav`。真正要把两份 MP4 拼成同一个文件时，还会[开启码流兼容性检查](../../../lerobot/src/lerobot/datasets/aggregate.py#L576)，比较宽、高、帧率、编解码器和像素格式。因此 schema 检查通过之后，物理拼接仍可能失败。若希望保留原来的文件边界，可单独关闭 `concatenate_videos` 或 `concatenate_data`；后者仍需改写帧表索引。

## 合并是一组有次序的坐标变换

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

[主循环](../../../lerobot/src/lerobot/datasets/aggregate.py#L438)先合并所有任务文本、保留首次出现的唯一文本并重新编号。对一个来源，依次处理视频、帧表、episode 表，最后才把它的长度计入总数。图中的两条映射都依赖同一个来源开始前的累计状态。

假设目标已有 A 的 2 条轨迹共 150 帧，任务表为 `抓取→0`、`移到托盘→1`。B 的任务表为 `移到托盘→0`、`放置→1`。B 中一条轨迹的旧编号 1，旧行范围 `[40,100)`，旧 `task_index=1`。新任务表为 `抓取→0`、`移到托盘→1`、`放置→2`。对 B 中旧全局行 52：

| 字段 | 原值 | 新值与理由 |
|---|---|---|
| `episode_index` | 1 | $1+2=3$ |
| `index` | 52 | $52+150=202$ |
| `frame_index` | 12 | 12，仍在同一条演示内 |
| `dataset_from_index, dataset_to_index` | `[40,100)` | `[190,250)` |
| `task_index` | 1 | 按原表取出“放置”，再按目标表查得 2 |

[update_data_df](../../../lerobot/src/lerobot/datasets/aggregate.py#L191)直接平移前两个编号，再经任务文本查表。若把所有任务编号都加 A 的任务数，会把 B 的“移到托盘”错分为新任务 2。相反，两项措辞不同但语义相同的任务仍会分列；如需合并同义指令，应在规划划分之前统一任务文本。

统一任务文本时要检查粒度。[modify_tasks](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1713)按 episode 指定值、对原 `tasks[0]` 的替换、统一默认值、原首项的顺序决定一个任务，再[按 episode 回写所有帧的 `task_index`](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1750)。即使只想替换一个词，含多条指令的演示也会被压成每条轨迹一个任务。若需保留段内变化，建议事先逐帧核对原任务编号，用能保留每帧关联的转换处理这类数据。

### 文件变换还需要两个独立的映射

帧表合并会[记录写入后实际使用的 `(chunk,file)`](../../../lerobot/src/lerobot/datasets/aggregate.py#L651)，同时按 episode 划分行组。episode 表根据这份 `src_to_dst` 对照表更新寻址字段。一次合并的输入本身可能已经合并过，不能只看这一轮最后的文件号；[重复合并案例](../../../lerobot/tests/datasets/test_aggregate.py#L888)覆盖了这种布局。

视频还要按相机、按源文件保存 `src_to_offset`。假设 A 已占目标 front 文件 5 秒。B 的 front 文件 0 中，所选轨迹占 `[1.3333,3.3333)` 秒，接到 A 后变为约 `[6.3333,8.3333)`。若 B 的 front 文件 1 因大小限制转入目标新文件，那个源文件的偏移归零。不能把前面 5 秒统一加到 B 的全部视频上。代码在[每个目标文件单独累计时长](../../../lerobot/src/lerobot/datasets/aggregate.py#L536)，再[逐行查旧文件号平移两个时间端点](../../../lerobot/src/lerobot/datasets/aggregate.py#L284)。腕部相机重复独立计算；参见[视频时间回归案例](../../../lerobot/tests/datasets/test_aggregate.py#L648)。

重写之后有三类派生数据值得单独检查：

- **逐条统计。** [update_meta_data](../../../lerobot/src/lerobot/datasets/aggregate.py#L326) 对 `index` 和 `episode_index` 的极值、均值与指定分位数加偏移，保留标准差与计数。对 `task_index` 则从 episode 行的 `tasks` 重新查 ID 再算统计。若一条演示中两项任务占 90 帧和 10 帧，`tasks` 只列两个唯一文本，按这两个 ID 算出来的均值与按帧加权的均值可能不同。
- **全局统计。** [finalize_aggregation](../../../lerobot/src/lerobot/datasets/aggregate.py#L834)直接聚合各源已有的 `stats`，并将划分设为覆盖所有 episode 的 `train`。动作等值未变的列可按其统计计数合并；对于已重编号的 `index`，全局统计仍可能保留源坐标。例如两个来源的索引都从 0 到 99，直接合并两份 `max` 得 99，目标表实际最大行是 199。判断行范围应使用总帧数和 episode 区间。
- **外部评分和索引。** 主循环写入的是标准数据、视频和元数据。`scores/` 仍依赖原始 `repo_id` 和行号关系；[读取分数](../../../lerobot/src/lerobot/datasets/scores.py#L519)会核验身份、总量和帧位置。应对新目录重新建立对应的评分与视频字节索引，尤其在换文件或重编码后。

## 两种划分得到的训练集为什么不同

[离线 `split_dataset`](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L208)接受明确的 episode 列表或比例，检查组内重复和跨组交叠。用比例时，[整数分配](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L510)先取整，把余数交给最后一个正比例组；正比例却分到 0 条的组从最大组借一条。最后按给定顺序切连续编号。总和小于 1 时，余量同样会进入最后一个正比例组。比如 10 条、比例 `0.6,0.2` 得到 6 和 4 条。要明确丢掉某些轨迹，可传具体编号列表。

[训练工厂的 `eval_split`](../../../lerobot/src/lerobot/datasets/factory.py#L238)走另一条路径。它先得到候选轨迹，然后按 `episode["tasks"][0]` 分组，空任务列表归入空字符串。每组 $n_g$ 条，把候选顺序最后 $\lceil n_g r\rceil$ 条留给验证。没有打乱步骤，`r=0` 直接返回原数据源。假设抓取 8 条、放置 2 条、交接 1 条，`r=0.2`：

| 分组 | 训练条数 | 验证条数 |
|---|---:|---:|
| 抓取 | 6 | 2 |
| 放置 | 1 | 1 |
| 交接 | 0 | 1 |
| 合计 | 7 | 4 |

验证占 4/11，约 36.4%；交接没有训练轨迹。若每个任务只有一条，工厂会因训练集为空而报错。多任务 episode 的 `tasks` 在[录制时通过集合去重](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L284)，第一项未必是演示中最先发生或持续最久的任务。若录制随时间逐渐熟练，尾部留出还可能系统性偏向更成功的演示。建议查看每组的任务文本、轨迹数、帧数与采集顺序，再解释验证损失。

两份视图[分别创建读取器](../../../lerobot/src/lerobot/datasets/factory.py#L279)，验证不传训练图像增强；二者仍读取同一目录的统计。若评估要求归一化参数也只来自训练轨迹，需先分出物理训练集并核实处理器用的统计来源。配置层[拒绝流式训练同时设置非零 `eval_split`](../../../lerobot/src/lerobot/configs/default.py#L114)。另一个容易漏看的细节是手工候选列表含重复编号时，按列表位置切分可能让同一条出现在两侧；建议先去重，再按 episode ID 核对交集。

## 消息配方在批次的什么位置生效

带结构化语言列的样本先经 [lerobot_collate_fn](../../../lerobot/src/lerobot/utils/collate.py#L28) 组成批次。语言行、渲染消息、流和目标位置保留为 Python 列表，其余字段按常规方式堆叠。某个保留字段若仅在一部分样本中出现，函数会拒绝错位的批次。[训练循环](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L845)取出批次，再交给预处理器；具体策略必须装配相应步骤，例如 [WALL-X](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L98) 会构造 `RenderRuntimeMessagesStep` 和 `RenderTrainingMessagesStep`。标注如何落到语言列，见 [[architecture/data/language|持续标注与逐帧事件]]。

[TrainingRecipe](../../../lerobot/src/lerobot/datasets/recipe.py#L121) 有两种结构：单个 `messages` 模板，或 `blend` 下若干各自带 `weight` 的消息模板。组件必须有正权重，禁止嵌套 `blend`。每个 turn 声明 `role`、`stream`，可带 `content`、`target`、`if_present`、`tool_calls_from`。模板至少要有一个目标 turn 或一项 `low_level` 流。`target` 标明要监督的消息位置；`low_level` 允许动作监督在没有文本目标时仍存在。权重和无需为 1。

绑定表达式把当前帧时刻与标注关联起来。`active_at` 选不晚于当前时刻的最新匹配项，`nth_prev` 和 `nth_next` 沿匹配的持续标注序列相对移动；`emitted_at` 在[持续标注上用前后 0.1 秒的容差](../../../lerobot/src/lerobot/datasets/language_render.py#L104)，在事件上直接检查当前帧携带的行。一个选择器若命中多个候选，[会要求增加区分条件](../../../lerobot/src/lerobot/datasets/language_render.py#L518)，例如给同时看见杯子的两台相机分别加 `camera`。

[渲染 turn](../../../lerobot/src/lerobot/datasets/recipe.py#L276)时，`if_present` 指向空绑定会跳过这一轮，后续的 `target_message_indices` 以保留下来的消息重新计数。缺少绑定值但保留占位符的文本会替换为空串。假设模板依次为任务、上一条记忆、刚结束的子任务、当前记忆目标；若上一条记忆为空，最后一项目标下标从 3 变为 2。下游将这个**消息下标**映射到 token 区间，不能直接当成 token 下标。

## 配置写着 0.075，为什么一整条轨迹都没有 VQA

看仓库的 [subtask_mem_vqa_speech.yaml](../../../lerobot/src/lerobot/configs/recipes/subtask_mem_vqa_speech.yaml#L4)。普通分支为高层子任务 0.25、低层执行 0.40、记忆更新 0.10、插话回应 0.10；另两路 `route: vqa` 分别给 front 和 wrist 0.075。`render_sample` 先[单独尝试所有 VQA 路由](../../../lerobot/src/lerobot/datasets/language_render.py#L228)：

1. 逐个解析绑定、展开消息，只收集实际还能产生目标消息或低层流的组件。这个配方里，VQA 的助手回答带 `if_present: vqa`；没有回答就不能提供文本目标。
2. 只有一个可渲染组件便直接采用。若两路都能渲染，才在它们之间按相对权重选择，当前两路各占一半的选择区间。
3. 若都不能渲染，才[从无 `route` 的分支中选择](../../../lerobot/src/lerobot/datasets/language_render.py#L265)。此处总权重为 0.85，低层执行的区间长度为 $0.40/0.85=8/17$，约 47.1%。

设 10000 个锚点中，300 个仅 front 能回答，100 个仅 wrist 能回答，100 个两者都能回答。实际 VQA 总数是 500，只占 5%。按均匀散列近似估算，front 约 350、wrist 约 150。剩余 9500 个锚点中，普通低层分支约分到 $9500\times 8/17\approx4471$ 个。把两路 VQA 权重同时翻倍，只有一路或两路均可回答时的相对分配都保持原状。若想提高 VQA 总占比，需提高有效问答覆盖率，或在选锚点的上游改变这类帧的曝光。

### 相同下标每轮会分到同一个分支

普通分支把 `str(sample_idx)` 转成字节，计算长度 8 字节的 BLAKE2b 摘要，按大端整数除以 $2^{64}$ 得到 $u$。按声明顺序累加权重，取第一个累计权重大于 $u\sum_j w_j$ 的组件。多视角问答改用 `vqa:<sample_idx>`；[任务改写](../../../lerobot/src/lerobot/datasets/language_render.py#L343)另用 `task_aug:<sample_idx>`，以摘要对候选数取余。批量渲染传入的是样本的全局 `index`。epoch、顺序种子和 worker 编号都没有进入这几次计算。

例如 [subtask.yaml](../../../lerobot/src/lerobot/configs/recipes/subtask.yaml#L4) 顺序为高层 0.30、低层 0.70。假设这几帧都有有效子任务，按代码中的摘要规则可算得：

| `index` | 8 字节摘要的十六进制表示 | $u$ 约值 | 分支 |
|---:|---|---:|---|
| 0 | `842b7d9d43cddf75` | 0.516 | 低层 |
| 1 | `f6fc42039fba3776` | 0.965 | 低层 |
| 2 | `1bf41ef6fd6f6f6c` | 0.109 | 高层 |
| 3 | `9e251905a6d98e01` | 0.618 | 低层 |

把这四行打乱十遍，仍然只有行 2 会进入高层。把它们物理合并到另一份数据集后，`index` 改变，分配随之改变。仅筛选 episode 视图会保留全局 `index`。这也是比较不同配方时应同时固定数据版本、组件顺序和划分的原因。

## 从选中分支到实际监督还有一次过滤

VQA 在选择前先检查可渲染性；普通分支先选一个，之后才检查。若普通分支选中了记忆模板但此帧没有 `current_memory`，它[返回 `None`](../../../lerobot/src/lerobot/datasets/language_render.py#L413)，没有第二次按剩余分支抽取。[批量训练渲染器](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L164)接着尝试用非空 `task` 生成一条低层用户消息，目标消息列表为空。仍无监督的项被排除；整批都无可用项会报错。

假定一批 4 项中，位置 0 有问答、1 的记忆缺失但有任务、2 缺记忆也缺任务、3 有子任务。保留位置为 `[0,1,3]`。[同步过滤](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L290)按这个列表选取观测、补充数据和动作。动作从 `[4,H,D]` 变成 `[3,H,D]`，`index` 也缩到 3 个；第 1 项提供低层任务输入。后续评分应按这 3 个索引匹配。若只数原始批次，既会高估有效分母，也会低估低层回退占比。

最后，联合监督和抽取分支还有一处区别。[subtask_joint.yaml](../../../lerobot/src/lerobot/configs/recipes/subtask_joint.yaml#L1) 在同一条低层序列里包含任务和可选的助手子任务目标，允许同一样本同时提供文本与动作条件。其文件说明将这一联合前缀限定在训练路径。通用[运行时渲染](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L231)在 VQA 请求下构造用户消息，在 `next_subtask` 请求下取[首个匹配监督轮之前的前缀](../../../lerobot/src/lerobot/datasets/recipe.py#L216)。运行时不按训练权重随机选择目标。配方微调时，[训练脚本会根据活动配置重建处理器](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L642)；恢复训练则要核查检查点里已经序列化的处理步骤。判断能否部署，应继续追踪具体策略如何消费这些消息以及怎样把生成的子任务送回动作分支。
