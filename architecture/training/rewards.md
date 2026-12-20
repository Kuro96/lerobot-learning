# 奖励架构：模型训练、离线评分与策略加权

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/training/index|训练与分布式卷]] · [[architecture/training/checkpoints|上一章：检查点与恢复]] · [[architecture/training/reinforcement|下一章：在线强化学习]]

奖励子系统提供两类预测：环境步进时的任务成功判定和离线评分时的逐帧进度估计。环境处理器依据分类结果更新当前步的奖励与终止标志；离线评分器按回合选取观测，数据集按全局帧号保存分数，供策略训练器对逐样本损失加权。LeRobot 0.7.2 通过 `lerobot-train` 分别训练奖励模型和策略，通过 `lerobot-score` 生成离线评分表。

## 1. 系统边界与预测接口

```mermaid
flowchart LR
    A["回合标注与时间比例"] --> B["lerobot-train：SARM"]
    D["带 next.reward 的图像"] --> C["lerobot-train：分类器"]
    C --> E["环境处理器：reward 和 done"]
    B --> S["lerobot-score"]
    F["TOPReward 配置 / RoboMeter 检查点"] --> S
    S --> G["FrameScorer：逐回合预测"]
    G --> H["ScoreWriter：按名称发布 Parquet"]
    H --> I["回看单个回合"]
    H --> J["RA-BC：查全局帧号和未来端点"]
    J --> K["lerobot-train：策略逐样本损失"]
```

分类器的离散判定直接参与环境步进，进度预测则要经过两次选择才能用于策略训练。评分器先确定每个目标帧对应的观测范围，从模型输出中提取该帧的分数；训练时，加权器再根据动作块的长度，从评分表中选取起点与终点。各环节维护的状态及其传递方式如下。

| 环节 | 状态归属 | 传递给下游的信息 |
|---|---|---|
| 环境步进 | 环境持有当前状态转移，环境处理器应用分类结果 | 当前步的 `reward` 与 `done` |
| 奖励预测 | 奖励模型持有参数，预处理器持有编码与归一化所需的状态 | 分类判定、进度序列或视频前缀的对数概率 |
| 回合评分 | `FrameScorer` 持有模型与处理器，决定观测采样方式和预测值的选取规则 | 回合内帧号及各信号列 |
| 分数存储 | 数据集维护回合边界与全局帧号，`ScoreWriter` 管理暂存文件和发布进度 | 按名称发布的 Parquet 文件及信号描述 |
| 策略更新 | RA-BC 加权器按全局帧号查询进度，策略训练器负责损失归约与反向传播 | 每个动作块的权重及加权后的标量损失 |

奖励模型的训练接口与预测接口各有分工。基类通过 `is_trainable` 检查子类是否实现了训练用的 `forward`；推理时，调用方根据所需的信号选择具体预测方法。旧入口 `compute_reward()` 会直接报错（[pretrained.py#L173](../../../lerobot/src/lerobot/rewards/pretrained.py#L173)）。

| 类型 | `lerobot-train` 的训练目标 | 预测方法及输出 | 标准离线评分方式 |
|---|---|---|---|
| `reward_classifier` | 以 `next.reward` 监督图像分类头 | [`predict_reward`](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L278) 返回 `[B]` 离散判定 | 由环境处理步骤调用，未提供帧评分器 |
| `sarm` | 阶段分类与阶段内进度回归 | [`predict_progress`](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L496) 返回 `[B,T]` 进度、置信度、有效掩码及 `[B,T,K]` 阶段概率 | 取窗口中心的预测，按所选预测头输出进度及可选的阶段类别 |
| `topreward` | 仅推理 | [`compute_log_probability`](../../../lerobot/src/lerobot/rewards/topreward/modeling_topreward.py#L119) 为每个视频前缀返回一个对数概率，形状为 `[B]` | 在回合内归一化后插值 |
| `robometer` | 仅推理 | [`predict_progress`](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L229) 返回 `[B,T]` 进度和成功概率 | 从视频前缀中采样固定数量的帧，取序列末帧的预测 |

进度输出 `ProgressOutput` 保留时间维，由调用方选择与目标帧对应的预测值。以形状同为 `[B,T]` 的两个进度张量为例，SARM 的目标帧位于观测窗口中心，RoboMeter 的目标帧位于采样序列末尾。若统一读取最后一个时间步，SARM 的分数就可能对应目标帧之后的画面（[prediction.py#L22](../../../lerobot/src/lerobot/rewards/prediction.py#L22)）。

> [!NOTE] 检查点中的预测头与本地训练接口
> 论文中的训练目标、检查点保存的参数和本地推理使用的预测头可能各不相同。例如，RoboMeter 为兼容检查点保留了偏好头，标准推理只读取进度头和成功头。接入训练器时，应以本地模型是否实现训练用的 `forward` 为准。

## 2. 奖励模型的装配与训练

### 2.1 配置解析与工厂分派

奖励配置 `RewardModelConfig` 复用输入输出特征、设备和时间偏移接口，并维护独立的类型注册表。指定 `type` 时，系统按注册名构造配置；指定 `path` 时，系统读取 `config.json`，重置远程代码信任设置，解析模型类型并应用调用方的覆盖项，最后将来源路径和 `revision` 写回配置（[rewards.py#L42](../../../lerobot/src/lerobot/configs/rewards.py#L42)，[rewards.py#L156](../../../lerobot/src/lerobot/configs/rewards.py#L156)）。

| 装配对象 | 查找与构造规则 | 源码 |
|---|---|---|
| 奖励模型 | 将配置模块名中的 `configuration_` 替换为 `modeling_`，扫描 `PreTrainedRewardModel` 子类，要求 `config_class` 与实际配置类是同一个类对象。有来源路径时调用 `from_pretrained`，否则直接实例化 | [factory.py#L60](../../../lerobot/src/lerobot/rewards/factory.py#L60)，[factory.py#L128](../../../lerobot/src/lerobot/rewards/factory.py#L128) |
| 预处理器 | 显式分派四种内置配置，SARM 额外接收 `dataset_meta`。第三方处理器由同目录 `processor_*` 模块中的 `make_<type>_pre_post_processors` 构造 | [factory.py#L199](../../../lerobot/src/lerobot/rewards/factory.py#L199) |
| 离线评分器 | 统一在同目录的 `scoring_*` 模块中查找 `make_<type>_frame_scorer`，由该工厂将已加载的模型与相应的处理器装配为帧评分器 | [factory.py#L292](../../../lerobot/src/lerobot/rewards/factory.py#L292) |

> [!NOTE] 第三方模型的装配条件
> 通用处理器分支只传入配置和统计量。若处理器依赖回合表，还需在工厂调用处传入数据集元数据。接入 `lerobot-score` 则须另行提供帧评分器工厂。导入辅助函数会区分目标模块不存在和模块内部缺少依赖两种情况，后者保留原始导入错误（[factory.py#L250](../../../lerobot/src/lerobot/rewards/factory.py#L250)）。

### 2.2 训练对象、时间窗口与参数更新

训练对象决定了数据集要读取的时间窗口。`TrainPipelineConfig.trainable_config` 优先返回 `reward_model`，缺省时返回 `policy`，两者皆空则校验失败。即使同时指定两项，训练器也只优化奖励模型，因此学习奖励和学习策略需要分两次运行（[train.py#L224](../../../lerobot/src/lerobot/configs/train.py#L224)，[train.py#L318](../../../lerobot/src/lerobot/configs/train.py#L318)）。

数据集工厂在模型构造前就按选定的配置解析时间偏移。分类器只读取当前行，SARM 则读取图像和状态窗口，并根据 `annotation_mode` 确定回合表所需的标注。回合表的生成过程见 [[architecture/data/annotations|语言标注与阶段标注]]（[factory.py#L144](../../../lerobot/src/lerobot/datasets/factory.py#L144)）。

训练脚本将 `dataset_stats`、`dataset_meta` 和可选的恢复路径传入奖励模型工厂，仍用局部变量 `policy` 保存返回的模型。SARM 先读取阶段时间比例表，将阶段名、时间比例和类别数写入配置，再创建预测头，后续装配的处理器由此与模型共用同一套阶段词表（[lerobot_train.py#L596](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L596)，[modeling_sarm.py#L462](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L462)）。

> [!WARNING] 训练入口的兼容条件
> 训练脚本在模型构造后检查 `is_trainable`，仅支持推理的模型也可能在构造时就拒绝训练专用参数。奖励模型训练配置会拒绝分片并行，训练脚本也只为策略注入 PEFT 适配器（[train.py#L445](../../../lerobot/src/lerobot/configs/train.py#L445)，[lerobot_train.py#L625](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L625)）。

主循环取出一个批次后，先按配置执行图像增强，再将仍为 `uint8` 的相机图像转为浮点数并除以 255，随后重命名字段并调用奖励模型的预处理器。未启用样本加权时，`update_policy` 通过 `policy(batch)` 取得标量损失和指标，按通用训练流程执行反向传播（[lerobot_train.py#L845](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L845)，[lerobot_train.py#L157](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L157)，[lerobot_train.py#L237](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L237)）。

模型与处理器的分工决定了优化器更新的参数范围。SARM 的 CLIP 编码器由预处理器持有，模型提供给优化器的参数来自两个 Transformer。分类器从图像特征到 `next.reward` 监督信号的梯度传播范围见 [[algorithms/reward/classifier|奖励分类器]]（[modeling_sarm.py#L741](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L741)）。

### 2.3 留出验证、检查点与断点续训

留出验证将模型切换到评估模式，并复用训练时的预处理器。离线 SARM 评分则从检查点恢复处理器及训练时的状态归一化统计量，并逐一关闭各预处理步骤的增强。这样，即使数据集追加了示范，旧回合仍沿用训练时的归一化尺度（[lerobot_train.py#L904](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L904)，[scoring_sarm.py#L111](../../../lerobot/src/lerobot/rewards/sarm/scoring_sarm.py#L111)）。

保存检查点时，训练器将模型、处理器、优化器和步数一并传入保存流程。常规奖励模型沿用基类的保存方式，由主进程写入配置和单个权重文件。仅用于推理的 TOPReward 只保存配置，加载时由 `vlm_name` 指定实际使用的视觉语言模型（[lerobot_train.py#L931](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L931)，[pretrained.py#L65](../../../lerobot/src/lerobot/rewards/pretrained.py#L65)，[modeling_topreward.py#L151](../../../lerobot/src/lerobot/rewards/topreward/modeling_topreward.py#L151)）。

断点续训时，奖励模型工厂可以临时将检查点作为权重来源，加载成功后再恢复配置中原有的父模型路径。预处理器由训练脚本另行调用奖励模型专用工厂装配，首次训练通常传入当前数据集的统计量。完整的优化和保存顺序见 [[architecture/training/training|训练循环]] 与 [[architecture/training/checkpoints|检查点与恢复]]（[lerobot_train.py#L653](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L653)）。

> [!WARNING] 续训与离线评分的输入尺度和增强状态
> 续训且已有检查点路径时，奖励分支省略 `dataset_stats`，调用处理器工厂时也未传入 `processor_pretrained_path`。若统计表中缺少相应的键，归一化器会原样返回该张量（[lerobot_train.py#L691](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L691)，[normalize_processor.py#L332](../../../lerobot/src/lerobot/processor/normalize_processor.py#L332)）。
>
> 例如，状态原值为 12，训练均值为 10、标准差为 4，首次训练时模型接收的值约为 0.5，缺少统计量时则为 12。若验证曲线与离线评分出现偏差，应先对比同一帧在两条路径上的实际输入值，再核查增强状态。SARM 编码步骤独立维护训练标志，留出验证循环没有逐一切换这些步骤的模式，因此随机回退和文本扰动仍可能影响验证损失（[processor_sarm.py#L492](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L492)）。

## 3. 逐回合评分与信号定义

### 3.1 评分任务与观测范围

评分任务分别指定数据与模型的版本：`ScoreConfig.revision` 选择数据集版本，奖励模型的 `pretrained_revision` 选择权重版本。`run_score` 默认以可写的 `HF_LEROBOT_HOME/repo_id` 为根目录，先检查本地和可选上传目标中的同名文件，再依次构造模型、评分器和带视频的 `LeRobotDataset`（[lerobot_score.py#L74](../../../lerobot/src/lerobot/scripts/lerobot_score.py#L74)）。

一个评分任务可以生成多列信号。`score_name` 指定文件名的主体，默认取模型类型；`signal_name` 标识文件中的一列。例如，将评分结果命名为 `fold` 时，`scores/fold.parquet` 可以同时保存进度列 `sarm.dense_progress` 和阶段列 `sarm.dense_stage`。

逐回合评分接口 `FrameScorer` 要求提供 `name`、`provenance`、`descriptors` 和 `score_episode(dataset, episode_index)`。评分器读取回合的绝对起止索引，经 `absolute_to_relative_idx` 访问过滤后的视图，返回 `FrameSignals(frame_indices, signals)`，其中 `frame_indices` 记录回合内帧号（[scoring.py#L35](../../../lerobot/src/lerobot/rewards/scoring.py#L35)）。

| 评分器 | 观测采样与预测值选取 | 输出信号与补帧规则 |
|---|---|---|
| [SARM](../../../lerobot/src/lerobot/rewards/sarm/scoring_sarm.py#L160) | 按 `stride` 选取查询帧并补入末帧；以查询帧为中心构造对称窗口，在回合边界处截断，取下标 `n_obs_steps//2` 的预测 | 按预测头输出 `sarm.sparse_progress` 或 `sarm.dense_progress`；多阶段头另输出 `sarm.sparse_stage` 或 `sarm.dense_stage`。跳帧时对进度做线性插值，阶段沿用最近一次查询值 |
| [TOPReward](../../../lerobot/src/lerobot/rewards/topreward/scoring_topreward.py#L88) | 选取若干完整的视频前缀，逐个计算对数概率，忽略批大小设置 | 用整个回合的最小值和最大值归一化，再线性插值得到 `topreward.progress`；只有一个采样点或各点同分时返回全 1 |
| [RoboMeter](../../../lerobot/src/lerobot/rewards/robometer/scoring_robometer.py#L92) | 对每个目标帧，从回合起点到该帧等距抽取固定数量的图像；短前缀允许重复采样同一帧 | 批量推理后取各序列末帧的 `robometer.progress` 和 `robometer.success_probability` |

三种评分器都从回合首帧读取任务指令，并在整个回合中复用。TOPReward 和 RoboMeter 的评分器工厂还会取消常规处理器对末帧的截断，使评分器可以自行确定视频前缀的终点。各模型的时间采样与预测过程见 [[algorithms/reward/topreward|TOPReward]]、[[algorithms/reward/robometer|RoboMeter]] 和 [[algorithms/reward/sarm|SARM]]。

> [!NOTE] 整回合读取的内存与指令边界
> 三种内置评分器都先收集整个回合的图像，再组织推理输入。减小 `batch_size` 可以缩小 SARM 和 RoboMeter 单次前向的规模，内存仍需容纳该回合的全部图像。若回合中途切换了任务，还应核查后半段画面是否适合继续按首帧指令评分。

### 3.2 信号校验与来源记录

评分流程 `score_dataset` 将模型来源和各列描述符合并为 `info`，并逐回合核对返回的信号名集合与声明是否一致。每列须为布尔、整数或浮点数组，浮点列含 NaN 时须显式允许。描述符中的 `greater_is_better` 只能取 `True`、`False` 或 `None`，分别表示数值越大越好、越小越好或未指定方向（[scoring.py#L158](../../../lerobot/src/lerobot/rewards/scoring.py#L158)）。

各适配器在 `provenance` 中记录模型类型、路径、`revision`、评分器版本和选项。`scoring_options` 编码配置时排除设备、发布信息及已单独记录的权重来源，保留提示、采样间隔和预测头等可能改变分数的选项。若同一路径下的权重被替换，仅凭路径无法区分两次评分，复现实验时应同时固定模型和数据集版本（[scoring.py#L85](../../../lerobot/src/lerobot/rewards/scoring.py#L85)）。

> [!WARNING] 批次失败与数值校验
> SARM 遇到批次异常时会发出警告，未取得预测的帧可能保留 NaN；RoboMeter 的标准适配器会向上层传播整批推理异常。描述符中的 `bounds`、`unit` 和 `labels` 用于解释信号，评分层不会按上下界裁剪数值，也未统一排除无穷值。RA-BC 在读取时另行检查数值。

## 4. 帧索引、断点恢复与并行发布

### 4.1 回合内帧号与全局索引

评分写入器 `ScoreWriter` 负责将回合内帧号映射为全局索引，并维护各列的数据类型。每行都满足 `index = dataset_from_index + frame_index`，其中 `dataset_from_index` 是该回合在原数据集中的起始帧号，过滤视图保留这一偏移量（[scores.py#L290](../../../lerobot/src/lerobot/datasets/scores.py#L290)）。

例如，过滤后的视图只含回合 7，该回合在原数据集中的帧范围为 `[1200,1205)`。若评分器只返回局部帧号 `[0,2,4]` 和三个进度值，写入器就以 1200 为起点计算三行的全局索引。存储层允许稀疏结果，因此其余两帧在原始表中没有对应的行。

| index | episode_index | frame_index | 示例进度 |
|---:|---:|---:|---:|
| 1200 | 7 | 0 | 0.10 |
| 1202 | 7 | 2 | 0.44 |
| 1204 | 7 | 4 | 0.76 |

写入时，`episode_index` 必须是当前视图可见的全局回合号，`frame_index` 必须是一维、严格递增且落在回合范围内的整数数组。各信号列须与帧号数组等长，跨回合的列名和类型须保持一致。表中的三个索引列名由写入器保留，供读取和合并时核对每行所属的回合与帧。

> [!WARNING] 过滤视图中的两类索引错误
> 上例中，视图内排在第 0 位的回合仍以 7 为全局回合号。传入 0 会触发回合选择检查。相反，评分器若将全局帧号 `[1200,1202,1204]` 填入 `frame_indices`，写入器会按长度为 5 的回合检查局部帧号，因而报越界错误。

### 4.2 逐回合暂存与文件替换

每份评分表归属于单个数据集。写入要求使用标准的本地 `LeRobotDataset`、默认的 `lerobot` 存储格式和可写根目录，受版本保护的 Hub 快照缓存不满足写入条件。对正在录制的数据集评分前，须先结束写入，使数据集进入可读状态（[scores.py#L79](../../../lerobot/src/lerobot/datasets/scores.py#L79)，[lerobot_dataset.py#L434](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L434)）。

数据集通过 `add_scores` 创建写入器，按回合号升序遍历 `pending_episodes`。以名称 `fold` 为例，写入器在隐藏目录 `.fold.parquet.parts/` 中维护清单，每完成一个回合就保存一个独立文件。所有选中回合完成后，写入器才发布正式文件 `fold.parquet`（[scores.py#L411](../../../lerobot/src/lerobot/datasets/scores.py#L411)）。

```text
scores/
  .fold.parquet.parts/
    manifest.json
    episode-000007.parquet
    episode-000012.parquet
  fold.parquet
```

清单 `manifest.json` 记录格式、版本、名称、数据集身份、`info`、排序后的回合号和各回合的绝对索引范围。启用 `resume` 后，写入器先比较整份清单，再从暂存文件名恢复已完成的回合集合。`overwrite` 则控制能否替换已有的正式文件，两项设置在准备阶段分别生效（[scores.py#L222](../../../lerobot/src/lerobot/datasets/scores.py#L222)，[scores.py#L256](../../../lerobot/src/lerobot/datasets/scores.py#L256)）。

| 文件状态与配置 | 准备阶段的处理 |
|---|---|
| 正式文件已存在，`overwrite=False` | 拒绝覆盖；`resume` 只处理暂存结果 |
| 有暂存且 `resume=True` | 清单相同则续算，否则报错；即使允许覆盖正式文件，也须比较清单 |
| 有暂存且 `resume=False, overwrite=False` | 拒绝丢弃已有工作 |
| `resume=False, overwrite=True` | 丢弃旧暂存，重新评分，待全部完成后替换正式文件 |

每次发布文件时，写入器都在同一目录写入临时文件，同步后再执行原子替换。`finalize` 要求全部选中回合均已完成，随后按回合号顺序流式合成一个 Parquet 文件，每个非空回合占一个行组。替换前读者仍可读取旧表，发布成功后写入器才清理暂存目录（[scores.py#L143](../../../lerobot/src/lerobot/datasets/scores.py#L143)，[scores.py#L359](../../../lerobot/src/lerobot/datasets/scores.py#L359)）。

> [!NOTE] 恢复以完整回合为单位
> 若回合 7 已写完，回合 12 在评分中途失败，重启后会保留回合 7，重新计算整个回合 12。若 SARM 已捕获批次异常并返回信号列允许的 NaN，回合文件仍可正常写完。恢复时该回合已计入完成集合，其中的缺失值不会自动重算。

### 4.3 多进程合并与上传

> [!WARNING] 同名写入与部分覆盖
> 同名写入器共享清单和分片目录，单个文件的原子替换无法协调多个进程对回合的选择和暂存目录的清理。即使只有一个写入器，覆盖时若只选取少数回合，新表也只包含本次选择的回合。若要保留旧表并补入新增回合，应另取名称为新增回合评分，再合并两份结果。

并行评分时，各工作进程使用独立的评分名称，分别处理互不重叠的回合集合，再由一个进程调用 `merge_scores`。合并时逐项核对列、`info` 和数据集归属，逐行核查索引对齐，并要求每个行组只含一个回合、各输入之间没有重复回合。即使两个文件记录了同一回合中互不相交的帧，合并也会因回合重复而失败（[slurm_compute_rabc.py#L106](../../../lerobot/examples/dataset/slurm_compute_rabc.py#L106)，[scores.py#L662](../../../lerobot/src/lerobot/datasets/scores.py#L662)）。

发布完成后，`push_scores_to_hub` 可以单独上传分数文件，支持指定数据集子目录和目标分支，并检查同名文件的覆盖条件。默认的 `tag_version=True` 会将代码库对应的数据格式版本标签指向本次上传提交；仅在实验分支验证分数时，应先确认是否要移动该标签。上传整个数据集时，系统会排除隐藏的评分暂存目录（[scores.py#L739](../../../lerobot/src/lerobot/datasets/scores.py#L739)，[lerobot_dataset.py#L719](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L719)）。

## 5. 分数读取、策略加权与异常排查

### 5.1 已发布分数的适用范围

读取评分表时，`list_scores` 列出本地文件，`load_scores_info` 读取来源和信号描述，`load_scores` 则按指定的列与回合读取原始行，默认可按需下载本地缺少的文件。加载器先检查格式、schema 版本与 `repo_id`，再核查当前数据集的回合数和帧数是否至少达到评分时记录的数值（[scores.py#L619](../../../lerobot/src/lerobot/datasets/scores.py#L619)，[scores.py#L518](../../../lerobot/src/lerobot/datasets/scores.py#L518)）。

加载器按当前视图筛选回合后，逐行用回合起点和局部帧号验算全局索引。因此，在末尾追加新回合后仍可读取已有分数，移动已评分回合的起点通常会触发索引错误。恢复暂存结果的条件更严格，即使原有行仍然对齐，写入器也要求整份清单一致（[scores.py#L430](../../../lerobot/src/lerobot/datasets/scores.py#L430)）。

> [!WARNING] 等长视频替换与旧分数失效
> 若将回合 7 的视频替换为另一段同样包含 5 帧的视频，帧范围仍为 `[1200,1205)`，逐行索引检查可以通过，原有分数却仍对应旧画面。此时应对比当前数据集与评分时的数据版本，结合模型来源和评分选项确定需要重新评分的回合。

### 5.2 稀疏评分与动作块权重

按回合读取时，`load_episode_scores` 将分数对齐到完整时间轴，回合 7 的进度序列为 `[0.10, NaN, 0.44, NaN, 0.76]`。数据集可视化入口按 `名称:信号` 选列。曲线出现空白时，应回到原始表检查该帧是否有记录，以区分跳帧造成的缺行和模型预测失败后写入的 NaN（[scores.py#L580](../../../lerobot/src/lerobot/datasets/scores.py#L580)，[lerobot_dataset_viz.py#L210](../../../lerobot/src/lerobot/scripts/lerobot_dataset_viz.py#L210)）。

RA-BC 加权器读取原始行和信号的方向描述，按全局 `index` 查询动作块起点与未来端点的分数。仍以回合 7 为例，若起点为 1200 且 `chunk_size=1`，端点 1201 在表中缺行，因而使用缺失权重；若 `chunk_size=2`，端点为 1202，进度增量为 $0.44-0.10=0.34$（[rabc.py#L92](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L92)）。

每个动作块对应一个样本权重，策略须返回形状为 `[B]` 的一维逐样本损失，训练器才能将批内各样本的损失与权重一一对应，再归约为反向传播所需的标量。进度增量到样本权重的完整推导，以及 ACT 与 π₀ 的接口适配差异，见 [[algorithms/reward/weighting|RA-BC]]。

### 5.3 排查顺序与扩展边界

| 现象或变更 | 核查范围 |
|---|---|
| 模型收到的观测时间维有误 | 先核查 `observation_delta_indices`、源数据帧率和回合边界，再检查网络输入 |
| 仅改变奖励模型的训练目标 | 核查训练用的 `forward`、时间偏移与处理器生成的监督字段 |
| 改变目标帧可见的画面范围 | 更新评分适配器的采样与取值规则，并在来源记录中更新评分器版本 |
| 改变帧索引或合并规则 | 同时核查评分存储的逐行对齐、可视化的回合时间轴和样本加权器的端点查询 |
