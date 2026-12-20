# 奖励架构：模型训练、离线评分与策略更新怎样衔接
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/training/reinforcement|下一章：在线强化学习]]

一套系统可以在三处使用奖励：环境步进时判定成功，离线时估计整条演示的进展，策略训练时按进展分配梯度。三者拥有不同的状态。环境拥有当前 transition，奖励模型拥有参数，评分器决定哪些画面可以一起看，数据集负责保存帧的身份，策略训练器负责最终损失。先定位所处路径，才能判断一个异常值应该在哪一层修正。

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

## 从配置到可调用对象

[RewardModelConfig](../../../lerobot/src/lerobot/configs/rewards.py#L42)复用输入输出特征、设备和时间偏移接口，另有自己的类型注册表。`type` 路径从注册名称构造配置；`path` 路径[读取 `config.json`](../../../lerobot/src/lerobot/configs/rewards.py#L156)，重置远程代码信任，取出类型，应用调用方覆盖，最后写回来源路径和 revision。模型、预处理器和离线评分器是三个独立的构造决策：

- [模型查找](../../../lerobot/src/lerobot/rewards/factory.py#L60)把配置模块名中的 `configuration_` 换成 `modeling_`，扫描 `PreTrainedRewardModel` 子类，按 `config_class` 的类对象身份匹配。[模型构造](../../../lerobot/src/lerobot/rewards/factory.py#L128)有来源路径时走 `from_pretrained`，否则直接实例化。恢复训练时可临时使用检查点作为权重来源，成功后恢复配置中的原始父模型路径。
- [预处理器工厂](../../../lerobot/src/lerobot/rewards/factory.py#L199)显式分派四种内置配置，SARM 额外接收 `dataset_meta`。第三方处理器按同目录 `processor_*` 中的 `make_<type>_pre_post_processors` 查找，当前通用分支传配置和统计量。若新处理器依赖回合表，需先解决元数据传递。
- [评分器工厂](../../../lerobot/src/lerobot/rewards/factory.py#L292)统一查同目录 `scoring_*` 中的 `make_<type>_frame_scorer`。缺少该工厂就无法从 `lerobot-score` 进入。导入辅助函数[区分模块不存在和内部依赖缺失](../../../lerobot/src/lerobot/rewards/factory.py#L250)，后者保留原始导入错误。

[基类](../../../lerobot/src/lerobot/rewards/pretrained.py#L173)中 `compute_reward()` 是显式报错的旧入口，`is_trainable` 判断子类是否覆盖了训练 `forward`。因此调用方应按真实输出选方法：

| 类型 | `lerobot-train` 学习什么 | 预测方法及输出 | 标准离线评分器 |
|---|---|---|---|
| `reward_classifier` | 图像分类头，监督为 `next.reward` | [`predict_reward`](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L278) 返回 `[B]` 离散判定 | 使用环境处理步骤；未提供帧评分器 |
| `sarm` | 阶段分类、阶段内进度回归 | [`predict_progress`](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L496) 返回 `[B,T]` 进度、置信度、有效掩码和 `[B,T,K]` 阶段概率 | 中心窗口，按头输出进度及可选类别 |
| `topreward` | 仅推理 | [`compute_log_probability`](../../../lerobot/src/lerobot/rewards/topreward/modeling_topreward.py#L119) 返回每个视频前缀一个对数概率 `[B]` | 回合内归一化再插值 |
| `robometer` | 仅推理 | [`predict_progress`](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L229) 返回 `[B,T]` 进度和成功概率 | 固定长度前缀取末位 |

同样的 `[B,T]` 只能说明形状相容。[ProgressOutput](../../../lerobot/src/lerobot/rewards/prediction.py#L22)把选帧权交给调用方，避免把“窗口中心”和“前缀末尾”混为一谈。论文中可训练的预测头与本地开放的训练入口也要分别核查，例如 RoboMeter 保留偏好头以匹配检查点，标准推理读取另外两个头。

## 一次奖励训练怎样经过通用训练器

以训练 SARM 为例。输入回合表的生成见 [[architecture/data/annotations|语言标注与阶段标注]]。模型的 `annotation_mode` 决定对表的要求。

1. [`TrainPipelineConfig.trainable_config`](../../../lerobot/src/lerobot/configs/train.py#L224)在存在 `reward_model` 时返回奖励配置。两者都缺失时[校验失败](../../../lerobot/src/lerobot/configs/train.py#L318)。应把学习奖励与学习策略拆成两次运行，同时填入两个配置也不会联合优化。
2. [数据集工厂](../../../lerobot/src/lerobot/datasets/factory.py#L144)在模型构造前就用这份配置解析时间偏移。SARM 取图像和状态窗口，分类器取当前行。若时间维在模型入口处已经错了，先查 `observation_delta_indices`、源 fps 和回合边界，再查网络。
3. [训练脚本](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L596)将 `dataset_stats`、`dataset_meta` 与可选的恢复路径交给奖励模型工厂。局部变量仍叫 `policy`。SARM 借此[读取时间比例表](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L462)，将阶段名、比例和类别数写入配置后建头，后续处理器就能用一致的词表。脚本检查 `is_trainable`；仅推理模型还可能在构造时就拒绝训练专用参数。
4. [装配预处理器](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L653)时，奖励分支重新调用专用工厂。首次训练通常传数据集统计量。恢复且已有检查点路径时，此处分支不再传 `dataset_stats`，[工厂调用](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L691)也没有收到 `processor_pretrained_path`。归一化器遇到[统计表里缺少的键](../../../lerobot/src/lerobot/processor/normalize_processor.py#L332)会原样返回张量。例如状态原值是 12，训练均值为 10、标准差为 4，初次训练看到约 0.5，缺统计量的恢复路径会看到 12。离线 SARM 评分另从检查点恢复处理器，排查两条曲线的偏差时应先对照实际输入尺度。
5. [主循环](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L845)取批、做可选图像增强，再[将 `uint8` 相机图像除以 255，重命名后进入处理器](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L157)。没有样本加权器时，[`update_policy`](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L237)通过 `policy(batch)` 接收标量损失与指标，统一反传。SARM 的处理器持有 CLIP 编码器，模型[交给优化器的参数](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L741)来自两个 Transformer。分类器的监督和梯度边界见 [[algorithms/reward/classifier|奖励分类器]]。
6. [留出集评估](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L904)切换模型到评估模式后复用预处理器。SARM 编码步骤[单独维护训练标志](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L492)，该评估循环没有逐步切换它；比较离线评分与验证损失时应计入随机回退和文本扰动的影响。[检查点调用](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L931)把模型、处理器、优化器和步数一同交给保存逻辑。

奖励模型训练[拒绝分片并行](../../../lerobot/src/lerobot/configs/train.py#L445)，[PEFT 包装](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L625)也限于策略。常规奖励模型的[基类保存](../../../lerobot/src/lerobot/rewards/pretrained.py#L65)由主进程写配置与单个权重文件。TOPReward 只[保存配置](../../../lerobot/src/lerobot/rewards/topreward/modeling_topreward.py#L151)，实际视觉语言模型由配置里的 `vlm_name` 决定。完整的优化和保存顺序参见 [[architecture/training/training|训练循环]] 与 [[architecture/training/checkpoints|检查点]]。

## 评分器承担时间语义

[`ScoreConfig`](../../../lerobot/src/lerobot/scripts/lerobot_score.py#L74)中的 `revision` 选择数据集版本，奖励模型有自己的 `pretrained_revision`。`run_score` 默认选择可写的 `HF_LEROBOT_HOME/repo_id`，先检查本地以及可选上传目的地的同名文件，再建模型、评分器和带视频的 `LeRobotDataset`。`score_name` 是文件名的主体，默认取模型类型。`signal_name` 是文件内的列名。例如 `scores/fold.parquet` 可以同时含有 `sarm.dense_progress` 与 `sarm.dense_stage`。

[`FrameScorer`](../../../lerobot/src/lerobot/rewards/scoring.py#L35)需要 `name`、`provenance`、`descriptors` 和 `score_episode(dataset, episode_index)`。评分器持有模型、处理器与采样决定。它读取回合绝对起止索引，通过 `absolute_to_relative_idx` 访问过滤后的视图，返回 `FrameSignals(frame_indices, signals)`，其中 `frame_indices` 是**回合内**位置。三种内置评分器都先收集整条回合的图像，再组织推理批；减小 `batch_size` 主要降低一轮前向的规模，仍需容纳整条回合的图像。

| 评分器 | 如何选图和取值 | 写出的信号与失败语义 |
|---|---|---|
| [SARM](../../../lerobot/src/lerobot/rewards/sarm/scoring_sarm.py#L160) | 按 `stride` 查询并补末帧，构造回合内截断的对称窗口，取 `n_obs_steps//2` | `sarm.sparse_progress`、`sarm.dense_progress` 按头选择。多阶段头另给 `sarm.sparse_stage` 或 `sarm.dense_stage`。批内异常告警，可留下 NaN；跳帧时进度线性插值，阶段沿用最近查询值 |
| [TOPReward](../../../lerobot/src/lerobot/rewards/topreward/scoring_topreward.py#L88) | 取若干完整前缀，逐个计算，忽略批大小，按整回合最小最大值归一化 | `topreward.progress`。单点或同分返回全 1。归一化使用整条轨迹的极值 |
| [RoboMeter](../../../lerobot/src/lerobot/rewards/robometer/scoring_robometer.py#L92) | 每个目标帧都从起点到该帧等距抽固定数量的图，批量计算并取末位 | `robometer.progress`、`robometer.success_probability`。短前缀允许重复帧，标准适配器不捕获整批模型异常 |

SARM 评分器[从检查点恢复状态统计并逐步关闭增强](../../../lerobot/src/lerobot/rewards/sarm/scoring_sarm.py#L111)，避免数据集追加演示后改变旧回合的归一化尺度。三个评分器都采用回合首帧任务，回合中间更换指令时，应检查这是否符合期望。TOPReward 和 RoboMeter 在评分器工厂中都取消普通处理器的末帧截断，具体时序差别见 [[algorithms/reward/topreward|TOPReward]]、[[algorithms/reward/robometer|RoboMeter]] 和 [[algorithms/reward/sarm|SARM]]。

## 从模型输出到可以恢复的分数文件

### 上层解释语义，下层维护行身份

[score_dataset](../../../lerobot/src/lerobot/rewards/scoring.py#L158)先把来源与每列描述符组成 `info`。方向 `greater_is_better` 必须为 `True`、`False` 或 `None`。每次返回的信号名集合必须与声明一致，值要是布尔、整数或浮点数组；浮点 NaN 需要显式允许。`bounds`、`unit`、`labels` 用于解释列。该层没有按上下界裁剪数值，也没有普遍排除无穷值，RA-BC 读取时另有检查。

[scoring_options](../../../lerobot/src/lerobot/rewards/scoring.py#L85)编码配置并去掉设备、发布信息和另行记录的权重来源。各适配器在 `provenance` 记录模型类型、路径、revision、评分器版本和选项。改变提示、采样间隔或预测头可能改变数值，应能从这些字段区分。路径本身不能识别同名目录里被替换的权重；要求可复现时宜固定模型版本和数据版本。

下层 [ScoreWriter](../../../lerobot/src/lerobot/datasets/scores.py#L290)处理索引、列类型与发布。例：过滤视图只含回合 7，它在原数据集占 `[1200,1205)`。评分器只返回局部帧 `[0,2,4]` 和三个分数，落盘为：

| index | episode_index | frame_index | 示例进度 |
|---:|---:|---:|---:|
| 1200 | 7 | 0 | 0.10 |
| 1202 | 7 | 2 | 0.44 |
| 1204 | 7 | 4 | 0.76 |

写入不变量为 `index = dataset_from_index + frame_index`。回合号必须是视图可见的全局 ID，局部帧号必须一维、整数、严格递增且在回合内；列长一致，三个索引名保留，跨回合列名和类型一致。这里返回 `[1200,1202,1204]` 会触发越界；用视图内的 0 代替回合 7 会触发选择检查。存储层允许稀疏结果，缺行与已有行的 NaN 在原始表里可区分。

### 恢复和覆盖各自控制什么

[存储检查](../../../lerobot/src/lerobot/datasets/scores.py#L79)要求标准本地 `LeRobotDataset`、默认 `lerobot` 存储格式、可写根目录，排除受版本保护的 Hub 快照缓存。正在录制的数据集需先[结束写入并允许读取](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L434)。评分属于单个数据集。[`add_scores`](../../../lerobot/src/lerobot/datasets/scores.py#L411)创建一个写入器，按升序遍历 `pending_episodes`。以名称 `fold` 为例：

```text
scores/
  .fold.parquet.parts/
    manifest.json
    episode-000007.parquet
    episode-000012.parquet
  fold.parquet
```

[清单](../../../lerobot/src/lerobot/datasets/scores.py#L222)包括格式、版本、名称、数据集身份、`info`、排序后的回合号以及每个回合的绝对索引范围。`resume=True` 时要求整份清单相同；已完成集合从独立文件名恢复。若第 12 回合中途出错，重启会保留第 7 回合，重算整个第 12 回合。若 SARM 已捕获异常并返回了允许的 NaN，该回合可以正常写完，恢复机制不会自动重算这些帧。

| 情形 | [准备阶段](../../../lerobot/src/lerobot/datasets/scores.py#L256)的行为 |
|---|---|
| 正式文件已存在、`overwrite=False` | 拒绝覆盖；`resume` 只处理暂存结果 |
| 有暂存且 `resume=True` | 清单相同则续算，否则报错；允许覆盖正式文件也要比清单 |
| 有暂存且 `resume=False, overwrite=False` | 拒绝丢弃已有工作 |
| `resume=False, overwrite=True` | 丢弃旧暂存，重新打分，等全部完成才替换正式文件 |

[每次发布](../../../lerobot/src/lerobot/datasets/scores.py#L143)在同目录写临时文件、同步并替换。[`finalize`](../../../lerobot/src/lerobot/datasets/scores.py#L359)要求所有选中回合完成，按回合号顺序流式合成一个 Parquet，每个非空回合一个行组，成功后再清理暂存。读者在替换前仍可读旧表。覆盖时如果只选择少数回合，新文件只包含本次集合；要补入新增回合，应单独打分后合并。

### 多工作进程和上传

同名写入器共享清单和分片目录，单文件替换不能协调两个进程的选择与清理。按[并行计算示例](../../../lerobot/examples/dataset/slurm_compute_rabc.py#L106)，每个工作进程使用独立名称、互斥的回合集合，再由一个汇总者执行 [`merge_scores`](../../../lerobot/src/lerobot/datasets/scores.py#L662)。合并核对列和 `info`、数据集归属、逐行对齐、每个行组只有一个回合、输入间没有重复回合。即使两份文件包含同一回合中互不相交的帧，也会因回合重复被拒绝。

[push_scores_to_hub](../../../lerobot/src/lerobot/datasets/scores.py#L739)单独上传完成的分数文件，支持数据集子目录、指定分支及同名覆盖检查。默认 `tag_version=True` 会把代码库数据格式版本标签指向上传提交；若只想在实验分支验证分数，还应明确是否移动该标签。整数据集上传另会[排除隐藏的评分暂存目录](../../../lerobot/src/lerobot/datasets/lerobot_dataset.py#L719)。

## 哪些变化会让旧分数失效

[load_scores](../../../lerobot/src/lerobot/datasets/scores.py#L518)检查格式与 schema 版本，核对 `repo_id`，拒绝比分数记录更小的回合数或帧数，再按当前视图筛选回合并[逐行验算全局索引](../../../lerobot/src/lerobot/datasets/scores.py#L430)。因此追加新回合可以继续读旧分数；移动起点通常会报错。若用等长新视频替换了旧视频，行号和长度仍可能对齐，这时需要靠数据版本和来源记录决定重算。恢复暂存比读已发布结果更严格，因为它会比较整份清单。

读取方式决定了怎样解释缺口：

- [`list_scores`](../../../lerobot/src/lerobot/datasets/scores.py#L619)列本地文件；`load_scores_info` 读来源和描述；`load_scores` 支持选列和回合，默认可按需下载缺少的文件。
- [`load_episode_scores`](../../../lerobot/src/lerobot/datasets/scores.py#L580)给上例返回 `[0.10, NaN, 0.44, NaN, 0.76]`。[数据集可视化入口](../../../lerobot/src/lerobot/scripts/lerobot_dataset_viz.py#L210)以 `名称:信号` 选列。曲线空白时，回看原始行可以区分跳帧和模型失败。
- [RA-BC 加权器](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L92)读原始行和方向描述，按全局 `index` 查当前与未来端点。上例若 `chunk_size=1`，从 1200 看向 1201 会走缺失权重；若为 2，就得到 $0.44-0.10=0.34$。最终训练还要求策略能返回一维逐样本损失。完整推导与 ACT、π₀ 的适配差异见 [[algorithms/reward/weighting|RA-BC]]。

增加一种奖励模型时，可以据此分清改动范围：只有训练目标发生变化，主要检查 `forward`、时间偏移和处理器；改变某帧能看到哪些画面，需要更新评分适配器及来源版本；改变帧身份或合并规则，则要同时检查评分存储、可视化与样本加权这三类读者。
