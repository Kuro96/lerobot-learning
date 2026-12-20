# 训练循环：启动装配、数据流与周期任务编排

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/training/index|训练与分布式卷]] · [[architecture/training/distributed|下一章：数据并行与 FSDP2]]

LeRobot 的离线训练入口从 `main` 推进至核心 `train` 循环，以统一管线同时支持策略模型与可训练奖励模型（[lerobot_train.py#L1059](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L1059)，[lerobot_train.py#L845](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L845)）。在实际训练中，微批步数、累计样本数、梯度同步次数、学习率调度步与指数移动平均（EMA）更新步各自独立计数——例如 4 卡数据并行、每卡批大小 8、每 3 微批累积一次梯度时，12 个微批对应 384 个样本、12 次调度器推进、最多 4 次优化器更新；若其中 1 次因混合精度溢出跳过，EMA 则仅更新 3 次。本章沿“启动装配 → 数据准备 → 损失与梯度同步 → 周期任务与日志归约”追踪离线训练的全部状态流转（在线强化学习路径另见 [[architecture/training/reinforcement|在线强化学习]]）。

## 1. 启动装配的依赖顺序

离线训练的初始化过程存在严格的前后依赖，任一环节错序都会破坏参数注册、分片映射或断点恢复：

```mermaid
flowchart TD
    C["解析配置、validate"] --> A["创建 Accelerator 和 ParallelDims"]
    A --> D["设种子、构造训练集和留出集"]
    D --> M["创建策略或奖励模型"]
    M --> P["按需注入 PEFT，装配处理器"]
    P --> O["在原始参数上建立优化器、调度器"]
    O --> B["续训第一阶段：步数和随机状态"]
    B --> L["采样器、DataLoader"]
    L --> F["确定分片单元，prepare"]
    F --> E["注册分片入口，创建 EMA"]
    E --> R["续训第二阶段：分片权重和训练状态"]
    R --> W["样本权重、指标、迭代器"]
    W --> T["读取微批并训练"]
```

装配顺序由四条核心依赖关系约束：

1. **训练对象决定时间窗口**：`TrainPipelineConfig.trainable_config` 在 `reward_model` 非空时优先返回奖励模型配置，否则返回 `policy`；配置校验会拒绝两者皆空的情形（[train.py#L223](../../../lerobot/src/lerobot/configs/train.py#L223)，[train.py#L318](../../../lerobot/src/lerobot/configs/train.py#L318)）。数据集实例化前，窗口解析器先根据重命名后的键识别特征类型，再按数据集帧率将配置中的帧偏移换算为秒数（如 25 Hz 下 `[0,1,2,3]` 换算为 `[0, 0.04, 0.08, 0.12]` 秒），最后用原始列名向数据集请求时间窗（[factory.py#L64](../../../lerobot/src/lerobot/datasets/factory.py#L64)）。
2. **运行环境先于数据，数据先于模型**：脚本先初始化并行拓扑、随机种子、cuDNN 与 TF32，随后由主进程率先构造数据集以复用缓存，其余进程经屏障同步后再创建各自读取器（[lerobot_train.py#L545](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L545)）。策略分支将数据集元数据与重命名映射传入 `make_policy`；奖励分支则调用 `make_reward_model` 并校验 `is_trainable`（拒绝零样本推理奖励模型与 PEFT 注入；[lerobot_train.py#L598](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L598)）。
3. **参数集合先于优化器，优化器先于分片**：PEFT 适配器必须在构建优化器前完成注入，否则新增低秩矩阵无法进入参数组（[lerobot_train.py#L625](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L625)，[optim/factory.py#L41](../../../lerobot/src/lerobot/optim/factory.py#L41)）。优化器与模型共同交由 `accelerator.prepare` 完成并行封装，FSDP2 需将参数组映射至分片张量，而 EMA 在 `prepare` 之后才克隆可训练参数（详见 [[architecture/training/distributed|数据并行与 FSDP2]] 与 [[algorithms/training/adaptation|冻结与适配]]）。
4. **两阶段断点续训**：续训第一阶段先恢复已消费微批步数与随机状态以定位采样器，待模型与优化器经 `prepare` 装配就绪后，第二阶段再载入分布式分片权重（DCP）及优化器状态，最后基于解包后的模型配置构造样本加权器（[lerobot_train.py#L717](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L717)，详见 [[architecture/training/checkpoints|检查点与恢复]]）。

## 2. 训练前的数据划分、加载与预处理

### 2.1 按整条回合划分留出验证集

当 `eval_split`（记为 $f$）大于 0 时，数据工厂先构造完整数据集，再按每条回合的首个任务名分组（无任务名归入空串组），在保留原始采集顺序的前提下将各组末尾 $\lceil n_t f \rceil$ 条回合划归验证集，其中 $n_t$ 为该组回合总数（[factory.py#L230](../../../lerobot/src/lerobot/datasets/factory.py#L230)）。训练集与验证集随后使用相同时间窗重建，验证集关闭图像增强，从而避免同一回合内高度重叠的相邻动作块造成数据泄漏。

> [!WARNING] 留出划分的两处边界行为
> 1. **小任务归入验证集**：若任务 A 有 9 条回合、任务 B 仅有 1 条且 $f=0.2$，验证集将取走 A 末尾 2 条与 B 的唯一 1 条，训练集仅剩 A 的 7 条；此时构造仍会成功，但 B 的验证损失衡量的是零样本跨任务泛化。仅当全部组均无剩余训练回合时工厂才会报错。
> 2. **配置约束不对称**：配置要求 $0 \le f < 1$，禁止流式数据与非零 `eval_split` 联用，并要求 `eval_steps > 0` 时存在留出集（[default.py#L114](../../../lerobot/src/lerobot/configs/default.py#L114)，[train.py#L381](../../../lerobot/src/lerobot/configs/train.py#L381)）；反过来，即使设 `eval_steps = 0`，正的 `eval_split` 仍会从训练集中切走对应回合。

### 2.2 索引式与流式加载器的单一分配原则

为防止多进程下样本被二次切分，索引式数据集与流式数据集在采样与分发上采取互斥的分工设计（[lerobot_train.py#L344](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L344)，[lerobot_train.py#L728](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L728)）：

| 环节 | 索引式数据集（Map-style） | 流式数据集（Streaming） |
|---|---|---|
| 可见样本与裁剪 | `EpisodeAwareSampler` 执行首尾帧裁剪与子集索引映射 | 按 `dp_rank` 与 `dp_world_size` 静态切分回合，再在进程内分给各 worker |
| 打乱与分发 | 各进程基于相同种子与轮次生成全局排列，经 `prepare` 后的加载器按批分发（加载器自身 `shuffle=False`） | 数据集内部管理采样计划，训练加载器绕过 `prepare` 以避免二次切分 |
| 设备搬运 | 由 `prepare` 封装的加载器自动完成 | 取出批次后显式调用 `send_to_device`（CUDA 下设 `non_blocking=True`） |
| 断点恢复依据 | 全局排列轮次与帧偏移 | 本进程已消费样本数 |

`DataLoader` 默认保留不完整尾批，仅在元数据声明语言列时切换为 `lerobot_collate_fn`；工作进程数大于 0 时才启用预取、持久化进程与多进程启动策略（[lerobot_train.py#L441](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L441)）。当显式指定 `seed` 时，加载器持有独立随机数生成器，避免重排迭代消耗模型噪声采样序列。外层 `cycle` 迭代器耗尽时重新调用 `iter` 以生成新一轮排列与增强，不缓存整轮解码张量（[utils.py#L284](../../../lerobot/src/lerobot/utils/utils.py#L284)）。两种底层读取机制详见 [[architecture/data/reading|多模态时间窗]] 与 [[architecture/data/streaming|流式训练]]。

### 2.3 图像增强、重命名与统计量迁移

以批形状 `[8, 3, H, W]` 的 RGB 图像为例，进入策略前向的预处理遵循严格顺序：

1. **增强执行位置**：`dataloader` 后端将图像变换挂载到训练集内部（[factory.py#L122](../../../lerobot/src/lerobot/datasets/factory.py#L122)）；`gpu` 后端在训练脚本中构造独立增强步骤，自动排除元数据中的深度相机键并以 `seed + process_index` 设种子（若数据集已自带变换则报错；[lerobot_train.py#L123](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L123)）。
2. **重命名前的原字典增强**：主循环在批次重命名前直接对原始批字典执行 `observation` 增强，保留尚未映射的原始相机键与自定义列（[lerobot_train.py#L847](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L847)）。
3. **统一浮点归一化与重命名**：训练与留出验证共用 `_preprocess_dataset_batch`，仅将仍为 `uint8` 的原始相机图像转为浮点并除以 255（保留已转为浮点的增强输出尺度），随后执行键重命名并送入策略预处理器（[lerobot_train.py#L157](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L157)）。

> [!NOTE] 处理器统计量在微调与续训中的覆盖规则
> 新任务微调时，处理器装配会通过 `rename_stats` 将当前数据集统计量映射到目标键名；加载已有处理器时还会按需覆盖设备、特征规格、归一化映射与重命名规则；新训练若指定语言 `recipe` 则按配方重建处理器（[lerobot_train.py#L641](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L641)）。断点续训则保留检查点既有统计量（包括已补齐到最大维度的统计向量），避免以低维原始统计覆盖已扩展处理器引发维度不匹配（详见 [[architecture/core/processors|处理器流水线]]）。

## 3. 损失归约与梯度同步契约

`update_policy` 依次将模型切至 `train()`、重置 CUDA 峰值显存统计、按需计算样本权重，并在 `accumulate(policy)` 与 `autocast()` 上下文中执行前向与反向传播（[lerobot_train.py#L217](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L217)）。

### 3.1 普通标量路径与逐样本加权路径

在默认无加权路径下，训练器只要求 `policy(batch)` 返回可反传标量损失与日志字典，时间与动作维度的掩码归约由策略内部自行决定。例如，ACT 对 `[B, T, D]` 目标动作结合有效掩码 $m = \neg\text{pad.time.action}$ 按全批有效标量数归约 $L_1$ 重建损失，启用 VAE 时再叠加按样本平均的 `kl_weight * KL`（[modeling_act.py#L140](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L140)）：

$$
L_{\mathrm{ACT},1} = \frac{\sum_{b,t,d} m_{bt} \lvert a_{btd} - \hat{a}_{btd} \rvert}{\max\!\bigl(1, D \sum_{b,t} m_{bt}\bigr)}.
$$

例如当 $B=8, T=4, D=6$ 且批内含 5 个补齐时间步时，重建项分母为 $(32 - 5) \times 6 = 162$，而训练日志仍按 8 个样本计数。

启用样本加权后，训练器改调 `policy(batch, reduction="none")`，严格校验返回损失 $\ell$ 与样本权重 $w$ 均为一维 `[B]` 张量（防止 `[B, 1]` 与 `[B]` 隐式广播为 `[B, B]`），再以批大小 $B$ 为分母计算加权均值（[lerobot_train.py#L237](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L237)）：

$$
L_{\mathrm{weighted}} = \frac{1}{B} \sum_{b=1}^{B} w_b \ell_b.
$$

以 $B$（而非 $\sum_b w_b$）作分母可保持梯度尺度与批间权重差异：例如两样本损失为 1 与 3、权重为 1 与 2 时，加权损失为 3.5（若除以权重和则为 $7/3$）。

> [!WARNING] 加权接口兼容与归约切换
> 构造 RA-BC 加权器仅检查策略具备 `chunk_size`（[sample_weighting.py#L150](../../../lerobot/src/lerobot/utils/sample_weighting.py#L150)），但 `ACTPolicy.forward` 仅接受 `batch` 参数，接入加权路径会在传入 `reduction` 时失败。支持 `reduction="none"` 的 π0（[modeling_pi0.py#L1142](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1142)）在启用全 1 权重（`UniformWeighter`，[sample_weighting.py#L200](../../../lerobot/src/lerobot/utils/sample_weighting.py#L200)）时，会从全批有效元素平均切换为逐样本平均——若两样本分别有 1 和 3 个有效步、均值误差为 1 和 3，默认标量路径得 $(1 + 9)/4 = 2.5$，全 1 加权路径得 $(1 + 3)/2 = 2$（详见 [[algorithms/foundations/objectives|训练目标与损失归约]] 与 [[algorithms/reward/weighting|RA-BC]]）。

### 3.2 梯度累积、同步与状态推进时序

设单卡批大小为 $B$、数据并行进程数为 $P$、梯度累积微批数为 $K$。当各微批等大且窗口内参数冻结时，裁剪前聚合梯度与等效批大小为：

$$
g = \frac{1}{PK} \sum_{r=1}^{P} \sum_{j=1}^{K} \nabla_\theta L_{rj}, \qquad B_{\mathrm{eff}} = BPK.
$$

此处 $L_{rj}$ 为单卡局部标量损失；即使局部损失按有效动作数归约，不同微批之间仍按 $1/(PK)$ 等权平均，增大 `gradient_accumulation.steps` 并不会改为跨微批联合汇总有效分母。

反向传播后的状态推进遵循严格顺序（[lerobot_train.py#L262](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L262)）。以 $B=8, P=4, K=3$ 为例：

| 微批步 `step` | 累计样本数 | 梯度与优化器动作 | 调度器推进次数 | 成功更新次数 |
|---:|---:|---|---:|---:|
| 1 | 32 | 保留第 1 份梯度 | 1 | 0 |
| 2 | 64 | 累加第 2 份梯度 | 2 | 0 |
| 3 | 96 | 同步梯度、按需裁剪、执行更新并清零 | 3 | 1 |
| 4、5 | 160 | 开启下一累积窗口 | 5 | 1 |
| 6 | 192 | 假设 FP16 溢出：跳过更新并清零 | 6 | 1 |

每轮微批均调用封装后的 `optimizer.step()` 与 `zero_grad()`，非同步步由加速器抑制实际参数写入；仅在 `sync_gradients=True` 且 `grad_clip_norm > 0` 时对完整 `policy.parameters()` 执行梯度裁剪（函数签名预留的可选 `lock` 仅包裹 `step()`，常规主循环未传入）。

由于 `optimizer_step_was_skipped` 仅在同步步刷新，代码将它与 `sync_gradients` 联合判断：每个微批都会推进学习率调度器，而解包后的可选 `policy.update()` 与 `ema.step()` 仅在“同步且未跳过”时触发，保证目标网络与 EMA 严格跟随有效权重变化（学习率为 0 时的同步更新仍计为成功；数值细节见 [[algorithms/training/optimization|优化与精度]]；[lerobot_train.py#L278](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L278)）。

> [!NOTE] 跨轮次累积与末段未提交微批
> 加速器默认 `sync_with_dataloader=False`，允许梯度累积窗口跨越数据轮次边界（[accelerator.py#L286](../../../lerobot/src/lerobot/configs/accelerator.py#L286)）。主循环按 `range(step, cfg.steps)` 结束并直接进入发布与清理阶段（[lerobot_train.py#L1017](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L1017)）。例如总微批数为 11、每 3 批累积一次时，最后 2 批会推进损失日志与调度器，但不会触发第 4 次权重更新；规划总步数与保存周期时应取 $K$ 的整数倍。

## 4. 同一步上的周期任务编排

每次 `update_policy` 完成后，主循环先将 `step` 与 `train_tracker` 递增，随后按固定顺序独立检查四类周期任务——在同一训练步上，四项条件可以同时命中（[lerobot_train.py#L870](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L870)）：

| 周期任务 | 触发条件 | 执行主体与生效权重 | 观测语义 |
|---|---|---|---|
| 训练日志 | `log_freq > 0` 且整除 `step` | 全进程聚合，主进程打印 | 上一日志窗口内的损失、吞吐、显存与更新统计 |
| 留出验证 | `eval_steps > 0` 且整除 `step`（有留出集） | 全进程，实时权重（`eval()`、无梯度与 autocast） | 留出轨迹上的默认标量验证损失 |
| 检查点保存 | 允许保存，且到保存周期或最后一步 | 全进程协同写盘，主进程刷新 `last` 并按需上传 | 持久化推理产物与可恢复训练状态 |
| 环境评估 | 有环境且 `env_eval_freq > 0` 且整除 `step` | 主进程执行（启用 EMA 时临时切换为 EMA 权重），其余进程屏障等待 | 闭环任务成功率、累计奖励与录屏 |

留出验证逐批调用默认 `policy(eval_batch)`，先求本地批均值再跨进程平均，不执行训练增强、样本加权或 EMA 权重切换（[lerobot_train.py#L903](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L903)）。因此，ACT 在验证模式下会跳过 CVAE 编码分支而输入全零潜变量，仅返回重建项（[modeling_act.py#L416](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L416)，[modeling_act.py#L461](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L461)）；π0 的验证前向仍随机采样噪声与流时间，会给验证曲线带来采样方差（[modeling_pi0.py#L1136](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1136)）。

> [!NOTE] `max_eval_samples` 的任务配额与环境评估资源边界
> 设定 `max_eval_samples = M` 且可访问 `hf_dataset` 时，验证索引先执行策略首尾帧裁剪，再按 `task_index` 为每个任务取前 $\max(1, \lfloor M / N_{\mathrm{task}} \rfloor)$ 帧；若 5 个任务设 $M=3$，实际覆盖 5 帧，且短任务未用完的配额不向其他任务再分配（[lerobot_train.py#L473](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L473)）。
>
> 环境评估在上下文内按需创建仿真环境，退出时经 `finally` 释放资源，并同时装配策略与环境处理器（[lerobot_train.py#L958](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L958)，[lerobot_train.py#L109](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L109)）。由于 FSDP2 分片模型要求全进程参与前向，训练配置会拒绝在分片模式下仅由主进程执行环境评估（评测口径详见 [[architecture/runtime/evaluation|仿真评测]]）。

## 5. 日志指标归约与异常排查

`MetricsTracker` 按 `steps * batch_size * dp_world_size` 推算累计样本数，再除以数据集总帧数与平均回合长度分别折算 `epochs` 与 `episodes`（[logging_utils.py#L148](../../../lerobot/src/lerobot/utils/logging_utils.py#L148)）。若首尾裁边使可用锚点从 1,000 降至 960，完整遍历一轮后日志中的 `epochs` 仅显示 0.96；尾批补齐、重复采样与多步动作窗口同样会使该计数偏离“唯一访问帧数”。

训练日志包含两套不同的跨进程归约口径：
- **训练器预注册指标**：先在各进程本地求窗口均值，随后 `loss` 跨进程取均值，而数据加载、预处理、更新、整步耗时 `step_s` 与显存峰值跨进程取各进程均值中的最大值（[lerobot_train.py#L798](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L798)）。例如两进程在连续两步的耗时分别为 `[1, 3]` 秒与 `[3, 1]` 秒时，各进程窗口均值均为 2 秒，日志报出 2 秒（而非逐微批取慢节点再平均得到的 3 秒）。吞吐量按 `BP / step_s.avg` 估算，未计入周期性的日志、验证与保存开销。
- **策略自定义指标**：经 `update_metrics` 与 `reduce_across_ranks` 按键名分别累加数值总和与有效出现次数，因此仅在单个进程出现两次的子损失以 2 为分母，缺失批次不补零；布尔值、列表、张量以及与训练器预注册同名的字段会被跳过（如 π0 的 `loss_per_dim` 列表不会自动拆分为标量曲线；[logging_utils.py#L191](../../../lerobot/src/lerobot/utils/logging_utils.py#L191)）。

此外，`grad_norm` 仅在发生梯度裁剪且更新成功的步上记录，`lr` 仅反映调度后第一个参数组的学习率。排查“损失变化但参数几乎不动”时，应先按梯度累积间隔对齐成功更新计数、混合精度缩放系数与 EMA 步数，再进入具体策略核查有效损失掩码与各参数组学习率。
