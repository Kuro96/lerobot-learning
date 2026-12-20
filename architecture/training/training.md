# 一次训练步里，谁在读数据，谁在更新权重
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/training/distributed|下一章：数据并行与分片]]

假设每个进程取 8 个样本，4 个数据并行进程一起训练，每 3 个微批累积一次梯度。进度条走到 12 时，训练器按 384 个样本计账，优化器有 4 次更新机会。若其中一次因溢出跳过，学习率调度器已经走了 12 步，指数移动平均（EMA）只接到 3 次更新。此时给一次实验标注“训练 12 步”，还需要写明它用的是哪一个计数器。

从 [训练入口 `main`](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L1059) 到 [`train` 的循环](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L845)，脚本把同一条离线训练路径交给策略或可训练的奖励模型。读这段代码有两个切入点：启动时追踪对象归谁管理；进入循环后追踪每个对象在哪个时刻改变状态。在线采集、回放和异步更新有另一套时间关系，见 [[architecture/training/reinforcement|强化学习]]。

## 启动时的依赖顺序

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

这里有四条影响扩展方式的依赖。

**训练对象决定数据窗口。** [`TrainPipelineConfig.trainable_config`](../../../lerobot/src/lerobot/configs/train.py#L223) 先返回已填入的 `reward_model`，否则返回 `policy`。配置应当只指定一个目标；[`validate`](../../../lerobot/src/lerobot/configs/train.py#L318) 显式拦住了两者皆空的情况，同时填入时上述属性优先选择奖励模型。实例化模型之前，数据工厂就会把配置指定的观测、动作和奖励帧偏移除以数据集帧率，换成相对时间。例如 25 Hz 下，`[0,1,2,3]` 对应 `[0,0.04,0.08,0.12]` 秒。[`resolve_delta_timestamps`](../../../lerobot/src/lerobot/datasets/factory.py#L64) 用重命名后的键判断特征类型，再用原始列名向数据集请求窗口。改动作块长度时，要一起核对数据窗口和模型输出头。

**运行设备先于数据，数据先于模型。** [脚本初始化](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L545)解析进程拓扑、设置种子、cuDNN 和 TF32，然后由主进程先构造数据集，其余进程在屏障之后构造各自的实例。共享缓存时可以复用下载结果；进程持有各自的读取器。策略分支把 `ds_meta` 和 `rename_map` 交给 `make_policy`；[奖励分支](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L598)把统计量和元数据交给 `make_reward_model`，再检查 `is_trainable`，零样本推理模型在此停止。奖励训练还会拒绝 PEFT。

**参数集合先于优化器，优化器先于分片。** [装配 PEFT](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L625)后，策略已经具有实际要训练的参数。[优化器工厂](../../../lerobot/src/lerobot/optim/factory.py#L41)据此建立参数组，再与模型一道交给 `accelerator.prepare`。先建优化器再注入适配器，会让新增矩阵没有对应的更新位置。FSDP2 又要求能把这些组映射到分片后的参数；EMA 则在 `prepare` 后才克隆可训练参数。细节见 [[architecture/training/distributed|数据并行与 FSDP2]] 和 [[algorithms/training/adaptation|冻结与微调]]。

**续训把对象构造分成两段。** [第一阶段](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L717)先还原已经消费的微批数，才能定位采样器。第二阶段在模型与优化器均已准备好后装入分片状态。普通完整权重在模型工厂里已经加载；含 DCP 的续训分支将权重加载推迟到第二阶段。最后才从解包后的模型读取配置并创建样本权重计算器。具体文件及恢复边界见 [[architecture/training/checkpoints|检查点与重现]]。

## 数据进入训练循环之前

### 留出的是整段轨迹

[`make_train_eval_datasets`](../../../lerobot/src/lerobot/datasets/factory.py#L230)先构造完整数据集。`eval_split=0` 时直接返回它；取正值时，代码按每个 episode 的首个任务名分组，缺任务时用空字符串。每组保留原始顺序，把末尾 $\lceil n_t f\rceil$ 个 episode 划给验证集，$f$ 是 `eval_split`，$n_t$ 是这组的轨迹数。两边重新构造带有相同时间窗口的 `LeRobotDataset`，验证侧关闭图像变换。这能隔开同一条示教中高度重叠的相邻动作块。

若任务 A 有 9 条轨迹，B 只有 1 条，$f=0.2$，验证集拿到 A 的后 2 条和 B 的唯一一条。训练集还剩 A 的 7 条，构造能成功；B 的验证损失在测跨任务泛化。只有所有组加起来都没有训练轨迹时，工厂才会报错。还要对照采集顺序：末尾集中出现新场景时，验证分布会随着分组方式改变。

[`DatasetConfig`](../../../lerobot/src/lerobot/configs/default.py#L114)要求 $0\le f<1$，并拒绝流式读取与非零留出比例的组合。[训练配置](../../../lerobot/src/lerobot/configs/train.py#L381)要求 `eval_steps>0` 时有留出数据。反方向值得看一眼：即使 `eval_steps=0`，正的 `eval_split` 仍会切走这些轨迹。

### 两种读取路径只有一个分配者

| 环节 | 可按索引读取的数据集 | 流式数据集 |
|---|---|---|
| 可见样本 | `EpisodeAwareSampler` 按轨迹裁去头尾，必要时把绝对索引转成子集索引 | 数据集按 `dp_rank` 和 `dp_world_size` 分配轨迹，再在进程内分配给工作进程 |
| 打乱与分配 | 各进程用相同的种子和 epoch 生成全局排列，准备后的加载器按批分配 | 数据集管理采样计划；训练加载器绕开 `prepare`，避免二次分配 |
| 设备搬运 | 由准备后的加载器处理 | 取出批次后显式 `send_to_device`，CUDA 时传 `non_blocking=True` |
| 恢复位置 | 上次的全局排列及帧偏移 | 本进程已消费的样本数 |

具体分岔在 [`make_dataloaders`](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L344) 和 [`prepare` 参数列表](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L728)。流式路径把工作进程数限制在本进程拥有的轨迹数附近，若分配后没有帧就要求缩小数据并行规模。索引路径里，`shuffle=False` 是加载器的开关；采样器自己设了 `shuffle=True`。两种路径的时间窗口构造和读取代价分别见 [[architecture/data/reading|按索引读取]]、[[architecture/data/streaming|流式读取]]。

[`DataLoader` 构造](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L441)保留尾批，只有元数据声明语言列时才切换到 `lerobot_collate_fn`。有工作进程时才配置预取、持久工作进程和多进程启动方式。提供 `seed` 时，加载器用独立的生成器，重建迭代器就能少消耗一段原本供模型采噪声的随机序列。[`cycle`](../../../lerobot/src/lerobot/utils/utils.py#L284)在耗尽时重新调用 `iter`，新一轮可产生新的排列和增强；它不会缓存整轮已解码的张量。

### 一张相机图像怎样到达策略

以训练样本中的一张 RGB 图为例，拼批后是形如 `[8,3,H,W]` 的张量。实际路径中有两种增强位置：

1. 使用 `dataloader` 后端时，[数据工厂](../../../lerobot/src/lerobot/datasets/factory.py#L122)把变换装到训练集。选择 `gpu` 后端时，[脚本创建独立的增强步骤](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L123)，从元数据相机键中排除深度键，种子为 `seed + process_index`（给定种子时）。如果数据集已经挂有变换，创建该步骤会报错。
2. [训练循环](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L847)直接对批字典调用增强步骤的 `observation`。假设原始列名是 `image`，此时若先走标准批次转换，它可能在重命名前就被筛掉。直接传字典可保留这类原始键和自定义列。
3. 训练和留出验证随后共用 [`_preprocess_dataset_batch`](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L157)：按原始相机键检查，仅将仍为 `uint8` 的张量转成浮点并除以 255，然后重命名，再调用策略预处理器。若增强已经给出浮点图像，这里会保留其数值尺度。

名称和统计量必须一起迁移。[处理器装配](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L641)在新任务微调时用 `rename_stats` 映射当前数据集的统计量；从已保存的处理器加载时还会覆盖设备、特征、归一化映射和重命名规则。若语言微调指定了 `recipe`，且本次是新训练，则按当前配方重建处理器。续训时保留检查点中的统计量，例如已补齐到最大状态宽度的向量。用原始 6 维统计量覆盖已扩展到更高维的处理器，可能直到第一个批次归一化才暴露维度错误。详见 [[architecture/core/processors|处理器流水线]]。

## 以动作块为例，找出损失的分母

[`update_policy`](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L217)先切到 `train()`，重置可用的 CUDA 峰值计数，按需从处理后的批次计算样本权重。随后进入 `accumulate(policy)` 和 `autocast()`。训练器只要求普通分支的 `policy(batch)` 返回一个能反传的标量和记录用的字典；如何消去时间维、动作维和无效位置，由策略决定。

例如 [ACT 的前向](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L140)接收目标动作 `[B,T,D]` 与 `pad.time.action` `[B,T]`。把后者取反并扩到 `[B,T,1]` 得有效掩码 $m$，预测为 $\hat a$，重建项为

$$
L_{\mathrm{ACT},1}=
\frac{\sum_{b,t,d}m_{bt}\lvert a_{btd}-\hat a_{btd}\rvert}
{\max(1,D\sum_{b,t}m_{bt})}.
$$

训练中启用 VAE 且得到后验参数时，再加按样本平均的 `kl_weight × KL`。`B=8,T=4,D=6` 且总共有 5 个填充时间步，重建项分母就是 $(32-5)\times6=162$。启动信息仍记 8 个样本；一个样本可以提供多个有效动作目标。

[加权分支](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L237)则要求 `policy(batch, reduction="none")` 返回 `[B]` 的损失 $\ell$，并严格要求权重 $w$ 同形。`[B,1]` 和 `[B]` 相乘可能广播成 `[B,B]`，所以检查发生在乘法之前。最终

$$
L_{\mathrm{weighted}}=\frac{1}{B}\sum_{b=1}^{B}w_b\ell_b.
$$

这里用样本数作分母。若两条样本的损失为 1 和 3，权重为 1 和 2，结果是 3.5；若改成除以权重和会变成 $7/3$，连同梯度尺度一起改变。RA-BC 在[构造权重计算器](../../../lerobot/src/lerobot/utils/sample_weighting.py#L150)时还要读 `chunk_size`、数据集和分数名称。ACT 虽有动作块长度，当前 `forward` 签名却只接收 `batch`；直接选择这个加权分支会在传入 `reduction` 时失败。可比较 [[algorithms/reward/weighting|样本加权]]。

**即使全 1 权重，也要先核对策略的归约方式。** [π0](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1142)先裁回真实动作宽度，再屏蔽无效时间步。设有两条样本，第一条有一个有效时间步，平均损失 1；第二条有三个，平均损失 3，动作宽度相同。默认标量按有效元素汇总，得到 $(1+3\times3)/4=2.5$。逐样本分支先得到 `[1,3]`，再经 [`UniformWeighter`](../../../lerobot/src/lerobot/utils/sample_weighting.py#L200)取平均得到 2。要分辨新加权方法的收益来自哪里，可以分别比较默认分支、全 1 分支和真实权重分支。

## 微批结束、梯度同步、参数改变

设 $B$ 为本地批量，$P$ 为数据并行进程数，$K$ 为累积微批数。若每批等大，各进程按样本平均损失，同一窗口内参数保持固定，则裁剪前聚合梯度为

$$
g=\frac{1}{PK}\sum_{r=1}^{P}\sum_{j=1}^{K}\nabla_\theta L_{rj},
\qquad B_{\mathrm{eff}}=BPK.
$$

该式中的 $L_{rj}$ 是策略返回或训练器加权后的局部标量。假设每个局部损失按有效动作数归约，局部有 2 个和 10 个有效动作的两批在上式中仍各占一份。若目标是按整个窗口的有效动作数平均，就需要传递各批的分子和分母；只调大 `gradient_accumulation.steps` 无法改变这层语义。

[`accelerator.backward` 之后的顺序](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L262)决定了哪些状态向前走。以 $B=8,P=4,K=3$，从空梯度开始为例：

| 微批结束时 | 累计样本计数 | 梯度与优化器 | 调度器累计调用 | 成功更新数 |
|---|---:|---|---:|---:|
| 1 | 32 | 保留第一份梯度 | 1 | 0 |
| 2 | 64 | 再累积一份 | 2 | 0 |
| 3 | 96 | 完成同步，按需裁剪，成功更新并清梯度 | 3 | 1 |
| 4、5 | 160 | 开始下一窗口并累积 | 5 | 1 |
| 6 | 192 | 假设 fp16 溢出，跳过更新，清梯度 | 6 | 1 |

脚本每轮都调用准备后的 `optimizer.step()` 和 `zero_grad()`，累积期间由包装器抑制实际操作。`grad_clip_norm>0` 且 `sync_gradients` 为真时才裁剪，传入完整 `policy.parameters()`。进程内可选的 `lock` 只围住 `step()`；正常主循环没有传入这个锁。分布式同步由并行引擎管理。

[`optimizer_step_was_skipped`](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L278)只在同步点刷新，因此代码把该值与 `sync_gradients` 一起判断。每个微批都会推进已配置的调度器；只有同步并成功更新，才解包模型、执行可选的 `update()`，再做 `ema.step()`。这使目标网络和 EMA 都跟随实际权重。若优化器的学习率恰好为零，更新仍可能被计为成功。更完整的数值过程见 [[algorithms/training/optimization|优化器、精度与平均权重]]。

[`sync_with_dataloader=False`](../../../lerobot/src/lerobot/configs/accelerator.py#L286)使累积窗口可以跨越数据轮次。主循环按 `range(step, cfg.steps)` 停止，[末尾直接进入发布及清理](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L1017)。例如总共 11 个微批、每 3 批更新一次，最后 2 批会参与损失记录和调度，却没有第 4 次更新机会。若希望每一批都反映在最终权重中，规划总步数和存档频率时都要考虑 $K$。

## 同一步上的日志、验证、存档和环境评估

[循环完成一次 `update_policy` 后](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L870)，先把 `step` 和 `train_tracker` 加一，再依次检查四件事。它们是独立的条件分支；同一步能全部触发。

| 条件 | 执行者和权重 | 这个数值回答的问题 |
|---|---|---|
| `log_freq>0` 且整除步数 | 所有进程聚合，主进程输出 | 上个日志窗口的优化目标、速度、内存和更新情况如何？ |
| `eval_steps>0` 且整除步数，有验证加载器 | 全进程，实时权重，`eval()`、无梯度和自动精度 | 在被留出的轨迹上，策略默认前向返回多大损失？ |
| 允许保存，且到周期或最后一步 | 全进程进入保存，主进程更新 `last`，可选上传 | 哪个时刻的模型和训练状态可供后续使用？ |
| 有环境，`env_eval_freq>0` 且整除步数 | 主进程，启用 EMA 时临时替换权重，其余进程等待 | 将动作送回环境后能否完成任务？ |

[留出验证](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L903)逐批调用默认的 `policy(eval_batch)`，先取进程内批均值，再对进程求均值。它跳过训练增强、样本加权和 EMA 交换。ACT 的 [VAE 编码分支](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L416)要求 `self.training`，验证时[以全零潜变量代替后验采样](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L461)，损失只剩重建项。π0 的默认前向仍[采样噪声和时间](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1136)，这也会给验证曲线带来波动。

`max_eval_samples` 还有一处容易影响比较的细节。[验证索引选择](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L473)先按策略裁掉轨迹头尾，在可取 `hf_dataset` 的分支，按 `task_index` 为每个任务取最前面的 $\max(1,\lfloor M/N_{\rm task}\rfloor)$ 帧。比如 5 个任务、上限设为 3，每个任务都有帧时实际取 5 帧；某个任务可用帧少时，剩余额度也没有再分配。报告验证结果时，应写明覆盖的任务和帧数。

[环境评估](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L958)每次进入上下文才建环境，结束时通过 [`finally`](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L109)关闭。策略处理器和环境处理器在这里一起使用，输出包括累计奖励、成功率和视频。分片模型需要多进程共同完成前向，训练配置会拒绝只让主进程执行的环境评估。具体评估口径见 [[architecture/runtime/evaluation|评估]]。

## 从日志定位偏差

[`MetricsTracker`](../../../lerobot/src/lerobot/utils/logging_utils.py#L148)用 `steps × batch_size × dp_world_size` 推算样本数，用数据集总帧数折算 epoch，再用平均轨迹长度折算 episode。假设可用采样位置因裁边从 1,000 降到 960，处理 960 个样本时，按 1,000 帧计算的 `epochs` 只有 0.96。尾批补齐、重复帧和一个动作窗口中的多个时间点都会使这个计数与“见过多少唯一帧”不同。

日志窗口内有两种归约方式。[脚本预先注册的指标](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L798)先在本地取窗口均值，损失再跨进程平均，加载、预处理、更新、整步耗时和显存则取各进程均值中的最大值。假设两个进程交替变慢，耗时分别为 `[1,3]` 和 `[3,1]` 秒，日志会给出最大窗口均值 2 秒。按每步先取最慢进程再平均会得到 3 秒。脚本用 `BP / step_s.avg` 报吞吐，`step_s` 在日志、验证和保存之前截止；用它估计整场实验时长还需加上这些周期任务。

策略输出则经 [`update_metrics` 与 `reduce_across_ranks`](../../../lerobot/src/lerobot/utils/logging_utils.py#L191)按名称收集数值的和与次数。只在一个进程出现两次的子损失，分母就是 2；缺少该监督的批次无需补零。布尔、列表、张量和已由训练器注册的同名字段会被跳过。因此 π0 的 `loss_per_dim` 列表不会自动变成一组标量曲线。`grad_norm` 还只记录发生裁剪且成功更新的批次，`lr` 记录调度之后第一个参数组的值。诊断“损失仍在变化，参数却很少动”时，先按累积间隔对齐成功更新、缩放值和 EMA 计数，再到对应策略查有效掩码与参数组。
