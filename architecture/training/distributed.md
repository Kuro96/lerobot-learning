# 数据并行与 FSDP2：进程拓扑、参数分片与梯度同步

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/training/index|训练与分布式卷]] · [[architecture/training/training|上一章：训练循环]] · [[architecture/training/checkpoints|下一章：检查点]]

离线训练通过数据并行将一个训练步的样本分配给多个进程，并在更新参数前汇总各进程的梯度。数据并行组内的进程编号（rank）决定每个进程读取哪一份数据，分片组的规模则决定每个进程常驻多少参数及相应的优化器状态。LeRobot 0.7.2 的训练入口 `lerobot_train.py` 先通过 `make_accelerator` 确定进程拓扑，再由 `accelerator.prepare` 封装模型与优化器。

## 1. 并行配置与进程坐标

训练入口从环境变量 `WORLD_SIZE` 读取启动的总进程数 $W$，缺省值为 1。设模型的副本数为 $R=\texttt{dp\_replicate}$，每个副本的分片数为 $S=\texttt{dp\_shard}$，上下文并行度为 $C=\texttt{ring\_degree}\times\texttt{ulysses\_degree}$。总进程数、数据并行规模与各进程的数据并行 rank 满足以下关系：

$$
W=RSC,\qquad P_{\rm data}=RS,\qquad
r_{\rm data}=\left\lfloor \frac{r_{\rm global}}{C}\right\rfloor.
$$

同一分片组内的进程共同持有一份模型，各自读取一批数据，因此复制维和分片维都计入数据并行规模。若引入上下文并行，同一上下文并行组内的多个全局 rank 将对应同一个数据并行 rank。训练脚本据此从 `ParallelDims` 读取 `dp_rank` 和 `dp_world_size`，分别用于分配数据与计算样本数。

| 装配阶段 | 配置或状态的持有者 | 职责 | 源码 |
|---|---|---|---|
| 声明与解析 | `ParallelismConfig` | 保存可持久化的并行配置，`resolve` 根据启动进程数原地填入各维度的实际规模 | [parallelism.py#L72](../../../lerobot/src/lerobot/configs/parallelism.py#L72) |
| 进程组初始化 | `Accelerator` | `AcceleratorConfig.build` 将解析后的配置传给 Accelerate，按拓扑组织进程组 | [accelerator.py#L393](../../../lerobot/src/lerobot/configs/accelerator.py#L393) |
| 运行时坐标 | `ParallelDims` | `ParallelDims.from_config` 用 `accelerator.num_processes` 再次核对拓扑，将各维度的规模保存在不可变对象中。读取 `dp_rank` 时再由全局 rank 换算 | [parallel_dims.py#L32](../../../lerobot/src/lerobot/distributed/parallel_dims.py#L32)、[parallel_dims.py#L60](../../../lerobot/src/lerobot/distributed/parallel_dims.py#L60) |

> [!NOTE] 上下文并行的版本边界
> LeRobot 0.7.2 的训练配置要求 $C$ 和 `cfg_parallel` 均为 1，调用 `ParallelDims.cp_mesh()` 会抛出 `NotImplementedError`。因此当前训练入口满足 $P_{\rm data}=W$，每个全局 rank 分别处理一份输入（[train.py#L410](../../../lerobot/src/lerobot/configs/train.py#L410)，[parallel_dims.py#L103](../../../lerobot/src/lerobot/distributed/parallel_dims.py#L103)）。

### 1.1 复制数与分片数的解析

拓扑解析只在两种情况下自动填充维度。多进程启动时，默认声明 `R=1,S=1` 会展开为 `R=W`，每个进程持有一份完整模型。显式指定 `S=-1` 时，`resolve(world_size)` 以 `divmod(W, R*C)` 的商作为分片数，若有余数或商小于 1 则报错。其余声明直接按各维度的乘积校验（[parallelism.py#L142](../../../lerobot/src/lerobot/configs/parallelism.py#L142)）。

| 启动进程数 | 声明 `(R,S)` | 解析结果 | 模型与输入的分配方式 |
|---:|---|---|---|
| 1 | `(1,1)` | 单进程 | 持有一份完整权重，读取一批输入 |
| 4 | `(1,1)` | `(4,1)`，分布式数据并行（DDP） | 每个进程持有完整副本，各读一批 |
| 4 | `(1,-1)` | `(1,4)`，全分片数据并行（FSDP2） | 4 个进程共同持有一份权重，各读一批 |
| 4 | `(2,-1)` | `(2,2)`，混合分片数据并行（HSDP） | 2 个分片组各持有一份权重，组内 2 个进程各读一批 |
| 4 | `(1,2)` | 报错 | 维度乘积为 2，解析器不会自动补齐复制数 |
| 4 | `(3,-1)` | 报错 | 4 个进程无法均分到 3 个分片组 |

> [!WARNING] 分片声明与检查点格式的两次校验
> 声明阶段的 `is_sharded` 按 `S != 1` 判断是否分片，因此 `S=-1` 会触发分片配置的限制，此时读取 `dp_world_size` 也会报错。若某项组合在声明阶段已被拒绝，训练入口会在推断分片数之前终止（[parallelism.py#L118](../../../lerobot/src/lerobot/configs/parallelism.py#L118)）。
>
> 单进程启动时，`S=-1` 最终解析为 `S=1`，模型以完整副本保存。为使配置记录的检查点格式与实际产物一致，`make_accelerator` 在解析后再次校验格式。若模型实际未分片，而配置要求写入分布式检查点（DCP），训练会在此处终止（[factory.py#L88](../../../lerobot/src/lerobot/distributed/factory.py#L88)）。

### 1.2 运行时参数与配置来源

单进程、纯复制与分片训练共用进程组参数、计算精度和梯度累积插件。进程组超时 `init_process_group.timeout` 以秒为单位，取值须大于 0，传给底层前转换为 `timedelta`。各条路径均设置 `step_scheduler_with_optimizer=False`，由训练循环按微批推进学习率调度器（[accelerator.py#L413](../../../lerobot/src/lerobot/configs/accelerator.py#L413)）。

分片训练额外传入 FSDP2 插件与进程网格配置。只有纯复制路径追加 DDP 参数，默认值为 `find_unused_parameters=True`、`static_graph=False` 和 `gradient_as_bucket_view=False`。对于按批次条件启用不同监督头的策略，采用静态图优化前应先检查各批次参与反向传播的参数集合是否一致。

> [!WARNING] 旧启动配置与训练配置冲突
> 旧启动配置可能通过环境变量覆盖 `train_config.json` 中的分片方式或梯度累积次数。启动检查只要发现 `ACCELERATE_USE_FSDP`、`ACCELERATE_USE_PARALLELISM_CONFIG` 或 `ACCELERATE_GRADIENT_ACCUMULATION_STEPS` 中的任一键就会报错，即使键值为字符串 `"0"`（[factory.py#L37](../../../lerobot/src/lerobot/distributed/factory.py#L37)）。
>
> 应先清除冲突的环境变量，统一通过 `parallelism.*` 和 `accelerator.*` 指定训练参数。将 `LEROBOT_ALLOW_ACCELERATE_ENV` 设为非空值可跳过检查；采用这种方式时，复现实验还需记录实际生效的环境变量及其取值。

## 2. 混合分片下的参数归属与梯度归约

### 2.1 分片组内归约与副本间同步

以 4 个进程的 HSDP 为例，设 $R=2,S=2$，按行优先顺序排列全局 rank。模型参数均分为 A、B 两片，每行的两个进程构成一个分片组，共同持有一份模型；每列的两个进程各持有同一分片的一个副本。4 个进程的数据并行 rank 各不相同，各自读取一批包含 8 条样本的输入。

```mermaid
flowchart TB
    subgraph row0["副本 0"]
        a["rank 0：A，批 0"] <-->|"组内收集与分散"| b["rank 1：B，批 1"]
    end
    subgraph row1["副本 1"]
        c["rank 2：A，批 2"] <-->|"组内收集与分散"| d["rank 3：B，批 3"]
    end
    a <-->|"同步 A 的梯度"| c
    b <-->|"同步 B 的梯度"| d
```

前向计算到某个分片单元时，rank 0 和 rank 1 先在行内收集该单元的完整参数，再各自对本地的 8 条样本执行完整计算。反向传播时，行内先归约梯度，将 A、B 两片的梯度分别分发给持有相应参数的进程。随后，rank 0 与 rank 2 同步 A 的梯度，rank 1 与 rank 3 同步 B 的梯度。

假设 4 批样本对 A 中某个标量参数的平均梯度按 rank 顺序依次为 $1,3,5,7$。两行分别求均值得到 2 和 6，再沿列求均值得到 4，B 中各参数的归约过程相同。这里用两次求均值表示最终的数学结果，底层实现可以在不同的通信阶段完成缩放。

切换到 `(4,1)` 的 DDP 时，每个进程都得到 $(1+3+5+7)/4=4$，并更新一份完整参数。切换到 `(1,4)` 时，同一分片组覆盖全部 4 批输入，各进程只更新自己持有的分片。浮点加法顺序的变化会引入舍入差异，因此 DDP 与 HSDP 的对照案例固定各进程的输入和随机种子，使用相对与绝对容差比较全局平均损失（[test_multigpu_training.py#L664](../../../lerobot/tests/distributed/test_multigpu_training.py#L664)）。

### 2.2 样本计数与常驻状态的显存估算

三种拓扑每个微批步的名义样本数均为 $8\times4=32$，累积 3 个微批后，一次完整更新覆盖 96 条样本。常驻参数量则按每个副本内的分片数计算。例如在 `(2,2)` 下，按副本数 2 计算样本数会漏掉一半输入，按总进程数 4 均分权重也会将每个进程的常驻权重低估一半。

设模型共有 $N$ 个参数，全部可训练且均匀分片，每个参数的常驻权重、梯度、优化器状态和指数移动平均（EMA）分别占 $b_w,b_g,b_o,b_e$ 字节。以梯度归约完成、模型已重新分片的时刻为准，每个进程持有的这四项状态合计约占：

$$
M_{\rm state}\approx\frac{N}{S}(b_w+b_g+b_o+b_e).
$$

例如，取 $N=10^9$，权重与梯度各占 4 字节，优化器的两个矩估计合计占 8 字节，关闭 EMA。按十进制计算，DDP 下每个进程的常驻状态约为 16 GB，`(2,2)` 下约为 8 GB，`(1,4)` 下约为 4 GB。实际显存占用还包括未分片的对象、激活、临时收集的完整参数、通信缓冲区与内存分配开销。

> [!NOTE] 冻结部分参数后的估算范围
> 冻结参数仍参与前向计算，因此估算常驻权重时应计入这部分参数。梯度和优化器的矩估计只按有梯度的参数统计，EMA 只覆盖可训练参数。此时需分别确定各项状态所对应的参数量，再按各自的分片方式计算每个进程的占用。

## 3. FSDP2 分片单元与前向调用

### 3.1 通信分组与参数驻留时间

分片数决定每个进程常驻多少参数，分片单元则决定前向计算时一次需要收集多少参数。每次调用 `fully_shard`，FSDP2 将当前模块中尚未归入子组的参数编为一组。执行该单元的前向计算前，分片组内的进程通过 all-gather 收集完整参数；反向计算完成后，再通过 reduce-scatter 归约梯度并将结果分发给各分片的持有者（[PyTorch FSDP2 通信分组说明](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/distributed.fsdp.fully_shard.md)）。

单元过大时，一次收集的完整参数会抬高显存峰值；单元过小且数量过多时，集合通信的启动开销随之增加。将相邻层划分为可独立执行的单元，还能使下一组参数的预取与当前组的计算重叠。LeRobot 通过 `FSDPConfig` 提供两种互斥的单元划分方式（[accelerator.py#L82](../../../lerobot/src/lerobot/configs/accelerator.py#L82)）。

| 划分依据 | 配置字段 | 单元选择与校验 |
|---|---|---|
| 参数量 | `min_num_params` | 按大小包装模块，阈值至少为 1。若所有子模块的参数量都低于阈值，仍可能只形成一个很大的根组 |
| 模块类名 | `wrap_modules` | 优先使用显式给出的非空类名列表，如 `ACTEncoderLayer`。否则 `set_fsdp_wrap_modules` 解开 PEFT 包装，读取策略类的 `_fsdp_wrap_modules`，仍为空则报错（[factory.py#L130](../../../lerobot/src/lerobot/distributed/factory.py#L130)） |

需要排除特定模块时，`ignored_modules` 接受匹配模块全名的正则表达式。对参与分片的单元，默认设置 `reshard_after_forward=True`，前向结束后即重新分片，反向计算时需再次收集完整参数。若保留完整参数直到反向计算，便可省去这次通信，代价是延长完整参数在显存中的驻留时间。

### 3.2 参数注册与前向钩子

分片单元的调用必须覆盖其参数的实际使用过程。ACT 以 `ACTEncoderLayer` 和 `ACTDecoderLayer` 为单元，调用各编码层和解码层时即可触发参数收集（[modeling_act.py#L49](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L49)）。FastWAM 的混合注意力则直接访问视频专家与动作专家的内部子层，计算路径可能绕过单个专家块的 `forward`。若以专家块为单元，注册在块上的参数收集钩子就无法触发。

FastWAM 因此将同一层中各专家的块统一注册到 `MoTLayer`，由该层持有参数并作为分片单元。原专家保留对子层的访问途径，避免重复注册。混合注意力的前向调用从 `MoTLayer` 进入，使参数收集发生在各专家的子层参与计算之前（[modeling_fastwam.py#L62](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L62)，[modular.py#L787](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L787)，[modular.py#L1039](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1039)）。

> [!NOTE] 模块归属变更与旧检查点
> 参数在 `state_dict` 中的键名包含模块的注册路径。专家块改由 `MoTLayer` 统一持有后，旧检查点仍沿用原专家下的路径，加载时需将旧键映射到新的注册路径，才能把权重恢复到对应的子层（[modular.py#L823](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L823)，模型机制详见 [[algorithms/world/fastwam|FastWAM]]）。

策略最外层也遵循相同的调用约定。训练脚本通过 `policy(batch)` 触发模块钩子，显式调用 `policy.forward(batch)` 会绕过该层钩子。对于 `select_action`、`predict_action_chunk` 等额外入口，策略基类另行声明需要注册的方法名（[lerobot_train.py#L233](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L233)，[pretrained.py#L114](../../../lerobot/src/lerobot/policies/pretrained.py#L114)）。

模型经 `prepare` 封装后，`finalize_sharded_policy` 检查实际对象是否为 `FSDPModule`，再为声明中可调用的方法注册分片前向处理。这些入口由此可以在执行前收集参数，调用方仍须保证同组进程按相同顺序参与对应的集合通信（[utils.py#L97](../../../lerobot/src/lerobot/distributed/utils.py#L97)）。

## 4. 微批分配与参数更新时序

### 4.1 数据分配与优化器状态绑定

首次前向计算之前，训练器需要确定各进程读取的样本，以及优化器参数组所引用的张量。索引式数据集和流式数据集在不同阶段完成批次分配，因而传给 `prepare` 的对象有所区别。两条路径都在分片前创建优化器，并将模型与优化器一起传入 `prepare`（[lerobot_train.py#L725](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L725)）。

| 对象 | `prepare` 前 | `prepare` 及其后的状态 |
|---|---|---|
| 索引式训练数据 | 各进程生成相同的全局样本排列 | 经封装的加载器按批次分配输入 |
| 流式训练数据 | 数据集按传入的 `dp_rank` 划分轨迹（[lerobot_train.py#L402](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L402)） | 训练加载器跳过 `prepare`，直接读取已分配给本进程的样本 |
| 分片模型与优化器 | 优化器参数组引用原始模型参数 | 参数组重新绑定到分布式张量；续训时再通过 DCP 恢复优化器的矩估计 |

> [!WARNING] 重复分配与过早恢复状态
> 流式数据集已按进程划分轨迹，若外层加载器再次按进程切分，部分已分配的轨迹会被跳过。优化器状态则以参数对象为键，若先将矩估计加载到普通参数上，再仅替换参数组，原有状态键仍会指向分片前的旧对象（[checkpoint.py#L220](../../../lerobot/src/lerobot/distributed/checkpoint.py#L220)）。

### 4.2 梯度累积、全局裁剪与溢出处理

梯度累积配置 `GradientAccumulationConfig` 将 `steps` 的值传给插件的 `num_steps`，并固定 `sync_with_dataloader=False`，使累积窗口可以跨越数据轮次。默认情况下，中间微批可以推迟梯度同步，但前向计算仍需按分片单元执行参数的 all-gather（[accelerator.py#L264](../../../lerobot/src/lerobot/configs/accelerator.py#L264)）。

设置 `sync_each_batch=True` 会增加梯度通信频率，可用来比较通信耗时与保留未同步梯度的显存开销。逐批同步梯度时，参数更新仍以累积窗口为界。训练器在更新边界按需裁剪梯度并尝试执行优化器更新，只有成功更新后才推进 EMA。

梯度裁剪以一份完整模型的全局范数为准，训练器将完整参数列表传给 `accelerator.clip_grad_norm_`。例如，一个副本中两片梯度的范数分别为 3 和 4，则全局范数为 5。裁剪阈值为 2.5 时，两片梯度都应乘以约 0.5，才能在缩小范数的同时保持梯度方向（[lerobot_train.py#L265](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L265)）。

> [!WARNING] 分片梯度的重复计数与更新分歧
> 在上述示例中，若各进程按本地范数分别裁剪，两片梯度会使用不同的缩放系数，合并后的梯度方向随之改变。HSDP 中同一分片的梯度已经在副本间同步，若将两份副本同时计入平方和，计算出的范数会达到正确值的 $\sqrt{2}$ 倍。
>
> FP16 训练中，任一分片的梯度出现无穷大时，所有进程都须跳过本次更新，否则各副本的权重或各分片的优化器步数会失去一致性。DDP 通过梯度归约传播异常值，分片路径还需归约溢出标志，HSDP 则须覆盖分片与复制两个方向（[test_multigpu_training.py#L738](../../../lerobot/tests/distributed/test_multigpu_training.py#L738)，缩放公式与调度时机详见 [[algorithms/training/optimization|优化方法]]）。

## 5. 集合通信与主进程职责

多节点训练中，每个节点都可能有本地编号为 0 的设备。分布式进程组尚未初始化时，`is_main_process` 将当前进程视为主进程；初始化后，只有全局 rank 0 承担这一职责。周期任务若需读取其他进程持有的状态，各进程必须先共同完成归约或参数收集，再由主进程输出结果（[utils.py#L28](../../../lerobot/src/lerobot/distributed/utils.py#L28)）。

| 路径 | 全体进程需要参与的部分 | 可以限于主进程的部分 |
|---|---|---|
| 日志 | 交换各子损失的总和与出现次数，按组归约指标（[logging_utils.py#L217](../../../lerobot/src/lerobot/utils/logging_utils.py#L217)） | 打印日志、写入 Trackio |
| 留出验证 | 执行分片前向计算，跨进程平均验证损失 | 输出汇总结果 |
| 完整权重 | 分片时共同调用 `full_model_state_dict` 收集参数（[checkpoint.py#L66](../../../lerobot/src/lerobot/distributed/checkpoint.py#L66)） | 取得完整字典后写入配置与 safetensors 文件 |
| 分片存档 | 各自写入模型、优化器及已启用的 EMA 分片 | 写入普通元数据、更新 `last`、上传检查点 |
| 最终发布 | 全部进程进入模型发布流程，按需汇集完整权重（[lerobot_train.py#L1021](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L1021)） | 写入目标仓库 |

> [!WARNING] 保存完整权重时的通信停滞
> 若将整个 `save_pretrained()` 调用放入 `if is_main_process()` 分支，主进程会等待其余进程传送参数，而其余进程已在下一道屏障等待主进程。策略基类先让所有进程调用 `full_model_state_dict`，再依据字典是否为空及当前进程是否为主进程决定是否写盘。DDP 下各进程都有完整字典，仍需判断主进程以避免重复写入（[pretrained.py#L184](../../../lerobot/src/lerobot/policies/pretrained.py#L184)）。

> [!WARNING] 训练期间的环境评估
> 训练中的环境评估由主进程独自执行 rollout，其余进程在屏障等待。即使分片模型已注册推理入口，第一次收集参数时仍可能因缺少同组进程而停滞。因此，启用分片训练时，若已配置环境且 `env_eval_freq>0`，配置校验会报错。此时可关闭周期环境评估，导出完整权重后再独立评估（[train.py#L445](../../../lerobot/src/lerobot/configs/train.py#L445)）。

## 6. 配置兼容性、显存峰值与规模调整

### 6.1 训练入口的兼容范围

分片训练的配置校验还会拒绝奖励模型训练和多优化器配置。分片 PEFT 则有专门的适配器存档路径。在 LoRA 的跨规模恢复案例中，训练器先用 4 个进程保存检查点，再用 2 个进程恢复。验证时逐项比较保存前与恢复后的冻结基座权重、适配器权重和 Adam 状态（[checkpoint.py#L89](../../../lerobot/src/lerobot/distributed/checkpoint.py#L89)，[test_multigpu_training.py#L699](../../../lerobot/tests/distributed/test_multigpu_training.py#L699)）。

训练级编译与激活检查点在 LeRobot 0.7.2 中仍为保留选项。启用 `accelerator.compile.enabled` 或将激活检查点模式设为 `none` 以外的值，都会在训练配置校验阶段报错。策略内部若有专用实现，需另行核查该策略的配置与调用路径（[train.py#L420](../../../lerobot/src/lerobot/configs/train.py#L420)）。

### 6.2 按峰值出现的阶段定位内存开销

常驻状态的估算只适用于分片完成后的特定时刻。普通构造路径中的 `make_policy` 在返回前已将模型移至目标设备，而分片发生在后续的 `prepare` 阶段，因此每个设备上都可能先出现一份完整模型。将 DCP 加载推迟到分片之后只改变检查点的读取顺序，模型构造时的初始张量仍由策略分配（[factory.py#L465](../../../lerobot/src/lerobot/policies/factory.py#L465)）。

| 首次出现峰值的阶段 | 优先核查的对象 | 定位方法 |
|---|---|---|
| 模型构造 | 策略初始张量与完整模型 | 核对初始张量的分配设备和模型移至目标设备的时机 |
| 读取权重 | 各进程的临时权重 | 对照当前设备绑定与加载器接收的显式设备序号 |
| 前向或反向计算 | 单元的完整参数、激活与通信缓冲区 | 量测分片单元与激活大小，结合 `reshard_after_forward` 和训练期 `cpu_offload` 核查参数的驻留与传输路径 |
| 检查点导出 | 主进程汇集的完整 CPU 权重 | 核查导出时的 `StateDictOptions(cpu_offload=True)`，将主机内存峰值与训练期参数卸载开销分开估算 |

> [!WARNING] 权重加载时的设备编号
> 即便 4 个进程已分别绑定不同设备，若加载器把未编号的 `cuda` 解释为 0 号卡，4 份临时权重仍会集中到同一张卡上。设备解析函数在 CUDA 可用时将 `cuda` 补全为当前设备的显式序号，保留已有的设备编号（[device_utils.py#L72](../../../lerobot/src/lerobot/utils/device_utils.py#L72)）。
>
> 通用策略、奖励模型与 Praxis 的权重加载路径都使用这一转换。若某个进程的当前设备绑定错误，解析器也会返回错误的序号，因此应先核对各进程的设备绑定，再检查加载器接收的设备参数（[pretrained.py#L334](../../../lerobot/src/lerobot/policies/pretrained.py#L334)，[rewards/pretrained.py#L155](../../../lerobot/src/lerobot/rewards/pretrained.py#L155)，[modeling_praxis.py#L764](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L764)）。

### 6.3 进程数变化对有效批大小与调度的影响

沿用 4 个进程、每个进程 8 条样本、累积 3 个微批的配置。进程数减至 2 时，若本地批大小不变，每个微批步读取的样本数将从 32 降至 16。此时增加累积步数或增大本地批大小都能使一次更新重新覆盖 96 条样本，但两种方式对应的调度步数不同。

| 进程数 | 本地批大小 | 每个微批步的样本数 | 累积微批数 | 有效批大小 | 每个完整累积窗口的调度步数 |
|---:|---:|---:|---:|---:|---:|
| 4 | 8 | 32 | 3 | 96 | 3 |
| 2 | 8 | 16 | 3 | 48 | 3 |
| 2 | 8 | 16 | 6 | 96 | 6 |
| 2 | 16 | 32 | 3 | 96 | 3 |

将累积微批数增至 6 后，学习率调度器在一个窗口内推进 6 步，日志、评估和存档仍按微批步数触发。若显存允许，将本地批大小增至 16 并保持累积 3 个微批，可维持样本数与调度步数的对应关系。此时每个进程的样本组合发生变化，按本地有效元素数归约的损失也可能随之变化。

若总进程数不变，仅将拓扑从 `(4,1)` 改为 `(2,2)`，每个微批步的样本数和有效批大小均可保持不变，但优化器状态已从完整副本转为分片存储。续训前仍需核查原检查点的格式，区分可按新拓扑重新分片的状态与须按原进程数、批大小推导的采样位置（详见 [[architecture/training/checkpoints|检查点、续训与重现]]）。
