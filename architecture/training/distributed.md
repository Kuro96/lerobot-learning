# 数据并行与 FSDP2：从进程坐标到参数所有权
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/training/checkpoints|下一章：检查点]]

四个进程可以各自保存一份完整模型，也可以共同保存一份模型，或者每两个进程共同保存一份，再复制两次。三种安排每轮都能处理四批不同的数据，却需要不同的通信、峰值显存和存档方式。要读懂 LeRobot 的并行训练，先分清两个问题：哪几个进程拿不同的样本？哪些进程在一起才拥有完整的一层？

## 从启动进程数解出拓扑

[`ParallelismConfig`](../../../lerobot/src/lerobot/configs/parallelism.py#L72)保存声明，`resolve` 原地填入实际规模；[`ParallelDims`](../../../lerobot/src/lerobot/distributed/parallel_dims.py#L32)是运行期冻结的坐标信息；[`AcceleratorConfig.build`](../../../lerobot/src/lerobot/configs/accelerator.py#L393)负责把配置交给 Accelerate。三者分别解决配置持久化、脚本中如何计算样本数、底层怎样组织进程组。

记复制维为 $R=\texttt{dp\_replicate}$，分片维为 $S=\texttt{dp\_shard}$，上下文并行度为 $C=\texttt{ring\_degree}\times\texttt{ulysses\_degree}$，启动的总进程数为 $W$。配置中的约束是

$$
W=RSC,\qquad P_{\rm data}=RS,\qquad
r_{\rm data}=\left\lfloor \frac{r_{\rm global}}{C}\right\rfloor.
$$

在 0.7.2 的训练入口，[$C$ 必须等于 1](../../../lerobot/src/lerobot/configs/train.py#L410)，`cfg_parallel` 也必须为 1。`ParallelDims.cp_mesh()` [直接抛出 `NotImplementedError`](../../../lerobot/src/lerobot/distributed/parallel_dims.py#L103)。因此当前 $P_{\rm data}=W$，所有进程都处理不同的数据份额。以后若加入上下文并行，样本计数与全局进程数就可能分离；这也是脚本从 `ParallelDims` 而非环境变量读取 `dp_rank` 的原因。

[`resolve(world_size)`](../../../lerobot/src/lerobot/configs/parallelism.py#L142)只自动处理两种情况。保持默认的 `R=1,S=1`，在多进程启动时自动填入 `R=W`；显式给 `S=-1` 时，用 `divmod(W, R*C)` 推断分片数，有余数或商小于 1 就报错。其他配置直接核对乘积。例如：

| 启动进程 | 声明 `(R,S)` | 解析结果 | 每个分片组中承担的工作 |
|---:|---|---|---|
| 1 | `(1,1)` | 单进程 | 一份完整权重，单批输入 |
| 4 | `(1,1)` | `(4,1)`，DDP | 每个进程持有完整副本，各读一批 |
| 4 | `(1,-1)` | `(1,4)`，FSDP2 | 四个进程合持一份权重，各读一批 |
| 4 | `(2,-1)` | `(2,2)`，HSDP | 两个分片组，各组两个进程合持一份权重 |
| 4 | `(1,2)` | 报错 | 乘积为 2，代码没有自动补齐复制数 |
| 4 | `(3,-1)` | 报错 | 4 不能整除为三个等大的分片组 |

`S=-1` 是一个有时序的特殊值。[声明阶段的 `is_sharded`](../../../lerobot/src/lerobot/configs/parallelism.py#L118)用 `S != 1` 判定，`dp_world_size` 在它尚未解析时拒绝返回数值。比如单进程声明 `S=-1`，初次看像分片，最终却是 `S=1`。为防止配置宣称会写 DCP 而模型实际没有分片，[`make_accelerator`](../../../lerobot/src/lerobot/distributed/factory.py#L88)在解析后再次检查存档格式。反过来，声明阶段就被分片限制拒绝的组合也不会等到推断以后再被放行。

### 配置由谁提供

入口先从 `WORLD_SIZE` 读进程数，缺省为 1。内建[环境检查](../../../lerobot/src/lerobot/distributed/factory.py#L37)发现 `ACCELERATE_USE_FSDP`、`ACCELERATE_USE_PARALLELISM_CONFIG` 或 `ACCELERATE_GRADIENT_ACCUMULATION_STEPS` 已存在就拒绝继续，检查的是键是否存在，连字符串 `"0"` 也会触发。旧启动配置与 `train_config.json` 可能给出相互矛盾的累积次数或分片方式。优先清除冲突值并使用 `parallelism.*` 和 `accelerator.*`；`LEROBOT_ALLOW_ACCELERATE_ENV` 取非空值会绕过这道检查，复现实验时还要记录环境覆盖。

[工厂创建运行时](../../../lerobot/src/lerobot/configs/accelerator.py#L413)时，每条路径都传入进程组参数、精度和累积插件，并令 `step_scheduler_with_optimizer=False`。`init_process_group.timeout` 用正秒数表示，传给底层前转成 `timedelta`。纯复制才追加 DDP 参数，其中 `find_unused_parameters=True`、`static_graph=False`、`gradient_as_bucket_view=False`。有条件地启用不同监督头的策略应先检查各批的参与参数集合，再考虑静态图优化。分片时则传入 FSDP2 插件及网格配置。最后 [`ParallelDims.from_config`](../../../lerobot/src/lerobot/distributed/parallel_dims.py#L60)再次核对实际 `accelerator.num_processes`，把启动环境与运行时绑定起来。

## 在四个进程上手算一次 HSDP

采用行优先布局，$R=2,S=2$。同一行保存一份模型，同一列保存同一部分参数的两个副本。为便于推导，假定参数可分成等大的 A、B 两片，每个进程的本地批量都是 8。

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

进程 0 和 1 在需要某个单元时一起收集它的参数，各自对自己的 8 条样本做完整计算。反传时，先在这一行把梯度合并并分散给各片的拥有者，再让两行中持有相同片的进程同步。假设四批对 A 中某个标量的平均梯度依次是 $1,3,5,7$，两行各自的均值为 2 和 6，合并后是 4。对 B 同理。此处把归约写成两次均值是为展示数学结果，底层可以在不同阶段完成缩放。

把拓扑换成 `(4,1)`，DDP 仍应得到 $(1+3+5+7)/4=4$，每个进程随后都能更新完整参数。换成 `(1,4)`，分片组一次涵盖全部四批，持有对应片的进程负责更新该片。浮点加法次序改变会引入舍入差异；仓库的 [DDP 与 HSDP 对照案例](../../../lerobot/tests/distributed/test_multigpu_training.py#L664)比较相同每进程输入和种子下的全局均值损失，使用相对和绝对容差。

三种安排每轮的名义样本数都是 $8\times4=32$。再累积 3 个微批，就有 96 个样本参与一次完整更新。把 HSDP 的复制数 2 当作进程数会漏掉一半输入。反向的错误也会发生：若把分片前的参数量除以全部 4 个进程来估计 HSDP 常驻权重，就低估了每个进程持有的份额。

### 显存估算该除以谁

取全部可训练且均分的参数量 $N$，每个参数的常驻权重、梯度、优化器状态和 EMA 分别占 $b_w,b_g,b_o,b_e$ 字节。在梯度已归约、模型已经重新分片的时刻，可用下式估计每进程这几项之和：

$$
M_{\rm state}\approx\frac{N}{S}(b_w+b_g+b_o+b_e).
$$

假设 $N=10^9$，权重和梯度各 4 字节，两个矩合计 8 字节，关闭 EMA。DDP 约占 16 GB，`(2,2)` 约 8 GB，`(1,4)` 约 4 GB，均按十进制计。这是理想算例。实际还有未分片的对象、激活、临时完整参数、通信缓冲以及内存分配开销。冻结后要分开统计：冻结的权重仍需参与前向，梯度和矩只对有梯度的参数计入，EMA 也只覆盖可训练集合。

时间点尤其重要。[`make_policy` 在返回前移动模型](../../../lerobot/src/lerobot/policies/factory.py#L465)，而 [`prepare` 在更后面](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L725)。普通构造路径可能先在各自设备上出现整份模型；延迟读 DCP 只指定了加载顺序。若异常发生在创建模型阶段，先核对该策略如何分配初始张量。若首次出现峰值的是前向或反传，再去量分片单元和激活大小。若只在存档时出现峰值，则要核对是否在主进程汇集完整 CPU 权重。

还有一种峰值出现在读权重的瞬间。若四个进程各自绑定不同设备，却都把未编号的 `cuda` 传给一个把它解释为卡 0 的加载器，四份临时权重就会挤到同一张卡上。[设备解析函数](../../../lerobot/src/lerobot/utils/device_utils.py#L72)遇到可用的裸 `cuda` 时把它换成当前设备的显式序号，已经编号的设备则保持原样。[通用策略加载](../../../lerobot/src/lerobot/policies/pretrained.py#L334)、[奖励模型加载](../../../lerobot/src/lerobot/rewards/pretrained.py#L155)和 [Praxis 加载](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L764)都使用这个转换。若进程本身绑定的当前设备错误，解析器仍会选中那个错误的序号。

## FSDP2 的边界沿着哪次调用划分

PyTorch 的 [FSDP2 通信分组说明](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/distributed.fsdp.fully_shard.md)给出关键规则：每次 `fully_shard` 将当前模块中尚未归入子组的参数组成一组。前向前按组执行 all-gather，反向后按组对梯度执行 reduce-scatter。一个大组使临时完整参数的占用增大；过多小组则要付出更多集合通信的启动开销。将相邻层切成可独立执行的组，还能给下一组预取与当前组计算留出重叠空间。

LeRobot 的 [`FSDPConfig`](../../../lerobot/src/lerobot/configs/accelerator.py#L82)把这个选择暴露为两条互斥路径：

- `min_num_params` 是至少为 1 的参数量阈值，交给按大小包装的策略。阈值足以让所有子模块都落在它以下时，仍可能只剩一个很大的根组。
- 使用类名时，优先读 `wrap_modules`，它描述模块类名，例如 `ACTEncoderLayer`。用户没有提供非空列表时，[`set_fsdp_wrap_modules`](../../../lerobot/src/lerobot/distributed/factory.py#L130)解开 PEFT 包装，从策略类读 `_fsdp_wrap_modules`；仍为空就报错。`ignored_modules` 是另一个字段，接收匹配模块全名的正则表达式。

默认 `reshard_after_forward=True`。对前向后重新分片的单元，反传需要重新获得完整参数；保留完整参数可减少这次通信，却会延长其驻留时间。`cpu_offload` 改变参数存储与传输路径。训练时的这个选项和导出完整权重时使用的 `StateDictOptions(cpu_offload=True)` 对应不同时间段，应分别估算。

### 从 ACT 到 FastWAM：模块树还需要和调用路径一致

[ACT 声明](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L49)用 `ACTEncoderLayer` 和 `ACTDecoderLayer` 划分单元，围绕编码层和解码层组织通信很自然。FastWAM 的混合注意力则要同时访问视频和动作专家的内部组件。它会分别取专家里的子层，单个专家块的 `forward` 在这条路径上可能从未被调用。若直接把那个块当分片单元，参数虽然登记在块下，取参数的钩子却没有运行机会。

FastWAM 为此[选择 `MoTLayer`](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L62)。[每层将不同专家的块注册到共同的拥有者下](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L787)，原专家侧保留访问途径，避免同一块重复登记；[真正的前向调用](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1039)从该拥有者进入。改变模块归属也会改变参数在 `state_dict` 中的路径，所以同一文件还[处理旧检查点的键名](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L823)。这一例子把三个问题连在了一起：谁注册参数、谁触发完整参数的收集、旧权重按哪个名字装回。模型机制见 [[algorithms/world/fastwam|FastWAM]]。

[训练脚本](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L233)同样通过 `policy(batch)` 进入最外层，显式调用 `policy.forward(batch)` 会绕过该层的模块钩子。对于 `select_action`、`predict_action_chunk` 这样的其他入口，[基类列出方法名](../../../lerobot/src/lerobot/policies/pretrained.py#L114)，[`finalize_sharded_policy`](../../../lerobot/src/lerobot/distributed/utils.py#L97)在 `prepare` 后检查实际对象是否是 `FSDPModule`，为可调用的方法注册分片前向处理。注册使入口具备收集参数的能力；调用者仍须保证同组进程进入匹配的通信。

## 一次更新中，哪些通信可以推迟

1. **分配批次。** 索引式训练由每个进程生成同一全局排列，加载器分批；流式训练把 [`dp_rank` 传给数据集](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L402)，训练加载器跳过 `prepare`。若在流式数据集外再按进程切一次，某些分配好的轨迹会被跳过。数据分配必须先于任何梯度归约。
2. **绑定参数。** 训练器在分片之前创建优化器，`prepare` 同时接收模型和优化器，将参数组重新绑定到分布式张量。已有优化器矩的恢复由后续 DCP 处理。把矩先读到普通参数上，再只替换参数组，原来的状态键仍指向旧对象，见 [分片优化器加载](../../../lerobot/src/lerobot/distributed/checkpoint.py#L220)。
3. **累积。** [`GradientAccumulationConfig`](../../../lerobot/src/lerobot/configs/accelerator.py#L264)设置 `num_steps`，固定 `sync_with_dataloader=False`。默认允许在窗口中间推迟梯度同步。`sync_each_batch=True` 可以提高梯度通信频率，适合比较保存未同步梯度的显存代价与通信开销。优化器、裁剪、EMA 的判断仍以更新边界为准。前向所需参数的 all-gather 与梯度同步是两件事。
4. **裁剪和缩放。** [完整参数列表](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L265)交给 `accelerator.clip_grad_norm_`，以便走全局范数路径。设一个副本的两片梯度范数各为 3、4，则全局范数为 5。阈值 2.5 时两片均需乘约 0.5；若分别按本地范数裁剪，会改变梯度方向。把 HSDP 的两份副本一并求平方和又会多出 $\sqrt{2}$ 倍。
5. **一致决定是否更新。** fp16 下若某一片含无穷大，所有进程要共同跳过更新，否则复制的权重或不同分片的优化器步数会失配。DDP 的归约传播异常梯度，分片路径还要归约溢出标志，HSDP 同时涉及两个方向。可对照 [三个拓扑下的溢出案例](../../../lerobot/tests/distributed/test_multigpu_training.py#L738)。具体缩放公式和调度时机见 [[algorithms/training/optimization|优化方法]]。

## 哪些代码可以只让主进程执行

[`is_main_process`](../../../lerobot/src/lerobot/distributed/utils.py#L28)看分布式进程组是否已初始化以及全局 rank 是否为 0。多个节点的本地 0 号设备可能有多个，只有一个全局主进程。安排副作用时，先看这一段是否要读出其他进程持有的信息。

| 路径 | 全体进程需要参与的部分 | 可以限于主进程的部分 |
|---|---|---|
| 日志 | [交换子损失的和与次数，按组归约指标](../../../lerobot/src/lerobot/utils/logging_utils.py#L217) | 打印、写入 Trackio |
| 留出验证 | 分片前向、跨进程平均验证损失 | 输出汇总 |
| 完整权重 | [`full_model_state_dict`](../../../lerobot/src/lerobot/distributed/checkpoint.py#L66) 在分片时共同收集 | 得到完整字典后写配置和 safetensors |
| 分片存档 | 模型、优化器和启用时的 EMA 分片写入 | 写普通元数据、更新 `last`、上传 |
| 最终发布 | 所有进程进入[模型发布](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L1021)，按需汇集完整权重 | 执行仓库写入 |

最典型的停滞是把 `save_pretrained()` 整段放进 `if is_main_process()`：主进程正在等其他进程传参数，其他进程已经到下一道屏障。[基类的写盘逻辑](../../../lerobot/src/lerobot/policies/pretrained.py#L184)先让所有进程调用 `full_model_state_dict`，再用空字典和主进程判断筛出写入者。DDP 各进程都有完整字典，也需要后一道判断防止重复写入。

训练中的环境评估采用主进程独自 rollout 的路径。分片时即使注册了推理方法，其他进程仍会在屏障等待，第一轮参数收集就可能停住。因此[训练配置](../../../lerobot/src/lerobot/configs/train.py#L445)拒绝分片且有环境且 `env_eval_freq>0` 的组合。可以关闭周期环境评估，导出完整权重后独立评估。该校验还排除奖励模型和多优化器；分片 PEFT 则有实际的[适配器存档路径](../../../lerobot/src/lerobot/distributed/checkpoint.py#L89)与[跨规模恢复案例](../../../lerobot/tests/distributed/test_multigpu_training.py#L699)。训练级 `accelerator.compile.enabled` 和非 `none` 的激活检查点模式[在这里仍是保留选项](../../../lerobot/src/lerobot/configs/train.py#L420)，策略内部的专用实现需另查。

## 改变进程数时，先列出要固定的量

沿用每进程 8 条、4 进程、累积 3 批的实验。若改成 2 进程，保持本地批量，则每个循环步只读 16 条样本。把累积数改成 6 可以恢复 96 条的有效批量，但学习率调度器每次参数更新之间会走 6 步，日志、评估、存档也都仍按微批触发。若优先保持样本数与调度的对应关系，可在显存允许时把本地批量改为 16 并保持累积数为 3；这又会改变每个进程的样本组合以及按本地分母归约的损失。

只把 `(4,1)` 改成 `(2,2)` 时，有效批量可以原封不动，优化器存档格式却跨过了复制与分片的边界。已有训练状态的兼容性要单独检查。继续阅读 [[architecture/training/checkpoints|检查点、续训与重现]]，可追踪哪些量能重新分片，哪些量必须按原来的进程数和批量推导。
