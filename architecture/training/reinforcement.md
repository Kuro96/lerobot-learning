# 在线强化学习：经验采集、回放训练与参数下发

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/training/index|训练与分布式卷]] · [[architecture/training/rewards|上一章：奖励与离线评分]] · [[architecture/runtime/simulation|下一章：仿真环境]]

LeRobot 0.7.2 的在线强化学习由两个入口协同完成：采集端 `rl.actor` 在环境侧运行本地策略，学习端 `rl.learner` 提供通信服务、管理经验回放并更新模型（[actor.py#L113](../../../lerobot/src/lerobot/rl/actor.py#L113)，[learner.py#L120](../../../lerobot/src/lerobot/rl/learner.py#L120)）。采集端按回合提交经验，学习端从回放池抽样训练并定期下发参数快照。即使两端部署在同一台机器上，控制循环也独立于梯度更新推进，采集端只在回合边界装入新权重。

## 1. 采集端与学习端的状态所有权

在 HIL-SERL 中，示范数据与人类在线纠正的动作共同构成训练样本，成功分类器为环境交互提供奖励信号（参见 [Luo 等人的 HIL-SERL 论文](https://arxiv.org/abs/2410.21845)）。在这一架构中，`actor` 有两种含义：进程分工中的 `actor` 指采集端，高斯策略中的 `policy.actor` 指生成连续动作的策略网络。采集端持有该网络的本地副本，参数更新由学习端负责。

两端通过各自的本地队列将通信任务与主循环分开。采集端通过 `actor_cli` 启动三个后台任务，分别接收参数、发送经验和发送统计；学习端通过 `start_learner_threads` 启动一个通信任务，托管 gRPC 服务。两端的 `concurrency` 可以独立配置，默认采用线程，切换到进程模式时默认采用 `spawn`（[actor.py#L132](../../../lerobot/src/lerobot/rl/actor.py#L132)，[learner.py#L206](../../../lerobot/src/lerobot/rl/learner.py#L206)）。

| 执行主体 | 持有或管理的状态 | 状态更新时机 |
|---|---|---|
| 采集端主循环 | 环境、处理器、本地策略、当前回合的经验列表与统计量 | 每个控制周期追加一条经验，回合结束时尝试更新权重、提交经验与统计、复位环境 |
| 采集端通信任务 | 本地参数接收队列、经验与统计发送队列 | 收齐快照后放入参数队列；分别从两个发送队列取出完整消息上传 |
| 学习端 `LearnerService` | 参数发送队列、经验与统计接收队列 | 分别重组两条上行流的消息，按发送间隔读取并下发最新快照 |
| 学习端训练主循环 | 在线与离线回放池、训练模型、优化器和优化步数 | 逐轮写入经验、处理统计，在线样本数达到门槛后采样更新并按需发布快照 |

## 2. 配置校验与模型装配

两端都通过 `TrainRLServerPipelineConfig.validate` 执行通用训练配置校验。校验通过后，若未指定 `algorithm`，则创建默认的 `sac` 配置；若缺少 `algorithm.policy_config`，则将其指向 `policy`。高斯策略的注册名为 `gaussian_actor`（[train_rl.py#L29](../../../lerobot/src/lerobot/rl/train_rl.py#L29)）。

算法配置注册表负责解析算法名称，运行时工厂则负责根据配置构造算法实例。当前工厂只分派 `sac`，而 [[algorithms/rl/tdmpc|TD-MPC]] 将训练目标和规划器封装在策略内部，采用独立的训练与决策路径（[algorithms/factory.py#L62](../../../lerobot/src/lerobot/rl/algorithms/factory.py#L62)）。

> [!WARNING] 数据集与输出目录的启动约束
> 1. **省略数据集**：强化学习配置允许 `dataset=None`，混合器也支持纯在线采样，但父类校验直接访问 `self.dataset.repo_id` 和 `image_transforms`。从这两个入口启动时，省略数据集会在父类校验阶段报错（[train.py#L365](../../../lerobot/src/lerobot/configs/train.py#L365)）。
> 2. **共用输出目录**：父类对显式指定且已存在的 `Path` 目录启用覆盖保护。若学习端已创建日志目录，采集端在同一文件系统上复用该路径且 `resume=False`，第二次校验可能失败。两端可分别指定新目录，同时保持模型配置、特征、归一化与通信地址一致（[train.py#L355](../../../lerobot/src/lerobot/configs/train.py#L355)）。

两端各自调用 `make_policy(cfg=cfg.policy, env_cfg=cfg.env)`，从环境声明中补齐尚未指定的策略特征。以手柄录制的四列动作为例，若策略网络只预测三维连续量，夹爪类别由离散头附加，则策略的连续输出维度应显式设为 3。若将四列都作为连续量，拼接夹爪类别后，发往环境的动作就会多出一列（[envs/utils.py#L148](../../../lerobot/src/lerobot/envs/utils.py#L148)，[policies/factory.py#L341](../../../lerobot/src/lerobot/policies/factory.py#L341)）。

策略构造完成后，采集端调用 `policy.eval()`，学习端调用 `policy.train()`，随后两端各自调用 `make_algorithm`，由学习端的 `RLTrainer` 触发优化器创建。采集端虽只用本地策略推理，构造 SAC 时仍会创建价值网络与温度参数，估算内存占用时须计入这部分状态（[actor.py#L253](../../../lerobot/src/lerobot/rl/actor.py#L253)，[learner.py#L321](../../../lerobot/src/lerobot/rl/learner.py#L321)，[sac_algorithm.py#L53](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L53)）。

> [!NOTE] 处理器的本地配置
> 两端分别用各自的 `cfg.policy.dataset_stats` 构造前后处理器。参数流只传递推理权重，相机顺序、动作单位与归一化统计量须在装配时对齐。即使两端装入相同权重，统计量错配仍会使同一观测在预处理后得到不同的模型输入。

## 3. 服务握手与三条 RPC 流

采集端先通过 `establish_learner_connection` 调用 `Ready`，最多尝试 30 次，每次捕获 RPC 错误后等待 2 秒。服务端收到请求即返回空消息 `Empty`，此时学习端可能仍在构造模型或载入示范。握手成功后，采集端订阅参数流，并通过另外两条流分别上传经验与统计（[actor.py#L430](../../../lerobot/src/lerobot/rl/actor.py#L430)，[learner_service.py#L134](../../../lerobot/src/lerobot/rl/learner_service.py#L134)）。

```mermaid
sequenceDiagram
    participant E as 环境与处理器
    participant A as 采集端主循环
    participant C as 采集端通信任务
    participant S as LearnerService
    participant L as 训练主循环
    C->>S: Ready
    S-->>C: Empty
    C->>S: 订阅 StreamParameters
    L-->>S: 参数队列放入初始快照
    S-->>C: 分片，重组后进入本地参数队列
    loop 一回合内
        A->>E: 本地推理，允许接管，再执行
        E-->>A: 新观测、执行动作、奖励、结束标记
        A->>A: 追加到本回合列表
    end
    A->>C: 取本地队列中最新可用权重
    A->>C: 分别入队整回合经验与统计
    C->>S: SendTransitions
    C->>S: SendInteractions
    S->>L: 两个独立接收队列
    L->>L: 写回放，满足门槛后反复采样更新
    L-->>S: 到推送时间后发布快照
    S-->>C: 下一个可用版本
```

三条流都以字节分片传输数据，每个分片只有 `transfer_state` 和 `data` 两个字段。单条 RPC 消息的大小限制为 4 MiB，发送端按 2 MiB 分片。例如，一个回合序列化后恰为 5 MiB，将依次发送 2 MiB、2 MiB 和 1 MiB，状态依次为 `BEGIN/MIDDLE/END`（[services.proto#L28](../../../lerobot/src/lerobot/transport/services.proto#L28)，[transport/utils.py#L38](../../../lerobot/src/lerobot/transport/utils.py#L38)）。

接收端遇到 `BEGIN` 时清空重组缓冲区，按顺序追加分片数据，直到收到 `END` 才将完整字节串放入本地队列。大小不超过 2 MiB 的非空消息只发送一个 `END` 分片。重组完成后，三类消息分别按回合、统计字典和参数快照处理（[transport/utils.py#L77](../../../lerobot/src/lerobot/transport/utils.py#L77)）。

| RPC | 数据方向与粒度 | 接收与消费规则 | 源码 |
|---|---|---|---|
| `SendTransitions` | 采集端上行，每回合序列化一份 `list[Transition]` | 学习端逐条检查当前观测、下一观测与动作，任一项含 NaN 就丢弃该条记录；合格记录写入在线池，有示范集时干预步还写入离线池 | [learner.py#L969](../../../lerobot/src/lerobot/rl/learner.py#L969) |
| `SendInteractions` | 采集端上行，每回合一个统计字典 | 学习端为 `Interaction step` 加上恢复偏移，逐条按交互步记录日志；训练主循环只保留本轮读到的最后一条统计 | [learner.py#L938](../../../lerobot/src/lerobot/rl/learner.py#L938) |
| `StreamParameters` | 学习端下行，每次一份完整推理快照 | 服务端发送与采集端装载时各自只取本地队列中最新可用的快照，允许跳过中间版本 | [learner_service.py#L75](../../../lerobot/src/lerobot/rl/learner_service.py#L75)，[actor.py#L695](../../../lerobot/src/lerobot/rl/actor.py#L695) |

> [!NOTE] 回报日志与经验入池的时序
> 两条上行流各自在整条流结束时才返回 `Empty`，既没有共用的回合编号，也没有逐回合确认机制。学习端记录回报时，同一回合的经验可能仍在传输。核查某回合的经验是否已可供采样，须检查经验接收队列和回放池的实际写入情况。

> [!WARNING] 跨主机传输的信任边界
> 经验和参数以 `torch.save` 序列化，接收时设置 `weights_only=True`，统计字典则通过 `pickle.load` 还原。服务端与客户端分别使用 `add_insecure_port` 和 `insecure_channel`，只应允许可信对端接入，跨主机部署时须限制访问并保护传输（[transport/utils.py#L117](../../../lerobot/src/lerobot/transport/utils.py#L117)，[learner.py#L532](../../../lerobot/src/lerobot/rl/learner.py#L532)，[actor.py#L474](../../../lerobot/src/lerobot/rl/actor.py#L474)；详见 [[architecture/runtime/transport|传输协议]]）。

## 4. 从单步经验到策略更新

### 4.1 观测保留与实际动作记录

每个控制周期开始时，采集循环 `act_with_policy` 先按 `input_features` 从环境处理后的观测中保留学习所需的字段，再将观测预处理后送入策略。对于混合动作，后处理器只变换连续分量，随后将末列的离散类别拼回动作向量（[actor.py#L302](../../../lerobot/src/lerobot/rl/actor.py#L302)）。

保留当前观测必须先于环境步进。单步环境函数会将传入记录的观测替换为运动学计算所需的原始关节位置，再由动作处理器选择策略动作或人工接管动作。环境步进后，采集端将先前保留的观测与环境处理器返回的 `EnvTransition` 组合成训练用的 `Transition`（[gym_manipulator.py#L561](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L561)，[actor.py#L334](../../../lerobot/src/lerobot/rl/actor.py#L334)，[transition.py#L22](../../../lerobot/src/lerobot/utils/transition.py#L22)）。

| `Transition` 字段 | 数据来源与语义 |
|---|---|
| `state`、`next_state` | 当前步保留的观测与步进后的新观测，两者均按 `input_features` 筛选 |
| `action` | 从 `complementary_data["teleop_action"]` 取出实际采用的高层控制向量；该向量位于逆运动学之前，转换出的关节目标还可能经过限幅（详见 [[algorithms/rl/hil\|人工接管如何改写动作]]） |
| `reward`、`done`、`truncated` | 与所选动作对应的奖励、终止标志和截断标志 |
| `complementary_info` | 离散动作惩罚 `discrete_penalty` 与本步是否发生人工干预的标志 |

当 `done or truncated` 成立时，采集端先以非阻塞方式尝试装入本地队列中的最新权重，随后将本回合的经验逐条移至 CPU，整体序列化后放入发送队列，再提交统计并复位环境。通信任务在序列化完成后才开始分片，因此回合越长，采集端驻留的经验越多，回合首步经验等待上传的时间也越长（[actor.py#L381](../../../lerobot/src/lerobot/rl/actor.py#L381)，[actor.py#L725](../../../lerobot/src/lerobot/rl/actor.py#L725)）。

### 4.2 回放采样与优化步计数

学习端每轮先排空经验队列中当前可见的记录，再读取统计。只有在线池长度达到 `online_step_before_learning` 时，主循环才调用 `training_step()`，离线示范数量不计入这道门槛。回放池由 `storage_device` 指定存储设备，模型与训练批次的目标设备由 `policy.device` 指定（[learner.py#L384](../../../lerobot/src/lerobot/rl/learner.py#L384)，[learner.py#L808](../../../lerobot/src/lerobot/rl/learner.py#L808)）。

学习端直接构造 `OnlineOfflineMixer`，用 `online_ratio` 指定在线样本比例。`RLTrainer` 在首次训练时创建并缓存采样迭代器，逐批预处理 `state` 与 `next_state`。算法决定一次更新取用多少批数据，并将训练指标汇总为 `TrainingStats` 返回（[learner.py#L354](../../../lerobot/src/lerobot/rl/learner.py#L354)，[trainer.py#L48](../../../lerobot/src/lerobot/rl/trainer.py#L48)，[base.py#L51](../../../lerobot/src/lerobot/rl/algorithms/base.py#L51)，[configs.py#L38](../../../lerobot/src/lerobot/rl/algorithms/configs.py#L38)）。

> [!NOTE] 混合器选择与迭代器缓存
> 学习端构造混合器时未按配置中的 `mixer` 名称分派。若在训练期间更换混合器，须同时重建 `RLTrainer` 缓存的迭代器，否则后续批次仍取自原来的回放池。相邻记录对采样结果的影响见 [[algorithms/rl/replay|回放的相邻性假设]]。

交互步与优化步分别度量环境进度和训练进度。`Interaction step` 是从 0 开始的环境循环下标，`optimization_step` 则在每次 SAC 更新时增加 1，一次更新可包含多次 critic 更新。在线池达到门槛后，即使暂时没有新回合到达，学习端仍会从已有经验中反复采样并继续优化（详见 [[algorithms/rl/sac|SAC 的一次 update]]）。

### 4.3 参数发布与回合边界

快照从生成到发送要经过两次时间检查。学习端每完成一个训练步，只有距上次快照入队的时间**超过**发布间隔，才将新快照放入队列。服务端则从上一次发送完成时起计算下一次允许发送的时间。取队列数据时，`get_last_item_from_queue` 会丢弃较早的快照，只返回最新可用版本（[learner.py#L417](../../../lerobot/src/lerobot/rl/learner.py#L417)，[queue.py#L25](../../../lerobot/src/lerobot/rl/queue.py#L25)）。

以默认的在线样本门槛 100 条、参数发布间隔 4 秒为例。假设每回合 60 步，每秒执行 10 步，忽略复位与经验上传耗时，且所有记录均通过入池检查。每个回合持续 6 秒，第二回合结束时在线池首次达到训练门槛（[configuration_gaussian_actor.py#L151](../../../lerobot/src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py#L151)，[configuration_gaussian_actor.py#L55](../../../lerobot/src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py#L55)）。

| 时刻 | 采集端的回合边界 | 学习端的经验与更新 |
|---|---|---|
| 第 6 秒 | 第一回合结束，检查权重后提交 60 条经验 | 在线池有 60 条，尚未达到 100 条 |
| 第 12 秒 | 第二回合结束，先检查权重，再提交第二批经验 | 在线池累计 120 条，开始采样更新；此时采集端已完成本次权重检查 |
| 第 18 秒 | 第三回合结束，再次检查本地参数队列 | 若已抽到第二批经验、完成更新且快照已送达，采集端最早可在此时装入相应权重，供第四回合使用 |

> [!NOTE] 首次推理与参数生效时间
> 首次推理与首次接收参数之间没有同步屏障，第一回合直接使用本地初始化的策略。缩短发布间隔可以减少快照等待发送的时间，但采集端仍在回合边界检查权重。若采样、计算或传输使快照错过第 18 秒的检查，装载就要等到后续回合结束。

## 5. 推理快照与训练状态恢复

SAC 通过 `get_weights` 与 `load_weights` 交换推理快照，其中 `policy` 键对应 `policy.actor` 的状态字典，使用离散夹爪时还需传递 `discrete_critic`。启用编码器共享时，策略网络与价值网络引用同一编码器对象。调整权重结构时须同步核查发布、装载与离散动作分支；若新增仅供训练使用的价值头，则须将其纳入算法状态的保存与恢复（[sac_algorithm.py#L501](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L501)）。

| 保存位置 | 状态所有者与用途 | 保存与恢复规则 |
|---|---|---|
| `checkpoints/<step>/pretrained_model/` | 策略、处理器及配置 | 保存推理所需的模型结构、权重与处理器状态，包括由策略持有的编码器参数 |
| `checkpoints/<step>/algorithm/` | SAC 持有的连续 critic、目标网络及温度参数 | `SAC.state_dict` 保存各网络的非编码器部分与 `log_alpha`；恢复时原位复制温度参数，保留优化器对参数对象的引用（[sac_algorithm.py#L520](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L520)） |
| `checkpoints/<step>/training_state/` | 通用优化器状态、随机状态与两类步数 | 强化学习入口重写 `training_step.json`，将优化步和交互步分别保存为 `step` 与 `interaction_step`（[learner.py#L609](../../../lerobot/src/lerobot/rl/learner.py#L609)） |
| 输出目录下的 `dataset/` 与 `dataset_offline/` | 在线与离线回放池最近一次导出的数据 | 先更新 `last`，再分别删除旧目录并重建；各历史检查点没有独立的回放副本（[learner.py#L617](../../../lerobot/src/lerobot/rl/learner.py#L617)） |

> [!WARNING] 恢复点的权重来源、加载顺序与计数
> 1. **策略权重来源**：`handle_resume_logic` 从 `last` 读取训练配置。通用配置区分初始权重路径 `pretrained_path` 与恢复路径 `checkpoint_path`，但学习端调用 `make_policy` 时未显式传入后者，工厂默认取策略的 `pretrained_path`。恢复时应核查实际载入的权重路径（[learner.py#L683](../../../lerobot/src/lerobot/rl/learner.py#L683)，[train.py#L303](../../../lerobot/src/lerobot/configs/train.py#L303)，[learner.py#L321](../../../lerobot/src/lerobot/rl/learner.py#L321)，[factory.py#L325](../../../lerobot/src/lerobot/policies/factory.py#L325)）。
> 2. **初始快照与算法状态**：学习端先将初始快照入队，再调用 `load_training_state` 恢复优化器、随机状态、步数和算法张量。若缺少 `algorithm/` 目录，算法张量保留初始化值；若加载时发生异常，函数返回两个空计数 `(None, None)`（[learner.py#L337](../../../lerobot/src/lerobot/rl/learner.py#L337)，[learner.py#L743](../../../lerobot/src/lerobot/rl/learner.py#L743)）。
> 3. **交互步与回放数据**：若保存检查点的这一轮没有读到新统计，`interaction_step` 会写为 0，上一轮的统计不会沿用。核查恢复点时，应将权重来源、优化步、交互步与回放目录的导出时间逐项对齐（[learner.py#L587](../../../lerobot/src/lerobot/rl/learner.py#L587)；通用产物结构见 [[architecture/training/checkpoints|检查点与恢复]]）。

## 6. 并发约束与故障排查

切换到进程模式时，两端先检查平台是否支持指定的启动方式。若当前解释器尚未设置启动方式，则采用指定值；若已有设置与指定值冲突，入口会在服务通信前报错。嵌入已有应用时，应先核查宿主进程的初始化顺序，将启动方式设为 `None` 可沿用宿主的选择（[actor.py#L120](../../../lerobot/src/lerobot/rl/actor.py#L120)，[learner.py#L125](../../../lerobot/src/lerobot/rl/learner.py#L125)，[process.py#L27](../../../lerobot/src/lerobot/utils/process.py#L27)）。

学习端服务线程池的 `MAX_WORKERS` 为 3，恰好对应单个采集端的三条常驻流。扩展到多个采集端时，除服务线程数外，还须考虑参数队列中多个订阅者之间的竞争，以及来自不同环境的经验在回放池中的相邻关系（[learner.py#L519](../../../lerobot/src/lerobot/rl/learner.py#L519)，[learner_service.py#L42](../../../lerobot/src/lerobot/rl/learner_service.py#L42)）。

> [!WARNING] 采集步数上限与停止事件
> `online_steps` 限制采集循环的总步数，学习端则将它传给检查点保存条件。若步数耗尽时回合尚未结束，采集端保留的尾部经验不会进入提交分支。学习端的 `while True` 循环依靠停止事件退出，采集预算耗尽后仍可能继续优化（[actor.py#L296](../../../lerobot/src/lerobot/rl/actor.py#L296)，[learner.py#L457](../../../lerobot/src/lerobot/rl/learner.py#L457)）。

| 现象 | 触发机制 | 排查与处理 |
|---|---|---|
| 第二个采集端在握手时持续等待 | 已建立的三个长调用可能占满服务线程。即使扩大线程池，多个订阅者仍竞争同一参数队列中的最新项 | 核查常驻调用与可用线程数。若要求各订阅者收到同一版本，须分别向各端分发快照，并按采集来源区分步数、回合和相邻状态 |
| 采集持续运行，学习端反复使用旧经验 | 发送任务捕获 RPC 错误后记录日志并退出。通道有重试配置，应用层缺少按回合重放或去重的记录 | 依次检查发送任务、接收队列与实际入池量，另行核查统计流（[actor.py#L577](../../../lerobot/src/lerobot/rl/actor.py#L577)，[transport/utils.py#L157](../../../lerobot/src/lerobot/transport/utils.py#L157)） |
| 采集步数耗尽后进程迟迟不退出 | 异常路径会设置停止事件，正常返回时则直接关闭队列并调用 `join`，此时后台任务可能仍在等待 | 检查停止事件是否已设置、发送生成器是否仍在等待队列数据，以及远端参数流是否已结束（[actor.py#L188](../../../lerobot/src/lerobot/rl/actor.py#L188)，[actor.py#L652](../../../lerobot/src/lerobot/rl/actor.py#L652)） |
| 推理频率达标，实际控制周期仍超时 | 策略计时只覆盖预处理、推理和后处理，循环末尾按整个控制周期的已用时间计算剩余等待时间 | 分别计量环境步进、分类器、回合序列化与复位耗时，尤其要检查回合结束所在的控制周期（[actor.py#L306](../../../lerobot/src/lerobot/rl/actor.py#L306)，[actor.py#L422](../../../lerobot/src/lerobot/rl/actor.py#L422)） |
