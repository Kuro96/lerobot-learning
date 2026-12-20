# 在线强化学习：谁采集经验，谁更新策略
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/runtime/simulation|下一章：仿真环境]]

假设人刚接管了机械臂，纠正了夹爪位置。下一步机器人会用上这次纠正吗？要回答这个问题，先找出三个时间点：actor 何时提交这段经验，learner 何时抽到它，actor 何时装入更新后的权重。三者分别由**回合边界、回放采样、参数流与下一次回合边界**决定。即使在同一台机器上，控制循环也不会等待每次梯度更新。

[Luo 等人的 HIL-SERL 论文](https://arxiv.org/abs/2410.21845) 把示范、在线纠正和成功分类器结合起来。LeRobot 0.7.2 将这个闭环拆成两个入口：[`rl.actor`](../../../lerobot/src/lerobot/rl/actor.py#L113) 在环境侧运行本地策略，[`rl.learner`](../../../lerobot/src/lerobot/rl/learner.py#L120) 在训练侧提供服务。这里的 actor 既可指采集进程，也可指高斯策略里的连续动作网络。下文用“采集端”和“策略网络”区分两者。

## 进程之间传什么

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

图中的队列都位于各自端内。采集端先调用 `establish_learner_connection`，最多尝试 30 次，捕获 RPC 错误后等待 2 秒；`Ready` 的实现直接返回空消息。它只表明服务能响应，此时训练端可能仍在建模或载入示范。通信任务和主循环的启动见 [actor_cli](../../../lerobot/src/lerobot/rl/actor.py#L132)、[start_learner_threads](../../../lerobot/src/lerobot/rl/learner.py#L206)、[握手逻辑](../../../lerobot/src/lerobot/rl/actor.py#L430) 和 [Ready](../../../lerobot/src/lerobot/rl/learner_service.py#L134)。

两个入口都调用 `make_policy(cfg=cfg.policy, env_cfg=cfg.env)` 和 `make_algorithm`。采集端调用 `policy.eval()`，也会构造 SAC 的价值网络和温度；训练端调用 `policy.train()`，再由 `RLTrainer` 触发优化器创建。因而采集端的内存预算还要计入算法构造的网络。两端用各自的 `cfg.policy.dataset_stats` 构造处理器，参数流不会校准相机顺序、动作单位或统计量。见 [采集端构造](../../../lerobot/src/lerobot/rl/actor.py#L253)、[训练端构造](../../../lerobot/src/lerobot/rl/learner.py#L321)、[SAC 构造](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L53)。

### 配置通过哪几道检查

[`TrainRLServerPipelineConfig.validate`](../../../lerobot/src/lerobot/rl/train_rl.py#L29) 先调用通用训练配置校验，再为缺省 `algorithm` 创建 `sac`，把缺失的 `algorithm.policy_config` 指向 `policy`。策略注册名为 `gaussian_actor`。算法配置注册表负责解析名字，[运行时工厂](../../../lerobot/src/lerobot/rl/algorithms/factory.py#L62) 目前只分派 `sac`。[[algorithms/rl/tdmpc|TD-MPC]] 的训练目标和规划器位于策略内部，走另一条路径。

两端都从[环境声明的特征](../../../lerobot/src/lerobot/envs/utils.py#L148) 补齐[尚未指定的策略特征](../../../lerobot/src/lerobot/policies/factory.py#L341)。例如手柄录制了四列动作，策略只预测三维连续量，夹爪由离散头附加。此时需要在策略输出中保留三维，若把四列都当作连续量，发送给环境的动作就会多一列。

这里有两个启动陷阱：

- RL 配置允许 `dataset=None`，混合器也有纯在线分支；[父类校验](../../../lerobot/src/lerobot/configs/train.py#L365) 却直接访问 `self.dataset.repo_id` 和 `image_transforms`。经这两个入口校验时，省略数据集会先在父类报错。
- 父类对已存在的显式 `Path` 输出目录有[覆盖保护](../../../lerobot/src/lerobot/configs/train.py#L355)。learner 先创建日志目录后，若 actor 在同一文件系统用同一显式路径且 `resume=False`，第二次校验可能失败。两端可分别指定新输出目录；模型配置、特征、归一化与通信地址仍需对齐。

### 三条 RPC 流如何交付数据

以 [services.proto 的方法签名](../../../lerobot/src/lerobot/transport/services.proto#L28) 为准。每个分片只有 `transfer_state` 和 `data`。例如一个序列化后恰好 5 MiB 的回合，按 2 MiB、2 MiB、1 MiB 发送，状态依次为 `BEGIN/MIDDLE/END`。小于等于 2 MiB 的非空消息只发 `END`。接收端遇 `BEGIN` 清空缓冲，遇 `END` 才把完整字节串入队；4 MiB 是单条 RPC 消息限制。参见 [分片](../../../lerobot/src/lerobot/transport/utils.py#L38) 和 [重组](../../../lerobot/src/lerobot/transport/utils.py#L77)。

| RPC | 数据方向与粒度 | 消费者的处理 |
|---|---|---|
| `SendTransitions` | 采集端上行；一次序列化一个回合的 `list[Transition]` | [训练主循环](../../../lerobot/src/lerobot/rl/learner.py#L969) 逐条过滤观测、下一观测或动作含 NaN 的记录，合格者进在线池；有示范集时，干预步再进离线池 |
| `SendInteractions` | 采集端上行；每回合一个统计字典 | [统计处理](../../../lerobot/src/lerobot/rl/learner.py#L938) 给 `Interaction step` 加恢复偏移，按交互步记录，一个训练循环只保留本轮取到的最后一条 |
| `StreamParameters` | 训练端下行；完整推理快照 | [服务端](../../../lerobot/src/lerobot/rl/learner_service.py#L75) 和 [采集端](../../../lerobot/src/lerobot/rl/actor.py#L695) 各自只取队列里最新可用的一份，允许跳过中间版本 |

两个上行 RPC 都在流结束时才返回 `Empty`。流间没有共用的回合编号或逐回合确认。看见回报日志时，同一回合可能仍在另一条流里传输。经验和参数用 `torch.save` 序列化，接收时设置 `weights_only=True`；统计用 `pickle.load`。服务端与客户端分别调用 [add_insecure_port](../../../lerobot/src/lerobot/rl/learner.py#L532) 和 [insecure_channel](../../../lerobot/src/lerobot/rl/actor.py#L474)。[反序列化入口](../../../lerobot/src/lerobot/transport/utils.py#L117) 要求对端可信，跨主机使用时应限制访问并保护传输。通用通信层参见 [[architecture/runtime/transport|传输协议]]。

## 从一帧到一批梯度

1. **先保留学习用观测。** [`act_with_policy`](../../../lerobot/src/lerobot/rl/actor.py#L302) 按 `input_features` 过滤环境处理后的观测，再将其预处理给策略。混合动作只对连续部分做后处理，末列类别直接拼回。这个顺序很重要：[单步环境函数](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L561) 会把传入 transition 的观测换为运动学所需的原始关节位置。
2. **把实际采用的高层动作配给它导致的结果。** 环境处理器交付 `EnvTransition`。采集端从 `complementary_data["teleop_action"]` 取出被选中的控制向量，与先前保留的观测、新观测、奖励、`done`、`truncated` 和两项附加信息组成 [训练用 Transition](../../../lerobot/src/lerobot/utils/transition.py#L22)。这个向量位于逆运动学之前；关节目标可能还经过限幅。见 [字段转换](../../../lerobot/src/lerobot/rl/actor.py#L334) 与 [[algorithms/rl/hil|人工接管如何改写动作]]。
3. **回合结束时提交。** `done or truncated` 先触发非阻塞的权重装载，然后才[提交回合、统计并复位](../../../lerobot/src/lerobot/rl/actor.py#L381)。[推送函数](../../../lerobot/src/lerobot/rl/actor.py#L725) 此时才逐条搬到 CPU 并整体序列化。长回合同时增加驻留内存和首批经验的等待时间；分片发生在序列化之后。
4. **训练端消费。** [主循环](../../../lerobot/src/lerobot/rl/learner.py#L384) 先排空当前可见的经验，再读统计。在线池长度达到 `online_step_before_learning` 才调用 `training_step()`。无论离线池多大，这道门槛只数在线池。`storage_device` 传给[回放池](../../../lerobot/src/lerobot/rl/learner.py#L808)，模型和训练批次的目标设备由 `policy.device` 控制。
5. **分离抽样和更新。** learner 直接构造 `OnlineOfflineMixer`，读取 `online_ratio`；配置中的 `mixer` 名称在[此处](../../../lerobot/src/lerobot/rl/learner.py#L354) 没有参与分派。[RLTrainer](../../../lerobot/src/lerobot/rl/trainer.py#L48) 首次训练时创建并缓存迭代器，逐批预处理 `state`、`next_state`；[算法](../../../lerobot/src/lerobot/rl/algorithms/base.py#L51) 自行决定取几批，返回 [TrainingStats](../../../lerobot/src/lerobot/rl/algorithms/configs.py#L38)。更换混合器要重建迭代器，否则仍从原来的池取样。采样偏差见 [[algorithms/rl/replay|回放的相邻性假设]]。

### 算一遍更新延迟

取[默认设置](../../../lerobot/src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py#L151)：在线门槛 100，发布间隔 [4 秒](../../../lerobot/src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py#L55)。假设每回合 60 步，每秒 10 步，忽略复位耗时与丢弃的记录。第 6 秒在线池收到 60 条；第 12 秒收到第二批，累计 120 条后才能更新。第二回合结束时采集端已经取过快照，所以由第二批经验产生的更新，最早能在第 18 秒的回合边界装入，供第四回合使用。能否赶上取决于抽样、计算与传输耗时。

还有两道时间检查：[训练端](../../../lerobot/src/lerobot/rl/learner.py#L417) 在一次训练步后，距上次入队时间**超过**间隔才入队；服务端从上一次发送完成起再限制发送频率。`get_last_item_from_queue` 会[丢弃较早的快照](../../../lerobot/src/lerobot/rl/queue.py#L25)。减小间隔能缩短等待发送的时间，回合长度仍决定何时生效。首回合直接用本地初始化结果，首次接收参数与首次推理之间没有同步屏障。

`Interaction step` 是从零开始的环境循环下标。`optimization_step` 由 [[algorithms/rl/sac|SAC 的一次 update]] 增加一，期间可执行多次 critic 更新。门槛满足后，训练端即使暂时没有新回合也会继续优化。`online_steps` 限制[采集循环](../../../lerobot/src/lerobot/rl/actor.py#L296)，在训练端还传给[保存条件](../../../lerobot/src/lerobot/rl/learner.py#L457)；训练端 `while True` 的退出条件是停止事件。若采集预算耗尽时回合尚未结束，尾部列表没有走提交分支。

## 并发、故障和扩容

[采集端](../../../lerobot/src/lerobot/rl/actor.py#L120)与[训练端](../../../lerobot/src/lerobot/rl/learner.py#L125)启动进程模式前，都要处理当前解释器中已有的多进程设置。[公共函数](../../../lerobot/src/lerobot/utils/process.py#L27)检查目标方式在平台上是否可用；尚未设置时指定它，已存在且不同则报错。嵌入已有应用时，配置为 `None` 会沿用宿主选择。这个冲突会在服务通信前发生，应先查宿主进程的初始化顺序。

两侧 `concurrency` 分开配置，默认是线程，进程模式默认 `spawn`。采集端用三个后台任务分别接收参数、发送经验、发送统计。训练端用一个通信任务托管 gRPC 服务，训练主循环是回放写入和模型更新的所有者。[服务端线程池](../../../lerobot/src/lerobot/rl/learner.py#L519) 的 [MAX_WORKERS 为 3](../../../lerobot/src/lerobot/rl/learner_service.py#L42)，恰好对应单个采集端的三条常驻流。

| 现象 | 沿哪条边界查 |
|---|---|
| 第二个采集端卡在握手 | 三个长调用可能占满服务线程。即使增大线程池，参数队列仍由多个消费者争取最新项，无法保证每个订阅者都收到同一版。多采集端设计还需按来源区分步数、回合和相邻状态。 |
| 采集还在跑，训练端只反复使用旧经验 | [发送工作函数](../../../lerobot/src/lerobot/rl/actor.py#L577) 捕获 RPC 错误后记日志并退出。[通道重试配置](../../../lerobot/src/lerobot/transport/utils.py#L157) 之外，应用层没有按回合重放或去重的记录。应分别看发送任务、接收队列、入池量与统计流。 |
| 采集步数用完，进程迟迟不退出 | [清理逻辑](../../../lerobot/src/lerobot/rl/actor.py#L188) 在异常路径设置停止事件，正常返回后直接关队列并 `join`。[发送生成器](../../../lerobot/src/lerobot/rl/actor.py#L652) 和接收流还受停止事件、队列或远端流状态控制，正常耗尽步数时存在等待风险。 |
| 推理频率足够，实际控制周期仍超时 | [计时块](../../../lerobot/src/lerobot/rl/actor.py#L306) 覆盖策略预处理、推理与后处理。环境步进、分类器、回合序列化和复位在计时块外，最终按整个循环耗时[补足周期](../../../lerobot/src/lerobot/rl/actor.py#L422)。 |

## 参数下发和恢复是两套接口

[`get_weights` / `load_weights`](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L501) 传输 `policy.actor` 的状态字典，键为 `policy`；使用离散夹爪时另传 `discrete_critic`。共享编码器时，策略网络引用同一个编码器对象。改动权重结构时，应一起检查发布方、装载方及离散动作分支。新增一个只在训练中使用的价值头，则涉及另一套接口：

| 保存位置 | 状态所有者与用途 |
|---|---|
| `checkpoints/<step>/pretrained_model/` | 策略、处理器及配置；提供推理所需的模型结构和权重 |
| `checkpoints/<step>/algorithm/` | [SAC.state_dict](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L520) 收集连续 critic、目标网络的非编码器部分和 `log_alpha`；温度原位复制，保持优化器引用 |
| `checkpoints/<step>/training_state/` | 通用优化器与随机状态；RL [重写 training_step.json](../../../lerobot/src/lerobot/rl/learner.py#L609)，写入优化步和交互步 |
| 输出目录下 `dataset/` 与 `dataset_offline/` | 在线、离线回放的最近一次导出；[先更新 last，再分别删除旧目录并重建](../../../lerobot/src/lerobot/rl/learner.py#L617)，回放数据不随每个历史步骤独立归档 |

恢复时有三个值得逐项核对的状态。第一，[`handle_resume_logic`](../../../lerobot/src/lerobot/rl/learner.py#L683) 从 `last` 读训练配置。通用配置区分初始 `pretrained_path` 和恢复用 `checkpoint_path`（[定义](../../../lerobot/src/lerobot/configs/train.py#L303)），RL [调用 make_policy](../../../lerobot/src/lerobot/rl/learner.py#L321) 时没显式传入后者；[工厂](../../../lerobot/src/lerobot/policies/factory.py#L325) 默认使用策略的 `pretrained_path`。恢复排查要追到实际权重来源。

第二，初始推送在 [load_training_state 之前](../../../lerobot/src/lerobot/rl/learner.py#L337)。后者恢复优化器、随机数、计数和算法张量，缺少算法目录时保留初始化值，遇加载异常时[返回两个空计数](../../../lerobot/src/lerobot/rl/learner.py#L743)。第三，保存时若这一轮没有新统计，`interaction_step` [会写成 0](../../../lerobot/src/lerobot/rl/learner.py#L587)，上一轮统计不会自动沿用。核对恢复点时，应把权重来源、两类计数与回放目录的时间对应起来；通用产物结构见 [[architecture/training/checkpoints|检查点与恢复]]。
