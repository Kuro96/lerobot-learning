# 机器人部署：控制循环、录制策略与会话生命周期
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/runtime/inference|下一章：推理引擎]]

假设机器人正在自主抓取，操作者看见它将要碰倒杯子，希望接管、纠正，再交还给模型。这时有三件事必须协调：谁能下发下一条命令，旧轨迹还剩多少可以使用，哪些帧应进入数据集。LeRobot 把控制权与录制规则交给 `RolloutStrategy`，把动作计算和失效交给 `InferenceEngine`，把实际读写和保持命令留给机器人侧。这里的“策略”有两层：`strategy` 组织运行过程，`policy` 从观测产生动作。

## 从配置到第一次读数

入口 [`lerobot_rollout.rollout`](../../../lerobot/src/lerobot/scripts/lerobot_rollout.py#L235) 建立退出事件和可选可视化，构造 `RolloutContext`，再按策略配置创建对象。常规路径调用一次 `setup → run → teardown`。交互路径仍只执行一次安装和清理，中间可以多次运行。`setup` 和 `run` 在 `try` 内，`finally` 调用 `teardown`；若引擎或交互控制器记录了终止故障，入口最终以状态 1 退出。

[`RolloutConfig.__post_init__`](../../../lerobot/src/lerobot/rollout/configs.py#L357) 先查组合是否成立。默认是 `base + sync`，策略频率 30 Hz，插值倍率 1。需要录制的策略要求 `dataset.repo_id`，新建数据集的帧率要与策略频率一致。需要流式编码的策略会将该选项置为真。远端模式的策略、设备与编译选项归服务端所有，传入本地 `policy`、`device` 或开启本地编译会被拒绝。任务只在一端为空时从 `task` 与 `dataset.single_task` 互填；录制配置存在时，本地引擎取 `dataset.single_task`。

```mermaid
flowchart TD
    A[解析配置与退出事件] --> B{推理位置}
    B -->|本地| C[加载策略并检查调用能力]
    B -->|远端| D[发现部署并取得能力描述]
    C --> E[准备设备并核对特征]
    D --> F[准备设备并要求本地保持能力]
    E --> G[组装本地推理引擎与数据上下文]
    G --> H[连接设备并采集初始位置]
    F --> I[连接设备并采集初始位置]
    I --> R[核对特征、申请会话并组装远端引擎]
    H --> J[策略 setup]
    R --> J
    J --> K[一次或多次 run]
    K --> L[策略 teardown]
```

本地 [build_rollout_context](../../../lerobot/src/lerobot/rollout/context.py#L501) 先加载检查点，异步模式验证整块预测能力；启用 RTC 时注入部署配置并按策略提供的方法重新初始化 RTC 处理器。随后 [构造设备对象](../../../lerobot/src/lerobot/rollout/context.py#L334)，检查频率，必要时核对仿真描述。对象构造与硬件 `connect()` 分开，便于在实际连接前发现不兼容。仿真机器人在构造阶段就会创建模拟器。远端分支另有准入与会话清理，见 [[architecture/runtime/remote|远端部署]]。

[`RolloutContext`](../../../lerobot/src/lerobot/rollout/context.py#L260) 把跨策略共享的状态分成五份：

| 所属对象 | 持有的关键状态 | 谁用它 |
|---|---|---|
| `runtime` | 解析后的配置、退出事件、节拍报告回调 | 策略循环与交互控制器 |
| `hardware` | `ThreadSafeRobot`、遥操作器、首次观测中 `.pos` 的位置字典 | 控制线程、接管与归位流程 |
| `policy` | 推理引擎，本地还持有策略及前后处理器 | 策略只需通过引擎请求动作 |
| `processors` | 机器人观测、遥操作动作、机器人动作三条处理链 | 连接模型所见数据与驱动命令 |
| `data` | 可选数据集、观测与记录特征、`ordered_action_keys` | 整理张量、按名字下发与记录 |

[连接顺序](../../../lerobot/src/lerobot/rollout/context.py#L386) 为机器人、第一次读观测、遥操作器。初始位置是启动现场的测量值。远端分支在 [连接后才发起准入](../../../lerobot/src/lerobot/rollout/context.py#L818)，部署忙时设备可能已经连接。连接中途出错会清理已连接资源；本地上下文装配失败还会 [关闭已经创建的数据集](../../../lerobot/src/lerobot/rollout/context.py#L700)。上下文成功交付后，资源清理由策略接手。扩展工厂时要留意 `create_strategy` 在入口的 `try` 之前；插件构造函数在此抛错时，常规的 `strategy.teardown` 尚未受保护。

## 一条命令怎样找到正确的关节

本地真实硬件路径 [筛选观测和动作特征](../../../lerobot/src/lerobot/rollout/context.py#L575)：相机形状保留，标量电机通道主要由 `.pos`、`.vel` 后缀识别。仿真路径还保留其他标量。随后分别对状态和动作调用 [`_align_to_checkpoint_order`](../../../lerobot/src/lerobot/rollout/context.py#L135)。当标量名字集合与检查点 `action_feature_names` 相同，按检查点顺序排列；集合不同，例如状态额外含速度，保留设备顺序。最后经处理器聚合特征，再拒绝 `observation.state` 与动作键同集合却不同序的情形。

例如硬件枚举顺序是 `[腕,肩]`，训练顺序是 `[肩,腕]`。若模型给出 `[20,5]`，只调整发送字典会把输出正确地标成肩 20、腕 5，却仍让模型读到颠倒的输入。两侧都对齐才能让状态向量、目标向量和关节名一致。若状态还多一个底座速度，名称集合已不同，这条自动排序规则不会推断它在训练向量中的含义；应回到 [[architecture/core/features|特征与列序]] 核对检查点和处理器。相机名另由 `rename_map` 处理，本地无显式映射时会检查期望和实际的视觉键集合是否有一方包含另一方。

## 一个自主控制周期

沿 [BaseStrategy.run](../../../lerobot/src/lerobot/rollout/strategies/base.py#L44) 跟踪。`setup` 通过 [_init_engine](../../../lerobot/src/lerobot/rollout/strategies/core.py#L95) 创建插值器、配置状态报告、清控制状态并启动引擎。每次 `run` 新建 `CycleTimer`，调用 `resume()`，检查退出与时长，开始采集。

1. **每个电机周期读硬件。** [ThreadSafeRobot.get_observation](../../../lerobot/src/lerobot/rollout/robot_wrapper.py#L50) 在驱动读数前记录单调时钟，观测年龄因此包含等待相机和设备的时间。读取完成后缓存可用于位置保持的测量。
2. **按策略频率处理观测。** [观测辅助函数](../../../lerobot/src/lerobot/rollout/strategies/core.py#L226) 仅在没有缓存或插值器需要新端点时跑 `robot_observation_processor` 并 `notify_observation`。中间周期复用处理后的观测，但动作处理器仍能读到本周期的原始值。启用编译时，预热阶段继续检查截止时间并按节拍等待；转为就绪后清理预热状态。
3. **取得并提交目标。** [send_next_action](../../../lerobot/src/lerobot/rollout/strategies/core.py#L535) 通过 `next_interpolated_action` 按需向引擎取动作，校验列数，把端点或插值向量按 `ordered_action_keys` 还原成字典。`robot_action_processor((action_dict, obs_raw))` 得到驱动命令。`commit_action` 在发送前再查一次许可，成功后通知引擎。
4. **记录本周期结果。** 返回的 transition 包含规范动作字典，拉取新端点时还可能带模型的附加预测。录制策略通常要等 `emitted_policy_action` 为真才把自主动作写入数据集。等待时返回 `None`，本周期仍可能发出本地保持命令。
5. **周期末处理询问并节拍等待。** `engine.pump_query(obs_processed)` 推进文本请求；仿真 episode 结束时，`base` 用 `_start_episode` 重开环境并清模型与插值状态。引擎动作与文本的线程边界见 [[architecture/runtime/inference|推理引擎]]。

这条路径上有三个容易混淆的量：`action_dict` 是可记录的规范目标，`processed` 是发给驱动的命令，`applied_action` 是驱动返回的实际应用目标。限幅或单位换算会使三者不同。位置保持使用最后一个量；录制自主数据时通常用第一个量。排查“数据集的值和电机命令不一致”，应并排查看处理前的动作和驱动返回值。

若 $f=30$ Hz、插值倍率为 3，理想情况下电机按 90 Hz 运行，处理观测与录制端点约为 30 Hz。插值器每次只取一个新端点，最后一个子步才标成策略动作。异步策略的预测还可能基于更早的快照；与端点同帧记录的缓存观测并非逐行动作的原始推理输入。需要追踪时应看动作来源的采集时间和请求标识。详见 [[algorithms/control/scheduling|游标与插值]]。

这个例子也能解释节拍报告。[CycleTimer.wait](../../../lerobot/src/lerobot/utils/cycle_timer.py#L379) 把三个电机周期合成一组，稳态组的总工作时间超过 33.3 ms 才报告策略频率不足。若三次分别用 15、6、6 ms，第一步超过 11.1 ms 的插值时隙，但整组仍有余量。首组含插值器初始化和可能连续两次的动作拉取，单独排除。[RolloutStatusReporter](../../../lerobot/src/lerobot/rollout/status.py#L82) 用区间内实际电机频率除以倍率显示 `loop`，同时列出整组超时、缺动作次数和近期推理延迟。看到 30 Hz 的 `loop` 仍可能有个别子步不均匀。

## 五种策略如何定义一次 episode

[策略工厂](../../../lerobot/src/lerobot/rollout/strategies/factory.py#L34) 按注册名分派内置实现，其他类型走配置类到实现类的命名约定。真正决定能否切换策略的是保存边界和控制权。

| 策略 | 一个 episode 的含义 | 适用边界 |
|---|---|---|
| `base` | 自主运行，不开录制数据集 | 允许交互和仿真 |
| `episodic` | 一轮限时策略执行，随后留出复位时间 | 允许仿真，可用遥操作器复位 |
| `sentry` | 连续运行，按估计的视频时长轮转 | 可跨交互段，强制流式编码 |
| `highlight` | 按键前一段历史，加上开始至结束按键之间的实时帧 | 单次运行，强制流式编码 |
| `dagger` | 每次人工纠正一个 episode，或持续记录并标注介入 | 必须配遥操作器，持续模式强制流式编码 |

录制共用 [数据集构造](../../../lerobot/src/lerobot/rollout/context.py#L428)。新库仓库名须以 `rollout_` 开头，策略可加额外特征；续录则读已存数据集的真实帧率，与 rollout 不符就关闭并报错。关于持久化格式见 [[architecture/hardware/recording|录制流程]]。

### Episodic：复位和重录的边界

[策略执行段](../../../lerobot/src/lerobot/rollout/strategies/episodic.py#L233) 运行到 `episode_time_s`、提前结束事件、退出或仿真终止。若设置正的 `duration` 而没有显式指定 `dataset.episode_time_s`，`setup` 会把它当作每轮时长。还要录下一轮或本轮要重录时，进入 [复位流程](../../../lerobot/src/lerobot/rollout/strategies/episodic.py#L159)。有反馈的主臂可平滑对到从臂，无反馈时可让从臂移到遥操作器目标；无遥操作器时按配置尝试回到初始位置。复位循环只做环境整理和可选遥操作，不写训练帧。重录分支清空当前缓冲区并继续，正常分支才保存并增加本次完成计数。

### Sentry：为什么保存会阻塞控制线程

[估计函数](../../../lerobot/src/lerobot/rollout/strategies/core.py#L440) 以最小相机的像素数 $S$、每像素 0.1 bit 和目标大小 $M$ MiB 估算轮转秒数 $8M\,2^{20}/(0.1Sf)$。每路相机单独写文件，选择最小分辨率是为了给低码率那一路更多时间。无视频特征时使用 300 秒。触发依据为经过时间，真实压缩大小还受画面内容和编码影响。

[保存与上传](../../../lerobot/src/lerobot/rollout/strategies/sentry.py#L200) 共用 `_episode_lock`。单线程上传器可在后台工作，但下次保存可能等待上一笔上传释放锁。异步引擎在轮转时通过 [`_pause_for_recording`](../../../lerobot/src/lerobot/rollout/strategies/core.py#L199) 先暂停、清插值和缓存并保持，保存成功且仍允许自主运行才恢复。这样一次慢磁盘写入不会让保存前预测的尾部突然重新下发。

`run()` 的 `finally` 保存有待写帧的尾段，尾段也计入跨段上传计数。`save_episode` 可能已经提交部分数据才失败，`_dataset_poisoned` 会禁止再开新段与后续上传，以免复用同一 episode 编号。数据集最终关闭留给 `teardown`。

**上传开关的作用范围。** 0.7.2 的 [周期上传触发点](../../../lerobot/src/lerobot/rollout/strategies/sentry.py#L240) 和 [后台任务](../../../lerobot/src/lerobot/rollout/strategies/sentry.py#L315) 直接走 `safe_push_to_hub`；`dataset.push_to_hub` 的判断位于 [退出时的补传分支](../../../lerobot/src/lerobot/rollout/strategies/sentry.py#L279)。[Highlight 的手动上传](../../../lerobot/src/lerobot/rollout/strategies/highlight.py#L269) 和 [DAgger 的后台上传](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L814) 也有独立入口。要求数据留在本机时，单独设置 `dataset.push_to_hub=false` 仍可能触发运行中上传。

### Highlight：回溯保存为何要等到端点

[HighlightStrategy](../../../lerobot/src/lerobot/rollout/strategies/highlight.py#L149) 在真正发出策略端点时消费按键事件。第一次按保存键先 `drain` 历史，再写当前帧；第二次先把当前帧加入 episode，再保存并标记它已消费，避免这个结束帧又成为下一段历史。默认策略窗口为 10 秒、1024 MiB。`s` 切换记录，`h` 请求上传。

[环形缓冲](../../../lerobot/src/lerobot/rollout/ring_buffer.py#L50) 由控制线程独占。以 30 Hz 为例，10 秒对应最多 300 帧，内存估计还会提前淘汰旧帧。这里有一个具体偏差：`deque(maxlen=...)` 达到帧数上限会自行丢掉最旧帧，`_current_bytes` 只在显式按内存淘汰时扣减。长时间只触及帧数上限时，字节计数可能偏大，随后比预期更早缩短可回溯窗口；`drain` 或 `clear` 会重置计数。

### DAgger：先交接控制权，再收集纠正

```mermaid
stateDiagram-v2
    [*] --> AUTONOMOUS
    AUTONOMOUS --> PAUSED: pause_resume
    PAUSED --> AUTONOMOUS: pause_resume
    PAUSED --> CORRECTING: correction
    CORRECTING --> PAUSED: correction
```

[键盘或踏板线程](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L100) 只写一个待处理的合法转换请求，控制线程消费后执行 [交接副作用](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L751)。自主运行中直接按纠正键没有对应转换。先暂停推理、清插值并保持；有反馈的主臂可移动到上一条从臂目标。进入纠正时重置遥操作处理器，无反馈设备可让从臂平滑靠近控制器目标，有反馈设备释放主臂扭矩。结束纠正回到暂停，恢复自主时重新初始化插值与引擎，重新取观测。

默认 [只录纠正](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L611)，每次 `CORRECTING → PAUSED` 保存一轮并计数。`record_autonomous=true` 改为 [持续录制](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L426)，自动段写 `intervention=False`，人工段写 `True`；轮转遇到正在纠正时延后。人工控制每个电机周期都下发，录制则以插值倍率为步幅抽样。保存期间若操作者已请求接管，`permits_autonomous_motion` 会阻止错误地恢复自主控制。这条运行路径产生带介入信息的数据，参数更新属于后续训练流程。

## 交互会话：段结束、复位和进程退出

[InteractiveSession](../../../lerobot/src/lerobot/rollout/interactive.py#L169) 负责终端输入与事件展示。[RolloutController](../../../lerobot/src/lerobot/rollout/controller.py#L146) 要求 `LinkedEvent` 和可重入的策略，内置仅 `base`、`sentry` 满足。退出事件由进程级父事件和可清除的段事件组成。`serve()` 只运行一次；每次 `/start` 请求在该线程内开启一段 `strategy.run()`。

- `/reset` [取消待启动请求、停止自动规划、恢复启动任务、暂停引擎并结束当前段](../../../lerobot/src/lerobot/rollout/controller.py#L246)。实际归位由 `serve` 线程执行。`reset()` 的布尔返回值指任务是否恢复，归位结果另由 `RESET_DONE`、`RESET_SKIPPED` 或 `RESET_FAILED` 事件表示。
- [段末](../../../lerobot/src/lerobot/rollout/controller.py#L404) 先暂停引擎、做可用保持，再取消未完成询问，清理自动规划结果。下一段开始前重置引擎、插值器和缓存观测。段内异常会使控制器结束，前一次失败的策略不会被重复启动。
- 人工 `set_task` 先停自动规划。外接 [VlmPlanner](../../../lerobot/src/lerobot/rollout/planner.py#L245) 将 `done` 识别为目标完成，上一条命令仍在进行时沿用当前任务；配置受限词表时拒绝表外指令。本地可尝试从训练数据集推断词表，[远端需要显式提供](../../../lerobot/src/lerobot/rollout/context.py#L723)。`/stop` 终止 `serve`，由入口执行最终清理。

终端输入也有时序。[监听线程](../../../lerobot/src/lerobot/utils/stdin_input.py#L108)在支持文件描述符轮询时直接读取字节并自行分行。这样一批到达的多条命令都能被处理；若只从带缓冲的流中读一行，余下内容可能已离开文件描述符，下一次轮询会一直等待。输入流结束时，代码先交付最后一条没有换行的命令，再由[会话回调](../../../lerobot/src/lerobot/rollout/interactive.py#L271)调用 `controller.stop()`。以管道只发一条 `/start` 后立刻关闭输入，会紧接着触发停止。阻塞读模式下，[停监听](../../../lerobot/src/lerobot/utils/stdin_input.py#L90)会忽略迟到的输入。

进程信号走[单独的事件路径](../../../lerobot/src/lerobot/scripts/lerobot_rollout.py#L248)。[信号处理器](../../../lerobot/src/lerobot/utils/process.py#L83)首次收到已注册的退出信号时设置事件；第二次直接以状态 1 退出。诊断收尾期间中断的运行时，应核对控制线程是否有时间处理第一个事件。

## 保持、归位与故障退出

[ThreadSafeRobot.configure_hold](../../../lerobot/src/lerobot/rollout/robot_wrapper.py#L98) 优先采用驱动自己的 `hold()`。退回位置保持时，驱动须明确支持，且所有动作通道都为 `.pos`。发送过命令后重发最近一次驱动返回的完整有限位置目标；首次命令之前用最近测量值。机械臂可能继续向目标收敛，保持不保证瞬时静止。混有速度通道时重发旧命令可能导致持续运动，因而不能套用这个位置规则。

[退出处理](../../../lerobot/src/lerobot/rollout/strategies/core.py#L282) 区分推理失败与命令失败。推理终止而硬件仍健康时，可能先保持，再停引擎，并依 `return_to_initial_position` 决定是否归位。该选项默认开启；有启动位置时通常会重新读观测，以 3 秒、50 Hz 线性移动到它。发送或保持失败则在机器人包装器里锁定首个错误，跳过后续归位动作。最后断开机器人和遥操作器，断开后的扭矩行为由驱动控制。诊断异常退出时，应先看 `hardware_failure` 和推理故障各自的来源，再看退出配置，才能解释为何一次网络故障后仍出现了本地归位运动。
