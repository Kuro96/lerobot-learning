# 机器人部署：控制循环、录制策略与会话生命周期

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/runtime/index|仿真与部署卷]] · [[architecture/runtime/evaluation|上一章：仿真评测]] · [[architecture/runtime/inference|下一章：推理引擎]]

机器人部署将本地或远端策略的预测转换为真机或仿真机器人的控制命令，并按需将观测与动作写入数据集。运行策略 `RolloutStrategy` 管理控制权与录制规则，推理引擎 `InferenceEngine` 负责计算动作并使过期动作失效，机器人端负责读写设备与执行保持命令。LeRobot 0.7.2 的部署入口 `lerobot_rollout.rollout` 创建退出事件，按需初始化可视化功能，随后装配运行上下文并创建运行策略（[lerobot_rollout.py#L235](../../../lerobot/src/lerobot/scripts/lerobot_rollout.py#L235)）。

## 1. 控制权与运行状态的归属

模型策略（`policy`）根据观测预测动作，运行策略（`strategy`）决定何时采用模型预测、何时允许人工接管，以及哪些帧属于同一回合。一次 `strategy.run()` 对应一个运行段。同一段内，`base` 可以连续执行多个仿真回合，`sentry` 则可以将连续采集的帧分成多个数据集回合保存。

各类运行策略通过 `RolloutContext` 访问五组共享状态。以自主控制为例，控制线程从 `hardware` 读取观测，经 `processors` 处理后通知推理引擎，再按 `data` 中的动作键顺序把预测向量还原为具名目标。更换推理位置时，设备连接与动作下发仍由机器人端管理（[context.py#L260](../../../lerobot/src/lerobot/rollout/context.py#L260)）。

| 所属对象 | 持有的关键状态 | 使用方与职责 |
|---|---|---|
| `runtime` | 解析后的配置、退出事件、节拍报告回调 | 运行策略与交互控制器据此管理运行段和退出时机 |
| `hardware` | `ThreadSafeRobot`、遥操作器、从首次观测的 `.pos` 通道提取的初始位置字典 | 控制线程读写设备，接管与归位流程使用相应的位置数据 |
| `policy` | 推理引擎；本地模式还持有模型策略及其前后处理器 | 运行策略统一通过引擎请求动作 |
| `processors` | 机器人观测、遥操作动作、机器人动作三条处理链 | 在设备读数、模型输入、遥操作目标与驱动命令之间转换表示 |
| `data` | 可选数据集、观测特征、录制特征与 `ordered_action_keys` | 组装张量、按关节名下发动作并构造录制帧 |

## 2. 启动装配与特征对齐

### 2.1 配置校验与设备连接

配置校验由 `RolloutConfig.__post_init__` 完成。默认组合为 `base + sync`，策略频率为 30 Hz，插值倍率为 1。需要录制的运行策略要求提供 `dataset.repo_id`，新建数据集的帧率须与策略频率一致，以便按采集时的速度回放。对于要求流式编码的策略，校验阶段会自动启用该选项（[configs.py#L357](../../../lerobot/src/lerobot/rollout/configs.py#L357)）。

> [!NOTE] 推理配置与任务文本的来源
> 远端模式下，模型策略、计算设备和编译选项由服务端管理。客户端若传入本地 `policy`、`device` 或启用本地编译，配置校验会报错。仅当 `task` 与 `dataset.single_task` 中的一项为空时，系统才用另一项补齐它。两项均有值且内容不同时，配置会保留两者；只要存在录制配置，本地引擎就采用 `dataset.single_task`。

本地与远端装配的主要区别在于设备连接和推理会话建立的先后顺序。本地路径在连接硬件前完成检查点加载、特征核查和引擎装配；远端路径先获取部署的能力描述，确认机器人支持本地保持，再连接设备、核对特征并申请会话。两条路径最终都由运行策略接管已装配的上下文。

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

本地上下文构造函数 `build_rollout_context` 加载检查点后，在异步模式下检查模型能否一次预测整个动作块。启用 RTC 时，构造函数还会注入部署配置，并调用模型策略提供的方法重新初始化 RTC 处理器。随后，设备装配过程构造机器人与遥操作器对象，检查控制频率，必要时核对仿真描述（[context.py#L501](../../../lerobot/src/lerobot/rollout/context.py#L501)，[context.py#L334](../../../lerobot/src/lerobot/rollout/context.py#L334)）。

设备对象的构造与硬件 `connect()` 分开，使本地装配能够在连接前发现特征不兼容。连接时，系统先连接机器人，读取首次观测并提取关节位置，最后连接遥操作器。因此，后续归位使用的初始位置是机器人在本次启动时的实测值。远端部署在此后才申请会话，若服务端正忙，客户端设备可能已经连接（[context.py#L386](../../../lerobot/src/lerobot/rollout/context.py#L386)，[context.py#L818](../../../lerobot/src/lerobot/rollout/context.py#L818)，详见 [[architecture/runtime/remote|远端部署]]）。

上下文装配完成后，策略工厂按注册名选择内置实现，其他类型则按配置类与实现类的命名约定解析。常规部署执行一次 `setup → run → teardown`；交互会话只初始化和清理一次，中间可以多次执行 `run`。入口将 `setup` 与运行过程置于 `try` 中，在 `finally` 中调用 `teardown`（[factory.py#L34](../../../lerobot/src/lerobot/rollout/strategies/factory.py#L34)）。

> [!WARNING] 装配失败与策略构造失败的清理边界
> 连接中途失败时，装配过程负责释放已连接的资源。本地装配失败时还会关闭已创建的数据集；仿真机器人在构造时就已创建模拟器，因此连接前也可能有资源需要释放。上下文返回后，清理责任转移给运行策略，但 `create_strategy` 位于入口的 `try` 之前。若插件在构造时抛出异常，入口不会执行常规的 `strategy.teardown`（[context.py#L700](../../../lerobot/src/lerobot/rollout/context.py#L700)）。

### 2.2 状态向量与动作向量的列序

本地真机路径保留相机形状，并按 `.pos`、`.vel` 后缀筛选状态和动作中的标量通道，仿真路径还保留其他标量。系统分别对状态和动作调用 `_align_to_checkpoint_order`：当标量名称集合与检查点的 `action_feature_names` 相同时，按检查点列序排列；集合不同时，保留设备原有顺序（[context.py#L575](../../../lerobot/src/lerobot/rollout/context.py#L575)，[context.py#L135](../../../lerobot/src/lerobot/rollout/context.py#L135)）。

例如，硬件按 `[腕,肩]` 枚举关节，训练时的列序为 `[肩,腕]`。模型输出 `[20,5]` 时，仅调整发送字典就能将目标写成肩 20、腕 5，但模型在预测时已将腕部读数当作肩部读数。为使输入和输出中的同一列指向同一关节，处理器聚合特征后还会检查 `observation.state` 与动作键；若两者名称集合相同而顺序不同，装配便会失败。

> [!NOTE] 额外的状态通道与相机键映射
> 若状态向量额外包含底座速度，其名称集合就与动作键不同，自动排序无法推断该速度在训练向量中的列号。此时应依据检查点与处理器的特征定义核查列序。相机名称由 `rename_map` 单独映射；本地未指定映射时，模型期望的视觉键集合与设备提供的集合须有一方包含另一方（详见 [[architecture/core/features|特征与列序]]）。

## 3. 自主控制周期与动作提交

### 3.1 观测采集与动作下发

自主控制有两个时间尺度：控制线程按电机频率读取设备，按策略频率处理观测并通知推理引擎。`base` 的 `setup` 通过 `_init_engine` 创建插值器、配置状态报告、清空控制状态并启动引擎。每次进入 `BaseStrategy.run`，控制线程新建 `CycleTimer`，调用 `resume()`，随后在每轮采集前检查退出事件和运行时长（[core.py#L95](../../../lerobot/src/lerobot/rollout/strategies/core.py#L95)，[base.py#L44](../../../lerobot/src/lerobot/rollout/strategies/base.py#L44)）。

| 控制阶段 | 数据与状态变化 | 实现入口 |
|---|---|---|
| 读取设备 | 调用驱动前记录单调时钟读数，因此观测年龄包含等待相机和设备的时间。读取完成后缓存可供位置保持使用的测量值 | `ThreadSafeRobot.get_observation`（[robot_wrapper.py#L50](../../../lerobot/src/lerobot/rollout/robot_wrapper.py#L50)） |
| 处理观测 | 缓存为空或插值器需要新端点时，执行 `robot_observation_processor` 并调用 `notify_observation` 通知引擎。中间子步复用处理后的观测，动作处理器仍可读取本周期的原始值 `obs_raw` | `_process_observation_and_notify`（[core.py#L226](../../../lerobot/src/lerobot/rollout/strategies/core.py#L226)） |
| 取得目标 | 通过 `next_interpolated_action` 按需向引擎取动作，校验向量长度与动作键数是否相等，再按 `ordered_action_keys` 将端点或插值向量还原为 `action_dict` | `send_next_action`（[core.py#L535](../../../lerobot/src/lerobot/rollout/strategies/core.py#L535)） |
| 提交命令 | `robot_action_processor((action_dict, obs_raw))` 生成驱动命令 `processed`。发送前再次检查许可，发送成功后通知引擎 | `send_next_action` 中的 `commit_action` |

动作提交成功后，返回的 `transition` 包含规范动作字典；若本周期取了新端点，还可能包含模型的附加预测。录制策略通常只在 `emitted_policy_action` 为真时写入自主动作。仿真回合结束时，`base` 通过 `_start_episode` 重启环境并重置模型与插值器。周期末，控制线程调用 `engine.pump_query(obs_processed)` 处理文本请求，再等待下一周期（线程分工详见 [[architecture/runtime/inference|推理引擎]]）。

> [!NOTE] 编译预热与等待动作
> 启用编译时，控制线程在预热期间仍检查推理截止时间，按控制节拍等待引擎就绪，随后重置引擎与插值器以清除预热状态。正常运行中，若引擎尚未提供动作，`send_next_action` 返回 `None`。此时没有可供录制的自主动作，机器人端仍可能发出保持命令。

### 3.2 动作表示与录制时刻

同一条动作在控制链路中有三种表示。录制自主数据通常使用规范目标 `action_dict`，动作处理器结合本周期的设备读数生成驱动命令 `processed`，驱动则返回实际应用的目标 `applied_action`，供后续位置保持使用。若处理器执行单位换算，或驱动对目标限幅，这三个值就可能不同。

设策略频率 $f=30$ Hz，插值倍率为 3。理想情况下，电机按 90 Hz 运行，观测处理与动作端点录制的频率约为 30 Hz。插值器每次只取一个新端点，经多个子步到达该目标，直到最后一个子步才将当前动作标为策略动作。因此，数据集中的相邻两帧之间还可能有多次电机读写（详见 [[algorithms/control/scheduling|游标与插值]]）。

> [!NOTE] 录制值与推理输入的核查
> 若录制值与电机命令不一致，可依次比对同一周期的规范目标、驱动命令与驱动返回值，定位数值变化的环节。异步引擎还可能根据较早的观测快照预测整个动作块，而与各端点同帧记录的是执行时缓存的观测。追踪某条动作的原始推理输入时，应按请求标识找到对应的预测，再核对其观测采集时间。

### 3.3 电机子步与策略频率统计

在上述配置下，`CycleTimer.wait` 将三个电机周期合为一组。稳态下，只有整组工作时间超过 33.3 ms 才会报告策略频率不足。若三个子步分别耗时 15、6、6 ms，第一个子步已超过 11.1 ms 的插值时隙，但整组仅耗时 27 ms，仍有余量。首组包含插值器初始化，还可能连续两次向引擎取动作，因此排除在稳态统计之外（[cycle_timer.py#L379](../../../lerobot/src/lerobot/utils/cycle_timer.py#L379)）。

> [!NOTE] 节拍报告的统计范围
> `RolloutStatusReporter` 将统计区间内的实际电机频率除以插值倍率，得到显示值 `loop`，同时列出整组超时次数、缺少动作的次数和近期推理延迟。即使 `loop` 显示 30 Hz，各子步的间隔仍可能不均匀。排查短时抖动时，还需核查单个电机周期的耗时（[status.py#L82](../../../lerobot/src/lerobot/rollout/status.py#L82)）。

## 4. 录制策略与回合边界

五种内置运行策略共用自主动作下发流程，控制权的来源与回合的划分方式各有不同。仿真回合由环境的终止条件界定，录制回合（episode）则是数据集一次保存的单位。例如，连续自主运行可以按视频时长定期保存，人工纠正也可以单独构成一个回合。选择运行策略时，需要同时确定控制权的切换条件和训练数据的采集范围。

| 运行策略 | 回合边界与录制内容 | 适用条件 |
|---|---|---|
| `base` | 自主运行，不创建录制数据集 | 支持交互与仿真 |
| `episodic` | 限时执行一轮模型策略，回合之间预留复位时间 | 支持仿真，可用遥操作器复位 |
| `sentry` | 连续录制，按估计的视频时长轮转保存 | 支持跨交互段运行，强制启用流式编码 |
| `highlight` | 合并首次按键前的历史帧与两次按键之间的实时帧 | 单次运行，强制启用流式编码 |
| `dagger` | 每次人工纠正单独保存一个回合，或连续录制并标注人工介入 | 必须配备遥操作器，连续录制时强制启用流式编码 |

四种录制策略共用数据集构造流程。新建数据集时，仓库名须以 `rollout_` 开头，运行策略可在观测与动作之外增加特征。续录时，系统打开已有数据集，读取其中保存的实际帧率并与本次部署的策略频率比较。若两者不一致，系统会关闭数据集并报错，避免同一数据集内的帧间隔发生变化（[context.py#L428](../../../lerobot/src/lerobot/rollout/context.py#L428)，持久化格式详见 [[architecture/hardware/recording|录制流程]]）。

### 4.1 Episodic：限时执行、复位与重录

每个回合的自主执行时长由 `episode_time_s` 限定。若 `duration` 为正且未显式指定 `dataset.episode_time_s`，`setup` 会将 `duration` 用作每个回合的执行时长。提前结束事件、退出事件或仿真环境终止都能使自主执行提前结束。若需录制下一回合或重录当前回合，控制线程随后进入复位阶段（[episodic.py#L233](../../../lerobot/src/lerobot/rollout/strategies/episodic.py#L233)）。

复位阶段用于整理环境和按需遥操作，期间不写入训练帧。支持反馈时，主臂可平滑移至从臂的当前位置；缺少反馈时，从臂可平滑移向遥操作器给出的目标。未配备遥操作器时，系统按配置尝试返回启动位置。复位后，重录分支清空当前回合缓冲区并重新执行，正常保存分支才会增加本次运行的已完成回合数（[episodic.py#L159](../../../lerobot/src/lerobot/rollout/strategies/episodic.py#L159)）。

### 4.2 Sentry：视频轮转与后台上传

每路相机单独写入视频文件。为给预计码率最低的一路留出足够的写入时间，`sentry` 取分辨率最低的相机每帧像素数 $S$，按每像素 0.1 bit、录制帧率 $f$ 和目标文件大小 $M$ MiB，估算轮转间隔为 $8M\,2^{20}/(0.1Sf)$ 秒。若无视频特征，间隔为 300 秒。轮转按经过的时间触发，实际文件大小还受画面内容与编码参数影响（[core.py#L440](../../../lerobot/src/lerobot/rollout/strategies/core.py#L440)）。

一个运行段可以包含多个定时保存的回合。运行段结束时，最后一个回合可能还未达到轮转时长，`run()` 的 `finally` 会检查缓冲区，若仍有待写帧就保存这个尾段。上传计数跨运行段累积，尾段也计入其中，因此连续执行多个短段也能触发周期上传。数据集留到会话结束时才由 `teardown` 关闭。

> [!WARNING] 保存阻塞与部分提交
> 保存回合与后台上传共用 `_episode_lock`。即使上传由单独的后台线程串行执行，控制线程在下次保存时仍可能等待上一次上传释放锁。轮转时，`_pause_for_recording` 先暂停异步推理，清除插值状态和缓存观测，并在机器人端执行保持命令。保存成功且仍允许自主运行时，引擎才从新观测恢复推理，避免继续执行保存前预测的剩余动作（[core.py#L199](../../../lerobot/src/lerobot/rollout/strategies/core.py#L199)）。
>
> `save_episode` 可能在写入部分数据后才失败。此时仅清空缓冲区就继续录制，下一段可能复用已部分提交的回合编号。为此，保存异常会将 `_dataset_poisoned` 置为真，禁止开启新段和后续上传，退出时仍由 `teardown` 关闭数据集（[sentry.py#L200](../../../lerobot/src/lerobot/rollout/strategies/sentry.py#L200)）。

### 4.3 Highlight：回溯窗口与实时帧的衔接

`HighlightStrategy` 用控制线程独占的环形缓冲区保留近期历史，默认回溯窗口为 10 秒，内存上限为 1024 MiB。以 30 Hz 录制时，窗口最多容纳 300 帧；若估计的内存占用先达到上限，缓冲区会提前淘汰旧帧。操作者按 `s` 切换录制状态，按 `h` 请求上传。

为使回合边界落在可录制的帧上，控制线程只在实际发出策略端点时处理录制切换请求。第一次按 `s` 后，线程先通过 `drain` 取出并写入历史帧，再写当前帧，随后持续追加实时帧。第二次按 `s` 后，线程先写当前帧再保存回合，并将该帧标为已处理，避免结束帧再次进入下一段的历史窗口（[highlight.py#L149](../../../lerobot/src/lerobot/rollout/strategies/highlight.py#L149)）。

> [!WARNING] 环形缓冲区的字节计数偏差
> 当 `deque(maxlen=...)` 达到帧数上限时，追加新帧会自动丢弃最旧帧，而 `_current_bytes` 仅在按内存上限显式淘汰时扣减。若长期只触及帧数上限，累计字节数就会高于实际占用，导致缓冲区过早按内存上限淘汰历史帧，缩短回溯窗口。`drain` 或 `clear` 会重置计数（[ring_buffer.py#L50](../../../lerobot/src/lerobot/rollout/ring_buffer.py#L50)）。

### 4.4 DAgger：控制权交接与人工纠正

DAgger 将控制权划分为自主运行、暂停和人工纠正三种状态。键盘或踏板线程只登记一个待处理的合法转换请求，由控制线程读取请求并执行设备操作。自主运行与人工纠正之间的转换都要经过暂停状态，因此在自主运行中直接按纠正键不会触发接管（[dagger.py#L100](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L100)）。

```mermaid
stateDiagram-v2
    [*] --> AUTONOMOUS
    AUTONOMOUS --> PAUSED: pause_resume
    PAUSED --> AUTONOMOUS: pause_resume
    PAUSED --> CORRECTING: correction
    CORRECTING --> PAUSED: correction
```

交接时，主臂和从臂可能处于不同位置。为了减小首次遥操作命令引起的位置突变，控制线程可根据遥操作器的反馈能力选择移动主臂或从臂。同时，暂停推理使尚未执行的自主动作失效，重置遥操作处理器则清除上一次纠正遗留的目标（[dagger.py#L751](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L751)）。

| 状态转换 | 交接时的控制操作 |
|---|---|
| `AUTONOMOUS → PAUSED` | 暂停推理，清除插值状态并执行保持。支持反馈时，可将主臂平滑移至从臂上一次接收的目标位置 |
| `PAUSED → CORRECTING` | 重置遥操作处理器。无反馈时，可让从臂平滑靠近遥操作器目标；有反馈时，释放主臂扭矩供人工操作 |
| `CORRECTING → PAUSED` | 结束人工纠正并返回暂停状态；支持反馈时，重新启用主臂扭矩 |
| `PAUSED → AUTONOMOUS` | 重置插值器与推理引擎，恢复推理并重新获取观测 |

默认模式只录制人工纠正，每次从 `CORRECTING` 返回 `PAUSED` 时保存一个回合并计数。设置 `record_autonomous=true` 后，系统改为连续录制，在自主帧中写入 `intervention=False`，在人工帧中写入 `True`。人工控制命令每个电机周期都下发，录制时则以插值倍率为步幅抽样，使两类帧保持相同的采样频率。部署阶段采集介入数据，模型参数由后续训练流程更新（[dagger.py#L611](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L611)，[dagger.py#L426](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L426)）。

> [!WARNING] 回合保存期间的接管请求
> 连续录制时，若已到轮转时刻但操作者仍在纠正，系统会推迟轮转，以便保留完整的纠正过程。若保存开始时仍在自主运行，操作者却在保存过程中请求接管，保存结束时的 `permits_autonomous_motion` 检查会阻止引擎恢复自主控制。

### 4.5 运行中上传与退出补传

> [!WARNING] `dataset.push_to_hub` 的作用范围
> LeRobot 0.7.2 中，`sentry` 在退出补传时检查 `dataset.push_to_hub`，运行中的周期上传则由回合计数触发。`highlight` 的手动上传和 `dagger` 的后台上传也有各自的入口。若要求数据始终留在本机，仅设置 `dataset.push_to_hub=false` 仍可能触发运行中上传，需逐项核查所用策略的上传条件。

| 上传路径 | 触发条件与执行方式 | 源码 |
|---|---|---|
| Sentry 周期上传 | 已保存回合数达到上传间隔，提交后台任务，由任务直接调用 `safe_push_to_hub` | [sentry.py#L240](../../../lerobot/src/lerobot/rollout/strategies/sentry.py#L240)，[sentry.py#L315](../../../lerobot/src/lerobot/rollout/strategies/sentry.py#L315) |
| Sentry 退出补传 | 数据集未发生保存故障、仍有待上传内容且 `dataset.push_to_hub` 开启时补传 | [sentry.py#L279](../../../lerobot/src/lerobot/rollout/strategies/sentry.py#L279) |
| Highlight 手动上传 | 操作者按 `h` 请求后台上传 | [highlight.py#L269](../../../lerobot/src/lerobot/rollout/strategies/highlight.py#L269) |
| DAgger 后台上传 | 通过独立的后台任务上传，人工纠正期间跳过上传请求 | [dagger.py#L814](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L814) |

## 5. 交互会话与任务切换

交互会话由 `InteractiveSession` 处理终端输入和事件展示，`RolloutController` 负责调度运行段。控制器要求运行策略可重复进入 `run`，内置实现中只有 `base` 和 `sentry` 满足这一条件。退出状态由 `LinkedEvent` 关联进程级父事件和可清除的段事件，使控制器可以在保留设备连接与模型的同时结束当前段（[interactive.py#L169](../../../lerobot/src/lerobot/rollout/interactive.py#L169)，[controller.py#L146](../../../lerobot/src/lerobot/rollout/controller.py#L146)）。

### 5.1 运行段、复位与会话结束

控制器在一次会话中只执行一次 `serve()`。每次接受 `/start` 请求后，`serve` 所在线程就执行一段 `strategy.run()`。段末先暂停引擎，在设备支持时执行保持，再取消尚未完成的文本询问并清理自动规划结果。下一段开始前，控制器重置推理引擎、插值器和观测缓存。若段内出现异常，控制器随即结束，避免再次启动已失败的运行策略（[controller.py#L404](../../../lerobot/src/lerobot/rollout/controller.py#L404)）。

复位请求 `/reset` 会依次取消待启动请求、停止自动规划、恢复启动时的任务、暂停引擎并结束当前段。任务文本在处理请求时就已恢复，实际归位则由 `serve` 线程执行。归位完成后，操作者可以再次启动运行段。停止请求 `/stop` 会终止 `serve`，随后由部署入口执行会话的最终清理（[controller.py#L246](../../../lerobot/src/lerobot/rollout/controller.py#L246)）。

> [!NOTE] 任务恢复与机器人归位的结果
> `reset()` 的布尔返回值只表示任务是否恢复为启动时的指令。例如，当前指令本来就是启动指令时，返回值为 `False`，归位请求仍可执行。实际运动结果由 `RESET_DONE`、`RESET_SKIPPED` 或 `RESET_FAILED` 事件分别报告，表示归位完成、跳过归位或归位失败。

### 5.2 人工指令与自动规划

人工调用 `set_task` 时，控制器先停止自动规划，避免后续规划结果覆盖人工指令。使用外接的 `VlmPlanner` 时，规划器将 `done` 解释为目标完成；若上一条命令仍在执行，则沿用当前任务。启用受限词表后，规划器会拒绝表外指令。本地部署可以尝试从训练数据集推断词表，远端部署则需显式提供（[planner.py#L245](../../../lerobot/src/lerobot/rollout/planner.py#L245)，[context.py#L723](../../../lerobot/src/lerobot/rollout/context.py#L723)）。

> [!WARNING] 终端输入缓冲与管道关闭
> 在支持文件描述符轮询的环境中，监听线程直接读取字节并自行分行，因而可以处理同一批到达的多条命令。若改为从带缓冲的流中仅读取一行，其余命令可能已从文件描述符转入用户态缓冲区，下一次轮询就会一直等待新的输入（[stdin_input.py#L108](../../../lerobot/src/lerobot/utils/stdin_input.py#L108)）。
>
> 输入流结束时，监听线程先提交最后一条未以换行符结尾的命令，再由会话回调调用 `controller.stop()`。因此，通过管道发送一条 `/start` 后立即关闭输入，会紧接着触发停止。若采用阻塞读取，监听停止后才到达的输入会被忽略（[interactive.py#L271](../../../lerobot/src/lerobot/rollout/interactive.py#L271)，[stdin_input.py#L90](../../../lerobot/src/lerobot/utils/stdin_input.py#L90)）。

## 6. 位置保持、归位与故障退出

位置保持与归位使用不同时间点的目标。`ThreadSafeRobot.configure_hold` 优先选用驱动自身的 `hold()`；回退到位置保持时，机器人在首次下发命令前使用最近一次测量值，此后重发驱动最近一次返回的 `applied_action`。归位则始终以设备连接时记录的初始位置为目标（[robot_wrapper.py#L98](../../../lerobot/src/lerobot/rollout/robot_wrapper.py#L98)）。

> [!WARNING] 位置保持的适用条件
> 通过重发目标执行保持时，驱动须明确支持位置保持，全部动作通道均须为 `.pos`，位置目标须覆盖所有执行器且各分量均为有限数。机械臂仍可能继续向目标收敛，保持命令不保证瞬时静止。若动作中含有速度通道，重复发送旧速度可能导致持续运动，因此不能沿用这一规则。

退出时，控制线程根据推理引擎与本地硬件各自的故障状态决定后续动作。若推理因故障终止而硬件仍正常，系统会在设备支持时先执行保持，再停止引擎。归位选项 `return_to_initial_position` 默认开启。启用归位、有初始位置且硬件正常时，系统重新读取当前位置，以启动位置为终点，按 3 秒的时长和 50 Hz 的频率下发线性插值目标。最后依次断开机器人与遥操作器，断开后的扭矩行为由驱动决定（[core.py#L282](../../../lerobot/src/lerobot/rollout/strategies/core.py#L282)）。

> [!WARNING] 异常退出后的运动与退出状态
> 发送命令或执行保持失败时，机器人包装器将首个错误保存在 `hardware_failure` 中，退出流程随即跳过后续归位。若网络故障后机器人仍执行了本地归位，应先分别核查 `hardware_failure` 与推理故障的来源，再核对归位配置和初始位置。清理结束后，若推理引擎或交互控制器记录了终止故障，部署入口以状态 1 退出。
>
> 进程信号通过独立的退出事件传递。信号处理器首次收到已注册的退出信号时设置事件，控制线程随后执行退出流程；第二次收到信号时，进程直接以状态 1 退出。若保存、归位或断开连接的过程被中断，应核对两次信号的到达时间，确认控制线程是否有时间处理第一个事件（[lerobot_rollout.py#L248](../../../lerobot/src/lerobot/scripts/lerobot_rollout.py#L248)，[process.py#L83](../../../lerobot/src/lerobot/utils/process.py#L83)）。
