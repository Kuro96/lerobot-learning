# 远端推理：部署发现、独占会话与动作执行

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/runtime/index|仿真与部署卷]] · [[architecture/runtime/inference|上一章：推理引擎]] · [[architecture/runtime/transport|下一章：传输协议]]

LeRobot 0.7.2 的远端推理将策略计算与机器人控制分置于两个进程。服务端入口 `lerobot-policy-server` 在独占会话内串行执行动作预测与语言请求，机器人端入口 `lerobot-rollout` 负责采集观测、维护动作队列并按电机周期下发指令。人工接管时，机器人端立即撤销旧动作的执行许可，服务端则在当前调用结束后按控制命令清理策略状态。

## 1. 系统边界与状态所有权

服务端在部署时选定模型、处理器与推理设置。机器人端在握手时声明所需能力，后续观测请求不能更换检查点或执行设备。同名部署可以有多个实例，每个实例独占一份可变的策略状态。双方通过以下五个字段确定请求的接收方、所用工件及结果的有效范围（字节格式与 Zenoh 资源管理详见 [[architecture/runtime/transport|传输、消息与故障边界]]）。

| 字段 | 何时改变 | 标识范围 |
|---|---|---|
| `deployment` | 运营方更改部署名 | 发现模型所用的逻辑地址 |
| `instance_id` | 每次创建 `SessionWorker` | 同名部署的某次启动，可区分重启前后的实例及并行运行的多个实例 |
| `artifact_identity` | 纳入摘要的文件、处理器或有效语义设置改变 | 实例所提供的模型及其处理方式 |
| `session_id` | 成功分配新的独占会话 | 当前独占使用策略状态的客户端 |
| `generation` | 会话内撤销运动、暂停或重置 | 同一会话内的执行代次，用于区分当前请求与已撤销的请求 |

工件身份由有效配置、检查点及可选基座共同决定。计算摘要时，服务端从配置中移除模型绝对路径和设备信息，保留策略设置、动作语义、机器人类型、特征、频率、执行模式、生效的 RTC 配置、语言开关与长度限制。除有效配置外，摘要还按固定顺序纳入检查点与基座目录下每个非隐藏文件的角色、相对文件名、大小和内容（[deployment.py#L56](../../../lerobot/src/lerobot/remote_inference/deployment.py#L56)）。

> [!NOTE] 工件一致性与对端认证
> 在有效配置不变的条件下，将同一组文件迁移到另一台机器通常可以保留工件身份，修改处理器的归一化统计量则会改变摘要。机器人端可通过 `expected_artifact` 在发现阶段指定预期的工件身份。连接对端的认证与访问权限由传输层配置管理。

## 2. 部署装配与会话准入

### 2.1 策略加载与预热

部署配置 `ServerConfig` 要求提供部署名、模型来源、明确的 `semantics`、有序的观测特征与动作特征，以及非空且无重复项的执行模式列表。服务入口先调用 `load_deployment` 加载并预热策略，再创建独占使用该策略的 `SessionWorker` 与负责网络通信的 `PolicyServer`，最后开放网络服务（[configs.py#L86](../../../lerobot/src/lerobot/remote_inference/configs.py#L86)，[lerobot_policy_server.py#L40](../../../lerobot/src/lerobot/scripts/lerobot_policy_server.py#L40)）。

加载器从本地目录或指定修订版本的模型快照读取检查点。若已启用 PEFT 且检查点含适配器配置，加载器还会解析基座模型。策略与检查点处理器加载完成后，加载器清空服务端的字段重命名映射，避免对机器人端已改名的字段再次改名，随后构造 `PolicyRunner`（[deployment.py#L121](../../../lerobot/src/lerobot/remote_inference/deployment.py#L121)）。

每种执行模式默认用全零的规范观测预热两次。首次调用预测首个动作块，后续调用可沿用上一次返回的模型坐标和规范坐标下的动作，`rtc_trained` 模式还会尝试一步延迟。若只配置一次预热，则仅执行首块预测。无论预热成功与否，结束时都要完整重置策略与处理器（[deployment.py#L185](../../../lerobot/src/lerobot/remote_inference/deployment.py#L185)）。

> [!WARNING] 执行模式与动作步数的配置约束
> 同一部署可同时提供普通 `chunk` 和一种已启用的 RTC 模式。两种 RTC 模式共用一份部署配置，无法同时匹配。仅提供普通块时才可覆盖 `execution.n_action_steps`。加载器先检查策略配置是否包含该字段、请求步数是否超过预测长度，再核对最终策略声明的执行长度是否已按请求裁剪。

> [!NOTE] 语言生成与自动规划的能力边界
> 启用语言功能时，服务端还会预热视觉问答（VQA）与下一子任务生成。若已知的运行时消息渲染器缺少子任务配方，服务端会跳过子任务预热并告警，动作预测与问答仍可用。`capabilities.language` 仅声明文本生成能力，启用自动规划前还需核查子任务配方与服务启动记录（[deployment.py#L99](../../../lerobot/src/lerobot/remote_inference/deployment.py#L99)）。

### 2.2 服务发现、设备连接与独占会话建立

机器人端先通过 `DESCRIBE` 取得部署描述，再连接硬件，根据设备实际提供的特征申请独占会话。服务端接受 `OPEN` 后，双方还需确认各自的消息订阅通道已就绪。下图给出从发现服务实例到双方完成订阅匹配的调用顺序。

```mermaid
sequenceDiagram
    participant C as 机器人端
    participant I as PolicyServer
    participant W as SessionWorker
    C->>I: DESCRIBE 部署名
    I-->>C: DESCRIPTOR 实例、工件、能力、限额
    C->>C: 配置保持，连接设备，核对有序特征
    C->>I: OPEN 期望工件、语义、模式、频率、特征
    I->>W: 保留会话并排队
    W->>W: 完整重置策略与处理器
    W-->>I: ACCEPTED 分配 session_id
    I-->>C: 会话通道就绪后回复 ACCEPTED
    C->>C: 订阅结果并声明会话在线
    C->>I: CONTROL reset，代次 0
    I->>W: 确认当前代次
    W-->>I: ACK
    I->>I: 等动作与语言结果订阅者匹配
    I-->>C: ACK
    C->>C: 等观测和语言请求订阅者匹配
```

服务发现阶段，`RemoteClient.connect` 收集描述回复，核对部署名、实例身份与就绪状态。经可选的 `instance` 过滤后，必须恰好有一个匹配实例。描述中的 `ready` 表示服务端未发生终止性故障且未进入停止流程，`available` 还要求当前没有会话占用该实例（[client.py#L129](../../../lerobot/src/lerobot/remote_inference/client.py#L129)，[server.py#L234](../../../lerobot/src/lerobot/remote_inference/server.py#L234)）。

机器人端通过 `build_remote_rollout_context` 装配执行上下文。发现服务后，先核查初始任务长度、动作分量名是否明确以及设备是否支持本地保持，再连接硬件，完成最终特征比对并调用 `admit`。准入成功后才创建录制数据集与推理引擎，`PolicyContext` 中的本地策略、前处理器和后处理器均为空。若装配失败，清理流程会分别尝试关闭客户端、断开已连接的设备（[context.py#L786](../../../lerobot/src/lerobot/rollout/context.py#L786)）。

> [!NOTE] 发现时的空闲状态与会话归属
> 部署描述只反映查询时的状态。从收到 `available` 到设备连接完成，其他客户端仍可申请同一实例。服务端处理 `OPEN` 时先在锁内为一个客户端保留会话，再由工作线程初始化，因而两个同时发现空闲实例的客户端中只有一个能取得控制权。

### 2.3 有序特征与执行能力协商

设备状态与动作分别按约定的分量名称排序，`rename_map` 须保持一一映射。映射后的观测须覆盖服务端要求的全部字段，多出的相机可留在本地录制。例如，部署要求 `observation.state` 和 `observation.images.front` 时，可将本地相机 `top` 映射到 `front`，腕部相机图像仅写入本地数据集。

> [!WARNING] 字段冲突与物理语义错配
> 若 `top` 与另一台相机同时映射到 `front`，装配阶段会因字段冲突而拒绝该映射。动作列表 `[肩,腕,夹爪]` 与 `[腕,肩,夹爪]` 的维度相同，仍须按名称对齐。即使列名与顺序完全一致，双方还须通过 `semantics` 明确约定角度单位（度或弧度）与目标含义（绝对目标或增量）。

客户端与服务端分别校验观测特征、动作规格、语义、执行模式和动作间隔。动作周期按 `1 / fps` 传入，比对时的相对容差为 $10^{-6}$，与电机插值倍率无关。服务端还要求 `required_capabilities` 与所选模式实际需要的能力完全一致（[client.py#L230](../../../lerobot/src/lerobot/remote_inference/client.py#L230)，[server.py#L412](../../../lerobot/src/lerobot/remote_inference/server.py#L412)）。

| 执行模式 | 协商条件与字段 | 两端的处理约定 |
|---|---|---|
| 普通 `chunk` | 客户端默认将 `auto` 解析为 `aligned`，要求 `chunk_alignment_v2`，发送 `chunk_settings={chunk_merge: aligned}` | 参与混合的列、窗口和权重由机器人端管理 |
| RTC | 模型动作维度大于规范动作维度时，协商 `rtc_model_space_v1` 并分别传递两种维度；维度相同时服务端可省略 `model_action_dim` | 例如，8 列模型动作经后处理得到 6 列规范目标，下一次预测仍需上次的 8 列模型动作 |

> [!NOTE] 普通动作块与旧版服务端的兼容条件
> 客户端默认按游标对齐并合并普通动作块。若旧版服务端缺少 `chunk_alignment_v2`，会话申请就会在准入阶段被拒绝。显式选择 `append` 后，客户端改用省略 `chunk_settings` 字段的旧格式，将新动作块追加到队列末尾。

客户端核对 `ACCEPTED` 回显后订阅结果，声明会话在线并发送代次 0 的 `reset`。由于建立会话时已完整重置策略与处理器，同代控制不会重复重置。此时 `reset` 用于确认订阅就绪：服务端 I/O 线程等动作与语言结果通道匹配后才回复 `ACK`，客户端随后等待观测与语言请求通道匹配（[client.py#L317](../../../lerobot/src/lerobot/remote_inference/client.py#L317)，[server.py#L552](../../../lerobot/src/lerobot/remote_inference/server.py#L552)，[server.py#L958](../../../lerobot/src/lerobot/remote_inference/server.py#L958)）。

## 3. 动作请求与本地执行

### 3.1 观测快照与线程分工

从采集观测到收到预测结果，机器人可能仍在执行上一个动作块。为区分拍摄时的执行进度与发起预测时的执行进度，`aligned` 模式分别在采集观测和预约推理时记录游标。两端各用一个线程处理通信，机器人控制线程与服务端策略线程则分别维护执行进度和模型状态。

| 执行线程 | 持有的状态与处理顺序 | 源码 |
|---|---|---|
| 机器人控制线程 | `notify_observation` 按本地数据集特征组帧、改名，移除仅供录制的字段，保存带任务版本、观测 ID 和采集时间的快照。`aligned` 在提交下一端点前记录当前游标。控制线程通过 `runtime.pop()` 取动作，每个电机周期检查下发许可 | [engine.py#L487](../../../lerobot/src/lerobot/remote_inference/engine.py#L487) |
| 机器人网络线程 | `RemoteInferenceEngine._loop` 优先处理待确认的控制操作和等待状态。没有待处理的询问、服务在线且剩余播放时长达到阈值时，核对快照仍为最新对象，再预约一次推理。若指令已变，可在预约前更新快照的任务与版本 | [engine.py#L676](../../../lerobot/src/lerobot/remote_inference/engine.py#L676) |
| 服务端 I/O 线程 | `PolicyServer` 解码消息并按通道检查类型。`SessionWorker.submit` 在锁内校验会话、代次、序号与内容，设置 `busy` 并将命令入队。I/O 线程保留 future 和回复目标，继续响应服务描述与准入请求 | [server.py#L885](../../../lerobot/src/lerobot/remote_inference/server.py#L885) |
| 服务端策略线程 | `SessionWorker._execute` 在调用前再次核对会话、关闭状态和代次，构造 `ObservationSnapshot`，调用 `runner.predict`。动作预测与语言生成共用这一串行工作线程 | [server.py#L579](../../../lerobot/src/lerobot/remote_inference/server.py#L579) |

### 3.2 结果校验与动作块合并

预约推理时，`ChunkRequest` 将执行代次、唯一请求 ID、队列快照与估计延迟绑定在一起。服务端返回规范动作、可选的模型动作、执行长度和各阶段耗时。客户端依次核对消息归属、观测来源与动作张量，确定这份结果对应的本地请求（[client.py#L454](../../../lerobot/src/lerobot/remote_inference/client.py#L454)；形状推导详见 [[architecture/runtime/inference|动作块契约]]）。

| 校验层次 | 客户端核对的内容 |
|---|---|
| 外层消息 | 实例、会话、执行代次与请求 ID 须匹配；可跳过订阅队列中的过期回复 |
| 观测来源 | 核对回显的工件身份、观测 ID、采集时间、任务及版本。`aligned` 还要求采集游标 `observation_cursor` 与预约游标 `cursor` 均为整数，且分别与原值一致 |
| 动作张量 | 普通块返回 `[E,A]`，RTC 返回 `[P,A]` 与 `[P,A_model]`，数据类型均为 `float32`。`E` 为执行步数，`P` 为预测步数，`A` 与 `A_model` 分别为规范动作维度和模型动作维度 |

校验通过后，机器人端将结果重新绑定到本地记录的来源，再由 `ChunkRuntime.accept` 检查请求是否仍有效、结果是否过期以及动作能否合并。例如，从拍照到预约已提交 1 步，请求往返期间又提交 2 步，则长度为 6 的 `aligned` 块只剩下标 3、4、5 可用。服务端只需回显原始游标，机器人端可根据当前执行进度确定剩余区间（合并与混合规则详见 [[algorithms/control/scheduling|动作调度]]）。

> [!WARNING] 普通块在后续请求中触发 `Invalid continuation` 的条件
> 在 0.7.2 中，若模型输出 8 列、规范动作有 6 列，普通 `chunk` 的首轮请求没有旧前缀，服务端仅返回规范动作。运行时用规范动作填补缺失的模型动作，`aligned` 模式下的 `replace_future` 也会把同一份 6 列动作写入两份队列（[policy_runner.py#L255](../../../lerobot/src/lerobot/inference/policy_runner.py#L255)，[execution.py#L457](../../../lerobot/src/lerobot/inference/execution.py#L457)，[action_queue.py#L161](../../../lerobot/src/lerobot/policies/rtc/action_queue.py#L161)）。
>
> 若下次预约时仍有 $R>0$ 行，客户端在所有模式下都会发送两份非空余量。此时 `model_continuation` 的形状为 `[R,6]`，服务端按声明的 `[R,8]` 校验，在调用策略前即拒绝请求。若队列已排空，两份余量均为 `None`，便不会触发该错误。排查时应同时核对部署描述中的 `model_action_dim`、规范动作维度与预约时的剩余行数（[client.py#L456](../../../lerobot/src/lerobot/remote_inference/client.py#L456)，[server.py#L499](../../../lerobot/src/lerobot/remote_inference/server.py#L499)）。

## 4. 并发控制与状态转换

### 4.1 在途推理与请求去重

服务端命令队列的容量为 8，供推理与控制命令共用。每个会话的动作预测与语言生成合计最多允许一个在途请求。服务端一旦接收动作请求就会设置 `busy`，即使该请求仍在队列中等待策略线程，后续推理请求也会收到 `BUSY`（[server.py#L162](../../../lerobot/src/lerobot/remote_inference/server.py#L162)）。

会话管理与推理请求采用不同的去重规则。服务端为近期的 `OPEN`、控制请求和已完成的关闭请求分别保留 32 项 future 缓存。重复的控制请求可取得原结果，会话关闭后仍可按 `(session_id, request_id)` 查找关闭结果（[server.py#L287](../../../lerobot/src/lerobot/remote_inference/server.py#L287)）。

动作与语言请求共用会话内递增的 `sequence`，切换执行代次后继续沿用。服务端最多保留近期的 128 个请求 ID，若 ID 重复或序号不大于已消费的序号，便拒绝该请求。因此，即使较早的 ID 已从缓存移除，序号检查仍能拦截旧请求。客户端不自动重放推理请求。

### 4.2 暂停、重置与恢复

暂停操作 `pause` 先在机器人端停止下发动作、清空动作队列并推进执行代次，再登记待发送的 `invalidate`。服务端的策略线程在当前调用结束后串行处理控制命令：`invalidate` 只丢弃策略中排队的动作，`reset` 和 `close` 则完整清理策略与处理器状态（[engine.py#L387](../../../lerobot/src/lerobot/remote_inference/engine.py#L387)，[policy_runner.py#L302](../../../lerobot/src/lerobot/inference/policy_runner.py#L302)）。

> [!WARNING] 动作请求尚未返回时先暂停再重置
> 设策略线程正在处理代次 7 的动作请求 A。暂停使代次推进，客户端随即停止等待 A 的回复，此时服务端可能仍在计算 A。若操作者接着请求 `reset`，客户端会再次推进代次并登记完整重置。待发送的控制槽会合并操作，已登记的 `reset` 不会被后续较弱的 `invalidate` 覆盖。
>
> 策略线程在执行控制命令前再次核对代次，防止排队的旧命令回滚新状态。客户端核对 `ACK.operation` 和 `applied_generation`，仅当回复仍与当前控制槽匹配时才结束等待。可以提前请求 `resume`，恢复动作许可还须收到控制确认并取得有效的新观测（[engine.py#L688](../../../lerobot/src/lerobot/remote_inference/engine.py#L688)）。

### 4.3 任务版本与语言查询

切换任务会推进任务版本。若切换时有推理请求在途，客户端会请求本地保持并撤销运动；若没有在途请求，机器人可继续执行已接受的动作以保持轨迹连贯，这些动作的播放标签仍沿用原任务。任务版本记录指令的变化，执行代次则用于判定旧请求是否仍有执行许可。

语言查询须在机器人确认保持后取得新观测。问答结束时，网络线程清空观测槽，使下一次动作预测重新采集观测。对于自动规划，回复还须与当前查询意图的代次匹配，以免先前发起的规划请求在目标变更后返回，覆盖新目标（[engine.py#L730](../../../lerobot/src/lerobot/remote_inference/engine.py#L730)）。

## 5. 超时判定、会话回收与故障排查

### 5.1 两端的时钟与超时预算

机器人端与服务端各自使用本机单调时钟计算时差。动作的来源年龄指从采集对应观测到当前时刻所经历的时间。服务端原样返回观测的 `capture_time`，机器人端用本机当前时间减去这一采集时间，便可将相机等待、排队、推理、传输与缓冲播放的耗时一并计入来源年龄。

| 约束或事件 | 0.7.2 默认值与结果 | 源码 |
|---|---|---|
| 客户端发现、启动、动作、语言 | 分别为 10、10、5、60 秒。发现、连接与每次订阅匹配分别使用独立预算；动作交换从编码前开始计时。控制线程也检查启动与动作超时 | [RemoteInferenceConfig](../../../lerobot/src/lerobot/inference/factory.py#L109) |
| 服务端动作、语言 | 分别为 5、60 秒。从入队起计时，在调用前与返回后分别检查。超时将使会话进入故障状态，已开始的模型调用仍可能运行至返回 | [ExecutionConfig 与 LanguageConfig](../../../lerobot/src/lerobot/remote_inference/configs.py#L46)，[server.py#L653](../../../lerobot/src/lerobot/remote_inference/server.py#L653) |
| 控制 `ACK` | 通常为握手预算加上服务端动作与语言期限中的较大值；关闭时最多等待 1 秒。计划内的指令保持另受客户端动作与握手预算之和限制，语言保持再加上语言预算 | [client.py#L382](../../../lerobot/src/lerobot/remote_inference/client.py#L382) |
| 播放来源过期或动作耗尽 | 最大来源年龄默认为 5 秒，过期后锁定故障。活动期间动作耗尽时，默认留出 1 秒宽限供本地保持与重新预测；确认保持后才准备用于恢复的观测 | `RemoteInferenceConfig`（见本表首行） |
| 语言执行异常 | 未超时的 `EXECUTION` 或 `UNSUPPORTED` 可由查询通道报告；其他协议错误与超时会撤销该会话的动作许可 | [engine.py#L618](../../../lerobot/src/lerobot/remote_inference/engine.py#L618) |
| 模型重置失败 | 模型状态无法确定，服务端将部署标为不可用。此时须重启服务，更换客户端无法恢复模型状态 | [server.py#L519](../../../lerobot/src/lerobot/remote_inference/server.py#L519) |

> [!NOTE] 请求周转时间的分解
> 若机器人端记录的周转时间为 140 ms，服务端报告 `queue=10 ms, worker=90 ms`，则余下约 40 ms 包含客户端处理、编解码、网络与调度等开销。`preprocessing`、`policy`、`postprocessing` 的耗时已计入 `worker`，重复相加会高估总耗时。

### 5.2 失联判定与会话释放

客户端持续监听服务实例的在线事件。一旦收到离线通知，或检测到在线事件队列丢失了通知，客户端便锁定失联状态。语言请求与控制命令可以提前结束等待，已发出的动作请求则仍等待结果返回或超时。没有新请求时，机器人可继续执行已接受且未过期的端点，直到队列耗尽或期限到达，再进入本地保持并停止。实例重新上线后须建立新会话（[client.py#L355](../../../lerobot/src/lerobot/remote_inference/client.py#L355)，[client.py#L420](../../../lerobot/src/lerobot/remote_inference/client.py#L420)）。

服务端通过 `expire` 跟踪客户端是否在线。尚未收到初始在线事件或后来观测到客户端离线时，服务端开始计算缺席时长，默认宽限为 10 秒。客户端在宽限期内恢复在线可取消清理；只要持续在线，即使长时间暂停动作，客户端仍持有独占会话（[server.py#L767](../../../lerobot/src/lerobot/remote_inference/server.py#L767)）。

宽限期满后，服务端将 `close` 放入命令队列。若队列已满，关闭命令须等待空位；若策略线程仍在执行旧调用，清理还须等待该调用返回。只有工作线程完成策略与处理器的完整重置并释放会话，服务端才能接纳下一位客户端（[server.py#L569](../../../lerobot/src/lerobot/remote_inference/server.py#L569)）。

### 5.3 准入受阻的定位步骤

客户端断开后，新的会话申请仍可能收到 `BUSY`。排查时先读取 `AdmissionDeniedError` 携带的结构化阻塞原因，区分现有会话仍被占用、服务端正在等待在线事件与工作线程尚未完成清理三种情况。剩余宽限时间只用于估计何时开始回收，实际释放时间还取决于命令队列与工作线程的进度（[protocol.py#L55](../../../lerobot/src/lerobot/remote_inference/protocol.py#L55)）。

| 阻塞原因 | 核查步骤 |
|---|---|
| `active_session` | 确认现有会话的持有者及其在线状态，协调关闭当前会话 |
| `awaiting_initial_presence`、`absence_grace` | 区分尚未收到初始在线事件与后续离线，核查剩余宽限时间 |
| `unfinished_inference`、`worker_cleanup_pending`、`cleanup_queue_full` | 依次核查旧推理是否已返回、工作线程是否完成清理，以及命令队列是否有空位接收 `close` |

机器人端停止时最多等待网络线程 2 秒，服务端进程退出时最多等待策略线程 1 秒。两项上限约束的是退出流程等待线程的时长，等待结束时原调用仍可能在运行。因此，排查断开后的准入延迟时，应分别记录机器人端停止下发动作与服务端释放会话的时刻（[engine.py#L374](../../../lerobot/src/lerobot/remote_inference/engine.py#L374)，[server.py#L831](../../../lerobot/src/lerobot/remote_inference/server.py#L831)）。
