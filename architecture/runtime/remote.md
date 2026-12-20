# 远端推理：从部署发现到独占会话的回收
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/runtime/transport|下一章：传输协议]]

一次远端预测发出去后，操作者突然接管机器人。服务器可能还在执行旧指令，网络里也可能留着旧结果。这个系统靠两条时间线处理这种情况：**机器人端立即撤销旧动作的执行权，服务端等当前调用结束后串行清理模型状态。** 前者控制电机下一周期能否运动，后者决定新会话何时可以使用同一份模型。

本章按 `lerobot-policy-server` 与 `lerobot-rollout` 的实际路径追踪。先看部署和会话的身份，再看请求如何过期。字节格式与 Zenoh 资源管理见 [[architecture/runtime/transport|传输、消息与故障边界]]。

## 部署准备：什么可以在连接前确定

[服务入口](../../../lerobot/src/lerobot/scripts/lerobot_policy_server.py#L40) 先运行 `load_deployment`，再创建独占的 `SessionWorker` 和 `PolicyServer`，最后开放网络服务。模型、处理器和推理设置由服务端选定。客户端在握手时描述需要的能力，不能在观测请求里改写检查点或执行设备。

[ServerConfig](../../../lerobot/src/lerobot/remote_inference/configs.py#L86) 要求部署名、模型来源、明确的 `semantics`、有序观测特征和动作特征。执行模式列表非空且无重复。可同时提供普通 `chunk` 与一种启用的 RTC 模式，两种 RTC 模式共享同一个部署配置，不能同时匹配。只提供普通块时才可覆盖 `execution.n_action_steps`。加载器既检查配置有没有这个字段、是否超过预测长度，又检查最终策略声明是否真的按请求裁剪。

[load_deployment](../../../lerobot/src/lerobot/remote_inference/deployment.py#L121) 解析本地目录或指定修订的模型快照，存在适配器配置且启用 PEFT 时另解析基座。加载策略和检查点处理器，把服务端重复改名的映射清空，构造 `PolicyRunner`。每种模式用全零规范观测预热，默认两次。后一次可接前一次返回的两种坐标，trained 模式还会尝试一步延迟；若只配置一次，就只走首块。无论成功与否，[预热收尾](../../../lerobot/src/lerobot/remote_inference/deployment.py#L185) 都调用完整重置。

开启语言时还会预热 VQA 和下一子任务。若已知的运行时消息渲染器缺少子任务配方，就跳过该类预热并告警，动作与问答仍可用。`capabilities.language` 表示能生成文本。决定是否开启自动规划，还应查 [子任务配方判断](../../../lerobot/src/lerobot/remote_inference/deployment.py#L99) 和服务启动记录。

### 同名服务的五种身份

| 字段 | 何时改变 | 解决的问题 |
|---|---|---|
| `deployment` | 运营方改变部署名 | 去哪个逻辑地址发现模型 |
| `instance_id` | 每次创建 `SessionWorker` | 同名部署重启或多实例时选哪一次启动 |
| `artifact_identity` | 纳入计算的文件、处理器或有效语义设置改变 | 两个实例是否提供约定的模型与处理方式 |
| `session_id` | 成功分配新独占会话 | 哪个客户端拥有当前策略状态 |
| `generation` | 会话内撤销运动、暂停或重置 | 同一客户端的旧请求还能否生效 |

[工件身份计算](../../../lerobot/src/lerobot/remote_inference/deployment.py#L56) 对有效配置、检查点和可选基座的非隐藏文件按固定顺序计算摘要，包含角色、相对文件名、大小和内容。有效配置中移除模型绝对路径和设备，纳入策略设置、语义、机器人类型、特征、频率、模式、有效 RTC 与语言开关和长度限制。把相同文件搬到另一台机器通常可以保持身份；修改归一化统计量会改变它。`expected_artifact` 允许机器人在发现阶段锁定预期身份。这项比对用于一致性，连接对端的认证与权限另由传输配置治理。

## 发现、连接和准入的顺序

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

[`RemoteClient.connect`](../../../lerobot/src/lerobot/remote_inference/client.py#L129) 收集描述回复，核对部署名、实例和就绪状态。经过可选的 `instance` 过滤后必须恰好有一个实例。`ready` 表示服务端没有终止故障且未在停止，`available` 还要求没有会话占用。二者由 [同一份描述](../../../lerobot/src/lerobot/remote_inference/server.py#L234) 返回。即使发现时空闲，另一客户端也可能抢先打开会话，最终归属由 `OPEN` 决定。

[`build_remote_rollout_context`](../../../lerobot/src/lerobot/rollout/context.py#L786) 先发现服务，核对初始任务长度和明确的动作分量名，要求设备支持本地保持。随后**先连接硬件，再做最终特征比对和 `admit`**。设备的状态和动作各按相应名称排序；`rename_map` 必须一一映射。服务器期望的观测都要存在，多出的相机可保留在本地录制。失败时独立尝试关闭客户端、断开已连设备。准入成功才创建录制数据集和引擎，`PolicyContext` 中本地策略、前处理器、后处理器均为空。

例如部署要求 `observation.state` 和 `observation.images.front`，机器人还带腕部相机。可以把本地 `top` 映射到 `front`，让腕部图像只写本地数据集。若 `top` 和另一相机同时映射到 `front`，字段会碰撞，装配阶段拒绝。动作列表 `[肩,腕,夹爪]` 和 `[腕,肩,夹爪]` 同宽，仍需按名称对齐。再检查 `semantics`：度与弧度、绝对目标与增量即使列名完全相同也有不同物理含义，这由部署双方明确约定。

[客户端](../../../lerobot/src/lerobot/remote_inference/client.py#L230) 和 [服务端](../../../lerobot/src/lerobot/remote_inference/server.py#L412) 各自检查特征、动作、语义、模式和动作间隔。周期按 `1 / fps` 传入，相对容差为 $10^{-6}$，与电机插值倍率无关。另有两项显式能力协商：

- 普通块的客户端默认将 `auto` 解析成 `aligned`，要求 `chunk_alignment_v2`，发送 `chunk_settings={chunk_merge: aligned}`。旧服务端缺少这项能力时拒绝，显式 `append` 则走省略该字段的旧格式。混合的列、窗口和权重留在机器人端。
- RTC 若模型动作比规范动作更宽，协商 `rtc_model_space_v1`，分别传两种宽度。相同宽度时服务可省略 `model_action_dim`。例如 8 列模型值后处理成 6 列目标，下一次生成仍需要 8 列旧模型值。

服务端要求 `required_capabilities` 与实际需要完全一致。客户端还会 [核对 `ACCEPTED` 回显](../../../lerobot/src/lerobot/remote_inference/client.py#L317)。打开会话已做一次完整重置，随后代次 0 的 `reset` 主要构成订阅就绪屏障：[同代控制](../../../lerobot/src/lerobot/remote_inference/server.py#L552) 不再重复重置，[I/O 线程](../../../lerobot/src/lerobot/remote_inference/server.py#L958) 在交付这次 ACK 前等待结果通道完成匹配。

## 一次动作请求穿过四个执行位置

**机器人控制线程。** [`notify_observation`](../../../lerobot/src/lerobot/remote_inference/engine.py#L487) 根据本地数据集特征组帧、改名、移除仅用于录制的字段，再保存带任务版本、观测 ID 和采集时间的快照。`aligned` 还要在下一次提交端点之前记录当前游标。这个线程通过 `runtime.pop()` 取动作，每个电机周期检查许可；网络收发由另一线程完成。

**机器人网络线程。** [`RemoteInferenceEngine._loop`](../../../lerobot/src/lerobot/remote_inference/engine.py#L676) 优先处理待确认的控制操作和等待状态。没有待处理询问、服务仍在线、剩余播放时长达到阈值时，检查手里的快照是否仍是最新对象，再预约唯一一次推理。若指令已变，可在预约前更新该快照的任务和版本。`ChunkRequest` 绑定执行代次、唯一请求 ID、队列快照与估计延迟。

**服务端 I/O 线程。** [`PolicyServer`](../../../lerobot/src/lerobot/remote_inference/server.py#L885) 解码消息，按通道检查类型，把工作交给 `SessionWorker.submit`，保留 future 与回复目标，随后继续处理网络事件。`submit` 在锁内做会话、代次、序号和内容检查，设置 `busy` 并入队。模型运行时描述和准入请求仍能获得服务状态。

**服务端策略线程。** [`SessionWorker._execute`](../../../lerobot/src/lerobot/remote_inference/server.py#L579) 在真正调用前再次检查会话、关闭状态与代次，构造 `ObservationSnapshot`，调用 `runner.predict`。动作与语言共用一个串行工作线程。返回消息带规范动作、可选模型动作、执行长度和各阶段耗时。形状推导见 [[architecture/runtime/inference|动作块契约]]。

沿返回方向，[客户端校验](../../../lerobot/src/lerobot/remote_inference/client.py#L454) 分三层：

1. 外层消息匹配实例、会话、代次和请求 ID；过期回复可以从订阅队列中略过。
2. 内容回显工件、观测 ID、采集时间、任务及版本。`aligned` 还核对采集游标 `observation_cursor` 与预约游标 `cursor`，要求两者为整数。
3. 普通块应返回 `[E,A]`，RTC 返回 `[P,A]` 和 `[P,A_model]`，均为 `float32`。机器人端重新绑定本地来源，再由 `ChunkRuntime.accept` 核对请求是否仍有效、时间是否过期、能否合并。

例如从拍照到预约已经提交 1 步，往返又提交 2 步，长度为 6 的 aligned 块只余下标 3、4、5。服务端不需要知道电机在往返期间走到了哪里，只需回显原始锚点。精确合并与混合规则见 [[algorithms/control/scheduling|动作调度]]。

### 普通块首轮正常，第二轮却报 `Invalid continuation`

有一处宽度不一致可以沿 0.7.2 的调用链推导出来。假设模型输出 8 列、规范动作为 6 列，选择普通 `chunk`。首轮没有旧前缀，[服务端只回规范动作](../../../lerobot/src/lerobot/inference/policy_runner.py#L255)。[运行时](../../../lerobot/src/lerobot/inference/execution.py#L457) 在缺少模型动作时用规范动作代填，`aligned` 的 [replace_future](../../../lerobot/src/lerobot/policies/rtc/action_queue.py#L161) 也会把相同的 6 列存入两份队列。

若下次预约时仍有 $R>0$ 行，客户端 [无论模式都把两份非空余量装入消息](../../../lerobot/src/lerobot/remote_inference/client.py#L456)。此时 `model_continuation` 是 `[R,6]`，[服务端校验](../../../lerobot/src/lerobot/remote_inference/server.py#L499) 却按声明的 `[R,8]` 检查，在进入策略前就会拒绝。队列已经排空时，两份余量都发 `None`，这个条件消失。定位这种故障，应同时查看描述中的 `model_action_dim`、规范动作宽度和预约时剩余行数。

## 一个会话只允许一次在途推理

服务端 [命令队列容量为 8](../../../lerobot/src/lerobot/remote_inference/server.py#L162)，而动作和语言合计最多一个在途操作。前者还要容纳控制命令。动作已被接收时，即使模型尚未开始，另一次推理也会得到 `BUSY`。`OPEN` 在锁内先占有会话，后由工作线程初始化，避免两个同时到达的客户端都获得控制权。

[请求去重](../../../lerobot/src/lerobot/remote_inference/server.py#L287) 区分两类语义。近期 `OPEN`、控制与完成关闭的请求保留有限的 future 缓存，各用 32 项；重复控制可取原结果，关闭后按 `(session_id, request_id)` 查找。动作与语言共用递增 `sequence`，近期请求 ID 最多记住 128 个。数据请求 ID 重复或序号不大于已消费值即拒绝，即使较旧 ID 已从缓存移除，旧序号仍会被挡住。序号属于会话，切换执行代次也沿用。客户端不自动重放推理。

### 暂停与重置的竞争

设当前代次 7，模型正处理动作请求 A。操作者先暂停，再要求完整重置：

1. [`pause`](../../../lerobot/src/lerobot/remote_inference/engine.py#L387) 先在本机停用动作，撤销队列，推进代次，并登记 `invalidate`。`reset` 再推进代次，登记完整重置。待发送的控制槽会合并操作，已排队的 `reset` 不会被后续较弱的 `invalidate` 覆盖。
2. 等待 A 的客户端发现代次变化，停止等旧响应。服务器可能还在算 A。服务器端的控制操作排在当前调用之后，由同一工作线程执行。`invalidate` 只丢策略中排队的动作，`reset` 和 `close` 则清理策略与处理器状态，见 [PolicyRunner.reset](../../../lerobot/src/lerobot/inference/policy_runner.py#L302)。
3. 服务器在执行时再次检查控制代次，防止排队的旧命令把新状态回滚。客户端检查 `ACK.operation` 和 `applied_generation`；[只有仍对应当前控制槽的 ACK](../../../lerobot/src/lerobot/remote_inference/engine.py#L688) 才清除等待。`resume` 可以先被请求，许可要等控制确认和有效新观测。

切换任务也会推进任务版本。若此时有推理在途，客户端请求保持并撤销运动；没有在途请求时，已接受的动作可继续维持连贯性，播放标签沿用原任务。语言请求则要求保持确认后取得新观测；[问答完成后](../../../lerobot/src/lerobot/remote_inference/engine.py#L730) 再清观测槽，让下一次动作重新采集。回复还要匹配查询意图代次，避免旧规划覆盖新目标。

## 故障由哪一侧判定

两端只用各自的单调时钟计算时差。服务端把 `capture_time` 当作需要原样返回的字段。客户端用本机当前时间减它，得到包含相机等待、排队、推理、传输和缓冲播放在内的来源年龄。

| 约束或事件 | 0.7.2 默认值与结果 |
|---|---|
| 客户端发现、启动、动作、语言 | 分别为 10、10、5、60 秒。发现、连接与各次订阅匹配分别用预算；动作交换从编码前开始计时。启动与动作超时还在控制线程检查。 |
| 服务端动作、语言 | 分别为 5、60 秒。[从入队起计时](../../../lerobot/src/lerobot/remote_inference/server.py#L653)，开始前与返回后都检查；超时使会话故障，已开始的模型调用可能继续运行至返回。 |
| 控制 ACK | [一般预算](../../../lerobot/src/lerobot/remote_inference/client.py#L382) 为握手时间加服务端动作、语言期限的较大者；关闭至多等 1 秒。计划内指令保持另受客户端动作加握手预算限制，语言保持再加语言预算。 |
| 播放来源过期或动作耗尽 | 默认最大来源年龄 5 秒，过期锁定故障；活动期间耗尽默认给 1 秒保持与新预测宽限。保持确认后才准备用于恢复的观测。 |
| 语言执行异常 | 未超时的 `EXECUTION` 或 `UNSUPPORTED` 可交给查询通道报告；[其他协议错误与超时](../../../lerobot/src/lerobot/remote_inference/engine.py#L618) 会撤销该会话的动作许可。 |
| 模型重置失败 | [部署被标为不可用](../../../lerobot/src/lerobot/remote_inference/server.py#L519)，需要重启服务。换客户端无法解决未知的模型状态。 |

上表客户端默认值来自 [RemoteInferenceConfig](../../../lerobot/src/lerobot/inference/factory.py#L109)，服务端默认值来自 [ExecutionConfig 和 LanguageConfig](../../../lerobot/src/lerobot/remote_inference/configs.py#L46)。若机器人端报告周转 140 ms，服务端 `queue=10 ms, worker=90 ms`，余下约 40 ms 包含客户端处理、编解码、网络和调度等开销。`preprocessing`、`policy`、`postprocessing` 已包含在 worker 内，重复相加会高估总耗时。

## 断开后为什么还会收到 BUSY

客户端 [观察服务实例的在线事件](../../../lerobot/src/lerobot/remote_inference/client.py#L355)，一旦见到离线或在线事件队列丢失，就锁定失联状态。语言和控制等待可提前终止；动作交换 [在等待期间保留结果或超时边界](../../../lerobot/src/lerobot/remote_inference/client.py#L420)。没有新请求时，已接受且未过期的端点可继续消耗；队列耗尽或期限到达后由机器人端保持并停止。实例重新上线也需要新会话。

服务端对客户端的在线状态采用另一套规则。[`expire`](../../../lerobot/src/lerobot/remote_inference/server.py#L767) 在尚未收到初始在线事件或后来观测到离线时启动缺席计时，默认 10 秒。宽限内恢复在线可取消清理。一直在线但长时间暂停的客户端仍拥有会话。时间到后，服务端排入 `close`，等待旧调用完成并完整重置；命令队列已满时等待空位。直到 [工作线程释放会话](../../../lerobot/src/lerobot/remote_inference/server.py#L569) 才能接纳下一位客户端。

因此，收到 `AdmissionDeniedError` 时可以直接读 [结构化阻塞原因](../../../lerobot/src/lerobot/remote_inference/protocol.py#L55)：`active_session` 要先处理现有持有者；`awaiting_initial_presence` 与 `absence_grace` 看剩余宽限；`unfinished_inference`、`worker_cleanup_pending` 和 `cleanup_queue_full` 则要看工作线程与队列。宽限剩余时间只描述何时开始回收。机器人端 [停止时最多等待网络线程 2 秒](../../../lerobot/src/lerobot/remote_inference/engine.py#L374)，服务端进程退出时 [最多等策略线程 1 秒](../../../lerobot/src/lerobot/remote_inference/server.py#L831)。这两个上限都允许调用仍在运行，排查时应把“本地已停止下发”和“服务端已释放会话”分开记录。
