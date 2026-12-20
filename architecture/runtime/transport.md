# 传输协议：消息关联、背压与资源回收

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/runtime/index|仿真与部署卷]] · [[architecture/runtime/remote|上一章：远端策略服务]] · [[architecture/operations/telemetry|下一章：反馈与可视化]]

LeRobot 的传输层负责跨进程收发消息、限制在途数据量并回收通信资源。在 LeRobot 0.7.2 中，远端推理与仿真环境服务共用 `ZenohTransport`、`Envelope` 和 MessagePack 编解码器，动作执行权仍归机器人端，环境状态则由仿真服务端维护。在线强化学习通过 gRPC 的 `LearnerService` 建立独立的传输路径，由学习端下发策略参数，采集端上传转移数据与交互消息。

## 1. 通信路径与状态所有权

接收方依据自己维护的状态判定一次操作何时完成。例如，机器人可以丢弃已经失效的动作回复，而仿真客户端一旦丢失步进回复，就难以确定环境是否已经推进。对在线强化学习而言，一份参数可能超过单条消息的大小上限，接收方需要在同一条流中重组多个分片。

| 调用方 | 通信方式 | 状态归属 | 接收方的确认条件 |
|---|---|---|---|
| 远端推理 `remote_inference` | Zenoh 查询用于发现、准入与控制，发布订阅用于观测、动作和文本 | 策略实例持有会话与推理状态，机器人端维护执行代次和动作队列 | 回复与当前请求匹配，机器人端再判定动作是否仍可执行 |
| 仿真环境服务 `env_server` | Zenoh 查询承载 `reset`、`step` 等有状态操作 | 服务端推进环境，客户端维护会话可用状态 | 恰好收到一条回复，且整批环境的结果通过校验 |
| 在线强化学习 `rl` | gRPC 的 `LearnerService` 分别传输参数、转移与交互消息 | 采集端接收参数，学习端分别维护转移队列与交互队列 | 收到一组字节的结束分片，才将完整内容提交给相应队列或直接返回 |

`transport` 包通过导出接口隔离两组可选依赖。远端推理与环境服务使用 `remote` 依赖组，强化学习路径通过 `grpcio-dep` 引入 gRPC，单独导入生成的服务代码和分片工具。强化学习的消息按调用和数据流区分，无需沿用策略服务的 `Envelope`、动作代次或路由前缀（[transport/__init__.py#L15](../../../lerobot/src/lerobot/transport/__init__.py#L15)，[remote](../../../lerobot/pyproject.toml#L292)，[grpcio-dep](../../../lerobot/pyproject.toml#L167)）。

## 2. Zenoh 路由与请求关联

### 2.1 网络连接与路由层级

建立网络会话时，`ZenohConfig` 要求显式指定连接或监听端点。`peer` 模式用于直接连接，`client` 模式要求连接路由器且禁止配置监听端点。初始化过程先读取指定的配置文件，再写入模式、端点等选项，并禁用组播发现、gossip 和共享内存。部署发现随后沿已建立的路由发起 `describe` 查询（[zenoh.py#L49](../../../lerobot/src/lerobot/transport/zenoh.py#L49)）。

策略服务按部署、实例和会话逐层缩小接收范围。下表用 `D` 表示部署前缀 `lerobot/inference/v1/deployments/{deployment}`，用 `I` 表示实例前缀 `D/instances/{instance}`，用 `S` 表示会话前缀 `I/sessions/{session}`。客户端先收集同名部署的实例描述，选定实例并获准建立会话后，才使用会话地址（[protocol.py#L88](../../../lerobot/src/lerobot/remote_inference/protocol.py#L88)）。

| 地址 | 交互 | 所属阶段 |
|---|---|---|
| `D/describe` | `DESCRIBE → DESCRIPTOR` | 收集同名部署的实例 |
| `I/open` | `OPEN → ACCEPTED` | 向选定实例申请会话 |
| `S/control` | `CONTROL → ACK` | 确认重置、失效、状态或关闭 |
| `S/obs`、`S/act` | `OBSERVATION → ACTION` | 两次独立发布组成一次逻辑往返 |
| `S/language/request`、`S/language/result` | `LANGUAGE_REQUEST → LANGUAGE_RESULT` | 在同一会话中提交文本请求并接收生成结果 |
| `I/alive`、`S/alive` | 上线与离线事件 | 服务端声明实例，客户端声明会话 |

> [!NOTE] 路径片段的取值范围
> 部署名、实例 ID 与会话 ID 分别由 `validate_segment` 校验。每个片段长 1 至 128 个字符，首字符须为 ASCII 字母或数字，后续字符还可使用 `_`、`.`、`-`。层级分隔符由路由构造函数统一添加（[envelope.py#L66](../../../lerobot/src/lerobot/transport/protocol/envelope.py#L66)）。

### 2.2 消息字段与回复校验

同一会话的多次推理共用一对观测与动作地址，每次往返则由消息头中的实例、会话、代次与请求 ID 关联。`Envelope` 规定了七个必需字段。发现阶段尚未选定实例，准入阶段尚未取得会话 ID，因此两个阶段分别放宽实例与会话的匹配要求，其余关联检查仍然生效（[envelope.py#L74](../../../lerobot/src/lerobot/transport/protocol/envelope.py#L74)）。

| 字段 | 协议约束与用途 |
|---|---|
| `version` | 当前协议版本为整数 1 |
| `message_type` | 区分请求、相应的成功回复与 `ERROR` |
| `instance_id`、`session_id`、`request_id` | 会话内的控制、动作和文本请求及其成功回复均要求三个 ID 非空 |
| `generation` | 执行代次，取值为 $[0,2^{63})$ 内的整数，布尔值不能用作代次 |
| `body` | 承载与消息类型对应的请求内容、结果或错误信息 |

收到回复后，`validate_reply` 先核对请求 ID、代次以及当前阶段要求匹配的实例和会话。若匹配的回复为 `ERROR`，客户端将其转换为带 `code` 和可选 `details` 的 `ProtocolError`；对成功回复，客户端最后核对消息类型。构造错误消息时，错误文本最多保留 2048 个字符（[envelope.py#L159](../../../lerobot/src/lerobot/transport/protocol/envelope.py#L159)）。

> [!WARNING] 延迟到达的错误与当前请求的 `STALE` 错误
> 机器人等待代次 8 的请求 B 时，订阅队列可能先返回代次 7 的请求 A 的 `ERROR`。若先抛出异常，客户端就会把 A 的故障归给 B。`decode_reply` 先用 `peek_envelope` 比对身份，在 `discard_stale=True` 时跳过 A 的回复（[client.py#L54](../../../lerobot/src/lerobot/transport/protocol/client.py#L54)）。
>
> 若消息头与 B 匹配，服务端返回的 `STALE` 便是对 B 的明确拒绝。调用方可直接依据 `STALE`、`BUSY`、`INCOMPATIBLE`、`MALFORMED`、`UNSUPPORTED`、`TIMEOUT`、`EXECUTION` 和 `PROTOCOL` 这八种错误码选择处理分支，无需解析错误文本。

## 3. MessagePack 编解码与资源预算

远端推理在编码前先将张量从计算图分离，移至 CPU 并转换为数组，环境服务则可直接传入数组。两者共用的编码器支持有限数值、布尔值、字符串、字节串、空值、序列、以字符串为键的映射、数值数组及显式声明的 `RGBImage`，并保留 `__lerobot_type__` 键以区分类型记录（[codec.py#L147](../../../lerobot/src/lerobot/transport/protocol/codec.py#L147)，[remote_inference/codec.py#L34](../../../lerobot/src/lerobot/remote_inference/codec.py#L34)）。

```mermaid
flowchart LR
    V[规范值与显式 RGBImage] --> E[递归编码和预算检查]
    E --> M[MessagePack 字节]
    M --> Z[Zenoh 有界通道]
    Z --> U[有界解析并校验消息头]
    U -->|身份过期| X[略过旧回复]
    U -->|身份匹配| R[解码类型记录]
    R --> F[按协商特征检查物理含义与形状]
```

### 3.1 张量与图像的类型记录

张量记录由 `dtype`、`shape`、`endianness` 和 `data` 组成。发送端按小端字节序和 C 顺序写出数据，将布尔值规范为单字节的 0 或 1，并拒绝浮点数中的 NaN 与无穷值。接收端先按元数据计算期望字节数，核对数据长度后，再按声明的小端或大端字节序读取并复制为本机字节序（[codec.py#L125](../../../lerobot/src/lerobot/transport/protocol/codec.py#L125)）。

图像记录要求像素类型为 `uint8`，按 HWC 排列三个通道，并声明 `channel_order=RGB`。`raw` 直接保存像素，`jpeg` 则须显式选择 1 至 100 的压缩质量。解码器先检查声明的像素数；对于 JPEG，还会读取文件头，检查实际格式和模式，将头部的 `(宽,高)` 与声明的 `(高,宽,3)` 核对后才构造像素数组（[codec.py#L226](../../../lerobot/src/lerobot/transport/protocol/codec.py#L226)）。

> [!NOTE] 字节长度、动作形状与通道语义
> 形状为 `[16,6]` 的 `float32` 动作张量必须恰有 $16\times6\times4=384$ 字节。形状为 `[12,8]` 的同类型张量也占 384 字节，解码器能按声明还原数组，但客户端按约定的 `[16,6]` 校验动作时仍会拒绝该结果（[client.py#L483](../../../lerobot/src/lerobot/remote_inference/client.py#L483)）。
>
> 普通三维张量仍按张量记录传输，只有显式声明的图像才进入图像编解码流程。即使采用图像记录，若上游将 BGR 像素声明为 RGB，形状和字节数也可能全部通过校验。此类颜色偏差需在相机输出与处理器输入处核对各通道的实际含义。

### 3.2 编码大小与解码开销

发送端按编码后的字节数计算消息大小，接收端还需为还原后的数组分配内存。图像压缩可以减少传输量，解码后的像素总数仍由相机数量和采集分辨率决定。因此，`CodecLimits` 分别限制整条消息的编码大小、解码后的数据量和容器复杂度，默认上限如下（[codec.py#L40](../../../lerobot/src/lerobot/transport/protocol/codec.py#L40)）：

| 检查项 | 上限 |
|---|---|
| 单条编码后消息、单张量解码大小 | 各 32 MiB |
| 一条消息内张量与图像解码字节合计 | 64 MiB |
| 单图像素 | $4096\times4096$ |
| 单维长度、张量秩 | 16384、8 |
| 单字符串 UTF-8 字节数 | 16384 |
| 单容器项目数、累计节点数、嵌套深度 | 4096、32768、16 |

例如，六张 `1920×1080×3` 的原始图像共占 37,324,800 字节，每张均符合单图限制，合并发送却超过了 32 MiB 的整包上限。即使压缩为 JPEG 后整包小于 32 MiB，解码后仍需约 35.6 MiB。若增加到十二张同分辨率的图像，即使压缩后的消息足够小，解码总量也会超过 64 MiB。

接收端在解包时就限制字符串、二进制数据与容器大小，通过容器钩子累计节点数，并拒绝重复键和不支持的扩展。解析器随后检查七个必需字段与协议版本，直到完整解码时才递归重建数组并核算内存分配量（[codec.py#L347](../../../lerobot/src/lerobot/transport/protocol/codec.py#L347)，[codec.py#L290](../../../lerobot/src/lerobot/transport/protocol/codec.py#L290)）。

> [!WARNING] 过期回复的识别条件
> `peek_envelope` 可以省去张量和图像数组的构造开销，仍须在上述限制内解析 MessagePack 结构。若消息损坏到无法提取请求身份，客户端就无法判定它属于旧请求，因而不能按过期回复跳过该消息。

编解码预算、`FeatureSpec` 的字段约束与模型输入要求分别生效。文本也有两种计量单位：策略可以按字符数限制回答长度，编码器则按 UTF-8 字节数限制每个字符串。若回答包含多字节字符，即使字符数符合策略要求，编码后的字符串仍可能超过 16384 字节（[feature_spec.py#L34](../../../lerobot/src/lerobot/utils/feature_spec.py#L34)）。

## 4. Zenoh 通道的背压与资源回收

### 4.1 订阅队列与查询句柄

初始化线程或 I/O 线程持有 `ZenohTransport`。网络回调只检查长度、复制数据并尝试入队，模型推理、环境步进与阻塞查询由各自的工作线程执行。两类通道的容量按不同的生命周期计算：订阅样本出队后便腾出队列空间，查询出队后仍须保留向调用方回复的句柄。

| 通道 | 限制的资源 | 容量耗尽或样本超长时的行为 | 源码 |
|---|---|---|---|
| `BoundedSubscriber` | `_offer` 以非阻塞方式写入先进先出队列（FIFO） | 队满时保留原有样本，丢弃新样本并递增 `dropped`；订阅回调遇到超长样本时递增 `oversized` | [zenoh.py#L126](../../../lerobot/src/lerobot/transport/zenoh.py#L126)，[zenoh.py#L349](../../../lerobot/src/lerobot/transport/zenoh.py#L349) |
| `BoundedQueryable` | 信号量限制已接收且尚未释放的请求总数，包含排队与正在处理的请求 | 没有可用名额时丢弃新查询 | [zenoh.py#L239](../../../lerobot/src/lerobot/transport/zenoh.py#L239) |

控制线程可以用新观测覆盖观测槽中的旧值，但每条推理回复已经关联到特定请求，直接覆盖会掩盖丢包。远端客户端在等待回复时检查结果通道的 `dropped` 和 `oversized` 两个计数，一旦发现丢弃或超长样本，就按 `MALFORMED` 处理（[client.py#L438](../../../lerobot/src/lerobot/remote_inference/client.py#L438)）。

每个 `PendingQuery` 持有一个只能使用一次的回复句柄。`reply()` 在锁内取出句柄，检查回复大小和服务端本地期限后尝试发送，即使发送失败也会在 `finally` 中释放句柄。对于尚未回复的查询，显式调用 `drop()`、在后续 `get()` 中回收过期项或关闭通道均可释放句柄（[zenoh.py#L201](../../../lerobot/src/lerobot/transport/zenoh.py#L201)，[回复失败时的释放案例](../../../lerobot/tests/remote_inference/test_transport_errors.py#L45)）。

> [!NOTE] 查询出队后仍占用名额
> 设查询容量为 1。I/O 线程取出请求 A 并将其转交策略线程后，FIFO 已空，但 A 的 `PendingQuery` 仍占用唯一的名额。此时到达的请求 B 会被丢弃。若仅按 FIFO 长度限流，工作线程中尚未回复的查询句柄便可能不断累积（[句柄占用案例](../../../lerobot/tests/remote_inference/test_zenoh.py#L53)）。

### 4.2 查询期限、拥塞与取消

在 `ZenohTransport.query` 中，等待查询端匹配与等待回复共用同一截止时间。客户端向所有匹配方发出一次查询，并在剩余时间内收集各方回复。默认最多接收 16 条回复，可配置范围为 1 至 128 条，回复总字节数还受 `max_payload_bytes` 限制。客户端可在开始等待前、匹配期间、发布前和等待回复期间检查取消条件（[zenoh.py#L383](../../../lerobot/src/lerobot/transport/zenoh.py#L383)）。

发现查询需要汇总多个实例的描述，常规控制操作则通过 `query_reply` 要求恰好收到一条回复。服务端的 `reply()` 返回真表示回复已在本地期限内提交；控制操作的完成由客户端校验 `ACK` 后确认。策略数据另用 `DROP` 模式发布，不等待逐条交付确认。`wait_for_subscriber` 只确认当时存在匹配的订阅声明，后续发布仍可能因拥塞丢失（[client.py#L32](../../../lerobot/src/lerobot/transport/protocol/client.py#L32)，[zenoh.py#L325](../../../lerobot/src/lerobot/transport/zenoh.py#L325)）。

> [!WARNING] 取消等待后，已入队的操作仍可执行
> 客户端发出 `reset` 后若触发 `QueryCancelled`，本地会停止等待，服务端仍可执行已入队的重置。服务端查询句柄过期也只会使回复失去发送机会。因此，[[architecture/runtime/remote|远端会话]] 仍需依据执行代次、任务版本、控制 `ACK` 与独占会话的清理进度判断状态（[取消后对端继续运行的案例](../../../lerobot/tests/remote_inference/test_transport_cancellation.py#L64)）。

远端环境在 `lerobot/env/v1` 前缀下提供有状态操作。`EnvClient._query` 采用 `congestion_control="block"`，最多接收一条回复。客户端还须按环境批次核对形状为 `[num_envs,...]` 的观测，以及每个环境的奖励、终止与截断标志（[client.py#L280](../../../lerobot/src/lerobot/env_server/client.py#L280)，[protocol.py#L102](../../../lerobot/src/lerobot/env_server/protocol.py#L102)；详见 [[architecture/runtime/simulation|仿真环境]]）。

> [!WARNING] 环境步进失败后的会话恢复
> 若客户端等不到 `step` 的回复，或收到的结果未通过校验，环境可能已经推进了一步。此时重发相同动作可能使环境再前进一步。因此，一旦操作或结果验证失败，客户端就将当前会话标为失败，继续使用环境前须先关闭该会话，再重新打开（[client.py#L238](../../../lerobot/src/lerobot/env_server/client.py#L238)）。

### 4.3 在线状态与关闭顺序

在线状态订阅同时请求已有状态与后续变化，默认队列容量为 8。若实例消失，或事件溢出导致本地无法确认在线状态，策略客户端便停止信任该实例。服务端则在会话在线声明消失时启动缺席宽限期。传输租约判定断线、服务端释放会话和机器人端停止执行各有独立的期限（[zenoh.py#L486](../../../lerobot/src/lerobot/transport/zenoh.py#L486)）。

关闭传输时，`close()` 依次关闭通道、撤销在线令牌并关闭网络会话。策略服务退出主循环时先完成这一过程，再限时等待模型线程退出。由于通信资源的释放与模型计算的结束由不同线程控制，远端调用的完成状态仍由应用层判定（[zenoh.py#L503](../../../lerobot/src/lerobot/transport/zenoh.py#L503)，[server.py#L1020](../../../lerobot/src/lerobot/remote_inference/server.py#L1020)）。

> [!NOTE] 订阅消费者的退出条件
> 关闭订阅时，传输层会排空队列，但已阻塞在 `get(None)` 的消费者不会随之自动唤醒。需要响应退出请求的工作循环应在每次从队列读取消息时设置超时时间，使消费者在没有新消息到达时仍能定期检查退出条件。

## 5. 在线强化学习的流式调用与分片重组

采集端（Actor）与学习端（Learner）通过 `LearnerService` 建立联系。服务定义与生成的注册代码规定了四种调用的请求和响应方式。采集端完成一次握手后，仍需维持三条独立的长期调用，因此评估可同时接入的采集端数量时还要核查 [[architecture/training/reinforcement|训练端的工作线程数]]（[services.proto#L26](../../../lerobot/src/lerobot/transport/services.proto#L26)，[services_pb2_grpc.py#L92](../../../lerobot/src/lerobot/transport/services_pb2_grpc.py#L92)，[learner_service.py#L69](../../../lerobot/src/lerobot/rl/learner_service.py#L69)）。

| 调用 | 请求与回复 | 数据流向及队列归属 |
|---|---|---|
| `Ready` | 单次请求、单次回复 | 采集端向学习端确认服务就绪 |
| `StreamParameters` | 单次请求、持续接收回复 | 学习端按发送间隔从参数队列取出最新内容，发往采集端 |
| `SendTransitions` | 连续上传，流结束后统一回复 | 学习端将重组的转移数据写入转移队列 |
| `SendInteractions` | 连续上传，流结束后统一回复 | 学习端将重组的交互消息写入交互队列 |

每条流可以连续传输多组字节。发送端按 2 MiB 分片，默认单条消息的发送和接收上限均为 4 MiB。以 5 MiB 的参数为例，三个分片依次为 2、2、1 MiB，对应 `BEGIN → MIDDLE → END`。每个分片只携带状态和字节，接收端按同一条流内的到达顺序重组数据（[utils.py#L38](../../../lerobot/src/lerobot/transport/utils.py#L38)）。

> [!NOTE] 单片传输与不完整的分片序列
> 发送端优先判断当前分片是否已覆盖结尾，因此恰好 2 MiB 的数据只产生一个 `END` 分片，空缓冲区则不产生分片。接收端遇到 `BEGIN` 时清空已有内容并写入首片，遇到 `MIDDLE` 时追加数据，收到 `END` 并写入末片后才提交到队列或直接返回。若流在 `END` 到达前结束，缓冲区内的残缺数据不会交付。

## 6. 过载排查与信任边界

### 6.1 策略服务的容量限制

策略服务在接收查询、订阅输入、等待推理结果与接收回复时分别限制容量。排查过载时，首先要区分请求是在回调中被丢弃，还是已经送达服务并完成解码。前一种情况可能只表现为客户端超时，后一种情况下服务端才有机会向对应请求返回 `BUSY`。

| 位置 | 当前容量与结果 | 源码 |
|---|---|---|
| 发现、打开及会话控制查询 | 各 4 个；超出查询通道容量的请求可能在提交给服务前就丢失 | [server.py#L989](../../../lerobot/src/lerobot/remote_inference/server.py#L989) |
| 会话的观测、语言输入 | 每种订阅队列各 1 条，动作与语言共用一个在途推理名额 | [server.py#L870](../../../lerobot/src/lerobot/remote_inference/server.py#L870) |
| 服务端等待回复的列表 | 达到 16 项时，对已能解码的请求可返回 `BUSY` | [server.py#L900](../../../lerobot/src/lerobot/remote_inference/server.py#L900) |
| 客户端结果通道 | 动作、语言分别 4 条，各自检查溢出 | [client.py#L327](../../../lerobot/src/lerobot/remote_inference/client.py#L327) |

若动作或语言请求超时，应沿消息方向依次核查服务端输入订阅的丢弃计数、在途推理名额和等待回复的列表，再检查客户端对应结果通道的 `dropped` 与 `oversized`。增大服务端命令队列容量无法恢复订阅回调已经丢弃的数据。

### 6.2 部署发现与路径授权

设备已建立网络连接却无法发现服务时，应依次核对部署名、`describe` 查询路径、访问权限和服务端预热进度。实例 ID 与会话 ID 用于关联请求，跨信任边界通信还需认证与授权。路由器、机器人端和策略端的示例配置采用双向 TLS，访问控制默认拒绝，按角色授予路径权限（[router.json5#L5](../../../lerobot/examples/remote_inference/zenoh/router.json5#L5)，[robot.json5#L1](../../../lerobot/examples/remote_inference/zenoh/robot.json5#L1)，[server.json5#L1](../../../lerobot/examples/remote_inference/zenoh/server.json5#L1)）。

> [!WARNING] 部署改名后的权限范围
> 示例访问控制列表（ACL）中的部署名为 `manipulation`。更改部署名时，须同步调整发现、准入、会话控制、数据与在线事件的路径权限。若仅放行 `obs` 与 `act`，客户端可能无法完成会话准入或确认实例在线。

### 6.3 强化学习的数据反序列化

参数和转移数据采用张量序列化，接收端以 `weights_only=True` 加载。对于交互消息，采集端将对应的 Python 对象序列化，学习端再通过 `pickle` 还原。训练进程与回放队列之间的数据流详见 [[architecture/training/reinforcement|强化学习架构]]（[utils.py#L117](../../../lerobot/src/lerobot/transport/utils.py#L117)，[actor.py#L403](../../../lerobot/src/lerobot/rl/actor.py#L403)，[learner.py#L942](../../../lerobot/src/lerobot/rl/learner.py#L942)）。

> [!WARNING] gRPC 连接的信任边界
> 当前采集端的客户端通道与学习端的服务监听均使用未认证连接。策略服务示例的路由器权限只覆盖相应的 Zenoh 路径，因此须将强化学习的 gRPC 通道隔离在可信参与方之间，避免学习端对不可信输入执行对象反序列化（[actor.py#L474](../../../lerobot/src/lerobot/rl/actor.py#L474)，[learner.py#L535](../../../lerobot/src/lerobot/rl/learner.py#L535)）。
