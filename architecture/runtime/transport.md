# 传输层：消息关联、背压与资源回收
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/operations/telemetry|下一章：反馈与可视化]]

远端推理收到一条旧动作回复，仿真客户端等不到一次 `step` 的回复，强化学习的 Actor 正在下载一份超过单条消息上限的参数。三者都要跨进程传数据，却分别需要丢弃旧结果、停用状态不明的会话、重组字节分片。读 `transport/` 时，首先要确定调用方对**消息丢失、重复和完成**的定义。

| 调用方 | 通信方式 | 接收方确认什么 |
|---|---|---|
| `remote_inference` | Zenoh 查询处理发现、准入与控制，发布订阅承载观测、动作和文本 | 回复匹配当前请求，机器人端再判定是否仍可执行 |
| `env_server` | Zenoh 查询处理 `reset`、`step` 等有状态操作 | 收到唯一回复，并验证环境批次结果 |
| `rl` | gRPC 的 `LearnerService`，参数、转移、交互消息分流 | 收到一组字节的结束分片，再交给对应队列 |

前两条路径共用 `Envelope`、MessagePack 编解码和 `ZenohTransport`。RL 路径单独导入生成的服务代码和分片工具。[包导出](../../../lerobot/src/lerobot/transport/__init__.py#L15) 将两套可选依赖隔开，具体依赖组见 [remote](../../../lerobot/pyproject.toml#L292) 与 [grpcio-dep](../../../lerobot/pyproject.toml#L167)。

## 地址选择接收者，消息头选择请求

以策略服务为例，[路由前缀](../../../lerobot/src/lerobot/remote_inference/protocol.py#L88) 分三层。下表用 `D` 表示 `lerobot/inference/v1/deployments/{deployment}`，`I` 表示 `D/instances/{instance}`，`S` 表示 `I/sessions/{session}`。

| 地址 | 交互 | 所属阶段 |
|---|---|---|
| `D/describe` | `DESCRIBE → DESCRIPTOR` | 收集同名部署的实例 |
| `I/open` | `OPEN → ACCEPTED` | 向选定实例申请会话 |
| `S/control` | `CONTROL → ACK` | 确认重置、失效、状态或关闭 |
| `S/obs`、`S/act` | `OBSERVATION → ACTION` | 两次独立发布组成一次逻辑往返 |
| `S/language/request`、`S/language/result` | `LANGUAGE_REQUEST → LANGUAGE_RESULT` | 同一会话中的文本工作 |
| `I/alive`、`S/alive` | 上线与离线事件 | 服务端声明实例，客户端声明会话 |

部署、实例、会话等路径片段经 [validate_segment](../../../lerobot/src/lerobot/transport/protocol/envelope.py#L66) 校验：首字符是 ASCII 字母或数字，其余还允许 `_`、`.`、`-`，总长 1 至 128。层级分隔符由路由构造函数添加。

同一地址会承载许多请求。[Envelope](../../../lerobot/src/lerobot/transport/protocol/envelope.py#L74) 要求 `version`、`message_type`、`instance_id`、`session_id`、`generation`、`request_id`、`body` 七个字段。版本当前为整数 1，代次是 $[0,2^{63})$ 内的整数，布尔值不能充当代次。会话内的控制、动作和文本请求及其成功回复都需要三个非空 ID。发现时尚不知道实例，准入时尚不知道会话，因此各自只在对应阶段放宽那一项关联检查。

收到回复时，[validate_reply](../../../lerobot/src/lerobot/transport/protocol/envelope.py#L159) 依次做三件事：对照请求 ID、代次和需要匹配的实例、会话；把相关的 `ERROR` 转为带 `code` 与可选 `details` 的 `ProtocolError`；最后检查成功回复类型。错误文本在构造时截到 2048 个字符。`STALE`、`BUSY`、`INCOMPATIBLE`、`MALFORMED`、`UNSUPPORTED`、`TIMEOUT`、`EXECUTION` 和 `PROTOCOL` 对应不同处理分支，调用方无需解析提示语来判断类别。

**例：旧错误晚到。** 机器人已经在等代次 8 的请求 B，订阅队列先取出代次 7 的请求 A 的 `ERROR`。若先抛服务端错误，会把 A 的故障归给 B。[decode_reply](../../../lerobot/src/lerobot/transport/protocol/client.py#L54) 先 `peek_envelope` 比对身份，`discard_stale=True` 时跳过这封信。若消息头恰好匹配 B，而服务端明确返回 `STALE`，则走当前请求的错误处理。两者在诊断上不同。

## 从张量到有界字节，再回到张量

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

[通用编码器](../../../lerobot/src/lerobot/transport/protocol/codec.py#L147) 支持有限数值、布尔、字符串、字节串、空值、序列、字符串键映射、数值数组与显式 `RGBImage`。`__lerobot_type__` 是保留标记。远端推理的 [薄适配层](../../../lerobot/src/lerobot/remote_inference/codec.py#L34) 把张量分离、移到 CPU、转换成数组，再走相同格式。环境服务可以直接使用数组。

### 两种类型记录

**张量记录**包含 `dtype`、`shape`、`endianness` 和 `data`。写出小端、C 顺序字节，读取接受声明的小端或大端，最后复制为本机字节序。布尔值规范为单字节 0 或 1；浮点拒绝 NaN 与无穷。接收方 [先按元数据计算期望大小](../../../lerobot/src/lerobot/transport/protocol/codec.py#L125)，再验证字节串长度。例如 `[16,6]` 的 `float32` 必须恰好有 $16\times6\times4=384$ 字节。`[12,8]` 同样需要 384 字节，编码器可以还原它，但 [动作契约检查](../../../lerobot/src/lerobot/remote_inference/client.py#L483) 仍会拒绝错误形状。

**图像记录**要求 `uint8`、HWC、三通道、`channel_order=RGB`。`raw` 直接存储像素，`jpeg` 显式选择质量 1 至 100。解码时先查声明的像素数，再查 JPEG 头的实际格式、模式和尺寸，最后才构造像素数组。[解码实现](../../../lerobot/src/lerobot/transport/protocol/codec.py#L226) 会核对文件头中的 `(宽,高)` 与声明的 `(高,宽,3)`。普通三维张量不会自动变成图像；若上游把 BGR 数据声明为 RGB，形状与字节数都可能正确，仍应在相机和处理器边界核对通道含义。

### 为什么要分开限制传输大小和解码大小

[CodecLimits 默认预算](../../../lerobot/src/lerobot/transport/protocol/codec.py#L40) 分多个维度生效：

| 检查项 | 上限 |
|---|---|
| 单条编码后消息、单张量解码大小 | 各 32 MiB |
| 一条消息内张量与图像解码字节合计 | 64 MiB |
| 单图像素 | $4096\times4096$ |
| 单维长度、张量秩 | 16384、8 |
| 单字符串 UTF-8 字节数 | 16384 |
| 单容器项目数、累计节点数、嵌套深度 | 4096、32768、16 |

六张 `1920×1080×3` 的原始图像共 37,324,800 字节，单张都合法，合起来已超过默认 32 MiB 的整包上限。压成 JPEG 后若封包小于上限，解码仍占约 35.6 MiB。十二张同样分辨率的 JPEG 即使压得很小，解码后也超过 64 MiB。相机数量、采集分辨率、压缩方式分别作用于不同预算。文字也有两种单位：策略可按字符数限制回答，编码器还按 UTF-8 字节数限制字符串。

[解析阶段](../../../lerobot/src/lerobot/transport/protocol/codec.py#L347) 在解包时已设置字符串、二进制和容器上限，借助 [容器钩子](../../../lerobot/src/lerobot/transport/protocol/codec.py#L290) 累计节点，拒绝重复键与不支持的扩展。随后检查七个必要字段和版本，完整解码时再递归重建数组并核算分配预算。`peek_envelope` 仍要解析有界 MessagePack 结构，节省的是张量和图像的实体化；损坏到连身份都取不出的包无法当作已知旧回复忽略。这里的编解码预算、[FeatureSpec](../../../lerobot/src/lerobot/utils/feature_spec.py#L34) 的字段约束和模型输入约束分别生效。

## 回调为何只入队

`ZenohTransport` 归初始化或 I/O 线程持有。网络回调做有限的长度检查、复制和入队，把模型推理、环境步进、阻塞查询留给各自的工作线程。传输层有两种不同的队列寿命。

**订阅通道。** [`BoundedSubscriber._offer`](../../../lerobot/src/lerobot/transport/zenoh.py#L126) 使用非阻塞 FIFO。队满保留先前接收的内容，丢弃新到内容并增加 `dropped`；超长样本在 [订阅回调](../../../lerobot/src/lerobot/transport/zenoh.py#L349) 增加 `oversized`。这和控制线程覆盖最新观测槽的策略不同。一次推理已经对应特定的请求身份，任意覆盖可能掩盖丢包。远端客户端等回复时 [检查两个计数](../../../lerobot/src/lerobot/remote_inference/client.py#L438)，发现异常即按 `MALFORMED` 处理。

**查询通道。** [`BoundedQueryable`](../../../lerobot/src/lerobot/transport/zenoh.py#L239) 用信号量限制已接收且尚未释放的总请求数。假设容量为 1，I/O 线程已从 FIFO 取出请求 A，并把 A 交给策略线程。即使 FIFO 已空，A 的 `PendingQuery` 仍占一个名额，B 此时到达会被丢弃。只按 FIFO 长度限流会让未回复的查询句柄不断累积。

[`PendingQuery.reply`](../../../lerobot/src/lerobot/transport/zenoh.py#L201) 在锁内取走唯一句柄，然后校验回复大小和服务端本地期限，尝试发送，最后即使发送失败也在 `finally` 释放。显式 `drop()`、后续 `get()` 回收过期项、关闭通道都能释放句柄。`reply()` 返回真表示已在期限内提交回复；确认控制操作是否成功还要由对端验证 `ACK`。已有 [句柄占用案例](../../../lerobot/tests/remote_inference/test_zenoh.py#L53) 和 [回复失败的释放案例](../../../lerobot/tests/remote_inference/test_transport_errors.py#L45) 可用来对照这条路径。

策略服务把限制分散在多个位置。核对一次容量故障时要先定位哪一级已满：

| 位置 | 当前容量与结果 |
|---|---|
| [发现、打开及会话控制查询](../../../lerobot/src/lerobot/remote_inference/server.py#L989) | 各 4 个；超出查询通道容量可能在提交给服务前就丢失 |
| [会话的观测、语言输入](../../../lerobot/src/lerobot/remote_inference/server.py#L870) | 每种订阅队列各 1 条，动作与语言共用一个在途推理名额 |
| [服务端等待回复的列表](../../../lerobot/src/lerobot/remote_inference/server.py#L900) | 达到 16 时，对已能解码的请求可返回 `BUSY` |
| [客户端结果通道](../../../lerobot/src/lerobot/remote_inference/client.py#L327) | 动作、语言分别 4 条，各自检查溢出 |

因此过载既可能表现为显式 `BUSY`，也可能只是客户端等到超时。提高服务端命令队列容量无法补回订阅回调已丢弃的数据。

## 查询期限、拥塞与取消

[`ZenohTransport.query`](../../../lerobot/src/lerobot/transport/zenoh.py#L383) 先等可匹配的查询端，再用同一份剩余时间发布一次查询。目标是所有匹配方，保留各方回复。默认允许 16 条，配置范围为 1 至 128，所有回复合计还受传输层 `max_payload_bytes` 限制。发现流程需要收集多个实例；一般控制操作走 [query_reply](../../../lerobot/src/lerobot/transport/protocol/client.py#L32)，要求恰好一条回复。等待前、匹配期间、发布前与等回复期间都可检查取消条件。

考虑一次 `reset` 已发到服务端，客户端随后停止等待。`QueryCancelled` 只说明本地不再等待；接收方若已入队，仍可执行重置。服务端的查询句柄超时也只会让回复失去发送机会。故而 [[architecture/runtime/remote|远端会话]] 仍需代次、任务版本、控制 ACK 与独占清理来判断状态。对比 [取消后对端继续运行的边界案例](../../../lerobot/tests/remote_inference/test_transport_cancellation.py#L64)。

策略数据使用 [DROP 发布](../../../lerobot/src/lerobot/transport/zenoh.py#L325)，不等待逐条交付确认。`wait_for_subscriber` 证明此时存在匹配声明，之后的某次发布仍可能因拥塞丢失。远端环境则在 [EnvClient._query](../../../lerobot/src/lerobot/env_server/client.py#L280) 选择 `congestion_control="block"`、最多一条回复。一次 `step` 可能已推进环境，盲目重试会多走一步，所以 [操作或结果验证失败](../../../lerobot/src/lerobot/env_server/client.py#L238) 就把会话标成失败，后续须关闭再打开。环境地址使用 `lerobot/env/v1`，结果还要检查 `[num_envs,...]` 观测、每个环境的奖励、终止和截断标记等，见 [环境协议](../../../lerobot/src/lerobot/env_server/protocol.py#L102) 和 [[architecture/runtime/simulation|仿真环境]]。

### 在线通知与关闭的次序

[在线订阅](../../../lerobot/src/lerobot/transport/zenoh.py#L486) 同时请求现存状态和后续变化，默认容量 8。事件丢失意味着本地无法确认在线状态。策略客户端一旦观测到实例消失或事件溢出，就停止信任这个实例；服务端用会话在线信息启动缺席宽限。传输租约何时发现断线、服务端何时释放会话、机器人端何时停止执行是三种独立期限。

[Transport.close](../../../lerobot/src/lerobot/transport/zenoh.py#L503) 依次关闭通道、撤销在线令牌、关闭网络会话。关闭订阅会排空队列，但已阻塞在 `get(None)` 的消费者不会因此自动醒来，所以需要退出的工作循环应使用有界等待。策略服务在 [主循环退出时](../../../lerobot/src/lerobot/remote_inference/server.py#L1020) 先关闭传输，再限时等待模型线程；远端调用是否已经完成要由应用层另行判定。

## 网络拓扑与信任边界

[ZenohConfig](../../../lerobot/src/lerobot/transport/zenoh.py#L49) 要求显式的连接或监听端点，`peer` 用于直接连接，`client` 模式要求连接路由器且不能配置监听。构造时先读取给定配置文件，再写入模式、端点等选项，禁用组播发现、gossip 和共享内存。部署发现通过已经建立的路由查询 `describe`。设备能打开网络连接却找不到服务时，先检查部署名、查询路径、权限与服务端预热进度。

实例与会话 ID 用于关联请求。跨信任边界时还需要认证和授权。仓库提供 [路由器配置](../../../lerobot/examples/remote_inference/zenoh/router.json5#L5)、[机器人端配置](../../../lerobot/examples/remote_inference/zenoh/robot.json5#L1) 和 [策略端配置](../../../lerobot/examples/remote_inference/zenoh/server.json5#L1)：使用双向 TLS、默认拒绝和按角色分配的路径权限。示例 ACL 的部署名是 `manipulation`，改名时须同步调整控制、数据和在线事件路径。只开放 `obs` 与 `act` 可能连准入和在线确认都无法完成。

## 另一条传输路径：强化学习的字节分片

[生成的服务注册表](../../../lerobot/src/lerobot/transport/services_pb2_grpc.py#L92)明确了四种调用的请求和响应形态。`Ready` 是单次请求、单次回复；`StreamParameters` 是一次请求、持续接收；另外两条上传流是连续提交、流结束后统一回复。因此单次握手完成后仍需三条独立的长期调用。能同时服务多少个采集端，还要查看 [[architecture/training/reinforcement|训练端的工作线程数]]。

[`services.proto`](../../../lerobot/src/lerobot/transport/services.proto#L26) 声明 `LearnerService`。Actor 调 `Ready`，通过 `StreamParameters` 接收参数流，通过 `SendTransitions` 和 `SendInteractions` 上传两种流。[LearnerService 实现](../../../lerobot/src/lerobot/rl/learner_service.py#L69) 按发送间隔从参数队列取最新内容；接收侧分别写转移与交互队列。策略服务的 `Envelope`、动作代次和前缀协议不参与这条路径。

[分片工具](../../../lerobot/src/lerobot/transport/utils.py#L38) 设发送分片为 2 MiB，默认单消息收发上限为 4 MiB。5 MiB 数据分为 2、2、1 MiB，对应 `BEGIN → MIDDLE → END`；恰好 2 MiB 时只有 `END`，因为发送端先判断当前片是否已覆盖结尾。空缓冲不产生分片。接收器遇 `BEGIN` 清空已有内容，遇 `MIDDLE` 追加，遇 `END` 才向队列提交或直接返回；流结束前没有 `END` 的半段内容不会交付。分片结构只有状态与字节，重组依赖同一流内的顺序。

[参数和转移](../../../lerobot/src/lerobot/transport/utils.py#L117) 走张量序列化和 `weights_only=True` 加载；交互消息则经 [Actor](../../../lerobot/src/lerobot/rl/actor.py#L403) 序列化为 Python 对象，在 [Learner](../../../lerobot/src/lerobot/rl/learner.py#L942) 通过 `pickle` 还原。当前 [客户端通道](../../../lerobot/src/lerobot/rl/actor.py#L474) 与 [服务监听](../../../lerobot/src/lerobot/rl/learner.py#L535) 使用未认证连接。该路径应隔离在可信参与方之间，避免向不可信输入开放对象反序列化。策略服务示例的路由器权限只覆盖它自己的 Zenoh 路径。有关训练进程和回放队列的关系，见 [[architecture/training/reinforcement|强化学习架构]]。
