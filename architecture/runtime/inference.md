# 推理引擎：单步调用、动作块调度与状态管理

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/runtime/index|仿真与部署卷]] · [[architecture/runtime/rollout|上一章：机器人部署]] · [[architecture/runtime/remote|下一章：远端策略]]

LeRobot 0.7.2 的推理引擎位于机器人控制循环与策略之间，控制线程通过 `InferenceEngine.get_action()` 取得下一步动作，并负责向机器人下发命令。同步引擎每次调用 `select_action`，由策略管理动作队列；异步引擎根据一份当前观测预测整个动作块，由机器人端的 `ChunkRuntime` 决定何时请求下一块、哪些动作仍可执行。控制会话的组织与跨进程的契约协商分别见 [[architecture/runtime/rollout|部署策略与生命周期]] 和 [[architecture/runtime/remote|远端推理]]。

## 1. 推理后端与执行模式

推理后端 `inference.type` 决定策略由哪个进程持有、在哪个线程调用。动作块的执行模式 `ExecutionMode` 则规定新一轮预测如何使用上一块尚未执行的动作。例如，本地 `rtc` 后端既能按队列顺序追加普通动作块，也能在启用 RTC 后将剩余动作作为下一轮预测的前缀（[factory.py#L72](../../../lerobot/src/lerobot/inference/factory.py#L72)，[chunk.py#L21](../../../lerobot/src/lerobot/policies/chunk.py#L21)）。

| 后端配置 `inference.type` | 策略调用方 | 控制目标的生成与排队方式 |
|---|---|---|
| `sync` | 控制线程中的 `SyncInferenceEngine` | `select_action` 返回一个动作，可使用策略私有队列、观测历史或时间集成逻辑 |
| `rtc`，`rtc.enabled=false` | `RTCInferenceEngine` 的本地工作线程 | `chunk` 仅将策略声明的执行片段追加到队尾，按顺序执行 |
| `rtc`，`rtc.enabled=true` | 同一本地工作线程 | `rtc_guided` 或 `rtc_trained` 接收动作前缀与推理延迟，保留完整预测长度 |
| `remote` | 机器人端工作线程发起请求，服务端在独占会话内调用策略 | 从服务端开放的 `chunk`、`rtc_guided`、`rtc_trained` 模式中选择，由机器人端管理动作队列 |

本地装配入口 `create_inference_engine` 只构造同步引擎和本地 RTC 引擎。远端部署须先取得服务端的能力声明与特征规格，建立独占会话，再由远端执行上下文构造引擎。即使服务端与机器人端运行在同一台主机上，观测与动作块仍经会话和传输层往返（[factory.py#L192](../../../lerobot/src/lerobot/inference/factory.py#L192)，[context.py#L769](../../../lerobot/src/lerobot/rollout/context.py#L769)）。

```mermaid
flowchart LR
    C[控制线程] -->|按需传帧| S[同步引擎]
    S -->|select_action| P[本地策略及私有队列]
    P -->|一个动作| C
    C -->|notify_observation| W[本地或远端工作线程]
    W -->|预约| R[ChunkRuntime]
    W --> L[本地策略]
    W --> D[远端 PolicyRunner]
    L --> F[predict_chunk]
    D --> F
    F -->|ActionChunk 经所在后端返回| R
    R -->|pop 一个端点| C
```

两条异步路径共用 `predict_chunk` 的预测逻辑和张量校验，各进程分别管理本地锁与请求状态。远端部署时，机器人端工作线程负责网络收发，服务端的 `PolicyRunner` 每次处理一笔预测请求。动作块返回后，由机器人端的 `ChunkRuntime` 维护执行进度，控制线程按需从队列取出下一个插值端点。

## 2. 同步推理与相对动作锚点

同步引擎在控制线程内完成从观测到单步动作的转换。`SyncInferenceEngine.get_action` 收到空帧时返回 `None`；有观测时先对帧的外层字典做浅复制，读取当前任务并清除已读取的任务变更标志。随后，策略的 `select_action` 根据自身状态决定是执行一次网络前向计算，还是直接取出上次预测的动作（[sync.py#L94](../../../lerobot/src/lerobot/inference/sync.py#L94)）。

| 阶段 | 调用与状态变化 |
|---|---|
| 任务切换 | `policy.drop_queued_actions()` 丢弃旧指令下尚未执行的动作，`postprocessor.reset()` 重置后处理器。完整 `reset()` 还会重置策略与前处理器 |
| 观测准备 | `prepare_observation_for_inference` 按目标设备准备观测，补充任务与机器人信息，再由前处理器构造模型输入 |
| 获取动作 | 同步引擎调用策略的 `select_action` 取得一个动作。启用延迟诊断时，仅在调用前 `count_queued_actions()==0` 的情况下计时 |
| 结果封装 | `policy_output_to_transition` 接受单独的张量或带附加预测的 `PolicyOutput`。只有动作经过后处理、去除批次维并移至 CPU；附加预测随动作在同一份 transition 中返回 |

相对动作的参考姿态必须与生成动作块时的观测一致。例如，策略一次预测四个相对目标，随后的三帧虽然提供了新观测，队列中的目标仍以第一帧为参考。若逐帧更新参考姿态，同一块内的绝对目标就会随机器人移动而偏移。`bind_relative_anchor` 将策略的队列计数绑定到相对动作处理步骤，使同一块内的四个目标共用一个锚点（[relative_action_processor.py#L243](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L243)）。

> [!WARNING] 私有动作队列的计数与清理
> 策略基类通过 `_action_queue_attrs` 查找队列。对于字典形式的队列，切换任务时只清空 `ACTION`，保留观测历史。新增私有队列须同时纳入计数与丢弃操作，否则旧任务的动作可能继续执行，处理器更新锚点的时机和延迟统计的采样范围也会出错（[pretrained.py#L379](../../../lerobot/src/lerobot/policies/pretrained.py#L379)）。

## 3. 异步推理的动作块契约

异步引擎直接调用整块预测接口，策略通过 `ChunkPolicySpec` 声明每次预测的行数 $P$ 和普通模式下实际选用的行数 $E$，两者满足 $0<E\le P$。契约还列出可用的执行模式、训练时的最大延迟，以及两项独立的状态约束：`current_observation_only` 描述预测所需的观测范围，`retains_session_state` 描述是否跨调用保留会话状态（[chunk.py#L30](../../../lerobot/src/lerobot/policies/chunk.py#L30)）。

本地控制线程将观测深拷贝连同采集时刻写入同一个槽位，工作线程每次只读取最新一帧。模型推理期间，新帧可能覆盖尚未读取的中间帧，因此工作线程无法保证按控制频率取得完整的观测历史。`current_observation_only=True` 表示预测只需当前帧的观测，处理器仍可保留相对动作锚点等会话状态（[rtc.py#L380](../../../lerobot/src/lerobot/inference/rtc.py#L380)）。

默认实现分别从 `chunk_size` 和 `n_action_steps` 取得预测长度与普通执行长度，要求 `n_obs_steps=1`，观测、图像和状态的时间索引若存在则只能为 `[0]`。时间集成以及必须按控制频率采样的视觉记忆或本体记忆均不符合这一契约。各策略可根据部署时实际使用的输入与返回值重写声明（[pretrained.py#L442](../../../lerobot/src/lerobot/policies/pretrained.py#L442)）。

| 策略 | 部署时的输入依赖与长度声明 | 源码 |
|---|---|---|
| VLA-JEPA | 未来帧用作训练目标，部署时根据当前帧预测 | [modeling_vla_jepa.py#L418](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L418) |
| LaWAM | 同样只在训练时使用未来帧作为目标，部署时从当前帧预测，以 `action_horizon` 声明 $P$ | [modeling_lawam.py#L223](../../../lerobot/src/lerobot/policies/lawam/modeling_lawam.py#L223) |
| MolmoAct2 | 包装器已将返回值裁至 `n_action_steps`，故 $P$ 取该长度；仅为连续动作声明 RTC 支持 | [modeling_molmoact2.py#L635](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L635) |
| GR00T | 结合原生模型的预测长度与包装器的裁剪规则，推导预测长度和普通执行长度 | [modeling_groot.py#L312](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L312) |
| Praxis | 下一次预测依赖已经执行的动作块，显式声明 `current_observation_only=False` | [modeling_praxis.py#L868](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L868) |

> [!NOTE] RTC 能力声明与参数校验
> `supports_rtc()` 默认关闭。策略显式支持 RTC 后增加 `RTC_GUIDED`，仅当训练最大延迟为正时再增加 `RTC_TRAINED`。本地引擎还会尝试将 `inference_delay` 和 `prev_chunk_left_over` 绑定到方法签名。接受 `**kwargs` 可通过参数绑定，延迟与前缀对预测的约束仍须由模型实现（[rtc.py#L86](../../../lerobot/src/lerobot/inference/rtc.py#L86)）。

> [!WARNING] 单步调用与整块预测的输入差异
> 同一检查点能同步执行却被异步引擎拒绝时，应先核查 `select_action` 是否逐帧更新历史，或为 `predict_action_chunk` 准备了额外输入。例如，本地异步引擎与默认服务端 `PolicyRunner` 均拒绝 Praxis 的声明。接入该策略须提供实际执行历史，直接重放上次预测的整块动作会混入从未下发的行（[rtc.py#L72](../../../lerobot/src/lerobot/inference/rtc.py#L72)，[policy_runner.py#L89](../../../lerobot/src/lerobot/inference/policy_runner.py#L89)）。

## 4. 从观测快照到动作块

### 4.1 观测来源与输入批次

以相机图像为 `480×640×3`、状态与动作均为 6 维的机器人为例，设策略声明 $P=16,E=6$，即每次预测 16 行，普通模式只取前 6 行。模型每行输出 8 列，其中末两列为填充。无论最终返回多少行，运行时都需要依据观测的采集时刻、任务版本和请求来源，判断返回的动作块是否仍可用于当前会话（[contracts.py#L84](../../../lerobot/src/lerobot/inference/contracts.py#L84)）。

| 数据结构 | 持有的数据 | 生命周期与用途 |
|---|---|---|
| `ObservationSnapshot` | 观测数组、采集时间、任务文本与版本、观测 ID，以及可选的动作游标和执行代次 | 将各数组复制到自有的连续只读缓冲区。即使相机驱动复用原内存，后台编码仍读取采集时的内容 |
| `ActionProvenance` | 结果对应的观测与任务来源，以及请求、会话、实例和工件的标识 | 随结果返回，供运行时核查来源并跟踪各行动作所属的任务 |
| `ActionChunk` | 动作、执行长度、来源与可选诊断信息 | 作为一次预测的返回单元，由运行时决定是否接收并合入队列 |

本地 RTC 工作线程取出最新观测后，先用 `build_dataset_frame` 按 `dataset_features` 规定的分量顺序排列状态，再准备输入批次。远端服务则依据 `FeatureSpec` 解释每个字段的 `kind`、形状、数据类型、语义与分量名。`rgb` 要求 HWC 布局、三通道和 `uint8` 类型；一维向量的分量名须唯一，数量须与向量长度一致（[rtc.py#L571](../../../lerobot/src/lerobot/inference/rtc.py#L571)，[feature_spec.py#L24](../../../lerobot/src/lerobot/utils/feature_spec.py#L24)）。

服务端的 `PolicyRunner._batch` 先核查实际字段集合、形状、数据类型与浮点值的有限性，再按字段种类组批。示例中的 RGB 图像转为 `[1,3,480,640]` 的 `float32` 张量，像素值除以 255；状态向量扩展为 `[1,6]`，任务文本封装成单元素列表。普通张量即使同为三维，也保留原有维度顺序（[policy_runner.py#L199](../../../lerobot/src/lerobot/inference/policy_runner.py#L199)）。

### 4.2 前后处理器的状态归属

服务端 `PolicyRunner` 将策略与一对规范的前后处理器绑定，要求 `action` 为符合检查点规格的 `float32` 向量。整块预测由外部运行时管理进度，因此装配时会解除相对动作处理步骤与同步策略私有队列的绑定。负责还原绝对动作的后处理步骤须引用这对处理器中实际缓存参考姿态的相对动作步骤（[policy_runner.py#L127](../../../lerobot/src/lerobot/inference/policy_runner.py#L127)）。

> [!WARNING] 分量顺序与重复改名
> 若检查点明确给出关节名，动作分量须与检查点中的排列顺序一致。状态与动作的分量名集合相同而顺序不同时，服务端也会拒绝装配。由于观测进入前处理器时已映射为规范键，非空 `rename_map` 会导致二次改名，因而直接报错。

> [!WARNING] 并发调用对参考姿态的覆盖
> 若甲帧的前处理缓存肩角 10°，乙帧在甲帧后处理前将其改为 20°，甲帧预测的相对偏移 2° 就会被还原为 22°，而正确目标应为 12°。`eval()` 只改变模型运行模式。独占会话、串行模型调用和独立的语言前处理器分别隔离跨会话、跨帧及语言查询引起的状态写入。

### 4.3 模型坐标与规范坐标

共享预测入口 `predict_chunk` 接收预处理后的批次。普通模式直接调用 `predict_action_chunk(prepared)`；RTC 模式先校验并重建模型坐标下的动作前缀，再将前缀和推理延迟一并传给策略。`rtc_guided` 的执行上下文允许模型内部启用梯度，以计算引导所需的速度修正（[prediction.py#L132](../../../lerobot/src/lerobot/inference/prediction.py#L132)，详见 [[algorithms/control/rtc|RTC 的速度修正]]）。

| 处理阶段 | 示例形状 | 张量约束与用途 |
|---|---|---|
| 策略返回的动作 | `[1,16,8]` | 批大小为 1，恰好 $P$ 行，动作维度为正，所有元素均为有限浮点数；首次返回确定模型动作维度，后续保持一致 |
| `original = predicted.detach().clone()` | `[1,16,8]` | 后处理可能原地改写输入，预先复制一份模型坐标下的动作 |
| `postprocessor(predicted)` | `[1,16,6]` | 裁去末两列填充，校验批大小、时间长度与规范动作维度，再检查浮点类型和数值有限性 |
| 普通 `ChunkPrediction` | 模型 `[6,8]`，规范 `[6,6]` | 去除批次维，沿时间维保留前 $E$ 行；远端普通响应只返回规范动作 |
| 绝对动作 RTC | 模型 `[16,8]`，规范 `[16,6]` | 两种坐标均保留全部 $P$ 行，下一次预测仍可使用模型坐标下的 8 列动作 |

> [!WARNING] 时间裁剪与相对动作的维度限制
> 普通模式须在后处理之后裁剪时间维，否则后处理器可能得不到完整的预测序列。示例中的绝对动作可以裁去填充列，但通用相对 RTC 会因 `8≠6` 拒绝该配置：从 6 列绝对目标重建 8 列相对模型值还需要额外映射。普通绝对动作的裁剪可参照 Evo1 示例（[prediction.py#L170](../../../lerobot/src/lerobot/inference/prediction.py#L170)，[test_policy_contracts.py#L54](../../../lerobot/tests/inference/test_policy_contracts.py#L54)）。

服务端将规范动作和 RTC 所需的模型动作移至 CPU，统一转为 `float32`，并分别记录预处理、策略推理和后处理的耗时。能力声明中的普通执行长度只适用于普通模式，返回块中的 `execution_steps` 则取 `len(canonical)`，记录本次实际返回的规范动作行数。在本例中，该字段在普通模式下为 6，在 RTC 模式下为 16（[policy_runner.py#L255](../../../lerobot/src/lerobot/inference/policy_runner.py#L255)）。

> [!NOTE] 附加预测的交付时机
> 共享预测层提取 `prediction`，本地 RTC 将其写入 `ActionChunk`。运行时接受动作块后，才将最新的附加预测存入独立槽位，供下一次成功出队时取走一次；每行动作的来源则随队列保存。默认服务端只封装动作、来源与耗时，扩展相机预测可视化时须分别核查本地与远端的返回内容（[rtc.py#L364](../../../lerobot/src/lerobot/inference/rtc.py#L364)）。

## 5. 后台线程的生命周期与语言请求

### 5.1 启动、预热与停止

本地异步引擎通过 `RTCInferenceEngine.start()` 创建后台线程，随后由 `resume()` 激活运行时。交互式会话的各段共用同一线程，段间依次暂停、重置和恢复。`stop()` 设置退出事件并撤销执行权，最多等待线程 3 秒，届时线程仍存活则记录警告。每个引擎实例只能启动一次（[rtc.py#L261](../../../lerobot/src/lerobot/inference/rtc.py#L261)，详见 [[architecture/runtime/rollout|控制会话]]）。

同时启用编译与 RTC 时，本地引擎至少预热三次，分别覆盖无前缀、有前缀且延迟为零、有前缀且延迟为正的调用。预热结果只供下一次预热使用，跳过正式的动作合并。预热完成后，工作线程重置策略及动作处理器，将请求时限从启动预算切换到正常预算，最后设置 `ready`（[rtc.py#L155](../../../lerobot/src/lerobot/inference/rtc.py#L155)，[rtc.py#L625](../../../lerobot/src/lerobot/inference/rtc.py#L625)）。

### 5.2 查询调度与子任务更新

控制线程在每个周期末调用基类的 `pump_query`，推进自动规划，将待处理请求转给持有策略的线程，并向调用方返回已完成的回答。`VQA` 的回答供操作者读取，`NEXT_SUBTASK` 的回复则可改写当前动作指令。内置通道同时只容纳一个待处理或执行中的请求，积压回答达到 16 条时拒绝新请求（[base.py#L450](../../../lerobot/src/lerobot/inference/base.py#L450)）。

同步引擎在控制线程内处理查询，生成长文本所用的时间计入当前控制周期。本地 RTC 处理查询要求机器人支持保持：电机线程先确认保持，工作线程再读取新观测，使用独立的语言前处理器调用模型。解除等待时，引擎清空查询所用的观测，下一次动作预测重新取帧（[rtc.py#L464](../../../lerobot/src/lerobot/inference/rtc.py#L464)）。

自动规划为每个目标维护独立的代次，以判断返回的子任务是否仍适用于当前目标。只有在规划间隔已过且机器人实际下发过动作后，下一轮规划才会启动，从而避免在机器人尚未动作时反复改写指令。外接规划器有独立的工作线程，首条指令到达前暂停动作后端，收到指令后由控制线程恢复执行（[base.py#L326](../../../lerobot/src/lerobot/inference/base.py#L326)）。

> [!WARNING] 查询锁与任务锁的获取顺序
> 工作线程完成生成后，先在查询锁内核查目标代次并应用仍然有效的子任务，在此期间按需取得任务锁。若其他路径先持有任务锁再请求查询锁，两个线程可能互相等待。修改调度逻辑时，应同时核查模型调用所属的线程与回复改写当前任务的条件（[base.py#L604](../../../lerobot/src/lerobot/inference/base.py#L604)）。

## 6. 动作失效、保持与故障排查

### 6.1 暂停与重置期间的并发控制

控制线程发出暂停或重置请求时，工作线程可能刚取出旧观测，也可能已将请求发给模型。若只清空动作队列，迟到的预测结果仍可能重新入队，插值器也可能保留根据旧端点生成的中间目标。因此，运行时分别在预约请求、接受结果和下发命令三个阶段核查执行条件。

| 并发阶段 | 状态所有者与失效处理 | 生效条件 | 源码 |
|---|---|---|---|
| 已取观测，尚未预约 | 工作线程随观测保存 `_reset_epoch`，释放锁后组帧；控制线程的 `pause()` 和 `reset()` 均清空观测并改变代次 | 工作线程重新取锁后，只有 `_reset_epoch` 仍一致且 `_reset_pending` 未置位时才可预约 | [rtc.py#L291](../../../lerobot/src/lerobot/inference/rtc.py#L291) |
| 预测请求在途 | `ChunkRuntime.invalidate()` 推进执行代次，清空未来动作队列、当前端点、附加预测与在途请求引用 | 模型或网络仍可能返回；`accept` 要求 `pending` 为同一对象，执行代次与任务版本也须一致 | [execution.py#L434](../../../lerobot/src/lerobot/inference/execution.py#L434) |
| 动作已进入插值器 | 控制线程通过 `dispatch_permitted` 在拉取前、拉取后和实际发送前检查许可；许可被拒时清空插值状态、执行本地保持并确认等待 | 仅在 `send()` 成功后调用 `record_dispatch()` | [dispatch.py#L48](../../../lerobot/src/lerobot/inference/dispatch.py#L48) |

> [!NOTE] 模型状态的重置时机
> 控制线程可以立即撤销旧动作的执行权，但前向计算可能仍在使用策略与处理器。对于这两类对象，`reset()` 只登记重置请求，由持有策略的工作线程执行 `policy.reset()` 并清理处理器，避免控制线程在前向计算期间并发改写状态（[rtc.py#L523](../../../lerobot/src/lerobot/inference/rtc.py#L523)）。

### 6.2 任务切换与录制标签

任务版本用于区分文本相同的不同指令。例如，任务从 A 切到 B 再切回 A，两次 A 的文本相同，版本却不同。只有当旧任务请求仍在途中、后端已激活且就绪、机器人支持保持时，本地异步引擎的 `set_task` 才请求计划内保持。其余情况下，已经排队的旧动作仍可能继续执行（[rtc.py#L309](../../../lerobot/src/lerobot/inference/rtc.py#L309)）。

录制时应按实际出队动作的来源读取 `dispatched_task`。例如，操作者已将指令改为 B，而队列中仍有按 A 生成的动作，此时直接使用输入框中的文本会将旧轨迹标为 B。排查标签错位时，应对照任务版本、动作出队时的来源和实际下发记录，确定新指令从哪一步开始生效。

### 6.3 就绪状态、等待时限与故障锁定

控制线程须分别检查 `ready`、`failed` 和 `dispatch_allowed()`。预热完成时动作队列仍可能为空，因此遇到引擎已就绪却没有动作下发的情况，应先检查首个正式动作块是否已被接受，再核查队列余量、保持状态与发送许可。各阶段的本地默认时限如下：

| 计时项目 | 本地默认时限 | 适用阶段 |
|---|---:|---|
| 启动 | 120 秒 | 启动与预热期间的请求 |
| 动作请求 | 10 秒 | 正常运行时的一次动作预测 |
| 观测年龄 | 5 秒 | 从采集时刻起计算的观测有效期 |
| 语言请求 | 120 秒 | 等待语言生成结果 |
| 动作耗尽宽限 | 1 秒 | 已排动作耗尽后等待新动作块 |

机器人缺少保持能力时，本地引擎将动作耗尽宽限设为零，仍可执行普通动作推理。支持保持时，`HoldState` 从首次请求保持的时刻开始计时，每个周期重复请求都不会延长时限。由指令等待转为语言等待时，可沿用原有的保持确认和计时起点（[rtc.py#L183](../../../lerobot/src/lerobot/inference/rtc.py#L183)，[execution.py#L78](../../../lerobot/src/lerobot/inference/execution.py#L78)）。

缓冲区耗尽后，运行时可在宽限期内等待新块并恢复执行；若模型抛出异常或触发超时，运行时会锁定故障，后续调用 `activate()` 无法清除（[execution.py#L329](../../../lerobot/src/lerobot/inference/execution.py#L329)）。排查时应先确定等待从何时开始、适用哪一项时限，再核查故障是否已锁定。缓冲区耗尽后的恢复条件与延迟推导详见 [[algorithms/control/scheduling|动作调度]]。
