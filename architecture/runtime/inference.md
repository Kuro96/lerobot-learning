# 推理引擎：从单步调用到动作块契约
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/runtime/remote|下一章：远端策略]]

同一份检查点在同步执行时表现正常，换成后台推理却被拒绝，首先要查策略把什么准备工作放在了 `select_action`。同步引擎每次向策略要一个可执行动作；后台引擎根据**一份当前观测**向策略要整段预测，自己决定什么时候再请求、哪些行还来得及执行。依赖每一帧历史观测的策略，换掉调用方式就可能改变模型输入。

这里追踪一次动作从 `InferenceEngine` 进入模型再回到控制线程的过程。如何组织一次机器人会话见 [[architecture/runtime/rollout|部署策略与生命周期]]；跨进程的契约协商见 [[architecture/runtime/remote|远端推理]]。

## 先分清后端和执行模式

[引擎配置](../../../lerobot/src/lerobot/inference/factory.py#L72) 选择谁持有策略以及调用发生在哪里。[ExecutionMode](../../../lerobot/src/lerobot/policies/chunk.py#L21) 描述一次**整块预测**要怎样使用旧动作。两组配置取值存在交叉。

| `inference.type` | 谁调用策略 | 如何取得控制目标 |
|---|---|---|
| `sync` | 控制线程，`SyncInferenceEngine` | `select_action`，可用策略自己的队列、历史或集成逻辑 |
| `rtc`，`rtc.enabled=false` | 本地工作线程，`RTCInferenceEngine` | `chunk`，预测后只播放声明的执行切片，按队列追加 |
| `rtc`，`rtc.enabled=true` | 同一工作线程 | `rtc_guided` 或 `rtc_trained`，传前缀和延迟，保留完整预测长度 |
| `remote` | 独占会话中的服务端策略；机器人端工作线程发请求 | 在服务端开放的模式中选择 `chunk`、`rtc_guided` 或 `rtc_trained`，由机器人端排队 |

`create_inference_engine` [只构造本地两种引擎](../../../lerobot/src/lerobot/inference/factory.py#L192)。远端要先得到部署能力、特征和会话，[单独的上下文构造函数](../../../lerobot/src/lerobot/rollout/context.py#L769) 才能造出引擎。把服务端放在同一台主机上仍然经过会话和传输。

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

图中两条异步路径共用 `predict_chunk` 的算法和张量检验。网络请求、局部锁和 `ChunkRuntime` 属于各自的执行进程；服务端 `PolicyRunner` 负责算一次，不决定机器人何时弹出下一行。

## 同步路径：策略拥有播放进度

[SyncInferenceEngine.get_action](../../../lerobot/src/lerobot/inference/sync.py#L94) 收到空帧就返回 `None`。有帧时复制外层字典，取当前任务并消费“任务已变更”标记，依次执行：

1. 若任务变更，调用 `policy.drop_queued_actions()` 和 `postprocessor.reset()`。旧指令预生成的动作不再被后续 `select_action` 取出。完整 `reset()` 还会重置策略和前处理器。
2. `prepare_observation_for_inference` 加上设备、任务、机器人信息；前处理器准备模型输入。`select_action` 可真正运行一次网络，也可消耗上次已生成的动作。开启延迟诊断时，只有调用前 `count_queued_actions()==0` 的路径参与计时。
3. `policy_output_to_transition` 统一处理单独张量与带附加预测的 `PolicyOutput`。只有动作经过后处理，去掉批次维并移到 CPU；若存在附加预测，将它与动作放回同一次返回的 transition。

这条路径对相对动作有一项隐含依赖。假设一次预测四个相对目标，后面三帧虽然更新了观测，却仍在播放第一次预测的结果。若每帧都换参照姿态，四个目标的绝对位置会随机器人移动。[`bind_relative_anchor`](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L243) 把策略队列计数绑定给相对动作步骤，让同一块使用同一锚点。[策略基类](../../../lerobot/src/lerobot/policies/pretrained.py#L379) 按 `_action_queue_attrs` 寻找队列；若队列是字典，只清 `ACTION`，保留观测历史。引入新私有队列时，须让计数与丢弃操作都能找到它，否则任务切换、重锚和延迟统计会同时出错。

## 异步准入：谁承诺能直接预测整块

[`ChunkPolicySpec`](../../../lerobot/src/lerobot/policies/chunk.py#L30) 是模型作者对调用者的承诺：预测 $P$ 行，普通执行 $E$ 行，满足 $0<E\le P$；另外声明执行模式、是否只依赖当前观测、是否保留会话状态以及训练最大延迟。`current_observation_only=True` 允许处理器保有锚点等会话状态。它约束的是下一次预测需要哪些观测，和 `retains_session_state` 回答的问题不同。

[默认实现](../../../lerobot/src/lerobot/policies/pretrained.py#L442) 使用 `chunk_size` 和 `n_action_steps`。它要求 `n_obs_steps=1`，观测、图像和状态的时间索引若存在只能是 `[0]`；拒绝时间集成以及须按控制频率采样的视觉或本体记忆。`supports_rtc()` 默认关闭；策略显式支持后增加 `RTC_GUIDED`，训练最大延迟为正才额外声明 `RTC_TRAINED`。本地还会 [试绑定参数签名](../../../lerobot/src/lerobot/inference/rtc.py#L86)，核对 `inference_delay` 和 `prev_chunk_left_over`。接受 `**kwargs` 只能解决调用形状，具体约束如何生效仍由模型实现。

几种重写说明为什么工厂应读声明：

- [VLA-JEPA](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L418) 和 [LaWAM](../../../lerobot/src/lerobot/policies/lawam/modeling_lawam.py#L223) 训练时用未来帧做目标，部署从当前帧预测；后者还用 `action_horizon` 声明 $P$。
- [MolmoAct2](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L635) 的包装器已把直接返回值裁到 `n_action_steps`，因此 $P$ 取这个长度。它只为连续动作声明 RTC。[GR00T](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L312) 则从原生模型长度和包装器裁剪规则推导两种长度。
- [Praxis](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L868) 显式声明 `current_observation_only=False`。已执行块是下一次预测的条件，单看 `predict_action_chunk` 的方法名会漏掉这个反馈。当前 [本地异步准入](../../../lerobot/src/lerobot/inference/rtc.py#L72) 和 [默认服务端 runner](../../../lerobot/src/lerobot/inference/policy_runner.py#L89) 均拒绝这一声明。要支持它，需要提供实际执行历史，任意重放模型上次输出会混入未曾下发的行。

## 从一帧到两种动作坐标

以一份示例契约说明：相机 `480×640×3`，6 维状态与动作，模型内部输出 8 列，$P=16,E=6$。最后两列为模型填充，后处理器负责裁掉。先走普通模式，再看 RTC 有何不同。

### 1. 固定观测的内容和来源

[ObservationSnapshot](../../../lerobot/src/lerobot/inference/contracts.py#L84) 把各数组复制为连续、只读的自有缓冲区，连同采集时间、任务文本、版本、观测 ID 和可选的动作游标、执行代次保存。相机驱动即使复用了下一帧的内存，后台编码看到的仍是这份快照。`ActionProvenance` 保留结果对应的来源，包括请求、会话、实例和工件身份。`ActionChunk` 在这份来源之外携带动作、执行长度与可选诊断。

服务端 [FeatureSpec](../../../lerobot/src/lerobot/utils/feature_spec.py#L24) 明确 `kind`、形状、dtype、语义和分量名。`rgb` 要求 HWC、三通道、`uint8`；一维向量的名字要唯一且与长度一致。[PolicyRunner._batch](../../../lerobot/src/lerobot/inference/policy_runner.py#L199) 检查实际字段集合、形状、dtype 与浮点有限性，把相机转到 `[1,3,480,640]`、`float32`、除以 255，状态成为 `[1,6]`。普通张量即使是三维也按原布局保留。任务打包成单元素列表。

本地 RTC 则由控制线程 [发布带采集时刻的深拷贝](../../../lerobot/src/lerobot/inference/rtc.py#L380)，工作线程读最新值，通过 `build_dataset_frame` 按 `dataset_features` 排列状态，再 [准备批次](../../../lerobot/src/lerobot/inference/rtc.py#L571)。这是一个最新观测槽，慢模型期间的中间帧可以被覆盖。需要每帧历史的策略正是在这里失去了采样保证。

### 2. 明确处理器对的所有权

远端 runner 绑定策略和一对规范处理器，检查 `action` 是与检查点一致的 `float32` 向量。若有明确关节名称，分量顺序必须一致；状态和动作同名集合却排列不同也会拒绝。预处理端已拿到映射后的规范键，因此非空 `rename_map` 会造成二次改名，直接报错。绝对动作后处理步骤必须引用这对处理器中实际缓存状态的相对步骤；runner 还会解绑同步策略的私有队列。见 [构造与校验](../../../lerobot/src/lerobot/inference/policy_runner.py#L127)。

同一处理器对象不能同时随意服务两个会话。举例说，甲帧预处理缓存肩角 10°，乙帧预处理改成 20°，甲帧的相对输出 2° 经后处理就会得到 22°。独占会话、串行模型调用、语言处理器隔离分别防止不同来源的这种覆盖。模型的 `eval()` 只改变模型运行模式，无法保护这些可变对象。

### 3. 在共享边界验证完整输出

[predict_chunk](../../../lerobot/src/lerobot/inference/prediction.py#L132) 接受预处理后的批次。普通模式直接 `predict_action_chunk(prepared)`；RTC 先验证并重建模型坐标的前缀，调用时另带延迟与前缀。guided 的上下文允许内部开启梯度，原因见 [[algorithms/control/rtc|RTC 的速度修正]]。

| 位置 | 示例形状 | 约束 |
|---|---|---|
| 策略返回的动作 | `[1,16,8]` | 单批次，恰好 $P$ 行，正宽度、浮点、有限；首笔确定模型宽度，后续保持一致 |
| `original = predicted.detach().clone()` | `[1,16,8]` | 后处理可能原地改写输入，先保留模型坐标 |
| `postprocessor(predicted)` | `[1,16,6]` | 批次、时间长度与规范宽度都要匹配，再检浮点与有限值 |
| 普通 `ChunkPrediction` | 模型 `[6,8]`，规范 `[6,6]` | 去掉批次维，按 $E$ 裁剪；远端普通响应只带规范动作 |
| 绝对动作 RTC | 模型 `[16,8]`，规范 `[16,6]` | 保留全部 $P$ 行，下一次仍能使用模型的 8 列 |

如果把裁剪提前到 `postprocessor` 之前，后处理器可能收不到它所需的完整时间维。若在本例启用通用相对 RTC，`8≠6` 会在 [宽度检查](../../../lerobot/src/lerobot/inference/prediction.py#L170) 被拒绝：从当前 6 列绝对目标重建 8 列相对模型值需要额外映射。普通绝对动作裁剪可对照 [现有 Evo1 边界案例](../../../lerobot/tests/inference/test_policy_contracts.py#L54)。

[服务端封装](../../../lerobot/src/lerobot/inference/policy_runner.py#L255) 将规范动作和 RTC 所需模型动作转成 CPU `float32`，用 `len(canonical)` 填 `execution_steps`，并分列三个阶段耗时。这里的 `execution_steps` 是**这次返回了多少行**，RTC 时可为 16，和能力声明中的普通播放长度 6 用途不同。

附加预测也有独立生命周期。共享层提取 `prediction`，本地 RTC 将它放入 `ActionChunk`，运行时只在接受块后保存，[下一次成功出队取走一次](../../../lerobot/src/lerobot/inference/rtc.py#L364)。这是最新结果的单独槽位，逐行动作来源则存在队列中。当前默认服务端 runner 构造返回块时只装动作、来源与耗时。扩展相机预测可视化时，应分别核对这两条返回路径。

## 后台线程怎样跨过暂停与重置

`RTCInferenceEngine.start()` 创建一次后台线程，`resume()` 才激活运行时。`stop()` 设置退出事件、撤销执行权，最多等待线程 3 秒；仍存活时记录警告。实例 [禁止再次启动](../../../lerobot/src/lerobot/inference/rtc.py#L261)。交互式多段运行复用的是暂停、重置、恢复，详见 [[architecture/runtime/rollout|控制会话]]。

最危险的竞争出现在工作线程刚取走旧观测，控制线程就执行 reset。实现分三段防止旧动作重新进入队列：

1. **尚未预约。** 工作线程连同观测保存 `_reset_epoch`，释放锁构造帧；预约前重新取锁核对 epoch 和 `_reset_pending`。[pause 与 reset](../../../lerobot/src/lerobot/inference/rtc.py#L291) 都会清观测并改变 epoch。
2. **模型正在算。** `ChunkRuntime.invalidate()` 增加执行代次，清未来队列、当前端点、附加预测与在途引用。网络或模型仍可能返回，但 [`accept`](../../../lerobot/src/lerobot/inference/execution.py#L434) 要求同一个 `pending`、同一代次、同一任务版本。`reset()` 仅登记处理器重置请求，由 [拥有策略的线程](../../../lerobot/src/lerobot/inference/rtc.py#L523) 执行 `policy.reset()` 和处理器清理，避免与前向调用并发写状态。
3. **动作已交给插值器。** [dispatch_permitted](../../../lerobot/src/lerobot/inference/dispatch.py#L48) 在拉取前、拉取后、实际发送前复查许可。拒绝时清插值、执行本地保持、确认等待。`send()` 成功后才 `record_dispatch()`。单独清未来队列无法收回已经缓存的中间目标。

任务版本专门解决指令切换：从 A 切到 B 又切回 A，文本相同但版本已变。本地异步 [set_task](../../../lerobot/src/lerobot/inference/rtc.py#L309) 只在旧任务请求在途、后端激活且已就绪、机器人支持保持时请求计划内保持。其他情况下已排队的旧动作可能继续播放，`dispatched_task` 取实际出队来源。录制时若直接用当前输入框文本给动作打标签，就会把旧任务轨迹标成新任务。

### 预热、耗尽和故障各有时限

开启编译后，[本地预热次数](../../../lerobot/src/lerobot/inference/rtc.py#L155) 在启用 RTC 时至少为三，覆盖无前缀、有前缀零延迟、有前缀正延迟的调用。预热结果供下一次预热使用，跳过正式合并；完成时 [重置策略及动作处理器](../../../lerobot/src/lerobot/inference/rtc.py#L625)，把请求时限从启动预算切回正常预算，再置 `ready`。就绪时队列仍可能为空。控制线程应分别检查 `ready`、`failed` 和 `dispatch_allowed()`。

默认本地预算为启动 120 秒、动作请求 10 秒、观测年龄 5 秒、语言 120 秒、动作耗尽宽限 1 秒。没有保持能力时，[本地引擎将宽限归零](../../../lerobot/src/lerobot/inference/rtc.py#L183)，仍能做普通动作推理。`HoldState` [从首次请求时刻计时](../../../lerobot/src/lerobot/inference/execution.py#L78)，每周期重复请求不会续期；指令等待升级为语言等待可沿用原确认和起点。模型异常或超时触发 [锁定故障](../../../lerobot/src/lerobot/inference/execution.py#L329)，后续 `activate()` 无法清除。缓冲区耗尽的限时恢复规则与延迟推导见 [[algorithms/control/scheduling|动作调度]]。

## 文本请求与动作为何分开

`VQA` 返回给操作者，`NEXT_SUBTASK` 的回复会改写动作指令。基类 [pump_query](../../../lerobot/src/lerobot/inference/base.py#L450) 由控制线程在周期末调用，负责推进自动规划、交给策略所有者、交付已完成的回答。内置通道有一个待处理或执行中的请求，积压回答达到 16 条时拒绝新请求。同步引擎在当前线程服务，长文本生成仍会占用这个周期；本地 RTC 则要求支持保持，先由电机线程确认，再用新观测和 [独立语言前处理器](../../../lerobot/src/lerobot/inference/rtc.py#L464) 运行。释放等待时清掉查询观测，下一次动作重新取帧。

自动规划另有目标代次。工作线程完成生成后，[在查询锁内复核并应用子任务](../../../lerobot/src/lerobot/inference/base.py#L604)，再按需要取得任务锁。反向嵌套这两把锁将引入死锁风险。下一轮既要过间隔，又要实际下发过动作，避免规划器在机器人尚未动时反复改写任务。外接规划器另用工作线程，首条指令前 [暂停动作后端](../../../lerobot/src/lerobot/inference/base.py#L326)，通过控制线程恢复。需要改动查询调度时，优先追踪“回复能否改写当前任务”和“哪个线程可以调用模型”这两个判断。
