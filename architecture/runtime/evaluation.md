# 仿真评测：批量执行、回合边界与指标聚合

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/runtime/index|仿真与部署卷]] · [[architecture/runtime/simulation|上一章：仿真环境与服务]] · [[architecture/runtime/rollout|下一章：机器人部署]]

仿真评测通过闭环执行衡量策略完成任务的能力：策略根据当前观测选择动作，向量环境执行动作并返回下一帧观测、奖励与结束标志。评测器按批调用策略，逐行确定回合边界，再按任务、套件和全局汇总结果。LeRobot 0.7.2 的独立命令 `lerobot-eval` 经 `main` 进入 `eval_main`，与训练循环中的环境评测共用多任务入口 `eval_policy_all`（[pyproject.toml#L413](../../../lerobot/pyproject.toml#L413)，[lerobot_eval.py#L1292](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1292)）。

## 1. 评测入口与状态所有权

每个任务对应一个向量环境。环境重置后，批中的每一行开始一个回合。各行首次结束的时刻决定各自的有效步数，其中最晚结束的回合决定整批的推理次数。一个任务可以连续执行多批，最终纳入统计的回合数由任务配额决定（环境的构造与运行方式详见 [[architecture/runtime/simulation|仿真环境与服务]]）。

```mermaid
flowchart TD
    A["lerobot-eval → eval_main"] --> B["make_env：套件 → 任务 ID → 向量环境"]
    B --> C["环境处理器、检查点检查、策略和策略处理器"]
    C --> D["eval_policy_all：调度所有任务"]
    T["训练循环的环境评测"] --> D
    D --> E["run_one：分配任务目录"]
    E --> F["eval_one → eval_policy：一个任务，多批回合"]
    F --> G["rollout：一次整批 reset，多次 step"]
    G --> H["首次 done 下标、逐回合结果"]
    H --> I["per_task、per_group、overall"]
    I --> J["独立评测：eval_info.json"]
    I --> K["训练中：日志和跟踪器"]
```

| 状态所有者 | 维护的状态 | 更新与失效时机 |
|---|---|---|
| 向量环境 | 各行的场景、观测、奖励、终止与截断标志 | 整批重置后逐步推进，标准向量层在各行结束时保留终态 |
| 策略实例 | 观测历史与待执行的动作队列 | 每批开始时重置，执行动作块期间逐步取出动作 |
| 策略前后处理器 | 相对动作的参考锚点 | 每批开始时重置，预测新动作块时更新，队列中仍有动作时保持不变 |
| `rollout` | 各行的累计 `done`、逐步结果与可选观测 | 每次 `step` 后更新，整批结束时沿时间维堆叠 |
| `eval_policy` | 批号、各行的种子、首次结束下标与逐回合结果 | 在单个任务内跨批累积，按请求的回合数截取统计样本 |
| `eval_policy_all` | 任务标识、套件与全局的回合列表、总用时 | 各任务返回后合并，全部任务完成后计算汇总指标 |

### 1.1 独立评测的装配顺序

独立入口先在 `main` 中注册第三方插件，再由 `EvalPipelineConfig` 读取 `env`、`eval` 与 `policy` 三组配置，默认随机种子为 `seed=1000`。指定 `policy.path` 时，入口先按版本读取策略配置，再依次应用 YAML 和命令行中的覆盖项；仅指定策略类型时，工厂从头构造策略（[eval.py#L29](../../../lerobot/src/lerobot/configs/eval.py#L29)）。

环境特征是装配策略的依据。`eval_main` 检查策略、设备与输出目录，设置随机种子并调用 `make_env`。环境前后处理器创建完成后，入口读取首个向量环境的 `descriptor`。若存在描述符，入口将环境特征写回 `cfg.env.features` 并调用 `validate_checkpoint`，随后才构造策略并加载策略处理器（[lerobot_eval.py#L859](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L859)）。

策略工厂保留策略配置中已有的输入与输出声明，用环境特征补齐缺项。装配策略处理器时，独立评测将设备和 `rename_map` 作为覆盖项传入，使运行时的设备选择与字段映射符合本次评测的配置（[factory.py#L329](../../../lerobot/src/lerobot/policies/factory.py#L329)）。

> [!NOTE] 环境与策略的代码授权
> 环境和策略可以分别加载远程代码，授权范围由 `env.trust_remote_code` 与 `policy.trust_remote_code` 各自控制。沿用旧配置时，若将顶层 `trust_remote_code` 设为真，配置校验会报错。迁移配置时应按环境和策略各自的代码来源分别设置这两个开关。

> [!WARNING] 检查点校验先于策略工厂补齐特征
> 存在描述符时，校验要求策略配置已声明 `action`。若从头构造的策略依赖 `make_policy` 补齐动作特征，评测会在进入工厂前失败。第三方直接返回的原生向量环境若没有描述符，入口会跳过这次校验，从环境配置读取特征。排查此类错误时，先核查实际返回的环境对象及其 `descriptor`，再检查策略类型与动作声明（[utils.py#L215](../../../lerobot/src/lerobot/envs/utils.py#L215)）。

### 1.2 训练中的留出验证与环境评测

训练循环分别判断留出验证与环境评测的触发条件，两者可以在同一训练步执行。留出验证从已有轨迹中按批读取观测，当前预测不会改变后续输入；环境评测将预测动作施加于仿真器，下一帧观测因而包含此前动作对场景的影响（[lerobot_train.py#L875](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L875)）。

| 触发条件 | 数据与执行方式 | 结果 | 源码 |
|---|---|---|---|
| `eval_steps > 0` 且整除当前步，存在 `eval_dataloader` | 各进程遍历验证批，对 `policy(eval_batch)` 返回的损失先按本进程批数取均值，再跨进程取均值 | 留出轨迹上的 `eval_loss` | [lerobot_train.py#L903](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L903) |
| `env_eval_freq > 0` 且整除当前步，已配置环境 | 主进程取出模型，启用 EMA 时临时换用平均参数；为本轮新建环境并调用 `eval_policy_all`，其余进程等待 | 闭环成功率、奖励与用时 | [lerobot_train.py#L958](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L958) |

训练中的环境评测沿用训练策略、策略处理器和训练准备阶段创建的环境处理器，直接进入多任务调度，跳过独立入口的检查点加载与校验。调用方传入训练种子与步数上限，每个任务至多渲染 4 条视频。评测结束后，环境上下文管理器在退出时统一关闭环境（[lerobot_train.py#L778](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L778)，[lerobot_train.py#L109](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L109)）。

## 2. 任务调度、批次划分与状态重置

### 2.1 批大小与两层并行

多任务调度器将 `{套件: {任务 ID: 向量环境}}` 展开为三元组列表。设向量环境的行数为 $B$，每个任务请求的回合数为 $N$。所有任务采用相同的 $N$，每次 `rollout` 同时启动 $B$ 个回合，因此每个任务需要执行 $\lceil N/B\rceil$ 批。即使剩余配额不足一批，策略仍对最后一批的所有行执行推理。

| 参数 | 控制对象 | 对执行过程的影响 |
|---|---|---|
| `eval.batch_size` | 单个任务的批大小 $B$ | 决定推理张量的第 0 维、图像缓存规模和最后一批超出配额的回合数 |
| `eval.use_async_envs` | 标准仿真路径中执行环境步的进程 | 工厂仅在 $B>1$ 时启用异步执行。独立仿真实例可各占一个进程，原生批量仿真可在同一进程中执行整批。下一次推理仍须等待整批返回 |
| `env.max_parallel_tasks` | 同时评测的不同任务数 | 默认值为 1，大于 1 时调度器将任务提交给线程池；环境服务路径要求该值为 1 |

`EvalConfig` 默认设定 $N=50$、`use_async_envs=True`、`batch_size=0`。批大小为 0 时自动选择：设 $C$ 为 `os.cpu_count()` 的返回值，缺失时取 4，则 $B=\min(N,64,\max(1,\lfloor0.7C\rfloor))$。显式指定正值时，仅以 $N$ 为上限（[default.py#L201](../../../lerobot/src/lerobot/configs/default.py#L201)）。

> [!NOTE] 批大小与资源占用
> 在 16 核机器上，若 $N=50$，自动选择得到 $B=11$，共执行 5 批、55 个回合。自动选择只使用处理器核数和回合配额，未考虑图像尺寸、显存或环境服务容量。若切换到同步模式后仍耗尽显存，应先核查每个任务的 $B$ 和同时运行的任务数，再估算各批图像与推理张量占用的空间。

任务调度器用同一个 `partial` 绑定策略、两对处理器和种子。串行执行时，调度器在 `finally` 中关闭当前环境，再启动下一任务；并行执行时，调度器按 `as_completed` 返回的顺序收集结果，逐个关闭对应环境。此时 `per_task[0]` 可能对应最快完成的任务，比较两次评测结果时应按 `(task_group, task_id)` 关联记录（[lerobot_eval.py#L1194](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1194)）。

> [!WARNING] 并行任务共享动作队列与处理器缓存
> 外层调度器保存策略原有的训练模式，在提交任务前调用 `eval()`，退出时通过 `finally` 恢复。这样，内层评测正常退出时，仍在推理的其他任务可以继续使用评测模式。模式切换作用于整个策略实例，各线程仍共享同一份动作队列与处理器缓存。
>
> 以关闭时间集成的 ACT 为例，策略将动作块按时间拆成形状为 `[B,A]` 的各列，依次存入同一队列。任务乙的 `reset()` 可能清空任务甲的队列，乙的 `select_action()` 也可能取走甲的下一列。对保留跨步状态的策略，宜保持 `max_parallel_tasks=1`，优先增加单任务批大小或环境进程数。即使策略无状态，也需核查仿真器是否要求在主线程创建（[modeling_act.py#L96](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L96)）。

### 2.2 回合编号与种子分配

单任务评测函数 `eval_policy` 将策略切换到评测模式，计算批数并初始化逐回合结果列表。设起始种子为 $s_0$，批号 $b$ 和行号 $i$ 均从 0 开始计数。每一批占用一段连续的种子，段内偏移由行号决定（[lerobot_eval.py#L525](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L525)，[lerobot_eval.py#L612](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L612)）：

$$
s_{b,i}=s_0+bB+i.
$$

切换任务后，批号 $b$ 重新从 0 开始。若 `start_seed=None`，传给 `reset` 的种子与结果中记录的种子均为 `None`。以 $N=5,B=2,s_0=1000$ 为例，第三批两行都参与推理，但只有种子为 1004 的回合计入统计。启用录制时，这一批也只写入该行的数据。

| 批号 | 发给环境的种子 | 计入该任务的 `episode_ix` | 录成数据集时写入的行 |
|---|---|---|---|
| 0 | 1000、1001 | 0、1 | 0、1 |
| 1 | 1002、1003 | 2、3 | 0、1 |
| 2 | 1004、1005 | 4 | 0 |

> [!NOTE] 请求种子与实际初态
> 逐回合记录中的 `seed` 是评测器向环境请求的值。LIBERO 另有逐批递增的初态下标，RoboLab 则为整个仿真世界使用批内的首个种子。即使种子列表相同，改变 $B$ 也可能改变回合与初态的对应关系（[libero.py#L375](../../../lerobot/src/lerobot/sim/integrations/libero.py#L375)，[robolab.py#L152](../../../lerobot/src/lerobot/sim/integrations/robolab.py#L152)）。

### 2.3 整批重置与相对动作锚点

每批回合共用一次 `rollout` 调用。重置先清除上一批留下的策略状态，再由环境生成各行的初始观测。相对动作的参考状态和本批可执行的步数都与本次重置有关，因此评测器在环境返回初始观测后才绑定锚点并读取步数上限（[lerobot_eval.py#L236](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L236)，[lerobot_eval.py#L287](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L287)）。

| 顺序 | 调用或操作 | 状态变化 |
|---|---|---|
| 1 | `policy.reset()` | 清空上一批的动作队列与观测历史 |
| 2 | `preprocessor.reset()`、`postprocessor.reset()` | 重置策略前后处理器的内部状态 |
| 3 | `env.reset(seed=seeds)` | 整批重置环境；启用回调时采集初始画面，录制数据集时另存原始观测 |
| 4 | 绑定相对动作锚点，读取 `env.call("_max_episode_steps")[0]` | 若另设 `eval.max_episode_steps`，取两个上限中的较小值 |

> [!NOTE] 环境侧的重置边界
> 远端环境在首次 `reset` 时打开会话并更新实际步数上限，提前读取可能得到会话建立前的值。评测循环也没有调用 `env_preprocessor.reset()` 或 `env_postprocessor.reset()`；若环境处理器引入历史缓存，适配器需明确在何处清除上一批的状态（[client.py#L368](../../../lerobot/src/lerobot/env_server/client.py#L368)）。

相对动作以预测动作块时的关节状态为参考。`bind_relative_anchor` 将首个已启用的相对动作处理步骤绑定到 `policy.count_queued_actions`。预处理器每步都接收新观测，但只要队列中仍有待执行动作，就保留预测时的锚点。批内锚点按 `[B,D]` 存储，各行随同一动作队列更新（[relative_action_processor.py#L243](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L243)，[relative_action_processor.py#L144](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L144)）。

> [!WARNING] 动作块执行期间的参考状态
> 若关节起点为 10，预测动作块为相对该起点的 `[+2,+3]`，执行第一步后读数为 12，第二步仍应按原锚点还原为 $10+3=13$。若每步都用最新读数更新锚点，第二步就会发出 $12+3=15$ 的目标值，重复计入第一步的位移（详见 [[algorithms/training/actions|动作表示与相对动作]]）。

## 3. 单步推理中的观测与动作变换

每个控制步从环境返回的观测 $o_t$ 开始。环境处理器负责适配仿真器的字段与控制约定，策略处理器负责模型所需的设备、数值尺度与文本表示。观测依次经过环境侧和策略侧，动作按相反顺序还原。即使模型一次预测整个动作块，每次 `env.step` 也只接收当前时间步的一列动作（[lerobot_eval.py#L317](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L317)）。

| 阶段 | 传递的对象 | 以默认双相机 LIBERO、$B=2$ 为例 |
|---|---|---|
| 环境返回 | 各相机图像与状态分别按批存储 | `observation.images.image` 和 `observation.images.image2` 各对应 `[2,360,360,3]` 的 `uint8` 数组，`observation.state` 为 `[2,8]` |
| 观测转换 | 根据 `metadata["canonical_observations"]` 选择转换路径 | 标准路径保留键名，将四维 `uint8` 图像转为 `[2,3,360,360]` 的 `float32` 张量并除以 255；其他路径解析 `pixels`、`agent_pos`、`policy` 等原始键（[utils.py#L135](../../../lerobot/src/lerobot/envs/utils.py#L135)，[utils.py#L52](../../../lerobot/src/lerobot/envs/utils.py#L52)） |
| 任务文本与环境前处理 | 依次尝试 `call("task_description")`、`call("task")`，缺失时使用空字符串列表，再执行 `env_preprocessor` | 默认保留 8 维状态；XVLA 的 LIBERO 适配将状态转换为 `[2,9]` |
| 策略前处理与推理 | `preprocessor` → `select_action` → 提取动作 | 按策略配置完成设备迁移、重命名、归一化与文本处理；策略可从队列取出当前列 |
| 动作还原 | `postprocessor` → `env_postprocessor({ACTION: action})` → 取出 `ACTION` | 先还原策略空间中的数值，再按仿真器约定转为 `[2,7]` |
| 环境步进 | 将动作移至 CPU，转为 NumPy 数组，检查数组为二维后传给 `env.step` | 返回 $o_{t+1}$、两行奖励、两种结束标志及 `info` |

> [!NOTE] 返回观测的采集时点
> 启用 `return_observations` 时，循环先将转换后的观测深拷贝到列表，再插入任务文本并依次执行环境和策略前处理。因此，列表中还没有模型实际收到的 token 和 XVLA 适配后的 9 维状态。排查设备、键映射或归一化错误时，应将保存的观测与 [[architecture/core/processors|处理器流水线]] 中的策略侧输入逐项比较。

### 3.1 检查点的特征校验

观测侧的静态校验沿用运行时的变换顺序。`validate_checkpoint` 将描述符中的 HWC 换算成 CHW，应用环境前处理器的 `transform_features`，再根据 `rename_map` 重命名。检查点要求的输入中，`empty_camera_i` 占位相机跳过校验，实际视觉特征检查张量秩与通道数，其余特征检查完整形状（[utils.py#L181](../../../lerobot/src/lerobot/envs/utils.py#L181)）。

动作侧的校验从检查点声明的 `action` 出发，经环境后处理器的 `transform_features` 换算后，与仿真器要求的动作形状比较。环境处理器工厂按策略类型选择适配步骤，因此即使使用同一个 LIBERO 环境，策略看到的状态维度和动作还原方式也可能不同（[factory.py#L53](../../../lerobot/src/lerobot/envs/factory.py#L53)）。

### 3.2 LIBERO 的策略适配

| 策略 | 观测变换 | 动作变换 | 源码 |
|---|---|---|---|
| XVLA | 从 8 维状态中提取位置与轴角，转入控制器坐标系，将位置与旋转矩阵前两列拼接为 $3+6=9$ 维状态。除 `image` 外的相机画面再旋转 180°，环境流水线还负责图像与域标识处理 | 将 6D 旋转转回轴角 | [processor_xvla.py#L104](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L104)，[processor_xvla.py#L470](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L470) |
| Cosmos3 | 保留 8 维状态 | 将 `[位移 3, 旋转 6, 夹爪 1]` 转为 `[位移 3, 轴角 3, 夹爪 1]`。夹爪输出为 $\operatorname{clip}(1-2g,-1,1)$，训练数据中的 $g=1$ 对应仿真的 $-1$ | [processor_cosmos3.py#L697](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L697) |

> [!WARNING] 特征声明与实际数值变换的一致性
> Cosmos3 的 `transform_features` 声明输出动作维度为 7，实际 `action()` 还要求输入维度为 10。若模型输出维度有误，错误可能在第一次步进时才暴露。适配器若只更新特征声明，校验通过后仍可能发出错误动作；若只更新数值变换，原本兼容的检查点也可能在加载前被拒绝。
>
> 核查适配器时，可固定批中的一行样本，在观测输入、策略输出和环境动作三处逐一比对字段名、维度与实际数值。视觉输入需检查图像高宽、通道顺序和画面朝向；动作输出需核查旋转表示与控制器坐标系，并用已知的开合状态确认夹爪符号对应的物理方向。

## 4. 回合结束判定与逐回合统计

### 4.1 终止、截断与成功标志

环境步进返回的 `terminated` 表示任务进入终止状态，`truncated` 表示回合被截断。两者共同确定回合边界，任务是否成功则由环境单独判定。例如，LIBERO 用 `check_success()` 判定成功，以 `done or is_success` 判定终止；底层返回 `done=True` 的回合仍可能失败（[libero.py#L410](../../../lerobot/src/lerobot/sim/integrations/libero.py#L410)）。

标准向量层在 `LocalVectorEnv._step_envs` 中逐行读取单环境的 `is_success`，缺失时读取 `success`，两者均缺失时取假。各行结果由 `StepResult.info()` 统一表示为顶层 `is_success` 布尔数组，远端环境也使用同一 `StepResult` 结构（[local_vector_env.py#L555](../../../lerobot/src/lerobot/sim/local_vector_env.py#L555)，[types.py#L166](../../../lerobot/src/lerobot/sim/types.py#L166)）。

> [!NOTE] 物理仿真异常与失败记录
> VLABench 在步进时捕获 `PhysicsError`，返回零奖励、终止和失败标志，随后丢弃内部环境，等到下次重置再重建。原始 `info` 中的 `physics_error` 是附加字段，标准向量层只转发指定字段。要区分物理仿真异常和任务本身的失败，需将回合记录与仿真日志关联（[vlabench.py#L477](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L477)）。

> [!WARNING] 原生向量环境的字段优先级与布尔值转换
> 第三方直接提供向量环境时，`rollout` 优先读取 `final_info`。若它是字典，则取其中的 `is_success`，即使顶层有同名字段也以字典为准；若它是逐行序列，则逐行读取字典中的 `is_success`，空项或缺字段的行计为假。缺少 `final_info` 时才读取顶层 `is_success`。此时若顶层也缺少 `is_success`，即使提供了 `success`，整批仍计为假（[lerobot_eval.py#L360](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L360)）。
>
> 字典与顶层字段使用相同的转换规则：值有 `.tolist()` 方法时调用该方法，否则取整个值的真值并复制 $B$ 次。普通 Python 列表 `[False, False]` 非空，整体真值为真，因而会被广播为两个真。字典缺键时的默认值也是非空列表。原生适配器应与标准向量层一致，返回形状为 `[B]` 的布尔数组，使 `.tolist()` 保留逐行结果。

### 4.2 逐行结束与整批步进

每次步进后，`rollout` 先计算当步的 `episode_ends = terminated | truncated`。若 `step + 1 == max_steps`，则将整批标为结束。录制器只写入上一步结束时仍处于活动状态的行，用本步的 `episode_ends` 标注 `next.done`。随后，循环将旧 `done` 与 `episode_ends` 逐行取逻辑或，直到所有行结束或达到步数上限（[lerobot_eval.py#L390](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L390)）。

> [!NOTE] 评测器的步数上限与仿真器的时限
> 评测器强制结束只改变外层记录，`StepResult.truncated` 仍由仿真器判定。RoboWild 通常要求连续 10 步满足条件才成功终止；达到仿真器自身时限时，只要当前步满足条件，就会同时返回 `truncated=True` 和 `is_success=True`。若评测器以更短的上限提前结束回合，仿真器的时限规则不会触发（[robowild.py#L336](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L336)，[robowild.py#L55](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L55)）。

以第一批的两只机械臂为例，A 在第二步成功，B 在第四步超时截断。标准向量层保留 A 的末观测与标志，后续各步返回零奖励。因此 A 的 `elapsed_steps` 停在 2，B 的计数继续递增到 4。下表中的 `progress` 为环境报告的自定义进度指标（[local_vector_env.py#L413](../../../lerobot/src/lerobot/sim/local_vector_env.py#L413)）。

| 从 0 开始的动作下标 | A：奖励 / 成功 / 累计 done | B：奖励 / 成功 / 累计 done | A、B 的 `elapsed_steps` | `progress` |
|---|---|---|---|---|
| 0 | −2 / 0 / 0 | 0 / 0 / 0 | 1、1 | 0.2、0.1 |
| 1 | −1 / 1 / 1 | 0.2 / 0 / 0 | 2、2 | 1.0、0.2 |
| 2 | 0 / 1 / 1 | 0.4 / 0 / 0 | 2、3 | 1.0、0.5 |
| 3 | 0 / 1 / 1 | 0.1 / 0 / 1 | 2、4 | 1.0、0.3 |

策略共执行四次批量推理，每次都同时处理 A、B 两行的观测。若两行对应独立的仿真实例，A 只接收两条命令；若仿真器原生支持批量步进，底层可能继续执行整批动作，由包装层丢弃已结束行的新结果。两种执行方式都保留整批的时间维，以便在相同的动作下标上比较各行的状态。

整批结束后，`rollout` 沿时间维堆叠结果。动作张量的形状为 `[2,4,action_dim]`，奖励、成功标志、累计 `done` 与各项额外指标的形状均为 `[2,4]`。可选观测的形状为 `[2,5,...]`，其中多出的一列对应最后一次动作执行后的观测（[lerobot_eval.py#L443](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L443)）。

### 4.3 首次结束下标与统计掩码

单任务评测按行查找累计 `done` 首次为真的动作下标，本例得到 `done_indices=[1,3]`。当前 `eval_policy` 按 `t <= done_indices + 1` 构造掩码，A、B 两行分别为 `[1,1,1,0]` 和 `[1,1,1,1]`。A 实际只执行了两个有效步，掩码却保留了前三列（[lerobot_eval.py#L641](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L641)）。

| 逐回合字段 | A | B | 取值方式 |
|---|---:|---:|---|
| `sum_reward` | −3 | 0.7 | 奖励乘掩码后求和 |
| `max_reward` | **0** | 0.4 | 乘掩码后在整行取最大；A 实际执行过的两步最大值为 −1 |
| `success` | 真 | 假 | 成功标志乘掩码后沿时间取 `any`，中途出现过成功也会计入 |
| `metrics.progress` | 1.0 | 0.3 | 直接按首次 `done` 下标取值，B 的峰值 0.5 不参与 |

> [!WARNING] 结束后的奖励与全负回合的最大值
> 本例中，A 结束后，标准向量层保留成功标志并将后续奖励置零。掩码多保留的第三列贡献零奖励，累计奖励仍为 −3；对成功标志取 `any` 时，A 也只计为一个成功回合。若外部向量环境自动重置，第三列可能已是新回合的首步，其奖励也会计入 A 的总奖励。
>
> 即使将掩码改为 `t <= done_indices`，把无效列乘以零后再对整行取最大值，仍会使提前结束且奖励全负的回合得到 0。复算时应直接截取从首步到首次结束步的闭区间，本例中 A 的最大有效奖励为 −1（更多反例与复算公式见 [[algorithms/evaluation/metrics|评测指标与置信区间]]）。

额外指标按首次结束下标读取。标准向量环境为每一行逐键保存本回合最近一次报告的值，生成快照时，仅对本回合尚未报告该键的行补零。`rollout` 随后过滤 `metrics` 中以下划线开头的键，并在沿时间维堆叠时为缺失项补零（[local_vector_env.py#L429](../../../lerobot/src/lerobot/sim/local_vector_env.py#L429)，[local_vector_env.py#L591](../../../lerobot/src/lerobot/sim/local_vector_env.py#L591)）。

> [!NOTE] 额外指标缺失时的取值
> 若原生向量环境只在中间一步报告进度，终止步缺少该键，按 `done_indices` 读取的值可能为 0。标准包装路径则会保留此前最近的进度值。若需区分“未测量”和“测量为 0”，环境集成可同时提供有效性指标，并为该指标选用不以下划线开头的键名。

## 5. 回合数据与视频的时间范围

观测序列从重置时开始，每个有效动作又产生一帧新观测，因此完整回合的观测数比动作数多一。设首次结束的动作下标为 $d$，上例中 A 的最后一个有效动作下标为 1，初始观测为 $o_0$，两次有效动作后的观测分别为 $o_1,o_2$。四种输出对末观测和动作的对齐方式各不相同。

| 输出 | 回合 A 的内容 | 切片与写入规则 |
|---|---|---|
| `rollout(return_observations=True)` | $o_0,o_1,o_2,o_2,o_2$ | 保留原批大小与整批时间轴，标准向量环境冻结终态，后续可按行切片 |
| 直接调用 `eval_policy(return_episode_data=True)` 得到的 `episodes` | $o_0,o_1,o_2$；动作、奖励、`frame_index`、时间戳等的末项各复制一次 | `_compile_episode_data` 按 `d+2` 帧对齐，统一递增 `index`。若将复制项作为真实转移求和，会重复计算末步（[lerobot_eval.py#L813](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L813)） |
| `eval.recording=true` 的数据集 | 两条记录 $(o_0,a_0,r_0)$ 和 $(o_1,a_1,r_1)$，第二条的 `next.done=True` | `_build_raw_frame` 取动作前的原始环境观测、转换后的环境动作与该步结果。回合结束时调用 `save_episode()`，末观测不单独成行（[lerobot_eval.py#L128](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L128)） |
| 实际环境视频 | $o_0,o_1$ 对应的两帧 | 回调先采集初始帧，之后每步采集一帧。写入时采用切片 `[:d+1]`，只保留下标 0 到 `d` 的帧，因此不包含终止动作产生的 $o_2$（[lerobot_eval.py#L245](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L245)，[lerobot_eval.py#L690](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L690)） |

> [!NOTE] 视频末帧与最后一批的回合配额
> 对执行一次动作就成功的回合，普通视频可能只显示初始画面。核查动作结果时，可查看 `latest` 的终态或直接获取完整回合观测。多任务入口中的 `eval_one` 只提取指标、逐回合明细与路径，需要内存中的 `episodes` 时应直接调用单任务 `eval_policy`（[lerobot_eval.py#L1048](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1048)）。
>
> 统计时，`per_episode` 与分数只保留前 $N$ 个回合。`episodes` 则按整批编译，普通视频按渲染上限写入，两者都可能包含超出配额的回合。以 $N=5,B=2$ 为例，若视频上限为 10，三批共可生成 6 条普通视频，计入分数的仍为 5 个回合。

### 5.1 录制目录与数据集的生命周期

独立入口默认每个任务最多渲染 10 条普通视频。启用数据集录制后，入口把普通视频上限设为 0，将 `videos_dir` 置空，改用 `recordings/`。任务执行函数 `run_one` 按 `{task_group}_{task_id}` 划分目录，向量环境有多行时再按 `env_i` 分设数据集（[lerobot_eval.py#L932](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L932)，[lerobot_eval.py#L1086](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1086)）。

单任务评测由 `eval_policy` 跨批复用每行的数据集。最后一批仍整批推理，但只将配额内各行的数据集传给 `rollout`。评测函数在 `finally` 中完成写入，正常退出后可推送非空数据集。直接调用 `rollout` 时，若数据集由该函数创建，结束写入的责任也归该函数（[lerobot_eval.py#L580](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L580)）。

> [!WARNING] 批内任务文本的标注范围
> 策略推理在每一步按行读取任务文本，录制器则使用 `task_description` 的首行给整批所有行标注任务。若同一任务的各行使用不同语言指令，后续行的 `task` 可能与推理时的指令不一致。核查录制结果时，应逐行比较数据集中的 `task` 与当时传给策略的文本。

### 5.2 世界模型的预测视频

世界模型的预测视频与实际环境视频分别计数。回调读取并清空 `last_predicted_latents`，整批结束后沿维度 2 拼接收集到的潜变量，再调用策略提供的解码方法。每个包含预测的批次执行一次写入。视频展示模型预测的场景，成功标签仍取自环境实际执行动作后返回的结果（[lerobot_eval.py#L565](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L565)，[lerobot_eval.py#L716](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L716)）。

> [!WARNING] 预测视频与数据集录制的目录冲突
> 若策略配置开启 `save_predicted_video`，即使调用方没有显式传入真值，评测函数也会启用预测视频写入。独立入口启用数据集录制时会设置 `videos_dir=None`，此时预测视频所需的输出目录为空，评测会在目录校验处报错（[lerobot_eval.py#L559](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L559)）。

## 6. 多任务指标汇总与结果核查

单任务函数返回逐回合明细 `per_episode` 和汇总值 `aggregated`。`eval_one` 将逐回合字段分别提取为列表，`run_one` 补充套件名与任务 ID，`eval_policy_all` 再将各列表分别追加到套件与全局累积器。即使只选择一个任务，独立命令写出的 `eval_info.json` 仍采用多任务结构（[lerobot_eval.py#L762](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L762)，[lerobot_eval.py#L1162](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1162)）。

| `eval_info.json` 中的字段 | 统计对象与含义 |
|---|---|
| `per_task[j].task_group`、`task_id` | 共同标识一个具体任务 |
| `per_task[j].metrics.per_episode[i]` | 第 $i$ 个回合的 `seed`、`success`、`sum_reward`、`max_reward` 以及可选的 `metrics` |
| `per_task[j].metrics.successes`、`sum_rewards`、`max_rewards` | 参与套件和全局汇总的成功标志、累计奖励与最大奖励列表 |
| `per_task[j].n_success`、`n_episodes`、`pc_success`、`pc_success_ci95` | 任务的成功数、回合总数、成功百分比与 95% Wilson 置信区间 |
| `per_group[套件]`、`overall` | 合并回合后的上述统计、平均累计奖励、平均最大奖励与视频路径；全局还包含 `eval_s` 和 `eval_ep_s` |

任务摘要按 `successes` 计算成功数和回合数。套件与全局汇总以 `sum_rewards` 的长度作为回合数，按成功列表计算置信区间。标准路径中的三个列表均来自同一组 `per_episode`，扩展任务返回值时也应保证各列表逐行对齐。额外的 `metrics` 保留在回合明细中，不同基准定义的进度指标不自动合并求均值（[lerobot_eval.py#L1123](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1123)，[lerobot_eval.py#L1255](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1255)）。

全局用时 `eval_s` 从进入 `eval_policy_all` 开始计量，覆盖环境的延迟创建、环境通信、推理、任务关闭以及等待视频线程的时间，入口此前完成的模型加载和环境准备不计入其中。`eval_ep_s` 用全局用时除以纳入统计的回合数。任务并行时，该值是分摊到每个回合的墙钟时间，用它估计单台机械臂完成一个任务的延迟会偏低。

### 6.1 独立报告、训练日志与持续集成

独立评测结束时，`eval_main` 先关闭环境。若存在 `latest`，入口从每个任务最后一批的首行读取任务文本，将每个任务的一条描述写入 `task_descriptions.json`。最后，入口将逐回合的种子、执行结果和各层汇总指标写入 `eval_info.json`（[lerobot_eval.py#L972](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L972)）。

训练日志与独立报告对汇总字段的存放方式不同。训练循环用 `pop` 从 `overall` 中取出 `eval_s`、`avg_sum_reward` 和 `pc_success`，将它们移入跟踪器。查找环境评测用时、平均累计奖励与成功率时，独立评测读取报告的 `overall`，训练评测则读取跟踪器（[lerobot_train.py#L986](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L986)）。

持续集成的指标提取脚本兼容 `aggregated` 与 `overall`，保留成功率、回合数、平均总奖励和耗时等字段，并单独记录 `smoke`。若需排查特定初态或重算自定义指标，应同时保存原始 `eval_info.json`、任务配置与仿真器版本（[parse_eval_metrics.py#L61](../../../lerobot/scripts/ci/parse_eval_metrics.py#L61)，[parse_eval_metrics.py#L129](../../../lerobot/scripts/ci/parse_eval_metrics.py#L129)）。

### 6.2 验证损失与闭环成功率的比较

若留出验证损失下降而闭环成功率也下降，应先核查两边使用的权重。留出验证使用训练中的实时权重，环境评测则可能临时切换为 EMA 权重。随后核对任务与起始状态，对同一任务、相同初态的轨迹逐步比较动作及其产生的下一帧观测，定位预测误差开始累积的时刻。根据逐回合记录重算成功率、核查置信区间以及判断两次评测分数差异的方法，详见 [[algorithms/evaluation/metrics|评测指标与置信区间]]。
