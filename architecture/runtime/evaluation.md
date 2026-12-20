# 仿真评测：从一次动作到整套任务的成绩
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/runtime/rollout|下一章：机器人部署]]

同一批里的两只机械臂，第一只执行两步后成功，第二只到第四步才超时。策略收到了几次观测？第一只贡献几个奖励、几帧视频、几个成功样本？回答这些问题，需要分别跟踪**每个环境的有效步数、整批推理的步数、最终纳入统计的回合数**。三者在 `lerobot-eval` 中有各自的计数器。

本章沿 LeRobot 0.7.2 的评测脚本追踪这批数据。环境对象如何建出来，见 [[architecture/runtime/simulation|仿真环境与服务]]；要从回合记录重算成功率、判断两个分数的差距，见 [[algorithms/evaluation/metrics|评测指标与置信区间]]。

## 从哪个入口开始读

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

[命令入口](../../../lerobot/pyproject.toml#L413)指向 [main](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1292)，先注册第三方插件。[EvalPipelineConfig](../../../lerobot/src/lerobot/configs/eval.py#L29) 读 `env`、`eval`、`policy` 三组配置，默认 `seed=1000`。给出 `policy.path` 时，先按版本读取策略配置，再应用 YAML 和命令行覆盖；只指定策略类型走从头构造的路径。`env.trust_remote_code` 与 `policy.trust_remote_code` 分别授权各自的代码，旧顶层开关设为真会报错。

[eval_main](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L859) 检查策略、设备和输出目录，设置随机种子，调用 `make_env`。它先创建环境前后处理器，再取首个向量环境的 `descriptor`。有描述符时，把环境特征写回 `cfg.env.features`，调用 `validate_checkpoint`，随后才构建策略并加载策略处理器。独立评测把设备和 `rename_map` 传入处理器覆盖项；[策略工厂](../../../lerobot/src/lerobot/policies/factory.py#L329)在从环境构造时保留已有的输入输出声明，并用环境特征填缺项。

这里有个顺序差异：有描述符时，检查点检查[要求已声明 `action`](../../../lerobot/src/lerobot/envs/utils.py#L215)。若某策略从头构造时要依赖 `make_policy` 才能填入缺失的动作特征，程序会在到达工厂前报错。直接返回第三方原生向量环境、且对象没有描述符时，入口跳过这一步，特征来源转到该环境配置。排查时先看实际对象以及 `descriptor`，再看策略类型。

### 训练里有两个“评测”

[训练循环](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L875)分别计算两个条件。它们可以在同一步都满足。

| 条件 | 数据与执行方式 | 结果 |
|---|---|---|
| `eval_steps > 0` 且整除当前步，存在 `eval_dataloader` | [各进程遍历验证批](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L903)，对 `policy(eval_batch)` 的损失先按本进程批数取均值，再跨进程取均值 | `eval_loss`，观测来自已有轨迹 |
| `env_eval_freq > 0` 且整除当前步，配置了环境 | [主进程取出模型](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L958)，启用 EMA 时临时换成平均参数；为这轮新建环境，调用 `eval_policy_all`，其余进程等待 | 策略的动作改变下一帧，产生闭环成功率、奖励和用时 |

第二条分支复用训练时的策略和处理器，[环境处理器在训练准备阶段创建](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L778)。它直接进入多任务评测，绕过独立入口的检查点加载与检查；每任务至多渲染 4 条视频，传入训练种子与步数上限。[环境上下文管理器](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L109)在退出时统一关闭环境。[日志代码](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L986)用 `pop` 把 `eval_s`、`avg_sum_reward`、`pc_success` 从 `overall` 移到跟踪器。读取训练日志和独立评测 JSON 时，要按这两条路径找字段。验证损失下降而闭环成功率下降时，还应核对权重是否同为 EMA、任务和起始状态是否相同，以及误差在反馈到下一帧后如何累积。

## 三个并发参数分别控制什么

用 $B$ 表示一个向量环境中的行数，$N$ 表示每个任务要求的回合数。`eval_policy_all` 先把 `{套件: {任务 ID: 向量环境}}` 展开成三元组列表。每个任务都拿到相同的 $N$，每次 `rollout` 同时开始 $B$ 个回合。每个任务要做 $\lceil N/B\rceil$ 批，最后一批照常推理。

| 参数 | 控制对象 | 直接后果 |
|---|---|---|
| `eval.batch_size` | 单个任务的 $B$ | 改变推理张量的第 0 维、图片缓存和最后一批多跑的回合数 |
| `eval.use_async_envs` | 标准仿真路径里执行环境步的进程 | 工厂仅在 $B>1$ 时启用；独立仿真实例可以各占一个进程，原生批量仿真可整批在一个进程内运行。推理仍等这一批返回 |
| `env.max_parallel_tasks` | 同时评测的不同任务 | 默认 1。大于 1 时提交给线程池；环境服务路径要求为 1 |

[EvalConfig](../../../lerobot/src/lerobot/configs/default.py#L201) 默认 $N=50$、`use_async_envs=True`、`batch_size=0`。0 表示自动选择：设 $C$ 为 `os.cpu_count()`，缺值取 4，则 $B=\min(N,64,\max(1,\lfloor0.7C\rfloor))$。显式正值只向下限制到 $N$。例如 16 核、$N=50$ 得 $B=11$，实际跑 55 个回合。选择过程没有读取图像尺寸、显存或环境服务的容量。若同步模式也耗尽显存，先算每个任务的 $B$ 和并行任务数。

[eval_policy_all 的任务调度](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1194)用同一个 `partial` 捕获策略、两对处理器和种子。串行分支在 `finally` 关闭当前环境，然后开始下一任务；并行分支按 `as_completed` 的完成顺序收结果，逐个关闭对应环境。因此 `per_task[0]` 在并行时可能是最快完成的任务。用 `(task_group, task_id)` 关联两次评测。

这里共享的对象还包括策略中的可变状态。外层保存训练模式，在提交任务前调用 `eval()`，退出时用 `finally` 恢复。这个作用域保证了正常的嵌套评测不会在另一任务推理时提前切回训练模式。它没有为每个任务复制动作队列或处理器缓存。例如 [ACT 在非时间集成分支](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L96)把整个动作块转成一列列 `[B,A]` 存入同一个队列；任务乙的 `reset()` 可以清空甲的队列，乙的 `select_action()` 也可能取走甲的下一列。**有跨步状态的策略建议保持 `max_parallel_tasks=1`**，优先从单任务批量或环境进程增加吞吐。即便策略无状态，还要检查仿真器是否要求在主线程创建。

## 一批回合如何开始

[eval_policy](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L525)切换评测模式，计算批数并准备逐回合列表。[分配种子](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L612)使用从 0 开始的批号 $b$ 和行号 $i$：

$$
s_{b,i}=s_0+bB+i.
$$

`start_seed=None` 时传给 `reset` 的是 `None`，结果中也记录 `None`。任务切换后 $b$ 重新从 0 开始。以 $N=5,B=2,s_0=1000$ 为例：

| 批号 | 发给环境的种子 | 计入该任务的 `episode_ix` | 录成数据集时写入的行 |
|---|---|---|---|
| 0 | 1000、1001 | 0、1 | 0、1 |
| 1 | 1002、1003 | 2、3 | 0、1 |
| 2 | 1004、1005 | 4 | 0 |

这里的 `seed` 是**请求值**。例如 [LIBERO](../../../lerobot/src/lerobot/sim/integrations/libero.py#L375)另有逐批前进的初态下标；[RoboLab](../../../lerobot/src/lerobot/sim/integrations/robolab.py#L152)一整个世界只用首个种子。相同的 `seed` 列表与不同的 $B$ 组合，在这两种环境里含义不同。

[rollout 开始时](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L236)按序调用：

1. `policy.reset()` 清掉上批动作和历史。
2. `preprocessor.reset()`、`postprocessor.reset()` 清掉**策略**处理器的状态。此处没有调用 `env_preprocessor.reset()` 或 `env_postprocessor.reset()`。给环境处理器增加历史缓存时，要明确它在何处开始新回合。
3. `env.reset(seed=seeds)` 整批重置。若启用回调，先采一帧初始画面。若录制数据集，另存一份原始观测。
4. [绑定相对动作锚点](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L287)，取 `env.call("_max_episode_steps")[0]`。若另设 `eval.max_episode_steps`，取两者较小值。远端环境在第一次 `reset` 时打开会话并[更新实际步数上限](../../../lerobot/src/lerobot/env_server/client.py#L368)，因此这里的读取顺序很重要。

相对动作锚点解释了为什么每步都运行预处理，却不能每步都更新所有缓存。[bind_relative_anchor](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L243)把首个已启用的相对动作处理步骤绑定到 `policy.count_queued_actions`。[缓存规则](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L144)在队列还有动作时保留预测时的状态。假设某关节的起点是 10，预测块是相对该起点的 `[+2,+3]`，执行第一步后读数为 12。第二步应还原为 $10+3=13$；每步重取锚点会发出 $12+3=15$。批内用 `[B,D]` 存锚点，所有行跟随同一动作队列更新。详见 [[algorithms/training/actions|动作表示与相对动作]]。

## 一次 `step` 之前：两对处理器为何分开

[循环主体](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L317)的输入是上一步返回的观测 $o_t$。每轮只发送一列动作，哪怕模型一次预测很多列。

| 阶段 | 传递的对象 | 以默认双相机 LIBERO、$B=2$ 为例 |
|---|---|---|
| 环境返回 | 按相机、状态分别存批量数组 | `observation.images.image` 和 `observation.images.image2` 各对应 `[2,360,360,3]` 的 `uint8` 数组，`observation.state` 为 `[2,8]` |
| 观测转换 | 根据 `metadata["canonical_observations"]` 选路径 | [标准路径](../../../lerobot/src/lerobot/envs/utils.py#L135)保留键，把四维 `uint8` 图转到 `[2,3,360,360]`、`float32`、除以 255；[其他路径](../../../lerobot/src/lerobot/envs/utils.py#L52)解析 `pixels`、`agent_pos`、`policy` 等原始键 |
| 任务与环境前处理 | 依次尝试 `call("task_description")`、`call("task")`、空字符串列表；再执行 `env_preprocessor` | 默认保留 8 维；XVLA 的 LIBERO 适配会得到 `[2,9]` |
| 策略前处理与推理 | `preprocessor` → `select_action` → 提取动作 | 设备、重命名、归一化、文本处理依策略配置；策略可从队列取当前列 |
| 还原动作 | `postprocessor` → `env_postprocessor({ACTION: action})` → 取 `ACTION` | 策略空间的数值先还原，再按仿真器约定转成 `[2,7]` |
| 跨环境边界 | 搬到 CPU，转 NumPy，检查二维，传给 `env.step` | 返回 $o_{t+1}$、两行奖励、两种结束标志及 `info` |

若请求 `return_observations`，循环把转换后的观测深拷贝到列表，时点在插入任务文本和两层预处理**之前**。因此在这个列表里查找模型实际收到的 token 或 XVLA 的 9 维状态会找错位置。要定位设备、键映射或归一化错误，应同时看 [[architecture/core/processors|处理器流水线]] 中的策略侧输入。

### 静态检查验证哪一层

[validate_checkpoint](../../../lerobot/src/lerobot/envs/utils.py#L181)把描述符中的 HWC 换算成 CHW，先应用环境前处理器的 `transform_features`，再按 `rename_map` 重命名。对检查点要求的输入逐一检查：跳过 `empty_camera_i` 占位相机，实际视觉特征检查预期张量秩和通道数，其余检查完整形状。动作端把检查点声明的 `action` 交给环境后处理器的 `transform_features`，再与仿真动作形状比较。图像高宽、通道顺序、画面朝向和夹爪开合符号仍需沿实际数值路径确认。

[环境处理器工厂](../../../lerobot/src/lerobot/envs/factory.py#L53)保留两条依赖策略类型的 LIBERO 分支，能说明声明和执行必须成对维护的原因：

- [XVLA](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L104)从 8 维状态取位置和轴角，转到控制器坐标系，拼接旋转矩阵前两列，得到 $3+6=9$ 维；除 `image` 以外的相机再旋转 180°。它在[环境流水线](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L470)里还会处理图像和域标识，动作侧把 6D 旋转转回轴角。
- [Cosmos3](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L697)保留 8 维输入，把 `[位移 3, 旋转 6, 夹爪 1]` 转为 `[位移 3, 轴角 3, 夹爪 1]`。夹爪输出为 $\operatorname{clip}(1-2g,-1,1)$，训练数据中的 $g=1$ 对应仿真的 $-1$。其 `transform_features` 声明输出宽度 7，实际 `action()` 还要求输入宽度为 10。错误的模型输出宽度可能到第一步才暴露。

若新适配器只改 `transform_features`，检查可以通过，实际动作仍可能错；只改实际数值变换，则正确的检查点也可能在加载前被拒绝。调试时保留一行样本，从命名、维度一直对照到夹爪和旋转的物理含义。

## 一次 `step` 之后：结束和成功分开记

`terminated` 表示任务到达了终止状态，`truncated` 表示回合被截断。成功来自环境定义的独立字段。例如：

- [LIBERO](../../../lerobot/src/lerobot/sim/integrations/libero.py#L410)以 `check_success()` 判成功，`done or is_success` 判终止。底层 `done=True` 仍可能失败。
- [VLABench](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L477)捕获步进中的 `PhysicsError` 后返回零奖励、终止、失败，丢弃内部环境，等下一次重置重建。其 `physics_error` 是原始 `info` 的附加键，标准向量层只转交指定字段；要查失败原因还需关联仿真日志。
- [RoboWild](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L336)连续满足条件 [10 步](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L55)才成功终止；达到仿真器自身时限时，若当前步满足条件，也会同时返回 `truncated=True`、`is_success=True`。仅用评测器的短上限提前退出，不触发这条仿真器时限规则。

### `info` 中有几种成功标记

标准路径在 [LocalVectorEnv._step_envs](../../../lerobot/src/lerobot/sim/local_vector_env.py#L555) 内优先取单环境的 `is_success`，缺失时取 `success`，再缺失取假。向量层将其统一为 [StepResult.info()](../../../lerobot/src/lerobot/sim/types.py#L166) 的顶层 `is_success` 数组。远端用相同的 `StepResult`。直接由第三方提供向量环境时，[rollout 的兼容分支](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L360)按以下优先级处理：

1. 有 `final_info`，且它是字典：读取其中的 `is_success`。有 `.tolist()` 的值调用该方法，否则把 **整个值** 的真值复制 $B$ 次。
2. 有 `final_info`，且它是逐行序列：逐行读取字典中的 `is_success`，空项或缺字段计假。
3. 只有顶层 `is_success`：同第 1 条转换。两处都没有则全假。只给顶层 `success` 的原生环境会走到全假分支。

第 1 条会遮住顶层同名字段。还有一个容易触发的类型陷阱：普通 Python 列表 `[False, False]` 是非空容器，整体真值为真。在字典分支里，它会被广播成两个真；缺键时的默认值也是非空列表。原生适配器应明确返回形状 `[B]` 的布尔数组，让 `.tolist()` 逐行转换。标准向量路径已经产生这种数组。

### 一行先结束，整批还要走多久

[记录和结束逻辑](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L390)先计算本步 `episode_ends = terminated | truncated`。若 `step + 1 == max_steps`，整批强制结束。录制器只写上一步仍活动的行，用本步的 `episode_ends` 标 `next.done`；随后把 `done` 更新为旧值和本步结束标记的逻辑或。循环一直运行到所有行结束或到达上限。评测器强制结束只改变外层记录，底层 `StepResult.truncated` 仍反映仿真器自己的判断。

假设第一批的两行分别为 A 和 B。A 在第二步成功，B 在第四步截断。`progress` 是自定义的进度指标。

| 从 0 开始的动作下标 | A：奖励 / 成功 / 累计 done | B：奖励 / 成功 / 累计 done | A、B 的 `elapsed_steps` | `progress` |
|---|---|---|---|---|
| 0 | −2 / 0 / 0 | 0 / 0 / 0 | 1、1 | 0.2、0.1 |
| 1 | −1 / 1 / 1 | 0.2 / 0 / 0 | 2、2 | 1.0、0.2 |
| 2 | 0 / 1 / 1 | 0.4 / 0 / 0 | 2、3 | 1.0、0.5 |
| 3 | 0 / 1 / 1 | 0.1 / 0 / 1 | 2、4 | 1.0、0.3 |

[标准向量层](../../../lerobot/src/lerobot/sim/local_vector_env.py#L413)保留 A 的末观测与标志，后续奖励为零。策略仍对两行一起推理四次；独立实例的 A 只接收两条命令。若是原生批量仿真，底层可能整批执行，包装层丢弃已结束行的新结果。`rollout` 的[堆叠结果](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L443)包含 `[2,4,action_dim]` 的动作、`[2,4]` 的奖励、成功、累计结束与各个额外指标。可选观测为 `[2,5,...]`，多一列是最后一次动作之后的观测。

`eval_policy` 用累计结束第一次为真的位置得到 `done_indices=[1,3]`。[当前掩码](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L641)写的是 `t <= done_indices + 1`，对应 `[1,1,1,0]` 与 `[1,1,1,1]`。A 比有效的两步多保留一列。对本例：

| 逐回合字段 | A | B | 取值方式 |
|---|---:|---:|---|
| `sum_reward` | −3 | 0.7 | 奖励乘掩码后求和 |
| `max_reward` | **0** | 0.4 | 乘掩码后在整行取最大；A 实际执行过的两步最大值为 −1 |
| `success` | 真 | 假 | 成功标志乘掩码后沿时间取 `any`，中途出现过成功也会计入 |
| `metrics.progress` | 1.0 | 0.3 | 直接按首次 `done` 下标取值，B 的峰值 0.5 不参与 |

标准路径的冻结机制保护了本例的总奖励和成功标志。若外部向量环境在 A 结束后的下一列已经返回新回合的有效奖励，额外的一列就会进入总和。即使把掩码边界改为 `t <= done_indices`，用零乘掉无效列再取最大值，也会让提前结束且全负的回合得到 0。复算时可直接取截至首次结束、包含该步的切片。更多反例与复算公式见 [[algorithms/evaluation/metrics|评测指标与置信区间]]。

额外指标另有一层记忆：[向量环境逐键更新最近值](../../../lerobot/src/lerobot/sim/local_vector_env.py#L429)，本回合尚未报告该键的行在[快照](../../../lerobot/src/lerobot/sim/local_vector_env.py#L591)里补零。`rollout` 过滤 `metrics` 中以下划线开头的键，跨时间缺项也补零。直接接入原生环境若只在中间一步报告进度，终止步缺项，按 `done_indices` 取到的可能是 0；标准包装路径会保留此前最近值。需要区分“未测量”和“测量为 0”时，可由集成一并提供明确的有效性指标，键名避开下划线前缀。

## 同一批结果的四种去向

上例 A 的动作下标到 1 为止。令初始观测为 $o_0$，两次有效动作后的观测为 $o_1,o_2$。不同输出对最后一帧的处理如下。

| 输出 | A 的内容 | 源码中的切片或所有权 |
|---|---|---|
| `rollout(return_observations=True)` | $o_0,o_1,o_2,o_2,o_2$ | 整批时间轴，标准向量环境冻结终态。保留原批宽，便于后续按行切片 |
| 直接调用 `eval_policy(return_episode_data=True)` 得到的 `episodes` | $o_0,o_1,o_2$；动作、奖励、`frame_index`、时间戳等的末项复制一次 | [_compile_episode_data](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L813) 用 `d+2` 帧对齐，统一 `index` 递增。复制项若再当真实转移求和会重复计算末步 |
| `eval.recording=true` 的数据集 | 两条记录 $(o_0,a_0,r_0)$ 和 $(o_1,a_1,r_1)$，第二条 `next.done=True` | [_build_raw_frame](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L128) 取动作前的原始环境观测、转换完的环境动作和该步结果。结束时 `save_episode()`，无额外末观测行 |
| 实际环境视频 | $o_0,o_1$ 对应的两帧 | [回调先采初始帧](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L245)，之后每步都采；[写视频](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L690)取 `[:d+1]`，右端排除，终止动作产生的 $o_2$ 没写入 |

所以一次动作就成功的回合，普通视频可能只展示初始画面。判定动作结果时可追踪 `latest` 的终态或直接获取完整回合观测。另一个容易混淆的地方是最后一批：`per_episode` 和分数切到 $N$；`episodes` 编译整批，普通视频受渲染上限控制，二者都可能含额外回合。上面的 $N=5,B=2$ 例子，若视频上限为 10，可以生成 6 条普通视频。多任务入口中的 [eval_one](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1048)只提取指标、逐回合明细和路径；需要内存中的 `episodes` 时应从单任务 `eval_policy` 取。

[独立入口](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L932)默认每个任务最多渲染 10 条普通视频。启用录制后，它把普通视频上限置 0、`videos_dir` 置空，改用 `recordings/`。`run_one` 按 [`{task_group}_{task_id}`](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1086) 分目录；多行时再按 `env_i` 分数据集。[eval_policy](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L580)跨批复用每行的数据集，只把最后一批中要保留的行传给 `rollout`，在 `finally` 中完成写入，正常退出后可推送非空数据集。直接调用 `rollout` 时，如果由它自己创建数据集，则由它负责结束写入。录制用 `task_description` 的首行给这一批所有行标注任务，而策略推理每一步按行读取文本。若同一任务各行有不同语言指令，应核对录制后的 `task`。

世界模型还有独立的预测视频路径：[回调](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L565)读取并清掉 `last_predicted_latents`，在[整批结束时](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L716)沿维度 2 拼接，再调用策略提供的解码方法。每个有预测的批次走一次写入，计数和普通视频分开。若策略配置开启 `save_predicted_video`，即使调用方没显式传真也会启用；这与独立入口的录制模式组合时，因 `videos_dir=None` 触发[目录检查](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L559)。预测视频用于查看模型预测的场景，成功标签来自真实执行的环境步。

## 从逐回合列表读回报告

[单任务函数的返回值](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L762)有 `per_episode` 和 `aggregated`。`eval_one` 把逐回合字段抽成几个列表，`run_one` 加回套件和任务 ID。`eval_policy_all` 在[聚合时](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1162)把这些列表分别追加到套件和全局累积器。即使只选了一个任务，独立命令最终写出的仍是多任务结构：

| 在 `eval_info.json` 中查找 | 回答的问题 |
|---|---|
| `per_task[j].task_group`、`task_id` | 哪一个具体任务？ |
| `per_task[j].metrics.per_episode[i]` | 第 $i$ 回合的 `seed`、`success`、`sum_reward`、`max_reward` 以及可选 `metrics` 是什么？ |
| `per_task[j].metrics.successes`、`sum_rewards`、`max_rewards` | 哪些原始列表进入套件和全局汇总？ |
| `per_task[j].n_success`、`n_episodes`、`pc_success`、`pc_success_ci95` | 该任务的成功数、分母、百分比、95% Wilson 区间是多少？ |
| `per_group[套件]`、`overall` | 合并回合后的上述统计、两种平均奖励和视频路径；全局还含 `eval_s` 和 `eval_ep_s` |

[任务摘要](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1123)按 `successes` 算计数；[套件与全局](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L1255)按 `sum_rewards` 的长度报回合数，按成功列表算区间。标准路径中两者都从同一组 `per_episode` 产生。若自行扩展任务返回值，应保证三个列表逐行对齐。额外 `metrics` 保留在回合明细，汇总时不会自动给不同基准的“进度”求统一平均。

全局 `eval_s` 从进入 `eval_policy_all` 开始，包括延迟创建、环境通信、推理、任务关闭以及等待视频线程等时间；进入该函数前已经完成的模型加载和环境准备不在里面。`eval_ep_s` 以全局用时除以纳入统计的回合数。并行任务下，它衡量摊到每回合的墙钟时间，直接拿它估计一台机械臂完成一个任务的延迟会偏低。

最后，[eval_main](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L972)关闭环境，若有 `latest` 则按每任务最后一批首行的文字写 `task_descriptions.json`，再写 `eval_info.json`。持续集成的[指标提取脚本](../../../lerobot/scripts/ci/parse_eval_metrics.py#L61)兼容 `aggregated` 和 `overall`，保留成功率、回合数、平均总奖励、耗时等字段，并[另记 `smoke`](../../../lerobot/scripts/ci/parse_eval_metrics.py#L129)。要复核置信区间、排查特定初态或重算自定义指标，保留原始的 `eval_info.json`、任务配置和仿真器版本。
