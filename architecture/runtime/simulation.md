# 仿真环境：同一个任务怎样在本地、工作进程和环境服务中运行
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/runtime/evaluation|下一章：仿真评测]]

评测一个 LIBERO 任务时，策略每步只需提交形状为 `[B,7]` 的动作，拿回相机图像、状态、奖励和结束标志。换到独立的仿真器镜像里运行，策略仍然走这套接口。真正需要跨边界保留的是：**每一列动作的物理含义、每一行回合的生命周期，以及这次 `step` 究竟推进了哪一个环境**。

LeRobot 0.7.2 把这些职责分给三个包。`envs` 把用户配置和策略要求接到环境上；`sim` 管理仿真器、批量执行和结果快照；`env_server` 把同一个本地向量环境放在另一个进程或镜像中，对外提供会话。[[architecture/runtime/evaluation|评测循环]]负责选择动作、定义评测预算并统计回合。另一条入口是 `SimRobot`，它把一行仿真环境接给机器人控制循环。

## 先分清套件、任务和回合

设 `env.type=libero`，`env.task=libero_spatial,libero_object`，`env.task_ids=[5,2,5]`，`eval.batch_size=2`。这里有三层索引：

```text
make_env(...)
├─ libero_spatial
│  ├─ 2 → 向量环境，行 0、1 各跑一个回合
│  └─ 5 → 向量环境，行 0、1 各跑一个回合
└─ libero_object
   ├─ 2 → 向量环境，行 0、1 各跑一个回合
   └─ 5 → 向量环境，行 0、1 各跑一个回合
```

[LIBERO 的筛选函数](../../../lerobot/src/lerobot/sim/integrations/libero.py#L72)对每个套件分别检查 ID 范围、去重、排序。这里假定两个套件都包含 2 和 5；[环境工厂](../../../lerobot/src/lerobot/envs/factory.py#L119)最后给出四个向量环境。每个任务若评 5 回合，四个任务合计记 20 回合；每个任务跑 3 批，实际启动 24 回合。默认一次评一个任务，因此 4 个向量环境对象也不意味着同时占用 8 个渲染实例。

`task` 在不同层的含义需要结合对象读。配置里的 `task` 通常选择一个或多个套件；描述符的 `tasks` 是 `{套件名: [任务 ID, ...]}`；[向量环境的 `call("task")`](../../../lerobot/src/lerobot/sim/local_vector_env.py#L434)返回套件名，`call("task_description")` 取最近快照中的逐行任务文字。语言策略优先用后者。同一套件内不同 ID 可以有不同指令，同一任务的指令也可在重置时随场景改变。

```mermaid
flowchart TD
    A["EnvConfig"] --> B{"make_env 或 make_task_env"}
    B -->|"make_env 且 EnvHub 原生批量"| P["仓库 make_env 直接返回环境"]
    B -->|"标准路径"| C["cfg.sim_settings()"]
    C -->|"本地"| D["SimSettings → LocalVectorEnv"]
    C -->|"配置了 server"| E["describe → RemoteVectorEnv"]
    E -->|"首次 reset 打开会话"| F["EnvServer → 会话内的 LocalVectorEnv"]
    D --> G["按集成选择 env_fns 或 vector_env_fns"]
    F --> G
    G --> H["按套件解析 SimConfig，建立 EnvDescriptor"]
    H --> I["实例化、重置、步进 → StepResult"]
    I --> J["评测循环或 SimRobot"]
    P --> K["评测循环，使用仓库自身批处理行为"]
```

[make_env_config](../../../lerobot/src/lerobot/envs/factory.py#L42)从 `EnvConfig` 的注册项取类；[make_env](../../../lerobot/src/lerobot/envs/factory.py#L79)检查 `n_envs≥1`，拒绝直接传仓库字符串和仍覆盖旧 `create_envs()` 的配置。它先取得第一个套件的描述符和创建单个任务的函数，再展开任务。构造过程中用 `ExitStack` 登记每个已返回环境的 `close`；全部成功才把资源交给调用方。若只需一个任务，[make_task_env](../../../lerobot/src/lerobot/envs/factory.py#L134)直接走标准工厂，从指定套件或首个套件中取给定 ID；未指定 ID 就取列表首项。上例是 2。

[gym_manipulator](../../../lerobot/src/lerobot/envs/configs.py#L308)也在配置注册表中，但其 `sim_settings()` 明确拒绝仿真工厂调用。它包含实体机器人和遥操作器配置，走 [[architecture/training/reinforcement|强化学习的机器人环境]]。因此查“这个环境怎么创建”时要继续看到具体的 `sim_settings()`。

## 从配置推到可执行的描述符

### 两个同名方法各做一件事

以 LIBERO 为例，[配置侧 `LiberoEnvConfig.sim_settings()`](../../../lerobot/src/lerobot/envs/configs.py#L371)把 `task`、`type`、`fps` 和 `kwargs` 拼成普通字典。相机名、是否使用初态、`control_mode`、回合长度等放在 `kwargs` 下；图像宽高、`task_ids`、`hard_reset`、`control_freq` 等在 `kwargs.gym_kwargs` 下。这个结构也可以直接对照[服务端 YAML 的 `sim` 节](../../../lerobot/docker/sim/configs/libero.yaml#L3)。

`SimSettings` 保存尚未补齐的配置。[SimConfig.resolve](../../../lerobot/src/lerobot/sim/config.py#L90)按 `type` 导入 `lerobot.sim.integrations.<type>`，调用集成侧 `sim_settings(suite, **settings.kwargs)`，再让配置中非 `None` 的字段覆盖声明。仍缺失的值由 `SimConfig` 的默认值补齐。`task=None` 会被规范成空串，空串如何展开由集成决定。`kwargs` 传给实际工厂；[顶层控制字段](../../../lerobot/src/lerobot/sim/config.py#L59)则参与生成描述符。

这层区分直接影响控制语义。[LIBERO 的集成声明](../../../lerobot/src/lerobot/sim/integrations/libero.py#L545)把 `kwargs.control_mode=relative` 映射为描述符中的 `delta`，把 `absolute` 映射为 `eef_pose`。实际控制器在[重置结束时](../../../lerobot/src/lerobot/sim/integrations/libero.py#L390)根据 **`kwargs` 中传下去的值**切换 `use_delta`。独立写服务配置时，若只在 `sim.control_mode` 改成 `eef_pose`，却保留 `sim.kwargs.control_mode=relative`，描述符与实际控制器就会相互矛盾。两边动作宽度都是 7，按形状检查发现不了这个错误。

`fps` 也要追踪其来源。[LIBERO 配置](../../../lerobot/src/lerobot/envs/configs.py#L357)将它同时传给 `control_freq` 和外层设置；[Meta-World 配置](../../../lerobot/src/lerobot/envs/configs.py#L407)只传 `gym_kwargs`，控制频率从集成声明取 80。RoboWild 按具体套件求控制频率。若某个 `EnvConfig` 里存在一个 `fps` 字段，实际生效路径仍以它返回的设置和对应集成的代码为准。

### `EnvDescriptor` 究竟保证了什么

[EnvDescriptor](../../../lerobot/src/lerobot/sim/types.py#L29)保存单环境观测 `features`、一维 `action_feature`、控制方式、频率、语义版本、任务目录、回合上限、机器人类型和解析后的配置。它描述单行；批维在构造向量空间时另加。单个 [FeatureSpec](../../../lerobot/src/lerobot/utils/feature_spec.py#L34)检查名字、形状、数据类型、模态、分量名和语义约定。RGB 必须为 HWC、3 通道、`uint8`；给定分量名时，数量要和一维长度一致且各名唯一。

| 数据 | 如何进入描述符 | 读者容易遗漏的条件 |
|---|---|---|
| 图像 | [公共观测转换](../../../lerobot/src/lerobot/sim/integrations/utils.py#L28)把单图 `pixels` 映成 `observation.image`，字典下的相机映成 `observation.images.<名>` | `pixels` 中的图逐张检查 HWC 和类型；LIBERO 还翻转高宽两轴。到策略侧才转换为 BCHW 浮点图 |
| 状态 | `agent_pos` → `observation.state`，`environment_state` → `observation.environment_state`；其余顶层数组补 `observation.` 前缀并转 `float32` | 其余嵌套字典没有通用展平规则。自定义 `robot_state` 应像 LIBERO 那样先显式选分量；把图像放到任意顶层数组键下会落到浮点数组分支 |
| 动作 | [_describe](../../../lerobot/src/lerobot/sim/local_vector_env.py#L227)要求一维动作，类型统一为 `float32`，未命名时生成 `command_0` 等 | 描述符生成的 [Box](../../../lerobot/src/lerobot/sim/types.py#L89)上下界为无穷。`validate_array` 检查形状、类型和有限性，具体仿真器的物理范围要在控制路径里另行处理 |
| 控制方式与语义 | [SimConfig](../../../lerobot/src/lerobot/sim/config.py#L71)接受 `position`、`delta`、`eef_pose`；缺省语义名为 `<type>-<控制方式>-v1`，下划线换成连字符 | 有序分量与语义名同样进入各个特征。宽度相同的左右臂互换，若如实更新名称，就能在跨套件检查时检出 |

[schema_difference](../../../lerobot/src/lerobot/sim/types.py#L93)按特征名匹配，比较 `control_mode` 和每个 `FeatureSpec` 的全部字段。字典键的排列顺序可变，单个向量内的分量顺序却属于契约。`fps`、任务表、回合上限、`robot_type` 和配置字典没有逐项纳入这次比较。于是同一机器人、相同列定义可跨不同控制频率的套件运行；若策略的 16 步动作块原先覆盖 3.2 秒，在 2.5 Hz 下会覆盖 6.4 秒。通过特征检查后仍须核对时间尺度。

同一个描述符还会被[转换成策略特征](../../../lerobot/src/lerobot/envs/factory.py#L257)：RGB 标为 `VISUAL`，`observation.environment_state` 标为 `ENV`，其他数值观测标为 `STATE`，动作标为 `ACTION`。到这里图像仍是通道在后的布局。用于检查点匹配时才[换成通道在前](../../../lerobot/src/lerobot/envs/utils.py#L169)，再考虑环境处理器与重命名。两项检查各有对象：套件之间必须匹配仿真特征；检查点需要匹配处理之后的输入与发回仿真的动作。

### 何时创建昂贵的仿真资源

[LocalVectorEnv 构造函数](../../../lerobot/src/lerobot/sim/local_vector_env.py#L328)先拿到工厂映射，选择一个套件中的一个任务，再调用 [_first_descriptor](../../../lerobot/src/lerobot/sim/local_vector_env.py#L514)。这里有三条路径：

1. 套件声明了 `features`：直接按[声明的键和形状](../../../lerobot/src/lerobot/sim/local_vector_env.py#L261)描述单行。图像键按 `uint8`，其他观测按 `float32`。有参照描述符就借用其步数上限，否则临时使用 500。
2. 套件没声明形状，但工厂传入了首套件的描述符：借用形状和类型，配上当前套件自己的设置。先检查声明层能发现的差异。
3. 两者都没有：现在就启动选定任务的实例，取第一行的观测空间样本，经过同一个 `canonical_observation` 推出形状和类型。要求观测空间为 `Dict`，动作为一维 `Box`。从空间采样不消费一次真正的回合重置。

[本地工厂](../../../lerobot/src/lerobot/envs/factory.py#L232)复用用于取得首个描述符的环境。后续不同任务先持有工厂，第一次 `reset` 或读取 `_max_episode_steps` 时才可能调用 [_build](../../../lerobot/src/lerobot/sim/local_vector_env.py#L468)。它用实际建出的空间再检查一次，若不符就关闭实例并抛错；匹配后更新为本任务的实际步数上限。各行从包装器或属性读取 `_max_episode_steps`，缺失时警告并采用 500。`call("_max_episode_steps")` 对外重复第一行的上限，因此同一任务内每行最好有一致的时限。

“建出实例”还有下一层。以 [LiberoEnv._ensure_env](../../../lerobot/src/lerobot/sim/integrations/libero.py#L294) 为例，Python 包装对象已经能声明空间，真正的离屏渲染器到第一次重置时才创建。这样图形上下文属于执行仿真的进程。反过来，EnvHub 的旧式 `make_env` 适配可能为提取工厂临时建出整个向量环境。估计启动时间时，应分别检查模块导入、工厂枚举、实例构造和首次重置。

## 各个集成差在哪里

`sim/integrations` 的[公共约定](../../../lerobot/src/lerobot/sim/integrations/__init__.py#L15)给出两种工厂。`env_fns` 返回 `{套件: {ID: [单行工厂, ...]}}`；`vector_env_fns` 返回 `{套件: {ID: 一个整批工厂}}`。代码优先尝试后者，返回 `None` 才走前者。以下表格按配置入口的常用默认值整理；状态宽度指带状态的观测模式，频率指 LeRobot 描述符中的控制频率。

| 集成与任务展开 | 控制、状态和图像 | 重置、成功或兼容性要点 |
|---|---|---|
| [gym](../../../lerobot/src/lerobot/sim/integrations/gym.py#L29)：一个任务名对应 ID 0，按需导入 `gym_id` 斜杠前的包 | [ALOHA](../../../lerobot/src/lerobot/envs/configs.py#L187) 50 Hz、14 个关节位置、400 步；[PushT](../../../lerobot/src/lerobot/envs/configs.py#L212) 10 Hz、二维位置、300 步 | 两者用 `position`，可覆盖指令；默认指令取自[参考数据集的任务文本](../../../lerobot/src/lerobot/envs/configs.py#L175)。成功依赖底层 `info` |
| [libero](../../../lerobot/src/lerobot/sim/integrations/libero.py#L481)：逗号分隔套件，保留筛选后的原任务 ID | 20 Hz，状态 8，动作 7；默认 360×360 双相机 `image`、`image2`，增量或绝对末端位姿 | 按行轮换初态，等待稳定，再用 `check_success()`；[上限](../../../lerobot/src/lerobot/sim/integrations/libero.py#L134)分别为 spatial/object 280、goal 300、10 为 520、90 为 400 |
| [libero_plus](../../../lerobot/src/lerobot/sim/integrations/libero_plus.py#L20)：复用 LIBERO 工厂并强制 `is_libero_plus=True` | [配置默认](../../../lerobot/src/lerobot/envs/configs.py#L627)选 `libero_spatial`；观测转换与控制沿用 LIBERO | [额外物体布局](../../../lerobot/src/lerobot/sim/integrations/libero.py#L103)从 `libero_newobj` 取并整成单行；其他扰动按文件名去掉语言、视角、灯光或桌面后缀取基础初态 |
| [robocerebra](../../../lerobot/src/lerobot/sim/integrations/robocerebra.py#L15)：直接复用 LIBERO 的三个入口 | [配置](../../../lerobot/src/lerobot/envs/configs.py#L651)默认 `libero_10`，256×256，腕部相机名为 `wrist_image` | 相机映射在配置层指定；服务端需携带[同一映射](../../../lerobot/docker/sim/configs/robocerebra.yaml#L18)，单独看复用的模块找不到这项差异 |
| [metaworld](../../../lerobot/src/lerobot/sim/integrations/metaworld.py#L286)：难度组或单个任务，ID 按组内枚举 | 80 Hz，状态取前 4 项，动作是 XYZ 增量加夹爪；`corner2` 图像[双轴翻转](../../../lerobot/src/lerobot/sim/integrations/metaworld.py#L178) | 创建 MT1 时用 42 和首个训练任务，再开启重置随机化；[逐回合重置与 step](../../../lerobot/src/lerobot/sim/integrations/metaworld.py#L223)传入种子，`info.success` 或底层结束可终止，保留截断 |
| [robocasa](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L356)：每个厨房任务名各为一组、ID 0 | 20 Hz，16 维状态、12 维动作；保留三个原始相机名。默认物体库 `lightwheel` | [时限](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L171)取显式长度或任务注册值；[重置](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L265)对传入种子再加行号，刷新语言指令，成功读 `info.success` |
| [vlabench](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L529)：`primitive`、`composite` 或单任务，按组内枚举 | 10 Hz，状态和动作各 7 维，位置相对机器人底座，姿态用外旋 xyz 欧拉角，三路图像；[缺失图像补黑](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L317) | 由任务的 `should_terminate_episode` 判成功；加载场景的物理异常和步进时的异常分开处理 |
| [robotwin](../../../lerobot/src/lerobot/sim/integrations/robotwin.py#L611)：校验任务名，每个任务一组、ID 0 | 25 Hz，14 维双臂状态；`joint` 动作 14 维，`ee` 动作 16 维；[默认三路 240×320](../../../lerobot/src/lerobot/envs/configs.py#L677) | [重置](../../../lerobot/src/lerobot/sim/integrations/robotwin.py#L495)优先使用显式种子，否则用逐批递增下标。先读 `eval_success`，再尝试 `check_success()`；命中即得 1、终止，时限独立判断 |
| [robomme](../../../lerobot/src/lerobot/sim/integrations/robomme.py#L237)：每个任务名一组，可给多个 `task_ids`，默认 `[0]` | 10 Hz，7 关节加夹爪，动作可为 8 维 `joint_angle` 或 7 维末端位姿；[两路 256×256](../../../lerobot/src/lerobot/sim/integrations/robomme.py#L103) | 每行绑定 `episode_idx=task_id+i`。每次[重置先释放旧实例](../../../lerobot/src/lerobot/sim/integrations/robomme.py#L121)，从指定数据划分重建同一编号；取 `task_goal`，`status=="success"` 计成功 |
| [robolab](../../../lerobot/src/lerobot/sim/integrations/robolab.py#L186)：每个任务一个整批工厂，空任务串取排序后的任务表 | [15 Hz](../../../lerobot/src/lerobot/sim/integrations/robolab.py#L44)，DROID 的 7 个关节目标加夹爪；相机按预设选择，可在 GPU 上缩放 | [共享一个世界](../../../lerobot/src/lerobot/sim/integrations/robolab.py#L152)，只用首个种子，先解冻再两次重置。冻结且结果为真才算成功终止，冻结且未成功则截断 |
| [robowild](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L376)：每个任务 ID 字符串对应一个整批工厂，内层 ID 为 0；需要场景资产 | [机器人布局](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L72)决定状态与命令宽度：Dexmate 25、Aloha 17、franka_mobile 12，含平面底座位姿。通常 5 Hz，`03-01` 到 `03-11` 为 2.5 Hz | [逐行重置和预热](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L296)，只对活动行评价；连续 10 步成功或时限那一步仍满足条件才记成功 |
| [envhub](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L225)：映射由环境仓库提供 | 标准路径可用单行工厂或整批工厂；[默认](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L37) 30 Hz、`position`、`envhub-v1` | 可改走本地 `use_native_batch`，这会绕过标准向量层。三条路径的责任划分见下文 |

### 套件名和任务 ID 如何造成结果错配

**Meta-World 有两套编号。** [配置表](../../../lerobot/src/lerobot/sim/integrations/metaworld_config.json#L65)中的 `push-v3` 全局编号是 38；它在 `hard` 组列表排第五。[工厂](../../../lerobot/src/lerobot/sim/integrations/metaworld.py#L310)使用 `enumerate(tasks)`，所以评测 `hard` 时它是 `hard/4`，单独评测 `metaworld-push-v3` 时又是 `metaworld-push-v3/0`。若跨实验按裸 ID 关联，可能把不同任务连在一起。应保留套件、ID 和解析后的任务名。

**RoboCasa 的任务组快捷方式跨层时会失配。** 集成内部的 [_resolve_tasks](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L76)能把 `atomic_seen`、`pretrain100` 等单个组名展开为任务名列表，并给出 `target` 或 `pretrain` 划分。但[工厂返回字典](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L398)以展开后的任务名为键。[通用 `make_env`](../../../lerobot/src/lerobot/envs/factory.py#L119)仍拿原始字符串作为套件选择器，若其中没有名为 `atomic_seen` 的键，[本地选择](../../../lerobot/src/lerobot/sim/local_vector_env.py#L343)会报未知任务。可直接使用具体任务名列表，并显式保持所需的 `split`；[仓库的服务配置](../../../lerobot/docker/sim/configs/robocasa.yaml#L5)就用具体任务名列出可服务的范围。

### 沿着数组的每一列还原控制语义

**LIBERO：姿态与图像在集成层转换。** [观测适配](../../../lerobot/src/lerobot/sim/integrations/libero.py#L40)取末端位置 3、`xyzw` 四元数转成的轴角 3、左右夹爪位置 2。对四元数 $(v,w)$，先把 $w$ 限到 $[-1,1]$，再令 $d=\sqrt{\max(1-w^2,0)}$；当 $d>10^{-10}$ 时返回 $2\arccos(w)v/d$，否则返回零向量。`pixels_agent_pos` 才有这 8 维，`pixels` 只保留图。所有相机均旋转 180° 后进入标准观测。某策略若训练时腕部朝向相反，调整应放在与该策略配对的环境处理器中。参见 [[algorithms/vla/xvla|XVLA 的状态与相机表示]]。

**RoboCasa：12 维向量内部已经分成五段。** [convert_action](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L115)用 `[0:4]` 控制底座、`[4:5]` 表示控制器模式、`[5:8]` 和 `[8:11]` 表示末端位置与旋转、`[11:12]` 表示闭合夹爪。16 维[状态](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L238)按底座位置 3、四元数 4、相对末端位置 3、相对四元数 4、双指 2 拼接，缺失分段可被零向量补齐。若新版本工具包换了键名，维度仍可能完全正确，应检查逐段值是否一直为零。

**VLABench：动作模式名与实际分支。** [step](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L457)接受 `eef`、`joint`、`delta_eef` 三个名字，随后统一调用 [_build_ctrl_from_action](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L369)。后者按**长度**分支。动作长度与 `ctrl_dim` 一致就直通；否则 7 维走末端位姿到关节控制的转换。标准环境[对外声明 7 维](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L189)，默认 Franka 底层控制宽度为 9。因此只改 `action_mode` 字符串不会让标准向量层接收 9 维关节命令，也不会主动把增量加到当前末端。

在这条 7→9 路径里，位置加回机器人底座世界坐标，欧拉角转成 `wxyz` 四元数，逆运动学最多求解 100 步，取前 7 个关节目标。夹爪 $g$ 先截到 $[0,1]$，再用 $0.04g$ 填两个手指。例如底座为 `(0,-0.4,0.78)`，策略给位置 `(0.2,0.1,0.15)` 和 $g=0.5$，则世界目标为 `(0.2,-0.3,0.93)`，手指各 `0.02`。加载场景时遇到 `PhysicsError`，[_ensure_env](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L198)最多尝试 20 次，并在失败后重新播种全局随机数；步进时发生同类错误则[以失败终止本回合](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L477)，下一次重置才重建。这也解释了为何仅凭用户种子未必能还原初始化失败后的布局。

**RoboTwin：参考位姿是回合起点。** `ee` 模式每臂 8 维，顺序为位置、`xyzw` 四元数、夹爪。重置时读出起始末端位姿，随后[每次合成](../../../lerobot/src/lerobot/sim/integrations/robotwin.py#L74)都计算 $p_0+\Delta p$ 和 $R_0R_\Delta$，夹爪直接取预测值。若起点 $x_0=0.4$，两步给出偏移 `0.1,0.2`，目标依次为 `0.5,0.6`，按上一帧累加会走到 `0.7`。[集成声明](../../../lerobot/src/lerobot/sim/integrations/robotwin.py#L664)在这个模式仍标 `position` 且未给专门的动作分量名，描述符由通用逻辑生成 `command_i`；实际语义还要读 `action_mode` 和合成函数。两种模式的状态都取[14 维关节向量](../../../lerobot/src/lerobot/sim/integrations/robotwin.py#L452)，缺失相机可补黑、关节向量不足可补零。

## 一次批量重置到底选择了哪些场景

[LocalVectorEnv.reset](../../../lerobot/src/lerobot/sim/local_vector_env.py#L384)只做整批重置。非空 `options` 会被拒绝；传整数 $s$ 就扩成 $s+i$，传列表就检查与批宽一致，缺省是每行 `None`。随后先建实例，再[分发重置](../../../lerobot/src/lerobot/sim/local_vector_env.py#L543)，从返回值取观测，逐行转换为标准键，创建全新的 `_LastStep`，清零 `elapsed_steps`，生成第一份快照。原始 `reset` 返回的 `info` 不会整体透传；如果上游在其中放了任务文本，集成要像 RoboMME 那样先写回 `task_description`。

令 $B=2$，评测器依次传 `[1000,1001]`、`[1002,1003]`、`[1004,1005]`。以下是各集成真正使用这些请求的方式：

| 集成 | 批 0 | 批 1 | 批 2 |
|---|---|---|---|
| LIBERO，开启初态、假设有 5 个 | 初态编号 0、1 | 2、3 | 4、0 |
| RoboCasa | 内层种子 1000、1002 | 1002、1004 | 1004、1006 |
| RoboMME，`task_id=3` | 数据回合 3、4 | 3、4 | 3、4 |
| RoboLab | 世界种子 1000 | 1002 | 1004 |

LIBERO 在[建立单行工厂](../../../lerobot/src/lerobot/sim/integrations/libero.py#L455)时传入 `episode_index=i` 和 `n_envs=B`；[实例](../../../lerobot/src/lerobot/sim/integrations/libero.py#L203)用前者初始化下标，后者作为步长。[每次 reset](../../../lerobot/src/lerobot/sim/integrations/libero.py#L375)既给内部环境设种子，也按 $(i+bB)\bmod M$ 载入初态，然后下标加 $B$。默认再执行 10 步 `[0,0,0,0,0,0,-1]` 让物体稳定。这些步属于重置过程，外层计数从 0 开始。`hard_reset=False` 要求 `init_states=True`；[创建渲染器时的注释](../../../lerobot/src/lerobot/sim/integrations/libero.py#L303)说明软重置会省掉重建，稳定过程却可能改变观测。对比实验应保持这两个开关一致。

RoboCasa 在[工厂中绑定行号](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L337)，[重置时再加一次](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L274)。评测器已经按行递增种子，于是内层得到 $s_0+bB+2i$，相邻批可以出现相同的内层种子。RoboMME 的[工厂绑定](../../../lerobot/src/lerobot/sim/integrations/robomme.py#L223)则固定了数据记录编号。若目标是比较覆盖了多少独立初态，应保留这些编号、批宽和重置规则，详见 [[algorithms/evaluation/metrics|初态配对与统计不确定性]]。

## 一次步进如何保持批宽

[LocalVectorEnv.step](../../../lerobot/src/lerobot/sim/local_vector_env.py#L405)要求先有重置产生的 `_last`。动作先转 `float32`，再按 `[B,A]` 和有限性检查**整批**，包括已结束的行。若在冻结行填 `NaN` 充当占位符，仍会在[数组检查](../../../lerobot/src/lerobot/utils/feature_spec.py#L64)处被拒绝。

每行状态是 `_LastStep(obs,reward,terminated,truncated,is_success,metrics)`，`done` 为 `terminated or truncated`。下一步开始时，已结束的行只把奖励改为 0，保留末观测、成功标志、终止类型、指标和步数。活动行各步进一次，计数加 1，`truncated` 取底层截断和达到本行时限的逻辑或，所以**终止和截断可以同时为真**。`is_success` 取本步上报值，`metrics` 按键覆盖此前值。活动行中途报过成功，后来又变成假，末快照与评测器的“曾经成功”就可能不同。

| 执行方式 | `reset` / `step` 如何发出 | 已结束行的处理 |
|---|---|---|
| 单行工厂，同进程 | 当前进程依次调用各实例 | 只对 `running` 列表中的行调用 `step` |
| 单行工厂，多进程 | 每个实例一个 `_ProcessEnv`，先向全部活动行发送命令，再依序接收 | 已结束行的进程继续存在，直到整批重置或关闭 |
| 整批工厂 | 每个任务一个向量环境，直接或通过一个工作进程，一次传入所有动作 | 至少一行活动时整批调用，只取活动行结果；若全部结束则跳过。底层如何维持物理状态由集成负责 |

整批工厂创建的向量环境要明确[关闭自动重置](../../../lerobot/src/lerobot/sim/local_vector_env.py#L95)，并在[构建时验证 `num_envs`](../../../lerobot/src/lerobot/sim/local_vector_env.py#L485)。同进程整批仿真可能共享并复写观测缓冲区，故在一行终止或截断时[复制它的观测](../../../lerobot/src/lerobot/sim/local_vector_env.py#L420)。否则下次为其他行步进时，第一行已经完成的末帧也可能改变。RoboWild 还会[保持结束行上次的命令](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L325)，只把活动行 ID 交给内部评价器。

多进程实现走[自有工作进程与管道](../../../lerobot/src/lerobot/sim/local_vector_env.py#L110)，优先用 `forkserver`，不可用时选 `spawn`。主进程一次创建整批工作进程后再等 `ready`，读取空间和属性；每次重置还刷新 `task_description`、`task`、`num_envs` 和时限。若在 `step()` 中途才修改某个进程内的 `task_description`，父进程的缓存不会逐步刷新。工作进程回传异常堆栈，管道断开则报告进程退出码。[关闭时](../../../lerobot/src/lerobot/sim/local_vector_env.py#L615)先向所有进程发关闭请求，再逐个释放，单进程[等待 10 秒后仍在运行就终止](../../../lerobot/src/lerobot/sim/local_vector_env.py#L218)。

每次完成后，[_snapshot](../../../lerobot/src/lerobot/sim/local_vector_env.py#L591)将单行观测按键堆叠，任务文字优先取 `task_description`，再取实例的 `task` 或套件名；整批工厂会把同一描述复制 $B$ 份。奖励为 `[B] float32`，三个标志为 `[B] bool`，步数为 `[B] int64`，额外指标为逐键 `[B] float32`。`latest` 指向这份 [StepResult](../../../lerobot/src/lerobot/sim/types.py#L125)，`render()` 取第一路四维 `uint8` 批图的逐行副本。重复渲染或读取观测不会推进时间；没有 RGB 观测时调用 `frames()` 会报错。

## EnvHub：谁拥有这批环境

[HubEnvConfig](../../../lerobot/src/lerobot/envs/configs.py#L114)有 `hub_path`、`trust_remote_code`、`make_env_kwargs` 和 `use_native_batch`。标准路径按 `sim.type=envhub` 进入集成；若由环境服务运行，客户端可省略仓库路径，实际代码在服务端加载。

加载器[解析 `组织/仓库@版本:相对文件`](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L58)，文件名默认为 `env.py`。本地目录和远程仓库都要求执行端明确授权。远程走 `repo_type="space"` 的完整快照，使场景、模型和配置与入口文件处于同一版本。[模块缓存](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L141)按真实路径、纳秒修改时间和大小区分，作用域是进程。一个模块里的全局仿真应用可以被同进程后续任务复用；更换工作进程就会重新加载。

| 仓库提供的入口 | 哪一层组批 | 实际创建和回收行为 |
|---|---|---|
| 标准路径，只有 `make_env` | [env_fns](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L225)先以 `use_async_envs=False` 调仓库，再由 `LocalVectorEnv` 决定是否并行 | 返回单个环境时先取名称、关闭样本，再为每行用 `n_envs=1` 重建。返回向量环境时只接受**精确类型**为未包装的 `SyncVectorEnv` 或 `AsyncVectorEnv`，取出恰好 $B$ 个 `env_fns` 后关闭临时对象。这个入口不会自动把 `task` 参数转交给仓库的 `make_env` |
| 标准路径，有 `vector_env_fns` | [优先走整批工厂](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L249)，由仓库实现一次推进整批，外层仍管理终态和描述符 | 枚举阶段传 `task`、`n_envs` 和 `make_env_kwargs`；执行阶段[在实际进程中重新取工厂](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L274)，以免把正在运行的模拟器随模块状态一起序列化 |
| `use_native_batch=True` | [make_env 提前分支](../../../lerobot/src/lerobot/envs/factory.py#L152)，调用仓库自己的 `make_env` | 只用于本地批量路径。已有映射直接返回，单个向量环境放进 `{套件: {0: 环境}}`，单个普通环境则[包成一行同步向量环境](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L171)。实际批宽、自动重置、`info` 语义由返回对象决定 |

第三条路径中的 `use_native_batch` 与第二条路径的 `vector_env_fns` 都能利用设备侧批量仿真。区别是第二条仍接受 `LocalVectorEnv` 的空间检查、冻结和快照规则，也能放进服务端。第三条把 `use_async_envs` 直接传给仓库，实际返回值若没有描述符，评测就依赖配置声明的特征。`make_task_env`、`SimRobot` 和环境服务都要求走标准路径。

[Isaac Lab Arena 配置](../../../lerobot/src/lerobot/envs/configs.py#L496)和 [Unitree G1 MuJoCo 配置](../../../lerobot/src/lerobot/envs/configs.py#L591)是 `HubEnvConfig` 子类，默认选择第三条路径。工厂将子类配置作为 `cfg` 交给仓库，两者都拒绝额外的 `make_env_kwargs`。前者由配置声明状态和动作宽度，按 `state_keys`、`camera_keys` [构建环境处理器](../../../lerobot/src/lerobot/envs/configs.py#L563)；后者按末端执行器选择机器人模型，默认按是否发布相机图像决定是否打开窗口，同时要求发布图像和开窗口会报错。动力学与任务判断位于各自的环境仓库中。

对走标准路径的仓库，[sim_settings](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L293)接受 `fps`、`control_mode`、`semantics`、`state_names`、`action_names`、`robot_type`、`features`，未知键报错并给出相近名称。没有函数时仍读旧字典 `LEROBOT_SIM` 并发出弃用提示。仓库要新增一种特殊状态，需同时处理原始观测、公共转换后的键名和形状声明。单独在 `features` 中加一个嵌套对象，实际建环境时就可能在 `_build` 的复核处失败。

## 环境服务：隔离依赖，同时保留一步一答

把仿真器移到服务端，客户端保留策略、处理器与评测循环。传上去的是本步动作，传回来的是新的原始环境观测和回合结果。与 [[architecture/runtime/remote|远程策略推理]] 相比，两边持有的状态正好不同：环境服务持有场景、渲染器、初态游标和每行计数；策略的缓存、推理设备和评分仍留在评测端。两条路径共用 [[architecture/runtime/transport|传输与消息封装]]，环境服务有自己的版本和键空间。

### 隔离的边界在哪里

[启动脚本](../../../lerobot/src/lerobot/scripts/lerobot_env_server.py#L206)直接解析 `EnvServerLaunchConfig`。本地服务运行 `EnvServer.serve()`；收到退出信号先设置标志，由所有者循环执行清理。容器路径从 [Dockerfile.sim](../../../lerobot/docker/Dockerfile.sim#L400) 中选仿真器对应的原生阶段，再复制 `env_server`、`sim`、`transport`、`utils` 和服务入口等。服务公共层无需引入策略训练包，具体仿真器仍可带自己的计算依赖。[边界案例](../../../lerobot/tests/sim/test_boundaries.py#L27)约束共享仿真代码不按模拟器名字分支，`sim` 也不依赖部署或传输包。

服务 EnvHub 时，[启动配置](../../../lerobot/src/lerobot/scripts/lerobot_env_server.py#L80)要求在顶层显式给出 `trust_remote_code`，并在下载和构建之前核对。默认镜像可读取环境仓库的[系统与 Python 依赖清单](../../../lerobot/docker/Dockerfile.sim#L127)，也支持先构建仓库提供的 [`envhub.Dockerfile`](../../../lerobot/src/lerobot/scripts/lerobot_env_server.py#L176)。镜像中的环境目录为 `/envhub`。选用仓库代码前，应固定已审阅的版本，并同时查看构建文件和依赖清单。[Compose 配置](../../../lerobot/docker/sim/compose.server.yaml#L16)只读挂载服务配置，使用主机网络并开放 GPU；镜像隔离了依赖环境，仍需按代码实际拥有的网络与设备权限评估风险。

默认服务[监听 `tcp/127.0.0.1:7448`](../../../lerobot/src/lerobot/env_server/server.py#L117)，`deployment` 与 `sim.type` 必填；每会话最多 32 行，默认最多 1 个同时开放的会话。客户端服务名默认采用 `cfg.type`，也可指定 `server.deployment`。网络环境要求 TLS 或访问控制时，入口是[客户端的 `zenoh_config_path`](../../../lerobot/src/lerobot/envs/configs.py#L32)和[传输配置](../../../lerobot/src/lerobot/transport/zenoh.py#L75)。会话 ID 与世代号用于关联执行状态，身份和访问权限由网络配置处理。

### 从第一次 `describe` 到第二次 `reset`

服务[先打开端点，再构造一个启动环境](../../../lerobot/src/lerobot/env_server/server.py#L256)取得首个套件的描述符。若集成能声明形状，启动环境可暂缓实际构建；否则启动阶段就需要实例来读取空间。后续按套件[缓存描述符](../../../lerobot/src/lerobot/env_server/server.py#L373)。未知套件的 `describe` 可返回首套件的描述，真正的任务选择还会在客户端任务表与打开环境时检查。第一个会话若请求的批宽、套件、ID、并行方式都与启动环境一致就[复用该对象](../../../lerobot/src/lerobot/env_server/server.py#L444)，否则关闭它并按请求另建。

```mermaid
sequenceDiagram
    participant F as 环境工厂
    participant C as RemoteVectorEnv / EnvClient
    participant S as EnvServer
    participant L as LocalVectorEnv
    F->>S: DESCRIBE 指定套件
    S-->>F: DESCRIPTOR 部署、实例、任务和特征
    F->>C: 创建未开会话的向量环境
    C->>S: 首次 reset 时再次 DESCRIBE 确认实例
    C->>S: OPEN 任务、批宽、种子、编码
    S->>L: reset 全批
    S-->>C: ACCEPTED 会话、generation=0、描述符、首帧
    C->>S: 声明 client_alive
    C->>S: CONTROL step，generation=0
    S->>L: step 动作数组
    S-->>C: ACK 返回 StepResult
    C->>S: CONTROL reset，generation=0
    S->>L: reset 全批
    S-->>C: ACK 消息体含 generation=1 和新首帧
    C->>S: CONTROL close，generation=1
    S->>L: close
    S-->>C: ACK
```

图中两次 `describe` 各有用途。[工厂](../../../lerobot/src/lerobot/envs/factory.py#L181)用临时客户端读取任务目录并关闭探测连接，可以在加载模型之前做特征检查。`RemoteVectorEnv` 此时没有占用仿真会话。[首次 reset](../../../lerobot/src/lerobot/env_server/client.py#L355)调用 `client.open`，后者[再次查询](../../../lerobot/src/lerobot/env_server/client.py#L195)确定现在负责该部署的服务实例，再向该实例发 `OPEN`。服务端的 [_Session 构造函数](../../../lerobot/src/lerobot/env_server/server.py#L164)已经执行第一次重置，`ACCEPTED` 中带回首帧和实际步数上限。客户端直接使用这份结果。若再额外重置一次，LIBERO 会跳过第一批初态。

### 哪些差异会被拒绝

1. **命令与部署是否兼容。** [check_served](../../../lerobot/src/lerobot/envs/factory.py#L270)先递归统一元组和列表。客户端明确提供、值非 `None` 的顶层设置，除 `task` 和 `kwargs` 外，差异会报错。套件和任务 ID 以服务描述符的任务表为准。`kwargs` 只对客户端给出的键比较，通常仅警告；`hub_path`、`trust_remote_code` 由服务端管理，跳过比较。
2. **套件之间是否可共用策略。** 首次遇到新套件，工厂按 `schema_difference` 与第一套件比。`EnvClient.open` 还要把刚查到的描述与 `ACCEPTED` 中实际环境描述再比一次；不相容时关闭传输并报 `INCOMPATIBLE`。
3. **每个数据包是否和描述相符。** 服务端[检查种子及动作](../../../lerobot/src/lerobot/env_server/server.py#L72)，动作必须与描述符和批宽一致。客户端在打开、重置和步进后调用 [validate_result](../../../lerobot/src/lerobot/env_server/protocol.py#L102)：观测键集合完全匹配，逐项检查含批维的形状、类型和浮点有限性，任务文字条数等于 $B$，奖励和各标志、步数必须具备规定的一维类型；指标逐键要求 `[B] float32` 且值有限。

例如客户端令 `env.task_ids=[2]`，它在 LIBERO 中进入 `kwargs.gym_kwargs`。若服务器发布了整个套件，`check_served` 对这一区别只会警告；随后 `make_env` [遍历服务描述符中这个套件的所有 ID](../../../lerobot/src/lerobot/envs/factory.py#L125)。要确保只评 ID 2，应在服务端同样设置筛选，或在只需单任务对象时使用 `make_task_env(..., task_id=2)`。类似地，客户端把 `relative` 改为 `absolute` 而服务端仍运行相对控制，也可能只产生参数差异警告。验收时应对照服务返回的 `config`、分量名和 `control_mode`。

### 消息如何防止旧回合的动作落到新回合

[环境协议版本](../../../lerobot/src/lerobot/env_server/protocol.py#L29)为 1。令部署前缀为 `lerobot/env/v1/deployments/{deployment}`，实例前缀在其后加 `/instances/{instance}`，会话前缀再加 `/sessions/{session}`。

| 键 | 请求与回包 | 状态变化 |
|---|---|---|
| 部署下的 `/describe`，或 `lerobot/env/v1/describe` | `DESCRIBE` → `DESCRIPTOR` | 发现部署与当前进程实例。指定部署超时可[改查公共入口](../../../lerobot/src/lerobot/env_server/client.py#L128)，据返回名区分部署错误和服务无应答 |
| 实例下的 `/open` | `OPEN` → `ACCEPTED` | 限制批宽、编码、种子、载荷和会话数；生成新会话，首次重置后世代为 0 |
| 会话下的 `/step` | `CONTROL` → `ACK` | 推进活动行，世代不变 |
| 会话下的 `/reset` | `CONTROL` → `ACK` | 成功重置后世代加 1，回包正文带回新值 |
| 会话下的 `/close` | `CONTROL` → `ACK` | 移除会话、关闭环境并撤销存活声明 |

每次请求还附带[消息封装](../../../lerobot/src/lerobot/transport/protocol/envelope.py#L73)中的 `instance_id`、`session_id`、`generation`、`request_id`。服务端在[分派](../../../lerobot/src/lerobot/env_server/server.py#L342)时检查键、消息种类、实例、会话前缀和世代；上一回合滞留的 `generation=0` 动作在重置到 1 后会收到 `STALE`。返回的[消息头复制原请求标识](../../../lerobot/src/lerobot/transport/protocol/envelope.py#L115)，因此重置的 ACK 头仍是旧世代，正文才是下一次要用的世代。客户端在[验证结果之后](../../../lerobot/src/lerobot/env_server/client.py#L238)更新自己的值。

`request_id` 用来关联单次应答，`generation` 仅在重置时递增。同一世代的两条 `step` 都可能是合法命令，服务端的分派函数没有按请求 ID 重放旧结果的缓存。若服务端已经推进仿真而回包丢失，再发同一动作会多走一步。[EnvClient](../../../lerobot/src/lerobot/env_server/client.py#L280)用锁串行请求、每次生成新的请求 ID，要求[恰好一份已校验的回包](../../../lerobot/src/lerobot/transport/protocol/client.py#L32)。`reset` 或 `step` 请求失败后，客户端将该会话标为失败，后续操作要求先关闭再重开。恢复时应把中断回合单独标记，从明确的初态重新开始。

### 慢、忙、断连与资源回收

- **慢启动。** 客户端默认握手期限 10 秒，工厂给普通请求 120 秒；开会话和重置的客户端期限取普通请求与套件 `setup_timeout_s` 的较大值。[RoboWild 声明](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L55)为 300 秒。服务端[注册查询通道](../../../lerobot/src/lerobot/env_server/server.py#L273)时，描述通道用 `request_timeout_s`，实例通道统一取它与启动环境设置期限的较大值。客户端等待和服务端请求句柄有各自的时限。
- **忙。** 服务端 `serve` 的所有者线程循环处理描述和会话请求，每轮每通道最多取 8 条，再回收离线会话。[会话数达到上限](../../../lerobot/src/lerobot/env_server/server.py#L422)时新会话收到 `BUSY`。提高 `max_sessions` 能让更多环境同时驻留，但各个请求仍由同一循环分派；某个昂贵的重置会推迟其他请求。标准远端工厂还要求 `max_parallel_tasks=1`。
- **执行失败。** [_Session.handle](../../../lerobot/src/lerobot/env_server/server.py#L187)先验证输入，再调用仿真器。格式不符会在步进前被拒绝；仿真器本身抛异常则记入 `failure`，后续重置与步进均被拒绝。即便服务端只拒绝了错误输入，标准客户端的 `request` 仍会把这次请求异常记作会话失败。
- **连接消失。** 首次重置完成后服务端才开始计算最初的客户端存活等待期，默认 10 秒。客户端取得会话后声明 `client_alive`。[服务端回收逻辑](../../../lerobot/src/lerobot/env_server/server.py#L461)处理三种情况：存活事件队列丢事件、已经出现的客户端离开、超过初始期限仍未出现。正常客户端[显式关闭](../../../lerobot/src/lerobot/env_server/client.py#L258)会请求 `close`；失败会话直接关闭传输，让服务端根据存活状态释放。

### 相机尺寸怎样限制 `batch_size`

服务端[打开会话前](../../../lerobot/src/lerobot/env_server/server.py#L389)按描述符估计一批观测的未压缩体积。设 $P$ 为两端 `max_payload_bytes` 的较小值。对观测特征 $f$，用 $b_f$ 表示每个元素占用的字节数：

$$
S(B)=B\sum_{f\in\mathrm{obs}}\left(b_f\prod_{j}\mathrm{shape}_{f,j}\right)+65536.
$$

最后的 64 KiB 是奖励、标志、任务文字和消息头等的预留空间。默认 $P=32\times1024^2=33554432$ 字节。`raw` 要求 $S(B)\le P$，`jpeg` 在这次检查中要求 $S(B)\le 2P$，因为[解码预算](../../../lerobot/src/lerobot/env_server/protocol.py#L37)为两倍。JPEG 只[逐帧编码描述符标为 RGB 的字段](../../../lerobot/src/lerobot/env_server/server.py#L218)，接收端把帧列表[重新堆成批](../../../lerobot/src/lerobot/env_server/protocol.py#L81)。压缩后实际消息仍受传输上限约束，图像像素也可能变化。

以 VLABench 默认三路 480×480 RGB 和 7 个 `float32` 状态为例，单行是 $3\times480\times480\times3+7\times4=2073628$ 字节。16 行加预留为 33,243,584 字节，能通过默认 `raw` 的预算检查；17 行为 35,317,212 字节，打开时已超限。32 行共 66,421,632 字节，低于 JPEG 解码预算 67,108,864 字节，仍须满足实际编码长度和服务端批宽上限。若要保持原始像素，可减小批宽或同时调整两端载荷配置；若要在仿真器端缩图，则要把描述符中的尺寸同步改对。

## 同一环境换成机器人接口

[SimRobotConfig](../../../lerobot/src/lerobot/robots/sim_robot/config_sim_robot.py#L33)复用环境选择项，排除自身又嵌入 `RobotConfig` 的环境，避免在配置展开时递归。[SimRobot 初始化](../../../lerobot/src/lerobot/robots/sim_robot/sim_robot.py#L50)调用 `make_task_env` 得到批宽 1 的环境。它需要有分量名的 `observation.state`，将相机映射到 `observation.images.<相机名>`，按描述符声明机器人类型。只返回图像的环境可用于匹配的纯视觉策略评测，却会在这里因缺少可拆成机器人标量读数的状态而失败。

`connect()` 通过 `start_episode()` 建立第一帧。[get_observation](../../../lerobot/src/lerobot/robots/sim_robot/sim_robot.py#L132)读取最近结果的第 0 行，按状态分量名拆成浮点值并附带相机图像。[send_action](../../../lerobot/src/lerobot/robots/sim_robot/sim_robot.py#L143)检查命令键集合完全匹配，按描述符顺序装成 `[1,A]` 后推进一次。已经结束时，它仍会检查并返回命令字典，但跳过底层 `step`，`latest` 保留终止时的奖励和标志；开始新回合要显式 `start_episode()`。这与批量路径在其他行继续运行时把冻结行的后续奖励置零有区别。读图、等待和 `hold()` 都不推进仿真时间。控制循环的节拍与动作插值见 [[architecture/runtime/rollout|机器人执行循环]]。

## 改动集成时，从第一个出现差异的位置查起

| 观察到的差异 | 优先对照的对象 |
|---|---|
| 找到配置类型，却列不出任务 | `sim_settings()` 的 `type`、工厂映射的外层键、任务筛选后的第一个 ID。可用[筛选后首任务的案例](../../../lerobot/tests/sim/test_local_vector_env.py#L203)对照 |
| `describe` 成功，第一批 `reset` 才报形状错误 | 比较 `features` 声明、第一行空间样本经过 `canonical_observation` 后的结果和真实首帧。声明允许延后建环境，实际空间要在 `_build` 再核对 |
| 只有批量运行时末帧改变 | 查看整批仿真是否使用可复写缓冲区、结束时是否复制观测、是否关闭自动重置。参见[复用缓冲区的边界案例](../../../lerobot/tests/sim/test_local_vector_env.py#L348) |
| 远端第一次就跳过一个初态 | 检查 `OPEN` 已附带的首次重置结果，以及调用方是否重复发 `reset`。参见[首次重置案例](../../../lerobot/tests/env_server/test_env_server.py#L299) |
| 本地和远端的分数不同 | 先固定配置、种子和动作，逐步对比任务文字、观测、奖励、标志与步数，再检查处理器和策略。[已有对照脚本](../../../lerobot/scripts/ci/check_sim_parity.py#L34)用单行、种子 123 和同一批预生成动作比较本地与服务返回值；[观测容差](../../../lerobot/scripts/ci/check_sim_parity.py#L80)为 `rtol=0, atol=1e-6`，适合默认原始图像路径。改用 JPEG 时，应把像素压缩误差与控制结果分开分析 |
