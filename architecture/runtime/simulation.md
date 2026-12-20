# 仿真环境：任务装配、向量化执行与独立环境服务

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/runtime/index|仿真与部署卷]] · [[architecture/training/reinforcement|上一章：在线强化学习]] · [[architecture/runtime/evaluation|下一章：仿真评测]]

仿真环境接收策略输出的动作，推进物理场景，并在每一步返回观测、奖励与回合结束标志。LeRobot 0.7.2 通过 `envs` 的 `make_env` 和 `make_task_env` 选择任务，由 `sim` 管理仿真器与批量执行，独立部署时由 `env_server` 在服务端持有环境实例。上层的 [[architecture/runtime/evaluation|评测循环]] 负责选择动作、分配回合预算与汇总指标，机器人控制循环则通过 `SimRobot` 读写单行环境。

## 1. 系统边界与任务索引

向量环境每次 `step` 接收形状为 `[B,A]` 的动作，`B` 为批大小，`A` 为动作维度。以 LIBERO 为例，`[B,7]` 的 7 列各有确定的物理含义，每一行对应一个独立计时的回合。无论仿真器在当前进程、工作进程还是独立镜像中运行，调用方都按行号将动作与返回的相机图像、状态、奖励和回合标志关联起来。

| 层次 | 输入与输出 | 持有的状态与职责 |
|---|---|---|
| 仿真套件与集成 | 套件名、任务筛选条件 → 任务目录与实例工厂 | 集成定义观测与动作语义；实例持有场景、渲染器和初态游标 |
| 任务工厂 `envs` | `EnvConfig` → 按套件和任务 ID 索引的环境，或单个任务环境 | 解析配置、核对特征，在装配完成前管理已创建的环境 |
| 向量环境 `LocalVectorEnv` | 一批种子或动作 → `StepResult` | 按行维护观测、步数、奖励和结束状态，生成整批快照 |
| 独立环境服务 `env_server` | 部署与任务请求 → 会话；控制请求 → 回合结果 | 服务端持有会话、世代号及会话内的 `LocalVectorEnv`；客户端保留策略、处理器和评测统计 |
| 仿真机器人适配器 `SimRobot` | 具名机器人命令与读数 ↔ 单行向量环境的动作与观测 | 按描述符排列分量，读取最近快照，显式启动新回合 |

任务工厂依次按套件名、套件内的任务 ID 和批内行号组织回合。设 `env.type=libero`，`env.task=libero_spatial,libero_object`，`env.task_ids=[5,2,5]`，`eval.batch_size=2`。若两个套件都含任务 2 和 5，LIBERO 会分别检查 ID 范围、去重并排序，得到如下结构（[libero.py#L72](../../../lerobot/src/lerobot/sim/integrations/libero.py#L72)，[factory.py#L119](../../../lerobot/src/lerobot/envs/factory.py#L119)）。

```text
make_env(...)
├─ libero_spatial
│  ├─ 2 → 向量环境，行 0、1 各跑一个回合
│  └─ 5 → 向量环境，行 0、1 各跑一个回合
└─ libero_object
   ├─ 2 → 向量环境，行 0、1 各跑一个回合
   └─ 5 → 向量环境，行 0、1 各跑一个回合
```

这 4 个向量环境各负责一个任务。若每个任务评测 5 个回合，统计预算合计为 20 个回合。批大小为 2 时，每个任务需运行 3 批，实际共启动 24 个回合，其中各任务最后一批仅计入 1 个回合。默认一次评测一个任务，4 个环境对象可以预先建立，8 个渲染实例则无须同时驻留。

配置中的 `task` 通常选择一个或多个套件，描述符的 `tasks` 则保存 `{套件名: [任务 ID, ...]}`。向量环境的 `call("task")` 返回套件名，`call("task_description")` 从最近快照读取逐行任务文字。语言策略优先使用后者，因为同一套件内各 ID 的指令可以不同，同一任务重置后也可能随场景更新指令（[local_vector_env.py#L434](../../../lerobot/src/lerobot/sim/local_vector_env.py#L434)）。

## 2. 任务工厂与环境描述符

### 2.1 环境选择与资源所有权

配置工厂 `make_env_config` 从 `EnvConfig` 注册表取得配置类。批量入口 `make_env` 要求 `n_envs≥1`，先取得首个套件的描述符与单任务创建函数，再按任务目录展开。标准路径下，每个已返回环境的 `close` 都登记在 `ExitStack` 中，构造中途失败时自动释放，全部成功后由调用方接管（[factory.py#L42](../../../lerobot/src/lerobot/envs/factory.py#L42)，[factory.py#L79](../../../lerobot/src/lerobot/envs/factory.py#L79)）。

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

单任务入口 `make_task_env` 直接使用标准工厂，在指定套件中选取给定 ID。省略套件名时取首个套件，省略 ID 时取该套件筛选后列表的首项。按上例配置，两项都省略时选中 `libero_spatial` 的任务 2。批量入口另有一条本地路径，允许 EnvHub 仓库自行组批（[factory.py#L134](../../../lerobot/src/lerobot/envs/factory.py#L134)）。

> [!NOTE] 配置注册与仿真入口的适用范围
> `make_env` 拒绝直接传入仓库字符串，也拒绝仍覆盖旧接口 `create_envs()` 的配置。已注册的 `gym_manipulator` 包含实体机器人和遥操作器配置，其 `sim_settings()` 会拒绝仿真工厂调用。对应的创建路径见 [[architecture/training/reinforcement|强化学习的机器人环境]]（[configs.py#L308](../../../lerobot/src/lerobot/envs/configs.py#L308)）。

### 2.2 配置解析与控制语义

配置侧的 `LiberoEnvConfig.sim_settings()` 返回含 `task`、`type`、`fps` 和 `kwargs` 的字典。相机名、初态开关、`control_mode` 与回合长度位于 `kwargs`，图像宽高、`task_ids`、`hard_reset` 和 `control_freq` 位于 `kwargs.gym_kwargs`。服务端 YAML 的 `sim` 节沿用此结构（[configs.py#L371](../../../lerobot/src/lerobot/envs/configs.py#L371)，[libero.yaml#L3](../../../lerobot/docker/sim/configs/libero.yaml#L3)）。

`SimSettings` 保存待补齐的配置。解析时，`SimConfig.resolve` 按 `type` 导入 `lerobot.sim.integrations.<type>`，调用集成侧的 `sim_settings(suite, **settings.kwargs)` 取得套件声明，再用配置中非 `None` 的字段覆盖声明，余项采用 `SimConfig` 默认值。`task=None` 先转为空串，再由集成决定展开范围（[config.py#L90](../../../lerobot/src/lerobot/sim/config.py#L90)）。

解析后的顶层控制字段参与生成描述符，`kwargs` 则传入实例工厂。以控制频率为例，LIBERO 配置将 `fps` 同时写入外层设置与 `control_freq`；Meta-World 配置只传 `gym_kwargs`，由集成声明提供 80 Hz 的控制频率；RoboWild 按具体套件确定频率。因此，核对实际控制周期时需结合配置返回值和集成声明（[config.py#L59](../../../lerobot/src/lerobot/sim/config.py#L59)，[configs.py#L357](../../../lerobot/src/lerobot/envs/configs.py#L357)，[configs.py#L407](../../../lerobot/src/lerobot/envs/configs.py#L407)）。

> [!WARNING] LIBERO 的控制声明与执行模式可能不一致
> 集成将 `kwargs.control_mode=relative` 映射为 `delta`，将 `absolute` 映射为 `eef_pose`。重置结束时控制器按 `kwargs` 设置 `use_delta`。若只改 `sim.control_mode` 为 `eef_pose`，保留 `sim.kwargs.control_mode=relative`，绝对位姿就会被当作增量。两者均为 7 维，形状检查仍会通过（[libero.py#L545](../../../lerobot/src/lerobot/sim/integrations/libero.py#L545)，[libero.py#L390](../../../lerobot/src/lerobot/sim/integrations/libero.py#L390)）。

### 2.3 单行特征与跨套件兼容性

`EnvDescriptor` 描述单行环境，包含观测 `features`、一维 `action_feature`、控制方式、频率、语义版本、任务目录、回合上限、机器人类型和解析后的配置。向量环境构造空间时再添加批维。每个 `FeatureSpec` 校验特征名、形状、数据类型、模态、分量名和语义约定；一维向量若声明分量名，名称须唯一且数量与向量长度一致（[types.py#L29](../../../lerobot/src/lerobot/sim/types.py#L29)，[feature_spec.py#L34](../../../lerobot/src/lerobot/utils/feature_spec.py#L34)）。

| 数据 | 原始字段与描述符的映射 | 类型与语义约束 | 源码 |
|---|---|---|---|
| 图像 | 单图 `pixels` → `observation.image`；相机字典 → `observation.images.<名>` | 逐张校验 RGB 为 HWC、3 通道、`uint8`；LIBERO 翻转高、宽两轴。到策略侧才转为 BCHW 浮点图像 | [utils.py#L28](../../../lerobot/src/lerobot/sim/integrations/utils.py#L28) |
| 状态 | `agent_pos` → `observation.state`；`environment_state` → `observation.environment_state` | 其余顶层数组补 `observation.` 前缀并转为 `float32`；嵌套的 `robot_state` 需由集成显式选择分量 | 同上 |
| 动作 | 一维 `float32` 向量，未命名时依次生成 `command_0` 等分量名 | 生成的 `Box` 上下界为正负无穷；`validate_array` 校验形状、类型和有限性，物理范围由具体控制路径约束 | [local_vector_env.py#L227](../../../lerobot/src/lerobot/sim/local_vector_env.py#L227)、[types.py#L89](../../../lerobot/src/lerobot/sim/types.py#L89) |
| 控制方式与语义 | `SimConfig` 接受 `position`、`delta`、`eef_pose` | 默认语义名为 `<type>-<控制方式>-v1`，下划线换为连字符；特征同时记录有序分量和语义名 | [config.py#L71](../../../lerobot/src/lerobot/sim/config.py#L71) |

检查套件间的兼容性时，`schema_difference` 按特征名匹配，比较 `control_mode` 和各 `FeatureSpec` 的全部字段。观测字典的键可以重新排列，向量内的分量顺序则属于契约。例如，若左右臂的状态维度相同，交换两臂的列并同步更新分量名后，检查仍能识别出顺序差异（[types.py#L93](../../../lerobot/src/lerobot/sim/types.py#L93)）。

检查点匹配关注处理后的策略输入与发回仿真的动作。描述符转为策略特征时，RGB 归为 `VISUAL`，`observation.environment_state` 归为 `ENV`，其余数值观测归为 `STATE`，动作归为 `ACTION`。此时图像仍是通道在后的布局；匹配检查点时才改为通道在前，并结合环境处理器和重命名规则核对特征（[factory.py#L257](../../../lerobot/src/lerobot/envs/factory.py#L257)，[utils.py#L169](../../../lerobot/src/lerobot/envs/utils.py#L169)）。

> [!WARNING] 特征检查的覆盖范围
> 公共转换没有通用的嵌套字典展平规则。自定义状态可参照 LIBERO 先提取所需分量；图像若放在 `pixels` 以外的普通顶层数组键下，会进入浮点数组分支。
>
> `schema_difference` 不逐项比较 `fps`、任务表、回合上限、`robot_type` 和配置字典。同一机器人在两个套件中可使用完全相同的列定义，但 16 步动作块在 5 Hz 下覆盖 3.2 秒，在 2.5 Hz 下覆盖 6.4 秒。复用策略时还须核对实际控制频率。

### 2.4 从特征声明到实例构造

仿真集成提供两类任务工厂。单行工厂 `env_fns` 返回 `{套件: {ID: [单行工厂, ...]}}`，整批工厂 `vector_env_fns` 返回 `{套件: {ID: 一个整批工厂}}`。标准路径优先请求整批工厂，返回 `None` 时再取单行工厂。这一选择决定了各行能否独立创建和步进（[integrations/__init__.py#L15](../../../lerobot/src/lerobot/sim/integrations/__init__.py#L15)）。

`LocalVectorEnv` 从工厂映射选定套件和任务后，调用 `_first_descriptor` 确定单行规格。此时只要已有足够的形状和类型信息，工厂便可先完成特征检查，等到实际执行任务时再创建仿真实例。描述符的三种来源按下表顺序选取（[local_vector_env.py#L328](../../../lerobot/src/lerobot/sim/local_vector_env.py#L328)，[local_vector_env.py#L514](../../../lerobot/src/lerobot/sim/local_vector_env.py#L514)）。

| 可用信息 | 单行规格的来源 | 对实例与回合的影响 |
|---|---|---|
| 套件声明了 `features` | 按声明的键和形状构造，图像为 `uint8`，其余观测为 `float32`（[local_vector_env.py#L261](../../../lerobot/src/lerobot/sim/local_vector_env.py#L261)） | 借用参照描述符的步数上限；无参照时暂用 500 |
| 无形状声明，已有首套件描述符 | 沿用参照的形状与类型，结合当前套件的设置 | 先检查声明中可识别的差异，延后创建实例 |
| 两者皆无 | 创建所选任务的实例，将第一行的观测空间样本经 `canonical_observation` 转换后推断形状与类型 | 观测空间须为 `Dict`，动作空间须为一维 `Box`；从空间采样不消耗一次回合重置 |

本地工厂复用取得首个描述符时创建的环境，后续任务可先保存创建函数。首次 `reset` 或读取 `_max_episode_steps` 时，尚未构建的环境会调用 `_build`，通过 `_describe` 从实际空间取得规格并再次比较。若规格不符，环境会关闭实例并抛出异常；匹配后，描述符改用本任务的实际步数上限（[factory.py#L232](../../../lerobot/src/lerobot/envs/factory.py#L232)，[local_vector_env.py#L468](../../../lerobot/src/lerobot/sim/local_vector_env.py#L468)）。

> [!NOTE] 行时限与首次渲染
> 每行从包装器或实例属性读取 `_max_episode_steps`，缺失时发出警告并采用 500。`call("_max_episode_steps")` 对每行都返回第一行的上限，因此同一任务内各行宜采用相同时限。
>
> LIBERO 的 Python 包装对象可先声明空间，`LiberoEnv._ensure_env` 到首次重置才创建离屏渲染器，使图形上下文归执行仿真的进程所有。EnvHub 适配旧式 `make_env` 时可能为提取工厂临时创建整个向量环境。衡量启动开销时，应分别计量模块导入、工厂枚举、实例构造和首次重置（[libero.py#L294](../../../lerobot/src/lerobot/sim/integrations/libero.py#L294)）。

## 3. 仿真套件的任务划分与控制语义

### 3.1 集成规格与任务编号

`sim/integrations` 中的各项集成负责将套件特有的任务目录、控制器和成功条件映射到统一接口。即使两项任务的动作维度相同，其参考坐标系、重置规则和结束条件也可能不同。下表列出各配置入口的常用默认值，状态维度按包含状态的观测模式列示，频率取自 LeRobot 描述符。

| 集成与任务展开 | 控制、状态和图像 | 重置、成功条件与兼容要求 | 源码 |
|---|---|---|---|
| `gym`：每个任务名对应 ID 0，按需导入 `gym_id` 中斜杠前的包 | ALOHA 为 50 Hz、14 个关节位置、400 步；PushT 为 10 Hz、二维位置、300 步 | 均采用 `position`。默认指令取自参考数据集的任务文本，可显式覆盖；成功依据底层 `info` 判断 | [gym.py#L29](../../../lerobot/src/lerobot/sim/integrations/gym.py#L29)、[ALOHA#L187](../../../lerobot/src/lerobot/envs/configs.py#L187)、[PushT#L212](../../../lerobot/src/lerobot/envs/configs.py#L212)、[指令#L175](../../../lerobot/src/lerobot/envs/configs.py#L175) |
| `libero`：套件名以逗号分隔，筛选后保留原任务 ID | 20 Hz，8 维状态、7 维动作，控制末端位姿增量或绝对位姿；默认双相机 `image`、`image2`，均为 360×360 | 按行轮换初态，等待场景稳定，以 `check_success()` 判定成功。步数上限：spatial/object 为 280，goal 为 300，10 为 520，90 为 400 | [libero.py#L481](../../../lerobot/src/lerobot/sim/integrations/libero.py#L481)、[时限#L134](../../../lerobot/src/lerobot/sim/integrations/libero.py#L134) |
| `libero_plus`：复用 LIBERO 工厂，强制 `is_libero_plus=True` | 默认选用 `libero_spatial`，沿用 LIBERO 的观测转换和控制方式 | 额外物体布局从 `libero_newobj` 读取并整理为单行；其余扰动从文件名去掉语言、视角、灯光或桌面后缀后读取基础初态 | [libero_plus.py#L20](../../../lerobot/src/lerobot/sim/integrations/libero_plus.py#L20)、[配置#L627](../../../lerobot/src/lerobot/envs/configs.py#L627)、[初态#L103](../../../lerobot/src/lerobot/sim/integrations/libero.py#L103) |
| `robocerebra`：复用 LIBERO 的三个入口 | 默认选用 `libero_10`，图像为 256×256，腕部相机名为 `wrist_image` | 相机映射由配置层指定，服务端也须提供相同映射 | [robocerebra.py#L15](../../../lerobot/src/lerobot/sim/integrations/robocerebra.py#L15)、[配置#L651](../../../lerobot/src/lerobot/envs/configs.py#L651)、[服务配置#L18](../../../lerobot/docker/sim/configs/robocerebra.yaml#L18) |
| `metaworld`：按难度组或单个任务选择，在组内枚举 ID | 80 Hz，取状态前 4 项，动作由 XYZ 增量和夹爪命令组成；`corner2` 图像沿双轴翻转 | 创建 MT1 时采用种子 42 和首个训练任务，随后开启重置随机化。每回合重置时传入种子，步进时 `info.success` 或底层结束均可触发终止，保留截断标志 | [metaworld.py#L286](../../../lerobot/src/lerobot/sim/integrations/metaworld.py#L286)、[图像#L178](../../../lerobot/src/lerobot/sim/integrations/metaworld.py#L178)、[重置与步进#L223](../../../lerobot/src/lerobot/sim/integrations/metaworld.py#L223) |
| `robocasa`：每个厨房任务名各为一组，ID 为 0 | 20 Hz，16 维状态、12 维动作，保留三个原始相机名；默认物体库为 `lightwheel` | 时限取显式长度或任务注册值。重置时给传入的种子加上行号，刷新语言指令；成功取自 `info.success` | [robocasa.py#L356](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L356)、[时限#L171](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L171)、[重置#L265](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L265) |
| `vlabench`：选择 `primitive`、`composite` 或单任务，在组内枚举 ID | 10 Hz，状态和动作各 7 维，位置相对机器人底座，姿态为外旋 xyz 欧拉角；三路图像，缺失时补黑 | 由任务的 `should_terminate_episode` 判定成功；场景加载与步进分别处理物理异常 | [vlabench.py#L529](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L529)、[图像#L317](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L317) |
| `robotwin`：校验任务名，每个任务各为一组，ID 为 0 | 25 Hz，14 维双臂状态；`joint` 动作为 14 维，`ee` 动作为 16 维；默认三路 240×320 图像 | 重置优先采用显式种子，否则取逐批递增的下标。先读 `eval_success`，再尝试 `check_success()`；成功时奖励为 1 并终止，另行判断时限 | [robotwin.py#L611](../../../lerobot/src/lerobot/sim/integrations/robotwin.py#L611)、[配置#L677](../../../lerobot/src/lerobot/envs/configs.py#L677)、[重置#L495](../../../lerobot/src/lerobot/sim/integrations/robotwin.py#L495) |
| `robomme`：每个任务名各为一组，可指定多个 `task_ids`，默认为 `[0]` | 10 Hz，7 个关节和夹爪；采用 8 维 `joint_angle` 或 7 维末端位姿动作；两路 256×256 图像 | 每行绑定 `episode_idx=task_id+i`。重置先释放旧实例，再从指定数据划分重建同一编号，读取 `task_goal`；`status=="success"` 时计为成功 | [robomme.py#L237](../../../lerobot/src/lerobot/sim/integrations/robomme.py#L237)、[图像#L103](../../../lerobot/src/lerobot/sim/integrations/robomme.py#L103)、[重置#L121](../../../lerobot/src/lerobot/sim/integrations/robomme.py#L121) |
| `robolab`：每个任务对应一个整批工厂，空任务串取排序后的任务表 | 15 Hz，控制 DROID 的 7 个关节目标和夹爪；按预设选择相机，可在 GPU 上缩放 | 各行共享一个世界，只用首个种子，先解冻再重置两次。冻结且结果为真时成功终止，冻结且未成功时截断 | [robolab.py#L186](../../../lerobot/src/lerobot/sim/integrations/robolab.py#L186)、[频率#L44](../../../lerobot/src/lerobot/sim/integrations/robolab.py#L44)、[共享世界#L152](../../../lerobot/src/lerobot/sim/integrations/robolab.py#L152) |
| `robowild`：每个任务 ID 字符串对应一个整批工厂，内层 ID 为 0，需加载场景资产 | 状态和命令均含平面底座位姿，维度分别为 Dexmate 25、Aloha 17、franka_mobile 12。通常为 5 Hz，`03-01` 至 `03-11` 为 2.5 Hz | 逐行重置和预热，仅评价活动行。连续 10 步成功，或达到时限的那一步仍满足成功条件，才计为成功 | [robowild.py#L376](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L376)、[布局#L72](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L72)、[预热#L296](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L296) |
| `envhub`：任务映射由环境仓库提供 | 标准路径支持单行工厂与整批工厂；默认采用 30 Hz、`position` 与 `envhub-v1` | 本地可启用 `use_native_batch`，绕过标准向量层，由仓库管理批量执行 | [envhub.py#L225](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L225)、[默认值#L37](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L37) |

> [!NOTE] Meta-World 的全局编号与组内编号
> `push-v3` 在配置表中的全局编号为 38，在 `hard` 组中排第五。工厂用 `enumerate(tasks)` 从 0 开始编号，因此它在该组中为 `hard/4`，单独评测时为 `metaworld-push-v3/0`。跨实验仅按 ID 关联会混淆任务，记录结果时应同时保存套件、ID 和解析后的任务名（[metaworld_config.json#L65](../../../lerobot/src/lerobot/sim/integrations/metaworld_config.json#L65)，[metaworld.py#L310](../../../lerobot/src/lerobot/sim/integrations/metaworld.py#L310)）。

> [!WARNING] RoboCasa 的任务组展开与套件选择
> 集成内的 `_resolve_tasks` 可将 `atomic_seen`、`pretrain100` 等单个组名展开为任务列表，并确定 `target` 或 `pretrain` 数据划分。返回的工厂字典以展开后的任务名为键，通用 `make_env` 却仍按原始字符串选择套件（[robocasa.py#L76](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L76)，[robocasa.py#L398](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L398)，[factory.py#L119](../../../lerobot/src/lerobot/envs/factory.py#L119)）。
>
> 若字典中没有 `atomic_seen` 这个键，本地环境会报未知任务。可参照仓库的服务配置，用具体任务名列表指定范围，并显式设置所需的 `split`（[local_vector_env.py#L343](../../../lerobot/src/lerobot/sim/local_vector_env.py#L343)，[robocasa.yaml#L5](../../../lerobot/docker/sim/configs/robocasa.yaml#L5)）。

### 3.2 LIBERO 与 RoboCasa 的分量顺序

LIBERO 在 `pixels_agent_pos` 模式下依次拼接末端位置 3 维、轴角 3 维和左右夹爪位置 2 维。轴角由 `xyzw` 顺序的四元数 $(v,w)$ 转换而来：先把 $w$ 限制在 $[-1,1]$，令 $d=\sqrt{\max(1-w^2,0)}$；当 $d>10^{-10}$ 时返回 $2\arccos(w)v/d$，否则返回零向量（[libero.py#L40](../../../lerobot/src/lerobot/sim/integrations/libero.py#L40)）。

切换到 `pixels` 模式后，观测只保留图像。两种模式下，每路相机的图像都先旋转 180°，再进入标准观测。若某项策略在训练时采用了相反的腕部相机朝向，应由与该策略配对的环境处理器调整方向，使同一套件仍可供其他策略复用（详见 [[algorithms/vla/xvla|XVLA 的状态与相机表示]]）。

RoboCasa 的 `convert_action` 将 12 维动作分成五段：`[0:4]` 控制底座，`[4:5]` 选择控制器模式，`[5:8]` 和 `[8:11]` 分别指定末端位置与旋转，`[11:12]` 控制夹爪闭合。16 维状态则依次包含底座位置 3 维、四元数 4 维、相对末端位置 3 维、相对四元数 4 维和双指位置 2 维（[robocasa.py#L115](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L115)，[robocasa.py#L238](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L238)）。

> [!WARNING] RoboCasa 缺失状态的补零行为
> 缺失的状态分段可以用零向量补齐。若新版工具包更改了观测键名，拼接结果仍可能保持 16 维。核查时应按分段观察连续多帧，确认关节或底座运动时对应读数是否始终为零。

### 3.3 VLABench 的末端位姿与关节控制

VLABench 的 `step` 接受 `eef`、`joint` 和 `delta_eef` 三种 `action_mode`，随后统一调用 `_build_ctrl_from_action`。该函数按动作长度选择执行路径：与 `ctrl_dim` 相等时直接使用输入，否则将 7 维末端命令转换为关节控制量。标准环境对外声明 7 维动作，默认 Franka 的底层控制维度为 9（[vlabench.py#L457](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L457)，[vlabench.py#L369](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L369)，[vlabench.py#L189](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L189)）。

在 7 维到 9 维的转换中，集成先将底座的世界坐标加到目标位置上，把欧拉角转为 `wxyz` 四元数，再用至多 100 步逆运动学求解取得前 7 个关节目标。夹爪命令 $g$ 先截到 $[0,1]$，两个手指各取 $0.04g$。例如底座在 `(0,-0.4,0.78)`，策略给出位置 `(0.2,0.1,0.15)` 和 $g=0.5$，则世界坐标目标为 `(0.2,-0.3,0.93)`，两个手指的目标各为 `0.02`。

> [!WARNING] 动作模式与物理异常的处理边界
> 仅修改 `action_mode` 字符串，标准向量环境仍会拒绝 9 维关节命令；选择 `delta_eef` 也不会自动把增量加到当前末端位姿上。
>
> 加载场景遇到 `PhysicsError` 时，`_ensure_env` 最多尝试 20 次，失败后重新设置全局随机种子。因此，仅凭用户种子可能无法复现重试后的布局。步进期间发生同类异常时，当前回合以失败终止，环境在下一次重置时重建（[vlabench.py#L198](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L198)，[vlabench.py#L477](../../../lerobot/src/lerobot/sim/integrations/vlabench.py#L477)）。

### 3.4 RoboTwin 的回合起始位姿

RoboTwin 的 `ee` 模式每臂使用 8 维动作，依次为位置、`xyzw` 四元数和夹爪命令。重置时记录起始末端位姿，随后每步都以该位姿为参考，按 $p_0+\Delta p$ 和 $R_0R_\Delta$ 合成目标，夹爪直接采用预测值。若起点为 $x_0=0.4$，连续两步的偏移为 `0.1,0.2`，目标依次为 `0.5,0.6`；若误按上一帧累加，第二步会到达 `0.7`（[robotwin.py#L74](../../../lerobot/src/lerobot/sim/integrations/robotwin.py#L74)）。

> [!NOTE] 描述符与实际参考系
> `ee` 模式仍声明为 `position`，动作分量名由通用逻辑生成 `command_i`。确定参考系须结合 `action_mode` 和位姿合成函数。`joint` 与 `ee` 两种模式均返回 14 维关节状态，关节向量不足时可补零，相机缺失时可补黑（[robotwin.py#L664](../../../lerobot/src/lerobot/sim/integrations/robotwin.py#L664)，[robotwin.py#L452](../../../lerobot/src/lerobot/sim/integrations/robotwin.py#L452)）。

## 4. 向量环境的回合状态与并发执行

### 4.1 整批重置与初态分配

`LocalVectorEnv.reset` 以整批为单位开始新回合。若传入整数种子 $s$，行号为 `i` 的环境收到 $s+i$，行号从 0 起算；若传入列表，其长度须等于批大小；省略种子时各行均收到 `None`。向量环境先按需创建实例，再分发重置请求，将返回的观测逐行转换为标准键，为每行新建 `_LastStep`，清零 `elapsed_steps` 并生成首份快照（[local_vector_env.py#L384](../../../lerobot/src/lerobot/sim/local_vector_env.py#L384)，[local_vector_env.py#L543](../../../lerobot/src/lerobot/sim/local_vector_env.py#L543)）。

> [!NOTE] 重置参数与任务文字
> 非空 `options` 会被拒绝。向量环境提取重置后的观测时，不会完整转发底层 `reset` 返回的 `info`。若任务文字由 `info` 提供，集成需像 RoboMME 一样先将其写入 `task_description`，供快照读取。

传入的种子确定了各行收到的重置请求，实际场景还受初态游标、数据回合编号和共享世界的约束。令 $B=2$，评测器连续三批依次传入 `[1000,1001]`、`[1002,1003]`、`[1004,1005]`，四种集成选取的初态或内层种子如下。

| 集成 | 批 0 | 批 1 | 批 2 |
|---|---|---|---|
| LIBERO，开启初态、假设有 5 个 | 初态编号 0、1 | 2、3 | 4、0 |
| RoboCasa | 内层种子 1000、1002 | 1002、1004 | 1004、1006 |
| RoboMME，`task_id=3` | 数据回合 3、4 | 3、4 | 3、4 |
| RoboLab | 世界种子 1000 | 1002 | 1004 |

LIBERO 的单行工厂传入 `episode_index=i` 和 `n_envs=B`，分别作为初始下标和步长。设可用初态数为 `M`，批次 `b` 从 0 起算。每次重置既给内部环境设置种子，也按 $(i+bB)\bmod M$ 载入初态，再将下标增加 $B$。上例中，批次 2 的行 1 已回到初态 0（[libero.py#L455](../../../lerobot/src/lerobot/sim/integrations/libero.py#L455)，[libero.py#L203](../../../lerobot/src/lerobot/sim/integrations/libero.py#L203)，[libero.py#L375](../../../lerobot/src/lerobot/sim/integrations/libero.py#L375)）。

评测器已逐行递增种子，RoboCasa 又在重置时加上工厂绑定的行号，故内层种子为 $s_0+bB+2i$。批次 0 和 1 都用到 1002，批次 1 和 2 都用到 1004。RoboMME 则在工厂中固定了每行的数据记录编号，后续即使换用不同种子，仍会重建相同编号的回合（[robocasa.py#L337](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L337)，[robocasa.py#L274](../../../lerobot/src/lerobot/sim/integrations/robocasa.py#L274)，[robomme.py#L223](../../../lerobot/src/lerobot/sim/integrations/robomme.py#L223)）。

> [!NOTE] 初态覆盖与重置期间的稳定过程
> LIBERO 默认再执行 10 步 `[0,0,0,0,0,0,-1]` 让物体稳定。这些步计入重置过程，外层回合从 0 步开始。`hard_reset=False` 要求 `init_states=True`；软重置省去重建，但稳定过程仍可能改变观测（[libero.py#L303](../../../lerobot/src/lerobot/sim/integrations/libero.py#L303)）。
>
> 比较独立初态的覆盖范围时，应保持两个开关一致，并记录实际初态或数据回合编号、批大小和重置规则。各批请求中的种子互不相同，实际场景仍可能重复（详见 [[algorithms/evaluation/metrics|初态配对与统计不确定性]]）。

### 4.2 逐行步进与结束状态

重置建立的 `_last` 保存每行的 `_LastStep(obs,reward,terminated,truncated,is_success,metrics)`。`LocalVectorEnv.step` 要求这份状态已经存在，先把动作转为 `float32`，再校验整批的形状 `[B,A]` 与数值有限性，最后依据各行的 `done` 状态选择要更新的行（[local_vector_env.py#L405](../../../lerobot/src/lerobot/sim/local_vector_env.py#L405)）。

```mermaid
flowchart TD
    R["整批 reset"] --> I["各行建立初始观测，步数清零"]
    I --> S["生成 StepResult，更新 latest"]
    S --> A["step：校验整批动作"]
    A --> D{"逐行检查上一步的 done"}
    D -->|"已结束"| F["奖励置 0，保留末帧、标志、指标与步数"]
    D -->|"仍活动"| E["取得本步结果，步数加 1"]
    E --> T["更新终止、截断、成功与指标"]
    F --> M["按原行号汇总"]
    T --> M
    M --> S
    S -->|"开始下一批回合"| R
```

`done` 的取值为 `terminated or truncated`。活动行每次推进一步，步数加 1，`truncated` 取底层截断与达到本行时限的逻辑或。若任务恰好在时限那一步终止，**终止与截断可以同时为真**。本步快照保留结束时的奖励；从下一步起，该行的奖励置为 0，末观测、成功标志、终止类型、指标与步数保持不变。

> [!WARNING] 冻结行的输入与成功统计
> 动作校验发生在选择活动行之前。即使一行已冻结，在该行动作中填入 `NaN` 作为占位符仍会导致整批被拒绝（[feature_spec.py#L64](../../../lerobot/src/lerobot/utils/feature_spec.py#L64)）。
>
> 活动行的 `metrics` 按键覆盖旧值，`is_success` 取本步上报值。若回合中途曾报告成功、结束前又变为假，末快照中的成功标志为假，按“回合内曾经成功”聚合的评测结果仍为真。

### 4.3 执行单元与工作进程

向量环境按原行号保存结果，底层调用的粒度由工厂决定。单行实例可逐个调度，整批实例则需要一次接收全部动作。对整批工厂，构造时要求显式关闭自动重置，并校验 `num_envs` 与请求的批大小一致，以便向量层按同一组行号保存终态（[local_vector_env.py#L95](../../../lerobot/src/lerobot/sim/local_vector_env.py#L95)，[local_vector_env.py#L485](../../../lerobot/src/lerobot/sim/local_vector_env.py#L485)）。

| 执行方式 | `reset` 与 `step` 的分发方式 | 已结束行的处理 |
|---|---|---|
| 单行工厂，同进程 | 当前进程依次调用各实例 | 仅对 `running` 列表中的行调用 `step` |
| 单行工厂，多进程 | 每个实例对应一个 `_ProcessEnv`，先向所有目标行发送命令，再按顺序接收结果 | 仅向活动行发送步进命令，已结束行的进程保留至整批重置或关闭 |
| 整批工厂 | 每个任务一个向量环境，在当前进程或一个工作进程中一次接收所有动作 | 只要有活动行就调用整批环境，仅采纳活动行的结果；全部结束时跳过调用。集成负责维持底层物理状态 |

> [!WARNING] 共享观测缓冲区与末帧保存
> 同进程的整批仿真器可能反复写入同一观测缓冲区。若只保存引用，其他行继续步进时就可能改写已结束行的末帧。向量环境因此在该行终止或截断时复制观测。RoboWild 还会保留结束行上一次的命令，只将活动行 ID 传给内部评价器（[local_vector_env.py#L420](../../../lerobot/src/lerobot/sim/local_vector_env.py#L420)，[robowild.py#L325](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L325)）。

多进程路径通过管道连接父进程和工作进程，优先使用 `forkserver`，不可用时改用 `spawn`。父进程先创建整批工作进程，再等待 `ready` 并读取空间与属性。此后每次重置都会刷新 `task_description`、`task`、`num_envs` 和回合时限（[local_vector_env.py#L110](../../../lerobot/src/lerobot/sim/local_vector_env.py#L110)）。

> [!NOTE] 属性缓存、异常传递与工作进程回收
> 若工作进程在 `step()` 中途改变 `task_description`，父进程的缓存不会逐步刷新。工作进程发生异常时会回传堆栈，管道断开时则报告进程退出码。关闭环境时，父进程先向所有工作进程发送关闭请求，再逐个等待退出。若某个进程在等待 10 秒后仍在运行，父进程就终止它（[local_vector_env.py#L615](../../../lerobot/src/lerobot/sim/local_vector_env.py#L615)，[local_vector_env.py#L218](../../../lerobot/src/lerobot/sim/local_vector_env.py#L218)）。

### 4.4 结果快照与观测读取

每次重置或步进完成后，`_snapshot` 按原行号汇总单行状态，`latest` 指向新生成的 `StepResult`。渲染和读取观测都使用这份快照，重复读取不会推进仿真时间。`render()` 选取第一路四维 `uint8` 批图，逐行返回副本；缺少 RGB 观测时，`frames()` 会报错（[local_vector_env.py#L591](../../../lerobot/src/lerobot/sim/local_vector_env.py#L591)，[types.py#L125](../../../lerobot/src/lerobot/sim/types.py#L125)）。

| 快照内容 | 批量表示 | 取值规则 |
|---|---|---|
| 观测 | 每个特征在单行形状前增加批维 | 按规范键逐行堆叠，保留各特征的数据类型 |
| 任务文字 | 每行一条 | 优先取 `task_description`，其次为实例的 `task`，最后为套件名；整批工厂将同一描述复制 $B$ 份 |
| 奖励 | `[B] float32` | 活动行取本步奖励，先前已结束的行取 0 |
| 终止、截断、成功 | 三个 `[B] bool` 数组 | 各标志独立保存 |
| 步数 | `[B] int64` | 从本次重置起按行累计 |
| 额外指标 | 每个键一个 `[B] float32` 数组 | 逐行汇总各键最近一次上报的值 |

## 5. EnvHub 的代码加载与批量执行

`HubEnvConfig` 通过 `hub_path` 指定环境仓库，以 `trust_remote_code` 授权执行，用 `make_env_kwargs` 提供工厂参数，并以 `use_native_batch` 选择组批方式。标准路径经 `sim.type=envhub` 进入集成。若由独立环境服务运行，代码在服务端加载，客户端可省略仓库路径（[configs.py#L114](../../../lerobot/src/lerobot/envs/configs.py#L114)）。

加载器解析 `组织/仓库@版本:相对文件`，入口文件默认为 `env.py`。本地目录和远程仓库都要求执行端显式授权。远程加载使用 `repo_type="space"` 的完整快照，使场景、模型、配置与入口处于同一版本。模块缓存以真实路径、纳秒级修改时间和文件大小为依据，作用域限于当前进程；全局仿真应用可供同进程后续任务复用，更换工作进程后需重新加载（[envhub.py#L58](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L58)，[envhub.py#L141](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L141)）。

| 仓库入口 | 组批与调度责任 | 创建和回收行为 | 源码 |
|---|---|---|---|
| 标准路径，仅有 `make_env` | `env_fns` 先以 `use_async_envs=False` 调用仓库，再由 `LocalVectorEnv` 决定并行方式 | 返回普通环境时先取名称并关闭样本，再按每行 `n_envs=1` 重建；返回向量环境时取出恰好 $B$ 个 `env_fns` 后关闭临时对象 | [envhub.py#L225](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L225) |
| 标准路径，提供 `vector_env_fns` | 优先采用整批工厂。仓库一次推进整批，外层管理描述符和终态 | 枚举阶段传入 `task`、`n_envs` 与 `make_env_kwargs`；执行时在实际进程中重新取得工厂，避免将运行中的仿真器随模块状态一起序列化 | [envhub.py#L249](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L249)、[envhub.py#L274](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L274) |
| 本地 `use_native_batch=True` | `make_env` 提前调用仓库自己的 `make_env`，直接传入 `use_async_envs` | 已有映射原样返回；单个向量环境放入 `{套件: {0: 环境}}`；普通环境包装成一行同步向量环境。实际批大小、自动重置与 `info` 语义由返回对象决定 | [factory.py#L152](../../../lerobot/src/lerobot/envs/factory.py#L152)、[envhub.py#L171](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L171) |

整批工厂和本地原生批量路径都能利用设备侧的批量仿真。整批工厂保留 `LocalVectorEnv` 的空间检查、结束行冻结与快照规则，也可部署到服务端。原生批量路径仅适用于本地 `make_env`，返回对象缺少描述符时，评测依赖配置声明的特征。`make_task_env`、`SimRobot` 和环境服务均要求使用标准路径。

> [!WARNING] 旧式 `make_env` 的适配条件
> 标准路径从仓库返回的向量环境中提取单行工厂时，只接受类型恰为 `SyncVectorEnv` 或 `AsyncVectorEnv` 的未包装对象。此入口不会自动把 `task` 参数传给仓库的 `make_env`，任务选择须与仓库实际接受的参数一致。

Isaac Lab Arena 和 Unitree G1 MuJoCo 的配置均继承 `HubEnvConfig`，默认采用本地原生批量路径。工厂将子类配置作为 `cfg` 传给仓库，两种配置均拒绝额外的 `make_env_kwargs`。各自的环境仓库负责动力学计算和任务判定，配置层负责声明机器人与观测规格（[configs.py#L496](../../../lerobot/src/lerobot/envs/configs.py#L496)，[configs.py#L591](../../../lerobot/src/lerobot/envs/configs.py#L591)）。

| 配置 | 环境与处理器的装配规则 |
|---|---|
| Isaac Lab Arena | 声明状态维度与动作维度，按 `state_keys` 和 `camera_keys` 构建环境处理器（[configs.py#L563](../../../lerobot/src/lerobot/envs/configs.py#L563)） |
| Unitree G1 MuJoCo | 按末端执行器选择机器人模型，默认依据是否发布相机图像决定是否打开窗口；同时要求发布图像和打开窗口会报错 |

> [!NOTE] 标准路径的声明与兼容回退
> 仓库的 `sim_settings` 可声明 `fps`、`control_mode`、`semantics`、`state_names`、`action_names`、`robot_type` 和 `features`。未知键会触发错误并提示相近名称。缺少此函数时，集成仍会读取旧字典 `LEROBOT_SIM` 并发出弃用提示（[envhub.py#L293](../../../lerobot/src/lerobot/sim/integrations/envhub.py#L293)）。
>
> 新增特殊状态时须同时更新原始观测、公共转换后的键名和形状声明。若仅在 `features` 中添加嵌套对象，实际观测空间经公共转换后可能缺少对应键，导致 `_build` 核查失败。

## 6. 独立环境服务的部署与会话协议

独立环境服务将仿真器及其依赖移到另一进程或镜像中。服务端持有场景、渲染器、初态游标和逐行计数；客户端保留策略缓存、推理设备、处理器与评测循环。每步由客户端发送动作，服务端返回新的原始环境观测和回合结果。这条路径与 [[architecture/runtime/remote|远程策略推理]] 共用 [[architecture/runtime/transport|传输与消息封装]]，环境服务使用独立的协议版本和键空间。

### 6.1 服务启动与依赖隔离

启动脚本直接解析 `EnvServerLaunchConfig`。本地服务调用 `EnvServer.serve()`，收到退出信号后先设置退出标志，再由管理服务的线程在循环中清理资源。容器部署则从 `Dockerfile.sim` 选择仿真器对应的原生构建阶段，复制 `env_server`、`sim`、`transport`、`utils` 和服务入口等文件（[lerobot_env_server.py#L206](../../../lerobot/src/lerobot/scripts/lerobot_env_server.py#L206)，[Dockerfile.sim#L400](../../../lerobot/docker/Dockerfile.sim#L400)）。

服务公共层可以独立于策略训练包运行，各仿真器则随各自的集成引入计算依赖。共享代码的依赖边界由架构测试约束：仿真器特有的分支留在集成层，共享仿真代码不按仿真器名称分派，`sim` 也不依赖部署或传输包（[test_boundaries.py#L27](../../../lerobot/tests/sim/test_boundaries.py#L27)）。

服务端须配置 `deployment` 与 `sim.type`。默认监听 `tcp/127.0.0.1:7448`，最多同时开放 1 个会话，每会话最多 32 行。客户端部署名默认为 `cfg.type`，可用 `server.deployment` 指定。会话 ID 和世代号关联执行状态；身份验证、TLS 与访问控制由客户端 `zenoh_config_path` 和传输配置管理（[server.py#L117](../../../lerobot/src/lerobot/env_server/server.py#L117)，[configs.py#L32](../../../lerobot/src/lerobot/envs/configs.py#L32)，[zenoh.py#L75](../../../lerobot/src/lerobot/transport/zenoh.py#L75)）。

> [!WARNING] EnvHub 的构建授权与运行权限
> 启动配置须在顶层显式给出 `trust_remote_code`，服务在下载和构建前核对授权。默认镜像可读取环境仓库的系统与 Python 依赖清单，也可先构建仓库提供的 `envhub.Dockerfile`。镜像内的环境目录为 `/envhub`（[lerobot_env_server.py#L80](../../../lerobot/src/lerobot/scripts/lerobot_env_server.py#L80)，[Dockerfile.sim#L127](../../../lerobot/docker/Dockerfile.sim#L127)，[lerobot_env_server.py#L176](../../../lerobot/src/lerobot/scripts/lerobot_env_server.py#L176)）。
>
> Compose 以只读方式挂载服务配置，同时使用主机网络并开放 GPU。选用仓库代码前，应固定已审阅的版本，检查构建文件和依赖清单，并按容器实际具有的网络与设备权限评估风险（[compose.server.yaml#L16](../../../lerobot/docker/sim/compose.server.yaml#L16)）。

### 6.2 服务发现与首次重置

服务先打开通信端点，再构造启动环境，取得首个套件的描述符。集成已声明形状时，启动环境可以暂缓构建实例；否则服务启动时就要从实际空间读取规格。后续描述符按套件缓存。首个会话请求的批大小、套件、任务 ID 和并行方式若都与启动环境一致，服务就复用该对象；否则先关闭它，再按请求创建环境（[server.py#L256](../../../lerobot/src/lerobot/env_server/server.py#L256)，[server.py#L373](../../../lerobot/src/lerobot/env_server/server.py#L373)，[server.py#L444](../../../lerobot/src/lerobot/env_server/server.py#L444)）。

客户端分两次查询部署。任务工厂先用临时客户端读取任务目录，随即关闭探测连接，以便在加载模型前核对特征。此时 `RemoteVectorEnv` 已经建立，尚未占用会话。首次 `reset` 调用 `client.open`，再次查询当前负责该部署的服务实例，再向该实例发送 `OPEN`（[factory.py#L181](../../../lerobot/src/lerobot/envs/factory.py#L181)，[client.py#L355](../../../lerobot/src/lerobot/env_server/client.py#L355)）。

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
    C->>S: OPEN 任务、批大小、种子、编码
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

> [!WARNING] 服务发现的回退与首帧复用
> 对未知套件发起 `describe` 时，服务可能返回首套件的描述符。实际任务仍须通过客户端任务表和打开环境时的选择检查。
>
> 服务端在构造 `_Session` 时已执行首次重置，`ACCEPTED` 同时返回首帧和实际步数上限。客户端将这份结果直接作为首次 `reset` 的返回值。若收到 `ACCEPTED` 后再发一次重置请求，LIBERO 会跳过第一批初态（[server.py#L164](../../../lerobot/src/lerobot/env_server/server.py#L164)）。

### 6.3 部署配置、描述符与数据包校验

同一项配置差异在不同阶段可能产生不同结果。工厂先将客户端配置与部署设置比较，允许部分参数存在差异；打开会话时，客户端还要核对实际环境与服务发现阶段返回的特征规格。会话建立后，服务端按该规格校验输入，客户端则逐包校验环境返回的结果。

| 检查时机与责任方 | 检查对象 | 处理规则 | 源码 |
|---|---|---|---|
| 工厂调用 `check_served` | 递归统一元组与列表后，比较客户端明确提供且非 `None` 的顶层设置 | 除 `task` 和 `kwargs` 外，顶层差异报错；套件与 ID 以服务任务表为准。`kwargs` 仅比较客户端提供的键，差异通常只触发警告；跳过由服务端管理的 `hub_path`、`trust_remote_code` | [factory.py#L270](../../../lerobot/src/lerobot/envs/factory.py#L270) |
| 首次选用新套件、打开会话 | 工厂用 `schema_difference` 对照首套件；`EnvClient.open` 再比较刚查询的描述符与 `ACCEPTED` 中实际环境的描述符 | 打开会话时若描述符不兼容，客户端关闭传输并报 `INCOMPATIBLE` | [client.py#L195](../../../lerobot/src/lerobot/env_server/client.py#L195) |
| 服务端接收请求 | 种子及动作数组 | 在调用仿真器前检查，动作须与描述符及批大小一致 | [server.py#L72](../../../lerobot/src/lerobot/env_server/server.py#L72) |
| 客户端在打开、重置和步进后调用 `validate_result` | 观测、任务文字、奖励、标志、步数和指标 | 观测键集合须完全匹配，逐项核对含批维的形状、类型与浮点有限性。任务文字须有 $B$ 条；奖励、标志、步数须符合规定的一维类型；各指标须为有限的 `[B] float32` 数组 | [protocol.py#L102](../../../lerobot/src/lerobot/env_server/protocol.py#L102) |

> [!WARNING] 客户端的筛选和控制参数可能只触发警告
> LIBERO 的 `env.task_ids=[2]` 位于 `kwargs.gym_kwargs`。若服务发布整个套件，`check_served` 只会警告，`make_env` 仍遍历服务描述符中该套件的全部 ID。要限定任务 2，可在服务端同步筛选；若只需单个任务环境，可调用 `make_task_env(..., task_id=2)`（[factory.py#L125](../../../lerobot/src/lerobot/envs/factory.py#L125)）。
>
> 若客户端把 `relative` 改为 `absolute`，服务端仍运行相对控制，也可能只出现参数差异警告。核对实际动作语义时，应查看服务返回的 `config`、分量名和 `control_mode`。

### 6.4 消息寻址与回合世代

环境协议版本为 1，按部署、进程实例和会话三级寻址。部署前缀为 `lerobot/env/v1/deployments/{deployment}`，追加 `/instances/{instance}` 得到实例前缀，再追加 `/sessions/{session}` 得到会话前缀。查询部署、创建会话和控制环境分别使用对应层级的键（[protocol.py#L29](../../../lerobot/src/lerobot/env_server/protocol.py#L29)）。

| 键 | 请求与应答 | 状态变化 |
|---|---|---|
| 部署下的 `/describe`，或 `lerobot/env/v1/describe` | `DESCRIBE` → `DESCRIPTOR` | 发现部署及当前进程实例。指定部署查询超时时可改查公共入口，按返回的部署名区分部署错误与服务无应答（[client.py#L128](../../../lerobot/src/lerobot/env_server/client.py#L128)） |
| 实例下的 `/open` | `OPEN` → `ACCEPTED` | 校验批大小、编码、种子、载荷和会话数；创建新会话，首次重置后世代为 0 |
| 会话下的 `/step` | `CONTROL` → `ACK` | 推进活动行，世代不变 |
| 会话下的 `/reset` | `CONTROL` → `ACK` | 成功重置后世代加 1，应答正文返回新值 |
| 会话下的 `/close` | `CONTROL` → `ACK` | 移除会话、关闭环境并撤销存活声明 |

消息封装携带 `instance_id`、`session_id`、`generation` 和 `request_id`。服务端分派请求时核对键、消息种类、实例、会话前缀和世代。假设一次重置已将世代从 0 推进到 1，此后才到达的 `generation=0` 动作会收到 `STALE`，从而避免上一回合的动作作用于新场景（[envelope.py#L73](../../../lerobot/src/lerobot/transport/protocol/envelope.py#L73)，[server.py#L342](../../../lerobot/src/lerobot/env_server/server.py#L342)）。

应答头复制原请求标识，便于客户端将应答关联到发送时的状态。因此，上述重置请求的 `ACK` 头仍携带世代 0，正文中的世代 1 才是后续命令应使用的值。客户端先验证重置结果，再更新本地世代号，下一次 `step` 或 `close` 即按新世代发送（[envelope.py#L115](../../../lerobot/src/lerobot/transport/protocol/envelope.py#L115)，[client.py#L238](../../../lerobot/src/lerobot/env_server/client.py#L238)）。

> [!WARNING] 同一世代内重复发送动作会再次步进
> `request_id` 关联单次应答，`generation` 仅在重置时递增。服务端没有按请求 ID 重放旧结果的缓存，同一世代内的两次 `step` 都可能合法。若场景已经推进而应答丢失，重发同一动作会使仿真多走一步。
>
> `EnvClient` 通过锁串行发送请求，每次生成新请求 ID，并要求收到恰好一份通过校验的应答。`reset` 或 `step` 失败后，客户端将会话标为失败，后续操作须先关闭再重开。恢复评测时应单独标记中断回合，从明确的初态重新开始（[env_server/client.py#L280](../../../lerobot/src/lerobot/env_server/client.py#L280)，[protocol/client.py#L32](../../../lerobot/src/lerobot/transport/protocol/client.py#L32)）。

### 6.5 图像尺寸与载荷预算

打开会话前，服务端按描述符估计一批未压缩观测的体积，以此限制 `batch_size`。设 $P$ 为两端 `max_payload_bytes` 的较小值。对观测特征 $f$，以 $b_f$ 表示每个元素占用的字节数。将各特征的单行字节数相加，乘以批大小，再为奖励、标志、任务文字与消息头等预留 64 KiB，得到估计值（[server.py#L389](../../../lerobot/src/lerobot/env_server/server.py#L389)）：

$$
S(B)=B\sum_{f\in\mathrm{obs}}\left(b_f\prod_{j}\mathrm{shape}_{f,j}\right)+65536.
$$

默认 $P=32\times1024^2=33554432$ 字节。`raw` 要求 $S(B)\le P$；`jpeg` 的解码预算为传输上限的两倍，因此在此阶段要求 $S(B)\le 2P$。服务端只对描述符中标为 RGB 的字段逐帧执行 JPEG 编码，接收端再将帧列表堆叠为批量数组（[protocol.py#L37](../../../lerobot/src/lerobot/env_server/protocol.py#L37)，[server.py#L218](../../../lerobot/src/lerobot/env_server/server.py#L218)，[protocol.py#L81](../../../lerobot/src/lerobot/env_server/protocol.py#L81)）。

以 VLABench 默认的三路 480×480 RGB 图像和 7 个 `float32` 状态分量为例，单行占用 $3\times480\times480\times3+7\times4=2073628$ 字节。按同一描述符增加并行行数时，观测数组随行数线性增长，64 KiB 预留空间则每批只计一次。

| 批大小 | 含预留空间的字节数 | 默认配置下的会话检查 |
|---:|---:|---|
| 16 | 33,243,584 | 通过 `raw` 预算检查 |
| 17 | 35,317,212 | 超过 `raw` 上限，打开会话时即被拒绝 |
| 32 | 66,421,632 | 低于 JPEG 解码预算 67,108,864 字节，仍受实际编码长度和服务端批大小上限约束 |

> [!NOTE] 压缩与原始像素的取舍
> JPEG 可能改变像素值，压缩后的实际消息仍须满足传输上限。需要保留原始像素时，可减小批大小或同时调整两端的载荷配置。若在仿真器端缩放图像，须同步更新描述符中的尺寸，使预算估计与接收端的形状检查采用同一规格。

## 7. 仿真机器人适配器与控制循环

`SimRobot` 将单个仿真任务接入机器人控制循环。`SimRobotConfig` 复用环境选择项，排除自身又嵌入 `RobotConfig` 的环境，以免配置展开时递归。初始化时，适配器调用 `make_task_env` 创建批大小为 1 的环境，按描述符声明机器人类型，并将相机映射到 `observation.images.<相机名>`（[config_sim_robot.py#L33](../../../lerobot/src/lerobot/robots/sim_robot/config_sim_robot.py#L33)，[sim_robot.py#L50](../../../lerobot/src/lerobot/robots/sim_robot/sim_robot.py#L50)）。

控制循环使用具名标量读写机器人，向量环境则按列接收动作、返回状态。适配器在两个方向上都以描述符中的分量顺序为准。连接时建立首帧，回合进行期间，每条通过校验的动作使仿真推进一步。读图、等待和 `hold()` 都不推进仿真时间。控制节拍与动作插值详见 [[architecture/runtime/rollout|机器人执行循环]]。

| 机器人接口 | 对单行环境的操作 | 结果与状态变化 |
|---|---|---|
| `connect()`、`start_episode()` | 连接时通过 `start_episode()` 重置环境；新回合显式调用同一方法 | 建立新回合的首帧 |
| `get_observation()` | 读取最近结果的第 0 行 | 按 `observation.state` 的分量名拆成浮点读数，并附带相机图像（[sim_robot.py#L132](../../../lerobot/src/lerobot/robots/sim_robot/sim_robot.py#L132)） |
| `send_action()` | 校验命令键集合完全匹配，按描述符顺序组装为 `[1,A]` | 活动回合调用一次 `step`，更新 `latest` 并返回命令字典（[sim_robot.py#L143](../../../lerobot/src/lerobot/robots/sim_robot/sim_robot.py#L143)） |

> [!WARNING] 纯图像观测与回合结束后的命令
> 纯图像环境可以用于输入匹配的视觉策略评测。`SimRobot` 需要带分量名的 `observation.state` 才能生成具名标量读数，缺少该状态时适配器初始化会失败。
>
> 回合结束后，`send_action()` 仍校验并返回命令字典，但跳过底层 `step`，因此 `latest` 保留终止时的奖励与标志。批量评测中若其他行继续步进，向量环境会生成新快照，已结束行的后续奖励为 0。

## 8. 服务失败处理与分层排查

### 8.1 请求时限、并发与会话回收

客户端等待应答与服务端持有请求句柄各有时限。客户端默认握手期限为 10 秒，工厂为普通请求设置 120 秒；打开会话和重置时取普通请求期限与套件 `setup_timeout_s` 的较大值。例如 RoboWild 声明 300 秒，因此默认配置下客户端为这两种操作预留 300 秒（[robowild.py#L55](../../../lerobot/src/lerobot/sim/integrations/robowild.py#L55)）。

服务端注册查询通道时，描述通道采用 `request_timeout_s`，实例通道统一取该值与启动环境设置期限的较大值。`serve` 所在线程循环处理描述和会话请求，每轮从每个通道最多取 8 条，再回收离线会话。耗时较长的重置会推迟同一循环中其他请求的处理（[server.py#L273](../../../lerobot/src/lerobot/env_server/server.py#L273)）。

| 触发条件 | 服务端状态与处理 | 客户端行为或恢复条件 | 源码 |
|---|---|---|---|
| 驻留会话数达到上限 | 新会话收到 `BUSY`。提高 `max_sessions` 可增加驻留环境数，请求仍由同一循环分派 | 标准远端工厂要求 `max_parallel_tasks=1` | [server.py#L422](../../../lerobot/src/lerobot/env_server/server.py#L422) |
| 输入格式错误或仿真器抛出异常 | `_Session.handle` 先校验输入，格式错误在步进前拒绝；仿真器异常写入 `failure`，此后拒绝重置和步进 | 即使服务端只拒绝了错误输入，标准客户端的 `request` 仍会将请求异常记为会话失败 | [server.py#L187](../../../lerobot/src/lerobot/env_server/server.py#L187) |
| 存活声明缺失或中断 | 首次重置完成后才开始初始等待，默认 10 秒。存活事件队列丢事件、已出现的客户端离开、超过初始期限仍未出现，均会触发回收 | 客户端取得会话后声明 `client_alive` | [server.py#L461](../../../lerobot/src/lerobot/env_server/server.py#L461) |
| 客户端关闭会话 | 正常收到 `close` 时释放环境；连接消失时按存活状态回收 | 正常会话显式请求 `close`；失败会话直接关闭传输 | [client.py#L258](../../../lerobot/src/lerobot/env_server/client.py#L258) |

### 8.2 本地与远端执行结果的对比

定位两条执行路径之间的差异时，可先固定配置、种子和动作，按任务选择、首次重置和逐步执行的顺序核对结果。相同的动作序列可以排除策略根据不同观测重新选择动作所引入的差异。若环境返回值逐步一致，再检查环境处理器、策略处理器与推理过程。

| 观察到的差异 | 优先核查的对象 | 对照案例 |
|---|---|---|
| 已识别配置类型，却列不出任务 | 核对 `sim_settings()` 的 `type`、工厂映射的外层键与筛选后的首个任务 ID | [test_local_vector_env.py#L203](../../../lerobot/tests/sim/test_local_vector_env.py#L203) |
| `describe` 成功，首批 `reset` 报形状错误 | 对比 `features` 声明、第一行空间样本经 `canonical_observation` 转换后的结果与真实首帧。声明允许延后创建实例，`_build` 才会核对实际空间 | 第 2.4 节 |
| 仅在批量运行时末帧改变 | 检查整批仿真器是否复写观测缓冲区、行结束时是否复制观测，以及自动重置是否关闭 | [test_local_vector_env.py#L348](../../../lerobot/tests/sim/test_local_vector_env.py#L348) |
| 远端首次运行跳过一个初态 | 核对 `OPEN` 应答中已有的首次重置结果，检查调用方是否又发送了 `reset` | [test_env_server.py#L299](../../../lerobot/tests/env_server/test_env_server.py#L299) |
| 本地和远端的评测分数不同 | 逐步对比任务文字、观测、奖励、标志与步数。对照脚本使用单行环境、种子 123 和同一批预生成动作，比较本地与服务端返回值 | [check_sim_parity.py#L34](../../../lerobot/scripts/ci/check_sim_parity.py#L34) |

> [!NOTE] 原始图像与 JPEG 的比较口径
> 对照脚本采用观测容差 `rtol=0, atol=1e-6`，适用于默认的原始图像路径。切换到 JPEG 后，应将像素压缩误差与控制结果分开分析，分别核查图像差异及相同动作下的状态、奖励和回合标志（[check_sim_parity.py#L80](../../../lerobot/scripts/ci/check_sim_parity.py#L80)）。
