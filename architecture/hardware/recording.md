# 采集与回放：动作语义、回合提交与控制时序

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/hardware/index|硬件与采集卷]] · [[architecture/hardware/embodiment|上一章：机器人与遥操作器]] · [[architecture/data/storage|下一章：数据集存储]]

LeRobot 0.7.2 的示范采集将动作执行前的观测与本轮动作配成一帧，动作列默认记录经处理的遥操作目标，也可由驱动指定为下发后的返回值。采集入口 `record()` 管理会话并按回合提交数据，`record_loop()` 执行一次有时限的采集或手动复位，`replay()` 则按数据集帧率逐帧回放动作。采集配置 `RecordConfig` 要求提供遥操作器，策略执行轨迹由独立的部署入口记录（详见 [[architecture/runtime/rollout|策略部署与轨迹记录]]；[lerobot_record.py#L200](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L200)）。

## 1. 单帧中的观测与动作

每轮控制从读取机器人的原始观测 `obs` 开始。观测处理器负责把读数转换为数据集所需的表示，遥操作动作处理器和机器人动作处理器则各自接收同一份原始观测。例如，手机控制 SO 机械臂时，观测处理器可以将关节位置转换为末端位姿供存储，机器人动作处理器仍可用原始关节位置作为逆运动学求解的初值（[lerobot_record.py#L287](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L287)）。

| 变量 | 决定者 | 手机控制 SO 的示例 |
|---|---|---|
| `act` | 遥操作器 | 手机位置、旋转和按键 |
| `act_processed_teleop` | 遥操作动作处理器 | 目标末端位置、旋转向量和夹爪位置 |
| `robot_action_to_send` | 机器人动作处理器 | 逆解得到的各关节目标和夹爪目标 |
| `sent_action` | 驱动的返回约定 | SO 返回相对限幅后的 `.pos` 字典 |

采集循环先将遥操作处理结果 `act_processed_teleop` 赋给 `action_values`，再把机器人动作处理器生成的命令传给 `send_action()`。发送返回后，循环按驱动的 `record_sent_action` 设置决定是否用 `sent_action` 替换原值，随后才构造动作帧，与观测帧和任务文本 `task` 一并写入回合缓冲区（[lerobot_record.py#L328](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L328)）。

```mermaid
flowchart TD
    O["get_observation → obs"] --> P["robot_observation_processor"]
    P --> F["observation_frame"]
    T["get_action → act"] --> A["teleop_action_processor"]
    O --> A
    A --> B["robot_action_processor"]
    O --> B
    B --> C["send_action → sent_action"]
    A -->|"默认"| D["action_values"]
    C -->|"record_sent_action 为真"| D
    D --> E["action_frame"]
    F --> W["add_frame，附 task"]
    E --> W
```

> [!WARNING] 动作字典中共享的数组
> 标准步骤 `RobotActionProcessorStep` 将动作字典的浅拷贝传给 `action()`。如果自定义步骤原地修改嵌套数组，遥操作目标与待发命令可能仍引用同一数组，修改也会反映在随后写入的动作值中（[pipeline.py#L2079](../../../lerobot/src/lerobot/processor/pipeline.py#L2079)）。

### 1.1 SO 的遥操作目标与相对限幅

机器人基类默认关闭 `record_sent_action`，因此 SO 的动作列保留遥操作目标。启用相对限幅时，驱动会在 `send_action()` 内再次读取关节位置，以这次读数为基准限制目标偏移，并返回写入总线的关节命令。两次读取之间关节仍可能运动，限幅基准因而可能与本帧观测不同（[robot.py#L57](../../../lerobot/src/lerobot/robots/robot.py#L57)，[so_follower.py#L206](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L206)）。

设主臂与从臂都使用角度，两个动作处理器均为恒等变换。从臂肘关节的初次读数为 10°，主臂目标为 40°，单次允许的最大偏移为 5°。若下发前读数仍为 10°，驱动返回 15°；若读数已变为 12°，驱动返回 17°。两种情况下，`observation.state` 中的肘关节读数均为 10，同一行 `action` 中的目标均为 40。

在这个示例中，同一行的 `action - state` 表示遥操作目标与动作前读数的差，即 30°。要估计肘关节在两个控制周期起点之间的实际位移，应比较相邻两行的状态读数。驱动返回的 15° 或 17° 是关节目标，执行器到达的位置还需从后续观测中读取。

### 1.2 Asimov 的速度命令与反馈

内置的 Asimov 驱动显式开启 `record_sent_action`。驱动将缺失的速度分量补零，把 `theta.vel` 从度每秒换算为弧度每秒，再向 SDK 提交速度命令。SDK 返回限幅结果后，驱动将角速度换回度每秒，采集循环用这组返回值记录动作并更新可视化（[asimov.py#L79](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L79)，[asimov.py#L271](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L271)）。

> [!WARNING] 驱动返回值的含义与字段兼容性
> Asimov 以 `wait=False` 提交命令，返回值描述 SDK 提交的速度，固件确认和实际运动需分别查阅相应反馈。为其他机器人开启该选项前，应逐项核对返回键、单位和数据集动作空间。例如，若动作列声明的是末端位姿，用关节字典替换遥操作目标会使组帧函数找不到末端字段。

## 2. 会话装配与数据集特征

通用采集入口 `record()` 先创建机器人并检查控制频率，再创建遥操作器，补齐缺省的处理器。通常三条管线都执行恒等变换，组合遥操作器还需要动作映射与关节保持步骤。由于数据集在设备连接前建立，各管线必须能根据离线特征声明推导出数据列（详见 [[architecture/hardware/embodiment|机器人和遥操作器如何配对]]；[lerobot_record.py#L382](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L382)）。

| 处理管线 | 通用入口用于推导的初始特征 | 运行时输出与用途 |
|---|---|---|
| 遥操作动作管线 | `robot.action_features` | 生成遥操作目标，定义数据集动作列 |
| 机器人观测管线 | `robot.observation_features` | 转换传感读数，定义数据集观测列 |
| 机器人动作管线 | 不参与数据列推导 | 将遥操作目标转换为驱动接受的命令 |

组帧函数 `build_dataset_frame()` 按特征表的 `names` 顺序查找字典值，组成一维 `float32` 向量。例如，若 `names` 为 `["elbow_flex.pos", "gripper.pos"]`，即使夹爪键先插入字典，向量第 0 项仍是肘关节。图像列去掉 `observation.images.` 前缀后直接取原值。缺键会在查找时引发错误，多余的键不会自动成为新列（[feature_utils.py#L128](../../../lerobot/src/lerobot/utils/feature_utils.py#L128)）。

> [!NOTE] 手机采集示例的初始动作特征
> 手机采集示例从 `phone.action_features` 推导动作列，自行创建数据集后直接调用 `record_loop()`。若从机器人关节特征开始推导，删除手机字段的步骤会留下原有的关节键，运行时的末端动作却无法提供这些分量。修改处理器时，可逐步核对特征声明和实际输出键（详见 [[architecture/core/features|特征推导]]；[record.py#L124](../../../lerobot/examples/phone_to_so100/record.py#L124)）。

### 2.1 新建与续录

数据集配置默认以 30 Hz 采集 50 个回合，每回合采集和复位的时限各为 60 秒。外层循环用 `recorded_episodes` 统计本次会话成功提交的回合数，初值为零。因此，续录时 `num_episodes` 指本次计划追加的回合数，已有回合只决定新回合的起始编号（[dataset.py#L33](../../../lerobot/src/lerobot/configs/dataset.py#L33)）。

| 模式 | 仓库标识与兼容性检查 | 源码 |
|---|---|---|
| 新建 | 拒绝以 `eval_` 开头的仓库名；默认给非空 `repo_id` 追加 `_年月日_时分秒` 后缀，设置 `no_stamp` 则保留原名 | [lerobot_record.py#L446](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L446) |
| 续录 | 沿用已有标识，比较 `robot_type`、`fps` 和补齐默认列后的 `features`，排除路径末级的 `info` 字段 | [lerobot_record.py#L427](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L427)、[control_utils.py#L154](../../../lerobot/src/lerobot/common/control_utils.py#L154) |

> [!WARNING] 续录时的物理单位与上传设置
> 同名 `.pos` 字段的单位从行程百分比改为度后，列结构仍可能通过兼容性检查。续录前还应核对设备校准、关节单位与相机安装位置，保证新旧回合的读数含义一致。配置默认开启 `push_to_hub=True`，涉及敏感画面时，应在采集前确定是否上传及仓库可见性。

### 2.2 设备连接与状态所有权

数据集就绪后，通用采集入口先连接遥操作器，再连接机器人，以缩短机器人等待首条命令的时间。随后，入口从遥操作动作管线中提取底盘控制已占用的按键，初始化键盘监听器时排除这些键，避免底盘操作同时触发采集控制事件（[lerobot_record.py#L477](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L477)）。

| 状态 | 责任方 | 更新与重置时机 |
|---|---|---|
| 设备连接与处理器实例 | 采集会话 `record()` | 采集和复位复用同一组实例，会话结束时断开已连接的设备 |
| 参考位姿、上次逆解 | 各有状态的处理器步骤 | 由步骤自行更新和重置；`timer.restart()` 只重置计时 |
| 控制事件 | 键盘监听器与采集循环 | 监听器设置标志，阶段循环和回合外循环分别处理 |
| 未提交帧 | 数据集的回合缓冲区 | `add_frame()` 逐帧追加，回合结束后提交或清空 |
| 采集节拍统计 | 会话共享的 `CycleTimer` | 按回合汇总，复位阶段使用独立计时器 |

## 3. 回合的采集、复位与提交

回合外循环以数据集已有的回合数确定当前编号，调用 `record_loop()` 采集示范。采集结束后，若未请求停止，且还有下一回合或已请求重录，会话先进入手动复位阶段，再处理当前回合的缓冲区。重录时，外循环调用 `clear_episode_buffer()` 丢弃本回合；正常保存时，只有 `save_episode()` 校验并提交成功后，才递增 `recorded_episodes`（[lerobot_record.py#L489](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L489)）。

### 3.1 复位期间的控制权与仿真终止

手动复位沿用 `record_loop()`，调用时省去 `dataset` 和会话共享计时器，保留遥操作器和各处理管线。因此，**复位期间遥操作仍能驱动机器人**，此时产生的动作和观测不写入数据集。若底层调用者在复位时省略遥操作器，循环会跳过发送与写帧，仍按控制周期等待并更新已用时间（[lerobot_record.py#L323](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L323)）。

真机场景由操作人员恢复，仿真辅助函数只对 `SimRobot` 调用 `start_episode()` 重置环境。采集循环在写入本帧后才通过 `episode_ended()` 检查仿真回合是否提前结束。由此，最后一条动作及其执行前的观测保留在同一行，动作执行后的终止观测不会另占一行（[robots/utils.py#L125](../../../lerobot/src/lerobot/robots/utils.py#L125)）。

### 3.2 键盘事件与异常退出

| [按键事件](../../../lerobot/src/lerobot/utils/keyboard_input.py#L434) | 设置的标志 | 对阶段和回合的影响 |
|---|---|---|
| 右箭头 / `n` | `exit_early` | 只提前结束当前阶段，在采集时缩短当前回合，在复位时缩短复位时间 |
| 左箭头 / `r` | `rerecord_episode`、`exit_early` | 采集时请求重录，即使是最后一个回合也会进入复位；随后清空缓冲区，已录回合数保持不变 |
| Esc / `q` | `stop_recording`、`exit_early` | 通常跳过后续复位，仍进入当前回合的保存分支，再结束会话；空缓冲区仍须通过保存校验 |

> [!WARNING] 按键生效时机与中断处理
> 监听器在独立的执行上下文中设置标志。控制循环在下一轮开始时读取并清除 `exit_early`，随后退出当前阶段，已经开始的发送或写帧仍会执行完毕。按 `q` 时外循环有机会提交当前回合；若在提交前因异常直接进入 `finally`，`finalize()` 只负责关闭写入资源，未提交的回合不会自动保存。

异常退出时，`VideoEncodingManager` 会取消待处理的流式视频，或清理录制中断后遗留的非流式临时图像。外层 `finally` 依次汇总计时、结束数据集写入、断开已连接的设备、停止监听和显示。若启用了上传且数据集中已有回合，最后还会推送数据集（文件组织详见 [[architecture/data/storage|数据集写入与存储]]；[video_utils.py#L1348](../../../lerobot/src/lerobot/datasets/video_utils.py#L1348)，[lerobot_record.py#L552](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L552)）。

## 4. 相机曝光、控制周期与数据集时间戳

一行数据对应一次控制循环，其中的关节读数和各路图像可能采自不同的物理时刻。以 SO 为例，驱动先同步读取关节位置，再逐台调用 `read_latest()` 取得最近的图像。各相机在后台独立更新缓存，因此同一行的多路图像可能有不同的曝光时刻；当相机更新慢于控制循环时，连续两行还可能使用同一幅图像（详见 [[architecture/hardware/devices|设备读取与时效]]；[so_follower.py#L167](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L167)）。

控制循环按 `perf_counter()` 测得的实际经过时间判断阶段是否到期。每轮开始时，`CycleTimer.tick()` 累加相邻两轮起点的时间差；本轮工作提前完成时，`wait()` 等待至预定时刻。计时器将启动后的第一组工作量与稳态统计分开处理，并从下一回合的节拍统计中剔除复位、保存和语音提示所占的间隔（[cycle_timer.py#L337](../../../lerobot/src/lerobot/utils/cycle_timer.py#L337)，[cycle_timer.py#L379](../../../lerobot/src/lerobot/utils/cycle_timer.py#L379)）。

数据集写入器按 `frame_index / fps` 计算时间戳。假设目标频率为 30 Hz，连续 30 个控制间隔实际各用时 40 ms，则从第 0 帧到第 30 帧实际经过 1.20 秒，表内时间跨度仍为 1.00 秒。若回放时达到元数据规定的帧率，这段动作的持续时间就会压缩到采集时的约 83%（[dataset_writer.py#L225](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L225)）。

> [!NOTE] 采集降频与回放偏快的排查顺序
> 回放偏快时，先比较采集计时摘要中的有效频率与元数据帧率。表内时间戳由帧号等间隔生成，无法反映采集时的超时。再分段检查 `observe`、`process_obs`、`teleop`、`send`、`record` 和可选的 `telemetry` 耗时。启用相对限幅后应检查 `send` 中新增的总线读取；若流式编码使 `record` 耗时增加，应检查 `feed_frame()` 与编码队列的等待时间（[dataset_writer.py#L254](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L254)）。

## 5. 回放的命令还原与轨迹偏差

通用回放入口 `replay()` 只选取指定回合的 `ACTION` 列，逐行按特征表的 `names` 将动作向量还原为动作字典。每轮回放还会读取机器人当前观测，将动作和观测一同传给默认的恒等动作管线，再调用 `send_action()`。这条管线原样传递动作，回放循环也就不会根据示范状态与实测状态的差异修正轨迹（[lerobot_replay.py#L110](../../../lerobot/src/lerobot/scripts/lerobot_replay.py#L110)，[factory.py#L83](../../../lerobot/src/lerobot/processor/factory.py#L83)）。

> [!NOTE] 回放帧率的来源
> `DatasetReplayConfig.fps` 声明的默认值为 30，但当前回放循环使用数据集元数据 `dataset.fps` 初始化计时器，修改该配置项不会改变回放速度。仿真回放还会校验控制频率，并在仿真回合结束时提前停止（[lerobot_replay.py#L94](../../../lerobot/src/lerobot/scripts/lerobot_replay.py#L94)）。

以第 1 节的 SO 肘关节为例，动作列保存了 40° 的遥操作目标。若回放时肘关节从 20° 起步，同样的 5° 相对限幅会使本轮命令变为 25°。保存遥操作目标使驱动能够按当前状态重新限幅，因此，即使逐帧还原了相同的目标，实际轨迹仍受起始位置、单位、限幅配置与控制节拍共同影响（详见 [[algorithms/control/control|真机控制与限幅]]）。

> [!WARNING] 末端位姿回放需要恢复逆运动学处理器
> SO 驱动只提取以 `.pos` 结尾的关节键，无法直接使用 `ee.x` 等末端字段。手机回放示例显式装配 `InverseKinematicsEEToJoints`，首帧以实测关节位置初始化，后续帧以上一次逆解作为初值。若相同的末端路径产生不同的关节轨迹，应核对首帧观测和各步求解初值（详见 [[algorithms/control/kinematics|运动学、旋转与逆解]]；[replay.py#L56](../../../lerobot/examples/phone_to_so100/replay.py#L56)）。
