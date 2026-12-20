# 采集与回放：一帧里的动作究竟指什么
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/data/storage|下一章：数据集存储]]

假设 SO 从臂的肘关节读数是 10°，主臂要求 40°，本次最多允许偏离当前位置 5°。如果下发前再读仍是 10°，从臂驱动返回 15°。打开采集结果，却可能在同一行读到 `observation.state` 中的 10 和 `action` 中的 40。**这行记录配对的是动作前的观测与遥操作目标**。要知道肘关节后来走到哪里，还得沿时间轴去看后续观测。

这个例子假设两端都用角度，动作处理器为恒等变换。更换机器人或记录末端位姿时，先找出决定动作列的那条分支。

## 一轮循环中有四种动作

[RecordConfig](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L200) 要求提供遥操作器。采集策略执行轨迹走 [[architecture/runtime/rollout|策略部署与轨迹记录]]。`record()` 管理整个会话，`record_loop()` 只管一个有时限的阶段，后者也用于手动复位。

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

读 [observe 与 teleop 段](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L287) 时，沿变量名区分四种动作：

| 变量 | 决定者 | 手机控制 SO 的例子 |
|---|---|---|
| `act` | 遥操作器 | 手机位置、旋转和按键 |
| `act_processed_teleop` | 遥操作动作处理器 | 目标末端位置、旋转向量和夹爪位置 |
| `robot_action_to_send` | 机器人动作处理器 | 逆解得到的各关节目标和夹爪目标 |
| `sent_action` | 驱动的返回约定 | SO 返回相对限幅后的 `.pos` 字典 |

两个动作处理器都收到原始 `obs`。观测处理器可以把关节转成末端位姿供存储，逆解仍能拿原始关节当初值。标准的 [RobotActionProcessorStep](../../../lerobot/src/lerobot/processor/pipeline.py#L2079) 把动作字典的浅拷贝交给 `action()`；在自定义步骤中原地改写嵌套数组仍可能影响共用该数组的记录值。

看 [send 与 record 段](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L328)：程序先完成发送，再决定用哪个动作组帧。基类 [Robot.record_sent_action](../../../lerobot/src/lerobot/robots/robot.py#L57) 默认关闭。SO 在 [send_action](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L206) 内部另读当前位置并限幅，记录器保留先前的目标。若第二次读数变成 12°，返回值随之变为 17°，记录行仍是 10 与 40。相邻两行的状态差可用于估计这段时间的运动；本行 `action - state` 只表示遥操作目标与动作前读数的差。

当前内置驱动中，[Asimov 显式开启开关](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L79)。它把缺失速度补零，把 `theta.vel` 从度每秒换成弧度每秒，提交速度命令，再把 [SDK 返回的限幅结果](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L271) 换回对外单位。记录和可视化都采用这个结果。调用采用 `wait=False`，返回值描述提交的命令；固件确认和实际运动还需相应的反馈。要为另一台机器人打开这个开关，先逐项核对返回键、单位和数据集动作空间。用关节字典替换末端位姿时，组帧会找不到末端键。

## 先确定列，再连接设备

[会话初始化](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L382) 创建机器人、检查控制频率、创建遥操作器，随后补齐缺省处理器。普通情况下三条管线都是恒等变换；组合遥操作器有额外的映射和关节保持步骤，见 [[architecture/hardware/embodiment|机器人和遥操作器如何配对]]。此时设备尚未连接，特征声明必须能够离线求值。

通用 `record()` 把 `robot.action_features` 交给遥操作动作管线推导动作列，把 `robot.observation_features` 交给观测管线推导观测列。下发前的机器人动作管线没有参与列定义。[build_dataset_frame](../../../lerobot/src/lerobot/utils/feature_utils.py#L128) 按特征表的 `names` 查字典并打包一维 `float32` 向量；图像则去掉 `observation.images.` 前缀取原值。例如 `names` 为 `["elbow_flex.pos", "gripper.pos"]`，即使字典先插入夹爪，向量第 0 项仍然是肘部。缺键会在查表时暴露，多余的键不会自行成为新列。

[手机采集示例](../../../lerobot/examples/phone_to_so100/record.py#L124)自行创建数据集，动作特征从 `phone.action_features` 起步，再直接调用 `record_loop()`。若改从关节特征起步，删除手机字段的步骤会留下原来的关节键，末端动作却无法提供这些列。修改处理器时可沿 [[architecture/core/features|特征推导]] 逐步对照声明与运行时键。

建库分两路：

- [新建](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L446)拒绝仓库名以 `eval_` 开头，默认给非空 `repo_id` 加 `_年月日_时分秒` 后缀；`no_stamp` 保留原名。[数据集配置](../../../lerobot/src/lerobot/configs/dataset.py#L33) 默认 30 Hz、采集和复位各 60 秒、50 个 episode，`push_to_hub=True`。涉及敏感画面时，应在采集前决定上传及可见性。
- [续录](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L427)沿用已有标识。[兼容性检查](../../../lerobot/src/lerobot/common/control_utils.py#L154)比较 `robot_type`、`fps`、补齐默认列的 `features`，排除末级 `info`。同名 `.pos` 从百分比改为度可能保持相同列结构；续录还应核对校准、单位和相机安装。循环的 `recorded_episodes` 从零开始，因此 `num_episodes` 表示本次计划再录多少段。

连接顺序是遥操作器在先、机器人在后，缩短机器人等待首条命令的时间。[键盘监听器](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L477)会排除底盘映射已占用的键。设备连接、采集、复位期间，处理器实例由会话持有并跨阶段传递；`timer.restart()` 重置计时，带记忆的参考位姿、上次逆解等由各步骤自行管理。

## 一段何时保存，何时丢弃

沿 [episode 外循环](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L489) 追踪一次“录完后想重来”的操作。监听器在另一个执行上下文改标志；控制循环在下一轮开始时读取 `exit_early`、清掉它并退出。已经进入的发送或写帧会继续执行。

| [按键事件](../../../lerobot/src/lerobot/utils/keyboard_input.py#L434) | 标志及后续行为 |
|---|---|
| 右箭头 / `n` | 只提前结束当前阶段。在采集时缩短当前段，在复位时缩短复位时间。 |
| 左箭头 / `r` | 同时置 `rerecord_episode` 与 `exit_early`。若在采集时触发，即使是最后一段也会进入复位；随后清空缓冲区，段数不增加。 |
| Esc / `q` | 同时置 `stop_recording` 与 `exit_early`。通常跳过后续复位，仍走当前段保存分支，然后结束会话。空缓冲区仍受保存校验约束。 |

复位也调用 `record_loop()`，省去 `dataset` 和共享计时器。**复位期间遥操作仍能驱动机器人**。真机场景需要人工恢复；[仿真辅助函数](../../../lerobot/src/lerobot/robots/utils.py#L125)只对 `SimRobot` 调用 `start_episode()`，并可通过 `episode_ended()` 提前收尾。采集循环先写当前行再检查结束，所以最后一条动作保留，动作后的终止观测没有另加一行。若低层调用者在复位时省略遥操作器，[无动作分支](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L323)仍等待并推进计时。

`add_frame()` 把数据放入段缓冲区，`save_episode()` 才校验并提交该段；中断进 `finally` 与按 `q` 正常离开循环有不同结果。[VideoEncodingManager](../../../lerobot/src/lerobot/datasets/video_utils.py#L1348) 在异常退出时取消待处理的流式视频，或清理被打断的非流式临时图像；外层 [finally](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L552) 依次汇总计时、收尾数据集、断开已连接设备、停止监听和显示，并在启用上传且已有段时推送。这里的 `finalize()` 负责关闭写入资源，当前段的提交点仍在循环内。文件组织见 [[architecture/data/storage|数据集写入与存储]]。

## 三种时间：相机、控制循环、数据集

以 SO 为例，[观测](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L167) 先同步读关节，再逐台取最近的图像。每个相机后台更新自己的缓存；同一帧中的图像可以来自不同曝光时刻。相机慢于控制循环时，`read_latest()` 还可能连续取到同一幅图，详见 [[architecture/hardware/devices|设备读取与时效]]。

`record_loop()` 按 `perf_counter()` 经过的秒数决定退出。[CycleTimer.tick](../../../lerobot/src/lerobot/utils/cycle_timer.py#L337) 累计相邻轮起点的时间差，[wait](../../../lerobot/src/lerobot/utils/cycle_timer.py#L379) 在期限前等待，启动后的第一组工作量单独对待。采集把 `observe`、`process_obs`、`teleop`、`send`、`record` 和可选的 `telemetry` 分开计时。若打开相对限幅后掉速，应同时看 `send` 中新增的读总线耗时；若开启流式编码后 `record` 变慢，应追到 [feed_frame](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L254) 和编码队列。复位使用独立计时器，保存与提示的间隔从下一段统计中剔除。

[写入器](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L225)按 `frame_index / fps` 生成时间戳。假设目标 30 Hz，某段连续 30 个间隔实际都用时 40 ms，则从第 0 帧到第 30 帧经历了 1.20 秒，表中跨度仍为 1.00 秒。按表回放这部分动作会把时间压缩到原来的约 83%。排查“回放偏快”时，比较采集计时摘要的有效频率与元数据频率，比检查表内时间戳是否等间隔更有用。

## 回放在哪些条件下能还原命令

[通用 replay](../../../lerobot/src/lerobot/scripts/lerobot_replay.py#L110) 只选指定 episode 和 `ACTION` 列。它逐行用 `names` 重建字典，读取当前机器人观测，把两者送入[默认恒等动作管线](../../../lerobot/src/lerobot/processor/factory.py#L83)，再调用 `send_action()`。定时器读的是数据集元数据 `dataset.fps`；[DatasetReplayConfig.fps](../../../lerobot/src/lerobot/scripts/lerobot_replay.py#L94) 虽然声明了默认 30，当前循环没有拿它调速。仿真会校验频率并在段结束时提前停止。

回到开头的 40° 目标。如果回放起始肘角是 20°，同样的 5° 限幅将给出 25°。保存目标让驱动可以按当前状态重新限幅，也意味着起点、单位、限幅配置和节拍共同决定轨迹。通用回放虽读了观测，恒等步骤并不会比较示范状态与实测状态来纠偏。

若表里是 `ee.x` 等末端字段，SO 驱动只收集以 `.pos` 结尾的键。此时应沿[手机回放示例](../../../lerobot/examples/phone_to_so100/replay.py#L56)追踪：它显式恢复 `InverseKinematicsEEToJoints`，首帧由观测初始化，之后用上次解作为初猜。要判断相同末端路径为什么出现不同关节轨迹，接着看 [[algorithms/control/kinematics|运动学、旋转与逆解]]。定位目标被改写的步骤，见 [[algorithms/control/control|真机控制与限幅]]。
