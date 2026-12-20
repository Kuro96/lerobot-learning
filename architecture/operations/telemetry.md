# 可观测性与遥测：控制时序、设备反馈与可视化

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/operations/index|运维与案例卷]] · [[architecture/runtime/transport|上一章：传输协议]] · [[architecture/operations/operations|下一章：作业与发布]]

遥测系统在示范采集和自主执行期间记录观测、动作与策略预测，在数据集回放时按帧对齐图像、动作与评分。控制循环决定记录哪个阶段的动作，设备驱动维护反馈快照，可视化后端将各类记录映射到时间轴。LeRobot 0.7.2 的实时遥测入口是 `lerobot-record` 和 `lerobot-rollout`，数据集回放入口是 `lerobot-dataset-viz`。

## 1. 时间基准与状态归属

| 时间信息 | 维护方 | 用途 | 源码入口 |
|---|---|---|---|
| 距上次反馈的时间与反馈序号 | 相机读取接口与电机驱动 | 判断最近一次控制后是否收到新反馈 | [camera.py#L122](../../../lerobot/src/lerobot/cameras/camera.py#L122)、[mit_bus.py#L170](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L170) |
| 控制循环的单调时间 | 控制循环中的 `CycleTimer` | 统计工作耗时、超出预算的次数、等待时间与实际命令频率 | [cycle_timer.py#L353](../../../lerobot/src/lerobot/utils/cycle_timer.py#L353) |
| 实时日志的发送时间 | Foxglove 实时可视化后端 | 关联同一次日志调用提交的观测、动作与预测 | [foxglove_visualization.py#L420](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L420) |
| 数据集时间 | 数据集保存帧时间戳，回放程序维护帧索引 | 按回合号和帧号将评分与动作对齐 | [lerobot_dataset_viz.py#L302](../../../lerobot/src/lerobot/scripts/lerobot_dataset_viz.py#L302) |

控制循环可以在不同时刻读取各个传感器，再将读数一次性提交给可视化后端。Foxglove 每次记录实时日志时只调用一次 `time.time_ns()`，图像、标量与预测因而共享同一个发送时间戳。要测量从相机采集到执行器命令发出的延迟，还需分别记录采集时刻和命令发送时刻，并将两者换算到同一时间基准。

## 2. 控制周期与动作记录

### 2.1 控制时隙与策略周期的耗时统计

动作插值将一个策略周期划分为多个控制时隙。计时器按累计截止时间安排等待，某个时隙的工作耗时超过预算时，可以占用后续时隙的等待时间。因此，`slot_overruns` 逐个统计超出预算的时隙，`groups_over` 则按整组实际工作耗时之和判断策略周期是否超出预算（[cycle_timer.py#L375](../../../lerobot/src/lerobot/utils/cycle_timer.py#L375)）。

以策略频率 20 Hz、插值倍率 4 为例，每个策略周期为 50 ms，包含 4 个 12.5 ms 的控制时隙。下表中两组稳态数据的首个时隙均耗时 22 ms，插值动作的平滑度都可能因此降低。两组的差别在于，第一组可利用后续时隙的余量补偿延迟，第二组的工作总耗时则超过了整个策略周期。

| 各时隙实际工作耗时（ms） | 单个时隙超出预算的情况 | 整组工作耗时 | 整组预算 |
|---|---|---:|---|
| `[22,4,4,4]` | 首个时隙超过 12.5 ms | 34 ms | 仍有 16 ms 可用于等待 |
| `[22,10,10,10]` | 首个时隙超过 12.5 ms | 52 ms | 超出 50 ms 的预算 2 ms |

> [!NOTE] 首组统计与实际命令频率
> 第一组可能包含两次相邻的推理和设备初始化，因此不参与整组稳态判断，各控制步（tick）仍计入工作耗时。实际命令频率等于已统计的 tick 数除以对应的时间跨度，调度等待过长也会使频率偏低。动作队列没有新目标时，计时器另记 `starved_tick`（[cycle_timer.py#L449](../../../lerobot/src/lerobot/utils/cycle_timer.py#L449)，详见 [[algorithms/control/scheduling|动作调度]]）。

### 2.2 示范采集与自主执行的动作来源

示范采集时，`lerobot-record` 先将经过遥操作处理的动作存入 `action_values`，再通过机器人动作处理器转换目标并调用驱动。仅当启用 `record_sent_action` 时，驱动返回值才会覆盖 `action_values`。数据集写入器和实时可视化后端都读取这个变量，因此两处记录即使一致，也可能与驱动限幅后的目标有差异（[lerobot_record.py#L307](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L307)、[lerobot_record.py#L333](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L333)）。

自主执行时，`lerobot-rollout` 通过 `send_next_action` 按动作分量的顺序为插值向量中的各个值命名，组成 `action_dict`。设备接收的是 `robot_action_processor` 的输出，返回的 `transition` 则保留处理前的 `action_dict`，供实时遥测读取（[core.py#L560](../../../lerobot/src/lerobot/rollout/strategies/core.py#L560)、[core.py#L373](../../../lerobot/src/lerobot/rollout/strategies/core.py#L373)）。

```mermaid
flowchart TD
  subgraph Record["示范采集"]
    T["处理后的遥操动作"] --> A["写入 action_values"]
    A --> R["机器人动作处理器"] --> D["驱动发送动作并返回结果"]
    D --> C{"启用 record_sent_action"}
    C -->|是| V["用驱动返回值覆盖 action_values"]
    C -->|否| K["保留原 action_values"]
    V --> L["写入数据集并记录实时遥测"]
    K --> L
  end
  subgraph Rollout["自主执行"]
    I["插值后的动作向量"] --> N["按分量命名，生成 action_dict"]
    N --> P["robot_action_processor"] --> H["向设备发送动作"]
    N --> B["在 transition 中保留 action_dict"] --> M["记录实时遥测"]
    F["模型附带的预测"] -->|仅在取新策略动作时| M
  end
```

## 3. 电机反馈的有效性与控制状态确认

### 3.1 Metal 总线的快照与读取接口

Metal 中间件根据反馈地址或载荷中的 ID 识别电机，只要其中一项匹配，接收帧就可能替换共享快照。驱动读取快照时先记录原始接收计数，再核对仲裁 ID、载荷 ID 和已知状态码，丢弃归属错误的快照。因此，总线接收计数增加时，指定关节仍可能缺少有效读数（[mit_bus.py#L324](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L324)）。

| 读取入口 | 读取与校验方式 | 调用方可用的信息 |
|---|---|---|
| [read_states](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L141) | 等待全部电机的反馈均在有效期内且无故障；使能宽限期结束后检查意外失能 | 返回整组状态；超时、故障或意外失能时抛出连接错误 |
| `read_fresh` | 刷新一次，返回状态、新鲜度和使能掩码 | 结合对应掩码解释位置、速度和力矩 |
| `sample` | 在同一把锁内取得状态、有效性与序号 | 对比前后两次采样的序号，判断本轮是否收到新帧 |

> [!WARNING] 缺失快照的占位值与电机量程
> 数值转换时，缺失快照的位置、速度和力矩暂以三个零填充。若丢失有效掩码，失联关节就会显示为零位置、零速度和零力矩。对有效读数，适配层还需补偿协议型号与实际电机的量程差异：发送时将位置、速度和力矩分别除以各自的量程比，读取时再乘回相应的比值，增益值原样发送（[mit_bus.py#L442](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L442)、[mit_bus.py#L308](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L308)）。

### 3.2 使能请求、反馈确认与失能清理

驱动以本地 `enabled` 标志记录设备是否需要执行失能清理。`enable` 在向中间件下达使能命令前就将该标志置为真，使得部分电机使能成功后即使操作中断，清理流程仍会尝试失能。只有 `disable_torque` 收到失能确认后才会清除标志；若等待超时，驱动保留待处理状态（[mit_bus.py#L261](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L261)）。

| 阶段 | 驱动操作 | 确认条件 | 源码入口 |
|---|---|---|---|
| 预装保持目标 | 在电机尚未使能时为臂关节写入保持参数，夹爪增益取零 | `send_confirmed` 先等待总线安静，再发送两轮；任一轮未获确认的电机均列入返回列表 | [mit_bus.py#L183](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L183) |
| 确认使能或失能 | `_confirm_torque` 逐轮核对每台电机的反馈序号与使能状态；判断失能时将故障也视为未使能 | 每轮所有电机的反馈都须比基准更新，且状态与目标一致；任一电机不满足条件就将连续确认次数清零 | [mit_bus.py#L406](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L406) |

> [!NOTE] 接收线程与命令发送之间的竞态
> 接收线程可能在命令发送前就已取出一帧，直到命令发送后才将它发布到共享快照。此时接收计数虽然增加了一次，快照仍反映命令发出前的状态。为减少旧帧延迟发布造成的误判，驱动设置了 3 ms 的总线安静间隔，并要求连续两次确认（[mit_bus.py#L52](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L52)）。

> [!WARNING] CAN 探测与测速会向电机发送使能帧
> 真机诊断前应根据电机使能后的运动风险安排机械支撑和停机措施。`lerobot-setup-can` 探测指定 ID 时先发送使能帧，收集响应后再发送失能帧。测速循环则重复发送使能帧，结束时直接关闭总线，未发送对应的失能帧（[lerobot_setup_can.py#L123](../../../lerobot/src/lerobot/scripts/lerobot_setup_can.py#L123)、[lerobot_setup_can.py#L248](../../../lerobot/src/lerobot/scripts/lerobot_setup_can.py#L248)）。
>
> 测速循环只要通过 `recv` 收到任一消息，就将本次测量计为成功，再根据成功样本的平均延迟估算频率。若总线上的其他设备恰好在使能帧发出后先返回消息，程序也会把这段等待时间计入平均值，导致估算频率偏离指定电机的实际响应频率。

## 4. 相机特征、检测框与深度图显示

实时可视化后端通过相机特征名关联观测图像与策略预测。以名为 `front` 的相机为例，采集端使用的短名称、可视化后端记录的图像名称与模型输入键可能各不相同。绘制检测框时，后端需要先找到对应的相机画面，再根据这幅图像的宽度和高度还原像素坐标。

| 后端 | 特征名与画面的对应关系 | 源码入口 |
|---|---|---|
| Rerun | 实时记录将 `front` 写为 `observation.front`，模型可能使用 `observation.images.front`。匹配时尝试原名及这两种规范前缀，在已记录的图像尺寸中查找对应画面 | [rerun_visualization.py#L162](../../../lerobot/src/lerobot/utils/rerun_visualization.py#L162) |
| Foxglove | 图像使用规范化的主题名，如 `/observation/images/front`；标量按观测与动作分别聚合 | [foxglove_visualization.py#L123](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L123) |

两个后端都只绘制批次中第一个环境的策略预测。检测框的横坐标按图像宽度缩放，纵坐标按图像高度缩放。例如，在 640×480 的图像上，比例坐标 `[0.25,0.1,0.75,0.6]` 对应的像素坐标为 `[160,48,480,288]`（[rerun_visualization.py#L202](../../../lerobot/src/lerobot/utils/rerun_visualization.py#L202)、[foxglove_visualization.py#L303](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L303)）。

> [!NOTE] 主题名冲突、坐标还原与检测框更新
> Foxglove 将名称中的点替换为下划线，`arm.left` 和 `arm_left` 因而可能映射到同一主题。若模型以补边后的图像为基准输出比例坐标，须先在模型侧还原到相机画面的坐标系，再交给可视化后端（详见 [[algorithms/training/imaging|几何重采样]]）。
>
> 自主执行的控制循环只在取出新策略动作时将模型附带的预测传给可视化后端。插值期间，动作目标可以逐个时隙更新，而检测框仍保留上一次预测的结果。后端收到显式的空检测列表时会清除旧框；若找不到匹配的相机，则跳过该框的绘制。

> [!WARNING] 逐帧调整深度图对比度会改变同一距离的显示值
> Foxglove 实时路径将非 `uint8` 的单通道图像视为深度图，默认把输入范围线性映射到以零为起点的显示范围，浮点图像的上限为 1，整数图像为 10000。未指定固定范围时，后端以当前帧的最小值和最大值为界（[foxglove_visualization.py#L245](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L245)）。
>
> 例如，同一物体始终距相机 1 m，两帧浮点深度图的范围分别为 `[0,2]` 和 `[0,4]`，对应的显示值就从 0.5 降为 0.25。Foxglove 回放数据集时显式传入 `raw_depth_values=True`，跳过上述映射；Rerun 实时路径则按单通道帧的数据类型选择每米对应的单位数（[foxglove_visualization.py#L593](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L593)、[rerun_visualization.py#L143](../../../lerobot/src/lerobot/utils/rerun_visualization.py#L143)）。

## 5. 数据集回放与 RTC 轨迹的时间坐标

### 5.1 回放时间轴与帧定位

数据集回放入口 `lerobot-dataset-viz` 先根据评分名和可选信号加载回合分数，再选择可视化后端。Rerun 逐帧设置回合内的相对索引和数据时间戳。Foxglove 优先将 `hf_dataset["timestamp"]` 中的时间戳换算为纳秒；缺少该表时，则按帧索引与帧率之比 $i/\mathrm{fps}$ 构造等间隔时间轴（[lerobot_dataset_viz.py#L210](../../../lerobot/src/lerobot/scripts/lerobot_dataset_viz.py#L210)、[foxglove_visualization.py#L518](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L518)）。

Foxglove 在有序时间轴上对光标时刻做二分查找，将右侧插入点减一，再把所得索引限制在合法范围内。例如，帧时间戳为 `[0,33,67,100]` ms，光标位于 60 ms 时，回放程序选取 33 ms 的帧。若多个帧的时间戳相同，则选取其中最后一帧。训练读取器另按时间容差匹配样本（[foxglove_visualization.py#L659](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L659)，详见 [[architecture/data/reading|时间窗读取]]）。

> [!NOTE] 后台回放的锁与光标推进上限
> 后台线程在锁内更新光标、取出跳转请求并计算待发送的帧范围，在锁外解码和发送，暂停期间仍可处理跳转。若一次解码阻塞 0.8 秒，下一轮光标最多推进 0.25 秒乘以播放速度。这个上限限制了单次追赶所需的工作量，也可能使画面落后于墙钟时间，因此计算运动速度时应使用帧上的数据时间戳（[foxglove_visualization.py#L713](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L713)）。

### 5.2 RTC 的去噪时间与动作编号

RTC 调试跟踪器将去噪时间四舍五入到小数点后六位，以此作为字典键。相同键的后续调用只覆盖本次传入的非空字段，因而可以分次补齐同一时刻的原始速度、修正项与最终结果。记录数超过容量时，跟踪器删除最先插入的键（[debug_tracker.py#L164](../../../lerobot/src/lerobot/policies/rtc/debug_tracker.py#L164)，详见 [[algorithms/control/rtc|采样器中的时间参数]]）。

轨迹图的横轴表示动作在序列中的编号，从 `start_from` 开始连续递增。绘图函数对三维输入只取批次中的第一个样本，绘制的曲线数取动作维度与可用子图数量中的较小值。比较两个预测块时，应将各自的 `start_from` 设为对应的实际起始动作编号，使同一动作在两幅图中具有相同的横坐标（[debug_visualizer.py#L65](../../../lerobot/src/lerobot/policies/rtc/debug_visualizer.py#L65)）。

## 6. 动作、反馈与调试记录的偏差排查

当动作曲线已到达目标而画面中的夹爪仍在移动时，可能是曲线记录了限幅前的请求，也可能是相机帧较旧，或机构在收到目标后仍需时间完成运动。使能协议确认的是控制状态；判断关节是否到达目标，需将下发目标与随后取得的有效实测位置按时间对齐，再结合 [[algorithms/control/control|控制器与机械响应]] 分析误差。

| 排查对象 | 定位依据 | 核查步骤 |
|---|---|---|
| 示范与动作曲线 | 回合号、帧号与 `record_sent_action` | 对比处理后的遥操值、数据集中的动作与驱动返回的目标，确定限幅发生在记录之前还是之后 |
| 自主执行的动作 | 推理请求与动作块内索引 | 对比插值后的 `action_dict`、机器人动作处理器输出与驱动下发目标 |
| 命令发送节奏 | 控制循环的单调时间 | 分别核查单个时隙与整组是否逾期，再检查调度等待和队列缺少新目标的记录 |
| 设备反馈与画面 | 电机反馈序号、有效掩码与相机帧的采集时刻 | 确认命令发出后收到新的有效反馈，再按采集时刻核对关节位置与画面 |
| RTC 调试记录减少 | 采样轮次与去噪时间键 | 跨多次采样复用跟踪器而未重置时，相同时间网格上的记录会合并；另需核查容量是否触发了旧键删除 |

示范标签与限幅目标之间的偏差还会传递到训练和部署。例如，策略若学习了操作者请求的目标，换用限幅范围更宽的设备后，同一请求可能产生更大的单步位移。沿录制、训练与执行路径追踪这一偏差的完整示例见 [[architecture/operations/journeys|跨模块案例]]。
