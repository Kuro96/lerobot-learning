# 从屏幕上的曲线追到执行器：时间戳、反馈与可视化

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/operations/operations|下一章：作业与发布]]

画面中手爪还在移动，动作曲线已到达目标。可能是目标先发出、机构稍后到达；也可能是相机帧较旧，或者图表记录的是限幅前的请求。要区分它们，先问**数值从哪一层取出，时间戳在哪一层生成**。

## 一、同一个面板上的四种时间

| 时间 | 产生位置 | 适合比较什么 |
|---|---|---|
| 设备反馈的年龄与序号 | [相机读取接口](../../../lerobot/src/lerobot/cameras/camera.py#L122)、[电机快照](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L170) | 读数是否为最近一次控制后的新反馈 |
| 控制循环的单调时间 | [CycleTimer](../../../lerobot/src/lerobot/utils/cycle_timer.py#L353) | 工作耗时、超预算、等待以及实际发送节奏 |
| 发送给观察工具的时间 | [实时 Foxglove 路径](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L420) | 同一次日志调用中有哪些观测、动作和预测 |
| 数据集时间 | [数据回看](../../../lerobot/src/lerobot/scripts/lerobot_dataset_viz.py#L302) | 某回合的哪一帧、哪一段分数与动作对齐 |

控制路径可以在几个不同时间取得传感器数据，随后一次提交给观察工具。在 Foxglove 实时路径中，一次调用取得一个 `time.time_ns()`，交给图像、标量和预测。三条曲线同一刻出现，说明它们在这一次调用中一起发出。若要测相机到执行器的延迟，还需要采集与发送端各自的时刻，以及可比较的时钟。

### 控制循环怎样计算“超时”

设策略频率 20 Hz，插值倍率 4。一个策略周期 50 ms，分为四个 12.5 ms 的控制时隙。假设稳态中四段实际工作分别耗时 `[22,4,4,4]` ms：

- 第一段超过单个时隙，插值平滑度可能降低。
- 四段工作合计 34 ms，仍有 16 ms 供这一组等待。计时器按累计截止时间等待，晚到的第一段可以消耗后一段的余量。
- 如果四段耗时改为 `[22,10,10,10]` ms，合计 52 ms，整组超过策略预算。

[源码](../../../lerobot/src/lerobot/utils/cycle_timer.py#L375)分别计数 `slot_overruns` 与 `groups_over`。第一组可能包含两次相邻推理和设备初始化，退出整组稳态判断，但各 tick 仍进入工作时间统计。组判断使用实际工作总和；[实际命令频率](../../../lerobot/src/lerobot/utils/cycle_timer.py#L449)用已统计的 tick 数除以时间跨度。因此调度等待过长也可能造成实际频率偏低。队列无新目标时另记 `starved_tick`，见 [[algorithms/control/scheduling|动作调度]]。

### 采集和自主执行分别把哪个动作交给图表

`lerobot-record` [先保存处理过的遥操值](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L307)，执行机器人动作处理后调用驱动。仅当 `record_sent_action` 开启时，`action_values` 改为驱动返回值。[落盘和可视化](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L333)都使用这个变量。图表与示范一致时，仍可能和驱动限幅后的目标有差别。

`lerobot-rollout` 的 [send_next_action](../../../lerobot/src/lerobot/rollout/strategies/core.py#L560)按顺序将插值后的向量命名为 `action_dict`。发给设备的是 `robot_action_processor` 的结果。返回的 transition 里保存 `action_dict`，供[遥测调用](../../../lerobot/src/lerobot/rollout/strategies/core.py#L373)等使用。模型附带的预测只在取新策略动作的时刻传入。插值期间看到目标继续前进、预测框没有换新，有可能正是两种更新频率的差异。

## 二、从总线区分收到数据、收到新数据和确认状态

以 Metal 为例。中间件按反馈地址或载荷里的 ID 识别来源，其中一项碰巧匹配也可能替换快照。驱动在[读取快照](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L324)时再次核对仲裁 ID、载荷 ID 和已知状态码。先记录原始接收计数，再丢弃归属错误的快照。因此“总线有流量”和“该关节有有效读数”可以同时给出不同答案。

| 入口 | 成功标准 | 调用方需要解释的量 |
|---|---|---|
| [read_states](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L141) | 等待全部反馈新鲜、无故障；使能宽限期后检查意外失能 | 超时、故障或意外失能抛出连接错误 |
| `read_fresh` | 刷新一次，返回状态、新鲜度和使能掩码 | 位置、速度和力矩只在对应掩码下解释 |
| `sample` | 同一锁内取状态、有效性与序号 | 判断本轮是否收到了新帧 |

[数值转换](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L442)对缺失快照暂填三个零。若调用方丢失有效掩码，失联关节会显示成“零位置、零速度、零力矩”。此外，适配层使用的协议型号和实际电机量程有差别。[发出时](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L308)将位置、速度、力矩除以各自的量程比，读取时再乘回来。增益值原样发送。

### 为什么一次新反馈仍然不足以确认使能

接收线程可能已经取出一帧，但还没发布到共享快照。命令发送后，该旧帧的发布会让计数增加一次。为处理这个时间差，驱动设置了[3 ms 安静间隔和连续两次确认](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L52)。

1. [预装保持目标](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L183)在未使能时给臂关节写保持参数，夹爪增益取零。`send_confirmed` 先等总线安静，再发两轮；任一轮未确认的电机会进入结果列表。
2. `enable` 在向中间件下达使能前就将本地 `enabled` 置真。即使只有部分设备完成使能，清理路径也会尝试失能。
3. [_confirm_torque](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L406)要求每轮每台电机都有比基准更新的反馈，且使能状态与目标一致。任何一台未满足就把连续计数清零。失能判断把故障也视为没有使能。
4. [disable_torque](../../../lerobot/src/lerobot/robots/metal_follower/mit_bus.py#L261)收到确认后才清本地标记。超时会留下待处理状态。

这个协议确认的是控制状态。要判断关节是否抵达目标，还要将随后有效的实测位置与目标按时间对齐，并结合 [[algorithms/control/control|控制器与机械响应]] 解释误差。

**诊断命令也可能驱动硬件。** [lerobot-setup-can 的探测](../../../lerobot/src/lerobot/scripts/lerobot_setup_can.py#L123)向指定 ID 发使能帧，收集响应后发失能帧。[测速循环](../../../lerobot/src/lerobot/scripts/lerobot_setup_can.py#L248)重复发送使能帧，循环后关闭总线，在这条测速路径末尾没有对应的失能发送。它把 `recv` 得到的任一消息计作一次成功，以成功样本的平均延迟估算频率。总线上存在其他发言者时，输出值可能包含其他设备的消息。真机诊断前应按设备的使能风险安排支撑和停机措施。

## 三、从特征名到图像和检测框

实时 Rerun 将 `front` 记为 `observation.front`。模型可能使用 `observation.images.front`。[相机匹配](../../../lerobot/src/lerobot/utils/rerun_visualization.py#L162)尝试原名和两种规范前缀，从已记录的图像尺寸中找对应画面。Foxglove 则[规范化主题名](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L123)，图像如 `/observation/images/front`，标量按观测与动作聚合。由于名字里的点会替换为下划线，`arm.left` 与 `arm_left` 可能映到同一主题。

两条路径的策略预测都取**批次第一个环境**。对 640×480 的图像，比例框 `[0.25,0.1,0.75,0.6]` 转为 `[160,48,480,288]`。见 [Rerun 比例到像素](../../../lerobot/src/lerobot/utils/rerun_visualization.py#L202)和 [Foxglove 标注](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L303)。空检测列表会清框。相机没找到时跳过框，这与明确返回空列表的效果不同。如果模型在补边画面上输出比例，先在模型侧还原到对应相机的坐标，计算方式见 [[algorithms/training/imaging|几何重采样]]。

**深度对比度的陷阱。** [实时 Foxglove 图像函数](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L245)把非 `uint8` 单通道视为深度。默认将输入范围线性映射到显示上限，浮点为 1，整数为 10000。没有固定范围时，使用该帧的最小和最大值。若同一物体距离为 1 m，两帧范围分别是 `[0,2]` 和 `[0,4]`，它在显示值中从 0.5 变成 0.25。[数据集回看](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L593)显式传入 `raw_depth_values=True`，跳过这步。Rerun 实时路径则[依据单通道帧类型选择每米单位数](../../../lerobot/src/lerobot/utils/rerun_visualization.py#L143)。

## 四、拖动回放滑块时读哪一帧

[lerobot-dataset-viz](../../../lerobot/src/lerobot/scripts/lerobot_dataset_viz.py#L210)先按评分名和可选信号加载回合分数，再选择可视化路径。Rerun 路径逐帧设置相对索引和数据时间戳。Foxglove 的[时间轴](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L518)优先从 `hf_dataset["timestamp"]` 取得纳秒；缺少该表时按 `i/fps` 建立网格。

[定位函数](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L659)使用右侧二分插入点减一并限制到合法范围。给定有序时刻 `[0,33,67,100]` ms，光标在 60 ms，读出的是 33 ms 的帧。重复时间戳会取最后一项。这与训练读取器的时间容差问题不同，见 [[architecture/data/reading|时间窗读取]]。

[后台回放](../../../lerobot/src/lerobot/utils/foxglove_visualization.py#L713)在锁内更新光标、取跳转请求、计算待发范围，在锁外解码与发送。暂停时也能处理跳转。若一次解码阻塞 0.8 秒，下一轮最多按 0.25 秒乘播放速度推进光标。它限制一次追赶的工作量，画面可能落后于墙钟。回看数据时应以帧上的时间戳计算速度。

## 五、为什么 RTC 调试记录有时少了几步

[RTC Tracker](../../../lerobot/src/lerobot/policies/rtc/debug_tracker.py#L164)用去噪时间四舍五入到六位小数作为字典键。相同键更新已有记录，只覆盖本次传入的非空字段。超过容量则删除最先插入的键。这样同一时间的原始速度、修正项和最终结果可以在不同调用中补齐。若跨多次采样复用同一个跟踪器且未重置，同一时间网格也会合并记录。这里的时间是 [[algorithms/control/rtc|采样器中的时间参数]]。

把某次记录交给[轨迹绘图函数](../../../lerobot/src/lerobot/policies/rtc/debug_visualizer.py#L65)后，三维输入只取批次第一个样本，横轴从 `start_from` 开始连续编号，曲线数量取动作维数和可用子图数量的较小值。要对齐两块预测，应按它们各自对应的实际起始动作编号设置横轴。图上这条轴表达动作位置，与跟踪器用来合并记录的去噪时间是两个量。

一次有效的故障复盘可以把这些层串起来：用回合号和帧号定位示范，用请求和块内索引定位动作，用控制循环的单调时间判断是否逾期，用电机序号和有效掩码判断是否收到新反馈。[[architecture/operations/journeys|跨模块案例]]给出其中几条完整路径。
