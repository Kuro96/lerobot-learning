# 第八卷 · 推理调度与真机控制

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|上一卷：数据、优化与微调]] · [[algorithms/evaluation/index|下一卷：实验设计与评测]]

离线验证误差很低的策略，在真机闭环中仍可能因推理延迟、动作块接缝跳变、坐标系错配或底层执行器限幅而失效。本卷追踪模型输出在机器人一侧经过的完整执行链路：从异步生成衔接与队列调度，到高层语言子任务切换、运动学逆解与底层电机控制。

## 章节目录

1. [[algorithms/control/rtc|实时动作分块（RTC）]]　推理期引导式前缀约束（Guided RTC）、训练期动作前缀条件（Trained RTC）与离散动作续写。
2. [[algorithms/control/scheduling|动作调度]]　基于 `ChunkRuntime` 的延迟估计、重叠动作队列对齐混合、相对动作重锚与跨电机周期插值。
3. [[algorithms/control/planning|分层控制]]　高层 VLM 子任务规划与低层高频控制的双时钟协同、回复解析优先级与异步因果代次校验。
4. [[algorithms/control/kinematics|运动学与旋转]]　位姿与旋转表示（欧拉角、四元数、6D 旋转矩阵）、乘法顺序以及单臂与双臂逆运动学求解。
5. [[algorithms/control/control|真机控制]]　步进限幅与速率限制、MIT 力矩模式、双臂同步、三轮全向底盘映射、人形全身控制器与人工平滑交接。

## 部署延迟与执行抖动排查

- **平均推理耗时达标但真机周期性停顿**：沿 [[architecture/runtime/inference|推理引擎]] → [[architecture/runtime/remote|远端请求]] → [[architecture/operations/telemetry|发送与反馈时间戳]] 拆解采样等待、网络传输与队列耗尽时刻。
- **动作块衔接处出现机械臂抖动或突变**：对照 [[algorithms/control/rtc|RTC 前缀构造]] 与 [[algorithms/control/scheduling|重锚与队列混合]]，确认旧块绝对目标是否按新观测状态重新锚定。
- **末端轨迹平滑但空间位置系统偏离**：先对下发关节角做正解，分离运动学求解偏差（[[algorithms/control/kinematics|第 4 章]]）与底层限幅/增益跟踪误差（[[algorithms/control/control|第 5 章]]）。
