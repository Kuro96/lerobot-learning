# 第二册 · LeRobot 算法书

[[../index|书架]] · [[architecture/index|架构书]] · [[architecture/atlas|按注册名查源码]]

同一条示范可以训练动作回归器、生成模型、进度估计器，或作为经验进入强化学习。区分它们的第一步，是写出学习时可用的信息和执行时可用的信息。再看误差如何归约，哪些参数因此改变，下一次真实观测何时有机会纠偏。

## 七卷目录

| 卷 | 章节 | 主要问题 |
|---|---:|---|
| 一　[[algorithms/foundations/index\|基础与范式演进]] | 7 | 为什么同一批示范可以对应不同目标？怎样比较算法？ |
| 二　[[algorithms/imitation/index\|模仿学习]] | 5 | 动作块、条件潜变量、扩散、量化和人工纠错分别解决什么问题？ |
| 三　[[algorithms/vla/index\|视觉、语言与动作]] | 16 | 大模型的图文表示怎样变成连续控制或可解码的动作词元？ |
| 四　[[algorithms/world/index\|世界模型与视频动作模型]] | 8 | 预测未来能给动作学习提供什么？推理时哪些视频计算仍须执行？ |
| 五　[[algorithms/rl/index\|强化学习与规划]] | 4 | 如何用历史交互、自举价值和候选轨迹选择动作？ |
| 六　[[algorithms/reward/index\|奖励与数据质量]] | 5 | 如何估计事件、进度、成功，再将信号送回策略学习？ |
| 七　[[algorithms/methods/index\|数据、优化与控制方法]] | 14 | 采样、坐标、视觉、数值、时序和评测如何改变最终结果？ |

每卷都有独立目录和阅读顺序。分卷按问题组织，例如 TD-MPC 放在规划卷，VLA-JEPA 放在世界模型卷，DAgger 放在模仿学习卷。实际选择策略时可对照 [[architecture/atlas|31 个策略注册名]]；其中两个 Cosmos 3 变体合读一章。RTC、RA-BC 和 DAgger 分别改变生成或执行、样本贡献、数据收集。

## 沿时间与研究问题阅读

1. **示范之外，策略会去哪里？**　从 [[algorithms/imitation/dagger|DAgger]] 看状态分布，再看 [[algorithms/rl/hil|HIL-SERL]] 与 [[algorithms/reward/weighting|RA-BC]] 如何利用不同反馈。
2. **能否直接预测一段运动？**　从 [[algorithms/imitation/act|ACT]] 的并行查询到 [[algorithms/imitation/diffusion|条件去噪]]、[[algorithms/imitation/vqbet|局部码本]] 和 [[algorithms/imitation/multitask|多任务 DiT]]。
3. **图文先验怎样进入控制？**　从 [[algorithms/vla/pi0|π0]] 读到 [[algorithms/vla/pi05|π0.5]]，再比较 [[algorithms/vla/fast|FAST]] 和 [[algorithms/vla/nat|NAT]] 的生成顺序。
4. **未来视觉要预测到什么程度？**　对照 [[algorithms/world/jepa|表征预测]]、[[algorithms/world/fastwam|训练期视频监督]]、[[algorithms/world/praxis|逐步读取视频层]] 与 [[algorithms/rl/tdmpc|为规划服务的潜状态]]。
5. **怎样让新动作及时接上旧动作？**　对照 [[algorithms/methods/rtc|实时分块]]、[[algorithms/methods/scheduling|队列与插值]] 和 [[algorithms/methods/planning|语言子任务切换]]。

精确年月与工程提交见 [[algorithms/foundations/timeline|双时间线]]。希望快速建立横向认识，可以先读 [[algorithms/foundations/comparisons|范式对照]]，再从差异最大的两列选择专章。

## 常用符号与容易混淆的术语

各论文沿用自己的符号，具体定义以章节为准。下表适合跨卷阅读时查阅。

| 名称 | 在本书中的含义 | 需要一起核对的量 |
|---|---|---|
| 观测 $o_t$、状态 $s_t$ | 相机、关节、环境字段，或模型内部状态 | 量纲、顺序、生成时刻、可见历史 |
| 动作 $a_t$、动作块 $A$ | 单条目标与按时间排列的多条目标 | 是位置、速度还是增量，参考值来自哪一帧 |
| 批量 $B$、长度 $H$、宽度 $D$ | 常见动作形状为 `[B,H,D]` | 时间填充和无效关节分别掩码 |
| 预测长度、执行长度 | 一次生成多少、打算取其中多少步 | 是否含过去的动作、实际消费到第几步 |
| 锚点 | 数据窗口起始参照，或恢复相对动作的状态 | 该章使用的是行号、时刻还是位姿 |
| 前缀 | 已知指令与图像、已生成词元，或将执行的旧动作 | 是否可缓存、是否受梯度更新、何时失效 |
| 流时间、控制时间 | 从噪声到样本的数值路径，以及外界的物理时刻 | 积分方向、步长、FPS 和等待延迟 |
| 微批、更新、回合 | 一次前后向、一轮参数更新和一次连续交互 | 梯度累积、跳过更新和重置边界 |
| 奖励、进度、价值 | 即时反馈、任务推进程度和未来回报估计 | 输出单位、折扣、终止和计算窗口 |

## 怎样复核一个结论

先固定数据身份和处理器，再对照输入、掩码、损失分母和动作队列。举例：[[algorithms/foundations/objectives|全 1 权重为什么仍改变损失]]解释了 2.6 和 5 从哪里来；[[architecture/journeys|架构案例]]把同一例子追到评分表、训练器和恢复点。最后用 [[algorithms/foundations/research|实验设计]] 与 [[algorithms/methods/metrics|评测指标]] 分开验证离线误差、闭环成功和实际延迟。
