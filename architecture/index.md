# 第一册 · LeRobot 架构书

[[../index|书架]] · [[overview|入门]] · [[algorithms/index|算法书]] · [[architecture/operations/atlas|源码地图]]

本册从系统工程视角拆解 LeRobot 0.7.2 的运行边界、数据契约、状态所有权与跨进程协议。阅读架构时可沿单次控制决策双向追踪：顺执行方向核查观测从硬件到执行器的变换与发送权限，逆训练方向核查示范数据、处理器状态与参数更新如何塑造该决策。两条路径交汇处集中了最关键的系统契约——字段名、列顺序、时间戳、相对锚点、检查点版本与控制权边界。

## 全书目录（六卷 32 章）

| 分卷 | 章节数 | 核心职责 |
|---|---:|---|
| 第一卷　[[architecture/core/index\|系统边界与核心契约]] | 7 | 系统循环、延迟依赖装配、配置解析、五种帧表示、特征推导、处理器流水线与策略工厂 |
| 第二卷　[[architecture/hardware/index\|硬件抽象与数据采集]] | 3 | 电机总线与相机线程、单/双臂/底盘/人形机身抽象、示范录制与回放提交 |
| 第三卷　[[architecture/data/index\|数据集存储、读取与标注]] | 6 | Dataset v3 存储格式、多模态时间窗读取、流式分片、多集合并配方、标注存储与语言模板渲染 |
| 第四卷　[[architecture/training/index\|训练、分布式、奖励与强化学习]] | 5 | 离线训练主循环、数据并行与 FSDP2、检查点与断点续训、奖励评分链路与在线强化学习 |
| 第五卷　[[architecture/runtime/index\|仿真、部署、推理与远端通信]] | 6 | 仿真环境与服务、评测循环、真机部署会话、同步/异步推理引擎、远端策略服务与传输协议 |
| 第六卷　[[architecture/operations/index\|可观测性、运维、扩展与案例地图]] | 5 | 时钟与可视化回查、远端作业与发布、扩展点设计、四个端到端故障追踪案例与全仓库源码地图 |

## 按状态所有权与问题定位

| 排查问题 | 状态建立方 | 消费或恢复方 | 算法书对应机制 |
|---|---|---|---|
| 关节下发目标与传感读数偏差 | [[architecture/hardware/embodiment\|机器人与遥操作器]] | [[architecture/hardware/recording\|采集与回放]] | [[algorithms/control/control\|真机控制约束]] |
| 时间窗为何重复回合末帧 | [[architecture/data/reading\|多模态时间窗]] | [[architecture/training/training\|训练循环]] | [[algorithms/foundations/objectives\|损失归约分母]] |
| 切换检查点后动作尺度失真 | [[architecture/core/processors\|处理器流水线]] | [[architecture/training/checkpoints\|检查点与恢复]] | [[algorithms/training/normalization\|统计量与归一化]] |
| 谁有权拒绝或截断过期动作 | [[architecture/runtime/inference\|推理引擎]] | [[architecture/runtime/rollout\|机器人部署]] | [[algorithms/control/rtc\|实时动作分块]] |
| 评测成功率与奖励如何聚合 | [[architecture/runtime/simulation\|仿真环境]] | [[architecture/runtime/evaluation\|仿真评测]] | [[algorithms/evaluation/metrics\|评测指标与统计检验]] |

若需结合数学推导与模型结构理解各策略，可转入 [[algorithms/index|第二册 · LeRobot 算法书]]，或从 [[algorithms/appendix/timeline|演进时间线]] 查阅论文与工程提交对应关系；熟悉代码并需按注册名直达实现时，可直接查询 [[architecture/operations/atlas|源码地图]]。
