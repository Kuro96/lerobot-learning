# 第四卷 · 训练、分布式、奖励与强化学习

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/data/index|上一卷：数据集存储、读取与标注]] · [[architecture/runtime/index|下一卷：仿真、部署、推理与远端通信]]

本卷系统梳理模型参数更新背后的训练系统状态机：离线训练循环中的多计数器同步与周期任务编排、多卡数据并行与 FSDP2 分片所有权、检查点两阶段续训、离线奖励打分链路，以及采集端与学习端解耦的在线强化学习架构。

## 章节目录

1. [[architecture/training/training|训练循环]]　启动装配依赖顺序、数据加载单一分配原则、梯度累积同步、周期验证/保存/评估与跨进程日志归约。
2. [[architecture/training/distributed|数据并行与 FSDP2]]　并行拓扑坐标、分片单元注册、参数/梯度所有权与跨卡集合通信边界。
3. [[architecture/training/checkpoints|检查点与恢复]]　推理产物与完整训练状态的目录布局、DCP 分布式保存、随机与采样位置重建。
4. [[architecture/training/rewards|奖励与离线评分架构]]　可训练奖励模型、零样本推理评分器、命名评分表写入与样本加权器接口。
5. [[architecture/training/reinforcement|在线强化学习架构]]　采集端（actor）、学习端（learner）、经验回放传输与策略参数异步下发协议。

模型训练完成并产出检查点后，如何进入仿真评测、真机闭环控制与远端策略服务，见 [[architecture/runtime/index|第五卷]]。
