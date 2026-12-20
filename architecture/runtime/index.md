# 第五卷 · 仿真、部署、推理与远端通信

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/training/index|上一卷：训练、分布式、奖励与强化学习]] · [[architecture/operations/index|下一卷：可观测性、运维、扩展与案例地图]]

本卷追踪检查点走出训练脚本、真正驱动仿真器或实体机器人的运行时架构，覆盖仿真环境封装与评测循环、真机部署控制线程、同步与异步推理引擎，以及跨网络部署时的远端策略会话与底层传输协议。

## 章节目录

1. [[architecture/runtime/simulation|仿真环境]]　多仿真套件注册、任务工厂、本地向量环境、独立环境服务（`env_server`）与仿真机器人适配器。
2. [[architecture/runtime/evaluation|仿真评测]]　向量化重置与步进、首次终止掩码、视频录制与多任务指标聚合。
3. [[architecture/runtime/rollout|机器人部署]]　真机/仿真统一装配、五类控制运行策略、人工接管状态机与安全退出收尾。
4. [[architecture/runtime/inference|推理引擎]]　同步与异步执行模式、动作队列与 RTC 引擎封装、暂停/重置边界与后台语言规划查询。
5. [[architecture/runtime/remote|远端策略服务]]　服务发现、特征规格协商、独占控制会话、动作块往返与超时回收机制。
6. [[architecture/runtime/transport|传输协议]]　请求-响应关联、背压与队列丢弃策略、资源释放以及不同服务间的通信约束。

运行时产生的遥测时钟、远端作业发布、二次开发扩展点与端到端排障案例，汇总于 [[architecture/operations/index|第六卷]]。
