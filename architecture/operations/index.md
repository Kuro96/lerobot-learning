# 第六卷 · 可观测性、运维、扩展与案例地图

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/runtime/index|上一卷：仿真、部署、推理与远端通信]]

本卷聚焦 LeRobot 系统的长期运维、排障与二次开发：从实时遥测与可视化时间轴对齐，到远端训练作业与版本发布管理，再到新增硬件/模型/处理步骤的扩展边界；最后通过四个跨模块故障追踪案例与全仓库源码地图收束全书。

## 章节目录

1. [[architecture/operations/telemetry|可观测性与遥测]]　控制时钟对齐、有效传感反馈识别、状态确认、视觉预测框叠加与回放时间轴。
2. [[architecture/operations/operations|作业、性能与发布]]　远端训练作业提交、日志与产物追溯、Hub 仓库发布边界与版本兼容性。
3. [[architecture/operations/extensions|扩展点设计]]　接入新相机、新机器人本体、带历史观测的策略头或自定义处理器步骤时必须遵守的接口契约。
4. [[architecture/operations/journeys|跨模块故障追踪案例]]　限幅与录制标签偏差、全 1 权重损失分歧、跨机相对动作漂移、仿真夹爪方向反转四个完整排障实例。
5. [[architecture/operations/atlas|源码地图]]　全仓库 29 个一级 Python 子目录、23 个命令入口、31 个策略注册名与 4 个奖励模型的权威反查索引。
