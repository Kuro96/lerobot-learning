# 第一卷 · 系统边界与核心契约

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/hardware/index|下一卷：硬件抽象与数据采集]]

本卷建立整套 LeRobot 系统的骨架与公共契约：阐明在线控制与离线训练两条循环如何解耦、按需依赖装配何时触发、命令行配置如何落地为可复现实验，以及一帧数据如何在硬件字典、数据集、处理器与策略工厂之间保真流转。

## 章节目录

1. [[architecture/core/system|系统边界]]　在线与离线两个闭环、三类持久化交付物、进程边界与状态所有权总览。
2. [[architecture/core/packages|包依赖与装配]]　发行依赖分组、延迟导入机制，以及配置发现、模型构造与算子调用四阶段故障位置。
3. [[architecture/core/configuration|配置解析与实验装配]]　draccus 命令行覆盖、检查点配置合并、插件注册表与外部代码信任边界。
4. [[architecture/core/contracts|一帧数据的五种表示]]　同一帧在硬件字典、数据集行、训练批次、`EnvTransition` 与传输协议 `FeatureSpec` 中的语义转换。
5. [[architecture/core/features|特征契约]]　通道轴推导、具名关节顺序、帧率时间偏移与各类补齐掩码的分母边界。
6. [[architecture/core/processors|处理器流水线]]　可组合处理步骤、跨步骤共享状态、参数覆盖与检查点序列化恢复。
7. [[architecture/core/policies|策略工厂]]　从配置类解析策略实现、装配权重与处理器，以及运行时能力探测。

读完本卷后，即可顺着 [[architecture/hardware/index|第二卷：硬件抽象与数据采集]] 查看原始传感读数与遥操命令如何进入这套契约体系。
