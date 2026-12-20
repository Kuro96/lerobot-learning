# 第七卷 · 数据、优化与微调

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/reward/index|上一卷：奖励建模]] · [[algorithms/control/index|下一卷：推理调度与真机控制]]

模型架构之外，训练管线中的采样概率、统计归一化、视觉几何预处理、动作坐标系定义、低精度优化器与参数冻结策略同样直接决定最终表现。本卷沿一条示范轨迹从磁盘采样走向梯度更新的顺序，系统推导这六项通用训练机制。

## 章节目录

1. [[algorithms/training/sampling|采样概率与梯度]]　合法锚点枚举、边界复制与目标重复计数、流式池（`ExactCoveragePool`）、步数恢复与消息配方路由。
2. [[algorithms/training/normalization|统计量与归一化]]　在线均值/方差与分位数估算、跨回合合并、反变换一致性与训练期数据增强。
3. [[algorithms/training/imaging|视觉输入的数值语义]]　12 位深度编码分辨率分配、等比缩放补边像素偏移、几何逆变换与无放回增强抽样。
4. [[algorithms/training/actions|动作参考系]]　全书关于绝对目标、相对动作块起点与逐步增量的唯一主讲章，涵盖夹爪排除掩码、队列锚点绑定与末端刚体变换。
5. [[algorithms/training/optimization|优化与精度]]　参数分组与学习率调度、混合精度与梯度缩放、bfloat16 随机舍入、残差补偿更新与指数移动平均（EMA）。
6. [[algorithms/training/adaptation|冻结与适配]]　四处独立冻结入口、全量微调、LoRA 注入与重载、新层初始化及策略内置与外层 PEFT 的边界。

## 常见训练异常的定位入口

- **动作幅度正确但方向或零点偏移**：对照 [[algorithms/training/actions|动作参考系]]、[[architecture/core/features|关节列顺序]] 与 [[architecture/operations/journeys|仿真夹爪案例]]。
- **训练吞吐或更新步数与预期不符**：分别核查 [[architecture/data/streaming|流式数据等待]]、[[architecture/training/training|微批与梯度累积]] 及 [[architecture/training/distributed|分布式通信开销]]。
- **微调后重载检查点表现骤降**：按“处理后输入 → 有效损失 → 梯度流向 → 保存模块完整性 → 重载后动作”顺序对照 [[algorithms/training/adaptation|冻结与适配]] 与 [[architecture/training/checkpoints|检查点生命周期]]。
