# 第二卷 · 模仿学习

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/foundations/index|上一卷：基础]] · [[algorithms/vla/index|下一卷：VLA]]

一台手臂既可以从左侧，也可以从右侧接近杯子。直接平均两种动作可能撞杯。本卷的前四章研究如何表示、选择和执行一段连贯运动。最后一章讨论策略已经把杯子碰偏时，新的示范从哪里来。

1. [[algorithms/imitation/act|ACT]]　条件变分自编码器、潜变量的训练和推理差异、并行动作查询、重叠预测的时间集成。
2. [[algorithms/imitation/diffusion|Diffusion Policy]]　视觉空间特征、条件时序 U-Net、噪声目标、DDPM 与 DDIM、历史帧和执行切片。
3. [[algorithms/imitation/vqbet|VQ-BeT]]　残差量化、先学码本再学分类和偏移，如何从 11 帧监督得到 7 个窗口。
4. [[algorithms/imitation/multitask|Multi-Task DiT]]　语言如何调制网络，扩散和流匹配如何选择目标、采样器和数值积分方法。
5. [[algorithms/imitation/dagger|DAgger 与人工纠错]]　访问状态的分布偏移、接管时机、连续录制与动作块标签边界。

## 执行对照

| 路线 | 先检查的时间尺度 | 常见诊断 |
|---|---|---|
| ACT | 两次重新观测之间消费了多少步 | 突然受扰后旧预测占多大权重 |
| Diffusion Policy | 生成窗口里当前时刻在哪一列 | 是否误把历史动作当成第一条新命令 |
| VQ-BeT | 局部编码窗口和预测窗口是否一致 | 码本重建已错，还是模式与残差预测错误 |
| Multi-Task DiT | 条件重算次数和积分步数 | 同一场景换指令后，哪些量实际改变 |
| DAgger | 纠错开始、结束与记录节拍 | 一个动作窗口是否同时包含人工和自主输出 |

同一组动作在磁盘上对应哪些帧，见 [[architecture/reading|时间窗读取]]。想比较训练目标，见 [[algorithms/foundations/objectives|有效元素与样本平均]]。想把人工纠错用于带奖励的更新，转到 [[algorithms/rl/hil|HIL-SERL]]。
