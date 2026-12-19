# 第四卷 · 世界模型与视频动作模型

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|上一卷：VLA]] · [[algorithms/rl/index|下一卷：强化学习]]

给定当前画面和任务描述，未来可以表现为一组特征、一幅视觉子目标、一段潜视频，或者有明确时间对齐的动作和图像。阅读每章时，在训练图上圈出真值未来，在推理图上圈出生成未来，再画出当前动作必须读取的部分。

## 从辅助监督到联合推理

1. [[algorithms/world/jepa|VLA-JEPA]]　预测潜在视觉表征。为什么预测器已有因果掩码，视频编码器仍可能引入未来信息？
2. [[algorithms/world/fastwam|Fast-WAM 与 Faster-WAM]]　用可见性证明动作对未来视频分支的独立性，推导首帧缓存和浅层融合。
3. [[algorithms/world/lawam|LaWAM]]　用潜在动作与视觉子目标连接感知和控制，沿梯度路径分析蒸馏。
4. [[algorithms/world/longwam|Long-WAM]]　长历史如何被采样、存储和读取，比较 IDM 与 CoD 的计算依赖。
5. [[algorithms/world/cosmos|Cosmos 3 Nano 与 Edge]]　两个模型变体的注意力差异、时间网格和联合损失。
6. [[algorithms/world/flux|FLUX.3 Action]]　命令增量参照点、观测历史快照、联合注意力和分母选择。
7. [[algorithms/world/lingbot|LingBot-VA]]　从首块动作长度推到分块因果注意力，分析想象缓存如何被真实观测替换。
8. [[algorithms/world/praxis|Praxis-1]]　从 93 行训练窗口推到视频层读取、稀疏专家与最后一次可省略的解码。

## 在哪里切断信息流

- **截断未来输入。** 固定第一个时间块，只替换其后的帧。若早期目标特征跟着变，要把视频编码器也纳入可见性分析。对照 [[algorithms/methods/teachers|因果视频教师]]。
- **截断梯度。** 在中间表示处停止反传，前向仍然能利用它。把这种情况和直接省去分支的条件放在一起看，见 [[algorithms/foundations/comparisons|梯度与执行依赖]]。
- **截断历史。** 保留旧动作，省略中间真实帧，比较下一块的上下文。策略由谁维护历史，见 [[architecture/inference|推理引擎]]。
- **合并计算。** 数学等价的折叠权重仍有舍入顺序差异。离散路由如何放大这种差异，见 [[algorithms/methods/numerics|Praxis 数值实现]]。

若要使用模型在潜空间中比较不同候选动作的回报，继续读 [[algorithms/rl/tdmpc|TD-MPC]]。它给“世界模型需要保留哪些信息”提供了另一种答案。
