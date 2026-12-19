# 第六卷 · 奖励与数据质量

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/rl/index|上一卷：强化学习]] · [[algorithms/training/index|下一卷：通用方法]]

把抓取过程停在手指接触杯子的瞬间。此时可以问：物体是否已经抓稳？任务完成了多少？接下来这段动作是否有帮助？三句问话分别需要事件、进度与进度变化。它们可能来自同一段视频，适用的监督和计算窗口各不相同。

1. [[algorithms/reward/classifier|奖励分类器]]　从多相机图像到成功事件，核对类别含义、概率与阈值。
2. [[algorithms/reward/sarm|SARM]]　将任务拆成阶段，对齐不同速度的示范，从局部比例还原整体进度。
3. [[algorithms/reward/topreward|TOPReward]]　从指定词的对数概率提取进度线索，观察时间前缀和分数变换。
4. [[algorithms/reward/robometer|RoboMeter]]　比较学习、逐帧进度和成功信号，检查模型训练思路与本地评分实现。
5. [[algorithms/reward/weighting|RA-BC]]　从进度差、边界回退到数据集尺度，推导动作损失所用的样本权重。

## 从标签到梯度

```mermaid
flowchart LR
    A[阶段标注] --> S[SARM]
    V[视频与任务] --> T[TOPReward 或 RoboMeter]
    S --> P[逐帧进度]
    T --> P
    P --> D[指定时间窗内的增量]
    D --> W[示范权重]
    W --> B[加权动作学习]
    C[事件分类器] --> R[交互奖励]
    R --> Q[价值更新]
```

图中是可组合的典型路径。使用哪个分数列、是否能本地训练、如何恢复窗口边界，分别查 [[architecture/rewards|模型和评分器]]、[[architecture/annotations|标注与回合身份]]、[[algorithms/training/sampling|权重算例]]。在当前实现中，分类器与 SARM 有训练前向，TOPReward 与 RoboMeter 用于推理。

若对照实验中全 1 权重已经改变了损失，先读 [[algorithms/foundations/objectives|样本平均与元素平均]]。若评分曲线和视频错开，先按 [[architecture/telemetry|回放时间轴]] 将回合编号、局部索引和图像时间对齐。
