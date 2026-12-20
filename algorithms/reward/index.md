# 第六卷 · 奖励建模与数据加权

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/rl/index|上一卷：强化学习]] · [[algorithms/training/index|下一卷：数据、优化与微调]]

对于同一段机器人操作视频，不同的下游算法需要不同语义的反馈信号：事件分类器判断目标是否达成，阶段进度模型估计任务已完成的比例，进度差分则衡量一段动作带来的净推进并转化为行为克隆的样本权重。LeRobot 0.7.2 将这些输出语义拆分为专用预测接口（[rewards/pretrained.py#L174](../../../lerobot/src/lerobot/rewards/pretrained.py#L174)），各模型共享视觉输入但并不共享数值尺度。

## 章节目录

1. [[algorithms/reward/classifier|奖励分类器]]　从多相机图像预测成功事件，核对类别定义、概率输出与决策阈值。
2. [[algorithms/reward/sarm|SARM]]　按任务阶段对齐执行速度不同的示范，结合跨回合平均阶段时长比例还原全局进度。
3. [[algorithms/reward/topreward|TOPReward]]　从语言模型对指定词的对数概率提取进度线索，分析前缀窗口与回合归一化变换。
4. [[algorithms/reward/robometer|RoboMeter]]　联合轨迹比较学习与逐帧绝对打分，输出解耦的进度曲线与成功概率。
5. [[algorithms/reward/weighting|RA-BC]]　全书关于进度差分加权的唯一主讲章，完整推导端点查找、软权重分段函数、数据集全局缩放与训练循环集成。

## 信号语义与数据流

```mermaid
flowchart LR
    A[阶段标注] --> S[SARM]
    V[视频与任务指令] --> T[TOPReward / RoboMeter]
    S --> P[逐帧进度信号]
    T --> P
    P --> D[前瞻时间窗内的进度增量]
    D --> W[RA-BC 样本权重]
    W --> B[加权行为克隆]
    C[事件分类器] --> R[即时交互奖励]
    R --> Q[强化学习价值更新]
```

**进度、回报与价值的尺度差异**：若任务进度 $\phi$ 先从 0.5 升至 0.6 再回退至 0.5，两步差分之和为 0。按正差分加权（RA-BC）会强调前段有效推进；按整回合成功标签监督则可能将两段同时判为失败；强化学习的折扣累计回报又会按时间步衰减赋予两步不同贡献。在当前实现中，奖励分类器与 SARM 提供本地训练前向，TOPReward 与 RoboMeter 主要用于离线评分推理（详见 [[architecture/training/rewards|奖励模型与评分表]] 与 [[architecture/data/annotations|标注与回合身份]]）。

若对照实验中全 1 权重即改变了损失数值，请核对 [[algorithms/foundations/objectives|有效元素平均与逐样本平均]]；若评分曲线与视频帧错位，参见 [[architecture/operations/telemetry|回放时间轴]] 对齐回合编号与局部帧号。
