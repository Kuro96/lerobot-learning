# 第五卷 · 强化学习与潜空间规划

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|上一卷：世界模型]] · [[algorithms/reward/index|下一卷：奖励建模]]

监督学习直接将示范动作作为拟合目标；当策略需要优化长期累计回报时，每条交互转移还必须完整携带状态 $s_t$、实际执行动作 $a_t$、即时奖励 $r_t$、真实后继状态 $s_{t+1}$ 与终止标志 $d_t$，并在存在人工介入时区分动作来源。建议先结合 [[architecture/training/reinforcement|采集端与学习端通信协议]] 厘清数据流，再读本卷各章。

## 章节目录

1. [[algorithms/rl/tdmpc|TD-MPC]]　潜空间动力学、奖励与价值联合学习，区分训练期基于真实后继的自举与规划期基于潜展开的候选估值。
2. [[algorithms/rl/sac|高斯策略与 SAC]]　最大熵目标、重参数化采样、双 critic 估值、自动温度调节以及独立 Double DQN 离散夹爪分支。
3. [[algorithms/rl/replay|经验回放]]　环形缓冲布局、相邻状态索引、离线/在线混合采样比例与人工介入样本的权重构造。
4. [[algorithms/rl/hil|HIL-SERL]]　成功分类器、离线示范、在线人工接管、终止与超时区分，以及采集-训练异步协作。

## 一次强化学习更新的四处核对点

| 关键量 | 容易引入系统性偏差的条件 |
|---|---|
| 动作 $a_t$ | 策略提议动作被人工接管替换，但写入回放的仍是原始提议动作 |
| 后继状态 $s_{t+1}$ | 过滤仅保留人工介入帧后，误将缓冲中下一条物理记录当作真实后继 |
| 奖励 $r_t$ | 夹爪惩罚保存在辅助字典中，部分更新批次因未加载该字典而丢失惩罚项 |
| 终止与超时掩码 | 将外部步数截断（超时）与任务真正终止混用同一 `done` 掩码，破坏末端自举 |

在 LeRobot 0.7.2 的实现分工中，`tdmpc` 的学习与规划入口位于策略类内部，而 `gaussian_actor` 仅持有策略分布与在线离散头，critic、目标网络与温度更新归属 `SACAlgorithm`（参见 [[architecture/operations/atlas|注册名与工厂]] 与 [[architecture/core/contracts|两种过渡数据]]）。若人工接管仅用于补充模仿学习数据或按进度重加权，可对照 [[algorithms/imitation/dagger|DAgger]] 与 [[algorithms/reward/weighting|RA-BC]]。
