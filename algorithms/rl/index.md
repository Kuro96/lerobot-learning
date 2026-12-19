# 第五卷 · 强化学习与规划

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|上一卷：世界模型]] · [[algorithms/reward/index|下一卷：奖励]]

同一条动作记录，监督学习可以直接用它做标签。用它估计长期收益时，还要知道这一步得到多少奖励、走到哪个状态、是否结束、动作来自策略还是人工干预。先看 [[architecture/reinforcement|采集端和训练端之间传什么]]，再读更新规则。

1. [[algorithms/rl/tdmpc|TD-MPC 与 FOWM]]　学习潜状态、奖励和价值，展开候选动作序列，用短期预测接上末端估值。区分训练自举和规划估值。
2. [[algorithms/rl/sac|高斯策略与 SAC]]　最大熵目标、重参数化、双价值估计、温度以及离散夹爪分支。
3. [[algorithms/rl/replay|经验回放]]　环形缓冲、相邻状态、采样比例和人工样本来源如何进入目标。
4. [[algorithms/rl/hil|HIL-SERL]]　人工介入、成功信号、终止与超时、在线更新和离线示范怎样协作。

## 一次更新里的四个检查点

| 要追踪的量 | 可造成偏差的条件 |
|---|---|
| $a_t$ | 机器提出动作后被人工替换，回放仍使用机器的原始提议 |
| $s_{t+1}$ | 只保留介入帧，又用下一条存储记录代替真实后继 |
| $r_t$ | 夹爪成本另存一列，更新时使用的批次未携带该列 |
| 末端自举 | 把外部时限和任务已结束的转移使用同一掩码 |

这些检查必须结合具体代码路径。`tdmpc` 的学习与规划入口位于策略实现，`gaussian_actor` 的策略分布和 `sac` 的更新规则则由不同对象持有。对照 [[architecture/atlas|注册名与工厂]] 和 [[architecture/contracts|两种过渡数据]]。

若人工接管之后只重新训练模仿策略，参见 [[algorithms/imitation/dagger|DAgger]]。若通过得分改变示范权重，转到 [[algorithms/reward/weighting|RA-BC]]。
