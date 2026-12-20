# 第二卷 · 模仿学习

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/foundations/index|上一卷：算法底座]] · [[algorithms/vla/index|下一卷：VLA]]

在单步确定性行为克隆下，面对多模态示范与复合误差，策略容易输出不可行的折中动作或逐步偏离示范状态分布。本卷前四章围绕“如何表示并生成一段连贯的动作块”展开，涵盖条件变分、条件扩散、残差向量量化与多任务语言条件 DiT；第五章讨论策略部署偏离示范后如何通过在线人工纠错扩充状态覆盖。

## 章节目录

1. [[algorithms/imitation/act|ACT]]　条件变分自编码器（CVAE）、训练与评估期潜变量差异、并行时间查询与重叠预测的时间集成。
2. [[algorithms/imitation/diffusion|Diffusion Policy]]　SpatialSoftmax 视觉关键点、全局条件一维 U-Net、噪声预测与 DDPM/DDIM 采样、观测历史与动作切片对齐。
3. [[algorithms/imitation/vqbet|VQ-BeT]]　两阶段训练、残差向量量化（RVQ）码本、因果观测 Transformer、离散选码与连续偏移修正。
4. [[algorithms/imitation/multitask|Multi-Task DiT]]　语言条件调制、同一 DiT 主干下的扩散与流匹配目标对比，以及多类数值求解器的调用开销。
5. [[algorithms/imitation/dagger|DAgger 与人工纠错]]　协变量偏移、人工接管机制、独立记录节拍与动作块监督边界。

## 执行尺度与排查对照

| 算法路线 | 优先核查的时间尺度 | 典型排查要点 |
|---|---|---|
| ACT | 两次重观测之间的入队步数 $R$ | 受扰后旧预测在队列或时间集成中所占的权重与滞后 |
| Diffusion Policy | 生成窗口内当前帧所在的下标 $O-1$ | 是否误把历史动作步当作首条可执行命令；尾帧复制与 `drop_n_last_frames` |
| VQ-BeT | 局部编码窗口 $W$ 与预测查询数 $P$ | 区分码本重建误差（`recon_l1_error`）、选码误差与偏移修正不足 |
| Multi-Task DiT | 条件重算频次与积分求值次数 | 相同画面切换语言指令后，动作块何时且在哪些维度发生变化 |
| DAgger | 人工接管起止时刻与录制节拍 | 单条动作块窗口是否同时混入了自主输出与人工接管标签 |

关于动作块在磁盘上的帧偏移映射，可参考 [[architecture/data/reading|时间窗读取]]；若需结合奖励信号利用人工接管或示范质量，参见 [[algorithms/rl/hil|HIL-SERL]] 与 [[algorithms/reward/weighting|RA-BC]]。
