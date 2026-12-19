# 经验回放：一次采样怎样改变学习目标
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/rl/index|强化学习卷]] · [[algorithms/rl/hil|下一章：HIL-SERL]]

同一条人工纠正可能在两个回放池里出现两次，甚至带着两个不同的下一状态。第一个差异来自训练集的构成，决定它被抽中的频率；第二个差异来自内存布局，直接改变 Bellman 目标。分析回放质量时，应该分别追踪**抽到了哪条记录**和**为它配上了哪个后继**。

[Fedus 等，ICML 2020](https://proceedings.mlr.press/v119/fedus20a.html) 分开讨论回放容量与更新次数相对于采集量的比率。LeRobot 还多出一个维度：[[algorithms/rl/hil|HIL-SERL]] 将部分在线经验写进示范池。本文沿 `process_transitions → ReplayBuffer.add → OnlineOfflineMixer.get_iterator → SACAlgorithm.update` 推导实际分布。

## 一条记录如何占用一个槽位

采集端发送的 [Transition](../../../lerobot/src/lerobot/utils/transition.py#L22) 包含 $s,a,r,s',d,u$，其中 $d$ 是 `done`，$u$ 是 `truncated`，还可带 `complementary_info`。训练端[接收逻辑](../../../lerobot/src/lerobot/rl/learner.py#L969) 会跳过观测、下一观测或动作含 NaN 的记录。其余记录逐条写入在线池；若已有数据集且该步 `is_intervention` 为真，再将同一条记录写入离线池。因此这里的“离线池”随训练改变，满了以后新干预会逐步覆盖原始示范。

容量记为 $C$，有效数量记为 $n$，`position` 是下一次要写入的位置 $p$。首条记录触发[整池预分配](../../../lerobot/src/lerobot/rl/buffer.py#L134)：状态各键、动作与张量型附加信息先做 `squeeze(0)`，再加容量轴。例如 `[1,6]` 变 `[C,6]`，`[1,3,128,128]` 变 `[C,3,128,128]`，奖励和两种结束标记各为 `[C]`。后续 [add](../../../lerobot/src/lerobot/rl/buffer.py#L203) 在锁内写槽位，然后执行

$$
p\leftarrow(p+1)\bmod C,\qquad n\leftarrow\min(n+1,C).
$$

`storage_device` 指整池存放位置，`device` 指抽出批次后张量去向。[状态存储](../../../lerobot/src/lerobot/rl/buffer.py#L145) 用默认浮点类型分配。若为 float32，单路 RGB、$128\times128$、$C=100000$，仅当前图像就需 $100000\times3\times128^2\times4$ 字节，约 18.31 GiB。两路相机、两个同样容量的池约 73.24 GiB；若还各存一份完整后继图像，图像部分再翻倍。这是即使只收了少量记录，第一次入池也可能突然占满内存的原因。

首条记录也确定后续列名。在线写入遍历首次分配的状态键；`state_keys` 在[从数据集转换](../../../lerobot/src/lerobot/rl/buffer.py#L661) 时负责选列。首条记录没有附加字段时，后面新增字段不会自动分配。已建列却有某行缺值时，[写入分支](../../../lerobot/src/lerobot/rl/buffer.py#L221) 跳过该列，该位置可能保留未初始化值或被覆盖前的旧值。

## 省下一份后继状态，代价是什么

`ReplayBuffer` 构造参数 `optimize_memory` 默认是 `False`，但 learner 创建[在线池](../../../lerobot/src/lerobot/rl/learner.py#L808) 和[离线池](../../../lerobot/src/lerobot/rl/learner.py#L865) 时都显式设成 `True`。普通模式保存传入的 `next_state`，优化模式把 `next_states` [指向 states](../../../lerobot/src/lerobot/rl/buffer.py#L153)，写入时跳过后继。抽到位置 $i$ 后，[采样函数](../../../lerobot/src/lerobot/rl/buffer.py#L239) 按下式还原：

$$
\hat s'_i = \text{states}[(i+1)\bmod C].
$$

要使它正确，凡需要自举的记录，其**下一物理槽位必须恰好记录真实后继观测**。这里“自举”指用下一状态的估值构造当前学习目标。`episode_ends` 在[构造时](../../../lerobot/src/lerobot/rl/buffer.py#L121) 分配，当前索引逻辑没有用它筛选后继。

### 三种会破坏相邻性的写入

| 写入过程 | 实际取到的后继 | 对目标的影响 |
|---|---|---|
| 一回合最后一条后面紧接下回合首条 | 下回合的初始观测 | `done=1` 时折扣项被置零；若仅 `truncated=1`，仍会把新回合的价值计入上一回合 |
| 只把第 2、7 步的人工纠正追加到离线池 | 第 2 步的后继变成第 7 步的当前状态 | 跨过四个自主动作，却只乘一次折扣、只算第 2 步的奖励。在线池若完整连续，第 2 步仍接第 3 步 |
| 池已写满，最新写入还没有后续记录 | 最新槽的后继指向最旧槽 | 满池分支允许抽到最新槽；每次均匀抽取抽到该槽的概率为 $1/C$。若最新步仍在回合内，就可能使用过期观测 |

例如 $C=4$，按时间顺序写入 $s_0,\dots,s_5$，物理槽 `0,1,2,3` 中依次是 $s_4,s_5,s_2,s_3$，此时 $p=2$。从槽 3 取后继会环绕到槽 0，$s_3\to s_4$ 正确；从槽 1 取后继则是 $s_5\to s_2$。问题集中在最新与最旧的接缝，单看数组末尾无法找到它。即使池未写满，中途丢弃一条含 NaN 的记录也会打断物理相邻性。

### 把误差代回 SAC

用 $V_{\rm soft}$ 表示对下一动作取目标 Q 的最小值后再减去 $\alpha\log\pi$ 得到的估值。固定价值估计器，比较错误后继和真实后继时，

$$
\Delta y=\gamma(1-d)\left[V_{\rm soft}(\hat s')-V_{\rm soft}(s')\right].
$$

取 $\gamma=0.99,d=0$，从 $s_2$ 做纠正后的真实下一状态价值为 0.2，而下一次干预状态价值为 0.9，仅后继错配就把该样本的目标抬高 $0.693$。换成较差的干预状态，误差方向会相反。[连续 Q](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L307) 和 [离散 Q](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L379) 都只用 `done` 屏蔽后继。`truncated` 虽在 [BatchTransition](../../../lerobot/src/lerobot/rl/buffer.py#L32) 中，到了[前向字典](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L450) 已被省略。

若存储的是零散纠正，保留每条记录随附的真实后继最直接；若存储的是连续轨迹，可以为不连续处另存后继，或显式维护有效后继索引。这些是针对相邻性问题的设计选项。把所有断点都改为 `done=1` 会截掉本应存在的后续价值，改变任务定义。

## 均匀抽样也会产生很不均匀的经验权重

先看单池。对请求量 $b$，代码令实际批量 $m=\min(b,n)$，然后用 `randint` **有放回**地抽取。令 $N$ 表示能被抽到的槽位数：

$$
N=\begin{cases}
n-1 & \text{优化存储且尚未填满},\\
n & \text{其他情况}.
\end{cases}
$$

未满时排除最新一条，为它等待后继。因此 $n=1<C$ 且请求正批量时，随机区间为 $[0,0)$，无法抽样。$n=2<C$、请求 64 条时，返回两行，两个索引必定都是 0。一般地，在 $N>0$ 的固定池中，一条记录至少出现一次的概率为 $1-(1-1/N)^m$，期望不同记录数为

$$
N\left[1-(1-1/N)^m\right].
$$

例如有 100 个可选槽，抽 100 次，期望只见约 63.4 条不同记录。若池里存了 1000 条示范、容量大于 1000 且暂时没有新增干预，最后一条将持续不可采样；当成功奖励只出现在末行时，这会影响正例数量。

### 两个池怎样改写这个分布

设请求总批量 $B$，`online_ratio` 为 $q$。[`OnlineOfflineMixer.get_iterator`](../../../lerobot/src/lerobot/rl/data_sources/data_mixer.py#L69) 先分配请求量，再各自采样，最后拼接：

$$
b_{\rm on}=\max(1,\lfloor Bq\rfloor),\quad b_{\rm off}=B-b_{\rm on},\quad
m_i=\min(b_i,n_i).
$$

例如 $B=128,q=0.5$，在线池仅有 20 条而离线池充足时，返回 $20+64=84$ 行，实际在线比例为 $20/84\approx23.8\%$。这是混合器算例；默认训练端要[在线池达到 100 条](../../../lerobot/src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py#L161) 才开始更新。若 $q=0$，在线仍请求 1 行。无离线池时，[直接调用 sample](../../../lerobot/src/lerobot/rl/data_sources/data_mixer.py#L58) 请求整个 $B$，而迭代器先算 $b_{\rm on}$ 再返回在线迭代器，因此 $B=128,q=0.5$ 只请求 64 行。纯在线配置在两个 CLI 上还有[[architecture/reinforcement|父类校验限制]]。

在一次更新里，假设两池大小固定、每条经验在每池至多出现一次。用 $I_{i,x}$ 表示经验 $x$ 在池 $i$ 内可抽。它在拼接批次中的期望出现次数为

$$
\mathbb E[c_x]=
I_{{\rm on},x}\frac{m_{\rm on}}{N_{\rm on}}+
I_{{\rm off},x}\frac{m_{\rm off}}{N_{\rm off}} .
$$

若两池各抽 64 条，可选槽各为 1000 和 100，则普通在线步期望出现 0.064 次，纯示范步为 0.64 次，两池都有的纠正步为 0.704 次。**同一纠正步的期望出现次数是普通在线步的 11 倍。** 这个比例会随池大小、覆盖和最后一个槽是否可抽而变。若两池为该步配了不同后继，训练还会按两个来源的频率拟合两个不同目标。[[algorithms/rl/sac|SAC 的批均值损失]] 没有按这些抽样概率做反向加权。

附加字段也可能改变损失。[拼接函数](../../../lerobot/src/lerobot/rl/buffer.py#L778) 沿批次轴合并主字段，修改左侧批次；[附加字典](../../../lerobot/src/lerobot/rl/buffer.py#L813) 只有两侧都提供的键才会拼接。若在线 64 行有 `discrete_penalty` 而离线 64 行缺失，奖励长 128，惩罚仍长 64。传给离散 Q 的 `rewards + discrete_penalties` 会遇到形状冲突；若仅剩一行，还可能广播到全批。只有保留附加信息的更新会走这条路径。

## 图像增强、预取和实际更新密度

`sample` 在同一把锁中抽索引、读取状态与动作、搬到训练设备，离开锁后再增强图像。`use_drq=True` 时，所有图像键的当前与后继批次沿第 0 轴拼接，$K$ 个视角形成 `[2Km,C_img,H,W]`。默认[随机平移](../../../lerobot/src/lerobot/rl/buffer.py#L42) 复制边缘填充 4 像素，每幅独立从 0 至 8 抽取纵、横裁剪起点，再[按原顺序拆回](../../../lerobot/src/lerobot/rl/buffer.py#L272)。一次调用可以同时处理全部图像，但同一对前后帧或不同相机不保证得到相同偏移。这是 [DrQ 的图像增强思路](https://arxiv.org/abs/2004.13649) 在采样层的用法。

[`RLTrainer`](../../../lerobot/src/lerobot/rl/trainer.py#L50) 调用 `algorithm.configure_data_iterator` 时只传混合器和批量。[基类默认值](../../../lerobot/src/lerobot/rl/algorithms/base.py#L62) 是异步预取、每池队列长度 2；策略配置里写着 `async_prefetch=False`，这条调用链没有把它传下去。每个池的[后台线程](../../../lerobot/src/lerobot/rl/buffer.py#L348) 先采样，再把整批放入队列。因此新回合已写入时，下一次更新仍可能拿到较早抽好的批次。生产者遇采样异常会设置本地停止事件，消费者若已经阻塞在无超时的 `get` 上，可能一直等不到结果。遇到训练停滞，先核对各池可选槽数和图像形状。

在一个观察窗口内，设新接收且保留的在线记录有 $M>0$ 条，执行了 $L$ 次 `update`，每次按 `utd_ratio` 取 $U$ 批。连续 critic 的更新次数与新经验数之比为 $UL/M$；若在线子批固定为 $m_{\rm on}$，在线采样行数与新经验数之比为 $ULm_{\rm on}/M$。例如 100 条新记录、50 次调用、$U=4$，每条新经验对应 2 次 critic 更新；每批抽 64 条在线数据时，按行计是 128。训练器[跨过门槛后持续更新](../../../lerobot/src/lerobot/rl/learner.py#L408)，这个比率无法仅从 `utd_ratio` 读出。

## 回放导出再导入，哪些信息还能恢复

[导出](../../../lerobot/src/lerobot/rl/buffer.py#L566) 按 $(p-n+i)\bmod C$ 从最早记录开始写。遇到 `done` 或 `truncated` 就结束当前 episode，尾部残帧也会另存。落盘字段有状态、动作、`next.reward`、`next.done` 和附加字段；`next.done` 只写原 `done`，后继观测和单独的 `truncated` 没有对应列。

[导入](../../../lerobot/src/lerobot/rl/buffer.py#L643) 优先读 `next.done`，缺失时才按末行或 episode 切换推断结束。非终止且仍在同一 episode 时才取下一行，否则临时令后继等于当前状态。[真正入池](../../../lerobot/src/lerobot/rl/buffer.py#L493) 时又固定 `truncated=False`，优化模式还会丢弃临时构造的后继。相比之下，直接用[示范录制器](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L728) 生成的数据把 `terminated or truncated` 一起写进 `next.done`。同一个超时事件经这两条路径导入，可能有不同的自举掩码。

复查异常样本时，可以按“原 episode 与帧号 → 入池来源 → 物理槽与写指针 → 采样后继 → `done` → 目标值”逐项对齐。已有的[字段对齐示例](../../../lerobot/tests/utils/test_replay_buffer.py#L476) 使用显式后继存储，而[节省内存的示例](../../../lerobot/tests/utils/test_replay_buffer.py#L531) 比较存储大小。判断稀疏干预是否适合优化存储时，最关键的仍是两次干预之间是否隔着未写入该池的动作。
