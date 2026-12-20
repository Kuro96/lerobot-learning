# 经验回放：双池采样与 Bellman 目标

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/rl/index|强化学习卷]] · [[algorithms/rl/hil|下一章：HIL-SERL]]

经验回放通过反复采样已有的状态转移，使一次环境交互可以用于多次策略和价值函数更新。使用示范数据时，[[algorithms/rl/hil|HIL-SERL]] 将人工干预同时写入在线池和离线池，同一次纠正因而有两个采样来源，两池按相邻槽位还原的后继状态也可能不同。LeRobot 0.7.2 的训练端通过 `ReplayBuffer` 存储转移，再由 `OnlineOfflineMixer` 混合两池的样本，供 `SACAlgorithm.update` 更新模型。

## 1. 状态转移与环形存储

采集端用 `Transition` 表示一条状态转移 $s,a,r,s',d,u$。前四项依次为当前状态、动作、即时奖励和后继状态；$d$（`done`）表示任务是否终止，$u$（`truncated`）表示回合是否因时限等外部条件而截断。可选字段 `complementary_info` 则记录人工干预等附加信息（[transition.py#L22](../../../lerobot/src/lerobot/utils/transition.py#L22)）。

训练端在 `process_transitions` 中剔除当前观测、后继观测或动作含 NaN 的转移，再将其余转移逐条写入在线池。若已配置示范数据集，且该步的 `is_intervention` 为真，训练端还会将同一条转移写入离线池。因此，离线池最初由示范组成，随后逐渐纳入在线纠正；容量用尽后，新干预会依次覆盖最早写入的示范（[learner.py#L969](../../../lerobot/src/lerobot/rl/learner.py#L969)）。

| 环节 | 参数 | LeRobot 0.7.2 默认值与训练端设置 |
|---|---|---|
| 回放容量 | `online_buffer_capacity`、`offline_buffer_capacity` | 在线池与离线池各 100000 条 |
| 后继存储 | `optimize_memory` | `ReplayBuffer` 默认 `False`，训练端创建两池时均显式设为 `True`（[learner.py#L808](../../../lerobot/src/lerobot/rl/learner.py#L808)，[learner.py#L865](../../../lerobot/src/lerobot/rl/learner.py#L865)） |
| 启动更新 | `online_step_before_learning` | 在线池达到 100 条记录（[configuration_gaussian_actor.py#L161](../../../lerobot/src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py#L161)） |
| 图像增强 | `use_drq` | `True`，随机平移默认在四周各填充 4 像素 |
| 批次预取 | `async_prefetch`、`queue_size` | 策略配置关闭预取，训练端实际沿用算法基类的默认值：开启预取，每池队列长度为 2 |

设回放池容量为 $C$，已存记录数为 $n$，写指针 `position` 指向下一个待写槽位 $p$。各字段按列存储，同一条转移的各个分量共用一个槽位编号。每次写入时，`ReplayBuffer.add` 在同一把锁内更新该槽位的各列，随后移动写指针并更新记录数（[buffer.py#L203](../../../lerobot/src/lerobot/rl/buffer.py#L203)）：

$$
p\leftarrow(p+1)\bmod C,\qquad n\leftarrow\min(n+1,C).
$$

首次写入时，回放池根据首条转移的字段和形状一次性分配全部 $C$ 个槽位。状态字典中的各个张量、动作及张量型附加信息先经 `squeeze(0)` 去掉大小为 1 的首维，再在最前面加上容量轴。整池张量存放在 `storage_device` 上，采样所得的批次才移至 `device`（[buffer.py#L134](../../../lerobot/src/lerobot/rl/buffer.py#L134)）。

| 字段 | 单条输入示例 | 整池形状 |
|---|---|---|
| 状态向量或动作向量 | `[1,6]` | `[C,6]` |
| 单路 RGB 图像 | `[1,3,128,128]` | `[C,3,128,128]` |
| 奖励、`done`、`truncated` | 各为一个标量 | 各为 `[C]` |
| `complementary_info` 中的单个字段 | 标量或 `[1,…]` 张量 | `[C]` 或 `[C,…]` |

**存储量示例**：状态张量采用默认浮点类型。若为 float32，单路 $128\times128$ 的 RGB 图像在 $C=100000$ 时需 $100000\times3\times128^2\times4$ 字节，约 18.31 GiB。两路相机、两个等容量的池仅存当前图像就需约 73.24 GiB，另存完整后继图像还会使这一用量翻倍。由于按容量预分配，首次写入就可能耗尽内存（[buffer.py#L145](../../../lerobot/src/lerobot/rl/buffer.py#L145)）。

> [!WARNING] 首条转移决定可写入的字段
> 从数据集导入时，`state_keys` 指定要读取的状态列；在线写入则遍历首次分配的状态键。若首条转移缺少某个附加字段，后续写入不会为它新建列。若该列已存在而本条转移缺值，写入时会跳过该列，采样时可能读到未初始化的值或覆盖前的旧值（[buffer.py#L661](../../../lerobot/src/lerobot/rl/buffer.py#L661)，[buffer.py#L221](../../../lerobot/src/lerobot/rl/buffer.py#L221)）。

## 2. 后继状态与 Bellman 目标

### 2.1 相邻槽位与时间连续性

在一段连续轨迹中，执行当前动作后得到的观测也是下一步的输入。利用这一关系，回放池可以只保存每一步的当前状态，省去整列后继状态。启用内存优化后，`next_states` 与 `states` 共用存储，写入时略过传入的 `next_state`。采样时，槽位 $i$ 的后继由下一个物理槽位给出（[buffer.py#L153](../../../lerobot/src/lerobot/rl/buffer.py#L153)，[buffer.py#L239](../../../lerobot/src/lerobot/rl/buffer.py#L239)）：

$$
\hat s'_i = \text{states}[(i+1)\bmod C].
$$

SAC 用后继状态的价值估计构造当前动作的学习目标，这一过程称为自举。采用上述存储方式时，对每条需要自举的转移，**下一物理槽位中的观测必须等于执行该动作后得到的真实观测**。若两次写入之间跳过了环境步，即使写入顺序与采集顺序一致，相邻的记录也可能相隔多个时间步。

> [!NOTE] 回合边界与后继索引
> 当 `optimize_memory=False` 时，每条转移单独保存传入的后继，采样时直接读取同一槽位的 `next_state`。开启优化后，虽然回放池在构造时分配了 `episode_ends`，采样时却未用它筛选后继，索引仍可跨越回合边界（[buffer.py#L121](../../../lerobot/src/lerobot/rl/buffer.py#L121)）。

| 写入情形 | 按相邻槽位取得的后继 | 对一步目标的影响 |
|---|---|---|
| 一个回合结束后紧接下一回合 | 下一回合的初始观测 | `done=1` 时折扣项为零；若仅 `truncated=1`，则上一回合的目标会计入下一回合的价值 |
| 离线池只追加第 2、7 步的人工纠正 | 第 2 步接第 7 步的当前状态；连续写入的在线池中第 2 步接第 3 步 | 离线池跳过了四个自主动作，却只计入第 2 步的奖励并折扣一次 |
| 池已满，最新一步尚无后续记录 | 最新槽位接最旧槽位 | 每次均匀抽样以 $1/C$ 的概率抽到最新槽位，若该步仍在回合内，就会用过期观测自举 |
| 池尚未满，途中剔除一条含 NaN 的转移 | 被剔除记录的前一步接下一条保留记录 | 即使仍在同一回合内，也会跳过一个环境步 |

**环形存储示例**：取 $C=4$，依次写入 $s_0,\dots,s_5$，物理槽位 `0,1,2,3` 中依次为 $s_4,s_5,s_2,s_3$，此时 $p=2$。从槽位 3 环绕至槽位 0 得到正确的 $s_3\to s_4$；从槽位 1 移至槽位 2 却得到 $s_5\to s_2$。因此，检查时间连续性时应从写指针定位最旧记录，再检查它与最新记录之间的边界。

### 2.2 后继错配引起的目标偏差

启用熵项时，连续动作分支在后继状态下按策略 $\pi$ 采样动作，取各目标 Q 值的最小值，再减去以温度系数 $\alpha$ 加权的对数概率 $\alpha\log\pi$，记所得估值为 $V_{\rm soft}$。给定折扣因子 $\gamma$，一步 Bellman 目标为 $y=r+\gamma(1-d)V_{\rm soft}(s')$。固定价值估计器，将真实后继 $s'$ 换成回放提供的 $\hat s'$，两式相减后即时奖励抵消，得到目标偏差：

$$
\Delta y=\gamma(1-d)\left[V_{\rm soft}(\hat s')-V_{\rm soft}(s')\right].
$$

沿用第 2、7 步发生干预的例子，取 $\gamma=0.99,d=0$。若在 $s_2$ 执行纠正动作后，真实后继的价值为 0.2，而第 7 步开始时的状态价值为 0.9，离线池提供的目标就比在线池高 $0.99\times(0.9-0.2)=0.693$。若下一次干预时的状态价值更低，偏差的方向也随之反转。

> [!WARNING] 截断与终止对自举的影响
> 采样批次 `BatchTransition` 同时包含 `done` 和 `truncated`，但 SAC 构造前向输入时省略了 `truncated`。连续与离散 Q 分支都只用 `done` 屏蔽后继价值。若将所有存储断点一律改为 `done=1`，就会截去本应计入的未来收益，改变任务定义（[buffer.py#L32](../../../lerobot/src/lerobot/rl/buffer.py#L32)，[sac_algorithm.py#L450](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L450)，[sac_algorithm.py#L307](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L307)，[sac_algorithm.py#L379](../../../lerobot/src/lerobot/rl/algorithms/sac/sac_algorithm.py#L379)）。

## 3. 采样分布与经验权重

### 3.1 单池有放回采样

单个回放池收到大小为 $b$ 的采样请求后，先按已存记录数确定实际批大小 $m=\min(b,n)$，再用 `randint` 从可选槽位中均匀、有放回地抽取 $m$ 次。启用内存优化且池尚未填满时，最新一条记录仍在等待后继，采样范围将它排除。因此，对已初始化的池，可选槽位数 $N$ 为：

$$
N=\begin{cases}
n-1 & \text{优化存储且尚未填满},\\
n & \text{其他情况}.
\end{cases}
$$

在 $N>0$ 且采样期间内容固定的池中，一条可选记录连续 $m$ 次都未被抽中的概率为 $(1-1/N)^m$，因而它在批内至少出现一次的概率为 $1-(1-1/N)^m$。对全部 $N$ 条可选记录分别计算这一概率并求和，即可得到批内不同记录数的期望：

$$
N\left[1-(1-1/N)^m\right].
$$

例如，从 100 个可选槽位中抽取 100 次，批内平均只有约 63.4 条不同记录，其余行来自重复抽样。批大小 $m$ 决定单池一次返回多少行数据，可选槽位数 $N$ 则限制了这些行能覆盖多少条经验。由于计算 $m$ 时采用已存记录数 $n$，排除最新槽位后，返回行数甚至可能超过可选槽位数。

> [!WARNING] 启用内存优化后，未满池的最新记录暂不可抽
> - 当 $n=1<C$ 且请求行数为正时，随机索引区间为 $[0,0)$，无法采样。
> - 当 $n=2<C$ 且请求 64 条时，实际返回两行，但两个索引必定都是 0。
> - 若离线池容量大于 1000，已存入 1000 条示范且暂时没有新增干预，最后一条将持续被排除。若成功奖励仅出现在末行，采样批次就会缺少这一正例。

### 3.2 双池请求量与实际在线比例

设请求的总批大小为 $B$，配置项 `online_ratio` 为 $q$。混合器 `OnlineOfflineMixer.get_iterator` 先按比例分配请求量，再由在线池和离线池分别采样，最后沿批次轴拼接。以下用下标 $i$ 区分在线池与离线池，两池各自按已存记录数限制返回行数（[data_mixer.py#L69](../../../lerobot/src/lerobot/rl/data_sources/data_mixer.py#L69)）：

$$
b_{\rm on}=\max(1,\lfloor Bq\rfloor),\quad b_{\rm off}=B-b_{\rm on},\quad
m_i=\min(b_i,n_i).
$$

取 $B=128,q=0.5$，两池各收到 64 行的请求。若在线池只有 20 条记录，离线池有充足的示范，混合器将返回 $20+64=84$ 行，实际在线比例为 $20/84\approx23.8\%$。离线池仍按原配额供样，在线池缺少的 44 行不会由离线池补足。此例单独考察混合器的行为，此时在线池尚未达到默认的 100 条更新门槛。

> [!NOTE] 在线请求量的下限与纯在线采样
> 即使 $q=0$，混合器仍向在线池请求 1 行。无离线池时，直接调用 `sample` 会请求完整的 $B$ 行，而 `get_iterator` 先算出 $b_{\rm on}$，再返回在线迭代器。因此，当 $B=128,q=0.5$ 时，两种入口分别请求 128 行和 64 行。两个命令行入口的纯在线配置还受[[architecture/training/reinforcement|父类校验限制]]（[data_mixer.py#L58](../../../lerobot/src/lerobot/rl/data_sources/data_mixer.py#L58)）。

### 3.3 人工干预的期望采样次数

设采样期间两池大小固定，每池均有可选记录，且每条经验在每个池中至多存储一次。用 $I_{i,x}$ 表示经验 $x$ 在池 $i$ 中是否可抽，可抽时取 1，否则取 0。每次抽到池内某条可选记录的概率为 $1/N_i$，抽取 $m_i$ 次后，该记录平均出现 $m_i/N_i$ 次。记 $x$ 在拼接批次中的出现次数为 $c_x$，其期望等于两池贡献之和：

$$
\mathbb E[c_x]=
I_{{\rm on},x}\frac{m_{\rm on}}{N_{\rm on}}+
I_{{\rm off},x}\frac{m_{\rm off}}{N_{\rm off}} .
$$

| 经验来源 | 在线池贡献（1000 个可选槽位，抽 64 次） | 离线池贡献（100 个可选槽位，抽 64 次） | 每批期望出现次数 |
|---|---:|---:|---:|
| 普通在线步 | $64/1000$ | 0 | 0.064 |
| 仅存于离线池的示范步 | 0 | $64/100$ | 0.64 |
| 两池均可抽到的纠正步 | $64/1000$ | $64/100$ | 0.704 |

在这组参数下，**一次人工纠正的期望出现次数是普通在线步的 11 倍**。这一倍数随两池大小、旧记录的覆盖情况及最新槽位是否可抽而变化。[[algorithms/rl/sac|SAC 的批均值损失]] 对各行等权求平均，未按采样概率的倒数加权。因此，若两池为同一次纠正提供不同的后继，价值函数就会按各自的采样频率拟合两个不同的目标。

> [!WARNING] 附加字段与奖励的批大小可能不同
> 拼接时，主字段沿批次轴合并并写回左侧批次，附加字典中只有两侧共有的键才会拼接。若在线 64 行有 `discrete_penalty`，离线 64 行缺失该字段，奖励有 128 行而惩罚仍只有 64 行。保留附加信息的离散 Q 更新在计算 `rewards + discrete_penalties` 时会发生形状冲突；若惩罚仅有一行，还可能广播到全批（[buffer.py#L778](../../../lerobot/src/lerobot/rl/buffer.py#L778)，[buffer.py#L813](../../../lerobot/src/lerobot/rl/buffer.py#L813)）。

## 4. 图像增强、异步预取与更新频率

### 4.1 批次构造与随机平移

单池采样时，`sample` 在同一把锁内抽取索引、读取状态和动作等字段，并将批次移至训练设备。释放锁后，采样器按 [DrQ](https://arxiv.org/abs/2004.13649) 的方法增强图像。设有 $K$ 路相机，每路图像的通道数、高度和宽度分别为 $C_{\rm img},H,W$，默认启用 `use_drq=True` 时，当前帧和后继帧经历以下变换（[buffer.py#L42](../../../lerobot/src/lerobot/rl/buffer.py#L42)，[buffer.py#L272](../../../lerobot/src/lerobot/rl/buffer.py#L272)）：

| 步骤 | 图像张量形状 | 操作 |
|---|---|---|
| 读取 | 每路各有两组 `[m,C_img,H,W]` | 分别取出当前状态与后继状态的图像 |
| 拼接 | `[2Km,C_img,H,W]` | 按相机顺序将各路当前帧、后继帧沿第 0 轴拼接 |
| 填充 | `[2Km,C_img,H+8,W+8]` | 在四周各复制 4 像素的边缘 |
| 随机裁剪 | `[2Km,C_img,H,W]` | 每幅图独立从 0 至 8 中抽取纵、横起点，裁回原尺寸 |
| 拆分 | 每路各有两组 `[m,C_img,H,W]` | 按原顺序拆回各图像字段；同一对前后帧及不同视角的偏移量可能不同 |

### 4.2 异步预取与批次时序

异步预取将采样时刻与参数更新时刻分开。每个池的后台线程先完成采样和图像增强，再把整批数据放入各自的队列。混合器每次从两个队列中各取一批并拼接，因此，即使训练端刚写入了新回合，下一次更新仍可能使用写入之前抽好的记录（[buffer.py#L348](../../../lerobot/src/lerobot/rl/buffer.py#L348)）。

> [!NOTE] 训练端实际采用的预取参数
> 策略配置中 `async_prefetch=False`，但 `RLTrainer` 调用 `algorithm.configure_data_iterator` 时只传入混合器和批大小。因此，这条调用路径沿用算法基类的默认值，即开启异步预取，每个池的队列最多容纳 2 批（[trainer.py#L50](../../../lerobot/src/lerobot/rl/trainer.py#L50)，[base.py#L62](../../../lerobot/src/lerobot/rl/algorithms/base.py#L62)）。

> [!WARNING] 采样异常可能导致训练停滞
> 若后台线程在采样时发生异常，生产者会设置本地停止事件并退出。此时若消费者已经阻塞在没有超时限制的 `get` 调用上，就可能一直等待。排查时先核对每个池的可选槽位数，再检查各路图像的通道数与空间尺寸能否沿批次轴拼接。

### 4.3 每条新增经验对应的更新量

回放容量决定池中能保留多少条经验，更新次数与采集量之比则描述经验的复用程度（[Fedus 等，ICML 2020](https://proceedings.mlr.press/v119/fedus20a.html)）。训练端在在线池达到启动门槛后持续更新，两次更新之间收到的新记录数可以不同。因此，`utd_ratio` 只给出一次更新调用消耗的批次数，计算实际复用程度还需统计同期的采集量（[learner.py#L408](../../../lerobot/src/lerobot/rl/learner.py#L408)）。

设观察期内新接收且保留的在线记录有 $M>0$ 条，训练端调用了 $L$ 次 `update`，每次按 `utd_ratio` 取 $U$ 批，每批在线部分固定为 $m_{\rm on}$ 行。以新增 100 条记录、调用 50 次、$U=4$、每批抽取 64 行在线数据为例，按连续动作价值函数（critic）的更新次数和按采样行数计算，可得两种比率：

| 统计量 | 计算式 | 示例结果 |
|---|---|---|
| 连续 critic 更新次数与新增在线记录数之比 | $UL/M$ | $4\times50/100=2$ 次更新 |
| 在线采样行数与新增在线记录数之比 | $ULm_{\rm on}/M$ | $4\times50\times64/100=128$ 行 |

## 5. 数据集转换与回放诊断

### 5.1 回合边界与终止标志

回放池按写入顺序导出数据。以 $i$ 表示从 0 开始的导出序号，对应的物理槽位为 $(p-n+i)\bmod C$，因而首行总是池中最早的记录。遇到 `done` 或 `truncated` 时，导出过程结束当前回合，遍历结束后还会单独保存尾部剩余帧。数据集中的回合边界和用于自举的终止标志由此具有不同的含义（[buffer.py#L566](../../../lerobot/src/lerobot/rl/buffer.py#L566)）。

| 转换阶段 | 字段与后继状态的处理 |
|---|---|
| 回放池导出 | 保存状态、动作、`next.reward`、`next.done` 和附加字段。`next.done` 只写入原始 `done`，后继观测和 `truncated` 均无独立列 |
| 数据集导入 | 优先读取 `next.done`，缺列时才用数据集末行或回合切换推断终止。仅在当前步未终止且下一行仍属同一回合时读取下一行观测，否则暂用当前状态作为后继（[buffer.py#L643](../../../lerobot/src/lerobot/rl/buffer.py#L643)） |
| 重新写入回放池 | 固定传入 `truncated=False`。若启用内存优化，写入时还会舍弃导入阶段构造的后继，采样时重新按相邻槽位取值（[buffer.py#L493](../../../lerobot/src/lerobot/rl/buffer.py#L493)） |

> [!WARNING] 同一次超时在两种数据来源中的自举掩码
> 若回合因超时结束而任务尚未终止，回放导出会结束该回合并保留 `next.done=False`，重新导入后 SAC 仍会自举。直接录制示范时，录制器将 `terminated or truncated` 写入 `next.done`，同一次超时因而得到 `True`，导入后后继价值被屏蔽（[gym_manipulator.py#L728](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L728)）。

### 5.2 异常样本定位与存储方式选择

排查异常目标时，可先用原回合编号和帧号定位同一条转移，分别查出它在两池中的物理槽位及采样时的写指针，再将采样后继与原始后继逐项比较，最后核对 `done` 和目标值。现有字段对齐示例采用显式后继存储，内存优化示例则比较两种方式的存储量（[test_replay_buffer.py#L476](../../../lerobot/tests/utils/test_replay_buffer.py#L476)，[test_replay_buffer.py#L531](../../../lerobot/tests/utils/test_replay_buffer.py#L531)）。

选择存储方式时，关键在于一个池内相邻的两条记录是否对应连续的环境步。若离线池只保留零散纠正，两次干预之间的自主动作通常没有写入该池，宜为每条纠正单独保存真实后继。若回放池主要存放连续轨迹，则可复用相邻观测，并在不连续处另存后继，或显式维护指向有效后继的索引。
