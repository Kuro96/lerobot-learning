# 采样概率与梯度：锚点选择、时间窗覆盖与损失归约

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|数据、优化与微调卷]] · [[algorithms/training/normalization|下一章：统计量与归一化]]

动作块训练以示范中的一帧为**锚点**，按相对时间偏移读取观测与目标动作。同一帧即使每轮只被选作一次锚点，也可能在多个时间窗中充当监督目标，各次误差对梯度的贡献还取决于损失的归约方式。在 LeRobot 0.7.2 中，`make_dataloaders` 为可按下标访问的数据集（map-style）配置 `EpisodeAwareSampler`，流式数据集则由各工作进程的 `ExactCoveragePool` 决定锚点顺序。

## 1. 锚点分布与训练目标

按回合均匀采样和按帧均匀采样会产生不同的锚点分布。设两个回合分别含 100 帧和 10 帧。若先等概率选择回合，再在回合内均匀选帧，短回合中每帧的入选概率是长回合中每帧的 10 倍。若将全部 110 帧一起打乱，每帧入选的机会相同，长回合便贡献约 91% 的锚点。

记 $i$ 为锚点的全局帧号，$p_i$ 为抽到该锚点的概率，$w_i$ 为样本权重，$\theta$ 为策略参数。设动作维度为 $D$，$\ell_{ijd}(\theta)$ 表示窗口内第 $j$ 步、第 $d$ 个动作分量的误差，$m_{ij}$ 为该步的有效掩码。先在样本内按有效元素平均，再对加权后的样本损失求期望，可得：

$$
\ell_i(\theta)=
\frac{\sum_{j,d}m_{ij}\,\ell_{ijd}(\theta)}
{\max(1,D\sum_j m_{ij})},
\qquad
J(\theta)=\sum_i p_i w_i\ell_i(\theta).
$$

设一个微批包含 $B$ 个样本，每个动作窗长 $H$ 步。下表给出逐样本归约时各项的形状。若策略按全批有效元素平均，分母就要汇总批内所有样本的有效元素数。若采样器从不断更新的流式池中取帧，$p_i$ 则表示给定当前池状态的条件概率。

| 统计对象 | 形状 | 含义 |
|---|---|---|
| 锚点 `index` | `[B]` | 每个样本对应一个全局帧号 |
| 动作目标与逐元素误差 | 各为 `[B, H, D]` | 同一真实动作可出现在多个窗口中 |
| 有效掩码 $m_{ij}$ | `[B, H]` | 仅屏蔽时间补齐时取 `~pad.time.action`，1 表示真实帧 |
| 样本损失与权重 | 各为 `[B]` | 每个锚点对应一个窗口损失 $\ell_i$ 和一个权重 $w_i$ |

## 2. 按回合裁剪与锚点索引

### 2.1 可选锚点与回合占比

对所有 map-style 训练集，采样器先按回合筛选锚点，再统一打乱，外层 `DataLoader` 关闭自身的 `shuffle`。设回合 $e$ 占据全局帧号区间 $[a_e,b_e)$，长度为 $L_e=b_e-a_e$。从首尾分别裁去 $f$ 帧和 $l$ 帧后，入选回合的可选锚点集合、各回合的锚点数与总数分别为（[lerobot_train.py#L345](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L345)）：

$$
\mathcal A_e=\{i:a_e+f\le i<b_e-l\},\qquad
n_e=\max(0,L_e-f-l),\qquad N=\sum_e n_e.
$$

| 当前训练对象的配置 | 符号 | 字段缺省时的取值 | 对锚点的限制 |
|---|---|---:|---|
| `drop_n_first_frames` | $f$ | 0 | 最早从 $a_e+f$ 开始 |
| `drop_n_last_frames` | $l$ | 0 | 最晚从 $b_e-l-1$ 开始 |

> [!WARNING] 裁剪后没有可用帧的回合
> `EpisodeAwareSampler` 要求两项裁剪量非负，起止索引两列等长。采样器用布尔数组筛选指定的回合，若某个入选回合满足 $L_e\le f+l$，便发出警告并跳过该回合；若筛选和裁剪后 $N=0$，则直接报错（[sampler.py#L68](../../../lerobot/src/lerobot/datasets/sampler.py#L68)）。

在分布式分片与末批补齐之前，一轮完整排列恰好包含每个可选锚点一次。若从排列中均匀选取一个位置，落在某个回合内的概率与该回合裁剪后的可选锚点数成正比。对于 $n_e>0$ 的回合及其中任意 $i\in\mathcal A_e$，有：

$$
\Pr(e)=\frac{n_e}{N},\qquad \Pr(i\mid e)=\frac1{n_e},\qquad \Pr(i)=\frac1N.
$$

仍以 100 帧和 10 帧的两个回合为例。若各裁去末尾 7 帧，可选锚点数分别变为 93 和 3，短回合的占比便从 $10/110\approx9.09\%$ 降至 $3/96=3.125\%$。相同的裁剪量在短回合中占比更高。若快速完成任务的成功示范集中在短回合中，训练中这类示范的占比也会随之下降。

> [!NOTE] EpisodeAwareSampler 的“回合感知”并非按回合等权
> 名称中的“回合感知”仅指按回合边界执行筛选与首尾裁剪，并非实现第 1 节所说的按回合均匀采样。在保留的可选锚点集合上，采样器仍对全局帧等概率排列（$\Pr(i)=1/N$），回合占比严格正比于剩余帧数 $n_e$。因此，短回合不仅原始帧数少，还会被相同的裁剪量 $f+l$ 进一步压低占比。

### 2.2 从逻辑位置到全局帧号

将保留的非空回合依次从 0 编号，每个回合只需记录首个可选帧号 $s_e=a_e+f$ 和累计锚点数 $C_e=\sum_{k\le e}n_k$。设 $C_{-1}=0$，则回合 $e$ 对应的逻辑区间为 $[C_{e-1},C_e)$。给定打乱前的逻辑位置 $u\in[0,N)$，二分查找第一个满足 $C_e>u$ 的回合，即可恢复全局帧号：

$$
i=s_e+(u-C_{e-1}).
$$

| 原回合区间 | 选择结果（$f=1,l=2$） | 可选全局帧号 | 累计锚点数 | 逻辑区间 |
|---|---|---|---:|---|
| `[0,5)` | 保留 | `[1,2]` | 2 | `[0,2)` |
| `[5,12)` | 排除 | — | — | — |
| `[12,21)` | 保留 | `[13,14,15,16,17,18]` | 8 | `[2,8)` |

上例的累计锚点数为 `[2,8]`。当 $u=2$ 时，向右搜索会越过第一个区间的右端点，选中原第 3 个回合的首个可选帧 $i=13$。回合筛选从数据集视图中移除了中间 7 帧，首尾裁剪则仅限制锚点。因此 `absolute_to_relative_idx[13]` 返回视图下标 6，读出的样本仍带有 `index=13`，可据此匹配原始逐帧评分（[sampler.py#L134](../../../lerobot/src/lerobot/datasets/sampler.py#L134)）。

> [!NOTE] 边界数组、随机排列与视图映射的空间开销
> 设保留的回合数为 $E$，两列边界数组占用 $O(E)$ 空间，单次二分查找耗时 $O(\log E)$。启用打乱后，每轮生成的 `randperm(N)` 还需保存 $N$ 个排列位置。筛选回合时，默认读取器另行维护逐行映射，估算内存时应分别计算这三项（[sampler.py#L149](../../../lerobot/src/lerobot/datasets/sampler.py#L149)，[[architecture/data/reading|读取器的索引映射]]）。

## 3. 时间窗边界与动作覆盖次数

### 3.1 完整窗口所需的最小裁剪量

观测与动作可以使用不同的时间偏移。例如，历史观测要求锚点前有足够的图像，未来动作则要求锚点后有足够的命令。把所有要求窗口完整的字段所用的帧偏移合并为集合 $\mathcal D$，则每个 $\delta\in\mathcal D$ 都须满足 $a_e\le i+\delta<b_e$。最早和最晚的偏移分别决定首尾最少需要裁去的帧数：

$$
f_{\min}=\max(0,-\min \mathcal D),\qquad
l_{\min}=\max(0,\max \mathcal D).
$$

训练时实际采用的裁剪量由策略配置给出。某些策略为复现原训练方案会多裁去一帧，另一些策略则保留部分越界窗口。读取器对越界位置复制回合首帧或末帧，并生成时间补齐掩码。下表以 $L$ 表示回合长度，比较三种策略的边界处理方式（[utils.py#L152](../../../lerobot/src/lerobot/datasets/utils.py#L152)）。

| 策略 | 时间偏移与配置 | 裁剪规则及其依据 |
|---|---|---|
| Flux3（历史条件） | 历史动作从 `-n_obs_steps` 开始，图像延伸至 `+chunk_size`（[configuration_flux3.py#L381](../../../lerobot/src/lerobot/policies/flux3/configuration_flux3.py#L381)） | 开头裁去 `n_obs_steps` 帧，末尾裁去 `chunk_size` 帧，使首个历史差分也有前一条命令可用（[configuration_flux3.py#L292](../../../lerobot/src/lerobot/policies/flux3/configuration_flux3.py#L292)） |
| Praxis | 观测与动作的偏移均为 $0,\ldots,H-1$ | 沿用原训练方案将起点向下取整的约定，末尾裁去 $H$ 帧，最后一个起点为 $L-H-1$，比允许的最晚完整窗口早一帧（[configuration_praxis.py#L403](../../../lerobot/src/lerobot/policies/praxis/configuration_praxis.py#L403)） |
| Diffusion Policy | 默认 `n_obs_steps=2`、`horizon=64`、`n_action_steps=32`（[configuration_diffusion.py#L104](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L104)） | 动作偏移为 `-1..62`，实际 $f=0,l=7$，两端都可能出现补齐位置（[configuration_diffusion.py#L251](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L251)） |

> [!WARNING] Diffusion 的尾部裁剪量与配置注释
> LeRobot 0.7.2 的默认字段为 `drop_n_last_frames=7`，字段旁的注释 `horizon - n_action_steps - n_obs_steps + 1` 代入默认值却得到 $64-32-2+1=31$。按动作偏移推算，若要求整个窗口都在回合内，则需要 $f_{\min}=1,l_{\min}=62$。
>
> 在 100 帧的回合中，采样器保留 `0..92` 共 93 个锚点，仅 $1\le i\le37$ 的 37 个窗口完整。锚点 92 请求 `91..154`，只有 9 步有真实动作。默认 `do_mask_loss_for_padding=False`，其余 55 个补齐位置也计入均方误差。改变预测长度时应同时核查裁剪量与损失掩码（[掩码配置](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L156)，[损失计算](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L405)）。

### 3.2 重叠窗口中同一动作的损失系数

当动作窗从锚点向未来延伸时，一个动作可以同时是当前窗口的第一步和若干较早窗口的后续步骤。例如，保留 100 帧回合的全部锚点且每个窗口预测 50 步动作，末帧动作就会出现在最后 50 个窗口中。为区分真实覆盖与越界复制，取 $L=5,H=3$，保留全部锚点，在下表中用星号表示复制项。

| 锚点 | 目标动作帧号 | 有效步数 | 剔除复制项后，动作 4 在窗口均值中的系数 |
|---:|---|---:|---:|
| 0 | `0,1,2` | 3 | 0 |
| 1 | `1,2,3` | 3 | 0 |
| 2 | `2,3,4` | 3 | $1/3$ |
| 3 | `3,4,4*` | 2 | $1/2$ |
| 4 | `4,4*,4*` | 1 | $1$ |

若全部 15 个位置等权，动作 4 共出现 6 次，占 40%。剔除复制项后，12 个有效位置中只有 3 个对应动作 4，按有效位置平均时占 25%。若先在每个窗口内按有效步数平均，再对 5 个锚点等权平均，最后一个窗口的全部权重都分给了动作 4，其总系数为：

$$
\frac{1/3+1/2+1}{5}=\frac{11}{30}\approx36.7\%.
$$

> [!NOTE] 边界复制与归约方式带来的首尾梯度偏置
> 上例 $L=5,H=3$ 中，首帧动作 0 仅落入锚点 0，未屏蔽补齐时占 $1/15\approx6.7\%$，末帧动作 4 因复制项 `4*` 升至 $6/15=40\%$（相差 6 倍），并监督策略在回合结束后重复输出末帧动作。屏蔽补齐可消除复制偏差，但逐锚点平均会把锚点 4 的整份 $1/5$ 权重压在单步动作 4 上，使其总系数达 $11/30\approx36.7\%$，仍为动作 0 的 5.5 倍。

一般地，考虑帧号区间为 $[0,L)$ 的回合。当 $L\ge H$ 且不裁剪时，忽略补齐项，第 $t$ 帧的动作被 $\min(t+1,H)$ 个不同的窗口覆盖。若只保留完整窗口，覆盖该动作的锚点须同时满足 $t-H+1\le i\le t$ 和 $0\le i\le L-H$。两个区间交集中的整数个数即为覆盖次数：

$$
c_t=\max\bigl(0,\min(t,L-H)-\max(0,t-H+1)+1\bigr).
$$

代入上例，只保留完整窗口时，5 个真实动作的覆盖次数依次为 `[1,2,3,2,1]`。若保留全部窗口，平均有效长度为 $12/5=2.4$ 步。对于有效长度低于这一均值的窗口，逐锚点平均比全批有效元素平均赋予每项误差更大的系数，窗口越短，系数越大。即使目标动作相同，锚点不同也会改变可见的观测历史和预测步长，因而各项的误差与梯度仍可能不同。

## 4. 流式采样池的选择概率与覆盖范围

流式训练将外层采样器设为 `sampler=None`，每个工作进程（worker）在自己的数据分片内建立 `ExactCoveragePool`。为限制内存占用和视频读取量，池中同时驻留的回合数受槽位数限制，启用字节预算时还要限制压缩视频的总大小。因此，某一步能抽到哪些帧，首先取决于当时驻留的回合（[lerobot_train.py#L399](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L399)）。

> [!WARNING] 流式路径的回合边界
> 流式池按每个回合的完整帧数生成采样计划，未应用策略配置中的首尾裁剪量。对于要求完整窗口的策略，原先被裁去的锚点也会进入训练。例如，Praxis 检测到窗口的时间补齐掩码中有任一项为 `True` 就会报错，默认流式计划遍历到越界的尾部窗口时便会触发该检查（[streaming_dataset.py#L537](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L537)，[modeling_praxis.py#L1041](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1041)）。

每轮开始时，采样池按种子与轮次打乱回合顺序。只要还有空槽，便按顺序查找第一个符合剩余字节预算的回合，为其生成局部帧号的随机排列。若暂时没有回合符合条件，就等某个驻留回合耗尽后再补充。因此，压缩视频较小的回合可能先于排在它前面的大回合入池（[episode_pool.py#L120](../../../lerobot/src/lerobot/streaming/episode_pool.py#L120)）。

### 4.1 按剩余帧数抽取（`remaining`）

用 $S$ 表示当前驻留的回合及各自尚未抽取的帧，回合 $e$ 还剩 $r_e$ 帧，总数为 $R=\sum_{e\in S}r_e$。默认策略 `remaining` 将区间 $[0,R)$ 按各回合的剩余帧数划分，均匀抽取一个整数，选中相应区间的回合，再从该回合的排列末尾取出一帧。给定已取出的帧，余下的排列仍视为均匀随机，故对任一剩余帧 $i$ 有（[episode_pool.py#L179](../../../lerobot/src/lerobot/streaming/episode_pool.py#L179)）：

$$
\Pr(e\mid S)=\frac{r_e}{R},\qquad
\Pr(i\mid e,S)=\frac1{r_e},\qquad
\Pr(i\mid S)=\frac1R.
$$

若工作进程的全部回合从一开始就能同时入池，`remaining` 等价于在整个分片内均匀无放回抽样。以仅含 A、B 两个回合的分片为例，A 有 8 帧，B 有 2 帧。两者同时驻留时，首帧来自 B 的概率为 $2/10=0.2$；若首帧确实来自 B，下一帧仍来自 B 的概率便降至 $1/9$。

若池中只有 1 个槽位，且 A、B 先入池的概率相同，首帧来自 B 的概率就升至 0.5。此时 B 中任意指定帧成为首帧的概率为 $1/2\times1/2=1/4$，A 中任意指定帧的概率则为 $1/2\times1/8=1/16$。可见，驻留帧之间等概率的规则仍然成立，但整个分片的排列已不再均匀。

### 4.2 按驻留回合轮转（`round_robin`）

轮转策略在每次轮转开始时复制并打乱当前驻留的回合编号，依次从每个回合取出一个未用锚点。中途新入池的回合从下一次轮转开始参与。仍设 A、B 分别剩 8 帧和 2 帧，两者均已驻留，且没有待入池的回合。前 4 个位置恰好完成两次轮转，短回合 B 的两帧此时均已取出（[episode_pool.py#L173](../../../lerobot/src/lerobot/streaming/episode_pool.py#L173)）。

| 策略 | 前 4 帧中来自 A 的数量 | 前 4 帧中来自 B 的数量 | 完整遍历分片 |
|---|---:|---:|---|
| `remaining` | 期望 $4\times8/10=3.2$ | 期望 $4\times2/10=0.8$ | A 有 8 帧，B 有 2 帧 |
| `round_robin` | 恰好 2 帧 | 恰好 2 帧 | A 有 8 帧，B 有 2 帧 |

> [!NOTE] 整轮精确覆盖不等于批次内独立同分布
> `ExactCoveragePool` 保证整轮边际覆盖次数为 1，但每步只能从当前驻留的少数回合抽样。槽位或字节预算偏小时，相邻批次易集中采自同一批回合，降低批内多样性；`round_robin` 还会令短回合在驻留初期集中耗尽，造成前后训练步的回合长度分布非平稳。预算紧张时小体积回合会优先插队入池，固定种子下调整预算也会改变锚点序列。

### 4.3 单轮覆盖与工作进程间的采样频率

```text
待入池回合 ← 按种子与轮次打乱的非空回合
轮转队列 ← 空
按槽位和字节预算补充驻留回合，为每个新回合打乱帧号
while 池中仍有驻留回合:
    if 策略为 remaining:
        e ← 按剩余帧数占比选择一个驻留回合
    else:  # round_robin
        if 轮转队列为空:
            轮转队列 ← 当前驻留回合编号的随机排列
        e ← 从轮转队列末尾取出一个回合编号
    从回合 e 的局部排列末尾移除一帧，输出回合编号与帧号
    if 回合 e 已耗尽:
        移出 e，按相同规则补充驻留回合
```

两种策略都保证单个工作进程完整遍历一次分片时，每帧恰好充当一次锚点。每个回合只入池一次，每次抽取都从局部排列中永久移除一帧，直至取完才移出该回合。将待入池的帧数与驻留回合的未用帧数相加，入池操作保持总数不变，每次抽取使总数减一。只要每个非空回合都能单独放入预算，池空时就能继续补入回合，直至总数降为零（[单轮覆盖](../../../lerobot/tests/datasets/test_exact_coverage_pool.py#L43)，[轮转顺序](../../../lerobot/tests/datasets/test_exact_coverage_pool.py#L168)）。

> [!NOTE] 不等长分片的重复采样
> 设置 `repeat=True` 时，各工作进程独立重复自己的分片。若两个进程各有 100 帧和 60 帧，每批 10 帧，交替取完 20 批后，两者各提供了 100 帧，第二个分片已有 40 个锚点重复出现。长期按相同频率取批，第二个分片中每帧的平均出现频率约为第一个的 $100/60$ 倍。按帧数均衡划分回合可减小这种差异，并发和恢复顺序见 [[architecture/data/streaming|流式训练]]。

## 5. 根据训练步数恢复采样位置

在 map-style 路径中，采样器由 `[seed, epoch]` 生成独立的轮次种子，各数据并行进程（rank）据此生成相同的完整排列。`__iter__` 返回当前轮的迭代器时就已推进内部轮次，并将下一轮的 `start_index` 清零。因此，正在运行的采样器状态无法直接给出训练循环已经用过多少帧，恢复时要从已完成的循环步数反推（[sampler.py#L142](../../../lerobot/src/lerobot/datasets/sampler.py#L142)）。

设每个 rank 的批大小为 $B$，数据并行规模为 $P$，已完成的训练循环步数为 $s$。在整批分片并补齐至各 rank 批数相同的条件下，先将 $N$ 个锚点按每批 $B$ 项分组，再将各批分配给 $P$ 个 rank。由此，`compute_sampler_state` 得到每轮每个 rank 的批数 $K$、从 0 开始的轮次 $\tau$ 与轮内排列偏移 $o$（[sampler.py#L162](../../../lerobot/src/lerobot/datasets/sampler.py#L162)）：

$$
K=\left\lceil\frac{\lceil N/B\rceil}{P}\right\rceil,\qquad
\tau=\left\lfloor\frac{s}{K}\right\rfloor,\qquad
o=\min\bigl((s\bmod K)BP,N\bigr).
$$

以 $N=23,B=4,P=2$ 为例，每轮每个 rank 有 $K=3$ 批。完成 5 步后，已经历一整轮和下一轮的两批，恢复位置为 `epoch=1, start_index=16`；完成第 6 步后则为 `epoch=2, start_index=0`。设第 $\tau$ 轮的排列为 $\pi_\tau$，恢复后先取 $u=\pi_\tau(o)$，再按第 2 节的映射查找全局帧号。

> [!NOTE] 末批补齐与采样器长度
> 上例每轮共有 $KBP=24$ 个样本位置，却只有 23 个可选锚点，补齐时会重复一项。恢复公式定位的是原始排列中的偏移，若要复现末批重复的具体样本，还需核对分片器从何处选取补齐项。即使从一轮中途恢复，`len(sampler)` 仍返回完整的 $N$。

训练循环每处理一个微批就将 $s$ 加一。设梯度累积步数为 $G$，一次完整的优化器更新名义上使用 $BPG$ 个样本，而每个循环步只消耗 $BP$ 个样本位置，因此从 $s$ 恢复时无需再乘 $G$。两条路径都要求数据版本和候选集合保持一致，批大小与数据并行规模优先采用 [[architecture/training/checkpoints|检查点]] 中的记录（[lerobot_train.py#L872](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L872)，[lerobot_train.py#L374](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L374)）。

| 训练路径 | 恢复位置 | 检查点记录的 $B$ 或 $P$ 与当前设置不同 |
|---|---|---|
| map-style | 由 $s$ 恢复全局排列的轮次与偏移 | 发出警告；各 rank 随后取得的具体样本可能改变 |
| 流式 | 每个 rank 从本地已消费的 $sB$ 个样本位置恢复 | 拒绝恢复 |

> [!NOTE] 步数恢复的三处常见误区
> 一是步号口径：$s$ 为微批步数而非优化器更新步数，启用梯度累积 $G$ 时误乘 $G$ 会跳过多余样本。二是取模偏差：轮末补齐使每轮名义容量 $KBP>N$，上例 $s=5$ 时已耗 40 个名额，直接算 $40\bmod23=17$ 比真实偏移 $o=16$ 多偏 1 项，跨多轮误差会累积。三是流式路径按 $sB$ 反推各 worker 的批轮转位置，改动 $B$ 或 $P$ 会拒绝恢复。

## 6. 消息配方路由与样本加权

### 6.1 从锚点到监督任务

采样器确定帧号后，消息配方再为该帧分配监督任务。以 `subtask_mem_vqa_speech` 为例，能生成有效视觉问答（VQA）的帧优先进入问答分支，其余帧才分给普通组件。两个问答组件的权重均为 0.075，仅在两个视角同时匹配时用于选择视角。因此，问答任务的占比取决于有效标注覆盖了哪些锚点，不能直接按两项权重之和 15% 计算（[subtask_mem_vqa_speech.yaml#L4](../../../lerobot/src/lerobot/configs/recipes/subtask_mem_vqa_speech.yaml#L4)）。

普通组件按声明顺序划分区间，区间长度与组件权重成正比。全局帧号决定落点，因而给定配方后，同一帧会重复选中同一组件。令 $v_i\in\{0,1\}$ 表示锚点 $i$ 是否命中有效问答，$g(i)$ 为普通组件的确定性选择函数。回退与过滤前，问答分支及普通分支 $k$ 的概率分别为（[language_render.py#L265](../../../lerobot/src/lerobot/datasets/language_render.py#L265)）：

$$
\Pr(\mathrm{VQA})=\sum_i p_i v_i,
\qquad
\Pr(\text{普通分支 }k)=\sum_i p_i(1-v_i)\,\mathbf1[g(i)=k].
$$

> [!NOTE] 渲染后的任务占比
> 小数据集的标注较稀疏时，按实际全局帧号统计分支频率更准确。若选中的组件无法生成消息，渲染处理器先尝试用任务文本提供低层动作监督；仍无法生成时便过滤该项。若整批都被过滤，处理器会报错。统计实际训练占比时，应按回退后的任务重新计数，以 `keep_indices` 保留的样本数为分母（[render_messages_processor.py#L174](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L174)，[[architecture/data/mixtures|配方与跨集划分]]）。

### 6.2 重采样与重要性加权

若希望各数据来源在训练目标中占指定比例，可以直接按目标分布 $q$ 重采样，也可以沿用原分布 $p$ 并调整已抽中样本的权重。假设目标分布中每个满足 $q_i>0$ 的锚点都有 $p_i>0$，且损失可逐样本分解。对 $p_i>0$ 的锚点取固定权重 $w_i=q_i/p_i$，两种方法的期望梯度相同：

$$
\mathbb E_{i\sim p}[w_i\nabla\ell_i]=\sum_i q_i\nabla\ell_i.
$$

设来源 A 有 9000 帧，来源 B 有 1000 帧。若目标是两个来源各占 50%，且各来源内部均匀，按帧均匀采样时 A 的权重应为 $0.5/0.9=5/9$，B 的权重为 $0.5/0.1=5$。加权后，每抽 10 帧，B 的期望出现次数仍为 1。从 10000 帧中均匀无放回抽取 10 帧，整批都来自 A 的概率为：

$$
\frac{\binom{9000}{10}}{\binom{10000}{10}}\approx0.3485.
$$

因此，约有 34.85% 的批次完全没有来自 B 的梯度，即使将 B 的权重提高到 5 也无法改变这一比例。若要求每批都包含某个来源或某种任务，应在组批时为其分配样本名额。若只需匹配目标分布下的期望梯度，则可以保留原有的采样方式，采用上述重要性加权。

> [!NOTE] 重要性加权对梯度方差与有效样本数的代价
> 期望梯度等价并不意味着方差等价。在上例中，权重均值 $\mathbb E[w]=1$，二阶矩 $\mathbb E[w^2]=0.9\times(5/9)^2+0.1\times5^2=25/9\approx2.78$，有效样本数占比仅 $(\mathbb E[w])^2/\mathbb E[w^2]=9/25=36\%$。命中 0 条或 2 条 B 样本时，10 帧批次的权重和在 $5.56$ 与 $14.44$ 间波动；来源比例越悬殊，重采样的方差优势越明显。

### 6.3 采样器与加权训练的接口

训练器通过 `make_sample_weighter` 创建加权器，保留采样概率 $p_i$。`uniform` 返回全 1 权重，`rabc` 依据进度增量赋权，不校正来源频率。后者要求指定 `score_name` 和 `signal_name`，按全局 `index` 查询评分，前瞻长度取解包后策略的 `policy.config.chunk_size`。推导与四帧示例见 [[algorithms/reward/weighting|RA-BC]]（[训练入口](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L754)，[权重工厂](../../../lerobot/src/lerobot/utils/sample_weighting.py#L120)）。

未配置 `sample_weighting` 时，训练器调用 `policy(batch)`。启用加权后，`update_policy` 改用 `policy(batch, reduction="none")`，损失与权重须为等长的一维向量，完整微批的形状均为 `[B]`。有效长度不等时，全 1 加权结果也可能与全批有效元素均值不同。比较 `uniform` 与 `rabc` 可单独考察进度权重的作用（[训练归约](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L237)，[[algorithms/foundations/objectives|训练目标与损失归约]]）。

> [!NOTE] 逐样本加权的接口与源码
>
> | 接口 | 约束与源码对应 |
> |---|---|
> | 评分读取 | 数值信号须声明 `greater_is_better=True`，允许稀疏记录和 NaN，拒绝无穷值（[信号校验](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L93)，[部分帧评分](../../../lerobot/src/lerobot/datasets/scores.py#L298)，[回合筛选与全局行号](../../../lerobot/src/lerobot/datasets/scores.py#L519)） |
> | 前瞻端点 | 以所在回合的最后一条评分记录为上限，区间内缺项不插值（[评分范围](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L135)，[端点查找](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L244)，[跨回合边界](../../../lerobot/tests/utils/test_sample_weighting.py#L368)） |
> | 进度权重 | 默认 $\kappa=0.01$、$\epsilon=10^{-6}$，缺失时原始权重为 1（[[algorithms/reward/sarm\|SARM]]，[论文式 (8)–(9)](https://arxiv.org/abs/2509.25358)，[加权器](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L48)，[全局统计](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L164)，[分段规则](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L280)） |
> | 批次与日志 | 整批缺少 `index` 时直接返回全 1；`mean_weight`、`num_zero_weight`、`num_full_weight` 均按缩放前的权重统计（[缺失帧号](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L202)，[批次统计](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L228)） |
> | 策略前向 | ACT 只接受 `batch`；π0.5 合并 RTC 干净前缀与尾部补齐掩码后，支持全批或逐样本归约（[ACT 接口](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L140)，[π0.5 归约](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L140)，[掩码合并](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1593)） |

## 7. 分布式微批的损失归约

进度加权器以当前数据集视图中评分行的原始权重均值为固定的缩放分母，并设下限 $\epsilon$。当均值未被下限截断时，缩放后的权重在这些评分行上的均值为 1。首尾裁剪、稀疏标注过滤或只取流式序列的前几批，都可能改变实际参与训练的样本构成，因此各 rank 上观察到的权重均值可能不同。

> [!NOTE] 为何采用全局固定缩放而非批内权重归一化
> 在分布式训练与梯度累积中，各 rank 先对本地微批求均值，再跨全部 $PG$ 个微批等权平均。若局部微批改除以本批权重和 $\sum w_i$，低权微批会被放大到与高权微批同等量级，破坏跨卡合并后的梯度等价性。采用全局固定缩放分母后，$w_i$ 与同批其他样本无关，这是下文分布式归约与全批统一求均值等价的前提（同时要求逐样本梯度无跨样本耦合）。

设第 $r$ 个 rank 在一次梯度累积的第 $h$ 个微批中保留了 $B_{rh}>0$ 个样本，记其帧号序列为 $\mathcal B_{rh}$，重复的帧按出现次数计。局部损失以该微批的样本数为分母，全部权重为 0 时该微批的损失为 0。每个 rank 累积 $G$ 个微批，将全部 $PG$ 个局部均值等权平均，一次完整更新对应的损失为：

$$
\mathcal L_{rh}=\frac{1}{B_{rh}}\sum_{i\in\mathcal B_{rh}}w_i\ell_i,\qquad
\mathcal L=\frac{1}{PG}\sum_{r=1}^{P}\sum_{h=1}^{G}\mathcal L_{rh}.
$$

若所有微批都保留 $B_{rh}=B$ 个样本，帧 $i$ 每出现一次，其损失系数就为 $w_i/(BPG)$。由于固定缩放使 $w_i$ 与同批其他样本无关，给定相同的逐样本梯度，分布式归约与合并全部 $BPG$ 个样本后统一求均值会得到相同的平均梯度。此时上式可化简为（[分布式参数更新对照](../../../lerobot/tests/scripts/test_distributed_sample_weighting.py#L130)）：

$$
\mathcal L=\frac{1}{BPG}\sum_{r=1}^{P}\sum_{h=1}^{G}
\sum_{i\in\mathcal B_{rh}} w_i\ell_i.
$$

> [!WARNING] 过滤后各 rank 的微批大小不同
> 假设两个 rank 各处理一个微批，语言渲染后分别保留 1 项和 3 项。等权平均两个局部均值时，第一组唯一一项加权损失的系数为 $1/2$，是第二组每项系数 $1/6$ 的 3 倍。若合并 4 项后统一平均，每项系数均为 $1/4$。排查这类差异时，应逐个 rank 记录渲染后每个微批的实际大小和权重均值。

## 8. 离线验证与闭环执行

离线验证先按任务留出完整回合，划分方法见 [[architecture/data/mixtures|训练与验证划分]]。在 map-style 路径中，验证加载器沿用训练时的首尾裁剪量，按顺序读取可选锚点。若配置 `max_eval_samples` 为正数 $M$ 且可访问底层帧表，则按 `task_index` 分组，设任务数为 $T$，每组从头选取至多 $\max(1,\lfloor M/T\rfloor)$ 行（[lerobot_train.py#L480](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L480)）。

> [!NOTE] 验证样本数与尾批权重
> 当 $M=2,T=3$ 时，三个任务各取一行，共得到 3 个样本；若某个任务帧数不足，其剩余名额也不会重新分配。验证循环调用默认的 `policy(eval_batch)`，先平均本地各批的损失标量，再跨 rank 求均值。因此，含 4 项的整批与仅含 1 项的尾批在本地平均值中权重相同（[lerobot_train.py#L903](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L903)）。

比较训练损失与 `eval_loss` 时，应同时核对留出集的任务构成、尾批大小、策略默认归约方式及训练时采用的样本权重。采样概率、消息路由频率与 RA-BC 权重通过学到的参数影响策略行为，实际执行效果还需结合 [[architecture/runtime/evaluation|环境评估]] 中的闭环轨迹判断。

部署时，策略根据实时观测和推理配置决定下发命令的节拍。以 ACT 为例，关闭时间集成时，策略将预测块的前 `n_action_steps` 步放入队列，每次调用取出下一条命令；开启时间集成后，每步都重新预测并融合。若实验只改动 `n_action_steps`，应先核对该参数是否也参与策略的窗口或裁剪计算，再决定是否重新统计训练锚点与目标动作的覆盖次数（[modeling_act.py#L113](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L113)）。
