# RA-BC：基于进度增量的行为克隆加权

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/reward/index|奖励卷]] · [[algorithms/training/index|下一卷：数据、优化与控制方法]]

RA-BC（Reward-Aligned Behavior Cloning，见 [SARM 论文](https://arxiv.org/abs/2509.25358)）利用离线进度评分，调整示范中各个动作块对行为克隆损失的贡献。按当前进度加权容易偏向接近完成的示范片段，RA-BC 则依据动作块起止观测之间的进度增量分配权重。在 LeRobot 0.7.2 中，训练器通过 `sample_weighting.type=rabc` 启用 `RABCWeights`，按全局帧号查询评分，为整个动作块计算一个标量权重。

## 1. 动作块的时间范围与端点查找

以整理布料的两段等长示范为例，第一段的进度从 20% 升至 40%，第二段在 90% 附近停顿后回落至 85%。按起点进度加权会赋予第二段更高的权重。若取两端的进度差，两段的增量分别为 $0.40-0.20=0.20$ 和 $0.85-0.90=-0.05$，因而可以区分任务后期的回退与早期的推进。

记动作块起点的全局帧号为 $i$，策略的预测长度 `chunk_size` 为 $H$。以 [[algorithms/vla/pi0|π₀]] 为例，目标动作相对起点的帧偏移为 $0,\ldots,H-1$，最后一步动作在第 $i+H-1$ 帧发出，执行后的观测对应第 $i+H$ 帧。因此，完整动作块的进度增量应从第 $i$ 帧算到第 $i+H$ 帧（[configuration_pi0.py#L178](../../../lerobot/src/lerobot/policies/pi0/configuration_pi0.py#L178)）。

设 $\phi_i$ 为第 $i$ 帧在所选信号列中的评分，$e_i$ 为该帧所属回合在评分表中出现的最大全局帧号。为避免跨回合比较，若预期终点 $i+H$ 超出该回合的评分范围，就将窗口缩短至最后一条评分记录。由此得到实际终点帧号 $j(i)$ 和窗口内的进度增量 $r_i$：

$$
j(i)=\min(i+H,e_i),\qquad r_i=\phi_{j(i)}-\phi_i.
$$

> [!NOTE] 终点为何取 $i+H$ 而非 $i+H-1$，以及回合末尾的截断效应
> 动作块含偏移 $0,\ldots,H-1$ 的 $H$ 步动作，末步在第 $i+H-1$ 帧发出、结果在第 $i+H$ 帧观测显现，取 $i+H-1$ 会漏计末步效果。$i+H>e_i$ 时截断至 $e_i$ 可避免跨回合比较，但末尾 $H$ 帧窗口逐帧缩短、末帧恒得 $r_i=0$，仍与满窗共用 $\mu,\sigma,\kappa$。

端点查找只需读取 `index`、`episode_index` 和所选信号列。回合索引表 `episode_lookup` 包含评分表中的所有帧，每个回合的左闭右开区间以最小帧号为起点、最大帧号加一为终点。进度表 `progress_lookup` 仅保存非 NaN 的评分，因此落在回合边界内的帧也可能缺少分数（[rabc.py#L107](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L107)，[rabc.py#L244](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L244)）。

| 回合内的评分记录（$H=3$） | 起点 $i$ | 终点 $j(i)$ | 增量与权重规则 |
|---|---:|---:|---|
| 完整覆盖 `[100,110)` | 108 | 109 | 取 $\phi_{109}-\phi_{108}$，保留较短的尾段 |
| 完整覆盖 `[100,110)` | 109 | 109 | 末帧与自身相减，$r_i=0$，按软权重计算 |
| 仅有 100、104、108 三条记录 | 100 | 103 | 103 在回合边界内但缺少记录，增量缺失 |
| 仅有 100、104、108 三条记录 | 108 | 108 | 评分表的末帧为 108，截断后 $r_i=0$ |
| 任一端点的评分为 NaN | 任意 | 按边界截断 | 增量缺失，使用缺失权重 |
| 整个回合均无评分记录 | 任意 | 无法确定 | 增量缺失，使用缺失权重 |

> [!NOTE] 评分的时间分辨率
> 若终点落在评分表内部的空缺处，查表时不会改用最近邻帧。若 [[algorithms/reward/sarm|SARM]] 或 [[algorithms/reward/topreward|TOPReward]] 在评分阶段已通过插值补齐各帧，查表时会直接使用插值结果。例如，每 10 帧实际评分一次且 $H=2$ 时，许多窗口的两个端点位于同一插值区间，增量主要反映该区间的插值斜率。

## 2. 从进度增量到原始权重

在默认配置下，进度回退的动作块权重为 0，进度增量超过阈值的动作块权重为 1。对于两者之间的样本，RA-BC 根据当前数据集视图中的增量分布计算软权重。因此，在增量普遍较小的示范中，少量推进也可能获得较高的权重。软权重与阈值规则对应 SARM 论文式 (8)–(9)（[rabc.py#L269](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L269)）。

| `sample_weighting` 下的参数 | 符号 | 默认值 | 作用 |
|---|---|---:|---|
| `kappa` | $\kappa$ | $0.01$ | 增量严格超过该阈值时，原始权重为 1 |
| `epsilon` | $\epsilon$ | $10^{-6}$ | 限制标准差与全局缩放分母的下界，并稳定软权重的除法 |
| `extra_params.fallback_weight` | $f$ | $1$ | 两端评分不足以计算增量时采用的原始权重 |

记 $S$ 为当前数据集视图中的全部评分行，包括信号值为 NaN 的行。训练开始时，逐行计算 $r_i$，去掉缺失的增量，得到序列 $D$，其中相同数值按出现次数计入统计。对非空的 $D$，先将均值的下界设为 0，再用原始增量的总体标准差确定尺度，得到软权重 $\tilde w_i$：

$$
\mu=\max(0,\operatorname{mean} D),\qquad
\sigma=\max(\epsilon,\operatorname{std}D),\qquad
\tilde w_i=\operatorname{clip}\!\left(
\frac{r_i-(\mu-2\sigma)}{4\sigma+\epsilon},0,1\right).
$$

软权重以 $\mu-2\sigma$ 为线性区间的起点，将该处的增量映射到 0。增量达到 $\mu+2\sigma$ 时，映射值为 $4\sigma/(4\sigma+\epsilon)$，在 $\sigma$ 远大于 $\epsilon$ 时接近 1。截断操作将结果限制在 $[0,1]$ 内。对非负阈值 $\kappa$，只有 $0\le r_i\le\kappa$ 的样本采用这一映射，原始权重为：

$$
w_i=
\begin{cases}
f & \text{缺少差值},\\
0 & r_i<0,\\
\tilde w_i & 0\le r_i\le\kappa,\\
1 & r_i>\kappa.
\end{cases}
$$

> [!NOTE] 负差分置零与零差分处的不连续性
> 行为克隆若对负增量取负权重，会转为对示范动作做梯度上升而易发散，故分段函数将 $r_i<0$ 硬置零。在 $r_i=0$ 处，只要 $\mu<2\sigma$，权重便从 $0$ 跳变至正值（如 $\mu=\sigma$ 时约 $0.25$），以保留停顿与截断末帧；而 $\mu=\max(0,\operatorname{mean} D)$ 使整体回退的数据集零增量权重也不超过 $0.5$。

将 $r_i=0$ 代入软权重公式，截断前的结果为 $(2\sigma-\mu)/(4\sigma+\epsilon)$。当 $\sigma$ 远大于 $\epsilon$ 时，零增量样本的权重主要取决于比值 $\mu/\sigma$：若 $\mu=0$，权重约为 0.5；若 $\mu\ge 2\sigma$，权重为 0。对于负增量样本，权重置零意味着该样本的梯度贡献为零，不会沿模仿梯度的反方向更新策略。

> [!WARNING] 阈值处的跳变与负阈值
> 当 $r_i=\kappa$ 时仍采用软权重，刚超过阈值时权重立即变为 1。若阈值处的软权重小于 1，权重便会发生跳变。若将 $\kappa$ 设为负数，条件 `deltas > kappa` 会使 $\kappa<r_i<0$ 的样本也获得权重 1，此时上述分段公式不再适用。

## 3. 全局缩放与批次损失

原始权重决定各个样本的相对贡献。如果大量动作块的权重为零，直接对加权损失取平均还会降低整批损失的尺度。LeRobot 在训练开始时用全部评分行的原始权重均值确定一个固定分母 $\bar w$，再将每个 $w_i$ 除以该分母得到训练权重 $a_i$。与计算 $\mu$ 和 $\sigma$ 时不同，增量缺失的评分行也以权重 $f$ 计入均值（[rabc.py#L164](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L164)）。

记当前批次为 $\mathcal B$，批大小为 $B=|\mathcal B|$，策略参数为 $\theta$，以第 $i$ 帧为起点的动作块损失为 $\ell_i(\theta)$。训练器将每个动作块的损失乘以相应的训练权重，再对批内全部样本取算术平均。当 $S$ 非空时，全局缩放与批次归约可写为：

$$
\bar w=\max\left(\epsilon,\frac{1}{|S|}\sum_{i\in S}w_i\right),
\qquad a_i=\frac{w_i}{\bar w},\qquad
\mathcal L_{\mathcal B}=\frac{1}{|\mathcal B|}\sum_{i\in\mathcal B}a_i\ell_i(\theta).
$$

当原始权重均值不低于 $\epsilon$ 时，训练权重在全部评分行上的均值为 1，单个批次的均值则随样本组成而变。由于离线评分与策略参数无关，对 $\theta$ 求导时可以把 $a_i$ 视为常数。因此，每个动作块的损失与梯度都按相同的比例缩放：

$$
\nabla_\theta\mathcal L_{\mathcal B}
=\frac{1}{|\mathcal B|}\sum_{i\in\mathcal B}a_i\nabla_\theta\ell_i(\theta).
$$

> [!NOTE] 全局缩放 $\bar w$ 与按批大小 $1/\lvert\mathcal B\rvert$ 归约的耦合
> 若省略 $\bar w$，大量样本置零时（如 75% 为 0、其余为 1，$\bar w=0.25$）期望梯度会缩至 $1/4$，改变与学习率及权重衰减的配合。除以固定 $\bar w$ 在全数据集上恢复 $\mathbb E[a_i]=1$，同时保留批次间质量差异；代价是 $\bar w$ 很小时高权样本被放大至 $1/\bar w$（上例为 $4$），推高单批方差。

同一样本分到另一个等大小的微批时，其梯度系数 $a_i/B$ 保持不变。给定各样本的梯度，只要每个微批或数据并行进程处理的样本数相同，对各自的加权梯度取平均就等价于合并样本后统一归约。若某个微批的权重全为零，该微批的加权损失和梯度贡献均为零，其他微批累积的梯度、优化器状态和权重衰减仍可能使参数发生变化。

> [!NOTE] 缺少有效增量与缺少评分行
> 当 $D$ 为空时，取 $\mu=0,\sigma=\epsilon$；若当前视图连一条评分行也没有，则直接取 $\bar w=1$。整个回合未评分时，该回合没有行参与 $\bar w$ 的计算，但训练中抽到的样本仍获得 $f/\bar w$ 的权重。例如，若 $\bar w=0.25$、$f=1$，这些样本的损失将放大至原来的 4 倍。

> [!WARNING] 整批缺少全局帧号
> 若预处理后的批次缺少 `index`，加权器无法按帧查询评分，会发出警告并直接返回全 1 向量，跳过全局缩放。因此，在上例中，有帧号但查不到评分的样本获得权重 4，整批缺少帧号时每个样本的权重均为 1（[rabc.py#L202](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L202)）。

## 4. 四帧回合的数值示例

设当前数据集视图仅含一个四帧回合，评分依次为 `[0.40, 0.44, 0.40, 0.40]`，取 $H=1$。四个起点对应的终点依次为 `[1, 2, 3, 3]`，进度增量为 `[0.04, −0.04, 0, 0]`。第 2 帧与第 3 帧的评分相同，最后一帧则因窗口截断与自身相减，两项零增量都计入总体标准差：

$$
\mu=0,\qquad
\sigma=\sqrt{\frac{0.04^2+(-0.04)^2+0^2+0^2}{4}}
=\sqrt{0.0008}\approx0.02828.
$$

取默认阈值 $\kappa=0.01$，第 0 帧的增量超过阈值，原始权重为 1；第 1 帧的增量为负，原始权重为 0。其余两帧的软权重均为 $2\sigma/(4\sigma+\epsilon)\approx0.5$，因而 $\bar w\approx(1+0+0.5+0.5)/4=0.5$。忽略 $\epsilon$ 引入的微小差异，各项计算如下：

| 起点 $i$ | 终点 $j(i)$ | 增量 $r_i$ | 原始权重 $w_i$ | 训练权重 $a_i$ | 假设样本损失 $\ell_i$ | 对分子的贡献 $a_i\ell_i$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 0.04 | 1 | 2 | 3 | 6 |
| 1 | 2 | −0.04 | 0 | 0 | 2 | 0 |
| 2 | 3 | 0 | 0.5 | 1 | 1 | 1 |
| 3 | 3 | 0 | 0.5 | 1 | 4 | 4 |

四帧全部入批时，普通逐样本平均损失为 $(3+2+1+4)/4=2.5$，加权损失约为 $(6+0+1+4)/4=11/4=2.75$。若一个微批只含第 0 帧，训练权重仍约为 2，损失约为 $2\times3/1=6$。若改用批内权重和作分母，结果就会变成 $2\times3/2=3$，因为单样本批次中任何非零权重都会被分母约去。

## 5. LeRobot 的训练接口与信号选择

训练器解包策略后读取 `chunk_size`，为单一数据集构造 RA-BC 加权器。评分表名和信号名必须同时指定。例如，选用 `folding` 表中的稀疏 SARM 进度时，设置 `sample_weighting.score_name=folding` 和 `sample_weighting.signal_name=sarm.sparse_progress`（[lerobot_train.py#L754](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L754)，[sample_weighting.py#L133](../../../lerobot/src/lerobot/utils/sample_weighting.py#L133)）。

所选信号必须在描述符中明确声明 `greater_is_better=True`，列类型须为整型或浮点型。NaN 表示缺失值，无穷值会使校验失败。由于加权依据是信号的变化量，选择信号时还需考察它在任务进行过程中能否持续反映进展（[rabc.py#L92](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L92)）。

| 信号 | 含义与适用范围 |
|---|---|
| `sarm.sparse_progress`、`robometer.progress`、`topreward.progress` | 可直接用两端的进度差衡量窗口内的净变化 |
| `sarm.dense_stage` | 阶段类别编号，方向属性为空，无法通过方向校验 |
| `robometer.success_probability` | 满足方向约束，但差值衡量成功置信度的变化；若置信度长期稳定，持续推进的动作块也可能得到接近零的增量 |

训练循环先对批次执行图像增强与预处理，再由 `update_policy` 计算权重和损失。加权器返回形状为 `[B]` 的权重向量，策略也须为每个动作块返回一个标量损失。两者的形状必须完全一致，`[B, 1]` 或 `[B, H]` 的损失张量均无法通过检查（[lerobot_train.py#L845](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L845)，[lerobot_train.py#L223](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L223)）。

```text
初始化：
    H ← 解包后策略配置中的 chunk_size
    读取 score_name 中的 signal_name，校验信号方向与数值
    按全局帧号建立索引表，确定各回合的评分边界
    计算所有评分行的增量，用有效增量估计 μ 和 σ
    计算所有评分行的原始权重，确定全局缩放分母
每个微批：
    batch ← 图像增强与预处理后的批次
    weights, stats ← 加权器.compute_batch_weights(batch)    # 按 batch["index"] 查两端评分
    losses, outputs ← policy(batch, reduction="none")
    检查 weights 与 losses 的形状均为 [B]
    loss ← mean(weights × losses)
    反向传播，按梯度累积和同步条件更新参数
```

π₀ 在 `uniform` 加权下先按各样本的有效时间步和动作维度求均值，关闭加权时则通过 `policy(batch)` 按全批有效元素求均值（[modeling_pi0.py#L1165](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1165)）。各样本有效长度不等时，归约分母的差异使全 1 权重也可能改变损失，详见 [[algorithms/foundations/objectives|训练目标与损失归约]]。

> [!WARNING] ACT 的逐样本损失接口
> 加权器可以从 ACT 的配置中读取 `chunk_size`，但 LeRobot 0.7.2 的 `ACTPolicy.forward` 只接收 `batch`，并已将 $L_1$ 重建项和 KL 项归约为标量。直接传入 `reduction="none"` 会因接口不接受该参数而失败（[modeling_act.py#L140](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L140)）。

## 6. 权重诊断与时间窗口选择

解释训练日志时，应区分当前批次的原始权重与整个数据集视图的统计量。例如，四帧示例中第 0 帧的训练权重约为 2，但它在 `num_full_weight` 中仍计作一个原始权重为 1 的样本。默认缺失权重也为 1，因此该计数还可能包含缺少有效增量的样本。

| 统计范围 | 接口与指标 | 含义 |
|---|---|---|
| 当前批次 | `compute_batch_weights` 返回 `mean_weight`、`num_zero_weight`、`num_full_weight` | 全局缩放前的权重均值、零权重数和权重为 1 的样本数（[rabc.py#L227](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L227)） |
| 数据集视图 | `get_stats()` 返回 `delta_mean`、`delta_std`、`dataset_mean_weight` | 分别对应 $\mu$、$\sigma$ 与 $\bar w$；训练器记录时添加 `sample_weighting/` 前缀，如 `sample_weighting/delta_mean`（[lerobot_train.py#L893](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L893)） |
| 留出集 | `eval_loss` | 直接调用普通前向 `policy(eval_batch)`，按批次汇总，归约方式与加权训练目标不同（[lerobot_train.py#L904](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L904)） |

> [!NOTE] 训练与验证损失不可直接对比，以及权重计数的口径差异
> 训练 `loss` 同时引入样本权重 $a_i$ 与逐样本归约，而 `eval_loss` 调用未加权的默认前向（对 π₀ 为有效元素平均），两者分母口径不同，不可直接比较绝对值。此外，`num_full_weight` 统计缩放前 $w_i=1$ 的样本，会混入缺失增量（默认 $f=1$），排查保留率应结合 `dataset_mean_weight` 与 `num_zero_weight`。

进度增量的时间跨度由预测长度 `chunk_size` 和数据帧率共同决定。以每秒 25 帧、$H=50$ 为例，一个完整窗口反映约 2 秒内的净变化。部署参数 `n_action_steps` 只决定每次预测后执行多少步。更换数据帧率时，即使沿用相同的 $H$，窗口覆盖的实际时长也会改变。

为重新抓取而暂时移开物体时，短窗口可能只覆盖进度下降的阶段，使纠正动作的权重为零；延长窗口则可能观察到后续恢复。窗口过长时，停顿与随后的成功动作又可能共享权重 1。选择 $H$ 时，应结合策略预测范围、帧率和奖励模型的实际时间分辨率，抽查负增量样本中回退、避障和重新抓取各占多少，再决定是否将负增量样本的权重置零。

RA-BC 在示范样本入批后调整损失，权重为零的样本也会占用一个批次名额。各样本被抽中的频率仍由采样过程决定（详见 [[algorithms/training/sampling|数据采样]]）。由于训练权重来自固定示范的离线评分，部署时可直接根据观测运行训练好的策略，无需为各个候选动作查询奖励模型。

> [!NOTE] 旧版进度文件的迁移
> 迁移旧训练配置时会移除 `progress_path`、`head_mode` 等字段。历史进度文件需按回合和帧排序，核对全局索引并补齐信号描述，再写入命名评分表（[train.py#L95](../../../lerobot/src/lerobot/configs/train.py#L95)，[convert_rabc_progress_to_scores.py#L122](../../../lerobot/examples/dataset/convert_rabc_progress_to_scores.py#L122)）。评分表的发布、合并及追加回合时的处理规则见 [[architecture/training/rewards|奖励模型与评分表]]。
