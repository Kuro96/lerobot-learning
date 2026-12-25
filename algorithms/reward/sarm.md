# SARM：阶段感知奖励建模与跨回合进度对齐

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/reward/index|奖励卷]] · [[algorithms/reward/topreward|下一章：TOPReward]]

SARM（Stage-Aware Reward Modeling，[Chen 等](https://arxiv.org/abs/2509.25358)）根据图像、任务指令和机器人状态估计长时序操作的完成进度 $\phi$。在多阶段模式下，模型先识别当前阶段，再按各回合共享的时长比例将阶段内进度换算为总进度，使执行速度不同的示范在阶段边界处对齐。LeRobot 0.7.2 中，`SARMRewardModel` 通过 `forward` 训练，通过 `predict_progress` 逐帧预测进度。

## 1. 输入输出与数据契约

### 1.1 阶段标签与总进度

将当前帧号除以回合总帧数，相当于用经过的时间比例近似任务进度。以叠衣为例，整理衣角和最后对折的耗时差异会使两次示范在刚折完左袖时得到不同的分数。设一个回合含 $N$ 帧，任务划分为 $K$ 个阶段，按全局顺序从 0 开始编号。记 $t$ 为回合内的局部帧号，阶段 $k$ 覆盖闭区间 $[s_k,e_k]$。当 $e_k>s_k$ 时，阶段内进度 $\tau_t$ 与组合标签 $y_t$ 为：

$$
\tau_t=\operatorname{clip}\!\left(\frac{t-s_k}{e_k-s_k},0,1\right),
\qquad y_t=k+\tau_t.
$$

> [!NOTE] 阶段内归一化为何能避免快慢示范失真
> 若用全局时间比 $t/(N-1)$ 作进度标签，同一里程碑在快慢示范中会对应不同数值（如下表第一阶段终点在两回合分别为 $0.20$ 与 $0.40$），使相同视觉状态收到冲突的回归目标。按阶段独立归一化后，每段起止在各回合中均锚定于 $\tau=0$ 与 $\tau=1$，消除了阶段间耗时差异导致的语义错位。

组合标签用一个浮点数同时表示分类和回归目标。当 $0\leq\tau_t<1$ 时，整数部分给出阶段编号，小数部分给出阶段内进度。将其换算为总进度时，每个阶段占据的区间长度由该阶段在数据集中的平均时长比例 $\bar\alpha_k$ 决定。设每个阶段在全部 $E$ 个回合中各出现一次，$d_{ek}$ 为回合 $e$ 中阶段 $k$ 的时长，则先在回合内计算比例，再跨回合求均值：

$$
\bar\alpha_k=\frac1E\sum_{e=1}^E\frac{d_{ek}}{\sum_jd_{ej}},\qquad
b_0=0,\quad b_{k+1}=b_k+\bar\alpha_k,\quad
\phi_t=b_k+(b_{k+1}-b_k)\tau_t.
$$

> [!NOTE] 跨回合平均比例如何将局部进度映回全局尺度
> $\bar\alpha_k$ 先在回合内归一化再跨回合求均，可避免长回合主导断点：下表两回合的逐回合均值为 $(0.3,0.4,0.3)$，直接汇总原始时长则偏向第 2 回合，得 $(0.333,0.367,0.300)$。由共享断点 $\phi_t=b_k+\bar\alpha_k\tau_t$ 映射总进度，各阶段按典型耗时分配全局跨度而非按 $1/K$ 均分，既对齐边界又保持各阶段进度增量尺度一致。

断点 $b_k$ 表示进入阶段 $k$ 时已完成的任务比例。各回合共用同一组断点，因此只要阶段编号和阶段内进度相同，映射得到的总进度就相同。以包含三个阶段的两次示范为例，下表比较第二阶段中点在各自回合中所处的相对时刻（论文式 (2) 的实现说明见 [sarm.mdx#L31](../../../lerobot/docs/source/sarm.mdx#L31)）。

| 回合 | 各阶段时长（秒） | 回合内时长比例 | 第二阶段中点的相对时刻 |
|---|---|---|---|
| 1 | $(2,5,3)$ | $(0.2,0.5,0.3)$ | $(2+5/2)/10=0.45$ |
| 2 | $(8,6,6)$ | $(0.4,0.3,0.3)$ | $(8+6/2)/20=0.55$ |

两回合的平均时长比例为 $(0.3,0.4,0.3)$，第二阶段对应区间 $[0.3,0.7]$。在该阶段中点，两次示范均有 $k=1$、$\tau=0.5$，因此 $y=1.5$、$\phi=0.3+0.4\times0.5=0.5$。共享断点消除了阶段间耗时比例不同造成的偏差，但阶段内的标签仍随时间线性增长。若机器人先停顿很久再快速折叠，停顿期间的进度标签也会持续增加。

> [!NOTE] 缺席阶段与同名阶段的时长统计
> 标注工具按名称汇总时长比例，仅对该阶段实际出现的回合求均值，再将各阶段的均值归一化。缺席的阶段不以零计入平均值。同一回合内若有多个同名阶段，后一次时长会覆盖前一次，分母却仍包含各段时长。因此，左、右臂分别执行的“折叠”应在词表中分开命名（[subtask_annotation.py#L118](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L118)，标注文件的存储方式见 [[architecture/data/annotations|两条标注路径]]）。

### 1.2 标注模式与阶段词表

训练时，`annotation_mode` 决定稀疏头与稠密头各自使用的阶段划分。配置初始化时可自动生成覆盖整个回合的 `task` 阶段；对于需要标注的分支，模型按比例表中 JSON 键的顺序为阶段编号，键的数量决定分类输出维度。离线评分时，`head_mode` 再从已训练的分支中选择输出（[configuration_sarm.py#L143](../../../lerobot/src/lerobot/rewards/sarm/configuration_sarm.py#L143)，[modeling_sarm.py#L449](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L449)）。

| `annotation_mode` | 稀疏头（`sparse`） | 稠密头（`dense`） | 监督来源 |
|---|---|---|---|
| `single_stage`（默认） | 单一 `task` 阶段 | 停用 | 由局部帧号计算 $t/\max(N-1,1)$，组合标签在末端封顶 |
| `dense_only` | 同上 | 细分动作 | 稠密头使用 `meta/temporal_proportions_dense.json` 及对应的回合标注 |
| `dual` | 粗粒度阶段 | 细分动作 | `meta/` 下的 `temporal_proportions_sparse.json`、`temporal_proportions_dense.json` 及两组回合标注 |

每组回合标注由阶段名称 `subtask_names`、起始帧 `subtask_start_frames` 和结束帧 `subtask_end_frames` 三列组成。处理器优先读取带 `sparse_` 或 `dense_` 前缀的列，缺列时逐列尝试无前缀的旧名称。一个回合的三列均须为非空且等长的序列，才能逐段匹配名称与时间区间（[processor_sarm.py#L134](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L134)）。

> [!WARNING] 缺失标注与零进度
> 若某个多阶段头没有任何可用的回合标注，校验会报错；若仅部分回合缺失，处理器会发出警告，并为无法读取标注的回合生成全零目标。零值与第一阶段起点的标签相同，仍会参与分类和回归损失的计算（[processor_sarm.py#L255](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L255)）。

### 1.3 观测窗口与特征编码

每个样本以待评分帧为中心，按固定间隔从两侧共采集 $n$ 个观测，再在序列末尾预留 $R$ 个位置，供训练时追加按时间倒序排列的历史帧。记批大小为 $B$，窗口长度为 $T=1+n+R$。按默认配置，前 $1+n=9$ 个时间步包括中心帧及其前后各 4 帧，末尾另有 4 个回退位置，故 $T=13$（[configuration_sarm.py#L67](../../../lerobot/src/lerobot/rewards/sarm/configuration_sarm.py#L67)）。

| `SARMConfig` 参数 | 默认值 | 作用 |
|---|---|---|
| `n_obs_steps` | $n=8$ | 中心帧两侧的观测步数之和 |
| `frame_gap` | $g=30$ 帧 | 相邻观测的采样间隔；30 Hz 下每侧覆盖 4 秒 |
| `max_rewind_steps` | $R=4$ | 每个样本最多追加的回退步数 |
| `rewind_probability` | 0.8 | 训练时整批启用回退增强的概率 |
| `language_perturbation_probability` | 0.2 | 训练时整批替换任务指令的概率 |
| `clip_batch_size` | 64 | CLIP 每次编码的最大图像数 |

> [!NOTE] 回退增强与语言扰动的抗捷径作用
> 示范轨迹默认单调推进，若训练窗口全为正序帧，模型容易退化为按帧位置或正向光流计数，导致真机任务倒退或失败时进度仍单调递增；在末尾追加倒序历史帧可迫使网络依据视觉状态识别进度回落。同理，语言扰动将无关指令与全零目标配对，防止模型忽略文本条件而对任意操作视频输出高进度。

数据集工厂将帧偏移除以帧率，得到各观测字段的时间偏移。读取器据此逐项查帧，越过回合边界时复制最近的端点帧。处理器用必需的 `index` 和 `episode_index` 确定中心帧的全局编号与所属回合，将普通观测的帧号截断到回合内，再减去回合起始帧号，得到匹配阶段标注所需的局部帧号（[factory.py#L73](../../../lerobot/src/lerobot/datasets/factory.py#L73)，[dataset_reader.py#L303](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L303)，[utils.py#L152](../../../lerobot/src/lerobot/datasets/utils.py#L152)，[sarm_utils.py#L122](../../../lerobot/src/lerobot/rewards/sarm/sarm_utils.py#L122)）。

预处理先补充批维度、重命名观测字段，并用训练集的均值和标准差归一化状态。随后，`SARMEncodingProcessorStep` 为整批样本决定是否启用回退增强。启用时，处理器为每个样本 $b$ 单独抽取回退步数 $r_b$，其上限取决于窗口最早观测之前可用的历史长度。历史不足或关闭增强时，$r_b=0$（[processor_sarm.py#L621](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L621)，[processor_sarm.py#L318](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L318)）。

| 编码后的字段 | 默认形状 | 生成方式 |
|---|---|---|
| `lengths` | $[B]$ | 样本 $b$ 的有效长度为 $1+n+r_b$，默认即 `lengths[b] = 9 + r_b` |
| `video_features` | $[B,T,512]$ | 超出有效长度的图像先置零，再将 $BT$ 张图像分批送入 CLIP，在无梯度模式下编码并恢复时间维度（[processor_sarm.py#L505](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L505)） |
| `text_features` | $[B,512]$ | CLIP 编码一条任务指令，将文本特征扩展至整批（[processor_sarm.py#L573](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L573)） |
| `state_features` | $[B,T,32]$ | 超出有效长度的状态置零，最后一维补零或截断至 32 维 |
| `sparse_targets`、`dense_targets` | 每个启用的头各为 $[B,T]$ | 按各自的阶段词表计算组合标签，未启用的回退位置保留零值 |

> [!WARNING] 同一批次的任务指令
> 当输入为任务列表时，文本分支只取第一条指令。若同一批次包含多种任务，其余窗口也会配上第一条指令，因此应按任务分批。训练时的语言扰动同样作用于整批：处理器以 0.2 的概率用随机动词和词组替换原指令，同时将稀疏头与稠密头的目标清零（[processor_sarm.py#L368](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L368)）。

## 2. 模型结构与信息流

阶段分类与阶段内回归分别由两个独立的 Transformer 完成。`StageTransformer` 根据图像、指令和状态估计阶段分布，`SubtaskTransformer` 在相同观测的基础上加入阶段条件，预测该阶段已完成的比例。稀疏头与稠密头表示两种标注粒度，在每个网络内部共享主干，各自使用独立的输出层（[modeling_sarm.py#L409](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L409)）。

LeRobot 的 SARM 实现采用单相机输入。两个网络分别将图像、文本和状态投影到相同的隐藏维度 $D$，将文本特征沿时间维广播，并在首帧图像特征上叠加一个可学习向量。阶段内回归网络还将阶段独热向量作为第四路输入。以含 $K$ 个阶段的分支为例，两条计算路径的张量形状如下（[modeling_sarm.py#L150](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L150)，[modeling_sarm.py#L306](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L306)）。

| 计算步骤 | 阶段分类 | 阶段内回归 |
|---|---|---|
| 默认网络配置 | $D=768$，8 层，每层 12 个注意力头 | $D=768$，8 层，每层 12 个注意力头 |
| 阶段条件 | 由观测推断阶段 | 独热向量 $[B,1,T,K]$ 的最后一维补零或截断至 $D$ |
| 沿模态轴拼接 | $[B,3,T,D]$ | $[B,4,T,D]$ |
| 展平后计算自注意力 | $[B,3T,D]$，默认 39 个 token | $[B,4T,D]$，默认 52 个 token |
| 按时间步重组并融合 | $[B,T,3D]\rightarrow[B,T,D]$ | $[B,T,4D]\rightarrow[B,T,D]$ |
| 分支输出 | 分类 logits，形状为 $[B,T,K]$ | 经 sigmoid 得到 $\hat\tau$，形状为 $[B,T]$ |

> [!NOTE] 因果掩码与观测时间
> 上三角掩码按展平后的 token 顺序限制注意力。单相机下，整段图像排在整段语言之前，随后是状态，回归网络还会追加阶段条件。因此，中心时刻的语言 token 可以读取时间上晚于中心帧的图像。按时间步融合后，这些信息也会进入中心帧的预测。实时控制时尚未采集到这些未来帧，无法直接构造相同的离线窗口。

## 3. 训练目标与损失归约

阶段分类以组合标签的整数部分为目标，阶段内回归以小数部分为目标。为使回归网络在训练时也能接触到分类误差，每次前向计算时，各分支分别为整批样本抽取一次随机数，以 75% 的概率采用真实阶段，以 25% 的概率采用当前分类结果的 `argmax`。离散选择使回归误差的梯度无法经阶段条件传回分类 logits（[modeling_sarm.py#L787](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L787)）。

记参与计算的标注粒度集合为 $\mathcal H$，粒度 $h$ 对应 $K_h$ 个类别。对于样本 $b$ 中的帧 $t$，$k^h_{bt}$ 为真实阶段编号，$q^h_{bt,k^h_{bt}}$ 为模型分配给该类别的概率。各分支分别计算阶段分类的交叉熵与阶段内进度的均方误差，再对分支求和，得到训练目标：

$$
\mathcal L=\sum_{h\in\mathcal H}\frac1{BT}
\sum_{b,t}\left[-\log q^h_{bt,k^h_{bt}}+
(\hat\tau^h_{bt}-\tau^h_{bt})^2\right].
$$

> [!NOTE] 混合阶段条件与离散梯度阻断的设计考量
> 训练时若始终向回归网络输入真实阶段 $k$，会产生暴露偏差：在线推理中阶段号来自 `StageTransformer` 的预测，边界处的分类误差会让从未见过错配条件的回归头输出异常值。以 $75\%$ 真实阶段与 $25\%$ 预测 `argmax` 混合训练可在稳定收敛的同时提升抗错配鲁棒性；而离散选择阻断回归梯度回传，使阶段分类头仅受交叉熵校准，避免被阶段内回归噪声干扰。

```text
对 sparse 分支以及启用且有目标的 dense 分支分别执行：
    y ← 当前分支的组合标签；K ← 当前分支的阶段数
    k ← clamp(floor(y), 0, K−1)；τ ← y mod 1
    z ← 阶段网络(图像, 任务, 状态, lengths, 分支)
    c ← 整批以 0.75 概率取 k，否则取 argmax(z)
    τ̂ ← 阶段内网络(图像, 任务, 状态, lengths, one_hot(c), 分支)
    累加 mean(交叉熵(z,k)) + mean((τ̂−τ)²)
返回总损失和各分支的分类、回归损失
```

训练前向始终要求提供稀疏目标；在 `dense_only` 和 `dual` 模式下，只有批次实际包含 `dense_targets` 时才会累加稠密分支的损失。单阶段分类只有一个类别，交叉熵恒为零。因此，比较不同标注模式的训练曲线时，应分别考察各分支的分类和回归误差（[modeling_sarm.py#L870](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L870)）。

| 训练配置 | 默认值 | LeRobot 0.7.2 中的作用 |
|---|---|---|
| 优化器与峰值学习率 | AdamW，$5\times10^{-5}$ | 同时优化两个 Transformer |
| 学习率调度 | 预热 500 步，随后余弦衰减 | 预热结束后从峰值学习率开始衰减（[configuration_sarm.py#L204](../../../lerobot/src/lerobot/rewards/sarm/configuration_sarm.py#L204)） |
| `stage_loss_weight` | 1.0 | 配置声明了该参数，当前训练前向直接将分类与回归损失相加，未使用该权重（[configuration_sarm.py#L87](../../../lerobot/src/lerobot/rewards/sarm/configuration_sarm.py#L87)） |

> [!WARNING] 注意力掩码与损失分母
> 两个网络都将 `lengths` 扩展为各模态的注意力键填充掩码，交叉熵与均方误差却都按全部 $BT$ 个时间步取均值。以默认窗口为例，未启用回退的样本只有 9 个有效观测，但其余 4 个预留位置仍以零目标参与归约，每条样本共贡献 13 项误差（[modeling_sarm.py#L807](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L807)）。

## 4. 进度推理与离线评分

推理时，`predict_progress` 逐帧选择概率最大的阶段 $\hat k$，将其独热向量传入回归网络得到 $\hat\tau$，再按相应粒度的断点将 $\hat k+\hat\tau$ 分段映射到 $[0,1]$。分类错误会同时改变回归网络的输入条件和总进度所处的区间，因此分析进度突变时，应同时查看该帧的阶段分布（[modeling_sarm.py#L591](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L591)，[sarm_utils.py#L312](../../../lerobot/src/lerobot/rewards/sarm/sarm_utils.py#L312)）。

| 返回字段 | 形状 | 含义 |
|---|---|---|
| `progress` | $[B,T]$ | 按共享断点换算的总进度 |
| `stage_probabilities` | $[B,T,K]$ | 每帧在全部阶段上的概率分布 |
| `stage_confidence` | $[B,T]$ | 每帧的最大阶段概率 |
| `valid_mask` | $[B,T]$ | 由 `lengths` 生成的有效帧标志，读取预测时据此排除填充帧 |

> [!NOTE] 阶段误判为何引起总进度跳变并波及下游加权
> 沿用第 1.1 节断点 $(0,0.3,0.7,1.0)$：边界处 $(0,0.95)$ 判为 $(1,0.05)$ 时，$\phi$ 仅由 $0.285$ 变至 $0.320$；中段 $(0,0.5)$ 误判为 $(1,0.5)$ 则令 $\phi$ 从 $0.150$ 跃至 $0.500$（$+0.350$）。下游 RA-BC 按 $\Delta\phi$ 加权，单帧抖动会注入虚假奖励尖峰，排查时须联查 `stage_probabilities`。

阶段置信度衡量模型对阶段归属的确定性。单阶段模型即使面对完全失败的操作，唯一类别的概率也恒为 1。若需要直接判断任务是否成功，可对比阅读 [[algorithms/reward/robometer|RoboMeter 的独立成功头]]。SARM 论文同时提出的 Reward-Aligned Behavior Cloning（[[algorithms/reward/weighting|RA-BC]]）则利用两个时刻的进度差调整策略损失中示范样本的权重。

标准离线评分器 `SARMFrameScorer` 从检查点载入训练时的状态归一化统计量，将模型和预处理步骤切换到评估模式，并按 `stride` 选取查询帧。默认步长为 1，即逐帧评分。每个查询帧对应一个独立的观测窗口，评分器从窗口的预测序列中提取中心帧的进度和阶段（[scoring_sarm.py#L111](../../../lerobot/src/lerobot/rewards/sarm/scoring_sarm.py#L111)，[scoring_sarm.py#L160](../../../lerobot/src/lerobot/rewards/sarm/scoring_sarm.py#L160)）。

```text
查询帧 ← 从 0 开始，每隔 stride 帧取一帧；若未覆盖末帧，追加 N−1
对每批查询帧：
    构造以各查询帧为中心的窗口，在回合边界复制端点帧
    编码图像、任务指令与状态，得到特征和有效长度
    对 head_mode 选定的每个输出头 h：
        预测 ← predict_progress(特征与有效长度, head_mode=h)
        进度[h, 本批查询帧] ← 预测.progress[:, n // 2]
        若有多阶段词表：
            阶段号[h, 本批查询帧] ← 沿类别维取 argmax(预测.stage_probabilities[:, n // 2, :])
若查询帧未覆盖整个回合：
    在有限的进度值之间做线性插值；阶段号沿用最近一次查询的结果
返回各输出头的逐帧进度及可用的阶段号
```

> [!NOTE] 手动推理的输入与模式
> 直接传入编码后的特征时，模型可为缺失的状态补零；从原始观测开始处理时，编码步骤会将配置指定的状态列转换为张量，输入中须提供该列。回退增强与语言扰动由编码步骤自身的训练标志控制，手动推理时还需将该步骤切换到评估模式（[processor_sarm.py#L347](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L347)，[processor_sarm.py#L492](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L492)）。

## 5. 实现细节与时间对齐

### 5.1 阶段边界处的分类目标

阶段匹配按标注顺序查找第一个包含当前帧的闭区间。首段开始前的目标为 0，末段结束后取最后一个阶段的 $\tau=0.999$。若帧落在两段之间的空隙，沿用上一阶段的终点 $\tau=1$；零时长阶段也返回 $\tau=1$。若全局词表中没有匹配区间的阶段名称，阶段编号回退到第 0 类（[sarm_utils.py#L53](../../../lerobot/src/lerobot/rewards/sarm/sarm_utils.py#L53)，[sarm_utils.py#L203](../../../lerobot/src/lerobot/rewards/sarm/sarm_utils.py#L203)）。

对于非末阶段，终点标签 $k+1.0$ 经 `floor` 和取余运算后，分类目标变为 $k+1$，回归目标变为 0。由于上一阶段的终点与下一阶段的起点都映射到 $b_{k+1}$，总进度在断点处连续，分类目标却已切换。为避免最后一帧产生超出词表的第 $K$ 类，末段的组合标签封顶为 $K-1+0.999$。

### 5.2 回退增强的观测帧与目标帧

对称采样在中心帧两侧各取 $\lfloor n/2\rfloor$ 个观测，而处理器按 $1+n$ 计算普通观测数。为使两者一致，$n$ 应取偶数。设回合起始帧为 0，中心帧为 300，结束帧晚于 420。采用默认间隔并启用全部 4 步回退时，观测与标签分别对应下表中的帧号（[configuration_sarm.py#L244](../../../lerobot/src/lerobot/rewards/sarm/configuration_sarm.py#L244)）。

| 窗口下标 | 图像与状态的采样帧号 | 计算目标所用的帧号 |
|---|---|---|
| 0…8 | 180、210、240、270、300、330、360、390、420 | 180、210、240、270、300、330、360、390、420 |
| 9…12 | 270、240、210、180 | 150、120、90、60 |

第 $i$ 个回退位置的观测从中心帧向前偏移 $ig$，标签却从窗口最早的观测帧向前偏移 $ig$。处理器只按后一组索引构造目标，有效长度内的图像和状态仍保留数据集的采样值。因此，表中每个回退位置的观测都比对应标签晚 $300-180=120$ 帧（[configuration_sarm.py#L259](../../../lerobot/src/lerobot/rewards/sarm/configuration_sarm.py#L259)，[sarm_utils.py#L171](../../../lerobot/src/lerobot/rewards/sarm/sarm_utils.py#L171)，[processor_sarm.py#L466](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L466)）。

> [!NOTE] 回退增强的对照实验
> 评估回退增强时，可先逐项比较图像与目标的帧号，再保持窗口长度和采样间隔不变，将 `rewind_probability` 从 0.8 调至 0。此时 4 个回退位置仍然保留，其目标全部为零，损失归约的分母仍为 $BT$。

### 5.3 评分下标与缺失值

标准评分器取中心下标 $\lfloor n/2\rfloor$，默认值为 4；旧接口 `calculate_rewards` 在未指定 `frame_index` 时默认取下标 $n=8$。在上例中，两者分别读取第 300 帧和第 420 帧的预测。若将旧接口的结果写入第 300 帧，按 30 Hz 换算，记录的时间就比该预测对应的图像时间早 4 秒（[modeling_sarm.py#L704](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L704)）。

> [!WARNING] 输出头选择与批次评分失败
> 对单阶段检查点，标准评分器始终选用稀疏头，直接调用 `predict_progress(..., head_mode="dense")` 则会报错。若批次评分出错，评分器会记录异常，未得到预测的查询帧保留缺失值。间隔采样时，进度插值可能跨过整个失败批次（[scoring_sarm.py#L186](../../../lerobot/src/lerobot/rewards/sarm/scoring_sarm.py#L186)）。

在将 `sarm.sparse_progress` 或 `sarm.dense_progress` 用于策略训练前，应将评分失败的批次、阶段切换帧与进度插值区间对应起来。若两次查询之间发生阶段切换，区间内的进度可以随插值逐帧变化，阶段号却会保持到下次查询。检查进度差时，应区分模型直接预测的帧和插值得到的帧（详见 [[architecture/training/rewards|分数写入与读取]]）。
