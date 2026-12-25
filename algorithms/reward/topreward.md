# TOPReward：基于肯定答案对数概率的任务进度估计

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/reward/index|奖励卷]] · [[algorithms/reward/robometer|下一章：RoboMeter]]

TOPReward（[Chen 等](https://arxiv.org/abs/2602.19313)）是一种零样本奖励模型，利用预训练视觉语言模型（VLM）从操作视频和任务指令估计进度。它以肯定答案 `True` 的条件对数概率衡量视频前缀对“任务已完成”这一判断的支持程度，无需标注成功帧或任务阶段。LeRobot 0.7.2 中，`TOPRewardModel.compute_log_probability` 返回原始分数，`TOPRewardFrameScorer` 将其转换为回合内的逐帧进度。

## 1. 输入输出与数据契约

记批大小为 $B$，每段视频的帧数为 $T$，图像的通道数、高度和宽度分别为 $C,H,W$。单帧图像批次的形状为 $[B,C,H,W]$，视频批次的形状为 $[B,T,C,H,W]$。四维输入的第一维始终表示批大小，因此单条视频应显式保留 $B=1$；若直接传入 $[T,C,H,W]$，编码器会将其视为 $T$ 个独立的单帧样本（[processor_topreward.py#L70](../../../lerobot/src/lerobot/rewards/topreward/processor_topreward.py#L70)）。

每段视频对应一条任务指令。编码器从 `complementary_data` 读取任务文本，可将一条指令广播到整个批次，也可逐样本接收 $B$ 条指令。模型为每个样本返回一个标量，离线评分器则按回合组织这些分数。两种调用方式共用以下配置（[configuration_topreward.py#L95](../../../lerobot/src/lerobot/rewards/topreward/configuration_topreward.py#L95)）：

| 参数 | 默认值 | 含义与约束 |
|---|---|---|
| `image_key` | `observation.images.top` | 提供视频帧的相机字段 |
| `task_key` | `task` | 任务指令字段 |
| `default_task` | `None` | 任务指令缺失时使用的备用文本 |
| `vlm_name` | `Qwen/Qwen3-VL-8B-Instruct` | 预训练视觉语言模型的权重标识 |
| `max_frames` | `16` | 普通预处理至多保留末 16 帧；标准离线评分器设为 `None` |
| `fps` | `2.0` | 视频元数据中的帧率，须为正数 |
| `add_chat_template` | `False` | 控制判断题与肯定答案在对话模板中的拼接方式 |
| `max_input_length` | `32768` | 视频与文本编码后的总 token 数上限，超限时抛出 `ValueError` |
| `num_samples` | `15` | 每回合采样的前缀数；设为 `None` 时逐帧评分，否则至少为 2 |

> [!WARNING] 像素范围与任务字段
> 视频转换支持通道位于末维的输入，并将浮点像素统一乘以 255，裁剪到 $[0,255]$ 后转为 `uint8`。若浮点输入已在 0 到 255 之间，大量像素会饱和。浮点图像应使用 $[0,1]$ 范围，8 位图像可直接保留 `uint8` 类型。
>
> 批次转换器只将指定的元数据和语言字段等传入 `complementary_data`。修改 `task_key` 时，需确认转换器保留了相应的顶层字符串字段；若该字段在转换时丢失，编码器会改用 `default_task`，两者均缺失时抛出 `KeyError`（[converters.py#L176](../../../lerobot/src/lerobot/processor/converters.py#L176)）。

> [!NOTE] 帧率与时间补齐
> 若片段短于一个时间 patch，编码器会复制末帧及其索引，使补齐帧沿用末帧的时间戳。视频元数据保留补齐前的帧数和配置指定的 `fps`。由于编码时设置了 `do_sample_frames=False`，将 `fps` 设为 2 并不会把 30 Hz 视频重采样为每秒两帧（[processor_topreward.py#L181](../../../lerobot/src/lerobot/rewards/topreward/processor_topreward.py#L181)）。

## 2. 提示构造与模型信息流

对于“把积木放入盒子”这一指令，提示要求模型判断“视频中的机器人已将积木放入盒子”这一陈述是否成立。默认提示以 `The answer is: True` 收尾，将肯定答案预先写入输入序列。即使模型对两段视频最可能给出的回答都是 `True`，它为这一答案分配的概率仍可反映两段视频的差异（[configuration_topreward.py#L41](../../../lerobot/src/lerobot/rewards/topreward/configuration_topreward.py#L41)）。

两种提示构造方式都使用对话模板。默认情况下（`add_chat_template=False`），编码器先对视频和前导文本应用模板，去掉模板的结束部分，再拼接含任务指令和答案的后缀。设为 `True` 时，编码器将完整问题放在用户轮，在其后插入生成提示，最后追加 `True`（[processor_topreward.py#L203](../../../lerobot/src/lerobot/rewards/topreward/processor_topreward.py#L203)）。

编码器将图文输入与标签写入 `observation.topreward.*`，随后由预处理管线将张量移至配置指定的设备。记左侧填充后的序列长度为 $L$，词表为 $\mathcal V$。左侧填充使批内各样本的答案 token 对齐到同一列，便于从模型输出中批量提取相应的预测分布（[processor_topreward.py#L239](../../../lerobot/src/lerobot/rewards/topreward/processor_topreward.py#L239)，[processor_topreward.py#L296](../../../lerobot/src/lerobot/rewards/topreward/processor_topreward.py#L296)）。

| 阶段 | 字段或操作 | 形状与含义 |
|---|---|---|
| 视频编码 | `pixel_values_videos`、`video_grid_thw` | 视频像素特征及其时间、高度、宽度网格 |
| 序列编码 | `input_ids`、`attention_mask`、`mm_token_type_ids` | 各为 $[B,L]$，分别记录 token 编号、有效掩码和模态类型 |
| 目标构造 | `labels` | $[B,L]$，仅末列复制 `input_ids[:, -1]`，其余元素为 `-100` |
| 模型输出 | `logits_to_keep=2` | $[B,2,\lvert\mathcal V\rvert]$，仅保留序列末尾两个 token 对应的 logits |
| 目标评分 | `logits[:, -2, :].float()` 与 `labels[:, -1]` | 分别为 $[B,\lvert\mathcal V\rvert]$ 与 $[B]$，返回形状为 $[B]$ 的 `float32` 对数概率 |

> [!NOTE] 预填答案为何不构成信息泄漏，以及为何保留两列 logits
> 在因果掩码下，第 $L-2$ 列无法访问末列 $L-1$，预填 `True` 不会泄漏答案，只用于单次前向提取条件概率。设 `logits_to_keep=2` 而非 `1`，是因为模型用倒数第二列预测末列，仅留末列会错过目标分布，留两列则避免构造 $[B,L,\lvert\mathcal V\rvert]$ 张量。

## 3. 答案 token 的条件对数概率

设 $t$ 为从 0 开始的回合内帧号，$V_{0:t}$ 表示从首帧到第 $t$ 帧的视频前缀。该前缀、任务指令 $g$ 和答案之前的提示文本共同构成上下文 $c_t$。记肯定答案的目标 token 为 $u$，模型参数为 $\theta$，模型在给定 $c_t$ 时输出的全词表 logits 为 $z$，则前缀分数 $s_t$ 可写为交叉熵的相反数：

$$
s_t=\log P_\theta(u\mid c_t)=z_u-\log\sum_{v\in\mathcal V}e^{z_v}
=-\operatorname{CE}(z,u).
$$

归一化的分母包含整个词表。假设 `True` 和 `False` 的概率分别为 0.2 和 0.1，其余 token 的概率之和为 0.7，则 $s_t=\log 0.2\approx-1.609$。若仅在两个答案间重新归一化，肯定答案的概率会变成 $0.2/(0.2+0.1)=2/3$。在对数尺度上，相同的概率比对应相同的分数增量：概率从 0.01 升至 0.02 或从 0.2 升至 0.4，分数均增加 $\log 2$。

> [!NOTE] 为何取全词表对数概率而非线性概率或二分类归一化
> 任务早期 `True` 的概率常处于 $10^{-4}$ 至 $10^{-2}$ 量级。线性尺度会将这一百倍增长压缩在 0 附近，而在对数尺度上每提升 10 倍均对应 $\log 10\approx 2.303$ 的等距增量，从而保留前中段的进度分辨力。保留全词表分母而非仅在 `True`/`False` 间归一化，则避免了模型将概率分配给 `Yes` 或小写 `true` 等词时扭曲相对信心。

因果语言模型用第 $L-2$ 列的输出预测第 $L-1$ 列的答案 token，因此计算交叉熵时，预测分布与目标标签相差一列。若取最后一列 logits，模型预测的将是答案之后的 token。这里的标签直接来自提示末尾，交叉熵仅用于提取各样本的对数概率，评分过程保持模型参数不变（[modeling_topreward.py#L133](../../../lerobot/src/lerobot/rewards/topreward/modeling_topreward.py#L133)）。

> [!WARNING] 提示末尾决定评分目标
> 配置对后缀模板只检查是否含有 `{instruction}` 占位符。在默认拼接方式下，若在 `True` 后加句号，最后一个 token 可能变成标点。若答案含多个 token，当前实现只计算给定前面各项时最后一项的条件对数概率。修改模板后应核对编码结果的末项；计算完整短语的对数似然则需将短语中各 token 的条件对数概率逐项相加。

## 4. 离线推理与逐帧进度估计

设一个回合包含 $N$ 帧，`num_samples` 记为 $M$，默认 $M=15$。当 $M$ 为 `None` 或 $M\ge N$ 时，评分器计算所有前缀的分数；否则在 $[1,N]$ 上等距选取 $M$ 个长度，调用 `round()` 取整后去重。由于前缀包含当前帧，长度为 $l$ 的前缀对应的局部帧号为 $t=l-1$（[scoring_topreward.py#L37](../../../lerobot/src/lerobot/rewards/topreward/scoring_topreward.py#L37)）。

> [!NOTE] 为何对递增前缀而非单帧画面打分
> 许多操作进度无法仅凭当前单帧判定，例如夹爪悬停在物体上方时，单帧难以区分正在靠近抓取还是刚完成释放。传入从首帧到第 $t$ 帧的完整前缀 $V_{0:t}$，使 VLM 能结合初始状态与运动过程判断任务完成度；这也正是第 5 节离线逐帧评分累计输入 $N(N+1)/2$ 帧开销的来源。

离线评分器从首帧读取任务指令，并在整个回合中复用，因此适用于各帧共享同一指令的轨迹。各采样点的原始分数经回合内最小值和最大值归一化后，评分器在相邻采样点之间做线性插值，得到每帧的进度 $p_t$（[scoring_topreward.py#L88](../../../lerobot/src/lerobot/rewards/topreward/scoring_topreward.py#L88)，[scoring.py#L103](../../../lerobot/src/lerobot/rewards/scoring.py#L103)）。

```text
score_episode(回合, M):
    V ← 按局部帧号排列的全部图像
    g ← 首帧的任务指令
    前缀长度集合 ← _build_prefix_lengths(N, M)
    对集合中的每个长度 l:
        t ← l − 1
        输入 ← 编码完整前缀 V[0:l] 和指令 g    # 包含第 0 帧至第 t 帧
        s[t] ← compute_log_probability(输入) 的标量值
    若只有一个采样点或 max(s) = min(s):
        所有采样点的 p[t] ← 1
    否则:
        各采样点的 p[t] ← (s[t] − min(s)) / (max(s) − min(s))
    在前缀长度 1…N 上线性插值，返回局部帧 0…N−1 的进度
```

> [!NOTE] 回合归一化的尺度对齐作用与非单调特征
> 原始对数概率的基准与跨度随任务和视角变化较大（如从 $-8$ 升至 $-1$ 或仅从 $-3$ 升至 $-0.2$），回合极差归一化无需标定即可将曲线对齐到 $[0,1]$。它不强制单调递增，也不要求首末帧为极值；若失败回合仅在 $[-6.2,-5.8]$ 内波动，归一化仍会将 $0.4$ 的极差拉伸到 $[0,1]$。

**数值示例**：取 $N=7,M=3$，采样前缀长度依次为 1、4、7。假设模型给出的对数概率依次为 $-5,-1,-3$，则回合内分数的极差为 $-1-(-5)=4$。最高分出现在第 3 帧，该帧进度为 1；末帧的原始分数恰好位于两个极值的中点，进度为 $(-3+5)/4=0.5$。

| 前缀长度 $l$ | 局部帧号 $t$ | 对数概率 $s_t$ | 归一化进度 $p_t$ |
|---:|---:|---:|---:|
| 1 | 0 | −5 | 0 |
| 4 | 3 | −1 | 1 |
| 7 | 6 | −3 | 0.5 |

插值后的 `topreward.progress` 约为 `[0, 0.333, 0.667, 1, 0.833, 0.667, 0.5]`。中途的峰值可能对应积木一度接近目标、随后掉落的过程，末帧进度并不固定为 1。第 0 帧到第 3 帧之间的进度增量均为 $1/3$，这是线性插值的结果，仅凭相邻帧的差值无法区分这一段中各步动作的实际贡献。

> [!WARNING] 离线进度依赖后续观测
> 原始分数 $s_t$ 只使用截至第 $t$ 帧的画面，进度 $p_t$ 则依赖整个回合的分数极值。对于未采样的帧，插值还会用到后一个采样点，如上例中第 1 帧的进度依赖第 3 帧的分数。追加画面可能改变已有帧的进度，在线判断应采用在当前时刻即可确定的评分尺度。

## 5. 实现细节、局限与下游应用

**完整前缀的计算开销**：标准离线评分器将 `max_frames` 设为 `None`，逐个前缀独立推理，忽略 `batch_size`。逐帧评分时，累计送入模型的原视频帧数为 $N(N+1)/2$。减少 $M$ 可降低总计算量，但最后一次推理仍包含全部 $N$ 帧。若长前缀超过 token 上限，应检查视频长度和分辨率（[scoring_topreward.py#L124](../../../lerobot/src/lerobot/rewards/topreward/scoring_topreward.py#L124)，[test_topreward.py#L141](../../../lerobot/tests/rewards/scoring/test_topreward.py#L141)）。

**跨回合成功检测**：回合内归一化使全程低分的失败回合也能产生峰值 1，所有前缀同分时整条曲线均为 1。作者使用最后几个采样点的似然检测任务是否成功，而 LeRobot 的标准输出只将归一化曲线 `topreward.progress` 写入数据集。若要跨回合比较任务成功率，应另外保留原始分数 $s_t$，并在留出集上校准成功判据（[configuration_topreward.py#L29](../../../lerobot/src/lerobot/rewards/topreward/configuration_topreward.py#L29)）。

**模型适配与权重加载**：论文比较了多种视频模型，LeRobot 0.7.2 仅适配了 Qwen3-VL。保存 TOPReward 检查点时只写入配置文件，重新加载时根据 `vlm_name` 获取实际权重。若更换模型系列，还需适配图文编码与 logits 提取方式（[modeling_topreward.py#L103](../../../lerobot/src/lerobot/rewards/topreward/modeling_topreward.py#L103)，[modeling_topreward.py#L151](../../../lerobot/src/lerobot/rewards/topreward/modeling_topreward.py#L151)）。

**下游训练接口**：作者在[项目页](https://topreward.github.io/webpage/)中介绍了进度估计、成功检测与 TOP-AWR。LeRobot 中的 TOPReward 沿用基类的 `forward`，仅支持推理，未实现 TOP-AWR 训练分支（[pretrained.py#L185](../../../lerobot/src/lerobot/rewards/pretrained.py#L185)）。若要依据进度变化为动作块分配训练权重，应先检查 [[algorithms/reward/weighting|RA-BC 对列名、时间跨度和尺度的要求]]，再对照 [[architecture/training/rewards|离线打分与存储]] 确认数据集中的分数列。

当任务可以用一句话描述且缺少阶段标签时，前缀评分可作为估计任务进度的基线。其适用性还取决于画面能否呈现任务的完成条件。例如，若相机难以区分盖子已扣紧和仅放在容器上的状态，答案概率可能主要反映外观。需要同时评估进度与成功时，可参考 [[algorithms/reward/robometer|RoboMeter]]。
