# 阶段感知奖励建模：SARM 怎样给不同速度的演示对齐进度
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/reward/index|奖励卷]] · [[algorithms/reward/topreward|下一章：TOPReward]]

两条叠衣服的演示都刚折完左袖。一条在整理衣角上花了很久，另一条在最后对折时反复调整。用“当前帧号除以总帧数”给它们打分，相同的左袖状态会得到两个进度。SARM 先判断处于哪个阶段，再估计阶段内部完成了多少，最后用同一组阶段时长比例还原总进度。

[Chen 等，SARM](https://arxiv.org/abs/2509.25358)同时提出阶段感知奖励建模与 Reward-Aligned Behavior Cloning。前者学函数 $\phi$，后者用两个时刻的 $\phi$ 改变策略损失，见 [[algorithms/reward/weighting|RA-BC]]。这里从一个训练样本推到一条离线进度曲线。

## 阶段、阶段内时间与总进度是三个量

设某回合的第 $k$ 个阶段覆盖局部帧 $[s_k,e_k]$，全局阶段顺序从零开始。若 $e_k>s_k$，训练标签为

$$
\tau_t=\operatorname{clip}\!\left(\frac{t-s_k}{e_k-s_k},0,1\right),
\qquad y_t=k+\tau_t.
$$

`y` 是把类别和小数打包成一个浮点数的方式。模型对类别做分类，对小数做回归。总进度要再引入每个阶段在数据集中所占的时间比例 $\bar\alpha_k$。若每个阶段每回合各出现一次、时长为 $d_{ek}$，先算各回合相对时长，再取平均：

$$
\bar\alpha_k=\frac1E\sum_{e=1}^E\frac{d_{ek}}{\sum_jd_{ej}},\qquad
b_0=0,\quad b_{k+1}=b_k+\bar\alpha_k,\quad
\phi_t=b_k+(b_{k+1}-b_k)\tau_t.
$$

这对应[仓库对论文式 (2) 的说明](../../../lerobot/docs/source/sarm.mdx#L31)。[标注工具](../../../lerobot/src/lerobot/data_processing/sarm_annotations/subtask_annotation.py#L118)按名称收集实际出现过的比例、求均值、再归一化，缺席阶段并未以零补入每个回合的平均值。重名阶段会覆盖同一字典项，分母仍累加各段时长。对左、右臂重复的“折叠”最好在词表中明确区分。产物与存储边界见 [[architecture/annotations|两条标注路径]]。

例：两个回合三个阶段的时长各为 `(2,5,3)` 秒和 `(8,6,6)` 秒。各自归一化后为 `(0.2,0.5,0.3)` 和 `(0.4,0.3,0.3)`，平均 `(0.3,0.4,0.3)`。第二阶段中点对应 $y=1.5$、$\phi=0.3+0.4\times0.5=0.5$。按整段时钟算，这两处分别是 0.45 和 0.55。共享断点消除了这部分速度差；如果同一阶段里先停顿很久再快速折叠，阶段内线性时间仍会把停顿标为进展。

[查找函数](../../../lerobot/src/lerobot/rewards/sarm/sarm_utils.py#L53)按闭区间从前往后匹配。区间之间的空隙沿用上一段的 $\tau=1$；零长段也[返回 1](../../../lerobot/src/lerobot/rewards/sarm/sarm_utils.py#L203)。在非末阶段，$k+1.0$ 经 `floor` 与取余后会变成下一阶段的起点；归一化曲线在断点连续，分类目标却已经切换。末段的组合目标封顶为 $K-1+0.999$，避免落到第 $K$ 类。首段之前为 0，末段之后按末段接近完成处理。段内名称若不在全局词表，匹配代码会用第 0 类。

## 哪些标签来自数据，哪些由处理器生成

`annotation_mode` 决定训练监督，`head_mode` 决定离线读取哪个头。[配置初始化](../../../lerobot/src/lerobot/rewards/sarm/configuration_sarm.py#L143)和[模型载入比例表](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L449)分两步完成：

| 训练模式 | 稀疏头 | 稠密头 | 数据集依赖 |
|---|---|---|---|
| `single_stage`（默认） | 一个 `task` 阶段 | 停用 | 用局部帧号除以 $\max(N-1,1)$，组合标签仍有末端封顶 |
| `dense_only` | 同上 | 细分动作 | `temporal_proportions_dense.json` 和对应回合标注 |
| `dual` | 粗粒度阶段 | 细分动作 | `meta/` 下 sparse、dense 两份比例表及回合列 |

模型从 JSON 键的顺序取得阶段编号并据此定输出宽度。处理器优先找 `{sparse,dense}_subtask_names`、相应的 `subtask_start_frames` 和 `subtask_end_frames`，缺少带前缀的列时逐列尝试旧名。[校验](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L134)要求对应三列各为非空且等长的可用序列。多阶段头全无可用回合会报错，部分缺失则警告；[读取失败的回合](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L255)在多阶段路径得到零目标。这些零与“第一阶段刚开始”数值相同，后面的损失归约仍会用到它们。

## 一次取样为何有 13 个位置

在 [SARMConfig](../../../lerobot/src/lerobot/rewards/sarm/configuration_sarm.py#L67) 中取观测步数 $n=8$、帧间隔 $g=30$、最大回退步数 $R=4$。窗口长 $T=1+n+R$；前 $1+n$ 个位置为中心两侧各 4 个观测与中心帧，再附 4 个回退位置。数据集工厂把[偏移除以帧率](../../../lerobot/src/lerobot/datasets/factory.py#L73)送给观测字段。30 Hz 下中心两侧各覆盖 4 秒。[读取器按偏移逐项查帧](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L303)，[越界时复制回合端点](../../../lerobot/src/lerobot/datasets/utils.py#L152)。[对称偏移](../../../lerobot/src/lerobot/rewards/sarm/configuration_sarm.py#L244)按 $\lfloor n/2\rfloor$ 计算，处理器长度却按 $1+n$ 计算；为让两者一致应选偶数 $n$。

以回合起点 0、中心 300、结束帧晚于 420 为例，下表把图像与标签放在同一坐标系下：

| 位置 | 数据集按观测偏移取到的帧 | 处理器构造目标时查的帧 |
|---|---|---|
| 0…8 | 180、210、240、270、300、330、360、390、420 | 同左 |
| 9…12，假定启用 4 步回退 | 270、240、210、180 | 150、120、90、60 |

第二行来自两处不同的起点：[观测偏移](../../../lerobot/src/lerobot/rewards/sarm/configuration_sarm.py#L259)从中心减 $ig$，而[回退函数](../../../lerobot/src/lerobot/rewards/sarm/sarm_utils.py#L171)从窗口最早帧减 $ig$。[处理器构造目标](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L466)使用后一个索引序列；图像和状态在有效长度内保留原取样值。因此默认间隔下，两者在启用的回退位置相差 120 帧。分析回退增强的实效时，先对齐这两张索引表；把回退概率设为零可分离这部分影响，但预留位置仍在。

[预处理管线](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L621)先加批维、重命名、按统计量归一化状态，再由 `SARMEncodingProcessorStep` 处理一批窗口：

- 必需的 `index` 是全局帧号，`episode_index` 决定回合起止。处理器用绝对位置减回合起点，得到匹配子任务的局部帧号。普通观测目标按[截断到回合内的索引](../../../lerobot/src/lerobot/rewards/sarm/sarm_utils.py#L122)计算。
- [回退开关](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L318)默认整批以 0.8 概率打开，再逐样本按最早观测之前可用的历史抽取步数 $r_b$。`lengths[b]=9+r_b`。无足够历史时 $r_b=0$。超长部分图像在编码前置零，状态也置零，状态最后一维补齐或截到 32。
- [CLIP 编码器](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L505)在无梯度模式下把图像展为 $BT$ 张，默认每次处理 64 张，再还原为 `[B,T,512]`。文本为 `[B,512]`，状态为 `[B,T,32]`，每个启用头的目标为 `[B,T]`。这里 $T=13$。
- [文本分支](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L368)收到任务列表时使用第一条，[编码后扩展到整批](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L573)。默认以 0.2 概率把整批任务替换为随机动词和词组，两组目标同时清零。混合不同任务的批会把第一条指令配给其他窗口；按任务分批可保持条件一致。

## 两个 Transformer 分别学什么

每个模型都构造一套 `StageTransformer` 和一套 `SubtaskTransformer`，每套网络内部共享骨干、按 sparse 或 dense 选择输出层。[本地构造](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L409)指定一台相机，默认隐藏宽度 768、12 个注意力头、8 层。双头表示两种划分粒度；每一种粒度都要先分类再做阶段内回归。

1. [阶段网络](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L150)把图像、广播后的文本和状态分别投影到 $D$，沿模态轴拼成 `[B,3,T,D]`，给第一张图像加可学习向量。展成 `[B,3T,D]` 送入 Transformer，随后按时间重新组合三种隐藏状态，融合后输出 `[B,T,K]`。
2. [阶段内网络](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L306)加入第四路 `[B,1,T,K]` 阶段独热向量，补零或截到 $D$，按 `[B,4T,D]` 计算注意力，最终 sigmoid 得 `[B,T]` 的 $\hat\tau$。
3. [训练步骤](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L787)每次调用抽一次随机数，75% 用真值类别，25% 用当前分类 `argmax`。离散选择切断从回归误差回到分类 logits 的梯度。推理始终用预测类别，因此分类错一个阶段会同时改变所选区间和回归条件。

设参与计算的粒度集合为 $\mathcal H$，每个粒度 $h$ 有 $K_h$ 类；当前 `forward` 的目标可写为

$$
\mathcal L=\sum_{h\in\mathcal H}\frac1{BT}
\sum_{b,t}\left[-\log q^h_{bt,k^h_{bt}}+
(\hat\tau^h_{bt}-\tau^h_{bt})^2\right].
$$

```text
对 sparse 以及有目标的 dense 分支分别执行：
    k ← clamp(floor(y), 0, K−1)；τ ← y mod 1
    z ← 阶段网络(图像, 任务, 状态, lengths, 分支)
    c ← 以 0.75 概率取 k，否则取 argmax(z)
    τ̂ ← 阶段内网络(图像, 任务, 状态, lengths, one_hot(c), 分支)
    累加 mean(交叉熵(z,k)) + mean((τ̂−τ)²)
返回总损失和各分支的分类、回归损失
```

这里有三处实现细节会改变实验解释：

- **掩码的作用位置。** `lengths` 被扩展成各模态的注意力键填充掩码。[两个损失](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L807)直接对全部位置取均值，未按 `lengths` 再筛选。比如没有回退的样本也有 4 个目标为零的保留位置参与归约。单阶段分类只有一个类别，交叉熵恒为零，此时主要观察回归项。
- **因果性按展平后的顺序定义。** 单相机下 token 顺序是整段图像、整段语言、整段状态。即使有上三角掩码，中心时刻的语言 token 仍能看到稍后的图像；融合会把这部分信息带回中心预测。离线中心窗口直接用于实时控制时会缺未来帧。
- **分支相加的尺度。** [训练前向](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L870)必须有稀疏目标，稠密模式还需实际拿到 `dense_targets` 才会累加对应损失。配置声明的 [`stage_loss_weight`](../../../lerobot/src/lerobot/rewards/sarm/configuration_sarm.py#L87) 没有参与上述加法。切换到双头后比较总损失，应同时查看各分项。[优化预设](../../../lerobot/src/lerobot/rewards/sarm/configuration_sarm.py#L204)为 AdamW、峰值学习率 $5\times10^{-5}$、预热 500 步与余弦衰减。

## 推理读哪一个位置

[`predict_progress`](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L591)对每一时位取最大概率类别 $\hat k$，记录整份类别分布和最大概率，用 $\hat k$ 的独热向量预测 $\hat\tau$。随后把 $\hat k+\hat\tau$ 按[断点分段映射](../../../lerobot/src/lerobot/rewards/sarm/sarm_utils.py#L312)到 $[0,1]$。返回 `progress`、`stage_confidence`、`valid_mask` 各 `[B,T]`，`stage_probabilities` 为 `[B,T,K]`。最大阶段置信度衡量分类确定性；单阶段时它总是 1，即便动作完全失败。判断是否成功可对照 [[algorithms/reward/robometer|RoboMeter 的独立成功头]]。

直接给模型传编码后的特征可以省略状态，由模型补零；[原始观测处理器](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L347)会把配置指定的状态转张量，应提供该列。手工推理还需把编码步骤切到评估模式，训练增强的开关[由处理器自己持有](../../../lerobot/src/lerobot/rewards/sarm/processor_sarm.py#L492)。

[离线评分器](../../../lerobot/src/lerobot/rewards/sarm/scoring_sarm.py#L111)从检查点载入训练时的归一化统计并关闭步骤增强，按 `stride` 查询且补末帧；对每个查询[取窗口中心](../../../lerobot/src/lerobot/rewards/sarm/scoring_sarm.py#L160)，默认下标 4。旧的 [`calculate_rewards`](../../../lerobot/src/lerobot/rewards/sarm/modeling_sarm.py#L704) 默认取下标 8，两者在这里对应不同画面。单阶段检查点的标准评分器始终选稀疏头；直接要求 `predict_progress(..., head_mode="dense")` 则会报错。

有间隔采样时，进度在有限值间线性插值，阶段号延续上一次查询值。若批处理出错，[评分器记录异常并保留缺失值](../../../lerobot/src/lerobot/rewards/sarm/scoring_sarm.py#L186)；稀疏采样时插值可能跨过该批。把 `sarm.sparse_progress` 或 `sarm.dense_progress` 交给策略前，应同时检查失败批、阶段切换和插值区间，参见 [[architecture/rewards|分数写入与读取]]。
