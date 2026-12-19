# 用进度增量给行为克隆加权：RA-BC
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/reward/index|奖励卷]] · [[algorithms/training/index|下一卷：数据、优化与控制方法]]

假定示范中有两段同样长的动作：第一段把布料从 20% 整理到 40%，第二段在 90% 附近犹豫，最后又滑回 85%。若直接按当前进度加权，第二段会得到更多训练份额。[SARM 论文提出的 RA-BC](https://arxiv.org/abs/2509.25358)关注动作段带来的进度变化。LeRobot 预先给数据集打分，训练时按全局帧号取差值，最后把一个标量乘到一整个动作块的损失上。

## 先确定两个端点

记 $i$ 为全局帧号，$H$ 为策略 `chunk_size`，$e_i$ 为本回合在评分表里出现的最大全局帧号。令 $\phi$ 表示所选信号：

$$
j(i)=\min(i+H,e_i),\qquad r_i=\phi_{j(i)}-\phi_i.
$$

以 [[algorithms/vla/pi0|π₀]] 为例，[动作目标偏移](../../../lerobot/src/lerobot/policies/pi0/configuration_pi0.py#L178)为 $0,\ldots,H-1$。执行最后一个动作后的观测在 $i+H$，所以差值取到该位置。`n_action_steps` 描述部署时一次执行多少步，权重工厂读取的是预测长度。若每秒 25 帧、$H=50$，同一权重反映约两秒内的净变化。跨帧率复用 $H$ 会改变观察跨度。

[加载过程](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L107)只读 `index`、`episode_index` 和信号列。`progress_lookup` 只保存非 NaN 的值，`episode_lookup` 包含评分表出现的所有帧，按回合求最小索引与最大索引加一作为边界。[端点查找](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L244)有几种不同的结果：

| 情形 | 举例，$H=3$ | 结果 |
|---|---|---|
| 整回合覆盖 `[100,110)` | 从 108 开始 | 比较 108 与 109，保留较短尾段 |
| 当前位置是最后一条有效记录且也是最后一行 | 从 109 开始 | 自身相减，$r=0$，走软权重 |
| 只为 100、104、108 写了分数 | 从 100 开始 | 103 在记录边界内但缺值，差值缺失 |
| 同一稀疏表 | 从 108 开始 | 截到 108；边界来自评分行 |
| 任一端点为 NaN 或整个回合缺分数 | 从可定位的样本开始 | 使用缺失权重 |

查表不会为内部空洞寻找最近邻。由 [[algorithms/reward/sarm|SARM]] 或 [[algorithms/reward/topreward|TOPReward]] 在打分阶段完成的插值，到了这里已是普通数值。分数只在每 10 帧实际计算一次时，$H=2$ 的许多差值测到的就是插值斜率。

## 从论文权重到本地归一化

仓库将[软权重与阈值规则](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L269)对应到论文式 (8)–(9)。训练开始时，在当前数据集视图读取到的评分行上计算全部差值，去掉 NaN。设有效集合为 $D$，默认 $\epsilon=10^{-6}$，$\kappa=0.01$。采用总体标准差：

$$
\mu=\max(0,\operatorname{mean} D),\qquad
\sigma=\max(\epsilon,\operatorname{std}D),\qquad
\tilde w_i=\operatorname{clip}\!\left(
\frac{r_i-(\mu-2\sigma)}{4\sigma+\epsilon},0,1\right).
$$

软权重把 $\mu-2\sigma$ 映到 0，把 $\mu+2\sigma$ 映到接近 1。对非负阈值，原始权重为

$$
w_i=
\begin{cases}
f & \text{缺少差值},\\
0 & r_i<0,\\
\tilde w_i & 0\le r_i\le\kappa,\\
1 & r_i>\kappa.
\end{cases}
$$

这里 $f=$ `fallback_weight`，默认 1。$r=\kappa$ 仍在软区间，刚越过时可能出现跳变。$r=0$ 的权重取决于 $\mu/\sigma$；均值为零时大致是 0.5，均值超过两倍标准差时为零。负增量不会产生反向模仿梯度。若设置负的 $\kappa$，代码的 `deltas > kappa` 会把部分负增量也判为满权，以上分段假设随之失效。

接下来才是[实现中的常数缩放](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L164)。用 $S$ 表示视图中的评分表行集合，包括值为 NaN 的行。

$$
\bar w=\max\left(\epsilon,\frac{1}{|S|}\sum_{i\in S}w_i\right),
\qquad a_i=\frac{w_i}{\bar w},\qquad
\mathcal L_\mathcal B=\frac1{|\mathcal B|}\sum_{i\in\mathcal B}a_i\ell_i(\theta).
$$

无有效差值时 $\mu=0,\sigma=\epsilon$；评分表在选定视图中完全没有行时，$\bar w$ 直接取 1。整段未打分的回合没有行参与 $\bar w$，训练中其样本仍会拿到 $f/\bar w$。若 $\bar w=0.25$、$f=1$，这样的样本会以 4 倍损失进入训练。另有一条特殊路径：[预处理后整个批缺少 `index`](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L202)时告警并直接返回全 1，跳过常数缩放。

## 手算一轮，检查分母

设一个四帧回合的分数为 `[0.40,0.44,0.40,0.40]`，$H=1$。端点差值为 `[0.04,−0.04,0,0]`，所以 $\mu=0$、$\sigma=\sqrt{0.0008}\approx0.02828$。忽略 $\epsilon$ 引入的微小差异：

| 帧号 | 差值 | 原始 $w$ | 训练用 $a$ | 假设样本损失 | 对分子的贡献 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.04 | 1 | 2 | 3 | 6 |
| 1 | −0.04 | 0 | 0 | 2 | 0 |
| 2 | 0 | 0.5 | 1 | 1 | 1 |
| 3 | 0 | 0.5 | 1 | 4 | 4 |

$\bar w\approx0.5$。全部入批时，普通逐样本平均损失为 2.5，加权后为 $11/4=2.75$。若一个微批只含第 0 帧，损失约为 6；若用批内权重和做分母，结果会变成 3，单样本批就失去了对非零权重大小的区分。

对固定分数，$\nabla_\theta\mathcal L=|\mathcal B|^{-1}\sum_i a_i\nabla_\theta\ell_i$。同一样本换到另一个等大小微批，$a_i$ 仍相同。等大小微批或数据并行进程取平均时，这些贡献可以直接合并。全零批令这一批的加权损失和梯度贡献为零；优化器状态、权重衰减及其他累积微批仍可能推动参数变化。

## 在训练循环中定位每个量

```text
构造阶段：
    从解包后的策略取得 chunk_size，读 score_name 中的 signal_name
    校验方向和数值，建全局索引表、按回合求边界
    对评分行算 r，得到 μ、σ、原始权重均值
每次更新：
    预处理批，按 batch.index 查端点并计算权重向量 [B]
    让策略返回逐样本损失 [B]，检查形状完全一致
    loss ← mean(逐样本损失 × 归一化权重)
    反传，按累积与同步条件更新
```

1. [配置与工厂](../../../lerobot/src/lerobot/utils/sample_weighting.py#L133)要求单一数据集、策略提供 `chunk_size`、同时给出 `score_name` 和 `signal_name`。例如评分文件叫 `folding`，其中是稀疏 SARM 进度，则 `sample_weighting.type=rabc`、`sample_weighting.score_name=folding`、`sample_weighting.signal_name=sarm.sparse_progress`。可经 `extra_params` 传 `fallback_weight`。
2. [训练装配](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L754)解包策略后创建加权器。[信号检查](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L92)要求描述符 `greater_is_better` 恰为 `True`，列类型为整型或浮点型，拒绝无穷值。`sarm.dense_stage` 是类别编号，方向为空；`robometer.progress` 与 `topreward.progress` 都可以选。`robometer.success_probability` 也满足方向约束，但它的差值衡量成功置信度变化，可能把长时间稳定推进压成接近零。
3. [训练批处理](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L845)先做图像增强与预处理，再进入 [`update_policy`](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L223)。`policy(batch, reduction="none")` 应返回一维损失；`[B,1]`、`[B,H]` 等都过不了形状检查。`uniform` 加权器也会走这条逐样本分支。完全关闭加权时直接调用 `policy(batch)`。
4. [π₀ 的归约](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1165)先在每个样本内按有效时间与动作维数平均；普通标量分支按整批有效元素平均。样本有效长度不等时，`uniform` 与关闭加权可以给出不同数值。相反，[ACT 的前向](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L140)虽按块预测，签名只接受 `batch`，也已经把 L1 和 KL 归成标量。仅有 `chunk_size` 还不足以接入。
5. [`compute_batch_weights`](../../../lerobot/src/lerobot/rewards/sarm/rabc.py#L227)返回的 `mean_weight`、`num_zero_weight`、`num_full_weight` 在归一化前计算。[训练记录](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L893)另从 `get_stats()` 取 `sample_weighting/delta_mean`、`delta_std`、`dataset_mean_weight` 等。留出集[直接调用普通前向](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L904)，因此 `eval_loss` 与训练加权目标使用不同归约。

## 何时权重会排斥有用动作

把物体移开以便重新抓取，短窗口内进度可能下降，长窗口却能看到恢复。反过来，窗口过长时，停顿与随后的成功会共享满权。选择 $H$ 时应同时核对策略预测范围、帧率、奖励模型实际时间分辨率。对负增量样本，建议抽看回退、避障、重抓各占多少，再决定是否保留这条规则。由于输入是固定演示与离线分数，推理阶段直接运行学到的策略，不需要为每个候选动作查询奖励。

跨版本复现实验时，[旧配置迁移](../../../lerobot/src/lerobot/configs/train.py#L95)会去掉 `progress_path`、`head_mode` 等旧字段。[历史进度文件转换示例](../../../lerobot/examples/dataset/convert_rabc_progress_to_scores.py#L122)按回合和帧排序、核对全局索引，补齐信号描述后写出命名分数。分数的发布、合并与追加回合语义见 [[architecture/rewards|奖励模型与评分表]]，采样分布本身见 [[algorithms/training/sampling|数据采样]]。
