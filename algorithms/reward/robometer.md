# RoboMeter：基于轨迹比较与帧级监督的奖励模型

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/reward/index|奖励卷]] · [[algorithms/reward/weighting|下一章：RA-BC]]

RoboMeter（[Liang 等，2026](https://arxiv.org/abs/2603.02115)）是一个视觉语言奖励模型，根据任务指令和轨迹视频逐帧估计任务进度与成功概率。除专家示范提供的帧级监督外，模型还通过轨迹比较学习完成质量的相对次序，使缺少逐帧标注的次优示范也能参与训练。LeRobot 0.7.2 仅提供预训练模型的推理与离线评分，逐帧预测入口为 `RobometerRewardModel.predict_progress`。

## 1. 输入输出与数据契约

任务进度衡量机器人已经完成了多少操作，成功概率则衡量当前状态满足任务全部要求的可能性。例如，任务指令为“将积木放入盒内并松开夹爪”时，积木越过盒沿后，大部分搬运动作已经完成，但夹爪仍握住积木。此时较高的进度与较低的成功概率可以同时成立。

两项预测共用同一段图像序列和一条任务指令。普通推理保留输入片段末尾的连续帧，离线评分则从回合起点到目标帧之间抽取固定数量的帧。两种方式分别由 `max_frames` 和 `num_subsampled_frames` 控制，默认配置如下（[configuration_robometer.py#L66](../../../lerobot/src/lerobot/rewards/robometer/configuration_robometer.py#L66)）。

| 配置项 | 默认值 | 含义 |
|---|---|---|
| `pretrained_path` | `lerobot/Robometer-4B` | 奖励模型检查点 |
| `base_model_id` | `Qwen/Qwen3-VL-4B-Instruct` | 视觉语言主干 |
| `torch_dtype` | `bfloat16` | 主干与预测头的参数类型 |
| `image_key` | `observation.images.top` | 轨迹图像来源 |
| `task_key` | `task` | 任务指令来源 |
| `max_frames` | 8 | 普通推理每个片段最多保留末 8 帧 |
| `num_subsampled_frames` | 4 | 离线评分每条轨迹前缀的采样帧数 |
| `use_multi_image` | `True` | 将各帧作为独立图像依次编码 |
| `use_per_frame_progress_token` | `True` | 在每幅图像后插入一个进度 token |
| `progress_loss_type` | `discrete` | 用离散分布表示进度 |
| `progress_discrete_bins` | 10 | 进度分布的类别数 |

记批大小为 $N$，输入帧数为 $T_{\rm in}$，通道数为 $C$，图像的像素高度和宽度分别为 $H_0,W_0$。普通处理器接收形状为 $[N,T_{\rm in},C,H_0,W_0]$ 的视频批次，四维输入 $[N,C,H_0,W_0]$ 按每个样本一帧处理。截取末尾的 $T$ 帧后，每个样本转换为通道在末的 $[T,H_0,W_0,C]$ 数组（[processor_robometer.py#L75](../../../lerobot/src/lerobot/rewards/robometer/processor_robometer.py#L75)）。

> [!WARNING] 像素尺度按整个片段判断
> 仅当浮点数组的最大值不超过 1 时，处理器才将整个片段乘以 255，随后将像素值裁剪到 $[0,255]$ 并转为 `uint8`。若归一化图像中只有少数像素略大于 1，整个片段都会跳过缩放，大部分小于 1 的像素在类型转换后将变为 0。

## 2. 模型结构与信息流

### 2.1 从图文序列到帧表示

任务提示将初始状态的进度定义为 0，任务完成时的进度定义为 1，并要求在实际操作与指令不符时预测 0。默认的多图输入按“任务指令 → 图像₀ → 进度 token → 图像₁ → 进度 token → …”排列。每幅图像后的 `<|prog_token|>` 为该帧提供一个固定的特征提取位置（[processor_robometer.py#L57](../../../lerobot/src/lerobot/rewards/robometer/processor_robometer.py#L57)）。

编码后的多模态输入与进度 token ID、视觉起止 token ID、视频合并尺寸一同写入 `observation.robometer.*`。主干对整段图文序列编码后，模型根据进度 token ID 从最后一层隐状态中按时间顺序提取每帧的表示（[processor_robometer.py#L254](../../../lerobot/src/lerobot/rewards/robometer/processor_robometer.py#L254)，[modeling_robometer.py#L342](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L342)）。

记图文序列长度为 $L$，主干隐藏维度为 $D$，离散进度类别数为 $K$。三个预测头均先将 $D$ 维输入投影到 $D/2$ 维，再依次经过 LayerNorm、GELU、Dropout 和输出层。推理时，`_apply_heads_to_hidden_states` 将同一组帧表示分别传给进度头与成功头（[modeling_robometer.py#L122](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L122)，[modeling_robometer.py#L335](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L335)）。

| 张量 | 默认路径下的形状 | 含义 |
|---|---|---|
| 主干最后一层隐状态 | $[N,L,D]$ | 包含文本、视觉及特殊 token 的表示 |
| 帧表示 | 每个样本 $[T,D]$ | 每帧取一个进度 token 的隐状态 |
| 进度 logits | $[N,T,K]$ | 每帧对应 $K=10$ 个类别 |
| 成功 logits | $[N,T]$ | 每帧对应一个二分类 logit |
| `progress`、`success_probability` | 各为 $[N,T]$ | 两组 `float32` 逐帧预测 |

### 2.2 离散进度与成功概率的解码

记第 $t$ 帧第 $j$ 个进度类别的 logit 为 $z_{tj}$，成功 logit 为 $u_t$。进度类别的代表值在 $[0,1]$ 上等距排列，包含两个端点。连续进度 $\hat p_t$ 是这些代表值在预测分布下的期望，成功概率 $\hat s_t$ 则由 sigmoid 函数 $\sigma$ 给出（[modeling_robometer.py#L97](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L97)，[modeling_robometer.py#L255](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L255)）：

$$
\hat p_t=\sum_{j=0}^{K-1}\frac{j}{K-1}
\frac{\exp z_{tj}}{\sum_k\exp z_{tk}},\qquad
\hat s_t=\sigma(u_t).
$$

以从 0 开始编号的 10 个类别为例，若第 8 类和第 9 类的概率分别为 75% 和 25%，取概率最大的类别得到 $8/9$，取期望则得到 $\hat p=8.25/9\approx0.917$。同一帧的成功 logit 若为 $-\log 4$，则 $\hat s=0.2$。这两项预测分别描述操作接近完成的程度和终止条件是否已满足。

取期望可以反映概率在相邻类别间的转移，即使概率最大的类别保持不变，预测进度仍可连续变化。不过，集中在两端和集中在中间的分布可能有相同的均值。例如，第 0、9 类各占一半与第 4、5 类各占一半时，预测进度均为 0.5。推理接口将进度限制在 $[0,1]$ 内，与成功概率一起封装为 `RobometerOutput` 返回。

> [!NOTE] 为何用离散分布期望而非直接回归进度
> 直接用 sigmoid 配均方误差回归 $[0,1]$ 标量时，靠近 0 或 1 处受 $\sigma'(z)=\sigma(z)(1-\sigma(z))$ 衰减影响（$\sigma=0.99$ 时仅约 $0.0099$），易梯度饱和。改用 $K$ 类离散分布配交叉熵后，logit 梯度在两端仍保持线性；推理对桶中心取期望则恢复了连续变化。

## 3. 训练目标与监督信号

专家轨迹提供逐帧进度与成功标签，次优轨迹即便缺少精确的进度标注，也可以通过成对比较提供监督。训练样本包括同一任务下质量不同的示范、不同任务的轨迹与指令的配对，以及人工扰动的轨迹。例如，倒放一段已完成的操作，可以构造视频时间向前而任务进度下降的样本（[项目方法说明](https://robometer.github.io/#method)）。

记任务指令为 $g$，待比较的两条轨迹为 $A,B$，偏好标签为 $y_{AB}$，偏好头输出的 $q_\theta(A,B,g)$ 为偏好轨迹 $A$ 的二分类 logit。记第 $t$ 帧的进度与成功标签分别为 $p_t,s_t$，相应的有标签帧集合为 $I_p,I_s$。按各项损失使用的监督信息，联合目标可写为（[robometer.mdx#L18](../../../lerobot/docs/source/robometer.mdx#L18)）：

$$
\mathcal L =
\mathcal L_{\rm pref}(q_\theta,y_{AB})+
\mathcal L_{\rm prog}(\{\hat p_t,p_t\}_{t\in I_p})+
\mathcal L_{\rm succ}(\{\hat s_t,s_t\}_{t\in I_s}).
$$

> [!NOTE] 偏好头推理弃用为何仍有益，以及为何拆分进度与成功头
> 推理接口仅调用进度头与成功头，但训练时偏好损失 $\mathcal L_{\rm pref}$ 经共享的 VLM 主干反向传播，使缺少逐帧标签（$I_p=\emptyset$）的次优与扰动轨迹也能塑造区分任务完成质量的视觉表示。将进度与成功拆为两个独立头，是因为前者需要在接近目标时平滑递增（便于下游做进度差分），而后者对应严格终止谓词，在完成前应保持低值、仅在满足全部条件时跃升。

以二分类负对数似然为例，简记 $q=q_\theta(A,B,g)$。当标签表明 $A$ 优于 $B$ 时，偏好损失为 $-\log\sigma(q)$，对 $q$ 的导数为 $\sigma(q)-1$。因此，即使轨迹 $B$ 第 12 帧的完成度未知，偏好项仍能产生梯度，推动模型提高对轨迹 $A$ 的偏好概率。

相对次序本身无法确定进度的数值尺度。例如，$A$ 优于 $B$ 既可对应两条轨迹的末帧进度分别为 0.95 与 0.9，也可对应 0.4 与 0.1。帧级进度标签为这些数值提供参照，成功标签则进一步区分接近目标与已满足终止条件的状态。

> [!NOTE] 进度头的配置与训练接口
> 当 `progress_loss_type` 为 `l1` 或 `l2` 时，进度头改为单输出并接 sigmoid，需加载与该结构匹配的权重。LeRobot 0.7.2 中的 RoboMeter 继承了奖励模型基类的 `forward`，调用训练前向会抛出 `NotImplementedError`，切换配置仅改变进度头的结构与解码方式（[pretrained.py#L185](../../../lerobot/src/lerobot/rewards/pretrained.py#L185)）。

## 4. 逐帧推理与离线评分

一次模型调用为输入片段的每一帧返回预测。离线评分时，每个目标帧都应作为一段观测历史的末帧接受评价，因此一个含 10 帧的回合对应 10 条前缀。记每条前缀抽取的帧数为 $M$，默认 $M=4$。对从 0 开始编号的目标帧 $t$，评分器在首帧与目标帧之间等距取点，再向下取整得到帧索引（[scoring_robometer.py#L41](../../../lerobot/src/lerobot/rewards/robometer/scoring_robometer.py#L41)）：

$$
i_j(t)=\left\lfloor \frac{jt}{M-1}\right\rfloor,\quad j=0,\ldots,M-1,\quad M\ge2.
$$

以 $t=0,2,8,9$ 为例，若将截至目标帧的完整前缀传给普通处理器，输入超过 8 帧后，最早的画面会依次被截去。离线评分始终保留首帧，前缀不足 4 帧时会重复选取同一帧。两种方式在默认配置下得到的帧索引如下：

| 目标帧 $t$ | 普通推理（`max_frames=8`） | 离线评分（$M=4$） |
|---:|---|---|
| 0 | `[0]` | `[0,0,0,0]` |
| 2 | `[0,1,2]` | `[0,0,1,2]` |
| 8 | `[1,2,3,4,5,6,7,8]` | `[0,2,5,8]` |
| 9 | `[2,3,4,5,6,7,8,9]` | `[0,3,6,9]` |

当目标帧从第 8 帧移到第 9 帧时，普通推理的两段输入仍有 7 帧重合，离线评分的两组采样帧却只共享首帧，中间的采样点也从第 2、5 帧变为第 3、6 帧。因此，离线评分曲线上相邻两点的差值也可能受到历史画面变化的影响。

> [!NOTE] 为何按目标帧独立构造前缀，而非单次前向复用全部帧输出
> 若直接对整条轨迹做一次前向并读取各进度 token 的输出，前段帧所见的采样密度与上下文长度会随目标位置变化，非因果视觉编码还可能引入未来帧信息。为每个目标帧 $t$ 单独抽取 $M$ 帧前缀并仅取末位输出，既保证了因果性与固定长度的历史分布一致，也让 $t<M-1$ 时通过复制首帧保持批内张量形状统一。

标准离线评分器将预处理器的 `max_frames` 设为 `None`，保留每条前缀的全部 $M$ 个采样帧。批大小 `batch_size` 控制并行评分的目标帧数。每条前缀只取最后一个时间步的两项预测，按目标帧在回合内的索引写入对应的分数列（[scoring_robometer.py#L92](../../../lerobot/src/lerobot/rewards/robometer/scoring_robometer.py#L92)）。

```text
按回合的绝对起止索引定位数据集视图中的各帧
读取首帧的任务指令和整个回合的图像
按 batch_size 将回合内的目标帧索引分组
对每组 N 个目标帧：
    对每个 t 按 i_j(t) 抽取 M 帧，堆叠为 [N, M, C, H₀, W₀]
    编码任务与图像，提取最后一层中各进度 token 的隐状态
    分别计算进度与成功概率，得到两个 [N, M] 张量
    将 progress[:, -1] 写入本组目标帧的 robometer.progress
    将 success_probability[:, -1] 写入本组目标帧的 robometer.success_probability
```

> [!WARNING] 前缀采样与任务切换
> 配置允许 $M=1$，此时 `linspace(0,t,1)` 只返回 0，所有目标帧都按回合首帧评分。若要同时保留首帧与当前帧，须取 $M\ge2$。此外，离线评分器在整个回合内共用首帧的任务指令，若中途切换任务，后续画面仍按原指令评分。

## 5. 实现细节与奖励信号的选择

### 5.1 检查点与特殊 token 的对应关系

当 `pretrained_path` 指向奖励检查点时，直接调用构造函数只会按 `vlm_config` 初始化网络。为匹配检查点中的参数，网络保留了偏好头 `preference_head`，奖励模型权重由后续加载流程写入。若 `pretrained_path=None`，构造函数会加载基础模型并调整嵌入表大小，此时新建的预测头尚未经过奖励监督训练（[modeling_robometer.py#L177](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L177)）。

> [!WARNING] 特殊 token 的顺序决定嵌入表行号
> 配置与处理器按 `<|split_token|>`、`<|reward_token|>`、`<|pref_token|>`、`<|sim_token|>`、`<|prog_token|>` 的顺序扩展词表。即使推理时只提取进度 token 的表示，也须保留完整顺序。互换两个 token 后，嵌入矩阵的形状仍然正确，但进度 token 可能索引到另一个 token 的向量（[configuration_robometer.py#L51](../../../lerobot/src/lerobot/rewards/robometer/configuration_robometer.py#L51)，[processor_robometer.py#L158](../../../lerobot/src/lerobot/rewards/robometer/processor_robometer.py#L158)）。

### 5.2 帧表示的提取方式

进度 token 的提取优先于视觉特征池化。默认配置下，单独修改 `frame_pooling` 不会改变预测头的输入。关闭 `use_per_frame_progress_token` 后，多图模式按每幅图像的视觉边界提取特征，视频模式按时空网格分组。切换提取方式会改变预测头接收的特征分布。

| 输入模式 | 帧表示的提取规则 | 对齐条件与边界 |
|---|---|---|
| 多图，启用进度 token | 按顺序取全部进度 token 的隐状态 | 必须启用 `use_multi_image`；每条样本至少有一个进度 token，且同批数量须一致才能堆叠 |
| 多图，关闭进度 token | 对视觉起止 token 之间的 patch 池化：`mean` 取均值，`boundary` 取最后一个 patch，`attention` 对分数做温度缩放后用 softmax 加权 | 默认 `frame_pooling=mean`，注意力温度为 1.0；空区间取两端隐状态的均值（[modeling_robometer.py#L397](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L397)） |
| 视频，关闭进度 token | 设 $H,W$ 为 patch 网格的高和宽，$m$ 为合并尺寸，每组含 $\lfloor HW/m^2\rfloor$ 个 token | `average_temporal_patches=True` 时默认取组内均值，关闭后取边界向量；时间长度来自 `video_grid_thw`，需核对各组与原始帧的对应关系（[modeling_robometer.py#L445](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L445)） |

### 5.3 轨迹比较与终止判定

比较同一任务下不同示范的完成程度时，可在相同采样设置下比较进度曲线。与 [[algorithms/reward/topreward|TOPReward 的回合归一化]] 不同，RoboMeter 直接保留两项预测的数值尺度，回合内的最大值不会自动映射到 1。因此，提前结束的失败轨迹即使在末帧达到本回合的最高进度，也可以与成功轨迹保留明显的分数差距。

> [!NOTE] 保留绝对尺度对下游进度差分的影响
> 即使下游 [[algorithms/reward/weighting|RA-BC]] 只使用相邻窗口的进度差分，是否保留绝对尺度仍会显著改变样本权重。若失败轨迹的真实进度仅在 $0.40$ 至 $0.45$ 之间小幅波动，保留绝对尺度时窗口增量不超过 $0.05$；若像 TOPReward 那样做回合极差归一化，这 $0.05$ 的波动会被放大 $20$ 倍至完整的 $[0,1]$，使噪声转化为虚假的高增量。

用成功概率判定回合是否结束时，应先用成功和失败样本校准阈值，尤其要检查进度较高但尚未满足终止条件的帧。若仅凭当前画面即可判定成功，且能采集正负样本，可在相同的判定条件下比较 RoboMeter 与 [[algorithms/reward/classifier|单帧奖励分类器]] 的在线推理开销。

按进度增量训练策略时，可先根据 [[architecture/training/rewards|分数存储]] 核对评分表中的信号名，再将 [[algorithms/reward/weighting|RA-BC]] 读取的列设为 `robometer.progress`。若物体短暂滑落后又被抓稳，后续前缀的采样点可能恰好跳过滑落过程。此时可增大 `num_subsampled_frames` 并比较进度曲线；仅增大 `batch_size` 会改变并行处理的前缀数，采样索引保持不变。
