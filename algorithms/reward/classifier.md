# 奖励分类器：多相机特征融合与任务成功判定

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/reward/index|奖励卷]] · [[algorithms/reward/sarm|下一章：SARM]]

在允许人类介入的强化学习系统中，奖励分类器根据相机图像判定任务是否成功，为环境提供奖励和回合终止的依据（见 [HIL-SERL 论文](https://arxiv.org/abs/2410.21845)）。与沿示范轨迹估计任务进度的模型不同，奖励分类器融合**同一时刻的多路图像特征**，以逐帧奖励为标签学习成功概率。LeRobot 0.7.2 通过 `reward_model.type=reward_classifier` 构建 `Classifier`（[lerobot_train.py#L598](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L598)）。

## 1. 输入输出与数据契约

记 $o_t$ 为执行动作 $a_t$ 前的观测，$o_{t+1}$ 为执行后返回的新观测，$r_{t+1}$ 和 $d_{t+1}$ 分别为这一步的奖励与回合结束标志。真机录制循环在步进前保存 $o_t$，在步进后写入一行 $(o_t,a_t,r_{t+1},d_{t+1})$。因此，对同一次动作而言，**训练样本取自步进前的画面，在线判定依据步进后的画面**（[gym_manipulator.py#L712](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L712)）。

> [!NOTE] 为何训练读取步进前画面、在线判定读取步进后画面
> 强化学习数据以转移 $(o_t,a_t,r_{t+1},d_{t+1})$ 为行单位，策略由 $o_t$ 预测 $a_t$，成功终止时不再为 $o_{t+1}$ 写入新行。分类器读取同行的图像与 `next.reward`，故离线学习成功动作前的画面，在线则对步进后的 $o_{t+1}$ 打分。慢速运动下此一帧偏移较小，但在松爪等瞬时切换处易产生错位。

| 阶段 | 图像、奖励与结束标志的对应关系 |
|---|---|
| 遥操作事件处理 | `InterventionActionProcessorStep` 将本步成功事件转换为浮点奖励。`terminate_on_success` 控制成功是否触发回合终止（[hil_processor.py#L517](../../../lerobot/src/lerobot/processor/hil_processor.py#L517)） |
| 环境步进 | 环境执行动作后，将环境奖励与动作处理器的奖励相加，分别合并终止和截断标志。新观测随后进入环境处理器，已启用的奖励分类器可改写本步奖励（[gym_manipulator.py#L569](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L569)） |
| 训练样本提取 | 分类器读取同一行的图像与 `next.reward`。`next.success` 和 `next.done` 是独立字段，其中录制时写入的 `next.done` 同时涵盖终止与截断（[modeling_classifier.py#L223](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L223)，[constants.py#L47](../../../lerobot/src/lerobot/utils/constants.py#L47)） |

**时间对齐示例**：设第 49 行记录松爪动作，第 50 帧才显示积木已在盒中放稳。若第 49 行的奖励为 1 且回合就此结束，训练正样本就是松爪前的第 49 帧。在线分类器可用第 50 帧判定成功，但录制循环随即重置环境，本回合的数据中便没有对应的第 50 行。

> [!NOTE] 成功后的采集与标注
> 若任务要求确认积木已放稳，应逐帧核对按下成功键前后的图像、奖励与结束标志，再决定是否延长采集时间。关闭 `terminate_on_success` 可以继续录制，后续各帧的标签仍由各步事件决定。对于其他来源的数据集，应按实际录制顺序确定图像与奖励的对应关系。

记批大小为 $B$，图像的高、宽分别为 $H,W$。观测、动作和奖励的时间偏移属性均返回 `None`，每路相机通常只提供一帧图像，批量形状为 $[B,3,H,W]$。训练预处理器依据配置和数据集统计量依次处理输入与输出特征，再将批次移至指定设备（[configuration_classifier.py#L45](../../../lerobot/src/lerobot/rewards/classifier/configuration_classifier.py#L45)，[processor_classifier.py#L59](../../../lerobot/src/lerobot/rewards/classifier/processor_classifier.py#L59)）。

## 2. 模型结构与信息流

多路相机共享同一个卷积神经网络（CNN）主干，各自使用独立的空间池化层和投影层。主干以相同的方式提取各视角的局部特征，池化层则为各自画面中的不同区域分配权重。下表列出默认网络结构、预处理与优化参数（[modeling_classifier.py#L143](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L143)，[configuration_classifier.py#L27](../../../lerobot/src/lerobot/rewards/classifier/configuration_classifier.py#L27)）。

| 配置项 | 默认值 | 含义 |
|---|---|---|
| `model_type`、`model_name` | `cnn`、`lerobot/resnet10` | 视觉主干类型与预训练权重来源 |
| `num_cameras`、`num_classes` | 2、2 | 相机数与类别数 |
| `image_embedding_pooling_dim` | 8 | 每个通道的空间核数 |
| `latent_dim`、`hidden_dim` | 256、256 | 单路 CNN 投影维度与分类头隐藏维度 |
| `dropout_rate` | 0.1 | 相机分支与分类头的 Dropout 概率 |
| `normalization_mapping`、`device` | `VISUAL: MEAN_STD`、`cpu` | 视觉特征按均值和标准差归一化，批次移至指定设备 |
| 优化器预设、`learning_rate` | AdamW、$10^{-4}$ | 优化算法与学习率 |
| `weight_decay`、`grad_clip_norm` | 0.01、1.0 | 权重衰减系数与梯度范数裁剪阈值 |

设单路相机的主干输出为 $X\in\mathbb R^{B\times C\times4\times4}$，其中 $C$ 为通道数。每个通道配有 $F$ 个空间核，每个核对该通道的 16 个空间位置加权求和，得到一个标量。记 $b,c,f$ 分别为样本、通道和空间核的索引，$h,w$ 为空间坐标，则池化结果为（[modeling_classifier.py#L66](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L66)）：

$$
e_{bcf}=\sum_{h,w} X_{bchw}K_{chwf},\qquad
K\in\mathbb R^{C\times4\times4\times F}.
$$

> [!NOTE] 多相机为何共享主干、独立空间池化并做晚期拼接
> 相比常规的全局平均池化（GAP），空间核 $K$ 为每个通道保留了 $4\times 4$ 网格上的位置选择性，使模型能区分物体是否落入目标区域而非仅识别其是否出现。各视角共享卷积主干可复用通用的边缘与纹理特征并减少参数，但不同机位中成功区域的空间坐标并不一致，因此须为每路相机分配独立的空间池化与投影层，再通过晚期拼接由分类头综合多视角证据以消解单视角遮挡（梯度更新边界见第 3 节）。

默认 $F=8$，因此每个通道在池化后保留 8 个分量。相机顺序由 `input_features` 中以 `observation.image` 开头的键依次确定。预测时，`predict` 将图像与相机分支严格一一配对，再沿特征维拼接各路输出。以默认双相机二分类为例，各层张量形状如下（[modeling_classifier.py#L190](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L190)）：

| 阶段 | 输出形状 | 运算 |
|---|---|---|
| 单路空间池化 | $[B,C,8]\rightarrow[B,8C]$ | 对空间维求和，展平通道维与空间核维 |
| 单路特征投影 | $[B,256]$ | Dropout、线性投影、LayerNorm、Tanh |
| 双路特征拼接 | $[B,512]$ | 按相机顺序拼接两个 256 维向量 |
| 分类头隐藏层 | $[B,256]$ | $512\rightarrow256$ 线性变换、Dropout、LayerNorm、ReLU |
| 二分类输出 | $[B,1]\rightarrow[B]$ | 线性投影后用 `squeeze(-1)` 去除末尾的单例维度 |

> [!WARNING] 相机配置与编码器接口
> 配置校验仅要求至少存在一个图像键，分类头首层却按 `num_cameras` 确定输入维度。相机数不符会导致拼接结果与线性层的输入维度不匹配；相机数相同但视角互换时，张量形状仍然正确。因此，更换相机时还应核对名称、顺序和取景范围。
>
> `SpatialLearnedEmbeddings` 从 `last_hidden_state` 读取通道在前的特征图，与空间核逐点相乘后对第 2、3 维求和。更换主干或输入分辨率后，常见的 `7×7` 特征图无法与固定的 `4×4` 核相乘。若改用 Transformer，单路特征直接取第一个 token 的隐藏向量，维度由 `hidden_size` 给出。

## 3. 训练目标与损失细节

二分类头为每组图像输出一个 logit $z$，经 Sigmoid 变换得到成功概率 $p=\sigma(z)$。给定图像，若标签 $y\in\{0,1\}$ 服从参数为 $p$ 的伯努利分布，则正样本的似然为 $p$，负样本的似然为 $1-p$。两种情形的负对数似然及其对 $z$ 的梯度可统一写为：

$$
\ell=-y\log p-(1-y)\log(1-p)=\log(1+e^z)-yz,\qquad
\frac{\partial\ell}{\partial z}=p-y.
$$

对正样本，梯度为 $p-1$，增大 $z$ 可降低损失；对负样本，梯度为 $p$，减小 $z$ 可降低损失。两种情况下，预测概率越接近标签，梯度的绝对值就越小。训练时直接从 logits 计算二元交叉熵，阈值 $0.5$ 仅用于统计分类准确率（[modeling_classifier.py#L246](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L246)）。

> [!NOTE] 正负类不平衡下的未加权损失与梯度偏移
> 未加权二元交叉熵的期望梯度直接受类别比例支配。正例仅占 $1\%$ 时，$z=0$（$p=0.5$）处负正样本期望梯度幅值比为 $99:1$；即使模型退化为恒输出 $p=0.01$（$z\approx-4.60$），损失仍由 $0.693$ 降至 $0.056$ 且准确率达 $99\%$，召回率却为 $0$。训练监控须跟踪正类精确率与召回率，必要时引入重采样或类别权重。

当类别数 `num_classes` 为 $N>2$ 时，分类头输出形状为 $[B,N]$ 的 logits。记第 $j$ 类的 logit 为 $z_j$，将标签转换为整数类号 $y$ 后，单样本的交叉熵为 $-z_y+\log\sum_j e^{z_j}$。两种分类任务均对批内损失取平均，准确率按百分数记录：

```text
forward(batch):
    图像, y ← 按配置提取各路图像和同一行的 next.reward
    特征 ← 在 no_grad 下逐路编码，沿特征维拼接
    logits ← 分类头(特征)
    if num_classes == 2:
        loss ← BCEWithLogits(logits.squeeze(-1), y) 的批均值
        预测类别 ← sigmoid(logits.squeeze(-1)) > 0.5
    else:
        loss ← 交叉熵(logits, y.long()) 的批均值
        预测类别 ← argmax(logits, 类别维)
    correct ← 预测类别与 y 相等的样本数
    total ← 批大小
    return loss, {accuracy: 100 × correct / total, correct, total}
```

> [!WARNING] 标签形状与类别含义
> 数据集写入时，形状为 `(1,)` 的数值特征会序列化为标量。二分类的 `predict` 将 logits 压缩为 `[B]`，`forward` 则直接传入浮点标签。若自建批次仍保留 `[B,1]` 的标签，计算损失时两者形状会不匹配。若 `next.reward` 包含惩罚或经过缩放，应先明确其与成功事件的对应关系，直接将连续奖励转为整数可能合并不同类别（[dataset_writer.py#L301](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L301)）。

> [!NOTE] 空间池化的梯度边界
> `_freeze_encoder` 冻结视觉主干，`_get_encoder_output` 还在 `no_grad` 下执行整个相机分支。因此，CNN 的空间核、投影层与归一化层虽含可学习参数，**分类损失只更新拼接后的分类头**。若要研究空间核的学习效果，须先调整梯度计算范围。`no_grad` 不会切换到评估模式，训练期间分支内的 Dropout 仍会改变送入分类头的特征（[modeling_classifier.py#L212](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L212)）。

## 4. 推理与闭环执行

在线推理分为类别判定与环境更新两步。`predict_reward` 从新观测 $o_{t+1}$ 中提取图像，二分类时仅在成功概率**严格大于** `success_threshold` 时返回 1，否则返回 0；多分类时直接返回概率最大的类号。环境处理器再根据返回值决定是否写入 `success_reward` 并结束回合（[modeling_classifier.py#L278](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L278)，[hil_processor.py#L644](../../../lerobot/src/lerobot/processor/hil_processor.py#L644)）。

| 环境参数 | 默认值 | 作用 |
|---|---|---|
| `success_threshold` | 0.5 | 二分类的成功概率阈值 |
| `success_reward` | 1.0 | 判定成功后替换本步原有奖励的数值 |
| `terminate_on_success` | `True` | 判定成功时将 `done` 置为真；关闭后保留原有结束标志 |

> [!NOTE] 假阳性在在线强化学习中的非对称放大效应
> 闭环中假阳性（FP）的代价远高于单步假阴性（FN）。单帧假阳性率 $q_{\mathrm{FP}}=0.01$ 在 $100$ 个非成功步上会累计至 $1-0.99^{100}\approx63.4\%$ 的误终止率，降至 $0.001$ 时仍约 $9.5\%$。假阳性会提前截断回合并将虚假高奖励写入回放池诱发策略投机，单步假阴性通常仅延后判定若干步，故部署阈值常高于 $0.5$。

**阈值示例**：若 $z=\log 4$，则 $p=0.8$。正标签对应的损失为 $-\log 0.8\approx0.223$，负标签对应的损失为 $-\log 0.2\approx1.609$。训练统计按 $p>0.5$ 将该样本判为成功；若部署阈值设为 0.8，在精确算术下概率恰好等于阈值，分类器返回 0，环境保留传入的奖励与结束标志。

> [!WARNING] 多分类的成功类号
> 环境处理器检查分类器返回的标量是否接近 1，绝对容差为 0.01。若预测概率最高的是类号 2，环境处理器会保留原有奖励与结束标志，不会因该预测而终止回合。因此，使用多分类模型时，应将需要触发成功事件的类别编码为 1。

## 5. 实现细节、局限与实验对照

> [!WARNING] 训练与真机推理的图像预处理差异
> 真机观测处理器 `VanillaObservationProcessorStep` 先为图像补齐批维，将通道移至空间维之前，再将像素值除以 255。环境随后依次执行按配置启用的裁剪与缩放、时间限制、夹爪处理和奖励分类，最后才统一处理批维与设备（[observation_processor.py#L71](../../../lerobot/src/lerobot/processor/observation_processor.py#L71)，[gym_manipulator.py#L448](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L448)）。
>
> 在线分类步骤直接调用模型，不会自动应用训练时的 `MEAN_STD` 归一化。若同一画面在离线验证和真机运行时的成功概率有系统性偏差，可分别记录两条路径在分类器入口处的像素值，核对裁剪范围、归一化统计量以及图像和模型所在的设备。

> [!NOTE] 检查点加载与自定义编码器
> 环境处理器加载检查点后，将模型移至指定设备并调用 `eval()`。若编码器依赖自定义代码，是否允许运行由当前加载调用的 `trust_remote_code` 决定。保存模型配置时会移除此选项，因此训练与在线环境须分别指定该设置（[hil_processor.py#L611](../../../lerobot/src/lerobot/processor/hil_processor.py#L611)，[rewards.py#L109](../../../lerobot/src/lerobot/configs/rewards.py#L109)）。

当正例仅占全部帧的 1% 时，始终预测失败也能达到 99% 的逐帧准确率。若成功会触发终止，一次过早的阳性判定就可能中断整个回合。选择部署阈值时，宜按完整回合划分训练集与验证集，在相同的验证回合上比较不同阈值下的误终止率和成功漏检率，分别衡量过早结束与遗漏成功事件的代价。

> [!NOTE] 为何须按完整回合而非按帧划分验证集
> 机器人控制循环中相邻帧的画面、光照与物体位姿高度相关。若按帧随机划分数据集，同一回合内几乎相同的连续帧会同时进入训练集与验证集，造成时间维数据泄漏：模型只需记忆背景或特定轨迹的局部纹理即可取得极高的验证指标，进而低估真机假阳性率并选出过于宽松的 `success_threshold`。按完整回合切分才能在未见轨迹上真实衡量误终止率与漏检率。

单帧判定适用于当前画面足以辨认成功状态的任务。若需观察一段运动才能判断物体是否从夹爪滑落，可对比阅读 [[algorithms/reward/robometer|RoboMeter 的前缀成功概率]]；若需为长示范的中间阶段估计进度，见 [[algorithms/reward/sarm|SARM]]。成功事件参与策略更新以及人类接管的机制见 [[algorithms/rl/hil|HIL-SERL]]，标准离线评分器的完整清单见 [[architecture/training/rewards|奖励模型与分数存储]]。
