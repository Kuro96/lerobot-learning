# 奖励分类器：从一组相机画面到成功事件
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/reward/index|奖励卷]] · [[algorithms/reward/sarm|下一章：SARM]]

夹爪把积木放入盒子，操作者按下成功键。训练时哪一帧得到正标签？部署后分类器在哪一帧有权结束回合？两处相差一个控制步就可能学到“手还在盒口时成功”。理解这个模型，先看录制循环，再看网络。

## 一行数据对应哪个时刻

[HIL-SERL 论文](https://arxiv.org/abs/2410.21845)把视觉成功判定放在人类可介入的强化学习系统中。这里聚焦 LeRobot 的 `reward_classifier`。它从已有的逐帧标签做监督学习；策略更新和人类接管见 [[algorithms/rl/hil|HIL-SERL]]。

1. 在真机处理路径，[InterventionActionProcessorStep](../../../lerobot/src/lerobot/processor/hil_processor.py#L517) 读遥操作事件，将本步成功写为浮点奖励。`terminate_on_success` 控制成功是否触发结束。关掉它可以继续采集成功后的画面；后续标签仍由各步事件决定。
2. [环境步进](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L569)执行动作，合并环境与动作处理器的奖励、结束标志，把新观察交给环境处理器。启用已有分类器时，它还可能改写这一步的奖励。
3. [录制循环](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L712)在步进前保存 $o_t$，步进后构造行 $(o_t,a_t,r_{t+1},d_{t+1})$。`next.done` 也包含截断；[分类器提取函数](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L223)取同一行的 `next.reward`。`next.success`、`next.done` 和奖励是[不同的键](../../../lerobot/src/lerobot/utils/constants.py#L47)。

例如，行 49 的动作刚好松爪，行 50 的画面才显示积木稳定落下。若行 49 的本步奖励为 1 且当场结束，训练看到的正样本是行 49 的画面。在线分类器对步进返回的新画面判断。对需要确认“已经放稳”的任务，先查成功键附近连续几帧的画面、奖励与结束标志，再决定采集时是否延长成功状态。对其他来源的数据集，应按其实际录制顺序重建对齐关系。

## 多相机特征怎样变成一个 logit

三个时间偏移属性都返回 `None`，所以每路图像通常为 `[B,3,H,W]`。相机按 `input_features` 中以 `observation.image` 开头的键顺序排列。`predict` 用严格配对把每路图像交给对应分支，再沿特征维拼接。首层线性层按 `num_cameras` 分配输入宽度；[配置检查](../../../lerobot/src/lerobot/rewards/classifier/configuration_classifier.py#L45)只要求存在图像键。更换相机时，名称、顺序、数量和取景范围都值得逐项对照。

默认 `model_type=cnn`、`model_name=lerobot/resnet10`。设一台相机输出 $X\in\mathbb R^{B\times C\times4\times4}$。每个通道有 $F$ 个空间核，聚合为

$$
e_{bcf}=\sum_{h,w} X_{bchw}K_{chwf},\qquad
K\in\mathbb R^{C\times4\times4\times F}.
$$

[SpatialLearnedEmbeddings](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L66) 读取 `last_hidden_state`，乘核后对第 2、3 维求和。以这个运算和核的轴序为准，输入是通道在前的特征图。默认 $F=8$，展平为 `[B,8C]`，经 Dropout、线性层、LayerNorm、Tanh 得到 `[B,256]`。换分辨率或骨干时要核对输出空间尺寸和 `last_hidden_state` 接口；常见的 `7×7` 特征图与这里写定的 `4×4` 核无法逐点相乘。

[各路 CNN 分支](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L143)共享骨干，分别构造空间池化和投影。Transformer 分支直接取第一个 token 的隐藏向量，维数取自 `hidden_size`。两路默认 CNN 拼成 `[B,512]`，[分类头](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L190)依次做 `512→256`、Dropout、LayerNorm、ReLU、输出投影。

**哪些参数真能得到梯度？** `_freeze_encoder` 冻结骨干；更关键的是，[`_get_encoder_output`](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L212) 在 `no_grad` 中运行整条相机分支，覆盖 CNN 的空间核、投影和归一化。即便那些参数声明为可学习，当前分类损失也只沿拼接后的分类头反传。`no_grad` 与 `eval()` 控制不同的行为：训练模式下分支中的 Dropout 仍会改变送入分类头的特征。若要研究可学习空间池化，应先确定梯度边界。

## 从条件似然到训练循环

二分类用单个 logit $z$，令 $p=\sigma(z)$，标签 $y\in\{0,1\}$。假定 $y$ 服从给定图像的伯努利分布，则负对数似然和梯度为

$$
\ell=-y\log p-(1-y)\log(1-p)=\log(1+e^z)-yz,\qquad
\frac{\partial\ell}{\partial z}=p-y.
$$

写入端把形状 `(1,)` 的数值特征[序列化成标量](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L301)。批量二分类的 logits 和浮点标签应同为 `[B]`。自制批若保留 `[B,1]`，对照 `predict` 末尾的 `squeeze(-1)` 和 `forward` 直接传入的标签。若 `num_classes=K>2`，输出 `[B,K]`，目标转为整数类号，损失为 $-z_y+\log\sum_j e^{z_j}$。把含惩罚或奖励缩放的连续回报当类别会改变标签含义。

```text
训练：从批中取配置指定的图像和 next.reward
      对各路图像提取无梯度特征，拼接后过分类头
      二分类 → 平均 BCEWithLogits；统计 p > 0.5 的准确率
      多分类 → 平均交叉熵；统计 argmax 的准确率
      返回标量损失与 accuracy、correct、total
在线：取新观测中的图像，用 predict_reward 得到离散值
      若结果为 1 → 写入 success_reward，按配置置 done
```

[训练入口](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L598)用 `reward_model.type=reward_classifier` 构建对象，[预处理器](../../../lerobot/src/lerobot/rewards/classifier/processor_classifier.py#L59)依配置与数据统计量处理输入、输出，再搬到设备。默认视觉为 `MEAN_STD`，优化器预设为 AdamW，学习率 $10^{-4}$、权重衰减 0.01、梯度裁剪 1.0，见[参数定义](../../../lerobot/src/lerobot/rewards/classifier/configuration_classifier.py#L27)。[训练前向](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L246)把准确率按百分数记录。正例占 1% 时，恒判失败也有 99% 准确率；建议按完整回合留出验证集，分别估计误终止率和成功漏检率。

## 阈值是控制逻辑的一部分

若 $z=\log 4$，则 $p=0.8$。正标签损失约 0.223，负标签约 1.609。训练统计把它记作成功；[二值推理](../../../lerobot/src/lerobot/rewards/classifier/modeling_classifier.py#L278)用严格大于，数学上阈值 0.8 时返回 0。部署可调 `success_threshold`，判断结果与 `success_reward` 分属两步。多分类路径直接返回最大概率类号；[环境处理器](../../../lerobot/src/lerobot/processor/hil_processor.py#L644)只把接近 1 的标量当成功，类号 2 不会触发终止。未命中时保留传入的奖励和结束标记。

真机接入还要对齐两条路径：

- [环境装配顺序](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L448)是可选裁剪缩放、时间限制、夹爪处理、奖励分类器，之后才是末尾的批维和设备处理。前面的 [VanillaObservationProcessorStep](../../../lerobot/src/lerobot/processor/observation_processor.py#L71) 已给图像加批维并除以 255。在线步骤直接调用模型，训练用的均值方差处理器没有在这一步自动重放。对比分数漂移时应核对实际像素数值和模型所在设备。
- [加载检查点](../../../lerobot/src/lerobot/processor/hil_processor.py#L611)将模型置为评估模式。编码器需要自定义代码时，信任决定来自当前调用，保存配置时[移除该选项](../../../lerobot/src/lerobot/configs/rewards.py#L109)。线上环境与训练配置各自持有这一决定。

如果“成功”需要观察一段运动才能辨认，例如物体是否从夹爪滑落，可对照 [[algorithms/reward/robometer|RoboMeter 的前缀成功概率]]。要给长演示的中间阶段赋值，见 [[algorithms/reward/sarm|SARM]]。本章分类器的接入点是环境事件；标准离线评分器的完整清单见 [[architecture/rewards|奖励模型与分数存储]]。
