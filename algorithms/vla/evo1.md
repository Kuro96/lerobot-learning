# Evo-1：用两阶段训练把图文表示接到整段动作
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/fast|下一章：π0-FAST]]

从一张桌面照片和一句“把杯子移到盘子旁边”预测 50 步动作，模型要同时处理两个尺度的问题：哪只杯子、哪只盘子，以及手腕怎样在 50 个时刻连续运动。Evo-1 先用 InternVL3 得到整段图文表示，再让每个带噪动作查询它。沿着本地代码看，最能解释这一设计的地方是：**50 个动作查询在哪一步开始交换信息？**

[Evo-1 论文](https://arxiv.org/abs/2511.04555)把保留视觉语言语义、交叉调制和两阶段训练联系起来。[作者项目页](https://mint-sjtu.github.io/Evo-1.io/)强调可以从已有视觉语言模型出发学习机器人任务。LeRobot 0.7.2 把这条路径拆成 `Evo1Policy` 管输入与损失，`Evo1Model` 连接嵌入器与动作头，`FlowmatchingActionHead` 估计整段动作的速度。跟踪一次前向就能找到跨时间耦合、可训练参数和执行频率各自的位置。

## 先固定观测和动作的含义

考虑一个批量 $B=2$，每条样本有两路 RGB、8 维状态和 7 维动作，采用 [Evo1Config 的默认网络尺寸](../../../lerobot/src/lerobot/policies/evo1/configuration_evo1.py#L35)。记视角上限 $V=3$、动作块长 $T=50$、内部状态和动作宽度 $D_s=D_a=24$、图文宽度 $E=896$。数据集的 [时间偏移](../../../lerobot/src/lerobot/policies/evo1/configuration_evo1.py#L255) 为观测 `[0]`、动作 `[0,…,49]`。若传入带时间轴的状态或图像，策略取最后一帧。

| 阶段 | 本例张量 | 该步保留的信息 |
|---|---|---|
| 输入流水线 | 状态 `[2,8] → [2,24]`；动作 `[2,50,7] → [2,50,24]` | 右侧补零，动作同步得到同形布尔掩码 |
| 策略整理 | `pad.time.action` 为 `[2,50]` | 轨迹外的整行全部失效 |
| 图像批处理 | `[6,3,448,448]`，视角掩码 `[2,3]` | 每个样本按视角次序连续放置，末尾补缺失视角 |
| 图文融合 | `[2,L,896]` 与 `[2,L]` | $L$ 包含图像占位符、文字及批内补位 |
| 动作条件 | `[2,L+1,896]` | 末尾追加一个连续状态 token |
| 速度预测 | `[2,50,896] → [2,896] → [2,1200]` | 一次读出 $50\times24$ 个标量 |
| 逐步执行 | 策略 `[2,24]`，后处理 `[2,7]` | 在完整 24 维上反归一化后裁剪 |

### 先补零，为什么归一化之后仍为零

[处理器工厂](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L409) 先补批维和向量宽度，再归一化、迁移设备。模型内部处理图像，流水线的视觉归一化默认是 `IDENTITY`。状态和动作默认走 `MIN_MAX`。假设某一关节训练范围为 $[10,30]$，观测 15 变成 $2(15-10)/(30-10)-1=-0.5$。补出的维度另有 [统计量填充值](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L248)：`min=-1,max=1`，所以零仍为零。若给这些维度复用上述关节范围，零会被错映到 $-2$。

动作与状态的掩码处理有一处区别。[动作补宽步骤](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L125) 在原形状上创建或核对 `action_mask`，补出的位填假。[状态补宽步骤](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L77) 只补数值。若另传 `state_mask`，它须匹配 [策略看到的状态形状](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L212)，即本例 `[2,24]`；传 `[2,8]` 会报错。状态掩码用于置零，动作掩码还参与损失。

[训练动作整理](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L249) 要求时间轴正好为 $T$，只在 $T=1$ 时接受二维动作掩码。它将维度掩码与 `~pad.time.action` 逐元素相交。若第二条轨迹剩 8 步，有效标量数为 $8\times7=56$。数据集仍应提供完整长度及补位标志；直接传 8 步短数组会在这里失败。

### 相机少一路，序列会短多少

[相机收集](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L363) 按配置的视觉特征顺序取图像；未声明相机时才从批中按键排序。配置相机数超过上限在 [策略初始化](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L42) 就会失败。仅声明两路且都在场时，视角掩码为 `[真,真,假]`。若声明了三路却缺一路，须有足够的 `empty_cameras` 额度。现有图像会往前紧排；缺的是中间相机时，后面的图像也会换编号。相机对应关系在这里就可能发生偏移。

[InternVL3Embedder](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L64) 接收 $[0,1]$ 图像，乘 255 转为 8 位无符号像素，双三次缩放到正方形，再转回浮点。它在归一化前补空图，按 ImageNet 均值和标准差归一化，最后把样本和视角轴合并。空图归一化后有非零值，真正阻止它参与注意力的是后面的 token 掩码。

每个视角对应一幅图块。[提示构造](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L231) 依次加入 `Image-1:` 等标题、图像起止标记和若干图像上下文 token，最后追加任务。每幅图的 token 数取自检查点 `image_seq_length`。按 [InternVL3-1B-hf 配置](https://huggingface.co/OpenGVLab/InternVL3-1B-hf/blob/014c0583a0d4bedf29fbe2dbff4f865eb998e171/config.json) 的 256 计算，三幅图占 $3\times256=768$ 个上下文位置。即使只有两路可见，仍要给 768 个位置留预算；`max_text_length=1024` 余下的 256 个位置还要容纳标题和分隔符。

[缺图处理](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L295) 把每路有效位重复 256 次，用图像占位符的累计序号索引，清掉缺图的上下文位。标题和分隔符仍在。若截断切到了图像占位符，[数量核对](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L325) 会报错；若只截掉末尾任务词，占位符数量仍然正确。排查长指令中的颜色、方向词失效时，应检查分词后的末尾。输入分辨率也须匹配 [检查点原生尺寸](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L160)，以使占位符和视觉特征对齐。

## 两个阶段到底训练了什么

[作者训练说明](https://github.com/MINT-SJTU/Evo-1#-3-start-training)把第一阶段描述为训练整合模块和动作专家，第二阶段联合微调。要在本地确定某个参数何时更新，可以从 `[语言模型, 视觉塔, 多模态投影, 动作头]` 四组参数出发。

| 本地阶段 | 语言模型 | 视觉塔与 `multi_modal_projector` | 动作头（含状态、动作编码与输出） |
|---|---|---|---|
| `stage1`，默认 | 冻结 | 冻结 | 训练 |
| `stage2` | 训练 | 训练 | 训练 |

[阶段默认值](../../../lerobot/src/lerobot/policies/evo1/configuration_evo1.py#L125) 默认覆盖从旧检查点恢复或手工传入的 `finetune_*` 标志。手调分支先关 `apply_training_stage_defaults`，并使 `finetune_vlm` 等于语言和视觉开关的逻辑或。[实际设置参数的代码](../../../lerobot/src/lerobot/policies/evo1/evo1_model.py#L204) 将多模态投影归入视觉分支。复现论文时若仅凭“整合模块”一词解冻这个投影，就改变了第一阶段的梯度路径。

记图文编码器为 $C_\phi$、动作头为 $v_\theta$。第一阶段相当于把 $C_\phi(o,q)$ 视为固定特征，先拟合 $\theta$。本地通过 [维持嵌入器的评估模式](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L351) 和 [关闭梯度、分离输出](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L408) 实现。第二阶段允许

$$
\frac{\partial L}{\partial\phi}
=\frac{\partial L}{\partial v_\theta}
  \frac{\partial v_\theta}{\partial C_\phi}
  \frac{\partial C_\phi}{\partial\phi}.
$$

这样能推迟随机初始化的动作头对语义特征的影响。两阶段使用同一速度目标，切换发生在 [载入第一阶段权重开始第二次训练](../../../lerobot/docs/source/evo1.mdx#L93) 时。默认还将语言层列表截到前 14 层，见 [嵌入器构造](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L171)。第二阶段“全量”针对保留下来的网络。优化器只收集可训练参数，偏置及归一化参数进入 [零权重衰减组](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L166)。

## 跨时间信息在哪里汇合

默认取 [最后一层全部图文隐藏状态](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L351) 和有效掩码。若 `return_cls_only=true`，实现按位置找最后一个有效 token，取其 `[B,E]` 向量。缺图会在序列中间留下空洞，因此“有效数减一”可能指向错误位置。[动作头准备条件](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L316) 时把池化结果恢复为单 token，追加状态后只剩两个可读位置；默认则有 $L+1$ 个。有效掩码在传给交叉注意力前取反，真表示忽略该键。

[论文第 3.2.3 节和图 6 的模块 A](https://arxiv.org/html/2511.04555v1#S3.SS2.SSS3) 把整合写成第 14 层特征与状态的拼接。本地具体做法是先用 [状态 MLP](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L228) 把 24 维映射为 1024 维再映射为 896 维，增加一个长度为 1 的序列轴，最后沿 token 轴拼接。直接把原始 24 维追加到每个图文向量会得到 920 维，和交叉注意力要求的 896 维不匹配。

对于 $T>1$，[动作编码器](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L134) 先把每步的 $D_a$ 维向量映到 $E$ 维，加入表示**块内位置** $i$ 的正余弦编码，再经两层投影。`num_categories>1` 时，[类别专用线性层](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L64) 按 `embodiment_id` 选择权重，每条样本的编号扩展到全部 $T$ 步。状态编码器和输出 MLP 也按类别选择；中间的注意力块共享。增加一个类别需要为这些映射提供新参数和对应数据。

令 $C$ 为附带状态的上下文，$\tau(t)$ 为表示**流时间**的向量。[BasicTransformerBlock](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L156) 的计算为

$$
R_i=H_i+\operatorname{MHA}(\operatorname{LN}_1(H_i),C,C),\qquad
H_i'=R_i+\operatorname{FFN}(\operatorname{LN}_2(R_i)+\tau(t)).
$$

默认 8 层、每层 8 个头，每头宽 $896/8=112$，前馈中间宽度 $4E=3584$。查询来自动作，键和值始终来自同一个 $C$。固定 $C,t$ 后，改变第 17 步输入，在这组块中只会改变第 17 步的表示。这里的时间条件直接加在前馈之前；阅读论文“交叉调制”这个概括时，可以用这两条等式核对具体运算。

真正跨步的操作在 [整段读出](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L388)。最后归一化后，按时间展平再投影：

$$
p=W_{\rm pool}[H_0;\ldots;H_{T-1}]+b
=\sum_{i=0}^{T-1}W_i H_i+b,\qquad
\hat v=\operatorname{MLP}_{\rm embodiment}(p)\in\mathbb R^{TD_a}.
$$

因此每步输出都可受第 17 步影响。代价也很具体：本例 `seq_pool_proj` 是 $44\,800\to896$，仅权重就有 $40\,140\,800$ 个数；最终输出层是 $1024\to1200$。[这些层在构造时确定](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L207)。把 `chunk_size` 改到 25 会同时改变池化输入宽度和最终输出宽度，旧权重形状不再匹配。若目的只是更早观察场景，应调整 `n_action_steps`。$T=1$ 有独立分支，使用单次线性投影并跳过展平池化。

## 为何这里的速度是动作减噪声

`Evo1Model.predict_action` [按是否给出 `actions_gt` 分流](../../../lerobot/src/lerobot/policies/evo1/evo1_model.py#L141)。训练时，动作头取均匀噪声 $Z\sim U[-1,1)$，用动作掩码同时清掉目标 $A$ 和噪声的无效位。[采样时刻](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L356) 来自 $\mathrm{Beta}(2,2)$，随后截到 $[0.02,0.98]$，时间编码索引为 $\lfloor999t\rfloor$。[共享流匹配函数](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L188) 在这里采用 `NOISE_AT_ZERO`：

$$
X_t=(1-t)Z+tA,\qquad U_t=A-Z.
$$

取某关节 $Z=-0.6,A=0.2,t=0.25$，则 $X_t=-0.4$，时间索引 249，目标速度 $0.8$。若预测 $0.5$，平方误差 $0.09$。动作头返回展平预测与实际采样噪声，外层 [Evo1Policy.forward](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L448) 转到 32 位浮点，再计算目标和损失。与 [[algorithms/vla/dm05|DM0.5]] 对照时，要同时翻转时间端点和速度符号，推导见 [[algorithms/foundations/flow|流匹配的两种时间方向]]。

设第 $b$ 条有效元素上的平方误差和为 $S_b$，有效数为 $n_b$。[两种归约](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L431) 分别返回

$$
L_{\rm none,b}=S_b/\max(1,n_b),\qquad
L_{\rm mean}=\frac{\sum_b S_b}{\sum_b\max(1,n_b)}.
$$

本例两条分别有 350 和 56 个有效标量。若各自平均误差为 0.1 和 0.5，默认返回 $(35+28)/406\approx0.1552$；对 `none` 的结果再取算术平均得到 0.3。`active_action_dims` 日志为 $(350+56)/2=203$，计入了时间轴。按样本重新加权训练时，应明确想保留哪一种分母。

## 从均匀噪声走回控制器

[动作头推理](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L425) 接受显式噪声 `[B,T,D_a]`，本例最后一维须为 24。策略按环境动作特征构造有效维掩码，每轮都对输入和预测速度施加它。图文嵌入只算一次，随后默认 $N=32$ 次：

$$
t_i=i/N,\qquad X_{i+1}=X_i+\hat v_\theta(X_i,C,\lfloor999t_i\rfloor)/N,\quad i=0,\ldots,N-1.
$$

若上例沿途速度恰好恒为 0.8，每轮增加 0.025，32 轮后从 $-0.6$ 到 $0.2$。实际推理每轮重新查询网络。第一轮索引 0，最后一轮 967，终点不再额外求值。若启用实时分块，须经 [predict_action_chunk](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L481) 传入延迟或上块余量；[共享积分器](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L382) 为 RTC 换算时间和速度方向，详见 [[algorithms/control/rtc|实时分块的引导过程]]。

普通 [select_action](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L529) 把前 `n_action_steps` 个向量入队，逐次弹出，仍是补宽后的动作。[输出流水线](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L421) 先反归一化，再裁到 `postprocess_action_dim` 或动作特征宽度，随后可选 [夹爪二值化](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L172)。默认关闭；开启且沿用阈值时，第 7 维严格大于 0.5 返回 $-1$，恰为 0.5 返回 $+1$。阈值作用在反归一化后的单位上。

[本地作者格式 LIBERO 示例](../../../lerobot/docs/source/evo1.mdx#L296) 用 14 步重规划、7 维裁剪和夹爪二值化；原生数据集示例还有不同的相机键。[重载处理器](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L326) 会重建批转换、补齐统计量并重设动作后处理。迁移已有模型时，若动作曲线合理却夹爪反向，优先核对动作空间和阈值两侧的取值；若方向和目标都错，再查图像顺序及任务截断。需要比较不同分块方案的重规划代价，可接着看 [[algorithms/control/scheduling|推理与执行调度]]。
