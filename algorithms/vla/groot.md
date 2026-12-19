# GR00T N1.7：一块 40 × 132 的输出，怎样变成机器人的下一步？
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/xvla|下一章：X-VLA]]

假设一个 LIBERO 检查点的动作头生成 40 步，每步 132 个数，`libero_sim` 的 `delta_indices` 长度是 16，环境接收 7 维动作，策略配置仍是 `chunk_size=n_action_steps=40`。一次预测会返回 `[B,16,7]`，同步队列只取前 8 步。第 7 维若是解码后的夹爪值 0.8，默认送给环境的是 −1。要解释这四次变化，得沿着同一条数据流追踪**机体编号、有效位置、统计量和执行时刻**。

[GR00T N1 白皮书](https://arxiv.org/abs/2503.14734)给出视觉语言推理与连续运动生成分工的思路。[N1.7 模型卡](https://huggingface.co/nvidia/GR00T-N1.7-3B)对应本章这一代权重。LeRobot 0.7.2 在仓库内实现 `GR00TN17`、Qwen3-VL 包装和动作头；整条调用见 [`forward` 与 `get_action`](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L895)。理解动作的坐标和时间基准可先读 [[algorithms/training/actions|动作表示]]。

## 两份配置分别决定什么

`GrootConfig` 管策略接口、数据采样和微调选项。`base_model_path` 指向原始模型，默认 `nvidia/GR00T-N1.7-3B`；带 `type` 的 LeRobot 配置走保存策略的加载路径。原始配置识别会检查模型名、架构等字段，识别出 N1.5 或旧 Eagle 特征时拒绝加载。旧的 `chunk_size=50`、`max_action_dim=32` 等特定值会被重映射为 40 和 132。[版本识别](../../../lerobot/src/lerobot/policies/groot/configuration_groot.py#L216)和[初始化迁移](../../../lerobot/src/lerobot/policies/groot/configuration_groot.py#L410)解释了为什么重放旧命令会改变形状。

`GR00TN17Config` 管模型内部。以下数字采用[模型默认表](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L83)，实际加载时检查点可覆盖。动作头最多区分 32 个机体，原生状态宽度和动作宽度都是 132，`action_horizon=40`。`GrootPolicy` 把解冻和采样选项传给本地模型，未显式设置的 `num_inference_timesteps`、`rtc_ramp_rate` 沿用检查点。[装配入口](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L92)与[权重加载](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L919)分开处理。

还有一组决定物理含义的文件。[原始检查点处理器](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L168)按本地路径读 `processor_config.json`、`statistics.json` 和 `embodiment_id.json`，再用 `embodiment_tag` 选视角、动作组、有效长度、数值范围和编号。模型加载器能下载权重；这里读文件用的是配置中的路径。排查 Hub 标识符与本地目录的差异时，先看这一步是否取得了对应机体的配置。已保存的 LeRobot 管线另走[处理器恢复与重新连接](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L474)。

## 从两个相机到两种交叉注意力

以一帧主相机和一帧腕部相机为例。`GrootN17PackInputsStep` 按检查点顺序匹配相机，`wrist_image` 可匹配 `image2`。部分匹配时只保留匹配项；全部失配时会告警并改用全部相机的字母序。因而视角顺序颠倒时，张量形状仍可能完全正确。[相机匹配](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1533)

每路图像转成 `uint8`，[对齐时间轴](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1316)时保留最近几帧，帧数不足就把首帧复制到左侧，再沿视角轴堆成 `[B,T,V,H,W,3]`。编码器按先时间、后视角的顺序展开每个样本：两时刻、两路相机得到 `主0、腕0、主1、腕1`。同一顺序用于构造用户消息里的图像占位和实际图像列表，文字放在最后。启用 Albumentations 路径且处于可求梯度的训练阶段时，同一样本各帧共用随机裁剪位置。缺少尺寸配置时，工厂提供 `230×230` 裁剪与 `256×256` 目标尺寸。见[打包](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1822)、[尺寸选择](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1197)和[消息与图像的排列](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L2062)。

Qwen 处理器输出 `input_ids`、`attention_mask`、`pixel_values`、`image_grid_thw` 等。令含图像位置和补齐位置的总长度为 $L$。Cosmos-Reason2-2B 主干默认保留前 16 层语言解码器，抓取末个保留层在最终归一化**之前**的输出 `[B,L,2048]`。本地包装会补多模态类型标记；若位置计算产生三行时空位置，还会复制首行到前面。抓取层输出和补位置行是为了保持不同 Transformers 版本下的输入语义。[裁层和冻结](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L311) · [位置与特征提取](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L394)

动作头先对这些特征做 LayerNorm 和默认 4 层自注意力。设 $P$ 表示有效位置，$I$ 表示 token ID 为图像 ID 的位置。默认 `AlternateVLDiT` 共 32 块，`attend_text_every_n_blocks=2`，按从零开始的块号重复以下周期：

| 块号 | 查询来自哪里 | 键和值来自哪里 |
|---|---|---|
| 0、4、8… | 状态与动作序列 | $P\land\neg I$，含指令和有效特殊标记 |
| 1、3、5… | 状态与动作序列 | 同一状态与动作序列 |
| 2、6、10… | 状态与动作序列 | $P\land I$，图像位置 |

这里选择的是**已融合特征中的位置**。例如取非图像位置时，语言表示已经经过视觉语言主干和动作头的视觉语言自注意力。若调节间隔 $n$，每个偶数块在块号能被 $2n$ 整除时选非图像位置，其余选图像；设为 1 会让所有交叉注意力块都选非图像位置。[掩码与块分派](../../../lerobot/src/lerobot/policies/groot/action_head/cross_attention_dit.py#L342)

## 机体编号怎样改变同一个动作

`embodiment_tag` 在打包时映射成 `[B]` 的整数编号。[内置映射](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L113)中 `libero_sim` 是 2，`new_embodiment` 是 10；检查点可提供自己的映射表。未匹配的键默认取 0，单次打包把同一编号填满批次。[编号生成](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1947)和[分机体线性层](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L178)之间的关系是

$$
Y_b=X_bW_{e_b}+b_{e_b},\qquad
W\in\mathbb R^{32\times d_{\rm in}\times d_{\rm out}}.
$$

例如状态编码器第一层从 `[32,132,1024]` 中按编号取矩阵。换一个编号，即使关节读数和视觉输入完全相同，投影也会改变。编号同时选择动作编码器和速度解码器的权重；中间的大型 DiT 共享。[[algorithms/vla/xvla|X-VLA]] 也按域选择两端投影，还把域软提示追加到共享序列中。

| 默认路径 | 形状与运算 |
|---|---|
| 状态 | `[B,S]` 归一化、补零到 `[B,1,132]`，分机体 MLP 经 1024 维得到 `[B,1,1536]` |
| 带噪动作 | `[B,40,132]` 投影至 1536 维，和同宽正弦时间编码拼接，经分机体投影、Swish、再投影，加动作位置嵌入 |
| DiT | 拼接成 `[B,41,1536]`，32 个头各 48 维；时间还调制块内归一化，输出 `[B,41,1024]` |
| 解码 | 分机体 MLP 输出 132 维，只取末 40 个位置作为速度 `[B,40,132]` |

见[动作与时间编码](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L233)、[动作头构造](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L474)和[前向拼接](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L583)。处理器要求原始状态为二维，动作头又校验历史长度；直接把多帧状态堆到批次里会在这两处之一失败。状态丢弃也有两处：处理器可按检查点概率把整条输入状态置零；动作头训练时默认以 0.2 的概率清零编码后的状态特征。MLP 有偏置，两个操作的结果有区别。[输入状态处理](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1843)

## 速度损失为什么只算 112 项

训练样本的时间索引由 `min(chunk_size, 机体动作长度)` 决定，读不到长度时用 40；`drop_n_last_frames` 取采样长度减一。[时间索引](../../../lerobot/src/lerobot/policies/groot/configuration_groot.py#L532)以外，打包器仍要处理短块：先归一化，再补时间和通道。令 $H_v$ 为输入长度、机体有效长度、打包长度三者的最小值，$D$ 为真实动作宽度，则

$$
M_{bhd}=\mathbf1[h<H_v]\,\mathbf1[d<D]\,\mathbf1[\text{该时刻非补齐帧}].
$$

`pad.time.action` 或后备的 `action_horizon_is_pad` 会进一步关闭相应行。训练的 `action_mask` 是三维；无标签推理时构造的是二维时间掩码。[掩码生成](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1899)

对每个样本抽 $u\sim\mathrm{Beta}(1.5,1)$，取 $t=0.999(1-u)$，将 $k=\lfloor1000t\rfloor$ 送入网络。记归一化动作是 $A$，独立高斯噪声是 $\epsilon$。本地明确传入 `NOISE_AT_ZERO`，对线性插值求导就得到训练标签：

$$
X_t=(1-t)\epsilon+tA,\quad v^*=A-\epsilon,\quad
\mathcal L=\frac{\sum_{bhd}M_{bhd}\big(v_\theta(X_t,k)_{bhd}-v^*_{bhd}\big)^2}
{\sum_{bhd}M_{bhd}+10^{-6}}.
$$

开头的单样本算例有 $16\times7=112$ 个受监督标量。若末两帧被标为补齐，则剩 98 个；其中一项误差为 2，其他误差为 0，损失约为 $4/98=0.04082$。分母在整个批次上求和，有效项多的样本权重更大。动作掩码乘在逐项平方误差上；DiT 的序列仍包含补齐位置，且插值会给这些位置加噪。[采时与损失](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L565) · [插值符号](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L246)

默认微调冻结语言和视觉主干，更新状态/动作投影、位置嵌入、DiT 和视觉语言特征处理层。`tune_top_llm_layers` 可单独放开保留层的末几层。策略默认保留 FP32 参数，前向开启 BF16 自动混合精度；AdamW 预设学习率 $10^{-4}$，权重衰减 $10^{-5}$，偏置与归一化参数单独免衰减。[动作头解冻范围](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L531) · [参数分组](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L131) · [优化器和预热](../../../lerobot/src/lerobot/policies/groot/configuration_groot.py#L503)

## 从四次积分到八步执行

`predict_action_chunk` 先过滤训练标签。`get_action` 只算一次视觉语言和状态特征，默认从 `[B,40,132]` 噪声起步，四次依次使用时间桶 0、250、500、750。每次重算带噪动作特征和 DiT，更新 $X\leftarrow X+\frac14 v_\theta$。外部传入的 `noise` 也须对应模型原生形状。把 `n_action_steps` 从 40 改为 8 会缩短返回块，积分仍在原生宽度和长度上进行。[特征复用与积分](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L654)

开头的例子可以逐层还原：

1. [预测长度上界](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L325)取可用长度、检查点动作长度、`chunk_size`、`n_action_steps` 的最小值，得到 16。[策略切片](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L534)再取 `output_features[action]` 指定的前 7 维。
2. [执行长度](../../../lerobot/src/lerobot/policies/groot/configuration_groot.py#L188)在读到 `libero_sim` 的检查点长度后再限制为至多 8，`select_action` 入队 8 步并逐次弹出。若只给出机体名而读不到 `delta_indices`，这里没有 8 步上界。
3. 原生解码器按检查点组序反归一化；`action_decode_transform=auto` 对 `libero_sim` 启用[标量夹爪变换](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L2244) $g'=-\operatorname{sign}(2g-1)$。所以 $0.2,0.5,0.8$ 分别得到 $+1,0,-1$。若上层已转换，显式 `none` 可关掉这一步。

接入 [[algorithms/control/rtc|实时分块]] 时，上一块尾部可以初始化本块前缀。冻结长度取延迟步数并夹到重叠长度内；冻结段速度乘 0，过渡段按 $(1-e^{-rs})/(1-e^{-r})$ 逐步放开，默认 $r=6$。包装器把跨批次、跨通道均为零的尾行当作补齐移除，真实全零尾动作也会被截掉。[前缀构造](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L408) · [速度权重](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L675)

## 反例：相对动作逐步解码会换掉参考点

假设预测时关节读数为 10，未来目标为 11、13。原生 `non_eef` 相对动作是 `[1,3]`，两项都相对 10。若执行第一步后改用新读数 11 解码第二项，就会得到 14；若第二步的统计范围也沿用第一步，还会多出一次尺度偏差。

原生训练按组减去当前原始状态，以每个未来时刻自己的 `min/max` 映射到 $[-1,1]$。即使启用 `use_percentiles`，[动作统计选择器](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L2203)也只对绝对动作组选 `q01/q99`。例如可通过 `relative_exclude_joints` 保留绝对夹爪，同时按未来步归一化各关节差值。[按组转换和归一化](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1616)

没有可用检查点统计时，工厂会尝试用保留时间轴的相对统计或从数据集计算。原生分组还需[数据集中的动作通道名](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L969)。[统计计算](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L643)遇到包含补齐帧的块会整块剔除，每个未来时刻至少要有两个有效样本。已有绝对统计且启用相对动作时，通用回退路径会以绝对统计缩放差值并告警。[统计来源](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1120) · [回退条件](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1232)

正确顺序是：预处理观测并缓存原始状态 → `predict_action_chunk` → 立即对三维整块做后处理 → 排队执行绝对动作。`use_relative_actions=True` 时，[`select_action`](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L547)直接拒绝调用，[原生 RTC 前缀](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L377)也停用。原生相对解码器会拒绝二维输入，缺少匹配的原始状态也会报错。另一个边界在训练与部署之间：训练转换只接受 `non_eef` 相对组；[解码器](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L2366)还支持 `eef` 的 `xyz+rot6d`，通过[齐次矩阵相乘](../../../lerobot/src/lerobot/policies/groot/utils.py#L209)恢复绝对位姿。

新机体若能明确提供关节顺序、相机顺序及分组统计，这条路径能复用共享动作模型。接入时优先核对上述三个顺序和编号，再调整采样步数。外部依赖见 [`groot` 可选组](../../../lerobot/pyproject.toml#L237)：Transformers、Diffusers、dm-tree、数据集支持等；请求 FlashAttention 2 且导入失败时，[主干回退到 SDPA](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L277)。本地实现与处理器都随 LeRobot 提供，迁移旧模型时可对照 [N1.5 移除说明](../../../lerobot/docs/source/groot.mdx#L8)。
