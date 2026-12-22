# X-VLA：跨本体适配中的软提示与动作投影

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/dm05|下一章：DM0.5]]

X-VLA（[原论文](https://arxiv.org/abs/2510.10274)）通过可学习的连续向量（软提示）将机器人本体信息引入共享的策略 Transformer，每条样本的域编号同时决定所用的软提示和动作输入、输出投影。在动作生成上，GR00T 预测速度场，X-VLA 则根据图像、语言指令和本体状态，从带噪动作块中直接估计干净动作块。LeRobot 0.7.2 的训练入口为 `XVLAPolicy.forward`（[modeling_xvla.py#L435](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L435)）。

## 1. 输入输出与数据契约

记批大小为 $B$，补齐后的相机视角数为 $V$，图像高、宽为 $H,W$，指令分词并补齐后的长度为 $L$。策略根据当前帧的观测预测从该帧开始的连续 $T$ 步动作。每步动作在模型内部占 $D$ 维，动作空间 `action_mode` 决定各维的物理含义以及推理时返回的分量。下表采用 `XVLAConfig` 的默认值（[configuration_xvla.py#L90](../../../lerobot/src/lerobot/policies/xvla/configuration_xvla.py#L90)）。

| 输入或输出 | 张量形状 | 默认配置与含义 |
|---|---|---|
| 相机图像与有效掩码 | `[B,V,3,H,W]`、`[B,V]` | `n_obs_steps=1`；每个视角对应一个布尔值，`True` 表示有图像 |
| 语言指令 | `[B,L]` | `tokenizer_max_length=64`，从右侧补齐至 64 个 token |
| 本体状态 | `[B,32]` | `use_proprio=True`，按 `max_state_dim=32` 补零或截断 |
| 域编号 | `[B]` | `num_domains=30`，有效整数索引为 0 至 29，默认取 0 |
| 目标动作块 | `[B,T,D]` | `chunk_size=32`，时间偏移为 0 至 31；默认 `ee6d` 的动作维度为 20 |
| 执行动作 | 默认每步 `[B,20]` | `n_action_steps=32`，每次入队步数至多为 $T$ |

标准处理器先对任务指令分词，将图像转为浮点数并按 ImageNet 统计量归一化，再写入域编号。通用归一化步骤对图像、状态和动作均默认采用 `IDENTITY`，因此图像保留此前的 ImageNet 归一化结果，状态与动作保留输入时的数值尺度（[processor_xvla.py#L63](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L63)）。

任务文本描述操作目标，域编号负责选择与机器人本体对应的参数。策略在 `_get_domain_id` 中优先读取 `domain_feature_key` 指定的字段，若未指定或批次中缺少该字段，则读取 `domain_id`；两者均缺失时取全零向量。对于二维及以上的候选张量，策略按样本展平，仅取每条样本的第一项作为整数索引（[modeling_xvla.py#L387](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L387)）。

> [!WARNING] 多域训练中的编号覆盖
> `XVLAAddDomainIdProcessorStep` 从观测推断批大小，按 `[domain_id] * B` 写入同一编号。原始补充数据中的 `domain_id=[3,7]` 会被默认值 `[0,0]` 覆盖，即使配置了 30 个域，两个样本仍共用第 0 行提示。要分别选用域 3 和域 7，可将 `domain_feature_key` 指向独立字段，并核对处理器输出中该字段仍为 `[3,7]`（[processor_xvla.py#L374](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L374)）。

## 2. 模型结构与信息流

### 2.1 按域选择的动作投影与软提示

动作编码器将每一步的带噪动作与当前本体状态、正弦时间嵌入拼接。时间嵌入表示整块动作的噪声强度，因此与本体状态一样，由块内 $T$ 步共享。默认 `ee6d` 模式下，每步输入包含 20 维动作、32 维状态和 32 维时间嵌入，共 84 维。编码器将其投影到共享的 1024 维隐藏空间，解码器再将各步的隐藏表示映射回动作空间（[soft_transformer.py#L321](../../../lerobot/src/lerobot/policies/xvla/soft_transformer.py#L321)）。

| 参数 | 域编号的作用 | 默认配置下每个域的独立参数量 |
|---|---|---:|
| `action_encoder` | 选择动作、状态与时间的联合输入投影 | $84\times1024+1024=87\,040$ |
| `action_decoder` | 选择从隐藏表示到动作的输出投影 | $1024\times20+20=20\,500$ |
| `soft_prompt_hub` | 从形状为 `[30,32×1024]` 的表中取一行，拆成 $S=32$ 个 1024 维向量 | $32\times1024=32\,768$ |
| `vlm_proj`、`aux_visual_proj` | 两个投影各自在域间共享；启用 `use_hetero_proj` 后分别按域选择矩阵 | 0 |

设一次仿射投影的输入和输出维度分别为 $I,O$。按域投影层 `DomainAwareLinear` 将每个域的权重矩阵展平后存入嵌入表，按样本查表并恢复为 `[B,I,O]`。输入 `[B,T,I]` 与各自的权重矩阵相乘，再沿时间轴广播偏置，得到 `[B,T,O]`。同一批次内的样本由此可以使用不同的投影（[soft_transformer.py#L215](../../../lerobot/src/lerobot/policies/xvla/soft_transformer.py#L215)）。

> [!NOTE] 按域查表的向量化动机与参数量级
> `DomainAwareLinear` 将各域权重展平存入嵌入表再做批量矩阵乘，使混域批次无需按 `domain_id` 拆分即可一次前向完成，代价是每步需实例化 `[B,I,O]` 权重。单域的动作编解码与软提示合计仅 $140\,308$ 参数（30 域共约 $421$ 万），而 `vlm_proj` 与 `aux_visual_proj` 输入维 $F$ 远大于 84 与 20，故默认域间共享。

例如，固定图像、指令“夹起杯子”、关节状态和初始噪声，仅将 `domain_id` 从 0 改为 1。即使设置 `len_soft_prompts=0`，两次预测仍可能因动作投影不同而产生差异。若只微调软提示，模型通过注意力调整动作对观测的响应；同时微调两端投影，还能改变本体状态与动作在共享隐藏空间中的表示及其解码方式。

### 2.2 主视角与辅助视角的图文融合

图像预处理函数 `_prepare_images` 按配置顺序选取批次中实际存在的相机。若图像带有时间轴，则只取最后一帧；若启用等比缩放与填边，则先统一图像尺寸，再沿视角轴堆叠。缺少的视角统一在末尾补零，并将对应的掩码置为 `False`（[modeling_xvla.py#L355](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L355)）。

设视觉塔为每幅图像生成 $P$ 个视觉 token，每个 token 的特征维度为 $F$。X-VLA 在初始化时移除 Florence-2 的语言解码器，保留视觉塔与语言编码器。在 `forward_vlm` 中，第 0 路图像经语言编码器与指令融合，其余视角保留独立的视觉特征，直到进入策略 Transformer 才与指令交互（[modeling_xvla.py#L91](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L91)，[modeling_xvla.py#L160](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L160)）。

> [!NOTE] 为何仅第 0 路视角进入语言编码器
> Florence-2 预训练于单图配文本，仅将第 0 路送入语言编码器可维持单图分布，并将编码器序列长度控制在 $P+L$ 而非 $VP+L$。以第 2.3 节 $P=100,L=64,V=3$ 为例，长度由 $364$ 降至 $164$，二次注意力计算量缩小约 $4.9$ 倍；其余视角跳过语言编码器、改由策略 Transformer 融合，因此主视角须排在第 0 路。

| 阶段 | 输出形状 | 计算过程 |
|---|---|---|
| 多视角视觉编码 | `[B,V,P,F]` | 合并批次轴与视角轴，仅编码掩码为真的图像，再将特征填回全零张量的对应位置 |
| 主视角与指令联合编码 | `[B,P+L,F]` | 将第 0 路视觉 token 拼在指令嵌入之前，送入语言编码器 |
| 辅助视角重排 | `[B,(V-1)P,F]` | 将其余视角的特征沿序列轴依次拼接 |

> [!NOTE] 视角缺失与文本补齐
> 主相机缺失而腕部相机仍可用时，腕部图像会移至第 0 路，改由语言编码器与指令融合，尽管 $V$ 保持不变。整批有效图像数为 0 时，视觉编码会报错。图像掩码仅用于筛选进入视觉塔的图像，补零的视角仍占用序列长度，投影偏置与位置嵌入还可使相应特征变为非零。语言编码器使用全 1 注意力掩码，因而文本补齐 token 也参与图文编码。

### 2.3 双向注意力与序列长度

策略 Transformer 按动作、主视角与指令、辅助视角的顺序拼接投影结果，叠加绝对位置嵌入后，才在序列末尾追加 $S$ 个软提示。各提示向量取自同一行嵌入的不同切片，不再叠加这组位置嵌入（各槽位本身已是独立可学习参数，且不绑定位序可避免提示表示随前缀长度 $T+VP+L$ 变化而漂移）。由于自注意力双向可见，动作 token 从第一层起就能读取末尾的软提示（[soft_transformer.py#L375](../../../lerobot/src/lerobot/policies/xvla/soft_transformer.py#L375)，[soft_transformer.py#L126](../../../lerobot/src/lerobot/policies/xvla/soft_transformer.py#L126)）。

```text
[ T 个动作 token | P+L 个图文 token | (V−1)P 个辅助视觉 token ] + 绝对位置嵌入
                                ↓ 追加 S 个软提示
                 [B, T+VP+L+S, 1024]
                                ↓ 24 层双向自注意力（16 头，每头 64 维）
                 取前 T 个 token，归一化后按域解码 → [B,T,D]
```

位置表的长度约束为 $T+VP+L\leq\texttt{max_len_seq}$，自注意力实际处理的序列长度则为 $T+VP+L+S$。例如，取 $T=32,V=3,L=64,S=32$，若每个视角产生 $P=100$ 个视觉 token，则位置表需覆盖 $32+3\times100+64=396$ 项，加入软提示后共有 428 个 token 参与注意力计算。

> [!WARNING] 位置表超限
> 若每个视角改为 140 个视觉 token，位置表需覆盖 $32+3\times140+64=516$ 项，超过默认上限 512。长度检查发生在追加软提示之前，因此将提示数从 32 减至 8 仍会报错。应核对每幅图像的实际编码长度、补齐后保留的视角数及指令分词长度。

## 3. 训练目标与损失细节

### 3.1 噪声插值与干净动作估计

记单条样本经预处理后的目标动作块为 $A$，与其同形状的标准高斯噪声为 $\epsilon$。每批只抽取一个服从均匀分布的随机偏移 $u$，再按样本索引 $b=0,\ldots,B-1$ 等距分配噪声强度。同一动作块的各步共享时间 $t=t_b$，带噪输入 $X_t$ 由两个端点线性插值得到（[modeling_xvla.py#L209](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L209)）：

$$
t_b=(u+b/B)\bmod(1-10^{-5}),\qquad X_t=t\epsilon+(1-t)A.
$$

例如，取 $B=4,u=0.1$，四个样本的时间依次约为 0.10、0.35、0.60、0.85，因而同一批次能覆盖不同的噪声强度。X-VLA 在 $t=1$ 时以纯噪声为输入，训练目标为 $t=0$ 处的干净动作。作为对照，[[algorithms/vla/groot|GR00T 的速度目标]]采用相反的时间方向，纯噪声位于 $t=0$，网络预测从噪声指向动作的速度。

> [!NOTE] 分层时间采样与直接预测干净动作的动机
> 分层采样 $t_b=(u+b/B)\bmod(1-10^{-5})$ 在保持单样本边缘分布均匀的同时，使每批均匀覆盖各噪声强度并避开 $t=1$，降低小批次梯度方差。直接预测干净动作 $\widehat A$ 而非速度 $\epsilon-A$，令输出留在物理动作空间，才允许第 3.2 节在同一向量上并行施加位姿 MSE 与夹爪二元交叉熵（若改测速度，二值夹爪混入高斯噪声后变为无界实数）。

动作空间的预处理函数 `action_space.preprocess` 分别处理本体状态和 $X_t$，策略 Transformer 据此输出干净动作估计 $\widehat A$。损失函数 `compute_loss(pred_action, action)` 将预测与原目标 $A$ 比较，按动作空间规定的通道分组计算各项误差。策略层直接将返回的所有损失项相加，得到用于反向传播的标量。

> [!WARNING] 时间补齐也参与损失归约
> 策略层把标签补齐或截断为 `[B,chunk_size,dim_action]`，时间维不足时在末尾补零。训练入口没有向损失函数传入 `pad.time.action`，因此即使 32 步中只有 24 步是真实标签，后 8 步也会影响均值。各动作空间对有效通道的筛选只作用于最后一维（[modeling_xvla.py#L410](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L410)，[modeling_xvla.py#L627](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L627)）。

### 3.2 双臂末端位姿与夹爪损失

默认动作空间 `ee6d` 为每条机械臂分配 10 维，依次表示 3 维位置、6 维旋转和 1 维夹爪命令。从 0 开始编号，两个夹爪对应索引 9 和 19。输入预处理将本体状态和带噪动作中的这两个通道清零，同时保留监督标签。训练时直接用夹爪 logits 计算二元交叉熵，推理结束后再用 sigmoid 转为概率（[action_hub.py#L113](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L113)）。

> [!NOTE] 为何 `ee6d` 在输入端清零夹爪通道
> 在 `ee6d`（及 `joint`）中，网络输出受二元交叉熵监督的无界夹爪 logits，`sigmoid` 仅在全部去噪结束后执行。若输入端不清零，训练时 $X_t$ 混合的是 $[0,1]$ 标签，推理重插值混入的却是无界 logits，造成分布失配；清零状态与带噪动作中的夹爪通道可消除该失配（`agibot_ee6d` 对连续夹爪做 MSE 且无 `sigmoid`，故保留输入）。

对第 $j$ 条机械臂，记位置和旋转的均方误差（MSE）分别为 $E^p_j,E^r_j$，夹爪的二元交叉熵为 $C_j$。每组误差先在批次、时间及组内分量上取均值。位置与旋转损失分别将两臂的均方误差相加后乘以各自的权重，夹爪损失则取两臂交叉熵的平均值：

$$
\mathcal L=500(E^p_1+E^p_2)+10(E^r_1+E^r_2)+\tfrac12(C_1+C_2).
$$

例如，两臂各位置分量的误差均为 0.01，各旋转分量的误差均为 0.1，则位置项为 $500\times2\times0.01^2=0.1$，旋转项为 $10\times2\times0.1^2=0.2$。若两个夹爪的 logits 均为 0，对应的预测概率均为 0.5，夹爪项为 $\ln 2$，总损失为 $0.1+0.2+\ln 2\approx0.9931$；可见 $500$、$10$ 与 $\tfrac12$ 的权重比正是用于抵消米制位置平方误差（$10^{-4}$ 量级）、旋转平方误差（$10^{-2}$ 量级）与交叉熵（$O(1)$ 量级）之间的尺度差距。

> [!NOTE] 单位与标签范围
> 位置单位由米改为毫米时，同一物理偏差的数值放大 1000 倍。若保持损失权重不变，位置平方误差项将放大一百万倍。夹爪采用二元交叉熵时，还应核对归一化后的标签是否落在 $[0,1]$ 内。不同控制器的旋转表示与夹爪约定见 [[algorithms/training/actions|动作表示]]。

### 3.3 不同动作空间的通道选择与权重

模型内部的动作维度相同，参与监督的通道及其权重仍可不同。例如，`franka_joint7` 和 `so101_bimanual` 都使用 20 维输出层，但分别只返回前 7 维和前 12 维。后者还将同一个关节的误差计入多组损失，因此各分量对总损失的贡献取决于它所参与的分组。

| `action_mode` | 模型动作维度 → 返回维度 | 输入处理、监督与输出 |
|---|---|---|
| `joint` | 14 → 14 | 输入夹爪通道 6、13 置零，两夹爪的平均二元交叉熵乘 0.1，其余关节共同计算 MSE；输出夹爪经 sigmoid 变换（[action_hub.py#L175](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L175)） |
| `agibot_ee6d` | 20 → 20 | 位置和旋转沿用 `ee6d` 的分组与权重，保留夹爪输入，夹爪 MSE 乘 10，输出连续值（[action_hub.py#L220](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L220)） |
| `franka_joint7` | 20 → 7 | 仅对前 7 维计算 MSE，推理时返回这 7 维（[action_hub.py#L270](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L270)） |
| `auto` | `max_action_dim` → 实际动作维度 | 从动作特征读取实际维度，仅对相应前缀计算 MSE；`max_action_dim` 默认 20，须能容纳全部真实通道（[action_hub.py#L345](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L345)） |
| `so101_bimanual` | 20 → 12 | 对全部 12 维、左臂 6 维、右臂 6 维和两个夹爪分别计算 MSE；夹爪输入置零，输出经 sigmoid 变换（[action_hub.py#L488](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L488)） |

以 `so101_bimanual` 的单样本、单时间步为例。若仅一个普通关节的误差为 1，其余误差为 0，则全体关节项和对应的单臂项合计为 $1/12+1/6=0.25$。若将单位误差移至夹爪，还需加上夹爪项 $1/2$，总损失为 0.75，相当于单个夹爪的单位误差权重是普通关节的 3 倍。两个单臂损失 `left_arm_loss` 和 `right_arm_loss` 均参与反向传播。

> [!WARNING] 状态维度与动作空间的匹配
> `so101_bimanual` 只接受 12 维或 20 维状态，统一输出 20 维。策略层先按 `max_state_dim` 整理状态，动作编码器也按该值确定输入维度，因此应设 `max_state_dim=20`，保留默认值 32 会在动作空间预处理时报错。`ee6d` 清零夹爪输入时需要访问状态索引 19，关闭本体状态会导致索引越界（[action_hub.py#L468](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L468)）。

## 4. 推理与闭环执行

生成一个动作块时，`generate_actions` 只计算一次图文与辅助视角特征，并在各轮迭代中复用同一份初始噪声。模型从全零动作估计出发，每轮将最新的干净动作估计与初始噪声重新插值，逐步减小噪声所占的比例。迭代次数 $N$ 由 `num_denoising_steps` 指定，默认为 10，小于 1 时按 1 次执行（[modeling_xvla.py#L252](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L252)）。

```text
generate_actions(图像, 指令, 状态, 域编号, N):
    条件特征 ← 编码主视角与指令，提取辅助视角特征
    ε ← 给定的初始噪声，或采样一次标准高斯噪声 [B,T,D]
    估计 ← 全零张量 [B,T,D]
    N ← max(1, N)
    对 i 从 N 递减到 1：
        t ← i / N
        X ← t × ε + (1 − t) × 估计
        状态输入, 动作输入 ← 动作空间预处理(状态, X)
        估计 ← Transformer(域编号, 条件特征, 状态输入, 动作输入, t)
    返回 动作空间后处理(估计)
```

取 $N=2$，设某个连续动作分量的初始噪声为 0.8。第一轮 $t=1$，输入为 0.8；若模型预测为 0.2，则第二轮输入为 $0.5\times0.8+0.5\times0.2=0.5$。这个值是第二轮的带噪输入，最终动作取自第二轮的预测。若直接累加每轮的网络输出，就会把预测的目标位置误作速度。

> [!NOTE] 零初值估计与重插值迭代的含义
> 首轮 $i=N$ 时 $t=1$、$1-t=0$，全零初值不参与首轮前向，仅用于统一循环写法。此后每轮用固定噪声 $\epsilon$ 与最新估计 $\widehat A_i$ 按训练公式重插值，完全替换前轮估计；若改用隐含速度 $(X_{t_i}-\widehat A_i)/t_i$ 做 Euler 积分，下一步会保留前后两轮估计的加权混合，两者在 $N=2$ 时重合，在 $N\ge 3$ 且估计变化时分歧。

整块接口 `predict_action_chunk` 一次返回全部 $T$ 步动作。单步接口 `select_action` 仅在队列为空时重新预测，将前 `n_action_steps` 步入队，每个控制周期取出一步。默认执行完 32 步才依据新观测重规划；缩短入队长度可提高反馈频率，每次仍预测完整动作块。新回合开始前应调用 `reset()` 清空队列（[modeling_xvla.py#L445](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L445)）。

## 5. 实现细节、局限与配置对照

### 5.1 检查点配置与预处理器

公开基础模型的配置与 LeRobot 0.7.2 本地默认值在动作块长度、状态维度上限及归一化方式上均有差异。复现时应将权重与预处理器固定到同一修订，并以处理后的 `input_ids.shape` 确认实际文本长度。下表列出同一修订中记录的配置与分词设置（[公开基础模型配置](https://huggingface.co/lerobot/xvla-base/blob/cdb7964e4fe842935d671bfab5a5ebe00a96648c/config.json)，[保存的预处理器](https://huggingface.co/lerobot/xvla-base/blob/cdb7964e4fe842935d671bfab5a5ebe00a96648c/policy_preprocessor.json)）。

| 项目 | 本地默认配置 | 公开基础模型 |
|---|---|---|
| 动作块长度 | 32 | 30 |
| 状态维度上限 | 32 | 20 |
| 动作归一化 | `IDENTITY` | `MEAN_STD` |
| 文本长度 | 默认补齐至 64 个 token | 配置上限为 1024，保存的预处理器按 50 个 token 分词；若重建时补齐至 1024，仅文本就超过位置表上限 512 |

本地通过 `xvla` 额外依赖引入 Transformers，原生 Florence-2 需要同时提供视觉和文本配置。加载旧版检查点时，配置转换与权重迁移会处理旧键名、转置图像投影矩阵，并补全共享词嵌入的缺失键。最终加载使用 `strict=True`，因此改变动作维度或域表大小时，相应权重形状也须匹配（[pyproject.toml#L249](../../../lerobot/pyproject.toml#L249)，[configuration_xvla.py#L170](../../../lerobot/src/lerobot/policies/xvla/configuration_xvla.py#L170)，[modeling_xvla.py#L536](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L536)）。

### 5.2 参数冻结与学习率分组

视觉塔、语言编码器、策略层和软提示默认均可训练。`freeze_vision_encoder` 控制视觉塔，`freeze_language_encoder` 同时控制语言编码器与共享词嵌入。关闭 `train_policy_transformer` 会冻结软提示以外的策略参数，提示由 `train_soft_prompts` 控制。若只微调提示，还需核对视觉语言投影是否已冻结（[modeling_xvla.py#L127](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L127)）。

专用 AdamW 优化器按可训练参数的名称分组。基础学习率为 $10^{-4}$ 时，名称含 `vlm` 的参数以 $10^{-5}$ 初始化，因此策略层中的 `transformer.vlm_proj` 也使用较低的学习率，而名称不含 `vlm` 的 `transformer.aux_visual_proj` 仍归入基础学习率组。名称含 `soft_prompt` 的参数按提示学习率倍率设置，其余参数使用基础学习率。不同微调范围的取舍见 [[algorithms/training/adaptation|参数适配]]（[optimizers.py#L188](../../../lerobot/src/lerobot/optim/optimizers.py#L188)）。

### 5.3 LIBERO 的坐标转换与控制接口

在 LIBERO 中，环境工厂为 X-VLA 选择专用适配步骤。标准 8 维观测包含 3 维末端位置、3 维轴角与 2 维夹爪关节读数。预处理保留末端位置，将轴角转换为控制器坐标系下的 6 维旋转表示，组成 $3+6$ 维本体状态（省略的 2 维夹爪读数与第 3.2 节 `ee6d` 清零状态夹爪通道的设定一致）；除主相机外，其余图像沿高、宽两个空间轴翻转（[factory.py#L66](../../../lerobot/src/lerobot/envs/factory.py#L66)，[processor_xvla.py#L104](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L104)）。

单步动作转换只读取 `ee6d` 中第一臂的前 10 项，保留 3 维位置，将 6 维旋转转回 3 维轴角，并将夹爪输出按阈值离散化：大于 0.5 时取 $+1$，否则取 $-1$。三者合成的 7 维命令控制末端位姿和夹爪（[processor_xvla.py#L422](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L422)）。

> [!WARNING] 末端命令与关节命令的区别
> 若新机器人接收 7 个关节指令，直接补零至 20 维并选择 `ee6d`，会将部分关节指令解释为旋转分量。域编号能够选择已学习的投影和软提示，动作各维的坐标含义仍由动作空间定义。此时可选用 `auto` 或与控制器匹配的关节模式。
