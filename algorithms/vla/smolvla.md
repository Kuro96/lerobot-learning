# SmolVLA：交替注意力与连续动作块生成

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/evo1|下一章：Evo-1]]

SmolVLA（[原论文](https://arxiv.org/abs/2506.01844)）面向计算资源有限的机器人控制任务，采用条件流匹配生成连续动作块。与 [[algorithms/vla/pi0|π0]] 相比，SmolVLA 将机器人状态与图文一同编码为可缓存的前缀，动作专家交替使用因果自注意力和交叉注意力，在一次前向中并行估计整段动作的速度场。

在 LeRobot 0.7.2 中，策略入口 `SmolVLAPolicy` 负责观测处理、损失归约与动作队列，`VLAFlowMatching` 负责训练样本构造与连续动作采样，`SmolVLMWithExpertModel` 决定各层注意力的可见范围（[modeling_smolvla.py#L144](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L144)，[modeling_smolvla.py#L545](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L545)，[smolvlm_with_expert.py#L75](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L75)）。

## 1. 输入输出与数据契约

记批大小为 $B$，动作块长度为 $H$，机器人的实际动作维度为 $D$。给定当前图像、任务指令和机器人状态，模型预测从当前帧起连续 $H$ 步的动作，输出形状为 `[B, H, D]`。动作块覆盖的时间范围、每次规划后执行的步数和生成一块动作所需的积分步数分别由以下参数控制：

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `n_obs_steps` | 1 | 观测偏移为 `[0]`，仅使用当前帧 |
| `chunk_size` | 50 | 训练与预测的动作块长度 $H$，动作偏移为 0 至 49 |
| `n_action_steps` | 50 | 同步规划后放入执行队列的步数，上限为 $H$ |
| `num_steps` | 10 | 生成一块动作所需的 Euler 积分步数，记为 $N$ |
| `max_state_dim`、`max_action_dim` | 32、32 | 状态与动作在输入投影前分别补零至相应维度 |

以下以 $B=2$、$H=50$、状态和动作各 6 维为例，假设两路相机均有效，每路原图的形状为 `[2, 3, 480, 640]`。预处理先为任务指令补上换行符，再用视觉语言模型（VLM）的分词器编码。状态与动作默认按均值和标准差归一化，输出动作经反归一化后恢复原有量纲（[processor_smolvla.py#L63](../../../lerobot/src/lerobot/policies/smolvla/processor_smolvla.py#L63)）。

| 输入 | 处理后的形状 | 预处理规则 |
|---|---|---|
| 每路相机图像 | `[2, 3, 512, 512]` | 五维输入取最后一帧；`uint8` 像素先除以 255，浮点像素按已有的 `[0, 1]` 范围处理 |
| 任务指令 | `[2, 12]` | 默认向右补齐至批内最长文本，本例为 12 个 token；`tokenizer_max_length=48` |
| `observation.state` | `[2, 32]` | 有时间维时取最新状态，在 6 个状态分量后补 26 个零 |
| `action` | `[2, 50, 32]` | 每步的 6 维示范动作分别补零至 32 维 |
| `pad.time.action` | `[2, 50]` | `True` 表示该步超出回合末尾，在损失归约时屏蔽 |

图像按原始宽高比缩放，内容与目标画布的右下角对齐。本例中，原图先缩至 384×512，再在上方补 128 行；对于较窄的图像，则在左侧补列。像素经 $2I-1$ 映射后，黑色补边的值为 −1。若改用 π0 的居中补边规则，本例的图像上方只补 64 行，同一物体在图像块网格中的行号也随之改变（[configuration_smolvla.py#L44](../../../lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py#L44)，[vla_utils.py#L232](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L232)）。

> [!NOTE] 观测的时间范围
> 虽然默认主干 `SmolVLM2-500M-Video-Instruct` 支持视频输入，策略在构造观测条件时只保留最后一帧图像和最新状态。因此，即使输入包含时间维，动作专家也只能依据当前观测判断运动方向。显式引入运动历史的方式可参见 [[algorithms/vla/pi05|π0.5 的 MEM]]（[prepare_images#L399](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L399)，[prepare_state#L462](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L462)）。

> [!WARNING] 缺失相机与掩码的含义
> 部署时至少需要一路配置中已有的 RGB 相机。相机缺失时，策略最多追加 `empty_cameras` 路全 −1 图像，掩码为 `False`，默认上限为 0。已有相机的 `<相机键>_padding_mask` 转为布尔值后扩展至整路视觉 token，**`True` 表示可见**。若传入有效的全黑帧，模型仍会读取该路特征（[modeling_smolvla.py#L356](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L356)，[modeling_smolvla.py#L415](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L415)）。

## 2. 模型结构与信息流

### 2.1 视觉 token 压缩与观测前缀

视觉塔按 16×16 像素划分图像块（patch），每幅 512×512 图像需处理 $32\times32=1024$ 个图像块。缩放因子为 4 的连接器将 `last_hidden_state` 中相邻 $4\times4$ 个图像块的特征重排至通道维，再投影到文本隐藏维度 $d=960$，得到 $8\times8=64$ 个视觉 token（[主干配置](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/blob/4cde9d208e19519c36917aa170fffc7e381aa0ad/config.json)，[embed_image#L206](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L206)，[连接器实现](https://github.com/huggingface/transformers/blob/v5.22.2/src/transformers/models/smolvlm/modeling_smolvlm.py#L410)）。

视觉 token 数量的减少降低了后续语言层和动作专家读取图像特征的开销。构造前缀时，图像和语言嵌入分别乘以 $\sqrt d$，补齐后的状态经 `state_proj` 映射为一个 960 维连续 token。记包含状态的前缀长度为 $P$，在默认关闭图像特殊 token 的条件下，本例中 $P=128+12+1=141$（[embed_prefix#L632](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L632)）。

> [!NOTE] 4×4 空间压缩的算力收益与空间粒度代价
> 按 $4\times4$ 合并图像块后，本例两路相机的前缀长度由 $2061$ 降至 $141$：前缀自注意力分数矩阵由约 $4.25\times10^6$ 项降至 $19{,}881$ 项（缩减超 $210$ 倍），前缀 KV 缓存同步缩小约 $14.6$ 倍。代价是每个视觉 token 覆盖画布 $64\times64$ 像素（仅 $8\times8$ 网格），对小尺寸相邻物体的空间分辨受限，这也是第 5.3 节建议补充腕部视角的结构成因。

| 前缀组成 | 张量形状 | 注意力分段标志 |
|---|---|---|
| 两路图像 | `[2, 128, 960]` | 全为 0 |
| 任务文本 | `[2, 12, 960]` | 全为 0，与图像同组 |
| 当前状态 | `[2, 1, 960]` | 1，单独成组 |
| 拼接结果 | `[2, 141, 960]` | 图文可相互读取，状态可读取全部有效图文 |

> [!NOTE] 前缀长度与 RoPE 位置编号
> 开启 `add_image_special_tokens` 后，每路图像增加两个起始 token 和一个结束 token。`prefix_length` 默认为 −1，仅在前缀短于设定值时向右补齐。旋转位置编码（RoPE）按 `cumsum(valid)-1` 编号。若本例中第二条指令只有 8 个有效 token，状态在张量中的列索引仍为 140，RoPE 位置编号则为 $128+8=136$。

### 2.2 动作专家与流时间嵌入

SmolVLA 保留主干 32 个文本层中的前 16 层，并以文本分支的配置为基础构造动作专家。两条分支的隐藏维度不同，但每层均有 15 个查询头、5 个键值头，每头 64 维。因此，两条分支可以将各自的隐藏状态投影到相同的注意力空间，再沿序列维拼接（[smolvlm_with_expert.py#L106](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L106)，[smolvlm_with_expert.py#L68](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L68)）。

| 结构参数 | 默认配置与计算方式 | 结果 |
|---|---|---:|
| 主干层数 | `num_vlm_layers=16` | 16 |
| 专家层数 | `num_expert_layers=-1`，与截取后的主干等深 | 16 |
| 专家隐藏维度 $d_e$ | `expert_width_multiplier=0.75`，$d_e=\lfloor0.75d\rfloor=720$ | 720 |
| 专家前馈层中间维度 | 先取 $4\lfloor2d_e/3\rfloor=1920$，再向上取整至 256 的倍数 | 2048 |

> [!NOTE] 专家隐藏维度缩至 720 为何仍保留 960 维查询空间
> 偶数层联合自注意力须沿序列轴拼接两分支的 $Q,K,V$，故专家须沿用主干头结构（15 查询头、5 键值头、每头 64 维，查询总宽 960），打破“头数 × 头宽 = 隐藏维度”的常规等式。专家的查询投影将 720 扩至 960、输出投影再缩回 720；宽度系数 0.75 主要压缩残差流、投影输入输出宽与前馈层（2048），截取前 16 层则直接将层数与缓存减半。

动作后缀同时编码两种时间信息。流时间 $t$ 表示当前的噪声比例，同一动作块的 50 步共享一个标量；各步在轨迹中的先后顺序则由 RoPE 和注意力掩码表示。记流时间为 $t$ 时的带噪动作块为 $x_t$，其与流时间嵌入的融合过程如下（[modeling_smolvla.py#L705](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L705)）：

| 处理步骤 | 张量形状 | 计算方式 |
|---|---|---|
| 动作投影 | `[2, 50, 32]` → `[2, 50, 720]` | 对各步带噪动作应用同一线性投影 |
| 流时间编码 | `[2]` → `[2, 720]` → `[2, 50, 720]` | 用周期为 0.004 至 4 的正弦、余弦函数展开，再沿动作步广播 |
| 特征拼接 | `[2, 50, 1440]` | 沿最后一维拼接动作投影与流时间嵌入 |
| 后缀嵌入 | `[2, 50, 720]` | 依次经过线性层、SiLU 和第二个线性层 |

### 2.3 偶数层的因果自注意力

默认配置为 `attention_mode="cross_attn"`、`self_attn_every_n_layers=2`。主干层号从 0 开始，联合训练和后缀去噪时，第 0、2、4、…、14 层采用自注意力（SA），第 1、3、5、…、15 层采用交叉注意力（CA）。推理开始时仅有观测前缀，全部 16 层均执行前缀自注意力（[smolvlm_with_expert.py#L445](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L445)）。

在自注意力层中，图文 token 的分段标志为 0，状态和**每个动作 token** 的分段标志均为 1。沿序列累加标志得到组号，有效查询只能读取组号小于或等于自身的有效键。将图文合并记为 $G$，以 $q$ 表示当前状态，取三个动作步为例，矩阵中的 1 表示可见（[modeling_smolvla.py#L734](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L734)，[vla_utils.py#L86](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L86)）：

```text
查询 \ 键    G   q  a0  a1  a2
G           1   0   0   0   0
q           1   1   0   0   0
a0          1   1   1   0   0
a1          1   1   1   1   0
a2          1   1   1   1   1
```

联合训练时，两条分支分别归一化并投影，沿序列维合并查询、键和值（$Q,K,V$），再对查询和键施加 RoPE。本例中，查询形状为 `[2, 191, 15, 64]`，键和值的形状均为 `[2, 191, 5, 64]`。分组查询注意力使每 3 个查询头共享一个键值头，计算分数时将查询和键转为 32 位浮点数（[forward_attn_layer#L239](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L239)，[smolvlm_with_expert.py#L532](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L532)）。

注意力输出按前缀和后缀长度分开，各分支独立完成输出投影、残差连接和前馈计算。由矩阵可见，抬升动作可以参考此前的抓取动作，抓取动作却看不到后续的抬升动作。π0 采用双向动作注意力，因而较早的动作还可以依据后续带噪轨迹调整姿态。

> [!NOTE] 状态孤立成组与动作因果掩码的设计取舍
> 将状态放入前缀可让 $N$ 轮去噪共享其 KV 缓存（区别于 π0 将状态置于后缀并每轮重算），而单独标为 1 则阻止图文读取状态，使默认冻结的预训练图文表示不受新增 `state_proj` 扰动。动作步采用因果掩码虽放弃了 π0 式的全局前瞻协调，却阻断了高不确定性远期步及回合末尾补齐步（见第 3.2 节）向近期动作的反向泄漏。

因果掩码限制了动作间的信息流向，但各步的速度仍可并行计算，因为采样开始时全部 50 个动作步都已有对应的噪声向量。相比之下，[[algorithms/vla/fast|π0-FAST]] 采用自回归解码，必须先生成当前动作 token，才能将其作为下一次预测的输入。

### 2.4 奇数层的交叉注意力

交叉注意力使动作专家能读取主干不同深度的观测特征。训练时，前缀独立执行本层自注意力，得到经过 RoPE 的键 $K_P$ 和对应的值 $V_P$。专家从动作隐藏状态生成查询 $Q_A$，将前缀的键和值各自沿 5 个头展平为 $5\times64=320$ 维，再经专用投影 $W_K,W_V$ 映射至专家的键值头空间（[forward_cross_attn_layer#L317](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L317)，[smolvlm_with_expert.py#L126](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L126)）。

每条样本的动作查询位置编号减去该行最小值，从 0 开始计数。交叉注意力掩码 $M_{A,P}$ 只保留完整掩码的最后 $H$ 行和前缀对应的 $P$ 列，因而本例的分数矩阵形状为 `[2, 15, 50, 141]`。将可见性约束写成加性掩码，单个查询头的输出可简写为（[smolvlm_with_expert.py#L380](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L380)）：

$$
Y_A=\mathrm{softmax}\!\left(
\frac{\mathrm{RoPE}(Q_A)\,(W_K K_P)^\top}{\sqrt{64}}+M_{A,P}
\right)W_VV_P .
$$

> [!NOTE] 交叉注意力为何投影缓存键值并重置查询位置
> 推理时 `DynamicCache` 仅存主干键值 $(K_P,V_P)$ 而非 960 维隐藏状态；从 320 维缓存键值投影既免去第二份缓存，又将 $W_K,W_V$ 参数量缩至从 960 维投影时的 $1/3$。因缓存的 $K_P$ 已施加 RoPE，$W_K$ 置于其后会打破严格相对位置不变性，改由学习参数对齐两空间；$Q_A$ 位置归零则使动作位置编码不受可变前缀长度 $P$ 的偏移影响。

以将积木放入盒子的轨迹为例，接近、抓取和抬升各步可依据各自的查询，从同一幅图像中提取积木或盒子边缘的特征。由于交叉注意力的键和值均来自前缀，动作之间的信息交换发生在自注意力层，已形成的时序依赖则通过残差连接传递到后续层。

## 3. 训练目标与损失细节

### 3.1 流时间与目标速度

归一化并补齐后的示范动作块 $A$ 形状为 `[2, 50, 32]`。若未指定 `noise` 和 `time`，模型采样与 $A$ 同形的标准高斯噪声 $\epsilon$，为每条样本独立抽取流时间 $t=0.001+0.999z,\ z\sim\mathrm{Beta}(1.5,1)$，再广播到该样本的全部动作步和分量（[VLAFlowMatching.forward#L741](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L741)，[modeling_smolvla.py#L598](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L598)）。

原论文以 $\tau$ 表示数据所占比例，将插值写为 $\tau A+(1-\tau)\epsilon$，预测目标写为 $\epsilon-A$。LeRobot 采用 `NOISE_AT_ONE` 约定，以噪声占比 $t=1-\tau$ 为时间变量。这样，预测目标恰好等于插值路径对 $t$ 的导数，采样时沿时间递减的方向即可从噪声回到动作（[flow_matching.py#L246](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L246)）：

$$
x_t=(1-t)A+t\epsilon,\qquad u_t=\frac{dx_t}{dt}=\epsilon-A.
$$

### 3.2 有效动作分量与损失归约

训练时前后缀联合计算，关闭 KV 缓存。专家将最后 $H$ 个 token 的输出转为 32 位浮点数，经 `action_out_proj` 得到预测速度 $v_\theta$。核心网络返回 `[B, H, 32]` 的逐元素平方误差，策略层先截取实际动作维度 $D$，再将 `pad.time.action` 标出的补齐步误差置零（[modeling_smolvla.py#L762](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L762)，[modeling_smolvla.py#L321](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L321)）。

记 $m_{bh}$ 为样本 $b$ 在第 $h$ 步的有效标志，有效时取 1，补齐时取 0。默认损失按整批有效动作分量数求均值，每个有效步贡献 $D$ 个标量；若整批均为补齐步，分母下限为 1。以下求和中的下标 $d$ 遍历每一步的实际动作分量：

$$
L=\frac{\sum_{b,h}\sum_{d=1}^{D}m_{bh}\left(v_{\theta,bhd}-(\epsilon-A)_{bhd}\right)^2}
{\max(1,D\sum_{b,h}m_{bh})}.
$$

**归约示例**：设批中只有一条样本，动作维度为 1，三个时间步的平方误差依次为 `[1, 3, 8]`，末步超出回合边界。将末步误差置零后，误差之和从 12 降至 4。训练日志中各项均值的差异还取决于求平均时是否将补齐步计入分母：

| 日志字段 | 参与求和的误差 | 分母 | 均值 |
|---|---|---:|---:|
| `losses_after_forward` | `[1, 3, 8]` | 3 | 4 |
| `losses_after_in_ep_bound` | `[1, 3, 0]` | 3 | $4/3$ |
| `loss` | `[1, 3, 0]` | 2 | 2 |

若设 `reduction="none"`，策略按每条样本自身的有效分量数归约，返回形状为 `[B]` 的损失向量，便于外部按样本加权。此时日志中的 `loss` 是各样本损失的算术平均值。若回合末尾的样本有效步数较少，等权平均会使这些样本的每个有效分量获得更高的相对权重（两种归约口径的定量对照见 [[algorithms/foundations/objectives|训练目标与损失归约]]）。

> [!NOTE] 回合末尾补齐步的可见性
> 时间补齐掩码作用于损失归约，动作后缀仍包含全部 $H$ 个 token。若补齐步都位于窗口尾部，较早的有效动作在因果自注意力层中看不到这些未来动作，交叉注意力层又只读取观测前缀。因此，尾部补齐的动作特征不会经这两种注意力传回较早的有效步。

## 4. 推理与闭环执行

### 4.1 前缀 KV 缓存与 Euler 积分

由于图文和状态均无法读取动作，去噪过程中各层的前缀表示保持不变。采样时先传入 `[prefix, None]`，在默认的 `use_cache=True` 下创建 `DynamicCache`，由 16 层前缀自注意力分别写入各自的 $K,V$。本例中，每层的键和值均为 `[2, 5, 141, 64]`，包含两路图像、指令和当前状态（[sample_actions#L796](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L796)）。

每轮去噪只传入 `[None, suffix]`，将前缀有效掩码与后缀因果掩码拼接为 `[B, H, P+H]`。显式 Euler 积分从 $t=1$ 的标准高斯噪声出发，按负步长更新全部 $H$ 步动作。默认 `num_steps=10`，每轮更新为 $x\leftarrow x-v_\theta/10$（[denoise_step#L835](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L835)，[flow_matching.py#L348](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L348)）。

```text
输入：图像、任务指令、当前状态，积分步数 N
前缀预填充一次，保存各层 KV 缓存、前缀长度 P 与有效掩码
x ← 标准高斯噪声 [B, H, 32]
for j = 0, ..., N - 1:
    t ← 1 - j / N
    用 x 与 t 构造动作后缀 [B, H, 720]
    结合前缀 KV 缓存与注意力掩码，并行计算 H 步的专家输出
    将各层 KV 缓存恢复至长度 P
    v ← 将专家输出投影至 [B, H, 32]
    x ← x - v / N
返回：策略层截取的动作块 x[:, :, :D]
```

**一维计算示例**：设某一维的示范动作和初始噪声分别为 $A=0.6,\epsilon=-0.4$。在 $t=0.8$ 时，按训练插值式得到 $x=-0.2$，目标速度为 $-0.4-0.6=-1$。若模型预测准确，沿时间递减方向积分一步得到 $-0.2-(-1)/10=-0.1$，该分量与示范动作的距离由 0.8 缩短至 0.7。

### 4.2 每轮去噪后的缓存裁剪

相邻两轮去噪对应同一动作窗口的不同噪声水平。自注意力层在计算中会将本轮动作的键值原地追加到前缀，交叉注意力层则只读取已缓存的前缀。若保留上一轮的动作键值，自注意力层的序列会逐轮增长，并混入过期的动作特征。因此每轮结束后都要恢复各层的前缀长度（[smolvlm_with_expert.py#L276](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L276)，[smolvlm_with_expert.py#L346](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L346)）。

| 时点 | 自注意力层的 KV 缓存长度 | 交叉注意力层的 KV 缓存长度 |
|---|---:|---:|
| 前缀预填充后 | 141 | 141 |
| 计算本轮动作时 | 191（追加 50 个动作 token） | 141（只读） |
| 本轮结束后 | 141（移除末尾 50 个） | 141（移除 0 个） |

> [!NOTE] 缓存裁剪参数的版本约定
> 每层传给 `crop` 的参数是 `prefix_len - layer.get_seq_length()`，在本例的自注意力层和交叉注意力层中分别为 −50 和 0。仓库锁定的 Transformers 5.22.2 按负值的绝对值从尾部移除相应数量的 token，参数为 0 时保留原序列（[modeling_smolvla.py#L855](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L855)，[uv.lock#L7782](../../../lerobot/uv.lock#L7782)，[动态缓存层的裁剪实现](https://github.com/huggingface/transformers/blob/v5.22.2/src/transformers/cache_utils.py#L163)）。

> [!WARNING] 关闭缓存对分段采样的影响
> 联合训练同时提供前后缀，可以设置 `use_cache=False`。默认交替注意力结构在采样时先单独处理前缀，关闭缓存会跳过 `fill_kv_cache` 分支。此时第一个交叉注意力层会尝试归一化缺失的动作输入，导致采样失败；实现中没有自动切换到逐轮重算前后缀的路径（[smolvlm_with_expert.py#L355](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L355)）。

### 4.3 动作队列与异步重规划

整块接口 `predict_action_chunk` 在积分后截取实际动作维度，返回 `[B, H, D]`。单步接口 `select_action` 仅在队列为空时同步规划，将前 `n_action_steps` 步入队，每个控制周期弹出一步 `[B, D]`。缩短入队长度可提前重规划，每次仍需完成 $N$ 步积分（[modeling_smolvla.py#L213](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L213)，[modeling_smolvla.py#L270](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L270)）。

> [!NOTE] ALOHA 的关节与夹爪映射
> 启用 `adapt_to_pi_aloha` 后，策略会转换特定关节的符号及夹爪的几何表示。`use_delta_joint_actions_aloha` 在 LeRobot 0.7.2 中尚未实现，启用后会在配置阶段触发 `NotImplementedError`。接入新机械臂时应按实际关节顺序与夹爪量纲确定映射（[modeling_smolvla.py#L435](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L435)，[configuration_smolvla.py#L119](../../../lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py#L119)）。

论文采用客户端与策略服务器异步协作。客户端在剩余动作比例低于阈值时提前请求下一块，并按关节空间相似度过滤近似重复的观测。设控制周期为 $\Delta$，从发送观测到下一块可用的端到端延迟为 $\ell$，为了在等待期间持续输出命令，请求发出时队列中至少应有 $\lceil\ell/\Delta\rceil$ 步动作。

例如，控制频率为 30 Hz、端到端延迟为 0.18 秒时，下一块到达前需预留 $\lceil0.18\times30\rceil=6$ 步，占 50 步动作块的 12%。若触发条件是剩余比例**严格小于**阈值，将阈值设为 12% 会使请求推迟到仅剩 5 步时发出。因此，阈值还应为跨过阈值的一个控制周期及延迟波动留出余量。

LeRobot 通过 `RTCInferenceEngine` 在执行旧动作块时调度新的整块请求，采样入口将上一块的剩余动作、推理延迟和执行窗口传给积分器。启用 RTC 时须使用整块接口。相邻动作块的衔接约束见 [[algorithms/control/rtc|实时动作分块]]，执行队列的管理方式见 [[architecture/runtime/inference|推理架构]]（[rtc.py#L108](../../../lerobot/src/lerobot/inference/rtc.py#L108)，[modeling_smolvla.py#L811](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L811)）。

## 5. 实现细节、局限与实验对照

### 5.1 预训练权重与可训练参数

视觉语言主干的初始参数、完整策略的检查点和微调时允许更新的参数分别由不同环节决定。加载完整策略时，程序先构造网络实例，再将检查点中的参数写入实例。因此，判断主干权重的最终来源时，需要同时核对构造配置和后续加载的策略检查点（[pretrained.py#L238](../../../lerobot/src/lerobot/policies/pretrained.py#L238)，[configuration_smolvla.py#L65](../../../lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py#L65)）。

| 配置项 | 本地默认值 | 作用 |
|---|---|---|
| `load_vlm_weights` | `False` | 构造时仅按结构配置初始化 VLM；设为 `True` 时载入指定 VLM 的预训练参数。两条路径均加载对应处理器（[smolvlm_with_expert.py#L91](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L91)） |
| `train_expert_only` | `True` | 冻结整个 VLM，动作专家、动作投影和流时间投影仍可训练（[smolvlm_with_expert.py#L156](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L156)） |
| `freeze_vision_encoder` | `True` | 在允许微调 VLM 时，仍可单独冻结视觉塔 |
| `train_state_proj` | `True` | 独立控制状态投影层的梯度（[modeling_smolvla.py#L594](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L594)） |

> [!WARNING] 随机初始化与冻结同时生效
> 若直接按默认配置新建策略，随后又未加载完整检查点，随机初始化的 VLM 将保持冻结，动作专家无法利用预训练的视觉语言知识。即便设置 `train_expert_only=False`，语言输出头、文本分支最终归一化权重和指定的末尾层仍会冻结（[factory.py#L458](../../../lerobot/src/lerobot/policies/factory.py#L458)）。

公开的 `smolvla_base` 配置快照采用 `load_vlm_weights=true` 和 `pad_language_to="max_length"`，而本地新建配置的 `pad_language_to="longest"` 只补齐至批内最长文本。对比两次前向的前缀长度和 KV 缓存形状时，应先核对实际加载的文本补齐规则与相机键映射（[公开配置快照](https://huggingface.co/lerobot/smolvla_base/blob/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6/config.json)，[微调文档中的相机键映射](../../../lerobot/docs/source/smolvla.mdx#L54)）。

### 5.2 专家层数与投影维度

当 `num_expert_layers` 为正时，主干层数必须能被专家层数整除，专家层按两者的比值等间隔接入主干。例如，16 层主干配合 8 层专家时，专家依次接入主干第 0、2、4、…、14 层，其余主干层将动作隐藏状态原样传递给下一层（[smolvlm_with_expert.py#L117](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L117)，[get_model_layers#L404](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L404)）。

> [!WARNING] 层号错配导致键值投影维度冲突
> 构造交叉注意力的键值投影时按**专家层号**取模，运行时却按**主干层号**选择注意力类型。在上述 16 层与 8 层的配置下，若交替间隔为 2，主干第 2 层会调用专家第 1 层执行自注意力。该专家层已按交叉注意力配置为接收 320 维键值特征，实际传入的却是 720 维动作隐藏状态。调整深度时需逐层核对对应层号、注意力类型和投影输入维度。

### 5.3 计算开销与控制误差的区分

视觉 token 压缩、截取语言模型前 16 层和缩小专家隐藏维度分别减少了序列长度、层数和每层的计算量。对于交替注意力，还可固定前缀和动作块长度，比较每轮去噪中每个查询头需要计算的后缀注意力分数。沿用 $P=141$、$H=50$ 的示例，两种层的查询数相同，差异在于键的数量：

| 层类型 | 单层分数矩阵元素数 | 层数 | 合计 |
|---|---:|---:|---:|
| 自注意力 | $50\times191=9550$ | 8 | 76400 |
| 交叉注意力 | $50\times141=7050$ | 8 | 56400 |
| 交替使用两类注意力（默认） | — | 16 | 132800 |
| 全部使用自注意力 | $50\times191=9550$ | 16 | 152800 |

上述计数只覆盖后缀注意力矩阵。交叉注意力每轮仍需对缓存的前缀键值重新投影，端到端时延还包括视觉编码、前馈网络和内存访问。异步调度可使规划与执行在时间上重叠，因此评估控制连续性时，还应记录发送观测、下一块可用和队列耗尽这三个时刻。

> [!NOTE] 交替注意力的算力盈亏点与前缀重投影开销
> 仅计后缀注意力分数，交替注意力仅比全自注意力少算 $13.1\%$（$132{,}800$ 对 $152{,}800$）。但在每轮去噪中，自注意力层仅投影 $H$ 个动作键值（$2H\cdot720\cdot320$ 次乘加），交叉层却要重投影全部 $P$ 个前缀键值（$2P\cdot320^2$ 次乘加），盈亏点在 $P=2.25H$（$112.5$）。本例 $P=141$ 下交叉层键值投影反而多约 $25\%$，主要收益在键值参数减 $55.6\%$ 且免缓存裁剪。

若块内轨迹平滑，但每逢队列耗尽就出现停顿，应优先检查请求时刻与端到端延迟。若夹爪在同一动作块内就提前闭合，则应检查相机视角、状态映射、示范时序和动作专家的预测。对于相邻且尺寸很小的物体，增加近距离腕部视角可能比延长动作块更有助于区分抓取目标。
