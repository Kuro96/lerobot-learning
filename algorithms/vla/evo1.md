# Evo-1：两阶段训练与动作块的联合速度预测

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/fast|下一章：π0-FAST]]

Evo-1 将预训练视觉语言模型 InternVL3 用于连续控制，先冻结图文编码器、训练流匹配动作头，再联合微调两者（[Evo-1 论文](https://arxiv.org/abs/2511.04555)，[作者项目页](https://mint-sjtu.github.io/Evo-1.io/)）。各动作步通过交叉注意力分别读取图文特征与机器人状态，输出层汇总各步信息，联合预测整段动作的速度场。LeRobot 0.7.2 中，策略入口 `Evo1Policy` 负责整理输入和计算损失，`Evo1Model` 连接图文编码器与动作头 `FlowmatchingActionHead`。

## 1. 输入输出与数据契约

以批大小 $B=2$ 为例，每条样本包含两路 RGB 图像、一条任务指令、8 维机器人状态和逐步记录的 7 维动作。观测的时间偏移为 `[0]`，动作的默认偏移为 `[0,…,49]`，因此监督序列从当前帧的目标命令开始。若图像或状态带有时间轴，策略取最后一帧。下表列出本例采用的默认配置（[configuration_evo1.py#L35](../../../lerobot/src/lerobot/policies/evo1/configuration_evo1.py#L35)，[configuration_evo1.py#L255](../../../lerobot/src/lerobot/policies/evo1/configuration_evo1.py#L255)）。

| 参数 | 默认值 | 含义 |
|---|---|---|
| `n_obs_steps` | 1 | 每次规划使用的观测帧数 |
| `max_views`、`image_resolution` | $V=3$、`448 × 448` | 视角上限与每幅图的输入分辨率 |
| `max_state_dim`、`max_action_dim` | $D_s=D_a=24$ | 补齐后的状态维度与单步动作维度 |
| `embed_dim` | $E=896$ | 图文、状态与动作 token 的嵌入维度 |
| `chunk_size` | $T=50$ | 训练和推理时联合建模的动作步数 |
| `n_action_steps` | 50 | 每次规划后入队的动作步数，至多为 $T$ |
| `num_inference_timesteps` | $N=32$ | 生成一个动作块所需的速度场求值次数 |

### 1.1 数值归一化与有效掩码

输入处理器先补齐批维度，在状态和动作向量右侧补零，再做归一化并将张量移至计算设备。视觉输入默认采用 `IDENTITY`，图像归一化由模型内部完成。状态与动作默认采用 `MIN_MAX`，真实维度使用各自的训练集统计量，补齐维度则使用 `min=-1`、`max=1`，使零值在变换后仍为零（[processor_evo1.py#L409](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L409)，[processor_evo1.py#L248](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L248)）。

例如，某关节的训练范围为 $[10,30]$，观测值 15 经归一化得到 $2(15-10)/(30-10)-1=-0.5$。若将这一范围沿用到补齐维度，零就会映射为 $-2$。即使补齐值已正确映射到零，训练时仍需用掩码区分真实的零动作与补齐元素，才能确定哪些坐标参与速度回归。

| 字段 | 本例形状 | 补齐与掩码规则 |
|---|---|---|
| `observation.state` | `[2,8] → [2,24]` | 处理器只补数值；策略用可选的 `state_mask` 将无效维度置零（[processor_evo1.py#L77](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L77)） |
| `action`、`action_mask` | `[2,50,7] → [2,50,24]` | 按原动作形状创建或校验布尔掩码，新增维度填 `False`（[processor_evo1.py#L125](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L125)） |
| `pad.time.action` | `[2,50]` | `True` 表示超出回合末尾；将 `~pad.time.action` 沿动作维度广播后与 `action_mask` 逐元素取交集 |

> [!WARNING] 显式掩码的形状与回合末尾的补齐
> `state_mask` 须与策略接收到的状态形状一致，本例应传 `[2,24]`，传 `[2,8]` 会报错。训练时仅当 $T=1$ 才接受二维 `action_mask`。若第二条轨迹只剩 8 步，仍须提供完整的 50 步动作及时间补齐标志，有效标量数为 $8\times7=56$。直接传入 8 步动作会触发长度校验错误（[modeling_evo1.py#L212](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L212)，[modeling_evo1.py#L249](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L249)）。

### 1.2 多视角图像与图文序列长度

图像按配置中的视觉特征顺序排列，未声明相机时才按批次中的键名排序。预处理先将 $[0,1]$ 范围内的像素值乘以 255 并转为 8 位无符号整数，经双三次插值将图像缩放为正方形，再转回浮点数。随后在末尾补入全零图像，按 ImageNet 均值和标准差归一化，最后合并样本轴与视角轴，使同一样本的各视角连续排列（[modeling_evo1.py#L363](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L363)，[internvl3_embedder.py#L64](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L64)）。

本例的图像批次形状为 `[6,3,448,448]`，视角掩码为 `[2,3]`。若只声明两路相机且两路均有图像，每条样本的掩码为 `[True,True,False]`。空图经归一化后含有非零值，因此还要在图文序列中屏蔽该视角对应的视觉 token。屏蔽操作改变了注意力可读取的内容，序列仍为全部三个视角预留空间。

> [!WARNING] 缺失相机与视角编号
> 配置中的相机数超过 $V$ 时，策略初始化即报错。若配置共含三路相机而批次缺少一路，缺失数须在 `empty_cameras` 允许的范围内（默认 0）。策略会将现有图像依次前移，在末尾补空图；若缺少中间一路，原第三路就会对应第二个视角编号（[modeling_evo1.py#L42](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L42)）。

每个视角对应一个图块，提示中依次为 `Image-1:` 等标题、图像起始符、上下文 token 和结束符，任务指令排在最后。按检查点的 `image_seq_length=256` 计算，三幅图共占 $3\times256=768$ 个 token。默认 `max_text_length=1024`，余下 256 个 token 由标题、分隔符和指令共用（[检查点配置](https://huggingface.co/OpenGVLab/InternVL3-1B-hf/blob/014c0583a0d4bedf29fbe2dbff4f865eb998e171/config.json)，[internvl3_embedder.py#L231](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L231)）。

> [!NOTE] 缺图掩码与指令截断
> 每路视角的有效标志重复 256 次，再按图像占位符的累计序号查找对应标志。缺图只会屏蔽该路的图像上下文 token，标题与分隔符仍保留。输入分辨率须与检查点的原生尺寸一致，才能使占位符与视觉特征逐一对应（[internvl3_embedder.py#L295](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L295)，[internvl3_embedder.py#L160](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L160)）。
>
> 分词器从右侧截断过长的序列。若截断范围延伸至图像占位符，数量校验会报错；若只截去任务末尾的词，校验仍会通过。长指令中的颜色或方向限定失效时，可直接检查分词后序列的末尾是否还保留这些词（[internvl3_embedder.py#L325](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L325)）。

## 2. 模型结构与信息流

### 2.1 图文特征与状态 token

图文编码器默认保留 InternVL3-1B-hf 语言模型的前 14 层，输出最后一层的全部隐藏状态及有效掩码。论文中的模块 A 将第 14 层特征与机器人状态拼接。LeRobot 先用多层感知机（MLP）将状态映射到图文嵌入空间，再沿序列轴追加一个状态 token，得到动作头的条件序列 $C$（[论文第 3.2.3 节及图 6](https://arxiv.org/html/2511.04555v1#S3.SS2.SSS3)，[internvl3_embedder.py#L171](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L171)，[flow_matching.py#L228](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L228)）。

| 张量 | 本例形状 | 含义 |
|---|---|---|
| 图文隐藏状态与有效掩码 | $[2,\ell,896]$ 与 $[2,\ell]$ | $\ell$ 为批内补齐后的序列长度，包含图像占位符、标题、分隔符和任务文本 |
| 状态嵌入 | `[2,24] → [2,1024] → [2,896] → [2,1,896]` | 每条样本的连续状态编码为一个 token |
| 条件序列 $C$ | $[2,\ell+1,896]$ | 状态 token 始终有效；交叉注意力使用取反后的有效掩码，`True` 表示忽略该键 |
| 动作表示 | `[2,50,24] → [2,50,896]` | 每个带噪动作步对应一个查询 |
| 整段速度 | `[2,50,896] → [2,44800] → [2,896] → [2,1200]` | 沿时间展平并投影后，输出 $50\times24$ 个速度分量 |

沿序列轴拼接使每个图文 token 和状态 token 都保持 896 维。若把原始的 24 维状态直接拼到每个图文向量末尾，所得向量将有 920 维，与交叉注意力的输入维度不符。单独编码状态还使每个动作查询都能分别为机器人状态和各个图文 token 分配注意力权重（[flow_matching.py#L316](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L316)）。

> [!NOTE] 单个图文 token 的选取
> 默认配置 `return_cls_only=False` 保留完整图文序列。启用该选项后，编码器按序列下标选取最后一个有效 token，返回 `[B,E]`。缺图会在掩码中留下间断，用有效 token 数减一可能取错下标。动作头将这个向量恢复为长度为 1 的序列，追加状态后，交叉注意力可读取的 token 数从 $\ell+1$ 减至 2（[internvl3_embedder.py#L351](../../../lerobot/src/lerobot/policies/evo1/internvl3_embedder.py#L351)）。

### 2.2 动作查询与流时间调制

当 $T>1$ 时，动作编码器先将每步的 $D_a$ 维带噪动作映射到 $E$ 维，加上表示块内步序 $i$ 的正余弦编码，再经两层线性投影得到动作表示。块内步序区分一段轨迹中的不同动作，流时间 $t$ 则描述整段动作从噪声向示范轨迹演化的进度。同一样本的所有动作步共享流时间嵌入 $\tau(t)$（[flow_matching.py#L134](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L134)）。

记一层的第 $i$ 个动作输入为 $H_i$，交叉注意力后的残差表示为 $R_i$，该层输出为 $H_i'$。多头注意力（MHA）以归一化后的动作表示为查询，以同一个 $C$ 为键和值。流时间嵌入在第二次层归一化后加入，随后进入前馈网络（FFN）。论文所述的交叉调制在这一层中可写为（[flow_matching.py#L156](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L156)）：

$$
R_i=H_i+\operatorname{MHA}(\operatorname{LN}_1(H_i),C,C),\qquad
H_i'=R_i+\operatorname{FFN}(\operatorname{LN}_2(R_i)+\tau(t)).
$$

> [!NOTE] 动作步无自注意力与加法时间注入的设计取舍
> 动作头的 8 层全部采用动作查询到条件序列 $C$ 的纯交叉注意力，各动作步之间不设自注意力，仅以加法将流时间 $\tau(t)$ 注入前馈输入（而非逐通道缩放的自适应归一化；第 1 层注意力尚未直接读取 $\tau(t)$，后续层经残差携带）。这一结构把各步条件读取与跨步轨迹耦合解耦，将时间维信息交互整体后移至第 2.3 节的输出池化层。

动作头默认堆叠 8 层，每层有 8 个注意力头，每头维度为 $896/8=112$，前馈网络的中间维度为 $4E=3584$。由上式可见，固定 $C,t$ 后，任一步的输出只依赖该步的动作输入。例如，只改变第 17 步的带噪动作，经过全部 8 层后，仍然只有第 17 步的表示发生变化。

> [!NOTE] 多种机器人本体的参数共享
> 默认 `num_categories=1`。当 `num_categories>1` 时，每条样本的 `embodiment_id` 扩展到全部 $T$ 步，用于选择动作编码器的线性层参数。状态编码器和输出 MLP 也按类别选择参数，中间的注意力层由各类本体共享。增加一种本体时，需为这些映射增加相应参数并提供该类本体的训练数据（[flow_matching.py#L64](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L64)）。

### 2.3 动作块的联合读出

跨步信息首次在输出端的线性投影中汇合。记最后一层归一化后各步的表示为 $H_0,\ldots,H_{T-1}$，将投影矩阵 $W_{\rm pool}$ 按时间步分成列块 $W_i$。把整段表示展平后做一次线性投影，等价于对每一步分别应用对应的 $W_i$ 再求和。输出 MLP 根据汇总向量 $p$ 同时预测所有动作步的速度（[flow_matching.py#L388](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L388)）：

$$
p=W_{\rm pool}[H_0;\ldots;H_{T-1}]+b
=\sum_{i=0}^{T-1}W_i H_i+b,\qquad
\hat v=\operatorname{MLP}_{\rm embodiment}(p)\in\mathbb R^{TD_a}.
$$

> [!NOTE] 展平池化的瓶颈维度与跨步耦合代价
> 因前 8 层不含动作自注意力，`seq_pool_proj` 是跨步交互的唯一通道：将 $50\times896=44\,800$ 维展平特征压缩 50 倍为 896 维向量 $p$，再由输出 MLP 展开为 $1200$ 维速度。对 7 自由度任务（有效输出 $350$ 维），896 维瓶颈仍有余量；若有效自由度逼近 24，输出维数将超过瓶颈宽度，并引入大额参数与固定块长约束。

若只改变第 17 步的输入，按从 0 开始的下标计算，汇总向量的变化为 $\Delta p=W_{16}\Delta H_{16}$。所有速度分量都由 $p$ 生成，因此这一步的变化可能影响整段动作。为每步单独分配投影权重也增加了参数量：默认 `seq_pool_proj` 的映射为 $44\,800\to896$，仅权重就有 $40\,140\,800$ 个参数（按标准两层 $4E$ 前馈估算，全部 8 层注意力与前馈的权重合计约 $77.1\text{M}$，这一层池化权重就超过其一半），输出 MLP 的最后一层为 $1024\to1200$。

> [!WARNING] 动作块长度与检查点形状
> 池化层的输入维度和输出层的输出维度在构造时分别固定为 $TE$ 和 $TD_a$。将 `chunk_size` 从 50 改为 25 会同时改变这两层的权重形状，原检查点无法直接加载。若只需更早依据新观测重规划，可缩短 `n_action_steps`。当 $T=1$ 时，动作编码改用一次线性投影，读出时跳过展平池化（[flow_matching.py#L207](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L207)）。

## 3. 训练目标与损失细节

### 3.1 流时间与速度目标

传入 `actions_gt` 时，动作头对归一化的示范动作块 $A$ 采样同形的均匀噪声 $Z\sim U[-1,1)$，用动作掩码将两者的无效元素置零。每条样本独立从 $\mathrm{Beta}(2,2)$ 采样流时间，将其限制在 $[0.02,0.98]$ 内，再用 $\lfloor999t\rfloor$ 索引时间编码表（[evo1_model.py#L141](../../../lerobot/src/lerobot/policies/evo1/evo1_model.py#L141)，[flow_matching.py#L356](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L356)）。

Evo-1 采用 `NOISE_AT_ZERO` 约定，流时间从 $t=0$ 的噪声端增加到 $t=1$ 的动作端。沿直线插值路径对 $t$ 求导，得到指向示范动作的目标速度 $U_t$。与 [[algorithms/vla/dm05|DM0.5]] 对比时，交换时间端点也要反转速度符号，推导见 [[algorithms/foundations/flow|流匹配的两种时间方向]]（[公共 flow_matching.py#L188](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L188)）：

$$
X_t=(1-t)Z+tA,\qquad U_t=A-Z.
$$

> [!NOTE] 均匀噪声与对称 $\mathrm{Beta}(2,2)$ 采样的匹配关系
> 有效动作经 `MIN_MAX` 归一至 $[-1,1]$；同支撑的 $Z\sim U[-1,1)$（方差 $1/3$，小于标准高斯的 $1$）使路径 $X_t$ 严守 $[-1,1]$、速度落在 $[-2,2]$，避免高斯尾部离群值。对称的 $\mathrm{Beta}(2,2)$ 将 $68.75\%$ 采样集中于 $[0.25,0.75]$，截断至 $[0.02,0.98]$（约 $0.24\%$ 样本）以避开两端极值。

以单个关节为例，设 $Z=-0.6,A=0.2,t=0.25$，则带噪动作为 $X_t=-0.4$，时间编码索引为 249，目标速度为 $0.8$。若预测速度为 $0.5$，该坐标的平方误差为 $0.09$。动作头返回展平后的预测速度和实际采样的噪声，策略层将预测、噪声和目标动作转为 32 位浮点数，再计算目标速度与损失（[modeling_evo1.py#L448](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L448)）。

### 3.2 有效元素与损失归约

记第 $b$ 条样本在所有有效时间步和动作维度上的平方误差之和为 $S_b$，有效标量数为 $n_b$。归约时，每条样本的分母下限均为 1。`reduction="none"` 返回形状为 `[B]` 的逐样本损失；默认的 `reduction="mean"` 先汇总误差，再除以各样本分母之和（[modeling_evo1.py#L431](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L431)）：

$$
L_{\rm none,b}=S_b/\max(1,n_b),\qquad
L_{\rm mean}=\frac{\sum_b S_b}{\sum_b\max(1,n_b)}.
$$

沿用双样本示例，第一条轨迹有 50 步，第二条只剩 8 步，分别包含 350 和 56 个有效标量。若各自的平均平方误差为 0.1 和 0.5，默认损失为 $(35+28)/406\approx0.1552$，而对 `none` 的结果等权平均得到 0.3。后一种归约提高了短轨迹的相对权重，因此按样本重新加权时，分母的选择也会改变训练目标。

> [!NOTE] 有效标量计数
> 日志中的 `active_action_dims` 先沿时间轴和动作维度求和，再对批次取平均，本例为 $(350+56)/2=203$。若某条样本的动作全部无效，它对误差和的贡献为零，在默认损失的分母中仍计为 1；日志则按实际有效标量数 0 统计。

### 3.3 两阶段训练的梯度路径

两阶段使用相同的速度回归目标，区别在于损失梯度能否传回图文编码器。第一阶段先让随机初始化的动作头适应预训练的图文特征，避免训练初期的预测误差直接改变语义表示。第二阶段载入第一阶段的策略权重，重新初始化优化器和学习率调度器，开始联合微调（第一阶段优化器仅注册了动作头参数，解冻图文编码器后可训练参数集合发生变化，故需重建优化器状态与学习率日程，[evo1.mdx#L93](../../../lerobot/docs/source/evo1.mdx#L93)）。

| 训练阶段 | 语言模型（保留的 14 层） | 视觉塔 | 多模态投影 `multi_modal_projector` | 动作头（含状态编码、动作编码与输出） |
|---|---|---|---|---|
| `stage1`（默认） | 冻结 | 冻结 | 冻结 | 训练 |
| `stage2` | 训练 | 训练 | 训练 | 训练 |

记图文编码器为 $C_\phi$，输入图像和任务文本分别为 $o,q$，动作头为 $v_\theta$，训练损失为 $L$。第一阶段将 $C_\phi(o,q)$ 视为固定特征，只更新 $\theta$。即使策略进入训练模式，图文编码器仍保持评估模式（抑制随机失活等训练态随机性），前向计算关闭梯度跟踪（避免缓存视觉塔与 14 层语言模型的中间激活，显著降低第一阶段显存占用），输出也与计算图分离。第二阶段恢复以下梯度路径（[modeling_evo1.py#L351](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L351)，[modeling_evo1.py#L408](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L408)）：

$$
\frac{\partial L}{\partial\phi}
=\frac{\partial L}{\partial v_\theta}
  \frac{\partial v_\theta}{\partial C_\phi}
  \frac{\partial C_\phi}{\partial\phi}.
$$

> [!NOTE] 整合模块与多模态投影的归属
> 第一阶段的训练对象在[作者训练说明](https://github.com/MINT-SJTU/Evo-1#-3-start-training)中称为整合模块和动作专家。LeRobot 将状态编码器归入动作头，将多模态投影归入视觉分支。若在第一阶段解冻该投影，梯度就会进入原本冻结的图文编码器。第二阶段的全量微调覆盖截取语言层后保留的网络（[evo1_model.py#L204](../../../lerobot/src/lerobot/policies/evo1/evo1_model.py#L204)）。

## 4. 推理与闭环执行

### 4.1 从均匀噪声出发的 Euler 积分

省略 `actions_gt` 时，`Evo1Model.predict_action` 进入推理分支。每次规划只计算一次图文嵌入，在整个积分过程中复用条件序列 $C$。初始动作块由均匀噪声生成，也可显式传入形状为 `[B,T,D_a]` 的噪声，本例为 `[2,50,24]`。策略根据环境动作特征构造掩码，每轮都将输入动作和预测速度的无效维度置零（[flow_matching.py#L425](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L425)）。

> [!NOTE] 推理为何每轮都须屏蔽无效动作维度
> 训练损失通过 `action_mask` 排除了补齐维度（如本例第 8 至第 24 维），输出 MLP 在这些位置的速度预测未受监督，通常不为零。由于第 2.3 节的展平池化会把所有步的全部 24 维重新混合，若推理仅清零初值 $X_0$ 而不逐轮屏蔽 $\hat v_\theta$ 与 $X_i$，无效维度的自由漂移会经动作编码器与池化层反向污染有效自由度的速度估计。

显式 Euler 积分沿流时间递增的方向更新动作块，每次以步长 $1/N$ 同时更新全部 $T$ 步动作。下式中，$i$ 为积分迭代次数，$X_i$ 表示完成 $i$ 次更新后的整段动作，$\hat v_\theta$ 为动作头预测的速度场。初值 $X_0$ 为施加有效维度掩码后的噪声，最终输出为 $X_N$：

$$
t_i=i/N,\qquad X_{i+1}=X_i+\hat v_\theta(X_i,C,\lfloor999t_i\rfloor)/N,\quad i=0,\ldots,N-1.
$$

沿用单关节示例，若沿途预测速度恒为 0.8，每轮增量为 0.025，32 轮后动作就从 $-0.6$ 变为 $0.2$。实际推理会依据更新后的动作重新估计速度。默认 32 轮积分的首个时间编码索引为 0，最后一个为 967，对应流时间 $31/32$；最后一次更新到达终点后，无需再求值。

> [!NOTE] 推理首步时间索引与训练截断区间的边界
> 训练期流时间截断在 $[0.02,0.98]$，对应时间编码表索引 19 至 979。默认 32 步 Euler 积分中，第 2 至第 32 步的索引为 31 至 967，全部落在训练区间内，唯独首步 $t_0=0$ 会查询索引 0（低于训练下界 19）；若将积分步数 $N$ 增至超过 50（如 $N=64$），首末两端均会出现落出 $[0.02,0.98]$ 的查询点。

### 4.2 动作队列与重规划

整块接口 `predict_action_chunk` 返回 `[B,T,D_a]`。单步接口 `select_action` 仅在队列为空时调用它，将前 `n_action_steps` 步入队，每个控制周期取出一步。将入队步数从默认的 50 改为 14 后，策略每执行 14 步就依据新观测重规划，每次仍对 50 步动作做 32 轮积分（[modeling_evo1.py#L481](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L481)，[modeling_evo1.py#L529](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L529)）。

```text
每个控制周期（普通队列模式）：
    若动作队列为空：
        C ← 当前图文序列与状态 token
        X ← 施加有效维度掩码后的初始噪声
        对 i = 0, …, N−1：
            v ← 用 C、掩码后的 X 和时间索引 floor(999 × i/N) 预测整段速度
            X ← X + 掩码后的 v / N
        将 X 的前 n_action_steps 步按时间顺序入队
    取出队首动作 → 反归一化 → 裁剪至环境动作维度 → 按配置处理夹爪
```

> [!NOTE] 实时动作分块（RTC）
> 启用 RTC 时，需通过 `predict_action_chunk` 传入推理延迟 `inference_delay` 或上一个动作块的剩余部分 `prev_chunk_left_over`。共享积分器将时间换算为 $1-t$，反转速度方向以计算引导，再将结果转回 Evo-1 的积分方向（[公共 flow_matching.py#L382](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L382)，详见 [[algorithms/control/rtc|实时分块的引导过程]]）。

单步接口返回的动作仍保留补齐维度，本例形状为 `[2,24]`。输出处理器先对完整的 24 维向量反归一化，再按 `postprocess_action_dim` 裁剪；若未指定，则采用环境动作特征的维度，本例得到 `[2,7]`。夹爪二值化在裁剪后执行，因此阈值使用反归一化后的动作单位（[processor_evo1.py#L421](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L421)，[processor_evo1.py#L172](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L172)）。

## 5. 实现细节、局限与实验对照

### 5.1 微调配置与参数分组

默认开启的 `apply_training_stage_defaults` 会用当前训练阶段的默认值覆盖检查点中保存或手工指定的 `finetune_*` 标志。这样，从第一阶段权重开始联合微调时，语言和视觉分支会按第二阶段配置解冻。优化器只纳入可训练参数，其中偏置与归一化参数的权重衰减为零（[configuration_evo1.py#L125](../../../lerobot/src/lerobot/policies/evo1/configuration_evo1.py#L125)，[modeling_evo1.py#L166](../../../lerobot/src/lerobot/policies/evo1/modeling_evo1.py#L166)）。

> [!WARNING] 手工选择微调分支
> 若要单独控制语言模型或视觉塔，须先设置 `apply_training_stage_defaults=False`。此时 `finetune_vlm` 必须等于 `finetune_language_model` 与 `finetune_vision_model` 的逻辑或，否则配置校验会报错。视觉分支的开关同时控制多模态投影。

### 5.2 LIBERO 评估配置与夹爪方向

夹爪二值化默认关闭。启用后若沿用默认参数，第 7 维（`gripper_index=6`）严格大于 0.5 时输出 $-1$，恰好等于 0.5 时输出 $+1$。LeRobot 的两套 LIBERO 评估示例都将动作裁至 7 维、每 14 步重规划并启用夹爪二值化，但相机键、阈值和阈值两侧的输出方向不同——这是因为夹爪二值化作用于反归一化后的动作，两套数据分别采用以 $0.5$ 和 $0.0$ 为分界的不同夹爪编码与开合极性（[evo1.mdx#L296](../../../lerobot/docs/source/evo1.mdx#L296)）。

| 评估示例 | 相机键（省略 `observation.images.`） | 阈值 | 小于或等于阈值 | 大于阈值 |
|---|---|---:|---:|---:|
| 作者格式 | `agentview_image`、`robot0_eye_in_hand_image` | 0.5 | $+1$ | $-1$ |
| 原生 `lerobot/libero` 数据集 | `image`、`image2` | 0.0 | $-1$ | $+1$ |

从检查点重载处理器时，系统会恢复批次转换函数、补齐归一化统计量，并按当前配置重建动作后处理步骤（[processor_evo1.py#L326](../../../lerobot/src/lerobot/policies/evo1/processor_evo1.py#L326)）。若动作轨迹合理而夹爪开合反向，优先核对环境动作空间及阈值两侧的命令值；若运动方向和目标物体均有误，再检查相机顺序和任务指令的截断情况。不同分块方案的重规划开销见 [[algorithms/control/scheduling|推理与执行调度]]。
