# WALL-X：动作块双向注意力与条件流匹配

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/wall05|下一章：WALL-OSS 0.5]]

WALL-X 基于 Qwen2.5-VL 联合学习机器人动作预测、子任务生成与视觉定位（见 [WALL-OSS 论文《Igniting VLMs toward the Embodied Space》](https://arxiv.org/abs/2509.11766)）。模型按 token 类型选择前馈专家，在同一序列中保留文本生成的因果掩码，并允许参与流匹配的连续动作查询双向交互。LeRobot 0.7.2 的策略入口为 `policy.type=wall_x`，默认加载 [wall-oss-flow 权重](https://huggingface.co/x-square-robot/wall-oss-flow)。

## 1. 输入输出与数据契约

给定当前相机图像、机器人本体状态和任务指令，连续动作分支预测从当前帧开始的 $T$ 步动作块。记批大小为 $B$，机器人实际动作维度为 $D$，模型动作维度为 $D_m$，则模型在 $[B,T,D_m]$ 上联合生成动作，策略按 `output_features` 截取前 $D$ 个分量，返回 $[B,T,D]$。默认配置如下：

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `n_obs_steps` | 1 | 每次规划使用当前帧观测 |
| `chunk_size` | 32 | 动作块长度 $T$，监督帧相对当前帧的偏移为 $0,\ldots,T-1$ |
| `n_action_steps` | 32 | 每次入队的动作步数 $R$，要求 $R\le T$ |
| `max_state_dim`、`max_action_dim` | 各 20 | 状态与动作分别沿特征轴补齐，默认 $D_m=20$ |
| `prediction_mode` | `"diffusion"` | 默认采用连续流匹配；`"fast"` 采用离散动作编码 |
| `tokenizer_max_length` | 768 | 图像占位符展开后，整条序列可容纳的最大 token 数 |

### 1.1 消息配方与监督类型

预处理先渲染训练或运行时消息，再整理任务文本、补齐批次轴，按均值和标准差（`MEAN_STD`）归一化状态与动作，最后构造提示并分词。训练批次中的 `action` 张量提供示范动作，其中只有提示包含连续动作查询的样本才参与流损失计算（[`make_wall_x_pre_post_processors`](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L98)）。

在采用消息配方的训练中，`WallXPromptProcessorStep` 根据 `message_streams` 判定是否追加动作查询，根据 `target_message_indices` 选出需要预测的消息。默认配方中的 “Predict the next action in language” 是发给模型的指令，控制监督分支的是消息的 `stream` 字段（见 [[architecture/data/language|语言标注与消息渲染]]）。

| 输入条件 | 提示中的消息与查询 | 连续模式下的训练目标或推理用途 |
|---|---|---|
| 有动作和非空任务，缺少语言标注 | 渲染器回退到 `low_level`，构造原生动作提示 | 流匹配的速度损失 |
| 默认配方匹配到 `subtask` | 用户与目标助手消息均为 `high_level` | 目标助手文本的交叉熵 |
| 自定义配方同时包含目标消息与 `low_level` | 在含监督目标的对话之后追加状态和动作查询 | 文本交叉熵与流匹配的速度损失 |
| 运行时请求 `vqa` 或 `next_subtask` | 在用户消息之后追加助手起始标记 | 供 `generate_text` 续写 |

> [!NOTE] 稀疏语言标注下的样本筛选
> 当某帧缺少配方要求的目标标注时，渲染器可用非空的任务文本构造低层动作提示。若该帧也没有可用任务，处理器会从批次中同步移除对应的观测和标签；若整批都无法渲染，则报错（[默认配方](../../../lerobot/src/lerobot/policies/wall_x/configuration_wall_x.py#L27)，[样本筛选](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L164)，[动作查询的追加条件](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L234)）。

### 1.2 动作提示与占位符

原生动作提示将观测和指令放在用户消息中，给助手回复预留两种动作表示。`<|image_pad|>` 按视觉网格展开，`<|propri|>` 对应一个本体状态向量。以下以单路前视相机为例，省略系统消息和角色边界（[processor_wall_x.py#L279](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L279)）：

```text
用户：Observation: front view: <|vision_start|><|image_pad|><|vision_end|>
      Instruction: pick up the cup.
      Predict the next action in robot action.
      Proprioception: <|propri|>
助手：<|action_fast|><|im_end|>
      <|action|><|action|>… 共 T 个
```

连续分支删除 `<|action_fast|>` 及紧随其后的结束标记，保留 $T$ 个 `<|action|>` 作为连续动作查询，每个查询对应一个控制步。带动作标签的 FAST 分支则在 `<|action_fast|>` 处插入离散动作 token 序列，并删除全部连续动作查询（[utils.py#L689](../../../lerobot/src/lerobot/policies/wall_x/utils.py#L689)）。

### 1.3 视觉网格与文本标签对齐

每路相机的输入形状为 $[B,3,H,W]$，其中 $H,W$ 分别为图像高度和宽度。浮点图像先乘 255 并转为 `uint8`，再等比缩放至长边为 256 像素，随后按因子 28 调整尺寸。各路图像按样本分组，每组内按相机顺序排列，以便逐一匹配提示中的图像占位符（[utils.py#L284](../../../lerobot/src/lerobot/policies/wall_x/utils.py#L284)）。

设图像处理器返回的时间、高度和宽度网格为 $(g_t,g_h,g_w)$，空间合并倍率为 $m$，则每个图像占位符展开为 $g_tg_hg_w/m^2$ 个视觉 token。例如，网格为 `[1,18,18]`、$m=2$ 时，单幅图像占 81 个 token，两路同尺寸相机共占 162 个 token。

视觉 token 在序列中逐个排列，RoPE 则按合并后的网格为其分配三维坐标。上例中，`get_rope_index` 将每幅图像的 81 个 token 排列在 `1×9×9` 的时间、高度和宽度网格上。文本的三行坐标同步递增，图后文本从前一段的最大坐标加一开始。因此，每幅图像占用 81 个 token，RoPE 编号却只跨越 9 个坐标值（[modeling_wall_x.py#L683](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L683)）。

> [!NOTE] 三维位置编号为何不碰撞且缩短跨距
> Qwen2.5-VL 的 M-RoPE 将时间、高度与宽度三行坐标分别作用于每个注意力头中互不重叠的频率子空间，因此 `1×9×9` 网格上的 81 个视觉 token 仍具有两两不同的三维坐标，并保留二维空间邻接关系。图后文本从前段最大坐标加一起步，使单幅图像在文本位置轴上仅占 9 步而非 81 步，避免多相机视觉序列过度拉长前后文本与动作查询的相对旋转距离。

文本监督依据渲染后字符串中的字符区间对齐。目标消息的正文与结束标记共同构成监督区间，角色头和换行只提供上下文。分词前，处理器先换算 `<point>` 中的像素坐标，再逐段累加字符数以确定区间边界。每展开一个图像占位符，后续区间都要按新增字符数平移；若占位符与目标区间相交，处理器会报错（[目标区间](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L413)，[占位符展开](../../../lerobot/src/lerobot/policies/wall_x/utils.py#L136)）。

分词后，每个 token 都对应原字符串中的一段字符。只有当 token 有效且其字符区间与目标区间有交集时，处理器才将其编号复制到 `labels`。连续动作查询、状态占位符和补齐 token 的标签均置为 `-100`，若整批均无有效文本标签，则传入 `labels=None`（[utils.py#L226](../../../lerobot/src/lerobot/policies/wall_x/utils.py#L226)）。

> [!WARNING] 多相机输入与定位标注
> 提示中的相机名称来自完整配置，图像列表只包含批次中实际存在的相机。若配置两路却只输入一路，图像 token 数可能与视觉特征数不符，推理会在写入特征前检查两者是否相等。定位坐标统一按最后一路实际相机的尺寸换算；各路宽高比不同时，需核实标注所指的图像（[相机名称映射](../../../lerobot/src/lerobot/policies/wall_x/utils.py#L604)，[特征数检查](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1171)，[坐标换算](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L458)）。

## 2. 模型结构与信息流

### 2.1 状态与动作的连续表示

状态和动作的有效性由逐元素掩码表示。分词阶段先用 `~isnan` 标出有效分量，将 NaN 替换为零，再将数值与掩码沿特征轴补零至各自的模型维度。这样，即使归一化后的关节值恰好为零，模型也能通过掩码区分真实观测与缺失值。推理时若无动作标签，掩码的前 $D$ 个分量置 1，其余置 0（[processor_wall_x.py#L472](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L472)）。

以状态形状 `[B,7]`、动作形状 `[B,32,7]` 为例，记批次中含连续动作查询的样本数为 $B_a$。混合训练时，模型只为含状态占位符的样本写入状态嵌入，只为含动作查询的样本构造带噪动作嵌入。各阶段的张量形状如下（[modeling_wall_x.py#L934](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L934)）：

| 张量 | 形状 | 变换与用途 |
|---|---|---|
| `proprioception` 与 `agent_pos_mask` | 各 `[B,1,20]` | 拼接为 40 维，线性投影至 2048 维，写入状态占位符 |
| `action_chunk` 与 `dof_mask` | 各 `[B,32,20]` | 选出 $B_a$ 条样本，将带噪动作与掩码拼接为 40 维，投影后融合流时间编码，写入 32 个动作查询 |
| `action_proj_back` 的输出 | $[B_a\times32,20]$ | 将各动作查询的隐藏向量投影回动作空间，并行预测所有控制步的速度 |

> [!WARNING] 时间补齐与缺失自由度
> 自由度掩码根据每个动作分量是否为 NaN 生成。若数据集在回合末尾重复最后一帧动作，仅用 `pad.time.action` 指示时间补齐，重复帧中的有限数值仍会被判为有效，因而继续参与流匹配的速度损失计算。

### 2.2 共享自注意力与动作块可见性

记补齐后的序列长度为 $L$。处理器通过 `moe_token_types = input_ids == action_token_id` 构造形状为 $[B,L]$ 的类型表。只有连续动作查询属于类型 1，图像、文本、状态占位符和 FAST 离散动作 token 均属于类型 0（FAST 码仍按自回归因果方式预测，状态占位符属于观测前缀，归入类型 0 可防止其读取后续带噪动作查询）。解码器据此确定注意力的可见范围和前馈专家的分配方式（[processor_wall_x.py#L524](../../../lerobot/src/lerobot/policies/wall_x/processor_wall_x.py#L524)）。

设 $a_i$ 表示第 $i$ 个 token 是连续动作查询。忽略补齐与滑动窗口时，默认全注意力层允许查询 $i$ 读取自身及此前的键 $j$；若两者均为连续动作查询，还允许读取后续的键。实现中通过 `or_mask_function` 将这项条件并入因果掩码（[qwen2_5_vl_moe.py#L304](../../../lerobot/src/lerobot/policies/wall_x/qwen_model/qwen2_5_vl_moe.py#L304)）：

$$
\operatorname{allow}(i,j)=(j\le i)\lor(a_i\land a_j).
$$

以图像、文本、状态各一个 token 和两个连续动作查询为例，下列矩阵的行表示查询，列表示键，1 表示可见。与普通因果掩码相比，第 4 行第 5 列由 0 变为 1，即第一个动作查询可以读取第二个动作的键。图像、文本和状态的查询仍然只能读取自身及此前的键：

```text
          图  文  状  动0 动1
图         1   0   0   0   0
文         1   1   0   0   0
状         1   1   1   0   0
动0        1   1   1   1   1
动1        1   1   1   1   1
```

两种可见范围对应不同的预测目标。以“先握住杯柄”为例，若按单字切分，预测“杯”时只能利用此前的上下文，提前读取“柄”会泄漏后续文本。连续分支则要估计整段带噪轨迹的速度场。若夹爪应在第 12 步闭合，前 11 步的速度预测都可以参考第 12 步的带噪姿态，使接近轨迹与抓取姿态相协调。

> [!NOTE] 同一序列中的多个动作块
> 双向可见条件只检查查询和键的 token 类型。若在同一条序列中拼接多个连续动作块，即使块间插入离散分隔符，不同块的动作查询仍可相互读取。若希望每个动作块独立建模，注意力掩码还须区分动作查询所属的块。

### 2.3 按 token 类型分配前馈专家

所有 token 共享自注意力层。启用 `mlp_moe` 的解码层在自注意力之后按类型汇总隐藏向量，分别送入对应的门控 MLP，再将结果写回原序列。专家分配由输入类型直接确定，训练时无需学习路由概率（[解码层](../../../lerobot/src/lerobot/policies/wall_x/qwen_model/qwen2_5_vl_moe.py#L173)，[专家分配](../../../lerobot/src/lerobot/policies/wall_x/qwen_model/qwen2_5_vl_moe.py#L115)）。

| 模块（[公开 flow 配置](https://huggingface.co/x-square-robot/wall-oss-flow/blob/44e827683819957d8c574e8b746a1a97e77f518a/config.json)） | 隐藏维度 | 结构参数 |
|---|---:|---|
| 文本主干 | 2048 | 36 层，每层 16 个查询头、2 个键值头 |
| 类型 0 的前馈专家 | 2048 | 中间维度 11008 |
| 类型 1 的前馈专家 | 2048 | 中间维度 2048 |

> [!NOTE] 共享自注意力与非对称前馈专家的权衡
> 按 token 类型确定性路由无需负载均衡损失，可使图文与 FAST 词元专享预训练的类型 0 前馈层，避免连续流梯度干扰语言能力。自注意力投影共享使动作查询与图文键直接对齐在 2048 维空间；单层类型 1 前馈参数约 $12.6\text{M}$，仅为类型 0（$67.6\text{M}$）的 $18.6\%$，以较小增量专攻速度场（与 [[algorithms/vla/wall05|WALL-OSS 0.5]] 拆分注意力投影相对照）。

## 3. 训练目标与损失细节

### 3.1 流时间与动作嵌入

连续分支以噪声为流时间起点，以归一化示范动作块 $A$ 为终点（与 [[algorithms/vla/pi0|π0]] 方向相反，高噪偏置采样动机见 [[algorithms/foundations/flow|流匹配]]）。每条动作样本独立抽取 $u\sim\mathrm{Beta}(1.5,1)$，令 $t=0.999(1-u)$，块内全部控制步共享同一个 $t$。给定与 $A$ 同形的标准高斯噪声 $\epsilon$，线性插值得到 $X_t=(1-t)\epsilon+tA$，对 $t$ 求导即得目标速度 $A-\epsilon$。

记 $M$ 为自由度掩码，$E(t)$ 为正弦流时间编码，$W_1,W_2,W_3$ 为线性投影矩阵，方括号中的分号表示沿特征轴拼接。动作头先将带噪动作与掩码共同投影（因补零通道在加噪后同样含非零高斯噪声，显式拼接掩码使网络能区分真实自由度与补齐槽位），再把同一份时间编码拼接到每个控制步的特征上。经线性变换和 SiLU 激活后，得到写入动作查询的嵌入 $h_t$（[modeling_wall_x.py#L134](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L134)）：

$$
h_t=W_3\,\mathrm{SiLU}\!\left(W_2[W_1[X_t;M];E(t)]\right).
$$

### 3.2 自由度掩码与流损失归约

记 $\hat v_{bhd}$ 为第 $b$ 条动作样本在第 $h$ 个控制步、第 $d$ 个动作分量上的预测速度。流损失只在含连续动作查询的 $B_a$ 条样本上计算。由于逐元素平方误差乘以掩码后直接调用 `.mean()`，无效分量对分子的贡献为零，但每条样本的全部 $T D_m$ 个分量都计入分母（[逐元素误差](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L241)，[流损失归约](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1006)）：

$$
\mathcal L_{\rm flow}=
\frac{\sum_{b,h,d} M_{bhd}\left(\hat v_{bhd}-(A-\epsilon)_{bhd}\right)^2}
{B_a T D_m}.
$$

**数值示例**：设批次含一条纯语言样本和一条动作样本，动作样本每步有 7 个有效分量，平方误差均为 1。此时 $B_a=1$，分子为 $32\times7=224$，分母为 $1\times32\times20=640$，流损失为 $224/640=0.35$。纯语言样本已排除，每步的 13 个补齐分量仍计入分母。对同一批数据采用 [[algorithms/vla/groot|GR00T 的有效项归约]]，结果则接近 1。

> [!NOTE] 固定分母对优化尺度与共享层梯度的影响
> 分母取 $B_a T D_m$ 等价于将每维真实动作的均方误差乘以有效占比 $D/D_m$（7 维机械臂时为 $0.35$）。在仅受流损失更新的动作头与类型 1 前馈层中，AdamW 的二阶矩归一化会基本抵消这一常数倍缩放；但跨不同自由度本体对比流损失时需除以 $D/D_m$ 折算，且在两分支共享的自注意力层中，该占比会直接改变流梯度与文本梯度的相对比重（见第 3.3 节）。

### 3.3 文本交叉熵与联合损失

文本分支将第 $i$ 个 token 的 logits 与第 $i+1$ 个标签配对，仅对标签不为 `-100` 的预测项求平均交叉熵。批次含 `messages_rendered` 时，策略按配置对可用的损失项加权求和。两项均存在时，默认流损失权重为 1，文本损失权重为 0.01（用于抵消词表交叉熵相对归一化动作速度均方误差的量级差，防止语言监督在共享层压过动作梯度，见 [移位交叉熵](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L980)，[策略层归约](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1906)）：

$$
\mathcal L=\mathcal L_{\rm flow}+0.01\mathcal L_{\rm text}.
$$

沿用上例，若纯语言样本的平均文本交叉熵为 2，则总损失为 $0.35+0.01\times2=0.37$。因此，即使每个有效动作分量的预测误差和文本交叉熵都保持不变，减少有效动作维度也会降低流损失，使文本项在总损失中的占比上升。

> [!NOTE] 原生提示的损失计算
> 在 `recipe=None` 且批次没有渲染消息时，处理器按助手消息的起止边界提取标签，策略直接返回底层模型的 `outputs.loss`。此时文本交叉熵不经过策略层的 0.01 重加权，比较两种配方的训练结果时应分别查看流损失和文本交叉熵。

## 4. 推理与闭环执行

### 4.1 连续动作的 Euler 积分

连续分支先将图像和状态写入输入嵌入，再从形状为 `[B,32,20]` 的标准高斯噪声出发，沿流时间从 0 积分至 1。将区间均分为 $N$ 步，以 $X_k$ 表示第 $k$ 次更新前的动作块，$\hat v_k$ 表示相应的预测速度，则显式 Euler 更新为 $X_{k+1}=X_k+\hat v_k/N$（[modeling_wall_x.py#L1388](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1388)）。

```text
predict(图像, 指令, 状态, 自由度掩码 M):
    构造含图像和状态的输入嵌入，保留 T 个连续动作查询
    X ← 标准高斯噪声 [B, T, D_m]
    for k = 0, ..., N - 1:
        t ← 均匀时间网格的第 k 项
        用 X、M 和 t 计算动作嵌入，写入输入嵌入副本的 T 个查询
        对整条序列运行解码器，提取动作查询的隐藏向量
        v ← 将隐藏向量投影为速度 [B, T, D_m]
        X ← X + v / N
    return X
```

> [!NOTE] 积分步数与缓存
> 底层 `predict` 默认执行 10 步积分，策略调用沿用该值。上游 flow 配置中的 `noise_scheduler.num_inference_timesteps=5` 未传入此调用。各步复用已写入图像和状态的输入嵌入，每步重新计算整条序列，上一轮返回的 KV 缓存不传入下一轮（[底层参数](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1090)，[策略调用](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1999)）。

### 4.2 动作队列与重规划

`WallXPolicy` 的整块接口 `predict_action_chunk` 将输出裁至机器人的实际动作维度 $D$。单步接口 `select_action` 在队列为空时预测新动作块，将前 $R$ 步入队，每次调用返回一步 $[B,D]$，后处理再按数据集统计量还原实际量纲。默认 $R=T=32$，策略执行完 32 步后才根据新观测重规划；缩短 $R$ 可提前更新轨迹，但每次规划仍需完成 $N$ 步整序列前向（尽管第 2.2 节掩码已保证图文前缀隐藏状态不随去噪步变化，当前实现未复用前缀 KV 缓存，该优化在 [[algorithms/vla/wall05|WALL-OSS 0.5]] 中引入）。

### 4.3 FAST 离散动作与文本生成

FAST 分支要求检查点已用对应的动作词表训练。训练时，`replace_action_token` 按首步的有效通道选取动作分量，将前 32 步编码为 `<|action_token_j|>` 序列。即使增大 `chunk_size`，此处参与编码的仍只有前 32 步。离散化方法见 [[algorithms/vla/fast|FAST 动作编码]]。

推理时，FAST 分支要求批大小为 1。解码器保留截至首个助手起始标记的前缀，自回归生成最多 100 个新 token。随后筛选编号不小于动作词表起始索引的 token，从各编号中减去该索引得到动作码，再将动作码解码为连续轨迹（[前缀切分](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1268)，[离散解码](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1350)）。

> [!NOTE] 连续流与 FAST 分支的推理计算形态对照
> 连续分支每次规划固定执行 $N=10$ 次整序列前向，并行更新全部 $T$ 个动作查询，支持任意批大小且时延确定。FAST 分支仅走类型 0 专家自回归逐 token 生成，经 DCT 与 BPE 压缩后的长度随动作平滑度变化（上限 100 步），批内样本的前缀切分与解码长度不齐，故当前实现限制批大小为 1。

语言生成使用独立的 `generate_text` 接口。视觉问答请求 `vqa` 保留用户问题，`next_subtask` 则按检查点保存的配方渲染子任务目标之前的消息。模型从图文提示末尾续写，去除原提示后返回单条字符串。默认温度为 0，只有温度为正时才启用采样和 `top_p`（[运行时渲染](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L231)，[文本生成](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1952)）。

> [!NOTE] 语言生成的输入要求
> `generate_text` 在调用模型前会过滤动作与状态张量，但标准预处理仍需先按任务批次构造提示，从 `observation.state` 读取批大小，并处理至少一路图像。仅提供问题和图像而省略状态，会在分词阶段报错。

## 5. 实现细节、局限与版本差异

### 5.1 检查点与微调配置

本章的 `wall-oss-flow` 检查点采用 20 维动作表示，文本与连续动作共享自注意力投影，动作头预测流速度。采用 26 维动作、独立动作注意力投影和干净动作重建损失的检查点对应 [[algorithms/vla/wall05|WALL-OSS 0.5]]。加载旧权重时，LeRobot 会移除其中的归一化统计项，状态与动作的尺度由配套处理器的统计量决定（[modeling_wall_x.py#L398](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L398)）。

> [!WARNING] 动作头维度与查询数量
> `ActionHead` 分别对检查点中 `dof_config` 和 `agent_pos_config` 的各项维度求和，以确定动作与状态的投影规格。仅修改外层 `max_action_dim` 不会重建已加载的投影矩阵，调整机器人通道布局时应同时核对两组配置。
>
> 序列长度校验只要求 `tokenizer_max_length` 至少为 `chunk_size+1`，实际还需容纳图像、角色、指令和回答。若默认的 768 个 token 不足以容纳完整提示，截断可能删去末尾的动作查询，导致预测时无法写入全部 32 个动作嵌入。可逐条统计 `moe_token_types` 中的真值数，检查每条连续动作样本是否保留了 $T$ 个查询。

微调时，策略在初始化阶段将模型主体转为 BF16，动作头和指定的归一化层保留 FP32。动作插值及逐元素损失也采用 FP32 计算（BF16 仅 7 位尾数，相对分辨率约 $0.78\%$，在连续轨迹插值、小步长积分与归一化方差累计处易引入舍入漂移）。默认优化器为 AdamW，学习率预热后按余弦调度衰减（[策略初始化](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L1826)，[精度转换](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L476)，[优化配置](../../../lerobot/src/lerobot/policies/wall_x/configuration_wall_x.py#L107)）。

| 优化参数 | 默认值 |
|---|---|
| 学习率、权重衰减 | $2\times10^{-5}$、0.01 |
| AdamW 的 $\beta_1,\beta_2$ 与数值稳定项 | 0.9、0.95、$10^{-8}$ |
| 梯度范数裁剪阈值 | 1.0 |
| 预热步数、衰减步数、衰减目标学习率 | 1000、100000、$10^{-6}$ |

### 5.2 FAST 分支的监督与解码边界

> [!WARNING] 离散动作码的监督区间
> 缺少语言标注时，默认配方回退到 `low_level`，生成的动作提示没有文本目标区间。启用 FAST 后，离散动作码替换了占位符，连续查询也随之删除。若整批都是此类样本，模型既无文本标签也无流损失，策略层会报错。应检查离散动作码是否落在助手消息的监督区间内；`recipe=None` 的原生路径按助手边界提取标签。

> [!WARNING] 解码维度与动作分量相消
> FAST 解码器按实际 `action_dim` 还原动作，随后用模型维度的 `dof_mask[0,0]` 做布尔索引。若返回的动作有 7 维而掩码长 20，索引会失败。此外，底层以全部动作元素之和恰好为零作为解码失败条件，正负分量相消的轨迹也会返回 `None`，导致外层裁剪动作时切片失败。

### 5.3 依赖版本与注意力实现

LeRobot 的 `wallx` 依赖组包含 Transformers、PEFT、SciPy 和 `qwen-vl-utils`。公开 flow 配置记录的 Transformers 版本为 4.41.2，LeRobot 0.7.2 要求 `>=5.22.0,<5.23.0`。为读取旧版配置，兼容层将原先的扁平字段映射到 `text_config`（[依赖组](../../../lerobot/pyproject.toml#L226)，[版本范围](../../../lerobot/pyproject.toml#L165)，[配置映射](../../../lerobot/src/lerobot/policies/wall_x/qwen_model/configuration_qwen2_5_vl.py#L91)）。

文本端要求 `attn_implementation="eager"`，以显式构造第 2.2 节“因果前缀加双向动作块”的混合掩码，避免走入仅支持标准下三角因果核的融合路径。视觉端独立选择注意力实现：默认 `auto` 在运行环境支持时采用 `varlen`，否则回退到 SDPA；若强制指定 `varlen` 而运行条件不满足，则报错并给出原因（[配置校验](../../../lerobot/src/lerobot/policies/wall_x/configuration_wall_x.py#L132)，[视觉注意力选择](../../../lerobot/src/lerobot/policies/wall_x/qwen_model/vision_attention.py#L120)）。

> [!NOTE] 动作分词器的加载条件
> 说明页将两种模式都描述为加载动作分词器。LeRobot 0.7.2 的 `diffusion` 分支会清空动作分词器路径，只有 FAST 分支需要额外加载对应分词器。若分词器包含自定义代码，应先审查代码并固定修订版本，再决定是否授权加载（[说明页](../../../lerobot/docs/source/walloss.mdx#L43)，[模式配置](../../../lerobot/src/lerobot/policies/wall_x/configuration_wall_x.py#L154)）。
