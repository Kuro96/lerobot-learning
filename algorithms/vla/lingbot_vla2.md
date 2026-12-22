# LingBot-VLA 2.0：跨本体动作生成与双查询视觉蒸馏

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/eo1|下一章：EO-1]]

LingBot-VLA 2.0（[Wu 等，2026](https://arxiv.org/abs/2607.06403)）面向跨本体机器人控制，以当前图像、语言指令和本体状态为条件，通过流匹配生成连续动作块。相较于第一代模型，它将不同机器人的状态与动作映射到统一的 55 维空间，并在动作分支中引入按 token 路由的稀疏混合专家。LeRobot 0.7.2 的策略入口为 `LingbotVLAV2Policy`（`lingbot_vla_v2`），支持用当前帧与未来帧的几何和视频特征进行双查询蒸馏。

## 1. 输入输出与数据契约

记批大小为 $B$。动作块从当前帧的目标命令开始，默认覆盖连续 50 步，因此首尾两步相隔 49 个控制周期。训练时，动作监督覆盖整个窗口，策略在所有视角上都只读取当前帧；启用蒸馏后，教师还会读取窗口末帧。各时间参数的作用如下（[configuration_lingbot_vla_v2.py#L352](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/configuration_lingbot_vla_v2.py#L352)）：

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `n_obs_steps` | 1 | 策略使用当前时刻的观测 |
| `chunk_size` | 50 | 从偏移 0 到 49 的动作步数；蒸馏时图像偏移为 `[0,49]` |
| `n_action_steps` | 50 | 逐步执行接口每次入队的步数，上限为 `chunk_size` |
| `num_steps` | 10 | 推理时生成一个动作块所需的速度场求值次数 |

> [!NOTE] 新建配置与发布的 base 检查点
> 新建配置的 `align_params={}`，训练时各路相机只需提供当前帧。发布的 base 检查点保存了深度和视频蒸馏配置，训练时需要两帧图像，推理时仍保留两组查询 token。下文以该检查点计算前缀长度，并在第 4 节说明 [[algorithms/vla/lingbot_vla2|视觉蒸馏]] 的监督来源（[configuration_lingbot_vla_v2.py#L207](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/configuration_lingbot_vla_v2.py#L207)，[base 配置](https://huggingface.co/lerobot/lingbot_vla_v2_base/blob/32d0a32a881c351d28b6c970ab4ecbc119d29e79/config.json)）。

### 1.1 身体部位与标准槽位

若将夹爪值紧接在臂关节之后，再在向量末尾补零，夹爪的列号就会随机器人臂关节数改变。LingBot-VLA 2.0 为每个身体部位预留固定区间，按 `canonical_joints` 的顺序累加各槽维度，得到下表中从 0 开始、左闭右开的列区间（[configuration_lingbot_vla_v2.py#L110](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/configuration_lingbot_vla_v2.py#L110)）：

| 槽名 | 列区间 | 维度 | 物理含义 |
|---|---|---:|---|
| `arm.position` | `[0,14)` | 14 | 臂关节位置 |
| `end.position` | `[14,28)` | 14 | 末端位姿 |
| `effector.position` | `[28,30)` | 2 | 夹爪位置 |
| `hand.position` | `[30,42)` | 12 | 灵巧手关节位置 |
| `waist.position` | `[42,46)` | 4 | 腰部关节位置 |
| `head.position` | `[46,48)` | 2 | 头部关节位置 |
| `base.velocity` | `[48,51)` | 3 | 移动底座速度 |
| `reserved.slots` | `[51,55)` | 4 | 预留维度 |

状态和动作分别由 `state_slots` 与 `action_slots` 指定来源。每个槽可以读取多个原始列区间，处理器按 `origin_keys` 的顺序拼接这些片段，从槽的首列起连续写入，剩余列补零。有效性由实际写入的列区间决定，因此归一化后恰为零的真实关节仍有监督（[processor_lingbot_vla_v2.py#L76](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L76)）。

**六维动作示例**：设五个臂关节和一个夹爪的标准化动作依次为 $(0.1,0.2,0.3,0.4,0.5,-1)$。将 `[0,5)` 写入臂关节槽、`[5,6)` 写入夹爪槽后，第 0–4 列保持原值，第 28 列为 $-1$，其余 49 列为零。若依次填入前六列，夹爪值就会被解释为第六个臂关节的位置。若数据集把夹爪排在首列，则从 `[0,1)` 读取夹爪、从 `[1,6)` 读取臂关节，夹爪在标准向量中仍位于第 28 列。

在这个例子中，状态与动作的原始维度均为 6。映射后，主干直接读取补零的状态向量；训练时，处理器另将动作的有效列沿时间轴展开，使动作块中的每一步都使用相同的列掩码。各张量的形状如下（[processor_lingbot_vla_v2.py#L127](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L127)）：

| 字段 | 原始形状 | 映射后形状 | 用途 |
|---|---|---|---|
| `observation.state` | `[B,6]` | `[B,55]` | 当前状态 |
| `action` | `[B,50,6]` | `[B,50,55]` | 训练用目标动作块 |
| `state_joint_mask` | — | `[B,55]` | 布尔掩码，标出有效状态列 |
| `action_joint_mask` | — | `[B,55]` | 布尔掩码，标出有效动作列 |
| `joint_mask` | — | `[B,50,55]` | 沿时间复制的动作布尔掩码，用于损失归约 |

> [!WARNING] 槽位覆盖与逆映射
> 配置校验会检查槽名、来源键、槽容量、读取范围及原始动作列的覆盖情况。默认的 `None` 表示按完整的 55 维布局读取，直接传入六维数据会越界报错。覆盖校验使用集合，同一原始列若映射到两个槽，逆映射时后写入的值会覆盖前值。验证时应逐列检查正向和反向的对应关系（[configuration_lingbot_vla_v2.py#L249](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/configuration_lingbot_vla_v2.py#L249)，[processor_lingbot_vla_v2.py#L177](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L177)）。

### 1.2 相对动作与归一化顺序

归一化统计量与机器人的原始特征列一一对应。预处理先按需将目标动作转换为相对当前状态的差值，再对原始特征归一化，最后映射到标准槽位。后处理按相反顺序取回原始列、反归一化，并在使用相对动作时加回参考状态（[processor_lingbot_vla_v2.py#L351](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L351)；参见 [[algorithms/training/actions|动作表示与参考时刻]]）。

例如，某关节当前状态为 1.2，目标为 1.5，示范中该关节差值的均值为 0.1、标准差为 0.2。开启相对动作后，写入槽位的数值为 $(1.5-1.2-0.1)/0.2=1$。若策略预测值也为 1，逆映射取回该值后，先恢复差值，再加回当前状态，即由 $1\times0.2+0.1+1.2$ 还原出目标 1.5。

> [!WARNING] 做差时的列序与关节名称
> 相对动作默认关闭。启用后，若关节名称包含 `relative_exclude_joints`（默认 `["gripper"]`）中的任一字符串，该关节仍使用绝对量，因而需要核对数据集中的夹爪名称。若原始状态与动作的列序不同，应在做差前配对相应关节；后续槽位映射只能移动已经算出的差值。

> [!NOTE] 检查点的归一化与处理器配置
> 新建配置对状态和动作采用 `MEAN_STD`，RoboTwin 检查点采用分位数归一化 `QUANTILES`。恢复处理器时，当前配置中的映射区间、图像尺寸、像素预算和文本长度会覆盖已保存的设置，随后再应用显式覆盖项。相机顺序仍需与保存的图像处理步骤一致（[lingbot_vla_v2.mdx#L121](../../../lerobot/docs/source/lingbot_vla_v2.mdx#L121)，[processor_lingbot_vla_v2.py#L428](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L428)）。

### 1.3 多视角图像与任务指令

预处理按配置顺序读取各路相机的当前帧，将 `[0,1]` 范围内的像素值乘以 255 后送入图像处理器，得到分块像素、时空网格 `image_grid_thw` 和视角有效掩码 `img_masks`。任务指令按单轮用户消息模板组织，分词后向右补齐至 72 个 token；缺少任务键时使用通用动作指令（[processor_lingbot_vla_v2.py#L237](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L237)，[processor_lingbot_vla_v2.py#L316](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L316)）。

> [!NOTE] 图像比例与缺失视角
> 参数 `resize_imgs_with_padding` 指定缩放后的高和宽，默认直接缩放至 $256\times256$，宽幅图像中的物体比例会随之改变。缺失视角的分块像素填为 $-1$，网格沿用第一路可用相机的网格，整路视角在注意力中被屏蔽。若所有配置的相机都缺失，处理器会报错。

## 2. 模型结构与信息流

### 2.1 图文前缀与两组蒸馏查询

视觉语言主干 Qwen3-VL 将各路图像、任务文本和可学习的查询依次编码为前缀。两组查询分别对应当前和未来，同一时刻的深度与视频任务共享一组查询。每项任务的 256 行可训练嵌入按顺序分为 8 组，每 32 行取均值；同一时刻的两份结果沿特征维拼接后投影到 2560 维，因此四项任务只需追加 $8+8$ 个 token（[modeling_lingbot_vla_v2.py#L680](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L680)）。

> [!NOTE] 为何先设 256 行嵌入再池化为 16 个前缀词元
> 四项蒸馏任务若将 $4\times256=1024$ 行嵌入直接拼入前缀，三相机前缀会由 270 增至 1294，大幅加重推理期 KV 缓存与注意力开销。先按 32 行取均值并在同刻拼接投影，仅追加 16 个词元（占前缀 $16/286\approx5.6\%$）；池化前的 256 行留作第 4.5 节蒸馏头的重采样查询以恢复密集特征，推理时连同蒸馏头一并省去。

以 base 检查点的顶视、左腕和右腕三路相机为例，默认像素预算下，每幅图像的 $16\times16$ 个图像块合并为 $8\times8=64$ 个视觉 token。构造前缀时，`embed_prefix` 默认在每路图像首尾各加一个视觉边界 token，再计入 72 个文本 token 和两组查询，得到前缀的总长度 $P$（[modeling_lingbot_vla_v2.py#L862](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L862)）：

$$
P=3(64+2)+72+8+8=286 .
$$

缺少一台腕部相机时，处理器仍为该视角保留整段空间，包括两个视觉边界。因此，前缀分配长度仍为 286，有效 token 减少 66 个。若以相同的三路相机新建配置并关闭蒸馏，模型会省去两组查询，前缀长度随之降至 270，动作分支也就无法再读取这些查询的表示。

> [!NOTE] 多轴 RoPE 与 DeepStack
> 多轴 RoPE 根据有效图像网格计算位置编号，后缀起点取有效前缀在三个轴上的最大编号加一。直接用分配长度 $P$ 作为偏移会忽略网格坐标和补齐情况。DeepStack 只在有效图像 token 上叠加视觉中间层特征，边界、缺失视角、文本和查询对应的增量均为零（[modeling_lingbot_vla_v2.py#L926](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L926)）。

### 2.2 状态、带噪动作与流时间

动作分支 Qwen2 的输入由 `embed_suffix` 构造。当前状态占一个 token，随后每一步的 55 维带噪动作各占一个 token，后缀长度为 $S=51$。同一样本的 50 步动作共享流时间 $t$，其正弦嵌入 $e_t$ 沿动作序列广播，使每一步都能根据当前噪声水平调整预测（[modeling_lingbot_vla_v2_base.py#L128](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/modeling_lingbot_vla_v2_base.py#L128)）。

| 变换 | 输入形状 | 输出形状 |
|---|---|---|
| 状态投影并增加序列轴 | `[B,55]` | `[B,1,768]` |
| 逐步投影带噪动作 | `[B,50,55]` | `[B,50,768]` |
| 与广播后的时间嵌入沿特征维拼接 | 两个 `[B,50,768]` | `[B,50,1536]` |
| 两层线性变换，中间使用 SiLU | `[B,50,1536]` | `[B,50,768]` |
| 沿序列轴拼接状态与动作 | `[B,1,768]`、`[B,50,768]` | `[B,51,768]` |

流时间还通过自适应归一化作用于动作分支的各层。设 $h$ 为一个 token 的隐藏状态，默认启用的 AdaRMSNorm 由 $e_t$ 预测逐通道的缩放量和偏移量。因此，即使某个动作坐标的数值相同，去噪初期和末期也可以采用不同的特征变换（[modeling_lingbot_vla_v2_base.py#L42](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/modeling_lingbot_vla_v2_base.py#L42)）：

$$
\operatorname{AdaNorm}(h,t)=
(1+\gamma(e_t))\odot\operatorname{RMSNorm}(h)+\beta(e_t).
$$

### 2.3 双流联合注意力与可见性

两条分支的隐藏维度分别为 2560 和 768。为使动作 token 能读取图文信息，每层先在两条分支内独立投影查询、键和值，得到相同的注意力头维度，再沿序列轴拼接。上例中联合序列长为 $286+51=337$，每四个查询头共用一组键和值（[modeling_lingbot_vla_v2.py#L442](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L442)）：

| 张量 | 图文与查询前缀 | 状态与动作后缀 | 沿序列轴拼接后 |
|---|---|---|---|
| 查询 | `[B,286,32,128]` | `[B,51,32,128]` | `[B,337,32,128]` |
| 键、值（各自） | `[B,286,8,128]` | `[B,51,8,128]` | `[B,337,8,128]` |

对查询和键施加多轴 RoPE 后，联合注意力为每个 token 输出 $32\times128=4096$ 维向量。沿序列轴切分结果后，Qwen3-VL 文本层与 Qwen2 动作层分别将其投回 2560 和 768 维，与各自的输入做残差相加，再进入各自的前馈层（[qwen3vl_in_vla.py#L221](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/qwen3vl_in_vla.py#L221)，[qwen2_action_expert.py#L312](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/qwen2_action_expert.py#L312)）。

> [!NOTE] 768 维动作分支为何将查询升维至 4096 维
> 双流联合注意力要求前后缀沿序列轴拼接后共用同一组注意力头与多轴 RoPE 空间，因此动作分支必须对齐 Qwen3-VL 原生的 32 个查询头、8 个键值头与 128 头维度，从而无损复用预训练主干的注意力权重。动作侧残差流仍保持 768 维，将较窄的宽度优势留给后续的 MoE 前馈层与投影矩阵。

注意力掩码由两部分确定：有效掩码排除补齐的 token，分段标志的累加值给出组号 $g_i$。查询 $i$ 可读取键 $j$ 当且仅当二者都有效且 $g_j\le g_i$。默认前缀的分段标志全为 1，后缀为 `[1,1,0,…,0]`，因此状态单独成组，全部动作属于同一组（[utils.py#L79](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/utils.py#L79)）：

| 查询来源 | 可读内容 |
|---|---|
| 图像、文本和蒸馏查询 | 有效前缀中自身及之前的内容 |
| 状态 | 有效前缀和自身 |
| 任意动作步 | 有效前缀、状态、全部动作步 |

动作块内部双向可见，因而模型可以在一次前向中联合更新全部 50 步。动作能够读取前缀，前缀的计算则独立于带噪动作和流时间，因此一次规划中的所有去噪步都可以复用同一份前缀 KV 缓存。由于前缀分段标志全为 1，末尾两组查询可读取全部图像与文本，而图文侧不能反向读取查询；若启用对未来查询的屏蔽，后缀可读取的键还会排除相应的查询列，以检验未来蒸馏是否仅通过改变主干表征而非直读查询发挥作用（见第 6 节，[modeling_lingbot_vla_v2.py#L707](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L707)）。

### 2.4 稀疏混合专家的选择与加权

动作分支默认将索引 0–35 范围内实际存在的各层前馈网络替换为稀疏混合专家（MoE）。每层含一个中间维度为 704 的共享专家和 32 个中间维度为 512 的路由专家。状态也参与路由，因此每层共有 $T=B(50+1)$ 个 token，每个 token 都经过共享专家，并独立选择 4 个路由专家（[modeling_lingbot_vla_v2.py#L182](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L182)）。

给定隐藏状态 $h$，路由器以 32 位浮点数计算 $z=Wh$，默认用 sigmoid 得到分数 $s_i=\sigma(z_i)$。记 $b_i$ 为专家 $i$ 的纠正偏置，$E_i$ 和 $E_{\rm shared}$ 分别为路由专家与共享专家的映射。在单个 token 的路由公式中，将入选专家集合简记为 $K$（[qwen2_action_expert.py#L230](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/qwen2_action_expert.py#L230)）：

$$
K=\operatorname{Top4}(s_i+b_i),\qquad
y=E_{\rm shared}(h)+
\sum_{i\in K}4\frac{s_i}{\sum_{j\in K}s_j}E_i(h).
$$

> [!NOTE] 偏置解耦、系数 4 与单 token 激活宽度
> 纠正偏置 $b_i$ 仅改变 Top-4 入选集合而不进入加权分子，使负载均衡调整不会直接扭曲入选专家的语义权重。权重乘以 4 使四个入选路由专家的平均权重约保持为 1（与共享专家量级对齐），而非各自缩为 $1/4$。单 token 实际激活的中间维度为 $704+4\times512=2752$，占单层总中间宽度 $17088$ 的 $16.1\%$。

纠正偏置只参与选择，混合权重由入选专家的原始分数计算。例如，原列第五的专家得分为 0.49，加上 0.03 后可超过得分保持在 0.50 的第四名，但计算权重时分子仍使用 0.49。四个路由专家的权重之和约为 4，另加共享专家的输出。同一机器人的不同动作步可以选择不同的专家组合。

> [!NOTE] 稀疏路由的计算成本
> 融合实现将 $4T$ 个 token 与专家的配对按专家排序，写入固定形状的 `[32,T,768]` 缓冲区，执行两次批量矩阵乘法后取出有效行加权累加。单样本时 $T=51$，有效配对为 204 个，缓冲区却有 1632 行。固定容量使张量形状保持稳定，填充行也占用空间并参与矩阵运算，因而不能按 $4/32$ 直接估算耗时（[qwen2_action_expert.py#L124](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/qwen2_action_expert.py#L124)）。

## 3. 训练目标与损失细节

### 3.1 流时间采样与速度目标

记标准槽位中的归一化动作块为 $a$。训练时，`FlowMatchingV2.forward` 逐样本抽取流时间 $t$，并采样与 $a$ 同形的标准高斯噪声 $\epsilon$。`sample_beta` 对两个独立均匀随机数取幂后求比值。令 $U,V\sim\mathcal U(0,1)$，则整块共享的噪声比例、带噪动作和目标速度依次为（[modeling_lingbot_vla_v2.py#L991](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L991)，[utils.py#L47](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/utils.py#L47)）：

$$
t=0.001+0.999\frac{U^{2/3}}{U^{2/3}+V},
\qquad x_t=(1-t)a+t\epsilon,\qquad u_t=\epsilon-a .
$$

> [!NOTE] 与标准 Beta 采样的差异
> 忽略最后的仿射变换，比值不超过 $1/2$ 的概率为 $\Pr(V\ge U^{2/3})=\int_0^1(1-u^{2/3})\,du=0.4$。作为对照，[[algorithms/vla/eo1|EO-1]] 采用的标准 $\operatorname{Beta}(1.5,1)$ 分布在同一点的累积概率为 $0.5^{1.5}\approx0.354$。直接换用标准分布会减少中低噪声样本的比例。

### 3.2 动作损失与有效列掩码

动作头将后缀最后 50 个 token 投回 55 维，得到预测速度 $v$。默认的 `L1_fm` 计算逐元素绝对误差，`fm` 则计算平方误差。设 $M$ 为 `joint_mask`，下标 $b,h,d$ 依次表示样本、动作步与动作维度，默认损失按整批有效标量数归约（[modeling_lingbot_vla_v2.py#L2206](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2206)）：

$$
L_{\rm act}=\frac{\sum_{bhd} M_{bhd}|v_{bhd}-u_{bhd}|}
{\max(1,\sum_{bhd} M_{bhd})}.
$$

> [!NOTE] 默认采用 L1 速度损失而非平方误差的取舍
> 标准流匹配采用 $L_2$ 损失以保证理论最优解为条件期望速度场 $\mathbb E[u_t\mid x_t,c]$；改用 `L1_fm` 后，逐维最优解变为条件中位数，在条件分布不对称时与严格边际流匹配略有偏离。工程上，$L_1$ 具有恒定幅值的梯度，既减弱大噪声离群样本的梯度冲击，又在误差较小时保持比 $L_2$ 更强的精调信号。

以一条六维样本为例，损失分母为 $50\times6=300$。每一步的 49 个空列即便有很大的速度误差，也不会直接增加损失。不过，噪声是在完整的 55 维空间中采样的，空列加噪后仍参与动作输入投影，因而可以间接影响有效列上的速度预测。

> [!WARNING] 回合末尾的时间填充
> `joint_mask` 沿时间复制有效列，归约时没有合并 `pad.time.action`。若样本的最后 10 步来自回合边界填充，每步的 6 个有效槽仍计入损失，即 300 个受监督标量中有 60 个来自填充步。排查尾段动作停滞时，应同时查看采样窗口和列掩码。

### 3.3 专家负载均衡与路由正则化

路由损失同时考虑专家实际入选的频率和路由器为其分配的概率。对每条样本的 51 个后缀 token，先将每个 token 的分数 $s$ 在全部 32 个专家上归一化，再沿序列平均，得到专家 $i$ 的平均概率 $p_i$。设 $K_j$ 为第 $j$ 个 token 所选的专家集合，则 $f_i=(32/4)\operatorname{mean}_j\mathbf1[i\in K_j]$ 表示该专家相对于均匀分配的负载。

序列均衡项将实际负载视为常量，梯度经平均概率传回路由器；若某个专家入选过于频繁，进一步增大其平均概率会带来更大的惩罚。另一项 router z-loss 直接约束原始路由分数 $z$ 的对数配分函数。两项损失及其默认系数为（[moe_loss.py#L61](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/moe_loss.py#L61)，[modeling_lingbot_vla_v2.py#L1877](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1877)）：

$$
L_{\rm bal}=10^{-3}\operatorname{mean}_{\text{层,样本}}
\sum_i\operatorname{stopgrad}(f_i)p_i,\qquad
L_z=10^{-4}\operatorname{mean}_{\text{层,位置}}
\left(\log\sum_i e^{z_i}\right)^2 .
$$

> [!NOTE] 路由坍缩的惩罚倍增与 z-loss 的防漂移作用
> 均匀路由时各专家 $f_i=1$，$\sum_i f_i p_i=1$；若全部 token 坍缩至固定 4 个专家且概率集中于此，入选专家 $f_i=32/4=8$，均衡项最高放大至 8 倍。配合 sigmoid 路由时，原始分数 $z_i$ 上漂会令 $\sigma(z_i)\to1$ 而梯度饱和并增加溢出风险，$L_z$ 通过约束 $\log\sum_i e^{z_i}$ 抑制该漂移。

均匀分配时，各专家的 $f_i$ 约为 1，而平均概率之和为 1，因此均衡项约为 0.001。默认按样本分别统计负载，设置 `sequence_wise_mode=global` 则将整批视作一条序列，此时不同样本间的负载偏差可以相互抵消。`moe_metrics_interval=50` 只控制监测频率，两项损失仍逐批计算。

> [!NOTE] 技术报告与 LeRobot 微调实现
> Wu 等人的技术报告描述了跨微批和分布式进程汇总负载、按负载偏差方向在线更新纠正偏置的做法。LeRobot 0.7.2 的 `Qwen2TokenMoeBlock` 直接使用检查点保存的偏置，微调期间保持该缓冲区不变，另将上述两项可微损失加入训练目标（[qwen2_action_expert.py#L204](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/qwen2_action_expert.py#L204)）。
>
> 优化器默认只对参数名包含 `.mlp.experts.` 的路由专家调整学习率，乘数为 $\sqrt{32/4}\approx2.83$。共享专家与门控参数均留在基础学习率组，因此检查各分支的更新幅度时应分别读取这两组参数的学习率（[modeling_lingbot_vla_v2.py#L2099](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2099)）。

## 4. 视觉蒸馏：从两帧 RGB 到几何与视频特征

在抓取示范中，杯子与桌面的相对深度描述当前场景的几何关系，夹爪靠近杯子时的画面变化则包含运动信息。即使示范只记录了 RGB 图像，冻结的教师也可以从动作块的首尾帧提取这两类特征。学生根据当前图像和指令预测教师特征，动作分支再通过注意力读取相应的查询表示。

训练时，每路相机的两帧图像组成五维张量 `[B,2,3,H,W]`，其中 $H,W$ 为图像的高和宽。处理器按配置顺序选取第一路可用相机，将其首尾帧存入 `teacher_images`，每帧形状为 `[B,3,H,W]`，像素值在 `[0,1]` 内。学生在所有视角上只取时间索引 0。启用蒸馏的训练批次若缺少 `teacher_images`，策略会报错（[modeling_lingbot_vla_v2.py#L2231](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2231)）。

```mermaid
flowchart LR
    C[当前 RGB] --> M[MoGe-2]
    F[未来 RGB] -. 启用未来深度 .-> M
    M --> D[估计深度]
    C --> R[对应时刻的 RGB-D 编码器]
    F -. 启用未来深度 .-> R
    D --> R
    R --> G[当前及可选的未来几何特征]
    C --> V[可选的因果视频教师]
    F --> V
    V --> P[当前和未来图像块特征]
    V --> A[帧或序列的全局表示]
```

几何分支在两个时刻分别调用同一组权重。MoGe-2 先从单帧 RGB 恢复深度，LingBot-Depth 再将该帧的颜色与估计深度联合编码。视频分支则按时间顺序处理首尾帧，输出逐帧的图像块特征及全局表示。因此，训练目标中的 `depth` 是 RGB-D 编码器的特征，其回归误差没有毫米等距离单位（[modeling_lingbot_vla_v2.py#L1998](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1998)）。

### 4.1 MoGe-2 的单目点图与尺度估计

单目几何估计先在较粗的图像块网格上提取特征，再逐级恢复每个像素的三维坐标。设输入宽高比为 $r=W/H$，图像块预算为 $N$。为使网格的宽高比接近原图，同时使块数接近预算，MoGe-2 按以下方式分别确定行数与列数（[depth_teachers.py#L306](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L306)）：

$$
n_h=\operatorname{round}\sqrt{N/r},\qquad
n_w=\operatorname{round}\sqrt{Nr}.
$$

当 $N=256$ 时，正方形图像对应 $16\times16$ 个块，4:3 画面则约为 $14\times18=252$ 个块。由于两个方向分别取整，实际块数可以偏离预算。编码器先将 RGB 插值到 $(14n_h,14n_w)$，逐通道标准化后加入类别 token 和插值后的位置嵌入，再将指定中间层的图像块特征分别经 $1\times1$ 卷积投影，按空间位置相加（[depth_teachers.py#L148](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L148)）。

为保留每个像素在视平面上的位置，解码器在五个分辨率层级分别引入坐标图，第一级还拼接编码器特征。后续各级将上一级的上采样结果与本级输入相加，再经过残差卷积。点图头和掩码头的输出恢复到原图分辨率，尺度头则从全局类别向量预测一个标量（[depth_teachers.py#L313](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L313)，[depth_teachers.py#L234](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L234)）。

设点图头对像素 $i$ 的输出为 $(p_i,q_i,l_i)$，尺度头的输出为 $m$。LeRobot 中的 MoGe-2 仅支持 `exp` 变换，以指数函数将第三个分量变为正的纵深坐标，再用它缩放前两个分量，得到三维点及整幅图像共享的尺度：

$$
Z_i=e^{l_i},\quad X_i=p_i Z_i,\quad Y_i=q_i Z_i,\quad s=e^m.
$$

点图还保留一个沿光轴的共同偏移 $b$，校正后的深度为 $d_i=s(Z_i+b)$。对于纵深不同的两个点，加上相同的 $b$ 会改变深度之比，从而改变它们在透视投影中的相对位置。乘上相同的尺度 $s$ 则保持深度之比，只改变整体尺度。这一区别决定了哪些量能从重投影误差中求出。

### 4.2 光轴偏移与焦距的联立求解

以画面中心为视平面原点，横、纵半跨度分别为 $r/\sqrt{1+r^2}$ 和 $1/\sqrt{1+r^2}$（使画面半对角线长度恒为 1，从而让焦距 $f$ 与分辨率和宽高比解耦），在像素中心采样所得的二维坐标记为 $u_i$。取掩码概率大于 0.5 的像素组成有效点集 $M$。给定偏移 $b$，将三维点投影到视平面，得到单位焦距下的坐标 $x_i(b)$ 以及焦距为 $f$ 时的重投影平方误差（[depth_teachers.py#L244](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L244)）：

$$
x_i(b)=\frac{(X_i,Y_i)}{Z_i+b},\qquad
E(f,b)=\sum_{i\in M}\|f x_i(b)-u_i\|_2^2.
$$

偏移出现在投影的分母中，焦距则对所有投影坐标做相同的线性缩放。因此，固定 $b$ 后，误差是关于 $f$ 的二次函数。对 $f$ 求导并令导数为零，就能直接求出该偏移下的最优焦距，将原来的二元优化化为只需求解偏移的一维问题。下式中的两项求和均遍历有效点集：

$$
f^*(b)=\frac{\sum_i\langle x_i(b),u_i\rangle}
                  {\sum_i\|x_i(b)\|_2^2}.
$$

**两点投影示例**：仅考虑横坐标，两个点的 $(X,Z)$ 分别为 $(1,1)$ 和 $(1,3)$，目标坐标为 $0.5$ 和 $0.25$。取 $b=0$ 时，投影为 $(1,1/3)$，两者之比为 3，改变焦距无法得到目标比值 2。取 $b=1$ 时，投影变为 $(1/2,1/4)$，此时 $f^*=1$，残差为零。若尺度头给出 $s=0.4$，对应深度分别为 0.8 和 1.6。

若所有有效点具有相同的 $Z$，改变 $b$ 只会使全部投影坐标按相同比例缩放，调整 $f$ 即可抵消这一变化。即使有效点很多，纵深分布过于集中也会使偏移估计不稳定。另一方面，将校正后的三维坐标同时乘以一个尺度，透视除法会消去这个因子，因此还需借助尺度头估计绝对尺度。

> [!NOTE] 焦距消元与逐图拟合
> 将 $f^*(b)$ 代回残差后，只需对偏移做一维非线性最小二乘拟合。`recover_shift` 用最近邻插值将点图、视平面坐标和掩码降至 64×64，传到 CPU 后逐图运行 Levenberg–Marquardt 算法，初值为 0，`ftol=1e-3`。有效点少于两个时取零偏移，求解结果再传回原设备（[depth_teachers.py#L256](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L256)）。

### 4.3 MoRGBD 的深度掩码与特征读出

点图掩码只筛选用于拟合偏移的像素。MoGe-2 对整幅图像施加相同的偏移和尺度。教师将深度图中的非有限值置零，再将深度图与 RGB 一同送入 LingBot-Depth 的 MoRGBD 编码器。编码器采用 `linear` 深度和 `cat_token` 融合方式，按最近邻插值调整深度图尺寸，并将小于或等于 0.01 的深度值置零（[depth_teachers.py#L332](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L332)，[depth_teachers.py#L338](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L338)）。

MoRGBD 独立构造每幅图像的 RGB-D 序列。在这一序列中，$P=n_h n_w$ 只计单种模态的图像块数，$D$ 为输出特征维度。RGB 与深度各占 $P$ 个 token，按相同的空间顺序排列。即使某个块内的深度全部为零，对应的 token 仍保留在序列中，参与注意力计算（[depth_teachers.py#L161](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L161)）。

| 序列片段 | token 数 | 嵌入与读出方式 |
|---|---:|---|
| 全局类别 | 1 | 类别嵌入加全局位置嵌入 |
| RGB 图像块 | $P$ | RGB 嵌入加 1 和空间位置嵌入；从这一段读出几何特征 |
| 深度图像块 | $P$ | 深度嵌入加 2 和空间位置嵌入；通过注意力向 RGB 段传递深度信息 |

特征读出时，编码器从各指定中间层跳过类别 token，截取其后的 $P$ 个 RGB token，再将各层特征投影并按位置相加，得到形状为 `[B,P,D]` 的几何特征。以正方形输入和 256 个块为例，类别 token 之后的前 256 个 token 已融合深度信息；从 RGB 段读出可确保每个图像块都保有完整外观信息并在自注意力中吸收邻域深度上下文（即便某块深度因无效被置零，其 RGB 特征仍保持有效）。若直接取序列末尾的 $P$ 个 token，读到的将是深度分支的隐藏状态。

> [!NOTE] 估计深度与传感器测量值
> 几何教师从单帧 RGB 生成伪深度，其精度受模型先验、场景几何和偏移拟合条件影响。若数据集同时记录了深度传感器的测量值，还需考虑将物理距离编码到有限位宽的媒体时引入的量化误差，详见 [[algorithms/training/index|数据、优化与微调卷]] 中的 [[algorithms/training/imaging|数据集深度量化]]。

### 4.4 因果视频教师的有效帧率与 RoPE

视频教师 DINO-Video 根据帧率计算 RoPE 的时间坐标。设数据集采集帧率为 $F$，动作块长度为 $K$，则首尾两帧在原始数据中相隔 $K-1$ 个采集周期，在教师的输入序列中却彼此相邻。因此，策略构造时若能从数据集元数据读到采集帧率，就将其换算为有效帧率 $F/\max(1,K-1)$ 后传给教师（[modeling_lingbot_vla_v2.py#L2069](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2069)）。

例如，取 $F=30,K=50$，首尾两帧相隔约 1.633 秒，教师的有效帧率为 $30/49$，约 0.612 Hz。若 RoPE 的基准帧率为 24 Hz，每帧的时间坐标增量为 $24/(30/49)=39.2$。若误用原始采集帧率 30 Hz，增量仅为 0.8，时间间隔被缩小到实际值的 1/49。每四个通道中的第四个承载时间角度，类别和存储 token 只继承所属帧的时间部分（[video_teacher.py#L96](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/video_teacher.py#L96)）。

因果掩码以整帧为单位，同一帧内的 token 双向可见，跨帧时只能读取过去和当前帧。base 配置启用预热，输入顺序为 `[当前副本, 当前, 未来]`。两份当前帧的像素相同，时间坐标和可读取的历史却不同。沿用上例，三帧的时间坐标及其监督用途如下（[video_teacher.py#L123](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/video_teacher.py#L123)）：

| 输入帧 | RoPE 时间坐标 | 可读取的帧 | 图像块特征的用途 |
|---|---:|---|---|
| 当前副本 | 0 | 当前副本 | 提供预热历史 |
| 当前帧 | 39.2 | 当前副本、当前帧 | 倒数第二帧，作为 `current_video` 目标 |
| 未来帧 | 78.4 | 全部三帧 | 末帧，作为 `future_video` 目标 |

引入当前帧副本作预热，是为了让作为监督目标的 `current_video` 与 `future_video` 均位于非首帧，具备一致的跨帧因果历史与时间步距（均为 39.2），避免首帧因缺少历史上下文而产生分布偏移；代价是帧数由 2 增至 3，按帧因果注意力块数由 $1+2=3$ 翻倍为 $1+2+3=6$。

> [!NOTE] 帧率回退与全局目标
> 数据集帧率缺失时，教师依次查找视频配置的 `effective_fps` 和 `fps`；仍无帧率时，时间坐标按单位步推进。除图像块特征外，教师还生成全局目标：`use_current_patch_loss` 为真时取末帧的类别表示，否则取池化结果。均值池化先对各帧原始类别向量求平均，再归一化（[modeling_lingbot_vla_v2.py#L1998](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1998)）。

### 4.5 学生特征回归与联合损失

学生前缀中的每组查询只有 8 个 token，而教师提供逐图像块的密集特征。为使两者对应，蒸馏头从首个视觉起始 token 之后截取 64 个图像 token，与相应时刻的查询输出拼接为上下文，再用该任务池化前的 256 行可学习嵌入作为查询，对上下文重采样。base 检查点的四项蒸馏损失如下（[align_heads.py#L90](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/align_heads.py#L90)，[modeling_lingbot_vla_v2.py#L720](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L720)）：

| 日志字段 | 教师目标 | 特征回归损失 | 外部权重 |
|---|---|---|---:|
| `depth_loss` | 当前帧的 RGB-D 特征 | Smooth L1 | 0.004 |
| `future_depth_loss` | 未来帧的 RGB-D 特征 | Smooth L1 | 0.004 |
| `current_video_loss` | 当前帧的视频图像块特征 | 均方误差加 $0.2(1-\text{平均余弦相似度})$ | 0.004 |
| `future_video_loss` | 未来帧的视频图像块特征 | 均方误差加 $0.2(1-\text{平均余弦相似度})$ | 0.004 |

两个未来任务都在图像特征直接传入蒸馏头的路径上截断梯度，查询路径仍能把训练信号传回主干——否则蒸馏头可直接改写当前图像特征来预测未来，绕过未来查询并干扰当前场景表征；截断后未来监督只能经由 8 个未来查询回流，迫使其压缩与任务相关的未来几何与运动信息。未来帧由此通过教师目标影响学生参数。推理时，学生仅根据当前图像和指令更新未来查询，动作分支直接读取查询的隐藏状态，无需运行教师或蒸馏头。

> [!WARNING] 首个配置视角与首个可用视角
> 教师读取按配置顺序实际存在的第一路相机，学生蒸馏头则按固定偏移读取第一段视觉特征。若顶视相机缺失而只有腕部相机可用，图像预处理仍能补齐空槽，但教师看到腕部画面，学生头直接读取的却是顶视段。使用该配置时应同时核对首个视角、视觉边界和图像网格大小。

记第 $j$ 项蒸馏损失为 $L_j$，相应的外部权重为 $\lambda_j$，总目标为 $L_{\rm act}+L_{\rm bal}+L_z+\sum_j\lambda_jL_j$。日志记录的是各蒸馏项乘外部权重之前的值。因此，从日志还原各项对总损失的贡献时，需先将表中四个分项分别乘以 0.004（该较小系数使四项密集特征回归保持辅助量级，避免梯度压过主动作目标 $L_{\rm act}$），再与动作损失及两项路由损失相加。

> [!NOTE] 逐样本归约的范围
> 设置 `reduction="none"` 后，策略返回形状为 `[B]` 的损失向量。只有动作损失在每条样本内部独立归约，路由和蒸馏损失均为批次标量，广播后加到每一项上。因此，用这个向量给样本重新加权时，同一批次内各样本之间的损失差异只来自动作项。

### 4.6 训练成本的拆分

冻结教师独立于策略的模块树，训练首次请求蒸馏目标时才加载相应权重。后续批次复用这些教师，将生成的目标统一转为 `bfloat16`。为了区分首次加载的开销与每步持续发生的计算，可按下表分别计时（[modeling_lingbot_vla_v2.py#L1964](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1964)，[modeling_lingbot_vla_v2.py#L2067](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2067)，[modeling_lingbot_vla_v2.py#L2231](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2231)）：

| 阶段 | 主要开销 | 计时边界 |
|---|---|---|
| 首次加载 | 获取权重、构造教师并放到运行设备 | 单列首次使用耗时 |
| 几何估计与特征提取 | MoGe-2 前向、GPU 到 CPU 的数据传输、逐图拟合、偏移回传及 MoRGBD 前向 | 区分当前帧与可选的未来帧，单列拟合耗时 |
| 视频特征提取 | DINO-Video 的多帧注意力 | 计入预热副本，按实际输入帧数比较 |
| 学生训练 | 双流前向、蒸馏头重采样、损失计算及反向传播 | 在教师目标就绪后计时 |

## 5. 推理与闭环执行

### 5.1 前缀 KV 缓存与反向积分

按训练时的约定，$t=1$ 对应纯噪声，$t=0$ 对应干净动作。推理从 $x_1=\epsilon$ 出发，默认做 10 步 Euler 积分，每步更新 $x\leftarrow x-v_\theta/10$。采样入口 `sample_actions` 要求 `use_cache=True`，先逐层缓存图文与查询前缀的键和值，随后只重算状态与带噪动作组成的后缀（[modeling_lingbot_vla_v2.py#L1114](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1114)）。

```text
生成动作块(当前图像, 指令, 状态):
    编码图文和已启用的查询，逐层填充前缀 KV 缓存
    x ← 标准高斯噪声 [B,50,55]
    for j = 0, …, 9:
        t ← 1 - j / 10
        用状态、x 和 t 构造后缀 [B,51,768]
        以缓存的前缀和本轮后缀为条件，预测末尾 50 步的速度 v
        x ← x - v / 10
    return x
```

每轮 `predict_velocity` 都将缓存的前缀键值与本轮后缀键值临时拼接，下一轮仍从同一份前缀缓存开始。由于只需计算后缀查询，三相机示例中的注意力掩码由训练时的 `[B,337,337]` 缩为 `[B,51,337]`（注意力配对数降至 $51/337\approx15.1\%$，且 10 步去噪全程跳过 286 个前缀 token 的主干前馈）。常规去噪循环还会复用首轮计算的后缀位置编号、RoPE 旋转因子与掩码（[modeling_lingbot_vla_v2.py#L1825](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1825)，[modeling_lingbot_vla_v2.py#L330](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L330)）。

### 5.2 动作队列与机器人坐标还原

整块接口 `predict_action_chunk` 返回归一化的标准动作 `[B,50,55]`。逐步接口 `select_action` 在队列为空时生成新块，将前 `n_action_steps` 步入队，每个控制周期弹出 `[B,55]`。经过槽位逆映射、反归一化及可选的绝对量恢复，六维机械臂最终收到 `[B,6]` 的命令（[modeling_lingbot_vla_v2.py#L2247](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2247)）。

默认每次入队 50 步，队列耗尽后策略才基于新观测重规划。缩短 `n_action_steps` 可以提前引入反馈，每次规划仍需为整段 50 步动作求解速度场。若希望在执行旧块的同时生成新块，可通过整块接口传入推理延迟和上一块的剩余动作，启用实时动作分块（RTC）引导。

> [!WARNING] RTC 引导中的动作空间
> 启用 RTC 且存在上一块剩余动作时，每轮 `denoise_step` 结合推理延迟与旧块计算引导速度。这条路径绕过整段去噪的 CUDA 图，仍可复用前缀 KV 缓存。剩余动作须保留在归一化的 55 维标准空间内；若传回已经发给机器人的六维命令，维度和单位都会与当前采样不符（[modeling_lingbot_vla_v2.py#L1178](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1178)）。

## 6. 实现细节、局限与实验对照

评估未来监督的作用时，应固定学生查询数、首个相机视角与动作目标，分别改变当前几何、未来几何和视频特征的损失权重，比较各项对动作预测的影响。直接清空 `align_params` 会同时移除查询和相应模块，使本例的前缀从 286 缩短到 270，实验结果也就包含了学生结构变化的影响。

分析未来信息的来源时，可固定当前图像与指令，只替换教师的末帧。按帧因果的注意力保证当前帧的视频图像块特征独立于末帧，未来帧的特征则可以利用当前帧。相关判据见 [[algorithms/foundations/attention|注意力可见性]]，其他未来特征预测方法见 [[algorithms/world/jepa|VLA-JEPA 的未来信息问题]]，同系列的世界模型见 [[algorithms/world/lingbot_va|LingBot-VA]]。

| 闭环表现 | 优先检查的中间量 | 验证方法 |
|---|---|---|
| 只有夹爪动作异常 | 标准向量第 28 列及其反向来源 | 从原始夹爪列追踪到 `effector.position`，再核对逆映射写回的列号 |
| 仅在缺少相机时退化 | 视角掩码、首段视觉特征与教师视角 | 比较配置中的第一路相机和批次中第一路实际可用的相机 |
| 各动作维度出现等比例偏差 | 检查点统计量与相对动作开关 | 逐步比较归一化动作、反归一化结果和加回参考状态后的目标值 |
