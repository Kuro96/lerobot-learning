# MolmoAct2：逐层交叉注意力与两种动作表示的联合训练

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/g05|下一章：G0.5]]

MolmoAct2（[Fang 等，2026](https://arxiv.org/abs/2605.02881)）以图像、指令和机器人状态为条件，在同一视觉语言主干上学习离散动作预测与连续流匹配。联合训练时，语言模型自回归地预测动作 token，动作专家各层则通过交叉注意力读取对应语言层的键和值，并用掩码屏蔽示范动作序列。LeRobot 0.7.2 的策略入口 `MolmoAct2Policy` 支持两项任务单独或联合训练，推理时选用一个动作头（[外层策略#L607](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L607)）。

## 1. 输入输出与数据契约

记批大小为 $B$，动作维度为 $D$，每次预测从当前帧开始的 $H$ 步动作，其中前 $R$ 步用于执行。训练时，每条示范独立采样 $K$ 个流时间；连续推理时，从噪声生成一条轨迹需要 $N$ 步积分。因而，增大 $K$ 会让同一条示范在训练中覆盖更多噪声水平，推理时速度场的求值次数仍由 $N$ 决定（[策略配置#L283](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L283)）。

| 参数 | 符号 | LeRobot 默认值 | 含义 |
|---|---|---|---|
| `n_obs_steps` | — | 1 | 各相机提供同一时刻的图像 |
| `chunk_size` | $H$ | 30 | 动作相对当前帧的偏移为 $0,\ldots,H-1$ |
| `n_action_steps` | $R$ | 30 | 整块接口返回的步数，满足 $1\le R\le H$ |
| `expected_max_action_dim` | — | 32 | 连续动作专家的输入与输出维度，要求 $D\le 32$ |
| `num_flow_timesteps` | $K$ | 8 | 每条示范用于计算流损失的独立时间样本数 |
| `num_inference_steps` | $N$ | `None` | 沿用检查点的积分步数，示例检查点为 10 |

下文采用 `franka_molmoact` 的机器人规格，取 $B=2$，每条样本包含两幅相机图像、7 维状态和 $H=10$ 步、$D=7$ 维的示范动作。这里的 10 步来自统计文件中该标签的 `action_horizon`，与外层新建配置的 30 步有所区别（[原始模型配置](https://huggingface.co/allenai/MolmoAct2/blob/e432d85f6e039edca44afb93c262f3084ab72a9c/config.json)、[图像处理配置](https://huggingface.co/allenai/MolmoAct2/blob/e432d85f6e039edca44afb93c262f3084ab72a9c/processor_config.json)、[统计文件](https://huggingface.co/allenai/MolmoAct2/blob/e432d85f6e039edca44afb93c262f3084ab72a9c/norm_stats.json)）。

### 1.1 策略接口与动作模式

两份 `modeling_molmoact2.py` 分属策略层与模型层。外层策略管理训练目标、动作队列与实时动作分块（RTC）。在 `molmoact2_hf_model/` 中，`MolmoAct2Model` 连接视觉主干、文本 Transformer 和动作专家，`MolmoAct2ForConditionalGeneration` 提供词表投影和独立预测接口（[内置主干#L2709](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L2709)、[生成模型#L3662](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3662)）。

| 调用入口 | 输入与计算 | 返回值 |
|---|---|---|
| `MolmoAct2Policy.forward` | 已打包的训练批次，按 `action_mode` 计算损失 | 标量或逐样本损失，以及各分项指标 |
| `MolmoAct2Policy.predict_action_chunk` | 已打包的观测提示，按 `inference_action_mode` 选择动作头 | 归一化动作块 $[B,R,D]$，由后处理器还原量纲 |
| `MolmoAct2ForConditionalGeneration.predict_action` | 图像、任务、原始状态、处理器和 `norm_tag`，可启用深度前缀 | 已反归一化的动作，可同时返回深度缓存（[内置模型#L4528](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L4528)） |

原始检查点的 `action_mode` 描述模型具备的动作头，外层策略的同名参数决定训练目标。离散训练将示范轨迹编码成 FAST 动作 token，追加到观测提示之后；连续训练直接以浮点动作块构造速度目标。两种监督可以共享一次主干前向计算，部署时仍须将 `inference_action_mode` 解析为一种明确的生成方式（[模式校验#L309](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L309)）。

| 外层 `action_mode` | 检查点要求 | 追加 FAST 序列 | 训练目标 | 可选推理方式 |
|---|---|---|---|---|
| `continuous`（默认） | 有动作专家 | 否 | 速度均方误差 | `continuous` |
| `discrete` | `discrete` 或 `both` | 是 | 动作 token 交叉熵与可选辅助项 | `discrete` |
| `both` | `both` 且有动作专家 | 是 | 两项损失之和 | `continuous` 或 `discrete` |

> [!WARNING] 离散训练的模式冲突
> 推理模式默认也为 `continuous`。若只将 `action_mode` 改为 `discrete`，配置校验会因推理仍选用连续动作头而报错。纯离散策略可将两个参数都设为 `discrete`；联合训练后的策略可在两种推理方式中任选其一，两路输出不会自动融合（[策略配置#L409](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L409)）。

### 1.2 机器人配置与分位数归一化

从原始模型初始化时，`norm_tag` 同时决定数值变换和提示中的机器人信息。标签元数据中的 `action_horizon`、`n_action_steps` 可分别覆盖 $H$ 和 $R$，`setup_type`、`control_mode` 则只补充空字段。新建处理器时，该标签的统计量会替换传入的数据集统计量（[标签解析#L264](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L264)、[处理器构造#L1275](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L1275)）。

> [!NOTE] 原始模型初始化与策略恢复
> `checkpoint_path` 指向原始模型。下载时排除远端 Python 文件，模型由仓库内置实现构建，随后严格核对 safetensors 权重并按各参数的目标精度载入（[下载解析#L31](../../../lerobot/src/lerobot/policies/molmoact2/utils_molmoact2.py#L31)、[权重加载#L671](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L671)）。
>
> 通过 `policy.path` 恢复 LeRobot 策略时，训练模式、已解析的机器人配置和处理管线随策略恢复，跳过原始标签的再次解析。若微调时注入新统计量，归一化与反归一化会共用更新后的统计量，限幅步骤同步采用相应掩码。动作范围异常时，应先核对当前生效的统计量及掩码（[统计量覆盖#L1180](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L1180)）。

状态和动作默认逐维做分位数归一化。以动作标量 $a$ 为例，记该维的第 1 和第 99 百分位数为 $q_{01}$ 与 $q_{99}$。当该维参与归一化且 $q_{99}>q_{01}$ 时，两个分位点分别映射到 $-1$ 和 $1$，区间外的值截断到相应端点。忽略数值稳定项，归一化结果为

$$
\tilde a=\operatorname{clip}\left(2\frac{a-q_{01}}{q_{99}-q_{01}}-1,-1,1\right).
$$

夹爪开度常用无量纲数值表示。默认 `normalize_gripper=False` 时，处理器优先采用统计文件中维度匹配的布尔 `mask`，否则按特征名中是否含 `gripper` 识别夹爪列。若示例最后一列为 0.75，掩码为 `False` 时保留 0.75；若按分位区间 $[0,1]$ 归一化，同一读数会变为 0.5（[掩码生成#L567](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L567)）。

> [!WARNING] 夹爪量程与关节校准
> 当有效掩码和可靠列名均缺失时，处理器无法识别夹爪列，会在构造掩码时报错。跳过归一化的列若超出 $[-1,1]$ 也会报错。对于以 0–100 表示开度的夹爪，应启用 `normalize_gripper=True` 并提供相应量程的统计量（[范围校验#L648](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L648)）。
>
> 关节校准另由方向符号 $s_q$ 和零点偏移 $b_q$ 决定。下标 $r,m$ 分别表示硬件和模型坐标。可选的坐标变换在归一化前将状态转换为 $q_m=s_q\odot q_r+b_q$，在反归一化后将动作还原为 $a_r=s_q\odot(a_m-b_q)$。当各维 $s_q=\pm1$ 时，两种变换互逆（[状态变换#L1092](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L1092)、[动作变换#L1130](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L1130)）。
>
> 例如，单关节取 $s_q=-1,b_q=90^\circ$ 时，硬件读数 $20^\circ$ 对应模型状态 $70^\circ$，模型命令 $65^\circ$ 对应硬件目标 $25^\circ$。输入侧的坐标变换只作用于状态，训练前还须核对示范动作的记录坐标，确保目标命令与模型采用同一约定。

### 1.3 观测提示与动作张量

多相机提示按顺序为各视角添加 `Image 1`、`Image 2` 等前缀，因此交换相机键的顺序会改变图像与编号的对应关系。显式指定的 `image_keys` 优先，缺少其中任一路图像都会报错。自动选择时先匹配标签中的相机键，再采用策略配置的视觉特征；若选出的键与输入不符，处理器可改用实际观测中的相机。

任务文本先去除常见前缀与句末标点，整理空白并转为小写，多句指令之间用分号分隔。例如，`Task: Pick up the cup. Move left!` 变为 `pick up the cup; move left`。状态则逐维离散化，归一化标量 $s$ 对应一个 `<state_i>`，默认 256 个取值的编号为（[提示打包#L940](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L940)、[状态离散化#L369](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L369)）：

$$
i=\operatorname{round}\!\left(\frac{\operatorname{clip}(s,-1,1)+1}{2}\times255\right).
$$

例如，$s=-1,0,1$ 分别对应编号 0、128、255。提示依次包含图像占位符、任务、机器人设置、状态段与控制模式，以助手侧的 `<action_output>` 结束。即使只训练连续动作，批次仍须提供 `observation.state`；动作专家通过语言层读取状态，`prepare_context` 会拒绝额外传入的连续状态嵌入（[内置模型#L723](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L723)）。

> [!NOTE] 为何连续专家也经由离散状态词元读取本体状态
> 将状态统一编入语言提示后，离散与连续两路动作头共用同一套观测前缀，联合训练时无需为动作专家另建状态分支，也使主干一次前向即可服务两项监督。代价是状态精度受 256 档离散化限制：相邻档位间距为分位跨度 $q_{99}-q_{01}$ 的 $1/255\approx0.39\%$，最大舍入误差为半档（约 $0.20\%$）。

同一条示范在两种动作头中有不同的张量表示。FAST 编码沿时间轴处理每个真实动作维度，连续动作专家则要求所有机器人使用统一的 32 维输入。处理器保留原始维度的归一化动作，另生成补零后的浮点张量和两张布尔掩码；若 $D>32$，打包阶段会直接报错（[动作补齐#L883](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L883)）。

| 张量 | 示例形状 | 含义 |
|---|---|---|
| FAST 编码输入 | `[2,10,7]` | 每步保留 7 个真实动作分量 |
| 连续动作目标 | `[2,10,32]` | `float32`，每步末尾补 25 个零 |
| `action_dim_is_pad` | `[2,32]` | 每行前 7 项为 `False`，后 25 项为 `True` |
| `action_horizon_is_pad` | `[2,10]` | 标准处理器将所有项设为 `False`，回合末尾重复的最后一帧动作仍参与监督 |

## 2. 模型结构与信息流

### 2.1 从图像块到视觉 token

示例检查点采用 `crop_mode=resize`，将每幅图整体缩放到固定分辨率。视觉主干在 729 个图像块上提取局部特征，再将空间相邻的块池化为 196 个视觉 token。池化缩短了文本 Transformer 需要处理的序列，同时保留了图像的二维布局。记含填充的图文序列长度为 $L$，双相机批次的维度变化如下。

| 阶段 | 形状或数量 | 计算过程 |
|---|---|---|
| 图像预处理与分块 | 每图 $27^2=729$ 块 | 统一通道顺序，处理灰度图与透明通道，缩放至 $378\times378$，按 $14\times14$ 分块；每块有 $14^2\times3=588$ 个数（[通道处理#L309](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L309)、[图像分块#L271](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/image_processing_molmoact2.py#L271)） |
| 恢复样本与相机轴 | `[4,729,588]` → `[2,2,729,588]` | `build_batched_images` 根据每条提示中图像结束 token 的数量恢复分组（[内置模型#L3189](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3189)） |
| 构造池化索引 | 每图 $14\times14=196$ 组 | 将 $27\times27$ 的索引网格用 $-1$ 补成 $28\times28$，再按 $2\times2$ 分组；每组有 4 个索引，右下角仅 1 个有效（[池化索引#L255](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/image_processing_molmoact2.py#L255)） |
| 拼接视觉特征 | 每块 $1152\times2=2304$ 维 | `vit_layers=[-3,-9]` 按 27 层换算为从零计数的第 24、18 层，实际构建到索引 24，按配置顺序拼接两层特征（[视觉主干#L1739](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L1739)） |
| 注意力池化与投影 | 每图 196 个 2560 维向量 | 以组内有效块的特征均值为查询做注意力池化，再投影到文本隐藏维度（[池化查询#L1841](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L1841)） |
| 合并图文嵌入 | `[2,L,2560]` | 每幅图展开为 196 个 `<im_patch>` 及两端的边界 token；四幅图共 784 个视觉向量，逐一加到相应的文本嵌入上（[占位符展开#L121](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/processing_molmoact2.py#L121)、[嵌入合并#L3481](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3481)） |

> [!WARNING] 多相机池化索引的偏移
> 同一样本的两幅图沿图像块维度拼接后，第二幅图的有效索引须加上 729，负索引保持原值。若遗漏偏移，第二幅图会读取第一幅图的特征，输出形状仍然正确。`build_input_embeddings` 会检查占位符与有效特征的数量，数量不符会报错，但这种索引错位能通过数量检查（[索引偏移#L3316](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3316)）。

> [!NOTE] 视角与时间轴
> 每图 196 个视觉 token 对应上述检查点的单裁剪设置。内置模型还支持重叠裁剪与视频采样。标准 LeRobot 处理器将各相机的当前图像展平后传给 `images`，因此示例中的两幅图表示同一时刻的两个视角，观测历史仍为一帧（[视频采样#L676](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/video_processing_molmoact2.py#L676)）。

### 2.2 序列长度与 RoPE 位置编号

上下文预算按每幅图 196 个 token 估算，另为固定提示、任务文本和安全余量分别预留 80、32、32 个 token，再加上状态维度。离散或联合训练还需为动作序列预留 $4+H\max(6,\lceil0.95D\rceil)$ 个 token。各项相加后向上取整至 64 的倍数，实际动作序列长度由 FAST 的压缩结果决定（[长度估算#L79](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L79)）。

| 输入内容 | 双相机、7 维状态、10 步 7 维动作的预算 | 有效长度上限 |
|---|---|---:|
| 仅观测提示 | $392+80+32+7+32=543$ | 576 |
| 观测提示与离散动作 | 额外预留 $4+10\times7=74$，合计 $543+74=617$ | 640 |

文本先在左侧补齐至 8 的倍数，内置处理器随后插入序列起始 token（BOS）。因此，有效长度上限为 640 时，含填充的物理长度最多为 641。打包器分别检查每行有效 token 数和整个批次的物理长度，任一超出相应上限都会报错（[BOS 插入#L230](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/processing_molmoact2.py#L230)、[长度校验#L1017](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L1017)）。

旋转位置编码（RoPE）采用有效掩码的前缀和减一作为位置编号，负值截为零。例如，若某行开头有 12 个填充，首个有效 token 在物理列 12，其 RoPE 编号仍为 0。增量解码时，KV 缓存按物理列写入，RoPE 编号则按各样本的有效长度推进，两者之间的差值来自左侧填充（[位置编号#L58](../../../lerobot/src/lerobot/policies/molmoact2/utils_molmoact2.py#L58)）。

### 2.3 语言层与动作专家的逐层交叉注意力

连续动作专家的每个 Transformer 块都从同一深度的语言层读取条件，因此语言层数与专家块数必须相等，示例中均为 36。每个语言层只对 $B=2$ 条序列计算一次键和值。对于同一观测下的 $K=8$ 个带噪动作块，专家共享这份条件，但各自根据当前动作和流时间构造查询（[逐层联合前向#L1310](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1310)）。

| 第 $\ell$ 层的计算 | 键、值各自的形状 | 信息来源与变换 |
|---|---|---|
| 提取语言层的键和值 | `[B,8,L,128]` | 联合投影拆分为查询、键和值。设置 `collect_layer_kv_states=True` 后，在查询与键完成归一化和 RoPE 后、为 32 个查询头复制键值前提取（[文本注意力#L2190](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L2190)） |
| 合并语言层的 8 个 KV 头 | `[B,L,1024]` | 将每个 token 的 8 组 128 维特征拼接为一个向量（[缓存重排#L2790](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L2790)） |
| 投影到专家的注意力空间 | `[B,L,8,96]` | 键和值各用一个跨层共享的投影映射到 768 维，再分为 8 个头；各专家块单独对交叉注意力的键做归一化（[专家投影#L592](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L592)） |
| 按流时间样本扩展 | `[B×K,L,8,96]` | 同步扩展可见性掩码，供 16 个带噪动作块分别查询 |

对第 $\ell$ 层的一个注意力头，记动作查询为 $Q^a_\ell$，投影后的键和值为 $\bar K_\ell,\bar V_\ell$。每个动作步提供一行查询，每个语言 token 提供一行键和值，向量维度均为 96。记 $M_{\rm context}$ 为限制动作专家可见范围的加性掩码，则该头的交叉注意力输出为

$$
C_\ell=\operatorname{softmax}\!\left(
\frac{Q^a_\ell \bar K_\ell^\top}{\sqrt{96}}+M_{\rm context}
\right)\bar V_\ell .
$$

在双相机示例中，每个头有 10 行查询和 $L$ 行键，整批注意力分数的逻辑形状为 `[16,8,10,L]`。其中 16 来自批大小与流时间采样数的乘积，第二维的 8 是注意力头数。沿最后一维归一化后，各动作步可以对不同相机区域、离散状态和任务文字赋予不同权重。

> [!NOTE] 单向跨层交叉注意力的复用收益与共享投影取舍
> 语言层不反向读取动作，使单次主干前向的逐层键值可复用给全部 $K=8$ 个流时间样本（推理时复用给全部 $N$ 步），将多步采样的额外开销局限在 768 维动作专家内。跨 36 层共享 $1024\to768$ 的键值投影省去约 5505 万权重参数，各专家块单独对键做归一化则用于补偿不同语言层的尺度差异。

### 2.4 动作专家的时间调制与残差更新

每个 `ActionExpertBlock` 依次执行动作自注意力、跨模态交叉注意力和门控前馈计算。流时间 $t$ 的嵌入经投影得到九组参数，为每个子层 $F_j$ 分配偏置 $\beta_j$、缩放量 $\gamma_j$ 和残差门值 $g_j$。记动作隐藏状态为 $z$，则三次残差更新具有相同的形式（[专家块#L487](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L487)）：

$$
z\leftarrow z+g_j(t)\odot F_j\!\left(
(1+\gamma_j(t))\odot\operatorname{RMSNorm}_j(z)+\beta_j(t)\right).
$$

动作自注意力用 RoPE 表示块内步序。示例配置为 `causal_attn=false`，因此较早的接近动作也能参考后续带噪的抓取姿态。交叉注意力随后引入同层语言条件，门控前馈层在 $768\times4=3072$ 维中间空间中变换特征。经过全部专家块后，输出层将每步的隐藏状态投影回 32 维，得到速度预测（[门控前馈#L411](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L411)）。

### 2.5 联合训练中的目标可见性

联合训练把真实动作 token 追加在提示末尾。若专家能直接读取这些 token，流匹配就可以借助部署时缺失的示范轨迹预测速度。为此，语言主干以因果掩码阻止后续动作信息传回提示，交叉注意力再屏蔽从 `<action_start>` 到 `<action_end>` 的整个区间以及序列结束 token（EOS）。纯连续训练只需保留普通的有效提示掩码（[专家可见性#L1077](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1077)）。

| 联合训练的序列片段 | 语言模型的预测任务 | 动作专家能否读取该片段的键和值 |
|---|---|---|
| 图像、任务、设置、状态与控制模式 | 提供观测条件 | 有效且非 EOS 的 token 可见 |
| `<action_output>` | 预测 `<action_start>` | 可见 |
| `<action_start>` 与其后的动作 token | 依次预测动作 token 和 `<action_end>` | 不可见 |
| `<action_end>` 与紧邻的 EOS | 由 `<action_end>` 预测 EOS | 不可见 |

> [!NOTE] 训练与原生预填充的掩码差异
> 逐层流训练构造注意力偏置时显式传入 `token_type_ids=None`，保持语言序列的因果性。纯离散训练直接调用主干；内置模型在原生预填充时若收到图像类型信息，会允许图像 token 双向可见。因此，比较训练与推理的逐层键值时，应先对齐语言自注意力掩码（[流训练#L1277](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1277)、[原生预填充#L3548](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3548)）。
>
> 示例检查点的 BOS 与 EOS 编号同为 151645。联合模式按编号从专家的交叉注意力中排除 EOS 时，开头的 BOS 也会被屏蔽。纯连续微调切换到联合模式后，即使观测提示保持不变，专家可读的提示 token 集合也会随之改变。

## 3. 训练目标与损失细节

### 3.1 流时间采样与速度目标

MolmoAct2 取 $t=0$ 为噪声端、$t=1$ 为数据端。设采样偏移、尺度和上限分别为 $o,s_t,c_t$，默认 $o=0.001,s_t=0.999,c_t=1$。先独立抽取 $z_t\sim\operatorname{Beta}(1,1.5)$，再作线性变换 $t=o+(\min(c_t,o+s_t)-o)z_t$。调低 `cutoff` 至原上限以下会压缩整个采样区间（[时间采样#L409](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L409)）。

记第 $b$ 条归一化示范动作块为 $a_b$，第 $k$ 次独立采样的标准高斯噪声为 $\epsilon_{bk}$，相应流时间为 $t_{bk}$。同一个带噪动作块的全部时间步与动作维度共享这一流时间。沿噪声与示范之间的直线插值，对时间求导即可得到目标速度（[流输入构造#L1166](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1166)）：

$$
x_{bk}(t)=(1-t_{bk})\epsilon_{bk}+t_{bk}a_b,\qquad
u_{bk}=\partial_t x_{bk}=a_b-\epsilon_{bk}.
$$

| 训练张量 | 示例形状 | 计算方式 |
|---|---|---|
| 流时间 | `[2,8]` | 每条示范采样 8 次，各次之间没有先后依赖 |
| 噪声、插值动作与目标速度 | `[2,8,10,32]` | 默认将动作和噪声的填充列同时置零，再计算插值与速度 |
| 动作专家输入 | `[16,10,32]` | 合并批次轴和采样轴，语言主干仍只处理两条序列 |
| 预测速度 | `[2,8,10,32]` | 恢复批次轴和采样轴，与目标速度逐元素比较 |

> [!NOTE] 流时间采样与显存占用
> 增大 $K$ 时，语言主干仍只编码一次观测，动作激活、按流时间扩展的逐层上下文与交叉注意力分数则随 $K$ 增长。显存紧张时可优先检查这三部分。启用梯度检查点后，反向传播会将同层语言块与动作专家块一起重算（[梯度检查点#L1481](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1481)）。

### 3.2 有效维度与时间步的损失归约

记样本 $b$ 的有效动作列集合为 $D_b$，第 $h$ 个动作步的有效标志为 $m_{bh}$，预测速度为 $v_{bkhd}$。默认流损失先在每一步的有效动作列上平均，再沿 $K,H$ 两个轴平均。时间掩码还可用于专家的动作自注意力，防止有效动作步读取补齐步。单样本目标为（[流损失归约#L1496](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1496)）：

$$
L_{\rm flow}^{(b)}
=\frac1{KH}\sum_{k,h}m_{bh}
\frac{\sum_{d\in D_b}(v_{bkhd}-u_{bkhd})^2}{|D_b|}.
$$

示例中每条样本有 $8\times10\times7=560$ 个有效标量。若仅一个坐标的速度误差为 2，其余为零，单样本损失为 $4/560$。若把每步的分母从 7 改为 32，补零列会将该机械臂的损失缩小到原来的 $7/32$。默认 `mean` 归约最后再对批内样本取平均，`none` 则返回长度为 $B$ 的向量。

> [!WARNING] 填充时间步仍计入分母
> 标准处理器将 `action_horizon_is_pad` 全部设为 `False`，所以回合末尾超出范围的动作沿用最后一帧并继续参与监督。若手动将某步设为无效，该步的误差会被置零，时间分母仍为 $H$。这与填充列从有效维数中扣除的处理不同。

### 3.3 FAST 编码与离散监督

离散分支用 `UniversalActionProcessor` 沿时间轴对各动作维度做正交离散余弦变换（DCT）。按发布的分词器配置，系数乘 10 后舍入，先按频率、再按动作列展平。每个整数减去 `min_token=-55` 后以零为下限，映射成字符，再做字节对编码（BPE），动作词表包含 2048 个码（[动作编码#L82](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/action_tokenizer.py#L82)、[分词器配置](https://huggingface.co/allenai/MolmoAct2-FAST-Tokenizer/blob/d45593b4c863d0bc1ca064f8b352fa16b75c38e8/processor_config.json)）。

例如，单列两步恒值动作 $(0.5,0.5)$ 的正交 DCT 为 $(1/\sqrt2,0)$，量化后得到 $(7,0)$，平移后得到字符码 $(62,55)$。字符码 62 和 55 是 BPE 的输入，最终动作码号由训练得到的合并规则决定。对每个动作码 $c$，打包器写入语言词表中的 `<action_c>`，并为整段序列添加起止 token 和 EOS（[动作序列打包#L979](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L979)，频域推导见 [[algorithms/vla/fast|FAST]]）。

> [!WARNING] 动作维度与标签边界
> 示例中 FAST 处理 10 步 7 维动作，解码需还原 70 个系数。误用补齐至 32 维的张量会使系数数目增至 320。监督标签覆盖 `<action_start>` 至 `<action_end>` 的闭区间以及紧邻的 EOS，其余均为 `-100`。若起始 token 缺少配对的结束 token，或整行缺少动作序列，标签构造会报错（[标签生成#L908](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L908)）。

语言模型将标签左移一位，仅把对应有效标签的隐藏状态投影到完整词表。记第 $i$ 个有效预测的 logits 为 $\ell_i$，目标编号为 $y_i$，配分函数为 $Z_i=\sum_r e^{\ell_{ir}}$，所属样本为 $b(i)$，样本 $b$ 的有效标签数为 $n_b$。单进程默认目标由加权交叉熵和可选的配分函数正则项组成（[离散损失#L1513](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1513)）：

$$
w_i=\frac{2}{\sqrt{n_{b(i)}}},\qquad
L_{\rm disc}=\frac{\sum_i w_i\left[\log Z_i-\ell_{i,y_i}
+10^{-4}(\log Z_i)^2\right]}{\sum_i w_i}.
$$

> [!NOTE] 平方根长度加权与配分函数正则项的动机
> FAST 序列长度随轨迹复杂度变化：词元等权（$w_i=1$）令长序列主导梯度，样本等权（$w_i=1/n_b$）令短序列单 token 梯度过大；$w_i\propto1/\sqrt{n_b}$ 取两者折中（常数 2 在归约中相消）。交叉熵对 logits 平移不变，$10^{-4}(\log Z_i)^2$ 将 $\log Z_i$ 锚定在 0 附近以防低精度漂移，且不改变最优分布。

每个 token 的权重随序列长度的平方根递减，因此整条样本的总权重为 $2\sqrt{n_b}$。例如，两条动作序列分别有 9、36 个有效标签，总权重为 6、12，贡献比为 $1:2$。逐样本返回时，各自的加权损失和乘以批大小再除以全批权重和，对返回向量取平均即可恢复本批目标（[逐样本归约#L588](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L588)）。

> [!NOTE] 分布式训练的权重分母
> 各进程上的有效标签数可能不同。分布式 `mean` 归约先将权重分母跨进程求和，再除以进程数。每个进程用自己的加权损失和除以这一共同分母，随后对各进程的梯度取平均，从而使每个有效标签按其在全局批次中的权重参与更新。

### 3.4 联合目标与梯度隔离

联合模式直接用逐层流训练得到的最终文本隐藏状态计算离散损失，总目标为 $L_{\rm disc}+L_{\rm flow}$。同一次前向中，中间各层的键和值为连续动作提供条件，最后一层的隐藏状态用于预测动作 token。纯离散模式单独运行语言主干，纯连续模式则省去 FAST 编码和完整词表投影（[联合损失#L1959](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1959)）。

交叉注意力掩码决定前向计算时专家能读取的内容，`enable_knowledge_insulation` 则控制流损失能否沿键和值回传。开启隔离时，梯度在专家的键值投影之前截断，专家读取的条件保持不变，投影层和专家仍由流损失训练。联合模式下，离散损失仍可更新主干的可训练参数；纯连续模式下，隔离会切断流损失通往视觉语言适配器的路径（[梯度隔离#L1447](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1447)）。

> [!NOTE] 梯度隔离在联合后训练与本体微调中的不同角色
> 联合后训练初期，新接入的连续专家尚未收敛，其速度误差梯度若直接回传语言主干，易干扰离散语义与动作词元表征；开启隔离可让主干仅由 $L_{\rm disc}$ 塑造，专家专注学习读取逐层键值。进入纯连续本体微调后，已无 $L_{\rm disc}$ 监督，关闭隔离（参见第 5.2 节）才能让流损失经适配器将视觉语言表征适配到目标机器人。

## 4. 推理与闭环执行

### 4.1 连续生成与正向积分

连续推理先对观测提示做一次预填充，将各语言层的 KV 缓存投影为专家条件，同时准备可见性掩码和动作 RoPE，并按积分时间表缓存各专家块的调制参数。示例检查点取 $N=10$，可通过配置 `num_inference_steps` 或调用参数 `num_steps` 覆盖。以 $t=0$ 的标准高斯噪声为起点，显式 Euler 积分按正步长更新（[连续生成#L3090](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3090)、[积分循环#L3029](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3029)）：

$$
x_{(i+1)/N}=x_{i/N}+\frac1N v_\theta(x_{i/N},i/N;\mathrm{KV}),
\qquad i=0,\ldots,N-1 .
$$

```text
连续动作生成(观测提示, N):
    KV ← 预填充提示并提取各语言层的键和值
    专家条件 ← 投影 KV，准备可见性掩码与动作 RoPE
    调制参数 ← 按时间表 0, 1/N, ..., (N-1)/N 预计算
    x ← 将初始噪声 [2,10,32] 的填充列置零
    for i = 0, ..., N - 1:
        v ← 动作专家(x, 专家条件, 调制参数[i])
        将 v 的填充列置零
        x ← x + v / N
        将 x 的填充列置零
    return x
```

例如，取干净动作与初始噪声 $a=0.4,\epsilon=-0.6$，理想直线速度为 $+1$。当 $N=10$ 时，第一次更新从 $-0.6$ 移至 $-0.5$。采用 [[algorithms/vla/eo1|EO-1]] 的反向时间约定时，令 $\tau=1-t$，由链式法则 $\mathrm dx/\mathrm d\tau=-\mathrm dx/\mathrm dt$，同时反转时间和速度即可得到相同轨迹。RTC 分支向通用引导器传入 $1-t$ 和取反后的原始速度，将引导后的速度再次取反，最后按本地正步长更新（[RTC 引导#L1883](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1883)）。

> [!NOTE] 检查点与推理掩码
> 直接使用原始模型时，连续生成沿用该模型的掩码。若外层能从已保存的 LeRobot 策略配置中读出训练模式，策略会显式传入专家掩码。这样，即使原始模型仍记录 `both`，纯连续微调后的策略也能沿用训练时的普通有效提示掩码（[推理掩码#L2032](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L2032)）。

> [!NOTE] CUDA 图复用
> 当模型与动作专家均处于评估模式、所需张量均位于 CUDA 且配置允许时，`ActionCudaGraphManager` 可捕获动作积分循环。再次使用同一张图时，先把新观测对应的上下文复制到静态输入，再重放计算并克隆输出。这样每次重规划仍使用当前观测的键和值（[推理管理器#L191](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/inference.py#L191)）。

### 4.2 离散生成与轨迹还原

离散推理对观测提示预填充后，复用 KV 缓存逐个选择分数最高的 token，待整段生成结束再还原轨迹。默认生成预算为 $16H$，在 10 步示例中为 160 次，传入的 `noise` 对离散路径无效。`<action_end>` 界定动作码的提取范围，循环终止则要求批内所有样本在同一轮输出 EOS（[自回归生成#L1762](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1762)、[终止判据#L1634](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1634)）。

若两条样本在不同轮次分别生成 EOS（因终止判据不按样本记录历史完成状态，已结束的样本会继续生成后续词元），解码仍会继续，直至同轮结束或耗尽预算报错。生成结束后，解码器在首个 `<action_start>` 和其后首个 `<action_end>` 之间提取可识别的动作编号。缺少起始 token 时搜索范围为整段序列，只有起始 token 时则读取至序列末尾（[动作码提取#L545](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L545)）。

> [!WARNING] 解码失败与固定位置命令
> 若生成序列中没有可解码的动作码，外层策略会直接报错。若提取到了动作码，但 BPE 还原的系数无法排列为 `[10,7]`，内置解码器会记录警告，改用全零系数做逆 DCT（[外层解码#L1726](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1726)、[系数还原#L121](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/action_tokenizer.py#L121)）。
>
> 全零系数经逆 DCT 得到全零轨迹。对按分位数归一化的关节，零值经反变换后对应分位区间的中点 $(q_{01}+q_{99})/2$。若控制量是绝对位置，这条固定命令仍可能使关节运动。遇到整块动作突然变为常数时，应同时查看解码警告和反归一化之前的轨迹。

### 4.3 执行长度与重规划节拍

两种生成方式都先产生 $H$ 步动作，随后由外层策略统一取 `[:, :n_action_steps, :action_dim]` 并转为 `float32`。因此，`predict_action_chunk` 返回的是可执行的前 $R$ 步，`chunk_inference_spec` 声明的预测长度也为 $R$。缩短 $R$ 可以提高重规划频率，单次规划仍须完成全部 $H$ 步的生成（[输出切片#L2054](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L2054)、[接口规格#L638](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L638)）。

以 $H=10,R=4,D=7$ 为例，直接调用 `predict_action_chunk` 得到 `[2,4,7]`。逐步接口 `select_action` 在队列为空时生成并按时间顺序存入这 4 步，每次取出 `[2,7]`，队列耗尽后才根据最新观测重规划。后处理依次执行限幅、反归一化和关节坐标还原。RTC 仅支持连续推理的整块接口，开启后调用 `select_action` 会触发断言。

> [!WARNING] 动作专家独立保存生成长度上限
> 加载时，外层将 `chunk_size` 写入生成模型与主干顶层的 `max_action_horizon`，动作专家的子配置在构造时已单独保存整数上限。若外层改为 40 步，专家上限仍为 30 步，`forward_with_context` 会拒绝 40 步的输入。减小返回步数 $R$ 无法绕过生成阶段的校验（[外层覆盖#L1056](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1056)、[专家配置#L451](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/configuration_molmoact2.py#L451)、[专家前向#L812](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L812)）。

## 5. 实现细节、局限与实验对照

### 5.1 MolmoAct2-Think 的深度前缀

论文中的 MolmoAct2-Think 先在 $10\times10$ 的空间网格上预测深度码，每格有 128 个可选码值，再用包含深度信息的逐层键值生成动作。内置模型的独立 `predict_action` 提供这一分支，调用者需使用相应检查点并开启深度推理；要复用上轮深度码，还需在下一次调用时传回深度缓存（[内置预测接口#L4316](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L4316)）。

> [!NOTE] 标准策略的调用范围
> 示例普通检查点配置为 `enable_depth_reasoning=false`、`num_depth_tokens=0`。LeRobot 的 `MolmoAct2Policy` 根据推理模式直接调用连续或离散动作生成分支，跳过独立 `predict_action` 中的深度前缀生成过程（[策略分派#L1998](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1998)）。

自适应深度推理利用相邻观测中局部画面的相似性减少逐个选择深度 token 的次数。它要求批大小为 1，且检查点提供可用的深度码编号与起止 token。没有可用缓存时，所有空间位置都要逐一预测；有缓存时，取第一路相机图像，以深度码数量的平方根为边长建立网格（[自适应深度前缀#L4074](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L4074)）。

| 操作 | 计算规则 | 对动作条件的影响 |
|---|---|---|
| 逐格比较 | 将前后两幅图缩放到每格 $32\times32$，计算各格 RGB 向量的余弦相似度；范数乘积小于 $10^{-8}$ 时取相似度 1 | 仅当相似度低于 0.996 时重新预测该格的深度码（[变化判据#L1167](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L1167)、[阈值#L141](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L141)） |
| 重放连续未变区域 | 将相邻且无需更新的旧码整段送入本轮主干 | 省去逐个选码的计算，仍为这些 token 建立本轮上下文（[深度码重放#L4212](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L4212)） |
| 可选深度门控 | 池化有效非深度 token 的值向量，经线性层与 sigmoid 计算门值；可逐层计算，也可由最后一层生成共享门值 | 同时缩放深度 token 的键和值，调节专家读取深度信息时的权重（[深度门控#L2918](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L2918)） |

> [!NOTE] 为何未变深度码仍需重放前向而非直接复用旧 KV
> $10\times10$ 网格若逐格自回归解码，需在动作生成前串行执行 100 步语言主干解码。将相邻未变格的旧深度码整段送入主干，可把多步串行解码折叠为一次并行前向以降低延迟；仍需重放而非直接沿用上帧 KV 缓存，是因为当前帧图像前缀已更新，深度 token 必须在新图像上下文下重新计算注意力与逐层键值。

### 5.2 训练阶段与微调方式

论文将训练分为离散预训练、接入连续专家的联合后训练和机器人本体微调。随着训练阶段推进，流时间采样数与流损失的梯度路径同时改变。LeRobot 默认采用本体微调阶段的 8 次采样并允许梯度回传，优化目标为连续动作；若还需保留动作 token 的预测能力，可选 `both`，并为 FAST 序列预留上下文空间。

| 训练阶段或配置 | 每块流时间采样数 | 流损失对视觉语言主干的作用 |
|---|---:|---|
| 论文：离散预训练 | — | 学习离散动作预测，尚未接入连续专家 |
| 论文：联合后训练 | 4 | 隔离流损失梯度，由离散目标训练主干 |
| 论文：本体微调 | 8 | 允许流损失回传 |
| LeRobot 默认 `continuous` | 8 | `enable_knowledge_insulation=False`，流损失可更新主干适配器 |

默认 `train_mode_vlm=lora` 时，适配器覆盖语言主干、视觉模块与连接器中的指定线性层，以及词表投影。安装适配器后，动作专家的基础参数重新设为可训练。若任务只需复用固定的视觉语言表征，可设 `train_mode_vlm=freeze`，该模式仅允许连续训练（[适配器目标#L2097](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L2097)、[专家参数#L2168](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L2168)）。

优化器将可训练参数按语言主干、视觉模块、连接器和动作专家分组。LoRA 模式下，前三组统一使用 $5\times10^{-5}$ 的学习率；全量微调 `fft` 才分别读取三组配置。因此，仅修改 `optimizer_lr` 未必改变适配器的实际步长。动作专家在两种模式下都单独读取 `optimizer_action_expert_lr`（[优化器分组#L899](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L899)）。

### 5.3 数据组织与低精度更新

原实现支持将多条序列拼入同一样本，也可借助时间掩码混合不同长度的动作块。LeRobot 0.7.2 每个样本只取一条轨迹中的固定长度动作块，回合末尾沿用最后一帧的动作。比较两套训练结果时，应同时记录块长、末尾动作的监督方式和梯度隔离设置，以区分训练数据与梯度路径的差异（[实现差异#L507](../../../lerobot/docs/source/molmoact2.mdx#L507)）。

原实现保留 `float32` 主权重，LeRobot 默认将主干的大部分矩阵存为 `bfloat16`，动作专家与数值敏感模块保留 `float32`。由于 `bfloat16` 仅含 7 位尾数（在量级 1 处的半步长约 $2^{-8}\approx3.9\times10^{-3}$），远大于 $5\times10^{-5}$ 量级的单步更新，直接写回易将微调增量舍入为零；补偿更新先将上次写回产生的舍入残差加到高精度临时值上，完成更新并写回后，再保存新的舍入残差。这可以减少参数舍入误差，低精度矩估计仍会使优化过程与全精度主权重方案有所差异（[补偿更新#L153](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L153)）。

梯度裁剪按组件独立执行。若任一进程上某个组件的梯度范数为无穷大或 `NaN`，所有进程都会清空梯度并跳过这次更新，优化器的矩估计与步数也保持不变。因此，在相同数据和模型结构下比较微调结果时，还应记录参数与优化器状态的存储精度、各组件的梯度范数以及实际完成的更新次数。
