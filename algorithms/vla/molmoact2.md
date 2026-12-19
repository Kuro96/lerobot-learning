# MolmoAct2：让连续动作专家逐层读取语言模型的键和值
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/g05|下一章：G0.5]]

如果把示范动作写成文字模型的正确答案，再让连续控制器读取这条序列，控制器很容易从答案里还原轨迹。部署时只有图像、状态和任务，答案消失，训练时的捷径也随之消失。MolmoAct2 要解决两个相互关联的问题：**动作专家从语言模型的哪一层读取条件，哪些位置允许它读？**

本地实现把每个语言层的键和值交给同一深度的动作块，用交叉注意力读取。联合训练时，语言模型可以在正确答案的前缀上学习预测下一个词，动作专家的可见范围则停在答案之外。另一个独立开关决定动作误差能否沿键值回到语言模型。理解这三条路径，才能解释为什么同一套权重可以做离散监督、连续去噪或两者联合训练。

## 先认清三个入口

LeRobot 0.7.2 中有两个同名的 `modeling_molmoact2.py`。外层 [MolmoAct2Policy](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L607)负责模式、训练目标、动作队列与实时分块；`molmoact2_hf_model/` 是随仓库分发的模型实现。内层 [MolmoAct2Model](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L2709)装配视觉主干、文本 Transformer 与动作专家；再外包一层 [MolmoAct2ForConditionalGeneration](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3662)，提供词表头和独立的 `predict_action`。

| 调用 | 输入和计算 | 交付物 |
|---|---|---|
| `MolmoAct2Policy.forward` | 已打包批次；按 `action_mode` 走词元损失、逐层流损失或二者 | 标量或每样本损失与分项 |
| `MolmoAct2Policy.predict_action_chunk` | 已打包提示；按 `inference_action_mode` 选一个动作头 | 已截执行长度、尚待反归一化的块 |
| 内置 `MolmoAct2ForConditionalGeneration.predict_action` | 图像、任务、原始状态、处理器和 `norm_tag`；另有深度前缀选项 | [已反归一化的动作](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L4528)，可携带深度缓存 |

[加载逻辑](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L671)用 `checkpoint_path` 定位原始模型，从本地实现构建模型，再按参数目标精度严格装入 safetensors。[下载解析器](../../../lerobot/src/lerobot/policies/molmoact2/utils_molmoact2.py#L31)排除远端 Python 文件。`policy.path` 恢复的则是 LeRobot 保存的策略，包括外层训练方式和处理管线。检查点本身的 `action_mode`、本次训练的 `action_mode`、本次推理的 `inference_action_mode` 分别回答“已有哪种结构”“优化哪项损失”“调用哪个头”。

| 外层训练模式 | 训练输入中追加 FAST 答案 | 优化目标 | 可选推理方式 |
|---|---|---|---|
| `continuous`，新配置默认值 | 否 | 速度均方误差 | `continuous` |
| `discrete` | 是 | 动作词元交叉熵与可选辅助项 | `discrete` |
| `both` | 是 | 两项相加 | `continuous` 或 `discrete` |

[模式校验](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L309)要求连续训练具备动作专家，联合训练要求底层也是 `both`。推理必须能解析出一种明确模式。因为外层推理默认值是 `continuous`，只把训练模式改成 `discrete` 会触发[配置冲突](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L409)。联合训练后的两种推理不会自动融合。

## 追踪一条真实规格的输入

下面取[原始模型配置](https://huggingface.co/allenai/MolmoAct2/blob/e432d85f6e039edca44afb93c262f3084ab72a9c/config.json)、[图像处理配置](https://huggingface.co/allenai/MolmoAct2/blob/e432d85f6e039edca44afb93c262f3084ab72a9c/processor_config.json)和[统计文件](https://huggingface.co/allenai/MolmoAct2/blob/e432d85f6e039edca44afb93c262f3084ab72a9c/norm_stats.json)里的 `franka_molmoact` 规格算形状。假设批量 $B=2$，每条有两幅相机图、7 维状态、10 步 7 维动作。这里的 10 来自标签元数据；外层[配置默认](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L283)是预测并执行 30 步。

### 统计量还决定提示和时域

从原始模型初始化时，[标签解析](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L264)可用 `action_horizon`、`n_action_steps` 改写块长和执行长度，补齐空的 `setup_type`、`control_mode`。[新建处理器](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L1275)也会用该标签的统计量替换传入的数据集统计。显式 `image_keys` 优先；否则尝试匹配标签里的相机键，再看策略视觉特征。显式指定的相机缺失会报错，自动选出的键允许回退到实际观测。多相机按次序写作 `Image 1`、`Image 2`，互换键次序会改变条件。

恢复 LeRobot 检查点时，策略跳过原始标签元数据的再次解析。若用新数据微调并注入统计量，[覆盖逻辑](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L1180)会把同一套带掩码的统计传给归一化、反归一化和限幅步骤。排查动作范围时，先确定实际载入的是哪一套统计。

默认状态与动作都做分位数归一化。对参与变换的非退化列，忽略数值稳定项可写成

$$
\tilde a=\operatorname{clip}\left(2\frac{a-q_{01}}{q_{99}-q_{01}}-1,-1,1\right).
$$

`normalize_gripper=False` 时，[掩码生成器](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L567)优先使用统计已有的合法布尔 `mask`，否则从特征名识别含 `gripper` 的列。假设示例最后一列夹爪是 0.75，掩码为假时仍是 0.75；若强行按 $[0,1]$ 映射就会变成 0.5。缺少可靠列名和有效掩码会报错，直通列[超出 $[-1,1]$](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L648)也会报错。若夹爪单位是 0–100，应用对应统计量做归一化。

另有一层独立的关节坐标约定。[状态变换](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L1092)在归一化前执行 $q_m=s\odot q_r+b$，[动作变换](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L1130)在反归一化后做 $a_r=s\odot(a_m-b)$。符号 $s=\pm1$ 时两式互逆。假设单关节 $s=-1,b=90^\circ$，硬件读数 $20^\circ$ 对应模型 $70^\circ$，模型命令 $65^\circ$ 对应硬件 $25^\circ$。这是适配不同校准约定的可选步骤，输入侧操作的是状态；若训练数据的目标动作也需要换坐标，应单独核对其记录约定。

### 状态始终是离散提示

[打包步骤](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L940)先将任务去掉常见前缀和结尾标点，整理空白并转小写。比如 `Task: Pick up the cup. Move left!` 变为 `pick up the cup; move left`。每个状态标量经[离散化](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L369)写成一个 `<state_i>`：

$$
i=\operatorname{round}\!\left(\frac{\operatorname{clip}(s,-1,1)+1}{2}\times255\right).
$$

$s=-1,0,1$ 分别落在 0、128、255。提示包含图像占位、任务、机器人设置、状态段和控制模式，以助手的 `<action_output>` 结束。即使只训练连续动作也必须提供 `observation.state`；[内置专家的 prepare_context](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L723)明确拒绝另传连续状态嵌入。

动作则有两份表示。原始宽度的归一化 `[2,10,7]` 供 FAST 编码；[补齐逻辑](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L883)另生成浮点 32 位 `[2,10,32]` 供动作专家。`action_dim_is_pad` 为 `[2,32]`，每行前七项假、后 25 项真。`action_horizon_is_pad` 为 `[2,10]` 且全假：回合末尾由数据集钳到最后一帧的动作仍参与监督。配置的 `expected_max_action_dim` 固定为 32，超过上限会在打包时被拒绝。

## 进入内置视觉主干：一幅图为何占 196 个特征位置

1. [图像预处理](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L309)统一通道顺序、灰度和透明通道。示例检查点用 `crop_mode=resize`。[图像分块](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/image_processing_molmoact2.py#L271)将每幅图缩放到 $378\times378$，按 $14\times14$ 划分，得到 $27^2=729$ 块，每块 $14^2\times3=588$ 个数。[build_batched_images](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3189)通过每条提示中图像结束标记的个数恢复分组，把 `[4,729,588]` 还原成 `[2,2,729,588]`。
2. [池化索引](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/image_processing_molmoact2.py#L255)把 $27\times27$ 的索引网格用 $-1$ 补成 $28\times28$，再分成 $2\times2$ 小组，得到 $14\times14=196$ 组，每组四个索引。右下角那组只有一个有效块。合并同一样本的两幅图时，[第二幅的有效索引要加上 729](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3316)，负数保留。若丢失这一步偏移，第二幅图会从第一幅图取特征，张量形状仍然正确。
3. [视觉主干](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L1739)将配置 `vit_layers=[-3,-9]` 按 27 层换算成从零计的 24 和 18，实际只构造到索引 24。两层按配置顺序拼成每块 $1152\times2=2304$ 维特征。按索引取组后，[用有效块均值作查询](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L1841)做注意力池化，再经投影器送到文本宽度 2560。
4. [图像占位展开](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/processing_molmoact2.py#L121)在这份单裁剪配置里，每图有 196 个 `<im_patch>` 加两端标记。四幅图共 784 条视觉特征。[build_input_embeddings](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3481)核对占位数与有效特征数，逐项**加到**对应的文本嵌入，再得到 `[2,L,2560]`。数量不一致会在这里失败。

内置代码另有重叠裁剪和[视频采样](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/video_processing_molmoact2.py#L676)路径。上面的 196 来自指定检查点和单裁剪设置。标准 LeRobot 打包器把各相机当前图像展平传给 `images`，多相机沿视角排列，时间轴仍是单次观测。

### 长度上限与实际位置

[长度估算器](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L79)给每幅图预算 196，固定提示、任务和余量分别为 80、32、32，再加状态宽度。带离散答案时多给 $4+H\max(6,\lceil0.95D\rceil)$。结果向上取 64 的倍数。示例中纯提示估计 $392+80+32+7+32=543$，上限 576；联合训练多 $4+10\times7=74$，上限 640。它是预算，实际答案长度取决于压缩结果。

文本先左补到 8 的倍数，[内置处理器再插入 BOS](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/processing_molmoact2.py#L230)。[打包器](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L1017)分别检查有效长度和带填充的宽度；有效上限 640 时物理宽度最多 641。超过预算会报错。位置编号用[有效掩码前缀和](../../../lerobot/src/lerobot/policies/molmoact2/utils_molmoact2.py#L58)减一并截到非负。若一行开头有 12 个填充，首个有效词元在物理列 12，旋转位置仍为 0。增量解码时缓存写入列与旋转位置也要分别推进。

## 连续训练：语言主干跑一遍，动作专家看到八个噪声水平

用 $H=10$ 表示动作步数，$K=8$ 表示每条样本的训练时间采样数。还有一个推理积分步数 $N$，这三个数控制不同的轴。[时间采样](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L409)令 $z\sim\operatorname{Beta}(1,1.5)$，$t=o+(\min(c,o+s)-o)z$，默认 $o=0.001,s=0.999,c=1$。减小 `cutoff` 会压缩整个采样区间。噪声端在 0，数据端在 1：

$$
x_{bk}(t)=(1-t_{bk})\epsilon_{bk}+t_{bk}a_b,\qquad
u_{bk}=\partial_t x_{bk}=a_b-\epsilon_{bk}.
$$

[构造流输入](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1166)时，时间形状 `[2,8]`，噪声、插值和目标速度都是 `[2,8,10,32]`；默认把动作与噪声的填充列同时置零。这八次采样有各自的噪声，训练时没有先后依赖。把前两维展平成 16，动作专家以 `[16,10,32]` 开始。语言主干仍只处理两条序列。

### 第 $\ell$ 层，究竟把什么传给了专家

外层[逐层联合前向](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1310)要求语言层数和专家块数相等。示例中均为 36。设文本序列宽度 $L$，每一层执行：

```text
文本层(h, collect_layer_kv_states=True) → 下一层 h、当前层 K、V
把 K、V 各自整理到 [B,L,1024]，按配置决定是否截断梯度
共用的 K、V 投影分别映射到 768 维，重排为 [B,L,8,96]
按流时间样本扩展到 [B×K,L,8,96]，同步扩展可见性掩码
专家块(当前动作隐状态, 时间条件, 本层 K/V) → 下一层动作隐状态
```

[内置文本注意力](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L2190)把联合投影拆成 Q、K、V。收集点在 Q/K 归一化和旋转位置编码之后、为 32 个查询头复制 KV 之前，所以拿到的形状是 `[B,8,L,128]`。[整理缓存](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L2790)将八头合成 1024 维。[专家的投影层](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L592)在块列表外定义，跨层复用；不同层读到的键值内容各异，且每块还有自己的交叉注意力键归一化。

对某一头，动作查询 $Q^a_\ell$ 有 10 行，投影后的 $\bar K_\ell,\bar V_\ell$ 各有 $L$ 行，头宽是 96。交叉注意力为

$$
C_\ell=\operatorname{softmax}\!\left(
\frac{Q^a_\ell \bar K_\ell^\top}{\sqrt{96}}+M_{\rm context}
\right)\bar V_\ell .
$$

逻辑分数形状 `[16,8,10,L]`。每个动作步自己决定更关注哪个相机区域、哪个状态箱或哪段文字。整条路径无需把语言序列复制八次运行。若内存升高，先看 $K$ 倍扩展的动作激活、逐层上下文和交叉注意力；[梯度检查点](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1481)把同层语言块与动作块放在一起重算。

### 每个动作块有三个带门控的残差更新

[ActionExpertBlock](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L487)将时间嵌入投影成九组参数，按自注意力、交叉注意力和前馈各分一组偏置、缩放和门。每个子层都按下式更新：

$$
z\leftarrow z+g_j(t)\odot F_j\!\left(
(1+\gamma_j(t))\odot\operatorname{RMSNorm}_j(z)+\beta_j(t)\right).
$$

第一步在动作序列内部做自注意力，示例配置开启动作 RoPE、`causal_attn=false`，因此相隔较远的动作步也能相互协调。第二步以上式读取对应语言层。第三步是[门控前馈](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L411)，中间宽度 $768\times4=3072$。最后投回 32 维，恢复 `[2,8,10,32]`。

### 三种掩码与一条梯度开关

- **语言主干的因果掩码**决定哪些输入能互相传播。[联合流训练](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1277)构造偏置时显式传 `token_type_ids=None`，保持因果。内置模型的[原生预填充](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3548)在收到图像类型标记时放开图像位置之间的双向可见性。纯离散训练直接调用主干。比较训练与推理键值时应先比这张掩码。
- **交叉注意力掩码**决定专家能读取哪些键值。[外层构造](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1077)在 `both` 下排除 EOS 编号和从 `<action_start>` 到 `<action_end>` 的整个答案段，保留之前的 `<action_output>`。在纯连续训练下使用普通有效位置。示例检查点 BOS 与 EOS 同为 151645，因此按编号屏蔽 EOS 还会影响开头的位置。
- **动作掩码**将时间步与动作列分开处理。时间掩码可传给专家自注意力并将相应误差置零；列掩码按每步有效维数作除法。标准处理器的时间掩码全假。[最终归约](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1496)先对有效列平均，再对 $K,H$ 平均，最后按需要对样本平均。若手工传入无效时间步，置零后的步仍占时间分母。
- **`enable_knowledge_insulation`** 决定反向传播。[实现](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1447)在 KV 投影前断开梯度。即使断开，专家仍读到相同的条件，投影与专家仍由流损失训练，离散交叉熵也能更新可训练的主干参数。纯连续训练若同时断开这条路径，流损失就无法训练上游的 VLM 适配器。

以有效列集合 $D_b$ 和有效时间标记 $m_{bh}$ 写出单样本目标：

$$
L_{\rm flow}^{(b)}
=\frac1{KH}\sum_{k,h}m_{bh}
\frac{\sum_{d\in D_b}(v_{bkhd}-u_{bkhd})^2}{|D_b|}.
$$

示例有 $8\times10\times7=560$ 个有效标量。若仅一个坐标误差是 2，其余为零，样本损失是 $4/560$。用 32 作列分母会人为压低低维机械臂的权重。

## 离散监督：FAST 码和语言词表如何对接

[内置 UniversalActionProcessor](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/action_tokenizer.py#L82)先沿时间轴做正交 DCT，按[发布的分词器参数](https://huggingface.co/allenai/MolmoAct2-FAST-Tokenizer/blob/d45593b4c863d0bc1ca064f8b352fa16b75c38e8/processor_config.json)乘 10 舍入，再按频率、动作列顺序展平。减 `min_token=-55` 后以零为下限，映成字符序列交给 BPE。词表有 2048 个动作码。以两步单列恒值 $(0.5,0.5)$ 为例，正交 DCT 为 $(1/\sqrt2,0)$，量化得到 $(7,0)$，字符码为 $(62,55)$。经 BPE 后的码号由已训练的合并规则决定，不能把 62、55 直接用作动作码号。更多频域推导见 [[algorithms/vla/fast|FAST]]。

[打包器](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L979)把每个 BPE 码 $c$ 写成 `<action_c>`，加起止标记和 EOS。注意它使用 7 维动作；若误传补成 32 维的动作，解码所需系数数量就从 70 变成 320。[标签生成](../../../lerobot/src/lerobot/policies/molmoact2/processor_molmoact2.py#L908)从开始标记监督到结束标记，并包含紧邻的 EOS，其他位置设为 `-100`。未配对的开始标记或整行缺答案会报错。

[损失计算](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1513)将标签向左移一位，只把对应隐状态投到完整词表。令 $\ell_i$ 为这些位置的 logits、$Z_i=\sum_r e^{\ell_{ir}}$、$n_b$ 为样本有效标签数。单进程默认目标为

$$
w_i=\frac{2}{\sqrt{n_{b(i)}}},\qquad
L_{\rm disc}=\frac{\sum_i w_i\left[\log Z_i-\ell_{i,y_i}
+10^{-4}(\log Z_i)^2\right]}{\sum_i w_i}.
$$

比如两条答案分别有 9、36 个有效标签，总权重为 6、12，贡献比是 $1:2$。[每样本返回值](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L588)用各自加权和乘批大小再除以全批权重和，因此取平均能恢复本批目标。分布式 `mean` 路径还会先对分母跨进程求和并除以进程数，配合梯度平均处理每个进程的不同有效长度。

[联合模式](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1959)直接复用逐层流训练产出的最终文本隐状态，计算 $L_{\rm disc}+L_{\rm flow}$。一次前向就能训练两种读出。只有 `discrete` 时单独运行语言主干；只有 `continuous` 时免去答案编码与全词表投影。

## 推理：两种控制方式与一个共同的输出边界

### 连续方式按正方向积分

[内置连续生成](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3090)对观测提示预填充一次，将每层缓存整理成专家条件。给定原始模型时沿用它的掩码；若外层能从已保存的 LeRobot 配置读到动作模式，[策略会显式传入掩码](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L2032)，避免纯连续微调沿用原始 `both` 规则。

从 `[2,10,32]` 噪声出发，初始时刻为 0。默认由示例检查点提供 $N=10$，`num_inference_steps` 或调用时的 `num_steps` 可覆盖。准备一次投影 KV、掩码和动作旋转位置，再按时间表缓存各块调制参数。[积分循环](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L3029)每次做

$$
x_{(i+1)/N}=x_{i/N}+\frac1N v_\theta(x_{i/N},i/N;\mathrm{KV}),
\qquad i=0,\ldots,N-1 .
$$

每轮给速度和更新后的轨迹都清零无效列。若 $a=0.4,\epsilon=-0.6$，理想直线速度为 $+1$，第一步从 $-0.6$ 走到 $-0.5$。这与 [[algorithms/vla/eo1|EO-1]] 的反向时间约定能产生相同轨迹。[RTC 分支](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1883)正是利用这一点：传给通用引导器的时间是 $1-t$，原始速度先取反，引导后的速度再取反，最后按本地正步长更新。RTC 只接连续整块接口。

[ActionCudaGraphManager](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/inference.py#L191)在模型和专家均处于评估模式、所需张量都在 CUDA 且开关允许时捕获动作循环。再次命中同一图时把新观测对应的上下文复制到静态输入，重放后克隆输出。图复用的是计算过程，前一观测的键值不会替代新条件。

### 离散方式要等整段生成

[自回归分支](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1762)先预填充，再用缓存逐词取最大分数。默认步数预算是 $16H$，示例为 160 次。`noise` 对这条路径无作用。[退出条件](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1634)是同一轮整个批次都输出 EOS。两条样本若在不同轮出现 EOS，代码会继续生成，直到同轮结束或耗尽预算报错。`<action_end>` 用于定位解码范围，终止循环看的是 EOS。

[取码逻辑](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L545)取首个开始标记及其后首个结束标记之间能识别的动作编号；缺少边界时相应端退到序列边缘。[外层解码](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1726)遇到零枚可解码动作码会报错。另一类失败更隐蔽：有动作码，但 BPE 还原的系数无法排成 `[10,7]` 时，[内置解码器](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/action_tokenizer.py#L121)记录警告，改用全零系数做逆 DCT。归一化零反变换后可能落在分位区间中点，绝对位置控制中仍可能产生运动。排查整块突然变成固定值，应同时检查解码警告和反变换前的轨迹。

### 真正返回的长度

[外层的最终切片](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L2054)统一取 `[:, :n_action_steps, :action_dim]` 并转为浮点 32 位。若生成 10 步、配置执行 4 步，直接 `predict_action_chunk` 已经返回 `[2,4,7]`，`chunk_inference_spec` 也[声明 4 步](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L638)。逐步接口按时间排队，每次弹 `[2,7]`。后处理先限幅、再反归一化与还原关节约定。开启 RTC 时调用 `select_action` 会触发断言。

改长块还要检查两个上限。[外层覆盖逻辑](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1056)把 `chunk_size` 写到模型与主干顶层的 `max_action_horizon`。但[专家子配置](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/configuration_molmoact2.py#L451)创建时已单独保存整数上限，[forward_with_context](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L812)用的是专家自己的值。若原专家上限 30，外层调到 40 而子配置仍为 30，连续推理会在专家内拒绝 40 步。缩短执行切片不会缩短前面的生成过程。

## MolmoAct2-Think 在仓库中的位置

[Fang 等人的论文](https://arxiv.org/abs/2605.02881)另有 Think 变体，先生成 $10\times10$ 个深度码，再以带深度的键值为动作条件。论文中每个位置有 128 个码值。仓库内置模型的[独立 predict_action](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L4316)有这条分支，调用者要提供相应检查点、开启深度推理并传回上一轮缓存。示例普通模型配置的 `enable_depth_reasoning=false`、`num_depth_tokens=0`。LeRobot 的[策略分派](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1998)直接进入动作生成，未先调用这个独立入口。

沿内置分支继续追，有三个值得区分的操作：

1. [自适应深度前缀](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L4074)要求单样本、可用的深度编号和起止标记。没有可用缓存时逐个预测所有空间位置。已有缓存时取第一幅相机图，按深度码数的平方根建立网格。
2. [更新判据](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L1167)把前后图缩放到每格 $32\times32$，逐格算 RGB 向量余弦相似度。[阈值为 0.996](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L141)，低于它才重算，范数乘积小于 $10^{-8}$ 时按相似度 1 处理。[连续未变区域](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L4212)整段重放旧码，仍送回本轮主干建立上下文。节省的是逐词选择次数。
3. 若检查点打开[深度门控](../../../lerobot/src/lerobot/policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py#L2918)，从有效非深度位置的值向量池化得到上下文，经线性层与 sigmoid 得到门值，再同时缩放深度位置的键和值。可以逐层求门，也可用最后一层生成共享门。图像变化判据决定重新预测哪些码，门值决定专家读取时这些码的影响。

## 训练配方和选型

论文分为离散预训练、接入连续专家的联合后训练和本体微调。后训练每块抽四个流时间并隔离主干梯度；微调增至八个时间，允许流损失回传。LeRobot 默认八次、关闭梯度隔离、只优化连续动作。若要保留词元预测能力，可用 `both`，但需要给 FAST 答案留上下文空间；若只需复用固定视觉语言表征，`train_mode_vlm=freeze` 只允许连续训练。

默认 `train_mode_vlm=lora`。[适配器目标](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L2097)覆盖主干、视觉与连接模块中的指定线性层和词表投影，随后[重新开放动作专家基础参数](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L2168)。[优化器分组](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L899)在 LoRA 模式下给前三组统一使用 $5\times10^{-5}$，专家另读 `optimizer_action_expert_lr`。全量微调 `fft` 才分别采用主干、视觉、连接器的配置学习率。仅调整 `optimizer_lr` 未必改变适配器的实际步长。

[本地训练与原实现的差异](../../../lerobot/docs/source/molmoact2.mdx#L507)还包括单条样本内不混排多条轨迹、固定时域，以及大矩阵的存储精度。默认大部分主干矩阵以 bfloat16 保存，专家与敏感模块保留浮点 32 位。[补偿更新](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L153)把上轮舍入残差加回高精度临时值，更新、写回后再保存新的残差；低精度矩估计仍与全精度主权重方案存在差异。各组件独立裁剪梯度，任一进程出现非有限范数时整次更新跳过。比较微调结果时，应把梯度隔离、低精度更新和末尾动作处理与模型结构一起记录。
