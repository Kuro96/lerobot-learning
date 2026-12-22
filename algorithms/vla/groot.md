# GR00T N1.7：跨本体动作投影与多步流匹配

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/xvla|下一章：X-VLA]]

GR00T N1.7 将视觉语言推理与流匹配相结合，为关节布局不同的机器人生成连续动作块（[GR00T N1 白皮书](https://arxiv.org/abs/2503.14734)，[N1.7 模型卡](https://huggingface.co/nvidia/GR00T-N1.7-3B)）。各本体共享预测速度场的 Transformer，状态编码、动作编码与速度解码则按本体编号选择投影参数。LeRobot 0.7.2 的策略入口为 `GrootPolicy`，底层模型 `GR00TN17` 封装了 Qwen3-VL 主干与动作头（[策略装配](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L92)，[`forward` 与 `get_action`](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L895)）。

## 1. 输入输出与数据契约

跨本体训练需要将不同维度的状态和动作补齐到统一形状，同时保留各通道的物理含义。记批大小为 $B$，原始状态维度为 $S$，环境动作维度为 $D$。策略配置 `GrootConfig` 规定数据采样、执行方式与微调选项，模型配置 `GR00TN17Config` 则规定网络内部的张量形状与采样参数。下表列出两者的默认值，模型侧的取值可由检查点覆盖（[模型默认配置](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L83)）。

| 配置层次 | 参数 | 默认值 | 含义 |
|---|---|---|---|
| 策略 | `base_model_path` | `nvidia/GR00T-N1.7-3B` | 原始模型及其处理器配置的来源 |
| 策略 | `chunk_size` | 40 | 训练采样长度与预测返回长度的上限 |
| 策略 | `n_action_steps` | 40 | 限制返回和入队的步数，须小于或等于 `chunk_size` |
| 模型 | `action_horizon` | 40 | 每次积分同时更新的动作步数 |
| 模型 | `max_state_dim`、`max_action_dim` | 均为 132 | 状态与动作补齐后的维度 |
| 模型 | `max_num_embodiments` | 32 | 可分别配置投影参数的本体数上限 |
| 模型 | `num_inference_timesteps` | 4 | 每个动作块的积分步数 |
| 模型 | `rtc_ramp_rate` | 6 | 实时分块中重叠区间的速度权重参数 |

### 1.1 本体配置与动作采样窗口

本体标签 `embodiment_tag` 将机器人与检查点中的三类信息关联起来：`processor_config.json` 规定相机顺序、动作分组和有效长度，`statistics.json` 给出各组的数值范围，`embodiment_id.json` 将标签映射为选择投影参数所用的整数编号。动作的坐标系与参照时刻决定了各组数值的物理意义（[检查点处理器](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L168)，参见 [[algorithms/training/actions|动作表示]]）。

训练时，动作采样窗口从当前帧开始，长度取 `chunk_size` 与本体动作长度的较小值。本体动作长度由检查点中 `delta_indices` 的项数给出，读取失败时按 40 步计算。为保证目标序列完整，`drop_n_last_frames` 取采样长度减一。以 LIBERO 为例，设 `libero_sim` 的有效长度为 16 步，环境接收 7 维动作，采样与执行参数均取默认值（[时间索引与回合末尾处理](../../../lerobot/src/lerobot/policies/groot/configuration_groot.py#L532)）：

| 数据 | 原始形状或取值 | 处理结果 |
|---|---|---|
| 当前状态 | `[B,S]` | 缓存原始读数，归一化后增加时间轴并补零至 `[B,1,132]` |
| 动作帧偏移 | `0, 1, …, 15` | 每个回合末尾的 15 帧不再作为采样起点 |
| 示范动作块 | `[B,16,7]` | 按组归一化，再沿通道轴和时间轴补零至 `[B,40,132]` |
| 训练掩码 `action_mask` | 16 步、每步 7 个真实通道 | 形状为 `[B,40,132]`，逐元素指示有效监督范围 |
| 无动作标签时的 `action_mask` | 16 个有效时间步 | 形状为 `[B,40]`，仅指示时间范围 |

### 1.2 多视角图像与语言指令

多路相机图像先转换为 `uint8`，再分别按检查点指定的帧数对齐时间轴。帧数过多时保留最近几帧，帧数不足时在序列左侧复制首帧。各路图像沿视角轴堆叠为 `[B,T,V,H,W,3]`，其中 `T` 为帧数，`V` 为视角数，`H` 和 `W` 分别为图像高度与宽度（[时间对齐](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1316)，[输入打包](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1822)）。

编码器按时间先后遍历各帧，在同一时刻按检查点规定的视角顺序排列图像。例如，主相机和腕部相机各提供两帧时，图像序列为 `主0、腕0、主1、腕1`。用户消息中的图像占位符与实际图像列表一一对应，任务指令置于全部图像之后。若训练时同时启用 Albumentations 和梯度计算，同一样本的所有时刻和视角共用一个随机裁剪窗口（[图像与消息排列](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L2062)）。

> [!WARNING] 相机名称与视角顺序
> 输入打包步骤 `GrootN17PackInputsStep` 允许用 `image2` 匹配 `wrist_image`。若仅部分名称匹配，处理器只保留匹配的相机；若全部失配，则告警并按名称的字母序使用全部相机。后一种情况下，即使图像张量形状正确，主相机与腕部相机的顺序也可能颠倒。检查点缺少目标尺寸时，处理器采用 `230×230` 裁剪和 `256×256` 目标尺寸（[相机匹配](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1533)，[尺寸选择](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1197)）。

## 2. 模型结构与信息流

### 2.1 视觉语言主干

图像与任务指令经 Qwen 处理器编码，得到 `input_ids`、`attention_mask`、`pixel_values` 和 `image_grid_thw` 等输入。记包含图像 token 和补齐项的序列总长度为 $L$。Cosmos-Reason2-2B 主干默认保留语言解码器的前 16 层，动作头读取第 16 层在最终归一化之前的输出 `[B,L,2048]`，再施加 LayerNorm 和 4 层自注意力（[主干层数与冻结范围](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L311)）。

> [!NOTE] 不同 Transformers 版本的特征与位置编号
> 不同版本返回的最后一组隐藏状态可能位于最终归一化之前或之后。为保持动作头的输入一致，LeRobot 直接提取最后一个保留层的输出。Qwen3-VL 封装还会补全缺失的多模态 token 类型编号；若 RoPE 的位置编号只有时间、高度和宽度三行，则复制首行并置于最前，补出文本位置编号（[位置编号与特征提取](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L394)）。

### 2.2 按本体选择的输入与输出投影

同一组关节读数在不同本体上可能对应不同的姿态。为使共享网络能够区分这些输入，状态编码器根据样本 $b$ 的本体编号 $e_b$ 选择权重 $W_{e_b}$ 和偏置 $b_{e_b}$。记 $X_b$ 和 $Y_b$ 分别为输入与输出，$d_{\rm in}$ 和 $d_{\rm out}$ 为相应的特征维度。默认配置下，线性层从 32 组参数中选取一组，对该样本的所有时间步应用同一变换（[按本体选择参数的线性层](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L178)）：

$$
Y_b=X_bW_{e_b}+b_{e_b},\qquad
W\in\mathbb R^{32\times d_{\rm in}\times d_{\rm out}}.
$$

> [!NOTE] 按本体分片投影与共享补零投影的隔离取舍
> 与 π0、SmolVLA 将不同机器人补零后共用一套线性层不同，分片权重 $W\in\mathbb R^{32\times d_{\rm in}\times d_{\rm out}}$ 为每个本体分配独立映射：单样本前向与反向仅激活对应一片，计算量与单线性层相同（参数存储增至 32 倍），却能隔离各本体的通道语义与梯度。代价是未预训练的新本体编号（如 `new_embodiment`）分片尚未对齐，迁移时须开启 `tune_projector`。

例如，状态编码器第一层的权重形状为 `[32,132,1024]`。即使关节读数和图像完全相同，改变本体编号也会选用不同的投影矩阵。动作编码器与速度解码器同样按编号选择参数，中间的扩散 Transformer（DiT）由各本体共享。[[algorithms/vla/xvla|X-VLA]] 也按域选择输入与输出投影，并在共享序列中追加域软提示。

> [!NOTE] 本体编号的来源
> 检查点可提供自己的编号映射表。内置映射中，`libero_sim` 对应 2，`new_embodiment` 对应 10。打包时，处理器将同一个编号写入形状为 `[B]` 的 `embodiment_id`，未匹配的标签默认取 0。因而标签拼写错误时，模型仍可完成矩阵运算，但选用的是编号 0 的参数（[内置映射](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L113)，[编号生成](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1947)）。

动作编码器需要区分两种时间信息。流时间描述整段动作从噪声向示范轨迹演化的进度，同一块内的所有动作共享其正弦编码；动作位置嵌入则区分块内各步的先后次序。经过投影后，当前状态与带噪动作具有相同的特征维度，因而可以沿序列轴拼接。下表给出默认配置下的一次速度场求值过程（[动作与时间编码](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L233)，[动作头构造](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L474)，[特征拼接与解码](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L583)）。

| 阶段 | 张量形状变化 | 运算 |
|---|---|---|
| 状态编码 | `[B,1,132]` → `[B,1,1024]` → `[B,1,1536]` | 按本体选择两层 MLP 的参数，生成一个状态 token |
| 动作与时间编码 | `[B,40,132]` → `[B,40,1536]` → `[B,40,3072]` | 将带噪动作投影至 1536 维，与 1536 维正弦时间编码拼接 |
| 动作特征投影 | `[B,40,3072]` → `[B,40,1536]` | 依次进行线性投影、Swish 激活和第二次投影，再加上动作位置嵌入 |
| 共享 DiT | `[B,41,1536]` → `[B,41,1024]` | 状态 token 在前，40 个动作 token 在后；32 个注意力头各为 48 维，流时间还调制块内归一化 |
| 速度解码 | `[B,41,1024]` → `[B,41,132]` → `[B,40,132]` | 按本体选择 MLP 的参数，只保留末尾 40 个动作 token 的预测速度 |

> [!NOTE] 状态历史与训练时的状态丢弃
> 处理器要求原始状态为二维张量，动作头还会检查状态历史长度，默认只接受一帧。直接堆叠多帧状态会在其中一处触发形状校验。训练时，处理器可按检查点指定的概率将整条输入状态置零，动作头则默认以 0.2 的概率将编码后的状态特征置零。由于 MLP 含偏置，零输入仍可能产生非零特征，两种丢弃方式并不等价（[输入状态处理](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1843)）。

### 2.3 自注意力与交叉注意力的交替

状态与动作序列通过自注意力协调各步动作，通过交叉注意力读取图文特征。记 $P$ 为图文序列的有效掩码，$I$ 为图像掩码，即 token ID 等于图像 ID 时取真。默认的 `AlternateVLDiT` 包含 32 个块，`attend_text_every_n_blocks=2`。各块的查询均来自状态与动作序列，键和值的来源按下表循环变化（[掩码与注意力分配](../../../lerobot/src/lerobot/policies/groot/action_head/cross_attention_dit.py#L342)）。

| 块号（从 0 开始） | 注意力类型 | 键和值的来源 |
|---|---|---|
| 0、4、8、… | 交叉注意力 | $P\land\neg I$，即指令及其他有效的非图像 token，包括特殊 token |
| 1、3、5、… | 自注意力 | 当前的状态与动作序列 |
| 2、6、10、… | 交叉注意力 | $P\land I$，即有效的图像 token |

交叉注意力掩码筛选的是**已经融合的图文特征**。例如，第 0 块只读取非图像 token，但这些 token 经过视觉语言主干和动作头的自注意力后，也能携带图像信息。设 `attend_text_every_n_blocks` 的取值为 $n$，则在偶数块中，块号能被 $2n$ 整除的块读取非图像 token，其余块读取图像 token。当 $n=1$ 时，全部交叉注意力块都只读取非图像 token。

> [!NOTE] 交叉注意力拆分文本与图像掩码的动机
> 多视角、多帧输入下，图像 token 数常远超任务指令。若单次交叉注意力对全部有效 token 联合做 softmax，大量图像 token 容易稀释指令权重；`AlternateVLDiT` 将 16 个偶数块拆为 8 个纯非图像块（$P\land\neg I$）与 8 个纯图像块（$P\land I$），强制两类特征分别归一化。当 $n=1$ 时偶数块全被 $2n$ 整除，动作头不再直接读取图像 token。

## 3. 训练目标与损失细节

### 3.1 有效时间步与动作通道

补齐后的动作块中，只有真实动作通道在有效时间步上的取值参与监督。记 $H_v$ 为输入动作长度、本体有效长度和打包长度三者的最小值，$h$ 和 $d$ 分别为从 0 开始的时间步与通道索引。即使 $h<H_v$，若 `pad.time.action` 指示该步为补齐帧，也须排除整行；缺少该字段时使用 `action_horizon_is_pad`。三维训练掩码为（[掩码生成](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1899)）：

$$
M_{bhd}=\mathbf1[h<H_v]\,\mathbf1[d<D]\,\mathbf1[\text{该时刻非补齐帧}].
$$

### 3.2 流时间采样与速度场回归

记归一化并补齐后的示范动作块为 $A$，与其同形状的独立标准高斯噪声为 $\epsilon$。每个样本独立抽取 $u\sim\mathrm{Beta}(1.5,1)$，令 $t=0.999(1-u)$，以连续时间 $t$ 构造插值，以离散时间桶编号 $k=\lfloor1000t\rfloor$ 作为网络输入。同一动作块内的各步共享一个 $t$，各通道的噪声独立采样（[流时间采样](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L565)）。

> [!NOTE] 连续插值时间与离散时间桶的对齐边界
> 插值用连续 $t=0.999(1-u)$，网络输入则离散为 $k=\lfloor1000t\rfloor$：系数 $0.999$ 使 $k$ 严格落在 $0$ 至 $998$ 内而不触及 1000，且在 `NOISE_AT_ZERO` 下与 π0/SmolVLA 镜像对应高噪偏斜。每桶宽 $0.001$，远细于 4 步网格（$k\in\{0,250,500,750\}$）；若推理步数不能整除 1000（如 3 步），取整桶号会与实际步长轻微错位。

LeRobot 对 GR00T 采用 `NOISE_AT_ZERO` 约定，令 $t=0$ 对应纯噪声，$t=1$ 对应示范动作。对两者之间的线性插值 $X_t$ 关于 $t$ 求导，即得目标速度 $v^*$。网络在图像、指令和状态的条件下预测速度，损失取全批有效标量上的均方误差。下式省略速度场 $v_\theta$ 的观测条件（[插值与速度方向](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L246)）：

$$
X_t=(1-t)\epsilon+tA,\quad v^*=A-\epsilon,\quad
\mathcal L=\frac{\sum_{bhd}M_{bhd}\big(v_\theta(X_t,k)_{bhd}-v^*_{bhd}\big)^2}
{\sum_{bhd}M_{bhd}+10^{-6}}.
$$

在第 1 节的 LIBERO 示例中，单个样本在 $40\times132=5280$ 个补齐槽位中仅有 $16\times7=112$ 个（约 $2.1\%$）受监督标量。若末两帧为补齐帧，有效标量数降至 $14\times7=98$。设其中一项速度误差为 2，其余均为 0，忽略分母中的微小常数，损失约为 $4/98=0.04082$。由于分母统计整个批次的有效标量数，包含更多有效时间步或动作通道的样本在总损失中占有更大的权重。

> [!NOTE] 损失掩码与注意力掩码的区别
> 动作掩码乘在逐元素平方误差上。补齐处的示范值虽然为零，插值后仍含有噪声，且相应的动作 token 仍参与 DiT 自注意力。因此，屏蔽末两帧的损失会改变监督项数，动作头在前向计算中处理的序列长度仍为 41。

## 4. 推理与闭环执行

### 4.1 特征复用与 Euler 积分

同一轮规划的各次积分使用相同的观测。整块预测接口 `predict_action_chunk` 先滤除训练标签，底层的 `get_action` 只计算一次图文特征和状态特征，随后在每个流时间步重新编码带噪动作并计算 DiT 输出。默认的四步显式 Euler 积分从噪声出发，将区间 $[0,1]$ 等分为四段，每次在区间左端求值并更新 $X\leftarrow X+\frac14 v_\theta$（[特征复用与积分](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L654)）。

```text
predict_action_chunk(预处理后的批次, noise=None):
    滤除动作标签，保留观测、本体编号与时间掩码
    图文特征 ← 视觉语言主干、LayerNorm 与图文自注意力的输出
    状态特征 ← 按本体编号编码当前状态
    X ← 外部传入的 noise 或新采样的标准高斯噪声 [B,40,132]
    for k in [0, 250, 500, 750]:
        动作特征 ← 按本体编号编码 X 与时间桶 k，再加动作位置嵌入
        隐藏状态 ← DiT(拼接状态特征与动作特征, 图文特征, k)
        v ← 按本体编号解码隐藏状态，取末尾 40 步
        X ← X + v / 4
    return X[:, :预测返回长度, :D]
```

> [!NOTE] 为何无需逐层 KV 缓存及 4 层图文自注意力的作用
> 不同于 π0、SmolVLA 逐层对接主干，GR00T N1.7 将 16 层主干与 32 块 DiT 解耦：推理前一次算出 `[B,L,2048]` 图文与状态特征即可供 4 步复用，无需逐层 KV 缓存。主干默认冻结，前段 LayerNorm 与 4 层自注意力（`tune_vlln`）承担特征适配；代价是 DiT 每步重投影图文键值，低步数（默认 4 步）使该开销可控。

### 4.2 预测长度、执行步数与环境动作

积分完成后，策略取模型可用步数、检查点规定的本体动作长度、`chunk_size` 和 `n_action_steps` 的最小值作为返回长度，再按 `output_features[action]` 指定的动作维度截取前 $D$ 个通道。延续 LIBERO 示例，取 `chunk_size=n_action_steps=40`，并采用绝对动作。下表区分整块预测、同步执行与环境解码三个阶段（[预测长度上界](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L325)，[策略切片](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L534)）。

| 阶段 | 计算与选择规则 | 输出 |
|---|---|---|
| 整块预测 | 从 40 步中保留 $\min(40,16,40,40)=16$ 步，每步保留前 7 维 | `predict_action_chunk` 返回 `[B,16,7]` |
| 同步执行 | 队列为空时，`select_action` 将预测块的前 8 步入队；队列耗尽后重新规划 | 每个控制周期弹出一步 `[B,7]` |
| 环境解码 | 按检查点的动作组顺序反归一化，再转换第 7 维的标量夹爪命令 | 每个样本得到 7 维环境动作 |

若将 `n_action_steps` 从 40 改为 8，返回块缩短为 `[B,8,7]`，本例中同步队列的重规划间隔仍为 8 步。由于切片发生在积分之后，四次速度场求值仍然覆盖全部 40 步、每步 132 维。相应地，外部传入的 `noise` 也须与模型的原生形状 `[B,40,132]` 一致。

> [!WARNING] LIBERO 的执行上限与夹爪符号
> 1. **执行步数**：只有从检查点读到 `libero_sim` 的有效动作长度后，策略才将同步执行步数进一步限制为至多 8 步。若仅指定本体标签而无法读取 `delta_indices`，这项上限不生效（[执行长度](../../../lerobot/src/lerobot/policies/groot/configuration_groot.py#L188)）。
> 2. **夹爪命令**：`action_decode_transform=auto` 对 `libero_sim` 启用变换 $g'=-\operatorname{sign}(2g-1)$。反归一化后的夹爪值 $g$ 取 $0.2,0.5,0.8$ 时，环境分别收到 $+1,0,-1$。若上层已完成转换，应显式设置 `none`，避免重复变换（[标量夹爪变换](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L2244)）。

### 4.3 实时分块中的重叠区间

采用 [[algorithms/control/rtc|实时分块]]（RTC）时，上一块尚未执行的尾部可用于初始化新块的前缀。推理延迟覆盖的动作在新块生成期间仍按原计划执行，因此重叠区间的前几步须保持不变。冻结步数取推理延迟对应的步数，并限制在 0 与重叠长度之间。积分时，各步的预测速度先乘以下表中的权重，再用于更新动作（[前缀构造](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L408)，[速度权重](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L675)）。

| 区间 | 速度权重 | 对轨迹的作用 |
|---|---|---|
| 冻结段 | 0 | 保留上一块对应的动作 |
| 重叠区间的其余部分 | $(1-e^{-rs})/(1-e^{-r})$ | $s$ 依次取 0 与 1 之间的等距内点，$r$ 为 `rtc_ramp_rate`，默认 $r=6$；越靠后的动作允许越大的修正 |
| 重叠区间之后 | 1 | 按完整的预测速度更新 |

默认 $r=6$ 时该权重曲线呈强上凸形态：$s=0.25$ 处已升至 $0.78$，$s=0.5$ 处即达 $0.95$（$r\to0^+$ 时退化为线性斜坡 $s$）；直接缩放速度并以前缀初值锚定冻结段无需额外梯度引导计算，但依赖重叠前缀由上一块真实尾部初始化。

> [!WARNING] 全零尾部动作的截断
> 为去除通用 RTC 接口补齐的尾行，策略在每个时间步检查整个批次的所有动作通道，只保留截至最后一个非零时间步的前缀。若真实轨迹恰好以全零动作结束，这些动作也会被截去；若剩余动作全部为零，本次推理将不使用重叠前缀。

## 5. 实现细节与跨本体迁移

### 5.1 相对动作的参照状态与分步统计量

在原生 `non_eef` 相对动作组中，整段轨迹的各步都以**预测时刻的关节读数**为参照。设预测时读数为 10，随后两步的绝对目标为 11 和 13，则相对动作是 `[1,3]`。若第一步执行后将参照读数更新为 11，第二步便会解码为 $11+3=14$，偏离原目标 13。若还把第二步当作新动作块的首步，反归一化时就会误用第一步的统计范围，进一步引入尺度偏差。

训练时，各相对动作组先减去对应组的当前原始状态，再用每个未来时间步各自的 `min/max` 将差值映射到 $[-1,1]$。即使启用 `use_percentiles`，也只有绝对动作组使用 `q01/q99`。例如，通过 `relative_exclude_joints` 将夹爪排除在相对转换之外，即可保留绝对夹爪命令，同时按时间步归一化各关节的差值（[分组转换与归一化](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1616)，[动作统计量选择](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L2203)）。

> [!NOTE] 相对动作组为何按每个未来时间步单独统计 `min/max`
> 原生相对动作记录各步相对预测时刻的累计位移 $q_{t+h}-q_t$ 而非单步增量：首步幅值极小，第 16 或 40 步的累计位移则大一个量级。若整块共用全局范围，最先执行的近期步会被压在 $[-1,1]$ 零点附近，在等权速度 MSE 中被远期步淹没；分步归一化拉齐各步尺度，也正因此，单步移位或复用旧块尾部（RTC）会同时错配参照状态与分步统计范围。

为同时保留参照状态与块内时间索引，推理时应在下一次观测预处理之前完成整块解码。原生相对动作解码器要求三维输入，若输入为二维单步动作，或缓存中缺少与动作组匹配的原始状态，解码将报错。训练端的相对转换只接受 `non_eef` 组；解码端还支持 `eef` 组的 `xyz+rot6d` 表示，此时按“参照位姿矩阵 × 相对变换矩阵”的顺序将两个齐次矩阵相乘，恢复绝对位姿（[相对动作解码](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L2366)，[齐次矩阵相乘](../../../lerobot/src/lerobot/policies/groot/utils.py#L209)）。

```text
预处理当前观测，缓存归一化前的原始状态
相对动作块 ← predict_action_chunk(预处理后的观测)
绝对动作块 ← 立即对三维动作块按组、按时间步反归一化，并用缓存状态还原目标
将解码后的绝对动作入队，按控制周期逐步执行
```

> [!WARNING] 相对动作的单步执行与 RTC 限制
> `use_relative_actions=True` 时，调用 `select_action` 会报错。上一块剩余的归一化差值仍以原观测为参照，且各步使用的统计量与新块前缀所需的统计量可能不同。直接复用这些差值会改变动作的物理含义，因此策略也会停用原生 RTC 前缀（[单步执行接口](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L547)，[相对动作的 RTC 处理](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L377)）。

### 5.2 相对动作统计量的来源

当检查点中没有可用的统计量时，处理器优先使用保留时间轴的相对动作统计量，必要时从数据集重新计算。构造原生动作分组还需要数据集中的动作通道名，以便识别各关节及保留绝对表示的通道。统计量估计与训练损失对补齐帧的处理不同：只要一个动作块含有补齐帧，统计时就剔除整块，且每个未来时间步至少需要两个有效样本（[统计来源](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1120)，[通道名与分组](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L969)，[有效样本筛选](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L643)）。

> [!WARNING] 用绝对动作统计量缩放相对差值
> 若检查点已有绝对动作统计量，启用相对动作后又没有可用的原生相对动作配置，处理器会告警并采用通用回退路径。此时关节目标虽已转换为差值，归一化仍使用绝对动作的统计范围，因而与按未来时间步分别缩放差值的结果不同（[回退条件](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L1232)）。

### 5.3 检查点加载与微调范围

原始模型通过 `base_model_path` 加载，配置中带有 `type` 字段的 LeRobot 检查点则按已保存的策略恢复，并重新连接输入打包与动作解码步骤。模型加载器可以从 Hub 下载权重，原始处理器却按配置给出的本地路径读取第 1 节列出的三个文件。若使用 Hub 标识符与本地目录时得到的动作长度或幅值不同，应先检查处理器是否读到了相应本体的配置和统计量（[权重加载](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L919)，[处理器恢复与重新连接](../../../lerobot/src/lerobot/policies/groot/processor_groot.py#L474)）。

> [!NOTE] N1.5 配置迁移与可选依赖
> 版本识别会检查模型名称、架构等字段。LeRobot 0.7.2 拒绝加载识别为 N1.5 或含旧版 Eagle 主干特征的检查点。复用旧命令时，初始化过程会将 `chunk_size=50`、`max_action_dim=32` 等旧默认值分别映射为 40 和 132（[版本识别](../../../lerobot/src/lerobot/policies/groot/configuration_groot.py#L216)，[初始化迁移](../../../lerobot/src/lerobot/policies/groot/configuration_groot.py#L410)，[N1.5 移除说明](../../../lerobot/docs/source/groot.mdx#L8)）。
>
> 模型与处理器均随 LeRobot 提供，`groot` 可选依赖组包含 Transformers、Diffusers、dm-tree 和数据集支持等。若请求 FlashAttention 2 而相应模块导入失败，视觉语言主干会回退到 SDPA（[可选依赖](../../../lerobot/pyproject.toml#L237)，[注意力实现选择](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L277)）。

新本体可通过专用的输入与输出投影复用共享动作模型。接入时应先核对本体编号、关节顺序、相机顺序及各动作组与统计量的对应关系，再调整采样步数。策略在装配模型时传入微调与采样选项，其中 `num_inference_timesteps` 和 `rtc_ramp_rate` 仅在显式设置时覆盖检查点的值。默认微调范围与优化设置如下（[动作头训练参数](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L531)，[参数分组](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L131)，[优化器与预热](../../../lerobot/src/lerobot/policies/groot/configuration_groot.py#L503)）。

| 项目 | 默认设置 | 可调范围或作用 |
|---|---|---|
| 视觉与语言主干 | 冻结 | `tune_top_llm_layers` 可单独解冻语言解码器所保留的最后几层 |
| 动作头 | 更新状态与动作投影、速度解码器、位置嵌入、DiT 及图文特征处理层 | `tune_projector`、`tune_diffusion_model` 和 `tune_vlln` 分别控制投影层、DiT 和图文特征处理层的训练 |
| 计算精度 | FP32 参数，前向启用 BF16 自动混合精度 | 保留参数精度，降低前向激活的显存占用 |
| AdamW | 学习率 $10^{-4}$，权重衰减 $10^{-5}$ | 偏置与归一化参数单独分组，权重衰减为 0 |
