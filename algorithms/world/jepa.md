# VLA-JEPA：潜在动作引导的视觉特征预测与动作流匹配

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/world/fastwam|下一章：Fast-WAM]]

VLA-JEPA（[Sun 等，2026](https://arxiv.org/abs/2602.10098)）以潜在动作为条件预测下一时间块的视觉特征，使无动作标签的视频也能用于训练视觉语言主干。与将预测图像作为视觉子目标直接传给动作头的 [[algorithms/world/lawam|LaWAM]] 不同，VLA-JEPA 通过特征预测误差更新共享主干，间接影响动作生成。在 LeRobot 0.7.2 中，`VLAJEPAPolicy` 可用带动作标签的示范联合训练两个分支，部署时仅用 Qwen3-VL 和流匹配动作头生成动作块。

## 1. 输入输出与数据契约

记当前控制时刻为 $t$，批大小为 $B$，相机视角数为 $V$，图像高、宽分别为 $H,W$。默认训练窗口从 $t$ 开始，包含 8 帧图像和 7 步动作。Qwen3-VL 只读取各视角的当前帧与任务指令，后续帧用于训练世界模型，因此部署时只需提供当前观测（[configuration_vla_jepa.py#L33](../../../lerobot/src/lerobot/policies/vla_jepa/configuration_vla_jepa.py#L33)，[modeling_vla_jepa.py#L467](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L467)）。

| 输入或输出 | 默认形状 | 时间范围与预处理 |
|---|---|---|
| 单路相机图像 | `[B,8,3,H,W]` | `num_video_frames=8`，对应 $t$ 至 $t+7$；像素取值为 `[0,1]`，第 0 帧送入 Qwen3-VL |
| 世界模型训练视频 | `[B,V,8,3,H,W]` | 各视角先统一到 `resize_images_to` 指定的尺寸，未指定时以第一路为准，再沿视角轴堆叠并送入视频处理器 |
| 机器人状态（可选） | `[B,1,8]` | 取时刻 $t$ 的状态，默认按均值和标准差归一化 |
| 示范动作与预测动作块 | `[B,7,7]` | `chunk_size=7`，对应 $t$ 至 $t+6$；动作维度默认为 7，按最小值和最大值归一化 |
| `pad.time.action` | `[B,7]` | `True` 表示该步超出回合末尾，计算动作损失时排除 |

> [!WARNING] 当前状态在时间轴上的索引
> 训练窗口沿时间向未来延伸。若 `observation.state` 带有时间维，动作头应读取第 0 项，与 Qwen3-VL 读取的图像对齐。若按历史观测窗口的习惯取 `-1`，动作头就会在预测当前命令时读到示范末尾的状态，部署时无法获得这一条件。

## 2. 模型结构与信息流

### 2.1 共享主干与两组动作 token

视觉语言主干在同一条多模态消息中接收两组占位符。第一组对应潜在动作，其隐藏状态描述给定初始画面与指令时可能发生的变化；第二组对应具身动作，为动作头提供生成机器人命令所需的条件。示范中的 7 维动作标签只用于训练动作分支，因此即使视频缺少动作标签，世界模型仍可获得潜在动作作为输入（[modeling_vla_jepa.py#L136](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L136)，[qwen_interface.py#L84](../../../lerobot/src/lerobot/policies/vla_jepa/qwen_interface.py#L84)）。

```mermaid
flowchart LR
    I[多视角当前帧与指令] --> Q[Qwen3-VL]
    Q --> L[三组潜在动作 token]
    Q --> E[具身动作 token]
    V[训练视频] --> J[V-JEPA2 编码器，停止梯度]
    J --> C[上下文特征：块 0、1、2]
    J --> Y[目标特征：块 1、2、3]
    L --> P[世界模型预测器]
    C --> P
    P --> W[视觉特征 L1 损失]
    Y --> W
    E --> A[DiT 动作头]
    S[当前状态与带噪动作] --> A
    A --> F[速度均方误差]
```

> [!NOTE] 停止梯度如何避免表征坍缩
> 世界模型直接用 $L_1$ 损失预测 V-JEPA2 的视觉特征，未引入对比项或负样本。若放开视频编码器随该损失更新，编码器可将所有帧映射到同一常数向量，使预测误差平凡归零（表征坍缩）。对预训练 V-JEPA2 停止梯度固定了目标特征空间，迫使损失只能通过更新 Qwen3-VL 与预测器来刻画真实的帧间视觉变化。

设视频共有 $F$ 帧，V-JEPA2 编码器将每 $u$ 帧合为一个时间块，共得到 $M=\lfloor F/u\rfloor$ 个时间块。默认 $F=8,u=2$，因此 4 个时间块之间共有 3 次相邻转移。每次转移对应一组潜在动作 token，组数由视频的时间分块决定。记 Qwen3-VL 的隐藏维度为 $D_q$，两组读出张量的规格如下。

| 占位符及排列顺序 | 默认读出形状 | 用途 |
|---|---|---|
| `<\|action_i\|>`，3 个转移编号各重复 8 次 | `[B,24,Dq]` | 预测器为每个上下文块取 8 个潜在动作向量 |
| `<\|embodied_action\|>`，随后重复 32 次 | `[B,32,Dq]` | 动作头用 32 个具身动作向量构造交叉注意力的键和值 |

具身动作 token 排在潜在动作 token 之后，因而可通过语言模型的因果自注意力读取潜在动作表示。联合训练时，视觉特征预测误差沿潜在动作分支反向传播，动作误差沿具身动作分支反向传播，两项损失都能更新共享主干。部署时虽跳过预测器，仍保留两组占位符，使具身动作 token 在因果自注意力中保持与训练一致的潜在动作前缀，动作头由此可以利用训练中学到的视觉变化信息。

> [!NOTE] 词表容量与提示长度
> 分词器扩展函数 `expand_tokenizer` 按 `chunk_size × 4` 注册带编号的动作 token，默认注册 28 种。上述提示只用到其中 3 种，每种重复 8 次，共占 24 个 token。注册种数决定词表所需的容量，各编号在提示中的出现次数决定前向计算的序列长度（[qwen_interface.py#L47](../../../lerobot/src/lerobot/policies/vla_jepa/qwen_interface.py#L47)）。

> [!NOTE] 隐藏状态的读出与显存开销
> 为保持训练时的特征尺度，主干在最终 RMSNorm 之前，按输入 ID 从最后一个解码块提取两组隐藏状态。若批大小为 8、序列长 1,400、词表大小为 151,936，整段序列的 BF16 logits 占 $8\times1400\times151936\times2$ 字节，约 3.17 GiB。直接读出隐藏状态可省去词表投影及其临时输出，检查点仍保留语言头权重（[modeling_vla_jepa.py#L153](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L153)）。

### 2.2 多视角特征与相邻时间块预测

设每个视角的每个时间块含 $P$ 个视觉 token，单个 token 的特征维度为 $D_v$。预测器将各视角同一空间索引的特征沿通道轴拼接，因而视觉输入与输出维度均为 $V D_v$，内部隐藏维度为 $D_v$。以两条样本、两台相机为例，编码器输入边长为 256，空间块边长为 16，故 $P=16^2=256$，取 $D_v=1024$（[modeling_vla_jepa.py#L107](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L107)）。

| 阶段 | 张量形状 | 计算过程 |
|---|---|---|
| 逐视角视频编码 | `[4,1024,1024]` | 合并批次轴与视角轴，每路视频产生 $MP=4\times256=1024$ 个视觉 token |
| 恢复视角轴并拼接通道 | `[B,V,MP,Dv]` → `[B,MP,V,Dv]` → `[2,1024,2048]` | 同一样本的两路特征按时间块和空间索引配对（[modeling_vla_jepa.py#L227](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L227)） |
| 构造上下文与目标 | 各为 `[2,768,2048]` | 上下文取块 0、1、2，目标取块 1、2、3，每组含 $3\times256=768$ 个视觉 token（[modeling_vla_jepa.py#L275](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L275)） |
| 构造预测器输入 | `[2,792,1024]` | 分别投影两类特征，每块依次排列 8 个潜在动作 token 和 256 个视觉 token，共 $3\times264=792$ 个 token |
| 输出视觉特征 | `[2,768,2048]` | 经过默认 12 层、每层 8 头的 Transformer 后，去掉每块前 8 项，将视觉特征投影回 2048 维（[world_model.py#L411](../../../lerobot/src/lerobot/policies/vla_jepa/world_model.py#L411)） |

相邻时间块之间采用教师强制。以预测块 2 为例，预测器读取的是编码器从示范中提取的块 1 特征，前一次对块 1 的预测误差不会传入这一步。因此，三个转移可以在一次前向中并行计算。训练损失衡量的是给定示范上下文时的单步特征预测误差，若要评估连续多步预测中的误差累积，还需将预测结果逐步作为后续输入。

沿通道轴拼接时，两台相机在同一空间索引处可能拍到不同物体，模型仍需学习视角间的几何对应关系。若改沿序列轴拼接，每块将含 512 个视觉 token，序列长度增至 $3(512+8)=1560$，每头稠密注意力的分数项数约为原来的 $(1560/792)^2=3.88$ 倍。沿通道轴拼接使序列保持较短，代价是输入与输出投影的参数量随视角数增加。

> [!WARNING] 视角配对错误可保留原有张量形状
> 展平后第 0、1 行来自样本 0 的两台相机，第 2、3 行来自样本 1 的两台相机。若沿批次轴对半切分再拼接通道，第 0 行将与第 2 行配对，第 1 行将与第 3 行配对。结果仍为 `[2,1024,2048]`，但每行都混合了不同样本的同一视角。批大小为 1 时无法发现这一错误。

> [!NOTE] 注意力计算量与显存占用
> 上例中，FP32 预测张量 `[2,768,2048]` 占 12 MiB，布尔掩码 `[792,792]` 按每元素 1 字节计算约占 0.60 MiB。注意力分数的项数衡量查询与键的配对规模；估算训练峰值显存时还需计入中间激活及反向传播所需的存储空间。

### 2.3 预测器的分块因果掩码

预测器以时间块为单位限制注意力的可见范围。同一块内的潜在动作 token 与视觉 token 彼此可见，跨块时每个查询只能读取本块及更早的块。以下矩阵中，行表示查询块，列表示键所在的块，1 表示可见，矩阵的每一项对应 $264\times264$ 个查询与键的组合（[world_model.py#L24](../../../lerobot/src/lerobot/policies/vla_jepa/world_model.py#L24)）：

$$
M_{\rm pred}=
\begin{bmatrix}
1&0&0\\
1&1&0\\
1&1&1
\end{bmatrix}.
$$

由矩阵第一行可知，块 0 的查询只能读取本块，但本块包含的信息还取决于视频编码器的输入范围。设 $E_i(X)$ 为视频编码器对片段 $X$ 编码后在第 $i$ 个时间块的输出，原始帧从 0 编号。两种上下文构造方式都用完整视频提取监督目标，区别在于生成上下文特征时可见的原始帧（[modeling_vla_jepa.py#L264](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L264)）。

| `causal_world_model_context` | 上下文块 0、1、2 各自可见的帧 | 监督目标 | 编码器调用 |
|---|---|---|---|
| `false`（默认） | 三块均可见第 0–7 帧 | 全片编码的块 1、2、3 | 1 次全片编码 |
| `true` | 依次为第 0–1、0–3、0–5 帧，各取相应前缀的最后一块 | 全片编码的块 1、2、3 | 1 次全片编码与 3 次前缀编码 |

默认情况下，块 0 的特征为 $E_0(X_{0:8})$，后续帧可通过编码器的双向注意力改变这一特征。启用前缀重算后，块 0 的特征变为 $E_0(X_{0:2})$，只由前两帧决定。两种方式都在视频编码阶段停止梯度，使编码器参数保持不变。要限制前向计算中可见的帧，则需按时间块截取相应的视频前缀（[modeling_vla_jepa.py#L210](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L210)）。

> [!NOTE] 停止梯度、前向泄漏与上下文–目标不对称
> 对编码器停止梯度仅阻断反向参数更新，并不限制 V-JEPA2 双向时空注意力的前向感受野；分块因果掩码 $M_{\rm pred}$ 仅约束预测器内部，无法消除默认全片编码下后续帧向早期上下文块的渗透。开启前缀重算后，上下文块仅见前缀帧，监督目标仍取自全片编码 $E_{1,2,3}(X_{0:8})$，因此预测器实际是从因果前缀预测包含双向语境的目标特征。

### 2.4 动作头的查询与交叉注意力

默认动作头为 DiT-B，采用 12 个注意力头，每头 64 维，内部隐藏维度为 $12\times64=768$。在从 0 编号的 16 层 Transformer 中，偶数层通过交叉注意力读取 Qwen3-VL 的具身动作表示，奇数层通过自注意力在查询序列内部交换信息。提供机器人状态时，查询序列共含 40 个 token，最终只从末尾 7 个 token 解码动作速度（[action_head.py#L159](../../../lerobot/src/lerobot/policies/vla_jepa/action_head.py#L159)）。

| 序列 | 来源与顺序 | 默认形状 |
|---|---|---|
| DiT 查询 | 1 个当前状态 token、32 个动作头自身学习的 `future_tokens`、7 个带噪动作 token | `[B,40,768]` |
| 交叉注意力条件 | Qwen3-VL 根据当前图像和指令生成的 32 个具身动作向量 | `[B,32,Dq]` |
| 预测速度 | 查询序列末尾 7 项经动作解码器映射到动作空间 | `[B,7,7]` |

> [!NOTE] `future_tokens` 的角色与奇偶交替层设计
> Qwen3-VL 输出的 32 个具身动作向量随当前观测变化，充当交叉注意力的键和值；动作头内的 32 个 `future_tokens` 则是与输入无关的可学习查询槽位，在偶数层读取主干条件、在奇数层与状态及带噪动作交换信息，提供额外工作区而不直接解码。奇偶层交替使 16 层动作头仅执行 8 次交叉和 8 次自注意力，兼顾条件读取与步间协调。

## 3. 训练目标与损失细节

### 3.1 动作流匹配与时间采样

记归一化的示范动作块为 $a$，同形状的标准高斯噪声为 $\epsilon$，流时间为 $\tau$。动作分支采用 `NOISE_AT_ZERO` 约定，插值路径从 $\tau=0$ 处的噪声出发，在 $\tau=1$ 时到达示范动作。对插值路径求导可得目标速度 $v^\star$。训练时先从 Beta 分布中抽取标量 $b$，再将其转换为流时间（[flow_matching.py#L188](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L188)，[action_head.py#L265](../../../lerobot/src/lerobot/policies/vla_jepa/action_head.py#L265)）：

$$
x_\tau=(1-\tau)\epsilon+\tau a,\qquad
v^\star=a-\epsilon,\qquad
\tau=\frac{0.999-b}{0.999},\quad b\sim{\rm Beta}(1.5,1).
$$

每个动作块内的 7 步共享同一个流时间，动作头将 $\tau$ 乘以 1000 后转为整数时间索引。为估计同一示范在不同噪声与流时间下的速度误差，动作分支默认将每条样本重复 8 次，每次独立采样噪声和流时间。当批大小为 2 时，动作张量从 `[2,7,7]` 扩展为 `[16,7,7]`，Qwen3-VL 与视频编码器仍各自处理原来的两条样本（[modeling_vla_jepa.py#L316](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L316)）。

> [!NOTE] 动作分支 8 倍重复采样的方差与算力权衡
> 一次训练步的算力主要由 Qwen3-VL 和 V-JEPA2 决定，仅含 40 个查询的 DiT 动作头开销远低于主干。将主干输出复用于 8 组独立采样的 $(\epsilon,\tau)$，可在不放大主干开销的前提下降低流匹配梯度方差，使回传至主干的梯度等价于 8 次采样平均。`NOISE_AT_ZERO` 下 $\tau=(0.999-b)/0.999$，均值 $\mathbb E[\tau]\approx0.399$，仍偏向近噪声端。

### 3.2 有效动作掩码与损失归约

动作损失 $\mathcal L_{\rm FM}$ 衡量预测速度与目标速度之间的均方误差（MSE），按 `pad.time.action` 排除补齐步。世界模型损失 $\mathcal L_{\rm L1}$ 则对预测特征与目标特征逐元素取绝对差，再沿全部视觉 token 和特征通道求平均。由于动作掩码只用于动作分支，示范末尾的动作补齐步数不会改变视觉特征误差的归约分母。

设两条示范分别有 7 步和 3 步有效动作，每步包含 7 个标量。全批归约时，较短的示范只占有效元素总数的 $3/10$；若先对每条示范归约，再对两个结果等权平均，它的权重就变为 $1/2$。因此，在采用 [[algorithms/reward/weighting|逐样本加权]] 时，即使给每条示范相同的权重，所得损失也可能与默认值不同。

| 归约方式 | 有效元素数与重复采样的处理 | 返回形状 |
|---|---|---|
| `reduction="mean"` | 每次采样的分母为 $(7+3)\times7=70$，8 次采样合计 560 个有效标量，统一求均值 | 标量 |
| `reduction="none"` | 每次采样中两条示范的误差和分别除以 49 和 21，再恢复为 `[8,2]`，沿第 0 维对重复采样求均值 | `[2]` |

### 3.3 仅视频训练与联合训练

对于论文式 (5)、(9) 中的训练目标，原生模型根据批次是否提供动作标签、是否启用世界模型来组合损失。当两个分支联合训练时，世界模型损失的默认权重 `world_model_loss_weight` 为 0.1；仅用视频训练时，特征预测误差直接作为优化目标（[modeling_vla_jepa.py#L346](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L346)）：

$$
\mathcal L=
\begin{cases}
\mathcal L_{\rm FM}+0.1\,\mathcal L_{\rm L1}, & \text{有动作，世界模型开启}\\
\mathcal L_{\rm L1}, & \text{仅视频，世界模型开启}\\
\mathcal L_{\rm FM}, & \text{有动作，世界模型关闭}.
\end{cases}
$$

例如，若动作 MSE 为 0.40、视觉特征的平均绝对误差为 0.60，联合训练时日志中的 `wm_loss` 为 $0.1\times0.60=0.06$，总损失为 $0.40+0.06=0.46$。移除动作标签后，同一字段记录的是 0.60。因此，跨训练阶段比较世界模型的预测精度时，应先将 `wm_loss` 换算为相同尺度的特征误差（[modeling_vla_jepa.py#L536](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L536)）。

> [!WARNING] 无动作标签批次的配置条件
> 原生模型允许前向计算时省略动作标签，但标准策略在构造时仍要求配置中声明动作输出规格。复现论文的无标签训练阶段时，还需保持 `freeze_qwen=false` 并启用世界模型。设置 `freeze_qwen=true` 会自动关闭世界模型，此时仅视频批次返回零损失（[configuration_vla_jepa.py#L202](../../../lerobot/src/lerobot/policies/vla_jepa/configuration_vla_jepa.py#L202)，[configuration_vla_jepa.py#L160](../../../lerobot/src/lerobot/policies/vla_jepa/configuration_vla_jepa.py#L160)）。

## 4. 推理与闭环执行

整块推理接口 `predict_action_chunk` 用各视角的当前帧与指令构造提示，保留潜在动作占位符，只读出具身动作向量。动作头从形状为 `[B,7,7]` 的高斯噪声出发，默认执行 4 次显式 Euler 更新，步长为 $1/4$。四次更新共享同一组具身动作向量，每次同时更新全部 7 步动作（[modeling_vla_jepa.py#L552](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L552)，[action_head.py#L345](../../../lerobot/src/lerobot/policies/vla_jepa/action_head.py#L345)）。

```text
predict_action_chunk(当前帧, 指令, 当前状态):
    条件 ← Qwen3-VL 在 32 个具身动作 token 处的隐藏状态
    x ← 标准高斯噪声 [B,7,7]
    for 时间索引 in [0, 250, 500, 750]:
        v ← 动作头(x, 时间索引, 当前状态, 条件)
        x ← x + v / 4
    return x

select_action(当前帧, 指令, 当前状态):
    if 动作队列为空:
        动作块 ← predict_action_chunk(当前帧, 指令, 当前状态)
        将动作块的前 n_action_steps 步按时间顺序入队
    return 弹出队首动作()
```

单步接口 `select_action` 每次从队列中取出一步动作。默认 `n_action_steps=7`，策略连续执行 7 步后才根据最新图像重新预测。若夹爪在接触物体时需要更快纠偏，可减少每次入队的步数，代价是更频繁地调用视觉语言主干。VLA-JEPA 直接执行生成的动作；若任务要求模拟多条候选轨迹并按预测回报选择动作，可对比阅读 [[algorithms/rl/tdmpc|TD-MPC]]。

> [!NOTE] 动作后处理的顺序
> 默认采用最小值与最大值归一化时，处理器先将预测动作裁剪到 `[-1,1]`，再反归一化。夹爪的两项阈值处理默认均关闭：`pre_snap_gripper_action` 在反归一化前比较归一化数值，`binarize_gripper_action` 在反归一化后比较实际动作值。启用时应按相应的数值范围设置阈值（[processor_vla_jepa.py#L254](../../../lerobot/src/lerobot/policies/vla_jepa/processor_vla_jepa.py#L254)）。

## 5. 实现细节、局限与实验对照

### 5.1 视频上下文的因果性与计算代价

论文采用时间因果预测与教师强制，要求潜在动作只以初始观测和指令为条件。LeRobot 中的 Qwen3-VL 满足这一条件，但预测器还读取视频编码器生成的上下文。若要检验仅凭已有视觉信息预测未来的能力，应固定初始观测与指令，在两种上下文设置下分别比较首块输入特征，随后再比较预测误差。

例如，两段推杯示范的前两帧完全相同，随后一段向左推，另一段向右推。默认全片编码时，后六帧的差异可能改变首块特征；开启前缀重算后，在编码过程确定的条件下，两段示范的首块输入相同，下一块的预测目标仍可不同。由此可见，默认设置下特征损失的下降也可能来自编码器对后续帧的利用。

两种方式的计算开销可分别按处理帧数与注意力分数项数估算。前缀重算保留一次完整编码以生成目标，另外依次编码长度为 2、4、6 帧的三个前缀。若每个时间块的空间 token 数固定，全注意力的分数项数与时间块数的平方成正比。各次编码顺序执行，因此总计算量的增幅不能直接用来估计峰值显存的增幅。

| 指标 | 全片编码 | 前缀重算 |
|---|---:|---:|
| 视频编码器调用次数 | 1 | 4 |
| 每路视频累计处理帧数 | 8 | $8+2+4+6=20$ |
| 全注意力分数项数相对值 | 1 | $(4^2+1^2+2^2+3^2)/4^2=1.875$ |

> [!NOTE] 线性项 2.5 倍、注意力 1.875 倍与峰值显存上限
> 前缀重算中，线性投影与前馈层开销随时间块数线性累加，为 $(4+1+2+3)/4=2.5$ 倍；全注意力分数项随块数平方增长，短前缀平方项远小于全片，故仅增至 $1.875$ 倍。由于编码器在停止梯度下顺序执行，每次前缀编码提取末块后即可释放中间激活，峰值激活显存仍由单次 8 帧全片编码决定，主要额外代价体现在前向耗时。

### 5.2 检查点兼容性与部署开销

视角数决定预测器输入与输出投影的权重形状。未指定 `world_model_num_views` 时，`num_world_model_views` 取 `jepa_tubelet_size`，默认为 2。视角不足时复制第一路，多余时截断。单相机因而可沿用双视角预测器，但第二路与第一路相同。Qwen3-VL 仍按实际相机列表构造消息（[configuration_vla_jepa.py#L181](../../../lerobot/src/lerobot/policies/vla_jepa/configuration_vla_jepa.py#L181)，[modeling_vla_jepa.py#L246](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L246)）。

> [!WARNING] RoPE 频率排列与旧检查点
> 默认的 RoPE 为每对相邻的旋转坐标重复同一频率，旧实现则重复整组频率。两种实现的参数名称与形状相同，载入相同权重后，预测值与世界模型损失仍可能不同。继续训练旧版世界模型时，可设置 `world_model_rope_legacy=true` 保持原有频率排列，复现实验时应记录该设置（[world_model.py#L42](../../../lerobot/src/lerobot/policies/vla_jepa/world_model.py#L42)，[兼容说明](../../../lerobot/docs/source/policy_vla_jepa_README.md#L19)）。

动作推理跳过世界模型的前向计算，但 `enable_world_model=true` 时，初始化仍会加载视频编码器与预测器的权重。若为节省显存而关闭世界模型，由于不再加载视频编码器读取其分块参数，观测索引缩为 `[0]`，潜在动作提示的长度改由配置中的 `jepa_tubelet_size` 与视频帧数共同确定。复用检查点时应使该值与训练所用编码器的实际分块长度一致，以保持提示中的转移组数（[configuration_vla_jepa.py#L259](../../../lerobot/src/lerobot/policies/vla_jepa/configuration_vla_jepa.py#L259)）。
