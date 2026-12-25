# Praxis-1：分块因果视频建模与动作生成

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/rl/index|下一卷：强化学习与规划]]

Praxis-1 将预训练视频模型用于机器人控制，以任务指令、观测历史和实测位姿为条件，通过流匹配联合生成未来视频与连续动作（[论文第 2 节](https://arxiv.org/html/2612.04352#S2)）。动作专家在每个积分步直接读取带噪视频的多层编码特征，因此仅输出动作时，末步可以省去视频解码，仍须保留视频编码。LeRobot 0.7.2 的策略入口为 `PraxisPolicy`，支持 DROID 单臂窗口微调以及 DROID、YAM 和 SO-101 的闭环推理。

## 1. 输入输出与数据契约

### 1.1 视频帧与动作行的时间对齐

DROID 单臂数据以 15 Hz 同步记录外部相机图像、腕部相机图像、实测状态与目标命令。发布配置为每块预留 24 条命令，每 4 行组成一个动作 token，与一个视频潜在帧对齐。每块含 6 个潜在帧，其中窗口首帧独立编码，此后每 4 张图像对应一个潜在帧。因此首块覆盖 $1+5\times4=21$ 行，整窗覆盖 $21+3\times24=93$ 行（[robot_io.py#L52](../../../lerobot/src/lerobot/policies/praxis/praxis_core/robot_io.py#L52)）。

| 块号 | 原始行号（从 0 计） | 潜在帧号 | 真实命令数 | 块内动作的参照状态 |
|---|---|---|---:|---|
| 0 | 0–20 | 0–5 | 21 | 第 0 行观测 |
| 1 | 21–44 | 6–11 | 24 | 第 21 行观测 |
| 2 | 45–68 | 12–17 | 24 | 第 45 行观测 |
| 3 | 69–92 | 18–23 | 24 | 第 69 行观测 |

> [!NOTE] 93 行窗口与首块 21 行的对齐逻辑
> Wan2.2 因果 VAE 首帧独立编码（$1\to1$），此后每 4 帧压为 1 个潜在帧（$4\to1$），总帧数为 $1+(T-1)/4$。要对齐 4 块共 $4\times6=24$ 个潜在帧，窗口长度必为 $1+23\times4=93$，其中首块仅占 $1+5\times4=21$ 行，后 3 块各占 24 行。因此第 1.2 节将首行动作重复 4 次以凑齐首 token。

训练时，观测和动作都从窗口起点连续读取 93 行，时间偏移为 0 至 92。设批大小为 $B$，原图高、宽为 $H$、$W$，则每路相机输入为 `[B,93,3,H,W]`，原始状态和命令均为 `[B,93,7]`，每个窗口配一条任务指令。推理时由策略维护历史，因此单步接口的 `n_obs_steps=1` 与训练窗口长度相互独立（[configuration_praxis.py#L395](../../../lerobot/src/lerobot/policies/praxis/configuration_praxis.py#L395)）。

> [!WARNING] 回合末尾的窗口边界
> `drop_n_last_frames=93` 将回合末尾 93 行排除在候选起点之外，使最后一个合法窗口结束后仍留一帧。`_training_windows` 要求两路相机、状态和命令均覆盖完整窗口，任一路出现时间填充都会报错（[modeling_praxis.py#L1014](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1014)）。

> [!NOTE] 连续时间抽样与整数行抽样
> 设回合共有 $n$ 帧，帧率为 $F$。原训练配方按 $(n-1)/F+1/60$ 秒计算视频时长，末帧计 $1/60$ 秒。回合须在 $93/F$ 秒的窗口之外至少留出 0.5 秒余量。满足条件后，先在可用时间区间均匀采样起点，再向下取整到帧号（[data.py#L111](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/data.py#L111)）。
>
> 取 $n=110,F=15$，连续起点上限折合 16.25 帧，取整后落在第 16 行的区间仅占 0.25 帧，概率为 1/65。LeRobot 回合采样器去掉末尾 93 个起点后，按整数行在 0 至 16 之间均匀采样，选中第 16 行的概率为 1/17。两种方法覆盖相同的起点集合，末个窗口的采样权重却不同。

### 1.2 块起点参照下的动作表示

DROID 的 7 维状态和命令均为 `[xyz, roll, pitch, yaw, gripper]`。将欧拉角转为 `wxyz` 四元数后得到 8 维位姿。设第 $k$ 块起点的实测位置和旋转矩阵为 $(p_k,R_k)$，块内第 $j$ 行的绝对目标为 $(p_j^\ast,R_j^\ast,g_j^\ast)$，则 10 维动作向量为（[processor_praxis.py#L93](../../../lerobot/src/lerobot/policies/praxis/processor_praxis.py#L93)，[robot_io.py#L146](../../../lerobot/src/lerobot/policies/praxis/praxis_core/robot_io.py#L146)）：

$$
y_j=\left[p_j^\ast-p_k,\ \operatorname{rot6d}(R_j^\ast R_k^\top),\ g_j^\ast\right]\in\mathbb R^{10}.
$$

平移分量沿原坐标系的轴直接相减，`rot6d` 依次取相对旋转矩阵的前两列，还原时用相对旋转左乘起点旋转，夹爪始终取绝对量。与 [[algorithms/world/flux|FLUX.3 Action 的连续命令差]] 相比，[[algorithms/world/praxis|Praxis-1]] 在同一块内共用一个实测参照，因而每条命令都能由该行预测和块起点位姿独立还原。

例如，第 21 行沿某一轴的实测位置为 0.40 m，第 22、23 行的目标分别为 0.43、0.45 m，则两条平移标签为 0.03、0.05 m。若将第二条标签写成相邻命令之差 0.02 m，解码时仍会加上实测的 0.40 m，得到 0.42 m，比目标少 0.03 m。

动作与本体状态采用不同的归一化规则，统计量均来自检查点的 `model_config`。动作仅在 `q99_normed_dims` 指定的维度上按分位数归一化并裁剪到 `[-1,1]`；块起点的实测位姿则保留绝对位置和旋转，转换为 10 维后逐通道做均值和标准差归一化。单个窗口的打包方式如下（[robot_io.py#L445](../../../lerobot/src/lerobot/policies/praxis/praxis_core/robot_io.py#L445)）：

| 张量 | 形状 | 行与 token 的对应关系 |
|---|---|---|
| 首块动作 | `[6,40]` | 首个 token 为 `[y₀,y₀,y₀,y₀]`，第二个为 `[y₁,y₂,y₃,y₄]`，其余每 4 行连续打包 |
| 各后续块动作 | `[6,40]` | 每个 token 包含连续 4 行，每行 10 维 |
| 整窗动作 | `[1,24,40]` | 4 块依次拼接，首行在训练目标中占 4 份，解码时仅取首个 token 的第 1 行 |
| 块起点状态 | `[1,4,10]` | 每块保留一条归一化后的绝对状态 |

### 1.3 连续视频编码与全局锚帧

外部和腕部相机各提供一幅 `224×416` 的图像，左右拼接成 `224×832` 的画布。冻结的 Wan2.2 变分自编码器（VAE）对整窗做一次连续编码，在时间轴上得到 $1+(93-1)/4=24$ 个潜在帧。策略再将每帧的局部空间邻域重排到通道维，得到与动作 token 共用时间轴的视频表示（[praxis.mdx#L137](../../../lerobot/docs/source/praxis.mdx#L137)，[vae.py#L431](../../../lerobot/src/lerobot/policies/praxis/praxis_core/vae.py#L431)）。

| 阶段 | 张量形状（批、通道、时间、高、宽） | 变换 |
|---|---|---|
| 双视角画布 | `[1,3,93,224,832]` | 外部视角在左，腕部视角在右 |
| VAE 潜变量 | `[1,48,24,14,52]` | 空间两轴各缩小 16 倍 |
| `to_policy_latent` | `[1,192,24,7,26]` | 将 `2×2` 邻域重排到通道维，每帧含 $7\times26=182$ 个视频 token |
| 分块视频 | 4 份 `[1,192,6,7,26]` | 沿时间轴切分连续编码的结果 |
| 全局锚帧 | `[1,192,1,7,26]` | 另将第 0 张画布单独编码，供所有块读取 |

> [!NOTE] 分块发生在连续编码之后
> 若将 4 块原始图像分别送入 VAE，每块都会独立处理首帧，后续块的因果卷积也会失去前一块的历史特征。推理时保留已执行片段的连续真实图像，并以保留片段的首帧为锚，才能延续训练时的时间关系（[objective.py#L500](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/objective.py#L500)）。

## 2. 模型结构与信息流

Praxis-1 由参数量为 27B 的稀疏视频主干和约 314M 的动作专家组成。视频主干中的混合专家（MoE）按 token 选择参与计算的前馈网络，动作专家则是每个动作去噪步骤都要运行的固定分支。两个分支共享视频编码器产生的条件特征，分别预测视频和动作在当前流时间的速度。

```mermaid
flowchart LR
  G[文本、锚帧、寄存器] --> E[视频主干编码器]
  H[已执行片段的真实视频潜变量] --> E
  V[带噪视频与流时间] --> E
  V --> D[视频解码器]
  E -->|最终条件特征| D
  E -->|八层中间特征与全局输入嵌入| A[动作专家]
  P[块起点实测位姿] --> A
  X[带噪动作与流时间] --> A
  D --> U[视频速度]
  A --> W[动作速度]
```

推理时，设当前流时间为 $t$，视频和动作样本分别为 $z_t$ 和 $a_t$，将观测历史、文本与锚帧合记为 $c$，各块起点的实测状态合记为 $p$。视频编码器 $E$ 输出两组条件：末层特征 $h_t$ 供视频解码器 $D$ 使用，多层特征及其索引供动作专家 $A$ 使用。一次联合速度预测可写为（[model.py#L280](../../../lerobot/src/lerobot/policies/praxis/praxis_core/model.py#L280)）：

$$
(h_t,F_t)=E(z_t,t,c),\quad
v_V=D(z_t,t,h_t),\quad
v_A=A(a_t,t,p,F_t).
$$

其中 $F_t$ 包含多层中间特征、全局输入嵌入和位置编号。视频主干的输入不含动作和实测状态 $p$，因而给定当前视频样本、流时间和观测条件即可先计算 $F_t$。训练时，编码器保留各层输出，动作分支按索引选取相应 token，梯度可以沿这一操作回传（[layers.py#L1021](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L1021)，[action_expert.py#L954](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L954)）。

全参数微调时，动作损失沿 $F_t$ 更新视频编码器，视频速度解码器的参数则位于这条梯度路径之外。冻结编码器后，动作专家仍能利用相同的多层特征学习从视觉表征到动作速度的映射，但动作监督无法再改变产生这些特征的编码器参数。

### 2.1 教师强制与分块因果掩码

并行训练 4 个条件分布时，同一段视频可以同时是预测目标和后续块的观测历史。例如，预测块 1 时应将它视为未知量，预测块 2 时则应提供块 0、1 的真实视频。因此编码器同时接收带噪目标 $N_0,\ldots,N_3$ 和干净副本 $C_0,C_1,C_2$。块 3 没有后继块，无需再构造干净副本。

编码器按 `[寄存器 | 锚帧 | 文本 | 带噪块 | 干净块]` 排列输入，前三段构成全局区 $G$。设寄存器数为 $R$，有效文本长度为 $S$。锚帧占 182 个 token，4 个带噪块和 3 个干净块分别占 24 和 18 个潜在帧，整段序列长度为（[backbone.py#L616](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L616)）：

$$
R+182+S+(24+18)\times182=R+S+7826.
$$

同一视频帧的两个副本共用 RoPE 位置编号，以保持时空坐标一致。训练时可以分别随机平移锚帧、文本、编码器视频与解码器视频的位置区间，编码器中的两个视频副本随同一偏移量移动。教师强制掩码再根据查询所属的块和副本类型限定可见范围（[backbone.py#L203](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L203)，[backbone.py#L376](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L376)）：

| 查询 | 可以读取的键 |
|---|---|
| 全局 $G$ | $G$ |
| 干净块 $C_j$ | $G$ 和所有 $C_i$，其中 $i\le j$ |
| 带噪块 $N_j$ | $G$、所有 $i<j$ 的 $C_i$、本块 $N_j$ |

以 $N_2$ 为例，查询可以读取全局区和 $C_0,C_1,N_2$，但不能读取同一块的干净副本 $C_2$。全局查询只访问全局区，也就阻断了经全局 token 间接传递 $C_2$ 的路径。这样，块 2 可以利用此前的真实观测，同时保留本块内部的双向注意力。

> [!NOTE] 干净块内的双向注意力
> 虽然掩码按帧号进行比较，`_tf_token_info` 在构造掩码时会将同一干净块内的所有帧都标为块首帧号。于是该块首帧的查询也能读取末帧的键，因果约束只跨块生效。这些用于判定可见性的帧号与 RoPE 的时空坐标承担不同作用（[backbone.py#L299](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L299)）。

### 2.2 视频速度解码与动作专家的跨层读取

在 DROID 配置下，14 层视频编码器在 `7×26` 网格上计算，6 层视频解码器将带噪目标展开到 `14×52` 网格，把每个低分辨率条件向量复制到对应的 4 个位置并逐位置调制。干净历史已包含在编码器的条件特征中，因此解码器的注意力只读取寄存器和本块带噪 token。输出速度重新打包为 192 通道，按积分步长缩放后与视频样本逐元素相加（[backbone.py#L720](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L720)）。

动作专家用 8 个交叉注意力层分别读取不同深度的编码器输出。按等间隔规则从 0 计数，选中的层号为 `0, 2, 4, 6, 7, 9, 11, 13`；实际构造时以检查点配置 `encoder.tap_blocks` 为准。每层保留完整序列的索引，便于把视频和全局条件重排成动作专家所需的键和值（[action_expert.py#L187](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L187)，[backbone.py#L842](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L842)）。

| 注意力输入 | 特征来源与排列 | 投影或位置编号 |
|---|---|---|
| 键和值 | 依次取全局区的**输入嵌入**、干净帧和带噪帧的**中间层输出**，同步重排 RoPE 编号 | 8 个深度共用视频投影，典型配置先做 RMSNorm 和可学习缩放，再从 3072 维映射到 1024 维（[action_expert.py#L954](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L954)） |
| 状态与未来查询 | 每块 1 个本体状态 token、8 个可学习的未来 token，后者带块编号嵌入 | 均取本块第一帧的位置编号（[action_expert.py#L244](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L244)） |
| 动作查询 | 每块 6 个带噪动作 token，与流时间一起嵌入 | 各取对应视频帧内最小的 RoPE 位置编号（[action_expert.py#L466](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L466)） |

> [!NOTE] 动作专家逐层抽头与共享投影的权衡
> 动作专家的 8 个交叉注意力层按深度一对一读取编码器的 8 个抽头层，而非全读末层 $h_t$。这样既能兼顾浅层空间细节与深层跨帧动态，也使全参数微调的动作梯度沿编码器全深度回传。8 个深度共用同一组 `3072→1024` 投影，仅视频特征随层切换、全局区取输入嵌入，控制了额外参数量。

查询按 `[所有状态 | 所有未来 token | 所有带噪动作]` 排列，4 块共有 $4(1+8+6)=60$ 个查询。16 层动作专家从交叉注意力开始，与自注意力交替。第 $k$ 块的交叉注意力可以读取全局区、窗口内严格早于本块的干净帧以及本块带噪帧；启用 `clean_only_conditioning` 后，最后一项从可见范围中移除（[action_expert.py#L668](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L668)，[action_expert.py#L363](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L363)）。

自注意力只允许属于同一块的查询交换信息。例如，块 2 的 15 个查询虽然分散在序列的三段中，却都能读取第 45 行的实测状态，同时与块 3 的状态隔离。状态和未来 token 只参与特征交互，最终仅将序列末尾的 24 个动作 token 投影为动作速度（[action_expert.py#L845](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L845)）。

## 3. 训练目标与损失细节

### 3.1 视频与动作的流时间采样

视频与动作都以流时间 0 表示干净样本、以 1 表示高斯噪声，监督速度为噪声与干净样本之差 $\epsilon-x_0$。训练时，`FinetuneModel.draw` 按窗口抽取随机量，`video_inputs` 和 `action_inputs` 分别构造两路带噪输入。视频先在整窗上插值，再按块选择噪声强度；动作直接按块插值（[objective.py#L283](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/objective.py#L283)）。

| 阶段 | 流时间采样 | 带噪输入与监督 |
|---|---|---|
| 视频：整窗插值 | 全窗共用 $t_0$，将均匀随机数 $u$ 映射为 $5u/(1+4u)$ | 计算 $z=(1-t_0)x_0+t_0\epsilon$，保留速度目标 $v=\epsilon-x_0$ |
| 视频：逐块插值 | 重新独立采样各块的 $t_k$，使用相同的时间映射 | 先由 $x'_0=z-t_0v,\epsilon'=x'_0+v$ 恢复两端，再按各块的 $t_k$ 插值；恢复后的前 3 个干净块作为历史副本 |
| 动作 | 每块独立采样均匀时间 $\tau_k$，块内 6 个 token 共用 | 以 float32 在归一化动作与高斯噪声之间线性插值 |

> [!NOTE] 两次视频插值之间的舍入
> 在实数运算下，代入第一轮的插值和速度即可得到 $x'_0=x_0$。实际计算中，第一轮插值结果和流时间先舍入到模型精度，再转回 float32 重建两端。因此省去第一轮插值可能同时改变第二轮的带噪输入和用作历史的干净副本（[objective.py#L345](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/objective.py#L345)）。

### 3.2 联合损失与窗口归约

训练时，文本和本体状态的默认丢弃概率各为 0.1。丢弃文本时用空指令的编码替换原文本，丢弃本体状态时将整窗的本体条件置零。设视频和动作的速度均方误差分别为 $L_V,L_A$，各 MoE 层的序列负载均衡损失的均值为 $L_B$。单个窗口的默认目标函数为（[objective.py#L431](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/objective.py#L431)）：

$$
L=L_V+\widetilde L_A+10^{-4}L_B,\qquad
\widetilde L_A=
\begin{cases}
L_A,& L_A\text{ 有限且 }L_A\le5,\\
0,&\text{其他情况}.
\end{cases}
$$

视频误差按窗口内全部视频元素取均值，动作误差先沿每个 token 的 40 个分量取均值，再沿 24 个动作 token 取均值。因此，首行命令的 4 份副本都参与监督。动作专家每次处理一个窗口，`PraxisPolicy.forward` 则接收一批窗口，逐窗编码并计算损失，最后对窗口等权平均（[modeling_praxis.py#L903](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L903)）。

> [!WARNING] 动作损失的阈值作用于整窗
> 若某个窗口的 $L_A=5.2$，指标 `loss_action` 仍记录阈值判断前的 5.2，`action_dropped=1` 则表示整窗动作项对总损失的贡献为零。视频误差和负载均衡项仍参与训练。分析动作指标与总损失的走势时，应同时查看这两个字段。

### 3.3 视频主干的稀疏路由与负载均衡

视频主干的 MoE 前馈层包含一个始终参与计算的共享专家和若干可路由专家。对输入 token 向量 $x$，路由器先计算各专家的分数 $s_e=\operatorname{sigmoid}(w_e^\top x)$，按 $s_e+b_e$ 从高到低选出集合 $I$，再将入选专家的原始分数归一化。这些专家的加权和乘以缩放系数 $\lambda$ 后，与共享专家的输出相加（[layers.py#L787](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L787)）：

$$
y=E_{\rm shared}(x)+\lambda\sum_{e\in I}
\frac{s_e}{\sum_{i\in I}s_i}E_e(x).
$$

路由偏置 $b_e$ 通过改变入选集合来调节专家负载。设三个专家的原始分数为 $(0.8,0.6,0.5)$，偏置初始均为零，每次选两个。将第三个专家的偏置增加 0.2 后，其排序分数升至 0.7，超过第二个专家。此时第 1、3 个专家入选，二者在加权和中的比例仍由原始分数确定，即 $0.8:0.5$。

> [!NOTE] 路由偏置只参与选路、不进入加权和
> 离散的 top-$k$ 选路对偏置 $b_e$ 不可导，若再将 $b_e$ 纳入输出权重归一化，负载调节会在入选集合不变时直接扭曲各专家的幅值比例。把 $b_e$ 限制在排序阶段、输出仍按原始分数 $s_e$ 归一化（上例为 $8/13$ 与 $5/13$），可借计数反馈均衡负载而不干扰路由器梯度，但也放大了排序边界的数值敏感性（见第 5.7 节）。

训练从两个方面调节专家负载。序列均衡项在每个窗口内计算，先将每个 token 的分数在全部可路由专家上归一化，再对各专家的平均概率与入选频率取内积，乘以专家数。梯度只经概率回传。默认开启偏置更新时，此项使用去掉偏置后的入选结果，以衡量路由器自身的偏好（[moe.py#L55](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/moe.py#L55)）。

全参数训练还会按实际路由次数调整偏置。每完成一次优化器更新，`PraxisPolicy.update` 才汇总该步各微批次、各进程的计数。每个专家的目标次数为总 token 数乘以每个 token 的入选专家数，再除以专家总数。低于目标时偏置加 0.001，高于目标时减 0.001，等于目标时保持原值（[lerobot_train.py#L289](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L289)，[moe.py#L143](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/moe.py#L143)）。

> [!NOTE] 参数高效微调时的路由偏置
> 使用 PEFT 微调时，适配器检查点只保存选定的参数，基础模型的路由偏置不在其中。为使重新加载适配器后的专家选择与训练时一致，这条路径保持基础模型的路由偏置固定（[modeling_praxis.py#L985](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L985)）。

## 4. 推理与闭环执行

### 4.1 文本条件与联合采样窗口

推理时，任务指令可以跨动作块复用。文本编码器默认将序列右补齐到 32 的倍数，读取 `hidden_states[-3]`，再根据注意力掩码恢复每条指令的真实长度。取有效前缀后的嵌入形状为 `[1,S,2048]`，因此进入视频主干的文本 token 数由指令的实际长度决定（[text_encoder.py#L202](../../../lerobot/src/lerobot/policies/praxis/praxis_core/text_encoder.py#L202)）。

> [!NOTE] 文本缓存的淘汰顺序
> 策略分别以指令原文和未补齐的 token 序列为键维护两张缓存表，每张表最多保存 256 项。命中时直接返回已有嵌入，且不改变插入顺序；表满时淘汰最早插入的条目。因此，即使某条指令频繁命中，也可能最先被淘汰（[modeling_praxis.py#L417](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L417)）。

设会话已保留 $d$ 块真实历史。联合采样器 `sample_window_joint` 为历史块和当前块创建 $K'=d+1$ 块带噪目标，另以 $d$ 块干净视频为条件。虽然控制器只执行末块动作，积分仍覆盖全部 $K'$ 块。推理时各块在同一积分步共用当前流时间，训练时则逐块独立抽取时间（[model.py#L249](../../../lerobot/src/lerobot/policies/praxis/praxis_core/model.py#L249)）。

| 采样输入 | 单窗口形状 | 默认保留一块历史时（$d=1$） |
|---|---|---|
| 视频初始噪声 | `[1,192,6K',7,26]` | 12 个带噪潜在帧 |
| 动作初始噪声 | `[6K',40]` | 12 个动作 token，与视频使用独立派生的随机种子 |
| 干净视频 | `[1,192,6d,7,26]` | 6 个已观测的潜在帧 |
| 块起点状态 | `[1,K',10]` | 两行实测状态，当前位姿排在最后 |

> [!NOTE] 推理时保留全部 $K'$ 个带噪块的原因
> 虽然控制器只执行末块的最后 6 个动作 token，采样器仍为 $d$ 个历史块分配带噪目标并一并积分，构成 $K'=d+1$ 块窗口。这是因为编码器的分块因果掩码、RoPE 区间与动作专家的块编号嵌入均按成对 $(C_j,N_j)$ 训练，且动作自注意力隔离在块内，保留前 $d$ 块带噪槽能使末块特征分布与训练一致。

### 4.2 两步 Euler 积分与末步视频解码

推理从流时间 1 的噪声出发，向流时间 0 的干净样本积分。DROID 默认采用两步 Euler 积分，时间偏移系数为 12.5，将均匀网格 $1,0.5,0$ 映射为 $1,25/27,0$。模型预测的速度对应流时间递增的方向，因此视频和动作样本均以负步长更新：$x\leftarrow x+(t_{\rm next}-t)x'_\theta$（[sampler.py#L133](../../../lerobot/src/lerobot/policies/praxis/praxis_core/sampler.py#L133)）。

| 采样参数 | 默认值 | 作用 |
|---|---:|---|
| `num_steps` | 2 | 每次规划执行两步 Euler 积分 |
| `t_shift` | 12.5 | 将中间求值点移向高噪声端 |
| `cfg_video_scale` | 4 | 用任务文本与空文本两路速度引导视频更新 |
| `cfg_scale` | 1 | 动作直接采用任务文本分支的速度 |
| `return_prediction` | `False` | 仅返回动作，省去末步视频更新和像素重建 |

> [!NOTE] 末步省去视频解码与空文本分支的边界
> 时间偏移 12.5 将两步积分切分为 $1\to25/27$（步长 $-2/27$）与 $25/27\to0$（步长 $-25/27$）。第一步须同时跑有条件与空文本两路的编码器和视频解码器以完成引导更新；第二步视频潜变量已变，动作专家仍需新特征，故有条件编码器不可省略。但 `return_prediction=False` 且动作无引导，末步可同时省去视频解码器与空文本分支。

动作专家从视频主干读取的是当前步的编码特征。第一步更新视频后，第二步的编码器输入已发生变化，沿用第一步特征会改变动作速度。第二步结束后，更新后的视频只用于返回预测画面，因此仅生成动作时可省去末步的视频速度预测。下表中 $v_c$ 与 $v_\varnothing$ 分别表示任务文本与空文本条件下的视频速度（[model.py#L306](../../../lerobot/src/lerobot/policies/praxis/praxis_core/model.py#L306)）：

| 积分区间 | 任务文本分支 | 空文本分支 | 更新方式 |
|---|---|---|---|
| $1\to25/27$ | 编码器、视频解码器、动作专家 | 编码器、视频解码器 | 视频用 $v_\varnothing+4(v_c-v_\varnothing)$，动作直接用条件速度 |
| $25/27\to0$ | 编码器、动作专家 | 省略 | 只更新动作，取最后 6 个动作 token |

> [!NOTE] 视频主干解码器与 VAE 解码器
> 上述两步共调用视频主干编码器 3 次、视频主干解码器 2 次、动作专家 2 次。若开启 `return_prediction`，末步还要通过主干解码器计算视频速度并施加文本引导，完成潜变量更新后，再由 VAE 解码器重建相机画面（[backbone.py#L796](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L796)，[modeling_praxis.py#L1466](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1466)）。

### 4.3 绝对命令还原与动作队列

单臂解码先把末块的 6 个动作 token 展开为动作行，按指定维度裁剪到 `[-1,1]` 并反归一化，再将夹爪值限制到 `[0,1]`。旋转矩阵的前两列经 Gram–Schmidt 正交化后，以叉积补出第三列。结合块起点实测位姿即可恢复绝对目标：$p^\ast=p_{\rm rel}+p_k,\ R^\ast=R_{\rm rel}R_k$（[single_arm.py#L457](../../../lerobot/src/lerobot/policies/praxis/praxis_core/single_arm.py#L457)）。

策略每臂返回 13 维命令，依次为三维位置、按行优先顺序展开的旋转矩阵九项和夹爪值。命令处理器将旋转矩阵转换为欧拉角，恢复 DROID 的 7 维绝对目标（[processor_praxis.py#L499](../../../lerobot/src/lerobot/policies/praxis/processor_praxis.py#L499)，旋转表示见 [[algorithms/control/kinematics|运动学]]）。在 `chunk_size=24`、`n_action_steps=24` 的默认配置下，两种调用方式对首块长度和观测回传的处理如下：

| 接口 | 命令与执行节拍 | 下一次规划所用的反馈 |
|---|---|---|
| `select_action` | 每个环境维护独立队列，逐步返回 `[B,13]`。首次入队 21 条，后续完整块为 24 条，在 15 Hz 下覆盖 1.6 秒（[modeling_praxis.py#L1123](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1123)） | 每步记录观测。首次补充队列时取当前观测之前的 21 帧作为已执行片段，以当前实测位姿为新块参照（[single_arm.py#L368](../../../lerobot/src/lerobot/policies/praxis/praxis_core/single_arm.py#L368)） |
| `predict_action_chunk` | 首块末行重复 3 次，始终返回 `[B,24,13]`，调用方负责执行整块（[modeling_praxis.py#L1086](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1086)） | 按从早到晚的顺序回传图像栈与状态栈，策略按上次真实命令数去掉重复行对应的额外反馈（[modeling_praxis.py#L1259](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1259)） |

历史窗口采用与训练相同的首块长度。默认 `max_context_chunks=1` 时，最多保留 21 个原始帧。若已有 21 帧再追加 24 帧，会从最早端丢弃 24 帧，以剩余片段的新首帧为锚，连续重编码后再切分历史块。设为 `max_context_chunks=3` 时，最多保留 $21+24+24=69$ 帧（[robot_io.py#L347](../../../lerobot/src/lerobot/policies/praxis/praxis_core/robot_io.py#L347)）。

> [!WARNING] 执行前缀与历史连续性
> 整块调用后若只回传一帧，历史不足以构成已执行片段，会话会从深度 0 重新开始。将 `n_action_steps` 调到 24 以下也会使下一次观测偏离完整块的边界。例如设为 12 时，策略每次都按无历史的首块解码，再截取前 12 步，缩短执行前缀的同时也失去了跨块记忆（[single_arm.py#L645](../../../lerobot/src/lerobot/policies/praxis/praxis_core/single_arm.py#L645)，[single_arm.py#L602](../../../lerobot/src/lerobot/policies/praxis/praxis_core/single_arm.py#L602)）。

### 4.4 执行期间的视频特征预计算

视频主干可以在下一块的起点位姿到达之前完成计算，因为视频速度及其后续积分轨迹只依赖视频和文本条件、初始噪声与采样设置。默认关闭的 `precompute_context` 利用这一依赖关系，在单环境保留历史且 CUDA 上的融合 VAE 支持流式编码时，将部分计算提前到当前动作块的执行期间（[vae.py#L814](../../../lerobot/src/lerobot/policies/praxis/praxis_core/vae.py#L814)）。

| 时机 | 计算与保存的结果 |
|---|---|
| 执行队列中的命令 | 逐帧编码下一窗口需保留的真实观测，队列剩最后一条命令时提交视频计算（[modeling_praxis.py#L1332](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1332)） |
| 视频积分 | `plan_window_joint` 按采样时间网格推进视频，为每个积分步分别保存编码特征（[model.py#L379](../../../lerobot/src/lerobot/policies/praxis/praxis_core/model.py#L379)） |
| 取得最新位姿 | `finish_window_joint` 结合块起点状态，按原时间网格逐步读取相应特征并更新动作（[model.py#L450](../../../lerobot/src/lerobot/policies/praxis/praxis_core/model.py#L450)） |

> [!NOTE] 预计算结果的复用条件
> 新窗口须复用预计算时的真实历史、锚帧和文本，随机种子及采样设置也须一致。若其中一项不匹配，或调用方要求返回预测画面而预计算时省去了末步视频更新，策略会重新执行联合采样（[modeling_praxis.py#L1442](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1442)）。

## 5. 算子融合、路由与精度

两套实现即使都依次执行归一化、激活和卷积，也可能在视频潜变量上产生细小的数值差异。只要入选专家保持不变，比较各层连续输出就能追踪这些差异。一旦路由分数的排序发生变化，同一个 token 可能进入权重完全不同的前馈网络，继而改变动作专家读取的特征。分析这一过程需要同时考察舍入位置、时间缓存和离散的专家选择。

### 5.1 VAE 末端的仿射卷积折叠

将 VAE 编码器末层卷积的局部感受野展平为向量，记卷积输出为 $h=Wx+b$。随后的 $1\times1\times1$ 卷积在每个时空位置混合通道，其均值分支给出 $\mu=Ah+c$。设潜变量的逐通道均值为 $m$，以各通道标准差的倒数构成对角矩阵 $D$，则归一化结果为 $z=D(\mu-m)$。依次代入两层卷积可得：

$$
z=\underbrace{DAW}_{W'}x+\underbrace{D(Ab+c-m)}_{b'}.
$$

只要三次仿射变换之间没有逐点非线性，就可以在加载权重后合并卷积核与偏置，省去每个位置上的后续投影和归一化。以标量 $h=2x+3,\mu=4h-1,z=(\mu-5)/2$ 为例，折叠后的输出为 $4x+3$。第一层偏置 3 经第二层放大 4 倍，再除以 2，对最终偏置的贡献为 6；漏掉它会使每次输出都小 6。

> [!NOTE] 折叠权重的精度与更新
> `FusedEncoder` 只取 `conv_mu` 的均值部分，沿输出通道合并卷积核和偏置。构造时沿用原路径的 bfloat16 自动混合精度，再以目标精度保存结果。上式在实数域成立，分步计算与折叠计算的舍入位置仍有差异。由于 $W'$ 和 $b'$ 由独立于计算图的张量预先算得，原始权重更新后需要重新构造（[vae.py#L523](../../../lerobot/src/lerobot/policies/praxis/praxis_core/vae.py#L523)）。

### 5.2 通道归一化、SiLU 与因果卷积缓存

对视频中同一时空位置的 $C$ 个通道，融合算子先分块读取输入，以 float32 累加平方和，求出带下界的二范数。随后再次读取各通道分块，将归一化结果乘以 $\sqrt C$ 和逐通道学习到的缩放系数 $\gamma_c$，再计算 SiLU 激活。记 sigmoid 函数为 $\sigma$，则各通道的输出为（[vae_encoder_triton.py#L87](../../../lerobot/src/lerobot/policies/praxis/praxis_core/kernels/vae_encoder_triton.py#L87)）：

$$
u_c=\gamma_c\,\frac{\sqrt C\,x_c}{\max(\sqrt{\sum_j x_j^2},10^{-12})},
\qquad y_c=u_c\,\sigma(u_c).
$$

二范数的下界决定了极小向量的缩放比例。取 $C=1,x=10^{-8},\gamma=1$，输入的二范数仍高于下界，故激活前的 $u$ 为 1。若改用分母 $\sqrt{\sum_j x_j^2/C+\epsilon}$，并在均方上加 $10^{-6}$，则分母约为 0.001，得到的 $u$ 约为 $10^{-5}$。两种计算在进入 SiLU 之前就已有显著差异。

因果时间卷积还要读取过去的激活。融合算子在输出缓冲区的时间轴前端预留历史区域，有缓存时复制历史值，无缓存时补零，再将当前激活直接写到后半段。张量的逻辑形状为 `[B,C,T,H,W]`，其中 $T$ 为时间轴长度。内存中同一时空位置的通道连续，实际写入地址由张量形状、步长和历史区域长度共同确定（[vae.py#L458](../../../lerobot/src/lerobot/policies/praxis/praxis_core/vae.py#L458)）。

> [!NOTE] Triton 融合减少低精度中间舍入
> 未融合实现依次执行归一化、SiLU 与历史拼接时，每步中间结果都会写回显存并舍入到模型精度（如 bfloat16，机器精度 $2^{-7}\approx7.8\times10^{-3}$）。Triton 融合算子在 float32 寄存器中完成整条链路，仅在写入因果卷积缓冲区时舍入一次。两路径数学等价但舍入次数不同，是视频潜变量出现细微偏差的主要来源之一。

### 5.3 空间平均与时间折入通道

平均下采样对每个时间点独立计算 $2\times2$ 空间窗口的均值。若算子的时间下采样倍率为 $F=2$，每两帧构成一组，组内两个均值按先后顺序写入相邻的输出通道。这样，时间轴长度减半，通道数翻倍。省略批下标，用 $j$ 表示组内的时间偏移，可得（[vae_encoder_triton.py#L138](../../../lerobot/src/lerobot/policies/praxis/praxis_core/kernels/vae_encoder_triton.py#L138)）：

$$
y_{2c+j,t,h,w}=\frac14\sum_{a,b\in\{0,1\}}
x_{c,2t+j,2h+a,2w+b},\qquad j=0,1.
$$

例如，某一空间窗口在连续两帧的均值依次为 2 和 8，输出通道对为 `[2,8]`。若将两帧倒序输入，通道对变为 `[8,2]`，后续卷积可以借此区分变化方向。若同时沿时间轴取平均，两种顺序都会得到 5，运动的先后信息便在下采样时丢失。

> [!NOTE] 首帧与奇数长度的处理
> 融合路径要求空间倍率为 2、分组大小为 4。时间倍率为 1 时输入输出通道数须相同，为 2 时输出通道数须翻倍且输入帧数须为偶数。若所在层要求两帧一组，单独编码首帧或输入其他奇数长度的片段时，调用方会改用原算子（[vae.py#L622](../../../lerobot/src/lerobot/policies/praxis/praxis_core/vae.py#L622)）。

### 5.4 广播调制的反向传播

调制层沿序列轴共享缩放与平移参数时，前向计算为 $y_{bsc}=x_{bsc}\alpha_{bc}+\beta_{bc}$，其中 $b,s,c$ 分别是样本、序列和通道下标。每个输入元素只影响对应的输出，而同一个调制参数会影响该样本在整个序列上对应通道的输出。记损失对输出的上游梯度为 $g$，由链式法则可得：

$$
\frac{\partial L}{\partial x_{bsc}}=g_{bsc}\alpha_{bc},\quad
\frac{\partial L}{\partial\beta_{bc}}=\sum_s g_{bsc},\quad
\frac{\partial L}{\partial\alpha_{bc}}=\sum_s g_{bsc}x_{bsc}.
$$

设一个通道的输入为 `[2,3,5]`，上游梯度为 `[1,2,-1]`，共享缩放系数为 4。逐元素计算得到输入梯度 `[4,8,-4]`，沿序列求和得到平移梯度 2，缩放梯度为 $2+6-5=3$。若各时间步分别使用独立的调制参数，平移与缩放梯度就应保留时间轴；此时求和会把不同参数的梯度合并。

> [!NOTE] 融合调制的分派与舍入
> 在 `mixed` 模式下，若融合算子可用，且三个输入均为同一 CUDA 设备上受支持精度的三维张量，实现会区分三者同形与调制参数为 `[B,1,C]` 的广播情形。广播反向按 `(b,c)` 分组，以 float32 沿序列求和。即使都使用 float32，融合乘加可能只舍入一次，分开的乘法和加法则可能各舍入一次（[layers.py#L154](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L154)，[layers_triton.py#L182](../../../lerobot/src/lerobot/policies/praxis/praxis_core/kernels/layers_triton.py#L182)）。

### 5.5 MoE 的分组排序与输出还原

分组计算时，每个 token 为它选中的每个专家提供一行输入。设三个 token 各选两个专家，依次选中 `[(2,0),(1,2),(0,2)]`。按 token 展开得到专家编号 `[2,0,1,2,0,2]`。为使共享同一组权重的行连续排列，先按专家编号稳定排序，同步重排输入 token 编号与路由权重，再由各组行数的累积和确定结束偏移（[layers.py#L543](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L543)）：

```text
排序后行号（从 0 计） 0  1 | 2 | 3  4  5
原始行号              1  4 | 2 | 0  3  5
专家编号              0  0 | 1 | 2  2  2
输入 token 编号       0  2 | 1 | 0  1  2
各组结束偏移             2   3         6
```

各组可以独立做矩阵乘法，随后按原来的路由顺序还原每个 token 的输出。例如，token 0 的首选专家为 2，次选专家为 0，原始行号分别是 0 和 1。还原时应依次读取排序后的第 3 行与第 0 行，分别乘以原来的第一和第二个路由权重。若仅排序专家编号而让权重留在原位，即使每个专家的计算都正确，最终的加权和也会出错。

> [!NOTE] 求和次序与逆置换
> 分块实现按路由槽号对 4 取模，将加权输出分配给 4 个 float32 累加器，再按 `((a0+a1)+a2)+a3` 的顺序相加。改变求和顺序可能改变浮点结果。行置换的反向传播则通过逆置换收集梯度，保留 `-0.0` 的符号；这一差异主要影响逐位复现（[layers.py#L560](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L560)，[layers.py#L517](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L517)）。

### 5.6 专家内部的门控梯度

路由权重决定各专家的输出占比，专家内部的门控则作用于隐藏特征。第一次分组矩阵乘法将门控分支与上投影分支的结果打包在一起，沿最后一维分为 $g,u$ 两半。门控单元计算 $h=g\sigma(g)\odot u$，再对结果做下投影。设传回门控单元的梯度为 $v=\partial L/\partial h$，对两个分支分别求导可得：

$$
\frac{\partial L}{\partial g}=v\odot u\odot
\big[\sigma(g)+g\sigma(g)(1-\sigma(g))\big],\qquad
\frac{\partial L}{\partial u}=v\odot g\sigma(g).
$$

门控分支的导数包含直接乘积项和 sigmoid 的导数项，上投影分支的梯度则由门激活逐元素缩放。两条梯度路径都需要第一次分组矩阵乘法的结果。分块路由在前向阶段只保存输入，反向时重算这次矩阵乘法，以额外计算换取较低的激活存储开销。

| 计算阶段 | 精度与中间量 |
|---|---|
| 打包前向 | 以 float32 计算门激活，转为上投影分支的精度后再与其相乘（[layers_triton.py#L65](../../../lerobot/src/lerobot/policies/praxis/praxis_core/kernels/layers_triton.py#L65)） |
| 分块反向 | 重算门控与上投影分支的输出，用融合算子在 float32 中完成梯度乘积（[layers.py#L595](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L595)，[layers_triton.py#L212](../../../lerobot/src/lerobot/policies/praxis/praxis_core/kernels/layers_triton.py#L212)） |
| 路由器权重梯度 | 按行分块，在 float32 中累加，最后转回权重精度（[layers.py#L481](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L481)） |
| 专家权重梯度 | 以专家权重自身的精度跨块累加（[layers.py#L641](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L641)） |

### 5.7 路由分数间隔与检查点精度

将候选专家按加入偏置后的分数降序排列，设最后入选的第 $k$ 名与紧随其后的第 $k+1$ 名相差 $\delta$，每个分数的扰动绝对值至多为 $\epsilon$。最不利的情况是前者下降、后者上升，间隔最多缩小两倍的扰动上界。因此当 $\delta>2\epsilon$ 时，入选集合保持不变。若 $\delta$ 很小，舍入就可能使两个专家互换，比较输出时应同时保留分数与入选编号。

> [!NOTE] bfloat16 舍入步长与路由翻转阈值
> 在 $[0.5,1)$ 区间，bfloat16 的最小步进（ULP）为 $2^{-8}\approx0.00391$，舍入误差上限 $\epsilon\approx0.00195$。分数间隔 $\delta\le2\epsilon$ 时舍入即可翻转选路，且第 3.3 节 $\pm0.001$ 的偏置步长小于 $\epsilon$（`0.5+0.001` 仍舍入为 `0.5`）。保持路由偏置为 float32（ULP 约 $5.96\times10^{-8}$）可避免更新停滞与边界误翻。

这一界限也说明了保存路由偏置精度的意义。Praxis 检查点允许用 `fp32_tensors` 名称模式指定以 float32 保存的张量。按前缀加载时，先根据索引选出包含目标张量的分片，再将每个已打开分片的完整键集与索引逐一核对，最后读取前缀匹配的张量（[checkpoint.py#L814](../../../lerobot/src/lerobot/policies/praxis/praxis_core/checkpoint.py#L814)）。

> [!WARNING] 复制与直接装载的精度约束
> 严格装载要求参数名和张量形状完全匹配。复制到已有张量时还会检查数据类型，防止隐式转换使 float32 路由偏置丢失精度。专用模型加载入口使用 `assign=True`，直接采用载入张量的精度和设备（[checkpoint.py#L878](../../../lerobot/src/lerobot/policies/praxis/praxis_core/checkpoint.py#L878)，[model.py#L184](../../../lerobot/src/lerobot/policies/praxis/praxis_core/model.py#L184)）。

### 5.8 机体配置与动作头初始化

基础检查点缺少机体专用的动作头，须先完成初始化才能构造策略。单臂配置指定双视角画布、法兰位姿坐标系、动作与本体状态的输入维度以及归一化统计量。由于 VAE 的空间步幅为 16，后续还要将每边相邻的两个位置合并，每个视角的高和宽都必须是 32 的正整数倍（[configuration_praxis.py#L300](../../../lerobot/src/lerobot/policies/praxis/configuration_praxis.py#L300)，[init_heads.py#L122](../../../lerobot/examples/praxis/init_heads.py#L122)，[rig.py#L88](../../../lerobot/src/lerobot/policies/praxis/praxis_core/rig.py#L88)）。

初始化时，动作输入层、本体状态输入层和动作输出层各生成一份权重与一份偏置，共 6 个张量。输出层权重从标准差为 0.001 的正态分布中采样，偏置置零，使微调初期的动作速度较小。比较两份检查点时，应先核对这 6 个张量及归一化配置，否则重新初始化造成的动作差异容易被误判为计算精度差异（[rig.py#L140](../../../lerobot/src/lerobot/policies/praxis/praxis_core/rig.py#L140)）。

## 6. 实现边界与实验对照

### 6.1 训练范围与机体适配

训练流程包括视频预训练、分块因果模型转换、联合训练和机器人微调（[Runway 技术报告](https://runway.com/research/praxis-1-video-pretraining-to-robot-control)，[Praxis-1: From Video Pretraining to Robot Control](https://arxiv.org/abs/2612.04352)）。论文还讨论了 Muon 与 AdamW 的参数分组和实时执行。LeRobot 的 `_training_windows` 仅支持 `single_arm`，微调默认采用带随机舍入的 Praxis AdamW（[optimizers.py#L240](../../../lerobot/src/lerobot/optim/optimizers.py#L240)）。

部署时应先按控制器接受的末端位姿或关节目标选择机体权重，再匹配相机布局、时间窗口和采样参数。三种发布配置均保留一块历史，但动作表示、积分步数与引导强度各有差异。其中 YAM 双臂各有独立的实测参照，SO-101 则直接在关节空间执行命令（[praxis.mdx#L158](../../../lerobot/docs/source/praxis.mdx#L158)）。

| 机体 | 视角与单幅尺寸 | 动作表示与输出 | 发布配置的采样方式 |
|---|---|---|---|
| DROID 单臂 | 2 路，`224×416` | 10 维内部动作，13 维命令还原为 7 维绝对目标 | 2 步，时间偏移 12.5，视频引导系数 4，动作引导系数 1 |
| YAM 双臂 | 3 路，`256×416` | 左右臂分别按各自起点构造共 20 维内部动作，26 维命令还原为 14 维目标（[bimanual.py#L403](../../../lerobot/src/lerobot/policies/praxis/praxis_core/bimanual.py#L403)） | 2 步，均匀时间网格，无文本引导 |
| SO-101 | 1 或 2 路，`640×480` 相机对应 `288×416` | 5 个关节角从度转为弧度，夹爪按标定端点映射为闭合度，还原后直接输出 6 个关节目标（[so101.py#L216](../../../lerobot/src/lerobot/policies/praxis/praxis_core/so101.py#L216)） | 4 步，时间偏移 12.5，视频引导系数 4 |

### 6.2 推理结果的逐层比较

比较同步采样与预计算时，应固定任务指令、初始噪声、已执行片段和起点位姿。分块接口声明 `retains_session_state=True`、`current_observation_only=False`，预计算依赖逐帧回传和跨调用的会话状态。若只向其中一条路径提供最新观测，两次推理使用的历史条件就可能不同（[modeling_praxis.py#L868](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L868)，另见 [[algorithms/control/rtc|实时分块的执行条件]]）。

固定输入后，可沿本章第 5 节的 [[algorithms/world/praxis|Praxis 算子与数值路径]] 逐层比较，以首个产生差异的中间量确定检查范围。尤其在路由分数接近时，最终物理命令的偏差可能远大于最初的舍入误差。下表按数据流列出可直接比较的量及相应的检查项。

| 比较顺序 | 首个出现差异的量 | 优先检查 |
|---|---|---|
| 1 | 输入统计量与采样初值 | 对齐归一化配置；若初值不同，先核对视频与动作各自的种子和噪声张量 |
| 2 | 首帧潜变量或块边界处的视频特征 | 首帧差异检查仿射卷积折叠与归一化；仅在切块后出现差异时检查历史缓存、锚帧和时间下采样分组 |
| 3 | 路由分数与入选专家编号 | 检查偏置精度、入选边界的分数间隔、稳定排序以及路由权重与输出行的对应关系 |
| 4 | 各积分步的动作速度 | 比较同一流时间的编码器中间特征、块起点状态与引导设置 |
| 5 | 还原后的物理命令 | 检查动作反归一化、旋转组合顺序、夹爪标定和机体专用的命令转换 |

[[algorithms/training/index|数据、优化与微调卷]] · [[algorithms/training/optimization|低精度更新]] · [[architecture/training/checkpoints|检查点生命周期]]
