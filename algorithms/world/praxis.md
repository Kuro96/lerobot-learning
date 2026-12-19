# Praxis-1：跳过最后一次视频解码，动作为什么仍然成立
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/rl/index|下一卷：强化学习与规划]]

在 Praxis-1 里关掉 `return_prediction`，最后一个 Euler 步就能省掉视频解码器。再往前一步，能否连视频编码器也一起省掉？答案藏在两个输出的依赖关系里。动作专家每步都要读**正在去噪的视频**所产生的中间特征；视频解码器负责把这些特征变成更新视频所需的速度。最后一步结束后如果只要动作，视频已经没有下一步需要更新了。

## 先画出一次速度预测

[Praxis-1: From Video Pretraining to Robot Control，§2](https://arxiv.org/html/2612.04352#S2) 描述了一套 27B 参数的稀疏视频骨干，以及约 314M 参数的动作专家。两处都出现了“专家”：视频骨干里的混合专家（MoE）按 token 选择前馈网络；动作专家是一条固定的解码分支，每一步都要运行。先把二者分开，才能判断哪条分支能提前算。

```mermaid
flowchart LR
  G[文本、锚帧、寄存器] --> E[视频编码器]
  H[已执行窗口的真实视频] --> E
  V[带噪视频与时间] --> E
  V --> D[视频解码器]
  E -->|最终条件特征| D
  E -->|八层中间特征与全局输入| A[动作专家]
  P[块起点实测位姿] --> A
  X[带噪动作与时间] --> A
  D --> U[视频速度]
  A --> W[动作速度]
```

将视频窗口的当前样本记作 $z_t$，动作样本记作 $a_t$，观测历史、文本与锚帧合记为 $c$，各块起点的实测状态为 $p$。一次[联合速度计算](../../../lerobot/src/lerobot/policies/praxis/praxis_core/model.py#L280)可写为

$$
(h_t,F_t)=E(z_t,t,c),\quad
v_V=D(z_t,t,h_t),\quad
v_A=A(a_t,t,p,F_t).
$$

$F_t$ 包括多层中间特征、全局输入嵌入和位置编号。前向中，视频骨干不读取动作或 $p$，所以只要视觉和文本已经确定，就可以先算 $F_t$。训练中，[编码器直接保留各层输出](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L1021)，[动作分支取出对应 token](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L954)，保留了梯度路径。全参数训练时动作损失可以沿 $F_t$ 更新编码器，却没有经过视频速度解码器。这个区别也决定了冻结哪些模块后，动作监督还能改变哪些参数。

## 一个训练窗口为何是 93 行

以发布的 DROID 单臂配置为例，控制频率 15 Hz，每块预留 24 条命令，每 4 行打包为一个动作 token，与 6 个视频潜在帧对应。视频首帧独立编码，此后每 4 张图对应一帧潜变量。因此窗口第一块只有 $1+5\times4=21$ 行。后续每块 24 行，合计 $21+3\times24=93$。这是[连续窗口几何](../../../lerobot/src/lerobot/policies/praxis/praxis_core/robot_io.py#L52)给图像、状态和命令共同规定的边界。

| 块号 | 原始行号 | 潜在帧号 | 动作参照状态 |
|---|---|---|---|
| 0 | 0–20 | 0–5 | 第 0 行观测 |
| 1 | 21–44 | 6–11 | 第 21 行观测 |
| 2 | 45–68 | 12–17 | 第 45 行观测 |
| 3 | 69–92 | 18–23 | 第 69 行观测 |

`n_obs_steps=1` 表示策略自己维护推理历史。训练使用[窗口索引](../../../lerobot/src/lerobot/policies/praxis/configuration_praxis.py#L395)一次读齐 93 行；`drop_n_last_frames=93` 还会在 episode 末尾留一帧余量。[`_training_windows`](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1014)要求两路图像、状态和命令都覆盖窗口，任意一路时间填充都会报错。`forward` 逐个窗口编码和计算损失，最后[按窗口取平均](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L903)。专家内部只处理一条样本，训练接口仍能接收一批窗口。

这里还可以对照[原配方的连续时间抽样](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/data.py#L111)。视频时长取 $(n-1)/F+1/60$ 秒，末帧按 $1/60$ 秒计，窗口时长取 $93/F$ 秒。原配方还要求至少 0.5 秒余量。先按时间均匀采起点再向下取整，与按合法整数行均匀采样的概率可能不同。以 $n=110,F=15$ 为例，连续起点上限折算为 16.25 帧，末个整数起点 16 只占 0.25 帧宽；LeRobot 的回合采样器去掉末 93 个起点后，0 至 16 这 17 个起点各占一行。两条路径都能取到最后一个合法起点，选到它的概率却不同。

### 位姿从 7 维变到 40 维

DROID 状态和命令均为 `[xyz, roll, pitch, yaw, gripper]`。预处理将欧拉角转为按 `wxyz` 排列的四元数，得到 [8 维位姿](../../../lerobot/src/lerobot/policies/praxis/processor_praxis.py#L93)。设第 $k$ 块起点实测位姿为 $(p_k,R_k)$，其中一条绝对目标为 $(p_j^\ast,R_j^\ast,g_j^\ast)$，则[网络动作行](../../../lerobot/src/lerobot/policies/praxis/praxis_core/robot_io.py#L146)为

$$
y_j=\left[p_j^\ast-p_k,\ \operatorname{rot6d}(R_j^\ast R_k^\top),\ g_j^\ast\right]\in\mathbb R^{10}.
$$

`rot6d` 依次取旋转矩阵的前两列。平移直接相减，仍采用原坐标系的轴；旋转则按左乘关系还原，夹爪始终是绝对量。若第 21 行测得位置 0.40 m，第 22、23 行的目标为 0.43、0.45 m，两条平移标签就是 0.03、0.05 m。把第二项按相邻命令差写成 0.02 m，会让还原后的第二个目标少走 0.03 m。比较 [[algorithms/world/flux|FLUX.3 Action 的连续命令差]]，两者对“增量”的参照点不同。

动作只在权重指定的 `q99_normed_dims` 上按分位数归一化并截到 `[-1,1]`，块起点的绝对 10 维状态逐通道做均值、标准差归一化。统计量来自 `model_config`。[打包时](../../../lerobot/src/lerobot/policies/praxis/praxis_core/robot_io.py#L445)，首 token 为 `[y₀,y₀,y₀,y₀]`，第二个为 `[y₁,y₂,y₃,y₄]`，其余连续打包。每块得到 `[6,40]`，训练整窗为 `[1,24,40]`，边界状态为 `[1,4,10]`。首行在训练目标里占四份，解码时只取这一 token 的第一行。

### 视频从 93 帧变到 24 帧

[发布版 DROID 画布](../../../lerobot/docs/source/praxis.mdx#L137)把外部和腕部两张 `224×416` 的图左右拼成 `224×832`。冻结的 Wan2.2 VAE 在时间上得到 $1+(93-1)/4=24$ 帧，在空间上每边缩小 16 倍，得到 `[1,48,24,14,52]`。再经 [`to_policy_latent`](../../../lerobot/src/lerobot/policies/praxis/praxis_core/vae.py#L431)把 `2×2` 邻域重排进通道，变成 `[1,192,24,7,26]`。每帧有 $7\times26=182$ 个视频 token。

[窗口编码](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/objective.py#L500)对整段视频做一次连续编码，切成四份 `[1,192,6,7,26]`；另把第 0 张图单独编码为 `[1,192,1,7,26]` 的全局锚帧。若把四块各自独立送进 VAE，每段都要重新处理第一帧，还会丢掉过去的因果卷积特征。推理侧保留连续的真实图像前缀，正是为了复用训练时的时间关系。

## 相同的时刻，为什么在注意力中出现两次

训练要并行学四个条件分布。预测块 2 时，模型需要已经发生的块 0、1 作为历史；预测块 1 时，又要把块 1 当未知量。因此编码器同时放入带噪目标 $N_0,\ldots,N_3$ 和干净副本 $C_0,C_1,C_2$。最后一块没有后继，无需干净副本。

[编码器的实际顺序](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L616)是 `[寄存器 | 锚帧 | 文本 | 带噪块 | 干净块]`。前三项合记为全局区 $G$。如果寄存器数是 $R$、文本长度为 $S$，这个算例的总长度为

$$
R+182+S+(24+18)\times182=R+S+7826.
$$

同一视频帧的两个副本共用[旋转位置编号](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L203)。训练可以随机平移锚帧、文本、编码器视频和解码器视频的位置区间，两个视频副本一起移动。哪一份可见由[教师强制掩码](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L376)决定：

| 查询 | 可以读取的键 |
|---|---|
| 全局 $G$ | $G$ |
| 干净块 $C_j$ | $G$ 和所有 $C_i$，其中 $i\le j$ |
| 带噪块 $N_j$ | $G$、所有 $i<j$ 的 $C_i$、本块 $N_j$ |

例如 $N_2$ 能读 $C_0,C_1,N_2$ 和全局区。它读不到 $C_2$，也无法通过全局 token 间接拿到 $C_2$，因为全局查询只读全局区。代码中的干净键判断看似逐帧比较，实际[`_tf_token_info` 将块内所有干净帧标为块首帧号](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L299)，因此同一干净块内部可以双向交换信息。

论文结构中，14 层编码器在低分辨率上计算。6 层[视频解码器](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L720)将带噪目标展开回 `14×52` 网格，每个低分辨率条件向量复制到对应的 4 个位置，逐位置调制解码器。其注意力只读寄存器和本块带噪位置，干净历史已经通过编码器进入条件。解码出的速度再打包回 192 通道，以便与视频样本逐元素相加。

## 动作专家究竟读哪八层

论文用 8 个交叉注意力层读取 14 层编码器中分布在不同深度的特征。按[等间隔选层规则](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L187)，从 0 计数为 `0, 2, 4, 6, 7, 9, 11, 13`。实际构造从[权重配置中的 `encoder.tap_blocks` 读层号](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L842)。每一处取的是该块的输出，保留了整段序列的索引。

动作专家重新组织了两侧序列：

- **键和值。** [按索引收集](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L954)全局区、干净帧、带噪帧，位置编号也跟着重排。全局区来自编码器的**输入嵌入**，视频部分来自相应中间层的**输出**。八个深度共用视频投影，典型配置先做 RMSNorm 和学习到的缩放，再从 3072 维映射到 1024 维。
- **查询。** [动作与时间一起嵌入](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L466)。对每块再加入一个本体状态 token 和 8 个可学习的未来 token，后者带块编号嵌入。物理排列是 `[所有状态 | 所有未来 token | 所有带噪动作]`，四块共有 $4(1+8+6)=60$ 个查询。每个动作 token 的旋转位置取对应视频帧的最小位置编号，状态和未来 token 取本块第一帧的编号。见[位置映射](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L244)。

[16 层专家](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L668)从交叉注意力开始，与自注意力交替。第 $k$ 块的查询在交叉注意力中读全局区、窗口内严格早于本块的干净帧及本块带噪帧；`clean_only_conditioning` 会去掉最后一项。自注意力只让同块查询交互。块 2 的 15 个查询因此可以共享第 45 行实测状态，却不会读到块 3 的状态。[掩码逻辑](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L363)和[最终投影](../../../lerobot/src/lerobot/policies/praxis/praxis_core/action_expert.py#L845)分别决定读哪些键、哪些查询产出命令。最终只有末尾 24 个动作位置进入速度头。

## 训练目标：两种时间采样，三项损失

`FinetuneModel.draw` [按窗口抽随机量](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/objective.py#L283)，`video_inputs` 与 `action_inputs` 分别生成带噪样本。两路都预测 $\epsilon-x_0$，但时间分布和数值路径不同。

视频先抽全窗共用的 $t_0$，再抽每块的 $t_k$，都将均匀随机数 $u$ 映射成 $5u/(1+4u)$。第一轮得到 $z=(1-t_0)x_0+t_0\epsilon$ 和 $v=\epsilon-x_0$，随后用 $x'_0=z-t_0v,\epsilon'=x'_0+v$ 恢复两端，再按各块 $t_k$ 插值。干净副本取恢复后的前 3 块。实数代数下 $x'_0=x_0$；[代码中第一次插值和时间经过模型精度舍入，再转回 float32 重建](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/objective.py#L345)，直接省掉第一轮会改变数值。

动作直接用每块独立的均匀时间 $\tau_k$，在该块 6 个 token 上复用，按 float32 插值。训练时文本和本体状态各有默认 0.1 的丢弃概率，文本换成空指令的编码，本体条件整窗置零。设两路速度均方误差为 $L_V,L_A$，序列负载均衡项为 $L_B$，默认[目标函数](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/objective.py#L431)为

$$
L=L_V+\widetilde L_A+10^{-4}L_B,\qquad
\widetilde L_A=
\begin{cases}
L_A,& L_A\text{ 有限且 }L_A\le5,\\
0,&\text{其他情况}.
\end{cases}
$$

阈值作用于整窗的动作项。若某窗 $L_A=5.2$，`loss_action` 仍记录 5.2，`action_dropped=1`，这一窗的视频和负载均衡项继续训练。排查动作指标与总损失走势不一致时，要同时看这两个字段。

### 视频骨干的专家如何分配 token

[MoE 前馈层](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L787)有一个共享专家和若干可路由专家。先算 $s_e=\operatorname{sigmoid}(w_e^\top x)$，用 $s_e+b_e$ 选出集合 $I$，再用原始分数确定比例：

$$
y=E_{\rm shared}(x)+\lambda\sum_{e\in I}
\frac{s_e}{\sum_{i\in I}s_i}E_e(x).
$$

偏置 $b_e$ 影响入选资格。若原分数为 $(0.8,0.6,0.5)$，只选两位，给第三位加 0.2 会让第 1、3 位入选；最终比例是 $0.8:0.5$。训练有两种平衡手段：

1. [序列均衡项](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/moe.py#L55)按专家数乘以选中频率和平均归一化概率的内积，梯度走概率。默认开启偏置更新时，均衡项用无偏置的选择结果。
2. [真正完成一次优化器更新后](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L289)，`PraxisPolicy.update` 汇总实际路由次数。全参数训练将低于目标的专家偏置加 0.001，高于目标的减 0.001，目标是总 token 数乘每次选中数再除以专家数。见[跨进程汇总和更新](../../../lerobot/src/lerobot/policies/praxis/praxis_core/train/moe.py#L143)。[PEFT 路径](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L985)保持基础模型路由偏置固定，因为适配器只保存选定参数。

## 两步推理：省的是哪几次前向

文本也可复用。[文本编码器](../../../lerobot/src/lerobot/policies/praxis/praxis_core/text_encoder.py#L202)将指令在右侧补齐到指定倍数，默认 32，按掩码恢复每条指令的真实长度。默认读取 `hidden_states[-3]`，按有效前缀取回 `[1,S,2048]`。[缓存](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L417)分别用原文和未补齐的词元序列做键，每张表至多 256 项。命中直接返回；满时删去最早插入的项。重复命中不会刷新条目的插入次序。

设保留了 $d$ 块真实历史。`sample_window_joint` 创建 $K'=d+1$ 块带噪目标，另给 $d$ 块干净视频。即使只执行最后一块，积分也覆盖全部 $K'$ 块。[初始噪声](../../../lerobot/src/lerobot/policies/praxis/praxis_core/model.py#L249)的视频形状为 `[1,192,6K',7,26]`，动作为 `[6K',40]`，每个模态使用独立种子。默认 $d=1$ 时是 12 个带噪潜在帧、6 个干净潜在帧和两行边界状态。所有块在一次积分中共用当前时间，与训练时逐块抽时间的方式不同。

以 DROID 的 `num_steps=2, t_shift=12.5, cfg_video_scale=4, cfg_scale=1` 为例。[时间网格](../../../lerobot/src/lerobot/policies/praxis/praxis_core/sampler.py#L133)将 $1,0.5,0$ 偏移为 $1,25/27,0$。每步都按 $x\leftarrow x+(t_{\rm next}-t)x'_\theta$ 更新。只返回动作时，[采样循环](../../../lerobot/src/lerobot/policies/praxis/praxis_core/model.py#L306)执行：

| 积分步 | 任务文本分支 | 空文本分支 | 更新 |
|---|---|---|---|
| $1\to25/27$ | 编码器、视频解码器、动作专家 | 编码器、视频解码器 | 视频用 $v_\varnothing+4(v_c-v_\varnothing)$，动作直接用条件速度 |
| $25/27\to0$ | 编码器、动作专家 | 省略 | 只更新动作，取最后 6 个 token |

合计 3 次编码器、2 次视频解码器、2 次动作专家。第二步编码器接收第一步更新过的视频，所以复用第一步特征会改变动作速度。若打开 `return_prediction`，末步还需计算视频速度和视频引导，最后再用 VAE 把潜变量解成像素。这里有两个不同的解码器：[骨干的解码器预测速度](../../../lerobot/src/lerobot/policies/praxis/praxis_core/backbone.py#L796)，[VAE 解码器产生相机画面](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1466)。

还可以沿最初的依赖关系换一种计算顺序。单环境保留历史、启用 `precompute_context` 且 [CUDA 上的融合 VAE 支持流式编码](../../../lerobot/src/lerobot/policies/praxis/praxis_core/vae.py#L814)时，策略在[执行队列中的动作时逐帧编码](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1332)，剩最后一条命令时提交视频计算。[`plan_window_joint`](../../../lerobot/src/lerobot/policies/praxis/praxis_core/model.py#L379)为每一步分别保存特征；拿到最新位姿后，[`finish_window_joint`](../../../lerobot/src/lerobot/policies/praxis/praxis_core/model.py#L450)按原时间表逐步算动作。若锚帧、文本、种子、采样设置或视频输出要求不匹配，[重新联合采样](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1442)。可提前算的是整条视频轨迹上的多份特征。

## 从模型输出到下一次调用

[单臂解码](../../../lerobot/src/lerobot/policies/praxis/praxis_core/single_arm.py#L457)展开动作，按选定维度裁剪并反归一化，夹爪限制到 `[0,1]`。旋转的两列经 Gram–Schmidt 正交化后，以叉积补第三列。再算 $p^\ast=p_{\rm rel}+p_k,\ R^\ast=R_{\rm rel}R_k$。策略返回 `[xyz, 行优先的旋转矩阵九项, 夹爪]`，每臂 13 维；[命令处理器](../../../lerobot/src/lerobot/policies/praxis/processor_praxis.py#L499)最后把它还原为 DROID 的 7 维绝对目标。

`select_action` 与 `predict_action_chunk` 的区别在此显现：

- [逐步调用](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1123)给每个环境建独立队列。首次发 21 条真实命令，此后每步仍记录观测。下次决策时，[会话取当前观测之前的 21 帧](../../../lerobot/src/lerobot/policies/praxis/praxis_core/single_arm.py#L368)作为已执行片段，当前位姿作为新块参照。正常后续块有 24 步，覆盖 1.6 秒。
- [整块调用](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1086)把首块最后一行重复 3 次，始终返回 `[B,24,13]` 的单臂命令。下一次应按时间顺序提供图像和状态栈；[收帧入口](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1259)按上次实际行数截掉重复命令对应的额外反馈。只回传一帧而历史不足时，[会话重新从深度 0 开始](../../../lerobot/src/lerobot/policies/praxis/praxis_core/single_arm.py#L645)。

`max_context_chunks=1` 时历史最多 21 个原始帧；再追加 24 帧，就从最早端丢弃 24 帧，以保留片段的新首帧作为锚。`max_context_chunks=3` 才保留 $21+24+24=69$ 帧。见[连续历史的裁剪和重编码](../../../lerobot/src/lerobot/policies/praxis/praxis_core/robot_io.py#L347)。将 `n_action_steps` 缩到 12 会触发[无历史模式](../../../lerobot/src/lerobot/policies/praxis/praxis_core/single_arm.py#L602)，每次都按首块解码再截取前 12 步。需要兼顾短执行前缀和长程记忆时，这个取舍比单看模型的窗口上限更重要。

## 论文配方与本地边界

逐层复现时还要核对专家排序、广播梯度、VAE 融合卷积和路由偏置的精度。具体推导见 [[algorithms/methods/numerics|Praxis 算子与数值路径]]。

[Runway 技术报告](https://runway.com/research/praxis-1-video-pretraining-to-robot-control)与[论文](https://arxiv.org/abs/2612.04352)覆盖视频预训练、转为分块因果模型、联合训练和机器人微调。论文讨论了 Muon 与 AdamW 的参数分组以及实时执行方案。本地提供单臂窗口微调，默认使用[带随机舍入的 Praxis AdamW](../../../lerobot/src/lerobot/optim/optimizers.py#L240)。这里的预计算依赖逐帧回传与跨调用会话，部署时可先查[分块接口的状态声明](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L868)，再对照 [[algorithms/methods/rtc|实时分块的执行条件]]。

推理还有两套机器人映射。[YAM 双臂](../../../lerobot/src/lerobot/policies/praxis/praxis_core/bimanual.py#L403)按左右臂各自的起点构造 20 维内部动作，命令从 26 维还原到 14 维；[SO-101](../../../lerobot/src/lerobot/policies/praxis/praxis_core/so101.py#L216)把五个关节角从度转为弧度，夹爪由标定端点映射为闭合度，恢复后直接输出 6 个关节目标。[发布配方](../../../lerobot/docs/source/praxis.mdx#L158)中 YAM 用两步、均匀时间网格、无文本引导；SO-101 用四步和视频引导。`_training_windows` 目前只接收 `single_arm`；[基础权重还需要先初始化动作头](../../../lerobot/src/lerobot/policies/praxis/configuration_praxis.py#L300)。选择权重时，应先确定控制端接受的是末端位姿还是关节目标，再匹配相机布局、时间窗口和采样参数。
