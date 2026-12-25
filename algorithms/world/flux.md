# FLUX.3 Action：视频与动作的联合流匹配

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/world/lingbot_va|下一章：LingBot-VA]]

FLUX.3 Action（[Black Forest Labs 技术报告](https://bfl.ai/models/flux-3-action)）是一种视频动作模型，以相机图像、实测状态和任务指令为条件，通过流匹配联合生成未来视频的潜变量与动作块。推理时，策略只返回动作，但每一步去噪都保留视频与动作 token 之间的双向注意力。LeRobot 0.7.2 的策略入口为 `Flux3Policy`，默认采用 `history + delta`，由配对处理器将预测的关节增量累加到上一条命令上。

## 1. 输入输出与数据契约

记批大小为 $B$，机器人状态与动作的维度均为 $D$。策略根据最近 $H$ 步观测预测连续 $K$ 步动作，在线执行其中的前 $R$ 步后重新规划，要求 $1\le R\le K$。历史窗口中的图像可以稀疏采样，实测状态则逐步保留。下表对比 `Flux3Config` 的默认值与 SO-101 检查点保存的配置（[flux3.mdx#L75](../../../lerobot/docs/source/flux3.mdx#L75)）。

| 参数 | 含义 | 类默认值 | SO-101 检查点 |
|---|---|---:|---:|
| `n_obs_steps` | 观测历史长度 $H$ | 1 | 8 |
| `history_snapshots` | 独立编码的视觉快照数 | 1 | 2 |
| `condition_on_past_actions` | 将历史命令作为模型输入 | `False` | `True` |
| `chunk_size` | 动作预测长度 $K$ | 32 | 42 |
| `n_action_steps` | 每次规划后的执行步数 $R$ | 32 | 32 |
| `fps` | 控制频率 $f$ | 30 Hz | 30 Hz |
| `delta_absolute_dims` | 在差分模式下保留绝对值的通道 | `[]` | `[-1]`（夹爪） |

### 1.1 观测窗口与命令差分

以当前决策时刻为 0，记 $u_j$ 为时刻 $j$ 下发的绝对命令。首步关节增量描述从上一条命令 $u_{-1}$ 到当前命令 $u_0$ 的变化，第一张未来图像则记录时刻 1 的观测。因此，命令窗口的起点和终点均比图像窗口早一步。以 SO-101 的 $H=8,K=42,D=6$ 为例，训练时各字段的时间索引如下（[configuration_flux3.py#L381](../../../lerobot/src/lerobot/policies/flux3/configuration_flux3.py#L381)）：

| 数据 | 时间索引（含两端） | 读取量 | 条件与监督目标 |
|---|---|---|---|
| 图像 | $1-H,\ldots,K$ | 每路 50 张 | 取历史 8 帧的首尾作为快照，另将未来 42 帧编码为一段视频 |
| 实测状态 | $1-H,\ldots,0$ | 8 行 | 保留全部 8 行状态作为条件 |
| 绝对命令 $u$ | $-H,\ldots,K-1$ | 50 行 | 前 8 行用于构造历史条件，后 42 行与各自的前一条命令配对构造目标 |

在 `action_representation=delta` 模式下，关节增量由相邻命令的差给出，实测状态单独作为观测条件。对于 SO-101，前五个通道表示关节增量，最后一个通道直接表示夹爪的目标开度。记 $d$ 为通道索引，$y_{j,d}$ 为归一化前的动作分量，则

$$
y_{j,d}=
\begin{cases}
u_{j,d},&d\in\texttt{delta\_absolute\_dims},\\
u_{j,d}-u_{j-1,d},&\text{其余通道}.
\end{cases}
$$

完整窗口中的 50 条命令经相邻配对、变换和归一化后得到 49 行。前 7 行对应历史命令，从索引 $H-1$（本例为 7）开始截取，恰好留下 $y_0,\ldots,y_{41}$ 对应的 42 步目标。若先截取未来段再差分，就会丢失计算首步增量所需的 $u_{-1}$。当 `action_representation=absolute` 时，所有通道均取每对命令的后一项（[processor_flux3.py#L434](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L434)）。

构造历史条件时，前 8 条命令 $u_{-8},\ldots,u_{-1}$ 只能产生 7 行变换结果。历史预处理器通过 `_past` 在序列开头补一行**归一化空间中的零向量**，使这 8 行能与实测状态逐行拼接。即使 $H=1$ 且关闭历史命令条件，首步增量的计算与还原仍需上一条命令作为参照（[processor_flux3.py#L349](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L349)）。

> [!NOTE] 命令增量参考点与归一化零填充
> 关节增量取相邻命令差 $u_j-u_{j-1}$ 而非相对实测状态的差，可避免伺服跟踪滞后或稳态误差混入动作目标；在线部署时也必须由后处理器持续维护上一条下发命令 `last_command` 作累加基准（见第 4.3 节）。历史命令首位补的是归一化空间的零向量：由第 1.2 节公式，这对应分位数中点 $(l+h)/2$，仅当分位数关于零对称时才等于物理零。

### 1.2 状态与动作的分位数归一化

实测状态和动作分别按通道统计分位数。对每个通道，取第 1 和第 99 百分位数 $l=q_{01}$、$h=q_{99}$，令 $s=h-l$；当 $s\le10^{-6}$ 时取 $s=1$。默认裁剪阈值 `normalization_clip` 为 6。省略时间与通道下标，归一化动作 $z$ 和预测值 $\hat z$ 对应的物理量 $\hat y$ 分别为（[processor_flux3.py#L276](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L276)）：

$$
z=\operatorname{clip}\left(2\frac{y-l}{s}-1,-6,6\right),\qquad
\hat y=l+\frac{s}{2}(\hat z+1).
$$

> [!WARNING] 命令增量与绝对关节角的统计量
> 命令差的分位数为 $[-4^\circ,4^\circ]$ 时，增量 $2^\circ$ 对应 $z=0.5$。若误用绝对关节角的分位数 $[-90^\circ,90^\circ]$，同一输出会还原为 $45^\circ$。动作与状态分位数须从已保存的处理器加载或用 `normalization_stats` 显式指定，通用归一化映射须设为 `IDENTITY`（[processor_flux3.py#L105](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L105)，另见 [[algorithms/training/normalization|分位数归一化]]）。

## 2. 模型结构与信息流

### 2.1 视频编码与时间坐标

扩散 Transformer（DiT）保留基础模型的视频目标流与视频条件流，并为具体机器人增加动作目标流与动作条件流。四条内容流与任务文本共同参与速度预测。各条流的张量形状和时间坐标由 `packer` 决定，默认按照 `conditioning` 选择 `frame` 或 `history` 两种编码方式之一（[modeling_flux3.py#L167](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L167)）。

视频变分自编码器（VAE）将连续 $n$ 帧压缩为 $\ell(n)=1+\lfloor(n-1)/4\rfloor$ 个潜在帧。当前帧与未来帧是否一起编码，决定了预测序列的长度与起始时间。记视频位置编码频率为 $f_v$（`video_position_fps`，默认 24 Hz，设为空时采用控制频率 $f$），动作步号为 $j=0,\ldots,K-1$（[video_vae.py#L965](../../../lerobot/src/lerobot/policies/flux3/f3/video_vae.py#L965)，[packing.py#L603](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L603)）。

| 编码规则 | `frame` | `history` |
|---|---|---|
| 训练视频 | 当前帧和未来帧一起编码，取首个潜在帧作条件。短片在末尾补黑至 45 帧，编码后裁去多余潜变量（[packing.py#L571](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L571)） | 从 $H$ 帧中均匀选取快照，逐张独立编码；未来 $K$ 帧单独组成一段视频，由 `encode_task` 编码（[packing.py#L444](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L444)） |
| 预测潜在帧数 | $\ell(K+1)-1$ | $\ell(K)$ |
| 视频目标的起始时间 | $4/f_v$ | $4\ell(H)/f_v$ |
| 动作条件 | 当前一行状态，乘以 `action_scale` | $H$ 行状态；若启用历史命令，按 `[历史命令, 状态]` 拼接为 $2D$ 维。条件不乘 `action_scale` |
| 状态时间 | 0 | 从 $(1-H)/f$ 到 0 |
| 动作目标时间 | $(j+1)/f$ | $j/f$ |

在 `history` 模式下，视频从历史窗口起点计时，动作从当前决策时刻计时。将秒数乘 100 后向下取整即得时间编号。单张快照取最新帧；从 8 帧中取两张时选索引 0 和 7。取 $f_v=24$ Hz、$f=30$ Hz，两张快照的编号为 0、29。因 $\ell(8)=2$，首个未来潜在帧的编号为 $\lfloor100\times8/24\rfloor=33$，前三步动作的编号为 0、3、6（[positional.py#L157](../../../lerobot/src/lerobot/policies/flux3/f3/positional.py#L157)）。

> [!NOTE] 稀疏视觉快照与两路不重合的时间坐标
> 8 步历史仅取首尾 2 张快照并独立编码，既避免跨帧压缩将首尾画面混叠，又把视觉条件限制在 $2\times128=256$ 个 token，逐步运动细节交由 8 个状态与命令 token 承载。两路时间编号按各自频率与原点计算：索引 7 快照按 $f_v=24$ Hz 得 $\lfloor100\times7/24\rfloor=29$（按 30 Hz 为 23），同一时刻的状态与首步动作编号为 0，依赖固定配置下的相对偏移。

每个 token 都有四维坐标 $(t,h,w,l)$。视频用前三轴表示时间编号、空间行号和列号，文本用第四轴表示词序。动作沿用 `prc_audio` 的一维时序格式：历史条件坐标为 $(t,0,0,-1)$，目标坐标为 $(t,0,0,0)$。末行状态与首步动作虽然同在 $t=0$，模型仍可通过第四轴和各自的输入投影加以区分（[positional.py#L38](../../../lerobot/src/lerobot/policies/flux3/f3/positional.py#L38)）。

> [!NOTE] 编码方式与时间原点
> `history` 独立编码未来视频，要求 $K\ge17$。切换到 `frame` 时须设置 `n_obs_steps=1`、`action_representation=absolute`，清空 `delta_absolute_dims` 并关闭历史命令条件。推理时应沿用训练时各条流的时间原点；将视频和动作的首个目标强行对齐会改变两者在注意力中的相对位置（[configuration_flux3.py#L204](../../../lerobot/src/lerobot/policies/flux3/configuration_flux3.py#L204)）。

### 2.2 多视角画布与五条输入序列

多路相机在同一时刻的图像先拼成一张画布，再由视频 VAE 编码。相机顺序由 `camera_keys` 指定；若未指定，则按特征名排序，DROID 布局还会将腕部相机移至首位。沿用 $H=8,K=42,D=6$ 的示例，两路图像左右并排组成 `256×512` 的画布，每个潜在帧对应 `8×16` 的空间网格，每格产生一个 96 维 token（[packing.py#L137](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L137)）。

冻结的 Qwen3-VL-4B 文本编码器默认提取第 4、8、…、32 层的隐藏状态，沿通道拼接为 $8\times2560$ 维向量。文本编码器内部使用填充掩码，后续联合 Transformer 在同一批次内处理等长序列。取文本固定长度为 320，未来视频含 $\ell(42)=11$ 个潜在帧，五条序列的形状如下（[text_encoder.py#L53](../../../lerobot/src/lerobot/policies/flux3/f3/text_encoder.py#L53)，[text_encoder.py#L128](../../../lerobot/src/lerobot/policies/flux3/f3/text_encoder.py#L128)）：

| 输入流 | 投影前形状 | 每个样本的 token 数 |
|---|---|---:|
| 未来视频 `x_video` | `[B, 11×8×16, 96]` | 1408 |
| 两张快照 `x_video_cond` | `[B, 2×8×16, 96]` | 256 |
| 未来动作 `x_action` | `[B, 42, 6]` | 42 |
| 历史命令与状态 `x_action_cond` | `[B, 8, 12]` | 8 |
| 任务指令 `ctx` | `[B, 320, 20480]` | 320 |
| 合计 | — | 2034 |

> [!NOTE] 通用网格与 DROID 的补边方式
> `grid` 按行排列 $V$ 个视角，取 $c=\lceil\sqrt V\rceil$ 列、$r=\lceil V/c\rceil$ 行。每格的高、宽分别由画布高、宽除以行、列数后向下取整。三视角在 `2×2` 网格中空出右下格，尺寸不能整除时底部或右侧还会留下窄边。这些区域的像素值为 0，映射到模型值域后为 −1。DROID 则在固定拼图的右侧和底部做反射补边（[utils.py#L52](../../../lerobot/src/lerobot/policies/flux3/utils.py#L52)，[packing.py#L177](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L177)）。

### 2.3 分流编码与联合注意力

各条输入流先通过独立的线性投影映射到同一隐藏维度。DiT 默认的隐藏维度为 3072，共有 24 个注意力头，每头 128 维，四轴 RoPE 各占 32 维。检查点可通过 `dit_config` 覆盖这些结构参数。去噪时间按 token 嵌入，生成调制所需的平移量、缩放量和残差门控系数（[transformer.py#L64](../../../lerobot/src/lerobot/policies/flux3/f3/transformer.py#L64)）。

| 阶段 | 默认结构与信息流 |
|---|---|
| 分流编码 | 前 5 层 `ModeBlock` 分别处理各条内容流与文本，动作 token 只能读取本流信息。随后沿序列维拼接参与计算的内容流（[transformer.py#L657](../../../lerobot/src/lerobot/policies/flux3/f3/transformer.py#L657)） |
| 联合注意力 | 28 层 `SingleStreamBlock` 逐层拼接调制后的文本与内容，共享 Q、K、V 投影，对 Q、K 归一化并施加四轴 RoPE。注意力与前馈分支的输出相加后拆回文本和内容，分别做门控残差更新（[transformer.py#L361](../../../lerobot/src/lerobot/policies/flux3/f3/transformer.py#L361)） |
| 输出投影 | 按原序列长度拆分内容流，各自投影回原通道数。训练损失与推理积分器只使用未来视频和未来动作的速度预测（[transformer.py#L687](../../../lerobot/src/lerobot/policies/flux3/f3/transformer.py#L687)） |

联合注意力没有因果掩码，因而首步动作就能读取整段带噪视频，视频也能根据整段动作更新。训练时，未来视频来自加噪后的真实视频潜变量；推理时，它来自与动作同步去噪的视频样本。尽管历史快照和状态等条件张量在积分期间保持固定，其隐藏表示仍会在每次速度求值时随带噪目标重新计算。

> [!NOTE] 视频 token 占比与推理期不可裁剪性
> 在 SO-101 示例中，未来视频与历史快照共占 $1664/2034\approx81.8\%$ 的序列长度，动作相关 token 仅占 $50/2034\approx2.5\%$。推理虽只返回动作，但 28 层 `SingleStreamBlock` 采用全双向注意力，删去 1408 个未来视频 token 会直接改变动作上下文；同样因无因果掩码，快照、状态与文本条件的隐藏状态每步均会变化，无法静态缓存。

## 3. 训练目标与损失细节

### 3.1 两种模态的流时间与速度目标

物理时间坐标表示视频帧与动作的先后关系，流时间则表示加噪时的插值比例。训练时默认先为每条样本抽取动作流时间 $t_A$，再独立抽取视频流时间 $t_V$。在采样公式中，$u$ 服从区间 $(0,1)$ 上的均匀分布，$z$ 服从标准正态分布，$S_a(t)=at/(1+(a-1)t)$ 为时间偏移函数。两种流时间分别为（[modeling_flux3.py#L478](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L478)）：

$$
t_A=S_{42}\big(\operatorname{sigmoid}(0.75\operatorname{logit}u)\big),\qquad
t_V=\operatorname{sigmoid}(1.08+z).
$$

例如，取 $u=0.5,z=0$，得到 $t_A\approx0.977,t_V\approx0.746$。同一模态内的所有目标 token 共享一个流时间，因此这条样本中整段动作的噪声比例均高于视频。关闭 `separate_timesteps` 后，两种模态共用 $t_A$，此例中视频的噪声比例也随之升至约 0.977。

> [!NOTE] 动作与视频采用不同流时间分布的原因
> 经 $S_{42}$ 偏移后，动作流时间 $t_A$ 高度集中于高噪声端：中位数约 $0.977$，约 $88.6\%$ 满足 $t_A>0.9$；视频 $t_V$ 中位数约 $0.746$，仅 $13.2\%$ 超过 $0.9$。低维平滑动作在中等噪声下易于插值恢复，须强化高噪声区训练以迫使模型依据视觉条件规划轨迹；两路独立采样还可覆盖非同步噪声组合，避免单向捷径依赖。

对于任一模态，记干净目标为 $x_0$。视频的目标是未来帧的潜变量，动作的目标是归一化动作乘以 `action_scale`（默认为 2，放大动作信号幅度以匹配高噪声区 $t_A$ 下的信噪比）。给定标准高斯噪声 $\epsilon$，两种模态分别按 $x_t=(1-t)x_0+t\epsilon$ 构造带噪样本。对流时间求导得到目标速度 $\epsilon-x_0$，网络据此学习从数据端指向噪声端的速度场。

> [!NOTE] 流时间的舍入与条件噪声
> 加噪前，流时间先舍入到相应输入张量的精度，网络接收同一个舍入值，以使时间嵌入与实际噪声比例一致。训练时，视频条件另用一个随机流时间加噪，默认上限 `conditioning_noise_max` 为 0.2；动作条件始终保持干净。推理时两种条件的流时间均为零（[packing.py#L364](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L364)）。

### 3.2 损失归约与模态权重

视频每个潜在帧包含多个空间 token，而动作每个时间步只有一个 token。为区分序列长度与显式权重的作用，先对每个目标 token 的速度误差沿通道求均方，再记视频与动作各自的平均误差为 $\bar e_V,\bar e_A$，目标序列长度为 $N_V,N_A$，损失权重为 $w_V,w_A$。`flow_loss` 提供两种归约方式（[packing.py#L395](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L395)）：

$$
L_{\rm modalities}=w_V\bar e_V+w_A\bar e_A,\qquad
L_{\rm joint}=\frac{w_VN_V\bar e_V+w_AN_A\bar e_A}{N_V+N_A}.
$$

按模态归约（`modalities`，默认）时，动作与视频平均误差的系数比为 $w_A/w_V$；按全部目标 token 联合归约（`joint_tokens`）时，该比值为 $w_AN_A/(w_VN_V)$。因此，若增大画布使视频 token 数增加，而动作长度与权重不变，联合归约会降低动作误差的相对权重。

以 DROID 为例，三台 `360×640` 相机的图像拼成 `540×640` 的有效画面，空间尺寸各除以 32 后向上取整，得到 `17×20` 的潜在网格。32 步预测对应 8 个未来潜在帧，因此 $N_V=2720,N_A=32$。下表比较同一组误差在不同归约规则下的系数比：

| 归约方式 | 视频与动作权重 | 动作与视频平均误差的系数比 |
|---|---|---:|
| `joint_tokens`（DROID 示例） | $w_V=1,w_A=50$ | $1600/2720\approx0.588$ |
| `modalities`（类默认值） | $1:0.5$ | $0.5$ |
| `modalities`（沿用联合归约的权重） | $1:50$ | $50$，为第一行的 85 倍 |

> [!NOTE] 两种归约分母对分辨率与块长的敏感性
> 表中 85 倍偏差即 DROID 的目标 token 比 $N_V/N_A=2720/32=85$。`joint_tokens` 共用分母 $N_V+N_A$，须将 $w_A$ 调至与 $N_V/N_A$ 同量级才能避免动作梯度被稀释；切换画布或块长（如 SO-101 为 $1408/42\approx33.5$，相差约 2.5 倍）时，有效梯度比随之漂移。`modalities` 分模态平均，使 $w_A/w_V$ 与视频尺寸解耦。

计算 $\bar e_A$ 时还可对各通道的平方误差加权。SO-101 的 `action_channel_weights` 为 `[1,1,1,1,1,2]`，逐项平方并除以平方值的均值后，前五维的系数各为 $2/3$，末维为 $8/3$。当各维误差相同时，夹爪对动作损失的贡献是单个关节的 4 倍。日志中的 `action_mse` 仍按原始通道等权平均（[flux3.mdx#L176](../../../lerobot/docs/source/flux3.mdx#L176)）。

> [!WARNING] 越界窗口与零损失
> 训练时，若 `pad.time.*` 掩码表明样本中有任一时间步越界，整条样本都会被排除。其余样本按编码后的文本长度分组计算损失，再按各组占全部有效样本的比例加权平均。若整批窗口均越界，返回的损失和两项均方误差都为 0，此时可从日志中的 `n_valid_windows=0` 确认原因（[modeling_flux3.py#L437](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L437)）。

## 4. 推理与闭环执行

### 4.1 联合采样与分模态引导

推理从视频与动作的两组高斯噪声出发，在同一时间网格上同时向数据端积分。整块预测接口 `predict_action_chunk` 逐样本组装条件，内部的 `_sample` 每次以 `inference_seed` 新建随机数生成器，依次采样视频和动作噪声。形状与种子相同时，初始噪声也相同。显式传入的动作噪声形状为 `[B, D, K]`，输出动作块的形状为 `[B, K, D]`（[modeling_flux3.py#L610](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L610)）。

对于视频或动作模态 $m$，记空文本与任务文本 $c$ 对应的预测速度分别为 $v_{m,\varnothing}$ 和 $v_{m,c}$。两次前向使用相同的带噪样本与观测条件，仅替换文本。给定引导系数 $g_m$，积分使用的速度为 $v_m=v_{m,\varnothing}+g_m(v_{m,c}-v_{m,\varnothing})$（[sampling.py#L43](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L43)）。

| 引导配置 | 视频 `guidance_scale` | 动作 `guidance_scale_action` | 4 步采样的 DiT 前向次数 |
|---|---:|---:|---:|
| 类默认值 | 4 | 1 | 8 |
| SO-101 检查点 | 3 | 3 | 8 |
| 仅使用任务文本 | 1 | 1 | 4 |

只有两种引导系数均为 1 时，每次速度求值才只需一次条件前向。默认配置下，动作速度直接取任务文本对应的预测值，视频速度则会随视频引导系数变化。由于下一步的动作 token 可以读取更新后的视频，调节视频引导仍会改变后续的动作预测（[configuration_flux3.py#L152](../../../lerobot/src/lerobot/policies/flux3/configuration_flux3.py#L152)）。

> [!NOTE] 分模态引导的前向开销与固定推理种子
> 默认配置下即使 `guidance_scale_action=1`，因视频仍需无条件速度 $v_{V,\varnothing}$，联合 DiT 每步仍须执行两次前向，4 步共 8 次；只有两路引导系数均为 1 才能减半为 4 次。此外，`_sample` 每次调用都用固定 `inference_seed` 重置随机数生成器以确保复现；若需对同一观测采样多条候选轨迹，须显式更换种子或传入外部动作噪声。

### 4.2 二阶 UniPC 的时间网格与预测校正

默认采样器 `cosmos_unipc` 执行 4 步积分，`sampler_shift` 为 5。时间网格先从 0.999 到 0 均匀划分，再应用有理变换 $S_5$。积分器保留浮点噪声水平 $\sigma$；传给模型的时间则先将 $\sigma$ 乘以 1000，截断为整数刻度，再在模型入口除以 1000（[sampling.py#L86](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L86)，[modeling_flux3.py#L565](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L565)）。

| 步号 | 积分器噪声水平 $\sigma$（约值） | 输入模型的流时间 | 本轮校正阶数 | 下一步预测阶数 |
|---|---:|---:|---:|---:|
| 0 | 0.999800 | 0.999 | 无 | 1 |
| 1 | 0.937265 | 0.937 | 1 | 2 |
| 2 | 0.833055 | 0.833 | 2 | 2 |
| 3 | 0.624687 | 0.624 | 2 | 1 |
| 终点 | 0 | 无调用 | — | — |

> [!NOTE] UniPC 与 Euler 的时间网格
> 偏移使求值点集中在高噪声区，最后一个区间的跨度约为 0.625。Euler 从 1 出发，直接将偏移后的浮点时间传给模型。因此，即使两种采样器的积分步数相同，比较结果也同时反映了求解方法、起始噪声水平和模型时间精度的差异（[sampling.py#L69](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L69)）。

以下用下标 $i$ 表示从噪声端开始的积分步号。对任一模态，记本轮进入网络的样本为 $x_i$，引导后的预测速度为 $v_i$。用积分器的浮点噪声水平 $\sigma_i$ 沿预测速度反向外推，得到干净端估计 $D_i=x_i-\sigma_i v_i$。以信号与噪声系数之比的对数 $\lambda_i$ 度量步长，定义

$$
\alpha_i=1-\sigma_i,\quad
\lambda_i=\log\alpha_i-\log\sigma_i,\quad
h=\lambda_{i+1}-\lambda_i,\quad b=e^{-h}-1.
$$

每一轮先用新得到的 $D_i$ 校正上一个区间的终点，再从校正后的样本出发预测下一点。首轮没有已完成的区间，直接从初始噪声出发。将校正后的值写回 $x_i$，保留本轮已算出的 $D_i$，则从当前状态到下一点的基础预测为

$$
P_{i+1}=\frac{\sigma_{i+1}}{\sigma_i}x_i-\alpha_{i+1}bD_i.
$$

由 $\lambda_i$ 的定义可得 $-\alpha_{i+1}b=1-\sigma_{i+1}/\sigma_i$。首步将 $D_i$ 代入基础预测，结果为 $x_i+(\sigma_{i+1}-\sigma_i)v_i$，与相同网格上的 Euler 更新一致。中间两步已有历史估计，令 $r=(\lambda_{i-1}-\lambda_i)/h$，利用归一化差商得到二阶预测（[sampling.py#L196](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L196)）：

$$
x_{i+1}^{\mathrm{pred}}=P_{i+1}
-\alpha_{i+1}b\,\frac{D_{i-1}-D_i}{2r}.
$$

下一轮在预测点求得新的干净端估计后，上一区间两端的估计均已知。一阶校正取两端估计之差的一半；二阶校正还利用更早的差商。两项系数由二元线性方程组确定，系数矩阵的两行分别为 `[1,1]`、`[r,1]`，右端由该区间步长对应的指数项给出。校正与下一次预测共用本轮速度求值（[sampling.py#L163](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L163)，[sampling.py#L100](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L100)）。

> [!NOTE] 历史估计与末步降阶
> 求解器保存的是校正前计算的 $D_i$。从第二轮起，预测公式中的 $x_i$ 已经校正，$D_i$ 仍来自校正前的预测点。最后只剩一个区间时，预测降为一阶。终点 $\sigma=0$ 对应 $\lambda$ 趋于正无穷，基础预测的第一项消失，第二项恰好保留末次 $D_i$，因而无需在终点额外调用网络（[sampling.py#L189](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L189)）。

视频与动作在同一个字典中分别保存积分历史，每次速度求值时通过联合注意力交换信息。相比之下，[[algorithms/world/cosmos|Cosmos 3]] 为两种模态分别创建调度器。FLUX.3 Action 的求解器状态保持 `float32`，仅在进入网络时转换为模型精度。积分结束后，策略取出动作并除以 `action_scale`，得到归一化动作块（[modeling_flux3.py#L543](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L543)，[modeling_flux3.py#L587](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L587)）。

### 4.3 动作队列与逐步命令还原

单步接口 `select_action` 仅在动作队列为空时预测整块动作，并将前 $R$ 步归一化动作依次入队。SO-101 每次预测 42 步，执行前 32 步，在 30 Hz 下的重规划间隔为 $32/30\approx1.07$ 秒。余下 10 步参与联合预测，在截取执行序列时丢弃（[modeling_flux3.py#L646](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L646)）。

动作队列决定何时重新规划，历史预处理器则在每个控制周期更新图像、实测状态和绝对命令，并将最近一条命令设为反变换的参照 `output_anchor`。连接预处理与后处理时，系统检查观测历史、动作目标和动作输出三份处理器的通道、窗口与分位数配置，使后处理器引用同一个历史对象（[processor_flux3.py#L354](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L354)，[processor_flux3.py#L478](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L478)）。

```text
每个控制周期（history + delta）：
    若为首个周期：
        last_command ← 首次实测状态
        重复首个观测和 last_command，填满 H 步历史
    否则：
        将当前观测和 last_command 追加到历史窗口
    output_anchor ← 历史窗口中的最后一条绝对命令
    若动作队列为空：
        依据当前历史与任务指令预测 K 步归一化动作，将前 R 步入队
    取出队首动作 [B, D]，逐通道反归一化
    增量通道 ← output_anchor 的对应分量 + 预测增量
    绝对通道 ← 预测绝对值
    last_command ← 合并各通道得到的绝对命令
    下发 last_command
```

以单个关节为例，设上一条命令为 $30^\circ$，当前实测值为 $28^\circ$，两步预测增量为 $+2^\circ,-1^\circ$。逐步累加后应依次下发 $32^\circ,31^\circ$。若误用实测值作参照，首步就会得到 $30^\circ$；若首步正确，但第二步因队列非空而跳过预处理，`output_anchor` 仍为 $30^\circ$，第二步就会误发 $29^\circ$。

> [!WARNING] 整块还原与回合重置
> 整块 `[B, K, D]` 按时间累加也得到 $32^\circ,31^\circ$，但仅单步输入 `[B, D]` 更新 `last_command`。离线回放多步历史时，用 `observation.command_history` 提供前序命令。接管或换回合时须重置策略和配对处理器；仅调用策略的 `reset()` 会保留旧命令（[processor_flux3.py#L455](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L455)，[modeling_flux3.py#L240](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L240)）。

## 5. 实现细节、局限与实验对照

### 5.1 主干预训练与机器人适配

技术报告图 5–7 分别给出视频与动作的去噪误差曲线，用于分析动作尺度、训练流时间分布与时间偏移的影响。主干预训练采用 [Self-Flow（Chefer 等）](https://arxiv.org/abs/2603.06507)：学生网络接收按掩码混合两种噪声水平的 token，在学习去噪的同时重建 EMA 教师网络从较干净输入中提取的特征。LeRobot 的策略微调则直接监督未来视频和动作的速度。

适配另一种机械臂时，共享的动作处理层与调制参数可以复用，动作输入与输出投影的形状则随动作维度变化。即使机器人与相机保持不变，启用 `condition_on_past_actions` 也会使条件头的输入维度从 $D$ 增至 $2D$，需要相应调整权重。默认 LoRA 方案在注意力与前馈投影中加入适配器，动作头与条件头则完整训练并保存（[wiring.py#L127](../../../lerobot/src/lerobot/policies/flux3/f3/wiring.py#L127)，[modeling_flux3.py#L224](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L224)）。

### 5.2 蒸馏权重与执行限制

技术报告的 *Split Guidance for Video and Action* 一节与蒸馏实验讨论了减少推理次数的方法。基础模型、引导蒸馏模型和单步蒸馏模型分别发布了独立的权重包，并区分 BF16 与原生 FP8r（[上游发布说明](https://github.com/black-forest-labs/flux-action#flux-3-action)）。调整 `num_inference_steps` 只会改变积分网格；若要使用单步蒸馏得到的速度场，还须加载相应权重。

> [!WARNING] 命令增量与状态相对动作的执行边界
> `history + delta` 支持同步逐步执行。`frame` 下的 `use_relative_actions` 以实测状态为参照，`select_action` 会拒绝该执行方式，向推理接口传入额外 RTC 参数也会触发异常。若需在执行旧动作块的同时重新规划，可参阅 [[algorithms/control/rtc|实时分块]]；跨动作块保留视觉历史的机制可对比 [[algorithms/world/lingbot_va|LingBot-VA 的缓存回写]]。
