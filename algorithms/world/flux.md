# FLUX.3 Action：为什么下一步要从上一条命令算起
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/world/lingbot_va|下一章：LingBot-VA]]

设机器人上一条关节命令是 30°，测量值刚到 28°，策略预测的下一步增量为 2°。应该发 30° 还是 32°？在 FLUX.3 Action 的 `history + delta` 路径中，答案是 **32°**。因为监督信号来自相邻两条命令的差，传感器测量值是另一路条件。即使把历史长度缩成 1，上一条命令也仍然有用。

从这里出发，可以把整条策略拆成三个问题：如何让训练过渡与在线命令一致；如何让稀疏相机快照、密集动作和未来视频共用一次注意力；如何防止视频 token 的数量决定动作损失的大小。

## 数据窗口为什么多读一条命令

记当前采集时刻为 0，历史长度为 $H$，预测长度为 $K$，状态与动作维度为 $D$。`Flux3Config` 对[三种时间窗口分别取索引](../../../lerobot/src/lerobot/policies/flux3/configuration_flux3.py#L381)。以[本地文档所列 SO-101 权重](../../../lerobot/docs/source/flux3.mdx#L75)为例，$H=8,K=42,D=6$，视觉快照数为 2，过去命令参与条件。

| 数据 | 索引，含两端 | 该例的读取量 | 交给模型的部分 |
|---|---|---|---|
| 图像 | $1-H,\ldots,K$ | 每路 50 张 | 历史 8 张中取首尾，未来 42 张独立编码 |
| 实测状态 | $1-H,\ldots,0$ | 8 行 | 8 行全部保留 |
| 绝对命令 $u$ | $-H,\ldots,K-1$ | 50 行 | 前 8 行描述过去，后 42 行产生目标 |

前 8 条命令为 $u_{-8},\ldots,u_{-1}$，做差只能得到 7 项。[`_past`](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L349)在最前面补一行**归一化空间的零**，使它们与 8 行状态逐行拼接。设最后一个夹爪通道保持绝对值，其余关节用连续差：

$$
y_{j,d}=
\begin{cases}
u_{j,d},&d\in\texttt{delta\_absolute\_dims},\\
u_{j,d}-u_{j-1,d},&\text{其余通道}.
\end{cases}
$$

[动作处理器](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L434)对完整窗口先做变换，再从变换后的第 $H-1$ 行开始截取，恰好留下 $y_0,\ldots,y_{41}$。如果先切出未来段再差分，第一条命令就失去参照。`action_representation=absolute` 时，同一段代码直接取每对命令的后一项。

状态和动作各有一组分位数。设 $l=q_{01}$、$h=q_{99}$，$s=h-l$，当 $s\le10^{-6}$ 时换成 1。[正向及逆向映射](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L276)分别为

$$
z=\operatorname{clip}\left(2\frac{y-l}{s}-1,-6,6\right),\qquad
\hat y=l+\frac{s}{2}(\hat z+1).
$$

裁剪上限 6 是类默认值。若命令差的分位数为 $[-4^\circ,4^\circ]$，$2^\circ$ 对应 $z=0.5$；若误用绝对关节角的 $[-90^\circ,90^\circ]$，同一个模型输出会被还原成 $45^\circ$。这解释了为什么[创建历史处理器](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L105)要求保存的动作、状态分位数或显式 `normalization_stats`，且通用归一化映射须为 `IDENTITY`。进一步可对照 [[algorithms/training/normalization|分位数归一化]]。

## 队列里有动作时仍要运行处理器

`select_action` 只保存待执行的归一化动作；[历史预处理器](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L354)保存相机、测量状态、命令队列和反变换所用的 `output_anchor`。[连接函数](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L478)检查三份处理器的通道、窗口和分位数，并让后处理器引用同一个历史对象。按一个控制周期看：

1. 刚开始时以第一次测量值初始化 `last_command`，重复首个观测和这条命令填满 $H$ 个历史位置。此后每个周期追加新观测与上次还原的绝对命令，最新一条成为 `output_anchor`。
2. 队列空时，[策略生成整块并截取执行前缀](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L646)。上述 SO-101 配方预测 42 步，执行前 32 步，在 30 Hz 下约 1.07 秒后重算。余下 10 步参与联合预测，随后丢弃。
3. [后处理器](../../../lerobot/src/lerobot/policies/flux3/processor_flux3.py#L455)把单步 `[B,D]` 还原为物理量，加到上一命令上，绝对通道直接覆盖，并把结果存为新的 `last_command`。下一周期的预处理会把它设成新锚点。

继续开头的例子，连续预测 $+2^\circ,-1^\circ$ 应依次发 $32^\circ,31^\circ$。若第二步跳过预处理，`output_anchor` 仍是 30°，结果会变成 29°。若传入 `[B,K,D]` 整块，后处理按时间累加同样可得 $32^\circ,31^\circ$，但只在输入是二维单步时更新 `last_command`。离线回放多步历史时，通过 `observation.command_history` 显式提供前序命令。接管或换回合时要一起重置策略和配对处理器；只调[策略的 reset](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L240)会保留旧命令。

## 两种视频编码路径有不同的时间原点

[模型构造](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L167)保留基础模型的视频目标与视频条件流，另加特定机器人的动作目标与动作条件流。`packer` 默认跟随 `conditioning`，负责决定每条流的形状和位置。令 $\ell(n)=1+\lfloor(n-1)/4\rfloor$，$f$ 表示控制频率，$f_v$ 表示 `video_position_fps`，为空时回退到 $f$。

| 规则 | `frame` | `history` |
|---|---|---|
| 训练视频 | 当前帧和未来一起编码，取首潜在帧作条件。短片在末尾补黑到 45 帧，再裁潜变量。 | 在 $H$ 帧里均匀选快照，每张单独编码。未来 $K$ 帧另走 `encode_task`。 |
| 预测潜在帧数 | $\ell(K+1)-1$ | $\ell(K)$ |
| 视频目标时间起点 | $4/f_v$ | $4\ell(H)/f_v$ |
| 动作条件 | 一行当前状态，乘 `action_scale` | $H$ 行状态，若启用历史命令则按 `[过去命令,状态]` 拼成 $2D$，条件本身不乘 `action_scale` |
| 动作目标时间 | $(j+1)/f$，$j=0,\ldots,K-1$ | $j/f$，历史状态从 $(1-H)/f$ 到 0 |

实现分布在 [frame 的编码与打包](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L571)、[history 的快照与目标](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L444)、[推理的目标时间表](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L603)及 [VAE 的两个入口](../../../lerobot/src/lerobot/policies/flux3/f3/video_vae.py#L965)。`history` 独立编码未来，配置要求 $K\ge17$；`frame` 需要 `n_obs_steps=1`，改模式时还要把命令表示切为 `absolute`。见[配置约束](../../../lerobot/src/lerobot/policies/flux3/configuration_flux3.py#L204)。

`history` 只取一张快照时选最新一张。取两张时，8 帧中的索引为 0、7。把算例的视频位置频率设为类默认 24，控制频率为 30。[位置编号](../../../lerobot/src/lerobot/policies/flux3/f3/positional.py#L157)按秒乘 100 后向下取整，两个快照的时间编号为 0、29，第一帧预测视频为 $\lfloor100\times8/24\rfloor=33$。动作目标的前三个编号则为 0、3、6。相机从历史窗口起点计时，动作以当前决策为原点。把这两列数字按相同原点强行对齐，会改变训练所用的位置关系。

每个 token 有[四维坐标](../../../lerobot/src/lerobot/policies/flux3/f3/positional.py#L38) $(t,h,w,l)$。视频占用时间和空间，文本用最后一轴表示词序。历史动作条件使用 $(t,0,0,-1)$，动作目标使用 $(t,0,0,0)$。所以末行状态与第一条动作虽然都在 $t=0$，仍有不同的第四坐标和输入投影。`prc_audio` 在这里复用了按时间排列的一维数据格式。

## 五条输入何时开始互相读取

`grid` 与固定 DROID 拼图的边界处理不同。[通用网格](../../../lerobot/src/lerobot/policies/flux3/utils.py#L52)对 $V$ 个视角取 $c=\lceil\sqrt V\rceil$ 列、$r=\lceil V/c\rceil$ 行，按行放置。每格高宽分别为画布高宽除以行列数后向下取整。三视角在 2×2 中留出右下角；若画布尺寸不能整除，末行或末列还会有窄边。这些未写入区域保持零，经过[映射到模型值域](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L177)后为 −1。DROID 路径则在指定拼图右侧和底部做反射补边。

以 $H=8,K=42,D=6$ 为例，假设左右双相机画布为 `256×512`，文本固定长度 320。相机顺序先看 `camera_keys`，未指定时按特征名排序；DROID 另将腕部移到首位。[画布](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L137)经视频 VAE 压缩为空间 `8×16`、每位置 96 维。

| 流 | 输入投影前形状 | 序列长度 |
|---|---|---|
| 未来视频 `x_video` | `[B,11×8×16,96]` | 1408 |
| 两张快照 `x_video_cond` | `[B,2×8×16,96]` | 256 |
| 未来动作 `x_action` | `[B,42,6]` | 42 |
| 历史命令与状态 `x_action_cond` | `[B,8,12]` | 8 |
| 指令 `ctx` | `[B,320,20480]` | 320 |

合计 2034 个位置。文本宽度来自冻结的 Qwen3-VL-4B：按[默认层号](../../../lerobot/src/lerobot/policies/flux3/f3/text_encoder.py#L53)取第 4、8、…、32 层隐藏状态，沿通道[拼接](../../../lerobot/src/lerobot/policies/flux3/f3/text_encoder.py#L128)为 $8\times2560$。文本编码器使用自己的填充掩码，接下来的联合 Transformer 按等长序列工作。训练先[排除时间越界的整条样本，再按文本长度分组](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L437)，最后按组内有效样本占比合并损失。全批越界时看 `n_valid_windows=0`，能解释恰好为零的损失。

[默认 DiT 结构](../../../lerobot/src/lerobot/policies/flux3/f3/transformer.py#L64)为宽度 3072、24 个头，每头 128 维，四个旋转位置轴各分 32 维。权重可用 `dit_config` 覆盖。一次速度预测经历三个阶段：

1. **各流内部计算。** 每条内容流有自己的输入投影，文本另有投影。去噪时间逐 token 嵌入，生成平移、缩放和残差门。默认前 5 层各模态分别做 `ModeBlock`，动作还读不到视频。
2. **联合注意力。** [拼接有效内容流](../../../lerobot/src/lerobot/policies/flux3/f3/transformer.py#L657)，进入默认 28 个 `SingleStreamBlock`。每层将调制后的文本与内容拼在一起，用共享 QKV 投影，归一化 Q、K 并施加四轴 RoPE。注意力和前馈输出相加，再拆回文本与内容并分别做门控残差。[这里没有因果掩码](../../../lerobot/src/lerobot/policies/flux3/f3/transformer.py#L361)，动作能读未来视频，视频也能读动作。
3. **按长度拆回各流。** [输出层](../../../lerobot/src/lerobot/policies/flux3/f3/transformer.py#L687)恢复各自通道，训练损失和积分器只取未来视频与未来动作。条件张量在积分期间固定，但其隐藏表示每次都会与带噪目标重新交互。

这也解释了接入另一种机械臂时的代价。[权重映射](../../../lerobot/src/lerobot/policies/flux3/f3/wiring.py#L127)复用共享动作块和调制参数，输入与输出投影随动作维度变化。启用默认 LoRA 时，[注意力与前馈投影加适配器，动作头完整保存](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L224)。打开 `condition_on_past_actions` 会把条件头输入从 $D$ 改成 $2D$，即使相机与机器人完全相同，也要处理这处权重形状变化。

## 动作权重 50 和 0.5 为什么可能接近

[Black Forest Labs 的 FLUX 3 Action 技术报告](https://bfl.ai/models/flux-3-action)在图 5–7 中分别分析视频与动作的去噪误差曲线，研究动作尺度、训练时间分布与偏移。报告还追溯到骨干预训练方法 [Self-Flow（Chefer 等）](https://arxiv.org/abs/2603.06507)：学生看到按掩码混合两种噪声水平的 token，同时学习去噪和重建较干净输入下的 EMA 教师特征。本地策略微调直接监督视频与动作速度，下面的两种时间分别分配给两种模态。

[本地训练代码](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L478)默认先抽动作时间。设 $u$ 是均匀随机数，$z$ 是标准正态随机数，$S_a(t)=at/(1+(a-1)t)$：

$$
t_A=S_{42}\big(\operatorname{sigmoid}(0.75\operatorname{logit}u)\big),\qquad
t_V=\operatorname{sigmoid}(1.08+z).
$$

例如 $u=0.5,z=0$ 时，$t_A\approx0.977,t_V\approx0.746$。关掉 `separate_timesteps` 后两路都用 $t_A$。目标动作先乘 `action_scale`（默认 2），再与视频各自按 $x_t=(1-t)x_0+t\epsilon$ 加噪，目标速度是 $\epsilon-x_0$。实际加噪前会将时间舍入到输入精度，再把同一舍入值交给网络。[训练时还给视频条件另加最多 0.2 的随机噪声](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L364)，动作条件保持干净；推理条件时间均为零。

对每个 token 先在通道上求均方误差，记两路的均值为 $\bar e_V,\bar e_A$，长度为 $N_V,N_A$。[`flow_loss`](../../../lerobot/src/lerobot/policies/flux3/f3/packing.py#L395)有两种归约：

$$
L_{\rm modalities}=w_V\bar e_V+w_A\bar e_A,\qquad
L_{\rm joint}=\frac{w_VN_V\bar e_V+w_AN_A\bar e_A}{N_V+N_A}.
$$

DROID 三台 `360×640` 相机合成内容 `540×640`，空间向上取整得 `17×20`，32 步对应 8 个未来潜在帧。取 $N_V=2720,N_A=32$，联合归约下 $w_V=1,w_A=50$ 的动作与视频系数比只有 $1600/2720\approx0.588$。换成按模态归约后，类默认 $1:0.5$ 的相对大小就与之接近。若把 50 原样搬过去，比例会放大 85 倍。改变画布大小也会改变联合归约的相对权重。

还有一层通道权重。[SO-101 的权重](../../../lerobot/docs/source/flux3.mdx#L176)为 `[1,1,1,1,1,2]`，先平方再除以平方均值，前五维各为 $2/3$，末维为 $8/3$。同样大的误差，夹爪对损失的贡献是单个关节的 4 倍。日志里的 `action_mse` 仍取原始通道均值。

## 采样时，两种引导怎样相互影响

`predict_action_chunk` [逐样本组装条件](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L610)，`_sample` 以 `inference_seed` 新建随机数生成器，依次抽视频和动作噪声。相同形状、相同种子会复用同样的初始噪声；直接传动作噪声时形状是 `[B,D,K]`，最终输出为 `[B,K,D]`。两路推理共享同一时间网格。

对每个模态 $m$，[两次前向](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L43)分别读空文本和任务文本，速度取 $v_m=v_{m,\varnothing}+g_m(v_{m,c}-v_{m,\varnothing})$。当视频和动作引导都为 1，代码才走单次条件前向。类默认视频 4、动作 1，四步共 8 次 DiT 前向；本地 SO-101 文档列出的保存值为 3、3。即使动作引导为 1，视频引导仍会改变下一积分步读到的视频，进而影响动作。

### 二阶 UniPC 为什么每个时间点只查询一次速度

[默认配置](../../../lerobot/src/lerobot/policies/flux3/configuration_flux3.py#L152)使用 4 步 `cosmos_unipc`，采样偏移为 5。积分器维护浮点噪声水平，模型接收由整数刻度还原的时间。[构造时间表](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L86)时先从 0.999 均匀走向 0，再用 $S_5$ 做有理变换。每一步将浮点值乘 1000 后截断成整数，[模型入口](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L565)再除以 1000。

| 步号 | 积分器噪声水平 $\sigma$，约值 | 模型看到的时间 | 本轮校正阶数 | 向下一点预测的阶数 |
|---|---:|---:|---:|---:|
| 0 | 0.999800 | 0.999 | 无 | 1 |
| 1 | 0.937265 | 0.937 | 1 | 2 |
| 2 | 0.833055 | 0.833 | 2 | 2 |
| 3 | 0.624687 | 0.624 | 2 | 1 |
| 终点 | 0 | 无调用 | — | — |

这里的偏移会把较多求值点留在高噪声区。最后一个区间单独跨过约 0.625。换成 [Euler 分支](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L69)还会改变起点和模型时间表示：Euler 从 1 出发，直接传入偏移后的浮点时间。保持步数相同时，比较的因素包括网格和求解方法。

对任一模态，设本轮网络给出速度 $v_i$，先按**求解器的** $\sigma_i$ 计算干净端估计 $D_i=x_i-\sigma_i v_i$。定义

$$
\alpha_i=1-\sigma_i,\quad
\lambda_i=\log\alpha_i-\log\sigma_i,\quad
h=\lambda_{i+1}-\lambda_i,\quad b=e^{-h}-1.
$$

从当前状态 $x_i$ 到下一点的基础预测为

$$
P_{i+1}=\frac{\sigma_{i+1}}{\sigma_i}x_i-\alpha_{i+1}bD_i.
$$

这里有一个可以直接验证的恒等式：$-\alpha_{i+1}b=1-\sigma_{i+1}/\sigma_i$。第一步没有历史，代入 $D_i$ 即得 $x_i+(\sigma_{i+1}-\sigma_i)v_i$，和相同时间网格上的 Euler 一致。

中间两步已有历史。[二阶预测](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L196)先算 $r=(\lambda_{i-1}-\lambda_i)/h$，以归一化差商校正基础预测：

$$
x_{i+1}^{\mathrm{pred}}=P_{i+1}
-\alpha_{i+1}b\,\frac{D_{i-1}-D_i}{2r}.
$$

下一次网络调用在这个预测点上给出新的干净端估计。现在既知道区间起点的估计，也知道终点的估计，就能回头校正刚走完的区间。[一阶校正](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L163)使用两端差的一半，二阶校正把更早的差商和本次端点差一起使用。[系数构造](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L100)对二阶校正求解两行矩阵，第一行为 `[1,1]`，第二行为 `[r,1]`，右侧由步长对应的指数项给出。预测只用已经得到的速度历史，校正复用当前这次速度调用。

实现有个关键次序：[放进历史的是校正前的 $D_i$](../../../lerobot/src/lerobot/policies/flux3/f3/sampling.py#L189)，传给下一次预测的样本则已经校正。因此从第二轮开始，$D_i$ 与预测所用的 $x_i$ 可能来自校正前后两个不同状态。最后只剩一步时降到一阶。终点 $\sigma=0$ 对应 $\lambda$ 趋向正无穷，基础预测第一项消失，第二项恰好保留末次 $D_i$。这也解释了最后一次校正为何不会触发额外前向。

视频与动作在同一个字典里各自保存历史，速度预测时又能相互读取。求解器状态[保持 float32](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L543)，进入网络时按模型精度转换。最后[只取动作、除以 `action_scale`](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L587)，才回到本章开头的反归一化与命令累加。对比 [[algorithms/world/cosmos|Cosmos 3]]，后者为两路模态创建独立的调度器。

### 改变步数与改变权重

报告的 *Split Guidance for Video and Action* 与蒸馏实验讨论了怎样减少推理次数。[上游发布说明](https://github.com/black-forest-labs/flux-action#flux-3-action)将基础、引导蒸馏和单步蒸馏列为不同权重包，并区分 BF16 与原生 FP8r。本地算法中的 `num_inference_steps` 只改变积分网格；要复用单步蒸馏得到的速度场，需匹配相应权重。这里的 `history + delta` 可同步逐步执行。`frame` 下的 `use_relative_actions` 以状态为参照，`select_action` 会拒绝这条执行路径，额外 RTC 参数也会触发异常。需要执行与重算重叠时，先对照 [[algorithms/control/rtc|实时分块]]；需要检查跨块视觉记忆时，可比较 [[algorithms/world/lingbot_va|LingBot-VA 的缓存回写]]。
