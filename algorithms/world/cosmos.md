# Cosmos 3：视频与动作的时间对齐和联合流匹配

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/world/flux|下一章：FLUX.3 Action]]

Cosmos 3（[技术报告 §2.3、图 5](https://arxiv.org/html/2606.02800#S2.SS3)）以当前图像和语言指令为条件，通过流匹配联合生成未来视频与机器人动作块。模型用多模态旋转位置编码（M-RoPE）对齐时间分辨率不同的两条序列，视频与动作在每一步去噪中都通过双向注意力交换信息。LeRobot 0.7.2 以 `Cosmos3Policy` 为策略入口，支持 Nano 和 Edge 两种世界动作模型（[configuration_cosmos3.py#L571](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L571)）。

## 1. 输入输出与数据契约

记当前数据帧为 $i$，批大小为 $B$，真实动作维度为 $d$。每步动作对应从当前观测到下一帧观测的过渡，因此训练一个 16 步动作块需要 17 帧图像：首帧提供初始条件，后续 16 帧与动作共同构成监督目标。推理时只需当前观测，未来图像由模型生成（[configuration_cosmos3.py#L548](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L548)）。

| 配置项 | LIBERO 默认值 | 时间范围与作用 |
|---|---|---|
| `n_obs_steps` | 1 | 推理时每路相机提供第 $i$ 帧 |
| `chunk_size` | 16 | 一次预测的动作步数 |
| `image_observation_delta_indices` | 0 至 16 | 训练图像覆盖 $i,\ldots,i+16$ |
| `action_delta_indices` | 0 至 15 | 训练动作覆盖 $i,\ldots,i+15$ |
| `drop_n_last_frames` | 16 | 排除回合末尾不足以构成完整窗口的 16 个起点 |
| `n_action_steps` | 16 | 每次预测后进入执行队列的动作步数 |

> [!NOTE] 17 帧窗口与首帧独立编码的配合
> 16 步动作跨越 16 个帧间隔，需第 $i$ 帧作条件、第 $i+1$ 至 $i+16$ 帧作监督。配合第 1.2 节 VAE“首帧单独编码、后续每 4 帧合一”的规则，17 帧对应 $1+16/4=5$ 个潜在帧（DROID 的 33 帧对应 9 帧），使推理时仅编码当前单帧即可得到首帧潜变量。`drop_n_last_frames=16` 则预先剔除末尾越界起点，避免样本因时间补齐被丢弃。

### 1.1 动作表示与机器人配置

动作表示由数据集决定，策略配置则决定动作的归一化方式、是否引入当前状态以及采样步数。LeRobot 的配置类默认采用 LIBERO 的设置，发布的基础检查点在 `config.json` 中保存的则是 DROID 的设置（[configuration_cosmos3.py#L331](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L331)，[cosmos3.mdx#L221](../../../lerobot/docs/source/cosmos3.mdx#L221)）。

| 配置项 | LIBERO（类默认值） | DROID（基础检查点） |
|---|---|---|
| `domain_id` | 5 | 8 |
| `chunk_size` 与动作维度 | 16 步，10 维：3 维平移增量、6 维旋转、1 维夹爪 | 32 步，8 维：7 个关节位置、1 维夹爪 |
| `use_state`、`idle_state` | 均为 `false`，无状态行 | 均为 `true`，状态行前置并参与静止帧计数 |
| 动作归一化 | 分位数归一化（`QUANTILES`） | 恒等映射（`IDENTITY`） |
| `num_inference_steps` | 30 | 4 |
| `guidance_scale` | 1 | 3 |

动作的输入和输出投影各有 32 组参数，整批样本通过同一个 `domain_id` 选择对应的投影矩阵。例如，LIBERO 使用第 5 号，DROID 使用第 8 号，RoboCasa 使用第 30 号。即使两种机器人的动作维度相同，切换编号也会改变动作与隐藏表示之间的映射（[modeling_cosmos3.py#L1353](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1353)，[modeling_cosmos3.py#L1235](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1235)）。

### 1.2 多相机画布与视频编码

相机图像按 `image_features` 的顺序合成为一幅画面。单视图直接使用原图，双视图左右拼接，三视图则将第一路放在上方，其余两路各缩至一半高度，在下方平分画面宽度。合成图的短边决定分辨率档位，高宽比决定该档位内的画布尺寸（[processor_cosmos3.py#L86](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L86)，[processor_cosmos3.py#L354](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L354)）。

以 20 Hz 的双相机 LIBERO 数据为例，第三人称视图在左，腕部视图在右。提示词记录整张画布的分辨率，而视频 token 的数量由画面内容实际占用的网格决定。下表中的空间尺寸按高、宽排列，$D$ 表示主干的隐藏维度（[cosmos3.mdx#L94](../../../lerobot/docs/source/cosmos3.mdx#L94)，[processor_cosmos3.py#L315](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L315)）。

| 阶段 | 张量形状或空间尺寸 | 变换 |
|---|---|---|
| 双相机输入 | 每路 `[B,17,3,256,256]` | 沿宽度拼接为 `256×512`，将像素量化为 `uint8` |
| 256 档画布 | 内容 `160×320`，画布 `192×320` | 等比缩小至原来的 $320/512$，底部反射填充 32 行 |
| `pixel_values_videos_gen` | `[B,3,17,192,320]` | 将像素映射到 `[-1,1]`，把通道轴移到时间轴之前 |
| Wan2.2 VAE 编码 | `[B,48,5,10,20]` | 首帧单独编码，其余每 4 帧合为一帧；高、宽各压缩 16 倍，取编码分布的众数，标准化后裁去填充 |
| 潜在帧分块 | `[B,5,50,192]` | 每帧按 `2×2` 分块，得到 $5\times10$ 个图块，每块含 $2\times2\times48$ 个数 |
| 视频嵌入 | `[B,250,D]` | 逐块投影，给待预测帧加去噪时间嵌入，展平时间轴与图块轴 |

> [!NOTE] 画布裁剪与图块补齐的顺序
> 若按整张画布计算，潜在网格高为 12，每帧会多出一行图块，误得 $5\times6\times10=300$ 个 token。编码器先将网格裁至内容高度 10，因此实际共有 250 个 token。若裁剪后的高或宽为奇数，`patchify` 才会在底部或右侧补零至偶数（[modeling_cosmos3.py#L1081](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1081)，[modeling_cosmos3.py#L1302](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1302)）。

### 1.3 文本条件与静止帧计数

标准预处理将相机画面经 VAE 送入生成分支，理解分支只接收文本。提示词包含任务、视角描述、帧率、画布分辨率及静止帧数，末尾依次附加结束符和 `<|vision_start|>`。虽然主干包含视觉塔，这一配置下的 `mm_token_type_ids` 全为 0，表示理解分支的输入均为文本 token（[processor_cosmos3.py#L604](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L604)）。

训练时，静止帧计数器在动作归一化之前按通道名识别平移、旋转、夹爪和关节。若连续至少 3 帧都满足全部适用判据，计数器就将整段计入静止帧数。例如，连续静止 4 帧计 4 帧；若中间有运动将其分成两段，每段仅 2 帧，则两段均计 0 帧。下表给出 20 Hz 下的判据（[processor_cosmos3.py#L232](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L232)）。

| 通道 | 每帧判据 |
|---|---|
| 平移 | 平移向量的范数小于 $0.005/20=0.00025$ |
| 旋转 | 每个旋转相对单位旋转的角度小于 $1.5^\circ/20$ |
| 夹爪 | 每个通道的相邻帧差值绝对值小于 0.01 |
| 关节 | 每个关节的相邻帧角度差绝对值小于 $0.005/20$ 弧度 |

> [!WARNING] 提示词与实际观测的一致性
> 调换左右相机后若沿用原有的 `view_description`，图像形状保持不变，文本描述的两个视角却会颠倒。推理时没有未来动作，提示词中的 `idle_frame` 固定填 0；若训练数据包含大量长停顿，应核对通道命名和训练时该字段的分布（[processor_cosmos3.py#L446](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L446)）。

## 2. 模型结构与信息流

### 2.1 理解分支与生成分支

混合 Transformer（MoT）的每一层为两个分支分别设置归一化层、注意力投影和前馈网络。理解分支自回归地处理文本，生成分支通过注意力读取文本信息，对视频与动作联合去噪。技术报告列出 Edge、Nano 和 Super 三种规模，LeRobot 的两种实现均沿用 `Cosmos3Policy → OmniMoTModel → Cosmos3VFMNetwork` 的调用路径（[cosmos3.mdx#L31](../../../lerobot/docs/source/cosmos3.mdx#L31)）。

| 策略类型 | 主干 | 层数 | 隐藏维度 $D$ | 查询与键的归一化 |
|---|---|---:|---:|---|
| `cosmos3_nano` | Qwen3-VL MoT | 36 | 4096 | 两个分支分别对自身的查询和键做 RMSNorm（[modeling_cosmos3.py#L2293](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L2293)） |
| `cosmos3_edge` | Nemotron 3 Dense VL MoT，前馈层默认采用平方 ReLU | 28 | 2048 | 理解分支对查询和键采用恒等映射，生成分支对自身的查询和键做 RMSNorm（[modeling_cosmos3.py#L2394](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L2394)） |

生成分支在同一次注意力打分中同时点积文本键与生成键；由于 Edge 的理解分支未对查询和键做 RMSNorm，两类键直接拼接时范数尺度并不一致。

> [!NOTE] 两种主干对理解分支的键采用不同处理
> Nano 将理解分支的键归一化并施加 RoPE 后，供两路查询共用。Edge 则为生成分支单独计算一组键：对理解分支投影出的键先做 RMSNorm，再施加 RoPE。因此，同一文本 token 参与两路注意力打分时使用的键有所不同。两种主干也各自使用与权重配套的分词器（[modeling_cosmos3.py#L1509](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1509)）。

### 2.2 动作序列与多模态时间坐标

LIBERO 的动作块形状为 `[B,16,10]`，沿通道轴补零至 `[B,16,64]`。每行经所选机器人的线性投影并加上动作模态嵌入，形成一个动作 token。启用 `use_state=true` 时，`pack_actions` 将当前状态置于第 0 行，作为已知条件保留至采样结束，返回动作前再移除该行（[modeling_cosmos3.py#L637](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L637)）。

> [!WARNING] 状态与动作的通道对应关系
> 启用状态行时，配置校验要求 `observation.state` 存在且形状与动作一致。由于状态与动作共用投影矩阵，每个通道还须表示相同的物理量。即使两者维度相同，关节排列或旋转表示不一致也会改变状态行的含义（[configuration_cosmos3.py#L523](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L523)）。

记理解分支的文本序列为 $U$，视频和动作序列分别为 $V$、$A$。三者按 `[文本 U | 视频 V | 动作 A]` 排列。默认 LIBERO 配置下，生成序列 $G=[V;A]$ 共含 $250+16=266$ 个 token。若文本补齐后的长度为 $L_U$，则时间、高度和宽度三个轴的位置坐标组成形状为 $[3,B,L_U+266]$ 的张量。

数据帧号记录采集顺序，M-RoPE 的时间坐标则表示每个 token 在视频中的时刻。设数据帧率为 $f$，VAE 时间压缩率为 $c=4$，生成序列的起始坐标 $g$ 为文本最大位置加 1 再加默认间隔 15000。由 `base_fps=24` 和 `second_per_grid_ts_gen=c/f` 可得相邻潜在帧的坐标增量为 $(24/c)(c/f)=24/f$（[modeling_cosmos3.py#L1149](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1149)）。

每个潜在帧间隔涵盖 $c$ 个控制周期，因此动作的时间坐标增量为视频的 $1/c$。记 $k$ 为潜在帧索引，$(h,w)$ 为帧内图块的行列索引，$j$ 为打包后的动作行号，$\delta$ 为第 0 行相对当前图像的帧偏移。各索引从 0 开始，视频与动作的三维坐标分别为：

$$
p_V(k,h,w)=(g+k\,24/f,h,w),\qquad
p_A(j)=(g+(j+\delta)\,24/(cf),0,0).
$$

无状态行时 $\delta=1$，第一个动作 $j=0$ 与执行后得到的第 1 张未来图像对齐。在 20 Hz 下，视频时间坐标依次为 $g,g+1.2,g+2.4,\ldots$，动作从 $g+0.3$ 开始。第 4 个动作 $j=3$ 与首个未来潜在帧的时间坐标均为 $g+1.2$，第 16 个动作与最后一个潜在帧则同处 $g+4.8$。

> [!NOTE] 潜帧网格与动作步网格的时间单位换算
> M-RoPE 的 1 个时间单位对应 24 Hz 下的 1 个潜在帧时长（$c/24=1/6$ 秒），而非单张图像，故视频步距 $(c/f)/(c/24)=24/f$ 约去了 $c$：24 Hz 下两路步距为 $1$ 与 $1/4$，20 Hz 下同比放大为 $1.2$ 与 $0.3$。前 4 步动作（$j=0$ 至 $3$）将画面推至第 4 帧，故 $j=3$ 与潜在帧 $k=1$ 在右端点对齐。

有状态行时 $\delta=0$，第 0 行与当前图像同时，首个待预测动作移至第 1 行，仍与第 1 张未来图像对齐。空间坐标区分同一时刻的不同图块。去噪时间描述的是当前噪声强度，模型只对待预测的视频帧和动作行添加相应嵌入，首帧和状态行仍保留各自的 M-RoPE 坐标（[modeling_cosmos3.py#L1280](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1280)）。

> [!NOTE] 帧率误差对时间坐标和静止判据的影响
> 若 `fps` 高于实际采集帧率，视频与动作的时间坐标间隔会按相同比例缩小，两者仍在每 4 步对齐，张量形状也保持不变。此时提示词中的帧率偏高，平移、旋转与关节的逐帧静止阈值也随之降低，同一段缓慢运动因而更难被计为静止。

### 2.3 注意力可见性与速度输出

时间坐标为模型提供跨模态的相对位置线索，注意力掩码决定每个查询可以读取的内容。每层分别计算理解分支和生成分支的注意力：文本查询只能读取截至自身的有效文本，生成查询则可读取全部有效文本以及完整的视频和动作序列。下表各列表示键的来源（[modeling_cosmos3.py#L1582](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1582)）。

| 查询 | 有效文本 $U$ | 视频 $V$ | 动作 $A$ |
|---|---|---|---|
| 理解分支：文本 $U$ | 因果，含自身 | 屏蔽 | 屏蔽 |
| 生成分支：视频 $V$ | 全部 | 全部 | 全部 |
| 生成分支：动作 $A$ | 全部 | 全部 | 全部 |

因此，第 4 个动作既能读取与它同时的首个未来潜在帧，也能读取更晚的带噪视频和动作。首帧作为条件始终保持干净，其隐藏状态仍会随未来 token 的变化而改变。若需比较先生成视频、再由动作读取视频的因果约束，可参见 [[algorithms/world/lingbot_va|LingBot-VA 的分块注意力]]。

> [!NOTE] 理解分支与生成条件帧在缓存上的不对称
> 文本查询屏蔽了视频与动作，理解分支的各层表示仅取决于提示词，不随去噪步变化。相反，干净首帧与可选状态行位于双向注意力的生成分支内，每步去噪都会读取更新后的带噪未来 token，无法跨步缓存。同时，推理时不能为省算力删除未来视频 token，否则每个动作 token 的注意力上下文都会改变。

每次前向结束时，模型按视频 token 数拆分生成序列。视频部分经 `llm2vae` 投影并还原为 `[B,48,5,10,20]` 的潜在网格，动作部分经 `llm2action` 投影至 64 个通道。两路输出分别给出当前噪声水平下视频潜变量与动作的速度，供训练时计算误差或推理时积分（[modeling_cosmos3.py#L1257](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1257)）。

## 3. 训练目标与损失细节

### 3.1 噪声水平与流匹配目标

训练时，标准化后的视频潜变量和打包后的动作构成两路干净样本。对每条样本，`OmniMoTModel.forward` 默认让两路共享噪声水平 $\sigma$，各自独立采样高斯噪声。采样器先用 `waver` 将均匀随机数 $u$ 变换为 $t$，再按画布的分辨率档位选择偏移系数 $s$（[modeling_cosmos3.py#L465](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L465)，[modeling_cosmos3.py#L730](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L730)）：

$$
t=1-u-1.29\big(\cos^2(\pi u/2)-1+u\big),\qquad
\sigma=\frac{st}{1+(s-1)t}.
$$

在 256 档画布上，默认取 $s=3$。若 $u=0.5$，则 $t=0.5,\sigma=0.75$，网络接收的去噪时间步为 $1000\sigma=750$。记任一路的干净目标为 $x_0$，同形状的标准高斯噪声为 $\epsilon$，沿两者之间的直线插值并对 $\sigma$ 求导，即得带噪输入与目标速度：

$$
x_\sigma=(1-\sigma)x_0+\sigma\epsilon,\qquad
v^\star=\epsilon-x_0.
$$

> [!NOTE] waver 变换与高噪声区采样集中
> `waver` 将均匀变量 $u\in(0,1)$ 单调递减映射为 $t\in(0,1)$：中点 $u=0.5$ 处导数绝对值约 $0.26$，两端达 $2.29$，约 $80\%$ 的样本落于 $t\in[0.2,0.8]$。叠加 $s=3$ 偏移后，$\sigma$ 中位数升至 $0.75$，约 $86.6\%$ 的样本位于 $\sigma>0.5$ 的高噪声区，使训练梯度重点投入粗尺度视觉与动作轨迹的生成。

### 3.2 条件掩码与损失归约

首个潜在帧和可选状态行的有效 $\sigma$ 均为 0，动作补齐通道恒为 0。计算损失时，模型将条件帧和状态行的平方误差置零，仍将它们计入各自的平均分母；动作补齐通道则在求均值前直接裁去。两路损失先在每条样本内分别归约，默认权重均为 10（[modeling_cosmos3.py#L799](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L799)）。

记 $e_V,e_A$ 为逐元素速度误差，$T$ 为潜在帧数，$C,H,W$ 分别为潜在网格的通道数、高和宽，相应的索引为 $c',h',w'$。打包后的动作共 $R$ 行，$\mathcal J$ 为待预测的动作行号集合，$q$ 为从 0 开始的动作通道索引。对单条样本，视频损失、动作损失与加权总损失分别为：

$$
L_V=\frac{\sum_{k>0,c',h',w'}e_V^2}{TCHW},\qquad
L_A=\frac{\sum_{j\in\mathcal J,\,q<d}e_A^2}{Rd},\qquad
L=10L_V+10L_A.
$$

> [!NOTE] 联合损失的逐标量权重与两类非预测项
> 默认 LIBERO 下，视频分母含 $5\times48\times10\times20=48\,000$ 个标量，动作分母仅 $16\times10=160$ 个；分别求均再以同权重 10 相加，使单个动作标量的损失系数为视频标量的 300 倍，防止动作梯度被淹没。两类非预测项处理不同：条件帧与状态行留在分母中按 $4/5$ 或 $16/17$ 缩放；补齐的 54 列则先裁去，不随通道上限 64 稀释。

假设所有待预测元素的平方误差均为 1。LIBERO 的 5 个潜在帧中有 4 帧待预测，16 行动作全部待预测，因此 $L_V=4/5$、$L_A=1$，总损失为 $10\times4/5+10\times1=18$。若在同一段 16 步动作前加入状态行，$L_A$ 就降为 $16/17$。两种情况下，补齐的 54 列均不计入动作损失的分母。

> [!WARNING] 时间补齐会排除整条样本
> 只要某条样本的任一 `pad.time.*` 字段含有 `True`，该样本的视频和动作损失就会同时从批次均值中排除。归约时有效样本数的下限为 1，因此整批窗口都越过回合边界时返回零损失。遇到这种情况，应先检查窗口起点和时间补齐掩码（[modeling_cosmos3.py#L241](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L241)）。

## 4. 推理与闭环执行

### 4.1 视频与动作的联合采样

推理时每路相机只提供当前图像，视频网格仍覆盖完整的 5 个潜在帧。`encode_clean` 将首帧编码后沿时间轴补零至目标长度，随后以 $\sigma=1$ 初始化待预测部分。在 LIBERO 示例中，首次前向的输入包含 1 帧真实观测的潜变量、4 帧视频噪声和 16 步动作噪声（[modeling_cosmos3.py#L720](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L720)）。

训练时，处理器默认以 0.1 的概率将提示词置空。推理时，视频和动作分别按 $v_\varnothing+w_{\rm cfg}(v_{\rm text}-v_\varnothing)$ 计算引导速度。两个速度下标依次表示空提示词和任务提示词，$w_{\rm cfg}$ 为引导系数 `guidance_scale`（[processor_cosmos3.py#L538](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L538)，[modeling_cosmos3.py#L589](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L589)）。

默认采样网格从 0.999 到 0 等距划分，再按 `sampling_shift=5` 偏移。两个 UniPC 求解器各自维护积分历史，在每个时间步使用同一次联合前向得到的两路速度。即使训练时为动作独立采样噪声水平，推理时两路仍共用同一时间表。LIBERO 默认执行 30 步积分（[modeling_cosmos3.py#L871](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L871)）。

```text
联合采样(当前图像, 任务提示词, 可选状态):
    编码首帧，保留可选状态行，用高斯噪声初始化未来视频和动作
    for 每个 UniPC 时间步:
        以任务提示词为条件，同时预测视频速度和动作速度
        if guidance_scale ≠ 1 且 (guidance_interval 为 None 或时间步严格位于其开区间内):
            用空提示词再预测一次，分别计算两路引导速度
        将首帧、状态行和动作补齐通道的速度置零
        用视频求解器更新视频潜变量
        用动作求解器更新动作序列
    移除可选状态行
    return 动作块, 视频潜变量
```

> [!NOTE] 条件位置速度置零与 CFG 前向开销
> 双向注意力与输出投影仍会在首帧、状态行及补齐通道上给出非零速度预测，每步更新前将其置零，才能防止条件潜变量在积分中漂移。开销方面，LIBERO 的 `guidance_scale=1` 跳过无条件分支，30 步对应 30 次前向；DROID 的 `guidance_scale=3` 在引导区间内每步两次前向（4 步最多 8 次），且两模态共用同一引导系数。

### 4.2 动作队列与环境指令

策略的 `predict_action_chunk` 将动作裁回真实维度，返回 `[B,16,10]`。单步接口 `select_action` 只将前 `n_action_steps` 步放入队列，每个控制周期取出一步，队列耗尽后才根据最新观测重新采样。在 20 Hz 下执行完整的 16 步覆盖 0.8 秒，缩短执行前缀即可提高重规划频率（[modeling_cosmos3.py#L269](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L269)）。

策略先对动作做反归一化，LIBERO 环境处理器再将 10 维训练表示转换为 7 维指令。平移增量保持不变，6 维旋转按矩阵的前两列排列，以叉积补出第三列，经奇异值分解（SVD）投影到旋转群后转为 3 维轴角。反归一化后的夹爪开度 $g_{\rm grip}$ 按 $\operatorname{clip}(1-2g_{\rm grip},-1,1)$ 转换（[processor_cosmos3.py#L697](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L697)；参见 [[algorithms/training/actions|动作表示]]）。

## 5. 实现细节、局限与实验对照

### 5.1 微调参数与检查点加载

默认训练配置冻结 Wan2.2 VAE 和理解分支，更新生成分支及其外围投影。动作输入投影、输出投影与动作模态嵌入组成独立的优化器参数组，学习率为基础学习率的 5 倍。这样可以在保留预训练理解能力的同时，针对目标机器人的动作表示调整输入和输出映射（[modeling_cosmos3.py#L1009](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1009)，[modeling_cosmos3.py#L166](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L166)）。

> [!WARNING] 从基础权重初始化与恢复微调策略
> 从基础检查点重新训练动作映射时，设置 `load_action_modules=false` 可跳过动作模块的权重，保留其初始参数。加载完成后该选项自动恢复为 `true`。若在恢复已微调的策略时再次设为 `false`，模型会跳过已经学到的动作映射（[modeling_cosmos3.py#L193](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L193)）。

### 5.2 联合预测的评估与适用范围

联合采样为检查动作与视觉预测的一致性提供了两条时间对齐的轨迹。评估时可开启 `save_predicted_video`，保留每个动作块对应的视频潜变量供解码，再与执行动作后的实际画面逐段比较。关闭保存时，视频 token 仍参与动作预测，每个积分步都需要计算视频速度。

技术报告将预测动作送入模拟器，比较实际渲染画面与预测视频，并在 LIBERO-10 适配实验中比较不同初始化方案（[技术报告 §6.2.5](https://arxiv.org/html/2606.02800#S6.SS2.SSS5)）。LeRobot 的闭环结果分别列出四套 LIBERO 任务联合训练和仅用 LIBERO-10 训练的策略。比较初始化方案时，应先对齐训练数据范围（[cosmos3.mdx#L369](../../../lerobot/docs/source/cosmos3.mdx#L369)）。

> [!NOTE] LeRobot 0.7.2 的策略边界
> `build_sequence_plan` 列出了给定完整动作预测视频的正向动力学分支，以及给定完整视频反推动作的逆向动力学分支。公开策略仅支持 `wam` 模式、单个当前观测和双路注意力。默认 VAE 要求动作块长度为 4 的倍数，启用视频时间因果注意力或 EDM 采样会在配置阶段报错（[configuration_cosmos3.py#L458](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L458)）。若需让动作单向读取特定层的视频特征，可参见 [[algorithms/world/praxis|Praxis-1 的动作专家]]。
