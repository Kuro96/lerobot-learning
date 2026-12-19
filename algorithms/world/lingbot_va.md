# LingBot-VA：视频与动作的因果建模及闭环控制

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/world/praxis|下一章：Praxis-1]]

LingBot-VA 是面向机器人控制的因果世界模型（[Li 等，Causal World Modeling for Robot Control，§3](https://arxiv.org/html/2601.21998#S3)）。与直接从观测预测动作的策略相比，它先预测视频潜在帧，再据此生成动作块，并在执行后用实测画面替换缓存中的视频预测。LeRobot 0.7.2 的策略入口为 `LingBotVAPolicy`，其中 `forward` 用于联合训练，`select_action` 用于逐步执行和收集反馈。

## 1. 输入输出与数据契约

记批大小为 $B$，每块视频包含 $F$ 个潜在帧，每个潜在帧与对应的连续 $P$ 步动作构成一个时间槽。LIBERO 默认取 $F=P=4$，因此 `chunk_size=16`。首块的第 0 槽用于表示初始观测，实际可执行的动作只有其余 3 槽的 12 步（[configuration_lingbot_va.py#L74](../../../lerobot/src/lerobot/policies/lingbot_va/configuration_lingbot_va.py#L74)）。

| 参数 | 默认值 | 时间含义 |
|---|---|---|
| `frame_chunk_size` | 4 | 每块的潜在帧数 $F$ |
| `action_per_frame` | 4 | 每槽的动作步数 $P$ |
| `chunk_size` | 16 | 由 $FP$ 计算得到的完整动作块长度 |
| `n_action_steps` | 16 | 取值与 `chunk_size` 相同；首块入队 $(F-1)P$ 步，后续每块入队 $FP$ 步 |

每个训练样本包含多路相机片段、任务指令 `task` 和示范动作 `action`。训练窗口从当前数据帧开始，每槽取 4 个图像采样点和 $P$ 个连续动作。默认配置下，图像与动作的时间偏移均为 0 至 15，视频编码器将每路相机的 16 帧 `128×128` 图像压缩为 4 个潜在帧（[训练入口](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L330)，[图像与动作索引](../../../lerobot/src/lerobot/policies/lingbot_va/configuration_lingbot_va.py#L170)）。

| 输入 | LIBERO 默认形状 | 编码与分块 |
|---|---|---|
| 两路相机图像 | 每路 `[B,16,3,128,128]` | 各自编码为 `[B,48,4,8,8]`，沿宽度拼接为 `[B,48,4,8,16]`；按 `(1,2,2)` 分块，得到 $4\times4\times8=128$ 个 192 维视频 token |
| 动作 `action` | `[B,16,7]` | 重排为 4 槽、每槽 4 步，按通道编号填入 `[B,30,4,4,1]`，得到 16 个 30 维动作 token |
| 任务 `task` | 每个样本一段文本 | UMT5 的有效输出补零至 `[B,512,4096]`，经投影后提供交叉注意力的键和值 |

与 [[algorithms/world/cosmos|Cosmos 3 的像素画布]] 相比，LingBot-VA 将多视角拼接推迟到潜在空间。视频变分自编码器（VAE）先独立处理每路图像，因此卷积在各自的画面边界内计算。RoboTwin 的两路半分辨率腕部视图编码后在上方并排放置，全分辨率头部视图位于下方。推理时，两种分辨率分别维护流式 VAE 的特征缓存（[多视角编码](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L646)）。

不同机器人的动作统一映射到 30 维空间。LIBERO 以通道 `0…6` 表示单臂末端位姿增量和夹爪指令；RoboTwin 按 `[0…6,28,7…13,29]` 排列左右臂各自的末端位置、姿态四元数和夹爪指令。写入动作时，策略将其余通道补零，并依据同一组通道编号构造有效掩码（[动作映射与相机编码](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L361)，[数据布局](../../../lerobot/docs/source/lingbot_va.mdx#L144)）。

> [!WARNING] 动作的归一化与物理单位
> 默认配置对输入采用恒等变换，新建的后处理器则按各动作通道的分位数将模型输出还原为物理量。若执行幅度出现系统性偏差，应核对训练数据的实际尺度、通道顺序与检查点附带的处理器统计量（[configuration_lingbot_va.py#L105](../../../lerobot/src/lerobot/policies/lingbot_va/configuration_lingbot_va.py#L105)，[processor_lingbot_va.py#L50](../../../lerobot/src/lerobot/policies/lingbot_va/processor_lingbot_va.py#L50)）。

## 2. 模型结构与信息流

### 2.1 共享主干与时空位置编码

视频与动作的输入维度分别为 192 和 30，两路独立的线性投影将它们映射到同一隐藏空间。主干包含 30 个共享的 Transformer 块，每层有 24 个注意力头，每头 128 维，隐藏维度为 $24\times128=3072$。两路各自学习去噪时间嵌入，并通过独立的输出头将主干特征投影回相应的速度场（[主干与投影层](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L837)）。

每个 Transformer 块先通过受去噪时间调制的自注意力汇总可见的视频与动作信息，再通过交叉注意力读取任务文本，最后经过前馈层。自注意力和前馈层均采用门控残差连接。训练时，策略按需加载并冻结 VAE 和 UMT5，优化器只更新 Transformer 中的可训练参数（[层内计算](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L748)，[编码器加载](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L107)）。

去噪时间描述样本的噪声强度，视频与动作在轨迹中的先后关系则由 RoPE（旋转位置编码）表示。记视频 token 的坐标为 $(f,h,w)$，其中 $f$ 为潜在帧编号，$h,w$ 为空间网格的行列编号。以槽首为起点，从 0 开始计数，第 $j$ 步动作的坐标为（[时空网格构造](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L82)）：

$$
\left(f+\frac{j+1}{P+1},-1,-1\right),\qquad 0\le j<P.
$$

当 $P=4$ 时，四步动作的时间坐标依次为 $f+0.2, f+0.4, f+0.6, f+0.8$，均位于相邻两个整数帧号之间。网格第 4 行还保存了模态编号，但 RoPE 只读取前 3 行。槽内的分数时间坐标区分了各步动作，两个负空间坐标与独立的输入嵌入则帮助区分动作和视频 token（[RoPE 计算](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L503)）。

### 2.2 条件副本与分块因果掩码

在教师强制训练中，同一段示范动作有两种用途：预测本段动作时，它是监督目标；预测下一段视频时，它是已知历史。如果本段动作的查询能读取同段的干净动作，训练目标就会泄漏。为此，视频和动作各保留一份带噪的待预测副本 $N$ 和一份提供历史信息的条件副本 $C$，由注意力掩码控制二者的可见范围。

训练前向先将各副本的批次轴与序列轴展平，再按 `[视频 N | 视频 C | 动作 N | 动作 C]` 的顺序拼接。每个样本含 $2(128+16)=288$ 个有效 token，整批序列补齐至 128 的整数倍。以 $B=1$ 为例，补齐后的长度为 384。掩码根据样本编号排除填充项，并阻止不同样本之间相互读取（[forward_train](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L931)）。

四份副本在序列中按模态排列，因果顺序则由逻辑块号决定。每次训练前向随机抽取每组的潜在帧数 $r\in\{1,2,3,4\}$ 和整数窗口大小 $W\in[4,64]$。同组的视频块排在动作块之前，因而第 $f$ 帧对应的视频块号和动作块号分别为（[分组与窗口采样](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L309)，[逻辑块编号](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L382)）：

$$
b_V(f)=2\lfloor f/r\rfloor,\qquad b_A(f)=b_V(f)+1.
$$

记查询和键的逻辑块号分别为 $q$ 和 $k$。自注意力首先要求二者属于同一样本，且块号之差的绝对值不超过 $W$。在此范围内，待预测副本可以读取较早的条件块，也可以在当前带噪块内进行双向注意力。条件副本仅从条件序列汇总信息，具体规则如下（[自注意力掩码](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L434)）：

| 查询来源 | 可见的条件键 $C$ | 可见的待预测键 $N$ |
|---|---|---|
| 条件副本 $C$ | $k\le q$ | 全部屏蔽 |
| 待预测副本 $N$ | $k<q$ | $k=q$ |

以 $r=2$ 为例，4 个潜在帧按 `V₀ → A₁ → V₂ → A₃` 排列，每个视频块包含 2 个潜在帧，每个动作块包含 8 步动作。预测 `V₂` 时，模型读取 `V₀、A₁` 的条件副本和 `V₂` 自身的带噪副本。预测 `A₃` 时，可见历史增加了 `V₂` 的条件副本，当前块内则只有 `A₃` 的 8 步带噪动作可见。这样，一次前向即可同时学习从历史预测视频、再依据视频生成动作的两个条件分布。

> [!NOTE] 训练掩码的长度约定
> 构造掩码时，内部字段 `chunk_size` 表示每组的潜在帧数 $r$，策略配置中的同名属性则以动作步数为单位。交叉注意力掩码还固定按每个样本 512 个文本 token 分配索引，单独修改 `max_sequence_length` 会使文本序列与掩码的长度不匹配（[交叉注意力掩码](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L413)）。

## 3. 训练目标与损失细节

### 3.1 两路流匹配的噪声时间表

视频和动作各用一个流匹配调度器。设 $x_0$ 为干净的视频潜变量或动作，$\epsilon$ 为标准高斯噪声。两路均沿直线 $x_\sigma=(1-\sigma)x_0+\sigma\epsilon$ 插值，对噪声强度 $\sigma$ 求导得到目标速度 $\epsilon-x_0$。调度器将从 1 递减的网格值 $s$ 映射为 $\sigma=as/(1+(a-1)s)$，系数 $a$ 决定各噪声区间的采样密度（[时间表构造](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L210)）。

| 数据流 | 默认配置 | 网格中点 $s=0.5$ 处的噪声强度 |
|---|---|---|
| 视频 | `snr_shift`，$a=5$ | 约 0.833 |
| 动作 | `action_snr_shift`，$a=0.05$ | 约 0.0476 |

两路待预测副本的时间索引按潜在帧独立抽取，批内各样本在同一帧号上共用该索引。训练时还以 0.5 的概率对视频条件副本加入独立噪声，索引从含 1000 项的降序时间表后半段抽取，动作条件副本则保持干净。这样，动作分支在训练时也能接触到尚未完全去噪的视频特征（[`_add_noise_stream`](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L214)）。

### 3.2 逐帧加权与有效通道归约

记 $e$ 为预测速度与目标速度之差，下标 $V,A$ 分别表示视频和动作，$M$ 为动作有效通道掩码。对样本 $b$ 的第 $f$ 个潜在帧，视频误差按该帧的元素总数 $CHW$（通道数 × 高 × 宽）归约，动作误差按该槽的有效动作元素数归约。两路分别按各自的流时间 $t,t'$ 加权，再对样本与帧求均值（[流匹配损失](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L265)）：

$$
L=\operatorname{mean}_{b,f}
\left[
w_V(t)\frac{\sum e_V^2}{CHW+10^{-6}}
+w_A(t')\frac{\sum M e_A^2}{\sum M+10^{-6}}
\right].
$$

两路权重表分别构造。以视频为例，令 $t=1000\sigma$，先计算 $y=\exp[-2((t-500)/1000)^2]$，再减去整张表中 $y$ 的最小值，将所得数值除以其表内均值，使平均权重为 1。动作权重采用相同算法，但使用动作时间表中的 $t'$，因此同一网格索引在两路中可以对应不同的权重。

> [!WARNING] 通道补齐与时间补齐
> LIBERO 每槽共有 30 个通道、4 步动作，补齐后有 120 个元素。有效通道只有 7 个，因此动作损失每帧的分母约为 $7\times4=28$。`_build_training_streams` 按通道构造掩码，未合并 `pad.time.*`。若训练窗口频繁超出回合末尾，补齐的时间步仍会参与损失计算，比较损失时应先检查各批次的补帧比例。

## 4. 推理与闭环执行

### 4.1 视频与动作的顺序去噪

生成一个动作块时，策略从两份高斯噪声出发，先对视频潜变量去噪，再以生成的视频为条件对动作去噪。两路积分均从高噪声向低噪声推进。记当前和下一步的噪声强度分别为 $\sigma$ 和 $\sigma'$，模型预测的速度为 $v_\theta$，则每个有效积分步的更新为 $x_{\sigma'}=x_\sigma+(\sigma'-\sigma)v_\theta$（[`_infer`](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L817)）。

| 阶段 | 默认积分步数与引导系数 | 首块约束与缓存写入 |
|---|---|---|
| 视频 | `num_inference_steps=20`，`guidance_scale=5` | 每步将第 0 槽恢复为初始观测的潜在帧；积分结束后在零时刻额外前向一次，写入视频 KV 缓存 |
| 动作 | `action_num_inference_steps=50`，`action_guidance_scale=1` | 每步将第 0 槽的动作恢复为零；积分结束后在零时刻额外前向一次，写入动作 KV 缓存 |

视频去噪将正、负提示词放在同一批次，一次前向得到两种速度 $v_+$ 和 $v_-$，以 $v_-+5(v_+-v_-)$ 更新视频潜变量。动作引导系数为 1，直接使用正提示词对应的速度。计入两路末尾专用于写缓存的前向，默认每块共调用 Transformer $21+51=72$ 次，块间反馈另需两次调用（[视频循环](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L839)，[动作循环](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L883)）。

> [!NOTE] 截断视频时间表时的缓存内容
> 默认 `video_exec_step=-1`，动作分支读取零时刻的视频特征。若用 `video_exec_step` 提前截断时间表，最后一次视频前向会在当前噪声水平写入 KV 缓存，随后仍执行该步积分。因此，动作分支读取的是最后一次更新前的视频特征。

### 4.2 KV 缓存的写入与替换

在当前块内，动作查询需要读取刚生成的视频；进入下一块时，视频历史应反映实际执行结果。为区分这两种用途，每层自注意力的 KV 缓存除键和值外，还记录有效位、写入编号及预测标志 `is_pred`。每次前向先写入当前的键和值，再从全部有效槽读取信息，参数 `update_cache` 决定本次计算结束后保留哪些记录（[自注意力与缓存更新](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L655)）。

| `update_cache` | 写入时机 | 后续可见性 |
|---|---|---|
| `0` | 中间去噪步 | 计算后撤销本次写入槽的有效位，避免同一时刻的多次积分结果重复累积 |
| `1` | 视频或动作循环的末次前向 | 保留并标为预测，动作去噪期间可读取本块的视频预测 |
| `2` | 块间反馈，先写观测视频，再写对应动作 | 保留并标为历史；下次调用 `clear_pred_cache` 时只清除预测槽 |

> [!NOTE] 缓存容量与回合边界
> `attn_window=30` 用于计算推理时的 KV 缓存容量。按默认的 128 个视频 token 和 16 个动作 token 计算，每层、每个引导分支有 $\lfloor30/2\rfloor(128+16)=2160$ 个槽。空闲槽不足时，优先淘汰写入编号最早的记录（[容量计算](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L874)，[缓存槽分配](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L581)）。
>
> 真实观测的流式编码还依赖 VAE 跨块保存的卷积特征。切换回合时应调用 `reset()`，同时清空 Transformer 的 KV 缓存、VAE 的特征缓存、提示词、动作队列和反馈缓冲，并将帧号归零（[流式 VAE](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L1126)，[回合重置](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L153)）。

### 4.3 动作队列与观测回写时序

在 LIBERO 单环境中，每次调用 `select_action` 都传入一份新观测并返回形状为 `[1,7]` 的单步指令。首块生成后，策略先保存全部 4 槽动作供反馈使用，再裁去第 0 槽的 4 步零动作，将其余 12 步送入执行队列。首次回写时，初始潜在帧与第 0 槽的零动作对齐，后续 3 个观测潜在帧与实际入队的 3 槽动作对齐（[单步执行](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L408)，[首块裁剪](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L510)）。

下表以回合开始为计数起点，记 $o_j$ 为执行 $j$ 步动作后取得的观测。从第二次调用起，策略先收集上一步动作产生的画面，再检查队列是否为空。因此，在生成下一块之前，反馈缓冲中已经包含上一块最后一步的执行结果。回写时，策略清除预测槽，依次写入观测和动作，并按实际写入的潜在帧数推进 `_frame_st_id`（[历史回写](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L784)）。

| 调用时刻 | 观测与历史 | 动作队列与帧号 |
|---|---|---|
| $j=0$ | 将 $o_0$ 编码为初始潜在帧，固定在视频第 0 槽；对应的 4 步动作固定为零 | 保留完整的 4 槽动作，将第 1、2、3 槽共 12 步入队，返回第 1 步；帧号为 0 |
| $j=1,\ldots,11$ | 每次缓冲一份新观测，依次得到 $o_1,\ldots,o_{11}$ | 每次返回队首动作；第 12 步取出后、执行前，队列已空 |
| $j=12$ | 收集 $o_{12}$ 后清除预测记录，将 12 份反馈流式编码为 3 帧，前接初始帧；回写 4 个观测潜在帧与 4 槽动作 | `_frame_st_id` 从 0 增至 4；第二块 16 步全部入队，返回该块第 1 步 |
| $j=28$ | 将 $o_{13},\ldots,o_{28}$ 编码为 4 帧，与第二块动作一起回写，无需再拼接初始帧 | `_frame_st_id` 从 4 增至 8；第三块 16 步入队，返回该块第 1 步 |

关键帧的采样间隔为 $\max(1,\lfloor P/4\rfloor)$ 个控制周期，策略依据上一步动作在槽内的序号决定是否保留当前观测。默认 $P=4$ 时，每步采集一帧；若改为 $P=8$，则每两步采集一帧，首块虽延长到 24 步，反馈仍为 12 帧，恰好对应初始帧之后的 3 个潜在帧。

> [!WARNING] 潜在帧数与采样间隔的边界
> 若 $F$ 设为 1，首块裁去第 0 槽后可执行步数为零，`popleft` 会从空队列取值而报错。若 $P=6$，整数除法得到的采样间隔为 1，推理时每槽采集 6 帧，训练索引仍为每槽 4 帧。由于回写帧号按实际编码长度递增，调整控制频率时应同时核对训练采样点、推理关键帧数和每次回写的帧号增量。

## 5. 实现差异与部署边界

论文第 3 节描述了双路 MoT、教师强制、带噪历史和异步执行。其中，视频与动作在双路块内各有独立的查询、键和值投影（QKV）。公开发布的模型采用共享主干（[上游公开权重表](https://github.com/Robbyant/lingbot-va#-model-download)）。LeRobot 0.7.2 通过 `action_mode` 切换输入输出投影和时间嵌入，两种模式均依次调用同一组 `self.blocks`（[推理分支](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L1046)）。

训练时需设置 `attn_mode=flex` 以构造分块因果掩码，推理时可使用 `torch` 或 `flashattn`。本地 `select_action` 在队列耗尽时同步完成历史回写和下一块生成，因此块内每步都能收集观测，轨迹修正则发生在块间。若要实现论文 [§3.4 所述的计算与执行重叠](https://arxiv.org/html/2601.21998#S3.SS4)，部署端还需安排异步调度。

> [!WARNING] 整块调用与单环境反馈
> 反复调用 `predict_action_chunk` 会绕过 `select_action` 的逐步收帧过程。若反馈缓冲为空，`_compute_kv_cache` 直接返回，帧号停留在原值。默认推理噪声的批大小为 1，提示词也只在首次调用时取批内第一条。正、负提示词对应的两个引导分支服务于同一个环境。

> [!WARNING] 外部限幅与人工接管
> `_executed_actions` 保存的是整块模型输出，回写时直接使用模型空间中的动作。若控制端对指令限幅或由人工替换指令，相机记录的是实际运动，缓存中的动作仍是原预测。接管结束后，可从当前观测重新建立历史，避免后续预测继续依赖与画面不符的动作（[动作历史预处理](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L775)）。

LingBot-VA 适合需要跨动作块追踪物体状态、且能逐步回传相机画面的任务。若控制端只按整块请求动作，部署时需为块内关键帧安排采集与回传。与 [[algorithms/world/flux|FLUX.3 Action 的命令历史]] 相比，两种策略都需要逐步处理输入：LingBot-VA 用观测更新注意力历史，FLUX.3 Action 用命令历史恢复下一条绝对指令。同系列的视觉语言策略见 [[algorithms/vla/lingbot_vla2|LingBot-VLA 2.0]]。
