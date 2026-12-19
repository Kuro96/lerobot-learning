# Cosmos 3：视频和动作怎样对准同一时刻
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/world/flux|下一章：FLUX.3 Action]]

给模型两路 20 Hz 的相机图像，请它生成接下来 16 步动作。视频编码器每 4 帧才产生一个新的潜在帧，动作却每步都要输出。**第 4 个动作怎样找到第 1 个未来潜在帧？** Cosmos 3 把两者放在同一条连续时间轴上，再让它们在生成分支里双向交换信息。它们在内存中甚至不相邻。

这里有三个不同的“时间”：采集数据的帧号、旋转位置编码的时间坐标、从噪声走向样本的积分时间。用 LIBERO 的一个窗口跟踪这三者，就能解释为什么改错 `fps`、相机排列或 `use_state`，形状仍可能全部正确。

## 先选骨干，再选机器人配方

[Cosmos 3 技术报告 §2.3、图 5](https://arxiv.org/html/2606.02800#S2.SS3) 把输入分成自回归的理解序列和连续去噪的生成序列。每层有两套 Transformer 参数，跨序列的信息交换发生在注意力中。报告列出 Edge、Nano、Super 三种规模。LeRobot 0.7.2 的[注册项](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L571)是下面两种，二者都沿用 `Cosmos3Policy → OmniMoTModel → Cosmos3VFMNetwork`。

| 策略类型 | 骨干与宽度 | 同一个理解侧键如何给两路查询使用 |
|---|---|---|
| `cosmos3_nano` | Qwen3-VL MoT，36 层，隐藏宽度 4096 | 理解与生成各自对 Q、K 做 RMSNorm。理解键经过归一化和位置旋转后，两路查询可共用。 |
| `cosmos3_edge` | Nemotron 3 Dense VL MoT，28 层，宽度 2048，前馈层默认用平方 ReLU | 理解侧 Q、K 在归一化位置用恒等映射；生成侧自己归一化 Q、K，还专门对理解键做一次 RMSNorm 后再旋转，供生成查询读取。 |

这处差别直接改变了跨分支的注意力分数。看 [Nano 的归一化层](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L2293)、[Edge 的归一化层与 MLP](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L2394) 和[两套键的计算顺序](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1509)。层数和宽度见[本地模型对照](../../../lerobot/docs/source/cosmos3.mdx#L31)。两者的分词器也跟随各自的权重。

换机器人则要回答另一组问题：哪些行是干净条件，哪些通道要预测，动作投影用哪套参数？[配置类默认值](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L331)对应 LIBERO，[发布的基础权重配置](../../../lerobot/docs/source/cosmos3.mdx#L221)带的是 DROID 配方。

| 配方 | 数据与动作条件 | 采样 |
|---|---|---|
| LIBERO | `domain_id=5`，16 步，10 维，动作按分位数归一化，无状态行 | 30 步，`guidance_scale=1` |
| DROID | `domain_id=8`，32 步，7 个关节加夹爪，状态前置，计入静止帧，恒等归一化 | 4 步，`guidance_scale=3` |

`domain_id` 为整批样本指定同一个编号，从默认 32 组投影中选择动作输入与输出的参数。RoboCasa 配方使用第 30 号。即使动作宽度相同，换编号也会换掉读写动作的矩阵。具体见 [DomainAwareLinear](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1353) 与[调用点](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1235)。

## 17 张图如何变成 250 个视频 token

训练从时刻 $i$ 读图像 $i,\ldots,i+16$，同时读动作 $i,\ldots,i+15$。每个动作对应一次从当前观察到下一观察的过渡。`image_observation_delta_indices`、`action_delta_indices` 和 `drop_n_last_frames` 将三项约束写在[同一处](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L548)。`n_obs_steps=1` 描述推理拿到的当前观测；训练还需要未来图像作为目标。

以[双相机 LIBERO 数据](../../../lerobot/docs/source/cosmos3.mdx#L94)为例，下面尺寸均按高、宽排列，$B$ 表示批量。

| 操作 | 结果 | 为什么 |
|---|---|---|
| 两路视图各 `[B,17,3,256,256]`，左右拼接 | `256×512` | 左边第三人称，右边腕部，顺序来自 `image_features` |
| 按短边选 256 档，按高宽比选画布 | 内容 `160×320`，画布 `192×320` | 等比缩小至原来的 $320/512$，底部反射填充 32 行 |
| 量化、映射到 `[-1,1]`，调整维序 | `[B,3,17,192,320]` | `pixel_values_videos_gen` 给 VAE；提示词也用画布尺寸 |
| Wan2.2 VAE 编码，标准化并裁去填充 | `[B,48,5,10,20]` | 第一帧独立，其余每 4 帧合一；空间每边压缩 16 倍，保留内容网格 |
| 每个潜在帧按 `2×2` 分块 | `[B,5,50,192]` | 每帧 $5\times10$ 个块，每块 $2\times2\times48$ 个数 |
| 投影、加时间嵌入、展平 | `[B,250,D]` | $D$ 为所选骨干的宽度 |

计算可沿[画布档位](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L86)、[内容网格](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L315)、[布局及缩放](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L354)、[取编码分布的众数并裁剪](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1081)和 [patchify](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1302)复算。用整张画布去数，会多算一行潜在块，误得 300 个 token。如果裁后的潜在尺寸是奇数，`patchify` 又会在右边或底部补零到偶数，这一步发生在裁剪之后。

单视图直接用原图；三视图时第一路占上方，下方两路各缩到半高并分摊宽度。生成侧看的是这张合成图。标准[预处理流水线](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L604)给理解侧写入文本：任务、视角描述、帧率、画布分辨率和静止帧数。`mm_token_type_ids` 全是 0，文本末尾接结束符和 `<|vision_start|>`。这解释了为什么骨干带视觉塔，这条配方仍通过 VAE 送入相机数据。调换左右相机又保留旧的 `view_description`，文本会把两块图像指向相反的视角。

静止帧数还暴露了训练与推理的信息差。[计数器](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L232)读取归一化前的动作，按通道名找位置、旋转、夹爪和关节。20 Hz 下，平移范数阈值是 $0.005/20=0.00025$，旋转阈值是每步 $1.5^\circ/20$；夹爪比较相邻差值与 0.01。所有适用条件同时成立且连续至少 3 帧才计数。连续静止 4 帧计 4，隔开的两个 2 帧都计 0。推理没有未来动作，[提示词填 0](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L446)。如果训练集中长停顿很多，可先核对通道命名和训练时实际写入的 `idle_frame` 分布。

## 两个序列、三种时间

动作 `[B,16,10]` 补到 `[B,16,64]`，每行经所选域的线性层和动作模态嵌入映射成一个 token。`use_state=true` 时，`pack_actions` 把当前状态作为第 0 行放在前面；状态须与动作同宽，语义也要逐通道对应。状态被保留为条件，输出前再去掉。见[形状检查](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L523)和[序列规划](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L637)。

设 $g$ 为文本最大位置加 1 再加默认间隔 15000，$f$ 为数据帧率，时间压缩率 $c=4$。代码用 `base_fps=24` 和 `second_per_grid_ts_gen=c/f` 得到每个潜在帧的位置增量 $24/f$。[M-RoPE 索引](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1149)可写成

$$
p_V(k,h,w)=(g+k\,24/f,h,w),\qquad
p_A(j)=(g+(j+\delta)\,24/(cf),0,0).
$$

无状态行时 $\delta=1$，第一个动作索引 $j=0$ 对齐第 1 张未来图像。20 Hz 下，视频坐标依次为 $g,g+1.2,g+2.4,\ldots$，动作坐标从 $g+0.3$ 开始。因此第 4 个动作 $j=3$ 落在 $g+1.2$，第 16 个落在 $g+4.8$。有状态行时 $\delta=0$，第 0 行与当前图像同时，第一条待预测动作在第 1 行。两个公式的空间坐标还区分了同一时刻的不同图块。

实际内存顺序是 `[文本 U | 视频 V | 动作 A]`，生成序列 $G=[V;A]$ 长 266。文本补齐后长度为 $L$ 时，位置张量为 `[3,B,L+266]`。噪声强度则另走一条路：[视频与动作嵌入](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1280)只给待预测行加去噪时间的嵌入，清洁的首帧和状态行保留自己的位置坐标。

[两次注意力调用](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1582)实现下面的可见范围，列表示键：

| 查询 | 有效文本 U | 视频 V | 动作 A |
|---|---|---|---|
| 理解 U | 因果，读到自身 | 屏蔽 | 屏蔽 |
| 生成中的视频 V | 全部 | 全部 | 全部 |
| 生成中的动作 A | 全部 | 全部 | 全部 |

所以第 4 个动作和第 1 个未来潜在帧共享时间坐标，仍可读到更远的预测。时间对齐提供位置线索，注意力掩码决定可见性。即使首帧一直保持干净，首帧的隐藏状态也能读未来带噪 token。每次网络调用结束时，[拆开生成序列](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1257)，视频经 `llm2vae` 还原网格，动作经 `llm2action` 还原到 64 通道。想比较“视频先生成，动作再读取”的因果约束，可接读 [[algorithms/world/lingbot_va|LingBot-VA 的分块注意力]]。

## 目标函数的分母里藏着条件帧

`OmniMoTModel.forward` [构造两路干净目标和噪声](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L465)。对每个样本，默认先用 `waver` 从均匀随机数 $u$ 构造 $t$，再按画布分辨率应用偏移 $s$：

$$
t=1-u-1.29\big(\cos^2(\pi u/2)-1+u\big),\qquad
\sigma=\frac{st}{1+(s-1)t}.
$$

[默认采样](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L730)让视频、动作共享同一个 $\sigma$，噪声张量分别抽取。256 档用 $s=3$，若 $u=0.5$，则 $t=0.5,\sigma=0.75$。网络收到的去噪步是 $1000\sigma=750$。两路按同一公式形成输入与速度目标：

$$
x_\sigma=(1-\sigma)x_0+\sigma\epsilon,\qquad
v^\star=\epsilon-x_0.
$$

首个潜在帧、可选状态行的有效 $\sigma$ 为 0，动作填充通道恒为 0。[损失](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L799)先把条件位置的平方误差置零，再对每个样本各自取平均。设 $e_V,e_A$ 为逐元素速度误差，$T$ 为潜在帧数，$R$ 为打包动作总行数，$\mathcal J$ 为待预测的动作行号集合，$d$ 为真实动作宽度：

$$
L_V=\frac{\sum_{k>0,c,h,w}e_V^2}{TCHW},\qquad
L_A=\frac{\sum_{j\in\mathcal J,\,q<d}e_A^2}{Rd},\qquad
L=10L_V+10L_A.
$$

例如所有有效元素的平方误差都是 1，LIBERO 得 $L_V=4/5$、$L_A=1$，总损失为 18。把状态行加到同一个 16 步例子中，$L_A$ 变成 $16/17$，动作填充的 54 列始终不计入分母。还有一层样本筛选：[任意 `pad.time.*` 出现真值](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L241)都会排除整条样本；有效样本数下限为 1，所以全批越界时返回零损失。

默认[冻结 VAE 和理解侧](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L1009)，训练生成侧及外围投影。动作模块[单独分组](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L166)，按默认学习率的 5 倍更新。从基础权重重新训练动作映射时，`load_action_modules=false` 会保留这些模块的初始化，并在[加载后恢复为 true](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L193)。对已经微调的动作策略重复这个选项，会丢掉学到的动作映射。

## 推理时的 30 步更新了什么

只输入当前画面时，网格仍声明完整的 5 个潜在帧。`encode_clean` [把时间轴补到目标长度](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L720)，再以 $\sigma=1$ 初始化所有待预测位置。这时网络看到一帧真实观测、四帧视频噪声和一串动作噪声。

1. [生成函数](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L589)每步以同一积分时间调用网络，同时得到两路速度。启用文本引导时，在 `guidance_interval` 的严格开区间内再用空提示词计算一次，两路均取 $v_\varnothing+w(v_{\rm text}-v_\varnothing)$。训练时的[空提示词替换](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L538)默认概率为 0.1。
2. 将条件行与动作填充列速度清零。[两个 UniPC 实例](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L871)分别维护积分历史，沿同一时间表更新视频和动作。默认从 0.999 到 0 构造网格，用 `sampling_shift=5` 偏移。训练启用独立动作噪声后，推理这里仍共享时间表。
3. [策略裁回真实宽度](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L269)，得到 `[B,16,10]`。`select_action` 只把前 `n_action_steps` 行放入队列，取空后才读新观测重采样。20 Hz 执行满 16 步覆盖 0.8 秒。`save_predicted_video` 控制保留潜变量用于解码，关闭保存仍要计算视频速度。
4. 策略后处理先反归一化。[LIBERO 环境处理器](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L697)再把 6 维旋转当作矩阵前两列，以叉积补第三列、SVD 投影到旋转群并转为轴角；夹爪按 $\operatorname{clip}(1-2g,-1,1)$ 转换。10 维训练标签至此才成为 7 维环境指令。旋转表示对照见 [[algorithms/training/actions|动作表示]]。

## 适用范围与报告中的实验

如果任务需要同时检查“预计会看到什么”和“打算怎样动”，同一轮积分产生的两路输出提供了可对照的轨迹。报告 [§6.2.5](https://arxiv.org/html/2606.02800#S6.SS2.SSS5) 就把预测动作放进模拟器，比较实际渲染与预测视频；其中 LIBERO-10 适配实验单独比较初始化方案。本地[四套任务合训和 LIBERO-10 单独训练](../../../lerobot/docs/source/cosmos3.mdx#L369)对应不同数据范围。

如果想给定完整动作只生成视频，或给定完整视频反推动作，先看[配置入口](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L458)。`build_sequence_plan` 虽然列出正向与逆向动力学分支，公开策略只接受 `wam`、单个当前观察和双路注意力；时间因果视频与 EDM 采样会在配置阶段报错。默认 VAE 下，块长还须为 4 的倍数。需要高频读取新观测时，可先缩短执行前缀；需要让动作单向读取特定层的视频特征时，可对照 [[algorithms/world/praxis|Praxis-1 的动作专家]]。
