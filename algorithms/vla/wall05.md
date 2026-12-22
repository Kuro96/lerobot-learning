# WALL-OSS 0.5：动作端点损失与图文前缀复用

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/groot|下一章：GR00T N1.7]]

WALL-OSS 0.5 以图像、任务指令和机器人状态为条件，通过流匹配生成连续动作块（见 [Wall-OSS-0.5 技术报告](https://arxiv.org/abs/2605.30877)）。它沿用 [[algorithms/vla/wallx|WALL-X]] 的速度预测方式，训练时根据预测速度外推到干净动作端点，以端点误差监督动作头，推理时沿同一速度场积分，10 步共用图文前缀的 KV 缓存。LeRobot 0.7.2 的策略入口为 `WallOSS05Policy`，支持连续动作训练与采样、按消息配方计算文本交叉熵以及文本生成。

| 共同机制 | WALL-X（`wall_x`） | WALL-OSS 0.5（`wall_oss_05`） |
|---|---|---|
| 将状态与动作补齐至模型维度 | 默认 20 维，状态与掩码共同投影 | 固定 26 维，状态离散化后写入图文前缀 |
| 按 token 类型分配专家 | 共享注意力投影，动作块内部双向可见 | 专家各用一组注意力投影，动作块内部也遵循因果顺序 |
| 动作头预测流速度 | 直接计算速度误差，按全部动作分量取均值 | 计算端点误差，按有效动作分量取均值 |
| 用 Euler 法生成整段动作 | 每步复用输入嵌入，重新解码完整序列 | 图文前缀只解码一次，每步仅更新动作后缀 |

## 1. 输入输出与数据契约

记批大小为 $B$，动作块长度为 $T$，机器人实际动作维度为 $D$。给定当前帧观测，策略从同一帧开始预测连续 $T$ 步动作。状态和动作的实际维度可以不同，各自最多为 26 维。模型始终在 26 维空间内生成动作，后处理再按机器人的输出特征恢复 $D$ 维控制量（[配置约束](../../../lerobot/src/lerobot/policies/wall_oss_05/configuration_wall_oss_05.py#L120)）。

| 参数 | 默认值 | 含义与约束 |
|---|---:|---|
| `n_obs_steps` | 1 | 使用当前观测 |
| `chunk_size` | 32 | 动作块长度 $T$，监督帧相对当前帧的偏移为 $0,\ldots,T-1$ |
| `n_action_steps` | 32 | 每次规划后入队的步数，最多为 $T$ |
| `max_state_dim`、`max_action_dim` | 各 26 | 模型要求的状态与动作维度 |
| `tokenizer_max_length` | 1000 | 图像和状态占位符展开后，整条序列的 token 数上限 |
| `action_branch` | `"flow"` | 仅支持连续动作分支 |
| `num_inference_timesteps` | 10 | 每次规划固定执行 10 步 Euler 积分 |

### 1.1 分位数归一化与状态离散化

状态与示范动作先在各自的实际维度上归一化，再沿特征轴补零。对分位数 `q01`、`q99` 不相等的分量，原值 $x$ 经 $z=2(x-q_{01})/(q_{99}-q_{01})-1$ 映射后截断至 $[-1,1]$。这一顺序使统计量只需覆盖真实关节。以 8 维状态、7 维动作和 32 步动作块为例，各阶段的张量形状如下（[处理器工厂](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L592)，参见 [[algorithms/training/normalization|归一化与统计量]]）：

| 字段 | 输入形状 | 处理后形状 | 变换与用途 |
|---|---|---|---|
| `observation.state` | `[B,8]` | `[B,26]` | 右侧补 18 个零，再将最新一帧状态离散化（[状态补齐](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L403)） |
| `action` | `[B,32,7]` | `[B,32,26]` | 每步右侧补 19 个零，保留连续浮点表示（[动作补齐](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L439)） |
| `dof_mask` | `[26]` | `[B,32,26]` | 将 `arange(26) < action_dim` 广播到整批动作，本例每步仅前 7 个分量有效 |

状态离散化以 `linspace(-1,1,513)[:-1]` 给出的 512 个值为分箱左边界。截断后的 $z$ 对应编号 $k=\min(511,\lfloor256(z+1)\rfloor)$，因此 −1、0、0.5、1 分别映射到 0、256、384、511。分词器用空格连接 26 个整数，替换提示中的 `<|propri|>`。一个整数可能拆成多个 token，状态占用的序列长度也随之变化（[状态离散化](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L317)）。

> [!NOTE] 分位数相等时的正向与逆向变换
> 默认分位数模式在两个分位数相等时将正向分母替换为 1，反归一化仍使用原来的零跨度。例如，两个分位数均为 0.5 时，原值 0.5 映射为 −1，而该分量的任意有限预测值都会还原为 0.5（[通用公式](../../../lerobot/src/lerobot/processor/normalize_processor.py#L389)，[常量分量的处理](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L505)）。

> [!WARNING] 补齐分量与关节顺序
> 上例中，状态末尾的 18 个零都写成 `256`，与归一化值恰为零的真实关节具有相同的文本表示。动作的自由度掩码则只依据输出特征维度生成，无法表示中间缺少某一关节、后续分量仍然有效的布局。接入控制器时，应先对齐关节顺序，将有效分量连续排列在向量前部。

### 1.2 多相机输入与序列长度

默认相机顺序为 `face_view`、`right_wrist_view`。处理器按样本分组，在每组内依照 `camera_key_mapping` 的键读取图像，并按相应的映射值在提示中写入相机名称。若图像带有时间轴，则取末帧；浮点像素先截断至 `[0,1]`，再乘 255、取整并转为 `uint8`，最后等比缩放至长边为 448 像素（[相机与提示](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L109)）。

设图像处理器返回的网格为 `[1,32,32]`，空间合并倍率为 2，则每幅图像占 $1\times32\times32/2^2=256$ 个视觉 token。两幅图像共占 512 个 token，在默认上限 1000 内为动作查询预留 32 个 token 后，最多还剩 456 个 token 容纳角色与消息边界、状态编号、任务指令及其他消息（[图像排列与占位符展开](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L266)）。

> [!WARNING] 相机映射与视觉特征数量
> 配置按模型的相机槽位去重，后指定的相机键会替换同一槽位原有的键。`WallOSS05Config.validate_features` 检查所有映射键、状态输入和动作输出，缺少默认腕部视角时须调整映射。视觉塔输出的特征按 `image_token_id` 写入输入嵌入，特征数与对应 token 数不一致时会报错（[特征数量校验](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L485)）。

### 1.3 子任务与动作的联合监督

内置消息配方将用户消息和可选的 `subtask` 目标都归入 `low_level`。当一帧带有子任务标注时，助手的回答既是文本预测目标，也是后续动作查询可以读取的上下文。以“收拾桌面”为例，同一条训练序列可同时监督“拿起杯子”这段文本及相应的连续动作（[内置配方](../../../lerobot/src/lerobot/policies/wall_oss_05/configuration_wall_oss_05.py#L35)，[提示分支](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L161)）：

```text
系统消息 → 相机图像与任务 → 询问下一子任务 → 助手：拿起杯子，结束标记
→ 再次给出任务、动作请求与离散状态 → 助手起始标记 → 动作 0 … 动作 31
```

文本监督区间包括目标助手消息的正文和结束标记。处理器先用临时标记界定区间，待图像和状态占位符展开后再移除标记，计算目标在最终字符串中的字符偏移。分词后，仅将与目标区间相交的有效 token 编号写入 `text_labels`，其余标签置为 `-100`，其中包括动作查询和补齐 token（[标签与类型](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L322)）。

| 消息中含 `low_level` | 有文本目标 | 提示与监督 |
|---|---|---|
| 是 | 是 | 先给出目标消息，再追加状态与动作查询，联合计算文本和动作损失 |
| 是 | 否 | 使用原生动作提示，仅计算动作损失 |
| 否 | 是 | 保留文本目标，不追加动作查询 |

> [!NOTE] 子任务并入低层序列的收益与推理解耦
> WALL-X 默认将 `subtask` 归入 `high_level` 单独算文本损失，而 WALL-OSS 0.5 将其与动作拼入同一因果序列，使动作查询在单次前向中直接以细粒度子任务为条件。但训练期动作读取的是示范真实子任务（教师强制），普通动作请求仅含高层任务；若部署时不先经 `generate_text` 补出子任务（第 4.4 节），条件分布将出现落差。

## 2. 模型结构与信息流

### 2.1 两类专家的联合注意力

解码器按 `moe_token_types = input_ids == action_token_id` 选择专家。图像、文本和写入提示的状态编号属于类型 0，连续动作查询属于类型 1。公开的 4B 模型包含 36 层解码器，每层为两类 token 分别设置 RMSNorm、查询与键值投影、输出投影和 SwiGLU 前馈层（[解码层](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L225)，[分专家前馈层](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L115)）。

| 专家处理的内容 | 有效隐藏维度 | 前馈中间维度 | 查询、键、值的投影维度之和 |
|---|---:|---:|---:|
| 图文与状态编号 | 2048 | 11008 | 2560 |
| 连续动作 | 1024 | 2048 | 2560 |

记流时间为 $t$，该时刻的带噪动作块为 $X_t$。每个控制步的 26 维动作与 26 维自由度掩码拼接成 52 维向量 `[X_t;dof_mask]`，先投影至 1024 维，再与同维度的正弦时间嵌入拼接。经过两层线性投影及其间的 SiLU 激活后，动作嵌入恢复为 1024 维，末尾补零至 2048 维，以便与图文嵌入存放在同一张量中（[动作嵌入](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L334)）。

两类专家各自将输入投影为 16 个查询头、2 个键头和 2 个值头。每头维度为 $2048/16=128$，投影维度之和为 $(16+2+2)\times128=2560$。查询和键施加 RoPE 后，每组键值供 8 个查询头共享。由于各头的维度相同，动作查询可以直接与图像的键做内积。联合注意力的结果再由各自的输出投影映回相应的隐藏维度，动作前馈层只处理前 1024 维（[联合注意力](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L139)）。

> [!NOTE] 拆分注意力投影为何反而缩减动作专家参数
> 动作隐藏维从 WALL-X 的 2048 减半至 1024 后，单层动作专家新增独立 $Q,K,V,O$ 投影约 $4.72\text{M}$、门控前馈减半为 $6.29\text{M}$，合计约 $11.01\text{M}$，反而低于 WALL-X 仅拆分前馈时的 $12.58\text{M}$（矩阵权重比为 $7/8$），同时彻底隔离动作梯度对图文注意力的扰动。末尾补零至 2048 维仅用于共用 `[B,L,2048]` 序列张量，动作层只读写前 1024 维。

### 2.2 因果掩码与动作块的并行计算

记左补齐后的序列长度为 $L$。处理器采用左补齐，使不同长度的动作请求都以 $T$ 个连续动作查询结尾（这一右对齐布局也是第 4.2 节得以按统一分界 $P=L-T$ 批量切分并复用前缀 KV 缓存的前提）。多模态位置张量的形状为 `[3,B,L]`，仅对有效 token 编号：文本的三组坐标同步递增，图像的三组坐标分别表示时间、高度和宽度。这样，样本左侧的补齐长度不会改变有效 token 的 RoPE 编号（[多模态位置](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L432)）。

WALL-X 允许同一动作块内的查询双向交互，WALL-OSS 0.5 将文本的因果顺序延伸到整个动作块。设 $\mathbf P$ 为 token 有效性矩阵，$P_{bi}$ 表示第 $b$ 条样本的第 $i$ 个 token 是否有效，则查询 $i$ 读取键 $j$ 的条件为（[显式因果掩码](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L427)）：

$$
M_{bij}=\mathbf1[j\le i]\land P_{bi}\land P_{bj},
$$

因此，动作 1 可以读取动作 0，动作 0 无法读取动作 1，补齐 token 在查询端和键端均被屏蔽。每次求取速度场时，整块带噪动作已经给定，所有动作查询仍可在一次前向中并行计算。因果掩码限制的是每个查询可利用的信息，生成整块动作所需的前向次数由积分步数决定；与 WALL-X 的块内双向注意力相比，全序列统一因果掩码省去了混合掩码特例并天然隔离同序列多动作块，代价是靠前动作步在单次速度求值中无法读取靠后步的带噪姿态。

> [!NOTE] 显式掩码与 `is_causal`
> 底层注意力调用设置了 `is_causal=False`，因果约束由传入的 `attn_mask` 完整指定。该掩码同时包含下三角关系和两端的有效性条件。使用前缀 KV 缓存时，解码器只取对应动作查询的行，键仍覆盖图文前缀和整段动作。

## 3. 训练目标与损失细节

### 3.1 从预测速度到动作端点

记归一化的示范动作块为 $A$，与其同形的标准高斯噪声为 $\epsilon$。每条样本独立抽取一个流时间 $t$，块内所有控制步共享该值。加噪过程 `noisy_training_input` 在噪声与动作之间做线性插值，干净动作位于 $t=1$。带噪动作 $X_t$ 对 $t$ 的导数即为这条路径上的真实速度 $v^*$（[训练加噪](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L363)）：

$$
X_t=(1-t)\epsilon+tA,\qquad v^*=A-\epsilon.
$$

从 $X_t$ 到干净端点还剩 $1-t$ 的流时间。沿真实速度前进这段时间，恰好可以恢复 $A$。训练时，动作头根据观测、$X_t$ 和 $t$ 估计速度 $v_\theta$，再以该速度外推到同一端点。将预测端点 $\widehat A$ 与真实动作相减，可得端点误差与速度误差的关系（[端点重建与损失](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L701)）：

$$
\widehat A=X_t+(1-t)v_\theta,\qquad
\widehat A-A=(1-t)(v_\theta-v^*).
$$

对给定的速度误差，外推时间越长，预测端点偏离目标越远。将上式两边逐元素平方可知，以干净动作为监督目标，相当于按剩余流时间的平方加权速度误差。对每个有效动作分量，平方损失 $\ell$ 及其对预测速度的导数分别为：

$$
\ell=(1-t)^2(v_\theta-v^*)^2,\qquad
\frac{\partial\ell}{\partial v_\theta}=2(1-t)^2(v_\theta-v^*).
$$

> [!NOTE] 预测速度却按端点算损失的两层动机
> 若直接预测干净端点 $\widehat A_\theta$，推理换算速度 $v=(\widehat A_\theta-X_t)/(1-t)$ 在 $t\to 1$ 时会因除以极小值而放大误差；输出速度使第 4.1 节可直接按 $v_\theta$ 积分。同时，对固定 $(X_t,t,c)$（$t<1$），正因子 $(1-t)^2$ 不依赖 $(A,\epsilon)$，不改变最优速度场 $\mathbb E[v^*\mid X_t,t,c]$，仅将优化权重向高噪区间倾斜。

**数值示例**：取 $A=0.6,\epsilon=-0.4$，则真实速度为 1。若网络在两个时刻都预测 0.8，速度平方误差均为 0.04。在 $t=0.2$ 处，外推时间是 $t=0.8$ 处的 4 倍，因而端点平方误差及其对预测速度的梯度绝对值都是后者的 16 倍。

| $t$ | $X_t$ | $\widehat A$ | 速度平方误差 | 端点平方误差 |
|---|---:|---:|---:|---:|
| 0.2 | −0.2 | 0.44 | 0.04 | 0.0256 |
| 0.8 | 0.4 | 0.56 | 0.04 | 0.0016 |

> [!NOTE] 检查点中的预测量与损失空间
> 检查点的 `use_x_pred=false` 描述动作头的输出，`use_x_loss=true` 描述计算误差的空间。在 `WallOSS05Model.forward` 中，动作投影输出的 `velocity` 对应 $v_\theta$，外推得到的 `prediction` 对应 $\widehat A$，后者与示范动作逐元素比较。

### 3.2 流时间分布

不同噪声水平对训练的贡献还取决于相应流时间的采样频率。设 $u\sim\mathrm{Beta}(\alpha,\beta)$，令 $r=1-u$，以 $s$ 表示时间尺度，$\lambda$ 表示 `time_shift`。训练时，采样函数从 `noise_scheduler` 读取这些参数，再将 $r$ 映射到流时间（[`_sample_time`](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L850)）：

$$
f(r)=s\frac{\lambda r}{1+(\lambda-1)r},\qquad t=f(r).
$$

公开基础权重采用 $\alpha=1.5,\beta=1,s=0.999$，未设置 `time_shift` 时取 $\lambda=1$（[LeRobot 基础权重配置](https://huggingface.co/lerobot/wall-oss-0.5/blob/03ab102b8c258a5333a8313f38b17c52e49eb467/config.json)）。此时 $u$ 偏向较大的值，因而较小的 $t$ 更常出现。在这一高噪声区间，端点损失又赋予相同的速度误差更大权重。比较不同策略的训练曲线时，需同时考虑采样分布、损失空间和归约分母（参见 [[algorithms/foundations/objectives|学习目标]]）。

> [!NOTE] `time_shift` 对训练密度与推理步长的双向调节
> $f(r)$ 保持 $f(0)=0,f(1)=s$，中点处 $f(0.5)/s=\lambda/(\lambda+1)$。因 $t=1$ 为干净端，$\lambda>1$（如 $\lambda=3$ 时中点为 $0.75s$）将训练采样推向低噪区，并使第 4.1 节推理网格在高噪端跨步更大（首步 $0.25s$）、干净端更密（末步约 $0.036s$）；$0<\lambda<1$ 相反。默认 $\lambda=1$ 退化为 WALL-X 线性映射，且 $\mathbb E[(1-t)^2]\approx 0.43$。

### 3.3 混合批次的掩码与损失归约

动作监督先按样本筛选，再按时间步和自由度确定有效分量。模型只为实际含动作查询的样本计算端点误差，并检查每条此类样本的查询数是否恰好等于补齐后的动作长度 $T$。一个时间步参与训练须同时满足三个条件（[模型按行筛选](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L666)，[策略层时间掩码](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L883)）：

| 条件 | 判定依据 |
|---|---|
| 该步有有效动作分量 | `dof_mask` 在该步至少有一项为真 |
| 该样本要求预测动作 | `wall_oss_05.predict_actions` 为真 |
| 该步属于真实轨迹 | 若提供 `pad.time.action`，对应项须为假 |

将时间掩码沿动作维度广播，与自由度掩码逐元素相乘，记结果为 $W$。流损失按全批有效动作标量数归约（从而消除了 WALL-X 中回合末尾补齐帧参与损失、以及低自由度本体受固定分母稀释的问题）。文本分支将标签左移一位，仅对下一 token 标签不为 `-100` 的隐藏向量计算词表 logits，再取平均交叉熵。两项监督都存在时，默认总损失为（[文本交叉熵](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L636)，[策略层加权](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L919)）：

$$
\mathcal L_{\rm flow}=\frac{\sum W(\widehat A-A)^2}{\max(1,\sum W)},\qquad
\mathcal L=\mathcal L_{\rm flow}+0.1\mathcal L_{\rm text}.
$$

**数值示例**：设第一条样本只回答问题，第二条样本既回答子任务又预测 7 维动作，32 步中末 2 步为补齐帧。流损失的分母为 $30\times7=210$。若每个有效分量的端点误差均为 0.2，则流损失为 0.04。若两条样本中全部有效文本 token 的平均交叉熵为 1.5，则总损失为 $0.04+0.1\times1.5=0.19$。

> [!WARNING] 纯文本监督与全零动作掩码
> 即使配方只保留文本监督，`WallOSS05Policy.forward` 仍会读取 `batch[action]`，要求其形状为 `[B,H,26]`。这里 $H$ 是传入的动作步数。若 $H<T$，策略在时间轴上补零并关闭新增步的掩码；若 $H>T$，则直接报错。
>
> 有动作查询但 $W$ 全为零时，分母下限使流损失为零。若动作与文本两项损失都缺失，策略会报错。底层模型返回可用分项的未加权和，训练器实际使用策略层按 `flow_loss_weight` 和 `text_loss_weight` 重新组合的结果，两项权重默认为 1.0 和 0.1。

## 4. 推理与闭环执行

### 4.1 速度场的 Euler 积分

推理从 $X_0\sim\mathcal N(0,I)$ 出发，将均匀网格代入训练时的时间变换，令 $t_i=f(i/10)$。默认 $t_0=0,t_{10}=0.999$，每步增量为 0.0999。记 $X_i$ 为第 $i$ 次更新前在 $t_i$ 处的动作块，则 `generate_flow_action` 按下式执行 10 步显式 Euler 积分（[时间网格](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L348)，[采样实现](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L719)）：

$$
X_{i+1}=X_i+(t_{i+1}-t_i)v_\theta(X_i,t_i).
$$

训练时的外推与推理时的一步更新都从当前动作出发，区别在于所跨越的流时间。训练时用剩余时间 $1-t$ 估计端点，推理时只前进一个网格间隔，再重新估计速度。例如，$X_i=0.4,v_\theta=0.8$ 时，默认步长下的动作增量为 $0.0999\times0.8=0.07992$，更新后得到 $0.47992$。若用端点估计 $\widehat A$ 代替速度，更新式就会重复计入 $X_i$。

### 4.2 图文前缀的 KV 缓存

令 $P=L-T$，序列的前 $P$ 个 token 构成包含图像、指令和离散状态的前缀。前缀可复用的条件是各层的前缀查询只能读取前缀，与动作块内部是否双向可见无关。两版模型都满足这一条件，因此流时间和带噪动作的变化不会改变前缀的隐藏状态。WALL-OSS 0.5 在同一动作块的 10 次速度场求值中复用各层的前缀键和值，每轮只需重建动作嵌入及其键值（[缓存拼接](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L199)）。

```text
generate_flow_action(图像, 提示, 自由度掩码):
    检查 P ≥ 1，前 P 个 token 中没有动作，末尾 T 个 token 全为动作
    编码图像与文本，计算整条序列的多模态位置、RoPE 与因果掩码
    仅解码前 P 个 token，逐层保存前缀的键和值，各为 [B,2,P,128]
    X ← 标准高斯噪声 [B,T,26]
    for i = 0, ..., 9:
        用 X、t_i 和自由度掩码构造 T 个动作嵌入
        每层将本轮动作键值接在前缀键值之后，用 [B,T,P+T] 的掩码切片计算注意力
        v ← 将各动作查询的前 1024 维隐藏向量投影为 26 维速度
        X ← X + (t_{i+1} - t_i) × v
        丢弃本轮动作键值，保留原前缀 KV 缓存
    return X
```

以 $P=640,T=32$ 为例，10 次完整解码共处理 $10\times672=6720$ 个查询，复用前缀后降至 $640+10\times32=960$ 个。每个动作查询仍需读取前缀键值，因此查询数的降幅不能直接换算为推理加速比。可在固定初始噪声下对比两种计算的输出，并分别改变左补齐长度和输入图像，验证缓存的适用范围（[整序列参考计算与缓存对照](../../../lerobot/tests/policies/wall_oss_05/test_wall_oss_05.py#L825)）。

> [!NOTE] 查询数降为 1/7 为何不等于 7 倍加速
> 视觉编码器仍在前缀预填充前运行一次，不受解码器 KV 缓存影响。进入 10 步去噪后，每步虽仅处理 32 个动作查询，但在闭环常见的 $B=1$ 下仍需逐轮读取 36 层动作专家权重与前缀 KV 缓存（$P=640$、BF16 下约 $22.5\text{ MiB}$）并完成 32×672 注意力计算，使后缀时延更多受显存带宽与核启动开销制约。

### 4.3 动作队列与输出维度

整块接口 `predict_action_chunk` 每次根据当前观测重新建立前缀 KV 缓存，默认返回 `[B,32,26]`。单步接口 `select_action` 仅在队列为空时规划，将前 `n_action_steps` 步入队，每次调用弹出一步。默认执行 32 步后才使用新观测重规划。缩短入队长度可以提前修正轨迹，每次规划仍需 10 步积分。切换回合时调用 `reset()` 清空队列（[动作队列](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L983)）。

> [!NOTE] 反归一化前后的两次裁切
> 对第 1 节的 7 维动作，后处理先截取前 7 维，再按这 7 维的统计量恢复物理量。若另设 `postprocess_action_dim=6`，恢复物理量后会再截取前 6 维；设为 10 仍只得到 7 维。恢复旧检查点时，处理器会重新插入补齐和裁切步骤，并同步当前动作维度及相机映射（[`reconcile_wall_oss_05_processors`](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L517)）。

### 4.4 文本生成与分步决策

文本生成时，所有 token 均使用类型 0 的专家，词表输出头与输入嵌入共享权重。生成循环复用图像嵌入，每追加一个 token 就重新解码完整序列。动作采样的前缀 KV 缓存只在 `generate_flow_action` 内构造。公共接口 `generate_text` 默认贪心续写，温度为正时可配合 `top_p` 采样，最多生成 100 个新 token，返回一条字符串（[词表权重共享](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L415)，[文本生成循环](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L598)）。

联合训练时，动作查询可以读取示范中的真实子任务，普通动作请求则只包含当前传入的任务。若部署时也要按子任务分步决策，需先生成或提供子任务，再将其传入下一次动作请求。公共消息渲染器对 `vqa` 保留原问题，对 `next_subtask` 则使用配方中目标消息之前的上下文（参见 [[architecture/data/language|语言请求与训练标注]]）。

> [!NOTE] 无缓存文本生成与动作采样的开销落差
> `generate_text` 未复用 KV 缓存且每步走较重的类型 0 专家。在 $P=640$ 下续写 20 个子任务 token 需算 $\sum_{k=0}^{19}(640+k)=12\,990$ 次查询，约为生成整块 32 步动作（960 次）的 $13.5$ 倍；达 100 token 上限时升至约 $72$ 倍。故分层部署时宜仅在阶段切换或低频节拍生成子任务，避免与高频动作规划逐拍同步调用。

## 5. 实现细节与微调配置

### 5.1 预训练目标与检查点加载

技术报告区分三类预训练目标：离散动作预测通过词表监督向视觉语言主干传递梯度，多模态预测维持视觉语言能力，连续流匹配提供部署时的动作。LeRobot 0.7.2 的 `wall_oss_05` 配置只接受 `action_branch="flow"`。若任务需要 FAST 离散动作接口，应选择提供该分支的 WALL-X 及相应权重。

策略的 `wall_oss_05` 额外依赖包含 Transformers。模型结构由检查点中的 `vlm_config` 确定，权重通过标准策略加载流程恢复。`pretrained_name_or_path` 与 `tokenizer_revision` 指定处理器资源及其版本。只指定策略类型而缺少 `vlm_config` 时，视觉语言主干会在构建阶段报错（[额外依赖](../../../lerobot/pyproject.toml#L276)，[主干配置](../../../lerobot/src/lerobot/policies/wall_oss_05/configuration_wall_oss_05.py#L154)）。

| 微调项目 | 默认设置 |
|---|---|
| 参数精度 | 以 BF16 初始化，再将动作处理器与解码器的 RMSNorm 转为 FP32（[精度设置](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L813)） |
| 优化器与学习率 | AdamW，学习率 $5\times10^{-5}$（[优化参数](../../../lerobot/src/lerobot/policies/wall_oss_05/configuration_wall_oss_05.py#L111)） |
| 梯度范数裁剪阈值 | 1.0 |
| 学习率预热 | 1000 步 |

### 5.2 语言配方与训练管线

> [!WARNING] 配置类与公开基础权重的默认值不同
> `use_language_recipe` 在本地配置类中默认为 `true`，第 3 节所列公开基础权重的 `config.json` 中保存的值为 `false`。重建处理器时，只有配方存在，且该开关已开启或显式指定了 `recipe_path`，处理器才会渲染训练消息。

新一轮微调若配置了配方，训练脚本会依据当前配置和训练集统计量重建处理器；恢复训练时则沿用检查点保存的管线。若联合微调的日志持续只有流损失，可依次检查实际加载的配方开关、当前帧是否匹配子任务、截断后的目标区间是否仍有有效标签。若任务只需连续控制，应先核对 26 维向量中各有效分量的坐标含义、相机映射及分位数统计，再决定是否引入语言监督（[训练脚本](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L642)）。
