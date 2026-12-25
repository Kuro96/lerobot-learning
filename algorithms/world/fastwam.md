# Fast-WAM：视频与动作的双路流匹配及首帧 KV 缓存

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/world/lawam|下一章：LaWAM]]

Fast-WAM（[Yuan 等，2026](https://arxiv.org/abs/2603.16666)）是一种通过流匹配联合预测未来视频与动作块的世界动作模型。两路损失共同训练视频专家，动作专家只从首帧提取视觉条件。在 LeRobot 0.7.2 中，`FastWAMPolicy.predict_action_chunk` 每次规划只运行一次视频主干，随后复用首帧 KV 缓存生成动作，无需对未来视频去噪（[modeling_fastwam.py#L309](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L309)）。

## 1. 输入输出与数据契约

设数据集在每个控制时刻记录一幅图像，动作 $a_0$ 是从观测 $I_0$ 出发的第一条控制命令。连续执行 32 步动作，对应的视觉变化从 $I_0$ 延续至 $I_{32}$。由于窗口同时包含起点与终点，原始图像共 33 帧；按每 4 步动作采样一帧计算，模型实际接收 9 帧图像（[configuration_fastwam.py#L213](../../../lerobot/src/lerobot/policies/fastwam/configuration_fastwam.py#L213)，[configuration_fastwam.py#L500](../../../lerobot/src/lerobot/policies/fastwam/configuration_fastwam.py#L500)）。

| 参数 | 默认值 | 含义与时间偏移 |
|---|---:|---|
| `num_video_frames` | 33 | 原始窗口帧数 $N$，包含首帧 |
| `action_video_freq_ratio` | 4 | 图像采样间隔 $r$，图像偏移为 `0,4,8,…,32` |
| `action_horizon` | 32 | 动作块长度 $H$，动作偏移为 `0,1,…,31` |
| `n_action_steps` | 32 | 每次规划后入队执行的步数，最多为 $H$ |
| `action_dim` / `proprio_dim` | 7 / 8 | 每步动作维度与本体状态维度 |

> [!WARNING] 时间维度的整除条件与物理时长
> 采样后的帧间转移数 $(N-1)/r$ 必须是 4 的整数倍，且能整除 $H$。若窗口改为 25 帧、间隔仍为 4，则只有 6 次转移，视频编码器无法按每 4 次一组压缩。若仅将 $H$ 改为 16，原来的 8 次转移仍满足整除条件，但动作只覆盖视频时长的一半。需要两路同步时，应同时核对采样频率与时间偏移（[configuration_fastwam.py#L447](../../../lerobot/src/lerobot/policies/fastwam/configuration_fastwam.py#L447)）。

记批大小为 $B$。训练时可直接传入多路图像与任务指令，也可提供已拼接的 `video` 和预计算的 `context`、`context_mask`。当前状态 `[B,8]` 和动作块 `[B,32,7]` 默认按均值和标准差归一化。图像像素保留在 `[0,1]`，视频与单帧均在进入 Wan 变分自编码器（VAE）时映射到 `[-1,1]`（[modeling_fastwam.py#L252](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L252)，[modular.py#L1308](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1308)）。

> [!WARNING] 单帧输入会产生静止的视频监督
> 构造训练样本时，若每路相机只提供四维单帧张量，拼接函数会沿时间轴复制同一幅图像，得到形状符合要求的 9 帧视频。此时视频专家学习的是重现静止画面。排查视频损失异常时，可先检查第 0 和第 8 个采样帧是否分别来自原始窗口的首尾两帧（[modeling_fastwam.py#L584](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L584)）。

## 2. 模型结构与信息流

### 2.1 视频、动作与条件序列

视频专家与动作专家各用一个扩散 Transformer（DiT）处理本分支的输入。视频分支先压缩时间和空间，再将各时间步的特征图划分为图像块；动作分支则为每个控制步保留一个 token。以两台相机和默认窗口为例，9 帧图像经 VAE 编码后，视频潜变量的时间轴只有 3 步：首帧独占一步，其余 8 帧分成两组。

| 处理阶段 | 张量形状 | 变换 |
|---|---|---|
| 双相机拼接 | `[B,3,9,224,448]` | 每路缩放至 $224\times224$，按相机键排序后沿宽度拼接 |
| Wan VAE | `[B,48,3,14,28]` | 高、宽各缩小 16 倍，首帧之后每 4 帧压缩为一个时间步（[adapters.py#L38](../../../lerobot/src/lerobot/policies/fastwam/wan/adapters.py#L38)） |
| 视频 DiT | `[B,294,3072]` | 每个时间步按 $2\times2$ 划分特征图，得到 $7\times14=98$ 个视觉 token（[video_dit.py#L774](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L774)） |
| 动作 DiT | `[B,32,7]` → `[B,32,1024]` | 将每步带噪动作独立投影至 1024 维（[modular.py#L142](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L142)） |

> [!NOTE] 首帧独占时间步是部署剪枝的编解码前提
> Wan VAE 将首帧单独编为第 0 个时间步、后续每 4 帧合为一步，使时间潜帧数为 $1+(9-1)/4=3$。这一设计避免首帧潜变量混入后续帧信息（与 [[algorithms/world/jepa|VLA-JEPA]] 编码器侧的跨帧混叠不同），保证部署时仅编码单帧所得的视觉条件与训练时 9 帧视频的首步潜变量分布一致，也是第 1 节要求 $(N-1)/r$ 为 4 的整数倍的结构根源。

任务指令与本体状态共同构成交叉注意力的条件序列。文本编码长度默认为 128，输入构造函数 `build_inputs` 取第 0 帧状态，将其投影至 4096 维，作为一个 token 追加到文本序列末尾。所得条件张量形状为 `[B,129,4096]`。两个专家分别通过交叉注意力读取这 129 个 token，混合自注意力的序列长度仍为 $294+32=326$（[modular.py#L1416](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1416)）。

> [!NOTE] 文本填充与交叉注意力
> 分词器 `WanTokenizer` 按指定上限截断或补齐指令，其词表须与文本编码器的嵌入表匹配。默认编码路径会将填充 token 的嵌入置零，再将上下文掩码全部设为可见。因此，交叉注意力仍在固定长度的条件序列上计算权重（[components.py#L91](../../../lerobot/src/lerobot/policies/fastwam/wan/components.py#L91)，[modular.py#L1266](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1266)）。

### 2.2 混合自注意力与首帧的独立性

两个专家的隐藏维度分别为 3072 和 1024，但每层都将查询、键和值投影到相同的注意力空间，维度为 $24\times128=3072$。因此，两路的 $Q,K,V$ 可分别沿序列维拼接，共同计算一次带掩码的自注意力，再按原序列长度拆分结果，由各自的输出投影、交叉注意力和前馈层继续处理（[configuration_fastwam.py#L63](../../../lerobot/src/lerobot/policies/fastwam/configuration_fastwam.py#L63)，[modular.py#L357](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L357)）。

将训练序列分成三组：$C$ 表示干净首帧的 98 个视觉 token，$F$ 表示带噪未来视频的 196 个视觉 token，$A$ 表示 32 个带噪动作 token。下列矩阵按查询所在的组分行，按键所在的组分列，1 表示对应子矩阵中的所有查询都可读取该组的全部键，0 表示整组不可见：

$$
\begin{array}{c|ccc}
 & C & F & A\\ \hline
C & 1 & 0 & 0\\
F & 1 & 1 & 0\\
A & 1 & 0 & 1
\end{array}
$$

视频内部采用 `first_frame_causal` 掩码，首帧只能读取自身，之后两个时间步可以相互读取，也都能读取首帧。联合掩码 `_build_mot_attention_mask` 进一步规定，视频查询无法读取动作，动作查询可读取首帧和整个动作块。因此，各步动作可以相互协调，而来自视频的直接条件仅限于首帧（[video_dit.py#L744](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L744)，[modular.py#L1467](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1467)）。

在默认的 `action_conditioned=false` 配置下，记指令与当前状态构成的条件为 $c$，视频和动作的流时间分别为 $t_v,t_a$。首帧潜变量保持干净，其全部 token 的流时间固定为 0（[video_dit.py#L789](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L789)）。固定两路噪声和流时间后，记第 $l$ 层的三组输入为 $C_l,F_l,A_l$，相应的更新函数为 $g_l,f_l,h_l$，则有：

$$
\begin{aligned}
C_{l+1}&=g_l(C_l,c,0),\\
F_{l+1}&=f_l(F_l,C_l,c,t_v),\\
A_{l+1}&=h_l(A_l,C_l,c,t_a).
\end{aligned}
$$

> [!NOTE] 剪除未来视频与复用首帧缓存分别依赖的条件
> 递推式中的两项部署收益依赖不同约束。剪除未来视频 $F$ 要求动作既不直接读 $F$（$A$ 行 $F$ 列为 0），也不经首帧跨层间接读 $F$（$C$ 行 $F$ 列为 0）。在 10 步动作积分中复用首帧 KV 缓存，还要求首帧不读动作（$C$ 行 $A$ 列为 0）且首帧流时间固定为 0，否则每步 $t_a$ 或带噪动作变化都会改变 $C_l$。

从第 0 层开始递推，任意一层的 $C_l$ 都只依赖首帧和条件 $c$，与未来视频、动作噪声及两路流时间无关。再由第三式可知，给定同一组条件，计算 $A_l$ 只需逐层读取首帧和动作分支自身的表示。因而，省略未来视频分支不会改变动作预测所用的视觉条件，各层的首帧键和值也可以在动作积分前一次算出。

> [!WARNING] 跨层传播可能引入间接依赖
> 若只屏蔽 $A$ 行、$F$ 列，却开放 $C$ 行、$F$ 列，第一层的 $C_1$ 就能读取 $F_0$，第二层动作再通过 $C_1$ 间接获得未来信息。此时省略未来帧会改变动作条件。因此，`infer_action` 要求掩码模式为 `first_frame_causal`（[modular.py#L2116](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L2116)）。类似的间接依赖也见于 [[algorithms/world/jepa|VLA-JEPA 的视频编码器]]。

> [!NOTE] 示范动作对视频生成的条件作用
> 上述矩阵描述的是混合自注意力。启用 `action_conditioned=true` 后，视频专家还会将示范动作编码并追加到交叉注意力的条件序列，按时间分组供未来视频 token 读取。首帧查询仍无法读取这些动作，因此首帧表示保留了上述独立性（[video_dit.py#L812](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L812)）。

## 3. 训练目标与损失细节

### 3.1 两路流时间与速度场目标

训练时，视频分支与动作分支独立采样流时间和高斯噪声。记 $x$ 为干净的视频潜变量或动作块，$\epsilon$ 为同形状的标准高斯噪声，$s$ 为时间偏移系数。连续调度器先将均匀随机变量 $u$ 映射为噪声比例 $\sigma$，再从数据到噪声做线性插值，以插值结果对 $\sigma$ 的导数作为监督速度（[modular.py#L1531](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1531)，[video_dit.py#L105](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L105)）：

$$
u\sim U(0,1),\quad \sigma=\frac{su}{1+(s-1)u},\quad
x_\sigma=(1-\sigma)x+\sigma\epsilon,\qquad v^\star=\epsilon-x.
$$

两路默认均取 $s=5$，输入模型的流时间为 $1000\sigma$。例如，当 $u=0.5$ 时，$\sigma=5/6$，干净样本在插值中的系数仅为 $1/6$。视频分支在加噪后将首帧潜变量恢复为原值，并在计算损失时排除首帧；动作分支对完整的 32 步动作加噪，再根据有效步掩码计算损失。

> [!NOTE] 论文与 LeRobot 的时间采样差异
> Fast-WAM 论文的实验设置采用 logit-normal 时间分布。LeRobot 0.7.2 从均匀分布采样，再用上式的有理函数变换得到噪声比例。复现训练损失曲线时，应记录两路调度器实际采用的采样分布和偏移系数。

### 3.2 有效时间步与损失归约

两路速度预测都以均方误差（MSE）为目标。视频分支先沿通道和两个空间维度求均值，动作分支先沿动作维度求均值，再分别对每条样本的有效时间步求平均。记所得误差为 $\overline{e}_v,\overline{e}_a$。两路的有效步数分别计数，分母下限均为 1，因此某一路全部填充时，该路对样本损失的贡献为零。

| 分支 | 时间掩码 | 有效步判定 |
|---|---|---|
| 视频：多相机合并 | 每路 `[B,9]` → `[B,9]` | 对各相机的填充标志取逻辑或，任一路填充即将该采样帧记为填充（[modeling_fastwam.py#L603](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L603)） |
| 视频：时间压缩 | 去掉首帧后 `[B,8]` → `[B,2]` | 每组 4 个采样帧全部填充时，才排除视频潜变量中对应的时间步（[modular.py#L1514](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1514)） |
| 动作 | `pad.time.action`，形状 `[B,32]` | 逐步排除填充项，保留其余动作步 |

记 $\sigma_v,\sigma_a$ 为两路噪声比例，$w_v,w_a$ 为相应的时间权重，$\lambda_v,\lambda_a$ 为两项损失的系数。损失系数在训练期间保持固定，时间权重则随噪声比例变化。由于两路独立采样流时间，同一条示范的视频与动作误差通常具有不同的时间权重。每条样本的总损失为：

$$
L=\lambda_v w_v(\sigma_v)\overline{e}_v+
  \lambda_a w_a(\sigma_a)\overline{e}_a.
$$

两路时间权重 $w$ 均从 $\exp[-2(\sigma-0.5)^2]$ 出发，先减去该函数在调度网格上的最小值，再除以平移后的网格均值与微小常数之和。两项 $\lambda$ 默认为 1。训练默认在批内取均值，`reduction="none"` 则返回形状为 `[B]` 的逐样本损失。日志中的 `loss_video` 和 `loss_action` 均已计入时间权重和损失系数（[modular.py#L1714](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1714)）。

> [!NOTE] 时间偏移 $s=5$ 与钟形权重 $w(\sigma)$ 的联合效果
> 在 $s=5$ 映射下，采样密度 $p(\sigma)=5/(5-4\sigma)^2$ 在 $\sigma=1$ 处为 $\sigma=0$ 处的 25 倍，且 $\Pr(\sigma>0.5)=5/6$，将样本推向高噪端。$\exp[-2(\sigma-0.5)^2]$ 在 $\sigma=0.5$ 处取峰值 1，在 $\sigma=0,1$ 取极小值 $e^{-0.5}\approx0.607$。减去网格最小值后两端权重归零，与 $s=5$ 配合将有效梯度集中在中高噪声带。

### 3.3 视频监督对首帧表示的影响

混合自注意力中，未来视频查询和动作查询都能读取首帧的键和值。反向传播时，两路误差沿这些共同的键和值回传，更新生成首帧表示的参数。即使某一层的未来视频查询很少关注首帧，首帧与未来帧仍共享视频投影和前馈层权重。因此，视频监督可以通过参数更新改变后续样本的 $C_l$，同时保持单次前向中动作对未来视频的独立性。

> [!NOTE] 两组消融设置分别隔离的训练因素
> 默认联合训练下，视频专家同时接收未来视频损失与动作损失的梯度。将 `lambda_video` 置零仅去掉视频预测监督，动作损失仍经首帧键值更新视频专家，用于隔离“视频联合监督”相对纯动作微调的增益；而 `freeze_video_expert=true` 阻断两路梯度，用于评估仅凭预训练视频表征能否支撑下游动作头。

| 消融设置 | 对视频专家的影响 |
|---|---|
| `lambda_video=0` | 视频损失对总损失的直接贡献为零，动作损失仍可更新视频专家 |
| `freeze_video_expert=true` | 冻结视频专家本体及各 `MoTLayer` 持有的视频块，两路损失均无法更新这些参数（[modeling_fastwam.py#L85](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L85)） |

> [!NOTE] 消融设置与训练显存
> 两种设置都保留视频前向计算。训练时先生成两路预测并计算各自的损失，最后才乘以损失系数。因此，估算冻结视频专家带来的显存收益时，应将可省去的参数梯度、优化器状态与视频前向仍需的张量分开计算（[modular.py#L1696](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1696)）。

## 4. 推理与闭环执行

### 4.1 首帧预填充与动作积分

每次预测动作块时，策略先取得当前时刻的相机拼图，再将批次拆成单条样本，逐一调用 `infer_action`。原生接口接受两种互斥的语言输入：直接提供 `prompt`，或同时提供预计算的 `context` 与 `context_mask`。无论文本来自哪条路径，每次规划都要将最新的本体状态追加到条件序列中（[modular.py#L1927](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1927)）。

> [!NOTE] 文本缓存的复用范围
> 策略只缓存最近一条指令及其文本嵌入和掩码。连续动作块使用相同指令时可复用文本嵌入；若指令依次为 `A → B → A`，最后一次 A 需要重新编码。`reset()` 会清空缓存。与 [[algorithms/world/praxis|Praxis 的多条指令缓存]] 相比，单条缓存占用的空间固定，命中取决于相邻指令是否相同（[modeling_fastwam.py#L242](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L242)，[modeling_fastwam.py#L228](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L228)）。

首帧 KV 缓存的复用范围是一次动作块预测。视频主干在预填充阶段逐层保存 98 个首帧 token 的键和值。此后每轮积分只需计算 32 个动作查询，每个查询可读取 98 个首帧 token 和 32 个动作 token。因此，动作分支只取联合掩码的最后 32 行，得到 `[32,130]` 的注意力掩码（[modular.py#L867](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L867)，[modular.py#L984](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L984)）。

```text
predict_action_chunk(当前图像, 文本条件, 当前状态, 可选噪声):
    对批内每条样本：
        c ← 文本嵌入与当前状态投影拼接
        首帧拼图 → Wan VAE → 视频分块投影 → 98 个视觉 token
        在条件 c 下运行一次视频主干，保存各层首帧 K、V
        为每个动作层准备固定的首帧 K、V
        X ← 给定噪声，或按种子采样的 [1,32,7] 标准高斯噪声
        依次遍历 10 个积分区间 (σk, σk+1)：
            以 X、1000σk 和 c 为输入，逐层计算动作 Q、K、V
            各层用动作 Q 读取 [固定首帧 K、V；当前动作 K、V]
            X ← X + (σk+1 − σk) × 预测速度
        保存该样本的 32 步动作
    沿批维度拼接，返回 [B,32,7]
```

推理时，调度器将移位后的噪声级别从 1 排到 0，因而相邻两点之差为负，积分方向与 [[algorithms/world/jepa|VLA-JEPA]] 相反（[video_dit.py#L37](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L37)）。以一维数据 $x=0.2$、初始噪声 $\epsilon=1.2$ 为例，沿训练插值直线的理想速度为 1。在 $s=5$ 映射下，导数 $\mathrm d\sigma/\mathrm du=5/(1+4u)^2$ 在近噪声端较小、近干净端较大，因此推理步长呈前密后疏分布；尽管各步长度不同，步长之和仍为 $-1$，故从 1.2 出发积分恰好回到 0.2。

> [!NOTE] 策略默认值与原生推理接口
> 策略默认传入 `num_inference_steps=10` 和 `inference_seed=42`，将原生接口的 20 步改为 10 步。论文中的视频主干单次前向对应一次首帧预填充。尽管 `infer_action` 接收 `negative_prompt` 和 `text_cfg_scale`，每步只计算一次条件速度，未合成正负两路速度（[configuration_fastwam.py#L258](../../../lerobot/src/lerobot/policies/fastwam/configuration_fastwam.py#L258)，[modular.py#L2170](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L2170)）。

### 4.2 动作队列与可选视频生成

单步控制接口 `select_action` 在队列为空时预测完整动作块，将前 `n_action_steps` 步入队，此后每个控制周期返回一步 `[B,7]` 动作。默认执行 32 步后才根据最新观测重新规划。评估控制响应时，可分别测量首帧预填充、动作积分和队列执行的耗时。减少积分步数可降低单次规划开销，缩短入队步数则使新观测更早参与下一次规划（[modeling_fastwam.py#L364](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L364)）。

> [!WARNING] 预测视频与动作的依赖方向
> 启用 `return_predicted_video` 后，策略先生成动作块，再单独调用 `infer_video` 对未来视频去噪并解码。默认 `action_conditioned=false` 时，视频分支会丢弃传入的动作。因此，即使预测画面显示积木移入碗中，这一结果也可能仅来自当前观测与指令（[modular.py#L2252](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L2252)）。若任务要求策略在生成动作时显式读取预测的未来帧，可参见 [[algorithms/world/longwam|Long-WAM 的 IDM 与 CoD]]。

## 5. 实现细节、局限与实验对照

### 5.1 注意力计算量与缓存显存

固定动作积分步数为 10，可以用每层、每个注意力头的稠密分数矩阵元素总数，分别估算省去未来视频和复用首帧表示的收益。省去未来视频使每步序列长度从 326 降至 130（分数项缩减约 6.29 倍）；进一步缓存首帧后，98 个首帧查询只计算一次，积分循环内仅保留 32 个动作查询（再缩减约 3.30 倍，合计约 20.76 倍）。

| 计算方式 | 分数矩阵元素总数 |
|---|---:|
| 对照一：每步重算视频潜变量的全部 3 个时间步和动作 | $10\times326^2=1{,}062{,}760$ |
| 对照二：每步重算首帧和动作 | $10\times130^2=169{,}000$ |
| LeRobot 默认：首帧预填充一次，动作更新十次 | $98^2+10\times32\times130=51{,}204$ |

首帧 KV 缓存的显存占用取决于键和值各自的数据类型。对单条样本，若两者均为 BF16，30 层缓存约占 34.45 MiB。LeRobot 的视觉键在施加三维 RoPE 后显式转为 FP32，每个元素占 4 字节（[video_dit.py#L439](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L439)，[model.py#L61](../../../lerobot/src/lerobot/policies/fastwam/wan/model.py#L61)）。若值投影仍为 BF16，每个元素占 2 字节，则首帧缓存的数据量为：

$$
30\times98\times3072\times(4+2)\ {\rm bytes}\approx51.68\ {\rm MiB}
$$

> [!NOTE] 峰值显存与端到端耗时
> 默认开启的 `fp32_attention` 会在计算注意力时将输入转为 FP32，编译分支还会复制缓存以保留稳定的缓冲区，两者都会影响临时显存占用（[video_dit.py#L87](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L87)）。估算端到端耗时还需计入投影、前馈层、文本和 VAE 编码，以及批量推理时逐样本调用核心模型的开销。

### 5.2 Faster-WAM 的跨层 KV 融合

Fast-WAM 的 30 个动作层各自读取同层的视频缓存。若直接将动作专家缩减至第一层，它就只能读取视频主干第一层的表示。Faster-WAM（[Ma 等，arXiv:2608.02365](https://arxiv.org/abs/2608.02365)）通过 `LiteKVFusion` 保留浅层动作专家对全部视频层的访问能力。具体而言，每个动作层 $j$ 的每个注意力头 $h$ 都学习一组沿视频层 $\ell$ 归一化的权重，键和值共享这组权重（[modular.py#L628](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L628)）：

$$
\beta_{jh\ell}=\operatorname{softmax}_{\ell}(\alpha_{jh\ell}),\qquad
(\widehat K_{jh},\widehat V_{jh})=\sum_{\ell=1}^{30}\beta_{jh\ell}(K_{\ell h},V_{\ell h}).
$$

以单层动作专家、24 个注意力头为例，融合模块只需增加 $1\times24\times30=720$ 个标量参数。所有 $\alpha_{jh\ell}$ 初值均为零，故每个视频层的初始权重均为 $1/30$。每个动作块只融合一次，单层动作专家在各轮去噪中复用同一对融合结果。融合期间仍需保存原始 30 层的键和值及堆叠求和的临时张量，因此峰值显存不会随动作层数等比例下降（[modular.py#L690](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L690)）。

> [!NOTE] 跨层浅融合为何能支撑单层动作专家
> Fast-WAM 的第 $j$ 层动作专家只能读取同层视频键值，直接裁减至 1 层会丢失深层视频的语义与长程动态。`LiteKVFusion` 为每个动作头学习跨 30 个视频层的归一化权重 $\beta_{jh\ell}$，使单层内的 24 个头可按需分工聚合浅层几何与深层语义，仅增 720 个标量；键与值共享同一组 $\beta_{jh\ell}$，则保证融合后的键值仍对齐于相同的视频层混合。

| 配置项 | 对动作专家的影响 |
|---|---|
| `lite_kv_fusion` | 将 30 层视频 KV 缓存按头加权融合，为各动作层分别构造条件 |
| `retracted_1d_rope` | 先撤销融合键上的视频时空 RoPE（各视频层共用同一线性旋转，故融合后逆旋转等价于先逆旋转再融合，并消去动作查询所无的二维空间相位），再按一维时间轴编码。动作可见的首帧位于时间 0（旋转角为 0），重新旋转等价于恒等映射，因此实现中只需传入视频频率和网格（[modular.py#L942](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L942)） |
| `world_model_only_conditioning` | 移除动作专家的文本交叉注意力，语言与状态仅通过视频 KV 缓存影响动作 |

> [!WARNING] 浅层动作专家的配置与权重迁移
> 动作专家的层数不能超过视频主干。两者层数不同时必须启用 `lite_kv_fusion`，`retracted_1d_rope` 也依赖该选项。用标准 Fast-WAM 检查点初始化浅层版本时，须保持视频层数不变并设置 `strict=False`。加载器保留形状兼容的权重及前几个动作层，新建融合参数，随后需要重新微调（[configuration_fastwam.py#L354](../../../lerobot/src/lerobot/policies/fastwam/configuration_fastwam.py#L354)，[modeling_fastwam.py#L145](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L145)）。
