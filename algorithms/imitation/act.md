# ACT：条件变分动作块与时间集成

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/imitation/index|模仿学习卷]] · [[algorithms/imitation/diffusion|下一章：Diffusion Policy]]

ACT（Action Chunking with Transformers，见 [RSS 2023 论文](https://arxiv.org/abs/2304.13705) 与 [ALOHA 项目页](https://tonyzhaozh.github.io/aloha/)）面向高精度双手操作任务，用两项核心机制缓解传统单步行为克隆的误差累积与人类示教多模态问题：一是将预测单元从单步动作扩展为长度为 $K$ 的动作块（action chunking），通过缩短有效决策视界抑制复合误差；二是在训练阶段引入条件变分自编码器（CVAE），利用整段示范共享的潜变量区分不同示教风格。

在部署阶段，ACT 对环境扰动的响应速度取决于三个独立配置：训练预测长度 `chunk_size`（记为 $K$）、单次入队执行步数 `n_action_steps`（记为 $R$），以及时间集成系数 `temporal_ensemble_coeff`。在 LeRobot 0.7.2 的默认配置中，$K=100$、$R=100$ 且时间集成关闭（[configuration_act.py#L83](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L83)）。若控制频率为 50 Hz，这意味着模型每次规划 2 秒轨迹并在队列耗尽后才重新读取图像；若将 $R$ 降至 1，同一套权重即可每 20 ms 基于最新画面重新预测（前提是单次控制循环能在周期内完成），且训练目标长度仍保持 100 步不变。

## 1. 输入输出与数据契约

记当前数据帧为 $t$，动作维度为 $D$，状态维度为 $D_q$，批大小为 $B$。给定当前观测 $o_t$（包含机器人状态 $q_t$ 以及多路相机图像或环境状态），监督目标为从当前帧开始的连续 $K$ 步动作序列：

$$
A_t = [a_t, a_{t+1}, \ldots, a_{t+K-1}] \in \mathbb{R}^{K \times D}.
$$

根据观测与动作偏移定义及帧率换算规则，动作块的第 0 项直接对应当前帧 $t$ 的目标命令（[configuration_act.py#L168](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L168)，[factory.py#L73](../../../lerobot/src/lerobot/datasets/factory.py#L73)）。下表概括标准批次的张量规格与默认预处理规则：

| 字段 | 形状 | 语义与默认预处理 |
|---|---|---|
| `action` | $[B, K, D]$ | 目标动作块；默认均值-标准差归一化（[processor_act.py#L50](../../../lerobot/src/lerobot/policies/act/processor_act.py#L50)，[factory.py#L202](../../../lerobot/src/lerobot/processor/factory.py#L202)） |
| `pad.time.action` | $[B, K]$ | 布尔掩码，`True` 表示超出回合末尾的补齐位置 |
| `observation.state` | $[B, D_q]$ | 当前机器人本体状态；默认均值-标准差归一化 |
| 相机图像列表 | 每路 $[B, 3, H, W]$ | 按配置顺序传入列表；默认均值-标准差归一化 |

> [!WARNING] 两处易忽略的数据边界
> 1. **目标命令与电机回读混用**：若录制数据时将电机当前位置回读误存为同帧动作标签，$a_t$ 会逼近输入状态 $q_t$。此时若部署设 $R=1$，策略极易在原地停滞。排查时应先对齐一次明显的夹爪开合事件，分清下发命令与传感回读（详见 [[algorithms/training/actions|动作表示与时间对齐]]）。
> 2. **纯图像批次的隐含依赖**：配置校验仅要求提供图像或环境状态之一（[configuration_act.py#L164](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L164)），但模型内部在构造训练掩码与放置零潜变量张量时均直接读取 `batch[OBS_STATE].device`（[modeling_act.py#L439](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L439)，[modeling_act.py#L466](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L466)）。若输入批次缺少 `observation.state`，前向会触发键错误。

## 2. 模型结构与信息流

当同一观测对应多种可行轨迹（例如绕障碍物的不同路径）时，直接对单条动作块做逐坐标 $L_1$ 回归会得到各维的条件中位数，而不同坐标的中位数拼接后未必构成可行运动。ACT 通过条件变分架构分离“示范风格编码”与“条件轨迹解码”：训练时先由辅助编码器从真实动作块提取风格潜变量 $z$，再由主干 Transformer 结合观测与 $z$ 并行预测整段动作。

### 2.1 训练期的风格编码器（CVAE Encoder）

CVAE 编码器将可学习的 `[CLS]` token、当前机器人状态 $q_t$ 与 $K$ 步目标动作线性投影至隐藏维度 $d$，拼接为长度 $K+2$ 的序列并叠加固定正弦位置编码（[modeling_act.py#L416](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L416)）。注意力键填充掩码在动作掩码前补两个 `False`（沿用 PyTorch `key_padding_mask` 的真值约定，`False` 表示有效、`True` 表示忽略），保证 `[CLS]` 可以汇总全部有效目标步；相机图像与环境状态不进入该编码器，留给下游主干。

取 `[CLS]` 位置的输出经线性层映射为 $2L$ 维向量，前半段作为均值 $\mu$，后半段作为对数方差 $\ell = \log \sigma^2$。随后通过重参数化技巧采样单个 $L$ 维潜变量（[modeling_act.py#L448](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L448)）：

$$
q_\phi(z \mid q_t, A_t) = \mathcal{N}\bigl(\mu, \operatorname{diag}(e^\ell)\bigr), \qquad
z = \mu + \exp(\ell/2) \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I).
$$

其中 $\ell/2$ 将对数方差转换为对数标准差，使重建误差的梯度能够沿 $z$ 反向传播至 $\mu$ 与 $\ell$。默认潜空间维度 $L=32$，即整段 $100 \times 14$ 的双臂轨迹仅由 32 个随机分量概括，且该潜变量对所有动作预测位置共享。

> [!NOTE] 后验编码器为何略去图像且仅用 32 维潜变量
> 严格的条件后验写作 $q_\phi(z \mid o_t, A_t)$，但 ACT 仅向编码器输入 $(q_t, A_t)$ 而略去图像：该编码器在部署期会被丢弃，省去视觉 token 可大幅降低训练开销，且从 $q_t$ 出发的真实动作段 $A_t$ 已足以表征示范风格。因下游解码器已接收全部图像与状态，32 维潜变量无需压缩 $100 \times 14 = 1400$ 维轨迹细节，只需编码观测无法唯一确定的残余风格差异。

### 2.2 并行动作解码主干（CVAE Decoder）

主干 Transformer 的编码器与解码器共同承担 CVAE 解码器的角色——前者通过自注意力融合潜变量 $z$、状态与多路视觉特征，后者以 $K$ 个时间查询并行读出动作。为具体追踪各层张量形状，设 $B=8, K=100, D=14, d=512$，配备两台相机、有机器人状态且无环境状态，两路视觉主干输出的特征图尺寸均为 $15 \times 20$（[modeling_act.py#L470](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L470)，[modeling_act.py#L502](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L502)）：

| 中间张量 | 形状（序列轴在前） | 生成方式 |
|---|---|---|
| CVAE 编码器输入 | $[102, 8, 512]$ | `[CLS]` + 状态 + 100 步目标动作 |
| 潜分布参数 | $[8, 64]$ | `[CLS]` 输出经线性投影后平分为 $\mu, \ell$ |
| 单相机空间序列 | $[300, 8, 512]$ | 共享 ResNet `layer4` 特征经 $1 \times 1$ 卷积投影后展平空间维 |
| 主编码器输入 | $[602, 8, 512]$ | 潜变量 $z$ + 机器人状态 + 两路各 300 个空间 token（若有环境状态则为 603） |
| 解码器输入与查询 | $[100, 8, 512]$ 与 $[100, 1, 512]$ | 内容张量初始化为全零，位置查询来自可学习嵌入表 |
| 预测动作块 | $[8, 100, 14]$ | 交换前两轴后，各位置共享同一线性输出头 |

在解码器层中，可学习的时间位置嵌入既叠加到自注意力的查询与键上，也叠加到交叉注意力的查询上（[modeling_act.py#L647](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L647)）。由于首层解码器输入内容全为零，各时间步首次依据自身时间位置提取差异化观测信息发生在交叉注意力处。整段 $K$ 个动作在单次前向中并行输出，训练时无需将 $a_{t+j-1}$ 自回归地喂给第 $j$ 个位置。默认配置为主编码器 4 层、CVAE 编码器 4 层、解码器 1 层，该层数选择沿袭原实现实际生效的配置（[configuration_act.py#L107](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L107)）；在单层解码器且输入内容全为零时，首层自注意力收到的值向量对各位置完全一致，无法在动作步之间传递差异化特征，整段轨迹的时序连贯性主要来自各时间查询对共享编码器记忆（含统一 $z$）的交叉读取。

> [!NOTE] 多相机视角区分的几何特性
> 各相机共享同一 ResNet 主干，二维正弦位置编码在每幅特征图内部独立计算，模型未引入额外的相机编号嵌入。因此，在评估模式下若将两路同尺寸、已预处理的图像及其位置编码整体互换，主编码器输出仅发生相应重排，而交叉注意力对键和值同时重排后加权和保持不变。这意味着解码器依赖画面内容本身区分视角，无法仅凭列表先后消除完全对称画面的歧义。

## 3. 训练目标与损失细节

记 $m_{bj} \in \{0, 1\}$ 为有效时间步标志（`~pad.time.action`），所有动作误差均在归一化坐标中计算。单次前向的重建损失、KL 散度正则项与总损失分别为（[modeling_act.py#L146](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L146)）：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{rec}} &= \frac{\sum_{b,j,d} m_{bj} \bigl|\hat{A}_{bjd} - A_{bjd}\bigr|}{\max\!\bigl(1, D \sum_{b,j} m_{bj}\bigr)}, \\
\mathcal{L}_{\mathrm{KL}} &= \frac{1}{2B} \sum_{b=1}^{B} \sum_{i=1}^{L} \bigl(\mu_{bi}^2 + e^{\ell_{bi}} - 1 - \ell_{bi}\bigr), \\
\mathcal{L} &= \mathcal{L}_{\mathrm{rec}} + \beta \mathcal{L}_{\mathrm{KL}}.
\end{aligned}
$$

重建项采用 $L_1$ 损失，对应固定尺度的独立 Laplace 似然；KL 项将后验 $q_\phi(z \mid q_t, A_t)$ 约束向标准正态先验 $\mathcal{N}(0, I)$，默认权重 `kl_weight` 即 $\beta = 10$。两项损失的分母并不对称：$\mathcal{L}_{\mathrm{rec}}$ 按整批有效标量数平均，回合末尾有效步数较少的样本在重建项中占比更低；而 $\mathcal{L}_{\mathrm{KL}}$ 按样本数 $B$ 平均且沿潜空间维度 $L$ 求和，因此短尾样本在 KL 项中仍占完整一份，且增大潜空间维度 $L$ 会在逐维偏离不变时放大 KL 惩罚。

> [!NOTE] $\beta=10$ 在标准 ELBO 口径下的真实瓶颈强度
> 标准 ELBO 对 $K\times D$ 维独立 Laplace 似然求和，写作 $KD\,\mathcal{L}_{\mathrm{rec}}+\mathcal{L}_{\mathrm{KL}}$。ACT 对重建项取均值并对 KL 项乘 $\beta$，全有效时等效施加 $\beta_{\mathrm{ELBO}}=\beta KD$ 倍 KL 权重（$K=100,D=14,\beta=10$ 时达 $14{,}000$）。该强瓶颈迫使主干从观测解释轨迹，避免评估置零时失效；改动 $K$ 或 $D$ 也会按比例改变正则强度。

**数值示例（有效元素归一化与全元素归一化的差异）**：取 $B=2, K=3, D=2$。假设样本 1 三个时间步均有效，每步两维绝对误差之和依次为 $1, 2, 1$；样本 2 仅第 0 步有效，误差和为 $2$。LeRobot 按有效元素数归约得到 $\mathcal{L}_{\mathrm{rec}} = (1+2+1+2)/(4 \times 2) = 0.75$；原 ALOHA 代码将掩码乘误差后直接对全部 $BKD=12$ 个元素求均值，得到 $6/12 = 0.5$（[tonyzhaozh/act policy.py#L28](https://github.com/tonyzhaozh/act/blob/main/policy.py#L28)）。

若两条样本所有 $\ell=0$、仅样本 1 有一维 $\mu=1$，则本地 $\mathcal{L}_{\mathrm{KL}} = 1/(2 \times 2) = 0.25$，总损失为 $0.75 + 10 \times 0.25 = 3.25$。由此可见，即便两套实现设置相同的 $\beta$，数据集中填充帧的比例也会改变重建项与 KL 项的相对权重。

### 3.1 训练与评估期的潜变量差异

CVAE 编码器分支仅在同时满足 `use_vae=True`、处于训练模式且输入包含目标动作时启用（训练且开启 VAE 却缺少动作会触发断言；[modeling_act.py#L408](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L408)）。一旦切换到评估模式，即便批次中带有真实动作标签，主干也会直接接收先验均值 $z=0$。此时 `ACTPolicy.forward` 仍会计算并返回字典 `{"l1_loss": ...}`，但不再包含 KL 项，因此训练总损失与评估 $L_1$ 误差应分开解读。

这一设计直接解释了 $\beta$ 过小反而损害线上表现的现象：当 KL 约束过弱时，后验编码器可将大量未来轨迹信息压缩进 $z$，使训练重建误差大幅下降，但部署时固定输入 $z=0$ 却失去了这部分信息。此外，由于非线性解码器一般满足 $f(o, 0) \neq \mathbb{E}_z[f(o, z)]$，且推理端固定零向量而不重新采样 $z$，面对完全相同的观测时 ACT 不具备通过多次采样探索多条候选路径的机制（若需整段随机采样覆盖多模态，可对比阅读 [[algorithms/imitation/diffusion|Diffusion Policy]]）。

> [!NOTE] 评估期固定 $z=0$ 为何仍优于无 CVAE 的直接 $L_1$ 回归
> 无 CVAE 时，同一观测下的多条示范直接在动作空间拉扯，迫使网络输出各维中位数组合；引入 CVAE 后，后验编码器在训练期将不同示教风格分流至潜空间不同区域，使解码器对每个固定 $z$ 都能学到连贯轨迹。推理时固定先验均值 $z=0$ 而非每步采样，可在连续重规划中保持风格一致并避开先验低密度尾部，代价是放弃同观测下的多路径探索。

## 4. 推理与闭环执行

策略对外提供两个入口：`predict_action_chunk` 直接返回完整预测块 $[B, K, D]$（[modeling_act.py#L129](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L129)），而 `select_action` 维护内部执行状态并每次弹出当前步命令 $[B, D]$（[modeling_act.py#L104](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L104)）。直接调用前者会绕过后者的队列与集成状态。

`select_action` 根据 `temporal_ensemble_coeff` 分为两种执行模式：

- **队列模式（`temporal_ensemble_coeff=None`）**：动作队列为空时推理一次，截取前 $R$ 步入队并逐周期弹出；队列非空期间新观测不会触发重算。配置要求 $R \le K$，且观测历史长度固定为 1。
- **时间集成模式（实数系数 $c$）**：强制要求 $R=1$（若保留默认 $R=100$，配置构造阶段会直接拒绝；[configuration_act.py#L139](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L139)）。每步均预测完整 $K$ 步动作，并对指向同一物理时刻 $u$ 的多份历史预测做指数加权平均。注意 `c=0.0` 表示启用等权集成，而非关闭集成。

设当前物理时刻 $u$ 累积了 $n$ 份预测，按**生成时间从早到晚**记为 $p_0, \ldots, p_{n-1}$（即 $p_0$ 生成最早、对应当时预测块中较远的位置，$p_{n-1}$ 为当前帧刚生成的首步预测）。输出均值及在线增量更新公式为：

$$
w_i = e^{-c i}, \qquad W_n = \sum_{i=0}^{n-1} w_i, \qquad
\bar{p}_n = \frac{\sum_{i=0}^{n-1} w_i p_i}{W_n}, \qquad
\bar{p}_{n+1} = \frac{W_n \bar{p}_n + w_n p_n}{W_n + w_n}.
$$

由此可见，**正系数 $c>0$ 赋予较早生成的预测更高权重**，使轨迹更平滑但会拖慢对突发扰动的响应；负系数则偏向最新预测。

> [!NOTE] 正系数为何偏向旧预测以及典型取值下的滞后量级
> 与常见指数滑动平均相反，ACT 令 $c>0$ 优先信任较早预测以锚定既有轨迹、抑制逐帧抖动，并要求 $R=1$ 以维持固定节拍的对角线追加。取 $c=0.01,K=100$，稳态下 $w_0=1$、$w_{99}=e^{-0.99}\approx 0.37$、权重和 $W_{100}\approx 63.53$：最新一帧仅占约 $0.6\%$，最近 10 帧合计仅约 $6.1\%$，因此在突发扰动下滞后明显。

**对角线对齐示例**：设 $K=3$，策略在时刻 $0, 1, 2$ 分别输出 `[1, 2, 3]`、`[4, 5, 6]`、`[7, 8, 9]`。指向时刻 2 的三份候选沿时间矩阵对角线依次为 `3, 5, 7`（不能把时刻 2 的输出 `[7, 8, 9]` 混在一起平均，因为它们对应时刻 $2, 3, 4$）。当 $c = \ln 2$ 时权重为 $1, 1/2, 1/4$，加权结果为 $29/7 \approx 4.14$；$c=0$ 得 $5$；$c = -\ln 2$ 得 $41/7 \approx 5.86$。

在实现上，在线集成器维护尚未执行的各未来时刻均值与计数，每步将新预测块的前 $K-1$ 项并入已有均值、末项追加为新列并弹出首列，持久状态空间复杂度为 $O(BKD)$（[modeling_act.py#L229](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L229)）。每个新回合开始前必须调用 `reset()` 清空队列或集成缓存，且批量推理时各机器人在批维度中的排列顺序须保持一致（[modeling_act.py#L96](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L96)）。

## 5. 实现细节、局限与实验对照

原论文第 VI 节与图 9 报告了两组值得区分的消融结果（[RSS 2023 论文第 10 页](https://www.roboticsproceedings.org/rss19/p016.pdf#page=10)）：第一组在关闭时间集成的前提下为不同 $K$ 分别重新训练，两个仿真任务（各含脚本与人类示教共四种设置）的平均成功率随 $K$ 从 $K=1$ 的 1% 升至 $K=100$ 的 44%，继续增大则略有回落；第二组移除 CVAE 后，脚本示教任务几乎不受影响，而人类示教下的汇总成功率从 35.3% 骤降至 2%。需注意，第一组改变的是训练视界 $K$；若只在部署期调节 $R$，则可单独隔离重规划频率的影响。此外，ALOHA 项目页演示采用 50 Hz、90 步动作块，而 LeRobot 本地默认采用 100 步。

> [!NOTE] 两组消融背后对应的失效机理
> $K$ 增大初期通过减少决策次数并跨过人类示教中的短暂停顿显著抑制复合误差，但关闭时间集成并整块开环执行时，过长的视界会同时拉大视觉反馈间隔并增加远期预测不确定性，因而 $K>100$ 后成功率回落。脚本示教在同一状态下近乎确定（单峰），移除 CVAE 影响甚微；人类示教含节奏起伏与多路径差异，缺少潜变量分流时 $L_1$ 回归会退化为不可行的条件折中。

在真机或仿真中遇到“平移平稳但接触瞬间错位”时，可在固定初始状态与扰动时刻下按以下三组对照逐一归因：

1. **隔离重规划间隔**：固定权重与 $K$ 并关闭时间集成，比较 $R=K$、短前缀与 $R=1$，记录扰动发生到夹爪首次修正之间的控制周期数、单次前向耗时与接触成功率。若修正总发生在队列耗尽之后，瓶颈在于执行间隔过长。
2. **隔离时间集成滞后**：固定 $R=1$，对比关闭集成、$c=0$ 与正负等幅系数，统计接触前动作二阶差分及扰动后的最大横向偏差。若平滑度提升而偏差增大，说明旧预测权重拖慢了纠偏；对二值或离散开合的夹爪命令，还需检查加权均值经阈值化后的落点。
3. **隔离潜变量与观测历史**：固定执行规则重新训练，比较 `use_vae=False` 与多组 $\beta$，分列记录训练重建误差、每维 KL、评估期零潜变量误差及绕障方向。若仅在训练后验开启时才能分清左右方向，应先核查单帧观测是否包含足以区分目标或运动方向的信息；当单帧观测存在马尔可夫歧义（例如难以区分正在接近还是远离物体）时，可对比引入观测历史的 [[algorithms/imitation/vqbet|VQ-BeT]]。
