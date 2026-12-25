# 从动作块到 VLA 强化微调：沿四篇论文读 LeRobot

[[../index|书架]] · [[notes/index|学习笔记]] · [[overview|入门导论]] · [[algorithms/index|算法书]] · [[architecture/index|架构书]]

本文以“电池入槽”作为贯穿案例串联四篇代表性工作：假设机械臂夹持电池接近卡槽，第 40 帧在画面上已基本对齐，第 41 帧显示电池偏右，而机械臂仍继续向下压入。围绕这一闭环场景，阅读主线聚焦两个核心问题：其一，策略何时将新观测纳入决策以修正轨迹；其二，当操作者介入将电池向左微调后，这次纠正如何在后续训练中改变策略行为。

沿这两条主线，四篇论文自然分为两组：前两篇（Diffusion Policy 与 ACT）均从离线示范学习连续动作块，差异在于生成方式与引入新观测的节拍，适合横向对照；后两篇存在直接的代码继承关系——ConRFT 沿用 HIL-SERL 的人机交互流程与 off-policy（离策略）训练框架，接入预训练的视觉语言动作模型（VLA），并重构了离线与在线阶段的优化目标。

## 阅读路线与单帧数据基础

建议先通过 [[overview|入门导论]] 中的 ACT 主线建立“示范数据 → 策略推理 → 机器人命令”的整体概念，再按下表顺序精读论文与本书对应章节。已读过 [[notes/cv-to-embodied|CV 工程师的具身智能算法入门路径]] 的读者，可将前两篇视为第一阶段“模仿学习锚定分布”的具体范例，进入第三篇时再展开奖励建模与强化学习。

下文帧号与控制频率均为统一的教学设定；论文图号与节号对应下表所列 PDF 版本，具体代码实现以 LeRobot 0.7.2 为准。

| 顺序 | 论文入口 | 本书对应章节 | 关注焦点 |
|---|---|---|---|
| 1 | [Chi 等，Diffusion Policy](https://arxiv.org/pdf/2303.04137)（v5） | [[algorithms/imitation/diffusion\|条件扩散与闭环执行]] | 预测动作块与实际执行切片的索引对齐 |
| 2 | [Zhao 等，ALOHA 与 ACT](https://arxiv.org/abs/2304.13705)（v1） | [[algorithms/imitation/act\|条件变分动作块与时间集成]] | 跨时刻预测块的对角线对齐与指数加权融合 |
| 3 | [Luo 等，HIL-SERL](https://hil-serl.github.io/static/hil-serl-paper.pdf)（2024） | [[algorithms/rl/hil\|人工接管与经验回放]] | 人工接管转移的写入路径与双池采样机制 |
| 4 | [Chen 等，ConRFT](https://arxiv.org/pdf/2502.05450)（v2） | [[algorithms/vla/index\|VLA 卷导读]]、[[algorithms/training/adaptation\|冻结与微调]] | 离线校准与在线微调阶段的数据来源及损失切换 |

### 单帧数据契约与时间窗

对照 [[overview|导论]] §1、§3.2、§4.2、§6，单步闭环交互可拆解为 `观测 → 策略 → 动作 → 环境 → 后继观测` 五个环节，其中第 40 帧涉及三个关键量：

- **观测** $o_{40}$：包含当前相机图像与机械臂本体关节状态，决定策略决策所依赖的即时上下文。
- **动作** $a_{40}$：遥操作者下达的目标运动指令。在 ALOHA 系统中，主臂关节位置构成目标动作，从臂关节读数归入观测状态；接触卡槽时，指令目标与从臂实际位置之间常存在偏差。
- **后继观测** $o_{41}$：执行 $a_{40}$ 后的环境反馈，呈现电池偏移状态，构成下一轮纠偏的依据。

> [!NOTE] 接触任务中为何不能用“下一帧关节读数”替代遥操作目标
> 接触卡槽时，从臂受阻停在槽沿，主臂下发的目标位置往往略深入槽内，二者之差经底层 PD 控制器转化为实际压入力。若直接把下一帧从臂读数当作 `action` 标签，策略在接触瞬间学不到持续施力，容易停在槽口无法压入。

关于示范数据中 `action` 与 `observation.state` 的记录口径，详见 [[architecture/hardware/recording#1. 单帧中的观测与动作|采集与回放 §1]]；以第 40 帧为锚点同时截取历史观测窗与未来动作窗的索引规则，见 [[architecture/data/reading#3. 时间偏移与回合边界|时间窗读取 §3]]。

## 1. Diffusion Policy：动作块生成与截取执行

结合论文 [图 2 与 §2.3](https://arxiv.org/pdf/2303.04137v5#page=3)，首先区分三个时间窗参数：观测长度 $T_o$、预测长度 $T_p$ 与执行长度 $T_a$。[图 3](https://arxiv.org/pdf/2303.04137v5#page=5) 以从左侧或右侧绕过 T 形物体为例说明，单步独立决策易在两条可行路径间来回摇摆，而联合生成整段动作块可保留步间时序一致性。

在论文 §2.2–2.3 的式（5）中，训练阶段对**示范动作块**施加随机噪声，去噪网络以观测历史、带噪动作块与噪声等级为条件预测所加噪声；部署阶段则从纯噪声出发，经多轮迭代去噪恢复可执行轨迹。阅读时需区分两种“步”：**去噪步**在单次规划内部更新整段候选动作，**控制步**才向底层控制器下发一条命令。

对照 [[algorithms/imitation/diffusion|Diffusion Policy 专章]] §1.1、§4.2，按 LeRobot 的时间对齐约定取观测长度 2、预测长度 8、执行长度 4、控制频率 20 Hz，时序对齐关系如下：

```text
控制帧          39   40   41   42   43   44   45   46
输入观测         ●    ●
生成块下标       0    1    2    3    4    5    6    7
本轮执行              ↑    ↑    ↑    ↑
下次重规划                                ↑
```

在 LeRobot 实现中，可执行段从 `n_obs_steps - 1` 处开始切片，下标 0 对应第 39 帧，因此本轮截取 `[:, 1:5]`（[modeling_diffusion.py#L345](../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L345)）。动作队列在执行期间持续缓存新观测，直至队列耗尽才触发下一次完整去噪（[modeling_diffusion.py#L157](../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L157)）。

> [!NOTE] 为何生成 8 步却丢弃首尾、只执行中间 4 步
> 下标 0（第 39 帧）与上一观测帧对齐，用来锚定当前动作块的运动连续性；尾部下标 5 至 7（第 44 至 46 帧）在联合去噪时充当前瞻约束，防止第 43 帧在缺乏后续目标时提前减速或偏航。截断到第 43 帧再重规划，则是为了在开环误差累积前引入新画面。

回到第 41 帧的偏移场景：假定偏移持续且暂不计推理耗时，策略需等到第 44 帧才会依据第 43、44 帧的观测重新规划，从首次观测到偏差到下发修正命令间隔 3 个控制周期（150 ms）。将执行长度缩减至 1 步可在第 41 帧立即重规划，但单位时间内的去噪开销增为 4 倍，且多模态场景下每次独立重采样可能引发相邻步路径切换。相关去噪加速与执行长度权衡，可进一步对照论文 §3.4 与 [图 5](https://arxiv.org/pdf/2303.04137v5#page=7)。

## 2. ACT：条件潜变量与时间集成

ALOHA 为双臂遥操作采集系统，ACT 是基于其示范训练的策略模型。论文 [图 4、图 5](https://arxiv.org/pdf/2304.13705v1#page=4) 分别展示了单次动作块并行解码与多块重叠集成的结构；将 [算法 1 与算法 2](https://arxiv.org/pdf/2304.13705v1#page=5) 并排对照 [[algorithms/imitation/act|ACT 专章]] §3.1、§4，可将 ACT 与 Diffusion Policy 的核心差异归纳如下：

| 比较维度 | Diffusion Policy | ACT |
|---|---|---|
| 训练期利用示范的方式 | 对动作块加噪，训练网络预测噪声 | 通过条件变分自编码器（CVAE）从关节状态与示范动作块推断潜变量 $z$，联合优化动作重建与 KL 正则 |
| 部署期动作块生成 | 以观测为条件，从高斯噪声迭代去噪 | 固定先验均值 $z=0$，按当前观测一次前向并行解码整块动作 |
| 引入新观测的时机 | 消费完选定执行段后重新生成 | 普通队列模式等队列耗尽；开启时间集成后每步重新预测并融合 |

> [!NOTE] 部署固定 $z=0$ 时，训练期引入 CVAE 的意义
> 缺少潜变量时，同一观测下的多条示范在动作空间直接拉扯，迫使回归网络输出不可行的中位数组合；训练期由 CVAE 后验把不同示教风格分流至潜空间的不同区域，使解码器对每个固定 $z$ 都能学到连贯轨迹。由于解码器非线性，推理取先验中心 $z=0$ 输出的是单条清晰轨迹而非多模态均值，代价是同观测下无法通过重复采样探索多条路径。

从第 40 帧起开启时间集成时，第 40 帧预测块的**第二项**与第 41 帧预测块的**第一项**均指向第 41 帧的目标动作。时间集成按指数权重对二者加权平均，且 ACT 默认采用正衰减系数（原论文记作 $m>0$，本书专章记作 $c>0$），赋予**较早预测**更高权重以锚定轨迹平滑度；因此当旧预测仍指向下压、新预测已转向左移时，旧预测占优会显著压低当步纠偏幅度。队列模式与时间集成的分流逻辑位于 `ACTPolicy.select_action`（[modeling_act.py#L104](../../lerobot/src/lerobot/policies/act/modeling_act.py#L104)）。

分析第 41 帧持续下压的成因时，需注意论文 [§VI-A](https://arxiv.org/pdf/2304.13705v1#page=9) 与 [图 8](https://arxiv.org/pdf/2304.13705v1#page=10) 改变动作块长度时对每种长度分别重新训练。若仅需定位部署期响应滞后，应固定同一份模型权重与预测块长度，先关闭时间集成并将执行长度由 4 步改为 1 步以隔离反馈间隔，再保持每步重算并开启时间集成以隔离平滑权重的拖慢效应（详见 [[algorithms/evaluation/research#3. ACT 的重规划间隔与时间集成|可控策略比较 §3]]）。

## 3. HIL-SERL：人工接管与离策略价值学习

若策略在第 41 帧已基于最新画面重算，却依然输出下压动作，常见根因在于离线示范均在良好对齐条件下采集，数据分布中缺乏“电池抵住槽沿”这一偏离状态的恢复轨迹。由纯模仿学习转向人机协同强化学习前，需先厘清三个基础机制：

1. **偏离状态的专家标注**：见 [[algorithms/imitation/dagger|DAgger]] §1–3。策略自主进入偏右状态后，由操作者接管并执行左移；若直接做行为克隆（BC），监督目标即为在该偏离观测下模仿“左移”。
2. **延迟回报的价值回传**：见 [[algorithms/rl/sac|SAC]] §3.1–3.2。价值网络（critic）估计在状态 $s$ 执行动作 $a$ 后沿当前策略继续交互的累计回报 $Q(s,a)$。即便“左移”当步即时奖励为零，只要该动作使后继状态更易完成插入，后续高回报即可经时序差分更新回传至当前步。
3. **任务成功的奖励判定**：见 [[algorithms/reward/classifier|奖励分类器]] §1、§4。奖励分类器负责判别任务是否达成，策略负责输出控制命令；若出现仅遮挡槽口即被误判为成功的情形，应优先核对分类器边界与现场图像。

### 沿 HIL-SERL 源码追踪接管记录

结合论文 [图 2](https://hil-serl.github.io/static/hil-serl-paper.pdf#page=6) 与 [§3.4–3.5](https://hil-serl.github.io/static/hil-serl-paper.pdf#page=7)，可在 [HIL-SERL 仓库](https://github.com/rail-berkeley/hil-serl) 中以 **RAM Insertion（内存条插入）** 为例，沿任务配置到训练循环追踪一次接管的完整数据流：

1. **任务与介入配置**：通过任务说明与环境配置文件确认成功分类器的正负样本采集、初始示范池加载以及 `SpacemouseIntervention` 人工接管封装（[franka_walkthrough.md#L32-L70](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/docs/franka_walkthrough.md#L32-L70)，[config.py#L92-L128](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/examples/experiments/ram_insertion/config.py#L92-L128)）。
2. **采集端动作覆写**：在采集端 `actor` 中，一旦环境返回 `intervene_action`，写入经验记录的动作即替换为人工实际给出的纠正命令，避免将左移后的后继画面错误绑定到策略原建议的下压动作（[train_rlpd.py#L168-L202](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/examples/train_rlpd.py#L168-L202)）。
3. **学习端双池更新**：学习端 `learner` 按 RLPD 方案从在线池与示范池各抽取半批经验。价值网络基于记录动作更新 Q 值估计；策略网络在相同状态上重新采样动作，按 SAC 的 Q 值与熵目标更新参数，再将新权重同步回采集端（[train_rlpd.py#L265-L342](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/examples/train_rlpd.py#L265-L342)，[sac.py#L209-L229](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/serl_launcher/serl_launcher/agents/continuous/sac.py#L209-L229)）。

将电池入槽抽象为三步交互，每步存储五元组 `(当前观测, 实际执行动作, 即时奖励, 后继观测, 终止标志)`，并假定仅在插入成功时给出即时奖励 1：

| 帧 | 策略建议 | 实际执行动作 | 即时奖励 | 写入池 |
|---|---|---|---:|---|
| 40 | 靠近 | 靠近 | 0 | 在线池 |
| 41 | 下压 | 人工左移 | 0 | 在线池、示范池 |
| 42 | 插入 | 插入 | 1 | 在线池 |

本回合在线池新增 3 条转移，示范池新增 1 条（第 41 帧写入在线池以保持交互轨迹完整，同时写入示范池使其在采样中获得高权重）。**各取半批指两个经验池在单次训练批次中的采样配额相等**，因此接管步可通过两条路径进入批次。对照同仓库的 HG-DAgger 实现（[train_hgdagger.py#L185-L207](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/examples/train_hgdagger.py#L185-L207)），后者直接以“左移”作为监督标签更新策略，而 HIL-SERL 先借助“左移对齐后成功插入”的完整转移学习动作价值，再由价值梯度间接引导策略改进。

> [!NOTE] 示范池不直接算 BC 损失，为何仍能把策略拉向“左移”
> HIL-SERL 的策略损失不含监督模仿项：示范池与接管步先通过 50/50 混合批次把高回报轨迹喂给价值网络，使 $Q(s_{41},\text{左移})$ 显著高于 $Q(s_{41},\text{下压})$，随后策略在状态 $s_{41}$ 上重采样动作并沿 $\nabla_a Q$ 梯度更新，间接向“左移”靠拢。单设示范池固定占半批，则是为了防止稀缺的接管样本被海量在线交互帧稀释。

对应到 LeRobot 实现，可结合 [[algorithms/rl/hil#4. 示范录制与在线学习|HIL-SERL §4]] 与 [[architecture/training/reinforcement#4. 从单步经验到策略更新|在线强化学习架构 §4]]，追踪采集端记录执行动作（[actor.py#L341](../../lerobot/src/lerobot/rl/actor.py#L341)）至学习端写入回放池（[learner.py#L983](../../lerobot/src/lerobot/rl/learner.py#L983)）的完整路径：LeRobot 仅在配置了示范数据集时才将接管步另写入示范池，双池实际在线比例见 [[algorithms/rl/replay#3.2 双池请求量与实际在线比例|经验回放 §3.2]]。

## 4. ConRFT：预训练 VLA 的离线校准与在线微调

先结合 [[algorithms/vla/index|VLA 卷导读]] 开头与 [[algorithms/training/adaptation#2. 参数冻结与梯度传播|冻结与微调 §2]] 明确参数冻结边界，再对照论文 [图 1](https://arxiv.org/pdf/2502.05450v2#page=3) 与 [§VI-B](https://arxiv.org/pdf/2502.05450v2#page=9)。ConRFT 主实验以 Octo-small 提取图像与语言指令表征，冻结视觉编码器与 Transformer 主干，仅训练新增的一致性策略动作头与价值网络；动作头学习将带噪动作映射回干净动作，部署时从随机噪声直接生成动作命令。

> [!NOTE] 接入 VLA 做在线 RL 时，为何冻结主干并改用一致性动作头
> 下式的 Q 项损失需要把梯度从 $Q(s,a)$ 反向传播回策略参数。若动作头沿用多步扩散去噪，反向穿透数十步迭代会导致显存暴涨与梯度不稳定；一致性策略可在单步或极少步内从噪声直接映射到动作，既满足真机实时频率，又使 $\nabla_\theta Q(s,\pi_\theta(s,\epsilon))$ 稳定可微。冻结 Octo 主干则防止少量在线 RL 梯度破坏预训练的视觉语言表征。

阅读论文 [§IV](https://arxiv.org/pdf/2502.05450v2#page=3) 时，可先由式（2）定位动作头输入，再分别并排对照价值网络目标（式（1）、式（4））与策略目标（式（3）、式（5））。离线与在线两阶段均保留以下两项策略损失：

$$
\mathcal L_\pi = \beta\,\mathcal L_\pi^{\mathrm{BC}}
                 + \eta\,\mathcal L_\pi^Q,\qquad
\mathcal L_\pi^Q = -\mathbb E_{s,\;a\sim\pi(\cdot\mid s)}[Q(s,a)].
$$

仍以第 41 帧为例：BC 项约束动作头由加噪后的记录动作还原出“左移”；Q 项则由价值网络对**当前策略新采样的动作**评分，式前的负号使最小化损失等价于推动策略输出更高预期回报的动作。两阶段的训练配置差异如下：

| 阶段 | 数据来源 | 价值网络目标 | 策略优化目标 |
|---|---|---|---|
| 离线 Cal-ConRFT | 预先采集的示范数据 | 在时序差分误差上叠加 Cal-QL 校准约束，抑制对示范分布外动作的过高估值 | 以模仿损失为主，辅以 Q 值引导 |
| 在线 HIL-ConRFT | 保留示范池，并持续纳入在线交互与人工接管 | 基于混合经验更新时序差分估计，移除离线校准项 | 提高 Q 项相对权重，保留较弱的 BC 项 |

> [!NOTE] 为何离线需要 Cal-QL 校准、在线却要去掉并保留 BC 项
> 离线阶段无法与环境交互试错，策略容易利用价值网络对分布外（OOD）动作的虚高估值而崩溃；Cal-QL 压低 OOD 动作估值，同时将示范动作估值校准在真实回报下界之上，避免过度保守拖慢后续在线学习。进入在线后，真实交互会自动暴露虚高动作（返回 0 分），去掉离线保守项即可释放探索空间；同时保留较弱的 BC 项以稳住一致性动作头的生成映射，靠提高 $\eta/\beta$ 让 Q 梯度主导改进方向。

### 与 HIL-SERL 实现的三处对照

在 [ConRFT 仓库](https://github.com/cccedric/conrft) 中以 Pick Banana 任务为例（[franka_walkthrough.md#L51-L76](https://github.com/cccedric/conrft/blob/a779fde7fa5db5a469960a8490c100f35b41b49e/docs/franka_walkthrough.md#L51-L76)），沿前文追踪 HIL-SERL 的路径可核对三处核心改动：

1. **任务语言指令接入**：自然语言描述（如“把黄色香蕉放到绿色盘子里”）在任务配置的 `task_desc` 中声明，并随 Octo 权重加载一并组装为模型任务条件（[config.py#L102-L115](https://github.com/cccedric/conrft/blob/a779fde7fa5db5a469960a8490c100f35b41b49e/examples/experiments/task1_pick_banana/config.py#L102-L115)，[train_conrft_octo.py#L471-L503](https://github.com/cccedric/conrft/blob/a779fde7fa5db5a469960a8490c100f35b41b49e/examples/train_conrft_octo.py#L471-L503)）。
2. **接管轨迹的写入通道**：论文 [附录算法 1](https://arxiv.org/pdf/2502.05450v2#page=12) 将自主步写入在线池、接管步写入示范池；公开实现的 `actor` 则在回合结束时先将全部转移写入在线数据通道，再将接管步额外送入示范通道（[train_conrft_octo.py#L195-L232](https://github.com/cccedric/conrft/blob/a779fde7fa5db5a469960a8490c100f35b41b49e/examples/train_conrft_octo.py#L195-L232)）。按公开代码重排前文三步表，第 41 帧仍同时存在于两个池中。
3. **离线与在线阶段的损失切换**：对比离线更新函数 `update_calql` 与在线更新函数 `update_ql` 以及两套损失的装配逻辑（[train_conrft_octo.py#L322-L364](https://github.com/cccedric/conrft/blob/a779fde7fa5db5a469960a8490c100f35b41b49e/examples/train_conrft_octo.py#L322-L364)，[train_conrft_octo.py#L390-L436](https://github.com/cccedric/conrft/blob/a779fde7fa5db5a469960a8490c100f35b41b49e/examples/train_conrft_octo.py#L390-L436)，[conrft_single_octo_cp.py#L310-L381](https://github.com/cccedric/conrft/blob/a779fde7fa5db5a469960a8490c100f35b41b49e/serl_launcher/serl_launcher/agents/continuous/conrft_single_octo_cp.py#L310-L381)），两阶段复用同一 `policy_loss_fn`，仅切换价值网络损失。在线阶段 `recon_loss` 的目标取自整个混合批次，涵盖自主执行的动作（因此在线阶段需调高 $\eta$ 相对 $\beta$ 的比重，避免对尚未最优的自主动作过度模仿）。

## 5. 闭环评测与迁移验证

回到电池入槽案例，验证策略是否在第 41 帧偏移后真正习得恢复能力，应分三步隔离因素：

- **排查闭环感知与响应延迟**：对齐相机曝光时刻、策略读取观测的时刻与命令下发时刻。若第 41 帧仍在消费旧动作队列，优先排查 [[algorithms/control/scheduling|动作调度]]；若已完成重算却朝反方向移动，优先核对 [[algorithms/training/actions|动作参考系]]。
- **区分自主恢复与人工接管成功**：前文三步回合虽最终插入成功，但接管步占 $1/3$，只能记作含接管的成功。真实能力须由独立的纯自主评测验证，在一致的初始状态与扰动设定下分别记录成功率、受扰恢复率与完成时间（对照 [HIL-SERL 图 4](https://hil-serl.github.io/static/hil-serl-paper.pdf#page=14) 与 [[algorithms/evaluation/research#1. 扰动试验与恢复率的分母|恢复率的分母]]）。
- **评估离线预训练对在线起步的收益**：在 [ConRFT 表 I](https://arxiv.org/pdf/2502.05450v2#page=5) 中，监督微调（SFT）与 Cal-ConRFT 在八项任务上的离线平均成功率同为 39.4%。离线训练价值网络的实际收益体现在 [图 4](https://arxiv.org/pdf/2502.05450v2#page=8) 的在线曲线中：两个代表任务均以 HIL-ConRFT 进行在线更新时，从 SFT 起步在训练早期需要明显更多的人工介入。

> [!NOTE] 离线成功率同为 39.4%，为何在线起步表现不同
> 离线 SFT 只训练了策略，切入在线强化学习时价值网络从零初始化，早期杂乱的 Q 梯度会扰动原本可用的策略，迫使操作者频繁接管。Cal-ConRFT 虽未立刻拉高离线成功率，但已提前训出与策略对齐且经过校准的价值网络，使在线第一步就能提供有效的改进梯度。

复盘全篇时，可用两条主线收束四篇工作：一条沿第 40 至 44 帧追踪控制时序，标明偏移画面首次进入实际执行命令的时刻，对应架构书的控制与数据流；另一条沿第 41 帧的人工左移追踪梯度流向，区分各损失项使用的是记录动作还是当前策略新采样的动作，对应算法书的训练目标。
