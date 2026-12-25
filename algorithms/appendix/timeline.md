# 机器人策略的演进：研究进展与 LeRobot 工程实现

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/appendix/index|附录目录]]

本附录按论文与代码提交两条时间线梳理机器人策略的演进。2023 年的 ACT 与 Diffusion Policy 分别通过并行解码和迭代去噪生成动作块；2025 年提出的实时动作分块（RTC）则在执行旧动作块时，结合新观测与已确定的动作前缀生成后续轨迹。以 LeRobot 0.7.2 的 `ACTPolicy` 为例，`predict_action_chunk` 返回完整动作块，`select_action` 每次返回一步动作。

## 1. 研究时间线（2011—2026 年）

下表按所引 arXiv 预印本编号中的年月排列研究工作，会议论文采用会议年份。早期研究主要沿三个方向展开：通过采集与标注改变训练数据覆盖的状态，用不同的表示刻画给定观测下的动作分布，以及依据奖励和价值估计选择动作。后续策略往往结合其中几种机制（参见 [[algorithms/foundations/index|基础卷]]）。

### 1.1 2011—2022 年：状态分布、动作表示与价值估计

| 时间 | 研究工作 | 主要机制及其应用 |
|---|---|---|
| 2011 | [DAgger](https://proceedings.mlr.press/v15/ross11a.html) | 在学习策略实际访问的状态上向专家查询动作标签，逐轮扩充示范集，缓解训练与执行时的状态分布偏移。 |
| 2013-12 | [变分自编码器](https://arxiv.org/abs/1312.6114) | 通过重参数化使梯度能沿采样路径回传至潜分布参数。ACT 将这一方法用于整段动作共享的潜变量。 |
| 2014-12 | [Adam](https://arxiv.org/abs/1412.6980) | 估计梯度的一阶矩与二阶原点矩，逐参数调节更新尺度。 |
| 2015-09 | [深度空间自编码器](https://arxiv.org/abs/1509.06113) | 通过 SpatialSoftmax 将视觉特征图压缩为空间坐标。LeRobot 的 Diffusion Policy 与 VQ-BeT 均采用这一表示。 |
| 2015-09 | [Double DQN](https://arxiv.org/abs/1509.06461) | 由在线网络选择动作、目标网络估计其价值，减轻取最大值引起的高估。LeRobot 的 SAC 离散夹爪分支沿用这一分工。 |
| 2017-11 | [AdamW](https://arxiv.org/abs/1711.05101) | 将权重衰减与梯度预条件处理解耦。衰减系数相同时，学习率较高的参数组每步衰减比例较大。 |
| 2018 | [Soft Actor-Critic](https://proceedings.mlr.press/v80/haarnoja18b.html) 与[后续版本](https://arxiv.org/abs/1812.05905) | 通过经验回放进行离策略学习，以温度参数调节奖励与策略熵的相对权重。后续工作引入基于熵约束的温度自动调节。 |
| 2020-04 | [DrQ](https://arxiv.org/abs/2004.13649) | 对同一条经验转移中的图像施加随机扰动，用增强后的观测估计目标价值并更新价值网络。 |
| 2020-06、10 | [DDPM](https://arxiv.org/abs/2006.11239)、[DDIM](https://arxiv.org/abs/2010.02502) | DDPM 通过逐步去噪生成样本；DDIM 复用训练好的去噪网络，允许沿更稀疏的时间网格采样，减少串行求值次数。 |
| 2021-06、10 | [LoRA](https://arxiv.org/abs/2106.09685)、[Implicit Q-Learning](https://arxiv.org/abs/2110.06169) | LoRA 用低秩矩阵表示微调时的权重增量。Implicit Q-Learning 根据离线数据中已有动作的价值估计状态价值，类似的估计方法也用于 LeRobot 的 TD-MPC。 |
| 2022-03 | [TD-MPC](https://arxiv.org/abs/2203.04955) | 在与回报相关的潜空间中短程展开候选动作序列，再用价值函数估计规划区间以后的收益。 |
| 2022-06 | [Behavior Transformer](https://arxiv.org/abs/2206.11251) | 将连续动作预测分解为离散的动作模式选择与模式内的连续偏移回归。 |
| 2022-10 | [Flow Matching](https://arxiv.org/abs/2210.02747) | 训练时直接回归连接噪声与数据的路径速度，推理时沿所学速度场积分生成样本。 |

### 1.2 2023—2024 年：以动作序列为学习单元

**动作块是预测的对象，扩散、流匹配和离散化则是建模动作分布的不同方法。** 以当前帧为起点预测一段轨迹时，ACT 在推理阶段固定潜变量，并行回归各步动作；VQ-BeT 根据观测历史选择离散模式，再修正局部偏移；Diffusion Policy 和 π0 则分别通过迭代去噪和速度场积分生成连续轨迹。

| 时间 | 研究工作 | 主要机制及其应用 |
|---|---|---|
| 2023-03 | [Diffusion Policy](https://arxiv.org/abs/2303.04137) | 以观测为条件对整段动作轨迹迭代去噪，执行其中一段后重新观测并规划。 |
| 2023-04 | [ACT](https://arxiv.org/abs/2304.13705) | 训练时用条件潜变量表示示范风格，以时间查询并行预测多个动作。执行时可对指向同一时刻的重叠预测做时间集成。 |
| 2023-10 | [FOWM](https://arxiv.org/abs/2310.16029) | 通过在线微调使离线训练的世界模型适应真实交互。LeRobot 的 TD-MPC 吸收了其中的价值学习目标。 |
| 2023-12 | [EDM2](https://arxiv.org/abs/2312.02696) | 研究参数平均时各训练阶段的相对权重。LeRobot 的 EMA 实现采用了其中的幂函数加权方案。 |
| 2024-02 | [UMI](https://arxiv.org/abs/2402.10329) | 跨机器人本体或执行频率迁移策略时，动作的坐标系和参考时刻共同决定示范轨迹如何映射到实际运动。 |
| 2024-03 | [VQ-BeT](https://arxiv.org/abs/2403.03181) | 先学习残差量化码本以表示局部动作模式，再训练策略预测各级离散码与连续偏移。 |
| 2024-07 | [ECoT](https://arxiv.org/abs/2407.08693) | 将动作决策中的视觉定位与语言推理显式表示为可解释的中间目标，为 LeRobot 的标注流程提供依据。 |
| 2024-10 | [π0](https://arxiv.org/abs/2410.24164) | 将预训练视觉语言主干与连续动作专家结合，分别编码去噪过程的流时间和动作块内部的控制时间。 |
| 2024-10 | [HIL-SERL](https://arxiv.org/abs/2410.21845) | 成功分类器提供奖励，完整示范提供任务轨迹，在线人工接管则补充策略实际遇到的困难状态及纠正动作。 |

> [!NOTE] 动作块成为 2023 年演进分水岭的原因
> 单步行为克隆在长时序控制中易受误差逐帧累积与示范停顿的影响，同一观测下存在多条可行轨迹时，直接回归单步均值还会导致动作折中失效。2023 年起将预测单元扩展为整段动作块后，有效决策步数按块长成倍缩短，块内轨迹天然保持短期连贯；建模难点随之从单步回归转向高维动作序列的条件分布表达（条件潜变量、扩散、流匹配与离散量化）。

### 1.3 2025 年：动作编码、语言条件、执行延迟与数据质量

动作块的生成耗时与控制器等待新动作的时间可以分别优化。以 2025 年 6 月公开的两项工作为例，SmolVLA 通过缩小模型降低单次前向计算成本，RTC 则让推理与执行在时间上重叠。只要新轨迹在旧动作队列耗尽前准备就绪，控制器就能连续下发动作。这两种方法可以结合使用。

| 月份 | 研究工作 | 主要机制及其应用 |
|---|---|---|
| 01 | [FAST](https://arxiv.org/abs/2501.09747) | 频域量化与字节对编码（BPE）可将平滑轨迹压缩为较短的 token 序列。量化时，小幅动作对应的频率分量可能舍入为零。 |
| 02 | [Hi Robot](https://arxiv.org/abs/2502.19417) | 高层策略将任务分解为语言描述的子任务，低层策略以子任务指令为条件生成动作。 |
| 03 | [GR00T N1 技术报告](https://arxiv.org/abs/2503.14734) | 利用不同机器人本体的数据学习共享表征，使动作生成能够适应不同的状态与动作空间。 |
| 04—05 | [π0.5](https://arxiv.org/abs/2504.16054)、[知识隔离](https://arxiv.org/abs/2505.23705) | π0.5 结合语言、离散动作与连续动作监督。知识隔离通过限制连续动作损失向视觉语言主干回传梯度，控制各分支的参数更新。 |
| 06 | [SmolVLA](https://arxiv.org/abs/2506.01844)、[RTC](https://arxiv.org/abs/2506.07339) | SmolVLA 采用小型动作专家；RTC 利用等待期间预计执行的动作约束新轨迹，使相邻动作块在交接处保持连续。 |
| 07 | [多任务大行为模型研究](https://arxiv.org/abs/2507.05331) | 多任务策略以语言指令区分操作目标。LeRobot 的多任务 DiT 可在相同任务和观测条件下比较扩散与流匹配目标。 |
| 08、09 | [EO-1](https://arxiv.org/abs/2508.21112)、[WALL-OSS](https://arxiv.org/abs/2509.11766) | 在同一模型中结合语言生成与动作预测，通过注意力掩码限定动作专家可读取的上下文，分别为语言和动作输出提供监督。 |
| 09 | [SARM](https://arxiv.org/abs/2509.25358) | 按任务阶段对齐执行速度不同的示范，估计各阶段的完成进度，再根据动作段带来的进度增量为训练样本加权。 |
| 10、11 | [X-VLA](https://arxiv.org/abs/2510.10274)、[Evo-1](https://arxiv.org/abs/2511.04555) | X-VLA 通过域条件适配不同机器人；Evo-1 分阶段学习图文表征与动作序列之间的映射。 |
| 12 | [训练期动作条件](https://arxiv.org/abs/2512.05964) | 训练时将已确定的动作前缀作为条件，直接学习剩余轨迹的条件分布，从而减少推理时额外的引导计算。 |

### 1.4 2026 年：未来观测、历史记忆与进度监督

视频在策略学习中承担了多种作用。过去的画面可以帮助策略辨别物体的运动方向，未来画面可以为当前表征提供训练目标，整段视频还可用于估计任务进度。未来观测在训练与推理中的作用尤其值得区分：有些模型只在训练时用未来帧提供监督，有些模型在推理时还要先预测未来场景，再据此生成动作。

> [!NOTE] 未来视频监督：离线蒸馏与推理期显式生成
> 仅在训练期引入未来帧或潜在特征监督（如 VLA-JEPA、Fast-WAM、LingBot-VLA 2.0）将计算留在离线阶段，推理时仍由动作专家直出轨迹，延迟较低。推理期显式生成视频再出动作（如 LingBot-VA、Cosmos 3）能提供视觉子目标，却需承担视频去噪耗时与画面漂移；因此 2026 年多篇工作着力跳过推理期像素解码。

| 月份 | 研究工作 | 主要机制及其应用 |
|---|---|---|
| 01 | [LingBot-VA](https://arxiv.org/abs/2601.21998) | 因果视频动作模型先预测视频再生成动作。执行期间获得的真实观测用于重建历史，修正上一轮写入的预测。 |
| 02 | [VLA-JEPA](https://arxiv.org/abs/2602.10098)、[TOPReward](https://arxiv.org/abs/2602.19313) | VLA-JEPA 以未来视觉表征为预测目标；TOPReward 根据模型对任务完成提示中肯定答案 token 的对数概率估计进度。 |
| 03 | [RoboMeter](https://arxiv.org/abs/2603.02115)、[MEM](https://arxiv.org/abs/2603.03596)、[Fast-WAM](https://arxiv.org/abs/2603.16666) | RoboMeter 通过轨迹比较学习进度尺度，MEM 保存历史观测信息，Fast-WAM 用未来视频监督首帧表征，推理时可省去未来视频去噪。 |
| 03 | [Self-Flow](https://arxiv.org/abs/2603.06507) | 用较低噪声下的 EMA 教师特征监督混合噪声水平下的学生表征。LeRobot 中的 FLUX.3 Action 微调则直接监督视频与动作的速度场。 |
| 05 | [MolmoAct2](https://arxiv.org/abs/2605.02881)、[WALL-OSS 0.5](https://arxiv.org/abs/2605.30877) | MolmoAct2 可联合学习离散动作与连续动作。WALL-OSS 0.5 的连续分支训练时依据预测速度外推干净端点并计算动作误差，推理时对速度场积分。 |
| 06 | [Cosmos 3](https://arxiv.org/abs/2606.02800)、[LaWAM](https://arxiv.org/abs/2606.15768) | Cosmos 3 联合建模视频与动作；LaWAM 由潜在动作预测未来视觉特征，再以该特征作为动作生成的视觉子目标。 |
| 07 | [LingBot-VLA 2.0](https://arxiv.org/abs/2607.06403) | 训练时可利用未来画面蒸馏视觉特征。动作专家在推理时直接生成连续动作块，省去了 LingBot-VA 显式预测视频的步骤。 |
| 08 | [Faster-WAM](https://arxiv.org/abs/2608.02365)、[G0.5](https://arxiv.org/abs/2608.11739) | Faster-WAM 融合视频主干不同层的特征，使较浅的动作专家也能利用深层信息；G0.5 将推理文本作为动作生成的条件。 |
| 09 | [FineART-VLA](https://arxiv.org/abs/2609.36416) | 在分层语言监督下学习从总任务预测当前子任务，并结合离散动作预测与连续动作生成进行联合训练。 |
| 10 | [Long-WAM](https://arxiv.org/abs/2610.10528) | 将按时间间隔采样的历史观测编码为视频上下文，利用较长时段内的运动信息消除单帧观测的歧义。 |
| 11 | [NAT](https://arxiv.org/abs/2611.28873) | 按多尺度动作码的依赖关系安排生成顺序。当首段动作所需的各级码均已生成时，解码器即可恢复该段动作。 |
| 12 | [Praxis-1](https://arxiv.org/abs/2612.04352) | 动作专家在每步去噪时读取视频主干的中间特征。若只需动作输出，最后一步可在提取特征后跳过视频解码器。 |

> [!NOTE] 技术报告与具体型号的对应关系
> 部分型号的实现规格还需结合技术发布说明、权重配置和上游代码确定，详见 [[algorithms/vla/dm05|DM0.5]]、[[algorithms/world/flux|FLUX.3 Action]] 与 [[algorithms/vla/groot|GR00T N1.7]]。例如，2025 年 3 月的技术报告介绍 GR00T N1，LeRobot 随后在 2025 年 10 月接入 N1.5，在 2026 年 7 月接入 N1.7。

## 2. LeRobot 工程提交时间线（2024—2026 年）

以下各表按提交日期列出 LeRobot 仓库截至 `7b8becc36` 的代表性变更，事件名称通过短哈希链接到相应补丁。以 ACT 为例，预印本于 2023 年 4 月公开，LeRobot 于 2024 年 3 月接入该策略，5 月加入时间集成，7 月又修正了集成实现。同一篇论文中的动作块预测与时间集成由此对应到不同的工程提交。

> [!NOTE] 提交日期与版本范围
> 代码接入可能晚于论文发表，也可能早于技术报告公开。所列日期只标示相应代码变更，算法首次提出、软件包首次发布及具体发行版首次收录的时间需分别查证。模块迁移、回滚和重新接入也会改变文件创建日期。例如，TD-MPC 在下表所列重构之前已存在，当前行为以 LeRobot 0.7.2 的实现为准。

### 2.1 2024 年：策略与执行接口的形成

| 日期（月-日） | 相关提交 | 工程变化 |
|---|---|---|
| 02-28、03-12 | [加入 Diffusion Policy](https://github.com/huggingface/lerobot/commit/cf5063e50)、[加入 ALOHA 与 ACT](https://github.com/huggingface/lerobot/commit/9d002032d) | 同一段示范动作可用于训练条件去噪网络，也可作为 ACT 的动作块重建目标。 |
| 04-25、04-30 | [归一化迁入策略](https://github.com/huggingface/lerobot/commit/e760e4cd6)、[模型嵌入 ACTPolicy](https://github.com/huggingface/lerobot/commit/986583dc5) | 策略开始负责输入输出的归一化，ACT 的网络也由策略类封装。该时期的检查点可同时保存网络参数与归一化统计量。 |
| 05-01、05-08、05-17 | [TD-MPC 重构](https://github.com/huggingface/lerobot/commit/d1855a202)、[DDIM](https://github.com/huggingface/lerobot/commit/460df2cce)、[ACT 时间集成](https://github.com/huggingface/lerobot/commit/625f0557e) | TD-MPC 在规划时评估候选序列，DDIM 在采样时更新带噪轨迹，ACT 的时间集成在执行时平滑重叠预测。 |
| 06-26、07-16 | [VQ-BeT](https://github.com/huggingface/lerobot/commit/7d1542cae)、[时间集成修正](https://github.com/huggingface/lerobot/commit/c0101f094) | VQ-BeT 用连续残差修正所选模式内的动作；ACT 对不同预测时刻生成、指向同一执行时刻的动作加权平均。 |

> [!NOTE] 从归一化内嵌到三层接口解耦
> 2024 年 4 月将归一化迁入策略类，是因早期策略以数值观测为主，统计量随权重捆绑可防尺度失配。2025 年多模态 VLA、语言分词、相对动作与异步执行进入后，策略类难以承载多变约定，架构转向三层解耦：处理器负责有状态变换，`predict_action_chunk` 专注前向推理，调度层负责队列与拼块。

### 2.2 2025 年：多模态策略与独立的数据处理接口

| 日期（月-日） | 相关提交 | 工程变化 |
|---|---|---|
| 02-04、04-04、06-03 | [π0](https://github.com/huggingface/lerobot/commit/638d411cd)、[早期 PI0+FAST](https://github.com/huggingface/lerobot/commit/1c873df5c)、[SmolVLA](https://github.com/huggingface/lerobot/commit/bfd26eef5) | 视觉语言策略先后采用连续流匹配与离散动作编码，图文条件可用于生成不同形式的动作序列。 |
| 06-13、06-27 | [HIL-SERL](https://github.com/huggingface/lerobot/commit/d8079587a)、[直接访问动作块](https://github.com/huggingface/lerobot/commit/f3d931e1b) | 在线学习引入人工接管；整块预测接口允许外部控制器直接取得完整轨迹，自行安排逐步执行。 |
| 08-06、09-15、09-18 | [通用处理器](https://github.com/huggingface/lerobot/commit/88f7bf01c)、[Dataset v3](https://github.com/huggingface/lerobot/commit/f55c6e89f)、[流式数据](https://github.com/huggingface/lerobot/commit/33cad3705)、[各路径使用处理管线](https://github.com/huggingface/lerobot/commit/78b866116) | 数据集增加流式读取支持，训练与部署逐步采用通用处理管线，预处理和后处理步骤可独立于网络参数保存。 |
| 10-02、10-23、11-19 | [OpenPI 与 π0.5](https://github.com/huggingface/lerobot/commit/abde7be3b)、[GR00T N1.5](https://github.com/huggingface/lerobot/commit/be46bdea8)、[RTC 接入](https://github.com/huggingface/lerobot/commit/8a915c6b6) | 新增视觉语言动作模型后，RTC 进一步将执行队列中的剩余动作与推理延迟纳入下一块的生成过程。 |
| 12-03、12-18、12-22 | [X-VLA](https://github.com/huggingface/lerobot/commit/43b0f17eb)、[SARM](https://github.com/huggingface/lerobot/commit/f04958527)、[WALL-X](https://github.com/huggingface/lerobot/commit/17c5a0774) | X-VLA 与 WALL-X 扩展了多模态策略的选择，SARM 则为示范轨迹提供按任务阶段估计的进度信号。 |

> [!WARNING] 旧检查点中归一化统计量的迁移
> 早期策略将归一化统计量保存在模型权重文件中，独立处理器则将处理步骤和相应状态另存为配置与状态文件。若只迁移网络参数，统计量可能仍留在旧权重文件中，导致处理器无法恢复训练时的数值尺度。迁移时应一并提取统计量并恢复处理管线（[迁移脚本](../../../lerobot/src/lerobot/processor/migrate_policy_normalization.py)，[[architecture/core/processors|处理器恢复]]）。

### 2.3 2026 年：模型接入、训练目标与推理调度

| 日期（月-日） | 相关提交 | 工程变化 |
|---|---|---|
| 01-05、01-09、03-28 | [PEFT](https://github.com/huggingface/lerobot/commit/e670ac5da)、[自回归 πFAST](https://github.com/huggingface/lerobot/commit/1d86c9b7f)、[Multi-Task DiT](https://github.com/huggingface/lerobot/commit/2e069b1c4) | PEFT 限定微调时更新的参数范围，πFAST 逐个生成离散动作 token，多任务 DiT 以任务指令调制动作预测。 |
| 04-01、04-02、04-23 | [相对动作](https://github.com/huggingface/lerobot/commit/15934d8d0)、[DAgger 采集](https://github.com/huggingface/lerobot/commit/818892a38)、[填充损失分母修正](https://github.com/huggingface/lerobot/commit/1add46067) | 动作参考系决定标签的数值，DAgger 改变专家提供标签时的状态分布，有效步数则决定屏蔽填充后的损失分母。 |
| 04-28、05-06、05-12 | [独立 rollout](https://github.com/huggingface/lerobot/commit/ca87ccd94)、[奖励模块重构](https://github.com/huggingface/lerobot/commit/8a3d64033)、[EO-1](https://github.com/huggingface/lerobot/commit/e99c55af4)、[RL 重构](https://github.com/huggingface/lerobot/commit/e963e5a0c) | 策略部署、轨迹评分与强化学习更新逐步分离，可分别组织交互回合、奖励计算和参数更新。 |
| 05-27 至 06-12 | [TOPReward](https://github.com/huggingface/lerobot/commit/e86f5af5b)、[MolmoAct2](https://github.com/huggingface/lerobot/commit/24017e960)、[RoboMeter](https://github.com/huggingface/lerobot/commit/b8ad81bf3)、[VLA-JEPA](https://github.com/huggingface/lerobot/commit/2e9cd87bb)、[语言标注](https://github.com/huggingface/lerobot/commit/cec8ee0be) | 示范视频除提供与动作对齐的图像外，还可用于估计任务进度、构造未来视觉目标和生成语言标注。 |
| 07-01、07-03 | [Fast-WAM](https://github.com/huggingface/lerobot/commit/141c35320)、[LingBot-VA](https://github.com/huggingface/lerobot/commit/e275ea396)、[EVO1](https://github.com/huggingface/lerobot/commit/698d2a0e7)、[GR00T N1.7](https://github.com/huggingface/lerobot/commit/708fa1d18) | 视频动作模型联合学习视觉变化与运动，EVO1 和 GR00T N1.7 则由动作专家根据视觉语言特征生成轨迹。 |
| 08-06 至 08-21 | [分片训练](https://github.com/huggingface/lerobot/commit/ef88d4e52)、[EMA](https://github.com/huggingface/lerobot/commit/266be2bd1)、[π0.5 MEM](https://github.com/huggingface/lerobot/commit/8ae235459)、[交互运行](https://github.com/huggingface/lerobot/commit/6adf51511)、[训练期 RTC](https://github.com/huggingface/lerobot/commit/15b19df7d) | EMA 随训练步更新参数均值，MEM 随观测积累历史，RTC 则依据执行进度确定下一次预测可用的动作前缀。 |
| 09-09 至 09-23 | [语言配方](https://github.com/huggingface/lerobot/commit/83d184ef1)、[LaWAM](https://github.com/huggingface/lerobot/commit/c73cec56b)、[FLUX.3 Action](https://github.com/huggingface/lerobot/commit/f6c0f1929) | 训练与推理需采用一致的条件表示，包括语言指令的组织方式、视觉子目标的表示以及历史动作的参考时刻。 |
| 10-06、10-07 | [FineART-VLA](https://github.com/huggingface/lerobot/commit/11f9967b2)、[DM0.5](https://github.com/huggingface/lerobot/commit/2577da0ef)、[显式流方向](https://github.com/huggingface/lerobot/commit/140768845)、[共享训练插值](https://github.com/huggingface/lerobot/commit/200ee5359) | 多种流匹配策略共用训练插值代码。显式指定噪声端与数据端的时间顺序，可使监督速度的符号与推理积分方向相符。 |
| 10-13 至 10-29 | [远端推理](https://github.com/huggingface/lerobot/commit/ae2b57f12)、[WALL-OSS 0.5](https://github.com/huggingface/lerobot/commit/65258ac2c)、[LingBot-VLA 2.0](https://github.com/huggingface/lerobot/commit/8cd02c155)、[Long-WAM](https://github.com/huggingface/lerobot/commit/c386ba8bf)、[分片下的 PEFT](https://github.com/huggingface/lerobot/commit/89cc0a809) | 远端部署引入通信开销，较长的观测历史增加上下文计算量，分片训练中可训练参数的数量影响梯度与优化器状态所占的显存。 |
| 11-03 至 11-21 | [G0.5](https://github.com/huggingface/lerobot/commit/154fdfb59)、[Cosmos 3](https://github.com/huggingface/lerobot/commit/02655292c)、[仿真核心](https://github.com/huggingface/lerobot/commit/d100b030d)、[Praxis-1](https://github.com/huggingface/lerobot/commit/4864a7ec6)、[NAT-VLA](https://github.com/huggingface/lerobot/commit/e5be0c16b) | 语言、视频和动作的生成粒度各异。推理文本可作为整段动作的条件，视频特征可逐步参与去噪，动作码则可分段解码执行。 |
| 12-01 至 12-09 | [评分入口](https://github.com/huggingface/lerobot/commit/995507c92)、[π0 填充掩码](https://github.com/huggingface/lerobot/commit/0e2e6e824)、[跨 rank 归一化](https://github.com/huggingface/lerobot/commit/3c3b04281)、[改用数据集尺度](https://github.com/huggingface/lerobot/commit/ee71fefc1) | 即使策略结构相同，采样分布、填充掩码与归一化范围也会改变各样本对梯度的相对贡献。比较实验时需同时记录采样和损失归约规则。 |

> [!NOTE] 研究发表与工程稳定化之间的时滞逻辑
> 对照两张时间线可见，论文公开与工程接入之间存在双向时滞：新模型接入多集中在发布后的数月内，而填充损失分母修正、流方向统一、跨 rank 归一化等底层变更常滞后至多模型并存阶段。论文原型通常只需在单一基准上验证核心机制，框架工程化却必须暴露并统一批内补齐、分布式归约、检查点迁移与推理延迟等跨策略不变量，这正是 2026 年基础设施提交密集出现的原因。

## 3. 动作表示、学习信号与执行方式的比较

### 3.1 动作表示与时间定位误差

动作表示从单步命令扩展到连续轨迹、频谱和神经网络学习的离散 token，部分策略还引入视觉子目标作为生成轨迹的中间条件。比较不同编码时，可选取同一条夹爪开度发生突变的轨迹，以原始闭合时刻为基准，测量轨迹还原后闭合时刻的偏差。对齐各方法的时间轴需分别确定预测起点、编码窗口与首段动作所需的码序列（[ACT 的时间偏移](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L173)、[FAST 的动作窗口](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L246)、[NAT 的可解码前缀](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L84)，详见 [[algorithms/foundations/representations|动作表示]]）。

### 3.2 学习信号与梯度来源

策略学习从拟合专家动作扩展到预测未来观测、估计任务进度和学习状态价值，在线采集还使训练集覆盖策略自身失败时访问的状态。以同一批示范为例，按进度增量加权会改变每条样本的动作损失对总梯度的贡献；特征蒸馏则引入教师特征作为额外目标，使表征误差也参与参数更新（[样本加权的训练入口](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L237)、[特征蒸馏目标的构造](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2231)，参见 [[algorithms/foundations/objectives|训练目标]] 与 [[algorithms/index|机制对照]]）。

### 3.3 执行方式与闭环延迟

固定队列按顺序执行预先生成的动作，时间集成则合并指向同一执行时刻的多次预测。异步推理使新轨迹的生成与旧轨迹的执行重叠，训练期动作条件使策略学会沿已确定的前缀续接轨迹，流式 token 解码则允许控制器在整块生成完毕前取得首段动作。比较这些方法时，应固定观测频率、动作更新频率和最大可接受偏差，分别测量从首次观测到首步动作可用的延迟，以及持续运行时的尾延迟（参见 [[algorithms/control/rtc|实时动作分块]] 与 [[architecture/runtime/inference|推理引擎]]）。
