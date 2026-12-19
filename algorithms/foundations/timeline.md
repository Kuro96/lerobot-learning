# 两条时间线：研究提出了什么，LeRobot 何时接入

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/foundations/index|基础卷]] · [[algorithms/foundations/objectives|下一章：训练目标]]

2023 年的 ACT 和 Diffusion Policy 都能一次生成多个动作。2025 年的 RTC 讨论的是另一件事：上一段动作还没结束时，怎样用最新观测生成接续动作。把三者按年份排成一个模型排行榜，会丢掉它们可以组合使用的原因。

本章先按研究问题读论文，再按提交日期读工程变化。论文年月采用所引预印本编号的年月；会议论文用会议年份。代码采用当前仓库历史中**选定提交的提交日期**，短哈希指向对应补丁。代码日期可能晚于论文，也可能早于公开技术报告。它不代表首次发明、首次发布包或首次进入某个发行版。

## 研究时间线

### 2011—2022：学习在哪些状态上做什么

| 时间 | 研究线索 | 留给今天的设计问题 |
|---|---|---|
| 2011 | [DAgger](https://proceedings.mlr.press/v15/ross11a.html) | 专家示范与学生执行访问的状态不同。在哪里查询新的专家标签？ |
| 2013-12 | [变分自编码器](https://arxiv.org/abs/1312.6114) | 怎样在可导训练中采样隐藏变量？ACT 把这个问题放到整段动作上。 |
| 2014-12 | [Adam](https://arxiv.org/abs/1412.6980) | 梯度的一阶矩和二阶矩如何给每个参数确定更新尺度？ |
| 2015-09 | [深度空间自编码器](https://arxiv.org/abs/1509.06113) | 视觉特征能否被压缩成少量空间坐标？本地扩散策略和 VQ-BeT 都可追到空间软最大值。 |
| 2015-09 | [Double DQN](https://arxiv.org/abs/1509.06461) | 用不同网络选择和估值，抑制最大值选择带来的高估；对读 SAC 的离散夹爪分支。 |
| 2017-11 | [AdamW](https://arxiv.org/abs/1711.05101) | 权重衰减与梯度预条件如何解耦？分组学习率怎样改变衰减量？ |
| 2018 | [Soft Actor-Critic](https://proceedings.mlr.press/v80/haarnoja18b.html) 与[后续版本](https://arxiv.org/abs/1812.05905) | 在奖励与策略熵之间取舍，怎样利用历史经验并学习温度？ |
| 2020-04 | [DrQ](https://arxiv.org/abs/2004.13649) | 同一转移的视觉扰动如何进入离策略学习？ |
| 2020-06、10 | [DDPM](https://arxiv.org/abs/2006.11239)、[DDIM](https://arxiv.org/abs/2010.02502) | 学到去噪能力后，采样路径还有哪些选择？能否减少串行调用？ |
| 2021-06、10 | [LoRA](https://arxiv.org/abs/2106.09685)、[Implicit Q-Learning](https://arxiv.org/abs/2110.06169) | 一条线限制可训练矩阵的秩，另一条线从离线动作估计状态价值。分别对读微调和 TD-MPC。 |
| 2022-03 | [TD-MPC](https://arxiv.org/abs/2203.04955) | 只预测与回报相关的潜状态，在短期展开后用价值函数估计剩余收益。 |
| 2022-06 | [Behavior Transformer](https://arxiv.org/abs/2206.11251) | 把连续控制拆成动作模式选择与模式内修正。 |
| 2022-10 | [Flow Matching](https://arxiv.org/abs/2210.02747) | 直接回归路径速度，推理时对速度场积分。 |

这里已经出现三条独立方向：改变访问到的数据、改变动作分布的表示、改变选择动作的依据。后续模型大多同时使用其中几条。

### 2023—2024：动作序列成为学习单元

| 时间 | 研究线索 | 关键变化 |
|---|---|---|
| 2023-03 | [Diffusion Policy](https://arxiv.org/abs/2303.04137) | 对整个动作轨迹迭代去噪，执行一部分后重新观测。 |
| 2023-04 | [ACT](https://arxiv.org/abs/2304.13705) | 并行查询未来动作，训练时用条件潜变量，执行时可在重叠预测间集成。 |
| 2023-10 | [FOWM](https://arxiv.org/abs/2310.16029) | 让离线世界模型适应真实交互。本地 TD-MPC 的学习目标包含这条研究线。 |
| 2023-12 | [EDM2](https://arxiv.org/abs/2312.02696) | 模型平均怎样为不同阶段的参数分配权重？对读本地 EMA 更新。 |
| 2024-02 | [UMI](https://arxiv.org/abs/2402.10329) | 换机体和执行频率时，动作坐标与参考时刻成为泛化条件。 |
| 2024-03 | [VQ-BeT](https://arxiv.org/abs/2403.03181) | 用学习到的残差码本表示局部动作模式，后续学习预测码与偏移。 |
| 2024-07 | [ECoT](https://arxiv.org/abs/2407.08693) | 引入可解释的中间视觉与语言目标，影响本仓库标注流程的设计。 |
| 2024-10 | [π0](https://arxiv.org/abs/2410.24164) | 把图文先验和连续动作专家接在一起。噪声时间与机器人控制时间分开。 |
| 2024-10 | [HIL-SERL](https://arxiv.org/abs/2410.21845) | 成功分类器、示范轨迹和在线接管分别提供哪些信息？ |

从同一帧预测未来动作，既可以是确定性并行回归，也可以是离散模式选择或连续生成。**动作块描述预测对象，扩散、流匹配和离散化描述学习方式。** 这也是本书按问题设置多个入口的原因。

### 2025：动作编码、语言条件、执行延迟和数据质量分化

| 时间 | 研究线索 | 阅读时要找的证据 |
|---|---|---|
| 01 | [FAST](https://arxiv.org/abs/2501.09747) | 频域量化及 BPE 能压缩多长的平滑轨迹？细小动作损失在哪里？ |
| 02 | [Hi Robot](https://arxiv.org/abs/2502.19417) | 如何用语言把高层任务和低层动作连接起来？ |
| 03 | [GR00T N1 技术报告](https://arxiv.org/abs/2503.14734) | 跨机体数据如何共享表征？本地 N1.7 的原生规格另见专章。 |
| 04—05 | [π0.5](https://arxiv.org/abs/2504.16054)、[知识隔离](https://arxiv.org/abs/2505.23705) | 连续动作、语言与离散监督进入同一模型后，梯度会流向谁？ |
| 06 | [SmolVLA](https://arxiv.org/abs/2506.01844)、[RTC](https://arxiv.org/abs/2506.07339) | 缩小一次前向成本和隐藏推理等待分别改变哪一段延迟？ |
| 07 | [多任务大行为模型研究](https://arxiv.org/abs/2507.05331) | 在相同多任务条件下怎样对照扩散与流目标？ |
| 08、09 | [EO-1](https://arxiv.org/abs/2508.21112)、[WALL-OSS](https://arxiv.org/abs/2509.11766) | 模型怎样在语言生成与动作专家之间分配注意力和监督？ |
| 09 | [SARM](https://arxiv.org/abs/2509.25358) | 不同速度的示范能否按任务阶段对齐，再用于训练样本加权？ |
| 10、11 | [X-VLA](https://arxiv.org/abs/2510.10274)、[Evo-1](https://arxiv.org/abs/2511.04555) | 一条线通过域条件适配机器人，另一条线分阶段学习图文与动作的连接。 |
| 12 | [训练期动作条件](https://arxiv.org/abs/2512.05964) | 若训练时就知道一段动作已经确定，推理时如何减少额外引导？ |

### 2026：未来观测、记忆与进度监督

| 时间 | 研究线索 | 与具体实现的关系 |
|---|---|---|
| 01 | [LingBot-VA](https://arxiv.org/abs/2601.21998) | 因果视频动作模型如何用真实观测修正已经写入的预测历史？ |
| 02 | [VLA-JEPA](https://arxiv.org/abs/2602.10098)、[TOPReward](https://arxiv.org/abs/2602.19313) | 一个把未来视觉表征当作学习目标，一个从模型对符号的概率中读出奖励线索。 |
| 03 | [RoboMeter](https://arxiv.org/abs/2603.02115)、[MEM](https://arxiv.org/abs/2603.03596)、[Fast-WAM](https://arxiv.org/abs/2603.16666) | 分别研究轨迹比较、观测记忆、视频监督与动作推理的计算分离。 |
| 03 | [Self-Flow](https://arxiv.org/abs/2603.06507) | 不同噪声水平之间如何传递表示监督？再查 FLUX.3 Action 实际保留的训练目标。 |
| 05 | [MolmoAct2](https://arxiv.org/abs/2605.02881)、[WALL-OSS 0.5](https://arxiv.org/abs/2605.30877) | 比较离散与连续动作模式，再区分连续分支的端点和速度参数化。 |
| 06 | [Cosmos 3](https://arxiv.org/abs/2606.02800)、[LaWAM](https://arxiv.org/abs/2606.15768) | 联合学习视频与动作，或通过潜在动作、视觉子目标传递信息。 |
| 07 | [LingBot-VLA 2.0](https://arxiv.org/abs/2607.06403) | 与名称相近的 LingBot-VA 对照，检查是否显式预测视频。 |
| 08 | [Faster-WAM](https://arxiv.org/abs/2608.02365)、[G0.5](https://arxiv.org/abs/2608.11739) | 通过跨层融合减少动作路径的深度，或用推理文本改变动作条件。 |
| 09 | [FineART-VLA](https://arxiv.org/abs/2609.36416) | 分层语言、离散动作与连续动作可以怎样共同训练？ |
| 10 | [Long-WAM](https://arxiv.org/abs/2610.10528) | 长历史怎样进入视频动作网络？ |
| 11 | [NAT](https://arxiv.org/abs/2611.28873) | 多尺度动作码的顺序如何控制第一段可解码动作的到达时刻？ |
| 12 | [Praxis-1](https://arxiv.org/abs/2612.04352) | 视频主干中哪些层的计算真正影响当前动作？ |

部分型号的实现依据来自技术发布、权重和上游代码。可直接查 [[algorithms/vla/dm05|DM0.5]]、[[algorithms/world/flux|FLUX.3 Action]] 和 [[algorithms/vla/groot|GR00T N1.7]]。例如 N1 系列早期报告的日期与本地 N1.7 接入日期应分别记录。

## 工程时间线：从本地 `7b8becc36` 回看

下表按事件选择可定位的提交。比如 TD-MPC 早期已经存在，表中选择的是重构节点。旧模块搬迁、回滚和再次接入都可能改变文件创建日期。要解释当前行为，仍需读本版本的实现。

### 2024：策略与执行接口成形

| 日期 | 工程事件与证据 | 今天可以顺着读 |
|---|---|---|
| 02-28、03-12 | [加入 Diffusion Policy](https://github.com/huggingface/lerobot/commit/cf5063e50)、[加入 Aloha 与 ACT](https://github.com/huggingface/lerobot/commit/9d002032d) | 同一示范怎样走两条学习路径 |
| 04-25、04-30 | [归一化迁入策略](https://github.com/huggingface/lerobot/commit/e760e4cd6)、[模型嵌入 ACTPolicy](https://github.com/huggingface/lerobot/commit/986583dc5) | 当前处理器为何还提供旧版本迁移 |
| 05-01、05-08、05-17 | [TD-MPC 重构](https://github.com/huggingface/lerobot/commit/d1855a202)、[DDIM](https://github.com/huggingface/lerobot/commit/460df2cce)、[ACT 时间集成](https://github.com/huggingface/lerobot/commit/625f0557e) | 规划、采样、执行平滑各自在哪一层 |
| 06-26、07-16 | [VQ-BeT](https://github.com/huggingface/lerobot/commit/7d1542cae)、[时间集成修正](https://github.com/huggingface/lerobot/commit/c0101f094) | 区分模式内残差与跨时间预测平均 |

### 2025：多模态策略推动数据与处理接口独立

| 日期 | 工程事件与证据 |
|---|---|
| 02-04、04-04、06-03 | [π0](https://github.com/huggingface/lerobot/commit/638d411cd)、[早期 PI0+FAST](https://github.com/huggingface/lerobot/commit/1c873df5c)、[SmolVLA](https://github.com/huggingface/lerobot/commit/bfd26eef5) |
| 06-13、06-27 | [HIL-SERL](https://github.com/huggingface/lerobot/commit/d8079587a)、[直接访问动作块](https://github.com/huggingface/lerobot/commit/f3d931e1b) |
| 08-06、09-15、09-18 | [通用处理器](https://github.com/huggingface/lerobot/commit/88f7bf01c)、[Dataset v3](https://github.com/huggingface/lerobot/commit/f55c6e89f)、[流式数据](https://github.com/huggingface/lerobot/commit/33cad3705)、[各路径使用处理管线](https://github.com/huggingface/lerobot/commit/78b866116) |
| 10-02、10-23、11-19 | [OpenPI 与 π0.5](https://github.com/huggingface/lerobot/commit/abde7be3b)、[GR00T N1.5](https://github.com/huggingface/lerobot/commit/be46bdea8)、[RTC 接入](https://github.com/huggingface/lerobot/commit/8a915c6b6) |
| 12-03、12-18、12-22 | [X-VLA](https://github.com/huggingface/lerobot/commit/43b0f17eb)、[SARM](https://github.com/huggingface/lerobot/commit/f04958527)、[WALL-X](https://github.com/huggingface/lerobot/commit/17c5a0774) |

早期将归一化放入模型，后来又把处理步骤序列化到模型旁边。这两个节点解释了一类常见兼容性问题：只迁移网络参数，旧的统计量可能还在原权重文件中。参见 [迁移脚本](../../../lerobot/src/lerobot/processor/migrate_policy_normalization.py) 与 [[architecture/processors|处理器恢复]]。

### 2026：模型接入与运行时同步变化

| 日期 | 模型或能力 | 工程意义 |
|---|---|---|
| 01-05、01-09、03-28 | [PEFT](https://github.com/huggingface/lerobot/commit/e670ac5da)、[自回归 πFAST](https://github.com/huggingface/lerobot/commit/1d86c9b7f)、[Multi-Task DiT](https://github.com/huggingface/lerobot/commit/2e069b1c4) | 微调、离散生成、多任务条件各自独立 |
| 04-01、04-02、04-23 | [相对动作](https://github.com/huggingface/lerobot/commit/15934d8d0)、[DAgger 采集](https://github.com/huggingface/lerobot/commit/818892a38)、[填充损失分母修正](https://github.com/huggingface/lerobot/commit/1add46067) | 动作参考系、标签来源与有效步数影响监督 |
| 04-28、05-06、05-12 | [独立 rollout](https://github.com/huggingface/lerobot/commit/ca87ccd94)、[奖励模块重构](https://github.com/huggingface/lerobot/commit/8a3d64033)、[EO-1](https://github.com/huggingface/lerobot/commit/e99c55af4)、[RL 重构](https://github.com/huggingface/lerobot/commit/e963e5a0c) | 部署、打分和策略更新获得不同生命周期 |
| 05-27 至 06-12 | [TOPReward](https://github.com/huggingface/lerobot/commit/e86f5af5b)、[MolmoAct2](https://github.com/huggingface/lerobot/commit/24017e960)、[RoboMeter](https://github.com/huggingface/lerobot/commit/b8ad81bf3)、[VLA-JEPA](https://github.com/huggingface/lerobot/commit/2e9cd87bb)、[语言标注](https://github.com/huggingface/lerobot/commit/cec8ee0be) | 视频可以承载动作之外的监督 |
| 07-01、07-03 | [Fast-WAM](https://github.com/huggingface/lerobot/commit/141c35320)、[LingBot-VA](https://github.com/huggingface/lerobot/commit/e275ea396)、[EVO1](https://github.com/huggingface/lerobot/commit/698d2a0e7)、[GR00T N1.7](https://github.com/huggingface/lerobot/commit/708fa1d18) | 比较视频动作联合建模与单独的动作专家 |
| 08-06 至 08-21 | [分片训练](https://github.com/huggingface/lerobot/commit/ef88d4e52)、[EMA](https://github.com/huggingface/lerobot/commit/266be2bd1)、[π0.5 MEM](https://github.com/huggingface/lerobot/commit/8ae235459)、[交互运行](https://github.com/huggingface/lerobot/commit/6adf51511)、[训练期 RTC](https://github.com/huggingface/lerobot/commit/15b19df7d) | 参数、记忆与尚未执行动作有不同更新周期 |
| 09-09 至 09-23 | [语言配方](https://github.com/huggingface/lerobot/commit/83d184ef1)、[LaWAM](https://github.com/huggingface/lerobot/commit/c73cec56b)、[FLUX 3 Action](https://github.com/huggingface/lerobot/commit/f6c0f1929) | 训练与推理需要可复现的条件表示 |
| 10-06、10-07 | [FineART-VLA](https://github.com/huggingface/lerobot/commit/11f9967b2)、[DM0.5](https://github.com/huggingface/lerobot/commit/2577da0ef)、[显式流方向](https://github.com/huggingface/lerobot/commit/140768845)、[共享训练插值](https://github.com/huggingface/lerobot/commit/200ee5359) | 同类算法可以共享数值代码，但须保留时间方向 |
| 10-13 至 10-29 | [远端推理](https://github.com/huggingface/lerobot/commit/ae2b57f12)、[WALL-OSS 0.5](https://github.com/huggingface/lerobot/commit/65258ac2c)、[LingBot-VLA 2.0](https://github.com/huggingface/lerobot/commit/8cd02c155)、[Long-WAM](https://github.com/huggingface/lerobot/commit/c386ba8bf)、[分片下的 PEFT](https://github.com/huggingface/lerobot/commit/89cc0a809) | 设备位置、历史长度和可训练参数都改变资源需求 |
| 11-03 至 11-21 | [G0.5](https://github.com/huggingface/lerobot/commit/154fdfb59)、[Cosmos3](https://github.com/huggingface/lerobot/commit/02655292c)、[仿真核心](https://github.com/huggingface/lerobot/commit/d100b030d)、[Praxis-1](https://github.com/huggingface/lerobot/commit/4864a7ec6)、[NAT VLA](https://github.com/huggingface/lerobot/commit/e5be0c16b) | 语言、视频、动作可以用不同粒度生成和消费 |
| 12-01 至 12-09 | [评分入口](https://github.com/huggingface/lerobot/commit/995507c92)、[π0 填充掩码](https://github.com/huggingface/lerobot/commit/0e2e6e824)、[跨 rank 归一化](https://github.com/huggingface/lerobot/commit/3c3b04281)、[改用数据集尺度](https://github.com/huggingface/lerobot/commit/ee71fefc1) | 相同算法名下，采样与归约的改变足以影响对照实验 |

## 三种演进，三组可复核的问题

**表示的演进。** 从单步动作到轨迹、频谱、神经 token 和视觉子目标。选取同一条有突变的夹爪轨迹，分别检查编码后的时间定位误差。可以对照 [ACT 的时间偏移](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L173)、[FAST 的动作窗口](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L246)与 [NAT 的可解码前缀](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L84)。见 [[algorithms/foundations/representations|动作表示]]。

**学习信号的演进。** 从只拟合专家动作，扩展到预测未来、估计进度、学习价值和收集自身失败。可以从[样本加权的训练入口](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L237)和[构造特征蒸馏目标的入口](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2231)分别追踪标量权重和额外目标怎样改变梯度。见 [[algorithms/foundations/comparisons|机制对照]]。

**执行的演进。** 从消费固定队列，到时间集成、异步重叠、训练期条件和流式 token。比较它们时固定观测频率、动作更新频率与最大可接受偏差，分别看首步延迟和持续运行的尾延迟。见 [[algorithms/methods/rtc|实时动作块]] 和 [[architecture/inference|推理引擎]]。
