# 第二册 · LeRobot 算法书

[[../index|书架]] · [[architecture/index|架构书]] · [[architecture/operations/atlas|按注册名查源码]]

同一批机器人示范既可用于行为克隆、条件生成与离散词元预测，也可结合阶段进度估计做样本加权，或作为经验进入强化学习与潜空间规划。分析这些算法时，可沿四个维度拆分：部署时可用的观测条件、训练时优化的目标与归约方式、推理时必须执行的计算路径，以及触发下一次闭环决策的时机。

## 全书目录（九卷与附录，共 56 章）

| 分卷 | 章节数 | 核心内容 |
|---|---:|---|
| 第一卷　[[algorithms/foundations/index\|算法底座]] | 4 | 训练风险与损失归约、五种动作表示、扩散与流匹配统一视角、多模态注意力与 KV 缓存 |
| 第二卷　[[algorithms/imitation/index\|模仿学习]] | 5 | 条件变分动作块（ACT）、条件扩散（Diffusion Policy）、残差码本（VQ-BeT）、多任务 DiT 与 DAgger |
| 第三卷　[[algorithms/vla/index\|视觉语言动作模型（VLA）]] | 16 | 双专家流匹配、动作分词、跨本体适配，以及语言推理与动作生成的联合训练 |
| 第四卷　[[algorithms/world/index\|世界模型与视频动作模型]] | 8 | 表征预测、视频辅助监督、潜在动作子目标、长历史记忆与视频-动作联合建模 |
| 第五卷　[[algorithms/rl/index\|强化学习与潜空间规划]] | 4 | 潜空间模型预测控制（TD-MPC）、最大熵连续-离散策略（SAC）、经验回放与人工介入强化学习（HIL-SERL） |
| 第六卷　[[algorithms/reward/index\|奖励建模与数据加权]] | 5 | 成功分类器、阶段对齐进度（SARM）、前缀似然进度（TOPReward）、轨迹比较（RoboMeter）与进度加权（RA-BC） |
| 第七卷　[[algorithms/training/index\|数据、优化与微调]] | 6 | 锚点采样与流式池、归一化统计、视觉预处理、动作参考系、混合精度优化与冻结/LoRA 适配 |
| 第八卷　[[algorithms/control/index\|推理调度与真机控制]] | 5 | 实时动作分块（RTC）、异步队列调度、分层语言规划、运动学逆解与真机底层控制 |
| 第九卷　[[algorithms/evaluation/index\|实验设计与评测]] | 2 | 可控对比实验设计、闭环成功率统计、Wilson 置信区间与配对检验 |
| 附录　[[algorithms/appendix/index\|演进时间线]] | 1 | 2011—2026 年研究进展与 LeRobot 工程接入双时间线 |

各卷按算法问题组织，例如 TD-MPC 归入强化学习与潜空间规划卷，VLA-JEPA 归入世界模型卷，DAgger 归入模仿学习卷。实际查验策略注册名与实现入口时，可对照 [[architecture/operations/atlas|31 个策略注册名]]（其中两个 Cosmos 3 变体合为一章）。

## 策略范式总览

“采用 Transformer”“属于 VLA”与“预测未来视频”分别描述网络结构、输入模态与预测目标，三者可同时成立。比较不同算法时，宜剥离模型名称，按学习目标、推理开销与核心假设对照：

| 范式路线 | 训练时的核心目标 | 单次决策的计算过程 | 适用前提与核心假设 |
|---|---|---|---|
| [[algorithms/imitation/act\|ACT]] | 动作块重建与条件潜变量 KL 正则 | 单次并行解码，随后队列执行或时间集成 | 局部连续运动可由固定时间查询与共享潜变量概括 |
| [[algorithms/imitation/diffusion\|Diffusion Policy]] | 观测条件下的轨迹去噪 | 多步迭代去噪并截取可执行片段 | 不同初始噪声可覆盖同一观测下的多条可行路径 |
| [[algorithms/imitation/vqbet\|VQ-BeT]] | 残差码本重建、离散分类与连续残差 | 选择离散动作码并叠加连续偏移 | 示范中存在可复用的局部动作模式 |
| [[algorithms/imitation/multitask\|Multi-Task DiT]] | 语言条件下的扩散或流匹配目标 | 按训练目标选用对应采样器与积分步 | 语言条件能够区分同一场景中的不同操作目标 |
| 连续 VLA（如 [[algorithms/vla/pi0\|π0]]） | 图文条件下的动作速度场或端点误差（部分含语言损失） | 预填充图文前缀，多步迭代动作专家 | 预训练图文表征可与高精度连续控制协同迁移 |
| 离散 VLA（如 [[algorithms/vla/fast\|π0-FAST]]、[[algorithms/vla/nat\|NAT-VLA]]） | 动作 token 的自回归条件概率 | 逐词解码并反变换为连续动作 | 离散压缩可在有限词元长度内保留关键接触事件 |
| 世界与视频动作模型（如 [[algorithms/world/fastwam\|Fast-WAM]]） | 视觉未来表征/视频与动作的联合或分支目标 | 视依赖关系仅编码当前帧或同步生成未来潜视频 | 未来视觉预测提供的动力学约束可改善动作泛化 |
| [[algorithms/rl/tdmpc\|TD-MPC]] | 潜状态动力学一致性、奖励与价值回归 | 潜空间展开候选动作序列并按回报排序 | 短期潜动力学与末端价值可可靠区分候选轨迹 |
| [[algorithms/rl/sac\|SAC]] | 最大熵软价值、策略与自动温度调节 | 从连续高斯分布采样，可选拼接离散夹爪头 | 离策略经验重用与熵探索可带来长期回报提升 |

上述路线在源码层面存在重要交汇：Multi-Task DiT 在同一 DiT 主干上支持扩散与流匹配两类目标（[modeling_multi_task_dit.py#L101](../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L101)）；TD-MPC 可配置直接执行策略或进入潜空间规划（[modeling_tdmpc.py#L125](../../lerobot/src/lerobot/policies/tdmpc/modeling_tdmpc.py#L125)）；Gaussian Actor 将动作与对数概率返回给独立算法层完成更新（[modeling_gaussian_actor.py#L113](../../lerobot/src/lerobot/policies/gaussian_actor/modeling_gaussian_actor.py#L113)）。

## 按研究问题与排查目标阅读

1. **状态分布偏移与人类反馈**：从 [[algorithms/imitation/dagger|DAgger]] 的在线纠错采集出发，对照 [[algorithms/rl/hil|HIL-SERL]] 的强化学习接入与 [[algorithms/reward/weighting|RA-BC]] 的离线进度加权。
2. **动作块的多模态表示**：顺读 [[algorithms/imitation/act|ACT]]、[[algorithms/imitation/diffusion|Diffusion Policy]]、[[algorithms/imitation/vqbet|VQ-BeT]] 与 [[algorithms/imitation/multitask|Multi-Task DiT]]。
3. **图文先验与动作接口**：以 [[algorithms/vla/pi0|π0]] 和 [[algorithms/vla/pi05|π0.5]] 掌握连续双专家范式，再对照 [[algorithms/vla/fast|π0-FAST]] 与 [[algorithms/vla/nat|NAT-VLA]] 的频域/时域离散化权衡。
4. **未来视觉的监督与计算边界**：在 [[algorithms/world/index|世界模型卷]] 中辨析 [[algorithms/world/jepa|表征预测]]、[[algorithms/world/fastwam|训练期视频监督]]、[[algorithms/world/lawam|截断梯度子目标]] 与 [[algorithms/world/praxis|逐层视频读取]]。
5. **低延迟与动作块衔接**：结合 [[algorithms/control/rtc|实时动作分块]]、[[algorithms/control/scheduling|异步调度与插值]] 与 [[algorithms/control/planning|分层语言规划]]。

## 常见异常的对照实验入口

| 观察到的现象 | 优先设计的对照实验 | 可区分的根因 |
|---|---|---|
| 单步预测准确，整段轨迹逐渐漂移 | 固定权重，仅调节执行长度与重观测频率 | 增量误差累积与闭环反馈延迟 |
| 更改语言指令后仍执行原目标 | 固定图像并配对两条冲突指令，检查实际提示与有效 token | 任务分布捷径与条件管线损坏 |
| 离线重建良好，迁移到新机体即失败 | 按名称核对状态/动作顺序、单位、坐标系与掩码，再测编解码 | 具身映射错误与策略泛化不足 |
| 离线回放正常，轻微扰动即失效 | 分别统计正常起点与受扰/纠错起点的成功率 | 示范覆盖不足与恢复能力缺陷 |
| 预测视频清晰但控制精度差 | 固定动作损失尺度，分离视频辅助梯度与前向条件依赖 | 视觉生成质量与可控表征信息 |

详细的变量控制、独立试验单位与统计检验方法见 [[algorithms/evaluation/research|可控策略比较]] 与 [[algorithms/evaluation/metrics|评测指标]]。

## 常用符号与术语约定

各模型专章遵循自身论文章节符号并在章首明确定义；跨卷阅读时可参照下表核对易混概念：

| 术语与符号 | 在本书中的含义 | 核对要点 |
|---|---|---|
| 观测 $o_t$、状态 $s_t$ | 相机图像、本体关节与环境字段，或模型内部潜状态 | 量纲、字段顺序、采样时刻与历史长度 |
| 动作 $a_t$、动作块 $A$ | 单步控制命令与按时间排列的动作序列 | 绝对位置、相对锚点还是逐步增量 |
| 批大小 $B$、长度 $H$、维度 $D$ | 常见动作张量形状为 `[B, H, D]` | 时间补齐掩码与无效动作维度掩码须区分 |
| 预测长度、执行长度 | 单次规划步数与实际入队消费步数 | 是否含历史步、实际消费到哪一列 |
| 锚点 | 数据窗口采样起点，或恢复相对动作的参考状态 | 对应帧号、时刻还是末端位姿 |
| 前缀 | 已知图文提示、已生成 token，或已承诺执行的旧动作 | 是否可缓存、是否截断梯度、何时失效 |
| 流时间、控制时间 | 从噪声到数据的数值积分进度，与外界物理时刻 | 噪声所在端点（0 或 1）、积分方向与控制频率 |
| 微批、更新步、回合 | 单次前后向、梯度累积后的一次参数更新与一次完整交互 | 梯度累积步数、跳过更新与回合重置边界 |
| 奖励、进度、价值 | 即时反馈标量、任务完成比例与折扣未来回报估计 | 数值尺度、折扣因子、终止掩码与时间窗口 |
