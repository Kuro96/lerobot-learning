# 源码地图：目录职责、命令入口与模型注册表

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/operations/index|运维与案例卷]] · [[architecture/operations/journeys|上一章：跨模块故障追踪案例]] · [[algorithms/foundations/objectives|下一章：训练目标与损失归约（第二册）]] · [[algorithms/index|算法目录]]

本章以 LeRobot 0.7.2 为基线，汇总数据采集、训练与在线执行等子系统的源码入口（[对应的本地提交](https://github.com/huggingface/lerobot/tree/7b8becc3678ce997f3ed942d2f46db538642b266)）。查找实现时，可按目录确定状态归属，按命令定位负责配置解析与组件装配的脚本，或按配置中的 `type` 查找策略和奖励模型的注册点。表中的源码路径均相对于本章，章节链接指向架构书中的调用流程或算法书中的原理推导。

## 1. 一级子目录与子系统职责

核心包中有 29 个包含 Python 文件的一级子目录，合计 710 个 `.py` 文件，其中包括自动生成的协议代码和随仓库分发的模型实现（[src/lerobot](../../../lerobot/src/lerobot/)）。包根目录下另有 3 个 Python 文件和 1 个资源目录。下表按子系统列出文件分布与主要职责，包之间的依赖方向见 [[architecture/core/packages|包依赖图]]。

| 目录 | 文件数 | 主要职责 | 相关章节 |
|---|---:|---|---|
| [scripts](../../../lerobot/src/lerobot/scripts/) | 25 | 把参数、工厂和生命周期组装成一次运行 | [[architecture/core/configuration\|配置]] |
| [configs](../../../lerobot/src/lerobot/configs/) | 12 | 类型、默认值、选择注册、时间偏移、训练和评测设置 | [[architecture/core/configuration\|配置]] |
| [common](../../../lerobot/src/lerobot/common/) | 4 | 控制辅助、训练状态、实验追踪等跨包协作 | [[architecture/training/checkpoints\|检查点]] |
| [utils](../../../lerobot/src/lerobot/utils/) | 30 | 键名、转换、设备、时钟、随机状态、记录与显示 | [[architecture/core/contracts\|契约]]、[[architecture/operations/telemetry\|遥测]] |
| [cameras](../../../lerobot/src/lerobot/cameras/) | 14 | 相机连接、预热、最新帧与深度接口 | [[architecture/hardware/devices\|设备]] |
| [motors](../../../lerobot/src/lerobot/motors/) | 13 | 总线、寄存器、量程、校准和反馈 | [[architecture/hardware/devices\|设备]] |
| [robots](../../../lerobot/src/lerobot/robots/) | 72 | 观测和执行器的具名分量、组合设备、仿真机器人 | [[architecture/hardware/embodiment\|机器人]] |
| [teleoperators](../../../lerobot/src/lerobot/teleoperators/) | 63 | 主臂、输入设备、组合遥操、反馈返回 | [[architecture/hardware/recording\|采集]] |
| [model](../../../lerobot/src/lerobot/model/) | 2 | 由机器人描述求末端位姿和关节逆解 | [[algorithms/control/kinematics\|运动学]] |
| [controllers](../../../lerobot/src/lerobot/controllers/) | 5 | Unitree G1 的行走和全身控制 | [[algorithms/control/control\|反馈控制]] |
| [datasets](../../../lerobot/src/lerobot/datasets/) | 28 | 元数据、表格、视频、采样、合并、消息和评分 | [[architecture/data/storage\|存储]]、[[architecture/data/reading\|读取]] |
| [streaming](../../../lerobot/src/lerobot/streaming/) | 10 | 轨迹位置、字节区间、索引、缓存和预取 | [[architecture/data/streaming\|流式训练]] |
| [annotations](../../../lerobot/src/lerobot/annotations/) | 15 | 从轨迹生成持续语言标注和瞬时事件 | [[architecture/data/annotations\|标注]] |
| [data_processing](../../../lerobot/src/lerobot/data_processing/) | 3 | SARM 子任务区间和阶段时间比例 | [[algorithms/reward/sarm\|阶段奖励]] |
| [processor](../../../lerobot/src/lerobot/processor/) | 26 | 过渡数据、可序列化步骤、状态与动作变换 | [[architecture/core/processors\|处理器]] |
| [transforms](../../../lerobot/src/lerobot/transforms/) | 3 | 图像扰动、随机参数和批处理 | [[algorithms/training/imaging\|图像算法]] |
| [policies](../../../lerobot/src/lerobot/policies/) | 249 | 模型配置、权重、动作、记忆与分块接口 | [[architecture/core/policies\|策略工厂]] |
| [rewards](../../../lerobot/src/lerobot/rewards/) | 26 | 奖励学习、预测和逐帧评分适配 | [[architecture/training/rewards\|奖励路径]] |
| [rl](../../../lerobot/src/lerobot/rl/) | 21 | 在线采集、经验、算法和权重传递 | [[architecture/training/reinforcement\|强化学习]] |
| [optim](../../../lerobot/src/lerobot/optim/) | 7 | 优化器、裁剪、梯度缩放、EMA 和学习率 | [[algorithms/training/optimization\|优化]] |
| [distributed](../../../lerobot/src/lerobot/distributed/) | 5 | 并行维度、分片、通信与分布式保存 | [[architecture/training/distributed\|分布式]] |
| [jobs](../../../lerobot/src/lerobot/jobs/) | 4 | 远端作业的数据准备、配置与状态跟踪 | [[architecture/operations/operations\|作业]] |
| [envs](../../../lerobot/src/lerobot/envs/) | 4 | 环境类型、任务选择和环境处理器 | [[architecture/runtime/simulation\|仿真]] |
| [sim](../../../lerobot/src/lerobot/sim/) | 18 | 仿真描述符、套件适配、本地向量化与回合语义 | [[architecture/runtime/evaluation\|评测]] |
| [env_server](../../../lerobot/src/lerobot/env_server/) | 4 | 环境服务端、客户端与控制协议 | [[architecture/runtime/simulation\|环境服务]] |
| [inference](../../../lerobot/src/lerobot/inference/) | 12 | 推理时序、动作块校验、指令版本和发送许可 | [[architecture/runtime/inference\|推理引擎]] |
| [rollout](../../../lerobot/src/lerobot/rollout/) | 17 | 机器人资源、运行策略、交互、接管和记录 | [[architecture/runtime/rollout\|部署]] |
| [remote_inference](../../../lerobot/src/lerobot/remote_inference/) | 9 | 服务发现、会话、远端模型、请求与编解码 | [[architecture/runtime/remote\|远端推理]] |
| [transport](../../../lerobot/src/lerobot/transport/) | 9 | 消息协议、载荷传送及 RL 使用的服务定义 | [[architecture/runtime/transport\|传输]] |

包的初始化模块提供版本号和部分可选依赖组（extra）的信息（[`__init__.py`](../../../lerobot/src/lerobot/__init__.py#L34)）。版本号的来源可通过版本文件与构建声明核查（[`__version__.py`](../../../lerobot/src/lerobot/__version__.py)、[构建声明](../../../lerobot/pyproject.toml)）。公共类型模块定义动作、预测和 `EnvTransition` 等跨包契约（[lerobot_types.py](../../../lerobot/src/lerobot/lerobot_types.py#L60)）。策略与奖励模型的模型卡模板存放在同一目录，数据集卡使用独立模板（[templates](../../../lerobot/src/lerobot/templates/)、[数据集卡模板](../../../lerobot/src/lerobot/datasets/card_template.md)）。

## 2. 命令注册表与入口脚本

构建声明将 23 个命令名映射到各自的脚本入口（[pyproject.toml](../../../lerobot/pyproject.toml#L402)）。下表按任务排列，涵盖设备探测与校准、示范采集、数据处理、模型训练、仿真评测和真机部署。命令名链接到入口脚本，相关章节说明脚本如何装配各组件并管理其生命周期。

| 命令 | 主要任务与输出 | 相关章节 |
|---|---|---|
| [lerobot-info](../../../lerobot/src/lerobot/scripts/lerobot_info.py#L68) | 解释器、依赖、设备与已安装的脚本信息 | [[architecture/core/packages\|依赖]] |
| [lerobot-find-port](../../../lerobot/src/lerobot/scripts/lerobot_find_port.py) | 串口设备定位 | [[architecture/hardware/devices\|设备]] |
| [lerobot-find-cameras](../../../lerobot/src/lerobot/scripts/lerobot_find_cameras.py) | 相机枚举和画面检查 | [[architecture/hardware/devices\|相机]] |
| [lerobot-setup-can](../../../lerobot/src/lerobot/scripts/lerobot_setup_can.py#L339) | CAN 配置、主动探测与测速；探测可使能电机 | [[architecture/operations/telemetry\|反馈确认]] |
| [lerobot-setup-motors](../../../lerobot/src/lerobot/scripts/lerobot_setup_motors.py) | 电机地址等初始配置 | [[architecture/hardware/devices\|总线]] |
| [lerobot-calibrate](../../../lerobot/src/lerobot/scripts/lerobot_calibrate.py) | 机体和遥操校准 | [[architecture/hardware/devices\|校准]] |
| [lerobot-find-joint-limits](../../../lerobot/src/lerobot/scripts/lerobot_find_joint_limits.py) | 关节与末端活动范围 | [[algorithms/control/kinematics\|运动学]] |
| [lerobot-teleoperate](../../../lerobot/src/lerobot/scripts/lerobot_teleoperate.py) | 将主端输入映射到从端 | [[architecture/hardware/embodiment\|机体适配]] |
| [lerobot-record](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L288) | 录制示范、保存回合 | [[architecture/hardware/recording\|采集]] |
| [lerobot-replay](../../../lerobot/src/lerobot/scripts/lerobot_replay.py) | 取数据集中的命令并发送给机器人 | [[architecture/hardware/recording\|回放]] |
| [lerobot-dataset-viz](../../../lerobot/src/lerobot/scripts/lerobot_dataset_viz.py#L193) | 浏览指定回合、动作与可选分数 | [[architecture/operations/telemetry\|可视化]] |
| [lerobot-imgtransform-viz](../../../lerobot/src/lerobot/scripts/lerobot_imgtransform_viz.py#L112) | 用首路首帧导出单项与组合增强示例 | [[algorithms/training/imaging\|视觉变换]] |
| [lerobot-edit-dataset](../../../lerobot/src/lerobot/scripts/lerobot_edit_dataset.py) | 修改、选择或重新组织轨迹与特征 | [[architecture/data/mixtures\|数据组织]] |
| [lerobot-build-mp4-sidecar](../../../lerobot/src/lerobot/scripts/lerobot_build_mp4_sidecar.py) | 为范围读取准备视频索引 | [[architecture/data/streaming\|范围读取]] |
| [lerobot-annotate](../../../lerobot/src/lerobot/scripts/lerobot_annotate.py#L73) | 生成语言标注 | [[architecture/data/annotations\|语言与阶段]] |
| [lerobot-score](../../../lerobot/src/lerobot/scripts/lerobot_score.py#L117) | 输出指定评分器的逐帧信号 | [[architecture/training/rewards\|评分]] |
| [lerobot-train-tokenizer](../../../lerobot/src/lerobot/scripts/lerobot_train_tokenizer.py#L383) | 从动作窗口训练 FAST 编码器 | [[algorithms/vla/fast\|FAST]] |
| [lerobot-train](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L540) | 训练策略或可训练的奖励模型，支持分派作业 | [[architecture/training/training\|训练]] |
| [lerobot-convert-dcp](../../../lerobot/src/lerobot/scripts/lerobot_convert_dcp.py) | 从分布式检查点导出可加载权重 | [[architecture/training/checkpoints\|恢复与导出]] |
| [lerobot-env-server](../../../lerobot/src/lerobot/scripts/lerobot_env_server.py) | 把仿真环境放进独立服务 | [[architecture/runtime/simulation\|环境服务]] |
| [lerobot-eval](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L181) | 运行任务、记录轨迹并聚合评测结果 | [[architecture/runtime/evaluation\|评测]] |
| [lerobot-policy-server](../../../lerobot/src/lerobot/scripts/lerobot_policy_server.py) | 提供推理会话和动作块 | [[architecture/runtime/remote\|策略服务]] |
| [lerobot-rollout](../../../lerobot/src/lerobot/scripts/lerobot_rollout.py) | 装配在线控制、推理和可选采集 | [[architecture/runtime/rollout\|执行]] |

> [!NOTE] 命令注册表之外的数据迁移与训练入口
> `scripts` 目录还提供两个迁移工具，分别用于补充数据集的分位数统计量和将数据集布局从 v2.1 迁移到 v3.0（[augment_dataset_quantile_stats.py](../../../lerobot/src/lerobot/scripts/augment_dataset_quantile_stats.py#L213)、[convert_dataset_v21_to_v30.py](../../../lerobot/src/lerobot/scripts/convert_dataset_v21_to_v30.py#L467)）。复现实验时，应按训练方式选择入口：离线训练由 `lerobot-train` 启动，在线强化学习则从 `rl` 包启动，使用独立的配置、经验回放与更新循环（[train_rl.py](../../../lerobot/src/lerobot/rl/train_rl.py)）。

## 3. 策略注册名与模型类解析

各策略的配置类由策略包统一导出（[策略包导出](../../../lerobot/src/lerobot/policies/__init__.py#L15)）。策略工厂按 `type` 查找对应的配置类，再从建模模块中动态解析策略类（[动态类解析](../../../lerobot/src/lerobot/policies/factory.py#L84)）。下表按本书的讲解顺序列出 31 个策略注册名，每行依次给出配置注册点、算法推导所在的专章和该策略的实现要点。

| `type` | 算法专章 | 主要实现差异 |
|---|---|---|
| [`act`](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L22) | [[algorithms/imitation/act\|ACT]] | 训练潜变量、动作块与时间集成 |
| [`diffusion`](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L23) | [[algorithms/imitation/diffusion\|Diffusion Policy]] | 历史偏移和去噪后的执行切片 |
| [`vqbet`](../../../lerobot/src/lerobot/policies/vqbet/configuration_vqbet.py#L25) | [[algorithms/imitation/vqbet\|VQ-BeT]] | VQ-VAE 阶段与后续码、残差预测 |
| [`multi_task_dit`](../../../lerobot/src/lerobot/policies/multi_task_dit/configuration_multi_task_dit.py#L24) | [[algorithms/imitation/multitask\|Multi-Task DiT]] | 条件调制、扩散或流目标 |
| [`pi0`](../../../lerobot/src/lerobot/policies/pi0/configuration_pi0.py#L30) | [[algorithms/vla/pi0\|π0]] | 状态位置与有效动作归约 |
| [`pi05`](../../../lerobot/src/lerobot/policies/pi05/configuration_pi05.py#L30) | [[algorithms/vla/pi05\|π0.5]] | 状态提示、记忆与训练期 RTC |
| [`pi0_fast`](../../../lerobot/src/lerobot/policies/pi0_fast/configuration_pi0_fast.py#L30) | [[algorithms/vla/fast\|π0-FAST]] | 频域动作 token 与逆变换 |
| [`smolvla`](../../../lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py#L24) | [[algorithms/vla/smolvla\|SmolVLA]] | 交替注意力与层数匹配 |
| [`groot`](../../../lerobot/src/lerobot/policies/groot/configuration_groot.py#L244) | [[algorithms/vla/groot\|GR00T N1.7]] | 原生动作规格与机体映射 |
| [`xvla`](../../../lerobot/src/lerobot/policies/xvla/configuration_xvla.py#L78) | [[algorithms/vla/xvla\|X-VLA]] | 域编号、软提示与动作空间 |
| [`wall_x`](../../../lerobot/src/lerobot/policies/wall_x/configuration_wall_x.py#L47) | [[algorithms/vla/wallx\|WALL-X]] | 同一序列的语言与动作掩码 |
| [`wall_oss_05`](../../../lerobot/src/lerobot/policies/wall_oss_05/configuration_wall_oss_05.py#L55) | [[algorithms/vla/wall05\|WALL-OSS 0.5]] | 端点预测与速度恢复 |
| [`molmoact2`](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L278) | [[algorithms/vla/molmoact2\|MolmoAct2]] | 离散和连续模式如何选择 |
| [`lingbot_vla_v2`](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/configuration_lingbot_vla_v2.py#L42) | [[algorithms/vla/lingbot_vla2\|LingBot-VLA 2.0]] | 共享槽位、稀疏专家与蒸馏 |
| [`eo1`](../../../lerobot/src/lerobot/policies/eo1/configuration_eo1.py#L72) | [[algorithms/vla/eo1\|EO-1]] | 交错消息和稀疏文字监督 |
| [`nat_vla`](../../../lerobot/src/lerobot/policies/nat_vla/configuration_nat_vla.py#L26) | [[algorithms/vla/nat\|NAT-VLA]] | 时间前缀与提前解码 |
| [`evo1`](../../../lerobot/src/lerobot/policies/evo1/configuration_evo1.py#L32) | [[algorithms/vla/evo1\|EVO1]] | 两阶段训练和跨时间池化 |
| [`g05`](../../../lerobot/src/lerobot/policies/g05/configuration_g05.py#L265) | [[algorithms/vla/g05\|G0.5]] | 视觉记忆、语言推理与双动作头 |
| [`dm05`](../../../lerobot/src/lerobot/policies/dm05/configuration_dm05.py#L36) | [[algorithms/vla/dm05\|DM0.5]] | 逐层上下文与动作预填 |
| [`fineart_vla`](../../../lerobot/src/lerobot/policies/fineart_vla/configuration_fineart_vla.py#L58) | [[algorithms/vla/fineart\|FineART-VLA]] | 多目标梯度路径 |
| [`vla_jepa`](../../../lerobot/src/lerobot/policies/vla_jepa/configuration_vla_jepa.py#L31) | [[algorithms/world/jepa\|VLA-JEPA]] | 预测未来表征时的因果性 |
| [`fastwam`](../../../lerobot/src/lerobot/policies/fastwam/configuration_fastwam.py#L158) | [[algorithms/world/fastwam\|Fast-WAM]] | 动作对首帧和未来视频的依赖 |
| [`longwam`](../../../lerobot/src/lerobot/policies/longwam/configuration_longwam.py#L13) | [[algorithms/world/longwam\|Long-WAM]] | 历史采样与解码方式 |
| [`lawam`](../../../lerobot/src/lerobot/policies/lawam/configuration_lawam.py#L62) | [[algorithms/world/lawam\|LaWAM]] | 潜在动作与视觉子目标 |
| [`cosmos3_nano`](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L571) | [[algorithms/world/cosmos\|Cosmos3 Nano]] | 与 Edge 共享实现，按配置选择变体 |
| [`cosmos3_edge`](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L580) | [[algorithms/world/cosmos\|Cosmos3 Edge]] | 对照两种注意力结构与时序 |
| [`flux3`](../../../lerobot/src/lerobot/policies/flux3/configuration_flux3.py#L45) | [[algorithms/world/flux\|FLUX.3 Action]] | 命令增量、历史快照与联合目标 |
| [`lingbot_va`](../../../lerobot/src/lerobot/policies/lingbot_va/configuration_lingbot_va.py#L35) | [[algorithms/world/lingbot_va\|LingBot-VA]] | 视频、动作缓存与真实观测回写 |
| [`praxis`](../../../lerobot/src/lerobot/policies/praxis/configuration_praxis.py#L64) | [[algorithms/world/praxis\|Praxis-1]] | 视频中间层与动作专家 |
| [`tdmpc`](../../../lerobot/src/lerobot/policies/tdmpc/configuration_tdmpc.py#L23) | [[algorithms/rl/tdmpc\|TD-MPC]] | 潜空间展开、价值与规划 |
| [`gaussian_actor`](../../../lerobot/src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py#L84) | [[algorithms/rl/sac\|Gaussian Actor 和 SAC]] | 单步连续采样与可选离散动作 |

> [!NOTE] 策略、更新规则与执行机制的组合
> 在线强化学习分别配置策略和更新规则。例如，`gaussian_actor` 指定动作采样策略，`sac` 指定更新规则，二者由算法工厂组合（[强化学习算法工厂](../../../lerobot/src/lerobot/rl/algorithms/factory.py#L62)）。执行与采集机制也可供多种模型复用：`policies/rtc` 提供 [[algorithms/control/rtc|实时分块]]，`rollout/strategies/dagger.py` 管理 [[algorithms/imitation/dagger|接管式采集]]。

## 4. 奖励模型注册表与评分结果的复用

下表列出 4 个奖励模型的配置注册名。奖励模型基类根据子类是否重写训练用的 `forward` 方法判断模型能否参与训练（[奖励基类](../../../lerobot/src/lerobot/rewards/pretrained.py#L185)）。逐帧评分器由评分工厂单独构建（[评分工厂](../../../lerobot/src/lerobot/rewards/factory.py#L150)）。若要将预测的进度用于动作学习，还需通过样本加权器将进度信号转换为训练样本的权重（[样本加权器](../../../lerobot/src/lerobot/utils/sample_weighting.py#L133)，详见 [[algorithms/reward/weighting|RA-BC]]）。

| 奖励配置 | 算法专章 | 主要用途 |
|---|---|---|
| [`reward_classifier`](../../../lerobot/src/lerobot/rewards/classifier/configuration_classifier.py#L21) | [[algorithms/reward/classifier\|分类器]] | 学习事件或成功信号 |
| [`sarm`](../../../lerobot/src/lerobot/rewards/sarm/configuration_sarm.py#L46) | [[algorithms/reward/sarm\|SARM]] | 学习阶段与阶段内进度 |
| [`topreward`](../../../lerobot/src/lerobot/rewards/topreward/configuration_topreward.py#L49) | [[algorithms/reward/topreward\|TOPReward]] | 通过指定词的对数概率评分，本地推理 |
| [`robometer`](../../../lerobot/src/lerobot/rewards/robometer/configuration_robometer.py#L66) | [[algorithms/reward/robometer\|RoboMeter]] | 从视频读出进度等信号，本地推理 |

## 5. 核心包外的工程资料与核查路径

| 核查问题 | 查阅入口 | 核对依据 |
|---|---|---|
| 一个行为是公开约定还是实现细节 | [用户文档](../../../lerobot/docs/source/)、[入门向导](../../../lerobot/AGENT_GUIDE.md) | [tests](../../../lerobot/tests/) 中的输入输出例子、对应脚本的实际分支 |
| 旧数据或模型如何移植 | [数据移植示例](../../../lerobot/examples/port_datasets/)、[兼容性示例](../../../lerobot/examples/backward_compatibility/) | [归一化迁移](../../../lerobot/src/lerobot/processor/migrate_policy_normalization.py)、[数据编辑工具](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L330) |
| 基座权重怎样转成机体配置 | [Praxis 示例](../../../lerobot/examples/praxis/)、[FLUX.3 示例](../../../lerobot/examples/flux3/) | 具体模型的权重加载、坐标变换和统计量 |
| 如何把模型计算和控制周期分开测量 | [模型基准](../../../lerobot/benchmarks/)、[RTC 示例](../../../lerobot/examples/rtc/)、[远端推理示例](../../../lerobot/examples/remote_inference/) | [计时器](../../../lerobot/src/lerobot/utils/cycle_timer.py#L353)与[[architecture/operations/telemetry\|实测时钟]] |
| 哪些依赖、容器、用例共同决定发布结果 | [构建脚本](../../../lerobot/setup.py)、[发行文件](../../../lerobot/MANIFEST.in)、[锁文件](../../../lerobot/uv.lock)、[容器](../../../lerobot/docker/) | [自动化工作流](../../../lerobot/.github/workflows/)、[端到端目标](../../../lerobot/Makefile)、[仿真任务工具](../../../lerobot/scripts/ci/) |

评估接口变更的影响时，可按 [[architecture/operations/extensions|扩展设计]] 中的接口契约，核查哪些模块提供或使用该接口，以及调用方依赖哪些输入与输出。若已知异常观测或回合编号，可按 [[architecture/operations/journeys|跨模块追踪]] 中的方法，沿调用链逐步比对同一帧的数据，定位实际值与预期值首次出现偏差的调用。
