# LeRobot 入门导论：从机器人数据到真机部署

[[index|书架]] · [[architecture/index|第一册：架构书]] · [[algorithms/index|第二册：算法书]] · [[architecture/operations/atlas|源码地图]]

LeRobot（当前基线版本 `0.7.2`）是 Hugging Face 开源的机器人学习框架，完整覆盖示范数据采集、策略模型训练、仿真评测与真机部署。对熟悉 PyTorch 与深度学习的读者而言，它可以理解为围绕具身感知与闭环控制构建的机器学习工程框架。本导论从算法研究与源码阅读的视角出发，先建立核心概念与目录全局图，再以 ACT 策略为主线串联数据、处理器、训练循环与真机控制。

## 1. 问题定义与核心抽象

以机械臂抓取桌面积木并放入盒子为例。模仿学习（Imitation Learning）最直接的范式是先由操作者通过遥操作完成若干次示范并记录轨迹，再训练策略模型复现这一映射，最后在仿真或真机环境中闭环验证并按需补充示范：

```mermaid
flowchart LR
    A[人类遥操作] --> B[机器人采集数据]
    B --> C[LeRobotDataset]
    C --> D[训练 Policy]
    D --> E[模型权重]
    E --> F[仿真评估]
    E --> G[真机部署]
    G --> B
```

整套框架围绕四个基础概念组织：

| 概念 | 定义 | 典型实例 |
|---|---|---|
| Observation（观测） | 机器人在当前时刻获取的多模态感知输入 | 多路相机画面、关节角度与末端状态 |
| Action（动作） | 下发给执行器的控制目标 | 各关节目标位置、末端增量或夹爪开度 |
| Episode（回合） | 一次完整的任务尝试轨迹 | 从初始姿态开始抓取直至放下积木 |
| Policy（策略） | 将观测映射为动作或动作分布的模型 | ACT、Diffusion Policy、π0 |

在最简形式下，确定性单步策略可表示为：

$$
a_t = \pi_\theta(o_t),
$$

其中 $o_t$ 为时刻 $t$ 的观测，$a_t$ 为对应动作，$\theta$ 为待学习参数。更深入的系统边界与循环划分见 [[architecture/core/system|系统边界]]。

## 2. 仓库目录结构

核心源码位于 [src/lerobot/](../lerobot/src/lerobot/)。按模块职责划分如下，初次阅读建议优先关注标有 `[核心]` 的数据、处理器、策略与训练入口：

```text
lerobot/
├── src/lerobot/
│   ├── scripts/          [核心] 训练、评估、采集与部署命令入口
│   ├── configs/          [核心] 实验与模型配置定义
│   ├── datasets/         [核心] 数据集存储、时间窗读取与采样
│   ├── processor/        [核心] 预处理与后处理流水线
│   ├── policies/         [核心] 各类机器人策略实现
│   ├── optim/            优化器、学习率调度与 EMA
│   ├── envs/             仿真环境工厂接口
│   ├── sim/              仿真套件底层集成
│   ├── rollout/          真机与仿真统一部署会话
│   ├── inference/        同步/异步推理与实时分块引擎
│   ├── robots/           机器人硬件抽象与驱动
│   ├── cameras/          相机采集接口
│   ├── motors/           电机总线与寄存器控制
│   ├── teleoperators/    主臂、手柄等遥操作设备
│   ├── rl/               在线强化学习系统
│   ├── rewards/          奖励模型与离线评分
│   ├── distributed/      数据并行与 FSDP2 分片
│   └── utils/            通用工具与类型约定
├── examples/             [核心] 精简教学与功能示例
├── tests/                单元与集成测试
├── benchmarks/           性能基准测试
├── docs/source/          官方文档源码
├── pyproject.toml        依赖分组与命令行入口声明
└── AGENT_GUIDE.md        快速开发指南
```

第一遍梳理代码时，可先跳过硬件驱动、强化学习与分布式模块，集中理清主干离线训练数据流：

```text
Dataset → Processor → Policy → Loss → Optimizer
```

完整 29 个一级子目录与 23 个命令行入口的反查表见 [[architecture/operations/atlas|源码地图]]。

## 3. 统一数据集格式与时间窗机制

### 3.1 LeRobotDataset 的帧结构

`LeRobotDataset` 定义了跨机器人与跨策略共享的数据集接口（[lerobot_dataset.py#L51](../lerobot/src/lerobot/datasets/lerobot_dataset.py#L51)）。以一台 30 Hz 采集、配备双相机的六自由度机械臂为例，单帧样本的典型字典结构如下（具体维度随数据集元数据变化）：

```python
{
    "observation.images.front": Tensor[3, 480, 640],
    "observation.images.wrist": Tensor[3, 480, 640],
    "observation.state":        Tensor[6],
    "action":                   Tensor[6],
    "timestamp":                1.5,
    "episode_index":            0,
    "frame_index":              45,
    "task":                     "Pick up the cube",
}
```

其中，`observation.images.*` 记录多视角视觉输入，`observation.state` 记录当前本体状态，`action` 记录对应目标命令。数据集由若干连续回合顺序组成：

```text
Dataset
├── Episode 0
│   ├── Frame 0: (obs₀, action₀)
│   ├── Frame 1: (obs₁, action₁)
│   └── ...
├── Episode 1
│   ├── Frame 0
│   └── ...
└── Episode 2
    └── ...
```

默认的 LeRobotDataset v3 格式以 Parquet 文件存储状态、动作与索引列，以 MP4 或图像存储视觉数据，并通过 `meta/` 下的元数据表维护全局行号与视频时间戳的对应关系（底层存储布局详见 [[architecture/data/storage|数据集 v3 存储]]）。

### 3.2 相对时间采样：`delta_timestamps`

机器人控制依赖时序上下文：策略常需读取过去若干帧观测，或一次预测未来一整段动作序列。LeRobot 通过 `delta_timestamps` 声明各字段相对于当前锚点时刻 $t$ 的时间偏移。例如：

```python
delta_timestamps = {
    "observation.image": [-0.2, -0.1, 0.0],
    "action": [0.0, 0.1, 0.2, 0.3],
}
```

对应的采样窗口关系如下：

```text
时间       t-0.2  t-0.1    t    t+0.1  t+0.2  t+0.3
           ──────────────────────────────────────────
观测         ●      ●      ●
动作                       ●      ●      ●      ●
```

由此，单个训练样本自动组合“过去与当前共 3 帧图像”以及“从当前时刻起连续 4 步动作”。各策略只需在配置中声明所需偏移，具体帧查找、越界边界复制与补齐掩码生成统一由数据层完成（参见 [load_lerobot_dataset.py#L112](../lerobot/examples/dataset/load_lerobot_dataset.py#L112)、[datasets/factory.py#L40](../lerobot/src/lerobot/datasets/factory.py#L40) 与 [dataset_reader.py#L297](../lerobot/src/lerobot/datasets/dataset_reader.py#L297)，深入分析见 [[architecture/data/reading|多模态时间窗读取]]）。

## 4. 策略目录组织与统一接口

所有内置策略集中存放在 [policies/](../lerobot/src/lerobot/policies/) 下，涵盖五类主流研究路线（完整对照见 [[algorithms/index|算法书总览]]）：

| 类别 | 代表模型 | 核心机制 |
|---|---|---|
| 模仿学习 | ACT | 条件变分编码与并行动作块预测 |
| 生成式策略 | Diffusion Policy | 以观测历史为条件的轨迹迭代去噪 |
| 视觉语言动作模型（VLA） | π0、π0.5、SmolVLA、GR00T | 融合预训练视觉语言主干与连续/离散动作头 |
| 强化学习与规划 | TD-MPC、HIL-SERL | 基于潜空间动力学规划或最大熵价值函数优化 |
| 世界模型 | VLA-JEPA、Fast-WAM | 利用未来视觉表征或视频预测约束策略学习 |

### 4.1 以 ACT 为例认识策略模块布局

ACT 实现结构紧凑，适合作为首读样板（[policies/act/](../lerobot/src/lerobot/policies/act/)）。仓库中绝大多数策略均沿用以下三文件分工：

```text
act/
├── __init__.py
├── configuration_act.py    模型超参数与时间偏移声明
├── modeling_act.py         网络结构、损失计算与动作队列
└── processor_act.py        输入归一化与输出反变换构建
```

**配置层（Configuration）** 在 `ACTConfig` 中声明网络规模与时序窗口（[configuration_act.py#L84](../lerobot/src/lerobot/policies/act/configuration_act.py#L84)）：

```python
n_obs_steps = 1
chunk_size = 100
n_action_steps = 100

vision_backbone = "resnet18"

dim_model = 512
n_heads = 8
n_encoder_layers = 4
n_decoder_layers = 1
```

其中三个长度参数直接决定策略的预测视界与闭环频率：

| 参数 | 作用 |
|---|---|
| `n_obs_steps` | 每次前向输入的观测时间步数 |
| `chunk_size` | 单次前向预测的未来动作步数 |
| `n_action_steps` | 单次预测后实际入队执行的步数 |

在默认设置下，ACT 根据当前观测一次预测未来 100 步动作，即动作分块（Action Chunking）：

$$
\pi_\theta(o_t) = [a_t, a_{t+1}, \ldots, a_{t+99}].
$$

**模型层（Modeling）** 将图像特征、本体状态与风格潜变量 $z$ 经 Transformer 编码器与解码器并行映射为动作块（[modeling_act.py](../lerobot/src/lerobot/policies/act/modeling_act.py)）：

```text
摄像头图像 ── ResNet ──────────┐
                              │
关节状态 ──── Linear ──────────┼── Transformer Encoder
                              │          │
潜变量 z ──── Linear ──────────┘          ↓
                                 Transformer Decoder
                                         │
                                         ↓
                                   Action Head
                                         │
                                         ↓
                                 [B, 100, action_dim]
```

训练期通过条件变分自编码器（CVAE）从示范动作推断潜变量分布，默认损失由动作重建 $L_1$ 项与 KL 散度正则项组成（[ACTPolicy.forward](../lerobot/src/lerobot/policies/act/modeling_act.py#L140)）：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{L1}} + 10 \cdot \mathcal{L}_{\mathrm{KL}}.
$$

完整推导与时间集成机制见 [[algorithms/imitation/act|ACT 专章]]。

### 4.2 策略基类接口与内部动作队列

所有策略均继承自统一抽象基类 [PreTrainedPolicy](../lerobot/src/lerobot/policies/pretrained.py)，核心方法职责如下：

| 方法 | 职责 |
|---|---|
| `forward(batch)` | 训练前向，返回损失标量（或逐样本向量）与日志字典 |
| `predict_action_chunk(batch)` | 返回完整预测动作块 |
| `select_action(batch)` | 维护内部执行状态，每次返回当前周期单步动作 |
| `reset()` | 回合切换时清空内部观测缓存与动作队列 |
| `save_pretrained()` / `from_pretrained()` | 序列化与加载策略配置及权重 |

为衔接“单次预测多步”与“每控制周期下发一步”的粒度差异，`ACTPolicy.select_action` 在内部维护一个动作队列，仅在队列为空时触发一次模型推理并截取前 `n_action_steps` 步入队（[modeling_act.py#L104](../lerobot/src/lerobot/policies/act/modeling_act.py#L104)）：

```python
if len(self._action_queue) == 0:
    actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
    self._action_queue.extend(actions.transpose(0, 1))

return self._action_queue.popleft()
```

其逐周期执行节奏为：

```text
第 1 步：模型推理 → [a₁, a₂, ... a₁₀₀] → 返回 a₁
第 2 步：从队列取出 a₂
第 3 步：从队列取出 a₃
...
第 100 步：取出 a₁₀₀
第 101 步：队列耗尽，触发新一轮推理
```

将 `chunk_size` 与 `n_action_steps` 解耦后，模型可在保持长视界训练（如 100 步）的同时，于部署时仅执行较短前缀（如前 10 步）便重新读取观测，从而在轨迹连贯性与闭环纠偏速度间灵活权衡。

## 5. 训练流程：从教学示例到正式训练脚本

教学示例 [act_training_example.py](../lerobot/examples/tutorial/act/act_training_example.py) 仅约百行，完整呈现了 LeRobot 离线训练的三个核心步骤。

### 5.1 从数据集元数据推导输入输出特征

```python
dataset_metadata = LeRobotDatasetMetadata(dataset_id)
features = dataset_to_policy_features(dataset_metadata.features)

output_features = {
    key: ft for key, ft in features.items()
    if ft.type is FeatureType.ACTION
}

input_features = {
    key: ft for key, ft in features.items()
    if key not in output_features
}
```

借此，策略配置自动获取相机路数、图像尺寸、状态维度与动作维度，而无需硬编码具体机器人规格（详见 [[architecture/core/features|特征契约]]）。

### 5.2 装配策略与处理器流水线

```python
cfg = ACTConfig(
    input_features=input_features,
    output_features=output_features,
)

policy = ACTPolicy(cfg)

preprocessor, postprocessor = make_pre_post_processors(
    cfg,
    dataset_stats=dataset_metadata.stats,
)
```

处理器（Processor）是与策略成对保存的核心抽象，负责弥合机器人物理量纲与神经网络数值范围之间的差异（[processor_act.py#L29](../lerobot/src/lerobot/policies/act/processor_act.py#L29)，详见 [[architecture/core/processors|处理器流水线]]）：

```text
原始数据
   ↓
Preprocessor
   ├── 组织 batch
   ├── 数据归一化
   └── 移动到计算设备
   ↓
Policy
   ↓
Postprocessor
   ├── 动作反归一化
   └── 移回 CPU
   ↓
机器人控制指令
```

### 5.3 核心更新循环与正式训练入口

示例中的单步更新遵循标准 PyTorch 范式：

```python
for batch in dataloader:
    batch = preprocessor(batch)

    loss, _ = policy.forward(batch)

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

> [!NOTE] 运行示例前的环境说明
> 该教学示例默认仅执行单步训练、指向 MPS 设备并在末尾包含 Hub 上传调用，适合配合源码阅读；实际本地运行前应按硬件修改设备与步数。

正式训练脚本位于 [lerobot_train.py#L522](../lerobot/src/lerobot/scripts/lerobot_train.py#L522)，在相同核心循环之上扩展了留出验证、分布式并行、混合精度、EMA、检查点续训与周期仿真评估（完整机制见 [[architecture/training/training|训练循环]]）：

```text
train()
  ├── make_train_eval_datasets()   创建训练集与留出验证集
  ├── make_policy()                构建策略或奖励模型
  ├── make_pre_post_processors()   装配并绑定处理器统计量
  ├── 创建优化器、调度器与 DataLoader
  └── Training Loop
        ├── 读取微批并预处理
        ├── update_policy()        前向、反传、梯度累积与同步更新
        ├── 记录跨进程聚合指标
        ├── 周期保存检查点
        └── 定期执行留出验证与仿真评估
```

关键跳转行号索引如下：

| 源码位置 | 职责 |
|---|---|
| [lerobot_train.py:522](../lerobot/src/lerobot/scripts/lerobot_train.py#L522) | `train()` 训练主函数 |
| [lerobot_train.py:578](../lerobot/src/lerobot/scripts/lerobot_train.py#L578) | 构造数据集 |
| [lerobot_train.py:617](../lerobot/src/lerobot/scripts/lerobot_train.py#L617) | 构造模型 |
| [lerobot_train.py:697](../lerobot/src/lerobot/scripts/lerobot_train.py#L697) | 构造预/后处理器 |
| [lerobot_train.py:845](../lerobot/src/lerobot/scripts/lerobot_train.py#L845) | 训练主循环 |
| [lerobot_train.py:171](../lerobot/src/lerobot/scripts/lerobot_train.py#L171) | `update_policy()` 单步更新 |
| [lerobot_train.py:931](../lerobot/src/lerobot/scripts/lerobot_train.py#L931) | 检查点保存入口 |

## 6. 闭环部署与硬件执行

完成训练后，策略推理与真机控制的核心闭环可参见 [act_using_example.py#L42](../lerobot/examples/tutorial/act/act_using_example.py#L42)。略去字典键名适配细节后，主循环包含四个固定环节：

```python
while True:
    obs = robot.get_observation()
    obs = preprocess(obs)
    action = model.select_action(obs)
    action = postprocess(action)
    robot.send_action(action)
```

数据由此形成从物理环境经传感器、策略网络再回到执行器的完整闭环：

```mermaid
flowchart LR
    A[真实环境] --> B[摄像头与传感器]
    B --> C[Observation]
    C --> D[Policy]
    D --> E[Action]
    E --> F[电机执行]
    F --> A
```

沿硬件层继续向下追踪，以 SO 系列机械臂为例，`get_observation()` 负责同步读取各关节当前位置与相机画面（[so_follower.py#L167](../lerobot/src/lerobot/robots/so_follower/so_follower.py#L167)），`send_action()` 负责执行安全限幅并向电机总线写入目标位置（[so_follower.py#L192](../lerobot/src/lerobot/robots/so_follower/so_follower.py#L192)）。完整部署会话、异步推理与真机控制约束详见 [[architecture/runtime/rollout|机器人部署]] 与 [[algorithms/control/control|真机控制]]。

## 7. 按二次开发目标定位源码

| 开发与修改目标 | 优先查阅源码 | 对应笔记章节 |
|---|---|---|
| 修改已有模型结构 | [policies/](../lerobot/src/lerobot/policies/) | [[algorithms/index|算法书各专章]] |
| 实现全新策略类 | [pretrained.py](../lerobot/src/lerobot/policies/pretrained.py) | [[architecture/core/policies|策略工厂]] |
| 调整训练损失与掩码 | 对应策略的 `modeling_*.py` | [[algorithms/foundations/objectives|训练目标与损失归约]] |
| 定制训练主循环 | [lerobot_train.py](../lerobot/src/lerobot/scripts/lerobot_train.py) | [[architecture/training/training|训练循环]] |
| 新增训练配置项 | [configs/train.py](../lerobot/src/lerobot/configs/train.py) | [[architecture/core/configuration|配置解析与实验装配]] |
| 修改采样策略与时间窗 | [datasets/](../lerobot/src/lerobot/datasets/) | [[algorithms/training/sampling|采样概率与梯度]] |
| 定制归一化与输入变换 | [processor/](../lerobot/src/lerobot/processor/) | [[architecture/core/processors|处理器流水线]] |
| 研究 VLA 架构 | [pi0/](../lerobot/src/lerobot/policies/pi0/)、[smolvla/](../lerobot/src/lerobot/policies/smolvla/) | [[algorithms/vla/index|VLA 卷]] |
| 仿真环境评测 | [lerobot_eval.py](../lerobot/src/lerobot/scripts/lerobot_eval.py) | [[architecture/runtime/evaluation|仿真评测]] |
| 真机示范采集 | [lerobot_record.py](../lerobot/src/lerobot/scripts/lerobot_record.py) | [[architecture/hardware/recording|采集与回放]] |
| 真机闭环部署 | [lerobot_rollout.py](../lerobot/src/lerobot/scripts/lerobot_rollout.py) | [[architecture/runtime/rollout|机器人部署]] |
| 接入新机器人本体 | [robots/](../lerobot/src/lerobot/robots/) | [[architecture/hardware/embodiment|机器人与遥操作器]] |

## 8. 推荐的循序阅读路线

具备深度学习基础的读者可按以下顺序逐步深入，前三阶段即可建立完整的数据流直觉：

| 阶段 | 阅读材料 | 建议耗时 |
|---|---|---|
| 1 | [数据集加载示例](../lerobot/examples/dataset/load_lerobot_dataset.py) | 15 分钟 |
| 2 | [ACT 训练示例](../lerobot/examples/tutorial/act/act_training_example.py) | 15 分钟 |
| 3 | [ACT 推理示例](../lerobot/examples/tutorial/act/act_using_example.py) | 10 分钟 |
| 4 | [ACT 模型实现](../lerobot/src/lerobot/policies/act/modeling_act.py) 与 [[algorithms/imitation/act|ACT 专章]] | 1–2 小时 |
| 5 | [正式训练入口](../lerobot/src/lerobot/scripts/lerobot_train.py) 与 [[architecture/training/training|训练循环]] | 1–2 小时 |
| 6 | Diffusion Policy、SmolVLA、π0 与世界模型 | 按研究方向深入 |

完成前三阶段后，建议精读 `act_training_example.py`，沿函数调用逐层核对单帧机器人数据如何转化为模型输入张量、前向输出与训练损失，随后即可顺畅进入 [[architecture/index|第一册：架构书]] 与 [[algorithms/index|第二册：算法书]] 的各专题章节。
