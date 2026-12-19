# LeRobot 入门：从机器人数据到真机部署

这个 repo 是 Hugging Face 的 **LeRobot**，当前仓库版本是 `0.7.2`。它是一个面向机器人学习（Robot Learning）的框架，覆盖数据采集、模型训练、仿真评估和真机部署。

如果你熟悉深度学习，可以把它理解成一个围绕机器人任务构建的机器学习框架。

我们从**算法研究和源码开发的视角**入门，先建立整体认识，再用 ACT 模型串起整个仓库。

## 一、LeRobot 在解决什么问题？

假设我们想教一个机械臂把桌上的积木放进盒子里。

最简单的方案是模仿学习（Imitation Learning）：人类先操作机械臂完成任务几十次，记录操作过程，然后让模型学习人类的行为。

整个过程如下：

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

在这个过程中，有四个最重要的概念：

| 概念 | 含义 | 举例 |
|---|---|---|
| Observation | 机器人当前感知到的信息 | 摄像头画面、关节角度 |
| Action | 机器人要执行的动作 | 各个关节的目标位置 |
| Episode | 一次完整的任务过程 | 从开始抓取到放下积木 |
| Policy | 根据观测决定动作的模型 | ACT、Diffusion Policy、π0 |

从数学角度看，一个简单的机器人策略就是：

$$
a_t = \pi_\theta(o_t)
$$

其中 $o_t$ 是当前观测，$a_t$ 是要执行的动作，$\theta$ 是模型参数。

LeRobot 的大部分代码都围绕这几个概念展开。

## 二、先认识仓库结构

核心源码在 [src/lerobot/](../lerobot/src/lerobot/)。

下面按功能整理了目录，建议第一遍重点看带 ⭐ 的部分。

```text
lerobot/
├── src/lerobot/
│   │
│   ├── scripts/          ⭐ 各种命令的执行入口
│   ├── configs/          ⭐ 实验配置
│   │
│   ├── datasets/         ⭐ 数据集读取、写入、采样
│   ├── processor/        ⭐ 数据预处理和后处理
│   ├── policies/         ⭐ 各种机器人策略模型
│   ├── optim/               优化器和学习率调度
│   │
│   ├── envs/                仿真环境接口
│   ├── sim/                 仿真环境集成
│   ├── rollout/             策略部署与执行
│   ├── inference/           推理相关组件
│   │
│   ├── robots/              机器人硬件抽象
│   ├── cameras/             摄像头
│   ├── motors/              电机控制
│   ├── teleoperators/       遥操作设备
│   │
│   ├── rl/                  强化学习
│   ├── rewards/             奖励模型
│   ├── distributed/         分布式训练
│   └── utils/               基础工具
│
├── examples/             ⭐ 教学示例
├── tests/                  测试
├── benchmarks/             性能测试
├── docs/source/            官方文档源码
├── pyproject.toml          依赖和命令入口
└── AGENT_GUIDE.md          快速上手指南
```

第一阶段可以暂时跳过硬件、强化学习和分布式训练。

我们先搞懂这条数据流：

```text
Dataset → Processor → Policy → Loss → Optimizer
```

## 三、机器人数据长什么样？

核心文件：[lerobot_dataset.py](../lerobot/src/lerobot/datasets/lerobot_dataset.py#L51)

LeRobot 定义了统一的数据集格式 `LeRobotDataset`。

假设我们有一个六自由度机械臂，配备两个摄像头，每秒采集 30 帧，那么一帧数据可以长这样：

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

这里的维度是示意，实际由数据集决定。

- `observation.images`：机器人看到了什么。
- `observation.state`：机器人当前处于什么状态。
- `action`：示范者希望机器人执行什么动作。

整个数据集由很多 episode 组成。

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

默认的 LeRobotDataset v3 数据格式使用 Parquet 存储状态和动作，使用 MP4 或图像存储视觉信息，并通过元数据描述它们之间的对应关系。

### 一个非常重要的设计：delta_timestamps

机器人学习具有很强的时序性。模型可能需要过去几帧的观测，或者一次预测未来很多步动作。

LeRobot 允许指定相对当前时刻的采样时间。

例如：

```python
delta_timestamps = {
    "observation.image": [-0.2, -0.1, 0.0],
    "action": [0.0, 0.1, 0.2, 0.3],
}
```

这意味着：

```text
时间       t-0.2  t-0.1    t    t+0.1  t+0.2  t+0.3
           ──────────────────────────────────────────
观测         ●      ●      ●
动作                       ●      ●      ●      ●
```

于是，一个训练样本就可以包含：

- 输入：过去和当前的三帧图像。
- 监督目标：从当前开始的四步动作。

不同模型通过自己的配置决定需要哪些时间点，数据集负责组织这些数据。

相关源码：

- [数据集使用示例](../lerobot/examples/dataset/load_lerobot_dataset.py#L112)
- [配置转换为采样时间](../lerobot/src/lerobot/datasets/factory.py#L40)
- [数据读取与时间窗口处理](../lerobot/src/lerobot/datasets/dataset_reader.py#L297)

## 四、Policy 是怎么组织的？

这是算法研究最值得关注的目录：[policies/](../lerobot/src/lerobot/policies/)。

LeRobot 已经集成了很多类型的模型。

| 类别 | 代表模型 | 主要思路 |
|---|---|---|
| 模仿学习 | ACT | 一次预测一段动作序列 |
| 生成式策略 | Diffusion Policy | 通过扩散过程生成动作 |
| VLA | π0、π0.5、SmolVLA、GR00T | 结合视觉、语言和动作 |
| 强化学习 | TD-MPC、HIL-SERL | 根据奖励优化策略 |
| 世界模型 | VLA-JEPA、FastWAM | 学习环境及其动态变化 |

建议先读 ACT，它的实现相对集中，适合理解整个框架。

### 4.1 用 ACT 认识模型目录

[policies/act/](../lerobot/src/lerobot/policies/act/)

```text
act/
├── __init__.py
├── configuration_act.py    模型超参数
├── modeling_act.py         模型结构、训练和推理
└── processor_act.py        输入输出处理
```

这种组织方式在仓库中的许多模型里都能看到。

#### Configuration

[configuration_act.py:84](../lerobot/src/lerobot/policies/act/configuration_act.py#L84)

当前代码中 ACT 的部分默认配置：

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

最值得关注的是前三个参数：

| 参数 | 含义 |
|---|---|
| `n_obs_steps` | 输入多少个时间步的观测 |
| `chunk_size` | 一次预测多少步动作 |
| `n_action_steps` | 每次预测后取多少步用于执行 |

ACT 默认根据当前观测，一次预测 100 步动作。

$$
\pi_\theta(o_t) = [a_t,a_{t+1},\ldots,a_{t+99}]
$$

这就是 Action Chunking。

#### Modeling

[modeling_act.py](../lerobot/src/lerobot/policies/act/modeling_act.py)

ACT 的模型结构可以简化为：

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

ACT 同时使用了 CVAE，在训练阶段通过示范动作学习潜变量的分布。

它的默认训练损失是：

$$
\mathcal L =
\mathcal L_{\mathrm{L1}}
+ 10 \cdot \mathcal L_{\mathrm{KL}}
$$

其中 L1 衡量预测动作和示范动作的差异，KL 项用于约束潜变量分布。

具体实现只有几十行：[ACTPolicy.forward](../lerobot/src/lerobot/policies/act/modeling_act.py#L140)。

### 4.2 理解 Policy 的统一接口

所有这类策略都建立在 [PreTrainedPolicy](../lerobot/src/lerobot/policies/pretrained.py) 的抽象之上。

建议记住以下几个方法：

| 方法 | 用途 |
|---|---|
| `forward(batch)` | 训练时计算损失 |
| `predict_action_chunk(batch)` | 预测完整动作序列 |
| `select_action(batch)` | 返回当前需要执行的动作 |
| `reset()` | 新 episode 开始时清理内部状态 |
| `save_pretrained()` | 保存模型 |
| `from_pretrained()` | 加载模型 |

这里有个很有意思的细节。

ACT 一次预测 100 步动作，但机械臂每个控制周期只需要执行一步，怎么办？

看 [ACTPolicy.select_action](../lerobot/src/lerobot/policies/act/modeling_act.py#L104)，默认情况下核心逻辑就是：

```python
if len(self._action_queue) == 0:
    actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
    self._action_queue.extend(actions.transpose(0, 1))

return self._action_queue.popleft()
```

模型维护了一个动作队列。

```text
第 1 步：模型推理 → [a₁, a₂, ... a₁₀₀] → 返回 a₁
第 2 步：从队列取出 a₂
第 3 步：从队列取出 a₃
...
第 100 步：取出 a₁₀₀
第 101 步：重新进行模型推理
```

这也解释了为什么 `chunk_size` 和 `n_action_steps` 是两个独立参数。

例如，预测 100 步，只执行前 10 步，就可以更频繁地根据最新观测重新规划动作。

## 五、训练流程是怎样的？

**最推荐先打开这个文件：**

[examples/tutorial/act/act_training_example.py](../lerobot/examples/tutorial/act/act_training_example.py)

整个文件只有 103 行，包含数据集、模型、优化器、训练循环和保存权重。

它基本上就是 LeRobot 训练流程的缩影。

### 第一步：从数据集中获得模型输入输出定义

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

这样模型就能从数据集得知：

- 有几个摄像头。
- 图像分辨率是多少。
- 机器人状态有多少维。
- 需要输出多少维动作。

### 第二步：创建模型和数据处理器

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

这里出现了 LeRobot 的另一个核心抽象：**Processor**。

机器人关节位置、图像像素、动作指令的数值范围各不相同，需要进行处理。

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

对应源码：[processor_act.py](../lerobot/src/lerobot/policies/act/processor_act.py#L29)。

### 第三步：训练

教程里的核心训练循环非常熟悉：

```python
for batch in dataloader:
    batch = preprocessor(batch)

    loss, _ = policy.forward(batch)

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

如果你有 PyTorch 经验，读到这里应该已经比较亲切了。

教程默认只训练一步，使用 MPS 设备，并在末尾包含上传 Hub 的代码。它很适合阅读，直接运行前需要根据本地环境调整。

### 正式训练入口

理解教程之后，再进入：

[src/lerobot/scripts/lerobot_train.py](../lerobot/src/lerobot/scripts/lerobot_train.py#L522)

正式训练流程是：

```text
train()
  │
  ├── make_train_eval_datasets()   创建数据集
  │
  ├── make_policy()               创建模型
  │
  ├── make_pre_post_processors()  创建处理器
  │
  ├── 创建优化器、调度器、DataLoader
  │
  └── Training Loop
        ├── 取出 batch
        ├── 数据预处理
        ├── update_policy()
        ├── 记录指标
        ├── 保存 checkpoint
        └── 定期评估
```

几个关键的源码跳转位置：

| 位置 | 功能 |
|---|---|
| [lerobot_train.py:522](../lerobot/src/lerobot/scripts/lerobot_train.py#L522) | 训练主函数 |
| [lerobot_train.py:578](../lerobot/src/lerobot/scripts/lerobot_train.py#L578) | 创建数据集 |
| [lerobot_train.py:617](../lerobot/src/lerobot/scripts/lerobot_train.py#L617) | 创建模型 |
| [lerobot_train.py:697](../lerobot/src/lerobot/scripts/lerobot_train.py#L697) | 创建处理器 |
| [lerobot_train.py:845](../lerobot/src/lerobot/scripts/lerobot_train.py#L845) | 训练主循环 |
| [lerobot_train.py:171](../lerobot/src/lerobot/scripts/lerobot_train.py#L171) | 单步参数更新 |
| [lerobot_train.py:931](../lerobot/src/lerobot/scripts/lerobot_train.py#L931) | 保存权重 |

## 六、模型训练完怎么控制机器人？

打开 [act_using_example.py](../lerobot/examples/tutorial/act/act_using_example.py#L42)。

将数据格式转换的细节省略后，机器人执行策略的逻辑就是：

```python
while True:
    obs = robot.get_observation()

    obs = preprocess(obs)

    action = model.select_action(obs)

    action = postprocess(action)

    robot.send_action(action)
```

这就形成了机器人控制循环：

```mermaid
flowchart LR
    A[真实环境] --> B[摄像头与传感器]
    B --> C[Observation]
    C --> D[Policy]
    D --> E[Action]
    E --> F[电机执行]
    F --> A
```

如果想一直追踪到硬件层，可以看 SO 系列机械臂的实现：

- [get_observation()](../lerobot/src/lerobot/robots/so_follower/so_follower.py#L167)：读取电机当前位置和摄像头画面。
- [send_action()](../lerobot/src/lerobot/robots/so_follower/so_follower.py#L192)：向电机写入目标位置。

至此，从神经网络到物理世界的整个过程就串起来了。

## 七、以后想改代码，应该去哪里？

这张表可以当作日常导航。

| 你的目标 | 优先阅读 |
|---|---|
| 修改模型结构 | [policies/](../lerobot/src/lerobot/policies/) |
| 实现自己的 Policy | [pretrained.py](../lerobot/src/lerobot/policies/pretrained.py) |
| 修改训练损失 | 对应模型的 `modeling_*.py` |
| 修改训练流程 | [lerobot_train.py](../lerobot/src/lerobot/scripts/lerobot_train.py) |
| 添加训练参数 | [configs/train.py](../lerobot/src/lerobot/configs/train.py) |
| 修改数据采样 | [datasets/](../lerobot/src/lerobot/datasets/) |
| 修改归一化、输入处理 | [processor/](../lerobot/src/lerobot/processor/) |
| 研究 VLA | [pi0/](../lerobot/src/lerobot/policies/pi0/)、[smolvla/](../lerobot/src/lerobot/policies/smolvla/) |
| 仿真评估 | [lerobot_eval.py](../lerobot/src/lerobot/scripts/lerobot_eval.py) |
| 真机数据采集 | [lerobot_record.py](../lerobot/src/lerobot/scripts/lerobot_record.py) |
| 真机部署 | [lerobot_rollout.py](../lerobot/src/lerobot/scripts/lerobot_rollout.py) |
| 接入自己的机器人 | [robots/](../lerobot/src/lerobot/robots/) |

## 八、建议的学习路线

如果你已经有深度学习基础，建议按照下面的顺序读。

| 阶段 | 内容 | 预计阅读时间 |
|---|---|---|
| ① | [数据集加载示例](../lerobot/examples/dataset/load_lerobot_dataset.py) | 15 分钟 |
| ② | [ACT 训练示例](../lerobot/examples/tutorial/act/act_training_example.py) | 15 分钟 |
| ③ | [ACT 推理示例](../lerobot/examples/tutorial/act/act_using_example.py) | 10 分钟 |
| ④ | [ACT 模型实现](../lerobot/src/lerobot/policies/act/modeling_act.py) | 1～2 小时 |
| ⑤ | [正式训练框架](../lerobot/src/lerobot/scripts/lerobot_train.py) | 1～2 小时 |
| ⑥ | Diffusion Policy、SmolVLA、π0 | 按研究方向深入 |

前三步阅读完，你就可以建立对整个框架的基本认识。

**下一步建议精读 `act_training_example.py`，从第一行开始，顺着函数调用跳进源码，把一条机器人数据如何变成模型的输入、输出、Loss，以及其中每个 Tensor 的 shape 全部搞清楚。** 这也是后面理解 VLA 训练框架很好的基础。
