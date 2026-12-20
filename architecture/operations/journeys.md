# 跨模块故障追踪：采集、训练、部署与评测中的偏差定位

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/operations/index|运维与案例卷]] · [[architecture/operations/extensions|上一章：扩展点设计]] · [[architecture/operations/atlas|下一章：源码地图]]

LeRobot 的录制循环将示范写入数据集，训练循环据此更新策略，部署与评测环节再将策略输出转换为设备命令或仿真环境动作。跨模块追踪的关键是确定各环节如何解释同一份数据，以及由谁维护动作参考状态和回合边界。本章以 LeRobot 0.7.2 的 `lerobot_record.py`、`lerobot_train.py`、`rollout/context.py` 和 `lerobot_eval.py` 为入口，沿实际调用路径推演四个故障案例。

## 1. 驱动限幅与录制动作标签的偏差

### 1.1 遥操目标、总线命令与关节反馈

训练日志中的动作误差持续下降，实际抓取时夹爪却常在接触前合拢。分析这类偏差，首先要明确训练标签对应控制周期中的哪个值。以 SO 从臂的一个关节为例，周期开始时位置读数为 30，遥操处理后的目标为 50，机器人动作处理器保持该值，驱动允许的单次最大相对变化为 5。

```mermaid
sequenceDiagram
    participant R as 录制循环
    participant T as 遥操器与处理器
    participant A as SO 从臂
    participant D as 数据集
    R->>A: get_observation
    A-->>R: 当前位置 30
    R->>T: 获取并处理目标
    T-->>R: 目标 50
    R->>A: send_action 50
    A->>A: 重读当前位置，假设仍为 30，限幅到 35
    A-->>R: 返回写给总线的目标 35
    R->>D: 按 record_sent_action 选择标签
```

录制循环先读取观测，再获取并处理遥操动作。驱动在 `send_action` 中执行限幅，并返回写给总线的目标 `sent_action`。录制循环在发送函数返回后、写帧前，根据机器人驱动的 `record_sent_action` 属性选择 `action` 标签（[lerobot_record.py#L288](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L288)，[lerobot_record.py#L333](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L333)）。

| 控制周期中的量 | 责任方 | 示例值与记录语义 |
|---|---|---|
| 起始位置 | 录制循环读取关节观测 | 30，作为本帧的状态 |
| 遥操目标 | 遥操器与动作处理器 | SO 从臂沿用机器人基类的 `record_sent_action=False`，录制循环将遥操目标 50 写入数据集（[robot.py#L54](../../../lerobot/src/lerobot/robots/robot.py#L54)） |
| 总线目标 | 机器人驱动 | 若限幅时位置仍为 30，则 SO 从臂的总线目标为 35；对于 Asimov 等启用 `record_sent_action` 的驱动，录制循环写入 `sent_action`（[asimov.py#L79](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L79)） |
| 下一帧位置 | 设备传感器 | 受机械响应影响，下一次回读可能只有 32 |

若训练目标是预测操作者的意图，标签 50 保留了请求的目标位置。若要学习相对于当前位置的局部增量，同一标签给出的增量为 $50-30=20$，而驱动当次只允许增加 5。将策略部署到限幅更宽的设备上，同一预测就可能产生更大的单步位移（详见 [[architecture/hardware/recording|采集]]、[[algorithms/control/control|控制约束]] 与 [[architecture/operations/telemetry|反馈与回看]]）。

> [!WARNING] 限幅使用发送时的关节读数
> SO 从臂启用限幅后，驱动会在发送时重读当前位置。若关节在两次读取之间从 30 移至 31，写入总线的目标就是 36。此时若按本帧起始读数计算，会将目标误算为 35。要精确还原限幅过程，应同时保留驱动重读的位置与返回的目标（[so_follower.py#L206](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L206)）。

### 1.2 回合末尾的动作窗口与 ACT 损失

动作标签进入训练批次后，同一帧可以出现在多个重叠的动作窗口中。设一个 25 Hz 的回合共 100 帧，在数据集中的起始行号为 500。以回合内从 0 编号的第 98 帧为锚点，ACT 的动作块长度和执行长度均设为 4。读取器将越过回合末尾的索引截到最后一帧，同时用掩码保留原始索引是否越界的信息。

| 中间量 | 具体值 | 责任方与计算依据 |
|---|---|---|
| 锚点全局行号 | $500+98=598$ | 写入器提交回合并建立索引（[dataset_writer.py#L271](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L271)） |
| 本回合相对时刻 | 均匀采集时为 $98/25=3.92$ 秒 | 写入器添加帧（[dataset_writer.py#L202](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L202)） |
| 动作时间偏移 | `[0,1,2,3]` 帧，即 `[0,.04,.08,.12]` 秒 | ACT 配置指定帧偏移，数据工厂按帧率换算（[configuration_act.py#L173](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L173)，[factory.py#L74](../../../lerobot/src/lerobot/datasets/factory.py#L74)） |
| 按回合边界截取的行 | `[598,599,599,599]` | 读取器将行号限制在当前回合内（[dataset_reader.py#L297](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L297)） |
| `pad.time.action` | `[假,假,真,真]` | 读取器依据截取前的索引 `[598,599,600,601]` 判断 |
| 重建项有效元素数 | 动作维度为 6 时，$2\times6=12$ | ACT 损失按掩码排除补齐的时间步（[modeling_act.py#L146](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L146)） |

若所有锚点均可用，第 98 帧的动作会出现在以第 95、96、97、98 帧为起点的四个窗口中，各窗口分别有 4、4、3、2 个有效动作。若先在每个样本内取均值，该动作在四个窗口内的时间权重依次为 $1/4,1/4,1/3,1/2$。ACT 则按批内全部有效元素归约；将这四个窗口组成一批时，共有 13 个有效时间步，每步所占份额均为 $1/13$。

> [!NOTE] 接触事件的图像与标签对齐
> 一个视频文件可能容纳多个回合，读取图像时须在 3.92 秒的基础上加上本回合在相机文件中的起始偏移。若图像中夹爪尚未接触杯子，动作标签已指示闭合，应先核对全局行号、回合内帧号与视频时刻，再确认 `action` 记录的是遥操请求还是驱动返回值（[dataset_reader.py#L430](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L430)）。

## 2. 全 1 权重下的损失变化与断点续训偏差

### 2.1 评分与训练样本的对应关系

为改善抓取末段的表现，训练器可以依据离线评分调整各条示范的权重。启用加权后，即使将权重全部设为 1，训练损失仍可能发生变化。要解释这一差异，需要区分三个因素：评分对应的原始样本、策略计算损失时采用的归约方式，以及训练器为各样本分配的权重。

| 环节 | 数据与职责 | 源码入口 |
|---|---|---|
| 离线评分 | 将评分信号写入对应数据集，按回合与行号关联原始示范 | [lerobot_score.py#L117](../../../lerobot/src/lerobot/scripts/lerobot_score.py#L117) |
| 批次转换 | 保留样本索引和时间填充键，使评分锚点与动作标签、有效掩码对应 | [converters.py#L176](../../../lerobot/src/lerobot/processor/converters.py#L176) |
| 训练装配 | 训练入口根据配置创建样本加权器 | [lerobot_train.py#L754](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L754) |
| 参数更新 | 先计算逐样本权重，再调用 `policy(batch, reduction="none")` 取得同形的一维损失向量，逐元素相乘后沿样本轴取均值 | [lerobot_train.py#L223](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L223) |

> [!WARNING] 数据变换后的评分错位
> 数据集经过重排、合并、裁剪或单独导出回合子集后，同一行号可能已经指向另一条示范。复用旧评分前，应核查行号与回合归属。若自定义批次处理步骤还裁剪了时间轴，须同步调整标签、掩码与评分锚点，使三者仍指向同一帧。

### 2.2 有效元素归约与逐样本归约

π0 支持通过 `reduction="none"` 返回逐样本损失（[modeling_pi0.py#L1165](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1165)）。为分别考察归约与权重的作用，三组计算使用相同的模型输出、噪声、流时间和掩码。设同一批次包含一长一短两个样本，长样本有 8 个有效元素，每个元素的误差为 1；短样本有 2 个有效元素，每个元素的误差为 9。

| 路径 | 计算 | 结果 | 相对上一行的变化 |
|---|---|---:|---|
| 默认标量 | $(8+18)/10$ | 2.6 | 基准：按全批有效元素归约 |
| 全 1 权重 | $(1+9)/2$ | 5 | 仅改成逐样本归约 |
| 示例权重 `[0.5,1.5]` | $(0.5+13.5)/2$ | 7 | 在同一归约上改变样本贡献 |

默认归约下，短样本只占 10 个有效元素中的 2 个；逐样本归约后，它与长样本各占一半。因此损失从 2.6 增至 5 源于归约方式的改变，从 5 增至 7 才体现评分权重的作用。实际使用 [[algorithms/reward/weighting|RA-BC]] 时，还需结合 [[architecture/training/rewards|评分链路]] 与 [[algorithms/training/sampling|采样分布]] 核查进度差分、回合边界处理与全数据集上的权重尺度。

> [!WARNING] ACT 的加权接口限制
> 加权路径要求策略接受 `reduction` 参数，并为批中每个样本返回一个损失值。第 1 节使用的 `ACTPolicy.forward` 只接受 `batch`。若直接沿用该配置开启加权，训练器传入额外的 `reduction` 参数就会导致前向调用失败（[modeling_act.py#L140](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L140)）。

### 2.3 梯度累积窗口内的状态恢复

比较两种权重方案时，即使两次训练完成的参数更新次数相同，恢复后的优化轨迹也可能分叉。学习率调度器在每个微批后推进，训练器只在同步微批上按需裁剪梯度，指数移动平均（EMA）与策略内部状态则仅在同步更新成功后推进（[lerobot_train.py#L265](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L265)）。

设每 4 个微批更新一次参数，在第 6 个微批结束后保存。此时前 4 个微批的梯度已用于更新参数，第 5、6 个微批的梯度仍在累积。即使恢复时准确定位到第 7 个微批，若缺少第 5、6 个微批的梯度，第 8 个微批结束时参与更新的梯度就与连续训练不同。

> [!NOTE] 权重对照实验的保存时机
> 两组实验宜在完整的梯度累积窗口结束后保存，并记录数据并行规模、采样顺序，以及混合精度训练中是否因溢出跳过更新。恢复时先按 [[architecture/training/checkpoints|检查点]] 所列的状态及恢复顺序核查数据位置与优化器状态，再比较相同样本上的损失和参数变化。

## 3. 跨设备部署中的相对动作漂移

### 3.1 关节顺序与处理器装配

相对动作策略迁移到另一台设备后，可能出现首步目标正确、后续目标逐步偏离的现象。设训练时的关节顺序为 `[腕,夹爪]`，新设备的字典先列出夹爪。按训练顺序表示，初始状态为 `[10,1]`，前两步绝对目标为 `[11,1]`、`[13,0]`。若仅对腕关节按固定锚点求差，夹爪分量保留绝对值，则两个动作在归一化前的模型坐标依次为 `[1,1]`、`[3,0]`。

本地执行上下文从可用配置中取得 `action_feature_names`，据此确定检查点要求的动作列顺序。只有设备与检查点的电机名称集合相同、排列顺序不同时，`_align_to_checkpoint_order` 才会按检查点顺序重排各列。后续校验会拒绝名称集合相同但列序仍不一致的状态与动作布局（[context.py#L575](../../../lerobot/src/lerobot/rollout/context.py#L575)，[context.py#L135](../../../lerobot/src/lerobot/rollout/context.py#L135)）。

> [!WARNING] 额外字段对列序对齐的影响
> 若只有一侧包含速度列，两侧名称集合就不相同，对齐函数会保留设备顺序。此时应逐列核查状态与动作的名称、含义和相对动作掩码。本例的训练掩码只对第一列的腕关节启用差分，直接套用到以夹爪为首列的设备布局上，就会对夹爪执行差分。

以 Fast-WAM 为例，新建处理器时，前处理先相对于当前状态计算动作差值，再进行归一化；后处理先反归一化，再利用前处理中的相对动作步骤缓存的同一份状态还原绝对目标。两端共享的状态决定了每个偏移量对应的物理位置（[processor_fastwam.py#L107](../../../lerobot/src/lerobot/policies/fastwam/processor_fastwam.py#L107)）。

> [!NOTE] 旧版 Fast-WAM 检查点的处理器恢复
> 旧版检查点可能缺少相对动作步骤。训练脚本构造相应的覆盖项，专用恢复路径先将其暂存。若原处理器缺少该步骤，只有显式启用覆盖时才成对插入相对动作与绝对动作步骤，否则沿用原处理器。核查时应比较恢复后实际执行的前、后处理步骤及其顺序（[lerobot_train.py#L681](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L681)，[processor_fastwam.py#L155](../../../lerobot/src/lerobot/policies/fastwam/processor_fastwam.py#L155)）。

### 3.2 动作块的参考状态与异步切换

本地策略在依次取出同一动作块中的动作时固定参考状态（[context.py#L654](../../../lerobot/src/lerobot/rollout/context.py#L654)）。在上述示例中，腕关节的首步目标为 $10+1=11$，第二步仍以 10 为锚点，目标为 $10+3=13$。若首步执行后用回读值 11 刷新锚点，旧块中的第二个偏移量就会被解释为 $11+3=14$，偏差恰好等于首步的实际位移。

> [!WARNING] 异步生成新块时的参考状态切换
> 若新动作块以 11 为锚点，并需要沿用旧块中尚未执行的绝对目标 13，应先将该目标换算为新参考下的偏移量 $13-11=2$。直接复制旧偏移量 `3` 会改变目标位置。动作块内的固定锚点与块间的坐标转换详见 [[algorithms/training/actions|动作参考系]] 和 [[algorithms/control/rtc|实时分块]]。

### 3.3 发送许可与动作提交

推理分派在从队列取出动作前和读取插值目标前检查发送许可。动作转换为具名分量并经过机器人处理器后，分派器在最终提交前再次检查许可。只有发送函数返回后才执行 `record_dispatch()`，因此复盘时需要分别统计模型已预测的目标、队列中待执行的目标和已发送给驱动的目标（[dispatch.py#L88](../../../lerobot/src/lerobot/inference/dispatch.py#L88)，[dispatch.py#L107](../../../lerobot/src/lerobot/inference/dispatch.py#L107)）。

> [!NOTE] 发送许可在处理期间撤销
> 发送许可被拒绝时，分派器会清空插值器，在设备支持时保持当前姿态，并通知推理引擎。由于许可可能在动作出队后、最终提交前撤销，复盘时应将实际提交的块内编号与关节回读对应起来，避免把已取出但尚未发送的目标计入执行轨迹。

## 4. LIBERO 仿真中的夹爪方向反转与评测偏差

在 LIBERO 环境中切换策略时，环境处理器可能随之改变图像方向、状态维度和夹爪的离散化规则。一次环境步进包含两组前、后处理：观测先经过环境前处理再进入策略前处理，策略输出则先经过策略后处理，再由环境后处理转换成 `env.step` 接受的动作。

```text
环境原始字典 → 仿真集成的规范观测 → 环境前处理 → 策略前处理
             → 策略选动作 → 策略后处理 → 环境后处理 → env.step
```

LIBERO 仿真集成将相机图像旋转 180°，并将末端位置 3 维、轴角 3 维与夹爪关节 2 维组合为八维状态。当 `LiberoEnvConfig` 与 `XVLAConfig` 或 `Cosmos3Config` 配合使用时，环境处理器工厂会选择相应的专用处理器，其他组合由环境自身提供处理器（[libero.py#L40](../../../lerobot/src/lerobot/sim/integrations/libero.py#L40)，[factory.py#L53](../../../lerobot/src/lerobot/envs/factory.py#L53)）。

> [!WARNING] 原始观测与规范观测的图像方向
> 通用处理器 `LiberoProcessorStep` 接收原始嵌套状态，并在处理时翻转图像。若仿真集成已经输出规范观测，手工追加这一步会再次改变图像方向。排查时应按相机键分别核对仿真集成和环境前处理的输出（[env_processor.py#L49](../../../lerobot/src/lerobot/processor/env_processor.py#L49)）。

### 4.1 X-VLA 的九维状态与七维环境动作

X-VLA 的专用环境前处理保留 `observation.images.image` 的图像方向，将其余相机的图像转回原方向。为把末端姿态表示在控制器坐标系下，处理器先将三维轴角还原为旋转矩阵 $R$，再右乘固定的坐标变换矩阵，得到 $R_c$（[processor_xvla.py#L104](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L104)，[processor_xvla.py#L48](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L48)）：

$$
R_c=R\begin{bmatrix}0&1&0\\-1&0&0\\0&0&1\end{bmatrix}.
$$

若 $R=I$，依次拼接变换后矩阵的前两列，得到六维旋转表示 `[0,-1,0,1,0,0]`。将这 6 个分量接在三维位置之后，即得到策略使用的九维状态。原八维状态中的两个夹爪关节读数未参与拼接，此时九维输入的最后两列均属于旋转分量（[processor_xvla.py#L167](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L167)）。

策略返回动作后，专用环境后处理将前十维拆为 3 个位置分量、6 个旋转分量和 1 个夹爪值。旋转转换先将两组三维向量正交化，以叉积恢复旋转矩阵的第三列，再通过最大特征值对应的四元数转换为三维轴角。位置、轴角与夹爪值最终组成传给环境的七维动作（[processor_xvla.py#L423](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L423)，[utils.py#L72](../../../lerobot/src/lerobot/policies/xvla/utils.py#L72)）。

> [!WARNING] 旋转向量近似平行时的数值误差
> 若预测的两个向量几乎平行，从第二个向量中减去它在第一个向量上的投影后，剩余的正交分量就会很小。对这一分量归一化会放大数值扰动，使恢复出的轴向不稳定。若末端姿态出现跳变，可比较跳变前后两个向量的夹角与正交分量的大小。

### 4.2 夹爪离散化的阈值与符号

X-VLA 的环境后处理仅在夹爪值严格大于 0.5 时输出 `+1`，其余情况输出 `-1`。Fast-WAM 则仅对配置中启用切换的维度计算 $\operatorname{sign}(1-2x)$，其中 $x$ 为进入切换步骤的标量。两种规则在阈值两侧输出的符号相反，在阈值处也给出不同结果（[processor_fastwam.py#L50](../../../lerobot/src/lerobot/policies/fastwam/processor_fastwam.py#L50)）。

| 进入各自切换步骤的标量 | X-VLA 环境后处理 | Fast-WAM 启用了切换的维度 |
|---:|---:|---:|
| 0.2 | -1 | +1 |
| 0.5 | -1 | 0 |
| 0.8 | +1 | -1 |

> [!NOTE] 以示范中的开合事件确定物理方向
> 表中比较的是两个切换步骤收到相同标量时的输出。要判断实际开合方向，应选取真实示范中一次明确的张开或闭合事件，在两条处理路径上分别记录该帧的原始值、进入切换步骤前的值与最终环境动作，再与示范中的夹爪运动方向比较。

### 4.3 回合结束与成功率归约

评测循环按上述顺序步进，并为向量环境中的各个槽位累积结束状态。评测归约以每个槽位首次结束的索引 $d$ 为基准，保留满足 $t\le d+1$ 的时间列。若一个回合在第 2 列已结束，而另一个回合仍在运行，前一个回合的第 3 列也会被保留（[lerobot_eval.py#L336](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L336)，[lerobot_eval.py#L645](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L645)）。

> [!NOTE] 成功标志与回合边界的核查
> 若夹爪实际动作与成功判定不符，可按时间列出该槽位的 `terminated`、`truncated`、`is_success` 和奖励序列。先确定原回合首次结束的时刻，再比较掩码保留的最后一列与成功标志首次出现的时刻，逐步核算聚合结果（详见 [[architecture/runtime/evaluation|仿真评测]] 和 [[algorithms/evaluation/metrics|指标再计算]]）。

## 5. 跨模块故障的分层定位总表

定位故障时，可选取一次明确的接触或开合事件，沿同一回合的时间轴比较相邻环节的输入与输出。例如，若图像与表格记录的接触时刻一致，而具名关节值在打包后出现在错误的动作列，就应先核查列顺序与掩码。若动作列及模型输入均一致，则可继续比较预测目标、提交给驱动的命令与下一周期的传感反馈。

| 最早出现分歧的位置 | 优先保留并比较的数据 | 对应章节 |
|---|---|---|
| 相机和行号 | 同一次接触事件的媒体时刻、表格时刻 | [[architecture/data/reading\|时间窗]] |
| 动作列 | 具名标量、打包后的顺序与掩码 | [[architecture/core/features\|特征契约]] |
| 模型输入 | 同一帧在训练与部署中经过处理后的图像、状态与文字 | [[architecture/core/processors\|处理器]] |
| 权重更新 | 有效分母、同步微批和更新后的参数 | [[architecture/training/training\|训练循环]] |
| 执行目标 | 动作块、锚点、实际提交的块内编号 | [[architecture/runtime/inference\|推理]] |
| 物理响应 | 驱动已接受的目标、下一次更新的传感反馈 | [[architecture/hardware/devices\|设备]] |
| 成功率 | 原回合最后一步、掩码内最后一列 | [[architecture/runtime/evaluation\|成绩聚合]] |
