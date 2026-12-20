# 跨模块追踪：从一次抓取失败回到第一处偏差

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/operations/atlas|下一章：源码地图]]

桌上有一个杯子。训练日志显示动作误差持续下降。换到实际装置，夹爪常常在接触前合拢。下面把这类故障拆成几次可以独立推演的追踪。各例选取真实的代码路径，读数和故障情景用于演算。

## 案例一：记录下来的动作比机器人走得更远

假设一个关节在本轮开始时读到 30，经过遥操处理得到目标 50，机器人动作处理器保持该值。SO 从臂的单次最大相对变化配置为 5。复盘时有四个值得记录的位置：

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

[录制循环](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L288)先取观测，再从遥操器得到动作。[SO 驱动](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L206)开启限幅时再次读取当前位置。若手臂在两次读取之间移动到了 31，写入目标就会变成 36。事后只凭本帧的起始读数，未必能精确还原实际限幅值。

基类的 [record_sent_action](../../../lerobot/src/lerobot/robots/robot.py#L54) 默认为假，SO 在这条录制路径下的标签为 50。像 [Asimov](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L79) 这样选择返回命令的驱动会记录 `sent_action`。[选择位置](../../../lerobot/src/lerobot/scripts/lerobot_record.py#L333)位于发送之后、写帧之前。下一帧回读的位置取决于机械响应，可能仍然只有 32。

这三种量支持三个不同的问题：操作者想去哪、驱动接受了什么、设备实际到了哪。若要预测操作者的目标，标签 50 有意义。若要学习基于当前位置的局部增量，将 50 减 30 得到 20，而驱动当次实际允许的增量只有 5。把该策略部署到限制更宽的设备上，就会改变一步的位移。详见 [[architecture/hardware/recording|采集]]、[[algorithms/control/control|控制约束]]、[[architecture/operations/telemetry|反馈与回看]]。

### 从一帧走到一次 ACT 更新

样本来自一个 100 帧、25 Hz 的回合，局部第 98 帧，回合在整库中的起始行是 500。取动作块长 4，执行长度也设为 4。

| 中间量 | 具体值 | 谁负责它 |
|---|---|---|
| 锚点全局行号 | 598 | [写入回合和索引](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L271) |
| 本回合相对时刻 | 按均匀采集网格为 3.92 秒 | [添加帧](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L202) |
| 动作时间偏移 | `[0,1,2,3]` 帧，即 `[0,.04,.08,.12]` 秒 | [ACT 配置](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L173)、[数据工厂](../../../lerobot/src/lerobot/datasets/factory.py#L74) |
| 按回合截取的行 | `[598,599,599,599]` | [读取器](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L297) |
| `pad.time.action` | `[假,假,真,真]` | 同一个读取器按截取前的索引判断 |
| 重建项有效元素数 | 若动作宽度 6，则为 12 | [ACT 损失](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L146) |

视频文件可能包含其他回合，因此 3.92 秒还要加上该回合在相机文件中的偏移。[视频读取](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L430)与表格选行用的坐标不同。若图像里手还没碰到杯子，动作标签已经合拢，先定位对应的全局行、局部帧和视频时刻。随后再比较 `action` 是请求值还是驱动值。

**同一帧在算法中出现几次？** 若所有锚点都可用，第 98 帧的动作同时出现在 95、96、97、98 四个窗口。以单个样本内取均值为例，四个窗口分别有 4、4、3、2 个有效动作。该动作在各窗口内的时间权重依次为 $1/4,1/4,1/3,1/2$。ACT 实际按批内有效元素归约；把四个窗口一起算时，每个有效时间位置的份额为 $1/13$。这种区别会延伸到下一个案例。

## 案例二：加权策略训练为什么连全 1 对照组都变了

用某个评分模型改善末段抓取时，至少有三个可独立变化的因素：**原始样本身份、损失归约、评分权重**。

1. [离线打分](../../../lerobot/src/lerobot/scripts/lerobot_score.py#L117)把信号写到相应数据集。数据集重排、合并、裁剪或把 episode 子集单独导出后，应重新核对行号和回合归属。旧分数按同名索引套回新数据，可能给另一条示范加权。
2. [训练批次转换](../../../lerobot/src/lerobot/processor/converters.py#L176)保留对应索引和时间填充键。自定义步骤若裁剪了时间轴，仍要让标签、掩码与评分锚点指向同一帧。
3. [训练入口](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L754)创建加权器。[更新函数](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L223)先计算每样本权重，再要求 `policy(batch,reduction="none")` 返回同形的一维损失。按元素相乘后在样本轴求平均。
4. [π0 的归约](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1165)允许这条调用。ACT 的 [forward](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L140) 只接受 `batch`。因而沿前一个案例的 ACT 配置直接加权，调用会在策略接口处遇到问题。

对 π0，做一次固定模型输出、噪声、时间和掩码的对照。设长短两条样本分别有 8 和 2 个有效元素，逐元素误差分别是 1 和 9。

| 路径 | 计算 | 结果 | 隔离的变化 |
|---|---|---:|---|
| 标量 | $(8+18)/10$ | 2.6 | 原始全局归约 |
| 全 1 权重 | $(1+9)/2$ | 5 | 仅改成逐样本归约 |
| 示例权重 `[0.5,1.5]` | $(0.5+13.5)/2$ | 7 | 在同一归约上改变样本贡献 |

若只比较第一行和第三行，两个变化同时发生。第二行能分离出归约的作用。真正的 [[algorithms/reward/weighting|RA-BC]] 还有进度差分、边界和全数据集尺度，分别由 [[architecture/training/rewards|评分链路]] 与 [[algorithms/training/sampling|采样分布]] 决定。

### 更新步数相同，恢复后为什么会分叉

设每 4 个微批更新一次，完成第 6 个微批后保存。前 4 个微批的更新已落到权重，第 5 和 6 个微批只贡献了待累积梯度。[训练器](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L265)只在同步微批剪裁梯度。调度器每个微批推进，EMA 和策略内部更新只跟随成功的同步更新。

即使按步数重建了第 7 个微批的位置，重新启动的程序仍需要第 5、6 个微批留下的梯度，才能得到原定第 8 个微批的更新。[[architecture/training/checkpoints|检查点]]列出了保存的状态及其恢复顺序。若目标是比较两种权重方案，建议选在完整累积窗口边界存档，并记录数据并行规模、采样顺序和是否发生过溢出跳步。

## 案例三：相对动作模型换了机器，第一步正确，后面越走越远

令训练时的关节顺序为 `[腕,夹爪]`，设备字典先给夹爪。初始状态为 `[10,1]`，前两步目标为 `[11,1]`、`[13,0]`。若只对腕关节用固定锚点差分，模型坐标在归一化前是 `[1,1]`、`[3,0]`。

**检查装配。** [本地 rollout](../../../lerobot/src/lerobot/rollout/context.py#L575)从可用配置取得 `action_feature_names`。[_align_to_checkpoint_order](../../../lerobot/src/lerobot/rollout/context.py#L135)仅当电机名字集合相同且顺序不同时重排。若一边还有速度列，集合不同，保留设备顺序。后续检查拒绝“名字集合相同但顺序不同”的状态和动作布局；不同集合需要另行确认每一列的含义。

**检查处理器恢复。** 以 Fast-WAM 为例。[新建路径](../../../lerobot/src/lerobot/policies/fastwam/processor_fastwam.py#L107)先算相对量，再归一化；输出先反归一化，再用同一个相对动作步骤缓存的状态恢复绝对值。旧版检查点可能缺少这个步骤。[专用恢复路径](../../../lerobot/src/lerobot/policies/fastwam/processor_fastwam.py#L155)暂存相关覆盖项；若缺少相对步骤且本次没有启用该覆盖，就沿用原处理器。启用时才成对插入。[训练脚本](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L681)构造这项覆盖。只比较两份模型配置，容易漏掉实际执行的步骤不同。

**检查锚点。** 第一条动作恢复为 $10+1=11$。若第二步回读 11 时刷新锚点，旧块的第二条就变成 $11+3=14$。正确目标仍是 13。[本地策略绑定](../../../lerobot/src/lerobot/rollout/context.py#L654)针对队列消费固定锚点。异步生成新块则要将旧块的未执行绝对目标改写到新参考下：$13-11=2$。同一份数值 `3` 无法同时表示这两种参考。详细推导见 [[algorithms/training/actions|动作参考系]] 与 [[algorithms/control/rtc|实时分块]]。

**检查发送。** [推理分派](../../../lerobot/src/lerobot/inference/dispatch.py#L88)在取动作前和读取插值目标前检查发送许可。转成有名字的动作、经过机器人处理器后，[最终提交](../../../lerobot/src/lerobot/inference/dispatch.py#L107)还会再次检查。被拒时清空插值器，按能力保持姿态并通知引擎。`record_dispatch()` 在发送函数返回后才执行。模型已算出的目标、留在队列的目标和到达驱动的目标要分别统计。

## 案例四：仿真中夹爪正好反向，先查哪一个 0.5

在 LIBERO 环境中换一种策略，图像方向、状态宽度和夹爪阈值都可能发生变化。完整顺序是：

```text
环境原始字典 → 仿真集成的规范观测 → 环境前处理 → 策略前处理
             → 策略选动作 → 策略后处理 → 环境后处理 → env.step
```

[仿真集成](../../../lerobot/src/lerobot/sim/integrations/libero.py#L40)将相机旋转 180°，得到位置 3、轴角 3、夹爪关节 2 的八维状态。[环境处理器工厂](../../../lerobot/src/lerobot/envs/factory.py#L53)对 `XVLAConfig` 与 `Cosmos3Config` 配合 `LiberoEnvConfig` 的组合单独分派。其他组合委托给环境自身。仓库还保留另一个名为 [LiberoProcessorStep](../../../lerobot/src/lerobot/processor/env_processor.py#L49) 的通用处理器，它处理原始嵌套状态并翻转图像。若在已经规范化的路径里再手工调用一次，图像方向会再次改变。

### X-VLA 如何从八维状态得到九维输入

[专用环境前处理](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L104)保留 `observation.images.image` 的方向，把其他相机转回。末端旋转从轴角还原为矩阵 $R$，右乘[固定的控制器坐标变换](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L48)：

$$
R_c=R\begin{bmatrix}0&1&0\\-1&0&0\\0&0&1\end{bmatrix}.
$$

若 $R=I$，按[前两列依次拼接](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L167)得到 `[0,-1,0,1,0,0]`。与位置 3 维拼接后共 9 维。原夹爪的两个状态未拼入。此时对照九维输入的最后两列查夹爪开度，就会读到旋转分量。

策略返回动作后，[专用环境后处理](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L423)读取前十维，按 3 个位置、6 个旋转分量、1 个夹爪值拆开。[旋转转换](../../../lerobot/src/lerobot/policies/xvla/utils.py#L72)将两根向量正交化，以叉积恢复第三列，再经最大特征值对应的四元数转成三维轴角。最终给环境七维动作。若预测的两根向量几乎平行，第二根向量的正交分量会很小，轴向容易受数值扰动。

### 两种夹爪离散化的符号恰好相反

| 进入各自切换步骤的标量 | X-VLA 环境后处理 | Fast-WAM 启用了切换的维度 |
|---:|---:|---:|
| 0.2 | -1 | +1 |
| 0.5 | -1 | 0 |
| 0.8 | +1 | -1 |

X-VLA 判断是否严格大于 0.5。[Fast-WAM 的切换函数](../../../lerobot/src/lerobot/policies/fastwam/processor_fastwam.py#L50)计算 $\operatorname{sign}(1-2x)$，仅作用于配置指定的维度。这张表用于检查各自的输入约定。要比较实际开合方向，应以真实示范中的开合事件为基准，逐段看对应的原始值、进入切换前的值和最终环境动作。

### 最后核对成绩

[评测循环](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L336)按上述顺序步进，累积结束状态。[评测归约](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L645)取首个结束索引 $d$，保留 $t\le d+1$。若一条回合第 2 列已结束，另一条仍在运行，第一条第 3 列也会被保留。要查一次意外成功，可以直接列出 `terminated`、`truncated`、`is_success` 和奖励的逐步序列，再比较回合边界与聚合结果。完整推演见 [[architecture/runtime/evaluation|仿真评测]] 和 [[algorithms/evaluation/metrics|指标再计算]]。

## 把一次故障缩到一层

| 最早出现分歧的位置 | 建议先保留的两份值 | 对应章节 |
|---|---|---|
| 相机和行号 | 同一次接触事件的媒体时刻、表格时刻 | [[architecture/data/reading\|时间窗]] |
| 动作列 | 具名标量、打包后的顺序与掩码 | [[architecture/core/features\|特征契约]] |
| 模型输入 | 同一帧在训练与部署中经过处理后的图像、状态与文字 | [[architecture/core/processors\|处理器]] |
| 权重更新 | 有效分母、同步微批和更新后的参数 | [[architecture/training/training\|训练循环]] |
| 执行目标 | 动作块、锚点、实际提交的块内编号 | [[architecture/runtime/inference\|推理]] |
| 物理响应 | 已接受目标、下一份新鲜反馈 | [[architecture/hardware/devices\|设备]] |
| 成功率 | 原回合最后一步、掩码内最后一列 | [[architecture/runtime/evaluation\|成绩聚合]] |
