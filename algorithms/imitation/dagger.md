# DAgger 与人工纠错：怎样让数据覆盖策略自己的失误

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/imitation/index|模仿学习卷]] · [[algorithms/vla/index|下一卷：视觉、语言与动作]]

一台机械臂在标准示范上能从正上方夹起积木。某次执行中它撞偏了积木，随后仍按原路径下探。此时继续录制标准抓取会增加“积木在中心”的样本。更有针对性的监督来自“积木已经偏离”的状态。DAgger 的出发点是让学习者参与决定接下来要标注哪些状态。

## 1. 从分布偏移到数据聚合

令 $d_\pi^t(s)$ 表示用策略 $\pi$ 运行到第 $t$ 步的状态分布。传统行为克隆通常在专家的状态分布 $d_{\pi^*}$ 上拟合。真正执行时，策略在 $d_{\pi_\theta}$ 上承受误差。若专家路径上每步发生首次偏离的条件概率至多为 $\epsilon$，用并集界，第 $t$ 步之前偏离的概率至多为 $\min(1,t\epsilon)$。若一旦偏离，之后每步最多损失 1，累积上界可以达到 $O(T^2\epsilon)$，同时受总时长 $T$ 限制。这是最坏情况分析。

[DAgger 原论文](https://proceedings.mlr.press/v15/ross11a.html) 的思路可以写成：

```text
从已有专家数据拟合 π₁
对每一轮 i：
    让当前策略参与执行，按设置混入专家控制
    在访问到的状态上查询专家应采取的动作
    把新标注加入累计数据集
    在累计数据上更新 πᵢ₊₁
用独立任务选择部署版本
```

执行动作的来源与标签来源可不同。专家完全可以给出“这个状态下我会向左”的标签，而实际轨迹向右继续。理论中的无遗憾学习与覆盖条件都需要额外假设。人工接管只在部分时刻给出标注，改变了问题。

## 2. 本地实现：谁在何时控制，哪些帧被写入

仓库的 [DAggerStrategy](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L241) 实现人机交替采集。训练参数的更新是后续工作。状态机的合法边如下：

```mermaid
stateDiagram-v2
    [*] --> AUTONOMOUS
    AUTONOMOUS --> PAUSED: pause_resume
    PAUSED --> AUTONOMOUS: pause_resume
    PAUSED --> CORRECTING: correction
    CORRECTING --> PAUSED: correction
```

[键盘或踏板线程](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L108) 提交请求，控制循环消费转换。暂停让引擎停止产生可执行动作，并在设备支持时保持姿态。启用平滑交接时，能反馈的主臂可以移动到末次命令位置；不能反馈的设备可由从臂在切入纠错前向遥操目标过渡。恢复自主时[重置插值器和引擎](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L789)。否则旧动作可能把刚纠正的姿态重新带偏。

这里有一个与数据分布直接有关的细节。交接所用的最后一个目标来自机器人动作空间；若遥操反馈键不同，[源码注明了键错位会使平滑移动失效](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L756)。一条看似“专家突然大幅纠错”的轨迹，也可能包含设备参考系没有对齐的跳变。

| 采集模式 | 写盘的动作 | 回合边界 | 研究时需保留的信息 |
|---|---|---|---|
| 默认 `record_autonomous=False` | 纠错窗口中的处理后遥操动作，`intervention=True` | 一次纠错一个回合 | 缺少接管前的自主上下文 |
| `record_autonomous=True` | 自主动作标假，人工纠错标真 | 由视频目标大小推导轮换时长，纠错中延后 | 策略自己输出的动作也在数据中 |

对照[模式定义](../../../lerobot/src/lerobot/rollout/configs.py#L228)、[仅纠错的保存条件](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L610)和[连续录制的两条写入路径](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L426)。纠错时记录 `processed_teleop`，发送给机器人的值还经过 `robot_action_processor`，驱动也可能限幅。分析“操作者意图”和“最终执行命令”时应选择对应的量。

### 踏板按下与松开怎样进入状态机

[踏板监听](../../../lerobot/src/lerobot/utils/pedal.py#L54)只转发按下事件，忽略松开和按住产生的重复事件。[DAgger 的事件映射](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L221)将暂停、纠错交给状态机，将上传交给单独的事件标记。因而松开纠错踏板不会自动结束一段人工控制。缺少 `evdev` 时监听器返回空值，设备不存在或权限不足时监听线程也会结束。实际采集前，应在受控条件下核对界面上暂停、进入纠错和退出纠错三个状态变化。

## 3. 为什么必须单独维护记录节拍

假设策略频率 20 Hz，插值倍率为 3，控制循环每秒 60 次。一次纠错持续 8 个控制 tick。纠错计数器从 0 重置，在第 0、3、6 个 tick 采样，得到 3 帧。若延续自主阶段的计数，可能到第 2 个 tick 才首次记录，丢掉接管起点。

连续模式中，[纠错有自己的计数器](../../../lerobot/src/lerobot/rollout/strategies/dagger.py#L409)；自主阶段看 `interpolator.emitted_policy_action`。这样训练集里的动作仍与策略频率相符。假如把所有插值帧按策略 FPS 存入，同一段运动在训练中会被拉长三倍。还有一处差异：自主阶段写入 `engine.dispatched_task`，纠错阶段取配置提供的任务文本。中途改变指令的实验需要核对两种标签的含义。

## 4. 接管标签怎样进入学习目标

设 $I_t\in\{0,1\}$ 为是否接管。只学习纠错的一个可选目标是

$$
L_\mathrm{corr}=\frac{\sum_t I_t\,\ell(\pi_\theta(o_t),a_t)}{\max(1,\sum_t I_t)}.
$$

这是训练设计示例。默认 [批次转换名单](../../../lerobot/src/lerobot/processor/converters.py#L176) 没有把 `intervention` 作为通用补充键。若希望使用该标签，需在采样或自定义数据处理时保留并解释它。只在文件中写一列标记，普通监督训练不会据此自动采用上述目标。

**动作块的陷阱。** 四步窗口的接管标记若为 `[0,0,1,1]`，仅按锚点过滤会错过后两步。若窗口为 `[1,1,0,0]`，只看锚点又会把后两步的自主输出当作专家标签。可以选取完全位于人工区间内的窗口，或使用逐步接管掩码与逐步有效掩码的交集。前者减少数据，后者要求模型在归约前暴露逐步误差。

人工接管还带来选择偏差：操作员可能只在最明显的失败附近出手。模型学会恢复后仍要从初始状态走到那些区域。建议保留基础示范与纠错样本的来源，分别汇报初始任务成功、扰动恢复成功、每分钟接管次数和接管时长。连续轨迹应按原始运行会话划分训练和评测，避免相邻纠错片段跨集合。

## 5. 与另外两条人工反馈路径的区别

[[algorithms/rl/hil|HIL-SERL]] 把交互转移送入强化学习更新，回报和下一状态影响目标。[[algorithms/reward/weighting|RA-BC]] 利用进度信号改变已有示范的贡献。这里的 DAgger 策略改变了**去哪里收集何种动作**。三者可以结合，但一次实验应分别记录数据分布、标签来源、损失权重和更新规则。执行侧细节见 [[architecture/rollout|rollout 生命周期]]。
