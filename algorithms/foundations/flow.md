# 流匹配：两种时间方向、一个生成过程

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/foundations/index|基础卷]] · [[algorithms/foundations/attention|下一章：注意力]]

打开 π0 和 GR00T，会看到一个从 1 积到 0，另一个从 0 积到 1。两种实现都从噪声出发生成动作。读公式时先找**噪声位于哪一端**，然后一起核对训练输入、速度标签、时间条件和积分方向。

## 1. 从一条直线得到监督信号

把长 $H$、维度 $D$ 的动作块看成 $\mathbb R^{HD}$ 中的点 $a$。给定观测和指令 $c$，从数据取一个 $a$，再采样噪声 $\epsilon$ 与时间 $t$。本仓库的[公共构造函数](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L188) 在两端之间线性插值。

|约定|中间点 $x_t$|训练目标 $u_t=\partial x_t/\partial t$|生成方向|由速度估计干净动作|
|---|---|---|---|---|
|`NOISE_AT_ONE`|$(1-t)a+t\epsilon$|$\epsilon-a$|$1\to0$|$x_t-t v_\theta$|
|`NOISE_AT_ZERO`|$(1-t)\epsilon+ta$|$a-\epsilon$|$0\to1$|$x_t+(1-t)v_\theta$|

监督目标通常写为

$$
\mathcal L=\mathbb E_{a,\epsilon,t,c}
\left[\left\|v_\theta(x_t,t,c)-u_t\right\|_2^2\right].
$$

式中 $u_t$ 来自一次配对。模型只看到中间点、时间与条件，无法直接知道产生它的两个端点。按条件最小化平方误差，最优预测为 $\mathbb E[u_t\mid x_t,t,c]$。这是从配对直线走向**边际速度场**的关键：单次配对的速度恒定，学出的场可以随位置和时间变化，生成轨迹也可以弯曲。

写 $s=1-t$，有 $dx/ds=-dx/dt$。反转时间坐标要同时反转速度符号。复用另一个模型的采样器时，仅调整步长方向会让时间嵌入落在错误的位置。理论背景可查 [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)。

## 2. 可以复算的标量例子

设真实动作是 2，抽到噪声为 8。使用第一种约定，$t=0.75$ 时 $x_t=6.5$，标签为 6。若速度恰好预测正确，$6.5-0.75\times6=2$。换成第二种约定，同一点对应 $s=0.25$，标签为 $-6$，$6.5+0.75\times(-6)=2$。

从 8 开始分两步积分，第一种使用 $dt=-0.5$ 和速度 6，第二种使用 $dt=0.5$ 和速度 $-6$。两者都经过 `8 → 5 → 2`。若第一种错误保留正步长，就会朝 `8 → 11 → 14` 走。输出维度、数值有限性和推理步数检查都发现不了这个错误。

## 3. 公共实现把什么留给具体模型

| 实现入口 | 约定 | 继续追踪的差别 |
|---|---|---|
| [π0](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L609)、[SmolVLA](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L751)、[EO-1](../../../lerobot/src/lerobot/policies/eo1/modeling_eo1.py#L491) | 噪声在 1 | 图文条件怎样进入动作专家，时间和动作怎样融合 |
| [π0.5](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L880) | 噪声在 1 | 有无干净前缀、每个位置的调制时间 |
| [G0.5](../../../lerobot/src/lerobot/policies/g05/modeling_g05.py#L1492)、[LingBot-VLA v2](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L999) | 噪声在 1 | 重复样本、噪声与条件批次的对应关系 |
| [GR00T N1.7](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L598)、[Evo1](../../../lerobot/src/lerobot/policies/evo1/flow_matching.py#L379)、[WALL-X](../../../lerobot/src/lerobot/policies/wall_x/modeling_wall_x.py#L199) | 噪声在 0 | 离散时间桶、噪声分布、计算精度与随机数来源 |
| [VLA-JEPA 动作头](../../../lerobot/src/lerobot/policies/vla_jepa/action_head.py#L303) | 噪声在 0 | 动作头条件来自什么表示，哪些分支还计算预测损失 |

同一约定只保证时间坐标一致。公共 [sample_beta](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L105) 返回原始 Beta 样本；具体策略决定补数、缩放、截断以及何时转精度。[sample_time_beta](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L167) 提供仿射变换。若 $T\sim\mathrm{Beta}(\alpha,\beta)$，$t=sT+b$，则 $\mathbb E[t]=s\alpha/(\alpha+\beta)+b$。改变采样密度就会重新分配不同噪声水平的训练预算。

[噪声函数](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L137) 支持标准正态和区间 $[-1,1)$ 上均匀分布。后者每维方差为 $1/3$。若将其替换成标准正态，起始样本的均方半径变成三倍。即使固定种子，CPU 与设备端随机流、采样后再转换精度与直接按低精度采样也可能给出不同结果。做等价性比较时最好固定实际噪声张量和时间点。

## 4. 显式 Euler 的误差不止一种

[euler_integrate](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L256) 每次在区间左端求速度：

$$
x_{k+1}=x_k+(t_{k+1}-t_k)\,v_\theta(x_k,t_k,c).
$$

这包含三类偏差：

1. **场估计误差。** 训练数据不足、条件不完整或模型容量有限，都会改变速度场。增加积分步数无法直接消除它。
2. **离散误差。** 对足够光滑、稳定的场，均匀步长 Euler 的全局误差通常随最大步长一阶下降。把步数翻倍会增加网络调用次数；是否提高任务成功率还要看控制延迟。
3. **实现误差。** 离散桶索引、半精度舍入和显式时间表可能改变速度。`step_aware` 将整数步号传入，避免由浮点时间反推桶号。显式 `time_grid` 检查长度与维度，时间顺序和端点由调用方保证，见[调度分支](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L325)。

`velocity_scale` 在更新量上逐元素相乘，改变的是每个位置推进的距离。值为 0 会冻结当前位置。如果冻结的是随机初值，就会留下噪声。它和把指定动作直接钉在干净前缀上的效果不同。

要比较高阶积分的实际成本，可对读 [[algorithms/imitation/multitask|Multi-Task DiT 的多次求值]] 与 [[algorithms/world/flux|FLUX.3 Action 的二阶 UniPC]]。前者的一些方法需要在区间内部再查询速度，后者保留先前的干净端估计，在下一个网格点复用一次速度查询进行校正。比较预算时先统计速度场求值次数，再乘上每次求值的条件和无条件前向次数。

## 5. 训练过的前缀与推理引导

若控制器已承诺执行前 $k$ 步，剩余动作要与其连续。训练可将 `prefix_mask[B,H]` 指定位置的模型时间设到干净端。原来 `[B]` 的时间因而变成 `[B,H]`。[构造函数](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L236) 仍返回全块速度目标；损失要在哪些位置求，由调用模型决定。仅观察输入中前缀干净，无法判断它是否被计入训练。

推理的 `hard_prefix` 在[求速度前](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L370)替换动作并修改条件时间，在[更新后](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L410)再次覆盖。这样其他位置可以利用干净条件，同时前缀值保持不动。

另一条路径用 `RTCProcessor` 在采样时引导。引导器使用噪声在 1 的约定。对于噪声在 0 的策略，公共积分器传入 `1-time`，进入引导函数前将原始速度取负，返回后再取负。调试记录也按引导器的统一方向输出。看日志时不能直接把记录的速度符号当作各个模型原始返回值。推导见 [[algorithms/control/rtc|RTC]]。

## 6. 怎样比较两套实现

选择相同条件与干净动作，在中间时间构造同一个 $x$，先比较标签方向和实际模型时间。随后固定噪声，对照第一步速度、最后一步动作及反归一化后的物理值。若第一步一致而后面才分叉，排查时间表和缓存。若模型坐标一致、物理值不同，转到 [[algorithms/training/normalization|归一化]]。若只有启用干净前缀时分叉，检查 [[algorithms/foundations/attention|逐位置条件与掩码]]。
