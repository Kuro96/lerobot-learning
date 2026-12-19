# 扩散策略：为什么生成 64 步，却从第 2 步开始执行？
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/imitation/index|模仿学习卷]] · [[algorithms/imitation/vqbet|下一章：VQ-BeT]]

把 T 形物体推向目标时，机械臂可以从左绕，也可以从右绕。若每个控制周期都重新决定方向，左右两条可行路径可能拼成一次来回摆动。Diffusion Policy 把一段连续动作当作一个随机变量，先为整段采出一条路径，再执行其中一部分。**采样的时间轴和机器人的时间轴各自计步**：一次反向扩散更新全部 64 个动作位置，机器人此时还没有取出第一条命令。

## 在纸上排一次控制循环

令 $t$ 是最新观测帧，$O$ 是 `n_obs_steps`，$H$ 是 `horizon`，$R$ 是 `n_action_steps`。由[配置给出的帧偏移](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L250)，观测和动作窗口从同一时刻开始：

$$
C_t=(o_{t-O+1},\ldots,o_t),\qquad
A_t[j]=a_{t-O+1+j},\quad 0\le j<H.
$$

解 $t-O+1+j=t$，得到当前命令在 $j=O-1$。因此 [generate_actions](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L338) 对完整样本取半开切片 `[:, O-1:O-1+R]`。完整取到 $R$ 步的条件是 $R\le H-O+1$。超长切片会在张量末端截短，实得队列长度就小于配置值。

代入[默认参数](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L103) $O=2,H=64,R=32$，假设当前是第 100 帧：

| 样本下标 | 对应控制帧 | 参与了什么 |
|---|---|---|
| 0 | 99 | 与第一帧观测对齐；训练有监督，采样时也一起生成 |
| 1 | 100 | 最新观测对应的第一条可执行命令 |
| 2 到 32 | 101 到 131 | 同一次采样送入队列的余下 31 条 |
| 33 到 63 | 132 到 162 | 参与联合去噪，随后丢弃 |

第 132 帧用 131、132 两帧观测重新采样。新样本的前两个位置都要重新生成，既没有固定已经执行的 131 帧动作，也没有沿用上一次对 132 帧的预测。新段的第一步可能跳变，排查时应把**段内**平滑度与**两段接缝**分开统计。若是 20 Hz，控制器约每 $32/20=1.6$ 秒采用一次新计划。想让新画面更快影响命令，首先调 $R$；想降低每次采样的计算量，再看去噪步数。

[select_action](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L149) 每帧都更新观测队列，动作队列空时才调用 `predict_action_chunk`。初次调用由 [populate_queues](../../../lerobot/src/lerobot/policies/utils.py#L39) 重复首帧填满历史。回合切换调用 `reset()` 清空两种队列。在线调用会从传入字典中弹出 `action`；要保留离线标签，应提前分离标签。

另一个容易混淆的入口是[直接预测动作段](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L104)。队列为空时它用批次自带的观测历史；只要已有队列内容，就按传入键选择并堆叠缓存。在线交互后直接送入独立的离线窗口，可能读到上次的历史或缺少合并图像键。离线对照应先重置，并提供完整的 $O$ 帧状态和各机位图像。这个入口返回的是裁好的 $R$ 步；完整 $H$ 步要看 `conditional_sample` 的返回值。

## 观测只编码一次，时间卷积反复读取

假设状态维数 $S=7$、动作维数 $D=7$，两台相机，批量 $B=4$，无额外环境状态。模型[要求机器人状态](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L209)，另外[至少提供相机或环境状态](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L229)。多机位图像要同形，拼成 $[4,2,2,3,h,w]$。两个长度为 2 的轴依次是观测时间和机位，颠倒后形状检查仍可能通过。

默认每台相机有独立的 ResNet-18。每台一次处理 $BO=8$ 张图；改成共享编码器时，一次处理 $BON=16$ 张图，$N$ 是相机数。[视觉编码器](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L537)把末级特征投影为 $P=32$ 张热图。对第 $k$ 张热图的空间坐标 $r=(x,y)\in[-1,1]^2$，计算

$$
p_k(r)=\frac{\exp F_k(r)}{\sum_{r'}\exp F_k(r')},\qquad
u_k=\sum_r p_k(r)r.
$$

这是 [SpatialSoftmax](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L471) 的坐标期望。若左右两端的响应各占一半，横坐标就是 0，即使中间没有目标。每个通道以两个数保留位置，代价是丢失该通道的多峰形状。展平后经线性层和 ReLU，每台保留 $2P=64$ 维。

[全局条件](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L289)先在每帧内拼状态、各机位特征及可选环境状态，再按时间展平。环境状态维数为 $E$ 时，条件宽度为 $O(S+2PN+E)$。本例得到 $[4,270]$；再拼 128 维扩散步嵌入，送入残差块的条件为 $[4,398]$。即使共享视觉编码器，机位在拼接向量中的位置仍有意义。

### 一维 U-Net 的卷积轴到底是哪一维

[去噪网络](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L740)把带噪动作从 $[B,H,D]$ 换成 $[B,D,H]$。卷积沿动作时间进行。每个残差块根据条件 $c$ 产生通道系数，沿时间广播。默认开启缩放时，[FiLM 的本地算式](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L838)为

$$
y=\operatorname{ConvBlock}_2\!\left(
\gamma(c)\odot\operatorname{ConvBlock}_1(x)+b(c)\right)+P_{\rm skip}(x).
$$

这里直接乘 $\gamma$；关闭 `use_film_scale_modulation` 则只加偏置。$P_{\rm skip}$ 在通道数改变时做一次 $1\times1$ 卷积。观测在进入采样循环之前编码好，每次去噪只更新样本和扩散步。

以默认 `down_dims=(512,1024,2048)` 追踪一遍，表中省略批轴：

| 位置 | 通道数 × 时间长度 | 推导 |
|---|---|---|
| 输入 | $7\times64$ | 7 维动作 |
| 编码第 1、2、3 级保存的特征 | $512\times64,\ 1024\times32,\ 2048\times16$ | 各级先保存，再决定是否下采样 |
| 中间两块 | $2048\times16$ | 最后一级下采样是恒等映射 |
| 解码第 1 级 | $4096\times16\to1024\times32$ | 拼入最后一级特征，卷积后上采样 |
| 解码第 2 级 | $2048\times32\to512\times64$ | 拼入第二级特征，再上采样 |
| 输出 | $7\times64$ | 末端投影，换轴回 $[4,64,7]$ |

[构造代码](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L693)建三个编码级、两个解码级，最浅层保存的特征留在栈中。尽管实际只下采样两次，[配置检查](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L206)仍要求 $H$ 能被 $2^{\operatorname{len}(\text{down\_dims})}=8$ 整除。例如 60 会在建模前被拒绝。按控制秒数反推 $H$ 时要把这一步算进去。

## 训练只抽一个噪声等级

令 $X$ 为归一化后的干净动作段，$k\in\{0,\ldots,T-1\}$ 为扩散步，$\alpha_k=1-\beta_k$，$\bar\alpha_k=\prod_{i=0}^k\alpha_i$。默认 $T=100$、`beta_schedule=squaredcos_cap_v2`。把逐次线性加噪展开，独立高斯噪声的方差相加，可直接跳到任意一级：

$$
X^{(k)}=\sqrt{\bar\alpha_k}X+\sqrt{1-\bar\alpha_k}\epsilon,\qquad
\epsilon\sim\mathcal N(0,I).
$$

[compute_loss](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L368) 给每个批样本独立均匀抽一个 $k$，形状为 $[B]$；同段各位置共用噪声等级，噪声值则有 $[B,H,D]$ 个。训练一次调用只运行一遍 U-Net。令 $m_{bj}$ 表示计入损失的时间位置，目标为

$$
Y=\begin{cases}
\epsilon & \text{prediction\_type = epsilon},\\
X & \text{prediction\_type = sample},
\end{cases}
\qquad
\mathcal L=\frac{\sum_{b,j,d}m_{bj}(f_\theta(X^{(k)},k,C_t)_{bjd}-Y_{bjd})^2}
{\max(1,D\sum_{b,j}m_{bj})}.
$$

为什么回归噪声也能生成动作？给定 $X$，带噪密度的对数梯度为 $-\epsilon/\sqrt{1-\bar\alpha_k}$。对可能的干净轨迹取条件期望，得到

$$
\nabla_x\log p_k(x\mid C_t)=
-\frac{\mathbb E[\epsilon\mid X^{(k)}=x,C_t]}{\sqrt{1-\bar\alpha_k}}.
$$

均方误差的最优预测恰好是右侧分子。不同初始噪声可把更新引向不同动作模式。相比一次从观测直接回归动作，网络每次都看见一条具体的带噪候选轨迹。

**一次可复算的转换。** 假设某位置 $X=0.5,\bar\alpha_k=0.64,\epsilon=-1$，则带噪值为 $0.8\times0.5-0.6=-0.2$。若预测 $\hat\epsilon=-0.8$，噪声平方误差为 $0.04$，反解的干净值为 $(-0.2+0.48)/0.8=0.35$，对应动作平方误差 $0.0225$。动作平方误差除以噪声平方误差为 $(1-\bar\alpha_k)/\bar\alpha_k=0.5625$，这个倍率随 $k$ 变化。因此在同一个噪声日程上均匀抽步，直接预测干净值与预测噪声会给不同等级的误差分配不同权重。

### 尾帧筛选和损失掩码会产生不同数据

[数据读取器](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L308)通过 [delta_window](../../../lerobot/src/lerobot/datasets/utils.py#L152) 将越界索引夹到回合边界并标记填充。默认 `do_mask_loss_for_padding=False`，上式 $m$ 全为 1；开关打开时才按有效动作标量数归一化。即使关闭，[输入检查](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L369)仍要求 `pad.time.action`。打开掩码后复制值依然会加噪并进入卷积，掩码只消去这些位置的直接损失。

另一个开关在更上游。[训练器](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L356)给可按索引读取的数据集配置 [EpisodeAwareSampler](../../../lerobot/src/lerobot/datasets/sampler.py#L87)，丢弃部分窗口起点。这里的 [`drop_n_last_frames` 是固定的 7](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L116)。旁边注释的表达式按当前默认值算得 $64-32-2+1=31$，不会自动重算。

例如一回合 200 帧，编号 0 至 199，去掉末尾 7 个起点后最后一个起点是 192。它的窗口从 191 到 254，只有 9 个真实动作、55 个复制位置。若希望所有目标都在右边界内，起点最多为 $199-(64-2)=137$。这会同时改变末段动作在训练中的出现机会。对于“放下物体后静止”的数据，先统计有效比例和夹爪释放附近的窗口数量，再决定筛掉起点还是只屏蔽损失。

## 从随机轨迹到队列

[conditional_sample](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L253)接收形如 $[B,H,D]$ 的初始 `noise`，省略时抽标准高斯。调度器设置反向时间表，每一级按下面的次序更新：

```text
条件 ← 编码观测历史
样本 ← 初始噪声
对时间表中的每个 k：
    输出 ← U-Net(样本, k, 条件)
    样本 ← 调度器.step(输出, k, 样本).prev_sample
可执行段 ← 样本[:, O-1 : O-1+R]
```

由噪声预测可反解 $\hat X=(X^{(k)}-\sqrt{1-\bar\alpha_k}\hat\epsilon)/\sqrt{\bar\alpha_k}$。以相邻步、未裁剪的标准 DDPM 为例，反向均值可写成 $\mu_k=(X^{(k)}-\beta_k\hat\epsilon/\sqrt{1-\bar\alpha_k})/\sqrt{\alpha_k}$，随后按该步方差加入随机量。跳步、裁剪和末步处理由[实际构造的调度器](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L236)负责。默认 `num_inference_steps=None` 会采用全部 100 步。

对照重放时要区分两种随机性。DDPM 在反向过程中还会采噪，只固定初始张量仍可能得到不同结果。本地 DDIM 路径可在评估模式下用固定初始噪声对照同一观测。若队列里还有动作，本次传入的 `noise` 会被忽略；需要在队列为空的那次调用中传入它。对比单次采样时可直接使用空队列的批量入口。

默认 `clip_sample_range=1` 与状态、动作的 [MIN_MAX 变换](../../../lerobot/src/lerobot/processor/normalize_processor.py#L367)配套。若某关节示教范围为 $[10,50]$ 度，归一化值 0.35 对应 $10+(1.35/2)\times40=37$ 度。若把动作换成标准分数却继续在估计干净样本时裁到 $[-1,1]$，超过一个标准差的开合命令就可能被压回去。详见 [[algorithms/methods/normalization|归一化与逆变换]]。

## 复现与消融：分别量化算力、反应和模式切换

[Diffusion Policy 项目页](https://diffusion-policy.cs.columbia.edu/)区分了 [RSS 2023](https://arxiv.org/abs/2303.04137v4) 和 [IJRR 2024](https://arxiv.org/abs/2303.04137v5) 两版，也介绍了时序 Transformer。这里的 `diffusion` 采用[全局条件的一维 U-Net](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L657)。若要沿语言条件与注意力继续追踪，可读 [[algorithms/imitation/multitask|多任务 DiT]]。参考训练流程还使用权重指数移动平均；LeRobot 的[训练配置默认关闭 EMA](../../../lerobot/src/lerobot/configs/train.py#L203)，[策略说明](../../../lerobot/docs/source/policy_diffusion_README.md#L7)给出启用方式和 `pretrained_model_ema` 的评估路径。对照实验应记录取的是哪份权重。

[RSS 版图 6 与图 12](https://diffusion-policy.cs.columbia.edu/diffusion_policy_2023.pdf)分别改变执行长度和观测长度。作者报告，在所测多数任务上执行 8 步表现最好；视觉策略用 2 帧观测是合适的折中。这里的 8 对应 $R$。例如[原项目 Transport 的视觉卷积配置](https://diffusion-policy.cs.columbia.edu/data/experiments/image/transport_mh/diffusion_policy_cnn/config.yaml)采用 $O=2,H=16,R=8$。在相同控制频率下，本地默认 $O=2,H=64,R=32$ 的重规划间隔是它的四倍。

可用同一组有左右绕行示教的起点做以下消融。每次只改变一组因素：

| 想回答的问题 | 控制与变化 | 如何判读 |
|---|---|---|
| 卡顿来自反向采样吗？ | 固定 $O,H,R$ 和 DDIM 初始样本，改变推理步数 | 同时报出单段耗时分位数、首条命令等待时间和成功率；平均每步耗时会掩盖队列耗尽时的停顿 |
| 频繁重新规划会换边吗？ | 固定权重和采样器，比较多个 $R$，每种初始场景重复采样 | 记录首选方向、接缝处横向速度翻转率及扰动后的恢复时间；同一回合反复换向和不同回合覆盖两侧含义不同 |
| 停顿来自尾帧复制吗？ | 固定起点集合先比较掩码开关，再固定掩码改变末尾筛选，分别重训 | 对齐真实释放时刻，记录有效位置误差、提前停止帧数和释放成功率 |

若示教几乎只有一条路径，而控制器必须每帧纠偏，可用 [[algorithms/imitation/act|ACT 的单次并行预测]] 作为相同观测预算下的参照。若有明显分叉且能承担整段迭代，优先检查扩散策略能否在单次执行中保持方向，并在不同执行间覆盖多种成功路径。
