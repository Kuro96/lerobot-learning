# Diffusion Policy：动作块的条件扩散与闭环执行

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/imitation/index|模仿学习卷]] · [[algorithms/imitation/vqbet|下一章：VQ-BeT]]

Diffusion Policy（[Chi 等，RSS 2023](https://arxiv.org/abs/2303.04137v4)）通过条件扩散学习动作块的联合分布，使策略能在同一观测下生成多种可行轨迹。LeRobot 0.7.2 的 `diffusion` 策略以 `DiffusionPolicy` 为入口，默认根据最近 2 帧观测生成 64 步动作，从当前帧起执行 32 步。每个扩散步都用一维 U-Net 对整段轨迹去噪，每个控制周期则只执行一条命令（[modeling_diffusion.py#L657](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L657)）。

## 1. 输入输出与数据契约

记最新观测帧为 $t$，观测历史为 $C_t$，示范动作块为 $A_t$。若仅根据观测历史直接回归动作块，均方误差下的最优解是条件均值 $\mathbb E[A_t\mid C_t]$。当示范分布有多个峰时，均值可能落在各峰之间的低概率区域。扩散策略将整段连续动作视为一个随机变量，拟合条件分布 $p(A_t\mid C_t)$，从而在采样时保留各时间步之间的依赖关系。

### 1.1 观测窗口、预测长度与执行长度

动作块覆盖的时间范围由观测历史长度 $O$ 和预测长度 $H$ 共同决定，执行长度 $R$ 则决定控制器经过多少步才重新规划。训练时可选的噪声等级数与推理时的去噪次数另行设置。下表列出这两类参数的默认值（[configuration_diffusion.py#L103](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L103)）。

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `n_obs_steps` | $O=2$ | 截至当前帧的连续观测帧数 |
| `horizon` | $H=64$ | 从最早一帧观测起联合建模的动作步数 |
| `n_action_steps` | $R=32$ | 从当前帧起选入动作队列的步数 |
| `num_train_timesteps` | $T=100$ | 训练时可抽取的离散噪声等级数 |
| `num_inference_steps` | `None` | 默认使用全部 100 个扩散步生成一个动作块 |
| `noise_scheduler_type` | `DDPM` | 反向采样采用的调度器，可切换为 DDIM |
| `beta_schedule` | `squaredcos_cap_v2` | 控制各扩散步加入的噪声方差 |
| `prediction_type` | `epsilon` | 默认预测噪声，设为 `sample` 时预测干净动作块 |

观测窗口与动作窗口都从第 $t-O+1$ 帧开始。记 $o_t$ 和 $a_t$ 分别为第 $t$ 帧的观测与目标命令，$j$ 为动作块内从 0 开始的下标。按数据集相对于当前帧的时间偏移，两个窗口可写为（[configuration_diffusion.py#L250](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L250)）：

$$
C_t=(o_{t-O+1},\ldots,o_t),\qquad
A_t[j]=a_{t-O+1+j},\quad 0\le j<H.
$$

令 $t-O+1+j=t$，可得当前命令的下标为 $j=O-1$。因此，`generate_actions` 对完整样本取半开切片 `[:, O-1:O-1+R]`。以默认配置 $O=2,H=64,R=32$ 为例，若最新观测来自第 100 帧，则生成的 64 步动作中，只有下标 1 至 32 的动作进入本次执行队列（[modeling_diffusion.py#L338](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L338)）。

| 动作块下标 | 对应控制帧 | 训练与执行时的用途 |
|---|---|---|
| 0 | 99 | 与最早一帧观测对齐，训练时有监督，推理时参与联合去噪 |
| 1 | 100 | 与最新观测对齐，是本次执行的第一条命令 |
| 2 至 32 | 101 至 131 | 同一次采样中进入队列的其余 31 条命令 |
| 33 至 63 | 132 至 162 | 参与联合去噪，截取可执行段时丢弃 |

首端历史步通过与早期观测对齐来锚定当前帧的运动连续性，末端未执行步则为队列末尾提供更长时域的前瞻约束，两者虽在截取时舍弃，但共同参与联合去噪。

> [!NOTE] 可执行动作的数量上限
> 动作块的前 $O-1$ 步与历史观测对齐，从当前帧起还剩 $H-O+1$ 步。因此，完整取出 $R$ 步的条件是 $R\le H-O+1$。若切片终点越过张量末端，切片会在末端截短，实际入队步数也随之减少，控制器会比预定时刻更早触发下一次规划。

### 1.2 批次形状与归一化

每帧观测必须包含机器人本体状态，并至少提供相机图像或环境状态中的一种。多台相机的图像形状须一致。记批大小为 $B$，机器人状态维度为 $S$，动作维度为 $D$，相机数为 $N$，环境状态维度为 $E$，图像高、宽分别为 $h,w$（[modeling_diffusion.py#L209](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L209)，[configuration_diffusion.py#L229](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L229)）。

| 字段 | 形状 | 含义与默认预处理 |
|---|---|---|
| `observation.state` | $[B,O,S]$ | 机器人状态历史，采用 `MIN_MAX` 归一化 |
| `observation.images` | $[B,O,N,3,h,w]$ | 各机位图像按配置顺序堆叠，采用均值-标准差归一化 |
| `observation.environment_state` | $[B,O,E]$ | 可选的环境状态历史 |
| `action` | $[B,H,D]$ | 示范动作块，采用 `MIN_MAX` 归一化 |
| `pad.time.action` | $[B,H]$ | 布尔掩码，`True` 表示该步超出回合边界 |

以 $B=4$、$S=7$、$D=7$、两台相机且无额外环境状态为例，按默认窗口取样得到的图像张量形状为 $[4,2,2,3,h,w]$。其中两个长度为 2 的轴依次表示观测时间与机位。若将二者互换，张量形状检查仍可能通过，但同一机位的连续两帧就会被解释为同一时刻的两个视角。

## 2. 模型结构与信息流

### 2.1 视觉关键点与全局观测条件

默认配置为每台相机分配独立的 ResNet-18。沿用上例，每个编码器将批次轴和观测时间轴合并，一次处理 $BO=8$ 张图像。若各机位共享编码器，还可将机位轴并入批次，一次处理 $BON=16$ 张图像。两种配置都将每幅图像的末级特征投影为 $P=32$ 张热图（[modeling_diffusion.py#L537](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L537)）。

SpatialSoftmax 在每张热图的空间网格上归一化响应，再以所得概率为权重计算坐标期望。下式中，$k$ 仅表示热图的通道编号，$F_k(r)$ 为该通道在归一化坐标 $r=(x,y)\in[-1,1]^2$ 处的响应，$u_k$ 为对应的二维关键点坐标（[modeling_diffusion.py#L471](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L471)）：

$$
p_k(r)=\frac{\exp F_k(r)}{\sum_{r'}\exp F_k(r')},\qquad
u_k=\sum_r p_k(r)r.
$$

坐标期望把每个通道压缩为两个数，保留了响应的中心，却丢失了多峰分布的形状。例如，若一张热图的概率质量均分在左右两端，即使画面中央没有目标，关键点的横坐标仍为 0。将所有关键点展平，再经线性层和 ReLU，每台相机在每帧输出 $2P=64$ 维视觉特征。

> [!NOTE] 为何用 SpatialSoftmax 替代全局平均池化
> 常规 ResNet 末端的全局平均池化按空间位置取平均，保留语义存在性却抹去了物体在画面中的坐标。操作任务直接依赖目标与末端执行器的二维位置，SpatialSoftmax 将每张热图转为连续坐标期望 $u_k\in[-1,1]^2$，在输出 $2P=64$ 维紧凑向量的同时显式保留了空间几何信息，便于与低维本体状态直接拼接。

每帧的机器人状态、各机位视觉特征和可选的环境状态按顺序拼接，再沿观测时间轴展平，得到维度为 $O(S+2PN+E)$ 的全局观测条件。即使各机位共享视觉编码器，它们在拼接向量中仍占据不同的区间，因此训练与部署时应保持相机顺序一致（[modeling_diffusion.py#L289](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L289)）。

本例中，每帧包含 7 维机器人状态和两组 64 维视觉特征，两帧合计 $2\times(7+2\times64)=270$ 维，全局观测条件的形状为 $[4,270]$。观测历史在每次规划开始时只编码一次。每轮去噪将当前扩散步的 128 维嵌入与这份观测特征拼接，得到形状为 $[4,398]$ 的残差块条件 $c$。

### 2.2 一维 U-Net 与 FiLM 条件调制

一维 U-Net 先将带噪动作块从 $[B,H,D]$ 转置为 $[B,D,H]$，以各动作坐标为输入通道，沿动作时间轴做卷积。卷积核在这条轴上滑动时，读取的是相邻控制时刻的动作。扩散步则通过条件向量传入网络，表示全部 $H$ 步动作共享的噪声等级（[modeling_diffusion.py#L740](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L740)）。

每个残差块通过 FiLM 将条件 $c$ 映射为逐通道的缩放系数 $\gamma(c)$ 和偏置 $b(c)$，并沿动作时间轴广播。记残差块输入为 $x$，输出为 $y$，跳跃连接上的投影为 $P_{\rm skip}$。默认开启缩放时，两次卷积与条件调制的关系为（[modeling_diffusion.py#L838](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L838)）：

$$
y=\operatorname{ConvBlock}_2\!\left(
\gamma(c)\odot\operatorname{ConvBlock}_1(x)+b(c)\right)+P_{\rm skip}(x).
$$

第一个卷积块的输出直接乘以 $\gamma$。关闭 `use_film_scale_modulation` 后，条件分支只加偏置。若输入与输出通道数不同，$P_{\rm skip}$ 通过 $1\times1$ 卷积匹配通道数。以默认配置 `down_dims=(512,1024,2048)` 为例，省略批次轴后，各级特征的形状如下（[modeling_diffusion.py#L693](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L693)）。

| 网络阶段 | 通道数 × 时间长度 | 变换过程 |
|---|---|---|
| 输入 | $7\times64$ | 将 64 步、每步 7 维的动作块转置 |
| 编码第 1、2、3 级 | $512\times64,\ 1024\times32,\ 2048\times16$ | 各级先保存特征，前两级再将时间长度减半 |
| 中间两个残差块 | $2048\times16$ | 第 3 级的下采样为恒等映射，时间长度保持为 16 |
| 解码第 1 级 | $4096\times16\to1024\times32$ | 沿通道轴拼接第 3 级编码特征，卷积后上采样 |
| 解码第 2 级 | $2048\times32\to512\times64$ | 沿通道轴拼接第 2 级编码特征，卷积后上采样 |
| 输出 | $7\times64$ | 投影回动作维度，转置后得到 $[4,64,7]$ |

> [!NOTE] 编解码层数与预测长度约束
> 默认网络有三个编码级和两个解码级，解码时只取出最深的两组特征，最浅层保存的特征留在栈中。虽然时间轴实际只下采样两次，配置校验仍要求 $H$ 能被 $2^{\operatorname{len}(\text{down\_dims})}=8$ 整除。例如，若按控制频率和规划时长反推得到 $H=60$，配置会在构造网络前被拒绝（[configuration_diffusion.py#L206](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L206)）。

## 3. 训练目标与损失细节

### 3.1 前向加噪与逐元素损失

记归一化后的干净动作块为 $X$，扩散步为 $k\in\{0,\ldots,T-1\}$，第 $k$ 步加入的高斯噪声方差为 $\beta_k$。令 $\alpha_k=1-\beta_k$，$\bar\alpha_k=\prod_{i=0}^k\alpha_i$。逐步展开线性加噪过程，利用独立高斯噪声的方差可加性，即可直接从 $X$ 采样任意噪声等级的动作块：

$$
X^{(k)}=\sqrt{\bar\alpha_k}X+\sqrt{1-\bar\alpha_k}\epsilon,\qquad
\epsilon\sim\mathcal N(0,I).
$$

每次训练前向中，`compute_loss` 为批内每个样本独立、均匀地抽取一个 $k$，得到形状为 $[B]$ 的扩散步向量。同一动作块内各步共享相同的信号与噪声比例，各动作坐标的噪声值则独立采样，组成形状为 $[B,H,D]$ 的张量。这样，整个批次只需运行一次 U-Net，以单步随机采样无偏估计全部噪声等级上的平均去噪损失，而无需像推理那样串行展开 $T$ 步（[modeling_diffusion.py#L368](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L368)）。

去噪网络 $f_\theta$ 的监督目标 $Y$ 可以是加入的噪声，也可以是原始干净动作块。记 $m_{bj}$ 为样本 $b$ 的第 $j$ 个时间步是否计入损失的标志，$d$ 为动作坐标下标。各坐标的平方误差先按时间掩码求和，再除以计入损失的动作标量总数。为避免除零，分母的下限为 1：

$$
Y=\begin{cases}
\epsilon & \text{prediction\_type = epsilon},\\
X & \text{prediction\_type = sample},
\end{cases}
\qquad
\mathcal L=\frac{\sum_{b,j,d}m_{bj}(f_\theta(X^{(k)},k,C_t)_{bjd}-Y_{bjd})^2}
{\max(1,D\sum_{b,j}m_{bj})}.
$$

### 3.2 噪声预测与条件分布

给定干净动作块 $X$ 和扩散步 $k$，带噪动作块服从高斯分布，其对数密度对带噪样本的梯度为 $-\epsilon/\sqrt{1-\bar\alpha_k}$。推理时，干净动作未知。固定观测历史 $C_t$ 和当前带噪轨迹 $X^{(k)}=x$，对所有可能的干净轨迹取条件期望，可得该噪声等级下的条件对数密度梯度：

$$
\nabla_x\log p_k(x\mid C_t)=
-\frac{\mathbb E[\epsilon\mid X^{(k)}=x,C_t]}{\sqrt{1-\bar\alpha_k}}.
$$

以噪声为目标时，均方误差的最优预测恰好是等式右侧分子中的条件期望。因此，将预测噪声取负，再除以该级的噪声标准差，就得到条件对数密度梯度的估计。与直接回归 $\mathbb E[A_t\mid C_t]$ 相比，去噪网络还以当前带噪轨迹为条件。即使观测历史相同，不同的初始噪声也可能使采样过程沿不同方向演化，最终生成属于不同模式的动作块。

> [!NOTE] 为何均方误差去噪不会塌缩到多峰均值
> 直接回归只以观测 $C_t$ 为条件，最优解是全局条件均值 $\mathbb E[A_t\mid C_t]$。去噪网络额外以当前带噪轨迹 $X^{(k)}=x$ 为条件，后验权重正比于 $p(X\mid C_t)\,\mathcal N(x;\sqrt{\bar\alpha_k}X,(1-\bar\alpha_k)I)$：高噪声阶段各模式权重接近，采样在初始噪声与反向扰动下打破对称并偏离中点；进入中低噪声阶段后，高斯核迅速收窄，条件期望集中到距离 $x$ 更近的单一模式，从而避免跨峰平均。

**噪声误差与动作误差的换算**：由前向加噪公式可反解干净动作估计 $\hat X=(X^{(k)}-\sqrt{1-\bar\alpha_k}\hat\epsilon)/\sqrt{\bar\alpha_k}$。设某个动作坐标满足 $X=0.5,\bar\alpha_k=0.64,\epsilon=-1$，则带噪值为 $0.8\times0.5-0.6=-0.2$。若网络预测 $\hat\epsilon=-0.8$，两种误差的计算如下。

| 计算量 | 计算过程与结果 |
|---|---|
| 噪声平方误差 | $(-0.8-(-1))^2$，即 $0.04$ |
| 干净动作估计 | $(-0.2+0.48)/0.8=0.35$ |
| 动作平方误差 | $(0.35-0.5)^2$，即 $0.0225$ |
| 动作平方误差与噪声平方误差之比 | $(1-\bar\alpha_k)/\bar\alpha_k=0.5625$ |

两种预测可以相互换算，但平方误差的比值随扩散步 $k$ 变化。噪声越强，$\bar\alpha_k$ 越小，同样大小的噪声预测误差换算到动作空间后就越大。因此，即使使用相同的噪声日程并均匀抽取扩散步，直接预测干净动作与预测噪声也会给不同噪声等级的误差分配不同的权重。

> [!NOTE] 两种预测目标在动作空间上的隐式信噪比加权
> 由前向关系可得 $(\hat\epsilon-\epsilon)^2=\frac{\bar\alpha_k}{1-\bar\alpha_k}(\hat X-X)^2$，系数即第 $k$ 步信噪比。均匀抽取 $k$ 时，`epsilon` 损失等价于按信噪比对动作误差加权：$\bar\alpha_k=0.99$ 处系数为 $99$，$\bar\alpha_k=0.01$ 处仅 $1/99$，相差约 $10^4$ 倍。因此 `epsilon` 侧重低噪精修，`sample` 对各噪声等级动作误差等权，更重视高噪粗轮廓。

### 3.3 回合边界与损失掩码

动作窗口超出回合边界时，数据读取器通过 `delta_window` 将越界索引限制在回合的首帧或末帧，复制对应的动作，并在 `pad.time.action` 中标记补齐位置。这样，每个样本都保持相同的动作块长度，但真实动作的数量可以不同（[dataset_reader.py#L308](../../../lerobot/src/lerobot/datasets/dataset_reader.py#L308)，[utils.py#L152](../../../lerobot/src/lerobot/datasets/utils.py#L152)）。

默认配置为 `do_mask_loss_for_padding=False`，损失公式中的 $m$ 全为 1，复制的动作与真实动作同样参与监督。启用掩码后，只有有效动作计入分子，分母也相应改为有效动作标量数。两种设置下，训练批次都必须包含 `pad.time.action`，否则会触发输入检查（[modeling_diffusion.py#L369](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L369)）。

> [!WARNING] 尾帧复制、窗口筛选与损失掩码
> 损失掩码只消除补齐位置的直接误差。复制的动作仍会加噪并参与时间卷积，因而可能影响相邻有效步的预测。对于可按索引读取的数据集，训练器还会通过 `EpisodeAwareSampler` 从每个回合末尾排除一部分采样起点，改变参与训练的窗口集合（[lerobot_train.py#L356](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L356)，[sampler.py#L87](../../../lerobot/src/lerobot/datasets/sampler.py#L87)）。
>
> LeRobot 0.7.2 默认设置 `drop_n_last_frames=7`。配置旁的注释给出 `horizon - n_action_steps - n_obs_steps + 1`，按当前默认参数计算，结果为 $64-32-2+1=31$。修改窗口长度时，该字段不会按注释中的表达式自动重算（[configuration_diffusion.py#L116](../../../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py#L116)）。
>
> 以编号 0 至 199 的 200 帧回合为例，去掉最后 7 个采样起点后，最大的 $t$ 为 192。对应的动作窗口从第 191 帧延伸到第 254 帧，其中只有 9 个真实动作，其余 55 步均复制第 199 帧的动作。要使整个窗口不越过回合右边界，采样起点最迟为 $199-(64-2)=137$。
>
> 筛除靠近回合末尾的起点也会减少末段动作在训练中出现的机会。若示范中机械臂放下物体后保持静止，可先统计各窗口的有效动作比例，以及夹爪释放时刻附近仍有多少训练窗口，再决定是筛除部分起点，还是保留这些窗口并屏蔽补齐位置的损失。

## 4. 推理与闭环执行

### 4.1 反向扩散与 DDPM/DDIM 采样

每次规划先将观测历史编码为全局条件，再由 `conditional_sample` 生成完整的动作块。初始样本可以由调用方通过 `noise` 传入，形状为 $[B,H,D]$；省略时从标准高斯分布采样。反向循环中，观测条件保持不变，每一步都更新全部动作，循环结束后才截取可执行段（[modeling_diffusion.py#L253](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L253)）。

```text
generate_actions(观测历史, noise=None):
    B ← 观测历史的批大小
    条件 ← 编码观测历史
    样本 ← conditional_sample(B, global_cond=条件, noise=noise)
    return 样本[:, O-1 : O-1+R]

conditional_sample(B, global_cond, noise=None):
    样本 ← noise
    若 noise 为 None：
        样本 ← 标准高斯噪声 [B, H, D]
    调度器按推理步数设置反向时间表
    对时间表中的每个 k：
        输出 ← U-Net(样本, k, global_cond)
        样本 ← 调度器.step(输出, k, 样本).prev_sample
    return 样本
```

> [!NOTE] 为何切换为 DDIM 无需重新训练且更适于少步采样
> 训练目标只依赖前向边缘分布 $q(X^{(k)}\mid X)$，而不直接约束反向步间转移，因此 DDPM 与 DDIM 可复用同一套去噪网络权重。DDPM 每步注入随机噪声，依赖较小步长才能维持反向高斯近似；DDIM 在相同边缘分布下构造确定性非马尔可夫更新，因而在减少 `num_inference_steps`、跨步采样时误差更小。

以逐级反推且不裁剪样本的标准 DDPM 为例，由噪声预测可得相邻扩散步之间的反向均值 $\mu_k=(X^{(k)}-\beta_k\hat\epsilon/\sqrt{1-\bar\alpha_k})/\sqrt{\alpha_k}$，随后按该步方差加入随机量。跳步、样本裁剪及最后一步的处理由调度器完成。默认 `num_inference_steps=None`，使用全部 100 步（[modeling_diffusion.py#L236](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L236)）。

> [!NOTE] 固定初始噪声的重放条件
> DDPM 在反向过程中还会采样噪声，因此只固定初始张量仍可能得到不同结果。若要在同一观测下对比单次采样，可在评估模式下采用 LeRobot 的 DDIM 路径，清空队列后向批量预测接口传入固定的 `noise`。通过单步接口重放时，只有动作队列为空、实际触发采样的那次调用才会使用 `noise`。

> [!WARNING] 干净样本的裁剪范围与动作归一化
> 默认的 `clip_sample_range=1` 与状态和动作的 `MIN_MAX` 变换配套。若某关节的示范范围为 $[10,50]$ 度，第 3 节算得的归一化动作 0.35 经逆变换后对应 $10+(1.35/2)\times40=37$ 度（[normalize_processor.py#L367](../../../lerobot/src/lerobot/processor/normalize_processor.py#L367)）。
>
> 若将动作改为按均值和标准差归一化，却仍将估计的干净样本裁剪到 $[-1,1]$，裁剪边界就对应均值两侧各一个标准差。此时，偏离均值超过一个标准差的夹爪开合命令可能被截断，导致实际开合幅度不足（详见 [[algorithms/training/normalization|归一化与逆变换]]）。

### 4.2 观测缓存、动作队列与重规划

单步接口 `select_action` 每帧都更新观测队列，仅在动作队列为空时调用 `predict_action_chunk`，将返回的动作按时间顺序入队，再取出一条形状为 $[B,D]$ 的命令。回合切换时应调用 `reset()` 清空两种队列。新回合首次调用时，`populate_queues` 通过重复首帧补齐观测历史（[modeling_diffusion.py#L149](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L149)，[utils.py#L39](../../../lerobot/src/lerobot/policies/utils.py#L39)）。

回到第 100 帧的例子，控制器执行完第 131 帧的命令后，在第 132 帧用第 131、132 帧的观测重新采样。新动作块的前两步都重新生成：第 131 帧的动作未固定为已执行的命令，第 132 帧的动作也未沿用上一次的预测。因此，即使每段轨迹内部都很平滑，两段的接缝处仍可能出现跳变，评估时应分别统计段内平滑度和跨段动作变化。

在 20 Hz 的控制频率下，单个控制周期仅 50 ms，每次规划却需串行执行全部去噪步（其余 $R-1$ 步只从队列弹出动作）；若每次规划都能在控制周期内完成，控制器默认每隔 $32/20=1.6$ 秒采用一次新计划。队列中仍有动作时，新观测会进入历史缓存，但要到下一次规划才会影响命令。缩短 $R$ 可以更快地利用新观测纠偏，同时也增加了单位时间内的规划次数。若要降低单次规划的计算量，则可减少推理时的去噪步数。

> [!WARNING] 在线执行与离线预测共用观测缓存
> `predict_action_chunk` 仅在所有队列都为空时直接使用批次自带的观测历史。只要任一队列非空，它就会按传入字典中与队列匹配的键选择并堆叠缓存。在线交互后直接传入独立的离线窗口，可能读到上一段历史，或因只提供各机位的键而缺少合并后的图像键（[modeling_diffusion.py#L104](../../../lerobot/src/lerobot/policies/diffusion/modeling_diffusion.py#L104)）。
>
> 离线对比前应先调用 `reset()`，再提供完整的 $O$ 帧状态和各机位图像。`predict_action_chunk` 返回已截取的 $R$ 步动作，若需完整的 $H$ 步样本，可读取 `conditional_sample` 的返回值。若还要用 `select_action` 评估单步误差，应提前分离标签，因为该接口会从传入字典中移除 `action`。

## 5. 实现细节、局限与实验对照

### 5.1 论文配置与评估权重

Diffusion Policy 的[项目页](https://diffusion-policy.cs.columbia.edu/)列出了 RSS 2023 与 [IJRR 2024](https://arxiv.org/abs/2303.04137v5) 两版论文，也介绍了采用时序 Transformer 的策略。LeRobot 0.7.2 采用全局观测条件调制的一维 U-Net。关于在扩散模型中引入语言条件并通过注意力融合多任务信息的做法，可对比阅读 [[algorithms/imitation/multitask|多任务 DiT]]。

原论文在 [RSS 2023 版的图 6 与图 12](https://diffusion-policy.cs.columbia.edu/diffusion_policy_2023.pdf) 中分别考察了执行长度 $R$ 和观测历史长度 $O$。作者报告，在所测多数任务中，每次执行 8 步表现最好；对视觉策略而言，使用 2 帧观测是合适的折中。其中 8 步指两次重规划之间实际执行的命令数，完整动作块的预测长度还需查看具体任务配置。

> [!NOTE] 执行长度 $R$ 为何存在中间最优点
> $R$ 过大会拉长开环执行窗口，外界扰动与累积误差无法及时纠偏；$R$ 过小不仅使单位时间内的去噪次数按 $1/R$ 倍增，还会因每次重规划独立采样而在多模态任务中增加相邻步切换模式的风险，引发轨迹抖动。中等大小的 $R$ 在闭环响应速度、跨段方向一致性与推理开销之间取得折中。

以原项目的 [Transport 视觉卷积配置](https://diffusion-policy.cs.columbia.edu/data/experiments/image/transport_mh/diffusion_policy_cnn/config.yaml) 为例，其参数为 $O=2,H=16,R=8$，LeRobot 0.7.2 的默认参数为 $O=2,H=64,R=32$。两者使用相同长度的观测历史，但在相同控制频率下，LeRobot 默认的重规划间隔是该任务配置的四倍。

> [!NOTE] 评估权重与 EMA
> 参考训练流程维护策略权重的指数移动平均（EMA），并使用 EMA 权重评估。LeRobot 0.7.2 的训练配置默认关闭 EMA。复现时可用 `--ema.type=warmup` 启用，并在评估时加载检查点下的 `pretrained_model_ema`。对照实验应记录实际使用的是训练权重还是 EMA 权重（[train.py#L203](../../../lerobot/src/lerobot/configs/train.py#L203)，[policy_diffusion_README.md#L7](../../../lerobot/docs/source/policy_diffusion_README.md#L7)）。

### 5.2 采样耗时、重规划与尾帧处理的消融

对于同时包含左右两种绕行示范的任务，可以固定一组初始场景，每次只改变一组因素。评价多模态策略时，应区分**不同回合之间的路径多样性**与**同一回合内的方向一致性**。前者反映策略能否覆盖多条成功路径，后者反映重规划后能否延续已经开始的运动。

| 消融因素 | 控制条件与变量 | 观测指标与判读 |
|---|---|---|
| 反向采样开销 | 固定 $O,H,R$ 和 DDIM 初始样本，改变推理步数 | 记录单段采样耗时分位数、首条命令等待时间和成功率；按控制步平均的耗时会掩盖队列耗尽时的停顿 |
| 重规划频率与方向切换 | 固定权重和采样器，比较多个 $R$，对每种初始场景重复采样 | 记录首选方向、相邻动作块接缝处的横向速度翻转率及扰动后的恢复时间，区分跨回合路径覆盖与回合内反复换向 |
| 尾帧复制与提前停止 | 先固定采样起点集合比较掩码开关，再固定掩码设置改变末尾起点筛选，分别重新训练 | 以示范中夹爪实际释放的时刻为基准，记录有效位置误差、提前停止帧数和释放成功率 |

若示范几乎都沿同一条路径完成任务，且控制器需要逐帧纠偏，可在相同观测预算下以 [[algorithms/imitation/act|ACT 的单次并行预测]] 为参照，比较首条命令的等待时间与扰动后的恢复速度。若示范轨迹存在明显分叉，且控制周期允许对整段动作迭代去噪，则可结合首选方向与接缝处的速度变化，检验策略在覆盖不同成功路径的同时能否保持单次执行的方向一致性。
