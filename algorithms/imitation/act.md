# ACT：一次预测一百步，哪一帧能纠正夹爪？
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/imitation/index|模仿学习卷]] · [[algorithms/imitation/diffusion|下一章：Diffusion Policy]]

夹爪正要合拢，物体却在桌面滑了两厘米。摄像头下一帧就能看见偏移。ACT 要等多久才能改动作？答案藏在三个独立的选择里：训练时让模型预测多远，执行时取出多少步，以及同一个控制时刻有多份预测时相信哪一份。

设控制频率为 50 Hz。LeRobot 0.7.2 的[默认配置](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L83)是 `chunk_size=100`、`n_action_steps=100`、`temporal_ensemble_coeff=None`。如果刚发出第一步物体就滑走，接下来还有 99 条命令已经排好。把执行长度改成 1，同一套权重就能每 20 ms 接受一次新观测，前提是整个控制循环能在这个周期内完成。两种执行方式都用一百个未来位置训练。

## 从一个示教时刻构造监督

用 $t$ 表示数据帧，$K$ 表示 `chunk_size`，$R$ 表示 `n_action_steps`，$D$ 表示动作维数。令 $q_t$ 是机器人状态，$o_t$ 包含它以及相机或环境状态。数据集在 $t$ 取一次观测，目标为

$$
A_t=[a_t,a_{t+1},\ldots,a_{t+K-1}]\in\mathbb R^{K\times D}.
$$

第一项就是当前帧记录的命令。依据是 [ACTConfig 的观测与动作偏移](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L168)和[数据集按帧率换算时间](../../../lerobot/src/lerobot/datasets/factory.py#L73)。若采集时把电机回读位置当作同帧的目标命令，第一项可能接近输入 $q_t$，每次只取第一步的策略就容易原地停住。排查时先对齐一次明显的开合事件，分清发令和回读，见 [[algorithms/methods/actions|动作表示与时间对齐]]。

批量为 $B$ 时，`action` 的形状为 $[B,K,D]$，`pad.time.action` 为 $[B,K]$，`True` 标出越界位置。`observation.state` 是 $[B,D_q]$。每台相机各给一张 $[B,3,H,W]$ 图像，策略按配置顺序收进列表。默认视觉、状态、动作均走均值和标准差归一化；[ACT 处理器](../../../lerobot/src/lerobot/policies/act/processor_act.py#L50)复用[标准处理链](../../../lerobot/src/lerobot/processor/factory.py#L202)，下文的动作误差在归一化坐标中计算。

有一个容易漏掉的输入约束。[特征校验](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L164)要求至少有图像或环境状态。虽然状态投影按需构造，但训练分支在[创建掩码](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L439)时、零潜变量分支在[放置张量](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L466)时都读取 `batch[OBS_STATE].device`。纯图像批次若缺 `observation.state`，会在这里触发键错误。

## 两个编码器分别知道什么

示教者可以从左侧或右侧绕过障碍。若直接让同一帧对应一条回归轨迹，逐坐标 L1 的最优解是条件中位数；不同坐标的中位数拼起来未必落在同一条可行路径上。ACT 在训练时给整段动作引入共享潜变量 $z$，让解码器有机会区分示教风格。要理解这种能力的边界，先沿两条信息路径看一次前向。

### 训练时：从答案提取一个风格向量

[VAE 编码器](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L416)把 `[CLS]`、当前机器人状态和每个目标动作投影到同一宽度 $d$。带状态时序列长度为 $K+2$，位置使用固定正弦编码。注意力的键掩码在动作掩码前添两个 `False`，因此 `[CLS]` 可以汇总所有有效动作。图像和环境状态留给下游主干。

取 `[CLS]` 输出，经线性层生成 $2L$ 个数，前半为 $\mu$，后半为 $\ell=\log\sigma^2$。每段只采样一个 $L$ 维向量：

$$
q_\phi(z\mid q_t,A_t)=\mathcal N(\mu,\operatorname{diag}(e^\ell)),\qquad
z=\mu+\exp(\ell/2)\odot\epsilon,\quad \epsilon\sim\mathcal N(0,I).
$$

除以二把对数方差换成对数标准差。[重参数化](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L448)使重建误差沿 $z$ 回到 $\mu,\ell$。默认 $L=32$，所以一段 $100\times 14$ 的双臂命令只产生 32 个随机分量；每个动作位置都能访问这一份信息。

### 训练和执行共用：把时间位置当作查询

主干的 Transformer 编码器和解码器**合起来**承担条件 VAE 的解码任务。以 $B=8,K=100,D=14,d=512$、两台相机、有机器人状态、无环境状态为例，假设两台相机的末级特征图都是 $15\times20$：

| 中间量 | 形状 | 如何得到 |
|---|---|---|
| VAE 编码器输入 | $[102,8,512]$ | `[CLS]`、状态、100 个动作，序列轴在前 |
| 潜分布参数 | $[8,64]$ | `[CLS]` 经线性投影，再分两半 |
| 单台相机的空间序列 | $[300,8,512]$ | 共享 ResNet 的 `layer4`，接 $1\times1$ 投影，展平空间轴 |
| 主编码器输入 | $[602,8,512]$ | 潜变量、机器人状态、两组 300 个空间位置 |
| 解码器输入及位置查询 | $[100,8,512]$ 和 $[100,1,512]$ | 内容置零，位置由可学习的表给出 |
| 动作 | $[8,100,14]$ | 交换前两轴，逐位置使用同一个线性头 |

见[空间标记的构造](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L470)和[并行解码](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L502)。若再提供环境状态，主序列变成 603 个位置。图像位置编码在每个视图内重新计算；这里共享视觉主干，也没有独立的相机编号嵌入。在评估模式下，整体交换两组同尺寸、已预处理的图像及其位置编码，会相应重排主编码器的输出。交叉注意力同时重排键和值时加权和保持不变。解码器要从画面内容区分机位，无法单靠“第一个列表元素代表左手”消除完全对称的画面歧义。

第 $j$ 个查询如何知道自己要输出 $t+j$？[解码层](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L647)把可学习的位置向量加入自注意力的查询和键，又把它加入交叉注意力的查询。后者读取整份观测记忆。首层自注意力收到的是零内容，第一次依位置提取不同观测信息的地方在交叉注意力。一次前向并行输出所有位置，训练时也无需把 $a_{t+j-1}$ 喂给第 $j$ 个查询。默认主编码器和 VAE 编码器各 4 层，解码器 1 层；[配置注释](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L107)解释了为什么选择原实现实际用到的层数。

## 两项损失用了两个分母

记 $m_{bj}=1$ 表示有效时间点。按[本地损失函数](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L146)，一次采样给出：

$$
\begin{aligned}
\mathcal L_{\rm rec}
&=\frac{\sum_{b,j,d}m_{bj}|\hat A_{bjd}-A_{bjd}|}
{\max(1,D\sum_{b,j}m_{bj})},\\
\mathcal L_{\rm KL}
&=\frac{1}{2B}\sum_{b=1}^{B}\sum_{i=1}^{L}
\left(\mu_{bi}^2+e^{\ell_{bi}}-1-\ell_{bi}\right),\\
\mathcal L&=\mathcal L_{\rm rec}+\beta\mathcal L_{\rm KL}.
\end{aligned}
$$

第一项对应固定尺度的独立 Laplace 重建模型，第二项把后验拉向标准正态先验，默认 `kl_weight` 即 $\beta=10$。这给出两个直接后果：短尾样本在重建项中权重较低，在 KL 项中仍占一整条样本；加宽潜变量时，KL 按维求和，逐维偏离保持不变就会放大总惩罚。

**手算一个尾段。** 取 $B=2,K=3,D=2$。第一条有三个有效位置，两维绝对误差之和依次为 $1,2,1$；第二条仅首位置有效，误差和为 2。重建项是 $(1+2+1+2)/(4\times2)=0.75$。[原项目的训练代码](https://github.com/tonyzhaozh/act/blob/main/policy.py#L28)把掩码相乘后对全部元素取平均，同样的误差得到 $6/12=0.5$。若两条样本所有 $\ell=0$，只有第一条的一个 $\mu=1$，本地 KL 为 $1/(2\times2)=0.25$，总损失为 $3.25$。即使给两边设置相同的 $\beta$，填充比例也会改变两项的相对强度。

## 到了评估模式，潜变量固定在什么位置

[分支条件](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L408)同时检查 `use_vae`、训练模式和目标动作。训练且启用 VAE 时缺少动作会触发断言。进入评估模式后，即使批次含有目标，主干也接收 $z=0$，即标准正态先验的均值。此时 `ACTPolicy.forward` 仍能对照标签计算 L1，返回字典中只有 `l1_loss`。训练总损失和评估 L1 应分列阅读。

这也解释了为什么降低 $\beta$ 可能让训练重建更准，执行却更差：后验可以把更多未来信息带进解码器，而线上固定输入零向量。非线性解码一般满足 $f(o,0)\ne\mathbb E_z f(o,z)$。固定零向量既节省采样，也意味着面对完全相同的观测，执行分支没有通过重采 $z$ 来尝试另一侧路径的机制。需要观察多个候选轨迹时，可对照 [[algorithms/imitation/diffusion|扩散策略的整段采样]]。

## 一百个查询怎样变成一条当前命令

[predict_action_chunk](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L129)返回完整的 $[B,K,D]$。取出当前命令的规则在 [select_action](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L104)，直接调用前者会绕过后者的执行状态。

- **系数为 `None`**：队列空时取前 $R$ 步，转成时间轴在前，随后每次弹出一条 $[B,D]$。队列有余量时，新图像不会改变已排好的动作。配置要求 $R\le K$，观测长度固定为 1。
- **系数为实数 $c$**：设 $R=1$，每帧预测完整的一段。对同一绝对时刻的多份预测做时间集成。`0.0` 会启用等权集成；若仍用默认 $R=100$，会在[配置构造时被拒绝](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L139)。

设当前时刻 $u$ 有 $n$ 份预测，按**生成时间从早到晚**记作 $p_0,\ldots,p_{n-1}$。最老一份对应最远的预测位置。输出和在线更新分别是

$$
w_i=e^{-ci},\quad W_n=\sum_{i=0}^{n-1}w_i,\quad
\bar p_n=\frac{\sum_{i=0}^{n-1}w_i p_i}{W_n},\qquad
\bar p_{n+1}=\frac{W_n\bar p_n+w_n p_n}{W_n+w_n}.
$$

所以**正系数偏向较早的预测**。例如取 $K=3$，在时刻 0、1、2 分别生成 `[1,2,3]`、`[4,5,6]`、`[7,8,9]`。时刻 2 的候选沿对角线取 `3,5,7`。若 $c=\ln 2$，权重为 $1,1/2,1/4$，结果为 $29/7\approx4.14$；$c=0$ 得 5；$c=-\ln2$ 得 $41/7\approx5.86$。拿最新一段的 `7,8,9` 做平均会混合三个不同的目标时刻。

[在线实现](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L229)保留尚未执行的各时刻均值和计数，把新段前 $K-1$ 项并入旧均值，末项新建一列，再消费首列。持久动作存储量为 $O(BKD)$。回合切换要调用 [reset](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L96)，否则上一回合的预测会进入下一回合；批中机器人顺序也须与这份状态一致。

## 设计一次能区分原因的消融

[RSS 论文第 VI 节、图 9](https://www.roboticsproceedings.org/rss19/p016.pdf#page=10)给出了两个值得分开复现的结果。关掉时间集成、为各个 $K$ 分别训练时，两个仿真任务各用脚本和人类示教，共四种设置，平均成功率从 $K=1$ 的 1% 提高到 $K=100$ 的 44%，继续增大后略降。另一组实验中，去掉 CVAE 对脚本数据影响很小，人类示教下两项仿真任务的汇总成功率却从 35.3% 降到 2%。前一组改变训练目标长度；只在部署时调 $R$ 可以另外隔离重规划频率的作用。

对“平移很稳，接触时却错过物体”，可在相同初始位置和相同扰动时刻做三轮比较：

1. 固定权重和 $K$，关闭集成，比较 $R=K$、短前缀和 $R=1$。记录物体位移到夹爪首次修正的控制周期数、单次前向耗时及接触成功率。若修正总落在队列耗尽后，优先处理执行间隔。
2. 固定 $R=1$，分别关闭集成、设 $c=0$、取相反符号的等幅系数。比较接触前动作二阶差分与扰动后的最大横向偏差。平稳度提高但偏差增大，说明旧预测在拖慢修正。闭合和张开若是离散命令，还要检查平均后的值经阈值处理会落在哪一侧。
3. 固定执行规则重新训练，比较 `use_vae=False` 与多个 $\beta$。分开记录训练重建、每维 KL、零潜变量评估误差及绕障方向。若只有使用后验时能分清左右，先检查观测里有没有指出目标方向的信息。单帧无法区分接近和远离时，可与 [[algorithms/imitation/vqbet|使用观测历史的 VQ-BeT]] 对照。

论文与演示见 [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware，RSS 2023](https://arxiv.org/abs/2304.13705) 和 [ALOHA 项目页](https://tonyzhaozh.github.io/aloha/)。项目页的演示采用 50 Hz、90 步动作段；本章开头把相同频率代入本地默认的 100 步，便于单独观察执行长度产生的延迟。
