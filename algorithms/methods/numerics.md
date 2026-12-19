# 从公式到一次实际计算：Praxis 的算子融合、路由和精度

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/methods/index|方法卷]] · [[algorithms/methods/kinematics|下一章：运动学]]

两套推理代码都写着“先归一化，再激活，最后做卷积”。换了实现后，视频隐变量只有很小的差异，某一层的专家选择却变了。要找到起点，应沿着浮点舍入、离散选择和缓存边界追踪。[[algorithms/world/praxis|Praxis-1]] 保留了多条可对照的实现，适合做这样的分析。

## 1. 把三次仿射变换折进同一层

设视频编码器最后一层卷积输出 $h=Wx+b$，这里将局部感受野摊平成向量。后续 $1\times1\times1$ 卷积的均值分支给出 $\mu=Ah+c$。再以逐通道均值 $m$ 和逆标准差矩阵 $D$ 得到 $z=D(\mu-m)$。展开：

$$
z=\underbrace{DAW}_{W'}x+\underbrace{D(Ab+c-m)}_{b'}.
$$

只要三段之间没有逐点非线性，常量就能在加载后合并。以标量为例，$h=2x+3,\mu=4h-1,z=(\mu-5)/2$，合并结果为 $4x+3$。漏掉第一层偏置会让每次输出都小 6。

[FusedEncoder 的构造](../../../lerobot/src/lerobot/policies/praxis/praxis_core/vae.py#L523)只截取 `conv_mu` 的均值部分，沿输出通道合并核和偏置。这样省去逐位置的后续投影和归一化。代码构造时使用与原路径对应的 bfloat16 自动混合精度，再把折叠权重存到目标精度。数学等式在实数上成立，实际两种路径中的中间值舍入位置不同。若原始权重更新，已经由分离张量计算好的 $W'$ 和 $b'$ 也需要随之重建。

## 2. 归一化与时间下采样分别合并了什么

### 通道归一化

对一个视频位置的 $C$ 个通道，[融合实现](../../../lerobot/src/lerobot/policies/praxis/praxis_core/kernels/vae_encoder_triton.py#L87)先以 float32 累加平方和，再读取各分块做

$$
u_c=\gamma_c\,\frac{\sqrt C\,x_c}{\max(\sqrt{\sum_j x_j^2},10^{-12})},
\qquad y_c=u_c\,\sigma(u_c).
$$

这对应按二范数设下界、乘 $\sqrt C$、乘学习到的缩放，再做 SiLU。将分母改成 $\sqrt{\sum_j x_j^2/C+\epsilon}$ 会改变极小向量的结果。取 $C=1,x=10^{-8},\gamma=1$，前式的 $u$ 为 1；若改用均方加 $10^{-6}$，得到的 $u$ 约为 $10^{-5}$。

时间卷积还需要过去的若干位置。[融合写入](../../../lerobot/src/lerobot/policies/praxis/praxis_core/vae.py#L458)给输出预留一段历史区域，有缓存就复制，无缓存就补零，然后把当前激活直接写到后半段。逻辑形状为 `[B,C,T,H,W]`，内存中同一位置的通道连续。形状、步长与历史区域大小共同决定写入位置。

### 时间折入通道

[平均下采样](../../../lerobot/src/lerobot/policies/praxis/praxis_core/kernels/vae_encoder_triton.py#L138)对每个时间点独立平均 $2\times2$ 空间窗口。时间倍率 $F=2$ 时，时间轴长度减半，通道数翻倍：

$$
y_{2c+j,t,h,w}=\frac14\sum_{a,b\in\{0,1\}}
x_{c,2t+j,2h+a,2w+b},\qquad j=0,1.
$$

若两帧的局部均值为 2 和 8，输出通道对为 `[2,8]`。这保留了运动方向；对时间一起平均为 5 会丢失先后关系。[调用方](../../../lerobot/src/lerobot/policies/praxis/praxis_core/vae.py#L622)检查空间倍率、分组大小、通道关系和时间整除性。两帧一组而时间长度为奇数时回到原算子。分析首帧路径时尤其要注意这个条件。

## 3. 广播怎样改变反向传播

调制层写成 $y_{bsc}=x_{bsc}\alpha_{bc}+\beta_{bc}$。同一样本中所有位置共享一套参数。若上游梯度为 $g$，有

$$
\frac{\partial L}{\partial x_{bsc}}=g_{bsc}\alpha_{bc},\quad
\frac{\partial L}{\partial\beta_{bc}}=\sum_s g_{bsc},\quad
\frac{\partial L}{\partial\alpha_{bc}}=\sum_s g_{bsc}x_{bsc}.
$$

设一个通道的输入为 `[2,3,5]`，上游梯度 `[1,2,-1]`，缩放为 4。输入梯度为 `[4,8,-4]`，平移梯度为 2，缩放梯度为 $2+6-5=3$。若每个位置独立调制，平移和缩放梯度保留时间轴，此时沿时间求和就错了。

[分派入口](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L154)在 `mixed` 模式、融合实现可用且张量满足设备、精度和三维形状要求时，区分同形输入与 `[B,1,C]` 广播。广播版本的[反向归约](../../../lerobot/src/lerobot/policies/praxis/praxis_core/kernels/layers_triton.py#L182)按每个 `(b,c)` 分组，以 float32 沿序列求和。融合乘加可能只舍入一次；分开的乘法与加法可能各舍入一次。两条路径都使用 float32 也可能有细小差异。

## 4. 混合专家：一个词元能同时出现在多行

设三个词元各选两个专家，选择结果按顺序为 `[(2,0),(1,2),(0,2)]`。按词元展开专家编号 `[2,0,1,2,0,2]`。[稳定排序与累计计数](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L543)得到：

```text
排序后原始行号      1  4 | 2 | 0  3  5
专家编号            0  0 | 1 | 2  2  2
输入词元编号        0  2 | 1 | 0  1  2
每组结束偏移        2      3   6
```

每组共享权重，可以分组做矩阵乘。第一层输出打包为两半 $g,u$，计算 $h=g\sigma(g)\odot u$，再经下降投影。恢复词元 0 时，应读取排序后第 3 和第 0 行，分别应用原来第一个和第二个门权。若只对专家排序却保留门权原顺序，即使每个专家算对了，最终输出仍错。

设 $v=\partial L/\partial h$，门控单元的梯度为

$$
\frac{\partial L}{\partial g}=v\odot u\odot
\big[\sigma(g)+g\sigma(g)(1-\sigma(g))\big],\qquad
\frac{\partial L}{\partial u}=v\odot g\sigma(g).
$$

[打包前向](../../../lerobot/src/lerobot/policies/praxis/praxis_core/kernels/layers_triton.py#L65)将门激活转为另一半的精度后再相乘。[分块路由专家的反向](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L595)重新计算第一次分组矩阵乘，调用[融合梯度](../../../lerobot/src/lerobot/policies/praxis/praxis_core/kernels/layers_triton.py#L212)用 float32 完成乘积。这样少保存前向激活，反向增加重算。路由器自己的[权重梯度](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L481)在 float32 中逐块累加，专家权重梯度则[按权重精度跨块累加](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L641)。

还有两处有意保留的数值选择。[回收专家输出](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L560)按槽号模 4 分到四组，再按顺序相加。[行置换的反向](../../../lerobot/src/lerobot/policies/praxis/praxis_core/layers.py#L517)使用逆置换收集梯度，保留带符号零。前者可能改变普通数值，后者主要影响逐位复现。

## 5. 从检查点到动作差异

若第 $k$ 与第 $k+1$ 个候选路由分数只差 $\delta$，且每个分数的扰动不超过 $\epsilon$，当 $\delta>2\epsilon$ 时这条边界上的先后关系有保证。若 $\delta$ 很小，极少量舍入就可能替换一个专家。换入的专家可以有完全不同的输出。这解释了为什么比较两套推理结果时要保留专家编号。

[Praxis 专用检查点工具](../../../lerobot/src/lerobot/policies/praxis/praxis_core/checkpoint.py#L814)允许部分名字按模式保存为 float32。按前缀读取时，先选需要的分片，再核对实际打开的分片和索引列出的完整键集。[严格装载](../../../lerobot/src/lerobot/policies/praxis/praxis_core/checkpoint.py#L878)同时检查名字和形状。复制到已有张量时还检查精度，以免丢失路由偏置的精度；[专用模型装载路径](../../../lerobot/src/lerobot/policies/praxis/praxis_core/model.py#L184)使用 `assign=True`，采用载入张量的精度和设备。

另一种更大的差异来自机体适配。[初始化单臂头的示例](../../../lerobot/examples/praxis/init_heads.py#L122)把基础配置变为双视角画布、法兰位姿和具体动作宽度。[机体配置](../../../lerobot/src/lerobot/policies/praxis/praxis_core/rig.py#L88)要求每个视角的高宽都是 32 的正整数倍。若没有现成的头，[初始化函数](../../../lerobot/src/lerobot/policies/praxis/praxis_core/rig.py#L140)为两个输入层和一个输出层生成六个张量。输出权重采用小标准差，偏置为零。比较权重前先检查这六个张量和归一化配置，可以避免把重新初始化造成的差异归到计算精度上。

建议按顺序比较同一输入的统计量、首帧隐表示、路由分数与入选编号、逐步动作速度、还原后的物理命令。若首个差异出现在采样初值，先对齐噪声；若只在切块后出现，查看历史缓存和下采样分组。继续读 [[algorithms/methods/optimization|低精度更新]] 与 [[architecture/checkpoints|检查点生命周期]]。
