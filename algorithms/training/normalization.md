# 归一化：统计量估计、动作尺度与图像增强

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|数据、优化与微调卷]] · [[algorithms/training/imaging|下一章：视觉输入]]

机器人状态、动作与相机像素的单位和取值范围各异，归一化利用各维或各通道的统计量将它们映射到模型坐标。归一化的尺度在训练和部署时应保持一致，图像增强则只在训练时随机改变画面的外观或几何关系。LeRobot 0.7.2 通过 `compute_episode_stats` 计算回合统计量，由策略处理器完成归一化与反归一化，两种图像增强后端共用 `BatchedImageTransforms`。

## 1. 统计样本与计数单位

### 1.1 特征维度与样本轴

估计一项特征的分布时，先把数据整理成每行一个样本的矩阵。对关节状态，每行对应一帧，每列对应一个关节；对相机图像，每行对应一个采样像素，每列对应一个通道。各列分别计算均值和方差，共享同一个样本计数。矩阵的行数由采样方式决定，与训练时的批大小无关（[compute_stats.py#L400](../../../lerobot/src/lerobot/datasets/compute_stats.py#L400)）。

回合写入器先等待图像保存完毕，再按编码方式分别计算统计量，跳过 `string` 和 `language` 字段。设回合有 $L$ 帧，向量维度为 $D$，图像通道数为 $C$。记当前计数单位下的样本总数为 $N$。下表中图像采样以帧为单位，`h,w` 表示降采样后的高和宽（[dataset_writer.py#L308](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L308)，[compute_stats.py#L538](../../../lerobot/src/lerobot/datasets/compute_stats.py#L538)）。

| 特征与输入形状 | 参与估计的矩阵 | 保存的均值形状 | 元数据中的 `count` |
|---|---|---|---|
| 标量序列 `[L]` | `[L,1]` | `[1]` | 行数 $L$ |
| 关节向量 `[L,D]` | `[L,D]` | `[D]` | 行数 $L$ |
| 从路径抽取的图像或视频帧 `[N,C,h,w]` | `[Nhw,C]` | `[C,1,1]` | 原始路径数 $L$ |
| $K$ 个完整相对动作窗口，每个含 $H_a$ 步 `[K,H_a,D]` | `[K×H_a,D]` | `[D]` | 窗口数乘以块长 $KH_a$ |

例如，两个关节连续三帧的读数依次为 `[0,10]`、`[2,10]`、`[4,16]`，逐列计算得到均值 `[2,12]`、总体方差 `[8/3,8]`，计数为 `[3]`。若按相对动作窗口统计，同一帧的目标可能出现在多个窗口中。由于各窗口的起点状态不同，同一目标在这些窗口中对应的相对位移也可能不同（[compute_stats.py#L689](../../../lerobot/src/lerobot/datasets/compute_stats.py#L689)）。

### 1.2 图像抽帧与空间降采样

从图像路径估计通道统计量时，时间采样决定哪些帧参与计算，空间降采样决定每帧保留哪些像素。默认情况下，长度不超过 100 帧的回合保留全部帧。对更长的回合，抽帧数至少为 100，至多为 10,000，具体由回合长度 $L$ 决定（[compute_stats.py#L219](../../../lerobot/src/lerobot/datasets/compute_stats.py#L219)）：

$$
N=\max\big(\min(L,100),\ \min(\lfloor L^{0.75}\rfloor,10000)\big).
$$

在首尾帧之间等距取点并四舍五入，即得到采样帧的索引。设原图的高、宽为 $H,W$。若长边小于 300 像素，则保留原图；否则沿高、宽两个方向以相同步长 $\lfloor\max(H,W)/150\rfloor$ 采样。写入元数据时，RGB 图像的通道统计值除以 255，带深度标记的特征保留原单位，`count` 则取抽帧前的路径总数（[compute_stats.py#L561](../../../lerobot/src/lerobot/datasets/compute_stats.py#L561)）。

以 1,000 帧、分辨率为 `480×640` 的回合为例，按路径抽样得到 177 帧，空间步长为 4，每帧保留 `120×160` 个像素。流式编码则对收到的每一帧做空间降采样，以 `[hw,C]` 矩阵更新累加器，至少编码两帧才返回统计量。若全部 1,000 帧都参与编码，两种方式的计数如下（[video_utils.py#L896](../../../lerobot/src/lerobot/datasets/video_utils.py#L896)，[dataset_writer.py#L328](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L328)）：

| 统计方式 | 每通道参与估计的像素数 | 写入的 `count` | 计数单位 |
|---|---:|---:|---|
| 按路径抽帧 | $177\times120\times160=3\,398\,400$ | 1,000 | 原始帧 |
| 流式编码 | $1000\times120\times160=19\,200\,000$ | 19,200,000 | 降采样后的像素 |

> [!WARNING] 跨来源合并时的权重偏差
> 写入器保留流式编码器返回的像素计数。若直接按 `count` 加权合并表中两个等长回合，流式编码回合的权重将是按路径抽帧回合的 19,200 倍。比较或合并不同来源的相机分布前，应先统一计数单位，再考虑抽帧对分布估计的影响。

## 2. 在线估计与跨回合合并

### 2.1 均值与总体方差

逐批计算均值和方差时，只需保留已处理的行数、逐列均值 $\mu$ 和平方均值 $u$。在线累加器将末轴以外的各轴展平，以双精度更新一阶矩和二阶原点矩。设已有 $n$ 行，新批次有 $m$ 行，均值为 $\bar x$、平方均值为 $\overline{x^2}$，则两项更新都以新增行数占比为权重（`RunningQuantileStats.update`，见 [compute_stats.py#L58](../../../lerobot/src/lerobot/datasets/compute_stats.py#L58)）：

$$
\mu'=\mu+\frac{m}{n+m}(\bar x-\mu),\qquad
u'=u+\frac{m}{n+m}(\overline{x^2}-u).
$$

> [!NOTE] 原点二阶矩的双精度要求与总体方差口径
> 均值远大于波动时，$u'-{\mu'}^2$ 易因有效数字抵消失真：例如 `[10000, 10001, 10002]` 的真实总体方差为 $2/3$，三项在 `float32` 下精确可表示，但 `float32` 算出的 $u-\mu^2$ 直接抵消为 0，故累加器须以双精度维护原点矩。此外，这里采用总体方差（`ddof=0`），与 PyTorch 默认 `unbiased=True` 相差 $N/(N-1)$ 倍。

总体方差等于平方均值减去均值的平方。为消除浮点舍入产生的微小负值，计算标准差时取 $\sigma=\sqrt{\max(0,u'-{\mu'}^2)}$。以第 1 节的第一个关节为例，先输入 `[0,2]`，得到 $\mu=1,u=2$；再输入 `[4]`，得到 $\mu'=2,u'=20/3$，总体方差仍为 $8/3$（[compute_stats.py#L116](../../../lerobot/src/lerobot/datasets/compute_stats.py#L116)）。

> [!NOTE] 单行特征的统计量
> 直接调用累加器的 `get_statistics` 至少需要两行数据。若特征重排后只有一行，上层的 `get_feature_stats` 会直接计算基础统计量。此时每列的总体方差为零，所有分位数均取该列唯一的观测值，即该列均值（[compute_stats.py#L489](../../../lerobot/src/lerobot/datasets/compute_stats.py#L489)）。

### 2.2 直方图分位数估计

均值和方差相同的两组数据可以有不同的尾部分布。为估计分位数，累加器为每一维单独维护直方图，默认划分为 5,000 个区间，记录 `q01`、`q10`、`q50`、`q90` 和 `q99`。当新观测扩大取值范围时，每个旧区间的计数整体移入其中心所在的新区间，因此区间划分和范围扩展的先后顺序都会影响估计（[compute_stats.py#L31](../../../lerobot/src/lerobot/datasets/compute_stats.py#L31)、[#L148](../../../lerobot/src/lerobot/datasets/compute_stats.py#L148)）。

分位数估计以直方图的样本总数 $N$ 为基数，图像在这里按像素计数。给定分位比例 $q$，先找到累计计数首次达到 $qN$ 的区间，再按目标计数在区间内的相对位置做线性插值。例如，区间边界为 `[0,1,2,3]`、计数为 `[2,6,2]` 时，中位数的目标计数为 5。第二区间之前已有 2 个样本，区间内的比例为 $(5-2)/6=0.5$，故中位数估计为 1.5。

> [!NOTE] 首区间的取值规则
> 若目标计数落在第一个区间，估计器直接返回该区间的左端点。上例共有 10 个样本，`q10` 的目标计数为 1，落在含有 2 个样本的首区间，因此估计值为 0。这个特例会影响以低分位数作为归一化下界的特征（[compute_stats.py#L196](../../../lerobot/src/lerobot/datasets/compute_stats.py#L196)）。

### 2.3 回合内波动与回合间差异

写入新回合的元数据时，已有统计量与新回合的统计量按特征合并。合并函数 `aggregate_stats` 对特征键取并集，每个键只汇总含有该特征的来源。设第 $i$ 个来源在某列上的计数、均值和总体方差分别为 $n_i,\mu_i,\sigma_i^2$，则合并结果为（[dataset_metadata.py#L709](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L709)，[compute_stats.py#L654](../../../lerobot/src/lerobot/datasets/compute_stats.py#L654)、[#L607](../../../lerobot/src/lerobot/datasets/compute_stats.py#L607)）：

$$
N=\sum_i n_i,\qquad
\mu=\frac{\sum_i n_i\mu_i}{N},\qquad
\sigma^2=\frac{\sum_i n_i\left(\sigma_i^2+(\mu_i-\mu)^2\right)}{N}.
$$

方差公式中，$\sigma_i^2$ 衡量回合内的波动，$(\mu_i-\mu)^2$ 衡量该回合均值相对总体均值的偏离。设回合甲的观测为 `[0,2]`，回合乙为 `[10,10,10]`，两者的均值分别为 1 和 10，总体方差分别为 1 和 0。合并后均值为 $(2+30)/5=6.4$，方差为

$$
\frac{2(1+5.4^2)+3(0+3.6^2)}{5}=19.84.
$$

若仅按帧数加权平均两个回合内部的方差，结果为 0.4，遗漏了两个回合均值相差 9 所产生的波动。对完整采样且计数单位一致的普通向量，合并公式与拼接所有行后直接计算的结果一致。对图像而言，回合内的估计还受抽帧和空间降采样影响，跨回合的权重则由写入的计数单位决定。

### 2.4 回合分位数与全局分位数

各回合的计数与同名分位数不足以唯一确定全部样本的分位数。对同一特征，合并函数 `aggregate_feature_stats` 只保留各来源共有的分位数键。第 50 百分位及以下的分位数逐维取最小值，高于第 50 百分位的则逐维取最大值。因此，少数回合就可能决定整个数据集的归一化区间（[compute_stats.py#L635](../../../lerobot/src/lerobot/datasets/compute_stats.py#L635)）。

> [!WARNING] 合并后的 `q50` 可能偏离全局中位数
> 设一个回合的观测全为 0，另一个回合的观测全为 10，且后一个回合的帧数更多。忽略直方图的微小误差，合并规则将 `q50` 归入逐维取最小值的一组，所得结果为 0。若将两组原始样本合并，超过一半的观测为 10，全局中位数为 10（[test_compute_stats.py#L764](../../../lerobot/tests/datasets/test_compute_stats.py#L764)）。

若目标是估计全体样本的分位数，可让每个特征跨回合共用一个累加器，直接汇总样本。补充分位数的脚本会检查已有统计量和 `overwrite` 设置，默认对图像抽帧，设 `use_sampling=False` 可使用全部帧。图像直方图按像素累计，保存统计量时再将 `count` 设为帧数（[augment_dataset_quantile_stats.py#L173](../../../lerobot/src/lerobot/scripts/augment_dataset_quantile_stats.py#L173)）。

> [!NOTE] 跨回合极值合并如何削弱分位数抗离群能力
> `QUANTILES` 本意是抑制离群轨迹影响，但 `aggregate_feature_stats` 跨回合对 `q01` 取最小、对 `q99` 取最大，使区间随回合数单调扩张。例如 999 个正常回合在 $[-1,1]$ 均匀分布、1 个等长异常回合恒为 9 时，全体真实 `q99` 约为 $0.98$（宽约 $1.96$），合并 `q99` 却跳至 9（宽约 $9.98$），正常动作的均方误差权重缩小约 26 倍。

## 3. 归一化变换与动作尺度

### 3.1 变换模式与统计量

**特征类型决定变换公式，完整键名决定公式中的参数。** 例如，两台相机同属视觉特征，都可采用 `MEAN_STD`，同时按各自的键名读取不同的通道均值和标准差。观测侧遍历已声明的特征，处理范围还可通过 `normalize_observation_keys` 限定；动作侧则固定使用键名 `action` 和类型 `FeatureType.ACTION`（[normalize_processor.py#L280](../../../lerobot/src/lerobot/processor/normalize_processor.py#L280)）。

正向变换将原值 $x$ 映射为模型坐标 $z$，反向变换将预测值还原为原坐标下的 $\hat x$。预处理中的 `NormalizerProcessorStep` 与后处理中的 `UnnormalizerProcessorStep` 共用同一套公式，后者通过 `inverse=True` 选择反向变换（[normalize_processor.py#L472](../../../lerobot/src/lerobot/processor/normalize_processor.py#L472)、[#L536](../../../lerobot/src/lerobot/processor/normalize_processor.py#L536)）。

均值-标准差归一化以均值为原点，以标准差为尺度。三种区间归一化的差别在于下界 $l$ 和上界 $h$ 的选取方式。通常以区间宽度 $d=h-l$ 为分母，将两个端点分别映射到 $-1$ 和 $1$。若 $h=l$，则以 $d=\epsilon$ 代替零分母，默认 $\epsilon=10^{-8}$（[normalize_processor.py#L332](../../../lerobot/src/lerobot/processor/normalize_processor.py#L332)）。

| 模式 | 参数 | 正向 $z$ | 反向 $\hat x$ |
|---|---|---|---|
| `IDENTITY` | 无 | $x$ | $z$ |
| `MEAN_STD` | `mean,std` | $(x-\mu)/(\sigma+\epsilon)$ | $z\sigma+\mu$ |
| `MIN_MAX` | `min,max` | $2(x-l)/d-1$ | $(z+1)d/2+l$ |
| `QUANTILES` | `q01,q99` | $2(x-l)/d-1$ | $(z+1)d/2+l$ |
| `QUANTILE10` | `q10,q90` | $2(x-l)/d-1$ | $(z+1)d/2+l$ |

以某关节的预测值 $z=0.5$ 为例，若训练时的均值为 10、标准差为 4，反归一化得到 $0.5\times4+10=12$。若采用上下界为 `[0,100]` 的区间变换，同一预测值对应 $(0.5+1)\times100/2=75$。这两个结果都沿用训练标签的坐标系；若标签表示相对位移，还需加回预测时的关节读数，才能得到绝对目标。

> [!NOTE] 常数列与近乎恒定的关节
> 当 `q01=q99=x=0.5` 且计算精度足以表示 $\epsilon$ 时，区间公式的分子为零，减去 1 后得到 $-1$。现有用例检查结果的有限性，具体取值由公式决定。对 `MEAN_STD` 的常数列，$x=\mu$ 时正向结果为 0，反向变换因 $\sigma=0$ 总是返回均值（[test_normalize_processor.py#L264](../../../lerobot/tests/processor/test_normalize_processor.py#L264)）。
>
> `MEAN_STD` 仅在正向分母中加入 $\epsilon$，因此往返变换后数值向均值收缩，偏差为 $\hat x-x=-(x-\mu)\epsilon/(\sigma+\epsilon)$。若关节近乎静止，很小的标准差会放大模型坐标中的测量噪声。处理器将统计量转换为输入张量的数据类型，排查极小分母时还应核对实际计算精度。

### 3.2 动作误差的相对权重

归一化同时改变了各动作维度在损失中的相对权重。对宽度为 $d$ 的区间，变换的斜率为 $2/d$，物理坐标中的误差 $\Delta x$ 在模型坐标中变为 $2\Delta x/d$。若在模型坐标中计算均方误差，该维在求平均前的贡献为 $4\Delta x^2/d^2$。例如，两列的区间宽度分别为 2 和 10 时，相同的物理误差在第一列产生的平方误差是第二列的 25 倍。

> [!NOTE] 归一化损失不可跨模式或跨统计量直接比较
> `MEAN_STD` 按标准差缩放各维误差，均方误差权重正比于 $1/\sigma^2$；区间模式则正比于 $4/d^2$。对均匀分布在 $[0,10]$ 的数据，单位物理误差在 `MEAN_STD` 下的平方误差（$12/100$）恰好是 `MIN_MAX`（$4/100$）的 3 倍。切换归一化模式或更换统计量后，归一化空间中的损失不可直接横向比较，应先反归一化到物理坐标再评估。

极端观测会扩大 `MIN_MAX` 的区间，使中间区域的同一物理差值在模型坐标中占据更小的范围。改用分位数作为端点可提高中间区域的分辨率，代价是尾部目标可能落在 $[-1,1]$ 之外。下表列出三种策略的默认动作归一化方式；复现检查点时，应以保存的处理器配置和统计张量为准。

| 策略 | 默认动作归一化 | 决定尺度的统计量 |
|---|---|---|
| ACT | `MEAN_STD` | 均值与标准差（[configuration_act.py#L88](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L88)） |
| VQ-BeT | `MIN_MAX` | 最小值与最大值（[configuration_vqbet.py#L88](../../../lerobot/src/lerobot/policies/vqbet/configuration_vqbet.py#L88)） |
| π0.5 | `QUANTILES` | 第 1 与第 99 百分位数（[configuration_pi05.py#L95](../../../lerobot/src/lerobot/policies/pi05/configuration_pi05.py#L95)） |

> [!WARNING] 分位数区间与关节限位
> 区间变换在端点之外仍按同一直线外推。例如，`q01=2,q99=10,x=12` 时得到 `z=1.5`，反归一化可恢复原值 12。若模型将输出另行截断到 1，反归一化只能得到 10。分位数描述示范动作的分布，关节限位应在物理坐标下单独处理。

### 3.3 关节坐标变换与相对动作统计

若关节坐标按固定比例 $c$ 和偏移量 $b$ 变换为 $y=cx+b$，则均值变为 $c\mu+b$，标准差变为 $|c|\sigma$。当 $c<0$ 时，数值顺序颠倒，须交换上下端点。例如，`q01=2,q99=10` 经 $y=-2x+5$ 变换后，新端点依次为 `-15,1`。相应地，`transform_stats` 查找对称百分位并保留 `count`（[joint_affine_processor.py#L121](../../../lerobot/src/lerobot/processor/joint_affine_processor.py#L121)）。

相对动作 $y=a-s$ 的参考状态 $s$ 随窗口起点而变。差值的方差还包含目标动作 $a$ 与参考状态之间的协方差，仅凭两者各自的均值和方差无法恢复。因此，应先在每个完整窗口中对指定关节的各步目标减去同一起点状态，再按第 1 节的方式展开并估计分布。窗口长度对估计结果的影响见 [[algorithms/training/actions|相对动作统计]]。

> [!NOTE] 数值特征的重算范围
> 启用相对动作后，重算入口单独处理动作窗口，其余数值列按文件和回合分别统计后合并。LeRobot 0.7.2 的读取循环会筛除图像与视频列，最后将这些特征已有的统计量合回结果。因此，重算关节统计量时，相机统计量仍反映原来的图像分布（[dataset_tools.py#L1833](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1833)、[#L1856](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1856)）。

## 4. 图像增强与视觉归一化

### 4.1 训练集与留出集的处理顺序

图像增强改变训练样本的外观或几何关系，像素缩放统一数值单位，策略和模型再按各自的输入要求变换图像。在 [[architecture/training/training|训练循环]] 中，随机增强默认关闭，开启后可选择在读取单个样本时执行，或在拼批后执行。留出集始终跳过随机增强，与训练集共用后续预处理（[transforms.py#L1453](../../../lerobot/src/lerobot/transforms/transforms.py#L1453)，[lerobot_train.py#L903](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L903)）。

```mermaid
flowchart TD
    R["读取并解码相机帧"] -->|训练：dataloader| D["逐样本增强"]
    R -->|训练：gpu| G["拼批后增强"]
    R -->|留出集或关闭增强的训练集| B["拼批"]
    D --> B
    B --> F["仅将 uint8 相机图像转为 float32 并除以 255"]
    G --> F
    F --> N["批次键重命名 → 策略预处理"]
    N --> P["模型内部的图像变换"]
```

两种增强后端都跳过物理深度图。记批大小为 $B$，一个样本的历史帧数为 $T$。默认的 `dataloader` 后端在拼批前逐相机处理单帧或一段历史，`gpu` 后端则在策略设备上处理同一相机的整批样本。两者均在批次键重命名之前执行，因此可以按数据集中的原始相机键选取图像。

| 后端 | 启用位置 | 输入与处理方式 |
|---|---|---|
| `dataloader`（默认） | 数据集工厂为训练集配置 `ImageTransforms`，为留出集传入 `None`（[factory.py#L271](../../../lerobot/src/lerobot/datasets/factory.py#L271)） | 逐相机读取 `[C,H,W]` 或 `[T,C,H,W]`，临时增加批次轴后调用批量实现（[video_utils.py#L107](../../../lerobot/src/lerobot/datasets/video_utils.py#L107)，[transforms.py#L1688](../../../lerobot/src/lerobot/transforms/transforms.py#L1688)） |
| `gpu` | 训练循环直接调用 `image_augmentation.observation(batch)`（[lerobot_train.py#L852](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L852)） | 在已拼批的数据中选取非深度相机，按样本独立抽取变换参数 |

> [!NOTE] 增强后端的互斥条件与随机种子
> `gpu` 后端的增强步骤独立于保存的策略流水线。若数据集已配置读取阶段的增强，`_make_image_augmentation` 会在创建批量增强步骤时报错，以免同一图像重复增强。指定随机种子时，各进程以 `seed + process_index` 初始化独立的随机序列（[lerobot_train.py#L138](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L138)）。

公共预处理只将仍为 `uint8` 的相机图像转成 `float32` 并除以 255，随后重命名批次键。若上游已经将 RGB 图像转为浮点数，就应同时将像素缩放到 `[0,1]`。策略执行通道归一化时，会将扁平的视觉统计量重排为 `[C,1,1]`，沿时间、高度和宽度广播（[lerobot_train.py#L157](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L157)，[normalize_processor.py#L140](../../../lerobot/src/lerobot/processor/normalize_processor.py#L140)）。

数据集默认启用 ImageNet 统计量，数据集工厂据此覆盖非深度相机的 `mean` 和 `std`。这些值是否参与计算由策略的视觉归一化模式决定。ACT 默认采用 `MEAN_STD`；π0 的视觉预处理采用 `IDENTITY`，随后在模型内部将像素映射到 $[-1,1]$（[default.py#L55](../../../lerobot/src/lerobot/configs/default.py#L55)，[factory.py#L219](../../../lerobot/src/lerobot/datasets/factory.py#L219)，[configuration_pi0.py#L73](../../../lerobot/src/lerobot/policies/pi0/configuration_pi0.py#L73)，[modeling_pi0.py#L1035](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1035)）。

> [!NOTE] 图像增强、数据类型缩放与通道统计量的耦合
> 公共预处理仅对 `uint8` 图像执行除以 255；若上游提前将 `[0,255]` 像素转为 `float32` 却未缩放到 `[0,1]`，后续通道归一化与模型内部映射会在无报错情况下接收放大 255 倍的输入。此外，色彩与亮度增强发生在归一化之前且沿用未增强数据的固定统计量，这是为保证无增强验证与部署共享同一仿射像素尺度，而非统计失配。

### 4.2 随机变换的选取与参数共享

两种后端都通过 `BatchedImageTransforms` 按样本独立选择变换。设权重为正的候选数为 $n_+$，每个样本允许的变换数上限为 $k$，则从这些候选中按权重无放回抽取 $\min(n_+,k)$ 个。开启增强并沿用其余默认设置时，六个等权候选中有三个入选，每个候选的入选概率均为 $3/6$，即使权重为 1 也可能落选（[transforms.py#L1594](../../../lerobot/src/lerobot/transforms/transforms.py#L1594)、[#L1287](../../../lerobot/src/lerobot/transforms/transforms.py#L1287)）。

| 配置项 | 默认值 | 作用 |
|---|---|---|
| `enable` | `False` | 控制训练集是否启用随机增强 |
| `backend` | `dataloader` | 选择拼批前或拼批后执行 |
| `max_num_transforms` | `3` | 每个样本选取的变换数上限 $k$ |
| `random_order` | `False` | 默认按配置顺序执行，设为 `True` 时按抽取顺序执行 |
| `gpu_chunk_size` | `32` | 限制 `gpu` 后端每次处理的样本数 |

对形状为 `[B,T,C,H,W]` 的图像序列，同一样本的历史帧共享一组参数。例如，两帧图像共用同一仿射网格，可避免逐帧随机平移引入虚假的相对运动。不同相机键则分别调用增强步骤，独立抽取参数。若任务依赖精确的多视角像素对应，独立的几何变换会改变这种对应关系（[image_augmentation_processor.py#L108](../../../lerobot/src/lerobot/processor/image_augmentation_processor.py#L108)，[test_batched_image_transforms.py#L223](../../../lerobot/tests/datasets/test_batched_image_transforms.py#L223)）。

> [!NOTE] 分块执行与参数抽样
> 增强在 `[0,1]` 范围内以 `float32` 计算。`apply_to_frames` 先为整批抽取参数，再按 `gpu_chunk_size` 同步切分图像和参数。固定输入批次与随机数生成器状态时，分块只改变中间张量的大小，抽样结果保持一致。若输入为 `uint8`，输出还需乘以 255、取整并截断至合法范围（[transforms.py#L496](../../../lerobot/src/lerobot/transforms/transforms.py#L496)，[test_batched_image_transforms.py#L374](../../../lerobot/tests/datasets/test_batched_image_transforms.py#L374)）。

### 4.3 历史帧的仿射变换

仿射变换采用逆向采样：对每个输出像素，先计算它在输入图像中的采样坐标。以 `RandomAffine` 为例，每个样本对应一个 `[H,W,2]` 网格。若图像宽度为 4，以图像中心为原点，四个像素中心的横坐标依次为 `-1.5,-0.5,0.5,1.5`。取单位变换时，各坐标除以半宽 2，得到 `-0.75,-0.25,0.25,0.75`（[transforms.py#L410](../../../lerobot/src/lerobot/transforms/transforms.py#L410)）。

> [!NOTE] 几何增强不改变动作标签带来的手眼耦合约束
> 分类任务中平移、旋转不改变类别标签，但机器人的 `RandomAffine` 仅变换相机像素，不会同步修改关节状态或目标动作。若平移或旋转幅度过大，画面中偏移的目标仍配对原动作标签，会破坏手眼对应与多视角几何关系。因此，控制任务的几何增强通常仅取小幅扰动以模拟外参抖动，也不能在未同步镜像左右动作时启用水平翻转。

同一段历史只需生成一张网格。批量采样时，时间轴与通道轴临时合并，所有帧和通道按同一组坐标取值。若指定了边界填充值，还需在输入中拼接一个全 1 通道，与图像一起采样。该通道在边缘的取值可用于确定填充区域和填充权重，最后再恢复原有的时间轴与通道轴（[transforms.py#L443](../../../lerobot/src/lerobot/transforms/transforms.py#L443)）。

| 步骤 | 张量形状 | 操作 |
|---|---|---|
| 建立网格 | `[B,H,W,2]` | `affine_grid_batched` 为每个输出像素计算两个输入坐标 |
| 合并时间轴与通道轴 | `[B,T,C,H,W]` → `[B,T×C,H,W]` | `warp_batched` 将同一段历史的各帧视为不同通道 |
| 边界填充（可选） | `[B,T×C+1,H,W]` | 拼接全 1 通道，采样后分离出边界掩码 |
| 恢复形状 | `[B,T,C,H,W]` | 按原顺序恢复各帧及其通道 |

> [!WARNING] 变换算子的设备与尺寸限制
> 变换工厂优先选用批量实现。缺少批量实现的算子可由 `PerSampleTransform` 逐样本调用，例如 JPEG 压缩会将图像送至 CPU 编解码。选择 `gpu` 后端时，这类算子仍会产生设备间的数据传输（[transforms.py#L1539](../../../lerobot/src/lerobot/transforms/transforms.py#L1539)、[#L66](../../../lerobot/src/lerobot/transforms/transforms.py#L66)）。
>
> 批量执行时，每个候选变换先作用于整批图像，再按样本掩码保留选中的结果，因此输出形状必须与输入一致。未编译的单样本分支只执行选中的变换，允许改变图像尺寸；后续拼批时，同一相机键下各样本的最终尺寸仍须一致（[transforms.py#L1322](../../../lerobot/src/lerobot/transforms/transforms.py#L1322)）。

## 5. 统计量替换与偏差诊断

### 5.1 动作尺度与参考状态

替换归一化统计量时，先核对特征键及其对应的变换模式。`hotswap_stats` 深复制传入的单条流水线，替换其中归一化与反归一化步骤的整份统计字典，再按原设备和数据类型重建张量。因此，调用者应提供完整的特征统计量，并确保图像统计量的形状可以广播到对应的输入（[normalize_processor.py#L581](../../../lerobot/src/lerobot/processor/normalize_processor.py#L581)）。

> [!WARNING] 缺少整个特征键与缺少键内参数
> 未配置变换的特征类型默认使用 `IDENTITY`，缺少整个特征统计键时也原样返回输入。若只传入新相机的统计量，副本中的 `action` 统计量随之丢失，动作将跳过变换。相机改名后若统计字典仍沿用旧键，训练也可能在图像尺度改变后继续运行。若 `QUANTILES` 已找到特征键，却只读到 `q01` 而缺少 `q99`，则抛出 `ValueError`（[test_normalize_processor.py#L294](../../../lerobot/tests/processor/test_normalize_processor.py#L294)）。

相对动作还依赖预处理器缓存的参考状态。后处理器通过引用读取该状态，分别复制两条流水线可能使后处理器读到另一份缓存。成对加载时，可分别传入归一化和反归一化步骤的覆盖配置，由工厂重新建立引用。验证时，先对同一条物理动作做正反变换，再保持绝对目标不变并更换参考状态。若只有更换状态后还原的目标发生偏移，应检查缓存是否同步更新（[factory.py#L241](../../../lerobot/src/lerobot/processor/factory.py#L241)）。

> [!NOTE] 前后处理器反变换一致性的两个前提
> 预处理与后处理是两条独立流水线，仅对单边调用 `hotswap_stats` 会使两端动作统计量脱节。即使模型在模型坐标下零误差，若前端用 $(\mu_{\mathrm{new}},\sigma_{\mathrm{new}})$ 归一化而后端沿用 $(\mu_{\mathrm{old}},\sigma_{\mathrm{old}})$ 还原，输出仍带偏移 $\hat x=\frac{\sigma_{\mathrm{old}}}{\sigma_{\mathrm{new}}}(x-\mu_{\mathrm{new}})+\mu_{\mathrm{old}}$。相对动作还须保证两端共享同一参考状态缓存引用。

### 5.2 训练与部署中的像素尺度

以原值为 100 的红通道像素为例，设训练时只施加一次亮度变换，因子为 1.2，写回的像素值为 120；留出集则保留原值 100。公共预处理将两者分别除以 255，此后 ACT 使用 ImageNet 红通道均值 0.485 和标准差 0.229，π0 则在模型内部做线性范围变换（[transforms.py#L263](../../../lerobot/src/lerobot/transforms/transforms.py#L263)，[constants.py#L122](../../../lerobot/src/lerobot/utils/constants.py#L122)）。

| 策略与数据来源 | 增强后或原始像素 | 公共预处理后 | 模型输入值 |
|---|---:|---|---|
| ACT 训练集 | 120 | $120/255\approx0.47059$ | $(0.47059-0.485)/0.229\approx-0.063$ |
| ACT 留出集 | 100 | $100/255\approx0.39216$ | 约为 $-0.405$ |
| π0 训练集 | 120 | $120/255\approx0.47059$ | $2\times0.47059-1=-0.05882$ |

排查训练与部署之间的颜色偏差时，可固定同一帧图像，依次比较增强后的像素值、公共预处理后的浮点值和模型输入值。若差异在除以 255 时出现，应检查上游是否已转换数据类型和数值范围；若前两项一致而模型输入不同，则应按 [[architecture/core/processors|处理器恢复规则]] 核对实际加载的相机统计量、视觉归一化模式和模型内部的范围变换。
