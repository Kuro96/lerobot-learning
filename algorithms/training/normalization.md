# 统计量、归一化与图像增强
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|方法卷]] · [[algorithms/training/imaging|下一章：视觉输入]]

模型为某个关节输出 `0.5`。若训练用了均值 10、标准差 4，反变换后是 12；若训练用 `[0,100]` 作为上下界，结果是 75。若这列学的是相对动作，还要加回预测时的关节读数。解释一个输出至少需要知道三件事：统计样本来自哪里、这一列用了哪种变换、反变换后的量属于哪个坐标系。

## 从一段回合算起

[写入回合](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L308)时，写入器先等图像落盘，再分支计算统计量。[`compute_episode_stats`](../../../lerobot/src/lerobot/datasets/compute_stats.py#L538) 跳过 `string` 和 `language`。普通向量按列统计，图像和视频按通道处理。这里的样本轴与模型批次轴有不同的来源：

| 数据 | 实际参与统计的矩阵 | 写入的均值形状 | `count` 的口径 |
|---|---|---|---|
| 一列标量 `[L]` | `[L,1]` | `[1]` | 行数 $L$ |
| 关节向量 `[L,D]` | `[L,D]` | `[D]` | 行数 $L$ |
| 从图像路径抽取的 `[N,C,h,w]` | `[Nhw,C]` | `[C,1,1]` | 原路径数 $L$ |
| 完整相对动作窗口 `[K,H,D]` | `[KH,D]` | `[D]` | 窗口数乘块长 $KH$ |

可追到[统计前的重排](../../../lerobot/src/lerobot/datasets/compute_stats.py#L400)、[图像计数与缩放](../../../lerobot/src/lerobot/datasets/compute_stats.py#L561)和[相对动作窗口](../../../lerobot/src/lerobot/datasets/compute_stats.py#L689)。例如两个关节连续三帧的读数为 `[0,10]`、`[2,10]`、`[4,16]`，均值是 `[2,12]`，总体方差为 `[8/3,8]`，`count` 是 `[3]`。两个关节各自有均值和方差，共用同一个计数。

### 图像究竟抽了多少

[路径采样](../../../lerobot/src/lerobot/datasets/compute_stats.py#L219)取

$$
N=\max\big(\min(L,100),\ \min(\lfloor L^{0.75}\rfloor,10000)\big).
$$

在首尾帧间等距取点后四舍五入。长边小于 300 时保留原图，否则按 $\lfloor\max(H,W)/150\rfloor$ 同时在高宽上取步长。一个 1,000 帧、`480×640` 的回合，抽 177 帧，步长 4，得到 `120×160`。每个通道参与估计的像素有 $177\times120\times160=3\,398\,400$ 个，写回的 `count` 仍为 1,000。RGB 统计值除以 255，带深度标记的特征跳过此缩放。

**流式编码的计数口径不同。** [编码线程](../../../lerobot/src/lerobot/datasets/video_utils.py#L896)为每个收到的帧做空间降采样，再用 `[hw,C]` 更新累加器。至少编码两帧时返回统计量；[写入器](../../../lerobot/src/lerobot/datasets/dataset_writer.py#L328)保留它的 `count`。在同样分辨率且 1,000 帧全部编码的例子里，这条路径的计数是 $1000\times120\times160=19\,200\,000$。若把两种来源的图像统计量按 `count` 合并，帧数相同的两个回合会得到悬殊权重。比较跨来源的相机分布前应统一计数口径。

## 在线均值、方差与分位数

[`RunningQuantileStats.update`](../../../lerobot/src/lerobot/datasets/compute_stats.py#L58) 把末轴视为特征轴，其余轴展平，以双精度累计一阶矩与二阶原点矩。已有 $n$ 行，新批次 $m$ 行，记新批次均值为 $\bar x$、平方均值为 $\overline{x^2}$：

$$
\mu'=\mu+\frac{m}{n+m}(\bar x-\mu),\qquad
u'=u+\frac{m}{n+m}(\overline{x^2}-u).
$$

[`get_statistics`](../../../lerobot/src/lerobot/datasets/compute_stats.py#L116) 取 $\sigma=\sqrt{\max(0,u'-{\mu'}^2)}$，零下限处理浮点舍入产生的微小负方差。先输入 `[0,2]`，得到 $\mu=1,u=2$；再输入 `[4]`，得到 $\mu'=2,u'=20/3$，方差正好是 $8/3$。这里使用总体方差。累加器直接取结果至少需要两行；上层 [`get_feature_stats`](../../../lerobot/src/lerobot/datasets/compute_stats.py#L489) 对单行另走基础计算，分位数全部取该行的均值。

分位数用另一组状态估计。[默认设置](../../../lerobot/src/lerobot/datasets/compute_stats.py#L31)是每维 5,000 个直方图区间，记录 `q01/q10/q50/q90/q99`。新值扩大范围时，[按旧区间中心重分配计数](../../../lerobot/src/lerobot/datasets/compute_stats.py#L148)。要找比例 $q$ 对应的值，先以 $qN$ 为目标累计数，找到命中的区间，再按该区间内的相对位置线性插值。

例如边界 `[0,1,2,3]`，计数 `[2,6,2]`，中位数目标累计数为 5。第二段之前有 2 个，段内占比 $(5-2)/6=0.5$，估计值为 1.5。[首区间有专门分支](../../../lerobot/src/lerobot/datasets/compute_stats.py#L196)：若目标落在第一段，直接返回首边界。这个例子的 `q10` 因而为 0。实际计算中，区间划分和扩展顺序都会影响估计。

### 合并回合时，哪些量可以精确恢复

[元数据写入](../../../lerobot/src/lerobot/datasets/dataset_metadata.py#L709)会合并已有统计量和新回合。[`aggregate_stats`](../../../lerobot/src/lerobot/datasets/compute_stats.py#L654) 对键取并集，每个键只收集拥有它的来源。设某列各来源计数、均值、方差为 $n_i,\mu_i,\sigma_i^2$，则[合并公式](../../../lerobot/src/lerobot/datasets/compute_stats.py#L607)是

$$
N=\sum_i n_i,\qquad
\mu=\frac{\sum_i n_i\mu_i}{N},\qquad
\sigma^2=\frac{\sum_i n_i\left(\sigma_i^2+(\mu_i-\mu)^2\right)}{N}.
$$

第一项衡量各回合内部的波动，第二项补回各回合均值的差别。回合甲为 `[0,2]`，乙为 `[10,10,10]`。合并均值 $(2+30)/5=6.4$，方差为

$$
\frac{2(1+5.4^2)+3(0+3.6^2)}{5}=19.84.
$$

若只平均两个回合内部的方差，会得到 0.4。对相同计数单位、完整采样的普通向量，上式与拼接全部行计算一致；图像还要考虑抽帧近似和计数单位。

分位数无法用各组同名分位数和计数唯一恢复。[本地合并规则](../../../lerobot/src/lerobot/datasets/compute_stats.py#L635)只保留各来源都有的分位数键；百分位小于或等于 50 时逐维取最小值，高于 50 时逐维取最大值。假设两个回合分别全是 0 和全是 10，后者有更多帧。忽略直方图的小量误差，合并的 `q50` 为 0，合并原始样本的中位数却是 10。[现有用例](../../../lerobot/tests/datasets/test_compute_stats.py#L764)也明确把 `q50` 归入取最小值的一侧。

因此要根据问题选择计算路径：

- 想保留回合统计的上下界，可沿用 `aggregate_feature_stats`。极少数回合也可能决定整个动作区间。
- 想按全体原始样本估计分位数，[补充分位数脚本](../../../lerobot/src/lerobot/scripts/augment_dataset_quantile_stats.py#L173)为每个特征跨回合共享一个累加器，最后把图像计数设回帧数。它还会检查已有统计和 `overwrite`。
- 学相对动作时，需要按窗口先减起点再估计分布。[重算入口](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1833)对动作单独处理，其余数值列按文件和回合聚合。当前[读取循环](../../../lerobot/src/lerobot/datasets/dataset_tools.py#L1856)筛掉图像和视频，再合回已有统计；重算普通数值列不会顺带刷新图像分布。窗口长度的影响见 [[algorithms/training/actions|相对动作统计]]。

## 从统计键到模型坐标

[`NormalizerProcessorStep`](../../../lerobot/src/lerobot/processor/normalize_processor.py#L472) 与 [`UnnormalizerProcessorStep`](../../../lerobot/src/lerobot/processor/normalize_processor.py#L536) 共用变换实现，后者传入 `inverse=True`。观测侧[遍历声明的特征](../../../lerobot/src/lerobot/processor/normalize_processor.py#L280)，可用 `normalize_observation_keys` 再限制范围。动作侧直接选择 `action` 与 `FeatureType.ACTION`。**特征类型决定公式，完整键名决定参数。** 两台相机可以都用 `MEAN_STD`，却取各自的均值。

记原值为 $x$、模型值为 $z$，默认 $\epsilon=10^{-8}$。区间模式统一记下界为 $l$、上界为 $h$。若 $h=l$，用 $d=\epsilon$；否则 $d=h-l$。

| 模式 | 参数 | 正向 $z$ | 反向 $\hat x$ |
|---|---|---|---|
| `IDENTITY` | 无 | $x$ | $z$ |
| `MEAN_STD` | `mean,std` | $(x-\mu)/(\sigma+\epsilon)$ | $z\sigma+\mu$ |
| `MIN_MAX` | `min,max` | $2(x-l)/d-1$ | $(z+1)d/2+l$ |
| `QUANTILES` | `q01,q99` | $2(x-l)/d-1$ | $(z+1)d/2+l$ |
| `QUANTILE10` | `q10,q90` | $2(x-l)/d-1$ | $(z+1)d/2+l$ |

沿[公式实现](../../../lerobot/src/lerobot/processor/normalize_processor.py#L332)可复算四个容易误读的边界：

1. **区间之外仍按直线外推。** `q01=2,q99=10,x=12` 得到 `z=1.5`，反变换得到 12。若模型另行把输出截到 1，逆变换只能得到 10。关节限位要在物理坐标下单独处理。
2. **常数列。** `q01=q99=x=0.5` 时，在能表示 $\epsilon$ 的精度下，正向结果是 $-1$。[测试断言](../../../lerobot/tests/processor/test_normalize_processor.py#L264)检查有限性；精确结果由公式中的减一决定。`MEAN_STD` 的常数列在 $x=\mu$ 时得到 0，逆向因 $\sigma=0$ 总会回到均值。
3. **均值标准差模式往返有微小收缩。** $\hat x-x=-(x-\mu)\epsilon/(\sigma+\epsilon)$。对近乎恒定的关节，小标准差会使测量噪声在模型坐标中被明显放大。实现会将统计量对齐输入数据类型，诊断极小分母时应核对计算精度。
4. **整个键缺失与键内缺项有不同结果。** 未配置的类型默认 `IDENTITY`，缺少整份特征统计时原样返回。若 `QUANTILES` 已有该键却只有 `q01`，会[抛出 `ValueError`](../../../lerobot/tests/processor/test_normalize_processor.py#L294)。相机改名后若统计键仍是旧名，训练可能继续进行，但图像尺度已经改变。

选模式还会改变损失对各维的权重。若模型坐标中计算均方误差，区间宽度 $d$ 会把物理误差 $\Delta x$ 的贡献变成 $4\Delta x^2/d^2$。相同物理误差，宽度 2 的列贡献是宽度 10 的列的 25 倍。极端值会扩宽 `MIN_MAX` 区间；分位数模式可提高中间区域的分辨率，同时允许尾部目标超出 $[-1,1]$。例如 [ACT](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L88) 默认对动作用均值标准差，[VQ-BeT](../../../lerobot/src/lerobot/policies/vqbet/configuration_vqbet.py#L88) 用极值，[π₀.₅](../../../lerobot/src/lerobot/policies/pi05/configuration_pi05.py#L95) 用 `QUANTILES`。复现检查点时，应以保存的处理器配置和张量为准。

若先做关节坐标变换 $y=cx+b$，均值变为 $c\mu+b$，标准差变为 $|c|\sigma$。$c<0$ 时还要交换上下端点。比如 `q01=2,q99=10`，$y=-2x+5$ 得到新端点 `-15,1`。[`transform_stats`](../../../lerobot/src/lerobot/processor/joint_affine_processor.py#L121)会寻找对称百分位，保留 `count`。当参考值本身随样本变化时，如 $y=a-s$，还需要二者的联合信息，单靠各自的均值和方差无法求出差值方差。

### 换统计量时要保持哪些关系

[`hotswap_stats`](../../../lerobot/src/lerobot/processor/normalize_processor.py#L581) 深复制传入的单条流水线，替换其中归一化和反归一化步骤的整份统计字典，再按原设备与类型建张量。这里直接赋值，调用者应提供完整的统计键和能广播的图像形状。若只传入新相机统计，原有的 `action` 统计也会从副本里消失，动作将触发整键缺失的原样返回分支。

相对动作还涉及两个对象的关系：前处理器缓存状态，后处理器通过引用读取它。分别复制两条流水线时，后处理器可能持有另一份缓存副本。对这样的策略，宜用[成对加载](../../../lerobot/src/lerobot/processor/factory.py#L241)分别传入归一化和反归一化覆盖，让工厂恢复两步之间的引用。用同一行物理动作检查正向、逆向，再换一行参考状态，可以区分尺度错误与缓存未更新。

## 同一个像素在训练和评估中经过哪些变换

RGB 从 `uint8` 变成浮点、随机改变亮度、按通道减均值、按模型要求调整范围，处在四个不同位置。先看 [[architecture/training|训练循环]] 如何安排这些操作。

```mermaid
flowchart TD
    R["读取、解码相机帧"] --> D["dataloader 后端：逐样本增强"]
    R --> G["gpu 后端：先拼批再增强"]
    R --> E["留出集：直接拼批"]
    D --> B["拼批"]
    G --> F["uint8 相机转浮点并除 255"]
    B --> F
    E --> F
    F --> N["批次键重命名 → 策略预处理"]
    N --> P["模型自己的图像变换"]
```

图中两条增强路径择一启用；关闭增强时训练样本也直接拼批。[默认配置](../../../lerobot/src/lerobot/transforms/transforms.py#L1453)关闭增强，后端为 `dataloader`。

- **读取阶段。** [数据集工厂](../../../lerobot/src/lerobot/datasets/factory.py#L271)在 `dataloader` 模式给训练集装上 `ImageTransforms`，留出集传入 `None`。读取器[逐相机调用](../../../lerobot/src/lerobot/datasets/video_utils.py#L107)，跳过物理深度图。`ImageTransforms` [临时增加批次轴](../../../lerobot/src/lerobot/transforms/transforms.py#L1688)，把单帧 `[C,H,W]` 或单样本历史 `[T,C,H,W]` 交给批量实现。
- **拼批之后。** [`_make_image_augmentation`](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L138) 在 `gpu` 模式选取非深度相机，若数据集已挂载增强则报错；指定种子时按 `seed + process_index` 创建独立随机序列。训练循环[直接调用 `image_augmentation.observation(batch)`](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L852)，使尚未改名的相机键也能参与。这个步骤独立于保存的策略流水线；[留出集循环](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L903)直接进入公共预处理。
- **进入策略之前。** [公共函数](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L157)只对仍为 `uint8` 的相机值转 `float32` 并除以 255，然后改名。已经是浮点的图像要由上游保证量纲。归一化步骤[重排扁平视觉统计量](../../../lerobot/src/lerobot/processor/normalize_processor.py#L140)得到 `[C,1,1]`，沿时间、高、宽广播。
- **进入模型时。** [数据集默认设置](../../../lerobot/src/lerobot/configs/default.py#L55)启用 ImageNet 统计，[工厂](../../../lerobot/src/lerobot/datasets/factory.py#L219)覆盖非深度相机的 `mean/std`。是否使用这两个值还由策略选择。ACT 对视觉用 `MEAN_STD`；[π₀ 的视觉配置](../../../lerobot/src/lerobot/policies/pi0/configuration_pi0.py#L73)为 `IDENTITY`，[模型内部](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1035)再把图像映射到 $[-1,1]$。

### 随机参数究竟由谁共享

两种后端最终都进入 [`BatchedImageTransforms`](../../../lerobot/src/lerobot/transforms/transforms.py#L1594)。设过滤掉权重非正的变换后，还剩 $n$ 个候选，`max_num_transforms` 为 $k$，则每个样本抽取 $\min(n,k)$ 个。启用增强并沿用默认配置时，从六个等权候选中抽三个，单个候选被选中的概率为 $3/6$。[按权重无放回抽样](../../../lerobot/src/lerobot/transforms/transforms.py#L1287)独立作用于每个样本，`random_order=False` 时按配置顺序执行，设为 `True` 才按抽中的顺序执行。权重为 1 的候选也可能落选。

对 `[B,T,C,H,W]`，每个样本取一组参数，历史帧共享这组参数；例如两帧都使用同一仿射网格，避免额外制造帧间位移。不同相机键由[增强步骤逐个调用](../../../lerobot/src/lerobot/processor/image_augmentation_processor.py#L108)，分别抽样。若任务依赖精确的多视角对应关系，独立几何增强会改变相机之间的像素对应，选择变换时应考虑这个约束。

[`apply_to_frames`](../../../lerobot/src/lerobot/transforms/transforms.py#L496) 先把图像放到 `[0,1]` 的 `float32` 工作范围，整批抽好参数，再按 `gpu_chunk_size` 切分图像和对应参数。原输入为 `uint8` 时最后乘 255、取整、截到合法范围。可对照[参数共享用例](../../../lerobot/tests/datasets/test_batched_image_transforms.py#L223)和[分块用例](../../../lerobot/tests/datasets/test_batched_image_transforms.py#L374)。固定同一批输入与同一生成器状态时，分块改变中间张量大小，保留参数抽样结果。

### 几何增强怎样作用于一段历史

以 `RandomAffine` 为例，[`affine_grid_batched`](../../../lerobot/src/lerobot/transforms/transforms.py#L410)为每个样本建立一个 `[H,W,2]` 的逆向采样网格。宽度为 4 时，横坐标以图像中心为原点，像素中心依次为 `-1.5,-0.5,0.5,1.5`。取单位变换，除以半宽 2 后得到 `-0.75,-0.25,0.25,0.75`。逆向采样的含义是：对每个输出位置，计算它应从输入图像的哪里取值。

[`warp_batched`](../../../lerobot/src/lerobot/transforms/transforms.py#L443) 把 `[B,T,C,H,W]` 暂时改排为 `[B,T×C,H,W]`，同一样本的所有帧和通道共用这个网格。若指定了边界填充值，再拼一个全 1 通道一起采样，用它在边缘的值判断哪些像素需要填充，最后恢复原形状。

选择执行位置时还要看具体算子。[变换工厂](../../../lerobot/src/lerobot/transforms/transforms.py#L1539)优先实例化批量实现，没有对应实现的算子可能由 `PerSampleTransform` 逐样本调用。例如 [JPEG 压缩](../../../lerobot/src/lerobot/transforms/transforms.py#L66)内部会把帧送到 CPU 编解码。[批量掩码路径](../../../lerobot/src/lerobot/transforms/transforms.py#L1322)先对整批应用候选变换，再按样本选回结果，因此要求候选输出与原图同形。单样本、未编译分支只执行抽中的变换，能接受改变尺寸的操作；拼批时仍需让同一列最终尺寸一致。

最后手算一行像素。假设红通道原值为 100，仅施加一次[亮度因子](../../../lerobot/src/lerobot/transforms/transforms.py#L263) 1.2。增强后写回 120，公共预处理得到 $120/255\approx0.47059$。采用 [ImageNet 红通道参数](../../../lerobot/src/lerobot/utils/constants.py#L122)时，ACT 得到 $(0.47059-0.485)/0.229\approx-0.063$。同一像素在留出集保留 100，结果约为 $-0.405$。若改用 π₀ 的范围映射，增强后的值约为 $2\times0.47059-1=-0.05882$。排查训练和部署的颜色偏差时，可沿这三个中间值分别检查随机增强、像素缩放和策略变换，再按 [[architecture/processors|处理器恢复规则]] 核对实际装入的统计量。
