# 视觉输入的数值语义：深度量化、几何重采样与增强

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|方法卷]] · [[algorithms/vla/lingbot_vla2|下一章：视觉蒸馏]]

训练画面的形状完全相同，仍可能有三种几何差异：深度以米或毫米表示、补边在画面中央或单侧、相邻帧使用同一或不同的随机几何变换。它们分别改变空间尺度、像素位置与表观速度。

## 1. 12 位深度编码怎样分配分辨率

[配置常量](../../../lerobot/src/lerobot/configs/video.py#L60) 给出 $Q=4095$、$d_\min=0.01$ m、$d_\max=10$ m、平移量 $s=3.5$ m。默认对数模式将区间映射到 4096 个码。设所有深度已换成同一单位，令

$$
R=\log\frac{d_\max+s}{d_\min+s},\qquad
q=\operatorname{clip}\left(\operatorname{round}\left(\frac{Q}{R}
\log\frac{d+s}{d_\min+s}\right),0,Q\right).
$$

[编码器](../../../lerobot/src/lerobot/datasets/depth_utils.py#L124) 会把以米定义的三个参数转换到输入单位，再做浮点运算。解码时在米制下还原：

$$
\hat d=(d_\min+s)\exp(qR/Q)-s.
$$

相邻码之间的深度差为 $(\hat d+s)(e^{R/Q}-1)$。代入默认值得到下列近似，忽略编解码器误差与毫米取整：

| 位置 | 对数模式一格约为 | 线性模式一格约为 |
|---|---:|---:|
| 0.1 m | 1.18 mm | 2.44 mm |
| 1 m | 1.48 mm | 2.44 mm |
| 5 m | 2.80 mm | 2.44 mm |
| 接近 10 m | 4.44 mm | 2.44 mm |

对数分配把较多码留给近处。$s$ 越大，区间内不同深度的步长差距越小。超过最大深度的值会饱和。零深度如果原来表示无效测量，经过这条默认公式会落到最小码，反解后得到最小距离。需要保留无效性时，应另查是否在上游记录了有效掩码。

**一次单位事故。** 默认 `auto` 依据 dtype 推断：整数按毫米、浮点按米。原始 `uint16` 的 800 表示 0.8 m。只做浮点转换就提交给自动推断，会把它看作 800 m 并裁到上限。解码为毫米时还会[乘 1000、取整并限幅](../../../lerobot/src/lerobot/datasets/depth_utils.py#L226)，张量可以是 float32 毫米值。因而仅检查 dtype 无法判断解码数据的实际单位。

## 2. 保持长宽比之后，目标在哪个像素

[居中补边](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L175) 与 [左侧及顶部补边](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L232) 都先取 $r=\max(W/W',H/H')$，再按 $\lfloor W/r\rfloor$ 和 $\lfloor H/r\rfloor$ 缩放。两者将剩余空间放在不同位置。

把 640×480 的图像送入 224×224 模型，缩放后是 224×168，垂直还差 56 像素。原图中心在居中版本约为 `(112,112)`，在顶部补边版本约为 `(112,140)`。若使用 14 像素的视觉块，这个偏移刚好是两行。将模型预测框映射回原图时，必须先去掉相应补边，再恢复缩放。

还有一个容易错过的数值细节。[居中版本的可执行分支](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L188) 将 `float32` 插值结果限在 `[0,1]`，之后补零。即使上游文档提到 `[-1,1]`，已经归一化为负值的输入也会在这里被截断。排查时沿具体模型检查缩放发生在归一化之前还是之后。

## 3. 为什么几何增强使用逆变换

目标像素 $y$ 必须知道去原图哪个位置 $x$ 采样。若正变换为 $y=A(x-c)+c+t$，采样坐标为 $x=A^{-1}(y-c-t)+c$。这解释了 [inverse_affine_matrix_batched](../../../lerobot/src/lerobot/transforms/transforms.py#L379) 中平移项的符号。简单右移 5 像素时，目标位置 30 应从原位置 25 读取。

[网格构造](../../../lerobot/src/lerobot/transforms/transforms.py#L410) 使用像素中心坐标和半宽、半高归一化。[变换实现](../../../lerobot/src/lerobot/transforms/transforms.py#L443) 把 `[B,N,C,H,W]` 暂时展平为 `[B,N·C,H,W]`。同一样本中的帧使用同一几何网格；回到原形状时，静止物体不会因为每一帧随机平移而凭空获得速度。需要填充边缘时额外采样一张全 1 掩码，用来辨认越界区域。

注意跨相机与跨帧的区别。[图像增强步骤](../../../lerobot/src/lerobot/processor/image_augmentation_processor.py#L108) 逐键调用变换，共用一个持续前进的随机生成器。两个视角不会因使用同一生成器就获得同一个几何参数。若任务需要严格的立体对应或像素标注，必须检查两幅图与标注之间是否共享相应变换。

## 4. 各种扰动隐含什么假设

| 变化 | 实现机理 | 数据设计中的风险 |
|---|---|---|
| 亮度、对比度、饱和度、色相、锐度 | [逐样本调整](../../../lerobot/src/lerobot/transforms/transforms.py#L263)，含灰度混合、HSV 与滤波 | 指令依赖颜色时，过强扰动会改变目标身份 |
| 高斯读出噪声 | [按样本采幅度，按完整张量采噪声](../../../lerobot/src/lerobot/transforms/transforms.py#L877)，标准差除以 255 | 极弱光照与真实相机噪声未必符合独立高斯假设 |
| 运动模糊 | [方向、奇数核长和归一化线形核](../../../lerobot/src/lerobot/transforms/transforms.py#L925)，分组卷积 | 真实运动可能只出现在手爪局部 |
| 局部光斑、阴影、遮挡 | [高斯斑块](../../../lerobot/src/lerobot/transforms/transforms.py#L957)、[阴影](../../../lerobot/src/lerobot/transforms/transforms.py#L1028)、[区域丢弃](../../../lerobot/src/lerobot/transforms/transforms.py#L1075) | 若唯一的接触证据被覆盖，动作标签会难以解释 |
| Gamma 与色温 | [幂律校正](../../../lerobot/src/lerobot/transforms/transforms.py#L1144)；[色温查表](../../../lerobot/src/lerobot/transforms/transforms.py#L1216)在 500 K 网格间插值，以绿色为参考缩放红蓝通道 | 改变曝光和白平衡的范围应参考部署相机 |

这些扰动都在假设变换后的图像仍对应同一动作标签。对“向画面左侧移动”这类指令，水平翻转图像而保留指令和动作，会破坏这一假设。选择增强时先写出期望保持的不变量。

## 5. 为什么抽三种变换可能执行更多计算

先确认调用方传入的维度。兼容旧名称的[单样本包装器](../../../lerobot/src/lerobot/transforms/deprecated.py#L61)把 `[T,C,H,W]` 当成一段历史，补上批次轴后调用批量变换。若误把 `[B,C,H,W]` 直接传给这个包装器，原本独立的样本会被解释成同一段历史，共享几何参数。单帧预览工具[只取首路相机第一帧](../../../lerobot/src/lerobot/scripts/lerobot_imgtransform_viz.py#L124)，适合检查视觉效果；核对跨帧一致性需要看整段变换。

默认[配置](../../../lerobot/src/lerobot/transforms/transforms.py#L1452)关闭增强。按默认候选开启后，六类等权项中最多选三类。批处理构造时去掉非正权重，取 $k=\min(\text{候选数},\text{上限})$。[不放回抽样](../../../lerobot/src/lerobot/transforms/transforms.py#L1287) 对每个样本独立执行。等权六选三时，某一项被选中的概率是 $3/6$；不是首抽概率 $1/6$。权重不等时也不能简单把首抽概率乘以 $k$。

在多样本、固定顺序路径中，每个候选先处理全批，再用掩码保留选中的样本。随机顺序路径还要对每个位置遍历候选。对六选三，这两条路径分别有 6 次和 18 次候选变换调用。单样本且未编译时可以直接顺序执行选中的三项。保持形状是掩码合并的前提。

[分块处理](../../../lerobot/src/lerobot/transforms/transforms.py#L496) 先为整个批次采参数，再按块切分参数，降低中间张量峰值。噪声参数本身仍可能占用完整批次的内存。训练器的 [GPU 分支](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L138) 排除深度键，使用按进程偏移的种子，先增强再重命名和预处理。增强与模型各自使用随机流，便于区分数据变化与模型采样变化。

相关章节：[[architecture/reading|图像与时间窗]]、[[algorithms/training/normalization|尺度与反变换]]、[[algorithms/evaluation/research|消融设计]]。
