# 视觉蒸馏：从两帧 RGB 恢复深度、构造视频特征

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/methods/index|方法卷]] · [[algorithms/methods/actions|下一章：动作参考系]]

两帧图像相隔 49 个控制周期。训练时想让第一帧的表示包含两种信息：眼前杯子离桌面多远，手爪靠近后视觉特征将怎样变化。若数据集只有 RGB，第一种监督从哪里来？将这两帧交给视频模型时，又该填多大的帧率？

[[algorithms/vla/lingbot|LingBot-VLA 2.0]] 的双查询蒸馏给出了一个完整例子。策略对图像和指令做前向计算。冻结的教师在训练时把示范转成目标特征。两者之间还有一条独立的图像几何处理路径。

## 从两个时刻构造三组目标

[策略入口](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2231) 在需要蒸馏时要求批次带有 `teacher_images`。第一次使用时创建教师。首尾帧各为 `[B,3,H,W]`，数值在 `[0,1]`。按[目标生成分支](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1998)追踪：

```mermaid
flowchart LR
    C[当前 RGB] --> M[MoGe-2]
    F[未来 RGB] -. 启用未来深度 .-> M
    M --> D[估计深度]
    C --> R[对应时刻的 RGB-D 编码器]
    F -. 启用未来深度 .-> R
    D --> R
    R --> G[当前及可选的未来几何特征]
    C --> V[可选的因果视频教师]
    F --> V
    V --> P[当前和未来图像块特征]
    V --> A[帧或序列的全局表示]
```

图中的几何分支对两个时刻分别调用同一组权重。代码中的 `depth` 目标已是 **RGB-D 编码器的特征**。中间的深度图只用于把单目观测变成编码器输入。把动作策略的深度蒸馏误差解释成“距离误差多少毫米”，会混淆这两个量。

## 1. 单目几何：点图中哪些自由度需要另行求解

输入宽高比为 $r=W/H$，视觉块预算为 $N$。[MoGe-2](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L306) 选取

$$
n_h=\operatorname{round}\sqrt{N/r},\qquad
n_w=\operatorname{round}\sqrt{Nr}.
$$

$N=256$ 时，正方形是 $16\times16$；4:3 画面约为 $14\times18=252$。两个方向分别取整，所以预算并非固定的输出长度。RGB 被插值到 $(14n_h,14n_w)$。[编码器](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L148)做逐通道标准化，加类别位置和插值后的位置嵌入。指定中间层的图像块各自经 $1\times1$ 投影，按位置相加。

接下来，[五个分辨率层级](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L313)各有一张视平面坐标图。第一级还带编码器特征。[卷积栈](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L234)把上一级放大的结果与本级输入相加，再走残差卷积。点图头和掩码头恢复到输入分辨率。全局类别向量另经尺度头得到一个数。

设点图头对像素 $i$ 输出 $(p_i,q_i,l_i)$，尺度头输出 $m$。本地实现只接受 `exp` 变换。取

$$
Z_i=e^{l_i},\quad X_i=p_i Z_i,\quad Y_i=q_i Z_i,\quad s=e^m.
$$

还需估计沿光轴的共同偏移 $b$。最终深度为 $d_i=s(Z_i+b)$。这里有两项作用不同：加同一个 $b$ 会改变不同点深度的比值；乘同一个 $s$ 保持比值，改变整体单位尺度。

## 2. 为什么求深度偏移时可以顺带求焦距

[视平面坐标](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L244)以画面中心为原点，横纵半跨度为 $r/\sqrt{1+r^2}$ 和 $1/\sqrt{1+r^2}$，采样点落在像素中心。将两个坐标合写为 $u_i$。对假设的偏移 $b$，透视投影给出

$$
x_i(b)=\frac{(X_i,Y_i)}{Z_i+b},\qquad
E(f,b)=\sum_{i\in M}\|f x_i(b)-u_i\|_2^2.
$$

其中 $M$ 是掩码概率大于 0.5 的有效点。固定 $b$ 后，误差关于焦距参数 $f$ 是二次函数。令导数为零得到

$$
f^*(b)=\frac{\sum_i\langle x_i(b),u_i\rangle}
                  {\sum_i\|x_i(b)\|_2^2}.
$$

把 $f^*(b)$ 代回残差，就只剩一个非线性未知量。[recover_shift](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L256) 将点图、坐标和掩码以最近邻方式降到 64×64，搬到 CPU，按图像独立做 Levenberg–Marquardt 最小二乘。初值为 0，`ftol=1e-3`。有效点少于两个时取零偏移。拟合结束后把偏移移回原设备。

**手算一组观测。** 为简明只用横坐标。两个点的 $(X,Z)$ 分别为 $(1,1)$ 和 $(1,3)$，目标坐标为 $0.5$ 和 $0.25$。取 $b=0$，投影基向量是 $(1,1/3)$，比例为 3，任意焦距都无法给出目标比例 2。取 $b=1$，基向量变成 $(1/2,1/4)$，此时 $f^*=1$，残差为零。若尺度头给出 $s=0.4$，深度即 0.8 和 1.6。

反过来，若所有有效点有相同的 $Z$，改变 $b$ 就只会统一缩放全部投影，$f$ 可以吸收这个变化。单靠重投影误差很难约束偏移。即使有效点很多，几何分布仍决定这个估计是否稳定。整幅点图乘同一个尺度时，透视除法也会消掉它，这解释了为何还需要学习尺度。

## 3. 用估计深度构造特征时，掩码在哪里生效

点图的掩码筛选用于**拟合偏移**。[返回语句](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L332)对整幅图施加同一个偏移和尺度。随后清除非有限值。[MoRGBD](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L338) 接受 `linear` 深度和 `cat_token` 融合方式，深度按最近邻调整尺寸，至多 0.01 的值置为零。

若有 $P=n_h n_w$ 个块，输入排列为一个全局位置、$P$ 个 RGB 位置和 $P$ 个深度位置。后两组分别加 1 或 2 以及空间位置嵌入。零深度依然占有位置。[特征读出](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/depth_teachers.py#L161)截取每层的前 $P$ 个图像位置，投影相加后得到 `[B,P,D]`。深度沿注意力传播到图像位置。若直接取序列最后 $P$ 个位置，会读取另一组隐藏状态。

这里的输入与 [[algorithms/methods/imaging|数据集深度量化]] 有明确区别。后者把测量值编码进有限位宽的媒体；这条教师路径从 RGB 生成伪深度，受模型先验、场景和拟合条件影响。

## 4. 视频教师如何解释时间

设数据集频率为 $F$，块长为 $K$。首尾两帧相距 $K-1$ 个周期。[策略构造时](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2069)若收到有效数据集帧率，则用 $F/\max(1,K-1)$ 作为教师的有效帧率。缺失时回到视频配置的 `effective_fps` 或 `fps`。若视频教师也未收到帧率，时间坐标按单位步推进。

取 $F=30,K=50$，首尾帧相隔约 1.633 秒，有效频率约为 0.612 Hz。若基准频率是 24，[视频旋转位置编码](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/video_teacher.py#L96)的时间坐标每帧递增 $24/(30/49)=39.2$。若误填原采集频率，增量为 0.8，恰好差 49 倍。每四个通道中的第四个承载时间角度；类别和存储位置只继承时间部分。

[视频前向](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/video_teacher.py#L123)以整帧为因果块。当前帧内可双向读取，后续帧对当前帧不可见。若启用预热，输入是 `[当前副本,当前,未来]`。两个相同像素帧占不同的时间位置，第二份还能读取第一份。目标取末帧和倒数第二帧的图像块特征。`use_current_patch_loss` 为真时，全局目标取最后一帧的类别表示；否则取池化结果。均值池化时先平均原始类别向量，再归一化。

## 5. 哪一条路径会增加训练成本

[教师对象](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1964)独立于策略的模块树。首次使用需要相应权重。训练中，深度教师有 GPU 到 CPU 的传输和逐图拟合，视频教师还需处理多帧注意力。所有生成目标最终转为 bfloat16。观察训练吞吐时，应把首次加载、几何拟合、视频前向和学生训练分别计时。

若要研究未来监督是否有用，可以保持学生查询数、首视角和动作目标不变，分别比较当前几何、未来几何和视频特征的损失贡献。直接移除整个 `align_params` 也会改变学生使用的查询。检查实验时，先用 [[algorithms/foundations/attention|注意力可见性]] 确认未来图像进入哪条分支，再对读 [[algorithms/world/jepa|VLA-JEPA 的未来信息问题]]。
