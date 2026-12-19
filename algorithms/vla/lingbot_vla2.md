# LingBot-VLA 2.0：把六维机械臂接入 55 维动作专家
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/eo1|下一章：EO-1]]

一台机械臂有五个关节和一个夹爪。把它的六个数放进 55 维向量前六列，形状完全符合网络要求，模型却会把夹爪读成第六个臂关节。LingBot-VLA 2.0 通过三件事处理跨本体差异：固定各身体部位的列区间，按词元给动作专家分配计算，以及用训练时才能看到的未来画面监督当前表征。要定位一次错误抓取，需要把这三件事分开追踪。

本章跟踪 `lingbot_vla_v2` 的连续动作块。另一个名称相近的模型见 [[algorithms/world/lingbot_va|LingBot-VA]]。下文把[本地新配置](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/configuration_lingbot_vla_v2.py#L207)与[发布的 base 配置](https://huggingface.co/lerobot/lingbot_vla_v2_base/blob/32d0a32a881c351d28b6c970ab4ecbc119d29e79/config.json)分开：前者 `align_params={}`，后者保存了深度和视频蒸馏配方。两者的前缀长度和训练数据需求都不同。

## 状态和动作各有一次坐标变换

[canonical_joints](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/configuration_lingbot_vla_v2.py#L110) 的遍历顺序定义累计偏移。以下区间左闭右开。两个英文名字尤其容易混：`end.position` 留给末端位姿，`effector.position` 才是这里单独存放夹爪值的位置。

| 槽名 | 列区间 | 宽度 |
|---|---|---:|
| `arm.position` | `[0,14)` | 14 |
| `end.position` | `[14,28)` | 14 |
| `effector.position` | `[28,30)` | 2 |
| `hand.position` | `[30,42)` | 12 |
| `waist.position` | `[42,46)` | 4 |
| `head.position` | `[46,48)` | 2 |
| `base.velocity` | `[48,51)` | 3 |
| `reserved.slots` | `[51,55)` | 4 |

`state_slots` 和 `action_slots` 各自声明原始列到这些槽的对应关系。每槽可以按 `origin_keys` 顺序拼多个片段，写入自该槽首列开始的连续区间，余下补零。设原始动作已经标准化，数值是 $(0.1,0.2,0.3,0.4,0.5,-1)$。把 `[0,5)` 映到臂、`[5,6)` 映到夹爪，结果中 0–4 列保持原值，28 列是 $-1$，其余 49 列为零。若原始夹爪在第一列，则应读 `[0,1)` 给夹爪、`[1,6)` 给臂；模型里的夹爪始终位于 28 列。参见[写入和掩码生成](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L76)。

给定 `[B,6]` 状态和 `[B,50,6]` 动作，[映射步骤](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L127)产生 `[B,55]` 状态、`[B,50,55]` 动作，以及三张布尔掩码：

- `state_joint_mask` 和 `action_joint_mask` 是 `[B,55]` 的槽位说明。主干输入提取直接使用已经补零的状态。
- `joint_mask` 是把动作槽掩码沿时间扩成 `[B,50,55]` 的结果，训练损失在这里排除空列。一个真实关节刚好处于均值时，数值也是零，仍有监督。

[配置检查](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/configuration_lingbot_vla_v2.py#L249)会核对槽名、来源键、槽容量和读到的最大列，并要求每个原始动作列都能从反向映射取回。`None` 表示按整个标准布局直读，六维输入会因读到第 55 列而报错。覆盖检查用的是集合，若把一个原始列重复映到两处，[反向写入](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L177)时后写入的槽会覆盖先前值。核对布局时应逐列走完一次往返。

### 为什么归一化要在映射之前

[管线的顺序](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L351)是原始动作可选转相对量、原始特征归一化、槽映射；输出依次反向取列、反归一化、可选恢复绝对量。设某关节当前状态 1.2，目标 1.5，开启相对动作，其差值均值 0.1、标准差 0.2，则进入动作槽的数约为 $(1.5-1.2-0.1)/0.2=1$。反向取回 1，经 $1\times0.2+0.1+1.2$ 还原为 1.5。若按关节名排除夹爪，它保留绝对量；须核对数据里的名称和 `relative_exclude_joints`。原始状态和动作列序不同的机器人还要确认做差时每列已配对，后续的槽映射来不及修复做错的差。

默认新配置采用 `MEAN_STD`；[本地说明](../../../lerobot/docs/source/lingbot_vla_v2.mdx#L121)指出 RoboTwin 检查点用分位数。恢复处理器时，[加载函数](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L428)把当前配置中的映射片段、图像尺寸与像素预算、文本长度覆盖到已保存的管线，再合并显式覆盖。相机顺序仍要和保存的图像步骤对应。关于相对动作的状态引用，参见 [[algorithms/training/actions|动作表示]]。

## 两条流如何在同一层相遇

这里用发布的 base 配置算一次长度。输入有顶视、左腕、右腕三个位置，任务文本右补到 72。默认开启视觉边界，开启当前与未来查询。令视觉语言主干宽度为 2560，动作流宽度为 768。

### 图文前缀：图像占了多少位置

[图像步骤](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L237)按配置顺序找相机。虽然参数名含 `with_padding`，这里直接把图像缩放到指定的高和宽，默认 $256\times256$；宽幅相机要考虑物体比例的变化。当前帧乘 255 交给图像处理器，返回分块像素、`image_grid_thw` 和相机有效掩码。若某一路缺失，以 $-1$ 填像素，借用第一路可用图像的网格，整路掩掉。全缺会直接报错。任务通过[单轮用户模板](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/processor_lingbot_vla_v2.py#L316)，缺任务键时用通用动作指令。

默认预算下，每相机 $16\times16$ 个图像块经合并得到 $8\times8=64$ 个视觉位置。[embed_prefix](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L862) 为每路各加一个开始和结束标记，接上文本，再附加查询。若每组查询 8 个、两组共享各自的深度与视频任务，则前缀长度为

$$
P=3(64+2)+72+8+8=286 .
$$

少一台腕部相机仍分配 286 个位置，少的是 66 个有效位置。新配置若不开蒸馏，在同样三路图像下则分配 270 个位置。[多轴旋转位置与 DeepStack](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L926) 使用有效图像网格，视觉中间层特征仅加回相应图像位置，边界、缺失视角和文字查询部分填零。后缀的起点取有效前缀三轴位置最大值加一，不能直接拿分配长度 $P$ 当作位置编号。

### 状态和整块动作组成后缀

[embed_suffix](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/modeling_lingbot_vla_v2_base.py#L128) 把 `[B,55]` 状态投成一个 768 维位置。含噪动作 `[B,50,55]` 投成 `[B,50,768]`，与按步广播的正弦时间向量拼成 `[B,50,1536]`，通过两层带 SiLU 的映射回到 768。状态排第一位，后缀长度 $S=51$。默认还用时间向量调制动作层的 [AdaRMSNorm](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/modeling_lingbot_vla_v2_base.py#L42)：

$$
\operatorname{AdaNorm}(h,t)=
(1+\gamma(e_t))\odot\operatorname{RMSNorm}(h)+\beta(e_t).
$$

这样，即使某个含噪坐标数值相同，去噪初期和末期的特征变换也能不同。两条流的残差宽度不同，怎样合做注意力？[双流层](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L442)先各自投影 Q、K、V，再沿序列轴拼接。按默认头配置，联合 Q 形状 `[B,337,32,128]`，K、V 为 `[B,337,8,128]`，每四个查询头共用一组键和值。应用多轴位置旋转和联合注意力后，把结果沿序列切回两段。[Qwen3-VL 文本层](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/qwen3vl_in_vla.py#L221)与[动作分支的 Qwen2 层](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/qwen2_action_expert.py#L312)各自将 $32\times128=4096$ 维输出投回 2560 和 768 维，才能加上各自的输入残差，再进入前馈层。

[可见性规则](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/utils.py#L79)把一维分段标记累加成编号 $g_i$，位置 $i$ 可读 $j$ 当且仅当二者都有效且 $g_j\le g_i$。默认前缀标记全为 1，后缀为 `[1,1,0,…,0]`。于是：

| 发出查询的位置 | 可读内容 |
|---|---|
| 图文和蒸馏查询 | 有效前缀中自身及之前的内容 |
| 状态 | 有效前缀和自身 |
| 任意动作步 | 有效前缀、状态、全部动作步 |

这解释了为什么可以同时更新 50 步，也解释了为什么前缀能在去噪循环外只算一次。若配方设置了[屏蔽未来查询](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L707)，后缀对相应查询列的可见性还会被移除。

## 先算速度损失，再看谁负责这个位置

[FlowMatchingV2.forward](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L991) 在标准槽空间抽取同形高斯噪声 $\epsilon$。本地时间采样有个容易误读的函数名：[sample_beta](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/utils.py#L47) 实际是对两个独立均匀随机数取幂再求比值。令 $U,V\sim\mathcal U(0,1)$，则

$$
t=0.001+0.999\frac{U^{2/3}}{U^{2/3}+V},
\qquad x_t=(1-t)a+t\epsilon,\qquad u_t=\epsilon-a .
$$

这和 [[algorithms/vla/eo1|EO-1]] 的标准 Beta 采样有可算的区别。忽略最后的仿射变换，比值不超过 $1/2$ 的概率为 $\Pr(V\ge U^{2/3})=\int_0^1(1-u^{2/3})\,du=0.4$；标准 $\operatorname{Beta}(1.5,1)$ 在同一点的累积概率是 $0.5^{1.5}\approx0.354$。复现训练时，直接换成同名分布会改变中低噪声样本的比例。

动作头取后缀最后 50 个位置投回 55 维。默认 `L1_fm` 做逐元素绝对误差，`fm` 做平方误差。设 $M$ 是 `joint_mask`，默认的[策略归约](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2206)为

$$
L_{\rm act}=\frac{\sum_{bhd} M_{bhd}|v_{bhd}-u_{bhd}|}
{\max(1,\sum_{bhd} M_{bhd})}.
$$

一条六维样本的分母为 $50\times6=300$。即使空列误差巨大也不会直接进入该和式，但空列仍会加噪并参与动作投影。`joint_mask` 只沿时间复制列选择；这条归约没有合并 `pad.time.action`。若样本末尾十步来自回合边界填充，这十步的六个有效槽仍会计入。排查尾段动作停滞时要同时看采样窗口和列掩码。

### 稀疏专家的选择与加权

[安装 MoE 层](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L182)时，默认把索引 0–35 范围内存在的动作层前馈换成混合专家。每层共享专家中间宽度 704，另有 32 个宽度 512 的路由专家。状态也在后缀中，故每层路由输入有 $T=B(50+1)$ 行。对一行隐状态 $h$，[路由器](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/qwen2_action_expert.py#L230)在浮点 32 位算 $z=Wh$，默认 $s_i=\sigma(z_i)$，选择和混合分别为

$$
K=\operatorname{Top4}(s_i+b_i),\qquad
y=E_{\rm shared}(h)+
\sum_{i\in K}4\frac{s_i}{\sum_{j\in K}s_j}E_i(h).
$$

偏置 $b_i$ 参与入选，权重取未加偏置的分数。例如第五名分数 0.49，加 0.03 后可超过原第四名 0.50，但混合分子仍用 0.49。总路由权重约为 4，外加一条共享支路。每个时间位置独立选择，机器人型号并没有绑定到某个专家。

稀疏选择也有成本。[融合专家实现](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/qwen2_action_expert.py#L124)把 $4T$ 个「位置、专家」配对按专家排序，写入固定 `[32,T,768]` 的缓冲，两次批量矩阵乘后只取有效行按权重累加。单样本 $T=51$，有效配对 204 个，缓冲有 1632 行。容量固定使形状稳定，代价是为填充行预留空间并执行矩阵运算；按 $4/32$ 直接折算耗时会过于乐观。

### 为什么日志还有两项路由损失

[Wu 等人的技术报告](https://arxiv.org/abs/2607.06403)在稀疏 MoE 部分描述跨微批和分布式进程统计负载、据偏差方向更新路由纠正偏置的做法。本地 [Qwen2TokenMoeBlock](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/qwen2_action_expert.py#L204)保留检查点里的偏置缓冲，省去了这套在线更新。默认微调配方另有两项可微损失，不能照搬报告中的负载均衡训练过程。

对每个样本的 51 个后缀位置，令 $p_i$ 为先在全部 32 个专家上归一化 $s$、再按位置平均的概率；$f_i=(32/4)\operatorname{mean}_j\mathbf1[i\in K_j]$ 为相对均匀分配的负载。[序列均衡项](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/moe_loss.py#L61) 与 [router z-loss](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1877) 是

$$
L_{\rm bal}=10^{-3}\operatorname{mean}_{\text{层,样本}}
\sum_i\operatorname{stopgrad}(f_i)p_i,\qquad
L_z=10^{-4}\operatorname{mean}_{\text{层,位置}}
\left(\log\sum_i e^{z_i}\right)^2 .
$$

均匀负载时每个 $f_i$ 约为 1，第一项约为 0.001。设 `sequence_wise_mode=global` 会将整批连成一条序列。`moe_metrics_interval=50` 控制监测频率，损失仍逐批计算。[优化器分组](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2099)仅将 `.mlp.experts.` 参数的默认学习率乘 $\sqrt{32/4}\approx2.83$，共享专家和门控仍在基础组。

## 未来画面究竟去了哪里

这里的深度目标经过两次编码。先从单目图像恢复点图和尺度，再把图像与估计深度一起编码。焦距消元、光轴偏移、视频时间坐标和预热帧的计算见 [[algorithms/vla/lingbot_vla2|视觉蒸馏]]。

技术报告的双查询蒸馏希望当前观测能支持对未来几何和运动特征的预测。使用上面链接的 base 配置时，可以从三条路径查清未来信息的去向。

1. **教师输入**。[图像时间偏移](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/configuration_lingbot_vla_v2.py#L352) 为 `[0,49]`。五维图像进处理器后，第一路实际存在的相机首尾两帧存入 `teacher_images`，所有学生视角只取索引 0。训练首次用到时[延迟创建冻结教师](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2231)。缺教师帧会报错。深度路径用 MoGe-2 生成深度，清掉非有限值，再给 LingBot-Depth 提取特征；DINO-Video 在该配方下读 `[当前, 当前, 未来]`，首帧重复用于预热。若数据帧率为 30，有效采样率是 $30/49$，见[教师目标](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1998)和[帧率换算](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2067)。
2. **学生查询**。[查询构造](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L680)把每组 256 行可训练嵌入分成 8 组，每 32 行求均值。当前深度与视频分别池化后拼接，再投到 2560 维；未来同理。共享后只追加 $8+8$ 个位置。推理保留这些可学习向量，读入的是当前图像和任务。若去掉 `align_params`，会连查询本身和相应模块一起移除。
3. **特征回归**。[蒸馏头](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/model_core/align_heads.py#L90)用查询与上下文做重采样。[损失实现](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L720)默认从首个视觉开始标记后截 64 个图像位置，结合对应查询恢复教师特征。该配方的当前和未来深度用 Smooth L1，两个视频项各用均方误差加 $0.2(1-\text{平均余弦相似度})$。四项的外部权重各为 0.004。未来分支切断了直接送往相应头的图像特征梯度，查询仍能传递训练信号。

这里存在一个相机顺序边界：教师选第一路**存在**的相机，学生头按固定首段切片。如果缺顶视而仅有腕部相机，普通图像路径可以补空槽，教师与学生直接读取的视角却会错位。使用该蒸馏配方时，首个配置视角、视觉边界和网格大小应一起核对。

总目标为 $L_{\rm act}+L_{\rm bal}+L_z+\sum_j\lambda_jL_j$。日志中的蒸馏分项取乘外部权重之前的值。即使 `reduction="none"` 返回每样本一个数，按样本单独归约的也只是动作部分；路由和蒸馏标量会广播加到每一行。用这些返回值给样本重加权时要计入这个差别。

## 一次部署调用：缓存、去噪和还原

[sample_actions](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1114) 强制 `use_cache=True`。先计算图文与查询前缀，按层存 K、V。之后每一轮 [predict_velocity](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1825) 只生成状态和含噪动作的后缀，将前缀键值与本轮后缀键值[临时拼接](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L330)。上例注意力掩码由训练的 `[B,337,337]` 缩为 `[B,51,337]`。普通循环复用位置、旋转因子和掩码，从 $x_1=\epsilon$ 起默认做十次 $x\leftarrow x-v_\theta/10$。

启用 RTC 且有上一块剩余动作时，[引导路径](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L1178)让每轮速度经过 `denoise_step`，传入延迟与旧块。此时绕开整段去噪 CUDA 图，前缀缓存仍可用。剩余动作应与当前采样同处归一化的 55 维空间。把已发给六维机器人、已经反归一化的命令直接传回来会同时破坏维度和单位。

[predict_action_chunk](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2247)交出 `[B,50,55]`；逐步接口排队前 `n_action_steps` 步，每次弹出 `[B,55]`。直到执行逆映射和反归一化后才得到 `[B,6]`。若只有夹爪异常，先核对第 28 列及其反向来源；若只在缺相机时退化，沿视角掩码和蒸馏首段查；若各动作维都出现等比例偏差，优先核对检查点统计量与相对动作开关。这些现象分别对应控制路径上的三个可观测中间结果。
