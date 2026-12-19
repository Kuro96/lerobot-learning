# VLA-JEPA：预测器已经按时间遮挡，为什么还能看见未来？
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/world/fastwam|下一章：Fast-WAM]]

设两段示范前两帧完全相同，随后一段向左推杯子，另一段向右推。用前两帧组成的第一个时间块预测下一块，预测器收到的**第一块特征**会相同吗？在 LeRobot 0.7.2 的默认训练路径里，它们可能不同。原因在于视频编码器先看完整段视频，预测器的因果掩码后生效。这个区别直接影响我们怎样解释训练中下降的世界模型损失。

[Sun 等的 VLA-JEPA 论文](https://arxiv.org/abs/2602.10098)将动作学习拆成两个问题：从当前图像和指令提取哪些信息，能解释接下来的视觉变化？怎样用这些信息生成机器人的动作？前者能用无动作标签的视频训练，后者需要动作示范。先沿着一条有标签的示范跟踪两个问题各自的输入。

## 同一句指令的两组读出位置

按[默认配置](../../../lerobot/src/lerobot/policies/vla_jepa/configuration_vla_jepa.py#L33)，从控制时刻 $t$ 开始取 8 帧图像、7 步动作。每台相机给出 `[B,8,3,H,W]`。[策略适配器](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L467)分出两路：逐相机的第 0 帧交给 Qwen3-VL；训练世界模型时，另将各视角对齐到相同尺寸，叠成 `[B,V,8,3,H,W]` 交给视频处理器。带时间维的机器人状态也取第 0 项。这里时间向未来延伸，取 `-1` 会把示范末尾的状态送进动作头。

```mermaid
flowchart LR
    I[多视角当前帧和指令] --> Q[Qwen3-VL]
    Q --> L[三组潜在动作位置]
    Q --> E[具身动作位置]
    V[训练视频] --> J[无梯度的 V-JEPA2]
    J --> C[上下文特征]
    J --> Y[右移一块的目标]
    L --> P[按时间块预测]
    C --> P
    P --> W[特征 L1]
    Y --> W
    E --> A[动作 DiT]
    S[当前状态和加噪动作] --> A
    A --> F[速度 MSE]
```

[提示构造](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L136)把两类占位符放进同一个[多模态消息](../../../lerobot/src/lerobot/policies/vla_jepa/qwen_interface.py#L84)。令视频帧数为 $F$，编码器每个时间块覆盖 $u$ 帧，$M=\lfloor F/u\rfloor$。默认 $F=8,u=2$，对应 4 个时间块、3 次转移。

| 读出位置 | 默认形状，$D_q$ 为 Qwen 宽度 | 谁使用它 |
|---|---|---|
| `<\|action_i\|>`，每个转移编号重复 8 次 | `[B,24,Dq]` | 世界预测器每块取 8 个条件向量 |
| 后面的 `<\|embodied_action\|>`，重复 32 次 | `[B,32,Dq]` | 动作头的交叉注意力 |

潜在动作来自 Qwen 对占位符的隐藏状态，示范的 7 维动作标签只参与动作分支。具身动作位置排在潜在动作位置之后，可以通过语言模型的因果注意力读取前面的表示。两条损失因而都能改变共享主干。世界预测器输出的图像特征只用于计算损失；[[algorithms/world/lawam|LaWAM]] 则把预测图作为视觉子目标直接送进动作头。

读检查点时还会遇到第三个数：[`expand_tokenizer`](../../../lerobot/src/lerobot/policies/vla_jepa/qwen_interface.py#L47) 按 `chunk_size × 4` 注册带编号的动作符号。默认注册 28 种，示例消息实际只用了其中 3 种，每种重复 8 次。注册数量影响词表容量，重复次数影响前向序列长度。

[实际读出](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L153)挂在最后一个解码块，取最终 RMSNorm **之前**的输出，按输入 ID 找到两组位置。这样沿用训练时的特征尺度，还跳过整段词表投影。假设批量 8、序列长 1,400、词表 151,936，单个 BF16 logits 张量就要 $8\times1400\times151936\times2$ 字节，约 3.17 GiB。直接取隐藏状态省下的是这个临时输出；检查点仍有语言头的权重。

## 多视角如何对齐成一个预测目标

设每个视角每个时间块有 $P$ 个空间位置，特征宽度 $D_v$。取两台相机、两条样本、编码器输入边长 256、空间块边长 16、$D_v=1024$ 做算例。每块有 $P=16^2=256$ 个位置。[构造预测器](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L107)时，输入和输出宽度是 $V D_v$，内部宽度是 $D_v$。

1. 按样本再按相机展平，视频编码器输出 `[4,1024,1024]`。第 0 到 3 行依次为样本 0 的两台相机、样本 1 的两台相机。
2. [恢复视角维](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L227)，从 `[B,V,MP,Dv]` 转成 `[B,MP,V,Dv]`，再拼到 `[2,1024,2048]`。若按批量轴对半切再拼通道，会把两个样本的同一台相机拼在一起；形状仍然正确。单样本调试很容易漏掉这个错误。
3. [错开一个时间块](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L275)：输入取块 0、1、2，目标取块 1、2、3，两者都是 `[2,768,2048]`。每个位置使用示范的历史特征，训练一次并行完成三个预测。块 1 的输入来自编码器，因而前一步预测误差不会递推进去。
4. [预测器](../../../lerobot/src/lerobot/policies/vla_jepa/world_model.py#L411)分别投影两类向量，每块按「8 个潜在动作位置、256 个图像位置」拼接，得到 `[2,792,1024]`。经过默认 12 层、8 头的 Transformer 后，删掉每块前 8 项，把图像位置投影回 2048 维，与目标逐元素求平均绝对误差。

按通道合并保留了同一空间索引在两个视角下的描述；两台相机的同一索引可能指向不同物体，几何对应要由模型学习。此例若改成按序列拼图像，序列将长到 $3(512+8)=1560$，每头稠密注意力的分数项数约增至 $(1560/792)^2=3.88$ 倍。现有方案把开销转到输入输出投影上。以 FP32 计，`[2,768,2048]` 的预测张量自身占 12 MiB；`[792,792]` 的布尔掩码按每元素 1 字节约占 0.60 MiB。分数项数描述运算规模，实际峰值还包括中间激活与反向传播。

视角数还是权重形状的一部分。[`num_world_model_views`](../../../lerobot/src/lerobot/policies/vla_jepa/configuration_vla_jepa.py#L181)默认回退到配置中的 `jepa_tubelet_size`，通常为 2；[不足时复制第一路，多余时截断](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L246)。单相机因此能沿用双视角预测器，但复制来的第二路提供相同的观测。Qwen 侧仍按输入相机列表构造消息。

## 一个因果掩码能保护哪一段计算

[掩码构造](../../../lerobot/src/lerobot/policies/vla_jepa/world_model.py#L24)以时间块为单位。令行表示查询，列表示可读的键，1 表示可见；每个格子对应 $264\times264$ 个位置对：

$$
M_{\rm pred}=
\begin{bmatrix}
1&0&0\\
1&1&0\\
1&1&1
\end{bmatrix}.
$$

同一块内图像与动作位置互相可见。第一个查询块只读第一块，问题在于第一块的内容由谁产生。设 $E_i(X)$ 是视频编码器在第 $i$ 个位置的输出，原始帧从 0 编号。比较[两条路径](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L264)：

| `causal_world_model_context` | 三个输入块的原始帧范围 | 三个监督目标 | 编码器调用 |
|---|---|---|---|
| `false`，默认 | 均来自 0–7 的一次双向编码 | 全片的块 1、2、3 | 1 次 |
| `true` | 0–1、0–3、0–5，各取最后一块 | 同上 | 1 次全片加 3 次前缀 |

默认第一块是 $E_0(X_{0:8})$，后续帧可经编码器内的注意力改变它。按时间遮挡发生在这之后。开启[前缀重算](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L210)后，第一块变成 $E_0(X_{0:2})$，开头那对示范在相同确定性编码下就给出相同输入。目标仍用全片特征，视频编码过程都停止梯度。停止梯度控制参数更新，前缀截断控制可以读到的信息。

计算代价也可分开估计。按帧数，处理量从 8 变成 $8+2+4+6=20$；若只计空间块数固定时全注意力的两两配对，比例为 $(4^2+1^2+2^2+3^2)/4^2=1.875$。各前缀依次执行，调用次数、总计算量和峰值内存是三个不同指标。

论文方法部分强调潜在动作只看初始观测，采用时间因果预测与教师强制。这里 Qwen 的输入满足初始观测条件；若研究问题是「历史视觉特征能否独立预测未来」，还需控制编码器这条旁路。复现实验时也要记录 [`world_model_rope_legacy`](../../../lerobot/src/lerobot/policies/vla_jepa/world_model.py#L42)：新版为旋转坐标对重复同一频率，旧版重复整组频率。[兼容说明](../../../lerobot/docs/source/policy_vla_jepa_README.md#L19)指出两者权重形状相同，继续训练时的预测值和损失却可不同。

## 动作头究竟学什么

对归一化示范 $a$ 和高斯噪声 $\epsilon$，[训练使用噪声在零端的约定](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L188)：

$$
x_\tau=(1-\tau)\epsilon+\tau a,\qquad
v^\star=a-\epsilon,\qquad
\tau=\frac{0.999-b}{0.999},\quad b\sim{\rm Beta}(1.5,1).
$$

[`sample_time` 与动作头](../../../lerobot/src/lerobot/policies/vla_jepa/action_head.py#L265)将 $\tau$ 乘 1000 转为整数时间标记。默认 DiT-B 内宽 $12\times64=768$。有状态时，查询序列为 1 个状态位置、32 个可学习的 `future_tokens` 和 7 个加噪动作位置，共 40 个；另一套来自 Qwen 的 32 个具身动作向量是交叉注意力的键和值。两组「32」各有参数来源。16 层中[偶数层做交叉注意力，奇数层做自注意力](../../../lerobot/src/lerobot/policies/vla_jepa/action_head.py#L159)，最后只解码末尾 7 个位置的速度。

[动作分支](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L316)将每条示范重复 8 次，分别抽噪声和时间。例中动作从 `[2,7,7]` 扩为 `[16,7,7]`，Qwen 和视频分支仍处理原批量。动作损失按 `pad.time.action` 排除填充步；若两条示范各有 7、3 个有效步，每次抽样的全局均值分母是 $(7+3)\times7=70$。`reduction="none"` 则先分别除以 49 和 21，再按 `[8,2]` 还原重复批次并沿第 0 维平均。这两种归约对短片段的相对权重不同，见 [[algorithms/reward/weighting|逐样本加权]]。世界分支的 L1 沿全部位置和通道平均，动作填充掩码没有传给它。

[原生模型的分支](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L346)把论文式 (5)、(9) 落到具体的归约与权重上：

$$
\mathcal L=
\begin{cases}
\mathcal L_{\rm FM}+0.1\,\mathcal L_{\rm L1}, & \text{有动作，世界模型开启}\\
\mathcal L_{\rm L1}, & \text{仅视频，世界模型开启}\\
\mathcal L_{\rm FM}, & \text{有动作，世界模型关闭}.
\end{cases}
$$

例如动作 MSE 为 0.40、特征 L1 为 0.60 时，[策略日志](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L536)里的 `wm_loss` 是 0.06，总损失 0.46；移除动作后，同名字段是 0.60。原生前向支持缺少动作的批次，标准策略[构造配置仍要求动作输出规格](../../../lerobot/src/lerobot/policies/vla_jepa/configuration_vla_jepa.py#L202)。复用论文的无标签阶段时要分别核对数据批次与策略规格。`freeze_qwen=true` 会[自动关闭世界模型](../../../lerobot/src/lerobot/policies/vla_jepa/configuration_vla_jepa.py#L160)，此时仅视频批次只会返回零。

## 一次部署调用留下了什么

[`predict_action_chunk`](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L552)用当前帧构造输入，提示里仍有潜在动作占位符，只收集具身动作向量。动作从 `[B,7,7]` 噪声开始，[四次 Euler 更新](../../../lerobot/src/lerobot/policies/vla_jepa/action_head.py#L345)按时间标记 0、250、500、750 各前进 $1/4$。`select_action` 取块开头的 `n_action_steps` 项排队，默认连续消费 7 步。若夹取接触瞬间需要更快纠偏，缩短执行步数会提早重读相机，代价是更频繁调用主干。

这里没有按候选动作模拟多条轨迹再打分的环节；需要显式滚动规划时可对照 [[algorithms/rl/tdmpc|TD-MPC]]。若部署预算紧张，还要区分跳过前向与释放权重：`enable_world_model=true` 仍会在初始化时加载视频编码器与预测器。关闭后[观测索引缩为 `[0]`](../../../lerobot/src/lerobot/policies/vla_jepa/configuration_vla_jepa.py#L259)，提示长度改由配置中的 `jepa_tubelet_size` 推出；复用原检查点时应保留训练时的分块设置。动作后处理的裁剪、反归一化和可选夹爪阈值则在[处理器](../../../lerobot/src/lerobot/policies/vla_jepa/processor_vla_jepa.py#L254)完成。
