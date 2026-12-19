# NAT-VLA：生成几个动作词元后，机器人就能执行第一步？
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/wallx|下一章：WALL-X]]

同样是把 32 步动作写成离散词元，生成到一半能否先执行前八步？关键在于：**所有会改变前八步的码都要先到达，而且解码器只能向过去看**。NAT 的默认动作分词器把单组动作写成 14 个词元。第 4 个词元到达时，前 8 步已经确定；此后第 7、11、14 个词元分别让可用范围扩大到 16、24、32 步。换成 14 维双臂动作，首步却要等到第 28 个词元。差别来自分组顺序。

这里跟踪 LeRobot 0.7.2 的 `NATVLAPolicy`。沿途有两种分词器：LFM2-VL 的处理器把图像和指令变成条件；独立的 `NATTokenizer` 把连续动作变成监督标签，又在控制时把生成的码还原成动作。要比较整块频域压缩的时序约束，可对读 [[algorithms/vla/fast|FAST]]。

## 先对齐三个坐标：物理量、量化码和词表行

[配置与特征检查](../../../lerobot/src/lerobot/policies/nat_vla/configuration_nat_vla.py#L36)要求至少一台相机和 `action`，动作归一化必须用 `MIN_MAX`。假设某关节动作范围是 $[0,100]$，数据值 75 进入编码器前约为 $2(75-0)/100-1=0.5$。编码和解码两端都钳到 $[-1,1]$，输出再按动作统计量反变换。训练和部署若用两套物理范围，即使码完全相同，控制器收到的数值也会变化。状态默认走分位数归一化，可以省略。

[输入管线](../../../lerobot/src/lerobot/policies/nat_vla/processor_nat_vla.py#L51)先重命名、加批次、移设备、归一化，再构造图文输入。相机按 `config.image_features` 的顺序排。两条样本、两个相机时，图像序列依次是样本 0 的两幅、样本 1 的两幅；像素乘 255、舍入、裁剪后转成字节。处理器生成图像占位文本，同时保留 `pixel_values`、`pixel_attention_mask` 和 `spatial_shapes`。每条提示包含相机编号、任务、可选 `setup`、状态和 `control_mode`，以 `action_output, action_start` 收尾。左侧补齐使最后一个有效位置在整批对齐。见 [prompt_tokens](../../../lerobot/src/lerobot/policies/nat_vla/processor_nat_vla.py#L137)。

设原文本词表大小为 $V$，状态分箱数为 $S=256$。[Vocabulary](../../../lerobot/src/lerobot/policies/nat_vla/processor_nat_vla.py#L218) 在原表后顺序分配：

| 内容 | 编号 |
|---|---|
| setup、control、state 各一对边界 | $V$ 到 $V+5$ |
| 状态箱 | $V+6$ 到 $V+5+S$ |
| `action_output`、`action_start`、`action_end` | $V+6+S$ 到 $V+8+S$ |
| 动作量化码 $c$ | $V+9+S+c$ |

归一化状态 $s$ 经 [state_bin_indices](../../../lerobot/src/lerobot/policies/nat_vla/processor_nat_vla.py#L254) 处理，非数替换为 0，正负无穷替换为两端，再计算 $\operatorname{round}((\operatorname{clip}(s,-1,1)+1)(S-1)/2)$。例如 $s=1$ 对应箱 255，词表行 $V+261$；动作码 0 则用 $V+265$。改 `state_bins` 会同时平移动作起点，已有权重与处理器需要保持一致。

## 32×7 怎样变成 14

以下取[配置锁定的分词器版本](https://huggingface.co/ahad-j/nat-tokenizer-h32-l4-c6400/blob/daee61dc36d74129d7bf3e823871d3e8b3c5fa85/config.json)。设批量 $B$、步数 $H$、动作宽度 $D$、组宽 $W$，分组数 $G=\lceil D/W\rceil$。[编码入口](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L30)在最后一维补零到 $GW$，把每组并入批次，再按时间优先展平：

$$
[B,H,D]\to[B,H,G,W]\to[BG,H,W]\to[BG,1,HW].
$$

每步七个标量相邻。默认 $H=32,W=7$，一组长 224。[因果卷积编码器](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L136)先映射到 32 通道，两级残差与步幅卷积按 8、7 降采样，长度 $224\to28\to4$，通道 $32\to64\to128$。单向 LSTM 的输出与输入相加，再卷积至 `[BG,512,4]`。每个潜变量新增覆盖 $8\times7/7=8$ 步，历史信息可以跨段传递。若降采样乘积不能被组宽整除，或整块不能分成整数个潜变量，构造时直接报错。

### 按残差量化，按开始时间发送

[MultiScaleFSQ](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L186) 在四个阶段依次使用跨度 $s=(2,1,1,1)$。令 $R_0$ 是编码结果，$P_j,Q_j$ 是阶段 $j$ 的输入、输出投影，$U_s$ 把每项沿时间重复 $s$ 次。FSQ（有限标量量化）将投影后的每个坐标分别限制在有限个等级上。编码递推为

$$
q_j=\operatorname{FSQ}\!\left(P_j\operatorname{AvgPool}_{s_j}(R_j)\right),
\qquad R_{j+1}=R_j-U_{s_j}(Q_j q_j).
$$

第一阶段用两个潜变量的平均值表达粗尺度变化，后面三个阶段分别修正逐段残差。解码只需把各阶段重建项相加。每阶段有五个标量量化轴，等级数为 $(8,8,5,5,4)$。实现先对投影作带偶数等级偏移的双曲正切限幅、舍入，再把量化值移成从零开始的数字 $d_i$。混合进制编号是

$$
c=6400j+d_0+8d_1+64d_2+320d_3+1600d_4 .
$$

例如第二阶段 $j=1$ 的数字 $(1,2,0,1,0)$ 得 $c=6737$。单阶段有 $8\cdot8\cdot5\cdot5\cdot4=6400$ 个组合，动作词表共 25,600 行。**词表大小和每块码数是两个量**：每组只发 $4/2+4+4+4=14$ 个码。

编码时先完成整个粗尺度。发送时 [token_order](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L197) 将 `(起始潜变量, 阶段, 阶段内位置)` 排序：

| 起始潜变量 | 此时发送的阶段 | 累计词元 | 已能解码的步（从 0 计） |
|---|---|---:|---|
| 0 | 0、1、2、3 | 4 | 0–7 |
| 1 | 1、2、3 | 7 | 0–15 |
| 2 | 0、1、2、3 | 11 | 0–23 |
| 3 | 1、2、3 | 14 | 0–31 |

第一枚粗码同时参与潜变量 0 和 1。虽然编码它要用到后半段信息，**收到这个码后**，后发的细码只会修改它们各自覆盖的段。因而“前缀可解码”与“用八步原始动作重编码就能得到原块前四码”是两回事；后者还缺粗码所需的另外八步。

### 未来补零为何不会改写已交付的动作

[decode](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L70) 把未到的词元位置补为编号 0，再按阶段减去编号偏移、裁到本阶段范围、拆回各进制位。编号 0 本身可以解出非零特征。保持前缀稳定靠的是依赖方向：

1. 涉及当前潜变量的所有尺度已收齐，未来的新码从更晚位置开始。
2. [ActionDecoder](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L238) 的残差卷积、ConvNeXt 深度卷积只读当前和过去；注意力只允许 $0\le i-j<\text{context}$。默认窗口为 8，覆盖本块内的全部过去。
3. [PerTimeGroupNorm](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L294) 把时间并入批次，每个位置独立归一化。若把未来位置一起算均值，即使卷积全是因果的，补零内容也会改变早期输出。

最后每个位置线性输出 56 个标量，恢复 `[B,32,G×7]`，再去掉多余列。[StreamingDecoder.push](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L113) 在累计数量到达表中边界时重解当前前缀，只交付新增的时间片。这个设计用重复解码换取较早的首步。

## 训练到底在拟合什么

[策略构造](../../../lerobot/src/lerobot/policies/nat_vla/modeling_nat_vla.py#L59)读入并冻结浮点 32 位动作分词器，按动作码数扩充 VLM 词表。输入嵌入的梯度钩子清零原文本行，保留新增行的梯度；其他可训练参数仍参与优化。视觉塔和投影器单独用默认 $2.5\times10^{-5}$ 学习率，其余默认 $5\times10^{-5}$。新建策略从指定 VLA 权重初始化时，刻意保留配置选中的动作分词器。换分词器时除时域和词表形状，还应核对**同一编号所代表的动作**；相同词表大小不能保证码义相同。

[forward](../../../lerobot/src/lerobot/policies/nat_vla/modeling_nat_vla.py#L139) 把动作编码结果加上词表偏移，再接 `action_end, EOS`。提示本身已有 `action_start`。从 `action_output` 对应的隐状态起，向右错一位监督 `action_start`、所有动作码、`action_end`、`EOS`，单组共 17 个目标。训练的交叉熵在完整词表上计算。

`pad.time.action` 的真值表示填充步。[tokens_with_actions](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L92) 先在每八步内求“有真实步”，再对每枚码覆盖的潜变量求“有真实段”，最后复制给所有列组。只要粗码覆盖范围含一条真实动作，粗码就参与损失。三个边界目标始终有效。设有效标记 $m_{bi}$、$n_b=\sum_i m_{bi}$、词表 logits 为 $\ell_{bi}$，则

$$
w_{bi}=\frac{m_{bi}}{\sqrt{n_b}},\qquad
L=\frac{\sum_{bi}w_{bi}\big[-\log p(y_{bi})+
10^{-4}(\log\sum_k\exp\ell_{bik})^2\big]}{\sum_{bi}w_{bi}}.
$$

第二项是 `z_loss`，约束 logits 的对数归一化常数。若一条样本只有前 8 步有效，它有 4 个动作目标加 3 个边界目标，样本总权重是 $\sqrt7$；完整样本是 $\sqrt{17}$。填充只调整监督权重，编码前整块动作仍参与量化，尤其会影响跨越真实段和填充段的粗码。

## 同一串码，两种执行时钟

[stream_action_chunk](../../../lerobot/src/lerobot/policies/nat_vla/modeling_nat_vla.py#L225) 开线程贪心生成，把动作起始行之前的分数设成负无穷。生成量由需要的码数决定，训练过的结束标记在这里也被屏蔽。钩子屏蔽的是非动作行；阶段范围由解码端裁剪。[ActionStreamHook](../../../lerobot/src/lerobot/policies/nat_vla/modeling_nat_vla.py#L266) 跳过第一次收到的提示，后续每枚码减去词表偏移送入解码器，新增动作通过条件变量唤醒调用方。如果所需步还没到，调用方等待；生成提前结束时会传播后台错误或报缺步。

- **逐步调用**：[select_action](../../../lerobot/src/lerobot/policies/nat_vla/modeling_nat_vla.py#L199) 只等所请求的那一步。`n_action_steps=10`、无重叠时，单组生成 7 枚码，解出 16 步，实际消费 10 步后用新观测重开一块。`reset` 等待现存线程退出，清空两条流和步计数。
- **整块调用**：[predict_action_chunk](../../../lerobot/src/lerobot/policies/nat_vla/modeling_nat_vla.py#L172) 等生成线程结束，再统一解码；请求 `steps=10` 返回 `[B,16,D]`。若 $D=14$，码按列组整组串接，第二组的前八步尚未就绪时无法组装完整动作。[token_count](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L84) 对多组一律要求完整 28 枚码，返回 32 步，策略也关闭词元前缀 RTC。

### 用仍在执行的动作续写

设 $D=7$、`n_action_steps=16`、`rtc_steps=8`。首次生成 7 枚码。请求第 8 步（从 0 计）时，策略收集原块的第 8–15 步，用当前观测发起下一块。它把这八步的末步重复到 32 步，[重编码并取前四码](../../../lerobot/src/lerobot/policies/nat_vla/nat_tokenizer.py#L101)，接在新提示后。下一块共需覆盖 $8+16=24$ 步，需 11 枚码，实际再生成 7 枚。交接时跳过已经执行的八步，从新块索引 8 开始取。重编码含有量化误差，前缀提供连续性条件；若下一段迟到，取动作仍会等待。

这里有一个[部署文档](../../../lerobot/docs/source/nat_vla.mdx#L57)值得结合源码计算的边界。分词器确实能给出 24 步前缀，但固定重叠量 $r$ 和执行量 $n$ 还要满足[配置条件](../../../lerobot/src/lerobot/policies/nat_vla/configuration_nat_vla.py#L68) $r\le n\le32-r$，所以 $r\le16$。再取整段边界，正值只剩 8、16。`rtc_steps=24` 没有可行的 $n$。

整块入口另看运行时的 `inference_delay`。延迟 9 步时向上取 16，要求旧块还剩至少 16 步且请求长度大于 16；否则按无前缀生成。它返回包含重建前缀的整段，外层调度负责对齐。对比 [[algorithms/control/rtc|实时分块]] 中连续速度场的引导，这里的约束只在生成前写入一次。

## 论文的训练范围与选型

[Jawaid、Swerdlow 与 Xiang 的 NAT 论文](https://arxiv.org/abs/2611.28873)分别研究跨本体动作分词器的重建训练，以及把码接到自回归策略后的控制表现。论文中编码器、量化器和解码器用动作重建均方误差共同训练；本地策略直接加载这套表示，优化的是图文条件下的词元预测。若真值动作经过编码再解码已经丢失短促夹爪动作，应先查动作范围、组内列序和重建误差。若重建准确而生成偏离，再看提示中的控制模式、相机顺序和码预测。单组、首步时延敏感的任务能用到流式交付；多组任务应按完整生成长度预算控制周期。
