# 多任务 DiT：换了指令，哪一步动作会跟着变？
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/imitation/index|模仿学习卷]] · [[algorithms/imitation/dagger|下一章：DAgger]]

桌上同时摆着红杯和蓝杯。第 0 帧指令是“拿红杯”，第 5 帧改为“拿蓝杯”。如果一直调用 `select_action`，使用默认参数且中途没有重置，**第 24 帧才会用当时的指令重新生成动作**。若指令只在第 5 帧短暂出现，下一次生成甚至看不到它。

这件事把 Multi-Task DiT 的三条路径串了起来：任务字符串怎样还原到每个样本，观测与语言怎样调制一整段动作，以及每次什么时候重新运行生成器。要判断策略是否学会听指令，先找到新指令首次进入网络的时刻。

## 从第 0 帧追到第 24 帧

设 $O$ 为观测长度，$H$ 为生成长度，$R$ 为执行长度。[本地默认配置](../../../lerobot/src/lerobot/policies/multi_task_dit/configuration_multi_task_dit.py#L33)是 $O=2,H=32,R=24$。[训练窗口](../../../lerobot/src/lerobot/policies/multi_task_dit/configuration_multi_task_dit.py#L254)相对当前帧 $t$ 取观测 $[-1,0]$，动作 $[-1,0,\ldots,30]$。推理时完整样本形状为 $[B,32,D]$，其中 $D$ 为动作维数。[执行切片](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L135)从 $O-1=1$ 开始，取 `[:,1:25]`，对应 $t$ 到 $t+23$。在 30 Hz 下，计划更新间隔约为 0.8 秒。

| 控制帧 | 观测缓存 | 动作与语言的关系 |
|---|---|---|
| 0 | 复制首帧得到 `[0,0]` | 用“拿红杯”采样，执行首条，余 23 条 |
| 5 | `[4,5]` | 仍弹出第 0 帧计划中的命令；语言不进历史队列 |
| 23 | `[22,23]` | 弹出原计划的最后一步 |
| 24 | `[23,24]` | 用当前任务字符串和两帧观测重新生成整段 |

[reset](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L149)创建状态、动作及可选图像队列。[select_action](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L183)先组装图像、更新历史，再检查是否需要预测。只有队列为空才调用 `predict_action_chunk`，后者进入评估模式，把批次中的状态和图像替换成堆叠的队列，保留当前批次的语言字段。刚重置就直接调用这个预测入口，会尝试堆叠空队列。若任务切换时主动重置以丢弃旧命令，[首次填充](../../../lerobot/src/lerobot/policies/utils.py#L39)也会重复当前帧，短时速度线索随之丢失。

训练数据另有一个容易和执行切片混淆的数字。`drop_n_last_frames` 未显式指定时，[构造配置会计算](../../../lerobot/src/lerobot/policies/multi_task_dit/configuration_multi_task_dit.py#L117) $H-R-O+1=7$。这正好等于执行段之后剩下的生成位置数。它控制采样器丢弃的回合末尾起点，最后一个保留起点仍可能需要填充。对比 [[algorithms/imitation/diffusion|一维 U-Net 扩散策略]] 时，后者的同名字段是固定值 7，调整窗口后两者可能分开。

## 四条样本为何只有两行语言输入

训练入口 [forward](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L201) 接收已经处理过的批次，先把多路图像堆叠，再调用 `ObservationEncoder.encode`，最后由目标对象计算损失。追语言要再往上游看一层。

[预处理链](../../../lerobot/src/lerobot/policies/multi_task_dit/processor_multi_task_dit.py#L125)在补批轴之后、迁移设备与归一化之前处理文本。`DedupTaskTokenizerProcessorStep` 从[补充数据中取任务字符串](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L124)，按第一次出现的顺序去重，缓存每个字符串的词元编号与注意力掩码。假设批次按顺序是：

```text
任务       = [拿红杯, 拿蓝杯, 拿红杯, 拿红杯]
去重任务   = [拿红杯, 拿蓝杯]
row_index  = [0, 1, 0, 0]
```

批量 $B=4$，独立字符串数 $U=2$。按[默认最大长度 77](../../../lerobot/src/lerobot/policies/multi_task_dit/configuration_multi_task_dit.py#L89)，`observation.language.tokens` 和 `attention_mask` 各为 $[2,77]$，`observation.language.row_index` 为 $[4]$。[文本编码器](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L248)冻结 CLIP 文本模型，取 `pooler_output`，再通过可训练的线性层投影到 $d=512$ 维。随后[按行号还原](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L396)为 $[4,512]$，沿观测时间轴复制为 $[4,2,512]$。

因此缓存的是分词结果，文本模型每批仍处理 $U$ 行；同一指令的三条轨迹各自贡献动作损失，梯度会汇入共享的文本投影。打乱样本顺序时要同步打乱 `row_index`，直接用四行的样本索引重排两行词元会错配。在线换指令时，送入两帧历史的也是同一个**当前**文本向量。

还有两个可定位的输入问题：

- [缓存实现](../../../lerobot/src/lerobot/policies/multi_task_dit/processor_multi_task_dit.py#L65)只对缺失字符串分词，再把缓存中的各行直接堆叠。若把固定长度改为 `longest`，先后两个批次新出现的字符串可能被填充到不同长度，日后同批出现时就无法堆叠。固定长度让跨批缓存保持相同宽度。
- 条件宽度在建模时已计入文本；绕开处理器且省略词元时，`encode` 会跳过文本拼接，随后调制层输入宽度不足。即使只训练单一任务，也应给每条样本提供一致的任务描述。状态同理，`encode` 一开始就读取 `batch[OBS_STATE]`。相关字段的归属见 [[architecture/language|语言输入与处理器]]。

## 相机和文本都去哪里了

取两台相机 $N=2$，机器人状态维数 $S=7$，动作维数 $D=7$。默认共享视觉编码器，先把 $[B,O,N,3,h,w]$ 展成 $[BON,3,h,w]$。有配置时先缩放，再做训练随机裁剪或评估中心裁剪。每台相机独立建模时改按机位拆成 $N$ 组 $BO$ 张图像，最后仍按机位顺序拼接。见[图像预处理](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L317)和[两种编码路径](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L367)。

默认 [CLIP ViT-B/16 配置](https://huggingface.co/openai/clip-vit-base-patch16/blob/main/config.json) 的视觉隐藏宽度 $V=768$，文本隐藏宽度 512。[视觉分支](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L230)取 `last_hidden_state[:,0]`，每幅图只留下一个 CLS 向量。动作 Transformer 的序列长度始终是 $H$。空间图块和语言词元都已在各自编码器内汇总。

| 中间量 | 本例形状 | 拼接规则 |
|---|---|---|
| 图像 CLS | $[16,768]$ | 4 条轨迹 × 2 帧 × 2 台相机 |
| 每帧视觉特征 | $[4,2,1536]$ | 两台相机沿特征维拼接 |
| 每帧联合条件 | $[4,2,2055]$ | $7+1536+512$，顺序为状态、视觉、文本 |
| 观测条件 $c$ | $[4,4110]$ | 展平观测时间和特征轴 |
| 加入生成时间后的条件 $f$ | $[4,4366]$ | 256 维时间嵌入放在 $c$ 前面 |
| 动作隐藏序列 | $[4,32,512]$ | 每个动作由 7 维线性投影到 512 维 |

由[条件维数计算](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L345)，$c$ 的宽度是 $O(S+NV+d)$。即使共享视觉主干，增加机位仍会扩大每层的条件投影。按默认 6 层、每层输出 $6d$ 个调制系数计算，多一台相机会给这些线性层合计增加 $6\times(2\times768)\times(6\times512)=28\,311\,552$ 个权重。若要比较共享与独立视觉主干，应固定机位数量。

[参数分组](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L113)跳过冻结参数，把视觉编码器的学习率乘以 `vision_encoder_lr_multiplier`。按[默认值](../../../lerobot/src/lerobot/policies/multi_task_dit/configuration_multi_task_dit.py#L71)，视觉主干为 $2\times10^{-6}$，文本投影和动作网络使用 $2\times10^{-5}$。这使视觉表征能随机器人画面调整，冻结的文本模型则保留原来的编码。

## DiT 怎样把同一句话作用到每个动作位置

模型有两种“时间”。动作在序列中的位置 $j$ 表示机器人第几步执行；生成时间 $\tau$ 表示整段动作目前处于哪一级噪声或哪一段流上。前者进入位置编码，后者经[正弦嵌入与 MLP](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L600)生成 256 维向量，与观测拼成 $f$。一次采样内 $c$ 固定，$\tau$ 随迭代变化。

每个 [TransformerBlock](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L561)独立将 $f$ 经 SiLU 和线性层映射为 $6d$ 个量，分给自注意力和前馈网络各一组偏移、缩放和门控。令

$$
M(X;b,s)=(1+s)\odot\operatorname{LN}(X)+b,
$$

则一次块更新是

$$
\begin{aligned}
X'&=X+g_a\odot\operatorname{Attn}(M(X;b_a,s_a)),\\
X''&=X'+g_m\odot\operatorname{MLP}(M(X';b_m,s_m)).
\end{aligned}
$$

每个系数是 $[B,d]$，沿 $H$ 个位置广播。文本通过这些系数影响整个动作段。动作位置之间做双向自注意力；例如第 1 步可以参考当前候选轨迹中第 20 步的姿态。训练时网络读的是带噪轨迹，执行时整段也同时可见。

[AdaLN-Zero 初始化](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L640)把各层调制线性层的权重和偏置归零。初始时 $g_a=g_m=0$，每块是恒等映射；输入和输出投影仍在工作，所以整网初始预测一般有值。此时单独换文字或生成时间，固定带噪输入，输出相同。第一轮反传可以沿残差分支的输出更新门控行；分支内部参数的梯度先被零门控挡住。若要判断语言条件是否生效，应该在训练后的权重上比较。

### 位置编码的两个开关可以同时打开

默认 RoPE 在每头的查询和键上按位置旋转。[旋转代码](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L438)把每头的前后两半配对，因此每头维数必须为偶数；默认 $512/8=64$。对同一频率，旋转后的内积满足 $(R_iq)^\top(R_jk)=q^\top R_{j-i}k$，相对间距由此进入注意力。

[使用文档](../../../lerobot/docs/source/multi_task_dit.mdx#L151)把绝对位置编码描述为会关闭 RoPE。本地[构造器](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L612)独立判断 `use_positional_encoding` 和 `use_rope`。两者为真时先将可学习位置向量加到动作投影，再在注意力里旋转查询和键。若做“只用绝对位置”的消融，应显式把 `use_rope` 设为 `False`。两者都关闭时，各位置共享同一条件且没有位置标识，在评估模式下重排输入动作会相应重排输出，模型失去显式表达先后次序的途径。

## 同一个预测器，两套训练目标

[策略初始化](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L84)根据 `objective` 选择目标对象。两条分支的输入和输出都是 $[B,H,D]$，但网络输出代表的物理量不同。设 $A$ 是归一化示教，$\epsilon$ 是同形标准高斯噪声。令 $m_{bj}$ 表示该时间位置是否计入损失，两条分支都使用

$$
\mathcal L=\frac{\sum_{b,j,d}m_{bj}\big(f_\theta(X_\tau,\tau,c)_{bjd}-Y_{bjd}\big)^2}
{\max(1,D\sum_{b,j}m_{bj})}.
$$

只有打开 `do_mask_loss_for_padding` 且批次含 `pad.time.action` 时才令 $m$ 为有效位置掩码。否则对全部元素取均值。见[扩散分支](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L717)和[流匹配分支](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L785)。例如一个标量序列的平方误差为 $[1,4,9]$，末位是填充，带有效掩码时损失是 $5/2$；缺键时即使开关已开，结果仍是 $14/3$。

### 扩散：从离散的大噪声等级往回走

[DiffusionObjective](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L698)为每条轨迹均匀抽整数 $k$，默认范围是 0 到 99。记 $\bar\alpha_k$ 为调度器的累计保留系数：

$$
X_k=\sqrt{\bar\alpha_k}A+\sqrt{1-\bar\alpha_k}\epsilon,\quad
Y=\begin{cases}
\epsilon & \text{epsilon，默认},\\
A & \text{sample}.
\end{cases}
$$

训练只预测一次。推理从噪声开始，沿[调度器给出的反向时间表](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L727)反复用 `prev_sample` 替换整段动作。默认 DDPM，`num_inference_steps=None` 时沿用 100 步。传入同一个初始 `noise` 后，DDPM 在反向过程中仍会取随机量；要隔离语言变化，可用固定初始噪声的 DDIM，在相同评估条件下成对比较。

### 流匹配：沿连续时间从噪声走向动作

改用 `objective=flow_matching`，令 $\sigma=\text{sigma\_min}$。[本地插值](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L775)和对时间求导的结果为

$$
X_\tau=\tau A+[1-(1-\sigma)\tau]\epsilon,\qquad
Y=\frac{dX_\tau}{d\tau}=A-(1-\sigma)\epsilon.
$$

起点 $X_0=\epsilon$，终点 $X_1=A+\sigma\epsilon$。默认 $\sigma=0$ 时终点为示教。若 $\sigma>0$，训练路径末端保留噪声；本地积分器直接返回终点，也没有使用扩散调度器的 `clip_sample`。动作尺度应结合 [[algorithms/training/normalization|归一化与逆变换]] 检查。

取一个标量 $A=0.7,\epsilon=-0.5,\sigma=0.1,\tau=0.4$。带噪输入为 $0.28+0.64(-0.5)=-0.04$，速度目标为 $0.7-0.9(-0.5)=1.15$。沿这一对端点的直线再走 $0.6$，得到 $-0.04+0.6\times1.15=0.65$，正是 $A+\sigma\epsilon$。单对端点的速度恒定，模型学的却是给定当前位置、时间和观测下的条件平均速度，多条示教对应的平均场一般会弯曲，因此仍需要数值积分。

[时间采样](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L763)也有方向性。默认抽 $u\sim\operatorname{Beta}(1.5,1)$ 后取 $\tau=0.999(1-u)$，所以

$$
\mathbb E[\tau]=0.999\left(1-\frac{1.5}{1.5+1}\right)=0.3996.
$$

反转使训练更常落在靠近噪声起点的一侧。`uniform` 分支直接抽均匀时间。采样时两者都用从 0 到 1 的等距网格，训练时的 Beta 分布只改变监督位置的密度。

## 比较求解器要数网络调用

[流匹配采样](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L796)使用 `num_integration_steps`，默认 100。设步长 $h=1/n$，速度场记作 $v$。Euler 每步调用一次网络，$x\leftarrow x+h\,v(x,\tau,c)$。[四阶 Runge–Kutta](../../../lerobot/src/lerobot/policies/multi_task_dit/modeling_multi_task_dit.py#L841)每步在起点、两个中间估计和终点各调用一次：

$$
\begin{aligned}
k_1&=v(x,\tau,c),& k_2&=v(x+hk_1/2,\tau+h/2,c),\\
k_3&=v(x+hk_2/2,\tau+h/2,c),& k_4&=v(x+hk_3,\tau+h,c),\\
x_{\rm next}&=x+\tfrac h6(k_1+2k_2+2k_3+k_4).
\end{aligned}
$$

给定相同的 4 次调用预算，取示例场 $v(x,\tau)=\tau^2$、初值 $-0.5$。Euler 四步得到 $-0.5+(0+0.25^2+0.5^2+0.75^2)/4=-0.28125$；RK4 一步得到 $-0.5+(0+2\times0.25+2\times0.25+1)/6=-1/6$，恰好等于解析解。这个多项式例子展示了取样位置的作用。实际策略还受速度拟合误差影响，可将 Euler 40 步与 RK4 10 步配对，比较端点偏差、动作接缝和单段延迟。

## 消融：是任务没分清，还是生成时机不对

[TRI 的研究结果](https://www.tri.global/research/careful-examination-large-behavior-models-multitask-dexterous-manipulation)区分了两种比较：预训练后针对下游任务微调，和直接拿多任务预训练权重执行。前者在其实验中持续带来收益；后者相对从头训练的单任务策略，优势并不稳定。若想判断“听错话”是否由任务混合引起，可保留单任务基线，分别报告直接执行和微调后的结果，再做三组更细的对照。

1. **语言能否控制方向？** 在红杯和蓝杯同时可见的相同起始场景，分别从空队列开始，固定历史、评估模式和初始噪声，用 DDIM 或流匹配比较两条指令。记录首次靠近的杯子、最终拿起的杯子和首次方向分离的帧。再把两个目标的位置对调，分辨模型依靠颜色还是固定桌面位置。
2. **旧动作是否挡住新指令？** 固定模型和生成参数，在回合中的同一时刻切换任务，改变 $R$，记录切换到首次重采样、重采样到转向的两个间隔。第一个间隔随队列余量变化，第二个间隔才涉及生成结果和运动响应。
3. **目标还是求解器？** 比较扩散与流匹配时要分别训练，固定数据、权重初始化方案、归一化、执行切片和预测器调用预算。比较 Beta 与均匀采样时也应重训。Euler 和 RK4 之间则可以直接复用同一份速度场权重。不同目标的训练损失单位不同，最终用相同的分任务成功率、错误目标率和延迟比较。

当同一观测对应多个由语言指定的任务时，这条路径让任务直接参与每层动作生成。若失败集中在很小、位置接近的目标，可先核对裁剪后的画面，再考察每幅图只保留一个 CLS 向量的代价；[[algorithms/imitation/act|ACT 的空间特征序列]]提供了另一种保留位置信息的方式。

研究来源见 [A Careful Examination of Large Behavior Models for Multitask Dexterous Manipulation](https://arxiv.org/abs/2507.05331)。[TRI 项目页](https://www.tri.global/research/careful-examination-large-behavior-models-multitask-dexterous-manipulation)描述的系统以 AdaLN 调制扩散 Transformer，预测 16 步、1.6 秒的动作段。[本地说明](../../../lerobot/docs/source/multi_task_dit.mdx#L198)把扩散实现追溯至该研究，将流匹配列为另加的目标，并链接 [Boston Dynamics 与 TRI 的技术文章](https://bostondynamics.com/blog/large-behavior-models-atlas-find-new-footing/)。复现这里的 32 步窗口和两套求解器，应以本地配置与目标类为准。
