# LingBot-VA：想象的未来何时让位给真实观测
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/world/praxis|下一章：Praxis-1]]

`chunk_size=16`，第一次取块却只有 12 步。再过 12 个控制周期，模型已经看过自己预测的 4 个视频潜在帧，也收到了相机拍下的新画面。**下一块注意力读哪一份过去？** 这两个问题有同一个答案：首块要给初始观测留位置，块间要用观测重建历史。LingBot-VA 在每块里先想象视频，再据此求动作；块与块之间用真实反馈纠正想象。

## 从第 0 帧数到下一次决策

设每块有 $F$ 个视频潜在帧，每个潜在帧对应 $P$ 个动作。[默认配置](../../../lerobot/src/lerobot/policies/lingbot_va/configuration_lingbot_va.py#L74)取 $F=P=4$。`chunk_size` 和 `n_action_steps` 都算成 $FP$。推理时每次 `select_action` 调用带来一份新观测，返回一步指令。下表以 LIBERO 单环境为例，$o_j$ 表示已经执行 $j$ 步后拍到的画面。

| 调用时刻 | 收到的观测、模型内部动作 | 队列与历史 |
|---|---|---|
| $j=0$ | 将 $o_0$ 编成初始潜在帧，固定在视频槽 0。动作槽 0 的 4 行固定为零。 | 只将槽 1、2、3 的 12 行入队，返回第一行。完整的 4 槽动作留作反馈。 |
| $j=1,\ldots,11$ | 每次收集一份新观测，继续取队首。 | 执行第 12 步前，队列已取空，缓冲中有 $o_1,\ldots,o_{11}$。 |
| $j=12$ | 先收 $o_{12}$，再把 12 份反馈流式编码为 3 帧，前接初始帧。 | 删除预测缓存，写入 4 个观测潜在帧与 4 槽动作，`_frame_st_id` 从 0 到 4。新块 16 步全部入队，返回第一步。 |
| $j=28$ | 把 $o_{13},\ldots,o_{28}$ 编为 4 帧，与第二块的动作一起回写。 | `_frame_st_id` 到 8，无需再拼首帧。 |

顺序见 [select_action](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L408)、[保留完整动作再裁首槽](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L510)及[回写历史](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L784)。首块的有效长度为 $(F-1)P$。这也给出一个边界：若把 $F$ 设成 1，首块裁完就没有可供 `popleft` 的动作。

关键帧的采样间隔是 $\max(1,\lfloor P/4\rfloor)$，每次依据上一动作在槽内的位置判断是否收帧。默认 $P=4$ 时每步都收。若 $P=8$，每两步收一张，首块 24 步仍收 12 张。训练的[图像与动作索引](../../../lerobot/src/lerobot/policies/lingbot_va/configuration_lingbot_va.py#L170)同样让每槽对应 4 个图像采样点。改成 $P=6$ 时整数除法得到间隔 1，推理每槽收 6 张，而训练仍取 4 张；回写时帧号又按实际编码长度推进。自定义控制频率要一起核对这三处。

## 视频与动作怎样共享一个 Transformer

[训练入口](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L330)从相机片段、`task`、`action` 构造三路输入。VAE 和 UMT5 [按需加载](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L107)，优化器只拿 Transformer 的可训练参数。默认每条样本有两路 `128×128` 图像，各路先独立编码，再在**潜在空间**沿宽度拼起来。这样两台相机各有自己的编码边界。比较 [[algorithms/world/cosmos|Cosmos 3 的像素画布]]，拼接发生的阶段已经改变。

| 数据 | 默认训练形状 | 进入网络的形式 |
|---|---|---|
| 相机 | 每路 `[B,16,3,128,128]`，编码后各 `[B,48,4,8,8]` | 拼为 `[B,48,4,8,16]`，按 `(1,2,2)` 分块，$4\times4\times8=128$ 个 192 维向量 |
| 动作 | `[B,16,7]` | 分为 4 槽、每槽 4 步，散入 `[B,30,4,4,1]`；16 个 30 维向量 |
| 任务 | 每个样本一段文本 | UMT5 的有效输出补零为 `[B,512,4096]`，作为交叉注意力的键和值 |

[动作散布与相机编码](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L361)同时构造动作通道掩码。LIBERO 用 `0…6` 表达末端增量与夹爪；RoboTwin 用 `[0…6,28,7…13,29]` 表达双臂位置、四元数和夹爪。RoboTwin 的两路半分辨率腕部潜变量在上，整幅头部视图在下。推理中两种分辨率各自维护[流式 VAE 的特征缓存](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L646)。原始通道顺序可查[数据布局](../../../lerobot/docs/source/lingbot_va.mdx#L144)。

视频块和动作行各用一个输入投影，映射到 $24\times128=3072$ 维。两路去噪时间嵌入各有参数，随后共用 [30 个 Transformer 块](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L837)。[每个块](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L748)先做受时间调制的自注意力，再对文本做交叉注意力，最后经过带门控残差的前馈层。输出分成视频和动作两个投影头。

同一时刻的多个动作如何区分？[网格构造](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L82)把视频位置写作 $(f,h,w)$，把第 $j$ 个动作写作

$$
\left(f+\frac{j+1}{P+1},-1,-1\right),\qquad 0\le j<P.
$$

因此 $P=4$ 时，四条动作分列在 $f+0.2, f+0.4, f+0.6, f+0.8$。网格还有第 4 行模态编号；[实际旋转位置编码](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L503)读取前三行。动作的负空间坐标、独立嵌入和细分时间共同提供了区分线索。

## 训练时四份序列如何防止偷看答案

如果预测第 2 段动作时能读到第 2 段干净动作，网络可以直接复原目标。若把所有干净动作都遮掉，下一段视频又失去了先前动作的条件。实现同时保留带噪的待预测副本 $N$ 和提供历史的条件副本 $C$，再用块编号精确限制读写。

[forward_train](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L931)先把批次与序列轴展平，然后拼成 `[视频 N | 视频 C | 动作 N | 动作 C]`。单样本有效长度是 $2(128+16)=288$，补到 128 的倍数后为 384。样本编号屏蔽跨样本读取与填充；[交叉注意力掩码](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L413)按每样本固定 512 个文本位置构造，单改 `max_sequence_length` 会让文本长度和掩码脱节。

物理排列与因果顺序由两套索引表达。每次训练[随机选](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L309)分组宽度 $r\in\{1,2,3,4\}$ 和窗口 $W\in[4,64]$ 的整数。这里内部 `chunk_size` 表示 $r$，单位是潜在帧。第 $f$ 帧的[逻辑块号](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L382)为

$$
b_V(f)=2\lfloor f/r\rfloor,\qquad b_A(f)=b_V(f)+1.
$$

同一样本、块号距离不超过 $W$ 时，[自注意力掩码](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L434)再按下表筛选。$q$ 和 $k$ 分别为查询和键的块号。

| 查询副本 | 条件键 C | 待预测键 N |
|---|---|---|
| 条件 C | $k\le q$ | 屏蔽 |
| 待预测 N | $k<q$ | $k=q$ |

取 $r=2$，四帧变成 `V₀ → A₁ → V₂ → A₃`，每个逻辑块包含两个潜在帧或相应的八步动作。预测 `A₃` 时，可以读 `V₀、A₁、V₂` 的条件副本，也能读 `A₃` 内全部带噪动作。它看不到 `A₃` 的条件副本。预测 `V₂` 时则只能拿到 `V₀、A₁` 的条件和 `V₂` 自己的带噪块。由此，一次前向就能同时训练先预测视觉变化、再从变化求动作的两个条件分布。

“条件”也可能带噪。[`_add_noise_stream`](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L214)给每个潜在帧抽一个时间索引，沿批次复用；两路分别抽样。另有一次概率 0.5 的选择，给视频条件副本加独立噪声，索引取 1000 项降序时间表的后半段。动作条件保持干净。这样，动作在训练中就有机会读取尚未完全还原的视频。

## 两条流的目标与推理时间表

[调度器](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L210)将从 1 下降的网格值 $s$ 变为 $\sigma=as/(1+(a-1)s)$。视频取 $a=5$，动作取 $a=0.05$。即使都在原网格中点，两者的噪声强度也约为 0.833 和 0.0476。两路都学习 $x_\sigma=(1-\sigma)x_0+\sigma\epsilon$ 的速度 $\epsilon-x_0$。设 $e$ 是速度误差，$M$ 是动作有效通道掩码，则[实际损失](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L265)为

$$
L=\operatorname{mean}_{b,f}
\left[
w_V(t)\frac{\sum e_V^2}{CHW+10^{-6}}
+w_A(t')\frac{\sum M e_A^2}{\sum M+10^{-6}}
\right].
$$

权重由各自的 $t=1000\sigma$ 算出：$y=\exp[-2((t-500)/1000)^2]$，减去整张表的最小值，再归一到表内均值 1。默认动作分母每帧约为 $7\times4=28$，与补齐后的 120 个元素有显著差别。这个掩码按通道生成；`_build_training_streams` 没有把 `pad.time.*` 合入它。若末尾补帧占比高，先检查样本时间窗口，再解释损失变化。

推理的 [`_infer`](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L817)按顺序执行两个循环。每个有效积分步为 $x_{\sigma'}=x_\sigma+(\sigma'-\sigma)v_\theta$。

1. 视频默认积分 20 步。文本引导系数为 5，把正、负提示词放在同批，一次得到两种速度，取 $v_-+5(v_+-v_-)$。首块每步恢复初始潜在帧。
2. 默认在视频时间表末尾另加一次零时刻前向，留下视频键值，供动作查询。若 `video_exec_step` 截断时间表，最后一次前向在当前噪声水平写缓存，随后仍执行该步更新。因此动作读到的是该次更新前的特征。
3. 动作默认积分 50 步，引导系数 1，使用正提示词结果；首块每步恢复零动作槽。末尾同样有一次专用于写缓存的前向。默认合计 $21+51=72$ 次 Transformer 调用，另计块间反馈的两次调用。见[视频循环](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L839)与[动作循环](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L883)。

## 三种缓存写法决定闭环能否成立

每个 Transformer 块的自注意力都有 K、V、有效位、写入编号和 `is_pred`。[注意力实现](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L655)会先放入本次键值，再读取所有有效槽。`update_cache` 决定本次使用之后的去留：

| 值 | 谁调用 | 后续可见性 |
|---|---|---|
| 0 | 中间去噪步 | 本次计算后撤销本次槽的有效位，避免多次积分重复累积同一时刻 |
| 1 | 视频或动作循环的末次前向 | 标为预测。动作阶段因此能读刚想象的视频。 |
| 2 | 块间收到观测后，先视频再动作 | 标为历史。下次 `clear_pred_cache` 只清预测槽，保留这些记录。 |

按[容量公式](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L874)，默认每层每个引导分支有 $\lfloor30/2\rfloor(128+16)=2160$ 个槽。`attn_window=30` 在这里是容量计算参数。槽不足时[优先淘汰写入编号最早的槽](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L581)。真实观测还有另一份跨块状态：[流式 VAE 的卷积特征缓存](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L1126)。切换回合时，[reset](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L153)同时清除这两类缓存、提示词、动作队列与反馈缓冲。

有两种常见偏差可以沿上述路径定位：

- **图像在变，历史却没有推进。** 直接反复调用 `predict_action_chunk` 绕过了 `select_action` 的逐步收帧。反馈缓冲为空时，`_compute_kv_cache` 直接返回，帧号也停在原地。默认推理噪声批量为 1，提示词只在首次从批里取第一条；正负引导的双份批量服务于同一环境。
- **执行器被接管后，图像历史和动作历史矛盾。** `_executed_actions` 保存的是整块模型输出，回写时直接使用[模型空间动作](../../../lerobot/src/lerobot/policies/lingbot_va/modeling_lingbot_va.py#L775)。外部限幅或人工替换过的指令不会自动写回。接管后重新开始一段历史可避免延续错误条件。另需核对单位：[类默认输入归一化](../../../lerobot/src/lerobot/policies/lingbot_va/configuration_lingbot_va.py#L105)为恒等，[新建后处理器](../../../lerobot/src/lerobot/policies/lingbot_va/processor_lingbot_va.py#L50)却按动作分位数还原；训练数据的实际尺度与权重附带的处理器要一起查。

## 论文、公开权重和本地可用路径

[Li 等，Causal World Modeling for Robot Control，§3](https://arxiv.org/html/2601.21998#S3) 描述了双路 MoT、教师强制、带噪历史和异步执行。论文中的双路块有各自的 QKV；[上游公开权重表](https://github.com/Robbyant/lingbot-va#-model-download)标注的是共享骨干。本地 [action_mode 分支](../../../lerobot/src/lerobot/policies/lingbot_va/utils.py#L1046)切换输入输出头和时间嵌入，两种模式迭代同一份 `self.blocks`。训练需 `attn_mode=flex` 构造块因果掩码，推理用 `torch` 或 `flashattn`。本地 `select_action` 在队列耗尽时同步生成下一块，论文 [§3.4 的计算与执行重叠](https://arxiv.org/html/2601.21998#S3.SS4)需要额外的部署调度。

这条路径适合依靠多块观测追踪物体状态、又能逐步回传相机画面的任务。如果控制端只能整块请求一次，优先确认谁负责送回块内帧。对照 [[algorithms/world/flux|FLUX.3 Action 的命令历史]]，两者都需要每步处理输入，LingBot-VA 据此重写注意力历史，FLUX.3 Action 则要据此恢复下一条绝对指令。同系列的视觉语言策略见 [[algorithms/vla/lingbot_vla2|LingBot-VLA 2.0]]。
