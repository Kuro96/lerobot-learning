# Long-WAM：执行旧动作时，为什么还要把每一帧交给策略？
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/world/cosmos|下一章：Cosmos 3]]

相机拍到夹爪位于杯柄旁。单看这一帧，很难判断夹爪正在接近、刚刚错过，还是抓住后开始回撤。Long-WAM 用一段真实历史消除歧义，还可以先预测接下来一小段视频的潜变量，再据此生成动作。代价是每次决策都需要一段时间对齐的观测。

假设控制器以 20 Hz 运行，策略每 10 步重新算一次动作。若外部控制器自己播放这 10 步，期间只把第 10 帧交回策略，策略内部的「相隔 4 步」就从 0.2 秒变成了 2 秒。所有张量仍能对上，模型读到的运动速度却变了。要定位这种偏差，先把四种时间长度分开。

[Huang 等的《Long-WAM: Scaling the Context of World-Action Models》](https://arxiv.org/abs/2610.10528)先在无动作标签的视频上做自回归预训练：每个加噪片段只能读取已知的历史与自身，利用真实历史并行监督多个片段。再接入动作专家时，IDM 保留这种视觉依赖关系。论文在 RoboCasa GR-1 上报告，机器人领域自回归预训练模型从只看当前帧扩展到 19.2 秒历史时，成功率从 63.3% 升至 78.7%；窗口再延长到 38.4 秒时降到 75.2%，历史采样帧中有 80.4% 是填充。这个结果提示，设计窗口时应同时估算可用历史占比和计算量。

## 从 49 次控制调用到 4 个历史潜变量

[配置类](../../../lerobot/src/lerobot/policies/longwam/configuration_longwam.py#L18)给出窗口和采样规则，[发布的 LIBERO IDM 配置](https://huggingface.co/Efficient-Large-Model/Long-WAM-LIBERO-IDM-LeRobot/blob/main/config.json)还定义了主干形状和部署参数。下文按该检查点计算。构造策略时[要求视频、VAE、文本编码器三份配置齐全](../../../lerobot/src/lerobot/policies/longwam/modeling_longwam.py#L55)，时间 patch 长度固定为 1，VAE 时间压缩倍数固定为 4。

| 时间参数 | 此例取值 | 以 20 Hz 解释 |
|---|---:|---|
| `past_obs_steps` | 48 | 回看 2.4 秒，另含当前帧 |
| `future_video_steps` | 32 | 从当前时刻往后监督 1.6 秒的视频 |
| `action_horizon` / `inference_action_horizon` | 32 / 80 | 训练用 32 个动作，部署预测 80 个动作；后者留空时沿用前者 |
| `n_action_steps` | 10 | 只播放前 0.5 秒，随后重新估计 |

[数据索引](../../../lerobot/src/lerobot/policies/longwam/configuration_longwam.py#L90)按 4 步一个采样点取得 `-48,-44,…,-4,0,4,…,32`，共 21 帧。动作则是 `0,1,…,31`，逐控制步监督。相机与状态的当前项是索引 12。历史和未来长度都要求是 16 的倍数，正好对应「4 个控制步采一帧，4 个采样帧形成一个额外时间潜变量」。

设历史长度为 $P$，未来长度为 $F$。视频最早一帧单独保留，按时间压缩后有

$$
T_{\rm clean}=1+P/16,\qquad T_{\rm future}=F/16,\qquad
T_{\rm train}=1+(P+F)/16.
$$

把 $P=48,F=32$ 代入，13 帧已知视频变成 4 个时间位置，8 帧未来变成 2 个。训练时 [VAE 取分布的众数并按通道标准化](../../../lerobot/src/lerobot/policies/longwam/modeling_longwam.py#L138)，只给最后两个位置加噪。指令经冻结的文本编码器得到 128 个位置，填充位置的特征乘零后仍留在序列里。当前 8 维状态单独投影，作为第 129 个条件位置，供两个专家交叉注意力使用。

沿发布配置继续算空间维度：

| 环节 | 形状 | 变换依据 |
|---|---|---|
| 两路 RGB | 各 `[B,21,3,224,224]` | [等比缩放、居中裁剪、映射到 `[-1,1]`](../../../lerobot/src/lerobot/policies/longwam/processor_longwam.py#L84) |
| 横向拼接后转轴 | `[B,3,21,224,448]` | 按 `camera_keys` 排列，发布权重使用 `image`、`image2` |
| 视频潜变量 | `[B,48,6,14,28]` | 空间缩小 16 倍，时间按上式 |
| 视频专家输入 | `[B,588,3072]` | 每时间位置用 $2\times2$ patch，得到 $7\times14=98$ 个位置，共 $6\times98$ 个 |
| 动作专家输入 | 训练 `[B,32,1024]`，此例部署 `[B,80,1024]` | 每个动作由 7 维线性投影到 1024 维 |

两路视觉交换顺序后张量尺寸不变，场景相机与腕部相机的空间位置却互换了。另一个对齐细节是像素取整：[四维在线图像按 8 位像素重采样，五维训练窗口走浮点插值](../../../lerobot/src/lerobot/policies/longwam/processor_longwam.py#L98)。比较训练样本与在线输出时，先检查时间索引、相机次序，再查看像素级差异。

## 同一个混合注意力块有两种信息流

[动作专家](../../../lerobot/src/lerobot/policies/longwam/mot_longwam.py#L56)把残差宽度设为 1024，仍投影出与视频相同的 24 个头，每头 128 维。这样才能沿序列轴拼接 Q、K、V。视频用自己的时空旋转位置编码，动作使用一维位置编码。[混合块](../../../lerobot/src/lerobot/policies/longwam/mot_longwam.py#L118)算完共享注意力，分回各自的输出投影、门控残差、文本和状态交叉注意力及前馈网络。

令 $H_i$ 为第 $i$ 个已观测视频位置，$U_j$ 为第 $j$ 个未来位置，$A$ 为整块动作。读[掩码生成](../../../lerobot/src/lerobot/policies/longwam/mot_longwam.py#L183)时应沿查询行读；`True` 表示能读到对应列。

| 查询行 | IDM：先预测再生成动作 | CoD：视频与动作联合去噪 |
|---|---|---|
| $H_i$ | 仅 $H_0,\ldots,H_i$ | 同左 |
| $U_j$ | 全部 $H$ 和 $U_0,\ldots,U_j$ | 全部 $H,U,A$ |
| $A$ | 所有缓存的 $H,U$ 和整块 $A$ | 全部 $H,U,A$ |

同一视频时间位置内的空间块可以互读。IDM 的动作计算单独调用模型，只有动作查询，键和值前面拼上该层缓存的视觉部分，所以此时无需再造方形掩码。CoD 先按视频时间生成下三角块，再把**未来视频的查询行全部放开**。这一步让动作反过来修正未来视频，也意味着更新动作后旧的未来视觉键值会失效。

## 训练时，IDM 的未来从哪里来

对任一目标 $x$，取独立高斯噪声 $\epsilon$，从均匀分布采 $u$。本地[流匹配时间表](../../../lerobot/src/lerobot/policies/longwam/modeling_longwam.py#L145)取 $s=5$：

$$
\sigma(u)=\frac{su}{1+(s-1)u},\qquad
x_\sigma=(1-\sigma)x+\sigma\epsilon,\qquad v^\star=\epsilon-x.
$$

噪声在 $\sigma=1$，模型接收 $1000\sigma$。训练分别采视频和动作的时间，干净历史直接覆盖回视频前缀，对应的时间标记也置零。[`forward`](../../../lerobot/src/lerobot/policies/longwam/modeling_longwam.py#L172)在此分叉：

**CoD** 一次联合调用就产生两种速度预测。未来视频行能读动作，动作也能读未来视频，两种损失可以通过共享注意力互相影响。

**IDM** 有两项训练目标，代码执行三次 DiT 调用：

1. 用随机噪声级别的未来视频训练视频速度场，历史保持干净。
2. 另取噪声，将真实未来潜变量加噪至固定的 `imagine_sigma=0.9`。在无梯度区间内重新跑视频专家，保存每层 K、V。
3. 动作专家用这些 K、V 和带噪动作预测速度。动作损失沿动作专家和状态条件投影传播，缓存切断了回到视频专家的梯度。

第二步给动作分支的未来是 $0.1x_{\rm future}+0.9\epsilon$。推理时从纯噪声开始解视频速度场，停在同一噪声级别。训练输入保留了真实未来的分量，部署依靠模型估计。这是[论文附录的训练近似](https://arxiv.org/abs/2610.10528)，也解释了为什么比较两种模式时要连同去噪方式和检查点一起更换。

[损失计算](../../../lerobot/src/lerobot/policies/longwam/modeling_longwam.py#L161)先沿通道和空间求均值，动作则沿动作维求均值；再对每个样本的有效时间位置平均。时间权重正比于

$$
w(\sigma)=\exp[-2(\sigma-0.5)^2]-\exp(-0.5),
$$

归一化常数来自 1000 步移位时间表上该函数的均值。中间噪声级别权重大，两端趋零。视频损失只监督未来，动作损失用 `pad.time.action`；两项各乘配置权重，默认都为 1。

视频填充的[归约顺序](../../../lerobot/src/lerobot/policies/longwam/modeling_longwam.py#L203)很重要：先对所有相机逐帧做「或」，再对未来每组 4 帧做「与」。例如某台相机最后 5 帧越界，另一台完整，则 8 个未来采样点的合并掩码为 `0001 1111`。第一组还有有效帧，保留监督；第二组全填充，排除。复制首帧以补历史发生在条件侧，含义不同。

## 4 步想象为什么有 5 次视频前向

[`_predict`](../../../lerobot/src/lerobot/policies/longwam/modeling_longwam.py#L243)先编码观测历史，为未来潜变量和动作分别生成初始噪声。默认 `inference_seed=1` 会在每个动作块内分别以同一种子创建两个生成器；设为 `None` 时使用持续推进的随机流。固定噪声有助于把相邻两次决策的变化与观测变化联系起来。

IDM 视频调度将上面的 $\sigma(u)$ 映射为 $0.9+0.1\sigma(u)$。取 $u=1,0.75,0.5,0.25,0$，得到约 $1,0.99375,0.98333,0.9625,0.9$。每一步只更新未知的未来部分：

$$
U_{k+1}=U_k+(\sigma_{k+1}-\sigma_k)\hat v_U(H,U_k,c).
$$

第 4 次的键值对应更新前的 0.9625。为了让动作看到更新后的 0.9，[代码再跑一次完整视频分支并取缓存](../../../lerobot/src/lerobot/policies/longwam/modeling_longwam.py#L259)。接着动作从 1 积分到 0，每步复用这同一组视觉 K、V。发布的 IDM 配置执行 10 次动作更新；配置类的默认值为 20。整个过程都在潜空间内，预测视频无需解码为 RGB。

CoD 要求 `imagine_sigma=0`，每个推理步在相同时间标记下联合预测视频和动作速度，再同步更新。它省掉了单独制作最终缓存的阶段，同时每一步都要重新计算视频专家。若只需当前帧的视觉条件，可对照 [[algorithms/world/fastwam|Fast-WAM 如何消去未来视频计算]]。

## 计算与内存：把三种缓存分开算

按上例，批量 1、BF16 每元素 2 字节。以下只算指定张量的数据，便于判断延长窗口时哪项先增长。

| 内容 | 保留多久 | 此例占用 |
|---|---|---:|
| 原始历史队列，49 次双路拼接图 | 跨决策滚动 | $49\times3\times224\times448\times2$ 字节，约 28.14 MiB |
| `_history()` 堆叠的 13 帧 | 本次编码 | 约 7.46 MiB |
| 文本特征 `[1,128,4096]` | 相同指令下复用 | 1 MiB |
| IDM 30 层视频 K、V | 本次动作积分 | $2\times30\times588\times3072\times2$ 字节，约 206.72 MiB |

每增加 16 个过去控制步，多 98 个视频位置，按同一配置 K、V 约多 34.45 MiB。按每层每头稠密分数矩阵的尺寸估计，若两种模式均算 10 步动作，IDM 需 $5\times588^2+10\times80\times668=2{,}263{,}120$ 个分数位置；CoD 需 $10\times668^2=4{,}462{,}240$ 个。这是按输入尺寸计的比较，掩码、内核实现、投影与 VAE 的耗时另计。

为什么不把视觉 K、V 跨决策永久保留？每层都读[最新状态投影和文本条件](../../../lerobot/src/lerobot/policies/longwam/modeling_longwam.py#L122)。即使两次窗口重叠，机器人状态、时间位置和最早可见帧都可能变化。当前实现把视频缓存保存在 `_predict` 的局部变量里，每次重新编码整段历史。论文还研究了流式 VAE、异步执行、设备专用量化和历史预填充；[本地接口](../../../lerobot/docs/source/longwam.mdx#L93)提供同步动作块推理和微调，视频自回归预训练及部署优化见[上游 Long-WAM](https://github.com/NVlabs/LongLive/tree/main/Long-WAM)。

## 回到控制循环：一次调用推进一个时刻

[`select_action`](../../../lerobot/src/lerobot/policies/longwam/modeling_longwam.py#L227)先 `_observe`，后检查动作队列。第 0 步记录图像、预测并取出首个动作；第 1 到 9 步继续记录图像并消费余下动作；第 10 步再预测。此时真实记录为 0 到 10，[左侧补齐到 49 项后再每 4 项取一次](../../../lerobot/src/lerobot/policies/longwam/modeling_longwam.py#L117)，得到十个第 0 帧及第 2、6、10 帧。若把取样提前到补齐前，第一次重算就可能漏掉最新帧。

直接调用 `predict_action_chunk` 同样会记录一帧。同一时刻再调 `select_action` 将重复写入；两个入口应选择一个来推进时钟。[`_observe` 与 `reset`](../../../lerobot/src/lerobot/policies/longwam/modeling_longwam.py#L88)在指令 token 或掩码变动时清除整批历史、动作和文本缓存。换回合即使指令相同，也要主动重置。批内某一路任务变化也会触发整批重置，安排并行环境时应考虑这个粒度。

对需要区分运动方向或任务阶段的任务，先选择按目标历史长度训练的检查点，再确认控制周期和每次决策的耗时。论文的上下文实验分别训练不同窗口的模型；在同一个检查点上单改 `past_obs_steps` 会同时改变位置分布与计算预算。若偏差集中在动作块交接处，可结合 [[algorithms/control/scheduling|动作调度]] 检查观测与执行时间，再用[历史淘汰案例](../../../lerobot/tests/policies/longwam/test_longwam.py#L392)中的帧序列对照采样结果。
