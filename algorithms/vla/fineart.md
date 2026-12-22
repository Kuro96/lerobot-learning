# FineART-VLA：子任务生成、分层执行与知识隔离

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/molmoact2|下一章：MolmoAct2]]

FineART-VLA 用同一套权重完成长时程操作中的子任务规划与连续动作生成（[论文第 4.1 节与附录 A](https://arxiv.org/html/2609.36416v3)）。在 [π0.5](https://arxiv.org/abs/2504.16054) 的双专家架构上，视觉语言主干学习预测子任务和离散动作码，[知识隔离](https://arxiv.org/abs/2505.23705)使流匹配损失只更新动作专家。LeRobot 0.7.2 中，`fineart_vla` 的策略入口为 `FineARTVLAPolicy`（[modeling_fineart_vla.py#L722](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L722)）。

| 环节 | 沿用 π0.5 的部分 | FineART-VLA 的扩展 |
|---|---|---|
| 策略与配置 | 分别继承 `PI05Policy` 和 `PI05Config` | 底层模型换为 `FineARTVLAPytorch`，配置增加训练配方与损失权重（[configuration_fineart_vla.py#L58](../../../lerobot/src/lerobot/policies/fineart_vla/configuration_fineart_vla.py#L58)） |
| 训练 | 以图文前缀为条件，对连续动作块做流匹配 | 按配方选择子任务文本或动作目标，同一动作块还可提供 FAST 离散码监督 |
| 执行 | 动作专家从噪声生成连续轨迹，策略按队列逐步执行 | 语言模型可周期性更新子任务，一条子任务可用于多次动作重规划 |

## 1. 输入输出与数据契约

在长时程示范中，总任务在整个回合内保持不变，子任务则随操作阶段变化。记图像和机器人状态组成的观测为 $o$，总任务为 $g$，当前子任务为 $s$，从当前帧开始的动作块为 $A$，由该动作块压缩得到的离散码为 $c$。以 $z_\theta(o,s)$ 表示动作专家读取的条件特征，论文式 (1) 可写为：

$$
p_\theta(s,c,A\mid o,g)
=p_\theta(s\mid o,g)\,
  p_\theta(c\mid o,s)\,
  p_\theta(A\mid z_\theta(o,s)).
$$

第一个因子根据总任务和观测给出当前子任务的概率分布。给定子任务后，第二个因子通过预测 FAST 离散码让视觉语言主干学习动作语义，第三个因子由连续动作专家建模。由于第三个因子直接以观测和子任务的特征为条件，部署时可以跳过离散码生成，直接采样连续轨迹。

> [!NOTE] 离散码因子为何按条件独立分解并仅用于训练
> 离散码 $c$ 由连续动作块 $A$ 压缩而来，二者并非真正独立。式 (1) 刻意令连续分支只条件于 $z_\theta(o,s)$ 而不条件于 $c$（第 2.2 节以掩码保证），从而在部署时免去耗时的自回归离散解码；训练期保留 $p_\theta(c\mid o,s)$ 则是因为在开启知识隔离后（第 3.2 节），流匹配梯度不再回传主干，须靠 FAST 交叉熵迫使视觉语言表征编码动作语义。

### 1.1 观测与动作块

论文的双臂操作设置包含一台俯视相机和两台腕部相机，双臂关节与夹爪共 14 维，每个动作块覆盖 50 步。记批大小为 $B$，动作块长度为 $T$，真实动作维度为 $d$，连续动作专家接收的补齐维度为 $D$。下表以 $T=50,d=14,D=32$ 为例，列出从原始观测到训练目标的主要变换。

| 输入 | 形状或字段 | 预处理与用途 |
|---|---|---|
| 三路相机图像 | 每路 `[B, 3, H, W]`，高、宽分别为 $H,W$ | 按比例缩放并补边，将像素从 $[0,1]$ 映射到 $[-1,1]$，以无效掩码屏蔽缺失图像（[modeling_pi05.py#L1357](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1357)） |
| 机器人状态 | `[B, 14]` | 默认按分位数归一化（`QUANTILES`），分箱后写入低层指令 |
| 示范动作 | `[B, 50, 14]` | 可选地先转为相对动作，再按分位数归一化；FAST 编码与连续动作监督使用同一份归一化数据 |
| 语言标注 | `language_persistent`、`language_events` | 依据当前帧时间戳和配方生成消息 `messages_rendered`、消息流 `message_streams` 与目标消息索引 `target_message_indices`（[render_messages_processor.py#L68](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L68)） |

预处理器先统一观测字段名并补齐批维度，再完成可选的相对动作转换和数值归一化。随后，运行时与训练消息渲染器依次检查输入类型，分别处理显式查询和训练标注。完成文本分词与可选的 FAST 动作分词后，处理器将批次迁移到目标设备（[processor_fineart_vla.py#L447](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L447)）。

### 1.2 子任务标注与监督分支

以持续数十秒的“准备早餐”为例，拿盘子、夹吐司和倒饮料共享同一总任务标签，仅凭这条指令无法区分当前的操作阶段。若当前帧标注为“把吐司放到盘子上”，高层分支将这句话作为预测目标，低层分支则将它作为预测关节轨迹的条件。内置配方与包内的 `subtask.yaml` 采用相同的分支抽样权重（[configuration_fineart_vla.py#L26](../../../lerobot/src/lerobot/policies/fineart_vla/configuration_fineart_vla.py#L26)，[subtask.yaml#L4](../../../lerobot/src/lerobot/configs/recipes/subtask.yaml#L4)）。

| 训练分支 | 抽样权重 | 训练文本（省略图像与补齐部分） | `text_labels` | `predict_actions` |
|---|---:|---|---|---|
| `high_level_subtask` | 0.30 | `User: Prepare breakfast`<br>`Assistant: Place toast on the plate` 后接结束符 | 仅助手正文及结束符有标签 | `False` |
| `low_level_execution` | 0.70 | `User: Place toast on the plate, State: …;` | 全部为 `-100` | `True` |

文本标签按字符区间确定。每条消息以 `User: ` 或 `Assistant: ` 开头，以换行符结束，目标正文还包含结束符 EOS。分词后，若某个 token 的注意力掩码为真，且其字符区间与任一目标正文重叠，处理器就将该 token 的 ID 写入 `text_labels`，其余标签均为 `-100`（[processor_fineart_vla.py#L245](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L245)）。

> [!WARNING] 角色前缀与文本截断
> 在 `User: A` 换行后接 `Assistant: B` 的序列中，从 0 开始计数，助手正文 `B` 的字符下标为 19。角色前缀只提供上下文。若指令过长，截断后可能仍保留 `Assistant: `，却已删去全部目标正文和 EOS，此时该样本的有效文本标签数为零。

> [!NOTE] 缺少子任务标注时的两种处理方式
> 1. **保留配方**：若当前帧只有非空的总任务，文本分词步骤可据此合成 `low_level` 用户消息，令 `predict_actions=True`，全部文本标签为 `-100`。这类样本只提供动作监督。若配方无法渲染该帧且总任务也为空，批处理时可能过滤掉这条样本（[processor_fineart_vla.py#L302](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L302)）。
>
> 2. **停用配方**：`recipe=None` 且关闭 FAST 时使用 π0.5 处理器；若批内同时缺少 `text_labels` 和 `predict_actions`，则沿用父类前向。仅设 `recipe_path=None` 仍用内置配方；外部配方解析后写入 `recipe`，路径随即清空（[modeling_fineart_vla.py#L792](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L792)，[configuration_fineart_vla.py#L170](../../../lerobot/src/lerobot/policies/fineart_vla/configuration_fineart_vla.py#L170)）。

### 1.3 状态分箱与空间标注

动作监督由消息流决定。只要 `message_streams` 包含 `low_level`，`predict_actions` 就为真，文本编码器会把可用的机器人状态追加到最后一条用户消息中。纯高层样本只用图像与任务文本预测子任务，因而没有这段状态文本（[FineARTVLATextTokenizerStep._encode_messages](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L364)）。

归一化后的每个状态分量 $z$ 分别映射为一个整数。分箱时在 $-1$ 到 $1-2/256$ 之间等距选取 256 个左端点，相邻端点间距为 $2/256$。因此，对 $-1\le z<1$，从 0 开始计数的箱号为（[processor_fineart_vla.py#L74](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L74)）：

$$
b(z)=\lfloor128(z+1)\rfloor.
$$

> [!NOTE] 分箱区间两端的处理不对称
> 状态向量 $(-1,-0.5,0,0.5,1)$ 对应文本 `0 64 128 192 255`。由于箱号直接取 `digitize` 的结果减 1，恰好等于 1 或更大的值都落入最后一箱，小于 $-1$ 的值则得到 $-1$。若观测频繁超出训练分位数范围，检查生成的状态文本可以发现维度检查遗漏的偏差。

自定义配方可将目标消息中带标签的点和框编码为 `<locNNNN>`。每个归一化坐标 $u$ 先取 $\operatorname{round}(1023u)$，再限制到 0～1023。点的坐标按 `y,x` 排列，框按 `y1,x1,y2,x2` 排列。例如，点 $(0.75,0.25)$ 的标签后接 `<loc0256><loc0767>`（[processor_fineart_vla.py#L175](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L175)）。

> [!NOTE] 自定义消息的监督范围
> 空间答案的坐标转换仅作用于目标消息。`say` 工具调用则会展开为 `<say>…</say>` 文本，随消息正文一起分词。若要训练空间问答或 `say` 输出，数据集须提供相应标注，配方也须将包含答案的消息指定为目标（[processor_fineart_vla.py#L104](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L104)）。

### 1.4 连续动作与 FAST 离散码

对单个 `[50, 14]` 的动作块，动作分词器 `ActionTokenizerProcessorStep` 直接编码归一化后的 14 维轨迹，供语言模型预测下一个动作码。连续分支随后通过 `prepare_action` 把同一动作块补零至 `[50, 32]`，用于流匹配。因此，补齐的 18 维只出现在连续分支（[tokenizer_processor.py#L425](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L425)，[modeling_pi05.py#L1481](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1481)）。

FAST 分词器逐样本构造 `BOS + Action: + 动作码 + 结束片段`，再将序列长度统一为 $F$，即 `max_action_tokens`。序列头尾参与上下文编码，交叉熵只监督动作码，因此批次中需要两个不同的布尔掩码（编码原理见 [[algorithms/vla/fast|FAST 动作压缩]]；[tokenizer_processor.py#L475](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L475)）。

| 输出字段 | 形状 | 含义 |
|---|---|---|
| `ACTION_TOKENS` | `[B, F]` | 映射到 PaliGemma 词表的完整序列 |
| `ACTION_TOKEN_MASK` | `[B, F]` | 所有非补齐 token 为真，决定注意力可见范围 |
| `ACTION_CODE_TOKEN_MASK` | `[B, F]` | 仅动作码为真，决定 FAST 交叉熵的目标范围 |

> [!WARNING] FAST 序列截断
> 长度上限包含序列头尾，FineART-VLA 允许从末尾截断超长序列。例如，若头部占 4 个 token，动作码有 255 个，$F=256$，则最多保留 252 个动作码。长轨迹的动作学习停滞时，应结合截断警告检查 `ACTION_CODE_TOKEN_MASK` 中的有效码数。

## 2. 模型结构与信息流

视觉语言主干和连续动作专家沿用 [[algorithms/vla/pi05|π0.5 的双专家结构]]。两组 Gemma 的隐藏维度不同，但各层投影后的注意力头数和每头维度一致，因而可以沿序列轴拼接键和值。下表列出两组专家的默认规格及其在联合训练中的输入（[modeling_pi05.py#L334](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L334)）。

| 分支 | 隐藏维度 | 层数 | 查询头数 | KV 头数 | 每头维度 | 输入 |
|---|---:|---:|---:|---:|---:|---|
| 视觉语言主干 | 2048 | 18 | 8 | 1 | 256 | 图像、语言及可选的 FAST 序列 |
| 连续动作专家 | 1024 | 18 | 8 | 1 | 256 | 带噪动作块与流时间条件 |

### 2.1 前缀的因果掩码

联合前向只计算一次前缀嵌入。图像与语言嵌入先在 `embed_prefix` 中拼接，启用 FAST 监督时再追加动作码序列。设每路相机产生 $I$ 个视觉 token，文本和 FAST 序列分别补齐至 $L_{\rm lang}$ 和 $F$ 个 token，则三路相机的前缀总长度为 $P=3I+L_{\rm lang}+F$（[modeling_pi05.py#L772](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L772)，[modeling_fineart_vla.py#L933](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L933)）。

图像与提示文本双向可见，目标文本和 FAST 码则按因果顺序预测。记第 $j$ 个 token 的分段标志为 $m_j$，有监督的文本 token 和 FAST 段内所有 token 的标志均为 1。累加得到段号 $r_j=\sum_{u\le j}m_u$，有效查询 $i$ 可读取有效键 $j$ 的条件为 $r_j\le r_i$（[modeling_fineart_vla.py#L886](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L886)，[vla_utils.py#L60](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L60)）。

例如，分段标志 `[0, 0, 0, 1, 1]` 对应段号 `[0, 0, 0, 1, 2]`。前三个提示 token 彼此可见，第四个 token 可以读取前三个和自身，第五个则可以读取全部五个。训练时用第四个 token 的隐藏状态预测第五个，此时上下文恰好截至第四个 token，避免了目标泄漏。

### 2.2 连续动作与离散码的可见范围

真实 FAST 码由目标动作块压缩而来。若动作专家可以读取这些码，训练时就能从中恢复待预测的轨迹，而部署时只有观测和指令。为使训练与推理的条件一致，单次采样路径在注意力矩阵中屏蔽连续动作查询到全部 FAST 键的矩形区域，同时从动作的 RoPE 位置偏移中排除 FAST 段（[modeling_fineart_vla.py#L1030](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1030)）。

例如，若图文前缀中有 30 个有效 token，FAST 段另有 12 个有效 token，则连续动作的首步位置编号仍为 30。若直接按整个前缀的有效长度编号，首步编号就会变为 42。即使注意力已屏蔽 FAST 键，动作专家仍可通过位置偏移获得动作码的长度信息。

### 2.3 多次流匹配采样与前缀复用

同一观测与目标动作块可以配合多组独立的流时间和噪声，形成多个去噪训练样本。记每个动作块的采样次数为 $K$（`flow_num_repeats`）。取 $B=2,T=50,D=32,K=5$，模型共抽取 10 个流时间和 10 块噪声，先沿批维度并行投影，再将同一观测下的 5 份动作嵌入沿序列轴拼接（[modeling_fineart_vla.py#L1115](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1115)）。

| 阶段 | 张量形状 | 变换 |
|---|---|---|
| 重复目标动作 | `[2, 50, 32]` → `[10, 50, 32]` | 每个副本独立采样流时间和噪声 |
| 投影带噪动作 | `[10, 50, 1024]` → `[5, 2, 50, 1024]` | 恢复采样次数与批大小两个轴 |
| 按观测排列 | `[2, 5, 50, 1024]` | 交换前两轴，每份时间条件广播到对应的 50 步 |
| 拼接动作后缀 | `[2, 250, 1024]` | 合并采样轴与时间步轴，共享同一图文前缀 |

联合注意力在动作后缀内采用块对角掩码，每个副本都从相同的 RoPE 位置开始编号。这样，高噪声副本只能从图文条件和自身的带噪轨迹估计目标，无法借助另一份低噪声副本恢复真实动作。下表以两个副本为例，省略补齐部分，图文内部的可见性遵循第 2.1 节的分段规则（[modeling_fineart_vla.py#L1158](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1158)）。

| 查询 / 键 | 图文 | FAST | 动作副本 1 | 动作副本 2 |
|---|---|---|---|---|
| 图文 | 分段规则 | 不可见 | 不可见 | 不可见 |
| FAST | 可见 | 因果 | 不可见 | 不可见 |
| 动作副本 1 | 可见 | 不可见 | 双向 | 不可见 |
| 动作副本 2 | 可见 | 不可见 | 不可见 | 双向 |

复用前缀节省了重复的视觉语言计算，但默认稠密加性掩码的形状为 `[B, 1, P+KT, P+KT]`，矩阵边长随 $KT$ 增加。若 $I=256,L_{\rm lang}=200,F=256$，则 $P=1224$。取 $K=5$ 时联合序列长度为 $1224+5\times50=1474$；改为 $K=1$ 后，模型切换到单次采样路径，联合长度为 1274。

> [!NOTE] 前缀复用与 $K$ 倍采样的计算量权衡
> 按上例 $P=1224,T=50$，若沿批维将整条样本复制 $K=5$ 份，视觉与 VLM 前缀须重算 5 次，注意力元素数达 $5\times1274^2\approx8.12\times10^6$。改用前缀复用后，主干仅前向一次，注意力元素数仅由 $1274^2$ 增至 $1474^2$（约 $1.34$ 倍，比朴素复制减少约 73%）；但稠密掩码中 $K(K-1)T^2$ 个屏蔽项仍耗显存与算力，限制了 $K$ 的放大。

## 3. 训练目标与损失细节

论文式 (2) 与附录 A.3 描述了同一动作块上的联合目标。LeRobot 还根据配方决定每条样本参与哪些损失。默认配置下，只要批内有样本需要预测动作，两个专家就联合前向；整批都是高层样本时，仅运行视觉语言主干，跳过流匹配与 FAST 监督。三项损失的默认加权和为（[modeling_fineart_vla.py#L780](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L780)）：

$$
L=10L_{\rm flow}+L_{\rm FAST}+L_{\rm text}.
$$

> [!NOTE] 损失系数 10 在知识隔离开启与关闭时的作用差异
> 连续速度的均方误差量级通常在 0.05～0.2 左右，比离散交叉熵小约一个数量级。关闭知识隔离时，系数 10 用于平衡两类梯度在视觉语言主干上的量级；默认开启隔离后，两支参数解耦（见第 3.2 节），自适应优化器（如 AdamW）的逐参数归一化会大幅抵消常数缩放，该系数主要影响全局梯度范数裁剪中动作专家所占的比重。

### 3.1 流匹配与两类交叉熵

对每份动作副本，独立抽取 $r\sim\mathrm{Beta}(1.5,1)$，令流时间 $t=0.001+0.999r$。记标准高斯噪声为 $E$，带噪动作为 $X_t=(1-t)A+tE$，则沿插值路径的目标速度为 $U_t=E-A$。例如，当 $A=0.6,E=-0.2,t=0.25$ 时，$X_t=0.4,U_t=-0.8$。

动作专家将 $X_t$ 的每个时间步投影到 1024 维，并将流时间的正余弦编码送入两层 MLP，以其输出作为自适应归一化的条件。计算速度误差时，模型只保留前 $d$ 个真实动作维度。在双臂示例中，每个时间步预测 32 维速度，其中 14 维参与损失计算（[modeling_pi05.py#L819](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L819)，[modeling_fineart_vla.py#L1198](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1198)）。

| 损失 | 有效目标 | 默认归约方式 |
|---|---|---|
| 连续动作 $L_{\rm flow}$ | `predict_actions=True` 的样本 | 每条样本先对 $K\times T\times d$ 个平方误差求均值，再对参与动作监督的样本等权平均（[modeling_fineart_vla.py#L298](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L298)） |
| 文本 $L_{\rm text}$ | 移位后 `text_labels` 中标签非 `-100` 的 token | 用前一个 token 的隐藏状态预测当前标签，按全批有效目标 token 数平均；无有效标签时为零（[modeling_fineart_vla.py#L403](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L403)） |
| 动作码 $L_{\rm FAST}$ | 移位后的 `ACTION_CODE_TOKEN_MASK` 与样本级 `predict_actions` 的交集 | 按有效码数分组计算交叉熵，再按各组样本数加权，等价于对至少含一个有效码的样本等权平均（[modeling_fineart_vla.py#L461](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L461)） |

> [!NOTE] 为何 FAST 交叉熵按样本等权而非按 token 平均
> FAST 经 DCT 与 BPE 压缩后，序列长度随轨迹复杂度显著波动：平稳段仅占少量码元，高频操作则产生大量码元。若像 $L_{\rm text}$ 那样按全批有效 token 平均，长码元轨迹就会在主干梯度中占据数倍权重；按有效码数分组再按样本数加权，既可批量计算交叉熵，又使每个动作块享有同等监督权重（具体数值对比见第 3.3 节）。

文本交叉熵还包含一项约束词表对数配分函数的正则项（z-loss）。记某个有效目标处第 $j$ 个词表项的 logit 为 $z_j$，则该处默认增加 $10^{-4}(\log\sum_j\exp z_j)^2$（因 softmax 对全体 logits 同加常数不变，该项可将对数配分函数锚定在 0 附近，防止训练中 logits 整体漂移引发数值不稳定）。这一系数仅传给文本损失，FAST 交叉熵按动作码本身的预测误差计算（[modeling_fineart_vla.py#L312](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L312)）。

> [!WARNING] 时间补齐与样本筛选
> 混合批次中的高层样本会从两项动作损失中排除。对保留的低层样本，流匹配分支按完整的 $T$ 步求平均，`pad.time.action` 不改变时间维度的分母。因此，若回合末尾以重复末帧的方式补齐动作块，这些重复目标也会参与速度误差的计算。

### 3.2 知识隔离与梯度传播

注意力掩码决定动作专家在前向计算中能读取哪些信息，知识隔离则控制速度误差沿哪些路径反向传播。记前缀的键和值为 $K_p,V_p$，动作的查询、键和值为 $Q_a,K_a,V_a$，动作查询对应的掩码为 $M_a$。默认启用 `knowledge_insulation`，联合层对动作查询计算如下注意力（[modeling_pi05.py#L270](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L270)）：

$$
\operatorname{Attn}\left(Q_a,[\operatorname{sg}(K_p);K_a],
[\operatorname{sg}(V_p);V_a],M_a\right).
$$

其中 $\operatorname{sg}$ 在前向计算中保持数值不变，反向导数为零。因此画面和指令仍会影响预测轨迹，但流匹配梯度在前缀的键和值处同时停止。语言查询使用原有键值，且前缀无法读取连续动作后缀。若 $\phi$ 和 $\psi$ 分别表示视觉语言主干和动作专家各自独有的参数，则默认权重下有：

$$
\nabla_\phi L=\nabla_\phi L_{\rm text}+\nabla_\phi L_{\rm FAST},\qquad
\nabla_\psi L=10\nabla_\psi L_{\rm flow}.
$$

在此条件下，FAST 交叉熵为主干提供了直接学习动作信息的途径。若关闭知识隔离，速度误差也能经前缀键值更新主干。反之，若启用隔离且只传入流匹配目标，主干没有需要反向传播的损失，联合前向可跳过前缀的梯度记录（[modeling_fineart_vla.py#L948](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L948)）。

> [!NOTE] 冻结主干与分组学习率
> `train_expert_only=true` 会冻结整个视觉语言主干，若同时启用文本或 FAST 监督，配置检查会拒绝该组合。若只需减小语言头的更新幅度，可单独调低其参数组的学习率。时间映射与自适应归一化参数还可在动作专家学习率的基础上再乘一个系数（[configuration_fineart_vla.py#L185](../../../lerobot/src/lerobot/policies/fineart_vla/configuration_fineart_vla.py#L185)，[modeling_fineart_vla.py#L1497](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1497)）。

### 3.3 混合批次的归约示例

当两个分支的标注都可用时，配方中的 0.30 和 0.70 决定高层与低层分支的抽样概率。各项损失先按自身的有效目标求均值，再按损失系数加权。因此，在混合批次中增加低层样本的数量会增大流匹配损失的归约分母，其默认系数仍为 10。

设批内有三条样本。第一条只预测子任务，包含 z-loss 的文本平均损失为 1.2。第二、三条只预测动作，流匹配均方误差分别为 0.04 和 0.16，有效动作码数分别为 2 和 6，逐样本平均交叉熵分别为 0.8 和 1.6。流匹配与 FAST 两项损失都对这两条动作样本等权平均，得到：

$$
L_{\rm flow}=0.10,\qquad L_{\rm FAST}=(0.8+1.6)/2=1.2,\qquad L=3.4.
$$

若合并全部动作码再求均值，第三条样本的权重会变成第二条的 3 倍，FAST 损失为 $(2\times0.8+6\times1.6)/8=1.4$。若改用 `reduction="none"`，每条样本未参与的损失项均记为零，得到 `[1.2, 1.2, 3.2]`，再取平均约为 1.867。接入 [[algorithms/reward/weighting|按样本加权的训练]] 时，即使各样本等权，统一除以批大小也会改变各分支的相对权重：设批内高低层样本数分别为 $B_h,B_l$，默认归约分别按各自有效范围求均值，分支比例不随样本构成变化；统一除以 $B$ 后，低层相对高层的权重会乘以 $B_l/B_h$（本例放大为 $2:1$，按默认 0.30/0.70 抽样时期望比值约为 $2.33$）。

> [!WARNING] 全高层批次缺少训练目标
> 单独设置 `text_loss_weight=0` 后，配方仍可能抽到全高层批次。此时 `predict_actions` 全为假，流匹配和 FAST 均被跳过，三个分支都未启用，前向计算会触发 `nothing to train`。若只需根据总任务学习动作，可让配方直接将总任务渲染为低层指令，或采用第 1.2 节的 π0.5 路径。

## 4. 推理与闭环执行

按第 1 节的分解，计算完整的动作边缘分布 $p(A\mid o,g)$ 需要对所有可能的子任务 $s$ 按其条件概率加权求和。实际控制器选择一条子任务 $\hat s$，在下次语言更新前，动作专家始终以 $\hat s$ 和最新观测为条件。因此，即使动作重规划频繁，子任务中一个错误的动词仍可能影响连续多个动作块。

### 4.1 子任务生成与更新

默认配方将语言生成和动作重规划分为两次调用。语言生成以总任务和当前画面为条件，返回子任务文本；动作重规划则用这段文本、机器人状态和最新画面重新构造输入。两次调用分别建立自己的 KV 缓存（既因高低层提示模板不同且前者不含状态，也因同一子任务需跨多轮新观测复用），语言更新的时机由运行时控制（详见 [[algorithms/control/planning|分层控制与子任务切换]]）。

| 阶段 | 同步推理流程 |
|---|---|
| 请求子任务 | 同步后端清理积压动作，在观测中写入查询类型和文本。对于 `next_subtask`，运行时渲染器提取配方中子任务目标之前的提示；对于 `vqa`，直接使用问题文本（[sync.py#L161](../../../lerobot/src/lerobot/inference/sync.py#L161)，[render_messages_processor.py#L231](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L231)） |
| 生成文本 | `select_message` 首次处理完整图文前缀，从最后一个有效 token 取得 logits；后续复用 KV 缓存，每次只输入新 token。默认温度为 0，逐步选取概率最大的 token，遇到 EOS 或生成满 128 个新 token 时停止（[modeling_fineart_vla.py#L1321](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1321)） |
| 更新指令 | 推理引擎在锁内确认本轮计划仍然有效，才将回答设为当前任务并开始下一轮计时。下一次语言更新前至少要执行一次新动作。若操作员在生成期间更换目标，引擎会丢弃过期回答（[base.py#L604](../../../lerobot/src/lerobot/inference/base.py#L604)） |

> [!NOTE] 文本生成接口与词表限制
> `generate_text` 每次只接收一条观测，`memory_scratchpad=true` 时的组合回答需要专用控制器。采样前，生成器会屏蔽 FAST 词表区间中 ID 小于 256000 的部分。选项 `suppress_loc_tokens` 可进一步屏蔽位置 token，默认关闭，以便空间问答输出坐标。

### 4.2 动作采样与重规划周期

收到子任务后，`predict_action_chunk` 默认沿用 π0.5 的采样流程，从 $t=1$ 的标准高斯噪声出发，按预测速度 $\hat v$ 反向积分。每轮 `denoise_step` 只计算动作后缀，随后将各层 KV 缓存裁回前缀长度（清除本轮追加的旧带噪动作键值，避免后续步错误注意到上一轮中间状态），以便下一轮读取相同的观测条件（[modeling_pi05.py#L929](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L929)，[modeling_fineart_vla.py#L190](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L190)）。

```text
predict_action_chunk(当前图像, 子任务, 状态):
    前缀掩码, 前缀 KV 缓存 ← 编码图像、子任务和分箱后的状态
    X ← 标准高斯噪声 [B, 50, 32]
    for j = 0, ..., 9:
        t ← 1 - j / 10
        v̂ ← denoise_step(前缀掩码, 前缀 KV 缓存, X, t)
        X ← X - v̂ / 10
    return X[:, :, :14]                         # 双臂示例：[B, 50, 14]
```

默认执行 10 轮 $X\leftarrow X-\hat v/10$，将输出从 `[B, 50, 32]` 截回 `[B, 50, 14]`。单步接口 `select_action` 在动作队列为空时预测整块并取前 `n_action_steps` 步入队，每个控制周期弹出一步。后处理器将输出反归一化，若训练时使用相对动作，再还原为绝对目标（[modeling_pi05.py#L1487](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1487)）。

例如，在 25 Hz 控制频率下设置 `n_action_steps=10`，动作队列每 $10/25=0.4$ 秒耗尽一次。若语言更新间隔设为 3 秒，同一子任务约跨 7～8 个重规划周期。实际间隔还包括文本生成耗时和调度等待。运行时默认间隔为 10 秒，文档中的 `autosteer_interval_s=3` 是示例配置（[configs.py#L319](../../../lerobot/src/lerobot/rollout/configs.py#L319)）。

> [!NOTE] 自定义配方中的因果掩码
> 若训练时将总任务和助手答案拼接成同一条动作条件序列，推理时应传入 `OBS_LANGUAGE_CAUSAL_MARKS`，使生成部分保持训练时的因果可见性。若每个动作块都需要直接读取刚生成的推理 token，可对比阅读 [[algorithms/vla/g05|G0.5 的同一次推理缓存]]（[modeling_fineart_vla.py#L1601](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1601)）。

## 5. 实现细节、局限与实验对照

### 5.1 新建配置与发布基座

LeRobot 0.7.2 的新建配置与发布基座采用相同的动作块长度和积分步数，但文本长度、动作码长度、词表偏移与流匹配采样次数均有差异。复用权重时，词表偏移决定每个动作码对应的嵌入行，应与检查点匹配；每次更新的独立噪声采样次数则可按算力预算调整（[configuration_pi05.py#L56](../../../lerobot/src/lerobot/policies/pi05/configuration_pi05.py#L56)，[configuration_fineart_vla.py#L73](../../../lerobot/src/lerobot/policies/fineart_vla/configuration_fineart_vla.py#L73)）。

| 参数 | 0.7.2 新建配置 | [发布的 `fineart_vla_base` 配置快照](https://huggingface.co/lerobot/fineart_vla_base/blob/b6cf4faf2630f971dd390bc32365e9d9c330da8e/config.json) | 含义 |
|---|---:|---:|---|
| `chunk_size` / `n_action_steps` | 50 / 50 | 50 / 50 | 预测步数 / 每次入队步数 |
| `max_action_dim` / `num_inference_steps` | 32 / 10 | 32 / 10 | 补齐后的动作维度 / 推理积分步数 |
| `tokenizer_max_length` | 200 | 128 | 文本序列长度上限 |
| `max_action_tokens` | 256 | 384 | 含头尾的 FAST 序列长度上限 |
| `fast_skip_tokens` | 1152 | 128 | 从词表末端跳过的 token 数 |
| `flow_num_repeats` | 5 | 1 | 每个动作块独立采样流时间与噪声的次数 |
| `fast_tokenizer_fit_samples` | 1024 | 16384 | 用于拟合 FAST 分词器的动作块数 |

检查点加载时，原生 FineART-VLA 权重可直接载入，PI0.5/OpenPI 格式的权重则需转换。若转换时缺少语言头权重而保留了词嵌入，加载器会复制词嵌入作为语言头的初值（低层 π0.5 推理不输出词表 logits，而预训练 PaliGemma 的词嵌入与语言头共享权重，复制可避免从随机参数学起）。比较从发布基座和从 π0.5 开始微调的结果时，应分别记录语言头的初始化方式和实际加载的处理器（[modeling_fineart_vla.py#L1473](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1473)）。

### 5.2 FAST 词表偏移与空间问答

动作码从 PaliGemma 词表末端向前映射。设词表大小为 $V$，对单个码号 $c$，映射公式为 $\operatorname{id}(c)=V-1-\texttt{fast\_skip\_tokens}-c$。以 $V=257152$、码号 $0\ldots1023$ 为例，两种偏移对应的词表区间如下（第 4.1 节默认仅屏蔽 ID 小于 256000 的 FAST 区间，正是以此处的 256000 为界；[tokenizer_processor.py#L438](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L438)）：

| `fast_skip_tokens` | 码 0 | 码 1023 | 占用区间 |
|---:|---:|---:|---|
| 1152 | 255999 | 254976 | `[254976,256000)` |
| 128 | 257023 | 256000 | `[256000,257024)` |

> [!WARNING] 旧权重与位置 token 共用嵌入行
> 偏移 128 用于兼容旧权重，对应区间恰好是位置 token 的保留范围。若用该基座继续训练空间问答，同一嵌入行可能同时表示关节轨迹码和图像坐标。偏移 1152 可避开位置与分割 token，但直接修改旧配置会改变预训练动作码对应的嵌入行（[fineart_vla.mdx#L158](../../../lerobot/docs/source/fineart_vla.mdx#L158)）。

### 5.3 动作分词器的拟合与重构误差

带配方的训练任务在非续训模式下按当前配置重建处理器。因此，即使模型权重来自已有检查点，微调时仍可能针对新数据集重新拟合 FAST 分词器。续训时，训练脚本则保留检查点处理器中的统计量与已保存的分词器（[lerobot_train.py#L641](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L641)）。

启用自动拟合且提供数据集来源时，`resolve_fast_tokenizer` 将数据版本、动作块长度、选用回合、采用相对动作的维度和动作统计量传给拟合流程；否则沿用指定分词器。拟合时从足够长的回合内抽取完整动作块，按训练所用的动作表示转换，再划分拟合集与验证集，默认分别为 1024 块和 256 块（[fit_fast_tokenizer.py#L512](../../../lerobot/src/lerobot/policies/fineart_vla/fit_fast_tokenizer.py#L512)，[fit_fast_tokenizer.py#L425](../../../lerobot/src/lerobot/policies/fineart_vla/fit_fast_tokenizer.py#L425)）。

验证集用于衡量动作块经编码和解码后的重构误差，策略的执行成功率需另行评估。重构结果须与原动作形状相同且所有数值有限。默认要求整体均方根误差（RMSE）至多为 0.10；对取值范围超过 $10^{-8}$ 的每个动作维度，还要求该维 RMSE 至多为 0.20（[fit_fast_tokenizer.py#L205](../../../lerobot/src/lerobot/policies/fineart_vla/fit_fast_tokenizer.py#L205)）。

例如，在一段夹爪开合的 14 维轨迹中，若夹爪这一维的 RMSE 为 0.30，其余 13 维均为零，整体 RMSE 仅为 $0.30/\sqrt{14}\approx0.080$，低于整体阈值。由于夹爪的重构误差超过逐维阈值 0.20，重构检查仍会拒绝该分词器，从而避免大量低误差关节掩盖夹爪的偏差。

> [!NOTE] 重新拟合分词器对预训练词表嵌入的影响
> 沿用原检查点的 FAST 分词器可保留预训练学到的动作码嵌入对齐，但跨机型或改换动作表示后重构误差可能超标；重新拟合新分词器能满足当前数据集的重构阈值，但新旧 BPE 码号不再对应相同频域符号，主干的 FAST 嵌入行须重新适配。由于部署时跳过离散解码，这一适配只影响训练期主干辅助监督的收敛速度，不改变连续动作专家的推理接口。

### 5.4 长时程任务的实验对照

论文附录 A.4 比较了总任务直接控制、周期性生成子任务和人工指定子任务三种方式，三者共用连续动作专家。定位长时程操作中的失误时，可固定图像、机器人状态、动作表示与更新节奏，仅替换语言条件，观察同一阶段的抓取结果与夹爪偏移。

若人工确认的子任务能使策略准确抓取，而周期生成的子任务导致失误，应先检查生成文本是否符合当前操作阶段、训练时有效标签是否覆盖该阶段，以及指令更新是否及时。若三种语言条件下夹爪均在同一位置发生偏移，则应优先检查相机输入和关节归一化统计量。
