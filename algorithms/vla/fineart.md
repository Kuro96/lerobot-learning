# FineART-VLA：让同一套权重学会说出子任务和执行子任务
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/molmoact2|下一章：MolmoAct2]]

“准备早餐”可以对应拿盘子、夹吐司、倒饮料等数十秒动作。若每帧只有同一个总任务标签，策略要从画面中自行推断眼下的目标。FineART 给轨迹标上随时间变化的子任务。于是同一帧有两种用途：给总任务，让模型说出当前该做什么；给当前子任务，让模型学习接下来的关节轨迹。

[FineART 论文第 4.1 节与附录 A](https://arxiv.org/html/2609.36416v3) 在 [π₀.₅](https://arxiv.org/abs/2504.16054) 上加入语言预测、分层执行和 [知识隔离](https://arxiv.org/abs/2505.23705)。论文的双臂设置使用俯视和两路腕部相机、14 维关节及夹爪、50 步动作块。下文沿本地 `fineart_vla` 的一批数据，追踪三件事：哪些输出有标签，哪些 token 能互相看见，哪些参数能收到梯度。这三种选择由不同的代码控制。

## 同一帧的两个条件分布

记图像和机器人观测为 $o$，总任务为 $g$，子任务为 $s$，未来动作为 $A$，由同一动作压缩出的离散码为 $c$。论文式 (1) 可以写成

$$
p_\theta(s,c,A\mid o,g)
=p_\theta(s\mid o,g)\,
  p_\theta(c\mid o,s)\,
  p_\theta(A\mid z_\theta(o,s)).
$$

第一个因子给出语言计划，第二个让视觉语言主干学习动作语义，第三个用连续动作专家生成轨迹。部署时选择一个子任务 $\hat s$ 后，动作专家直接以新的观测和 $\hat s$ 为条件。若要计算完整边缘分布 $p(A\mid o,g)$，需对所有可能的 $s$ 加权求和；实际控制器通常保留一条指令，直到下一次更新。这个近似解释了为什么一个错误的动词会影响不止一个动作块。

在 LeRobot 中，[FineARTVLAPolicy](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L722) 继承 `PI05Policy`，把核心换成 `FineARTVLAPytorch`。配置也 [继承 PI05Config](../../../lerobot/src/lerobot/policies/fineart_vla/configuration_fineart_vla.py#L58)。默认的 [两套 Gemma 参数](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L334) 分别是宽 2048 的语言主干、宽 1024 的动作专家，各 18 层、8 个查询头、1 个键值头、每头宽 256。两个分支的隐藏宽度不同，投影到注意力头后仍能沿序列轴拼接键值。基础网络可对照 [[algorithms/vla/pi05|π₀.₅ 的视觉语言前缀与连续动作专家]]。

### 发布基座与新配置

| 参数 | 0.7.2 新建配置 | [发布的 `fineart_vla_base` 配置快照](https://huggingface.co/lerobot/fineart_vla_base/blob/b6cf4faf2630f971dd390bc32365e9d9c330da8e/config.json) |
|---|---:|---:|
| `chunk_size` / `n_action_steps` | 50 / 50 | 50 / 50 |
| `max_action_dim` / `num_inference_steps` | 32 / 10 | 32 / 10 |
| `tokenizer_max_length` | 200 | 128 |
| `max_action_tokens` | 256 | 384 |
| `fast_skip_tokens` | 1152 | 128 |
| `flow_num_repeats` | 5 | 1 |
| `fast_tokenizer_fit_samples` | 1024 | 16384 |

新配置见 [继承的长度、归一化和时间参数](../../../lerobot/src/lerobot/policies/pi05/configuration_pi05.py#L56) 与 [FineART 训练参数](../../../lerobot/src/lerobot/policies/fineart_vla/configuration_fineart_vla.py#L73)。两列中，词表偏移会改变动作码所指的嵌入行，流重复数则改变每次更新的噪声抽样数。前者需要匹配既有权重；后者可在算力预算内调整。[检查点加载器](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1473) 区分原生权重与需要转换的 PI0.5/OpenPI 权重，转换时若缺语言头而有词嵌入，复制嵌入权重作为初值。对比从基座和从 π₀.₅ 起步的实验时，应分别记录语言头初始化和实际加载的处理器。

## 处理器如何决定一条样本学什么

[默认配方](../../../lerobot/src/lerobot/policies/fineart_vla/configuration_fineart_vla.py#L26) 和 [包内 subtask.yaml](../../../lerobot/src/lerobot/configs/recipes/subtask.yaml#L4) 都有两个分支。当前帧任务为 `Prepare breakfast`，时间线上生效的子任务为 `Place toast on the plate`。下表省略图片和填充。

| 被抽中的分支 | 训练文本 | `text_labels` | `predict_actions` |
|---|---|---|---|
| `high_level_subtask`，0.30 | `User: Prepare breakfast`，下一行 `Assistant: Place toast on the plate` 加结束符 | 仅助手正文及结束符对应的位置 | 假 |
| `low_level_execution`，0.70 | `User: Place toast on the plate, State: …;` | 全部为 `-100` | 真 |

这两个比例是配方抽样权重。[处理器工厂](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L447) 依次重命名、补批维、可选地转相对动作、做数值归一化；然后分别尝试运行时渲染、训练渲染、文本分词、可选 FAST 动作分词，最后迁移设备。原始 `language_persistent`、`language_events` 经 [训练消息渲染](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L68) 变成 `messages_rendered`、`message_streams` 和 `target_message_indices`。缺少可用标注时，可用非空任务回退到低层指令；批内连回退文本也没有的样本可能被滤掉。

这里要区分两条常见的回退路线：

- `recipe` 存在且只有普通任务时，[文本步骤](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L302) 可以合成 `low_level` 用户消息，继续产出 `predict_actions=true` 和无监督的文本标签。动作训练仍有意义，子任务生成缺少学习信号。
- `recipe=None` 且关闭 FAST 时，工厂直接调用 π₀.₅ 的处理器。若批中同时没有 `text_labels` 和 `predict_actions`，策略会 [委托给父类前向](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L792)。`recipe_path=None` 本身仍会启用内置配方；指定外部路径时，[配置初始化](../../../lerobot/src/lerobot/policies/fineart_vla/configuration_fineart_vla.py#L170) 把解析出的配方存进 `recipe`，随后清掉路径。

### 状态数字、角色头和监督边界

[FineARTVLATextTokenizerStep._encode_messages](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L364) 根据 `message_streams` 中是否存在 `low_level` 设置 `predict_actions`。只要存在，就把状态拼到最后一个用户消息。纯高层样本不追加状态文本。默认 `QUANTILES` 归一化后，[分箱函数](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L74) 用从 $-1$ 到 $1-2/256$ 的 256 个左端点。对 $-1\le z<1$，

$$
b(z)=\lfloor128(z+1)\rfloor.
$$

例如 $(-1,-0.5,0,0.5,1)$ 写成 `0 64 128 192 255`。精确的右端点和更大值都进最后一箱；小于 $-1$ 的值会得到 $-1$。这条路径直接用 `digitize` 的结果减 1。若分位范围外的观测频繁出现，检查生成的状态文本比只检查状态维数更能发现偏差。

[格式化函数](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L245) 为每条消息加 `User: ` 或 `Assistant: ` 和换行，记录正文字符区间，目标正文含 EOS。分词时取得每个 token 的字符区间，若它与任何目标区间重叠且注意力位有效，就把 token ID 写入 `text_labels`；其他位置为 `-100`。例如 `User: A` 后换行再接 `Assistant: B`，第二段正文从字符下标 19 开始，角色头只提供上下文。超长输入按最大长度截断，若整个助手正文被截掉，该样本的目标计数就会变成零。

自定义配方还可把 [带标签的点、框](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L175) 变成 `<locNNNN>`，按 `y,x` 或 `y1,x1,y2,x2` 排列，使用 $\operatorname{round}(1023u)$ 并限制在 0～1023。比如点 $(0.75,0.25)$ 产生 `<loc0256><loc0767>`。只有目标消息上的空间答案会被改写。`say` 工具调用则被 [展平为文本标记](../../../lerobot/src/lerobot/policies/fineart_vla/processor_fineart_vla.py#L104)。要让这些能力进入损失，还需对应的标注与目标消息。

## 一段动作怎样产生两类监督

设一条双臂动作块为 `[50,14]`。相对化和归一化后的同一份数据有两条去向。其一是 [prepare_action](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1481) 补到 `[50,32]`，用于流匹配。其二是 [ActionTokenizerProcessorStep](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L425) 编成离散码，用语言模型学习下一码。后者接收的是处理器中的动作，发生在连续头补宽之前。

### FAST 的三个输出

[动作分词器](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L475) 逐样本编码，组装 `BOS + Action: + 动作码 + 结束片段`。其三个输出都是 `[B,F]`，其中 $F=$ `max_action_tokens`：

- `ACTION_TOKENS` 保存映射到 PaliGemma 词表的完整序列；
- `ACTION_TOKEN_MASK` 标出所有非补位位置，控制注意力；
- `ACTION_CODE_TOKEN_MASK` 只标动作码，控制 FAST 交叉熵。

FineART 工厂允许超长序列截断，序列长度上限还包括头尾。假设头部占 4 个位置，码有 255 个，$F=256$，那么只有 252 个码能参与监督。遇到长轨迹动作学习停滞时，要看第三个掩码的有效数量和截断警告。

[映射公式](../../../lerobot/src/lerobot/processor/tokenizer_processor.py#L438) 为 $\operatorname{id}(c)=V-1-\texttt{fast\_skip\_tokens}-c$。以词表大小 $V=257152$、码号 $0\ldots1023$ 为例：

| 跳过数量 | 码 0 | 码 1023 | 占用区间 |
|---:|---:|---:|---|
| 1152 | 255999 | 254976 | `[254976,256000)` |
| 128 | 257023 | 256000 | `[256000,257024)` |

第二个区间正好是位置 token 的保留范围。[本地使用说明](../../../lerobot/docs/source/fineart_vla.mdx#L158) 因此将 128 用于旧权重兼容，1152 用于避开位置与分割 token。若旧基座又要学空间问答，同一词表行可能同时表示关节轨迹码和图像坐标；只改偏移也会让预训练动作码换行。关于 FAST 如何从轨迹得到码，见 [[algorithms/vla/fast|FAST 动作压缩]]。

### 用数据集拟合时要检查什么

[训练脚本](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L641) 对带配方的非续训任务按当前配置重建处理器。因此即使模型从已有检查点微调，也可能重新拟合动作分词器。续训则保留检查点处理器的统计量和已保存的分词器。

[resolve_fast_tokenizer](../../../lerobot/src/lerobot/policies/fineart_vla/fit_fast_tokenizer.py#L512) 在自动拟合启用且有数据集来源时，传入数据版本、块长、选用回合、相对动作维度和动作统计量。否则沿用指定分词器。[拟合流程](../../../lerobot/src/lerobot/policies/fineart_vla/fit_fast_tokenizer.py#L425) 从足够长的回合内抽完整块，按训练的动作表示转换，再拆分拟合块和验证块。新配置默认 1024 个拟合块、256 个验证块。这里验证的是编码再解码的重构，独立于动作策略的执行成功率。

[重构检查](../../../lerobot/src/lerobot/policies/fineart_vla/fit_fast_tokenizer.py#L205) 要求形状相同且数值有限，整体 RMSE 默认至多 0.10，变化幅度超过 $10^{-8}$ 的每个动作维度还须满足 RMSE 至多 0.20。若 14 维中只有一个活动夹爪维的 RMSE 达 0.30，其余 13 维为零，整体为 $0.30/\sqrt{14}\approx0.080$，逐维检查仍会拒绝。这个边界能防止少数关键关节被平均值掩盖。

## 为什么动作专家看不到真实 FAST 码

[联合前向](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L933) 一次嵌入图像、语言和可选 FAST 序列。以三路图像为例，设每路视觉塔输出 $I$ 个位置、语言补到 $L$、FAST 补到 $F$，则前缀长度 $P=3I+L+F$。视觉入口沿用 [π₀.₅ 的保比例缩放与补边](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1357)，像素从 $[0,1]$ 变为 $[-1,1]$，缺图用无效掩码屏蔽。语言和图像在 [embed_prefix](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L772) 中相接。

先看语言目标。[监督位置](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L886) 对应的因果标记置真，追加的 FAST 段也逐位标真。令标记为 $m_j$，段号为 $r_j=\sum_{u\le j}m_u$。[公共注意力函数](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L60) 允许有效查询 $i$ 读取有效键 $j$，条件为 $r_j\le r_i$。例如 `[0,0,0,1,1]` 的前三个提示位置互相可见，第四个可读前三个和自身，第五个能读全部。计算下一词时，第四个位置的隐藏状态用于预测第五个，避免提前读到答案。

再看连续头。若让它看到正确 FAST 码，等于把待生成动作的另一种编码提供给模型，部署时这份信息会消失。故 [单次采样路径](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1030) 额外清掉“连续动作查询 → FAST 键”的矩形区域，动作位置编号也跳过 FAST 段。假设非 FAST 前缀有效长度为 30、有效 FAST 长度为 12，动作第一步的位置仍是 30；否则位置编号本身就能泄露码长。

### 五次抽样共用一个前缀

取新配置 $B=2,T=50,D=32,K=$ `flow_num_repeats` $=5$。[多次采样路径](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1115) 先把动作重复为 `[10,50,32]`，独立抽 10 个时间和 10 块噪声。投影后经 `[5,2,50,1024] → [2,5,50,1024] → [2,250,1024]`，同一观测下的 5 份带噪动作沿序列轴并排。每份时间条件广播到自己的 50 步。

[注意力与位置构造](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1158) 形成 `[B,1,P+KT,P+KT]` 的稠密加性掩码。下图只画两份动作，省略补位。“前缀规则”包含上面的语言因果标记。

| 查询所在行 / 键所在列 | 图文 | FAST | 动作 1 | 动作 2 |
|---|---|---|---|---|
| 图文 | 前缀规则 | 隐藏 | 隐藏 | 隐藏 |
| FAST | 可见 | 因果 | 隐藏 | 隐藏 |
| 动作 1 | 可见 | 隐藏 | 双向 | 隐藏 |
| 动作 2 | 可见 | 隐藏 | 隐藏 | 双向 |

动作到动作是块对角矩阵。每份动作的起始位置也相同。若不同噪声副本能互相读取，就可能借第二个低噪声副本来推断第一个高噪声副本的目标。共享前缀节省了重复的视觉语言计算，稠密掩码的边长则随 $KT$ 增加。若示例中取 $I=256,L=200,F=256$，得到 $P=1224$，联合长度为 1474。把 $K$ 改为 1 走另一条前向，联合长度变成 1274。

## 看得见上下文，为何梯度回不去

设视觉语言前缀产生 $K_p,V_p$，动作产生 $Q_a,K_a,V_a$，$\operatorname{sg}$ 表示前向值不变、反向导数为零。打开 `knowledge_insulation` 时，[共享联合层](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L270) 对动作查询使用

$$
\operatorname{Attn}\left(Q_a,[\operatorname{sg}(K_p);K_a],
[\operatorname{sg}(V_p);V_a],M_a\right).
$$

语言查询使用原有键值，且前缀看不到连续后缀。动作仍受画面和指令影响，流匹配梯度到前缀键值的两条路径都被切断。若 $\phi$ 只属于视觉语言主干，$\psi$ 只属于连续专家，则默认配置下

$$
\nabla_\phi L=\nabla_\phi L_{\rm text}+\nabla_\phi L_{\rm FAST},\qquad
\nabla_\psi L=10\nabla_\psi L_{\rm flow}.
$$

把动作标签离散化的意义在这里显现：主干可以从 FAST 交叉熵学动作信息，同时避开连续专家的速度误差。关闭隔离时，流损失也能经前缀键值更新主干。若启用隔离且只传流目标，联合分支会 [跳过前缀梯度记录](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L948)。`train_expert_only=true` 则直接冻结主干，与启用文本或 FAST 监督冲突，[配置检查](../../../lerobot/src/lerobot/policies/fineart_vla/configuration_fineart_vla.py#L185) 会拒绝该组合。若只想减小语言头更新，还可调整 [参数组学习率](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1497)，时间映射和自适应归一化另有相对专家学习率的乘数。

## 三个分母决定混合批的实际权重

[策略前向](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L780) 先判断是否有样本需要动作，再选择联合前向或只运行语言主干。默认加权为

$$
L=10L_{\rm flow}+L_{\rm FAST}+L_{\rm text}.
$$

**连续动作。** 设 $r\sim\mathrm{Beta}(1.5,1)$，$t=0.001+0.999r$，$E$ 为标准高斯噪声，则 $X_t=(1-t)A+tE$，目标 $U_t=E-A$。[后缀嵌入](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L819) 将 $X_t$ 投影到专家宽度，并把正余弦时间编码送进两层 MLP 作为自适应归一化条件。例如 $A=0.6,E=-0.2,t=0.25$ 时 $X_t=0.4,U_t=-0.8$。取 [预测的前 $d$ 个实际动作维](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1198)，先对每条样本的 $K\times T\times d$ 个误差求平均，再按 [predict_actions](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L298) 筛选样本求均值。此分支未按 `pad.time.action` 改变时间分母，因此轨迹尾部重复的目标也会参与这次平均。

**文本。** [移位交叉熵](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L403) 使用前一位置预测下一标签，按全批有效目标 token 归约。默认另加 $10^{-4}(\log\sum_j\exp z_j)^2$，约束词表 logits 的对数配分函数，见 [小批量直接计算](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L312)。若没有有效标签，这项为零。

**FAST。** [动作码交叉熵](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L461) 把移位后的 `ACTION_CODE_TOKEN_MASK` 与样本级 `predict_actions` 相交。先按有效码数分组计算交叉熵，再按组内样本数加权，等价于每条有有效码的样本等权。文本的 z-loss 参数没有传给这里。

举一个可手算的混合批。第一条只学语言，含 z-loss 的文本平均为 1.2。第二、三条学动作，连续误差各为 0.04、0.16；两者各有 2 和 6 个有效码，平均交叉熵为 0.8、1.6。于是

$$
L_{\rm flow}=0.10,\qquad L_{\rm FAST}=(0.8+1.6)/2=1.2,\qquad L=3.4.
$$

若误按所有码平均，FAST 会变成 1.4。若改用 `reduction="none"`，三条样本各自得到 `1.2, 1.2, 3.2`，再直接平均约 1.867。原因是分支缺席的样本在逐样本向量里为零，默认归约却有三个不同的有效分母。接入 [[algorithms/reward/weighting|按样本加权的训练]] 时要区分这两种统计口径。

论文式 (2) 和附录 A.3 描述同一动作块上的联合目标。本地配方进一步控制各项目标是否参与：整批为高层时跳过流和 FAST，混合批中高层行也会被排除出动作损失。若把 `text_loss_weight` 单独设成 0，却仍抽到全高层批次，三项都可能关闭，触发 `nothing to train`。若目的是仅按总任务学动作，应让配方直接渲染低层总任务，或采用前述普通 π₀.₅ 路径。

## 运行时：语言更新和动作重规划是两次调用

论文附录 A.4 比较总任务直控、周期生成子任务、人工指定子任务。三者共用连续专家。LeRobot 把更新节奏交给运行时，详见 [[algorithms/methods/planning|分层控制与子任务切换]]。默认配方按两次调用完成分层推理：

1. **请求子任务。** [同步后端](../../../lerobot/src/lerobot/inference/sync.py#L161) 清理积压动作，给观测加查询类型与文本。[运行时渲染器](../../../lerobot/src/lerobot/processor/render_messages_processor.py#L231) 取 `next_subtask` 对应的目标之前的提示；`vqa` 则直接放入问题。`generate_text` 要求一条观测，`memory_scratchpad=true` 的组合回答需专用控制器。
2. **生成语言。** [select_message](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1321) 首次运行完整图文前缀，从最后一个有效位置取 logits，以后复用缓存，每次仅送新 token。温度默认 0，取最大值，遇 EOS 或达到默认 128 个新 token 停止。采样前屏蔽计算出的 FAST 范围中低于 256000 的部分；`suppress_loc_tokens` 可额外屏蔽位置区间。这个选项默认关闭，空间问答需要这些 token。
3. **应用指令。** [推理引擎](../../../lerobot/src/lerobot/inference/base.py#L604) 在锁内确认该轮计划仍有效，再将回答设为当前任务，开始下一轮计时，并等待至少一次新动作。生成期间如果操作员已换目标，过期回答会被丢弃。[运行时默认间隔](../../../lerobot/src/lerobot/rollout/configs.py#L319) 为 10 秒；文档里 `autosteer_interval_s=3` 是示例配置。
4. **按子任务采样。** `predict_action_chunk` 默认进入 [父类采样](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L929)，用当前图像、子任务和状态重新计算前缀缓存，从 $t=1$ 的噪声开始，默认 10 轮更新 $X\leftarrow X-\hat v/10$。[FineART 的 denoise_step](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L190) 每轮只运行动作后缀，随后把各层缓存裁回前缀长度。最终 `[B,50,32]` 切回 `[B,50,14]`，经反归一化和可选的绝对动作还原后执行。

若控制频率假设为 25 Hz，`n_action_steps=10` 时每 0.4 秒取新观测重算动作，语言间隔若设为 3 秒，一条子任务可跨约 7～8 个重规划周期。实际还要计入生成耗时和调度等待。动作队列由 [继承的 select_action](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1487) 管理。自定义训练若把任务和助手答案放在同一条动作条件序列，运行时还应提供 [OBS_LANGUAGE_CAUSAL_MARKS](../../../lerobot/src/lerobot/policies/fineart_vla/modeling_fineart_vla.py#L1601)，让生成部分沿用训练时的可见性。

这也给出了一个定位长任务失误的方法：保留相同的图像、状态、动作表示和更新节奏，分别用总任务、生成子任务、人工确认的子任务作条件。若人工指令下能准确抓取，优先查生成文本、有效标签覆盖和更新时机；若三种指令下夹爪都在同一位置偏移，优先查相机和关节统计量。若需要每个动作块都直接读取刚生成的推理 token，可对照 [[algorithms/vla/g05|G0.5 的同一次推理缓存]]。
