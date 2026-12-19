# WALL-OSS 0.5：为什么训练比较动作，推理却积分速度？
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/groot|下一章：GR00T N1.7]]

在 `WallOSS05Model.forward` 里，动作投影的结果叫 `velocity`，平方误差却拿 `prediction` 与真实动作比较。到了 `generate_flow_action`，同一个投影的输出直接乘时间步长，加回带噪动作。两段代码能配合，是因为训练时多做了一次**从当前位置外推到干净端点**的计算。它还改变了不同噪声强度对梯度的贡献。

[Wall-OSS-0.5 技术报告](https://arxiv.org/abs/2605.30877)将预训练目标分成三类：离散动作预测把词表监督传回视觉语言主干，多模态预测维持视觉语言能力，连续流匹配提供部署动作。LeRobot 0.7.2 的 `wall_oss_05` 实现连续动作训练与采样、配方驱动的文本交叉熵和文本生成。配置只接受 `action_branch="flow"`；需要 FAST 离散动作接口时，参见另一代模型 [[algorithms/vla/wallx|WALL-X]]。

## 从一个标量推导损失

设归一化动作是 $A$、高斯噪声是 $\epsilon$。一次采时对整块动作共享。`noisy_training_input` 沿直线取中间点，端点在 $t=1$：

$$
X_t=(1-t)\epsilon+tA,\qquad v^*=A-\epsilon.
$$

如果知道该样本的真实速度，从 $X_t$ 再走 $1-t$ 就能到达 $A$。动作头输出估计速度 $v_\theta$，训练用同一个关系构造干净动作估计：

$$
\widehat A=X_t+(1-t)v_\theta,\qquad
\widehat A-A=(1-t)(v_\theta-v^*).
$$

于是每个有效标量的损失和对网络输出的导数分别是

$$
\ell=(1-t)^2(v_\theta-v^*)^2,\qquad
\frac{\partial\ell}{\partial v_\theta}=2(1-t)^2(v_\theta-v^*).
$$

这就是检查点配置里的 `use_x_pred=false`、`use_x_loss=true` 可以同时成立的原因。模型输出速度，训练在动作空间度量误差。本地执行路径直接写出了这个公式，见[加噪](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L363)与[端点重建和损失](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L701)。

取 $A=0.6,\epsilon=-0.4$，真实速度为 1。假设网络在两个时刻都预测 0.8：

| $t$ | $X_t$ | $\widehat A$ | 速度平方误差 | 本地端点平方误差 |
|---|---|---|---|---|
| 0.2 | −0.2 | 0.44 | 0.04 | 0.0256 |
| 0.8 | 0.4 | 0.56 | 0.04 | 0.0016 |

同样的速度误差，在较早时刻的损失大 16 倍。采时还会进一步改变训练分布：令 $u\sim\mathrm{Beta}(\alpha,\beta)$，$r=1-u$，时间变换为

$$
f(r)=s\frac{\lambda r}{1+(\lambda-1)r},\qquad t=f(r).
$$

[`_sample_time`](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L850) 从 `noise_scheduler` 读取参数。[LeRobot 基础权重配置](https://huggingface.co/lerobot/wall-oss-0.5/blob/03ab102b8c258a5333a8313f38b17c52e49eb467/config.json)给出 $\alpha=1.5,\beta=1,s=0.999$，未设 `time_shift` 时 $\lambda=1$。此时采样本身偏向小 $t$，端点损失又强调这一区间。若比较不同策略的训练曲线，应同时核对采样分布、损失空间和下面的归约分母。更多例子见 [[algorithms/foundations/objectives|学习目标]]。

## 8 维观测、7 维动作，模型为什么读到 26 个整数

模型要求状态和动作的**内部宽度**都为 26。配置允许真实特征分别取不超过 26 的宽度，二者可以不同。`WallOSS05Config.validate_features` 还会检查映射的相机键、状态和动作特征；输入缺少默认的腕部视角时，需要明确调整 `camera_key_mapping`。[配置约束](../../../lerobot/src/lerobot/policies/wall_oss_05/configuration_wall_oss_05.py#L120) · [[algorithms/training/normalization|归一化与统计量]]

沿[处理器工厂](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L592)追踪一批状态 `[B,8]`、动作 `[B,32,7]` 的样本：

1. 在原宽度上用各自的 `q01` 和 `q99` 归一化，截到 $[-1,1]$。对非常量维度，$z=2(x-q_{01})/(q_{99}-q_{01})-1$。默认分位数模式下，若两个分位数相等，正向分母换成 1，逆向保留零跨度。例如两分位数都为 0.5，原值 0.5 映射到 −1，逆向任意有限预测都恢复成 0.5。[通用公式](../../../lerobot/src/lerobot/processor/normalize_processor.py#L389) · [专用常量处理](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L505)
2. 状态右侧补 18 个零，动作右侧补 19 个零。得到 `[B,26]` 和 `[B,32,26]`。补齐在归一化之后发生，真实通道的统计量无需为虚拟关节扩展。[状态补齐](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L403) · [动作补齐](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L439)
3. 分词器取最新状态，用 `linspace(-1,1,513)[:-1]` 的 512 个左边界分箱。对已截断的 $z$，可写作 $k=\min(511,\lfloor256(z+1)\rfloor)$。因此 −1、0、0.5、1 对应 0、256、384、511。它把 26 个编号用空格连接，替换提示里的 `<|propri|>`。18 个补零位置都写成 `256`，真实零和补齐零在文字中相同。一个整数还可能被拆成多个词元。[状态离散化](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L317)
4. 动作仍是连续浮点数。`dof_mask` 由 `arange(26) < action_dim` 生成，广播成 `[B,32,26]`。本例每步只开启前 7 项。它依据输出特征宽度生成，无法表达中间缺一关节、尾部又有有效值的布局；先把控制器坐标顺序对齐，再使用前缀补齐。

预测接口返回原生 `[B,32,26]`，后处理先裁到 7 维再按 7 维统计量反归一化。若另设 `postprocess_action_dim=6`，会在恢复物理量后再切到 6 维。换成 10 也无法把已经裁过的 7 维扩展为 10 维。恢复旧检查点时，[`reconcile_wall_oss_05_processors`](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L517) 会重新插入补齐和裁切步骤，并同步当前动作宽度及相机映射。

## 把视觉、子任务和未来动作排进同一行

默认相机顺序是 `face_view`、`right_wrist_view`。映射按模型槽位去重，后提供的相机键可替换同一槽位。图像有时间轴时取末帧，浮点输入截断到 `[0,1]` 再转 `uint8`，长边缩放至 448。实际图像按样本、映射键顺序收集；提示按相同的映射值生成相机名。若图像处理器给出网格 `[1,32,32]`、空间合并倍率 2，则每幅展开为 256 个图像位置。两幅图已占 512 个位置，默认总上限 1000，再扣除 32 个动作查询，最多剩 456 个位置给标记、数字状态、指令和消息。[相机与提示](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L109) · [图像排列和占位扩展](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L266)

视觉塔生成的特征按 `image_token_id` 写回词嵌入，数量不符立即报错。位置张量 `[3,B,L]` 只给有效位置分配连续的文字坐标或图像的时间、高度、宽度坐标。处理器采用左补齐，使不同长度的动作请求都能把最后 32 个位置留给动作。[多模态位置](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L432) · [特征数量校验](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L485)

启用[内置配方](../../../lerobot/src/lerobot/policies/wall_oss_05/configuration_wall_oss_05.py#L35)后，用户轮次和可选的 `subtask` 目标都标为 `low_level`。因此同一行可同时包含文本答案和连续动作。用“收拾桌面”为例，序列的逻辑顺序是：

```text
系统、相机与任务 → 询问下一子任务 → 助手：拿起杯子，结束标记
→ 再次给出任务、动作请求与离散状态 → 助手起始标记 → 动作0 … 动作31
```

目标区间由临时边界标记包住，在图像和状态占位展开后才移除并计算字符偏移。分词后仅把与目标相交的有效 token 写进 `text_labels`，其他位置为 `-100`。目标助手文本和结束标记可监督下一词；后续动作通过因果注意力能读到训练样本里的真实子任务。缺少目标但有 `low_level` 时直接使用原生动作提示；只有文本目标且无低层流时，该行没有动作查询。[提示分支](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L161) · [标签和类型](../../../lerobot/src/lerobot/policies/wall_oss_05/processor_wall_oss_05.py#L322)

这会带来一个部署选择。训练时模型可以利用真实子任务；普通动作请求只提供当前传入的任务。若希望复现分步决策，需要在运行时先生成或提供子任务，再把它送入下一次动作请求。共用渲染器中 `vqa` 保留原问题，`next_subtask` 使用配方里目标之前的消息，见 [[architecture/language|语言请求与训练标注]]。

## 1024 维动作专家如何读取 2048 维视觉语言特征

`moe_token_types` 由 `input_ids == action_token_id` 生成。类型 0 处理文字、图像以及写进文字的状态编号，类型 1 处理连续动作。以公开 4B 配置为例，36 层解码器中两种类型在各层分别使用自己的 RMSNorm、QKV 投影、输出投影和 SwiGLU 前馈层。[解码层](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L225)和[分专家前馈层](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L115)保留各自宽度。

| 位置 | 有效隐藏宽度 | 前馈中间宽度 | 送入联合注意力前的 QKV 宽度 |
|---|---:|---:|---:|
| 图文与状态编号 | 2048 | 11008 | 2560 |
| 连续动作 | 1024 | 2048 | 2560 |

动作输入先把 `[X_t;dof_mask]` 的 52 个分量投影为 1024 维，与同宽的正弦时间嵌入拼接，经两层投影和 SiLU 后补零到 2048，便于同图文位置共用一个张量。[动作嵌入](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L334)

两种专家都将自己的有效宽度映射为 16 个查询头、2 个键头、2 个值头；每头 $2048/16=128$ 维，故拼接宽度为 $(16+2+2)\times128=2560$。Q、K 施加旋转位置编码后，键值头各供 8 个查询头使用。所有位置在同一次注意力中交换信息，再由各自的输出投影返回有效宽度。这样动作查询可以和图像键直接做内积，动作前馈层仍只处理前 1024 维。[联合注意力](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L139)

和旧 `wall_x` 最关键的差异在可见关系。0.5 的[显式掩码](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L427)为

$$
M_{bij}=\mathbf1[j\le i]\land P_{bi}\land P_{bj},
$$

其中 $P$ 是有效 token 标记。补齐位置既不能读也不能被读。动作 0 看不到动作 1，动作 1 能看到动作 0。底层调用虽然写着 `is_causal=False`，完整下三角规则已经放在 `attn_mask` 中。一次前向可并行计算整块带噪查询，因果关系限制的是信息可见性。

## 混合批次怎样计算总损失

`WallOSS05Policy.forward` 先要求三维的 `[B,H,26]` 动作张量，即使一批配方最后只留下文本监督，也会访问 `batch[action]`。$H$ 比 `chunk_size` 短时补零并关闭多余时间行，比它长则报错。策略把每步是否有有效通道、`wall_oss_05.predict_actions` 和 `pad.time.action` 合并成时间掩码。模型再依据实际动作 token 选行，并检查每个动作行的查询数恰好等于补齐后的动作长度。[外层时间掩码](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L883) · [模型按行收集](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L666)

将时间掩码和自由度掩码相乘记为 $W$。文本损失将标签左移一位，仅对有效监督位置的隐藏向量计算词表 logits。默认总损失为

$$
\mathcal L_{\rm flow}=\frac{\sum W(\widehat A-A)^2}{\max(1,\sum W)},\qquad
\mathcal L=\mathcal L_{\rm flow}+0.1\mathcal L_{\rm text}.
$$

例如一行只回答问题，另一行同时回答子任务并预测 7 维动作，32 步中末 2 步是补齐帧。流分母为 $30\times7=210$。若全部有效标量误差都是 0.2，则流损失为 0.04。若两行全部有效文本 token 的平均交叉熵为 1.5，最终损失为 0.19。模型对象还返回未加权的分项和，实际交给训练器的是策略层按 `flow_loss_weight`、`text_loss_weight` 重新组合的值。两项均缺失会报错；有动作查询但有效掩码全零时，分母下限使流项为零。[文本计算](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L636) · [策略加权](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L919)

## 十次积分只编码一次观测

从 $X_0\sim\mathcal N(0,I)$ 开始，令 $t_i=f(i/10)$，使用前面的同一时间变换。默认 $t_0=0,t_{10}=0.999$，每步增量为 0.0999。采样直接使用速度：

$$
X_{i+1}=X_i+(t_{i+1}-t_i)v_\theta(X_i,t_i).
$$

若把训练中的 $\widehat A$ 代入更新式，就重复计入了 $X_i$。例如 $X_i=0.4,v_\theta=0.8$ 时，默认一步应得到 $0.47992$。[时间网格](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L348)与[采样实现](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L719)共同决定步长；本地配置强制 10 步。

为什么前缀可以缓存？令整行长度为 $L$，动作长度为 $T$，前缀长为 $P=L-T$。每层前缀的查询只读取前缀，替换动作不会改变前缀的隐藏状态。代码先要求前缀至少有一个位置且不含动作，最后 $T$ 个位置全部是动作；然后按下面的顺序计算：

1. 编码视觉和文字，计算整行多模态位置、旋转嵌入与因果掩码。只把前 $P$ 项送入解码器，逐层保存键和值，各为 `[B,2,P,128]`。
2. 每轮根据当前 $X_i$ 重建 $T$ 个动作嵌入。每层把新动作键值接到原前缀之后，传入 `[B,T,P+T]` 的掩码切片。旧一轮动作键值随该轮结束丢弃。
3. 从动作位置的前 1024 维投回 26 维速度，更新整块。下一次新观测会重新建立前缀缓存。`select_action` 在队列为空时取前 `n_action_steps` 步，默认 32；`reset` 清空队列。

假设 $P=640,T=32$，十次全序列解码需处理 $10\times672=6720$ 个查询位置，复用前缀后为 $640+10\times32=960$。这项计数只描述解码器的查询位置；每个动作查询仍要读取前缀键值。仓库已有[整序列参考计算与缓存对照](../../../lerobot/tests/policies/wall_oss_05/test_wall_oss_05.py#L825)，可跟踪相同噪声、不同左补齐长度及换图后的结果。另见[缓存拼接](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L199)与[队列](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L983)。

文本生成走独立循环。所有位置的专家类型置 0，词表头和输入嵌入共享权重。默认贪心续写，正温度可配合 `top_p`，公共接口最多生成 100 个新 token 并返回一条字符串。该循环复用图像嵌入，逐词扩展后重新解码完整序列；动作采样的前缀缓存仅在 `generate_flow_action` 中构造。[词表权重共享](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L415) · [文本循环](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L598)

## 选择权重与训练配置

`wall_oss_05` 的[额外依赖](../../../lerobot/pyproject.toml#L276)引入 Transformers。策略用 `vlm_config` 创建模型，标准持久化路径加载权重；`pretrained_name_or_path` 和 `tokenizer_revision` 指向处理器资源。只指定类型而没有检查点提供的 `vlm_config` 会在[构建主干](../../../lerobot/src/lerobot/policies/wall_oss_05/configuration_wall_oss_05.py#L154)时失败。默认 BF16 初始化后，[动作处理器及解码器 RMSNorm](../../../lerobot/src/lerobot/policies/wall_oss_05/modeling_wall_oss_05.py#L813)转为 FP32。微调预设 AdamW 学习率 $5\times10^{-5}$、梯度裁剪 1.0，预热 1000 步。[优化参数](../../../lerobot/src/lerobot/policies/wall_oss_05/configuration_wall_oss_05.py#L111)

若目标是联合微调，先核对实际加载的 `use_language_recipe`。本地数据类默认 `true`，上述公开基础权重的 `config.json` 中保存的是 `false`。重建管线时需要存在配方，且该开关开启或显式提供 `recipe_path`，训练消息才会渲染。[训练脚本](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L642)在新微调且存在配方时按当前配置和训练统计重建处理器，恢复训练时沿用检查点管线。若日志里一直只有流损失，应依次查看实际开关、该帧是否匹配子任务、目标区间是否在截断后仍有有效标签。若任务只需连续控制，优先核对 26 维前缀里的坐标含义、相机映射与分位数统计，再决定是否引入语言监督。
