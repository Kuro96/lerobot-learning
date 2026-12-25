# 预训练策略的适配：参数冻结、全量微调与 LoRA

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|数据、优化与微调卷]] · [[algorithms/control/index|下一卷：推理调度与真机控制]]

微调利用预训练策略已有的感知与控制能力，使策略适应新机器人的动作空间或新任务的观测条件。全量微调直接更新各层权重，局部微调冻结部分模块，低秩适配（LoRA）则固定选定层的原权重，学习与之形状相同的低秩增量。LeRobot 0.7.2 的训练入口 `lerobot-train` 通过 `make_policy` 加载策略，启用参数高效微调（PEFT）时可新建或恢复适配器（[lerobot_train.py#L625](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L625)）。

## 1. 迁移任务的输入与动作约定

相机改名只需在模型读取观测前用 `rename_map` 替换特征键，关节顺序变化则需要重排向量内部的分量。例如，基座按 `[肩,肘,腕,夹爪]` 解释动作，新数据按 `[夹爪,肩,肘,腕]` 存储。两者都能通过四维向量的形状检查，但直接用新数据训练会让肩关节的输出拟合夹爪命令。迁移前应逐维核对关节、方向、单位及对应的归一化统计量（见 [[architecture/core/features|特征契约]]、[[algorithms/training/actions|动作表示]] 与 [[algorithms/training/normalization|归一化]]）。

策略工厂将数据集或环境特征转换为策略特征，再按 `rename_map` 重命名。给定数据集元数据时，工厂从动作特征重新确定输出，仅在输入特征为空时从其余特征推导输入。若配置包含 `action_feature_names`，工厂还会从原始动作列提取各维名称，按组存储的名称依次展平。因此，若希望由新数据决定输入键，可显式置空 `policy.input_features`（[factory.py#L330](../../../lerobot/src/lerobot/policies/factory.py#L330)，[SmolVLA 微调示例](../../../lerobot/docs/source/peft_training.mdx#L18)）。

> [!NOTE] `rename_map` 与置空 `policy.input_features` 的适用边界
> 二者应对不同层面的键名差异。若新数据只是相机或状态键名不同、语义与预训练策略一致，应优先用 `rename_map` 映射到基座预期名称以复用编码器与特征契约；仅需工厂按新数据重算输入特征集合（如增减视角或更换特征键组合）时，才置空 `policy.input_features`。

动作维度从 7 增至 14 时，能否复用原投影取决于模型内部的动作空间。若模型已为不同机器人预留足够的维度，可按模型约定补齐输入、屏蔽无效分量，并将输出裁回 14 维。若最后一层的权重固定为 $W\in\mathbb R^{7\times1024}$，任何能与它相加的增量都只有 7 行，此时需要重建输出头，并在加载时明确允许缺失的权重。

> [!WARNING] FLUX 3 的权重形状检查
> 加载 FLUX 3 检查点时，加载器先滤除当前策略未使用的内容流。即使设为 `strict=False`，也只有为当前机器人新建的输入、输出头可以缺少权重或与旧权重形状不符。主干张量形状不匹配仍会触发异常（[modeling_flux3.py#L260](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L260)）。

> [!NOTE] 新任务微调与断点续训的处理器来源
> 开始新任务微调时，训练器采用当前数据集的统计量；指定语言配方时，还会按当前配置重建处理器。断点续训优先恢复检查点保存的处理器状态。两条路径都要求设备与特征满足基座策略的构造条件，加载适配器后仍需核对输入分布与动作接口（[lerobot_train.py#L641](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L641)）。

## 2. 参数冻结与梯度传播

设观测 $o$ 经参数为 $\theta_v$ 的编码器得到特征 $z=f_{\theta_v}(o)$，参数为 $\theta_a$ 的动作头据此输出 $a=h_{\theta_a}(z)$，示范动作 $a^\star$ 提供监督。若编码器 $f$ 中有待训练参数，任务损失 $L(a,a^\star)$ 对这些参数的梯度由链式法则给出：

$$
\nabla_{\theta_v}L=
\left(\frac{\partial z}{\partial\theta_v}\right)^{\!T}
\left(\frac{\partial a}{\partial z}\right)^{\!T}\nabla_aL.
$$

即使固定动作头的权重，编码器的梯度仍包含动作头对输入特征的导数。若在两者之间截断计算图，动作损失就无法沿这条路径更新编码器。由此可以区分四种常被统称为“冻结”的操作：它们分别控制参数梯度、前向计算模式、梯度传播路径和优化器更新。

| 操作 | 直接作用 | 对训练的影响 |
|---|---|---|
| `requires_grad_(False)` | 停止为该参数累积新梯度 | 若更早的层仍有可训练参数，反向传播仍需计算冻结层的输入梯度 |
| `eval()` | 切换 dropout 等依赖运行模式的计算 | 处于评估模式的层仍可接收参数梯度 |
| 对输出调用 `detach()` 或局部关闭梯度追踪 | 截断特定的计算图路径 | 即使上游参数允许求导，下游损失也无法沿该路径传回 |
| 将参数排除在优化器之外，或将组学习率设为 0 | 暂停相应权重的更新 | 零学习率组若仍有梯度，Adam 的一阶矩、二阶矩和步数仍可变化 |

> [!WARNING] 零学习率参数仍可参与全局梯度裁剪
> 训练器对全部模型参数执行全局梯度裁剪。即使主干的学习率为 0，只要它的梯度使全局范数超过裁剪阈值，动作头的梯度也会按同一比例缩小。显式冻结主干并清除残留梯度后，只有其余参数的梯度参与范数计算（见 [[algorithms/training/optimization|优化器与分组调度]]）。

### 2.1 π0 与 SmolVLA 的默认冻结范围

π0 与 SmolVLA 都能单独冻结视觉编码器，也能冻结整个视觉语言模型（VLM）。两者的默认训练范围有明显差异：π0 默认允许梯度传入视觉和语言分支，SmolVLA 则默认固定 VLM，训练动作专家，并通过独立开关控制状态投影。

| 配置项 | π0 默认值 | SmolVLA 默认值 | 启用时的作用 |
|---|---|---|---|
| `freeze_vision_encoder` | `False` | `True` | 冻结视觉编码器，在 π0 中对应 PaliGemma 的 `vision_tower` |
| `train_expert_only` | `False` | `True` | 冻结整个 VLM；π0 的动作专家和外部投影仍可训练（[configuration_pi0.py#L88](../../../lerobot/src/lerobot/policies/pi0/configuration_pi0.py#L88)，[configuration_smolvla.py#L69](../../../lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py#L69)） |
| `train_state_proj` | — | `True` | 允许 SmolVLA 更新状态投影（[modeling_smolvla.py#L594](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L594)） |

训练器在每次前向计算前调用 `policy.train()`。为使冻结部分保持评估模式，π0 重写了 `train()`：先由父类统一切换各子模块的模式，再对配置指定的冻结部分调用 `eval()`。这样，冻结整个 PaliGemma 时，动作专家仍可在训练模式下使用它提供的特征（[lerobot_train.py#L217](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L217)，[modeling_pi0.py#L266](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L266)）。

> [!NOTE] SmolVLA 关闭 `train_expert_only` 后的冻结范围
> VLM 的 `lm_head`、文本末端归一化权重和最后一个文本层仍保持冻结。若 VLM 与专家的层数不同，且 VLM 层数是专家层数的整数倍，还会冻结倒数第二个文本层。每个指定的名称模式都必须匹配到 VLM 参数，否则初始化报错。动作专家内部的 `lm_head` 也保持冻结（[smolvlm_with_expert.py#L156](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L156)）。

两种策略的 `get_optim_params()` 都直接返回参数迭代器，因此优化器参数组中可以包含本次反向传播没有梯度的参数。启用 PEFT 后，适配器注入过程还会重新冻结已有参数，实际训练范围应以注入后的参数属性、梯度和更新量为准（[modeling_pi0.py#L970](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L970)，[modeling_smolvla.py#L194](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L194)）。

> [!NOTE] 四类冻结入口的生效顺序与优先级冲突
> 策略冻结开关在初始化时设 `requires_grad` 并覆写 `train()`；若启用外层 PEFT，随后的 `wrap_with_peft` 会统一冻结基座再仅解冻低秩因子与 `full_training_modules`，覆盖此前策略级局部解冻。优化器分组与零学习率仅作用于更新阶段；前向 `detach()` 或 `no_grad` 直接截断梯度，优先级高于 `requires_grad=True`。

### 2.2 GR00T 与 XVLA 的分层微调

GR00T 先允许主干全部参数求导，再按 `tune_llm` 和 `tune_visual` 冻结相应分支，最后按 `tune_top_llm_layers` 解冻语言模型末尾若干层。例如，设 `tune_llm=False`、`tune_top_llm_layers=2`，语言模型前向时仍处于评估模式，最后两层则可在关闭训练期随机性的条件下接收梯度（[groot_n1_7.py#L322](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L322)，[groot_n1_7.py#L454](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L454)）。

动作头还可分别控制状态与动作的编解码投影、扩散模型、视觉语言特征的归一化与自注意力。确定可训练参数后，GR00T 将偏置和指定的归一化参数分入 `weight_decay=0` 的组。因此，即使两次训练更新的参数完全相同，分组方式也会改变权重衰减的作用范围（[groot_n1_7.py#L534](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L534)，[modeling_groot.py#L131](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L131)）。

XVLA 为视觉编码器与语言编码器分别设置冻结开关。配置字段 `freeze_vision_encoder` 和 `freeze_language_encoder` 的默认值均为 `False`。启用语言侧冻结时，作用范围为 `encoder` 和 `shared`；仍可训练的 VLM 参数会进入低学习率组（[configuration_xvla.py#L135](../../../lerobot/src/lerobot/policies/xvla/configuration_xvla.py#L135)）。

> [!NOTE] XVLA 的软提示微调
> 关闭 `train_policy_transformer` 时，策略会冻结动作 Transformer 中名称不含 `soft_prompt` 的参数，再由 `train_soft_prompts` 决定是否训练提示模块。因此，仅微调软提示时还需逐一检查视觉、语言及其余动作参数的冻结状态（[modeling_xvla.py#L127](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L127)）。

## 3. LoRA 的低秩更新与参数开销

设线性层的输入、输出维度分别为 $d_i$ 和 $d_o$，预训练权重为 $W_0\in\mathbb R^{d_o\times d_i}$。[LoRA](https://arxiv.org/abs/2106.09685) 固定 $W_0$，用两个可训练矩阵 $A\in\mathbb R^{r\times d_i}$ 和 $B\in\mathbb R^{d_o\times r}$ 构造权重增量。采用列向量记法，忽略偏置与训练期 dropout，标准缩放下的输出与权重增量为：

$$
y=W_0x+\frac{\alpha}{r}B(Ax),\qquad
\Delta W=\frac{\alpha}{r}BA,\qquad
\operatorname{rank}(\Delta W)\le r.
$$

矩阵 $A$ 先将输入 $x$ 投影到 $r$ 维，$B$ 再将结果映射回输出空间，按 $\alpha/r$ 缩放后与原投影相加得到 $y$。由于乘积 $BA$ 的每一列都是矩阵 $B$ 各列的线性组合，增量 $\Delta W$ 的秩至多为 $r$。这一约束作用于权重的变化量，原权重仍可保留预训练时学到的全部方向。

### 3.1 投影维度与可训练参数量

取批大小为 8、序列长度为 50、输入与输出维度均为 1024 的注意力投影，设 $r=16$。同一组投影矩阵作用于批内每个 token，因此批大小和序列长度决定了中间激活的形状，权重数量则只取决于输入维度、输出维度和秩。

| 计算步骤 | 输入形状 | 输出形状 | 权重数量 |
|---|---|---|---:|
| 原投影 $W_0x$ | `[8,50,1024]` | `[8,50,1024]` | $1024^2=1,048,576$（冻结） |
| 低秩分支的输入投影 $Ax$ | `[8,50,1024]` | `[8,50,16]` | $16\times1024$ |
| 低秩分支的输出投影 $B(Ax)$ | `[8,50,16]` | `[8,50,1024]` | $1024\times16$ |
| 将低秩分支缩放后与原投影相加 | 两个 `[8,50,1024]` | `[8,50,1024]` | 0 |

每个投影新增 $16(1024+1024)=32,768$ 个可训练参数，占原权重数量的 3.125%。若在 12 层中每层只适配查询（Q）和值（V）两个这样的投影，共需 786,432 个可训练参数。若同时全量微调一个带偏置的 `1024→14` 动作头，还需计入 $1024\times14+14=14,350$ 个参数，合计 800,782 个。

> [!NOTE] 输出维度较小时的参数开销
> 两个低秩因子的参数量为 $r(d_i+d_o)$，只有 $r<d_id_o/(d_i+d_o)$ 时才小于原权重数量。以 `1024→7` 的动作头为例，$r=16$ 时两个因子共含 16,496 个参数，超过原来的 7,168 个权重，而增量的秩至多为 7。若该头又是新初始化的，整层训练并随适配器保存通常更便于重建策略。

### 3.2 初始化与反向传播

低秩分支可以在训练开始时保持基座输出不变，同时让其中一个因子在第一次反向传播时获得非零梯度。令损失对层输出的梯度为 $g=\partial L/\partial y$，记缩放系数为 $c=\alpha/r$。对单个输入，分别求损失对两个因子与输入向量的梯度，得到：

$$
\frac{\partial L}{\partial B}=c\,g(Ax)^T,\qquad
\frac{\partial L}{\partial A}=c\,B^Tgx^T,\qquad
\frac{\partial L}{\partial x}=W_0^Tg+cA^TB^Tg.
$$

若随机初始化 $A$ 并令 $B=0$，初始增量为零，输出与基座一致。第一次反向传播时，$A$ 的任务梯度为零，$B$ 的梯度由上游梯度与 $Ax$ 的外积乘以缩放系数得到，因而可以非零。若将两个因子都初始化为零，前两式的右端便同时为零，任务损失无法驱动任一因子更新。

> [!NOTE] 零初始化 $B$ 的前两步梯度流与 $\alpha/r$ 缩放机制
> 令 $B_0=0$ 且 $A_0$ 非零时，第 0 步满足 $\Delta W_0=0$ 而保持基座输出；第 1 步仅 $B$ 得非零梯度而 $\partial L/\partial A=0$，第 2 步起 $A$ 才更新。按输入维初始化 $A$ 时 $z=Ax$ 的 $r$ 个分量均为 $O(1)$；Adam 逐元素归一化步长下，$B_1 z$ 对 $r$ 项求和而正比于 $r$，乘以 $\alpha/r$ 恰好抵消该因子以稳定初期输出位移。

输入梯度中的 $W_0^Tg$ 说明，只要更早的层还有待训练的适配器，梯度就需经过冻结的原投影传回。LoRA 主要减少可训练权重及其优化器状态占用的显存，反向传播所需的激活仍受序列长度、图像分辨率和适配器所在层的影响。

保持 $\alpha=16$，将秩从 16 提高到 64，低秩分支的参数量增至原来的四倍，标准缩放系数则从 1 降至 0.25。若要单独考察秩的影响，可将 $\alpha$ 与秩同比放大，并记录初始化方式与 dropout。这样能固定缩放系数，两个因子的矩阵形状和优化轨迹仍会随秩改变。

> [!NOTE] 推理前的权重合并
> 在同一基座上关闭训练期随机性后，若适配器采用上述线性形式，可将 $W_0+cBA$ 预先写入原线性层，推理时一次投影即可得到两条分支相加的结果。整层训练的动作头与处理器状态独立于该矩阵，导出策略时仍需一并保留。

## 4. PEFT 适配器的创建、加载与续训

训练配置接受 `--peft.*` 与 `--policy.use_peft=true` 两种写法。经过 `TrainPipelineConfig.validate` 校验后，策略的 `use_peft` 均为 `True`，训练器持有一份顶层 `PeftConfig`。新建微调任务时须提供预训练路径；仅启用开关时采用顶层默认配置。通用 PEFT 入口仅支持策略训练，传入奖励模型会触发异常（[train.py#L328](../../../lerobot/src/lerobot/configs/train.py#L328)）。

预训练路径可以指向普通基座，也可以指向已经训练过的适配器。两者的区别在于适配器目录包含 `adapter_config.json`，其中记录了基座来源与适配器结构。对于已有适配器，常规加载和分布式检查点（DCP）续训的主要区别是读取增量权重的时机：

```text
输入：预训练路径、版本、已启用 PEFT 的训练配置
若来源含 adapter_config.json：
    读取适配器配置，按其中的路径与版本加载基座
    若从 DCP 续训并延迟读取权重：
        将适配器设为可训练，按保存的配置在基座上构建适配器结构
    否则：
        在基座上加载已有适配器权重，允许继续训练
否则：
    加载普通基座策略
    合并策略预设与顶层 PEFT 配置，执行策略校验
    冻结原参数，注入适配器，并启用指定模块的整层微调
建立优化器，调用 prepare 处理模型与优化器
若从检查点续训：
    读取延迟加载的模型分片，恢复训练状态
```

> [!NOTE] 外层 PEFT 与策略内置适配器的重载边界
> 两类路径以目录是否含 `adapter_config.json` 分流。外层 PEFT 写出该配置与增量，重载时按 `base_model_name_or_path` 与 `revision` 载入基座再挂载 `PeftModel`；策略内置适配器（如第 6.1 节 MolmoAct2）外层仍是普通策略类，不含该文件，由策略自身加载路径按配置重建。

### 4.1 新建适配器的参数与模块选择

从普通基座开始微调时，策略工厂通过 `from_pretrained` 载入预训练权重。训练器将顶层配置转换为字典，传给 `wrap_with_peft`。配置合并以策略的 `_get_default_peft_targets()` 为起点，逐项用顶层的非 `None` 值覆盖预设。各字段的默认值和转换规则如下（[factory.py#L403](../../../lerobot/src/lerobot/policies/factory.py#L403)，[default.py#L246](../../../lerobot/src/lerobot/configs/default.py#L246)，[pretrained.py#L683](../../../lerobot/src/lerobot/policies/pretrained.py#L683)）：

> [!NOTE] 顶层默认 `r=16` 对有效缩放比 $\alpha/r$ 的静默影响
> 配置合并仅用非 `None` 的顶层字段覆盖预设。下表中 `lora_alpha` 默认为 `None` 而 `r` 默认为 `16`：若策略预设了较大秩与缩放（如 $r=\alpha=64$），仅启用 `--policy.use_peft=true` 而不指定 `--peft.r` 时，秩会被静默覆写为 16 而 `lora_alpha` 沿用预设，使 $\alpha/r$ 放大为 4 倍。使用默认开关时需核对合并后的 $r$ 与 $\alpha$。

| 顶层字段 | 默认值 | 合并与校验规则 |
|---|---|---|
| `method_type` | `"LORA"` | 方法名转为大写后按 `PeftType` 查找配置类；所选配置类须接受传入的各项参数 |
| `r` | `16` | 即使未显式指定秩，默认值 16 也会覆盖策略预设中的同名字段 |
| `lora_alpha` | `None` | 保留策略预设的缩放参数；若策略未指定，则由所选方法的配置类决定 |
| `init_type` | `None` | 指定后，LoRA 映射到 `init_lora_weights`，`MISS` 映射到 `init_weights`，其他方法报错 |
| `target_modules` | `None` | 沿用策略预设的适配目标，合并后必须非空 |
| `full_training_modules` | `None` | 转为 `modules_to_save`，指定整层训练并随适配器保存的模块；`None` 沿用预设，`[]` 清空预设 |

策略校验通过后，`wrap_with_peft` 冻结已有参数，将 `name_or_path` 设为基座路径，并把基座版本传给 `get_peft_model`。此后，低秩因子和指定整层训练的模块共同参与优化。由于 `full_training_modules` 会替换整份列表，增加新模块时应同时列出所有需要保留的预设模块（[pretrained.py#L605](../../../lerobot/src/lerobot/policies/pretrained.py#L605)）。

> [!WARNING] 同名投影的匹配范围
> 语言、视觉与动作分支可能都含有名为 `q_proj` 的查询投影。按模块名后缀匹配时，这些分支中的同名层会同时入选。若只微调动作专家，应将专家的父模块路径写入匹配完整名称的正则表达式，并核对实际匹配的参数名（见 [LoraConfig 的目标模块规则](https://huggingface.co/docs/peft/main/en/package_reference/lora#peft.LoraConfig)）。

### 4.2 SmolVLA 微调示例

SmolVLA 的默认正则表达式选取 `lm_expert` 内的 Q、V 投影，以及状态投影、动作输入与输出投影和两个时间投影。下例沿用仓库指南中的预训练模型和数据集，假设相机、动作语义与特征维度已经对齐，采用内置目标，设 $r=\alpha=64$，将结果保存在本地（[modeling_smolvla.py#L473](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L473)，[peft_training.mdx#L13](../../../lerobot/docs/source/peft_training.mdx#L13)）：

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.push_to_hub=false \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --policy.input_features=null --policy.output_features=null \
  --policy.optimizer_lr=1e-3 --policy.scheduler_decay_lr=1e-4 \
  --peft.method_type=LORA --peft.r=64 --peft.lora_alpha=64 \
  --batch_size=8 --steps=12000
```

> [!NOTE] 训练轨迹与初始权重
> 示例使用数据集中的全部任务。`env.task` 控制环境评估，若只训练某个任务，需在选择训练数据时限定轨迹。另一个独立条件是视觉语言权重的来源：当 `load_vlm_weights=False` 时，SmolVLA 会发出初始化警告，此时应结合策略检查点的实际加载路径核实初始权重。

### 4.3 适配器版本与训练状态

适配器与基座各有独立的版本。策略工厂按 `cfg.pretrained_revision` 读取适配器配置，再按其中的 `base_model_name_or_path` 和 `revision` 加载基座。复现实验需同时记录两组来源与版本。若配置引用本地基座路径，换用另一台机器时还需确认该路径指向同一份权重（[factory.py#L418](../../../lerobot/src/lerobot/policies/factory.py#L418)）。

> [!WARNING] 配置文件缺失与基座路径缺失
> `has_peft_adapter_config` 在本地目录检查 `adapter_config.json`，在 Hub 则按指定版本请求该文件。若本地文件缺失或 Hub 查询抛出 `EntryNotFoundError`，工厂会转入普通基座加载分支。若已读取适配器配置，但其中缺少基座路径，则加载直接报错（[factory.py#L235](../../../lerobot/src/lerobot/policies/factory.py#L235)）。

常规加载通过 `PeftModel.from_pretrained(..., is_trainable=True)` 恢复可训练的适配器。DCP 续训则先载入基座，按保存的配置创建可训练的适配器结构，待模型分片后再读入适配器状态。两条路径返回的顶层对象均已是 `PeftModel`，训练器会跳过再次包装。

> [!NOTE] 更改秩与延续训练进度
> 已有适配器的秩由保存的结构确定。对秩为 16 的适配器追加 `--peft.r=32` 不会将原增量重新分解为秩 32 的因子；改变秩需另行迁移增量。仅将 `policy.path` 指向旧适配器会以旧权重开始新训练，重新建立优化器和学习率进度。若要延续优化器的矩、梯度缩放器、EMA 和采样位置，应使用 [[architecture/training/checkpoints|整份检查点的恢复入口]]。

### 4.4 独立评估与权重导出

只要能定位基座，独立评估就可直接使用顶层 `PeftModel`。评估入口通过 `make_policy` 构建策略并调用 `eval()`，从指定版本的策略目录加载处理器，按评估配置覆盖设备和观测重命名设置，随后在关闭梯度追踪的条件下与环境交互（[lerobot_eval.py#L911](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L911)，[lerobot_eval.py#L515](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L515)）。

> [!NOTE] 预测视频与适配器合并
> 保存预测视频时，评估器访问内部策略，读取并清空 `last_predicted_latents`，取得本次预测的潜变量。这一步只涉及运行状态。若要导出可独立加载的完整策略，还需将适配器增量合入指定基座，连同整层训练的模块一起保存（[lerobot_eval.py#L567](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L567)）。

## 5. 低秩适配与整层微调的组合

仅保存低秩因子时，重建微调后的权重还需要基座提供原始矩阵。若新增投影在基座中没有对应参数，重载时就可能将同一增量加到不同的随机初值上。对这类投影，常见做法是整层训练并保存权重与偏置，同时在已有的主干投影上使用 LoRA。

> [!NOTE] 新建投影为何须整层保存而非施加 LoRA
> 除第 3.1 节低输出维的参数开销外，更关键在于重载契约：LoRA 仅保存 $(A,B)$，依赖基座提供冻结矩阵 $W_0$。若新建投影在基座中无对应权重，将其设为 LoRA 目标会在重载时随机重初始化 $W_0'$，使 $W_0'+\frac{\alpha}{r}BA$ 偏离训练结果；列入 `full_training_modules` 则将整层权重与偏置一并存入适配器目录。

### 5.1 π0 与 π0.5 的状态投影

π0 与 π0.5 都在 `gemma_expert` 自注意力的 Q、V 投影上使用 LoRA，差异主要在于状态进入模型的方式。π0 将当前状态投影列为低秩适配目标；π0.5 启用本体状态记忆后，需要为多帧历史状态增加一个共享的线性投影。

| 策略 | 除专家 Q、V 外的默认 LoRA 目标 | 整层训练并保存的模块 |
|---|---|---|
| π0 | `state_proj`、`action_in_proj`、`action_out_proj`、`action_time_mlp_in`、`action_time_mlp_out` | 默认为空（[modeling_pi0.py#L1184](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1184)） |
| π0.5 | `action_in_proj`、`action_out_proj`、`time_mlp_in`、`time_mlp_out` | 默认关闭 `use_proprioceptive_memory`；启用后加入 `model.proprio_history_proj`（[modeling_pi05.py#L1621](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1621)） |

记批大小为 $b$，隐藏维度 `paligemma_config.width` 为 $H$。按默认的 `max_state_dim=32` 和 6 帧历史计算，补齐后的状态 `[b,6,32]` 经线性投影得到 `[b,6,H]`。各帧共享同一组 $32H$ 个权重和 $H$ 个偏置，共 $33H$ 个参数（[modeling_pi05.py#L670](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L670)，[configuration_pi05.py#L50](../../../lerobot/src/lerobot/policies/pi05/configuration_pi05.py#L50)）。

> [!WARNING] 清空完整模块列表可能导致重载后动作改变
> 首次加载缺少历史状态投影的旧基座时，π0.5 用当前初始化的权重与偏置补齐缺失键；后续检查点已有该层参数时则保留已学值。若保留默认目标正则表达式，却将 `full_training_modules` 设为 `[]`，新增投影会被冻结并从适配器存档中遗漏。重载时重新初始化该层，即使低秩因子相同也可能改变动作输出（[modeling_pi05.py#L1233](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1233)）。

### 5.2 Cosmos3 与 FLUX 3 Action 的动作模块

当预训练主干与机器人动作接口分别初始化时，两部分往往需要不同的更新幅度。Cosmos3 与 FLUX 3 Action 都将主干中的投影作为低秩适配目标，将机器人相关的输入、输出模块整层训练，并为这些模块单独设置学习率。

| 策略 | 主干的低秩适配目标 | 整层训练并保存的模块 |
|---|---|---|
| Cosmos3 | 生成路径的 `q_proj_gen`、`k_proj_gen`、`v_proj_gen`、`o_proj_gen` | `action2llm`、`llm2action`、`action_modality_embed`（[modeling_cosmos3.py#L185](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L185)，[modeling_cosmos3.py#L955](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L955)） |
| FLUX 3 Action | DiT 注意力的 Q、K、V 与输出投影，以及 MLP 输入、输出层 | `fresh_module_names` 按当前动作模态与条件模态确定的 `emb_in`、`final_layer` 模块（[modeling_flux3.py#L243](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L243)，[wiring.py#L127](../../../lerobot/src/lerobot/policies/flux3/f3/wiring.py#L127)） |

> [!NOTE] Cosmos3 动作模块的首次加载与学习率
> 设 `load_action_modules=False` 时，首次加载会滤除检查点中的旧动作模块，保留当前初值，随后将该字段恢复为 `True`，以便下次加载已训练的动作模块。优化器按参数路径中的模块名识别动作参数，该组学习率默认为基础学习率的 5 倍（[modeling_cosmos3.py#L166](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L166)，[configuration_cosmos3.py#L451](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L451)）。

> [!WARNING] FLUX 3 的基座来源
> 若预训练来源只有原始主干权重 `trunk_weights`，须先构建并保存一份可重新加载的基座策略，再通过 `policy.path` 指向该基座并启用 PEFT。这样，加载适配器时才能按训练时的策略配置重建相同的模态组合与动作头形状。

### 5.3 LingBot-VLA v2 的路由器与专家参数

LingBot-VLA v2 的默认目标后缀 `q_proj`、`k_proj`、`v_proj`、`o_proj` 同时匹配语言模型和动作专家的注意力投影。视觉塔将查询、键和值合并为 `qkv`，因而不在匹配范围内。混合专家（MoE）的路由器则通过 `modules_to_save=["gate"]` 整层训练并保存（[modeling_lingbot_vla_v2.py#L2134](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2134)）。

优化器为名称含 `.mlp.experts.` 的可训练参数单独分组。设每个 token 从 $N_{\rm experts}$ 个专家中选取 $k$ 个。当 `use_moe` 和 `use_moe_expert_lr` 均开启且 `token_top_k>0` 时，该组学习率为基础学习率的 $\sqrt{N_{\rm experts}/k}$ 倍。例如，16 选 4 时倍率为 2（[专家学习率分组](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2099)）。

> [!WARNING] 共享专家与路由专家的权重存储
> 共享专家将前馈投影实现为独立线性层，路由专家则直接保存供融合分组矩阵运算使用的参数。因此，将 `gate_proj`、`up_proj`、`down_proj` 加入目标后缀列表只会匹配共享专家的相应线性层，策略会在配置校验时发出警告。若路由专家全部冻结，优化器就不创建专家组，调整上述倍率也不会改变其余适配器的学习率。

## 6. 策略内部的适配器与检查点状态

### 6.1 MolmoAct2 的内部 LoRA

MolmoAct2 在构造策略时就确定视觉语言模型的微调方式。`MolmoAct2Policy` 先载入 `checkpoint_path` 指向的模型，再按 `train_mode_vlm` 配置内部模块。三种模式都允许完整训练动作专家，区别在于视觉语言分支的可训练范围及其运行模式（[modeling_molmoact2.py#L664](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L664)）。

| `train_mode_vlm` | 训练范围 | 配置与运行条件 |
|---|---|---|
| `freeze` | 按名称仅保留动作专家的参数梯度 | 要求连续动作模式；调用 `train(mode)` 时，内部基座保持评估模式，单独切换动作专家（[configuration_molmoact2.py#L425](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L425)，[modeling_molmoact2.py#L795](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L795)） |
| `fft` | 全量微调，仍受 `freeze_embedding` 等开关约束 | 若输入嵌入与 `lm_head` 共享参数，冻结输入嵌入会连带冻结输出层，检查时直接报错（[modeling_molmoact2.py#L838](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L838)） |
| `lora`（默认） | 在文本、视觉、图像池化、投影和 `lm_head` 中注入适配器 | 默认秩为 64，$\alpha=16$，dropout 为 0.05（[configuration_molmoact2.py#L344](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L344)） |

> [!NOTE] 模块遍历顺序与随机初始化
> 模型转换可能改变模块的遍历顺序，即便随机种子相同，同一段随机数也可能用于不同层。MolmoAct2 先按原模型的模块顺序排列适配器，再在隔离的随机状态下用种子 6198 进行高斯初始化，最后重新启用动作专家的参数梯度（[modeling_molmoact2.py#L2183](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L2183)）。

内部 LoRA 模式下，语言、视觉、连接器三组的基础学习率均为 $5\times10^{-5}$，动作专家单独配置。若设 `enable_knowledge_insulation=True`，传给动作专家的键和值会经过 `detach()`，截断动作损失沿这两条路径回传的梯度。其他监督能否更新适配器取决于动作模式和损失项（[modeling_molmoact2.py#L899](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L899)，[modeling_molmoact2.py#L1451](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1451)）。

> [!WARNING] 内部 LoRA 与训练器的重复包装
> `self.model` 可为 PEFT 模型，外层仍是 `MolmoAct2Policy`。仅用内部 LoRA 时，`cfg.peft` 可为空，由策略调用 `save_pretrained` 保存。另设 `--peft.*` 可能触发外层包装并再次冻结已有参数。内部适配器由 `train_mode_vlm` 和 `policy.lora_*` 控制，默认秩 16 仅适用于外层（[train_utils.py#L332](../../../lerobot/src/lerobot/common/train_utils.py#L332)）。

### 6.2 Praxis 的训练计数与路由偏置

在 [[algorithms/world/praxis|Praxis-1]] 中，适配器除保存低秩权重外，还需保存决定窗口噪声的训练计数。默认低秩目标是动作专家块内的 `to_q`、`to_kv`、`to_out`、`mlp_in` 和 `mlp_out`。计数器 `train_counter` 则以完整模块保存，其中的 `calls` 缓冲区记录已完成的训练前向次数（[modeling_praxis.py#L933](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L933)，[modeling_praxis.py#L404](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L404)）。

每个窗口的随机种子由策略种子、已有训练前向次数、进程编号和批内索引共同确定。每个训练批次结束后计数增加一次，验证时只读取当前计数。因此，即使恢复了全部低秩权重，丢失计数器也会使续训时各窗口的噪声序列发生变化（[modeling_praxis.py#L908](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L908)）。

> [!NOTE] 单臂动作头与训练窗口
> `embodiment="base"` 的基座缺少动作头，微调前需为单臂配置初始化动作头和统计量。当前训练窗口仅支持 `single_arm`，跨越轨迹末尾且含填充帧的窗口会触发异常（[init_heads.py#L104](../../../lerobot/examples/praxis/init_heads.py#L104)，[modeling_praxis.py#L1014](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1014)）。
>
> 若动作头为新建模块，`full_training_modules` 应同时列出 `train_counter`、`action_expert.action_encoder.w1`、`action_expert.embed_proprio` 和 `action_expert.head`。缺少计数器或包含这四项以外的模块都会导致配置校验失败（[modeling_praxis.py#L960](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L960)）。

全量微调时，策略可在每次优化器更新后通过 `update()` 按专家负载调整 MoE 路由偏置。LeRobot 的适配器检查点只保存选定的增量和完整模块，无法恢复基座路由偏置的额外变化，因此检测到适配器后会固定这组偏置。这一点与保存完整模型的 Praxis 参考训练流程有别（[modeling_praxis.py#L985](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L985)）。

部署时，Praxis 的合并示例按严格模式加载指定基座，装入适配器并执行 `merge_and_unload`，随后关闭 `use_peft`、清除基座路径并保存完整策略。预处理器和后处理器优先取自适配器目录，缺少时才使用基座版本，从而保留微调期间更改的相机键等设置（[merge_praxis_adapter.py#L75](../../../lerobot/examples/praxis/merge_praxis_adapter.py#L75)）。

## 7. 微调方案的选择与故障定位

选择微调范围时，可从一个能够稳定复现的失败任务出发，固定输入与动作约定，依次比较处理后的输入、有效损失、对应参数的梯度、优化器更新前后的权重以及重载后的动作。首次出现偏差的环节决定了下一组对照实验应改变的变量。

| 观察结果 | 优先检查或比较的方案 |
|---|---|
| 反归一化后的关节运动方向相反 | 逐维核对特征顺序、单位、参考系与坐标变换 |
| 观测表征可复用，差异集中在状态维度和动作幅度 | 先训练新的状态投影或动作头，连同对应的统计量一起保存 |
| 错误主要随指令或视觉域变化 | 确认监督信号能传回相应分支，再将适配器扩展到语言层或视觉层 |
| 低秩因子的参数量接近整层，或多层均需调整 | 在相同样本预算下比较 LoRA、局部解冻与全量微调 |
| 训练过程中目标参数的梯度始终为零 | 检查有效损失掩码、参数冻结范围、`detach()` 所在路径及低秩因子的初始化 |
| 训练进程内动作正确，重载后出现偏移 | 核对适配器引用的基座版本、新建投影与动作头、归一化统计量和处理器 |

比较不同方案时，应固定数据划分、样本预算和评估随机种子，并统一使用当前权重或指数移动平均（EMA）权重。每次实验按参数组记录参数名、可训练参数量和学习率曲线，同时列出随适配器完整保存的模块，便于在相同输入下重建策略并比较动作输出。
