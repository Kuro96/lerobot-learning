# 冻结、全量微调与 LoRA：把学习能力放在哪一层
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|方法卷]] · [[algorithms/world/praxis|下一章：融合算子与路由]]

把一个已经能抓取的策略移到另一台机械臂上，可能同时遇到三种变化：相机换了名字，关节顺序改变，动作从 7 维变成 14 维。第一项可以在进入模型前重命名；第二项需要明确每一维对应的关节、方向和单位；第三项可能要求建立新的输入或输出映射。若直接给注意力层加 LoRA，模型既不会自动重排关节，也无法借一个固定形状的低秩增量把 7 行矩阵变成 14 行。

一次微调设计至少要回答四个问题：哪些参数有可复用的初值？损失能沿哪条路径传回它们？优化器究竟更新哪些参数？保存后能否用同一个基座重建策略？下面沿本地训练代码逐项追踪。

## 从输入契约开始决定迁移方式

[策略工厂](../../../lerobot/src/lerobot/policies/factory.py#L330)将数据集或环境特征转换成策略特征，按 `rename_map` 改名。给定数据集元数据时重新取出动作特征作为输出；只有输入特征为空时才从其余特征推导输入。若配置有 `action_feature_names`，工厂还从原始动作列提取维度名称，分组名称会按组展平。要让新数据决定输入键，可以像[仓库的 SmolVLA 微调示例](../../../lerobot/docs/source/peft_training.mdx#L18)那样显式将 `policy.input_features` 置空。

设一个基座按顺序接收 `[肩,肘,腕,夹爪]`，新数据的列名已映射成功，但宽度相同的向量内部是 `[夹爪,肩,肘,腕]`。形状检查能够通过，第一维却会拿夹爪的运动去拟合肩关节。`rename_map` 只处理键名，归一化统计量也需要按实际语义对应。先核对 [[architecture/features|特征契约]]、[[algorithms/training/actions|动作表示]] 和 [[algorithms/training/normalization|归一化]]，再判断差异需要多少模型容量。

若预训练头为 $W\in\mathbb R^{7\times1024}$，新任务要求 14 维动作，常见方案有两类。模型原本留有更宽的内部动作空间时，可以按其规则补齐、掩码、再裁回真实宽度；若最后一层就是固定的 7 维，则要重新构造输出头，明确允许哪些旧权重缺失。[FLUX 3 的加载器](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L260)是后者的具体例子：过滤无关内容流后，宽松加载只容许新建的机器人相关头出现形状差异，主干张量形状错误仍直接抛错。

新微调和断点续训在此分开。[新微调的处理器装配](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L641)允许当前数据集的统计量和语言配方进入模型；续训优先恢复已保存的处理器状态。若请求 PEFT，设备和特征仍须先满足原模型的构造要求。加载一份适配器本身无法解决输入分布和输出接口的错配。

## 冻结有四个独立的控制位置

将前向写成 $z=f_{\theta_v}(o)$，$a=h_{\theta_a}(z)$，损失为 $L(a,a^\star)$。若 $f$ 中有待训练参数，链式法则给出

$$
\nabla_{\theta_v}L=
\left(\frac{\partial z}{\partial\theta_v}\right)^{\!T}
\left(\frac{\partial a}{\partial z}\right)^{\!T}\nabla_aL.
$$

这条路径上至少有四处能改变训练行为。

| 操作 | 直接改变什么 | 如何识别一个常见误判 |
|---|---|---|
| `requires_grad_(False)` | 参数本身停止积累新梯度 | 冻结层的输入若依赖更早的可训练参数，仍需反传输入梯度 |
| `eval()` | 切换受训练模式影响的计算，例如 dropout | 同一层可处于评估模式，同时让权重接收梯度 |
| 对某个输出 `detach()` 或在局部关闭梯度追踪 | 截断特定计算图路径 | 即使参数可训练，下游损失也可能无法通过这条边到达它 |
| 不加入优化器，或将组学习率设为 0 | 改变实际参数更新 | 零学习率组若仍有梯度，Adam 的矩和计数仍可变化 |

最后一项还会影响裁剪。当用学习率 0 暂停主干时，训练器仍向全局裁剪传入所有模型参数。若主干的梯度很大，它也会压低头部的更新方向。若显式冻结主干且没有残留梯度，头部不会遇到同样的裁剪比例。参见 [[algorithms/training/optimization|优化器与分组调度]]。

### π0 与 SmolVLA：同名选项，默认范围不同

[π0 的两个开关](../../../lerobot/src/lerobot/policies/pi0/configuration_pi0.py#L88)默认均为 `False`。`freeze_vision_encoder` 只冻结 PaliGemma 的 `vision_tower`；`train_expert_only` 冻结整个 PaliGemma，动作专家与外部投影仍可训练。[模块重写 `train()`](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L266)，先按父类切换模式，再把应冻结的部分切回 `eval()`。这与[训练器每次前向前都调用 `policy.train()`](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L217)配合，能维持冻结部分的运行模式。

[SmolVLA](../../../lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py#L69)默认 `freeze_vision_encoder=True`、`train_expert_only=True`，同时 `train_state_proj=True`。它还[单独控制状态投影](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L594)。关闭 `train_expert_only` 后，[VLM 内仍会冻结](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L156) `lm_head`、文本最终归一化权重和最后一个文本层；若 VLM 与专家层数不同且前者可整除后者，还会冻结倒数第二层。代码对这些名称逐项检查，某个模式找不到参数就报错。专家内部的 `lm_head` 也被排除。

两者的 `get_optim_params()` 都[直接返回参数迭代器](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L970)，[SmolVLA 同样如此](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L194)。因此“参数列在优化器的组里”和“它本次收到了梯度”需要分开检查。若改用 PEFT，后续包装还会再次冻结已有参数，最终范围要看注入后的对象。

### GR00T 与 XVLA：选层、选模式和分组是三次决定

[GR00T 的主干](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L322)先打开参数梯度，再按 `tune_llm`、`tune_visual` 冻结子树，最后按 `tune_top_llm_layers` 开放语言模型末尾若干层。比如 `tune_llm=False` 且 `tune_top_llm_layers=2`，最后两层重新接收梯度；[进入前向](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L454)时，语言模型仍按 `tune_llm=False` 切到评估模式。由此可以在关闭该部分训练模式随机性的同时优化最后两层。

它的[动作头](../../../lerobot/src/lerobot/policies/groot/groot_n1_7.py#L534)还分别控制状态与动作编解码投影、扩散模型、视觉语言归一化及自注意力。确定可训练集合后，[优化器分组](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L131)再把偏置与指定的归一化参数送到 `weight_decay=0` 的组。要复现同一配方，只比较可训练参数总数会漏掉衰减方式。

[XVLA 的配置字段](../../../lerobot/src/lerobot/policies/xvla/configuration_xvla.py#L135)实际给 `freeze_vision_encoder` 和 `freeze_language_encoder` 的默认值都是 `False`。[执行分支](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L127)在请求冻结语言侧时针对 `encoder` 和 `shared`；关闭 `train_policy_transformer` 时保留名称含 `soft_prompt` 的参数，再由 `train_soft_prompts` 决定提示模块是否训练。若期望只调软提示，就要一并检查视觉、语言和其余动作参数。其优化器还会把仍可训练的 VLM 参数交给低学习率组。

## LoRA 把一个矩阵的变化约束在低秩子空间

对已有线性层 $W_0\in\mathbb R^{d_o\times d_i}$，采用列向量记法，[LoRA](https://arxiv.org/abs/2106.09685)固定 $W_0$ 并学习 $A\in\mathbb R^{r\times d_i}$、$B\in\mathbb R^{d_o\times r}$。忽略偏置和训练时 dropout，采用标准缩放时，

$$
y=W_0x+\frac{\alpha}{r}B(Ax),\qquad
\Delta W=\frac{\alpha}{r}BA,\qquad
\operatorname{rank}(\Delta W)\le r.
$$

若输入批次是 `[8,50,1024]`，输出宽度也为 1024，$r=16$，旁路先产生 `[8,50,16]`，再投回 `[8,50,1024]` 与主路相加。原权重有 $1024^2=1,048,576$ 个参数，旁路只有 $16(1024+1024)=32,768$ 个，即 3.125%。若在 12 层中每层只调 Q 和 V 两个这样的矩阵，共 786,432 个可训练参数。再全量训练一个 `1024→14` 的带偏置动作头，就增加 $1024\times14+14=14,350$ 个。计算预算时，完整训练的模块不能漏算。

低秩未必总省参数。对 `1024→7`，$r=16$ 的两个矩阵共 16,496 个参数，已经超过原来的 7,168 个权重，且矩阵秩至多为 7。一般要满足 $r<d_id_o/(d_i+d_o)$ 才能仅从参数数量上获益。若这个头又恰好是新初始化的，完整训练并随适配器保存，往往更便于重建。

### 初始输出不变，梯度如何启动

令上游梯度为 $g=\partial L/\partial y$，$c=\alpha/r$。对单个输入：

$$
\frac{\partial L}{\partial B}=c\,g(Ax)^T,\qquad
\frac{\partial L}{\partial A}=c\,B^Tgx^T,\qquad
\frac{\partial L}{\partial x}=W_0^Tg+cA^TB^Tg.
$$

若 $A$ 随机、$B=0$，初始输出与基座一致。第一次反传中 $A$ 的任务梯度为零，$B$ 可以先学习；若两个因子都为零，两边的任务梯度都会为零。第三项说明一个常见的显存现象：只要更早的层还有适配器需要更新，反传就要经过冻结的主路。低秩显著减少待训练权重及其优化器状态，激活开销仍随序列长度、分辨率和适配器分布改变。

保持 $\alpha=16$，把秩从 16 改成 64，旁路参数增至四倍，标准缩放从 1 降到 0.25。要研究纯粹的秩效应，可以将 $\alpha$ 同比放大，记录初始化与 dropout。即使比例相同，矩阵尺寸和优化轨迹也已经改变。推理时若使用同一基座、禁用训练随机性且适配器采用这条线性公式，可把 $W_0+cBA$ 预先合入权重；完整训练的头和处理器仍需另行保留。

## 训练入口如何决定是注入还是加载

[`TrainPipelineConfig.validate`](../../../lerobot/src/lerobot/configs/train.py#L328)把 `--peft.*` 与 `--policy.use_peft=true` 归并成两项状态：策略标记 `use_peft=True`，顶层有一份 `PeftConfig`。新训练需要已有预训练路径。只给开关时使用[高层配置的默认值](../../../lerobot/src/lerobot/configs/default.py#L246)：`method_type="LORA"`、`r=16`，`target_modules`、`full_training_modules`、`init_type`、`lora_alpha` 留空。奖励模型训练会在[脚本的 PEFT 分支](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L625)被拒绝。

```mermaid
flowchart TD
    S["有预训练来源，use_peft 已开启"] --> C{"来源含 adapter_config.json？"}
    C -->|否| M["按普通策略读基座"]
    M --> N["合并策略默认值与 peft 配置"]
    N --> W["校验、冻结原参数、注入适配器"]
    C -->|是| P["读取适配器配置，定位基座与版本"]
    P --> Q{"续训推迟到 DCP 读权重？"}
    Q -->|否| F["在基座上读可训练的已有适配器"]
    Q -->|是| D["装入基座，先建空适配器结构"]
    F --> O["建立优化器并 prepare"]
    W --> O
    D --> O
    O --> R["续训时装入相应模型分片及训练状态"]
```

### 新建适配器：默认值和显式覆盖如何合并

普通基座通过 [工厂的 `from_pretrained`](../../../lerobot/src/lerobot/policies/factory.py#L403)装入。训练脚本将高层配置变成字典，交给 [`wrap_with_peft`](../../../lerobot/src/lerobot/policies/pretrained.py#L605)。该函数先确定最终配置，调用策略自己的校验，再把已有参数全部设为不可训练，将 `name_or_path` 设成基座路径并调用 `get_peft_model`，还会传入基座版本。新注入的参数和显式选中的完整模块随后进入优化器。

[配置翻译与合并](../../../lerobot/src/lerobot/policies/pretrained.py#L683)有几个实用规则：

1. 方法名转大写，按 `PeftType` 找对应配置类。`init_type` 对 LoRA 映射到 `init_lora_weights`，对 `MISS` 映射到 `init_weights`；其他方法收到这个字段会报错。注册表能找到方法后，还需该配置类实际接受传入的参数。
2. 从策略的 `_get_default_peft_targets()` 起步，用非 `None` 字段逐项替换。高层配置的 `r=16` 是具体值，哪怕用户没有手填秩，也会覆盖策略字典中的同名项。`lora_alpha=None` 则保留策略提供的值，策略没有提供时交给所选方法的配置类。
3. `full_training_modules` 改名为 `modules_to_save`。留空沿用策略预设，显式传空列表 `[]` 会清空预设。该字段替换整份列表；需要保留的旧模块应一同列入。
4. 最终 `target_modules` 必须非空。用[后缀列表或完整名称正则](https://huggingface.co/docs/peft/main/en/package_reference/lora#peft.LoraConfig)可以精确限定范围。同名 `q_proj` 可能同时出现在语言、视觉和动作分支；若只想调动作专家，就要把父路径也写进匹配规则。

以下例子沿用[本地指南](../../../lerobot/docs/source/peft_training.mdx#L13)的模型与数据源，设为本地保存。假设新任务的相机、动作含义及特征维度已经核对，使用 SmolVLA 内建目标和 $r=\alpha=64$：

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

这里没有对数据集做任务筛选。`env.task` 管理环境评估，若希望只学某个任务，应在训练数据选择处明确限定轨迹。SmolVLA 的[默认正则](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L473)限定 `lm_expert` 内的 Q、V 投影以及状态、动作输入输出和两个时间投影。它还会在 `load_vlm_weights=False` 时发出初始化警告；实际起点要连同策略检查点的加载路径一起核对。

### 已有适配器：两份版本信息各管一层

[`has_peft_adapter_config`](../../../lerobot/src/lerobot/policies/factory.py#L235)在本地检查 `adapter_config.json`，在 Hub 按给定版本请求该文件；捕获 `EntryNotFoundError` 时返回否。识别到适配器后，[加载分支](../../../lerobot/src/lerobot/policies/factory.py#L418)先从外层的 `cfg.pretrained_revision` 读取适配器配置，再从里面取 `base_model_name_or_path` 和 `revision` 读取基座。若缺少基座路径会报错。记录实验时要同时保留适配器版本和它指定的基座版本，尤其是基座来自另一台机器上的本地路径时。

普通分支通过 `PeftModel.from_pretrained(..., is_trainable=True)` 加载已有权重；DCP 续训则先将适配器配置切为可训练、注入相同结构，分片后再读取适配器状态。训练器发现顶层对象已是 `PeftModel` 时跳过再次包装。因此，在已有适配器上补一个 `--peft.r=32` 并不会把已保存的秩 16 因子重新分解成秩 32。若要改变结构，需要先决定如何迁移已有增量。

仅用 `policy.path` 指向旧适配器可以基于旧权重新开一次训练，优化器和学习率进度重新建立。要延续旧矩、缩放器、EMA 和采样位置，使用 [[architecture/checkpoints|整份检查点的恢复入口]]。

[独立评估入口](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L911)仍用 `make_policy`，随后显式 `eval()`，从策略目录及其版本加载处理器，覆盖设备和观测重命名设置，再以无梯度模式进入环境评估。[评估函数接受顶层 `PeftModel`](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L515)，因此可以直接评估能定位基座的适配器。若还要保存预测视频，[收集 latent 的函数](../../../lerobot/src/lerobot/scripts/lerobot_eval.py#L567)会取出内部策略，读出并清空其 `last_predicted_latents`。这里获取内部对象是为了访问运行状态；把适配器增量合入基座、导出单独的权重文件还需要专门的合并步骤。

## 最容易漏掉的部分：没有合适初值的新层

### π0 与 π0.5：历史状态投影从哪里来

[π0 默认适配](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1184)覆盖 `gemma_expert` 自注意力的 Q、V 以及 `state_proj`、`action_in_proj`、`action_out_proj`、`action_time_mlp_in/out`，完整训练模块列表为空。[π0.5](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1621)仍选专家 Q、V，但基础投影换成动作输入输出与 `time_mlp_in/out`。开启 `use_proprioceptive_memory` 后，它把 `model.proprio_history_proj` 追加为完整训练和保存的模块。

为什么要整层训练？[历史状态层](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L670)是 `max_state_dim → paligemma_config.width` 的线性映射。以默认状态宽 32、[六帧历史](../../../lerobot/src/lerobot/policies/pi05/configuration_pi05.py#L50)为例，补齐后的 `[B,6,32]` 经共享投影变成 `[B,6,H]`，需要 $33H$ 个参数，含偏置。旧基座里没有这一层，[首次读权重时](../../../lerobot/src/lerobot/policies/pi05/modeling_pi05.py#L1233)用当前初始化的权重和偏置补齐缺失键；以后有已学参数则保留它们。若此时清空 `full_training_modules`，且目标仍是默认正则，这条新增投影会被一起冻住，也不会随适配器保存。重载时重新初始化它便可能改变行为。

### Cosmos3 与 FLUX 3：把完整头和低秩主干一起更新

[Cosmos3](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L185)对生成路径的 `q_proj_gen`、`k_proj_gen`、`v_proj_gen`、`o_proj_gen` 使用适配器；`action2llm`、`llm2action`、`action_modality_embed` 在[动作模块列表](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L955)内，完整训练。`load_action_modules=False` 时，首次加载会滤掉旧动作模块，保留当前初始化，再把该字段恢复为 `True`，让之后的检查点能读回已训练的动作模块。[参数组](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L166)按名称路径成分识别这些模块，学习率倍数[默认是 5](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L451)。

[FLUX 3 Action](../../../lerobot/src/lerobot/policies/flux3/modeling_flux3.py#L243)选择 DiT 注意力的 Q、K、V、输出投影和 MLP 输入输出层。`fresh_module_names` [按当前动作模态和条件模态](../../../lerobot/src/lerobot/policies/flux3/f3/wiring.py#L127)生成 `emb_in`、`final_layer` 两类模块名，它们完整训练，进入独立学习率组。只有原始 `trunk_weights` 时，先构造并保存可重新加载的基座策略，再用 `policy.path` 开启 PEFT。这样以后能用与训练时一致的模态、头部形状和策略配置重新装配模型。

### LingBot-VLA v2：投影、路由器与专家的存储方式不同

[默认后缀列表](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2134)同时覆盖语言与动作专家的 `q_proj/k_proj/v_proj/o_proj`，视觉塔的融合 `qkv` 不匹配。`modules_to_save=["gate"]` 让路由器完整训练。路由专家则使用融合分组矩阵运算，权重直接存为参数；把 `gate_proj/up_proj/down_proj` 加到列表只会匹配具有这些独立线性层的共享专家。策略专门为此发出警告。

[参数分组](../../../lerobot/src/lerobot/policies/lingbot_vla_v2/modeling_lingbot_vla_v2.py#L2099)对名称含 `.mlp.experts.` 的可训练参数另设速率。当 `use_moe`、`use_moe_expert_lr` 开启且 `token_top_k>0`，倍率为 $\sqrt{N_{\rm experts}/k}$。例如 16 选 4 得 2 倍。若该集合已全冻结，则不会创建专家组；调这个倍率也就不会改变其余适配器的学习率。

## 策略内部的 LoRA 与训练器外层的 PEFT

### MolmoAct2 已在构造时选择训练方式

[策略配置](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L344)默认 `train_mode_vlm="lora"`、秩 64、$\alpha=16$、dropout 0.05。`MolmoAct2Policy` [先载入 `checkpoint_path` 指向的模型，再按模式注入内部适配器](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L664)。三个分支分别是：

- `freeze`：要求[连续动作模式](../../../lerobot/src/lerobot/policies/molmoact2/configuration_molmoact2.py#L425)，[按名保留动作专家梯度](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L795)。调用 `train(mode)` 时让内部基础模型保持评估模式，单独切换动作专家。
- `fft`：使用完整微调路径，同时仍受 `freeze_embedding` 等开关影响。若输入嵌入与 `lm_head` 实际共享参数，[冻结输入嵌入的检查](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L838)会报错，防止意外冻结输出层。
- `lora`：在内部模型中装配适配器，目标包含文本、视觉、图像池化、投影和 `lm_head`。代码[按原模型的模块顺序排序，再在隔离的随机状态下用种子 6198 做高斯初始化](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L2183)，最后重新打开动作专家的梯度。重新排序解决了模型转换后模块遍历顺序不同、同一随机序列会分配到不同层的问题。

它的[优化器分组](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L899)还区分语言、视觉、连接器、动作专家。内部 LoRA 模式下前三组基础学习率均取 $5\times10^{-5}$，动作专家使用单独配置。若 `enable_knowledge_insulation=True`，[传给动作专家的键和值会被 `detach`](../../../lerobot/src/lerobot/policies/molmoact2/modeling_molmoact2.py#L1451)。这能切断动作损失沿这两条边回到主干的梯度，其他监督是否仍到达各适配器，要看所选动作模式及损失。

这里最重要的对象边界是：内部 `self.model` 可以已经是 PEFT 模型，外层对象仍是 `MolmoAct2Policy`。只走内部模式时，`cfg.peft` 可以为空，[保存分支](../../../lerobot/src/lerobot/common/train_utils.py#L332)走策略自身的 `save_pretrained`。额外填写通用 `--peft.*` 会让顶层训练脚本再检查一次外层对象，并可能再次包装、冻结既有参数。若目的是复现该策略自己的 LoRA 配方，优先按 `train_mode_vlm` 和 `policy.lora_*` 追踪，避免把高层配置的默认秩 16 套到另一条路径。

### Praxis：为什么适配器还要保存一个计数器

[Praxis 的默认目标](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L933)是动作专家块里的 `to_q`、`to_kv`、`to_out`、`mlp_in` 和 `mlp_out`，而 `train_counter` 是必须保留的完整模块。它[注册了 `calls` 缓冲区](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L404)，每个训练批次用策略种子、已有训练前向次数、进程编号和批内索引决定窗口的随机抽样，验证时[读取计数而不推进](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L908)。丢掉计数器后，即便低秩权重都在，窗口噪声也会从另一处开始。

没有动作头的 `embodiment="base"` 要先通过[初始化示例](../../../lerobot/examples/praxis/init_heads.py#L104)为单臂配置准备头和统计量。若这些头也是新建的，`full_training_modules` 应一起列出 `train_counter`、`action_expert.action_encoder.w1`、`action_expert.embed_proprio`、`action_expert.head`。[校验](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L960)会拒绝缺少计数器或包含列表之外模块的配置。当前[训练窗口构造](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L1014)限定 `single_arm`，也会排除跨轨迹末尾的填充窗口。

完整微调时，[`update()`](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L985)可根据专家负载调整 MoE 路由偏置。PEFT 分支识别到适配器后保持基座路由偏置固定，因为适配器存档不携带这组额外变化。这里与保存完整模型的参考训练流程存在实质差异。若用于部署，[仓库的 Praxis 合并示例](../../../lerobot/examples/praxis/merge_praxis_adapter.py#L75)严格读取指定基座、装入适配器、执行 `merge_and_unload`，清除 `use_peft` 和基座路径，再保存完整策略。处理器优先取自适配器目录，缺少时才取基座版本，以保留训练时改变过的相机等设置。

## 如何决定下一次实验放开哪些参数

先拿一个能复现的失败任务，固定输入与动作约定，分别判断偏差在哪一步出现。若反归一化后的动作已经显示关节方向相反，优先复核特征和坐标变换。若观测表征可用，差异集中在新机器人的动作幅度和状态维度，先训练新投影或动作头，连同它们的统计量一起保存。若错误主要随指令或视觉域变化，再将适配器扩到能接收对应监督的语言或视觉层。若低秩参数量接近完整层、或多层都需改变，可把局部解冻和完整微调作为对照。

比较不同方案时，建议固定数据划分、样本预算、评估随机种子和实时或 EMA 权重的选择，同时记录每组参数名、可训练数量、学习率曲线以及完整保存的模块。对于一个具体的失败案例，可按“处理后的输入 → 有效损失 → 对应梯度 → 参数变化 → 重载后的动作”查找首次分歧。若训练进程里的动作正确、重新加载后才偏移，优先检查适配器引用的基座版本、新头、统计量和处理器；若整个过程中梯度都为零，则回到前向中的掩码、冻结、`detach` 与低秩初始化。
