# 检查点与恢复：状态所有权、两阶段续训与复现边界

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/training/index|训练与分布式卷]] · [[architecture/training/distributed|上一章：数据并行与 FSDP2]] · [[architecture/training/rewards|下一章：奖励与评分]]

离线训练在微批结束后按步号保存检查点，供模型评估、新任务微调与断点续训使用。评估和微调可以复用模型与处理器，续训还需恢复优化器等对象的状态，并根据已消费的微批数重建采样位置。LeRobot 0.7.2 在 `common/train_utils.py` 中通过 `save_checkpoint` 统一写入检查点，续训时分别在并行装配前后调用 `resume_before_prepare` 和 `resume_after_prepare`。

## 1. 检查点的目录布局与状态所有权

检查点的步号记录已完成的微批数。沿用 [[architecture/training/training|训练主循环]] 的示例，每个 rank 的批大小为 8，数据并行规模为 4，每 3 个微批同步一次梯度。若第 6 个微批因 FP16 溢出跳过更新，到第 12 个微批结束时，训练已处理 384 个样本，学习率调度器推进了 12 次，参数和指数移动平均（EMA）在 4 次更新机会中只更新了 3 次。仅凭权重和步号 12 无法还原这次溢出，因而各训练对象需分别保存更新进度。

步号目录名的位数取 `max(6, len(str(total_steps)))`，不足时在左侧补零。以 `checkpoints/000012/` 为例，普通策略采用分片训练，启用 EMA、FP16 和学习率调度器，并设置 `checkpoint_format=safetensors_dcp` 时，目录布局如下（[constants.py#L72](../../../lerobot/src/lerobot/utils/constants.py#L72)，[train_utils.py#L329](../../../lerobot/src/lerobot/common/train_utils.py#L329)）：

```text
checkpoints/
├── last -> 000012
└── 000012/
    ├── pretrained_model/
    │   ├── config.json
    │   ├── train_config.json
    │   ├── model.safetensors
    │   ├── pytorch_model_fsdp_0/
    │   ├── policy_preprocessor.json
    │   ├── policy_postprocessor.json
    │   └── …各有状态处理步骤的张量文件
    ├── pretrained_model_ema/
    │   └── …同一布局，换成平均后的可训练权重
    └── training_state/
        ├── training_step.json
        ├── rng_state.safetensors
        ├── scheduler_state.json
        ├── scaler_state.json
        ├── optimizer_0/
        └── ema_state/
```

| 子目录 | 运行时的状态所有者 | 持久化内容 | 加载用途 |
|---|---|---|---|
| `pretrained_model/` | 实时模型、前后处理器与训练入口 | 模型配置 `config.json`、实时权重、处理器配置与状态，以及记录数据、训练和并行设置的 `train_config.json` | 构造模型，复用特征定义与处理器；续训时提供实时权重 |
| `pretrained_model_ema/` | EMA 与导出时的模型 | 与实时模型相同的目录布局，可训练参数替换为平均值 | 直接加载平均模型进行评估 |
| `training_state/` | 训练循环、随机数生成器、优化器、调度器、梯度缩放器与 EMA | 微批步数、并行拓扑、随机状态、优化器矩估计、调度进度、缩放状态与 EMA 训练状态 | 恢复采样位置及各训练对象的更新进度 |

评估时，模型按 `config.json` 构造，输入的数值含义还取决于配套的处理器。归一化统计量可以由处理步骤单独保存，即使图像和状态向量相同，换用另一组统计量也会改变送入模型的张量。迁移到新数据集时，可以保留学到的参数，按新数据配置处理器，并重新建立优化器与调度器。

EMA 在检查点中有两种表示。导出平均模型时，平均值先复制到原始参数中，再按参数的存储类型写入 `pretrained_model_ema/`。续训时，实时权重始终来自 `pretrained_model/`，EMA 则从 `training_state/ema_state/` 单独读取按参数名保存的 FP32 平均值和更新计数 `num_updates`。若模型参数采用低精度存储，导出值与训练中的平均值可能存在舍入差异。

## 2. 保存时序与权重存储格式

### 2.1 周期触发与进程同步

训练循环在 `save_checkpoint=True` 时通过 `should_save_checkpoint` 判断保存时机。保存频率为正且能整除当前步号时，训练循环执行周期保存；达到目标总步数时，也会触发保存。例如，总步数为 12、保存频率为 5 时，完整运行会写入第 5、10 和 12 步的检查点（[train_utils.py#L124](../../../lerobot/src/lerobot/common/train_utils.py#L124)）。

> [!NOTE] 末步保存的触发条件
> 将保存频率设为 0 只会停用周期保存，上例仍会保存第 12 步。关闭 `save_checkpoint` 才会同时跳过周期保存和末步保存。末步判断在微批处理结束后执行，因此从第 12 步恢复且目标仍为 12 时，主循环没有待处理的微批，也就不会再次保存。

各 rank 进入 `save_checkpoint` 后先保存实时模型。启用 EMA 时，各 rank 在同步后暂存实时参数，临时换入平均值，按相同格式再次保存模型，并在退出权重交换上下文时通过 `finally` 恢复实时参数。随后，各 rank 按分工写入训练状态，在函数返回前等待所有进程完成写入（[train_utils.py#L275](../../../lerobot/src/lerobot/common/train_utils.py#L275)，[ema.py#L175](../../../lerobot/src/lerobot/optim/ema.py#L175)）。

主进程在保存函数返回后更新 `last`，先删除原有符号链接，再创建指向同级步号目录的相对链接。由于链接目标相对于 `checkpoints/` 解析，整体移动运行目录后依然有效。主进程随后按配置上传检查点并记录日志，各 rank 在同步点等待（[lerobot_train.py#L925](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L925)，[train_utils.py#L135](../../../lerobot/src/lerobot/common/train_utils.py#L135)）。

> [!WARNING] 写入中断时的目录完整性
> 目录写入、链接替换与远端上传分步完成。若写入中断，步号最大的目录可能只包含部分文件；若中断发生在删除旧链接与创建新链接之间，`last` 会缺失。本地目录完整时，远端上传也可能尚未完成。续训前应按保存格式核查目标目录中的模型权重和 `training_state/` 下的状态文件。

### 2.2 运行时参数分布与检查点格式

DDP 的每个 rank 都持有完整的模型副本，FSDP2 则将参数分布在多个 rank 上。保存函数检查模型本身及包装器内的 `_orig_mod` 是否为 `FSDPModule`，据此选择写入方式。即使已调用 `accelerator.unwrap_model`，原地转换成分片模块的模型仍需通过集合通信保存（详见 [[architecture/training/distributed|数据并行与 FSDP2]]；[checkpoint.py#L47](../../../lerobot/src/lerobot/distributed/checkpoint.py#L47)）。

`CheckpointFormat` 只指定模型权重的保存格式，优化器状态的存储方式由模型实际的分片布局决定。PyTorch 分布式检查点（DCP）允许各 rank 直接保存分片，并在恢复时按新的进程网格读入。普通策略的权重与优化器状态有以下组合（[train.py#L53](../../../lerobot/src/lerobot/configs/train.py#L53)）：

| 运行方式 | `checkpoint_format` | `pretrained_model/` 中的权重 | `training_state/` 中的优化器状态 | 默认续训时的加载顺序 |
|---|---|---|---|---|
| 单进程或 DDP | `safetensors` | 完整逻辑权重 | `optimizer_state.safetensors` 与 `optimizer_param_groups.json` | `prepare` 前加载权重，之后恢复优化器 |
| FSDP2 或 HSDP | `safetensors` | 各 rank 共同汇集的完整逻辑权重 | `optimizer_0/` 下的 DCP | `prepare` 前加载权重，之后按分片恢复优化器 |
| FSDP2 或 HSDP | `dcp` | `pytorch_model_fsdp_0/` | `optimizer_0/` 下的 DCP | 先构造模型，`prepare` 后依次加载模型与优化器分片 |
| FSDP2 或 HSDP | `safetensors_dcp` | 完整逻辑权重与 DCP 分片 | `optimizer_0/` 下的 DCP | 默认在 `prepare` 后通过 DCP 加载模型与优化器分片 |

分片模型导出完整权重时，所有 rank 共同调用 `get_model_state_dict`，请求完整状态并将其卸载到 CPU。主进程得到完整的状态字典，其余 rank 得到空字典。这样生成的权重可由普通模型加载器读取，代价是主进程需要足够的内存容纳完整状态（[checkpoint.py#L66](../../../lerobot/src/lerobot/distributed/checkpoint.py#L66)）。

采用 DCP 时，各 rank 通过 `save_fsdp_model` 共同写入模型分片。双格式保存依次执行完整权重的汇集与 DCP 分片的写入。若同时启用 EMA，训练器还会为平均模型重复这两项操作，因此实时模型与平均模型各自都有完整权重和分片两种表示（[checkpoint.py#L161](../../../lerobot/src/lerobot/distributed/checkpoint.py#L161)）。

> [!NOTE] PEFT 适配器与基座模型的依赖关系
> 启用参数高效微调（PEFT）后，导出完整逻辑权重时，`save_peft_adapter` 将适配器配置与权重分别写入 `adapter_config.json` 和 `adapter_model.safetensors`。从分片模型收集适配器状态时会跳过冻结参数（[checkpoint.py#L89](../../../lerobot/src/lerobot/distributed/checkpoint.py#L89)）。
>
> DCP 保存模型时传入 `adapter_only=is_peft_model(model)`，仅使用 `dcp` 格式时还会单独写入适配器配置。两种格式都要求加载时能够重新取得基座模型，因此需要保留基座的来源与版本（详见 [[algorithms/training/adaptation|适配器加载与微调]]；[train_utils.py#L344](../../../lerobot/src/lerobot/common/train_utils.py#L344)）。

### 2.3 完整逻辑权重的文件切分与加载

完整权重可按文件大小切分，文件数与进程网格无关。策略基类默认写入单个文件，Praxis 将 `_max_shard_size` 设为 `"5GB"`。索引 `model.safetensors.index.json` 中的 `weight_map` 将参数名映射到 `model-00001-of-00012.safetensors` 等文件。切分发生在汇集完整字典之后，主进程仍需容纳全部权重（[pretrained.py#L156](../../../lerobot/src/lerobot/policies/pretrained.py#L156)，[modeling_praxis.py#L555](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L555)）。

策略基类先查找 `model.safetensors`，找不到时再读取索引。索引解析器对分片文件名去重并排序，拒绝空清单、绝对路径和含有 `..` 的路径。解析完成后，`SafetensorsCheckpoint` 提供按键查询、查看形状、逐张量读取和加载完整字典的接口（[pretrained.py#L274](../../../lerobot/src/lerobot/policies/pretrained.py#L274)，[checkpoint.py#L28](../../../lerobot/src/lerobot/policies/checkpoint.py#L28)）。

默认加载器逐个文件将张量写入模型，对单个文件放宽键检查，全部读完后再核对缺失键的交集和意外键的并集。例如，模型需要 `{a,b,c}`，两个文件分别包含 `{a,b}` 和 `{c}`，各自缺失的键为 `{c}` 和 `{a,b}`，交集为空。若读完第一个文件就严格检查全部键，合法的多文件权重也会加载失败（[pretrained.py#L326](../../../lerobot/src/lerobot/policies/pretrained.py#L326)）。

> [!WARNING] 文件优先级与自定义加载接口
> 目录中若同时保留过期的单文件权重和新索引，基类会优先加载旧文件。若策略自定义了单文件加载钩子，却未适配 `_load_checkpoint`，基类会拒绝分派多文件加载任务。独立实现 `from_pretrained` 的策略还需按自身的加载流程核查文件选择和键检查规则（[pretrained.py#L309](../../../lerobot/src/lerobot/policies/pretrained.py#L309)）。

## 3. 并行装配前后的两阶段续训

### 3.1 训练配置与模型来源

本地续训时，`--config_path` 可以指向保存的 `train_config.json`，也可以指向包含该文件的 `pretrained_model/` 目录。配置解析器取模型目录的父目录作为 `checkpoint_path`，由此定位同一步的实时模型与训练状态（[train.py#L266](../../../lerobot/src/lerobot/configs/train.py#L266)）。

续训命令中的 `--steps` 指定整个实验的目标总步数。若单进程实验在第 12 个微批结束后中断，将目标设为 24，恢复后还需处理 12 个微批。多进程实验还需按目标并行拓扑启动相应数量的进程。以下为单进程续训命令：

```bash
lerobot-train \
  --config_path=outputs/train/run/checkpoints/000012/pretrained_model/train_config.json \
  --resume=true --steps=24
```

> [!WARNING] 预训练来源与续训目录的解析优先级
> 续训时若同时传入 `--policy.path` 或 `--reward_model.path`，配置解析器会优先处理预训练来源，跳过根据训练配置定位检查点的步骤。后续恢复逻辑因缺少 `checkpoint_path` 而中止，无法读取同一步的训练状态（[train_utils.py#L422](../../../lerobot/src/lerobot/common/train_utils.py#L422)）。

训练脚本根据 `resume` 和 `checkpoint_format` 确定是否延迟加载权重（`defer_weight_load`），并将实时模型目录单独传给策略工厂。`make_policy` 临时使用该目录构造模型，返回前恢复配置中的原始来源，使模型卡仍可追溯基座模型（[lerobot_train.py#L583](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L583)，[factory.py#L322](../../../lerobot/src/lerobot/policies/factory.py#L322)，[factory.py#L460](../../../lerobot/src/lerobot/policies/factory.py#L460)）。

### 3.2 采样位置与参数布局的装配顺序

两阶段恢复的分界点是 `prepare`。采样器在构造时就需要已完成的微批数，以便确定下一批样本；模型分片和优化器矩则要等到参数布局确定后才能正确加载。通过 DCP 恢复 PEFT 模型时，工厂仍需先加载基座并创建可训练的适配器结构，只有适配器张量延迟到并行装配后读入（[factory.py#L441](../../../lerobot/src/lerobot/policies/factory.py#L441)）。

```mermaid
sequenceDiagram
    participant T as 训练器
    participant M as 模型与处理器
    participant S as training_state
    participant A as 并行引擎
    T->>M: 读配置和处理器，普通权重此时加载
    T->>T: 建立参数组、优化器和调度器
    T->>S: 检查拓扑，读 step 和 RNG
    T->>T: 推导采样偏移，构造加载器
    T->>A: prepare，绑定分片参数
    T->>T: 创建与当前参数布局一致的 EMA
    T->>M: 含 DCP 的格式此时读模型分片
    T->>S: 依次读优化器、调度器、缩放器和 EMA
    T->>T: 设置加载器 epoch，取下一批
```

第一阶段开始时，训练脚本已按训练配置中保留的优化器预设建立了状态为空的优化器。`resume_before_prepare` 先检查 `training_state/` 目录，读取 `training_step.json` 并核对拓扑，再恢复全局随机状态。由于模型初始化可能消耗随机数，将随机状态的恢复安排在初始化之后，可以从保存时的序列位置继续采样（[train_utils.py#L451](../../../lerobot/src/lerobot/common/train_utils.py#L451)）。

第二阶段以并行装配后的模型为准。`resume_after_prepare` 先按当前解析出的 `checkpoint_format` 判断是否需要载入 DCP 模型分片，再根据模型实际的分片布局选择优化器与 EMA 的恢复方式。训练器依次恢复优化器、调度器、FP16 梯度缩放器与 EMA，后三项仅在本次创建了相应对象时才加载（[train_utils.py#L573](../../../lerobot/src/lerobot/common/train_utils.py#L573)）。

> [!WARNING] 双格式续训依赖模型分片目录
> 当 `checkpoint_format` 为 `dcp` 或 `safetensors_dcp` 时，恢复函数会在加载模型前检查 `pytorch_model_fsdp_0/`。缺少该目录会触发 `FileNotFoundError`，即使双格式检查点中仍有完整的 `model.safetensors`，恢复流程也不会自动切换到单文件加载。

### 3.3 优化器的参数映射与状态还原

非分片训练将优化器参数组单独保存在 `optimizer_param_groups.json`，其余状态经扁平化后写入 `optimizer_state.safetensors`。恢复时，加载器先将状态键还原为整数，再按当前参数组的结构解析 JSON，最后调用 `load_state_dict` 将矩估计与参数关联（[optimizers.py#L349](../../../lerobot/src/lerobot/optim/optimizers.py#L349)）。

优化器参数组、学习率调度器和梯度缩放器都以当前对象的状态为模板递归还原 JSON。恢复函数要求字典键集相同、列表或元组长度相同、叶子值类型完全一致。模板还决定 JSON 数组还原后的容器类型，例如 `betas` 会从数组恢复为元组（[optimizers.py#L397](../../../lerobot/src/lerobot/optim/optimizers.py#L397)，[schedulers.py#L192](../../../lerobot/src/lerobot/optim/schedulers.py#L192)，[grad_scaler.py#L85](../../../lerobot/src/lerobot/optim/grad_scaler.py#L85)，[io_utils.py#L103](../../../lerobot/src/lerobot/utils/io_utils.py#L103)）。

> [!WARNING] 参数类型与矩估计的对应关系
> 将浮点选项手工改为整数 `0`，可能在读取 JSON 时触发类型错误。即使键名和类型均通过检查，交换两个形状相同的参数仍可能使矩估计关联到错误的参数。更改冻结层或参数组次序后，应核查原有矩估计的归属；若要重新划分可训练层，通常应从模型权重开始新的微调。

分片训练中，`prepare` 会把参数组重新绑定到分片参数上。若在装配前把矩估计加载到旧参数对象中，重新绑定时这些矩估计无法自动转换为对应的分片。因此，DCP 同时接收装配后的模型和优化器，依据模型中参数的全名，将矩估计还原到当前进程网格对应的分片上。

> [!NOTE] 分片优化器的初始化与 FP16 缩放
> DCP 构造空优化器状态时可能以零学习率、零梯度执行一次初始化更新。若经过 FP16 包装器，这次调用可能访问尚未初始化的缩放器，或改变已恢复的增长计数。因此，保存和读取时都通过 `_inner_optimizer` 取出内层优化器传给 DCP，训练时仍由包装器管理梯度缩放与累积（[checkpoint.py#L129](../../../lerobot/src/lerobot/distributed/checkpoint.py#L129)，[checkpoint.py#L210](../../../lerobot/src/lerobot/distributed/checkpoint.py#L210)，[checkpoint.py#L235](../../../lerobot/src/lerobot/distributed/checkpoint.py#L235)）。

> [!WARNING] 旧检查点缺少梯度缩放器或 EMA 状态
> 续训启用 FP16 而检查点缺少 `scaler_state.json` 时，加载器会发出告警，并从初始缩放比例重新校准。若缺少 EMA 状态，普通模型和分片模型的加载器都会发出告警，保留本次新建的 EMA 对象（[grad_scaler.py#L75](../../../lerobot/src/lerobot/optim/grad_scaler.py#L75)，[ema.py#L212](../../../lerobot/src/lerobot/optim/ema.py#L212)，[checkpoint.py#L271](../../../lerobot/src/lerobot/distributed/checkpoint.py#L271)）。
>
> EMA 的构造早于 DCP 模型权重的加载。若续训时才启用 EMA 且延迟加载权重，EMA 的初始副本可能仍是加载前的参数。首次成功更新时衰减系数为 0，实时值才会覆盖初始副本。在此之前评估或保存平均模型，可能使用加载前的权重（[lerobot_train.py#L744](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L744)）。

## 4. 采样位置重建与并行拓扑变更

训练循环在 `training_step.json` 中记录微批步数 `step`、数据并行规模 `dp_world_size`、每个 rank 的批大小 `batch_size`、梯度累积步数 `grad_accum_steps`、混合精度设置 `mixed_precision` 及各维并行拓扑。每次循环都已读取一个微批，因此计算采样偏移时无需再乘以梯度累积步数（[train_utils.py#L171](../../../lerobot/src/lerobot/common/train_utils.py#L171)）。

> [!NOTE] 旧检查点中的采样参数
> 采样偏移按保存时的批大小和数据并行规模计算。旧版 `training_step.json` 中的 `num_processes` 可以作为 `dp_world_size` 读取。只有在检查点缺少相应记录时，加载器才使用本次训练配置中的对应值推算已消费的样本数。

### 4.1 索引式数据的轮次与排列偏移

设 $N$ 为裁去各条轨迹首尾帧后的采样器长度，$B$ 为保存时每个 rank 的批大小，$P$ 为保存时的数据并行规模，$s$ 为已完成的微批数。采样器在轮末按进程补齐批次，因此每个 rank 每轮的批数、从 0 开始的轮次和本轮全局排列中的起始偏移依次为（[sampler.py#L162](../../../lerobot/src/lerobot/datasets/sampler.py#L162)）：

$$
H=\left\lceil\frac{\lceil N/B\rceil}{P}\right\rceil,\qquad
e=\lfloor s/H\rfloor,\qquad j=\min\left(N,(s\bmod H)BP\right).
$$

取 $N=150,B=8,P=4$，则 $H=5$。到第 12 步，训练已完成两整轮，又处理了第三轮的两个微批，恢复位置为 `epoch=2, start_index=64`。每轮的 160 个样本名额中有 10 个用于补齐，前两轮共补齐 20 个。若直接对累计样本数取余，得到 $384\bmod150=84$，起点就会向后偏移 20 个位置。

加载器工厂将轮次与偏移写入采样器。`prepare` 完成后，训练器还会调用加载器的 `set_epoch`，防止加载器用默认轮次覆盖已恢复的轮次。偏移 $j$ 指向当轮排列中的一个位置，采样器根据种子和轮次生成排列，再结合轨迹边界与子集索引映射得到实际的数据集索引（[lerobot_train.py#L371](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L371)，[lerobot_train.py#L748](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L748)，[sampler.py#L128](../../../lerobot/src/lerobot/datasets/sampler.py#L128)）。

> [!NOTE] 各 rank 的样本一致性
> 位置公式只重建全局排列的起点。要让每个 rank 读到与连续训练相同的样本，需要固定数据版本、轨迹选择、首尾帧裁剪规则、随机种子、原批大小、进程数与尾批处理方式。若轮末存在填充，还应核查各 rank 为补齐批次而重复读取的样本。

### 4.2 流式数据的进程内偏移

流式训练按每个 rank 已消费的样本数恢复，进程内偏移为 $sB$，上例中为 96。数据集工厂设置 `repeat=True`，各加载器工作进程会反复读取分配给自己的轨迹。由于每个工作进程覆盖的帧数可能不同，同一微批步数下各自完成的轮数也可能不同（[lerobot_train.py#L418](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L418)，[factory.py#L201](../../../lerobot/src/lerobot/datasets/factory.py#L201)）。

流式数据集通过 `_worker_share` 按先前的批次分配推算各工作进程的偏移，确定下一批应由哪个工作进程提供，再按各自覆盖的帧数换算轮次。由此，同一个 rank 的样本计数可以还原为多个工作进程各自的读取位置（[streaming_dataset.py#L701](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L701)）。

> [!WARNING] 流式采样计划的兼容条件
> 若检查点记录显示数据并行规模或每个 rank 的批大小发生变化，流式加载器会拒绝续训。要让 `load_state_dict` 恢复相同的采样计划，还需保持工作进程数、轨迹分配、采样方式和随机种子一致（[streaming_dataset.py#L985](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L985)）。

### 4.3 拓扑与训练配置的兼容性

| 变化 | 当前行为 | 对后续训练的含义 |
|---|---|---|
| 已记录的分片训练切换为非分片训练，或反向切换 | `_guard_resume_changes` 报错（[train_utils.py#L486](../../../lerobot/src/lerobot/common/train_utils.py#L486)） | 两种优化器状态布局不兼容，可用完整权重另启实验 |
| 保持分片训练，从 4 片改为 2 片 | 拓扑检查发出告警，DCP 按新布局读入 | 仍需按数据读取方式核查采样限制；重分片示例比较了模型参数、优化器矩与 EMA（[test_multigpu_training.py#L684](../../../lerobot/tests/distributed/test_multigpu_training.py#L684)） |
| 索引式数据改变批大小或进程数 | 按旧值推算采样位置并发出告警 | 后续样本分组与每步样本数可能改变 |
| 改变梯度累积步数或混合精度 | 有旧记录且与本次设置不同时发出告警 | 有效批大小、更新频率、溢出与舍入过程可能改变 |
| 旧文件缺少拓扑快照 | 跳过依赖快照的比对 | 需根据 `optimizer_0/` 或普通优化器文件核查实际布局 |

> [!NOTE] 调整总步数后的学习率
> 优化器工厂先按当前配置构造调度器，续训时再读入保存的调度状态。若学习率曲线依赖 `cfg.steps`，即使恢复了原有的步数计数，后续倍率也可能随新的总步数改变。调整训练预算时，可用 [[algorithms/training/optimization|调度公式]] 计算恢复点前后的倍率（[factory.py#L41](../../../lerobot/src/lerobot/optim/factory.py#L41)，[schedulers.py#L186](../../../lerobot/src/lerobot/optim/schedulers.py#L186)）。

## 5. 权重导出与模型发布

### 5.1 DCP 模型分片的离线合并

要用普通权重加载器读取纯 DCP 检查点，可以离线合并模型分片。转换入口接收步号目录时，默认进入 `pretrained_model/`；也可以直接指定目标模型目录。若要导出平均模型，应指定同级的 `pretrained_model_ema/`。以下命令导出第 12 步的实时模型（[lerobot_convert_dcp.py#L153](../../../lerobot/src/lerobot/scripts/lerobot_convert_dcp.py#L153)）：

```bash
lerobot-convert-dcp --checkpoint_dir=outputs/train/run/checkpoints/000012
```

> [!WARNING] 转换后保留续训所需的模型分片
> 转换工具将模型分片合并为单个 safetensors 文件，PEFT 模式下再将文件改名为 `adapter_model.safetensors`。转换保留原有训练状态，`delete_dcp` 默认关闭。若在原目录删除分片，保存的训练配置仍指向 DCP，按原配置续训会在检查模型分片目录时失败（[checkpoint.py#L282](../../../lerobot/src/lerobot/distributed/checkpoint.py#L282)）。

### 5.2 周期上传与最终发布

训练期间的周期上传以完整步号目录为单位，训练结束后的模型发布则按权重分支组织推理产物。复现训练期间的环境评估时，应选择与当时一致的权重分支、处理器和环境设置；继续优化时，需要保留包含实时模型和 `training_state/` 的完整步号目录。

| 操作与入口 | 启用条件 | 仓库中的内容与写入顺序 | 源码 |
|---|---|---|---|
| 周期上传 `push_checkpoint_to_hub` | 启用 `save_checkpoint_to_hub`，要求训练对象为策略且已设置 `policy.repo_id` | 将整个步号目录上传到 `checkpoints/<step>/`，为本次提交添加步号标签 | [train_utils.py#L640](../../../lerobot/src/lerobot/common/train_utils.py#L640) |
| 最终发布 `publish_trained_model` | 训练对象启用 `push_to_hub` | 发布模型或适配器、前后处理器、训练配置与模型卡；启用 EMA 时先将平均权重发布到 `main`，恢复实时权重后再发布到 `live` | [train_utils.py#L734](../../../lerobot/src/lerobot/common/train_utils.py#L734) |

> [!WARNING] 仓库中的训练配置与检查点可能来自不同实验
> 从仓库续训时，下载器按数值选择最大步号，下载对应的目录子树并在本地重建 `last`。训练配置则优先从仓库根目录读取，缺失时才回退到最新步号目录。若多个实验共用同一仓库，应核查根目录的配置与最新检查点是否来自同一次训练（[hub.py#L99](../../../lerobot/src/lerobot/utils/hub.py#L99)，[train_utils.py#L677](../../../lerobot/src/lerobot/common/train_utils.py#L677)，[train.py#L509](../../../lerobot/src/lerobot/configs/train.py#L509)）。

## 6. 连续训练的复现边界与差异定位

### 6.1 梯度累积窗口内的保存

训练状态记录了优化器矩估计、学习率调度位置和梯度缩放状态。若保存时梯度累积窗口尚未结束，下一次更新还依赖参数上已经累积的 `.grad` 以及累积插件在当前窗口内的微批计数。这两项状态未写入检查点，因此即使模型参数和采样位置一致，恢复后的下一次更新也可能与连续训练不同（[train_utils.py#L389](../../../lerobot/src/lerobot/common/train_utils.py#L389)）。

以未发生溢出的训练为例，设每 3 个微批更新一次参数，在第 5 个微批结束时保存。连续训练会在第 6 个微批结束时用第 4、5、6 个微批累积的梯度更新参数。续训也从第 6 个微批取样，但该微批将成为新累积窗口的起点。对比两次运行时，应将保存频率和总步数设为梯度累积步数的整数倍，并确保恢复起点也在窗口边界上。

### 6.2 随机状态的归属与保存时刻

主进程通过 `save_rng_state` 序列化 Python、NumPy 传统 MT19937 和 Torch CPU 的随机状态，并在相应设备可用时保存当前 CUDA 设备与 MPS 的随机状态。恢复时，所有 rank 都读取同一份 `rng_state.safetensors`。若各 rank 曾因不同的数据分支消耗不同数量的随机数，文件只记录了主进程当时的序列位置（[random_utils.py#L114](../../../lerobot/src/lerobot/utils/random_utils.py#L114)）。

数据加载器的工作进程各自维护随机序列，设备端图像增强也有独立的随机数生成器。保存检查点时，预取队列中还可能已有完成采样或增强的批次。因此，比较两次运行的输入时，除主进程的随机状态外，还需分别核查工作进程的采样、增强与预取进度（[image_augmentation_processor.py#L82](../../../lerobot/src/lerobot/processor/image_augmentation_processor.py#L82)）。

同一微批步上，主循环先执行留出验证，再保存检查点，最后执行环境评估。若环境评估与模型共用随机数生成器，评估会继续推进随机序列。连续训练的下一批从评估结束时的位置取样，续训则从评估开始前保存的位置取样，两次运行可能在相同的输入上生成不同的策略噪声。

### 6.3 首次差异的定位顺序

对比连续训练与断点续训时，先对齐保存步号、梯度累积窗口和首次实际更新的时刻，并核查两次运行的 cuDNN、TF32 设置及并行归约顺序。随后沿数据流依次比较下表各项，以最早发生差异的环节缩小排查范围（[lerobot_train.py#L562](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L562)）。

| 比较顺序 | 核查对象 | 首次出现差异时优先核查的环节 |
|---|---|---|
| 1 | 恢复后首批样本的索引与掩码 | 轮次、排列偏移、轨迹裁剪与尾批补齐 |
| 2 | 图像增强后的模型输入 | 工作进程的预取进度、增强生成器和处理器统计量 |
| 3 | 策略采样的噪声与时间 | 各 rank 的随机序列及保存后环境评估对随机数的消耗 |
| 4 | 各参数组的学习率与优化器矩 | 调度器计数、目标总步数及矩估计与参数的对应关系 |
| 5 | 首次实际更新后的模型权重 | 累积窗口、梯度缩放、溢出跳步与并行归约顺序 |
