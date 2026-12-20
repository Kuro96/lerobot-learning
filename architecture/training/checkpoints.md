# 检查点、续训与重现：找回下一次更新需要的状态
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/training/rewards|下一章：奖励与评分]]

拿到一个 `checkpoints/000012/`，先决定下一步要做什么。评估模型要知道权重对应哪套特征和处理器；迁移到新数据集要保留学到的参数并重新建立训练过程；继续一场中断的实验则要找回上一批之后的优化器矩、学习率、采样位置和随机状态。三种需求可以共用一个目录，读取的文件和执行时机各不相同。

沿用 [[architecture/training/training|训练主循环]] 的例子：本地批量 8，数据并行规模 4，每 3 个微批有一次更新机会。假设第 6 批触发 fp16 溢出，到第 12 批时，数据计数已达 384，调度器被推进 12 次，EMA 只更新了 3 次。检查点用几个独立的状态表示这段历史。只拿权重和一个数字 12，无法算回第 6 批发生过什么。

## 先读目录里的三种状态

[`save_checkpoint`](../../../lerobot/src/lerobot/common/train_utils.py#L275)先保存实时模型。若启用 EMA，各进程同步后临时交换权重，按相同格式再保存一次，退出上下文恢复实时参数。接着保存训练状态，在返回前等待所有进程完成。以分片训练、`checkpoint_format=safetensors_dcp`、带 EMA、fp16 和调度器的普通策略为例，目录中可见：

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

具体名称见[常量表](../../../lerobot/src/lerobot/utils/constants.py#L72)和[写入分支](../../../lerobot/src/lerobot/common/train_utils.py#L329)。目录最上层的步号按 `max(6, len(str(total_steps)))` 位补零。`config.json` 供模型构造使用，`train_config.json` 包含数据、训练和并行设置；策略处理器还可能有独立保存的归一化统计量。对同一张图像和同一条状态向量，换一份处理器会改变真正送进模型的输入。

`pretrained_model_ema/` 便于直接加载平均模型做评估，`training_state/ema_state/` 供训练继续更新 EMA。后者含按参数名保存的 FP32 平均值以及 `num_updates`；导出的平均模型则把平均值复制进原始参数的存储类型再保存。若模型参数为低精度，二者的数值精度也可能不同。[EMA 交换逻辑](../../../lerobot/src/lerobot/optim/ema.py#L175)保留实时值并在 `finally` 中恢复。续训始终以 `pretrained_model/` 为实时权重来源，平均量另外加载。

### 何时可以在 `last` 看到这份目录

[`should_save_checkpoint`](../../../lerobot/src/lerobot/common/train_utils.py#L124)判断“正频率且整除当前步数”或“当前达到总步数”。脚本外层还要求 `save_checkpoint=True`。例如总数 12，频率 5，正常走完会写第 5、10、12 步；频率 0 时保留第 12 步；关闭 `save_checkpoint` 才会跳过这一整段。若从第 12 步恢复而目标依然为 12，主循环为空，也没有新的末步触发。

[主进程在 `save_checkpoint` 返回后](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L925)才更新 `last`，再选择上传、记录和等待。[更新操作](../../../lerobot/src/lerobot/common/train_utils.py#L135)删除原有符号链接，创建指向同级步号目录的相对链接，所以移动整个运行目录后仍可使用。写目录、换链接、上传是分开的动作。一次中断可能留下数字更大的半成品，也可能留下完整本地目录却还没有上传。恢复时先按下文的格式核对目标目录，尤其要看训练状态子目录。

## 把“分片”分成三个问题

### 训练时参数分在哪些进程

FSDP2 将参数分布在多个进程，DDP 则各自持有完整副本。存储函数根据[实际对象是否为 `FSDPModule`](../../../lerobot/src/lerobot/distributed/checkpoint.py#L47)选择路径，还会检查包装器里的 `_orig_mod`。即使已经调用 `accelerator.unwrap_model`，就地变成分片模块的对象仍需要集体通信。详见 [[architecture/training/distributed|数据并行与 FSDP2]]。

### 模型用哪种格式保存

[`CheckpointFormat`](../../../lerobot/src/lerobot/configs/train.py#L53)只选择模型产物。DCP 是 PyTorch 的分布式检查点，分片模型能沿这条通道直接保存并在新网格上读入。下面按普通策略列出两条相互独立的保存路径：

| 运行方式 | `checkpoint_format` | `pretrained_model/` 权重 | `training_state/` 优化器 | 默认续训时建模与加载 |
|---|---|---|---|---|
| 单进程或 DDP | `safetensors` | 完整逻辑权重 | `optimizer_state.safetensors` 与 `optimizer_param_groups.json` | `prepare` 前读权重，之后读优化器 |
| FSDP2 或 HSDP | `safetensors` | 集体汇集后写完整逻辑权重 | `optimizer_0/` 下的 DCP | 同上，优化器按分片装回 |
| FSDP2 或 HSDP | `dcp` | `pytorch_model_fsdp_0/` | `optimizer_0/` 下的 DCP | 先建模型，`prepare` 后读两者 |
| FSDP2 或 HSDP | `safetensors_dcp` | 两套权重都写 | `optimizer_0/` 下的 DCP | 默认仍走 DCP 权重路径 |

[完整权重路径](../../../lerobot/src/lerobot/distributed/checkpoint.py#L66)要求所有进程共同进入 `get_model_state_dict`，指定完整状态和 CPU 卸载，主进程拿到完整字典，其他进程拿到空字典。这样可以把文件交给普通模型加载器，代价是主进程需容纳完整状态。DCP 路径则调用 [`save_fsdp_model`](../../../lerobot/src/lerobot/distributed/checkpoint.py#L161)，每个进程参与写入。双格式把这两条路径都走一遍；若再启用 EMA，模型保存阶段还会为平均权重再走一轮。

PEFT 改变的是权重内容。完整格式下由 [`save_peft_adapter`](../../../lerobot/src/lerobot/distributed/checkpoint.py#L89)保存 `adapter_config.json` 与 `adapter_model.safetensors`，分片时收集状态会忽略冻结参数。DCP 模型路径传 `adapter_only=is_peft_model(model)`，纯 DCP 还要[另存适配器配置](../../../lerobot/src/lerobot/common/train_utils.py#L344)。两种格式都需要能重新取得基座，尤其要保留它的来源和版本。参见 [[algorithms/training/adaptation|适配器加载与微调]]。

### 一个完整权重文件会不会再次拆分

`model-00001-of-00012.safetensors` 一类文件是按文件大小拆开的逻辑权重。它们由 `model.safetensors.index.json` 的 `weight_map` 定位，与进程网格无关。策略基类[默认按单文件写入](../../../lerobot/src/lerobot/policies/pretrained.py#L156)，[Praxis](../../../lerobot/src/lerobot/policies/praxis/modeling_praxis.py#L555)将 `_max_shard_size` 设成 `"5GB"`。这类切分发生在拿到字典后，主要改变文件布局，仍需考虑汇集完整状态的内存。

[基类的文件解析器](../../../lerobot/src/lerobot/policies/pretrained.py#L274)先找 `model.safetensors`，再找索引。若目录里同时有过期单文件和一套新索引，先命中的是单文件。索引解析[去重并排序分片文件名](../../../lerobot/src/lerobot/policies/checkpoint.py#L28)，拒绝空清单、绝对路径及含 `..` 的路径。`SafetensorsCheckpoint` 提供按键、形状、逐张量或整份字典读取的接口。

[默认多文件加载](../../../lerobot/src/lerobot/policies/pretrained.py#L326)逐文件把状态装入模型，单片采用宽松的键检查；缺失集合持续取交集，意外键取并集，全部读完再核对。假设模型需要 `{a,b,c}`，第一片有 `{a,b}`，第二片有 `{c}`。两次局部缺失分别是 `{c}` 和 `{a,b}`，整体缺失为空。若在第一片就执行整体严格检查，正常的拆分也会失败。保留自定义单文件加载钩子、却没有适配 `_load_checkpoint` 的策略，[走基类多文件分派时会被拒绝](../../../lerobot/src/lerobot/policies/pretrained.py#L309)。独立实现 `from_pretrained` 的策略还要查自己的加载流程。

## 续训为何分两次读取

本地继续一份已有单进程实验，可以将 `--config_path` 指向保存的训练配置。下面假设原实验恰好在第 12 个微批后中断，目标总数设为 24：

```bash
lerobot-train \
  --config_path=outputs/train/run/checkpoints/000012/pretrained_model/train_config.json \
  --resume=true --steps=24
```

这会请求再处理 12 个微批。原实验若为多进程训练，需要配合与目标拓扑一致的启动进程数。继续原实验时，`--config_path` 也可以指向含 `train_config.json` 的 `pretrained_model/` 目录。[路径解析](../../../lerobot/src/lerobot/configs/train.py#L266)取该目录的父目录作为 `checkpoint_path`。传入 `--policy.path` 或 `--reward_model.path` 会优先走预训练来源分支，跳过续训定位，随后 [缺失 `checkpoint_path` 的检查](../../../lerobot/src/lerobot/common/train_utils.py#L422)会中止流程。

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

**模型先确定来源。** [脚本](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L583)根据 `resume` 与格式计算 `defer_weight_load`，把实时模型目录单独交给工厂。`make_policy` [暂时用这个路径构造对象](../../../lerobot/src/lerobot/policies/factory.py#L322)，[返回前恢复原始来源](../../../lerobot/src/lerobot/policies/factory.py#L460)。故模型卡上的基座和这一次实际从哪里恢复是两个问题。若恢复适配器，[延迟加载分支](../../../lerobot/src/lerobot/policies/factory.py#L441)仍先读基座、创建可训练适配器结构，只有适配器张量等 DCP 装入。

**第一阶段只读与分片对象无关的状态。** [`resume_before_prepare`](../../../lerobot/src/lerobot/common/train_utils.py#L451)检查 `training_state/` 目录，读取 `training_step.json`，核对拓扑，再恢复随机状态。配置加载时保留了记录的优化器预设，训练脚本此时已经建立了新的空优化器。初始化模型可能消耗随机数，恢复全局随机状态放在它后面，才能从保存时的位置继续。

**第二阶段以实际模型为准。** [`resume_after_prepare`](../../../lerobot/src/lerobot/common/train_utils.py#L573)先看当前解析出的 `checkpoint_format`。含 DCP 时检查目录是否存在再加载；即使 `safetensors_dcp` 目录还有 `model.safetensors`，缺 `pytorch_model_fsdp_0/` 也会得到 `FileNotFoundError`。再以实际分片状态决定优化器和 EMA 通道。调度器、fp16 缩放器和 EMA 只在本次创建了对应对象时恢复。

### 恢复 JSON 时，当前对象也是输入

[优化器的参数组](../../../lerobot/src/lerobot/optim/optimizers.py#L397)、[调度器](../../../lerobot/src/lerobot/optim/schedulers.py#L192)和[梯度缩放器](../../../lerobot/src/lerobot/optim/grad_scaler.py#L85)都用当前对象的状态当作结构模板。[递归恢复函数](../../../lerobot/src/lerobot/utils/io_utils.py#L103)要求字典键集相等、列表或元组长度相等，按模板把 JSON 数组还原成相应容器，叶子要求精确类型一致。于是 `betas` 能从数组恢复成元组，但某个浮点选项若手工写成整数 `0`，可能在读取阶段触发类型错误。即使名字和类型都通过，交换两个形状相同的参数仍可能改变对应的优化器矩。

### 为什么分片优化器要绕过训练包装器

非分片路径[把参数组另存为 JSON](../../../lerobot/src/lerobot/optim/optimizers.py#L349)，将其余状态扁平化写入 safetensors。读回时重建整数状态键，用当前组结构解析 JSON，再调用 `load_state_dict`。改变冻结层或参数组次序时，即使模型权重能读入，原矩与当前参数的对应关系也需要重新核对。若打算重新划分可训练层，通常应从模型权重发起新微调。

分片路径要同时传入准备后的模型和优化器，按模型中参数的全名重建分片矩。`prepare` 会重新绑定参数组；它无法把预先读进旧参数对象的矩自动变成新的分片。更隐蔽的一点在 [`_inner_optimizer`](../../../lerobot/src/lerobot/distributed/checkpoint.py#L129)：DCP 构造空优化器状态时可能执行一次零学习率、零梯度的初始化更新。若这次调用经过 fp16 包装器，可能触发尚未初始化的缩放器，或改变已经恢复的增长计数。因此[保存](../../../lerobot/src/lerobot/distributed/checkpoint.py#L210)和[读取](../../../lerobot/src/lerobot/distributed/checkpoint.py#L235)都把内层优化器交给 DCP，训练本身仍走有缩放与累积语义的包装器。

若当前使用 fp16，旧检查点没有 `scaler_state.json`，[加载器](../../../lerobot/src/lerobot/optim/grad_scaler.py#L75)会告警并使用初始比例重新校准。EMA 状态缺失时，[普通](../../../lerobot/src/lerobot/optim/ema.py#L212)和[分片](../../../lerobot/src/lerobot/distributed/checkpoint.py#L271)分支都会告警后保留新建的平均对象。这里有一个顺序细节：[EMA 构造早于 DCP 权重加载](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L744)。若过去没存 EMA、此次才开启，且使用延迟权重加载，构造时的拷贝可能仍是加载前的值；首次成功更新的衰减为 0，届时才会覆盖成实时值。在此之前就评估或保存平均权重需要格外小心。

## 从步数推导下一个样本

[`training_step.json`](../../../lerobot/src/lerobot/common/train_utils.py#L171)记录 `step`、`dp_world_size`、`batch_size`、`grad_accum_steps`、`mixed_precision` 与各维拓扑。旧文件的 `num_processes` 可当作 `dp_world_size` 读取。偏移计算使用保存时的批量和进程数，未记录时才退回当前值。梯度累积数不进入公式：每次循环都已经读取了一个微批。

### 索引式训练

设 $N$ 为裁掉轨迹头尾后的采样器长度，$B$ 为保存时的本地批量，$P$ 为保存时的数据并行规模，$s$ 为已完成的微批数。按照[采样器的实现](../../../lerobot/src/lerobot/datasets/sampler.py#L162)，轮末按进程补齐批次，每进程每轮的批数和恢复位置为

$$
H=\left\lceil\frac{\lceil N/B\rceil}{P}\right\rceil,\qquad
e=\lfloor s/H\rfloor,\qquad j=\min\left(N,(s\bmod H)BP\right).
$$

取 $N=150,B=8,P=4$，则 $H=5$。存到第 12 步，已经完成两整轮并走过第三轮的两批，恢复位置是 `epoch=2, start_index=64`。直接用 $384\bmod150=84$ 会错开 20 个位置，因为前两轮各有 10 个补齐名额。$j$ 是当轮排列中的位置，随后还要经[基于种子和轮次的排列、轨迹边界及子集索引转换](../../../lerobot/src/lerobot/datasets/sampler.py#L128)才能得到数据集索引。

[加载器工厂](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L371)向采样器写入这两个数；[准备完成后](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L748)还会对加载器调用 `set_epoch`，防止它从自己的默认轮次重新覆盖采样器。要求逐进程样本一致时，需固定数据版本、轨迹选择、裁边、种子、原批量、进程数及尾批处理方式。轮末存在填充时，还应核对用来补齐的重复样本；位置公式本身只重建排列中的起点。

### 流式训练

[流式分支](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L418)恢复的是本进程偏移 $sB$，这里为 96。若已有记录显示数据并行规模或本地批量变化，直接拒绝。工厂使用 [`repeat=True`](../../../lerobot/src/lerobot/datasets/factory.py#L201)，各工作进程可能已经重复了不同轮数。[`_worker_share`](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L701)按先前的批次分配推导各自偏移和下一个轮到的工作进程，再依本地覆盖帧数换算轮次。要复现相同计划，还需稳定工作进程数、轨迹分配、采样方式与种子，见 [`load_state_dict` 的条件](../../../lerobot/src/lerobot/datasets/streaming_dataset.py#L985)。

### 改拓扑和改实验分别会发生什么

| 变化 | 当前行为 | 对后续训练的含义 |
|---|---|---|
| 已记录的分片训练改成非分片，或反向切换 | [`_guard_resume_changes`](../../../lerobot/src/lerobot/common/train_utils.py#L486) 报错 | 两套优化器状态布局跨界；可用完整权重另起实验 |
| 仍分片，4 片改 2 片 | 拓扑检查告警，DCP 按新布局读入 | 还要按读取方式核对数据限制；[现有案例](../../../lerobot/tests/distributed/test_multigpu_training.py#L684)比较重分片后模型、矩和 EMA |
| 索引式数据改变批量或进程数 | 用旧值推导当前位置并告警 | 接下来的分组、每步样本数可能改变 |
| 改累积数或精度 | 有旧记录且不同时告警 | 有效批量、更新频率、溢出与舍入路径可能改变 |
| 旧文件缺少拓扑快照 | 跳过依赖快照的比对 | 需从 `optimizer_0/` 或普通优化器文件核对实际布局 |

改变总训练步数还会影响依赖 `cfg.steps` 新建的学习率函数。[工厂](../../../lerobot/src/lerobot/optim/factory.py#L41)先构造调度器，再[读入保存的状态](../../../lerobot/src/lerobot/optim/schedulers.py#L186)。若曲线依赖新总长度，继续使用旧计数位置时，后续倍率可能随新长度改变。调整训练预算时可以先用 [[algorithms/training/optimization|调度公式]] 算出恢复点前后的倍率。

## 复现到哪一层

**参数和采样位置都对，下一次更新仍可能不同。** 举例说，每 3 批累积一次，第 5 批保存。连续运行时，第 6 批会与第 4、5 批的梯度一同更新。检查点的[训练状态清单](../../../lerobot/src/lerobot/common/train_utils.py#L389)保存优化器矩、调度位置和缩放状态，却没有参数上的待累积 `.grad`，也没有累积插件已走到窗口第几批的状态。恢复会从第 6 批取样，但新窗口要重新累积。要做连续运行对照，优先把保存频率和总步数设成累积数的整数倍，并确保起点也在窗口边界。

**随机状态有多个拥有者。** [`save_rng_state`](../../../lerobot/src/lerobot/utils/random_utils.py#L114)序列化 Python、NumPy 传统 MT19937、Torch CPU、可用时的当前 CUDA 设备和 MPS 状态。写入发生在主进程，恢复时各进程读取同一个文件。若各进程曾因不同数据分支消耗了不同数量的随机数，此文件只对应主进程当时的序列。加载器工作进程的随机序列、[设备图像增强自己的生成器](../../../lerobot/src/lerobot/processor/image_augmentation_processor.py#L82)和排队中的预取结果也各有生命周期。

**同一训练步内的事件有先后。** 主循环先做留出验证，再存档，再做环境评估。若环境评估恰好消耗了模型使用的随机数，连续运行时下一批见到的是评估之后的状态，恢复时读回的是评估之前的状态。还要对照 [cuDNN 与 TF32 开关](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L562)及并行归约顺序。排查时建议依次比对首批样本索引与掩码、增强后的输入、策略噪声和时间、各参数组学习率与矩、第一次实际更新后的权重。第一次发生差异的位置能缩小排查范围。

## 导出与发布各自保留什么

纯 DCP 目录要交给普通权重加载器时，可以在保留原始分片的情况下做离线转换：

```bash
lerobot-convert-dcp --checkpoint_dir=outputs/train/run/checkpoints/000012
```

[转换入口](../../../lerobot/src/lerobot/scripts/lerobot_convert_dcp.py#L153)收到步号目录时进入 `pretrained_model/`，也可直接传入目标模型目录；若要平均权重，直接指定同级 `pretrained_model_ema/`。它[合并出单个 safetensors 文件](../../../lerobot/src/lerobot/distributed/checkpoint.py#L282)，PEFT 模式再改名为 `adapter_model.safetensors`。转换保留既有训练状态，`delete_dcp` 默认关闭。若在原目录删除分片，保存的训练配置仍然指向 DCP，按原配置续训会在目录检查处失败。

周期上传与最终发布有两套入口：

- [`push_checkpoint_to_hub`](../../../lerobot/src/lerobot/common/train_utils.py#L640)把整个步号目录放到 `checkpoints/<step>/`，并给这次提交打步号标签。`save_checkpoint_to_hub` 要求策略训练及 `policy.repo_id`。从仓库续训时，[按数值取最大步号](../../../lerobot/src/lerobot/utils/hub.py#L99)，[下载该子树并重建 `last`](../../../lerobot/src/lerobot/common/train_utils.py#L677)。训练配置的查找则[优先仓库根目录，缺失时回退到最新步号](../../../lerobot/src/lerobot/configs/train.py#L509)。重复使用同一仓库做不同实验时，应核对两处配置是否属于同一次训练。
- [`publish_trained_model`](../../../lerobot/src/lerobot/common/train_utils.py#L734)受训练对象的 `push_to_hub` 控制。它发布模型或适配器、前后处理器、训练配置和模型卡。启用 EMA 时先把平均权重发到 `main`，恢复实时权重后再发到 `live`。要重现训练中的环境评估，优先按当时使用的权重分支、处理器及环境设置选择产物；要继续优化，则保留带 `training_state/` 的整份步号目录。
