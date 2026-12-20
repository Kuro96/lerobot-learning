# 策略工厂：特征契约、权重加载与处理器装配

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/core/index|核心契约卷]] · [[architecture/core/processors|上一章：处理器流水线]] · [[architecture/hardware/devices|下一章：电机和相机]]

策略工厂根据注册名、输入输出规格与权重来源，为离线训练和在线推理构造策略实例。策略实例持有模型参数与回合状态，前后处理器负责转换观测和动作，并保存归一化所需的统计量。在 LeRobot 0.7.2 中，调用方通过 `make_policy` 装配策略，再通过 `make_pre_post_processors` 新建或恢复处理器，两者可以使用不同的加载来源。

## 1. 输入输出规格与配置状态

调用 `make_policy` 时，调用方须在数据集元数据 `ds_meta` 与环境配置 `env_cfg` 之间二选一。工厂先将所选来源的特征转换为策略特征，按 `rename_map` 重命名，再依次确定输出和输入。由于输出规格先于输入规格确定，工厂可以在输入配置为空时，从已重命名的特征中排除输出项，将其余特征用作输入（[factory.py#L306](../../../lerobot/src/lerobot/policies/factory.py#L306)，[factory.py#L343](../../../lerobot/src/lerobot/policies/factory.py#L343)）。

| 特征来源 | 输入 `input_features` | 输出 `output_features` | 其他运行时信息 |
|---|---|---|---|
| 数据集 | 保留非空配置；为空时取输出以外的特征 | 始终按当前数据中类型为 `ACTION` 的特征重建 | 可提取有序动作分量名、统计量与完整数据集元数据 |
| 环境 | 保留非空配置；为空时取输出以外的特征 | 仅在配置缺少输出时按 `ACTION` 特征推导 | 环境规格描述推理接口，缺少示范数据的分布统计量 |

动作维度给出了动作分量的数量。若要在相对动作转换中排除指定关节，处理器还需要知道每一列对应的关节。对于声明了 `action_feature_names` 的配置，工厂会在原始元数据中查找重命名后键为 `action` 的条目，读取其中的 `names`。当名称按组存储时，工厂依次展开各组内的分量名，将有序列表写入配置（[factory.py#L351](../../../lerobot/src/lerobot/policies/factory.py#L351)）。

配置还保留了特征与原始数据集之间的对应关系。可选的 `set_dataset_feature_metadata` 接收以策略侧键名组织的特征元数据，便于策略按输入名称查找字段；`_runtime_dataset_meta` 则保留完整的 `ds_meta` 对象，供需要识别机器人具身类型的策略选择相应的处理方式。

## 2. 策略类、权重与处理器的装配

### 2.1 注册名与配置类的解析

配置注册表将 `type` 映射到配置类。工厂根据配置类所在的模块定位策略与处理器实现，再由**配置类名**推导策略类名，由**注册名**拼接处理器函数名。例如，将 `ArmConfig` 注册为 `arm_v2` 时，工厂分别查找 `ArmPolicy` 和 `make_arm_v2_pre_post_processors`，两处查找都要求大小写、下划线与后缀精确匹配（[factory.py#L84](../../../lerobot/src/lerobot/policies/factory.py#L84)，[factory.py#L543](../../../lerobot/src/lerobot/policies/factory.py#L543)）。

| 解析阶段 | ACT 的实际值 | 通用规则 |
|---|---|---|
| 类型注册 | `act` → `ACTConfig`（[configuration_act.py#L22](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L22)） | 导入配置模块时注册 |
| 策略类名 | `ACTConfig` → `ACTPolicy` | 将配置类名末尾的 `Config` 替换为 `Policy` |
| 策略模块 | `configuration_act` → `modeling_act` | 将配置类所在模块路径中的 `configuration_` 替换为 `modeling_` |
| 新建处理器 | `processor_act.make_act_pre_post_processors` | 在同级 `processor_*` 模块中按注册名查找构造函数 |
| 恢复处理器 | 策略专用恢复函数或通用加载器 | 指定处理器的预训练路径时，优先查找带 `_from_pretrained` 后缀的函数 |

注册名与算法实现可以形成多对一的映射。Cosmos3 在同一配置模块中注册 `cosmos3_nano` 与 `cosmos3_edge`，分别对应两个策略子类。处理器模块为新建函数和恢复函数各定义两个别名，使两种策略沿用同一套处理逻辑。按注册名计数时，同一算法的多个变体会分别计入总数（[configuration_cosmos3.py#L571](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L571)，[modeling_cosmos3.py#L337](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L337)，[processor_cosmos3.py#L739](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L739)）。

### 2.2 基座权重与适配器的加载顺序

启用 `use_peft` 时，加载来源既可以是用于新一轮微调的完整基座，也可以是已训练的适配器。工厂在指定来源中找到 `adapter_config.json` 才进入适配器恢复分支；若来源是完整基座，工厂先按普通策略装配模型，随后由训练脚本注入新适配器（[factory.py#L387](../../../lerobot/src/lerobot/policies/factory.py#L387)）。

```mermaid
flowchart TD
  A{有加载来源吗} -->|否| B{use_peft}
  B -->|否| C[直接构造策略]
  B -->|是| X[拒绝缺少基座的请求]
  A -->|是| D{请求 PEFT 且找到适配器配置}
  D -->|否| E{延迟加载}
  E -->|否| F[调用策略的 from_pretrained]
  E -->|是| G[构造结构并切到 eval]
  D -->|是| H[按适配器记录的来源和版本加载基座]
  H --> I{延迟加载}
  I -->|否| J[加载可训练适配器]
  I -->|是| K[建立适配器结构等待分片恢复]
```

常规加载时，策略基类的 `from_pretrained` 解析并载入权重文件，将模型移至目标设备，再切换到评估模式。若策略覆盖了加载方法，单文件权重、索引分片与分布式检查点的支持范围须按实际调用的加载器核查（[pretrained.py#L221](../../../lerobot/src/lerobot/policies/pretrained.py#L221)，详见 [[architecture/training/checkpoints|检查点的恢复路径]]）。

> [!NOTE] 适配器与基座的版本分别解析
> 工厂按本次配置中的 `pretrained_revision` 读取适配器仓库，再按适配器配置记录的路径和 `revision` 加载基座。即使启用延迟加载，工厂仍须先载入基座，再建立可训练的适配器结构，等待分片恢复。因此，估算恢复时间与内存需求时仍须计入基座的加载成本（[test_factory_peft_revision.py#L27](../../../lerobot/tests/policies/test_factory_peft_revision.py#L27)）。

> [!WARNING] 复用配置实例会保留上一次装配的特征
> 显式传入 `pretrained_path` 时，工厂在构造期间临时改写传入配置的权重来源，构造完成后恢复父模型路径。此前写入的输入输出特征仍留在配置中，下一次装配会保留其中非空的输入规格。比较两个模型版本时，应分别使用独立的配置实例（[factory.py#L460](../../../lerobot/src/lerobot/policies/factory.py#L460)）。

### 2.3 处理器的重建与恢复

训练脚本单独确定处理器的加载路径。以预训练权重启动新一轮微调并指定语言配方时，脚本将 `processor_pretrained_path` 置空，按当前配方重建处理器。断点续训时，脚本恢复检查点中的处理器，并保留策略已适配的统计量，避免用数据集原始维度的统计向量覆盖已补齐到模型所需维度的向量（[lerobot_train.py#L642](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L642)）。

> [!NOTE] 数据集元数据的传递条件
> 新建处理器时，工厂始终传入 `dataset_stats`，仅当构造函数的签名显式声明 `dataset_meta` 时才转发该参数。LeRobot 0.7.2 的训练入口只在奖励模型分支设置 `processor_kwargs["dataset_meta"]`，因此策略处理器若需要完整元数据，还须核查配置中的 `_runtime_dataset_meta`（[lerobot_train.py#L653](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L653)）。

## 3. 训练与推理的状态管理

### 3.1 参数分组与损失归约

策略通过 `get_optim_params()` 指定参与更新的参数及其分组，优化器按组应用学习率。以 ACT 为例，视觉主干的可训练参数单独成组，使用 `optimizer_lr_backbone`，其余可训练参数归入另一组。即使模型结构相同，调整视觉主干的学习率也会改变训练轨迹（[modeling_act.py#L75](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L75)）。

> [!WARNING] 样本加权会改变前向调用的参数与返回形状
> 默认训练路径调用 `policy(batch)`，由策略返回标量损失与日志信息。启用样本加权后，训练器传入 `reduction="none"`，要求策略返回形状为 `[B]` 的一维逐样本损失。π0 支持这一参数，ACT 的 `forward` 只接受 `batch`，传入 `reduction` 时会报错（[modeling_pi0.py#L1121](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1121)，[modeling_act.py#L140](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L140)）。

### 3.2 动作队列与回合状态

在线推理中，预测动作的步数与每次调用返回的步数可以不同。以关闭时间集成的 ACT 为例，`select_action` 仅在队列为空时预测一个动作块，将其中前 `n_action_steps` 步存入本地队列，随后每次取出一步。直接调用 `predict_action_chunk` 则返回完整动作块，由调用方安排各步的执行时机。

| 调用时机 | 责任方与接口 | 状态变化与约束 |
|---|---|---|
| 开始新回合 | 调用方触发策略的 `reset()` | 重置观测历史、待执行动作及其他回合状态 |
| 回合中切换指令 | 调用 `select_action` 的线程执行 `drop_queued_actions()` | 丢弃旧指令下已计算的待执行动作，保留观测历史与其他回合状态，使下一次决策采用新指令（[pretrained.py#L379](../../../lerobot/src/lerobot/policies/pretrained.py#L379)） |
| 直接请求动作块 | 策略通过 `chunk_inference_spec()` 声明能力 | 默认只接收单时刻观测，要求关闭历史采样、时间集成及额外的视觉与本体记忆（[pretrained.py#L457](../../../lerobot/src/lerobot/policies/pretrained.py#L457)） |
| 发起文字查询 | 策略通过 `generate_text()` 返回文本 | 查询期间保持动作队列与观测历史不变；动作附带的可视化预测使用独立接口 |

策略可以根据训练目标和模型原生预测长度细化动作块契约。VLA-JEPA 将未来视频帧用作训练目标，直接推理时只读取当前图像、语言和状态。GR00T 则按原生预测长度、检查点与配置允许的步数裁剪动作块，并将执行步数限制在实际预测范围内（[modeling_vla_jepa.py#L418](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L418)，[modeling_groot.py#L312](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L312)）。

> [!WARNING] 文本生成能力在类创建时校验
> 执行端依据 `supports_text_generation()` 决定是否向策略发送文字查询。若子类实现了 `generate_text()`，却仍沿用基类默认的 `supports_text_generation()`，基类会在创建子类时抛出 `TypeError`（[pretrained.py#L136](../../../lerobot/src/lerobot/policies/pretrained.py#L136)）。

## 4. 特征兼容性与故障定位

### 4.1 动作维度与末层参数

微调时，当前数据集决定配置中的动作维度，检查点则保存原模型的末层参数。例如，基座输出为 7 维而微调数据为 6 维时，工厂会将输出规格改为 6 维，原有末层参数仍可能与新规格不匹配。排查加载错误时，应先核查策略是否将动作补齐到固定上限、单独重建动作头，或要求检查点与目标模型的参数形状严格一致。

### 4.2 视觉键检查与远端输入协商

策略装配结束时，若 `rename_map` 为空，工厂会比较策略期望的视觉键集合 $P$ 与数据集或环境提供的视觉键集合 $D$。这项检查允许一方包含另一方，既适用于数据集提供额外相机的情形，也允许策略声明比当前数据更多的相机。其接受条件为（[utils.py#L243](../../../lerobot/src/lerobot/policies/utils.py#L243)）：

$$
P\subseteq D\quad\lor\quad D\subseteq P.
$$

例如，策略期望 `{front,wrist}` 时，数据集只提供 `{front}` 可以通过检查；若提供 `{front,side}`，两组键各有一个对方缺少的元素，检查失败。任一集合为空时，子集条件也成立。若 `rename_map` 非空，工厂直接跳过这项检查。无论检查通过还是跳过，推理时缺失相机的处理方式都由策略的前向实现决定（[factory.py#L470](../../../lerobot/src/lerobot/policies/factory.py#L470)）。

> [!WARNING] 远端协商要求完整的输入规格
> 同一组模型与数据可能通过训练初始化，却在远端服务协商时失败。远端默认入口要求全部输入键与策略声明完全一致，并逐项核验形状。定位这类差异时，先核对重命名后的完整键集，再比较各相机和其他张量的形状，最后检查具体策略是否覆盖了默认校验方法（[pretrained.py#L425](../../../lerobot/src/lerobot/policies/pretrained.py#L425)）。

接入新策略时，可先从 [[architecture/operations/atlas|策略注册表]] 查找注册名对应的配置类、策略类和处理器，再沿训练前向、动作块预测与检查点恢复三条路径核查调用条件。不同模型对观测历史、训练目标和预测时域的选择及其算法依据，详见 [[algorithms/index|跨算法比较]]。
