# 策略工厂：从一个名字到可执行的模型

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/hardware/devices|下一章：电机和相机]]

给定一个 `type`，LeRobot 需要回答四个问题：哪一个类实现策略？谁决定输入输出？权重来自哪里？处理器按什么规则重建？这四个答案可能分别来自配置注册表、当前数据、旧检查点和本次训练参数。

## 从 ACT 倒推工厂约定

| 阶段 | ACT 的实际值 | 通用规则 |
|---|---|---|
| 类型注册 | [`act` → `ACTConfig`](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L22) | 导入配置模块时注册 |
| 类名 | `ACTConfig` → `ACTPolicy` | 移除类名尾部的 `Config`，附加 `Policy` |
| 模块 | `configuration_act` → `modeling_act` | 替换配置类所在模块路径的 `configuration_` |
| 新处理器 | `processor_act.make_act_pre_post_processors` | 函数名使用注册字符串 |
| 处理器恢复 | 通用加载器或策略专用恢复函数 | 有权重路径时优先查找带 `_from_pretrained` 的函数 |

策略类名来自**配置类名**，处理器函数名来自**注册字符串**。[类解析](../../../lerobot/src/lerobot/policies/factory.py#L84) 与 [处理器解析](../../../lerobot/src/lerobot/policies/factory.py#L543) 走两条路径。把新模型注册为 `arm_v2`，若类名为 `ArmConfig`，工厂找的是 `ArmPolicy` 和 `make_arm_v2_pre_post_processors`。这就是为什么大小写、下划线与后缀都有兼容性意义。

Cosmos3 是一个实际的多对一映射。`cosmos3_nano` 与 `cosmos3_edge` 在[同一配置文件中注册](../../../lerobot/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L571)，对应[两个策略子类](../../../lerobot/src/lerobot/policies/cosmos3/modeling_cosmos3.py#L337)。[处理器模块末尾](../../../lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py#L739) 为新建与恢复分别提供两个别名。于是两个注册名可以共享实现，注册名数不能直接当作算法数。

## 输入输出由哪些数据决定

[make_policy](../../../lerobot/src/lerobot/policies/factory.py#L306) 要求 `ds_meta` 与 `env_cfg` 二选一。前者给出数据集特征和统计，后者通过环境规格提供推理接口。初始化时再看已有配置：

| 来源 | 已存在的输入 | 输出 | 其他运行时信息 |
|---|---|---|---|
| 数据集 | 非空时保留；为空时从特征中去掉输出 | 按当前数据中的 ACTION 重新构造 | 可提取有序动作名、统计量和数据集元数据 |
| 环境 | 同上 | 仅当配置缺少输出时推导 | 单靠环境规格得不到示范数据的统计分布 |

这一不对称来自 [factory.py 的两个条件](../../../lerobot/src/lerobot/policies/factory.py#L343)。例如，基座输出原来有 7 维，微调数据有 6 维。即使配置被改为 6，已有的末层参数也未必能按 6 维加载。需要检查具体模型是否填充到固定上限、单独重建动作头，或要求严格匹配。

`rename_map` 在推导特征之前改名。若配置声明 `action_feature_names`，工厂还会回到原始元数据，寻找映射后名为 `action` 的条目，把分组形式的名字按组展开。可选 `set_dataset_feature_metadata` 收到的是策略侧的键。`_runtime_dataset_meta` 则保留完整数据集对象，见 [动作名和元数据分支](../../../lerobot/src/lerobot/policies/factory.py#L351)。这几步为相对关节排除、按具身选择处理方式等功能提供了形状之外的信息。

### 名称检查的实际强度

未给 `rename_map` 时，工厂最后调用 [视觉键一致性检查](../../../lerobot/src/lerobot/policies/utils.py#L243)。设策略期望集合为 $P$，数据集提供集合为 $D$，其接受条件是：

$$
P\subseteq D\quad\lor\quad D\subseteq P.
$$

`{front,wrist}` 与 `{front}` 通过，`{front,wrist}` 与 `{front,side}` 失败。空集也满足子集条件。给了非空改名映射时，[工厂跳过这一检查](../../../lerobot/src/lerobot/policies/factory.py#L470)。真正如何处理缺相机，仍由策略的前向实现决定。远端的默认入口会[要求完整键集与精确形状](../../../lerobot/src/lerobot/policies/pretrained.py#L425)。因此，同一对模型与数据在训练初始化和服务协商阶段可能有不同结果。

## 权重来源是一棵决策树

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

依据：[工厂的检查点分支](../../../lerobot/src/lerobot/policies/factory.py#L387)。`use_peft` 也可表达“在完整基座上发起新微调”。只有找到 `adapter_config.json` 才会按已有适配器恢复。适配器仓库的 revision 与其指向的基座 revision 分别读取，见[已有的版本用例](../../../lerobot/tests/policies/test_factory_peft_revision.py#L27)。检查分片恢复时，基础模型的加载成本仍可能存在。

`pretrained_path` 参数显式覆盖时，构造期间先切换配置里的来源，完成后[恢复父模型路径](../../../lerobot/src/lerobot/policies/factory.py#L460)。这个操作会修改传入的配置实例。需要同时比较两个版本时，建议保留独立配置对象，避免其中一次装配填入的特征影响另一次。

基类的 [from_pretrained](../../../lerobot/src/lerobot/policies/pretrained.py#L221) 会解析权重文件、迁移到设备并进入评估模式。某些策略有自己的加载器。单文件、索引分片和分布式检查点的支持范围要沿实际加载器确认，见 [[architecture/training/checkpoints|检查点的恢复路径]]。

## 处理器与权重可以独立选择来源

一个关键条件藏在[训练脚本](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L642)中。以预训练权重启动、又指定新的语言配方时，脚本把 `processor_pretrained_path` 置空，让处理器按当前配方重建。若只是恢复原训练，脚本保留检查点处理器和已适配过的统计量，避免用原始维度覆盖填充后的统计量。

新建处理器的工厂始终传 `dataset_stats`，只在函数签名明确声明 `dataset_meta` 时才转发该参数。还要检查调用方本身是否传入：在此版[训练入口](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L653)中，显式的 `processor_kwargs["dataset_meta"]` 位于奖励模型分支。策略可能需要利用之前写入配置的运行时元数据。看到工厂支持某参数，只能说明有这条传递路径。

## 策略的五个生命周期问题

1. **哪些参数更新？** `get_optim_params()` 可以返回分组。ACT [把视觉主干拆为另一组](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L75)。模型结构相同也可以产生不同的训练轨迹。
2. **如何计算训练损失？** 默认返回损失与日志信息。需要样本加权时，训练器改用 `reduction="none"` 并要求一维损失。对照 [π0](../../../lerobot/src/lerobot/policies/pi0/modeling_pi0.py#L1121) 和 [ACT](../../../lerobot/src/lerobot/policies/act/modeling_act.py#L140)，后者的这个签名只接受 `batch`。
3. **谁保存历史？** `select_action` 可管理本地队列；`predict_action_chunk` 返回完整块。新回合调用 `reset`。中途切换条件时，可通过 [drop_queued_actions](../../../lerobot/src/lerobot/policies/pretrained.py#L379) 丢弃已算动作，保留其余回合状态。
4. **能否直接提供动作块？** [默认声明](../../../lerobot/src/lerobot/policies/pretrained.py#L457) 要求单时刻观测、无历史采样、无时间集成和额外记忆。VLA-JEPA [区分训练用未来帧和推理用当前帧](../../../lerobot/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py#L418)。GR00T [进一步按原生预测长度裁剪](../../../lerobot/src/lerobot/policies/groot/modeling_groot.py#L312)。
5. **能否回答文字查询？** 文本输出与动作附带的可视化预测走不同接口。只覆盖 `generate_text` 而未声明 `supports_text_generation` 时，[类创建就会失败](../../../lerobot/src/lerobot/policies/pretrained.py#L136)。查询不能修改动作队列或观测历史。

按这些问题读一个新模型，可以在进入大段网络实现前先判断其训练、部署和恢复条件。全量映射见 [[architecture/operations/atlas|策略注册表]]，机制比较见 [[algorithms/index|跨算法比较]]。
