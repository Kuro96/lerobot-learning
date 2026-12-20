# 配置怎样变成一次实验：解析、覆盖与恢复

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/core/contracts|下一章：一帧的五种表示]]

看到 `policy.path` 时，先问它描述哪个对象。这里至少有三个有关联的配置：训练作业的 `TrainPipelineConfig`，具体策略的 `PreTrainedConfig` 子类，以及随模型保存的处理流水线。三者各自有版本、默认值和恢复入口。

## 1. 沿 `main` 追踪一次解析

```mermaid
sequenceDiagram
  participant M as main
  participant W as parser.wrap
  participant T as TrainPipelineConfig
  participant P as PreTrainedConfig
  participant F as 工厂
  M->>M: 注册已安装插件
  M->>W: train()
  W->>W: 显式插件、帮助、提取 path
  W->>T: 解析主配置或加载训练配方
  T->>T: validate 时再解析来源
  opt 使用策略路径
    T->>P: 读取 config.json、选择子类、合并覆盖
    P-->>T: 具体配置与来源
  end
  T->>T: 组合校验、派生字段、预设
  T-->>F: 数据集、模型、处理器各自使用配置
```

[入口](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L1059) 在调用装饰后的 `train` 之前发现第三方包。`_remote_target_in_argv` 只处理客户端日志级别；真正的远端分流在 [train 开头](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L540)。把是否将日志静音误读成是否提交作业，会错过来自文件的 `job.target`。

[parser.wrap](../../../lerobot/src/lerobot/configs/parser.py#L430) 取函数首参数的类型注解。首个位置参数的类型与其完全相同时，包装器直接使用该对象；这一路径越过外层命令行解析。但 `validate()` 内的来源解析仍会读进程参数。将训练函数嵌入长期运行的 Python 服务时，需要同时考虑这两点。

普通命令行路径先加载显式插件，然后处理帮助、读取 `config_path`、过滤子对象的特殊路径，最后决定调用顶层类型的 `from_pretrained` 或通用解析器。帮助逻辑 [仅展开已指定的选择分支](../../../lerobot/src/lerobot/configs/parser.py#L243)，因此一份未选模型类型的帮助文本没有列出全部策略专属参数。

## 2. `type`、`path`、`config_path` 的职责

| 字段 | 它选择什么 | 后续读取 |
|---|---|---|
| `policy.type` | 已注册的配置类 | 构造该类，以当前数据推导模型所需特征 |
| `policy.path` | 模型目录或模型仓库 | 模型 `config.json` 指定类型，并决定权重与处理器的初始来源 |
| `policy.pretrained_revision` | 预训练来源的版本 | 解析路径时传给配置加载，随后传给相应工厂 |
| `config_path` | 整个作业的配方，或某次训练保存的配置 | 顶层 `TrainPipelineConfig.from_pretrained` |
| `resume` | 是否接续已有训练进度 | 还需解析实际检查点目录与训练状态 |
| `reward_model.path` | 奖励模型的来源 | 进入奖励模型配置与独立工厂 |

`path` 是解析器识别的入口。保存到策略配置对象中的来源是 `pretrained_path`。两者的拼写差异有操作含义：[路径过滤器](../../../lerobot/src/lerobot/configs/parser.py#L341) 发现 `policy.path` 时，会将 `--policy.*` 从本轮顶层解析移开；若同时发现 CLI 的 `policy.type`，它直接报错。随后 [策略配置加载器](../../../lerobot/src/lerobot/configs/policies.py#L224) 从文件取出 `type`，查注册表，针对选中的子类解析覆盖，回填路径和版本。这样可以在知道实际模型类型之后才解释子类参数。

### 一次覆盖如何落地

假设模型文件写了 `n_action_steps=100`，用户配方中 `policy` 段包含 `path` 和 `n_action_steps=20`，本次调用显式选择 `n_action_steps=5`：

1. [文件提取器](../../../lerobot/src/lerobot/configs/parser.py#L371) 暂存 `path`，把同段剩余字段展开成覆盖参数，从供顶层解析的副本中移除这段。
2. [训练配置](../../../lerobot/src/lerobot/configs/train.py#L247) 先拼入文件覆盖，再拼入 CLI 覆盖。模型文件给出初始值，显式参数最后指定执行 5 步。
3. 对 `chunk_size=100` 的 ACT，合法性检查允许 5。预测的序列仍长 100，普通队列只接收前 5 步。若改成 101，[ACT 配置检查](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L144) 会拒绝。

这个过程有三个细节。第一，[字典展开](../../../lerobot/src/lerobot/configs/parser.py#L77) 会跳过 `type`、`path` 和空值；列表按 JSON 表示。第二，[版本查询](../../../lerobot/src/lerobot/configs/parser.py#L231) 先查显式参数，再查文件覆盖。第三，文件提取使用[模块级字典](../../../lerobot/src/lerobot/configs/parser.py#L48)。若在同一解释器中模拟多轮命令行解析，应检查先前的路径是否仍在字典里。

## 3. 训练配置既校验也改写状态

[TrainPipelineConfig.validate](../../../lerobot/src/lerobot/configs/train.py#L306) 会解析权重来源、补全作业名与输出路径、选择优化器预设，还会拒绝一些组合。阅读时分清“输入参数”“验证后对象”“运行期对象”。

| 条件 | 实际分支 | 为什么有这个边界 |
|---|---|---|
| 没有策略也没有奖励模型 | 直接报错 | 后续需要活动配置来确定特征和优化器 |
| 同时给两个配置 | `trainable_config` 优先取奖励模型 | 两个字段不会自动形成联合训练；建议每次只提供一个 |
| 新建训练、沿用预设 | 调用活动配置的优化器与调度器预设 | 顶层手填的对象可能被覆盖 |
| 关闭预设 | 要求同时提供优化器和调度器 | 与某个策略的预设可返回 `None` 是不同分支 |
| 普通新训练使用已有输出目录 | 抛 `FileExistsError` | 防止覆盖原实验 |
| 从头训练又设置 `rename_map` | 拒绝 | 此时直接从当前数据派生特征名 |
| 启用验证损失且 `eval_split=0` | 拒绝 | 需要独立的留出回合 |
| 流式数据又要求留出集 | [数据配置拒绝](../../../lerobot/src/lerobot/configs/default.py#L114) | 当前留出实现要求可索引数据 |
| 上传周期性检查点 | 必须是有目的仓库的策略训练 | [奖励模型不进入此发布路径](../../../lerobot/src/lerobot/configs/train.py#L394) |

特别注意 [来源解析的 `if/elif`](../../../lerobot/src/lerobot/configs/train.py#L235)：奖励模型路径优先，其次策略路径，最后才是恢复检查点。它与 [活动对象的属性](../../../lerobot/src/lerobot/configs/train.py#L223) 是两处代码。训练脚本附近的注释用“恰好一个”概括预期；本版本 `validate()` 明确检查的是“两个都缺失”。评审混合配置时以实际分支为准。

### 恢复为何要保留两个路径

设从基座 `A` 微调产生了检查点 `B`，继续实验时需要把 `A` 留作来源记录，同时从 `B` 恢复实际参数和处理器。[恢复解析](../../../lerobot/src/lerobot/configs/train.py#L266) 将 `B` 的步目录放在 `checkpoint_path`。本地既可通过训练配置文件定位，也可通过其 `pretrained_model` 目录定位。以仓库为来源时，顶层配置读取还会尝试[最新周期性检查点](../../../lerobot/src/lerobot/configs/train.py#L509)。远端作业可将下载延迟至作业端。

仅将 `B` 填为新的 `policy.path` 会走初始化模型的路径；已有优化器矩、随机状态和训练步数的恢复由另一条链路负责。参见 [[architecture/training/checkpoints|检查点]] 与 [[architecture/operations/operations|远端作业]]。

## 4. 配置文件也是信任边界

模型可以声明需要什么网络，却不能替调用者授予执行外部代码的许可。[保存策略](../../../lerobot/src/lerobot/configs/policies.py#L175) 时移除 `trust_remote_code`；读取时先写入调用者给出的值。训练检查点通过 [递归清理](../../../lerobot/src/lerobot/utils/hub.py#L30) 覆盖嵌套对象。手写配方、规范文件名 `train_config.json` 和仓库加载的判定见 [训练配置加载器](../../../lerobot/src/lerobot/configs/train.py#L488)。

顺序很关键：构造某些配置时已经可能初始化 tokenizer。因此 [提取路径之前](../../../lerobot/src/lerobot/configs/parser.py#L395) 就要识别检查点，避免将旧许可重新编码为本次覆盖项。仓库有[针对该路径的用例](../../../lerobot/tests/configs/test_pretrained_path_backfill.py#L283)。评估单独区分环境和策略的授权，见 [EvalPipelineConfig](../../../lerobot/src/lerobot/configs/eval.py#L47)。

## 5. 怎样复原一次实验的决策

按这条顺序对照：原始参数与配方 → 读取的模型 `type` 和版本 → `validate` 后的活动对象 → 工厂填入的输入输出与处理器状态 → 训练引擎选出的设备与并行拓扑。若参数值在两处不同，优先找这两处之间的改写。[[architecture/core/policies|策略工厂]] 解释后半段，[[architecture/training/distributed|分布式训练]] 讨论哪些配置字段只是保留位。
