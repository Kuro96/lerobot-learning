# 训练配置：参数解析、覆盖顺序与断点恢复

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/core/index|核心契约卷]] · [[architecture/core/packages|上一章：包依赖与装配]] · [[architecture/core/contracts|下一章：一帧的五种表示]]

训练配置将命令行参数、作业配方和模型文件中的设置合并，供数据集、模型与处理器工厂装配训练所需的对象。作业配置决定训练对象与恢复位置，策略配置记录模型结构与预训练来源，处理器流水线则保存转换步骤及其状态。LeRobot 0.7.2 的训练入口 `main` 先注册已安装的第三方插件，再调用由 `parser.wrap` 装饰的 `train`（[lerobot_train.py#L1059](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L1059)）。

## 1. 配置对象与字段职责

训练作业的 `TrainPipelineConfig`、具体策略的 `PreTrainedConfig` 子类以及随模型保存的处理器配置各有自己的版本、默认值和恢复入口。以策略训练为例，`config_path` 指向整个作业的配方，配方中的 `policy.path` 可以另指一个预训练模型。加载模型后，策略配置用 `pretrained_path` 记录这一来源，工厂据此查找权重与处理器状态。

| 字段 | 选择的对象或行为 | 后续读取与使用 |
|---|---|---|
| `policy.type` | 注册表中的策略配置类 | 实例化该类，构建策略时从当前数据推导模型所需的特征 |
| `policy.path` | 模型目录或模型仓库 | 从 `config.json` 读取策略类型，并以该目录或仓库作为权重与处理器的初始来源 |
| `policy.pretrained_revision` | 预训练模型的版本 | 加载模型配置时指定版本，随后将该版本传给相应工厂 |
| `config_path` | 整个作业的配方或先前保存的训练配置 | 由 `TrainPipelineConfig.from_pretrained` 加载顶层配置 |
| `resume` | 是否接续已有训练进度 | 启用后还需定位检查点目录并恢复训练状态 |
| `reward_model.path` | 奖励模型目录或仓库 | 加载奖励模型配置，由独立的奖励模型工厂构建模型 |

## 2. 从命令行解析到模型装配

顶层解析器根据 `train` 首个参数的类型注解确定作业配置类。普通命令行调用先加载显式指定的插件，处理帮助请求，再读取 `config_path`，提取并过滤子对象的路径参数。若指定了配置路径且顶层类型提供 `from_pretrained`，解析器就调用该方法加载配方；其余情况由通用解析器构造配置（[parser.py#L430](../../../lerobot/src/lerobot/configs/parser.py#L430)）。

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

> [!NOTE] 客户端日志与远端作业提交
> 图中展示的是本地训练路径。入口处的 `_remote_target_in_argv` 只检查原始命令行，用于调整客户端日志级别。进入 `train` 后，脚本在本地校验之前读取已解析的 `cfg.job.is_remote`，因此即使 `job.target` 仅写在配方文件中，作业仍可提交到远端（[lerobot_train.py#L540](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L540)）。

### 2.1 策略子类的选择与参数提取

策略专属参数的含义由具体配置类决定。直接指定 `policy.type` 时，解析器可以按类型名查找注册表；指定 `policy.path` 时，解析器要等到读取模型的 `config.json` 后才能确定类型。因此，按路径加载策略时，解析器会从本轮顶层解析的参数中移除所有 `--policy.*` 选项，留待选定子类后再解析。

若路径来自配方文件，解析器先暂存 `policy` 段的 `path`，把同段其余字段递归展开为命令行形式的覆盖参数，再从供顶层解析的配方副本中移除整个 `policy` 段。展开字典时跳过 `type`、`path` 和空值，列表则按 JSON 格式编码（[parser.py#L371](../../../lerobot/src/lerobot/configs/parser.py#L371)，[parser.py#L77](../../../lerobot/src/lerobot/configs/parser.py#L77)）。

> [!WARNING] 类型选择与命令行帮助
> 命令行帮助只展开已选定的类型分支，查阅某个策略的专属参数时需指定 `--policy.type`（[parser.py#L243](../../../lerobot/src/lerobot/configs/parser.py#L243)）。实际加载模型时，若配方或命令行已给出 `policy.path`，又在命令行指定 `--policy.type`，路径过滤器会抛出 `ArgumentError`（[parser.py#L341](../../../lerobot/src/lerobot/configs/parser.py#L341)）。

### 2.2 版本选择与参数覆盖顺序

从仓库加载模型时，版本决定了读取哪一份 `config.json`。解析器先查命令行中的 `pretrained_revision`，未指定时再查配方中的覆盖项（[parser.py#L231](../../../lerobot/src/lerobot/configs/parser.py#L231)）。加载器从文件中取出 `type`，查注册表得到具体配置类，按该类解析覆盖参数，最后将来源和版本写回 `pretrained_path` 与 `pretrained_revision`（[policies.py#L224](../../../lerobot/src/lerobot/configs/policies.py#L224)）。

对于同一个策略字段，模型文件给出初始值，训练配置先应用配方中的覆盖项，再应用显式命令行参数。例如，ACT 的模型文件指定 `n_action_steps=100`，作业配方在 `policy` 段同时给出 `path` 和 `n_action_steps=20`，本次命令行又指定 `--policy.n_action_steps=5`，则最终配置取 5（[train.py#L247](../../../lerobot/src/lerobot/configs/train.py#L247)）。

> [!NOTE] ACT 的预测长度与执行步数
> 在普通动作队列模式下，`chunk_size=100` 表示模型每次仍预测 100 步。`n_action_steps=5` 通过校验后，队列只接收每次预测的前 5 步，执行完毕再请求下一次预测。若将 `n_action_steps` 改为 101，执行步数超过预测长度，配置校验就会拒绝该值（[configuration_act.py#L144](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L144)）。

## 3. 训练对象的选择与组合校验

顶层解析完成后，`TrainPipelineConfig.validate()` 会就地更新作业配置。它先解析预训练来源或恢复目录，再依据当前训练对象补全作业名与输出路径，并按需写入优化器和学习率调度器预设。因此，即使配方中显式填写了优化器，工厂收到的也可能是策略提供的预设（[train.py#L306](../../../lerobot/src/lerobot/configs/train.py#L306)）。

来源解析与训练对象选择分别发生在两个阶段。来源解析按 `reward_model.path`、`policy.path`、`resume` 的顺序检查条件，只执行首个匹配的分支。随后，`trainable_config` 根据已经构造的配置对象作出选择：只要 `reward_model` 非空，就返回奖励模型配置，否则返回 `policy`（[train.py#L235](../../../lerobot/src/lerobot/configs/train.py#L235)，[train.py#L223](../../../lerobot/src/lerobot/configs/train.py#L223)）。

| 配置条件 | 校验或更新行为 | 对训练的影响 |
|---|---|---|
| 策略与奖励模型配置均为空 | 抛出 `ValueError` | 缺少确定特征与优化器所需的训练对象 |
| 策略与奖励模型配置均存在 | `trainable_config` 优先返回奖励模型配置 | 训练脚本进入奖励模型分支 |
| 新建训练并启用预设 | 调用当前训练对象的优化器与调度器预设 | 预设会覆盖顶层手动填写的配置 |
| 关闭预设 | 要求同时提供优化器和调度器 | 启用预设时，某些策略的调度器预设可返回 `None` |
| 新建训练时指定已有输出目录 | 抛出 `FileExistsError` | 防止覆盖原实验 |
| 从头训练时设置 `rename_map` | 拒绝重命名 | 特征名直接从当前数据集推导 |
| `eval_steps > 0` 且 `eval_split=0` | 拒绝启用验证损失计算 | 验证需要独立的留出回合 |
| 流式数据集设置非零 `eval_split` | 数据集配置拒绝该组合（[default.py#L114](../../../lerobot/src/lerobot/configs/default.py#L114)） | 当前留出集划分要求数据集可按索引访问 |
| 启用周期性检查点上传 | 要求训练策略且指定 `policy.repo_id`（[train.py#L394](../../../lerobot/src/lerobot/configs/train.py#L394)） | 奖励模型训练不支持这条发布路径 |

> [!WARNING] 同时提供两类模型配置
> 训练脚本的注释将预期条件概括为“恰好一个”，但本版本的 `validate()` 在检查训练对象是否存在时，只拒绝两者均为空的情况。两个字段同时有值不会触发联合训练。每次作业宜只提供一个训练对象；排查混合配置时，应核查来源解析后 `trainable_config` 实际返回的对象。

## 4. 检查点恢复与代码执行授权

### 4.1 基座来源与恢复目录

从基座模型 `A` 微调得到检查点 `B` 后，续训仍需保留 `A` 作为模型来源。策略配置的 `pretrained_path` 继续指向 `A`，作业配置的 `checkpoint_path` 则指向 `B` 所在的训练步目录。恢复时，模型工厂和处理器工厂从 `B` 的 `pretrained_model` 子目录读取权重与处理器状态，训练循环从同一步的训练状态恢复优化器矩、随机状态和训练步数（详见 [[architecture/training/checkpoints|检查点]]）。

本地续训时，`config_path` 可以指向 `B` 的 `pretrained_model/train_config.json` 文件，也可以直接指向 `pretrained_model` 目录。恢复逻辑先定位模型目录，再将其父目录写入 `checkpoint_path`。若仅将 `B` 的模型目录指定为新的 `policy.path`，解析器会走预训练模型初始化分支，原作业的训练进度不会随权重一起恢复（[train.py#L266](../../../lerobot/src/lerobot/configs/train.py#L266)）。

> [!NOTE] 从模型仓库恢复中断的作业
> 当 `config_path` 指向仓库时，顶层加载器先尝试读取仓库根目录的 `train_config.json`。若作业中断前只上传了周期性检查点，根目录缺少该文件，加载器会改从最新检查点的 `pretrained_model` 目录读取配置。远端作业可将检查点下载推迟到作业端执行（[train.py#L509](../../../lerobot/src/lerobot/configs/train.py#L509)，详见 [[architecture/operations/operations|远端作业]]）。

### 4.2 配置加载时的信任边界

模型文件描述网络结构，执行外部代码的权限由本次调用者授予。保存策略配置时，序列化过程保留用于选择子类的 `type`，移除 `trust_remote_code`；重新加载时，加载器先写入调用者给出的授权值，再解析具体子类。训练检查点还会递归清理嵌套字典与列表中的授权字段，保存时移除，读取时重置为 `False`（[policies.py#L175](../../../lerobot/src/lerobot/configs/policies.py#L175)，[hub.py#L30](../../../lerobot/src/lerobot/utils/hub.py#L30)）。

训练配置加载器允许显式指定的手写配方携带本次授权。若来源是目录、仓库或文件名为 `train_config.json` 的本地文件，则按检查点处理，要求调用者重新授权。评估入口 `EvalPipelineConfig` 还将授权分为环境与策略两项，分别由 `env.trust_remote_code` 和 `policy.trust_remote_code` 控制（[train.py#L488](../../../lerobot/src/lerobot/configs/train.py#L488)，[eval.py#L47](../../../lerobot/src/lerobot/configs/eval.py#L47)）。

> [!WARNING] 授权清理须先于路径提取
> 某些配置在构造时就会初始化 tokenizer。若先提取 `path` 并展开同段字段，旧检查点中的许可可能被编码成本次调用的覆盖参数，临时文件名也会丢失原有的检查点标识。因此，解析器在提取路径前就按原文件名识别并清理检查点，相关用例同时覆盖策略和奖励模型（[parser.py#L395](../../../lerobot/src/lerobot/configs/parser.py#L395)，[test_pretrained_path_backfill.py#L283](../../../lerobot/tests/configs/test_pretrained_path_backfill.py#L283)）。

## 5. 配置差异的排查顺序

复原一次实验时，先对照原始命令行与配方，确认实际读取的模型 `type` 和版本，再检查 `validate()` 返回后选中的训练对象及其字段。随后核对工厂补全的输入输出特征与处理器状态，最后查看训练引擎选定的设备与并行拓扑。若相邻阶段的值不同，优先检查两者之间的覆盖或派生逻辑。特征装配见 [[architecture/core/policies|策略工厂]]，并行配置中各保留字段的实现范围见 [[architecture/training/distributed|分布式训练]]。

> [!NOTE] 同一解释器内的多次调用
> 将训练函数嵌入长期运行的 Python 服务时，若首个位置参数的类型与注解完全相同，`parser.wrap` 会直接使用该对象，跳过外层命令行解析。后续 `validate()` 仍会读取进程参数。若同一解释器还模拟了多轮命令行调用，应同时核查模块级字典 `_config_path_args` 和 `_config_yaml_overrides` 中是否留有上次提取的路径与覆盖项（[parser.py#L48](../../../lerobot/src/lerobot/configs/parser.py#L48)）。
