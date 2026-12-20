# 处理器流水线：从一批数据到可恢复的策略接口
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/core/policies|下一章：策略工厂]]

同一份 ACT 权重，训练时吃进一个字典，控制时吐出一行张量。若直接把输出送给机器人，数值 `1` 可能本来表示“高于动作均值一个标准差”。要解释这行张量，先找到权重旁边的两条处理器流水线，再看调用者给它们接了什么输入和输出。

## 一次调用的三个边界

`PolicyProcessorPipeline` 与 `RobotProcessorPipeline` 都是 [`DataProcessorPipeline` 的类型别名](../../../lerobot/src/lerobot/processor/pipeline.py#L1985)。对象持有有序的 `steps`、两个转换函数和两组钩子。每个步骤都接收并返回 `EnvTransition`。外层调用者约定的数据类型由转换函数决定。

```mermaid
flowchart LR
    I["调用者输入"] --> C["to_transition"]
    C --> T["EnvTransition"]
    T --> B["before_step_hooks"]
    B --> S["steps[i]"]
    S --> A["after_step_hooks"]
    A -->|还有步骤| B
    A -->|执行完毕| O["to_output"]
    O --> R["调用者输出"]
```

沿 [`__call__ → _forward`](../../../lerobot/src/lerobot/processor/pipeline.py#L323) 看，钩子得到从零开始的步骤号与当时的 transition。只有步骤的返回值会替换当前 transition。钩子拿到的是对象本身，若就地修改张量，后续步骤也会读到改动。

| 调用场景 | 输入怎样组织 | 输出怎样取得 |
|---|---|---|
| 策略预处理 | `batch_to_transition` 把扁平字典按键分组 | `transition_to_batch` 重新铺平 |
| 标准策略后处理 | `policy_action_to_transition` 要求动作是张量 | `transition_to_policy_action` 取动作张量 |
| 机器人动作 | `robot_action_observation_to_transition` 拆开 `(动作字典, 观测字典)`，使动作步骤也能读取当前关节位置 | `transition_to_robot_action` 取动作字典 |
| 已有完整 transition 的环境 | `identity_transition` 原样接入 | `identity_transition` 保留各个分量 |

可对照[默认机器人处理器](../../../lerobot/src/lerobot/processor/factory.py#L55)、[策略处理器对](../../../lerobot/src/lerobot/processor/factory.py#L163)和[强化学习环境组装](../../../lerobot/src/lerobot/rl/gym_manipulator.py#L533)。例如，机器人动作转换器[直接检查并取出字典](../../../lerobot/src/lerobot/processor/converters.py#L302)，关节命名和单位映射要在它之前完成。

### 扁平字典往返一次会留下什么

[`create_transition`](../../../lerobot/src/lerobot/processor/converters.py#L207) 建立八个分量。以下是[批次入口](../../../lerobot/src/lerobot/processor/converters.py#L381)对一个样本的实际分组；方括号里的数表示张量内容。

| 输入键和值 | transition 内的去向 |
|---|---|
| `observation.state = [12, 7]` | `observation` 字典，保留完整键名 |
| `action = [14, 3]` | `action`；非空时要求张量 |
| `task = "提起"`、`pad.time.action = [False]` | `complementary_data` |
| 缺省的 `next.reward`、`next.done`、`next.truncated`、`info` | `reward = 0.0`、`done = False`、`truncated = False`、`info = {}` |
| 缺省的 `prediction` | `prediction = None` |
| `camera0`、`sample_weight` | 这两个自定义顶层键没有匹配分组，入口即丢失 |

入口按 `observation.` 前缀选取观测，按 `pad.time.` 前缀和[固定名单](../../../lerobot/src/lerobot/processor/converters.py#L176)收集附加数据。即使步骤列表为空，[出口](../../../lerobot/src/lerobot/processor/converters.py#L437)也会先写 `action` 和四个默认字段，按需写 `prediction`，再依次合入附加数据、观测。若步骤制造了同名键，后合入的值覆盖先写的值。例中六个输入键经过空流水线得到八个输出键：留下四个，补入四个。只有观测的输入也会带出 `action=None`。

这解释了两种改动的不同后果。若数据集里的 `camera0` 要变成 `observation.images.front`，在[训练批次进入流水线之前](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L157)重命名才来得及。若新增的是随样本传播的监督信号，应核对拼批、入口附加字段和消费步骤三个位置。已有的消息、监督索引如何穿过这里，见 [[architecture/data/language|语言消息与模板]]。

## 用 ACT 追踪数值与状态

[ACT 工厂](../../../lerobot/src/lerobot/policies/act/processor_act.py#L50) 调用[默认工厂](../../../lerobot/src/lerobot/processor/factory.py#L189)。默认构造要求配置已经解析出 `device`、`input_features` 和 `output_features`。预处理的归一化步骤持有输入与输出特征，因而能同时处理观测和训练目标；后处理的反归一化步骤只需要输出特征。

假设 `observation.state` 均值为 `[10, 5]`、标准差为 `[2, 4]`，`action` 均值为 `[10, 5]`、标准差为 `[4, 2]`。沿用上例，按 [ACT 默认的 `MEAN_STD`](../../../lerobot/src/lerobot/policies/act/configuration_act.py#L88) 计算，忽略分母中 $10^{-8}$ 对显示末位的影响：

1. 第 0 步 `rename_observations` 的初始映射为空。第 1 步把两行一维向量分别加上批次轴，得到 `[1,2]`，任务变为 `["提起"]`。
2. 第 2 步迁移设备。第 3 步把批次中唯一一行的状态变成 `[1, 0.5]`，动作目标变成 `[1, -1]`。ACT 训练用的动作块还有时间轴，统计量仍沿末轴广播。
3. 推理时，若策略给这一行预测 `[0.5, -1]`，后处理先算 `[0.5×4+10, -1×2+5] = [12, 3]`，再移到 CPU。同步引擎随后去掉大小为 1 的批次轴。相关的数值边界见 [[algorithms/training/normalization|统计量和归一化]]。

训练循环在[取到批次后](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L854)把预处理结果送进模型计算损失。在线的 [`SyncInferenceEngine.get_action`](../../../lerobot/src/lerobot/inference/sync.py#L121) 则先准备观测、执行预处理，再调用 `select_action`。[`policy_output_to_transition`](../../../lerobot/src/lerobot/processor/converters.py#L359) 接受裸张量，也接受带 `prediction` 的策略输出。引擎抽出动作单独后处理，有额外预测时再把它与动作打包。若直接把整份策略输出交给标准后处理器，张量类型检查会在入口失败。

### 如何找到第一次偏差

先在输入转换之后观察键，再看步骤前后的形状、设备和两三个具体值，最后看输出转换。这三个位置能分别识别字段丢失、步骤改坏数值和出口选错类型。

- [`step_through`](../../../lerobot/src/lerobot/processor/pipeline.py#L357) 先产出入口转换结果，再逐步产出 transition。四个步骤对应五次产出，跳过钩子和 `to_output`。若偏差只在正式调用中发生，检查钩子及出口。[现有用例](../../../lerobot/tests/processor/test_pipeline.py#L351)专门区分了两条路径。
- [`process_observation` 与 `process_action`](../../../lerobot/src/lerobot/processor/pipeline.py#L1888) 用单个分量创建 transition，运行含钩子的整条 `_forward`，再取回该分量。若某一步同时依赖动作和关节观测，应从能传入两者的入口执行。
- [`transform_features`](../../../lerobot/src/lerobot/processor/pipeline.py#L1865) 深复制初始描述并逐步变换，适合在采集前推导列名和形状。实际张量另走 `__call__`，两者的对应关系见 [[architecture/core/features|特征、批次与补齐]]。

## 保存时拆成哪些文件

模型权重与处理器各有自己的状态。对一条流水线，[`get_config` 和 `state_dict`](../../../lerobot/src/lerobot/processor/pipeline.py#L465) 分别描述怎样创建步骤、哪些张量要恢复；[`_save_pretrained`](../../../lerobot/src/lerobot/processor/pipeline.py#L572) 还会收集步骤声明的外部文件。

| 内容 | 写入方式 | 恢复所需信息 |
|---|---|---|
| 名称、步骤顺序、构造参数 | JSON 的 `name` 和有序 `steps`；每步记录注册名或完整类路径，以及 `config` | 运行环境能解析这一步，参数与构造函数兼容 |
| 非空张量状态 | 每个有状态的步骤单独一份 `.safetensors`，JSON 用 `state_file` 指向它 | 文件名、步骤位置和步骤自己的张量键 |
| 附属文件或目录 | `save_artifacts` 返回配置键到相对路径的映射，同步写入 `config` 和 `artifacts` | 路径在保存位置存在；绝对路径或含 `..` 的路径被拒绝 |
| 转换函数、钩子、运行中的缓存和对象引用 | 由调用者、工厂或步骤在运行时建立 | 重新装配输入输出边界、跨步骤引用及运行期状态 |

例如，有统计量的默认 ACT 预处理器叫 `policy_preprocessor`，归一化排在第 3 步。按[文件命名规则](../../../lerobot/src/lerobot/processor/pipeline.py#L379)，`policy_preprocessor.json` 中相应的 `state_file` 是 `policy_preprocessor_step_3_normalizer_processor.safetensors`。内存中的一级状态键去掉扩展名，二级键形如 `observation.state.mean`。归一化步骤[从最后一个点拆开](../../../lerobot/src/lerobot/processor/normalize_processor.py#L227)，得到完整特征名与统计量名。若在归一化前插入一步，新保存的索引就会变成 4，配置和状态文件应一起更新。

## 恢复时谁决定最终参数

[`make_pre_post_processors`](../../../lerobot/src/lerobot/policies/factory.py#L196) 在新建时按策略类型查找 `make_{type}_pre_post_processors`。指定检查点后，优先尝试该策略的 `make_{type}_pre_post_processors_from_pretrained`，没有专用结果才走通用加载。因而修改新建工厂的顺序，旧检查点仍可能按原 JSON 运行。

通用加载分为四个有依赖关系的动作：

1. [`from_pretrained`](../../../lerobot/src/lerobot/processor/pipeline.py#L768) 定位本地目录中的指定 JSON、单个文件或 Hub 配置，校验格式。识别到需迁移的旧策略会报告 `ProcessorMigrationError`。声明的[附属路径](../../../lerobot/src/lerobot/processor/pipeline.py#L1105)在构造步骤之前解析。
2. [解析步骤](../../../lerobot/src/lerobot/processor/pipeline.py#L1214)时优先用 `registry_name`，要求对应模块已经注册该名；[重复注册](../../../lerobot/src/lerobot/processor/pipeline.py#L101)会失败。若条目用 `class`，按模块路径导入并检查 `ProcessorStep` 子类。动态导入 `lerobot` 之外的类须由调用者明确授权，即使配置来自本地文件。
3. [合并构造参数](../../../lerobot/src/lerobot/processor/pipeline.py#L1303)是顶层覆盖。注册条目按注册名匹配，类路径条目按类的短名匹配；同名步骤读取同一份覆盖。给 `rename_map` 传入一个新字典会替换整个映射。最终还有未匹配的覆盖键会报 `KeyError`。
4. [按步骤读取状态](../../../lerobot/src/lerobot/processor/pipeline.py#L1384)。本地缺文件直接报 `FileNotFoundError`，[对应测试](../../../lerobot/tests/processor/test_pipeline_from_pretrained_helpers.py#L165)约束了本地来源的行为。状态怎样与构造参数合并由步骤决定。例如显式传入非空统计量时，[归一化步骤保留传入值](../../../lerobot/src/lerobot/processor/normalize_processor.py#L220)，但加载器仍会读取声明的状态文件。

若配置已在内存中，[`from_config`](../../../lerobot/src/lerobot/processor/pipeline.py#L835) 可以先构造步骤，再通过 `load_state_dict` 载入张量。它保留原配置里的状态文件名，所以构造时状态暂为空的步骤也能收到张量。[测试里的具体例子](../../../lerobot/tests/processor/test_pipeline.py#L827)是初始空状态随后恢复到 `13`；下一例将 `scale` 覆盖为 `5`，张量值仍恢复到 `17`。[缺少或多出一级状态键](../../../lerobot/src/lerobot/processor/pipeline.py#L541)都会失败。

训练入口还决定用哪一份统计量和语言配方。[`lerobot_train` 的分支](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L641)在带配方且未续训时按当前配置重建处理器；普通策略微调可从保存的流水线加载，并用本次数据集的统计量覆盖。续训时保留检查点中的统计量，避免用原始向量替换策略已经补齐的统计量。相关文件的整体关系见 [[architecture/training/checkpoints|检查点与续训]]。

## 恢复之后还要接回运行状态

[通用成对加载器](../../../lerobot/src/lerobot/processor/factory.py#L209) 为两侧分别指定批次和动作转换器，随后把后处理器中尚未连接的 `AbsoluteActionsProcessorStep` 指回预处理器的 `RelativeActionsProcessorStep`。独立加载两个 JSON 时，默认转换器都面向批次，跨对象的引用也需要调用者补上。同步执行动作块还要由[部署入口](../../../lerobot/src/lerobot/rollout/context.py#L654)绑定策略队列，才能在整块执行期间保留同一参考状态。推导见 [[algorithms/training/actions|动作坐标和参考状态]]。

这种状态决定了并发边界。[观测步骤](../../../lerobot/src/lerobot/processor/pipeline.py#L2004)把当前 transition 存在实例上并浅复制字典；[流水线切片](../../../lerobot/src/lerobot/processor/pipeline.py#L1720)也会复用步骤对象。若循环 A 在预处理后暂停，循环 B 用同一个相对动作步骤写入另一台机器人的状态，A 的后处理就可能用错参考值。独立控制循环应分别构造处理器对，或把依赖同一状态的调用串行执行。切换回合时可参照[同步引擎的 `reset`](../../../lerobot/src/lerobot/inference/sync.py#L85)，同时清理策略和前后处理器；[流水线的 `reset`](../../../lerobot/src/lerobot/processor/pipeline.py#L1836)只会逐步调用各步骤自己的重置逻辑。
