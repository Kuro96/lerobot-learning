# 包依赖与装配：为什么加载一个配置会触及其他子系统

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/core/configuration|下一章：配置]]

假设要在没有机械臂 SDK 的机器上读取 ACT 的配置。改动前应先检查三个位置：发行包声明了哪些基础依赖，导入包时执行了哪些语句，真正构造对象时还会触发哪些导入。它们分别决定安装成本、启动成本和首次使用成本。

## 三张不同的图

**发行图。** [pyproject.toml](../../../lerobot/pyproject.toml#L60) 将核心计算、图像处理、配置、模型共享和 Gymnasium 放在基础依赖中。源码注释点名了 `envs`、`sim`、`env_server`、策略工厂和部分机器人对环境接口的依赖。要把该依赖移到可选组，所有这些路径都要处理缺包的情形。

**导入图。** [根包](../../../lerobot/src/lerobot/__init__.py#L34) 导出版本与 `available_extras`。该映射只列部分功能；完整命令由 [project.scripts](../../../lerobot/pyproject.toml#L402) 声明。导入 `lerobot.policies` 则会执行 [配置类导入](../../../lerobot/src/lerobot/policies/__init__.py#L15)，填充注册表，并加载公共工厂与部分公共实现。`GaussianActorPolicy` 就在显式导入之列。多数大型策略的建模文件在选定类型后才导入。

**调用图。** [工厂](../../../lerobot/src/lerobot/policies/factory.py#L89) 由配置类反推出建模模块。保存权重时，[基类在方法内导入分布式工具](../../../lerobot/src/lerobot/policies/pretrained.py#L181)。这两个动作分别发生在创建和持久化阶段。仅靠包头的 import 图会漏掉它们。

```mermaid
flowchart TD
  CLI[脚本入口] --> CT[具体管线配置]
  CT --> C[基础配置类型]
  CLI --> F[策略工厂]
  F --> E[环境特征转换]
  F --> P[处理器]
  F --> C
  F -. 按所选配置动态加载 .-> M[策略实现]
  M --> K[公共模型基类]
  K -. 保存时 .-> D[分布式持久化]
  P --> T[过渡数据类型]
  C --> U[基础工具]
```

箭头表示部分源码依赖。图中省略了类型注解导入、模块重导出和插件导入。以一份运行轨迹判断哪些模块会真正执行时，还要检查条件和调用时机。

## 量化耦合，同时识别误报

在 `7b8becc36` 中，`src/lerobot` 的 29 个一级 Python 子目录共有 710 个 `.py` 文件，含生成代码与随仓库提供的模型实现。`templates/` 是资源目录，根层的三个 Python 文件另计。以下是一次可复核的**文本统计**：在每个 `.py` 文件中，取从第 1 列开始的 `from lerobot.X` 或 `import lerobot.X`，按来源一级目录和目标 `X` 去重，去掉同目录引用。计入 `lerobot_types`，共 141 个有向组合。

| 来源 | 该口径下的目标数 | 如何解读 |
|---|---:|---|
| `scripts` | 22 | 多个入口的并集，代表装配面很宽 |
| `rl` | 14 | 既接传感器与环境，又涉及模型、数据、传输和训练 |
| `rollout` | 13 | 需要同时协调执行、接管、标注、记录和远端推理 |
| `datasets` | 6 | 包括 `processor`、`streaming`、`transforms` |
| `policies` | 6 | 不含按需导入和子包相对导入，不能据此估算模型体积 |
| `sim`、`transport` | 各 1 | 在这个口径下都指向 `utils`；还需看具体子模块 |

这组数值适合找出值得复查的边界。它会漏掉 `from lerobot import ...`、缩进语句和动态导入，也可能抄到文档字符串内的例子。例如 [迁移脚本](../../../lerobot/src/lerobot/processor/migrate_policy_normalization.py#L62) 引用策略工厂，而正常的 [processor 包入口](../../../lerobot/src/lerobot/processor/__init__.py#L17) 没有导入迁移脚本。把整个 `processor` 目录当成单个运行节点，会高估反向依赖。

## 四种隔离手段

### 1. 将轻量接口和具体实现分开

[robots 的公共入口](../../../lerobot/src/lerobot/robots/__init__.py#L17) 只提供抽象类型与创建、控制辅助函数。导入具体的 SO 系列实现才需要考虑具体电机和运动学处理器。[configs 的公共入口](../../../lerobot/src/lerobot/configs/__init__.py#L56) 刻意把 `TrainPipelineConfig`、`EvalPipelineConfig` 留在各自模块，避免基础配置加载整个环境与策略集合。

如果将训练配置直接重导出，风险路径是：基础配置 → 训练配置 → 策略注册 → 策略具体配置 → 尚未完成初始化的基础配置。判断是否应该重导出一个名字，要看初始化过程能否闭合。

### 2. 让依赖沿使用场景组合

[功能组](../../../lerobot/pyproject.toml#L108) 中 `training` 带入 `dataset`、日志和训练引擎依赖；`core_scripts` 组合 `dataset`、`hardware` 和 `viz`。`evaluation` 只提供基础评估能力，具体环境和模型各有附加依赖。`lancedb-convert` 在读取相关依赖之上增加转换工具。这解释了为何“能看配置”“能读数据”“能做一次评估”依赖集合不同。

### 3. 把探测和真实初始化分开

[import_utils.py](../../../lerobot/src/lerobot/utils/import_utils.py#L43) 先查导入名称，再查发行包元数据；两个名字可能不同，如 `python-can` 与 `can`。`require_package` [按名称缓存检查结果](../../../lerobot/src/lerobot/utils/import_utils.py#L117)，首次需要功能时给出对应 extra。长期进程中安装或移除包后，旧的模块标志与缓存仍属于原进程。

视频是一个反例：能发现模块与能加载本机解码库之间还有一道边界。[默认解码器选择](../../../lerobot/src/lerobot/utils/import_utils.py#L91) 尝试访问实际核心模块及 FFmpeg 可用性，遇到指定错误才退回 PyAV。这个默认选择与用户显式指定后端是两条路径。

### 4. 分离跨包协作和通用工具

[utils 入口](../../../lerobot/src/lerobot/utils/__init__.py#L15) 控制默认导入范围；[common](../../../lerobot/src/lerobot/common/) 放置训练、控制、Trackio 等跨包逻辑。目录名只能给出设计倾向。`utils.feature_utils` [导入配置类型](../../../lerobot/src/lerobot/utils/feature_utils.py#L29)，`utils.sample_weighting` [在运行时访问奖励模块](../../../lerobot/src/lerobot/utils/sample_weighting.py#L148)。若代码只需共享无模型依赖的数组规格，[FeatureSpec](../../../lerobot/src/lerobot/utils/feature_spec.py#L23) 比完整训练配置更合适。

## 一个可迁移的评审例子

要加入一个新相机 SDK，先给出稳定的相机配置与帧语义，再把 SDK 初始化放到驱动边界。检查四条路径：

1. 使用其他相机时，导入公共配置是否也加载了该 SDK？
2. 选择此相机且缺少依赖时，哪个函数给出可操作的安装信息？
3. 设备打开失败时，已经打开的其他资源由谁释放？
4. 输出分辨率、颜色顺序、深度单位怎样进入记录元数据和远端规格？

前两条属于包边界，后两条分别属于 [[architecture/hardware/devices|设备生命周期]] 和 [[architecture/core/contracts|数据契约]]。这也是 [[architecture/operations/extensions|扩展接口]] 中区分注册、构造、执行和保存的原因。
