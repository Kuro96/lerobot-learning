# 包依赖与装配：依赖声明、配置注册与按需加载

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/core/index|核心契约卷]] · [[architecture/core/system|上一章：系统边界]] · [[architecture/core/configuration|下一章：配置]]

LeRobot 的训练与控制脚本根据管线配置装配策略、处理器和硬件驱动。发行包声明的依赖决定安装成本，包初始化时执行的导入影响进程启动成本，推迟到构造或保存时加载的模块则影响相应功能的首次使用成本。LeRobot 0.7.2 在 `pyproject.toml` 中声明依赖，由 `lerobot.policies` 注册策略配置类型，再由策略工厂 `get_policy_class` 查找具体实现。

## 1. 发行依赖与命令入口

发行图描述基础安装与各个可选功能组（extra）分别依赖哪些包。LeRobot 将核心计算、图像处理、配置解析、模型共享和 Gymnasium 列为基础依赖，再按使用场景将其余依赖组合成功能组。因此，从读取策略配置到加载数据集、执行环境评估，每项操作所需的依赖集合各有不同（[pyproject.toml#L60](../../../lerobot/pyproject.toml#L60)，[pyproject.toml#L108](../../../lerobot/pyproject.toml#L108)）。

| 功能组 | 依赖组合 | 适用范围 |
|---|---|---|
| `training` | `dataset`、日志工具与训练引擎 | 读取训练数据、运行训练循环并记录指标 |
| `core_scripts` | `dataset`、`hardware` 与 `viz` | 录制、回放、校准与遥操作 |
| `evaluation` | 基础评估依赖 | 提供评估框架，具体环境与模型分别需要相应的附加依赖 |
| `lancedb-convert` | 在 `lancedb` 的读取依赖上增加转换工具 | 将数据集转换为 LanceDB 格式 |

根包 `lerobot` 导出版本号和 `available_extras` 映射。该映射以功能组名为键，列出部分功能组对应的命令，例如 `training` 对应 `lerobot-train`。完整的命令清单及各命令调用的脚本入口由发行配置中的 `project.scripts` 声明（[lerobot/__init__.py#L34](../../../lerobot/src/lerobot/__init__.py#L34)，[project.scripts#L402](../../../lerobot/pyproject.toml#L402)）。

> [!NOTE] Gymnasium 的依赖范围
> 除了 `envs`、`sim` 和 `env_server`，策略工厂与部分机器人实现也使用 Gymnasium 的环境接口。若将 Gymnasium 移入可选功能组，所有这些导入路径都必须处理缺包的情况，否则仅加载策略工厂也可能在启动阶段失败。

## 2. 从配置注册到权重保存

在未安装机械臂 SDK 的机器上，能否读取 ACT 配置，取决于读取 `ACTConfig` 的路径是否会触发该 SDK 的导入。导入图描述哪些模块会随策略包一同初始化，调用图则说明哪些依赖要等到构造策略、打开设备或保存权重时才会用到。若 SDK 只在打开设备时加载，读取配置就无需安装它。

| 阶段 | 负责装配的模块或对象 | 加载行为与状态归属 | 源码 |
|---|---|---|---|
| 导入策略包 | `lerobot.policies` | 导入各策略的配置类，填充 `PreTrainedConfig` 的类型注册表；同时加载公共工厂和部分公共实现，包括显式导入的 `GaussianActorPolicy` | [policies/__init__.py#L15](../../../lerobot/src/lerobot/policies/__init__.py#L15) |
| 构造策略 | `get_policy_class` | 按注册名查找配置类，再定位同一子包内的建模模块，例如由 `ACTConfig` 找到 `modeling_act` 中的 `ACTPolicy`。多数大型策略的建模模块到此时才加载 | [factory.py#L89](../../../lerobot/src/lerobot/policies/factory.py#L89) |
| 保存权重 | `PreTrainedPolicy._save_pretrained` | 在保存方法内导入分布式持久化工具。模型分片时，各 rank 共同参与状态汇总；配置与权重由主进程写入 | [pretrained.py#L181](../../../lerobot/src/lerobot/policies/pretrained.py#L181) |

下图沿脚本入口展开部分源码依赖，实线表示模块间的引用，虚线标出由具体调用触发的加载。图中省略了类型注解导入、模块重导出和插件导入。仅检查模块顶部的导入语句会漏掉策略构造与权重保存两条路径；还原一次运行轨迹时，还需结合所选配置、分支条件和方法调用时机。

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

## 3. 公共接口与可选依赖的隔离

### 3.1 基础类型与具体实现

机器人公共入口只提供抽象类型以及创建和控制设备的辅助函数。使用 SO 系列机器人时，调用方从具体子模块导入相应实现，电机驱动和运动学处理器的依赖也随之限定在设备侧。这样，读取通用机器人配置的代码可以复用 `RobotConfig`，而无需加载各型号的驱动（[robots/__init__.py#L17](../../../lerobot/src/lerobot/robots/__init__.py#L17)）。

配置包也按初始化所需的依赖划分接口。基础配置类型由 `lerobot.configs` 统一导出，`TrainPipelineConfig` 和 `EvalPipelineConfig` 则分别保留在训练与评估配置模块中。只有使用具体管线的入口才需要通过这两个模块加载环境与策略集合（[configs/__init__.py#L56](../../../lerobot/src/lerobot/configs/__init__.py#L56)）。

> [!WARNING] 重导出训练配置可能引入循环导入
> 若基础配置包直接重导出训练配置，初始化顺序可能变为“基础配置 → 训练配置 → 策略注册 → 具体策略配置 → 基础配置”。此时，具体策略配置所引用的基础类型可能尚未定义。增加公共导出项前，应沿这条路径核查每个被引用的名称在首次访问时是否已完成初始化。

### 3.2 通用工具与跨包协作

通用工具包 `utils` 通过公共入口限制默认导入范围，训练、控制和 Trackio 等需要多个子系统协作的逻辑则集中在 `common` 中。选择共享接口时，还需检查具体子模块引用了哪些类型，以及这些引用在模块初始化还是函数调用时生效（[utils/__init__.py#L15](../../../lerobot/src/lerobot/utils/__init__.py#L15)，[common/](../../../lerobot/src/lerobot/common/)）。

| 共享需求 | 接口与依赖边界 | 源码 |
|---|---|---|
| 传递数组规格 | `FeatureSpec` 描述名称、形状、数据类型、模态、分量名与语义。仅共享这些信息时，可直接使用该类型，避免引入模型依赖和完整训练配置 | [feature_spec.py#L23](../../../lerobot/src/lerobot/utils/feature_spec.py#L23) |
| 转换特征定义 | `utils.feature_utils` 在模块初始化时从配置包导入 `FeatureType` 与 `PolicyFeature` | [feature_utils.py#L29](../../../lerobot/src/lerobot/utils/feature_utils.py#L29) |
| 构造样本加权器 | `utils.sample_weighting` 在构造 RA-BC 加权器时才从奖励模块导入 `RABCWeights` | [sample_weighting.py#L148](../../../lerobot/src/lerobot/utils/sample_weighting.py#L148) |

### 3.3 依赖探测与后端初始化

可选依赖的探测先按导入名查找模块，再按发行包名读取版本元数据。例如，`python-can` 是发行包名，代码中的导入名为 `can`。首次使用相关功能时，`require_package` 按导入名缓存检查结果，未指定导入名时则使用发行包名；若缺少依赖，异常信息会给出应安装的功能组（[import_utils.py#L43](../../../lerobot/src/lerobot/utils/import_utils.py#L43)，[import_utils.py#L117](../../../lerobot/src/lerobot/utils/import_utils.py#L117)）。

> [!NOTE] 依赖检查结果的有效期
> 模块初始化时设置的可用性标志和 `require_package` 首次检查后写入的缓存都由当前进程持有。在长期运行的进程中安装或移除包，既有标志和缓存仍可能反映变更前的环境。排查安装结果与运行时报错不一致的问题时，可在新进程中重新检查。

> [!WARNING] 默认视频解码器的回退条件
> 即使能找到 `torchcodec` 模块，本机的 FFmpeg 库仍可能加载失败。默认后端选择函数会尝试导入 `torchcodec._core` 并检查 FFmpeg 可用性；找不到 `torchcodec`，或检查时出现 `ImportError`、`OSError`、`RuntimeError`，均会回退到 PyAV。显式指定后端时不经过这条默认选择路径（[import_utils.py#L91](../../../lerobot/src/lerobot/utils/import_utils.py#L91)）。

## 4. 跨包引用的统计口径与误差

在源码版本 `7b8becc36` 中，`src/lerobot` 下的 29 个一级 Python 子目录共有 710 个 `.py` 文件，包括生成代码和随仓库提供的模型实现。`templates/` 为资源目录，根层的 3 个 Python 文件另计。按一级目录汇总跨包引用，可以找出需要进一步核查的装配边界。

统计时，逐个扫描 `.py` 文件，只提取从第 1 列开始的 `from lerobot.X` 或 `import lerobot.X` 语句。以文件所在的一级目录为来源、`X` 为目标，去除同目录引用后，按来源和目标组成的有序对去重。计入 `lerobot_types` 后，共有 141 个有向组合。

| 来源 | 去重后的目标数 | 引用范围与解释 |
|---|---:|---|
| `scripts` | 22 | 多个脚本入口的引用并集，反映各条管线合计需要装配的子系统范围 |
| `rl` | 14 | 连接传感器与环境，同时涉及模型、数据、传输和训练 |
| `rollout` | 13 | 协调执行、接管、标注、记录和远端推理 |
| `datasets` | 6 | 包括 `processor`、`streaming`、`transforms` |
| `policies` | 6 | 未计入按需导入和子包相对导入，目标数无法用于估算模型体积 |
| `sim`、`transport` | 各 1 | 在此口径下均只指向 `utils`，实际依赖还需逐个检查所引用的子模块 |

> [!NOTE] 文本统计中的漏计与误计
> 按行首匹配会漏掉 `from lerobot import ...`、缩进的导入语句和动态导入，也可能误计文档字符串中的示例。即使匹配到实际导入语句，同一目录中的不同入口也可能有各自独立的调用路径，仍需从具体入口追踪该语句的执行条件。
>
> 例如，归一化迁移脚本引用了策略工厂，而 `processor` 的公共入口并未导入该脚本。若把整个 `processor` 目录合并为一个运行节点，就会把迁移时才用到的引用计入常规处理流程，高估处理器对策略工厂的反向依赖（[migrate_policy_normalization.py#L62](../../../lerobot/src/lerobot/processor/migrate_policy_normalization.py#L62)，[processor/__init__.py#L17](../../../lerobot/src/lerobot/processor/__init__.py#L17)）。

## 5. 相机 SDK 的接入与故障排查

接入新相机时，应先定义稳定的相机配置与输出帧语义，再将 SDK 的初始化放在具体驱动中。沿注册、构造、执行和保存四个阶段排查时，既要检查公共配置的导入范围和缺包时的报错位置，也要追踪设备打开失败时的资源释放路径，并核对帧语义在传输与持久化过程中是否一致（详见 [[architecture/operations/extensions|扩展接口]]）。

| 核查场景 | 排查步骤 | 责任边界 |
|---|---|---|
| 选择其他相机 | 从公共配置入口追踪导入路径，检查注册新相机配置时是否一并加载了新 SDK | 包的公共接口 |
| 选择新相机但缺少 SDK | 定位首次检查依赖的函数，核查报错给出的安装方式与该驱动所需的功能组是否一致 | 包的可选依赖 |
| 打开设备失败 | 沿失败路径逐项核查已打开的其他设备和资源，确认由哪个对象负责释放 | [[architecture/hardware/devices\|设备生命周期]] |
| 记录或远端传输相机帧 | 将驱动输出的分辨率、颜色通道顺序和深度单位逐项与记录元数据、远端规格比对 | [[architecture/core/contracts\|数据契约]] |
