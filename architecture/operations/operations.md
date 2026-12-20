# 作业与发布：实验记录、性能分析与产物追溯

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/operations/index|运维与案例卷]] · [[architecture/operations/telemetry|上一章：可观测性与遥测]] · [[architecture/operations/extensions|下一章：扩展点设计]]

远端训练由客户端提交训练配方与资源要求，作业平台管理运行状态，作业进程执行训练并记录实验指标。追溯一次部署决策时，需要将训练所用的数据和模型版本与部署端实际加载的权重和处理器对应起来。在 LeRobot 0.7.2 中，客户端从 `train()` 的远端分支调用 `submit_to_hf` 提交作业，训练结束后由作业进程按配置调用 `publish_trained_model` 发布产物（[lerobot_train.py#L540](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L540)）。

## 1. 实验记录与状态所有权

一次实验涉及训练配置、运行实例、输入版本和发布产物四类记录。作业 ID 标识平台上的一次运行，日志分组则将训练对象和数据来源相近的运行归在一起。同一组内的多次运行可以采用不同的学习率、代码版本和图像处理参数，因此比较实验时还需查阅各次运行保存的配置。

| 记录 | 状态维护方 | 关键内容 | 追溯用途 |
|---|---|---|---|
| 训练配置 | 提交客户端与训练进程 | 提交时的配方、作业端解析后保存的 `train_config.json` | 核对实际生效的训练参数与设备选择 |
| 运行实例 | 作业平台与 Trackio | 作业 ID、平台状态、日志分组与运行名 | 定位一次作业及其训练曲线 |
| 输入版本 | 数据集与模型仓库 | 数据集仓库、子目录、数据版本与初始模型版本 | 还原训练使用的样本与初始参数 |
| 发布产物 | 训练主进程写入，部署端按版本加载 | 模型仓库、分支、提交版本、权重或适配器、配置与处理器 | 确定推理时使用的参数及输入输出转换规则 |

## 2. 远端作业的提交与运行

本地训练在 `train()` 内校验配置并构造训练引擎。选择远端训练时，客户端在构造引擎之前转入提交分支，确认访问身份与数据集的可用性，再把训练配方暂存到 Hub。平台按指定的镜像、资源和超时限制启动作业进程，由该进程重新解析配方、选择设备并执行训练。下图给出一次新训练的调用顺序。

```mermaid
sequenceDiagram
  participant C as 客户端
  participant H as Hub
  participant J as 作业平台
  participant P as 作业进程
  C->>H: 确认身份与数据集元数据
  opt 只有本地数据
    C->>H: 上传为私有数据集
  end
  C->>H: 暂存训练配方
  C->>J: 提交镜像、命令、资源、超时与凭据
  J->>P: 启动作业
  P->>H: 下载配方与资产
  P->>P: 设备选择、训练和保存
  P->>H: 发布模型与处理器
  J-->>C: 日志或终态
```

### 2.1 数据可用性与训练配方

客户端选择的计算设备和本地数据目录只在本机有效。为使作业进程能够在远端重新选择设备并按仓库标识找到数据，客户端先检查 Hub 上的数据集元数据，再为新训练生成配置副本。代码执行许可和访问凭据分别通过作业命令与作业平台传入。

| 提交环节 | 处理规则 | 源码 |
|---|---|---|
| 数据集检查 | `ensure_dataset_available` 在远端仓库根目录或指定子目录查找 `meta/info.json`。若仅在本地找到该文件，客户端将数据集上传到私有仓库；两端均未找到时终止提交 | [dataset.py#L48](../../../lerobot/src/lerobot/jobs/dataset.py#L48) |
| 配方生成 | `build_remote_config_file` 深拷贝原配置，启用策略上传并填入目标仓库标识，清空 `policy.device` 与 `dataset.root`，移除 `job` 和已保存的授权字段 | [hf.py#L94](../../../lerobot/src/lerobot/jobs/hf.py#L94) |
| 命令与凭据 | `submit_to_hf` 校验训练配置，组装命令时分别恢复调用方对策略和评估环境的远端代码执行许可，通过作业 `secrets` 传入访问凭据 | [hf.py#L400](../../../lerobot/src/lerobot/jobs/hf.py#L400) |

> [!WARNING] 数据外传与本地修改
> 私有仓库限制上传后的访问范围。若数据仅保存在本机，提交作业前仍须确认是否允许外传。若远端指定路径已有 `meta/info.json`，检查函数会直接返回，不会逐帧比较两端的数据。因此，本地修改过的帧可能没有进入本次训练。

> [!NOTE] 训练镜像与远端配置限制
> 远端训练可用的配置项受镜像版本约束。为兼容已发布的训练镜像，配方生成器会有条件地省略取默认值的字段。例如，只有当 `policy.dtype` 的配置值与策略类的默认值均为 `None` 时，生成器才会省略这一字段。远端训练入口会拒绝奖励模型训练。由于作业结束后本地数据库会随临时环境一起销毁，启用 Trackio 时若配置为仅写本地数据库，客户端也会拒绝提交。

### 2.2 断点续训与标注作业

断点续训沿用数据集检查流程，由检查点来源决定后续写入的仓库。若检查点位于本地，客户端先将 `last` 等路径解析到实际的训练步目录，再将该目录上传到新的私有仓库；若检查点已在 Hub 上，则沿用来源仓库。两条路径都在作业命令中强制指定 `job.target=local`，防止作业进程读取旧配置后再次提交远端作业（[hf.py#L311](../../../lerobot/src/lerobot/jobs/hf.py#L311)）。

标注作业复用训练作业的数据集检查与运行跟踪逻辑，单独生成环境准备命令和标注命令。作业进程先按指定的代码版本准备运行环境，再从源仓库读取数据并执行标注。审阅结果时应同时核查原始数据来源、标注写入目标与所选代码版本（[annotate.py#L77](../../../lerobot/src/lerobot/jobs/annotate.py#L77)，详见 [[architecture/data/annotations|标注管线]]）。

### 2.3 日志跟踪与完成条件

作业提交后，客户端通过 `follow_job` 并行读取日志和查询平台状态。训练发布函数上传完毕后会在日志中输出带有目标仓库地址的 `Model pushed to` 消息。跟踪器匹配到这条消息即可提前返回；若未匹配，则依据平台终态判断作业是否成功（[hf.py#L220](../../../lerobot/src/lerobot/jobs/hf.py#L220)，[train_utils.py#L742](../../../lerobot/src/lerobot/common/train_utils.py#L742)）。

> [!NOTE] 客户端返回与平台终态
> 客户端已返回而平台仍显示运行时，先核查提交时是否选择分离，或跟踪期间是否中断了日志读取。主动分离后远端作业仍可继续运行。若客户端已匹配上传完成消息，平台可能仍在执行收尾工作。查询作业 ID 对应的平台状态可确认作业是否已结束。

## 3. 实验记录、帧级遥测与调用性能

### 3.1 实验分组与运行记录的恢复

Trackio 的 `cfg_to_group` 将策略或奖励模型类型、随机种子、数据集和可选的环境类型拼成组名。组内的单次运行另有运行名，首次创建时若未指定名称，记录器会生成名称并随检查点的 `train_config.json` 保存。续训时记录器按原名尝试接续曲线，旧检查点若缺少运行名，则可能新建一条记录（[trackio_utils.py#L51](../../../lerobot/src/lerobot/common/trackio_utils.py#L51)，[trackio_utils.py#L142](../../../lerobot/src/lerobot/common/trackio_utils.py#L142)）。

> [!NOTE] 本地记录回退与模型附件缺失
> 本地训练自动选择默认 Space 时会检查其可见性与冻结状态。若可见性不符、Space 已冻结或访问失败，记录器会发出警告并改用本地数据库。显式关闭远端记录时，记录器在初始化期间暂时隐藏 `TRACKIO_SPACE_ID` 和 `TRACKIO_SERVER_URL`，避免环境变量重新启用远端记录（[trackio_utils.py#L155](../../../lerobot/src/lerobot/common/trackio_utils.py#L155)）。
>
> Trackio 将检查点中的策略权重作为模型附件上传。附件上传失败时，记录器只写入警告，训练仍可继续。若实验页面缺少附件，应先查找对应训练步的正式检查点，再核查目标模型仓库中的发布文件（[trackio_utils.py#L184](../../../lerobot/src/lerobot/common/trackio_utils.py#L184)）。

### 3.2 帧级遥测中的动作表示

可视化入口按 `display_mode` 将观测和动作发送到 Rerun 或 Foxglove。若策略返回的 `policy_step` 中包含 `prediction`，可视化后端还会一并展示预测值。两种后端的连接方向不同：`ip` 在 Rerun 中指定可选的远端服务器地址，在 Foxglove 中指定本地服务的绑定地址（[visualization_utils.py#L33](../../../lerobot/src/lerobot/utils/visualization_utils.py#L33)）。

> [!NOTE] 夹爪位置偏差的定位
> 仅观察预测值时，后处理中的坐标转换与驱动中的机械限幅都发生在观测范围之外。可在同一时间基准上分别标注策略预测值、后处理值、驱动实际发送值和下一帧夹爪位置，按各阶段的坐标系与单位逐项比对，确定偏差首次出现的环节。

### 3.3 模型调用耗时与控制周期

模型性能基准复用同一批数据，完成预热后在每次调用前后同步设备，分别记录新动作推理与训练更新的耗时中位数、p95 和显存峰值。每次推理前都重置策略，避免直接从动作队列取值而低估网络计算成本。计时范围排除了数据下载、预处理与批次拷贝，便于在相同输入下定位模型性能回退（[benchmarks/README.md#L13](../../../lerobot/benchmarks/README.md#L13)）。

以串行控制为例，策略每 8 步执行一次耗时 80 ms 的网络计算，每步读取、转换与发送共需 9 ms。将推理耗时分摊到 8 步后，平均耗时为 19 ms/步；实际执行时，其中 7 步各需 9 ms，重新计算动作的那一步则需 89 ms。30 Hz 控制循环的单步预算约为 33.3 ms，因此即使平均吞吐量满足要求，控制循环仍可能每隔 8 步停顿一次。评估提前请求下一动作块的效果时，应比较队列中剩余动作可供执行的时长与推理尾延迟（详见 [[algorithms/control/scheduling|执行时序]]）。

## 4. 模型发布的提交顺序与版本一致性

分布式训练结束后，所有 rank 共同调用 `publish_trained_model`，以便在保存模型权重或适配器时收集各进程持有的参数分片。主进程负责向 Hub 上传文件。每个分支上的一次发布包含多次提交，具体内容由模型的保存方式和已配置的处理器决定（[train_utils.py#L694](../../../lerobot/src/lerobot/common/train_utils.py#L694)，[train_utils.py#L764](../../../lerobot/src/lerobot/common/train_utils.py#L764)，[模型卡模板](../../../lerobot/src/lerobot/templates/)）。

| 提交阶段 | 完整模型 | PEFT 适配器 |
|---|---|---|
| 模型 | 提交模型配置与权重 | 跳过完整基座权重的提交 |
| 处理器 | 依次提交已配置的前处理器和后处理器 | 与完整模型相同 |
| 模型卡与训练配置 | 按策略或奖励模型选择模板，提交模型卡与 `train_config.json` | 同次提交还包含适配器权重、适配器配置与策略配置 |

启用指数移动平均（EMA）时，发布函数先在平均参数上下文中将产物写入 `main` 分支。退出该上下文后，模型恢复为训练结束时的即时参数；分布式进程完成同步后，再将这套参数对应的产物写入 `live` 分支。比较评估结果时，应先核对两次评估各自加载的分支和提交版本。

> [!WARNING] 发布期间读取可变分支
> 模型文件可能先于配套的处理器对外可见。若部署服务在多次提交之间按分支名逐个下载文件，就可能将新权重与旧处理器组合使用。应在完整发布后记录目标分支的最终提交版本（`revision`），加载时按该版本读取配置、权重和处理器；使用 PEFT 时还须核对适配器所依赖的基座版本。

## 5. 版本核查与故障分层定位

复现实验时，应分别记录软件包版本、源码仓库提交与容器镜像标识。先核对训练使用的数据版本和部署端加载的产物版本，再比较同一帧的输入与动作表示。若模型调用耗时稳定而控制步超时，应核查动作队列的剩余长度与重新推理的时刻；若仅特定仿真任务的指标发生变化，则应核查任务配置与指标解析过程（详见 [[architecture/operations/journeys|跨模块追踪]]）。

| 核查范围 | 工作流职责与定位依据 | 入口 |
|---|---|---|
| 代码与文档 | 质量工作流与文档工具检查代码和文档的一致性 | [quality.yml](../../../lerobot/.github/workflows/quality.yml)、[文档工具](../../../lerobot/utils/) |
| 测试环境与依赖 | 快速测试按依赖组区分环境，完整测试与 Makefile 覆盖更多端到端场景，更新依赖后的测试用于发现依赖漂移 | [fast_tests.yml](../../../lerobot/.github/workflows/fast_tests.yml)、[full_tests.yml](../../../lerobot/.github/workflows/full_tests.yml)、[Makefile](../../../lerobot/Makefile)、[latest_deps_tests.yml](../../../lerobot/.github/workflows/latest_deps_tests.yml) |
| 仿真环境与任务表现 | 仿真基准分别处理任务矩阵、任务执行、指标解析与仿真一致性检查 | [仿真基准工具](../../../lerobot/scripts/ci/) |
| 模型计算 | 模型性能工作流运行固定批次基准，比较新动作推理与训练更新的耗时和显存峰值 | [model_profiling.yml](../../../lerobot/.github/workflows/model_profiling.yml) |
| 构建与发布 | 分别核查容器构建、镜像发布和软件包发布各自产生的文件与版本标识 | [容器构建](../../../lerobot/docker/)、[docker_publish.yml](../../../lerobot/.github/workflows/docker_publish.yml)、[release.yml](../../../lerobot/.github/workflows/release.yml) |
