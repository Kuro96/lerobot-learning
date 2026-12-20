# 作业、可观测性与发布：怎样追到真正用于部署的产物

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/operations/extensions|下一章：扩展点设计]]

一次实验至少有四种身份：训练配置、运行实例、数据与模型的版本、最后对外发布的产物。作业 ID 能回答哪次运行，日志分组能回答哪些实验归在一起。要复原一次决策，还需要知道消费了哪份模型、哪份处理器以及哪个数据版本。

## 1. 远端训练怎样改变实验

本地分支在 `train()` 内校验配置并构造训练引擎。远端分支[提前交给 `submit_to_hf`](../../../lerobot/src/lerobot/scripts/lerobot_train.py#L540)。这意味着作业端会重新解析一份配方。跟踪一次新训练：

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

- **数据会离开本机。** [ensure_dataset_available](../../../lerobot/src/lerobot/jobs/dataset.py#L48) 先检查远端 `meta/info.json`，可带子目录。若远端缺失而本地有该文件，便执行私有上传。私有可见性与数据是否允许外传是两个独立决定。若远端已存在同名元数据，函数提前返回；它不会逐帧比较本地修改。
- **配置有意发生变化。** [build_remote_config_file](../../../lerobot/src/lerobot/jobs/hf.py#L94) 深拷贝原配置，启用策略上传，填入目标仓库，清空客户端设备和本地数据根，移除 `job` 和保存的授权字段。为兼容已发布的训练镜像，它还有条件地去掉默认字段。选定镜像版本会影响可用选项。
- **远端能力有明确条件。** [submit_to_hf](../../../lerobot/src/lerobot/jobs/hf.py#L400) 拒绝奖励模型训练。开启 Trackio 后只写临时本地数据库也会被拒绝。策略和环境的代码许可分别在组装作业命令时恢复，凭据通过作业 secrets 传入。
- **续训路径有独立规则。** [远端恢复](../../../lerobot/src/lerobot/jobs/hf.py#L311) 对本地路径先解析真实步目录，再上传到新的私有仓库；已有仓库则沿用来源。作业端强制 `job.target=local`，防止加载旧配置后再次提交远端作业。

标注作业复用数据可达性与作业跟踪逻辑，但独立生成[准备命令和标注命令](../../../lerobot/src/lerobot/jobs/annotate.py#L77)。审阅标注结果时要同时看原始数据来源、写入目标与所选代码版本，见 [[architecture/data/annotations|标注管线]]。

### 进度与完成条件

客户端可以分离。中断日志跟踪时，平台仍可能继续运行。[作业跟踪器](../../../lerobot/src/lerobot/jobs/hf.py#L220) 接受提前完成标记；训练发布函数会输出[对应的仓库地址](../../../lerobot/src/lerobot/common/train_utils.py#L742)。如果标记没有匹配，客户端退回平台状态判断。排查“页面还在运行，客户端已经返回”时，先区分主动分离、已看到上传标记、平台真正结束三种情形。

## 2. 实验记录、在线遥测与性能分析

### 实验级：给曲线一个可恢复的身份

[cfg_to_group](../../../lerobot/src/lerobot/common/trackio_utils.py#L51) 把策略或奖励模型类型、种子、数据集和可选环境拼成分组。同一组里可以有不同学习率、版本和图像处理参数。运行名则[首次生成并随配置持久化](../../../lerobot/src/lerobot/common/trackio_utils.py#L142)。恢复时有原名可尝试接续；旧检查点若缺名字，可能得到新的记录。把组名作为唯一实验 ID 会混淆重复运行。

本地自动选择默认 Space 时，代码检查可见性和是否冻结，部分错误会使记录退回本地。[显式关闭远端记录](../../../lerobot/src/lerobot/common/trackio_utils.py#L155) 还会暂时隐藏会触发远端的环境变量。上传日志系统中的模型附件另有[失败后记警告的分支](../../../lerobot/src/lerobot/common/trackio_utils.py#L184)，附件缺失时先检查正式 checkpoint 和模型仓库。

### 帧级：观察哪个坐标系中的动作

[可视化入口](../../../lerobot/src/lerobot/utils/visualization_utils.py#L33) 分发到 Rerun 与 Foxglove。相同的 `ip` 在前者表示可选远端地址，在后者表示本地服务的绑定地址。`policy_step` 中的 `prediction` 可以与观测和动作一起展示。对于夹爪错位，建议在同一个时间基准上分别标注预测值、后处理值、驱动实际发送值和下一帧位置。若只看到预测值，就无法定位机械限制发生的位置。

### 调用级：为什么模型很快，控制却很慢

[benchmarks 的设计](../../../lerobot/benchmarks/README.md#L13) 固定批次、预热、同步设备，量化新动作推理和训练更新的中位数、p95 与显存峰值。推理前重置策略，避免动作队列命中掩盖网络调用成本。基准排除了数据下载、预处理和拷贝。它适合找模型本身的回归。

假设一次网络计算要 80 ms，每 8 步重算，读取、转换和发送每步共 9 ms。串行情况下，摊销成本约为 19 ms/步，但重算那一步约 89 ms，超过 30 Hz 的 33.3 ms 预算。平均吞吐足够仍可能出现间歇停顿。要判断提前请求能否解决，需对照 [[algorithms/control/scheduling|执行时序]] 中的剩余动作与尾延迟。

## 3. 一次发布包含多个提交

[publish_trained_model](../../../lerobot/src/lerobot/common/train_utils.py#L694) 在所有 rank 上调用，涉及分片收集的工作需要共同参与。真正上传由主进程承担。[具体装配](../../../lerobot/src/lerobot/common/train_utils.py#L764) 按顺序处理模型、前处理器、后处理器、模型卡和训练配置。PEFT 路径以适配器及策略配置代替完整基础权重。模型卡分别使用[策略和奖励模型模板](../../../lerobot/src/lerobot/templates/)。

这带来一个一致性窗口：模型文件可能先于相配的处理器可见。若另一个服务在发布过程中不断读取可变分支，可能拿到不同阶段的文件。建议在完整发布之后记录最终 revision，加载时对齐配置、权重、处理器和适配器基座。启用 EMA 时，发布函数先在平均参数上下文中写 `main`，再把即时参数写到 `live`。评估差异时先核对分支。

## 4. 仓库如何把故障分层

- [质量工作流](../../../lerobot/.github/workflows/quality.yml) 与 [文档工具](../../../lerobot/utils/) 关注代码和文档的一致性。
- [快速测试](../../../lerobot/.github/workflows/fast_tests.yml) 以依赖组区分环境；[完整测试](../../../lerobot/.github/workflows/full_tests.yml) 和 [Makefile](../../../lerobot/Makefile) 承担更多端到端场景。[更新依赖的工作流](../../../lerobot/.github/workflows/latest_deps_tests.yml) 用于发现依赖漂移。
- [仿真基准工具](../../../lerobot/scripts/ci/) 把任务矩阵、执行、指标解析与仿真一致性分开。它回答环境与任务表现问题。[模型性能工作流](../../../lerobot/.github/workflows/model_profiling.yml) 则运行固定批次基准。
- [容器构建](../../../lerobot/docker/)、[镜像发布](../../../lerobot/.github/workflows/docker_publish.yml) 与 [包发布](../../../lerobot/.github/workflows/release.yml) 有各自的产物。复现实验时，包版本、仓库提交和镜像标识需要分别记录。

把这些信号串起来：**先确认产物身份，再确定差异发生在输入、计算、调度还是环境。** 对应的复核案例见 [[architecture/operations/journeys|跨模块追踪]]。
