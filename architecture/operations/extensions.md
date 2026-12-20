# 扩展点设计：把变化放到能解释它的地方

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/operations/journeys|下一章：跨模块案例]]

考虑四个需求：为现有手臂换相机、为同一个相机改名字、为策略加入过去两帧、把推理结果送给远端执行器。它们都会改变传到模型的内容，扩展位置却分别是设备、字段映射、策略及数据采样、推理协议。选错位置会让下一个消费者重复做相同转换。

## 发现、注册、构造、恢复

**发现。** [register_third_party_plugins](../../../lerobot/src/lerobot/utils/import_utils.py#L251) 遍历已安装发行包的元数据名，识别 `lerobot_robot_`、`lerobot_camera_`、`lerobot_teleoperator_`、`lerobot_policy_`、`lerobot_env_`、`lerobot_strategy_` 六种前缀。实现拿这个名字直接导入。排查时同时核对发行元数据中的名字、实际可导入的名字和脚本是否调用发现函数。自动发现路径记录导入异常后还会继续，真正报“未知类型”的地方可能离原始错误很远。

**显式加载。** 装饰器识别带 `discover_packages_path` 的参数。[load_plugin](../../../lerobot/src/lerobot/configs/parser.py#L201) 导入包，再枚举包路径下的一层模块。如果出错，[包装器](../../../lerobot/src/lerobot/configs/parser.py#L440) 会附上参数名。包初始化本身就会执行代码。已安装扩展的导入与加载模型文件时的 `trust_remote_code` 是两条独立路径。

**注册。** 一个配置类注册到哪个基类，决定哪类工厂能查到它。处理步骤另用 [ProcessorStepRegistry](../../../lerobot/src/lerobot/processor/pipeline.py#L87)，重复名字立即失败。注册键会随产物保存，改名需要为旧检查点设计兼容路径。

**构造与恢复。** 这里的设计分成几类：

| 扩展对象 | 构造规则 | 关键位置 |
|---|---|---|
| 策略 | 注册配置类推导同级模块与类名 | [get_policy_class](../../../lerobot/src/lerobot/policies/factory.py#L64) |
| 奖励模型 | 遍历同级模块中的子类，匹配 `config_class` 对象身份 | [get_reward_model_class](../../../lerobot/src/lerobot/rewards/factory.py#L66) |
| 机器人、遥操作、相机 | 内置选择分支与按配置名查找设备的约定 | [机器人](../../../lerobot/src/lerobot/robots/utils.py#L28)、[遥操](../../../lerobot/src/lerobot/teleoperators/utils.py#L36)、[相机](../../../lerobot/src/lerobot/cameras/utils.py#L25) |
| 运行策略 | 五种内置策略，其他类型回退到设备类查找机制 | [create_strategy](../../../lerobot/src/lerobot/rollout/strategies/factory.py#L34) |
| 环境 | 配置声明 `sim_settings()`，工厂处理套件、任务和批次 | [make_env](../../../lerobot/src/lerobot/envs/factory.py#L103) |
| RL 算法 | 配置走注册表，算法类仍显式分派到 SAC | [get_algorithm_class](../../../lerobot/src/lerobot/rl/algorithms/factory.py#L46) |

策略查找会区分[同级模块不存在与模块内缺少依赖](../../../lerobot/src/lerobot/policies/factory.py#L477)。设备工厂则依次尝试配置自身的模块、父包、父包下按类名小写的模块和去掉 `config_` 的模块；遇到 `ImportError` 继续寻找，见[候选生成](../../../lerobot/src/lerobot/utils/import_utils.py#L209)。后者若最终失败，可回到候选模块检查导入时的第一处依赖异常。

## 案例 A：增加腕部相机

先描述变化的语义。把原来的 `hand` 改成同一视角的 `wrist`，是键名映射问题。把固定顶视相机换成会随手爪运动的相机，改变的是条件分布。前者可在训练与推理使用一致映射，后者还需要训练数据覆盖新视角。

1. 在驱动侧定义图像的颜色、单位、尺寸和时间来源。若实际输出深度图，保留量纲。
2. 在 [[architecture/core/features|特征层]] 核对驱动公开的名字能否推导为期望的数据集键。确认改名没有覆盖已有同名视角。
3. 在 [[architecture/core/processors|处理器]] 追踪改名、缩放、通道布局与统计量。若步骤改变输出形状，同步更新 `transform_features`。
4. 在 [[architecture/runtime/inference|推理]] 检查模型是否按固定顺序拼图、重复编码、为缺失相机补空帧，或要求精确相机集合。
5. 若服务端明确接受多种输入尺寸，把例外写在策略的 `validate_chunk_input_features`。传输层仍需固定当前会话协商出的尺寸。

容易遗漏的检查是**视觉交换**：准备一帧腕部能看到指尖、顶视能看到整张桌子的输入，在进入视觉编码器前按视角查看它们。两个张量的形状、均值与分布都可能很接近，仍可通过指尖位置发现交换。

## 案例 B：增加带历史的动作头

假设新模型每步消费 `[-2,-1,0]` 的观测，预测 `[0,1,...,7]` 的动作。先决定历史由谁建立。离线时，[配置的 delta 属性](../../../lerobot/src/lerobot/configs/policies.py#L115) 提供偏移，数据集按回合补齐；在线时需由策略或专用运行器维护历史。两边应共同定义开局缺少两帧时的行为。

接着区分“模型看到历史”和“每次网络调用都收到完整历史”。如果历史只在 `select_action` 中维护，服务端越过它直接调用 `predict_action_chunk` 就会丢失准备步骤。[默认块推理契约](../../../lerobot/src/lerobot/policies/pretrained.py#L442) 主动拒绝这类配置。要支持远端执行，必须提供能按控制节拍维护历史的运行方式，且把状态限制到对应会话。

最后检查保存与加载。新建时可用当前数据的统计量，恢复时必须读回已保存的步骤状态。若仅在初始化函数中插入自定义处理，旧检查点的加载路径仍可能绕过它。比较 [[architecture/core/policies|处理器来源]] 中的新建与恢复工厂。

## 案例 C：自定义步骤怎样跨机器存活

一个处理步骤至少有三种信息：构造参数、运行后积累的持久状态、仅在当前回合有效的临时状态。前两者需要可重建，最后一类应有明确重置点。例如，归一化均值随模型保存，刚观测到的关节位置只属于当前会话。

[步骤解析器](../../../lerobot/src/lerobot/processor/pipeline.py#L1214) 优先查注册名。若记录的是类路径，它检查标识符结构、是否为内部模块或已获外部代码许可，并验证解析结果是 `ProcessorStep` 子类。随后 [实例化逻辑](../../../lerobot/src/lerobot/processor/pipeline.py#L1307) 检查合并后的配置能否使用自定义代码。把第三方步骤放进 checkpoint 时，需要能在目标环境导入其实现，且由调用方决定权限。相关场景见[跨进程加载用例](../../../lerobot/tests/processor/test_pipeline_from_pretrained_helpers.py#L492)。

## 扩展评审的落点

评审时让改动给出两条具体轨迹：一条从空配置构造对象，另一条从保存产物重建对象。逐一比较名字、输入顺序、单位、缺测规则、持久状态和新回合初始状态。对于可作用于物理设备的变化，还需明确哪一层拥有最后的发送权，以及失败后谁能关闭资源。将这些决定放回 [[architecture/core/system|系统边界]]，就能看到哪些改动跨过了原有职责。
