# 第一册 · LeRobot 架构书

[[../index|书架]] · [[overview|入门]] · [[algorithms/index|算法书]] · [[architecture/operations/atlas|源码地图]]

读架构时，先选一次控制决策。沿执行方向查输入从哪里来，沿反方向查训练时哪条监督塑造了它。两条路径相交的地方通常有重要契约：特征名字、列顺序、时间戳、相对参考点、参数版本和可执行权限。

## 第一篇　系统如何装配

01　[[architecture/core/system|系统边界]]　示范、训练、部署与再采集的循环；每个环节交付哪些状态。  
02　[[architecture/core/packages|包依赖与装配]]　发行依赖、导入和真正调用分别发生在何时。  
03　[[architecture/core/configuration|配置如何变成实验]]　命令行覆盖、检查点来源、注册表和信任边界。  
04　[[architecture/core/contracts|一帧的五种表示]]　同一动作从硬件字典、磁盘、批次、过渡数据到协议数组的变化。  
05　[[architecture/core/features|特征契约]]　推导轴、关节名、采样偏移与时间掩码。  
06　[[architecture/core/processors|处理器流水线]]　跨步骤共享的状态、参数覆盖和序列化恢复。  
07　[[architecture/core/policies|策略工厂]]　从配置类定位策略，实现装配、加载权重并判断部署能力。

## 第二篇　示范如何成为可用的数据

08　[[architecture/hardware/devices|电机和相机]]　校准、总线反馈、相机线程与深度读取。  
09　[[architecture/hardware/embodiment|机器人与遥操作器]]　单臂、双臂、移动底盘、人形机器人和组合输入。  
10　[[architecture/hardware/recording|采集与回放]]　从手柄请求到驱动实际接受的命令，回合在哪里提交。  
11　[[architecture/data/storage|数据集 v3 存储]]　行、回合、视频、分片、统计量与中断恢复。  
12　[[architecture/data/reading|多模态时间窗]]　从表格索引定位相机帧，识别越界填充、批读和 Lance 路径。  
13　[[architecture/data/streaming|流式训练]]　按字节读取、视频索引、轨迹缓存、并发与可重现顺序。  
14　[[architecture/data/mixtures|合并、划分与配方]]　全局身份如何重排，配方概率在哪些候选中生效。  
15　[[architecture/data/annotations|语言与阶段标注]]　同一条示范里持续文本、单次事件和任务阶段分别写到哪里。  
16　[[architecture/data/language|消息、模板与监督]]　从标注时刻追踪到实际参与语言损失的词元。

## 第三篇　更新权重需要维护哪些状态

17　[[architecture/training/training|一次训练步]]　预处理、加权、梯度累积、验证、保存和环境评估的调用顺序。  
18　[[architecture/training/distributed|数据并行与 FSDP2]]　并行维度、参数所有权、同步和通信边界。  
19　[[architecture/training/checkpoints|检查点与恢复]]　推理权重、优化状态、随机状态和下一个样本如何重建。  
20　[[architecture/training/rewards|奖励与离线评分]]　可训练模型、推理评分和样本权重之间的接口。  
21　[[architecture/training/reinforcement|在线强化学习]]　采集端、训练端、经验回放和权重下发如何独立推进。

## 第四篇　决策怎样进入仿真和真机

22　[[architecture/runtime/simulation|仿真环境]]　套件、任务、向量环境、环境服务与仿真机器人。  
23　[[architecture/runtime/evaluation|仿真评测]]　重置、步进、回合终止、录制和多任务成绩。  
24　[[architecture/runtime/rollout|机器人部署]]　设备装配、五类运行策略、人工接管与退出。  
25　[[architecture/runtime/inference|推理引擎]]　同步和异步模式、动作队列、暂停、重置与语言查询。  
26　[[architecture/runtime/remote|远端策略]]　服务发现、独占会话、动作块与超时回收。  
27　[[architecture/runtime/transport|传输协议]]　请求关联、背压、资源释放与不同服务的通信约束。

## 第五篇　如何定位、改造和维护

28　[[architecture/operations/telemetry|从图表追到执行器]]　实时时钟、有效反馈、状态确认、预测框和回放时间。  
29　[[architecture/operations/operations|作业、性能与发布]]　从一次作业追到日志、权重仓库、处理器与发布版本。  
30　[[architecture/operations/extensions|扩展点设计]]　增加相机、带历史的动作头或自定义处理步骤时要修改哪些边界。  
31　[[architecture/operations/journeys|四个跨模块案例]]　限幅与标签、样本加权、相对动作漂移、仿真夹爪反转。  
32　[[architecture/operations/atlas|源码地图]]　按目录、入口和注册名反查专题。

## 按状态所有权查找

| 想回答的问题 | 建立状态 | 消费或恢复 | 算法侧的解释 |
|---|---|---|---|
| 关节目标为何与读数不同 | [[architecture/hardware/embodiment\|机体]] | [[architecture/hardware/recording\|记录]] | [[algorithms/control/control\|控制约束]] |
| 时间窗为什么重复最后一帧 | [[architecture/data/reading\|读取器]] | [[architecture/training/training\|训练器]] | [[algorithms/foundations/objectives\|归约]] |
| 换检查点后动作为何失真 | [[architecture/core/processors\|处理器状态]] | [[architecture/training/checkpoints\|加载]] | [[algorithms/training/normalization\|尺度]] |
| 谁还能拒绝旧动作 | [[architecture/runtime/inference\|引擎]] | [[architecture/runtime/rollout\|控制线程]] | [[algorithms/control/rtc\|续写约束]] |
| 评测数字从哪里来 | [[architecture/runtime/simulation\|环境]] | [[architecture/runtime/evaluation\|聚合]] | [[algorithms/evaluation/metrics\|统计解释]] |

下一册从 [[algorithms/appendix/timeline|范式演进]] 开始。已经熟悉代码时，可以直接带着一个 `type` 到 [[architecture/operations/atlas|策略注册表]] 查找算法。
