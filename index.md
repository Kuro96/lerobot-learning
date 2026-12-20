# LeRobot 学习书架

一条抓取指令，从相机看到杯子，到电机收到目标，中间经过哪些表示？训练时的动作标签对应哪一层？如果换成另一种策略，哪些条件还必须保持一致？

两本书从同一条路径出发。**架构书**追踪数据、状态与控制权。**算法书**推导学习目标、预测表示和闭环执行。两书使用同一份 LeRobot 源码，可以在任意章节切换视角。

## 从哪里开始

- **[[overview|入门：从机器人数据到真机部署]]**　用八节建立第一张全局图，认识数据、策略、训练与执行。
- **[[architecture/index|第一册 · LeRobot 架构书]]**　六卷 32 章。从系统边界与核心契约出发，读到硬件采集、数据存储、训练分布、仿真部署、故障定位与源码地图。
- **[[algorithms/index|第二册 · LeRobot 算法书]]**　九卷与附录共 56 章。从算法底座读到模仿学习、视觉语言动作模型、世界模型、强化学习、奖励建模、训练优化、真机控制与实验评测。
- **[[architecture/operations/atlas|按名字查实现]]**　29 个一级 Python 子目录、23 个命令入口、31 个策略注册名、4 个奖励模型。
- **[[algorithms/appendix/timeline|按时间查演进]]**　并排阅读研究问题的演进和 LeRobot 的接入、重构与修正。

## 选一个问题，沿两本书交叉阅读

### 01　第一次读机器人学习代码

[[architecture/core/system|系统边界]] → [[architecture/core/contracts|一帧的五种表示]] → [[algorithms/imitation/act|ACT 的一百个查询]] → [[architecture/training/training|一次训练更新]] → [[architecture/runtime/rollout|一次部署]]。

读完后尝试画出同一关节在磁盘上、模型里和总线上的数值。再标出相机读取、策略生成和驱动发送分别发生在哪一刻。

### 02　模型在回放里正常，真机会抓空

[[architecture/operations/journeys|从抓取失败回查]] → [[architecture/hardware/recording|标签来源]] → [[algorithms/training/actions|相对动作的锚点]] → [[algorithms/control/scheduling|排队与插值]] → [[architecture/operations/telemetry|新鲜反馈]]。

先核对发生偏差的第一帧。把请求、接受的目标和实际读数分开，再判断问题属于数据、模型还是控制。

### 03　研究模型为什么从动作块走到视频预测

[[algorithms/appendix/timeline|时间线]] → [[algorithms/foundations/representations|一条轨迹的五种表示]] → [[algorithms/vla/index|图文与动作如何交互]] → [[algorithms/world/index|预测未来的用途]] → [[algorithms/index|哪些计算可以省略]]。

对每种模型画两张图：训练时梯度能到达哪些参数，部署时动作依赖哪些计算。两张图之间的差别往往解释了模型的运行成本。

### 04　准备接入一台机器人或一个新模型

[[architecture/operations/extensions|扩展设计]] → [[architecture/core/features|命名和维度]] → [[architecture/core/processors|变换与保存]] → [[architecture/core/policies|策略工厂]] → [[algorithms/training/adaptation|微调参数]] → [[architecture/runtime/remote|服务协商]]。

### 05　要把一次改进写成可复核的实验

[[architecture/data/mixtures|数据划分]] → [[algorithms/training/sampling|每帧出现的概率]] → [[algorithms/foundations/objectives|损失分母]] → [[algorithms/evaluation/research|设计对照]] → [[algorithms/evaluation/metrics|复算成功率]] → [[architecture/training/checkpoints|恢复实验]]。

## 使用这组笔记

用 Obsidian 打开 `lerobot-learning/` 整个目录，从本页进入。章节顶部提供书架、所属目录与顺读入口；文中的横向链接连接相同问题的其他解法。按文件名查找时，`algorithms/vla/lingbot_vla2` 与 `algorithms/world/lingbot_va` 分别指 LingBot-VLA 2.0 和 LingBot-VA。

源码基线为 [LeRobot 0.7.2 · 7b8becc3678ce997f3ed942d2f46db538642b266](https://github.com/huggingface/lerobot/tree/7b8becc3678ce997f3ed942d2f46db538642b266)，阅读日期为 2026-12-19。论文与技术报告用来解释研究动机，当前行为按该版本的实现分支说明。章节中的手算例子和建议实验都与论文报告的结果分开。

普通 Markdown 源码链接按下列同级布局书写。`#L数字` 对应该版本的源码行号。若阅读器限制访问库外文件，可在编辑器里打开同级 `lerobot/`，按链接中的路径和行号定位。单独复制笔记时，两书之间的链接仍在同一个库内。

```text
共同父目录/
├── lerobot/                 源码仓库
└── lerobot-learning/        在这里打开笔记库
    ├── index.md             书架
    ├── overview.md          入门
    ├── architecture/        架构书
    └── algorithms/          算法书与七个分卷
```
