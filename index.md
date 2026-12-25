# LeRobot 学习书架

本笔记库基于同一份 LeRobot 0.7.2 源码，从系统架构与算法原理两条互补视角组织为两册读物与一篇入门导论。**架构书**追踪数据契约、状态所有权、进程边界与执行控制权；**算法书**推导训练目标、动作表示、生成机制与闭环决策。两册之间通过横向链接互通，读者可在任意章节按需切换视角。

## 全库入口

- **[[overview|入门导论：从机器人数据到真机部署]]**　以八节篇幅建立整体认知，通过 ACT 串联数据集、处理器、策略、训练与部署主线。
- **[[architecture/index|第一册 · LeRobot 架构书]]**　六卷 32 章。覆盖系统边界与核心契约、硬件抽象与采集、数据集存储与标注、训练与分布式、仿真与部署运行时，以及可观测性、运维、扩展与源码地图。
- **[[algorithms/index|第二册 · LeRobot 算法书]]**　九卷与附录共 56 章。覆盖算法底座、模仿学习、视觉语言动作模型（VLA）、世界模型与视频动作模型、强化学习与潜空间规划、奖励建模、数据优化与微调、推理调度与真机控制，以及实验设计与评测。
- **[[architecture/operations/atlas|按源码与注册名查实现]]**　全仓库 29 个一级 Python 子目录、23 个命令入口、31 个策略注册名与 4 个奖励模型的权威索引。
- **[[algorithms/appendix/timeline|按时间线查范式演进]]**　并排对照 2011—2026 年研究进展与 LeRobot 仓库的接入、重构与修正历史。

## 扩展笔记（独立于正式书册）

以下内容收录在 `notes/` 目录，属于独立成篇的专题导读与论文精读笔记，与上述两册系统专著分列管理：

- **[[notes/index|学习笔记与专题导读（总目录）]]**　按具体认知视角与阶段性问题自由增补的延伸阅读入口。
- **[[notes/cv-to-embodied|CV 工程师的具身智能算法入门路径]]**　从视觉与序列建模直觉切入具身智能的两阶段范式与四站精读路径。
- **[[notes/from-diffusion-policy-to-conrft|从动作块到 VLA 强化微调：沿四篇论文读 LeRobot]]**　沿 Diffusion Policy、ACT、HIL-SERL 与 ConRFT 四篇论文追踪闭环控制时序与离策略梯度流向。

## 跨书专题阅读路线

### 1. 初次阅读机器人学习框架代码

[[overview|入门导论]] → [[architecture/core/system|系统边界]] → [[architecture/core/contracts|一帧数据的五种表示]] → [[algorithms/imitation/act|ACT]] → [[architecture/training/training|训练循环]] → [[architecture/runtime/rollout|机器人部署]]。

建议在阅读过程中追踪同一关节在磁盘存储、模型张量与电机总线三个位置的数值变换，并标出相机读帧、策略前向与指令下发各自发生的时刻。

### 2. 排查“离线回放正常、真机闭环失效”

[[architecture/operations/journeys|跨模块故障追踪]] → [[architecture/hardware/recording|采集与回放]] → [[algorithms/training/actions|动作参考系]] → [[algorithms/control/scheduling|动作调度]] → [[architecture/operations/telemetry|可观测性与遥测]]。

优先定位出现偏差的第一帧，将遥操请求目标、驱动实际发送目标与下一周期传感回读分离，再判定问题归属数据层、模型层还是控制层。

### 3. 梳理从动作块到 VLA 与世界模型的演进

[[algorithms/appendix/timeline|演进时间线]] → [[algorithms/foundations/representations|动作轨迹的五种表示]] → [[algorithms/vla/index|视觉语言动作模型卷]] → [[algorithms/world/index|世界模型卷]] → [[algorithms/index|范式总览与对照]]。

分析具体模型时，建议分别画出训练期梯度传播图与部署期前向依赖图，两者的差异直接解释模型的训练信号来源与推理计算成本。

### 4. 接入新机器人本体或新策略模型

[[architecture/operations/extensions|扩展点设计]] → [[architecture/core/features|特征契约]] → [[architecture/core/processors|处理器流水线]] → [[architecture/core/policies|策略工厂]] → [[algorithms/training/adaptation|冻结与适配]] → [[architecture/runtime/remote|远端策略服务]]。

### 5. 设计可复现的消融与统计对照实验

[[architecture/data/mixtures|合并、划分与配方]] → [[algorithms/training/sampling|采样概率与梯度]] → [[algorithms/foundations/objectives|训练目标与损失归约]] → [[algorithms/evaluation/research|可控策略比较]] → [[algorithms/evaluation/metrics|评测指标与统计检验]] → [[architecture/training/checkpoints|检查点与恢复]]。

## 使用说明与源码基线

用 Obsidian 打开整个 `lerobot-learning/` 目录并从本页开始阅读。每章顶部提供书架、所属分卷与顺读导航，正文内的横向链接用于在同一问题下切换架构或算法视角。按文件名检索时，`algorithms/vla/lingbot_vla2` 与 `algorithms/world/lingbot_va` 分别对应 LingBot-VLA 2.0 与 LingBot-VA。

本笔记库的源码基线为 [LeRobot 0.7.2 · 7b8becc3678ce997f3ed942d2f46db538642b266](https://github.com/huggingface/lerobot/tree/7b8becc3678ce997f3ed942d2f46db538642b266)（核验日期：2026-12-19）。文中引用论文与技术报告以说明研究动机，所有具体接口行为以该版本源码实现为准，构造的数值示例与建议消融实验均与原论文报告结果明确区分。

文中相对路径源码链接（含 `#L行号`）按以下同级目录结构书写。若所用阅读器限制访问库外路径，可在编辑器中并排打开同级 `lerobot/` 目录按路径与行号跳转；单独迁移 `lerobot-learning/` 时，两册内部的全部 wikilink 仍保持有效。

```text
共同父目录/
├── lerobot/                 源码仓库（LeRobot 0.7.2）
└── lerobot-learning/        Obsidian 笔记库根目录
    ├── index.md             书架与阅读路线
    ├── overview.md          入门导论
    ├── architecture/        第一册：架构书（六卷 32 章）
    ├── algorithms/          第二册：算法书（九卷与附录共 56 章）
    └── notes/               扩展笔记（独立于两册专著的专题与论文精读）
```
