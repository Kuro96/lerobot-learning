# 第三卷 · 数据集存储、读取与标注

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/hardware/index|上一卷：硬件抽象与数据采集]] · [[architecture/training/index|下一卷：训练、分布式、奖励与强化学习]]

本卷聚焦示范数据从落盘到进入训练批次的完整数据层架构，涵盖 LeRobotDataset v3 的表/媒体混合存储、多模态时间窗对齐、按字节范围的流式训练、多数据集合并与划分，以及语言指令与任务阶段的标注渲染链路。

## 章节目录

1. [[architecture/data/storage|数据集 v3 存储]]　表格分片、多回合视频合并、元数据统计量增量维护与中断写入恢复。
2. [[architecture/data/reading|多模态时间窗读取]]　从全局帧索引定位视频时间戳、边界钳制与补齐掩码、批量读取与 Lance 路径。
3. [[architecture/data/streaming|流式训练读取]]　按字节范围拉取、视频关键帧索引、驻留回合缓存（`ExactCoveragePool`）、并发预取与可复现顺序。
4. [[architecture/data/mixtures|合并、划分与配方]]　跨数据集合并后的全局索引重排、按任务留出验证划分与多组件消息配方概率。
5. [[architecture/data/annotations|语言与阶段标注]]　持续子任务文本、瞬时事件标注与 SARM 阶段区间各自的数据结构与回合对齐规则。
6. [[architecture/data/language|消息、模板与监督]]　从时间标注渲染多轮对话消息、模板占位展开到最终参与语言交叉熵损失的有效 token 掩码。

数据批次进入优化循环后的分布式同步、检查点恢复与奖励/强化学习架构，见 [[architecture/training/index|第四卷]]。
