# 第九卷 · 实验设计与评测

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/control/index|上一卷：推理调度与真机控制]] · [[algorithms/appendix/index|附录：演进时间线]]

对比不同机器人策略时，离线损失下降并不等价于闭环成功率提升，小样本上的百分点差异也未必具有统计显著性。本卷将实验设计与统计评测整合在一起，给出从控制变量、配对初态到显著性检验与失败复盘的可复现流程。

## 章节目录

1. [[algorithms/evaluation/research|可控策略比较与实验设计]]　固定评价对象、确定独立试验单位、单因素因果隔离、可复算轨迹日志与首次偏离定位。
2. [[algorithms/evaluation/metrics|评测指标与统计检验]]　从 `lerobot-eval` 逐步记录复算回合奖励与成功率、识别结束掩码边界、构造 Wilson 置信区间，以及独立样本的 Fisher 精确检验与配对初态检验。

若对比结果显示胜率提升但实验条件同步发生了变化，应先回到 [[algorithms/evaluation/research|第 1 章]] 核查任务权重、随机种子、回合预算与评估权重（实时权重 vs EMA 权重），再结合 [[architecture/runtime/evaluation|仿真评测架构]] 复查录制与进程边界。
