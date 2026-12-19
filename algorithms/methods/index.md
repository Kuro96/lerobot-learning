# 第七卷 · 数据、优化与控制方法

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/reward/index|上一卷：奖励]] · [[algorithms/foundations/index|回到基础]]

策略之外还有一组会改变实验结论的算法。例如，时间窗决定每条动作出现几次，归一化决定误差的单位，插值决定哪一刻真正发送目标。沿一条轨迹从采样走到评测，可以看到这些选择如何叠加。

## 一　确定模型能看到哪些信息

1. [[algorithms/methods/sampling|采样概率与梯度]]　滑动窗口、重复覆盖、轨迹池、重采样与权重的关系。
2. [[algorithms/methods/normalization|统计量与归一化]]　在线统计、分位数、跨回合合并、反变换和训练增强。
3. [[algorithms/methods/imaging|视觉输入的数值语义]]　深度编码、像素网格、仿射变换、噪声与无放回选择。
4. [[algorithms/methods/teachers|视觉蒸馏]]　从 RGB 构造伪深度、消去焦距参数、提取 RGB-D 与因果视频特征。
5. [[algorithms/methods/actions|动作参考系]]　绝对目标、相对同一锚点、逐步差分和执行队列。

## 二　确定哪些参数实际改变

6. [[algorithms/methods/optimization|优化与精度]]　学习率分组、梯度缩放、随机舍入、残差补偿与 EMA。
7. [[algorithms/methods/adaptation|冻结与适配]]　全量微调、LoRA、专用动作头、适配器和基座版本。
8. [[algorithms/methods/numerics|融合算子与路由]]　用 Praxis 的卷积折叠、广播梯度与专家选择解释数值差异。

## 三　把预测变成物理动作

9. [[algorithms/methods/kinematics|位姿、旋转与逆运动学]]　从遥操参考系、旋转表示到单臂与双臂求解。
10. [[algorithms/methods/control|真机控制]]　限幅、力矩、轮速映射、全身控制器和交接。
11. [[algorithms/methods/rtc|实时动作分块]]　引导式生成、训练时的动作前缀和离散续写。
12. [[algorithms/methods/scheduling|动作调度]]　延迟估计、队列合并、重设锚点和插值时钟。
13. [[algorithms/methods/planning|分层控制]]　高层语言规划、子任务历史与异步指令生效条件。

## 四　解释实验结果

14. [[algorithms/methods/metrics|评测指标]]　复算奖励和成功率，识别结束掩码、任务聚合和抽样不确定性。

## 从异常回查实现

- **动作幅度对，方向错。**　对照 [[architecture/features|关节列顺序]] 与 [[architecture/journeys|仿真夹爪案例]]。
- **训练比预期快或慢。**　分开核对 [[architecture/streaming|数据等待]]、[[architecture/training|微批与更新]]、[[architecture/distributed|通信开销]]。
- **推理均值够快，实际控制偶尔停顿。**　沿 [[architecture/inference|引擎]] → [[architecture/remote|远端请求]] → [[architecture/telemetry|发送与反馈时间]] 找到停顿位置。
- **新模型胜率上涨，但实验条件也变化了。**　回到 [[algorithms/foundations/research|配对实验设计]]，确认场景、任务权重、种子与回合预算。
