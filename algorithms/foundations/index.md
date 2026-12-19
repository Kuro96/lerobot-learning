# 第一卷 · 基础与范式演进

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/imitation/index|下一卷：模仿学习]]

第一遍阅读从同一条示范出发，分别改变标签表示、损失和生成过程。第二遍带着一个具体模型回来，核对它的时间方向、输入可见性和归约方式。

## 七章顺读

1. [[algorithms/foundations/timeline|两条时间线]]　从 2011 年 DAgger 到视频动作模型。将研究发表和仓库接入时间分开，查找一次接口变化的工程原因。
2. [[algorithms/foundations/objectives|训练究竟在平均什么]]　从条件均值、条件中位数推到有效元素、逐样本归约和重要性加权。
3. [[algorithms/foundations/representations|一条抓取轨迹的五种表示]]　同一段腕关节和夹爪运动，分别看绝对量、差分、码本、频谱和流式解码。
4. [[algorithms/foundations/flow|流匹配的两种时间方向]]　用同一对端点手算训练目标、速度与 Euler 更新。
5. [[algorithms/foundations/attention|多模态注意力]]　从五个位置的可见性矩阵，推到位置编码、双专家、缓存与条件归一化。
6. [[algorithms/foundations/comparisons|范式对照]]　用条件、监督、部署计算和反馈时机比较模型；分辨梯度隔离和前向依赖。
7. [[algorithms/foundations/research|一次可解释的策略比较]]　安排受扰起点、配对初始状态和可复算的指标，分离恢复能力与抵达概率。

## 三个可以手算的问题

- 两个样本各有 8 个与 2 个有效元素，误差为 1 与 9。为什么两条合法归约分别得到 2.6 与 5？再沿 [[architecture/training|训练器]] 查看哪条调用选中了哪个分母。
- 一个动作专家以 $t=1$ 表示噪声。另一模型以 $t=0$ 表示噪声。若共用相同 Euler 循环，哪些量需要同时变换？对读 [[algorithms/vla/pi0|π0]] 和 [[algorithms/vla/evo1|Evo-1]]。
- 一个未来视频分支可以接收动作梯度，但部署时可以移除；另一个分支切断动作梯度，部署时仍须运行。沿 [[algorithms/world/fastwam|Fast-WAM]] 与 [[algorithms/world/lawam|LaWAM]] 画出具体信息路径。

进入 [[algorithms/imitation/index|模仿学习卷]] 时，先固定示范，再改变动作预测方法。
