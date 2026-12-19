# 用最后一个词估计进度：TOPReward
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/reward/index|奖励卷]] · [[algorithms/reward/robometer|下一章：RoboMeter]]

给视觉语言模型看一段“把积木放入盒子”的视频，在提示末尾写好肯定答案 `True`。即使两段视频都会让模型回答同一个词，模型给这个词的概率也可能相差很大。TOPReward 读取这个差值背后的连续信号。LeRobot 提供两层结果：每段视频的对数概率，以及沿同一回合归一化的进度曲线。

## 从语言模型的预测位置推到奖励

[Chen 等，TOPReward](https://arxiv.org/abs/2602.19313)把视频前缀放入任务完成判断题；[作者项目页](https://topreward.github.io/webpage/)同时讨论进度、成功检测与 TOP-AWR。设视频前缀 $V_{0:t}$、任务 $g$ 与提示组成上下文 $c_t$，肯定答案的目标 token 为 $u$。给定词表上的 logits $z$，

$$
s_t=\log P_\theta(u\mid c_t)=z_u-\log\sum_{v\in\mathcal V}e^{z_v}
=-\operatorname{CE}(z,u).
$$

分母包含整个词表。假设 `True`、`False` 和其他词分别得到 0.2、0.1、0.7 的概率，则实际 $s_t=\log 0.2\approx-1.609$。只在两个答案间重归一化会得到 $2/3$，已经换了度量。通过对数计算可把 0.01 到 0.02 与 0.2 到 0.4 的提升都表示成 $\log 2$。

[编码器](../../../lerobot/src/lerobot/rewards/topreward/processor_topreward.py#L239)左侧填充，让各样本的目标都在位置 $L-1$。`labels` 形状 `[B,L]`，除最后一个位置复制 `input_ids` 外，其余为 `-100`。因果模型在 $L-2$ 的输出预测 $L-1$，所以 [`compute_log_probability`](../../../lerobot/src/lerobot/rewards/topreward/modeling_topreward.py#L133) 只保留最后两个位置的 logits `[B,2,词表大小]`，取 `[:, -2, :]` 转浮点，与 `labels[:, -1]` 做逐样本负交叉熵，返回 `[B]`。取最后一行 logits 会变成预测答案之后的词。

这里的标签是提示自身的末 token。整个计算既不需要人标成功帧，也不更新奖励模型。若改模板使答案变成多个 token，实现只计算最后一个在其余部分已给定时的条件概率；完整短语的对数似然应沿短语逐项相加。

## 输入、提示与时间信息

[配置](../../../lerobot/src/lerobot/rewards/topreward/configuration_topreward.py#L95)默认 `image_key=observation.images.top`、`task_key=task`、`vlm_name=Qwen/Qwen3-VL-8B-Instruct`，`fps=2.0`。输入既可为 `[B,C,H,W]` 单帧，也可为 `[B,T,C,H,W]` 视频。四维张量的第一维按批处理，单条多帧序列应显式保留 `B=1`。

1. [视频转换](../../../lerobot/src/lerobot/rewards/topreward/processor_topreward.py#L70)识别通道在末维的输入；浮点数统一乘 255、裁剪并转 `uint8`。已经在 0 到 255 的浮点视频会大面积饱和。普通预处理默认只保留末 16 帧。
2. 任务来自 `complementary_data`，可以广播单条文本。任务与 `default_task` 同时缺失时抛错。改 `task_key` 需检查[批转换器保留的字段](../../../lerobot/src/lerobot/processor/converters.py#L176)：任意顶层字符串键可能在转换时丢失。
3. 短于一个时间 patch 的片段会[复制末帧及其索引](../../../lerobot/src/lerobot/rewards/topreward/processor_topreward.py#L181)。元数据保留原帧数及配置给定的 fps。`do_sample_frames=False`，所以把 `fps` 写成 2 并不会把 30 Hz 的视频按秒抽成两张。
4. [默认提示](../../../lerobot/src/lerobot/rewards/topreward/configuration_topreward.py#L41)以 `The answer is: True` 收尾。`add_chat_template=False` 时，代码仍先给视频和前导文本套模板、去掉结束部分，再拼含指令的后缀；开启后则把问题放在用户轮，接生成提示，再追加 `True`。前一条路径若在末尾加句号，目标可能变成标点。配置只检查 `{instruction}` 占位符；建议直接核对最终 token。两个分支见[提示拼装](../../../lerobot/src/lerobot/rewards/topreward/processor_topreward.py#L203)。

处理结果在 `observation.topreward.*` 下传递 `input_ids`、`attention_mask`、`pixel_values_videos`、`video_grid_thw`、`mm_token_type_ids`、`labels`。[处理管线](../../../lerobot/src/lerobot/rewards/topreward/processor_topreward.py#L296)随后搬到配置的设备。`max_input_length` 默认 32768，针对编码后总长度，超出即报错。

## 一个分数怎样铺到整条轨迹

设回合有 $N$ 帧，给定 `num_samples=M`。若 $M$ 为空或至少为 $N$，就计算所有前缀；否则在 $[1,N]$ 等距取 $M$ 个长度，调用 `round()` 后去重。**前缀长度 $l$ 对应局部帧号 $l-1$。** 默认 $M=15$，配置要求非空时至少为 2。评分器从首帧读任务并复用，适合整条轨迹共享指令的记录。

```text
读取所选回合的全部图像，按局部帧号排列
生成前缀长度集合 L
对每个 l ∈ L：
    编码从帧 0 到帧 l−1 的完整视频和同一条任务指令
    s[l] ← 最后一个目标 token 的对数概率
若只有一个前缀，或所有分数相同：所有采样点进度置 1
否则：p[l] ← (s[l] − min(s)) / (max(s) − min(s))
在长度 1…N 上线性插值，写到局部帧 0…N−1
```

[长度与归一化](../../../lerobot/src/lerobot/rewards/topreward/scoring_topreward.py#L37)、[整回合计算](../../../lerobot/src/lerobot/rewards/topreward/scoring_topreward.py#L88)和[插值器](../../../lerobot/src/lerobot/rewards/scoring.py#L103)分属三个函数。以 $N=7,M=3$ 为例：

| 前缀长度 | 末帧号 | 假设的对数概率 | 归一化值 |
|---:|---:|---:|---:|
| 1 | 0 | −5 | 0 |
| 4 | 3 | −1 | 1 |
| 7 | 6 | −3 | 0.5 |

得到 `topreward.progress` 约为 `[0, 0.333, 0.667, 1, 0.833, 0.667, 0.5]`。中间峰值可以对应掉落前的一次接近成功；末帧进度没有被强制设为 1。首段两个插值点共享斜率，因此在这段上算相邻差值，无法定位究竟哪一步起作用。

有三个容易误读的边界：

- 全程低分的失败回合也能产生峰值 1；所有前缀同分时整条曲线都是 1。若要比较跨回合成功率，保留原始 $s_t$ 并在留出集上校准。作者用末几个采样点的似然做成功检测，本地[标准输出](../../../lerobot/src/lerobot/rewards/topreward/configuration_topreward.py#L29)只持久化归一化曲线。
- 每个 $s_t$ 只使用前缀，离线 $p_t$ 使用整回合极值，插值还会用到后一个采样点。增加未来画面可能改动历史进度。在线判断应先确定一种当时就能得到的尺度。
- [标准评分器工厂](../../../lerobot/src/lerobot/rewards/topreward/scoring_topreward.py#L124)把 `max_frames` 改为 `None`，逐前缀独立推理，忽略 `batch_size`。若每帧都评，重复提交的原视频帧数为 $N(N+1)/2$；减少 $M$ 能降低总工作量，但最后一次仍含全部 $N$ 帧。长前缀越过 token 上限时，应检查原始视频长度和分辨率。可对照[完整前缀的边界案例](../../../lerobot/tests/rewards/scoring/test_topreward.py#L141)。

## 选择模型与下游接口

[模型实现](../../../lerobot/src/lerobot/rewards/topreward/modeling_topreward.py#L103)实例化 Qwen3-VL，保存时[仅写配置](../../../lerobot/src/lerobot/rewards/topreward/modeling_topreward.py#L151)，实际权重由 `vlm_name` 标识。论文比较了多种视频模型，换成另一个系列还需对应的编码和取 logits 实现。本地继承[仅推理的基类前向](../../../lerobot/src/lerobot/rewards/pretrained.py#L185)，没有 TOP-AWR 训练分支。

当任务可以用一句话说明、又缺少阶段标签时，前缀似然可作第一条比较曲线。盖子“扣紧”和“放在上面”若在相机里难以区分，词概率也可能只反映外观。要同时检查进度与成功，可看 [[algorithms/reward/robometer|RoboMeter]]；要把曲线转成动作块的训练贡献，先看 [[algorithms/reward/weighting|RA-BC 对列名、时间跨度和尺度的要求]]，再对照 [[architecture/rewards|离线打分与存储]]。
