# 动作调度：延迟估计、队列合并、重锚与插值
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/training/index|方法卷]] · [[algorithms/control/planning|下一章：分层控制]]

一张照片拍下时，控制器已提交 12 个动作。工作线程开始预测时，游标到了 13；结果回来时，游标到了 15。新块应从第几行开始？在 LeRobot 中，答案可能是第 0、2 或 3 行。区别来自一件具体的事：**用哪一刻的动作进度解释新块的起点**。

本章从机器人一侧读 [ChunkRuntime](../../../lerobot/src/lerobot/inference/execution.py#L143)。本地异步推理和远端推理共同使用它；模型怎样根据旧动作生成新块，见 [[algorithms/control/rtc|实时动作分块]]。同步策略在 `select_action` 内部维护的播放队列另见 [[architecture/inference|推理引擎]]。

## 游标记录哪一个时刻

策略频率为 $f$，动作间隔 $\Delta=1/f$。若插值倍率为 $N$，电机周期约为 $\Delta/N$。系统在三个时刻记录进度：

| 时刻 | 记录 | 用途 |
|---|---|---|
| 采集观测 $t_o$ | 本地采集时刻、任务版本；`aligned` 还记游标 $C_o$ 和执行代次 | 计算来源年龄；把新轨迹第 0 行对齐观测 |
| 预约推理 $t_s$ | 当前队列快照、游标 $C_s$、预计延迟、请求 ID、代次 | 固定本次条件前缀和周转计时起点 |
| 接收结果 $t_r$ | 当前游标 $C_r$、当前任务版本和本地时刻 | 校验迟到结果、选择后缀、决定是否替换 |

[队列的 `get_with_provenance`](../../../lerobot/src/lerobot/policies/rtc/action_queue.py#L107) 在锁内取出一个目标，把 `last_index` 和 `cursor` 各加一。此时目标已交给插值器，可能还有若干电机周期才到达。`cursor` 计的是这种**提交**，既不按插值次数递增，也不等待关节反馈。`last_index` 是当前存储中的下标，合并时能回到零；`cursor` 跨块累计，直到 `clear()` 才归零并改变队列代次。

[一次快照](../../../lerobot/src/lerobot/policies/rtc/action_queue.py#L129) 同时复制剩余的模型动作、后处理动作和逐行来源。模型动作供下次续写，后处理动作供执行与相对动作重锚，来源保存任务、观测时间和请求身份。若分别读取这三项，在两次读取之间恰好弹出一个动作，就会把第 $i$ 行的模型值与第 $i+1$ 行的绝对目标配成一对。

## 何时发下一次请求

记未提交行数为 $Q$，用户配置的提前量为 $F$ 秒。`ChunkRuntime` 通过完整的请求周转时间 $L=t_r-t_s$ 决定是否需要更早补充。它包含预约以后的预处理、推理、后处理；远端还包含传输与排队。观测到预约的时间 $t_s-t_o$ 另外计入来源年龄。

调度器在第一个有效计时样本到来前取 $\hat L=0$，第一笔完成后暂用其耗时，有后续样本后改用最近至多 100 笔后续周转的最大值。于是 [有效提前量](../../../lerobot/src/lerobot/inference/execution.py#L222) 和 [普通触发条件](../../../lerobot/src/lerobot/inference/execution.py#L357) 为

$$
F_{\mathrm{eff}}=\max(F,\hat L+\Delta),\qquad
Q\Delta\le F_{\mathrm{eff}}+10^{-9}.
$$

这里 $Q$ 只计队列未来的动作，已提交端点剩余的插值时间没有加进去。[本地](../../../lerobot/src/lerobot/inference/rtc.py#L162) 用 `queue_threshold / fps` 换算，默认阈值为 30 步；[远端](../../../lerobot/src/lerobot/inference/factory.py#L113) 直接用 `refill_seconds`，默认 0.5 秒。调小配置只能降到周转时间加一步的下限。`aligned` 若已满足整段可播放时长，可能每前进一个端点就再次申请推理，远端引擎会 [发出对应提示](../../../lerobot/src/lerobot/remote_inference/engine.py#L357)。

例如 $f=25$ Hz，$\Delta=40$ ms，设 $F=80$ ms。首次周转 240 ms 时，$F_{\mathrm{eff}}=280$ ms，剩 7 步就可申请。第二次周转 85 ms 后，冷启动样本退出估计，$F_{\mathrm{eff}}=125$ ms；剩 4 步尚有 160 ms，剩 3 步才触发。若之后出现一次 180 ms 的慢请求，阈值升到 220 ms，最多可影响接下来 100 笔估计。这个取舍给抖动留下余量，同时使较旧的观测有更多机会参与后续动作。

调度器最多保留一个 `pending`。故障、停用、等待或已有在途请求时均停止预约。满足播放阈值后，[`begin`](../../../lerobot/src/lerobot/inference/execution.py#L386) 才检查采样时刻和剩余动作。`aligned` 同一任务还要求采集游标和时间都前进；任务版本变化可绕过播放阈值、沿用相同游标，仍须用较新的观测。普通 `append` 会看队列来源：已混有两次请求，或当前端点和单一排队来源不同，都说明已有一块后继在等待，暂不再追加。

### 三种“延迟统计”各回答什么

- [调度用的 `turnarounds`](../../../lerobot/src/lerobot/inference/execution.py#L444) 在任务版本等身份校验后、检查新块能否使用之前记录。因 trained 覆盖不足而拒绝的请求也能修正下一次估计。
- [LatencyWindow](../../../lerobot/src/lerobot/inference/latency.py#L23) 是可选诊断窗口，按完成时刻保留最近若干秒的调用，包括首笔。设为零即关闭。控制循环中量到的异步 `get_action` 耗时往往只是出队耗时。
- [RTC 包的 LatencyTracker](../../../lerobot/src/lerobot/policies/rtc/latency_tracker.py#L32) 提供分位数，`max_latency` 则从上次重置起累计最大值。将它的 `p95()` 代入上式会得到另一套补充策略。

## 预计延迟与已走步数

设快照中有 $R$ 个旧动作，训练最大延迟为 $D$。令 $k=\lceil\hat L/\Delta\rceil$。[`estimate_delay`](../../../lerobot/src/lerobot/inference/execution.py#L120) 在没有剩余动作时返回 0；有剩余动作时，guided 用 $k$，trained 用 $\min(k,D,R)$，其中 $k=0$ 时 trained 先用 $D$ 代替 $k$。普通块调用策略时不带 RTC 参数。这个估计只是在**发起时**决定传入多少延迟。

结果到达后，调度器得到两个独立数字：

$$
m=\left\lceil\frac{t_r-t_s}{\Delta}\right\rceil,\qquad p=C_r-C_s.
$$

$m$ 是按额定频率估算的进度，$p$ 是执行侧真正交给插值器的端点数。若采集阻塞或插值仍在进行，$m$ 可以大于 $p$；若提交正好跨越周期边界，也可能出现相反关系。[接收逻辑](../../../lerobot/src/lerobot/inference/execution.py#L434) 先核对在途请求对象、代次、任务版本、来源年龄和动作张量，再进入下列路径。

| 执行方式 | 丢弃前几行 | 旧队列未提交部分 |
|---|---|---|
| 普通块 `append` | 0 | 保留，末尾追加新块的执行切片 |
| 普通块 `aligned` | $C_r-C_o$ | 换成对齐后的新后缀，可混合指定列 |
| RTC | $\min(m,p)$ | 模型坐标与执行坐标同步替换为新后缀 |

回到开头的例子：$C_o=12,C_s=13,C_r=15$，若 $\Delta=40$ ms、周转 95 ms，则 $m=3,p=2$。新块记为 `b0…b7`，返回时旧队列还有 `a15,a16`。三种结果是：

```text
append    a15 a16 b0 b1 b2 b3 b4 b5 b6 b7
aligned           b3 b4 b5 b6 b7
RTC               b2 b3 b4 b5 b6 b7
```

假定每行都在执行切片内，所有身份与时限检查通过。RTC 的索引从**预约时拿到的前缀**计算；aligned 多算了拍照至预约间已经提交的一步。首次推理很慢但没有端点提交时，$p=0$，RTC 仍从第 0 行开始。见 [启动与游标的边界案例](../../../lerobot/tests/inference/test_execution.py#L47)。

### 为什么 trained 同时取最大值和最小值

有旧前缀的 trained 请求先要求 $\max(m,p)\le\min(d,D)$。这是对模型条件覆盖范围的检查。上例若 $d=2,D=4$，估算已有三步，模型只固定了两步，整块拒收。若 $d=3$，覆盖检查通过；实际裁剪仍用 $\min(m,p)=2$，避免仅因计时就跳过尚未提交的动作。[本地工作线程](../../../lerobot/src/lerobot/inference/rtc.py#L650) 在同代、同任务下连续五次此类丢弃会报告故障；远端引擎 [单独记录接受或拒绝](../../../lerobot/src/lerobot/remote_inference/engine.py#L825)，两者都受来源年龄、期限与耗尽机制约束。

普通追加与 RTC 替换由 [ActionQueue.merge](../../../lerobot/src/lerobot/policies/rtc/action_queue.py#L260) 完成。在 RTC 模式中，即便远端配置的 `chunk_merge` 字符串是 `append`，`queue.cfg.enabled` 仍使它走替换分支。若裁剪会吃掉整个 RTC 块，运行时判为故障；`aligned` 遇到空后缀则丢弃本次结果、保留仍有效的未来动作。两者分别见 [RTC 裁剪检查](../../../lerobot/src/lerobot/inference/execution.py#L480) 和 [对齐检查](../../../lerobot/src/lerobot/inference/execution.py#L539)。

## 对齐后的混合：同一将来时刻才能相加

远端 `mode=chunk` 的 `chunk_merge=auto` 解析为 `aligned`。它要求控制线程在采样与下一次出队之间绑定 $C_o$；[引擎](../../../lerobot/src/lerobot/remote_inference/engine.py#L523) 和 [运行时](../../../lerobot/src/lerobot/inference/execution.py#L232) 共同保证这一点。先丢掉已经过去的行，再对新旧未来中重叠的行按同一相对下标配对。设 $B$ 为 `blend_steps`，$J$ 为显式选择的动作坐标，$\alpha$ 为 `blend_weight`。对重叠区的前 $B$ 行，若来源兼容且旧观测仍新鲜，

$$
y_{ij}=\begin{cases}
(1-\alpha)o_{ij}+\alpha n_{ij},&j\in J,\\
n_{ij},&j\notin J.
\end{cases}
$$

例如旧行是 `[肩=10, 夹爪=1]`，新行是 `[肩=18, 夹爪=0]`，只混合肩，$\alpha=0.25$，结果是 `[12,0]`。权重在窗口内固定。若全部列都线性混合，夹爪就会收到 0.75；对离散开合命令，这可能改变动作语义。默认 `blend_steps=0`。启用时 [客户端按规范动作名解析列号](../../../lerobot/src/lerobot/remote_inference/chunk_contract.py#L51)，窗口须在执行切片内，权重范围为 $(0,1]$。

[兼容性判定](../../../lerobot/src/lerobot/inference/execution.py#L525) 比较任务、版本、代次、会话、服务实例和模型工件身份。任一不符或旧行太老，该行直接用新值。混合行的来源时间取两者较早者，避免一次次混合让旧动作看起来总是刚生成。最后 [replace_future](../../../lerobot/src/lerobot/policies/rtc/action_queue.py#L154) 再核对代次和游标；已交给插值器的端点不在替换范围内。

## 重锚：先还原动作含义，再做时间拼接

旧观测下肩关节为 10°，模型生成相对位移 `[2°,5°]`，后处理得到绝对目标 `[12°,15°]`。新观测下肩已到 11°。若直接把 `[2°,5°]` 交给新模型，所指的目标变成 `[13°,16°]`。要维持同一组绝对目标，新的相对前缀应为 `[1°,4°]`。

在同一单位和列序下，令 $s$ 是当前原始状态、$M$ 是哪些列使用相对动作的布尔掩码、$\mathcal N$ 是动作归一化，计算

$$
p_i=\mathcal N(a_i^{\mathrm{abs}}-M\odot s).
$$

[预处理器](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L125) 根据关节名生成掩码，排除列保留原值。[重锚函数](../../../lerobot/src/lerobot/policies/rtc/relative.py#L32) 使用当前缓存的原始状态，把整段绝对目标改写为相对动作，有归一化步骤时再调用它。每一行都相对同一观测；若把第二行改成相对第一行的增量 3°，条件就变了。追踪历史状态输入时还要核对 [时间索引](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L59)：对 `[B,T_obs,A]` 的状态，通用转换函数取第 0 帧作为当前值。

[共享预测层](../../../lerobot/src/lerobot/inference/prediction.py#L96) 在重锚后才重复末行或截断。通用相对 RTC 要求模型坐标与规范坐标同宽、同长度，且当前状态已缓存。若模型多出若干填充列，单凭绝对目标无法知道这些列该如何映射，需要显式适配。普通绝对动作则可保留较宽的模型前缀。参见 [[algorithms/training/actions|动作表示]] 与 [[algorithms/training/normalization|归一化]]。

## 插值与等待：一次提交可以跨多个电机周期

[ActionInterpolator](../../../lerobot/src/lerobot/utils/action_interpolator.py#L101) 首次收到端点时直接输出；其后在两个端点 $u,v$ 间生成

$$
z_j=u+\frac{j}{N}(v-u),\qquad j=1,\ldots,N.
$$

末行直接复制 $v$。从 2 到 8，$N=3$，实际依次送出 4、6、8，游标只在接收 8 作为下一端点时增加一次。读 `get()` 之后的 `emitted_policy_action` 依次为假、假、真。用 `needs_new_action()` 在出队前标记录制帧就会标到 4。插值适用于有线性意义的坐标；这个类对整个向量插值，与 `aligned` 混合的列白名单相互独立。

每个电机周期都经过 [下发许可检查](../../../lerobot/src/lerobot/inference/dispatch.py#L88)。假设刚发送 4，到了 6 时当前端点所依据的观测超过 `max_observation_age_s`，即使缓存里还有 6 和 8，[运行时](../../../lerobot/src/lerobot/inference/execution.py#L590) 也会锁定故障。下发层清插值，调用可用的本地保持动作，成功后确认等待。新的目标进入空插值器时按首个端点处理。

还有一种不同的情形：已经执行过动作，到了需要新端点的时刻，队列恰好为空。若 `action_starvation_grace_s=0`，立即故障；正值允许一次限时恢复。[耗尽处理](../../../lerobot/src/lerobot/inference/execution.py#L270) 撤销旧代次、保留旧请求原来的截止时刻，等待保持确认后重新采集。旧请求截止时刻到工作端完成失效处理才解除，宽限时间始终从耗尽算起，新推理也须在其中完成。相比之下，来源过期已经触发故障，不能用耗尽宽限来延长寿命。可对照 [原请求期限与恢复边界](../../../lerobot/tests/inference/test_starvation.py#L56)。

## 先看时间预算，再选合并方式

[RTC 原始工作](https://www.physicalintelligence.company/research/real_time_chunking) 讨论怎样让下一块生成时就考虑已承诺的轨迹。这里的 `append`、`aligned`、按列混合和来源年龄检查都在模型之外执行。它们不引入训练损失。只有选择 `rtc_trained` 时，调度器还须按训练记录的 $D$ 限制条件长度；一个固定播放阈值无法替代这种训练条件。

例如普通块每次可播 $E=8$ 行，$f=25$ Hz，总共 320 ms。若实测周转稳定为 120 ms、采集到预约几乎没有等待，取有效提前量 160 ms，则还剩四步时开始预测。`append` 保留四步，下一块的首步大约在拍照后 160 ms 才开始，末步约在 440 ms 处提交。若最大来源年龄是 400 ms，后面就有过期风险，尽管模型每次都能在耗尽前算完。`aligned` 会改用与现场进度对应的后缀，代价是可播行数缩短；若模型在当前状态有多条相距很远的可行轨迹，单纯混合可能产生一条碰撞路径，应优先考虑在生成阶段就约束前缀。

定位一次停顿时，把 $t_o,t_s,t_r,C_o,C_s,C_r$ 与 `trimmed_actions` 放在一起看。若 $t_s-t_o$ 大，先查采集和工作线程何时取到观测；若 $t_r-t_s$ 大，再拆服务端耗时和传输；若 $p$ 小而 $m$ 大，检查控制周期、等待和插值。远端请求各阶段的身份与时限见 [[architecture/remote|远端推理的会话与故障]]。
