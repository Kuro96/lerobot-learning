# 动作调度：延迟估计、队列合并、重锚与插值

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/control/index|推理调度与真机控制卷]] · [[algorithms/control/planning|下一章：分层控制]]

异步推理期间，控制器继续执行旧动作块，因此新块返回时，部分预测所对应的控制时刻可能已经过去。普通动作块可以顺序追加，也可以按采集观测时的执行进度对齐；[[algorithms/control/rtc|实时动作分块]]（RTC）则将预约推理时剩余的旧动作作为生成新块的条件前缀。LeRobot 0.7.2 的本地异步推理与远端推理共用 `ChunkRuntime`，由它在机器人侧估计延迟、调度推理请求并合并动作队列（[execution.py#L143](../../../lerobot/src/lerobot/inference/execution.py#L143)）。

## 1. 动作提交与时间基准

设策略频率为 $f$，相邻策略动作的时间间隔为 $\Delta=1/f$。当插值倍率为 $N$ 时，电机控制周期约为 $\Delta/N$，一个策略动作可以对应多个电机周期。控制器每从队列取出一个目标并将其传给插值器，就完成一次**提交**。调度器用游标 `cursor` 记录累计提交的目标数，并在一次异步推理的三个时刻记录执行状态：

| 时刻 | 记录的状态 | 调度依据 |
|---|---|---|
| 采集观测 $t_o$ | 本地采集时间、任务版本；`aligned` 另记游标 $C_o$ 和执行代次 | 计算来源观测的年龄，确定对齐模式下新块第 0 行对应的时刻 |
| 预约推理 $t_s$ | 队列快照、游标 $C_s$、预计延迟、请求 ID 和执行代次 | 确定本次推理的条件前缀，开始计算请求周转时间 |
| 接收结果 $t_r$ | 当前游标 $C_r$、任务版本和本地时间 | 校验请求是否仍然有效，确定新块的可用后缀及合并方式 |

每次提交时，队列在同一把锁内取出目标及其来源，将 `last_index` 和 `cursor` 各加一。此时关节可能还需几个电机周期才能到达目标，后续插值和关节反馈均不改变游标。`last_index` 指向当前存储中的下一行，合并后可回到零；`cursor` 跨块累计，直到 `clear()` 清空队列时才归零，队列代次也随之更新（[action_queue.py#L107](../../../lerobot/src/lerobot/policies/rtc/action_queue.py#L107)）。

预约时的队列快照同时复制剩余动作的两种表示及逐行来源。模型坐标下的动作供下一次推理续写，后处理得到的绝对目标供执行和相对动作重锚，来源信息则记录任务、观测时间与请求身份。若分次读取时恰有一个动作出队，第 $i$ 行的模型输出就可能与第 $i+1$ 行的绝对目标错配（[action_queue.py#L129](../../../lerobot/src/lerobot/policies/rtc/action_queue.py#L129)）。

## 2. 请求周转时间与补充阈值

### 2.1 有效提前量

记队列中尚未提交的动作行数为 $Q$，配置的提前量为 $F$ 秒。队列还能按额定频率执行 $Q\Delta$ 秒，这一估计不计入已提交端点剩余的插值时间。为使下一块动作在队列耗尽前到达，调度器根据完整的请求周转时间 $L=t_r-t_s$ 调整提前量。本地与远端配置分别以动作步数和秒数指定提前量：

| 推理方式 | 配置项 | 默认值 | 提前量换算 |
|---|---|---:|---|
| 本地异步推理 | `queue_threshold` | 30 步 | `queue_threshold / fps` 秒（[rtc.py#L162](../../../lerobot/src/lerobot/inference/rtc.py#L162)） |
| 远端推理 | `refill_seconds` | 0.5 秒 | 直接取配置值（[factory.py#L113](../../../lerobot/src/lerobot/inference/factory.py#L113)） |

周转时间包括预约后的预处理、模型推理与后处理，远端请求还包括传输和排队。观测从采集到预约的等待时间 $t_s-t_o$ 只计入来源年龄，因此结果返回时的来源年龄为 $t_r-t_o=(t_s-t_o)+L$。即使两次请求的周转时间相同，采集后等待较久的观测也会更早达到允许的年龄上限。

首个有效计时样本到来前，周转时间估计值为 $\hat L=0$。首笔请求完成后，调度器暂用其耗时；从第二笔开始，排除首笔冷启动样本，取其余样本中最近至多 100 笔的最大值。为给动作切换预留一个策略周期，有效提前量及常规补充条件为（[execution.py#L222](../../../lerobot/src/lerobot/inference/execution.py#L222)，[execution.py#L357](../../../lerobot/src/lerobot/inference/execution.py#L357)）：

$$
F_{\mathrm{eff}}=\max(F,\hat L+\Delta),\qquad
Q\Delta\le F_{\mathrm{eff}}+10^{-9}.
$$

以 $f=25$ Hz、$\Delta=40$ ms、$F=80$ ms 为例。首次周转耗时 240 ms，第二次降至 85 ms，此后出现一次 180 ms 的慢请求。由于队列按整步提交，实际触发时的剩余时长可能略短于有效提前量。下表假设其余预约条件均已满足，且窗口内没有更慢的后续请求。

| 已完成的请求 | 周转时间估计 | 有效提前量 | 从剩余时长判断触发时机 |
|---|---:|---:|---|
| 首次，240 ms | 240 ms | $F_{\mathrm{eff}}=280$ ms | 剩 7 步时为 280 ms，可以预约 |
| 第二次，85 ms | 85 ms | $F_{\mathrm{eff}}=125$ ms | 剩 4 步时为 160 ms，剩 3 步时为 120 ms，触发预约 |
| 后续一次，180 ms | 180 ms | 220 ms | 剩 6 步时为 240 ms，剩 5 步时为 200 ms，触发预约 |

窗口内的一次慢请求最多可影响接下来 100 次估计。取最大值能为延迟抖动留出余量，但提前预约也意味着新块可能依据更早的观测生成。将 $F$ 调低至 $\hat L+\Delta$ 以下，触发时机就不再改变。若有效提前量已覆盖整个执行切片，`aligned` 模式下每提交一个端点并采得新观测，都可能再次预约推理，远端引擎会对此发出提示（[engine.py#L357](../../../lerobot/src/lerobot/remote_inference/engine.py#L357)）。

### 2.2 预约条件与在途请求

调度器最多保留一个在途请求 `pending`。发生故障、引擎停用、控制器处于等待状态或已有请求在途时，调度器暂停预约。通过调度检查后，`begin` 校验观测的采集时间和有效期，再根据同一份队列快照确定剩余动作及预计延迟。两种普通动作块的合并方式还分别约束观测和队列来源（[execution.py#L386](../../../lerobot/src/lerobot/inference/execution.py#L386)）。

| 合并方式 | 预约条件及其作用 |
|---|---|
| `aligned`，任务版本不变 | 采集游标和采集时间均须较上次前进，使新请求对应新的执行进度 |
| `aligned`，任务版本变化 | 可绕过剩余时长阈值并沿用相同游标，但观测的采集时间仍须晚于上次 |
| `append` | 若队列中已有两个请求的动作，或队列仅有一个来源但与当前端点的请求不同，说明已有后继块等待执行，暂停追加 |

> [!NOTE] 调度与诊断使用的延迟统计
> 调度器在核对请求身份、执行代次和任务版本后记录周转时间，再检查新块是否可用。因此，即便 Trained RTC 因前缀覆盖不足而拒收结果，其周转时间仍可更新调度估计。相比之下，控制循环中异步 `get_action` 的耗时往往只反映出队开销（[execution.py#L444](../../../lerobot/src/lerobot/inference/execution.py#L444)）。
>
> | 统计项 | 样本范围与用途 |
> |---|---|
> | `turnarounds` | 保存最近至多 100 笔非冷启动样本，以窗口最大值估计补充所需时间 |
> | `LatencyWindow` | 按完成时刻保留最近若干秒的调用，包括首笔；窗口设为 0 即关闭诊断（[latency.py#L23](../../../lerobot/src/lerobot/inference/latency.py#L23)） |
> | RTC 的 `LatencyTracker` | 提供分位数，`max_latency` 为上次重置以来的累计最大值；改用 `p95()` 估计 $\hat L$ 会改变补充时机（[latency_tracker.py#L32](../../../lerobot/src/lerobot/policies/rtc/latency_tracker.py#L32)） |

## 3. 延迟步数与队列合并

### 3.1 预约时的延迟估计

普通动作块在调用策略时省略 RTC 参数。RTC 则需预估新块生成期间会执行多少步旧动作，以便模型据此约束新轨迹。设预约快照中剩余 $R$ 步旧动作，训练所支持的最大延迟为 $D$ 步，将周转时间估计换算为 $k=\lceil\hat L/\Delta\rceil$ 步。记传给 RTC 的预计延迟为 $d$，其取值由执行模式和可用前缀共同决定（[execution.py#L120](../../../lerobot/src/lerobot/inference/execution.py#L120)）。

| 执行模式 | 无剩余动作时 | 有剩余动作时 |
|---|---|---|
| Guided RTC | $d=0$ | 取估计步数 $k$ |
| Trained RTC | $d=0$ | 取 $\min(k,D,R)$；若 $k=0$，先用 $D$ 代替 $k$，即取 $\min(D,R)$ |

### 3.2 返回时的执行进度与裁剪

结果返回时，调度器先核对在途请求对象、执行代次、任务版本、来源年龄和动作张量。此时可以分别从经过的时间和游标的变化衡量执行进度：$m$ 表示按额定频率折算的步数，$p$ 表示从预约到返回实际提交给插值器的端点数（[execution.py#L434](../../../lerobot/src/lerobot/inference/execution.py#L434)）：

$$
m=\left\lceil\frac{t_r-t_s}{\Delta}\right\rceil,\qquad p=C_r-C_s.
$$

当采集阻塞控制循环，或插值器仍在输出中间值时，经过的时间可能对应多个策略周期，实际提交的端点却较少，即 $m>p$。若提交集中在周期边界附近，也可能出现 $p>m$。因此，预约时的预计延迟 $d$ 用于构造模型条件，返回时则依据各自的时间基准确定新块应裁去的行数。

| 执行方式 | 从新块开头裁去的行数 | 对尚未提交动作的处理 |
|---|---:|---|
| 普通块 `append` | 0 | 保留旧队列，将新块的执行切片追加到末尾 |
| 普通块 `aligned` | $C_r-C_o$ | 以采集观测为起点，用对齐后的新后缀替换旧队列，可按列混合 |
| RTC | $\min(m,p)$ | 以预约时的条件前缀为起点，同步替换模型坐标和执行坐标下的剩余动作 |

**计算示例**：设 $C_o=12,C_s=13,C_r=15$，$\Delta=40$ ms，请求周转时间为 95 ms，则 $m=3,p=2$。新块依次包含 `b0` 至 `b7`，返回时旧队列尚有 `a15`、`a16`。假设新块各行均在执行切片内，身份、时限和前缀覆盖检查均已通过，且未启用混合，合并后的队列分别为：

```text
append    a15 a16 b0 b1 b2 b3 b4 b5 b6 b7
aligned   b3  b4  b5 b6 b7
RTC       b2  b3  b4 b5 b6 b7
```

从采集到预约，控制器已提交一步动作；从预约到结果返回，又提交了两步。`aligned` 计入这两段进度，因此从第 3 行开始。RTC 以预约时的快照为准，只裁去后两步，从第 2 行开始。同理，首次推理即使耗时很长，只要期间没有提交端点，即 $p=0$，RTC 仍从第 0 行开始（[test_execution.py#L47](../../../lerobot/tests/inference/test_execution.py#L47)）。

### 3.3 Trained RTC 的前缀覆盖条件

对于带有旧前缀的 Trained RTC 请求，模型固定的前缀和训练支持的最大延迟都必须覆盖推理期间的进度。调度器取两种进度估计中的较大值，要求 $\max(m,p)\le\min(d,D)$。通过检查后，裁剪只取两种估计中的较小值，避免单凭计时跳过尚未提交的动作（[execution.py#L480](../../../lerobot/src/lerobot/inference/execution.py#L480)）。

沿用上例，若 $d=2,D=4$，按时间折算的 3 步超出了模型固定的 2 步前缀，调度器拒收整块。若 $d=3$，覆盖检查通过，实际裁剪仍为 $\min(m,p)=2$。在同一执行代次和任务版本下，本地工作线程连续 5 次因覆盖不足丢弃结果会报告故障；远端引擎逐次记录接受或拒绝的结果，两端均受来源年龄、请求期限和队列耗尽条件约束（[rtc.py#L650](../../../lerobot/src/lerobot/inference/rtc.py#L650)，[engine.py#L825](../../../lerobot/src/lerobot/remote_inference/engine.py#L825)）。

> [!WARNING] RTC 的替换规则与空后缀
> 普通追加和 RTC 替换共用 `ActionQueue.merge`。在 RTC 模式下，即使远端配置显示 `chunk_merge=append`，`queue.cfg.enabled` 仍会使队列执行替换。若裁剪耗尽整个 RTC 块，运行时会锁定故障；普通块的 `aligned` 模式遇到空后缀时仅丢弃本次结果，保留仍有效的未来动作（[action_queue.py#L260](../../../lerobot/src/lerobot/policies/rtc/action_queue.py#L260)，[execution.py#L539](../../../lerobot/src/lerobot/inference/execution.py#L539)）。

## 4. 时间对齐与逐列混合

远端普通动作块采用 `mode=chunk` 时，默认的 `chunk_merge=auto` 解析为 `aligned`。控制线程在采集观测之后、下一次出队之前，将游标 $C_o$ 与观测绑定。返回时先裁去已过去的 $C_r-C_o$ 行，新后缀与旧队列的首行便都指向下一次提交，后续各行也可按相同下标配对（[engine.py#L523](../../../lerobot/src/lerobot/remote_inference/engine.py#L523)，[execution.py#L232](../../../lerobot/src/lerobot/inference/execution.py#L232)）。

对齐后，设 $o_{ij}$ 和 $n_{ij}$ 分别表示旧队列和新后缀第 $i$ 行、第 $j$ 个坐标的值。记混合窗口长度为 $B$，显式选择的动作坐标集合为 $J$，新值权重为 $\alpha$。在重叠区的前 $B$ 行内，若新旧动作来源兼容且旧观测仍在有效期内，合并后的目标为：

$$
y_{ij}=\begin{cases}
(1-\alpha)o_{ij}+\alpha n_{ij},&j\in J,\\
n_{ij},&j\notin J.
\end{cases}
$$

| 远端配置项 | 默认值 | 含义与约束 |
|---|---|---|
| `blend_steps` | 0 | 混合步数 $B$，默认关闭；启用时窗口须在执行切片内 |
| `blend_components` | `[]` | 指定参与混合的连续坐标，客户端按规范动作名解析列号（[chunk_contract.py#L51](../../../lerobot/src/lerobot/remote_inference/chunk_contract.py#L51)） |
| `blend_weight` | 0.5 | 新值权重 $\alpha$，范围为 $(0,1]$，在整个窗口内固定 |

例如，旧目标为 `[肩=10, 夹爪=1]`，新目标为 `[肩=18, 夹爪=0]`。若只混合肩关节且 $\alpha=0.25$，肩关节目标为 $0.75\times10+0.25\times18=12$，夹爪直接采用新值，结果为 `[12,0]`。若两列都参与线性混合，夹爪会收到 0.75，离散开合命令经阈值化后可能转向相反的状态。

> [!NOTE] 混合动作的来源与有效期
> 只有任务、任务版本、执行代次、会话、服务实例和模型工件身份均一致，且旧观测仍有效时，调度器才混合该行，否则整行采用新值。混合行沿用两次观测中较早的采集时间，防止重复混合延长旧动作的有效期。写回时，`replace_future` 再次核对队列代次和游标，替换范围仅限尚未提交的动作（[execution.py#L525](../../../lerobot/src/lerobot/inference/execution.py#L525)，[action_queue.py#L154](../../../lerobot/src/lerobot/policies/rtc/action_queue.py#L154)）。

## 5. 相对动作前缀的重锚

RTC 将旧块的剩余动作作为新一轮推理的条件时，机器人状态可能已经改变。对于相对动作，同一位移在两个观测时刻对应的绝对目标也随之改变。**重锚**保留旧队列中的绝对目标，以新观测的原始状态为参照重新计算相对位移。以肩关节从 10° 移动到 11° 为例：

| 前缀的构造方式 | 参考角度 | 相对位移 | 对应的绝对目标 |
|---|---:|---|---|
| 旧观测下的原始预测 | 10° | `[2°,5°]` | `[12°,15°]` |
| 新观测下直接沿用旧位移 | 11° | `[2°,5°]` | `[13°,16°]` |
| 新观测下按绝对目标重锚 | 11° | `[1°,4°]` | `[12°,15°]` |

设 $a_i^{\mathrm{abs}}$ 为剩余序列第 $i$ 行的绝对目标，$s$ 为当前观测的原始状态，两者对应坐标的单位和列序一致。预处理器按关节名构造布尔掩码 $M$，指定需要计算相对位移的列。记动作归一化变换为 $\mathcal N$，未配置归一化时取恒等映射，则模型坐标下的前缀为（[relative_action_processor.py#L125](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L125)，[relative.py#L32](../../../lerobot/src/lerobot/policies/rtc/relative.py#L32)）：

$$
p_i=\mathcal N(a_i^{\mathrm{abs}}-M\odot s).
$$

计算相对位移时，掩码排除的列保留原值，参与转换的列则在每一行减去同一观测中的对应状态值。上例第二行相对于当前肩关节角度的位移是 $15^\circ-11^\circ=4^\circ$，若改用相邻目标之差 $15^\circ-12^\circ=3^\circ$，就改变了模型接收的条件。训练与部署使用的坐标约定见 [[algorithms/training/index|数据、优化与微调卷]] 的 [[algorithms/training/actions|动作表示]] 与 [[algorithms/training/normalization|归一化]]。

> [!WARNING] 历史状态索引与前缀形状
> 当状态张量形状为 `[B,T_obs,A]`（批大小、观测帧数、状态维度）时，通用转换函数取时间轴第 0 帧作为当前状态，再沿动作时间轴广播。若输入按从旧到新排列，应先核对第 0 帧对应的实际采集时刻，以免整段前缀使用错误的参照状态（[relative_action_processor.py#L59](../../../lerobot/src/lerobot/processor/relative_action_processor.py#L59)）。
>
> 通用相对动作 RTC 要求预处理器已缓存当前原始状态，且模型动作与规范动作的步数和维度均相同。若模型输出含有额外的填充列，绝对目标缺少这些列的对应信息，需要显式适配。普通绝对动作可保留维度更大的模型前缀。共享预测层在重锚后才按所需长度重复末行补齐或截断（[prediction.py#L96](../../../lerobot/src/lerobot/inference/prediction.py#L96)）。

## 6. 电机插值与下发许可

### 6.1 相邻端点的线性插值

队列提交的是策略端点，电机在相邻端点之间按更短的周期接收目标。插值器 `ActionInterpolator` 首次收到端点时直接输出该端点；此后，给定相邻端点 $u,v$ 和插值倍率 $N$，插值器按等时间间隔产生 $N$ 个目标，其中第 $j$ 个目标为（[action_interpolator.py#L101](../../../lerobot/src/lerobot/utils/action_interpolator.py#L101)）：

$$
z_j=u+\frac{j}{N}(v-u),\qquad j=1,\ldots,N.
$$

末步直接复制端点 $v$，以保留策略输出的精确数值。例如，从 2 移动到 8，取 $N=3$，电机依次收到 4、6、8。游标在目标 8 提交给插值器时就已增加一次，随后三个周期均不再递增。线性插值适用于具有线性意义的坐标；该插值器处理整个动作向量，`aligned` 模式下指定的混合列只约束队列合并。

> [!NOTE] 录制策略动作的时刻
> 每次 `get()` 返回后，`emitted_policy_action` 指示本次输出是否为策略端点。上例三个周期的取值依次为 `False`、`False`、`True`，应在输出 8 时录制策略动作。若在出队前按 `needs_new_action()` 选择录制帧，记录的将是首个插值结果 4。

### 6.2 来源过期与队列耗尽

下发层在每个电机周期检查执行许可，检查范围包括当前端点所依据的观测。若刚发出 4，到下发 6 时观测年龄已超过 `max_observation_age_s`，即使缓存里还有 6 和 8，运行时也会锁定故障。下发层随即清空插值状态，调用可用的本地保持动作，成功后确认等待。插值器清空后，下一次获准提交的目标按首个端点处理（[dispatch.py#L88](../../../lerobot/src/lerobot/inference/dispatch.py#L88)，[execution.py#L590](../../../lerobot/src/lerobot/inference/execution.py#L590)）。

队列耗尽发生在已经执行过动作、插值器需要下一端点而队列恰好为空的时刻。若 `action_starvation_grace_s=0`，运行时立即报告故障；正值允许在限定时间内恢复。宽限期从耗尽时刻起算，必须覆盖保持确认、重新采集观测和新一轮推理，具体过程如下（[execution.py#L270](../../../lerobot/src/lerobot/inference/execution.py#L270)）：

| 阶段 | 状态变化与时间约束 |
|---|---|
| 发现耗尽 | 撤销旧执行代次，进入等待；若仍有请求在途，保留其原截止时刻 |
| 确认保持 | 电机线程成功执行保持动作并确认后，重新采集观测 |
| 处理旧请求 | 工作线程完成旧请求的失效处理后，才解除原截止时刻的约束 |
| 恢复执行 | 新请求须在耗尽宽限期内完成并通过接收检查；超过仍有效的期限则触发故障（[test_starvation.py#L56](../../../lerobot/tests/inference/test_starvation.py#L56)） |

## 7. 时间预算、调度选择与故障诊断

选择合并方式时，既要估计新块能否及时返回，也要核算最后一步提交时的来源年龄。设普通动作块每次可执行 $E=8$ 行，$f=25$ Hz，整段时长为 320 ms。若周转时间稳定在 120 ms，采集到预约的等待可以忽略，取有效提前量 160 ms，则队列还剩 4 步时开始预测，新块预计在队列耗尽前 40 ms 返回。

采用 `append` 时，控制器会先执行剩余 4 步，新块首步约在采集后 160 ms 提交。其余 7 步各相隔 40 ms，因此末步约在 $160+7\times40=440$ ms 时提交。若最大来源年龄为 400 ms，即使每次推理都能按时完成，末步仍有过期风险。来源过期会直接锁定故障，队列耗尽的宽限期无法延长观测的有效期。

采用 `aligned` 可以按实际进度裁去已经过去的预测，代价是新块可执行的行数减少。若同一状态下有多条相距较远的可行轨迹，逐列混合还可能使中间目标落入障碍物。此时可采用 [RTC 原始工作](https://www.physicalintelligence.company/research/real_time_chunking)中的前缀约束，让模型在生成新块时就考虑等待期间将执行的轨迹。

顺序追加、时间对齐、逐列混合与来源年龄检查均在模型外完成，不引入额外的训练损失。选择 `rtc_trained` 时，调度器还须依据训练记录的 $D$ 限制条件前缀长度；调高补充阈值只能改变请求时机。若采用同步推理，策略在 `select_action` 内部维护执行队列，其重规划时机见 [[architecture/runtime/inference|推理引擎]]。

定位执行停顿时，可按请求 ID 汇总 $t_o,t_s,t_r,C_o,C_s,C_r$ 与 `trimmed_actions`，先区分观测等待和请求周转，再将实际提交数与裁剪行数对照。远端请求还需核对各阶段的会话身份和截止时刻，详见 [[architecture/runtime/remote|远端推理的会话与故障]]。

| 观测结果 | 优先检查项 |
|---|---|
| $t_s-t_o$ 较大 | 核对采集完成时刻与工作线程取得观测的时刻，定位预约前的等待 |
| $t_r-t_s$ 较大 | 分解预处理、推理和后处理耗时；远端另查服务端排队与网络传输 |
| $p$ 较小而 $m$ 较大 | 检查控制周期、等待状态和插值进度，确认实际提交了多少个端点 |
| `trimmed_actions` 与预期不符 | 对照合并方式，分别核算 `append` 的 0 行、`aligned` 的 $C_r-C_o$ 行和 RTC 的 $\min(m,p)$ 行 |
