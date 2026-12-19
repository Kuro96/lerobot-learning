# RoboMeter：用轨迹比较学习尺度，逐帧读出进度与成功
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/reward/index|奖励卷]] · [[algorithms/reward/weighting|下一章：RA-BC]]

积木已经越过盒沿，夹爪却还没松开。对“放入盒内并松爪”这个指令，进度可以很高，成功概率仍然很低。RoboMeter 把这两个问题交给不同的预测头。理解第三个偏好头，则要回到训练数据中那些只能判断好坏、很难逐帧标进度的失败轨迹。

## 为什么把比较和绝对值放在一起

[Liang 等，RoboMeter](https://arxiv.org/abs/2603.02115)用同一任务的不同质量示范、不同任务与指令配对、以及人工扰动的轨迹构造比较。根据[项目方法说明](https://robometer.github.io/#method)，专家轨迹提供进度和成功的逐帧监督；次优轨迹可通过比较参与训练。倒放一段已经完成的动作，还能构造“时间在前进，任务却在倒退”的样本。

用 $g$ 表示任务，$A,B$ 表示两条轨迹，$q_\theta(A,B,g)$ 表示偏好 $A$ 的二分类 logit。一种便于理解[三项联合目标](../../../lerobot/docs/source/robometer.mdx#L18)的写法是

$$
\mathcal L =
\mathcal L_{\rm pref}(q_\theta,y_{AB})+
\mathcal L_{\rm prog}(\{\hat p_t,p_t\}_{t\in I_p})+
\mathcal L_{\rm succ}(\{\hat s_t,s_t\}_{t\in I_s}).
$$

$I_p,I_s$ 是各自有标签的帧。若采用二分类对数似然，一对已知 $A$ 更好的轨迹给出 $-\log\sigma(q)$，对 $q$ 的导数是 $\sigma(q)-1$。即使 $B$ 在第 12 帧的完成度未知，比较也能产生梯度。反过来，仅知道 $A$ 胜过 $B$，既可能对应 0.95 与 0.9，也可能对应 0.4 与 0.1。帧级监督给出数值尺度，成功标签还区分“靠近目标”和“已经满足终止条件”。这是对监督信息的分解；本地入口只实现已训练模型的推理。

## 检查点为什么同时需要三个头和五个特殊词

[默认配置](../../../lerobot/src/lerobot/rewards/robometer/configuration_robometer.py#L66)指向 `lerobot/Robometer-4B`，基础模型为 `Qwen/Qwen3-VL-4B-Instruct`，默认 `bfloat16`。`pretrained_path` 存在时，[构造函数](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L177)根据 `vlm_config` 建立匹配尺寸的网络，再由加载流程填入奖励检查点。直接调用构造函数就停在搭建网络这一步。路径为空时会取基础模型并调整词嵌入大小，新建的预测头还没有学到奖励语义。

词表扩展顺序为 `<|split_token|>`、`<|reward_token|>`、`<|pref_token|>`、`<|sim_token|>`、`<|prog_token|>`。[配置](../../../lerobot/src/lerobot/rewards/robometer/configuration_robometer.py#L51)和[处理器](../../../lerobot/src/lerobot/rewards/robometer/processor_robometer.py#L158)共用这个顺序。只看本地推理会想删掉不用的词，然而嵌入行号已经写入检查点。一次顺序互换可以保持矩阵形状完全正确，却让进度 token 读取另一个词的向量。`preference_head` 同样保留用于权重对齐；[`_apply_heads_to_hidden_states`](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L335)实际运行进度头和成功头。

## 从图像到帧向量

输入默认来自 `observation.images.top` 与 `task`。普通处理器接收 `[B,T,C,H,W]`；四维输入按每个样本一帧处理。每段视频默认取末 8 帧。[像素转换](../../../lerobot/src/lerobot/rewards/robometer/processor_robometer.py#L75)转成 `[T,H,W,C]`，浮点数组最大值不超过 1 才整体乘 255，最后裁剪为 `uint8`。若少数像素越过 1，整个片段可能走另一条尺度分支。

[提示](../../../lerobot/src/lerobot/rewards/robometer/processor_robometer.py#L57)说明任务，要求逐帧估计完成度，任务不符时给零。默认输入布局为 `任务 → 图像₀ → 进度词 → 图像₁ → 进度词 → …`。[编码器](../../../lerobot/src/lerobot/rewards/robometer/processor_robometer.py#L254)在 `observation.robometer.*` 中写入多模态输入和进度词 ID、视觉起止 ID、视频合并尺寸。模型从最后一层 `[B,L,D]` 隐状态取出每帧的表示。路径由两个开关决定：

| 条件 | 帧向量的来源 | 改配置时核查什么 |
|---|---|---|
| `use_per_frame_progress_token=True` | [所有进度词的位置](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L342) | 需同时开启多图模式；每条样本至少有一个进度词，同批数量须能堆叠 |
| 多图，关闭进度词 | [视觉标记对内的 patch](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L397) | `mean` 取平均；`boundary` 取最后一个 patch；`attention` 用温度缩放后加权。空区间取两端向量均值 |
| 视频模式 | [按视频网格分组](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L445) | 每组按 $\lfloor HW/m^2\rfloor$ 个 token 取均值或边界；时间长度来自 `video_grid_thw`，需核对与原始帧的对应关系 |

这里的 $H,W$ 指 patch 网格，$m$ 指合并尺寸。切换提取方式会改变预测头看到的特征分布。尤其在默认进度词路径上，调整 `frame_pooling` 不会切换到 patch 池化。

## 两个标量怎样解码

[各头](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L122)都先把 $D$ 投影到 $D/2$，再经过 LayerNorm、GELU、Dropout 与输出层。默认离散进度有 $K=10$ 个区间代表值，输出 `[B,T,K]`。由[解码函数](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L97)可得

$$
\hat p_t=\sum_{j=0}^{K-1}\frac{j}{K-1}
\frac{\exp z_{tj}}{\sum_k\exp z_{tk}},\qquad
\hat s_t=\sigma(u_t).
$$

代表值包含 0 和 1。若质量的 75% 在第 8 号、25% 在第 9 号（从零计数），则 $\hat p=8.25/9\approx0.917$。成功 logit 若为 $-\log 4$，$\hat s=0.2$。把进度的最大类别当答案只会得到 $8/9$；取期望保留相邻类别间的变化，但两端各半与中间集中可能给出相同均值。

`progress_loss_type=l1` 或 `l2` 时，进度头改成单输出加 sigmoid，需要匹配的权重。[`predict_progress`](../../../lerobot/src/lerobot/rewards/robometer/modeling_robometer.py#L255)把进度限制到 $[0,1]$，对成功 logit 做 sigmoid，返回 `RobometerOutput`，两个字段均为 `[B,T]`。单改配置不会训练新的损失函数；模型继承[基类的不可训练前向](../../../lerobot/src/lerobot/rewards/pretrained.py#L185)。

## 为什么给十帧视频打分要构造十条前缀

单次模型调用会给每个输入位置输出预测。离线评分器希望每一帧都在“从开头看到此刻”的条件下作为最后一帧被评价，于是采用[固定长度的前缀抽样](../../../lerobot/src/lerobot/rewards/robometer/scoring_robometer.py#L41)。默认 $M=4$。对目标帧 $t$，取

$$
i_j(t)=\left\lfloor \frac{jt}{M-1}\right\rfloor,\quad j=0,\ldots,M-1,\quad M\ge2.
$$

例如 $t=0,2,8,9$ 对应 `[0,0,0,0]`、`[0,0,1,2]`、`[0,2,5,8]`、`[0,3,6,9]`。相邻目标共享起点，内部采样点可能一起变化。配置允许 $M=1$，此时 `linspace(0,t,1)` 只取 0，所有前缀都变成回合首帧；要保留当前帧和首帧应取 $M\ge2$。

```text
用所选回合的绝对起止下标定位数据集视图，读取首帧任务和全部帧
将目标帧号按 batch_size 分组
对每组目标帧 t：
    按 i_j(t) 索引，堆成 [B,M,C,H,W]
    编码任务与图像，取最后一层中的进度词向量
    运行两个预测头，得到 [B,M] 与 [B,M]
    分别把 [:,−1] 写到目标帧 t
```

[评分实现](../../../lerobot/src/lerobot/rewards/robometer/scoring_robometer.py#L92)把普通处理器的 `max_frames` 置空，按 `num_subsampled_frames` 控制时序长度；`batch_size` 控制一次并行打分的目标帧数。结果为 `robometer.progress` 和 `robometer.success_probability`。同一回合中的任务切换会被首帧指令覆盖。短暂滑落也可能落在两次抽样之间；用更多抽样点复核，比单纯放大批量更有针对性。

## 何时采用哪条曲线

需要排序同任务示范时可观察进度；需要结束回合时，先用成功和失败样本校准成功概率阈值。两者都不会因为回合内最大值出现就自动变为 1，这一点和 [[algorithms/reward/topreward|TOPReward 的回合归一化]]直接影响跨轨迹比较。若成功条件完全由当前画面决定且能采集正负例，可以比较 [[algorithms/reward/classifier|单帧奖励分类器]] 的在线代价。若要按进度增加量训练策略，沿 [[architecture/rewards|分数存储]] 查明信号名，再看 [[algorithms/reward/weighting|RA-BC]] 实际读取的列。
