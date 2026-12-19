# Fast-WAM：训练时看整段视频，推理时为何可以删掉未来帧？
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/world/lawam|下一章：LaWAM]]

给机器人一张桌面照片和「把积木放进碗里」的指令，训练时还能看到积木如何移动。若动作分支始终读不到这些未来帧，视频训练又怎样改变动作？反过来，如果视频专家确实学到了运动规律，部署时能直接删除它吗？

[Yuan 等的 Fast-WAM 论文](https://arxiv.org/abs/2603.16666)用同一个注意力结构回答了这两个问题：**首帧表示既接受未来视频预测的训练信号，又是推理时动作专家读取的视觉条件。** 可以省掉的是未来视频去噪，生成首帧表示的视频主干仍需运行一次。下面从一条默认长度的动作块推导这个结论。

## 一段示范里有几条时间轴

[默认配置](../../../lerobot/src/lerobot/policies/fastwam/configuration_fastwam.py#L213)取 `action_horizon=32`、`num_video_frames=33`、`action_video_freq_ratio=4`。设数据集每个控制时刻都记录一幅图，动作 $a_0$ 对应从观测 $I_0$ 出发的第一次控制。监督 32 个动作可以覆盖从 $I_0$ 到 $I_{32}$ 的变化。

| 处理位置 | 时间索引或形状 | 含义 |
|---|---|---|
| [数据集偏移](../../../lerobot/src/lerobot/policies/fastwam/configuration_fastwam.py#L500) | 图像 `0,4,8,…,32`，动作 `0,1,…,31` | 33 是窗口跨度，实际读取 9 帧 |
| [两台相机拼图](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L584) | `[B,3,9,224,448]` | 相机键排序后按宽度拼接，每路缩到 $224\times224$ |
| [Wan VAE](../../../lerobot/src/lerobot/policies/fastwam/wan/adapters.py#L38) | `[B,48,3,14,28]` | 保留首帧，余下每 4 帧压成 1 个时间位置，空间缩小 16 倍 |
| [视频 DiT](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L774) | `[B,294,3072]` | 每个时间位置切成 $7\times14=98$ 个 patch |
| [动作 DiT](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L142) | `[B,32,7]` → `[B,32,1024]` | 每个动作独占一个位置 |

令原窗口为 $N$，采样间隔为 $r$，动作长度为 $H$。[校验逻辑](../../../lerobot/src/lerobot/policies/fastwam/configuration_fastwam.py#L447)要求 $(N-1)/r$ 是 4 的整数倍，且能整除 $H$。例如改成 25 帧、间隔仍为 4，得到 6 次转移，VAE 无法将它们按 4 次一组排齐。若仅把 $H$ 改为 16 而保持原来的 8 次视频转移，整除条件仍成立，动作只覆盖视频跨度的一半。需要同步物理时长的实验应同时检查采样频率与偏移。

[训练适配器](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L252)还接受预先打包的 `video` 和 `context/context_mask`。若用四维单帧图像直接拼训练样本，拼图函数会将它复制为 9 帧。模型收到形状合法的静止视频，视频目标随之变成重现静止画面。排查视频损失异常时，先核实第 0 和第 8 个采样帧的来源。视觉预处理保留 `[0,1]`，在[视频和单帧各自的 VAE 入口](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1308)统一变换为 `[-1,1]`。

## 沿掩码证明动作不依赖未来

用 $C$ 表示干净首帧的 98 个位置，$F$ 表示加噪未来的 196 个位置，$A$ 表示 32 个加噪动作。训练的混合注意力共有 326 个位置。行是查询，列是可以读取的键；1 表示整个子矩阵可见：

$$
\begin{array}{c|ccc}
 & C & F & A\\ \hline
C & 1 & 0 & 0\\
F & 1 & 1 & 0\\
A & 1 & 0 & 1
\end{array}
$$

左上角来自 [`first_frame_causal`](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L744)，只封住首帧看未来的方向，两个未来时间位置可互读。其余部分由 [`_build_mot_attention_mask`](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1467)补齐。两个专家的残差宽度不同，[投影后的注意力宽度相同](../../../lerobot/src/lerobot/policies/fastwam/configuration_fastwam.py#L63)，均为 $24\times128=3072$。因此可以沿序列拼 Q、K、V，做一次带掩码的注意力，再分开做[各自的输出投影、交叉注意力和前馈层](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L357)。

这里的掩码约束混合自注意力。若使用 `action_conditioned=true` 的视频专家，还有一条单独的[交叉注意力路径](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L812)：示范动作被编码后追加到条件序列，按时间分组开放给未来视频位置，首帧仍看不到它们。下面按默认的 `false` 推导。

设 $c$ 是指令和当前状态条件。固定噪声与时间后，第 $l$ 层的依赖关系可以压缩成：

$$
\begin{aligned}
C_{l+1}&=g_l(C_l,c,0),\\
F_{l+1}&=f_l(F_l,C_l,c,t_v),\\
A_{l+1}&=h_l(A_l,C_l,c,t_a).
\end{aligned}
$$

首帧潜变量保持干净，而且[首帧所有位置的时间标记固定为 0](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L789)。从第 0 层开始递推，任意一层的 $C_l$ 都与未来视频、动作噪声及其时间无关；$A_l$ 只需要首帧条件和动作分支自身。于是每层的首帧 K、V 可以在动作积分之前全部算好。

只封住矩阵中 $A$ 行、$F$ 列还不够。假如放开 $C$ 行、$F$ 列，第一层的 $C_1$ 就能读取 $F_0$，第二层动作再通过 $C_1$ 间接读取未来。删除未来帧将改变动作条件。这解释了 [`infer_action` 为何明确检查掩码模式](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L2116)。类似的间接路径还会出现在 [[algorithms/world/jepa|VLA-JEPA 的视频编码器]]。

### 前向隔离，梯度为何仍能共享

训练时未来视频的查询可以读取首帧，视频误差会通过这些键值回传到产生首帧表示的参数。动作误差也沿同一组首帧键值回传。二者更新共同的视频专家，下一条示范看到的 $C_l$ 随之改变。即使某一层尚未利用首帧注意力，首帧和未来帧也共享视频投影与前馈权重。

这给出两个含义不同的消融。设 `lambda_video=0`，视频目标对总损失的直接贡献消失，动作目标仍可更新视频专家。设 [`freeze_video_expert=true`](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L85)，会同时冻结专家本体和由各 `MoTLayer` 持有的视频块。两项设置都保留了[训练前向中的视频计算](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1696)：函数先生成两路预测、计算两项损失，最后才乘权重。估算显存时要把冻结节省的参数梯度和优化器状态，与视频前向所需的张量分开。

## 两个流匹配目标怎样计分

[`build_inputs`](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1416)取第 0 帧状态，将其投影到文本宽度后追加到条件序列。默认文本编码路径[把填充位置置零并保留全部可见位置](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1266)。若文本长度为 128，附加状态后的条件为 `[B,129,4096]`。这 129 项通过交叉注意力进入模型，未计入前面 326 个混合注意力位置。

对视频潜变量和动作分别[抽取独立的时间与噪声](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1531)。写 $x$ 为任一路干净样本，$\epsilon$ 为标准高斯噪声，本地[连续调度器](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L105)执行

$$
u\sim U(0,1),\quad \sigma=\frac{su}{1+(s-1)u},\quad
x_\sigma=(1-\sigma)x+\sigma\epsilon,\qquad v^\star=\epsilon-x.
$$

默认两路 $s=5$，时间标记为 $1000\sigma$。例如 $u=0.5$ 时 $\sigma=5/6$，输入中噪声占比已经很高。视频加噪后用干净首帧覆盖第一个时间位置，计算视频损失时也删去首帧。动作保留完整长度。

记 $\overline{e}_v,\overline{e}_a$ 为各路速度 MSE 在有效时间位置上的平均。视频先沿通道和空间平均，动作先沿动作维平均。[相机填充掩码](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L603)对各相机取「或」，[压到潜变量时间轴](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1514)时，每组 4 个采样帧全填充才排除该组。动作直接读 `pad.time.action`。最终每条样本的损失为

$$
L=\lambda_v w_v(\sigma_v)\overline{e}_v+
  \lambda_a w_a(\sigma_a)\overline{e}_a.
$$

$w$ 以 $\exp[-2(\sigma-0.5)^2]$ 为基础，减去调度网格上的最小值，再除以平移后的网格均值加微小常数。默认两项 $\lambda$ 都是 1。[日志中的分量已经乘过权重](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1714)。论文实验设置写的是 logit-normal 时间分布；本地 0.7.2 的训练采样从均匀数做上述有理变换，复现损失曲线时应按实际调度器记录。

## 一次首帧前向，十次动作更新

语言条件有自己的生命周期。[WanTokenizer](../../../lerobot/src/lerobot/policies/fastwam/wan/components.py#L91)按指定上限截断并补齐文本，编码器的词嵌入表要与词表匹配。[策略缓存](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L242)只保留最近一份提示及其上下文和掩码。指令顺序为 `A → B → A` 时，最后的 A 要重新编码。它与 [[algorithms/world/praxis|Praxis 的多条指令缓存]] 有不同的内存和命中条件。

从 [`predict_action_chunk`](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L309) 进入，策略先取当前拼图，再将批量拆成单样本调用。相同提示可复用[上一块的文本嵌入](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L228)，每个新块仍追加最新状态。传预计算上下文时要同时给掩码；[原生接口](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L1927)要求它与提示二选一。

```text
首帧 → VAE → 98 个视觉位置
逐层运行视频专家，保存每层首帧 K、V
将缓存整理成动作各层需要的条件
X ← 给定噪声，或按种子采样的 [1,32,7] 噪声
对每个相邻噪声级别 σk、σk+1：
    只从当前 X 建立动作查询和动作 K、V
    逐层用动作查询读取 [固定首帧 K、V；当前动作 K、V]
    X ← X + (σk+1 − σk) × 预测速度
拼回批量，输出 [B,32,7]
```

[缓存构建](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L867)逐层保留原生 K、V；[动作分支](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L984)只取联合掩码最后 32 行，得到 `[32,130]`。推理[从 1 向 0 排列移位后的时间点](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L37)，相邻差为负。若一维数据 $x=0.2$、噪声 $\epsilon=1.2$，理想速度为 1；所有步长之和为 $-1$，正好把 1.2 移到 0.2。这和 [[algorithms/world/jepa|VLA-JEPA]] 的时间方向相反。

策略默认[传入 10 步和种子 42](../../../lerobot/src/lerobot/policies/fastwam/configuration_fastwam.py#L258)，覆盖原生方法签名里的 20 步。论文中视频主干的单次前向在这里对应 [一次预填充和多次动作去噪](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L2170)。原生 `infer_action` 虽接收 `negative_prompt`、`text_cfg_scale`，这条循环每步只调用一次条件动作去噪器，并未合成正负两路速度。

### 省下了多少计算，又存下多少数据

用每层每头的稠密注意力分数位置数作比较，固定动作积分 10 步：

| 计算安排 | 分数矩阵元素总数 |
|---|---:|
| 假设每步重算全部 3 个视频位置和动作 | $10\times326^2=1{,}062{,}760$ |
| 假设每步只重算首帧和动作 | $10\times130^2=169{,}000$ |
| 本地默认：首帧一次，动作十次 | $98^2+10\times32\times130=51{,}204$ |

前两行是对照算法。表中只比较矩阵尺寸，实际耗时还包含投影、前馈层、文本和 VAE 编码。按 K、V 都为 BF16 的粗算，30 层首帧缓存约 34.45 MiB。但本地[视觉 K 经过三维旋转编码](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L439)后[显式返回 FP32](../../../lerobot/src/lerobot/policies/fastwam/wan/model.py#L61)。若 V 投影保留 BF16，实际缓存数据量应按

$$
30\times98\times3072\times(4+2)\ {\rm bytes}\approx51.68\ {\rm MiB}
$$

计算。默认 [`fp32_attention`](../../../lerobot/src/lerobot/policies/fastwam/wan/video_dit.py#L87)还会在算注意力时转换输入，编译分支会复制缓存以保留稳定缓冲区。两者都影响临时内存。批量推理逐样本调用核心，吞吐预算还要计入这层循环。

## 同一目录里的 Faster-WAM 改了哪一部分

[Ma 等的 Faster-WAM，arXiv:2608.02365](https://arxiv.org/abs/2608.02365)进一步追问：视频主干已运行一次，动作端每步还需要 30 层吗？直接只保留第一个动作块会让它只读视频第 1 层。为使浅层动作专家访问全部视频层，[`LiteKVFusion`](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L628)让每个动作层 $j$ 的每个头 $h$ 学习一组跨层权重：

$$
\beta_{jh\ell}=\operatorname{softmax}_{\ell}(\alpha_{jh\ell}),\qquad
(\widehat K_{jh},\widehat V_{jh})=\sum_{\ell=1}^{30}\beta_{jh\ell}(K_{\ell h},V_{\ell h}).
$$

一个动作层、24 个头只增加 $1\times24\times30=720$ 个标量。初值全零，各层初始权重为 $1/30$。融合每个动作块做一次；单层动作专家每次去噪只读一对融合结果。原生 30 层 K、V 与[堆叠求和的临时张量](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L690)在融合时仍占内存，处理层数的下降不能直接换算成相同比例的峰值显存下降。

`retracted_1d_rope` 先对融合的键去掉视频时空旋转。动作实际可见的首帧位于时间 0，重新施加一维时间旋转等价于恒等映射；[本地调用](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L942)只传视频频率和网格。`world_model_only_conditioning` 则移除动作端的文本交叉注意力，让语言和状态通过视频缓存进入动作端。[配置校验](../../../lerobot/src/lerobot/policies/fastwam/configuration_fastwam.py#L354)要求层数不同时启用融合，旋转调整也依赖融合。用标准 Fast-WAM 权重[初始化浅层版本](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L145)会保留可兼容的前几层并新建融合参数，需重新微调。

## 何时还会真的生成视频

[`select_action`](../../../lerobot/src/lerobot/policies/fastwam/modeling_fastwam.py#L364)在队列为空时预测整个动作块，默认执行 32 步。打开 `return_predicted_video` 后，先算完动作，再单独调用 [`infer_video`](../../../lerobot/src/lerobot/policies/fastwam/wan/modular.py#L2252) 对未来视频去噪和解码。默认 `action_conditioned=false`，这条视频路径会丢弃传入的动作；即使显示出的积木移进碗里，也可能只反映图像与指令条件下的预测。若任务要求动作生成显式读取预测的未来，参见 [[algorithms/world/longwam|Long-WAM 的 IDM 与 CoD]]。若更关心控制响应时间，先量清一次首帧预填充、动作积分和队列播放各占多少，再决定缩短推理步数还是执行步数。
