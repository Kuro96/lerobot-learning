# LaWAM：潜在动作蒸馏与视觉子目标引导的流匹配

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/world/longwam|下一章：Long-WAM]]

LaWAM（[Chen 等，2026](https://arxiv.org/abs/2606.15768)）用潜在动作连接世界模型与机器人控制，根据当前观测和任务指令预测动作块末步的空间特征图。这幅预测图既接受示范末帧的监督，又在推理时作为**视觉子目标**，供流匹配动作专家在每一步积分中与当前特征对照。LeRobot 0.7.2 的 `lawam` 策略以 `LaWAMPolicy` 为入口，支持原生权重加载、策略微调与推理（[lawam.mdx#L33](../../../lerobot/docs/source/lawam.mdx#L33)）。

## 1. 输入输出与数据契约

以 [LIBERO SFT 检查点](https://huggingface.co/jialei02/lawam-libero-sft-lerobot/blob/main/config.json)为例，记批大小为 $B$。两台相机的图像分辨率均为 $256\times256$，其中 `image` 为主视角，`image2` 为腕部视角。每台相机恰有一个角色，潜在动作模型（LAM）所用的 `lam_image_feature` 必须选自主视角，本例取 `image`（[configuration_lawam.py#L197](../../../lerobot/src/lerobot/policies/lawam/configuration_lawam.py#L197)）。

训练样本以当前帧为时间原点，数据集分别解析图像、状态和动作的采样偏移。图像在 0 到 `action_horizon-1` 之间均匀取 `num_video_frames` 个采样点并取整。当预测长度为 8 步、默认采样 2 帧时，图像偏移为 `[0,7]`，状态偏移为 `[0]`，动作偏移为 `[0,…,7]`（[configuration_lawam.py#L260](../../../lerobot/src/lerobot/policies/lawam/configuration_lawam.py#L260)，[factory.py#L64](../../../lerobot/src/lerobot/datasets/factory.py#L64)）。

| 输入与去向 | 本例形状 | 预处理与可见范围 |
|---|---|---|
| 多视角图像与指令 → Qwen3-VL | 每路 `[B,3,256,256]` | 仅取各相机第 0 帧，与指令组成多模态消息（[processor_lawam.py#L278](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L278)） |
| 主视角图像 → LAM | 训练 `[B,2,3,256,256]`，推理 `[B,3,256,256]` | 复制主视角图像，按 ImageNet 通道统计量归一化。训练读取 `primary_video`，推理读取 `primary_image`；腕部末帧不参与未来特征监督（[processor_lawam.py#L438](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L438)） |
| 关节状态 → 动作专家 | 仅当前帧 | 默认 `flow_use_state=false`，即使批次包含关节状态，处理器也会忽略该输入（[processor_lawam.py#L450](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L450)） |
| 示范动作 → 动作专家 | `[B,8,7]` → `[B,50,32]` | 动作按数据集最小值和最大值归一化，沿时间和动作维度补零。标准训练入口读取复数字段 `actions` 及同形状的逐元素掩码 `actions_mask`（[processor_lawam.py#L414](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L414)） |

### 1.1 动作块的有效长度与补齐长度

本例每步动作有 7 个分量，策略一次预测 8 步，内部流匹配网络则为每条轨迹分配 50 个动作 token。外层策略和内部网络对 `action_horizon` 的定义不同，前者表示有效预测长度，后者表示补齐后的序列长度。两层配置的对应关系如下（[modeling_lawam.py#L139](../../../lerobot/src/lerobot/policies/lawam/modeling_lawam.py#L139)）：

| 外层配置 | 默认值 | 含义与内部对应项 |
|---|---|---|
| `action_horizon` | 8 | 有效预测步数，传给内部 `effective_action_horizon`，同时确定示范末帧的偏移 |
| `chunk_size` | 50 | 补齐后的步数，传给内部 `action_horizon` |
| `flow_action_dim` | 32 | 每步补齐后的动作维度，本例前 7 维对应机器人动作 |
| `n_action_steps` | 未指定时取 `action_horizon` | 每次规划后入队的步数，本例为 8，至多等于有效预测步数 |

### 1.2 物理时间与目标帧

训练处理器以数据集帧率为采样频率 $f$。动作从 0 编号，`build_time_grid` 给出第 $i$ 步的物理时间 $t_i=i/f$。目标帧对应末步命令的起始时刻，距动作块执行完毕还差一个控制周期。因此，频率从 20 Hz 提高到 25 Hz 时，若要维持 0.40 秒的执行时长，需将预测长度从 8 步改为 10 步（[processor_lawam.py#L563](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L563)，[flowmatching_expert.py#L45](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L45)）。

| 采样频率 | 有效步数 | 末步编号 | 目标帧相对时刻 | 完整动作块执行时长 |
|---|---:|---:|---|---|
| 20 Hz | 8 | 7 | $7/20=0.35$ 秒 | $8/20=0.40$ 秒 |
| 25 Hz | 8 | 7 | $7/25=0.28$ 秒 | $8/25=0.32$ 秒 |
| 25 Hz | 10 | 9 | $9/25=0.36$ 秒（[test_lawam.py#L661](../../../lerobot/tests/policies/lawam/test_lawam.py#L661)） | $10/25=0.40$ 秒 |

> [!NOTE] 末步目标帧为何落后执行时长一个周期
> 第 7 步图像是执行前 7 个控制周期（$a_0$ 至 $a_6$）后、下发 $a_7$ 之前的观测，因此相对时刻为 $(H-1)/f=\Delta-1/f$，比完整动作块执行时长 $\Delta=H/f$ 少一个周期。频率从 20 Hz 升至 25 Hz 并保持 $\Delta=0.40$ 秒时，目标帧时刻仍会由 0.35 秒前移至 0.36 秒；跨帧率迁移时，总执行时长与视觉子目标时刻无法同时保持不变。

## 2. 模型结构与信息流

LaWAM 分两个阶段学习潜在动作。第一阶段，逆动力学编码器根据当前与未来观测推断两帧之间的运动，世界模型解码器据此从当前特征预测未来特征。第二阶段，策略只凭当前观测和指令估计同一潜在动作，以便在执行时复用解码器。两种潜在动作描述整段运动，而机器人动作逐步指定控制命令。

| 表示 | 本例形状 | 来源 | 用途 |
|---|---|---|---|
| 教师潜在动作 $z^\star$ | `[B,1,32]` | 冻结的逆动力学教师读取主视角首末帧 | 提供蒸馏目标 |
| 策略潜在动作 $\hat z$ | `[B,1,32]` | 聚合 Qwen3-VL 中的潜在动作查询 | 调节世界模型解码器 |
| 机器人动作 $a$ | `[B,8,7]` | 示范轨迹或动作专家生成并裁剪后的动作块 | 提供动作监督或用于控制 |

在第二阶段的微调中，主视角末帧提供两种监督：它与当前帧共同确定教师潜在动作，其空间特征又是世界模型的预测目标。动作专家在训练和推理时都读取策略自行预测的子目标，因此训练时就能接触到未来特征的预测误差。下图给出了默认配置下三项损失与各分支的关系。

```mermaid
flowchart TD
    O[当前多视角和指令] --> Q[Qwen3-VL]
    Q --> Z[策略预测的潜在动作]
    Q --> H[完整语义序列]
    I[当前主视角] --> X[当前 DINOv3 特征]
    F[主视角示范末帧] --> Y[目标 DINOv3 特征]
    I --> T[冻结的逆动力学教师]
    F --> T
    T --> D[潜在动作蒸馏损失]
    Z --> D
    Z --> W[LaWM 解码器]
    X --> W
    W --> P[预测视觉子目标]
    P --> L[未来特征损失]
    Y --> L
    P -->|默认在此停止梯度| A[动作专家 DiT]
    X --> A
    H --> A
    N[带噪机器人动作] --> A
    A --> R[动作速度损失]
```

### 2.1 逐帧视觉编码与逆动力学教师

记当前主视角与示范末帧的空间特征为 $X,Y\in\mathbb R^{B\times256\times768}$。冻结的 DINOv3 将时间轴并入批维度，独立编码每一帧。两帧的特征首次发生显式交互是在逆动力学编码器中，此时单个查询可以同时读取两个时刻的全部图像 token（[vjepa_encoder.py#L23](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/vjepa_encoder.py#L23)，[lam_encoder.py#L105](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/lam_encoder.py#L105)）。

| 阶段 | 张量形状 | 计算过程 |
|---|---|---|
| 逐帧编码 | `[B,2,3,256,256]` → `[2B,3,256,256]` | 两帧共享 DINOv3 权重，默认读取隐藏状态索引 `-2` |
| 提取空间特征 | `[B,2,256,768]` | 去掉 1 个分类 token 和 4 个寄存器 token，每帧保留 $16\times16=256$ 个 768 维图像 token |
| 时空编码 | `[B,512,1024]` | 将特征投影至 1024 维，加入时空位置编码，展平时间轴与空间网格 |
| 查询聚合 | `[B,513,1024]` | 查询先通过交叉注意力读取 512 个图像 token，再拼接到序列末尾，经过 24 层编码。默认掩码允许同模态互读，查询可读取全部模态（[modules.py#L157](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/modules.py#L157)） |
| 查询输出 | `[B,1,32]` | 只取序列末尾的查询输出，投影至 32 维 |

> [!NOTE] 教师输出 `quantized` 的含义
> 教师通过 `get_latent_action` 调用 `VAEQuantizer.inference`，对查询取均值、归一化并线性映射。返回字段 `quantized` 保存的是连续高斯后验的均值 $\mu$，计算中没有离散码本查找。微调时，教师输出脱离计算图后再复制为蒸馏目标 $z^\star$（[lam_model.py#L125](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/lam_model.py#L125)，[vq.py#L40](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/vq.py#L40)，[lawam.py#L449](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L449)）。

### 2.2 时空位置编码

输入帧数与配置一致时，逆动力学编码器分别对帧序号 $t$、行号 $h$ 和列号 $w$ 编码，默认维度依次为 512、256 和 256。若多帧编码器只接收一帧，则回退到二维编码。记 $P_d$ 为 $d$ 维正余弦编码，$Z$ 表示在向量右侧补零至 1024 维，三维编码为（[lam_encoder.py#L105](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/lam_encoder.py#L105)，[pos_embs.py#L43](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/pos_embs.py#L43)）：

$$
E(t,h,w)=Z(P_{512}(t))+Z(P_{256}(h))+Z(P_{256}(w)).
$$

> [!NOTE] 行列互换时的对称性
> 三个向量均从第 0 维开始相加，前 256 维包含三轴之和，接下来的 256 维只含时间项，后 512 维为零。由于行列使用相同频率，方形网格上 `(t,2,5)` 与 `(t,5,2)` 的附加编码相同。解码器的二维编码也从第 0 维开始相加。上游视觉特征仍可区分这两个位置，因此位置消融应分别考察视觉编码器和这一级附加坐标（[pos_embs.py#L93](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/pos_embs.py#L93)）。

### 2.3 多模态查询与策略潜在动作

Qwen3-VL 的输入依次为主视角图像、任务指令与 8 个潜在动作查询、腕部图像、策略提示与 8 个动作查询。两组查询都使用占位符 `<ACT_PH>`，按出现顺序分组后分别注入两套可训练向量。由于语言主干采用因果注意力，两组查询均可读取主视角与指令，只有第二组能读取腕部图像（[vlm_adapter.py#L74](../../../lerobot/src/lerobot/policies/lawam/latent_world/vlm_adapter.py#L74)，[batch_utils.py#L25](../../../lerobot/src/lerobot/policies/lawam/latent_world/batch_utils.py#L25)）；这一排布使第一组查询与仅读主视角的逆动力学教师保持视觉信息源一致，同时保留腕部细节供动作专家读取。

语言主干默认保留 Qwen 的前 16 层。记展开后的序列长度为 $L$，完整隐藏状态为 $H\in\mathbb R^{B\times L\times2048}$。策略在 `_run_vlm_stage` 中取出第一组查询对应的 `[B,8,2048]` 张量用于估计潜在动作，同时保留完整的 $H$，使动作专家能够读取两组查询及其余所有有效 token（[qwen3vl.py#L84](../../../lerobot/src/lerobot/policies/lawam/vlas/qwen3vl.py#L84)，[lawam.py#L414](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L414)）。

潜在动作聚合模块 `VLMToLAMQFormer` 用一个可学习的 32 维查询，通过 8 头交叉注意力汇总第一组的 8 个隐藏状态，再经残差连接、前馈网络和归一化得到 $\hat z$。未来预测入口要求 $\hat z$ 的查询轴长度为 1。两组查询各占 8 个 token，机器人动作的预测步数则由 `action_horizon` 独立指定（[lawam.py#L128](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L128)，[lawam.py#L493](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L493)）。

| 查询配置 | 默认值 | 作用 |
|---|---:|---|
| `num_action_queries` | 8 | Qwen 第一组查询数，决定潜在动作聚合模块读取的 token 数 |
| `flow_action_num_queries` | 8 | Qwen 第二组查询数，决定腕部图像之后的动作查询数 |
| `lam_num_queries` | 1 | 逆动力学编码器的查询数，与机器人动作块的预测步数独立 |

> [!NOTE] 占位符识别与相机角色
> 文本处理器按模型来源和版本加载。若仅分词器保存了聊天模板，外层处理器会沿用该模板。注册 `<ACT_PH>` 为特殊 token 后，处理器按其实际 ID 在展开的序列中定位全部占位符。将一台相机从主视角改为腕部视角，既会使第一组查询失去该路图像，也会缩小 LAM 可选的相机范围（[processor_utils.py#L45](../../../lerobot/src/lerobot/policies/lawam/latent_world/processor_utils.py#L45)）。

### 2.4 视觉子目标的条件解码

潜在动作 $\hat z$ 概括整段运动，当前特征 $X$ 则保留物体在空间中的分布。以将积木推向盒口为例，动作专家需要根据积木与盒口边缘的相对位置确定推动方向。世界模型（LaWM）的解码器 $D_\theta$ 将运动条件作用于当前特征图的每个空间 token，预测末帧特征 $\widehat Y$：

$$
\widehat Y=D_\theta(X,\hat z).
$$

解码器将 $X$ 投影至 1024 维并加入二维位置编码，同时将 $\hat z$ 单独投影为 `[B,1024]`。每个自适应层归一化（AdaLN）块据此生成六组参数，注意力与前馈分支各使用一组缩放、平移和门控向量。记第 $l$ 层输入为 $X_l$，以注意力子层为例（[lam_decoder.py#L136](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/lam_decoder.py#L136)，[lam_decoder.py#L61](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/lam_decoder.py#L61)）：

$$
U=(1+s(\hat z))\odot\operatorname{LN}(X_l)+b(\hat z),\qquad
X'_l=X_l+g(\hat z)\odot\operatorname{Attn}(U,U,U).
$$

缩放、平移和门控向量沿空间轴广播。各处的图像特征与坐标不同，自注意力又能在远距离的图像区域之间交换信息，所以同一运动条件可以引起不同的局部变化。末层将特征投影回 768 维，返回 `[B,1,256,768]`。策略去掉长度为 1 的时间轴后得到 $\widehat Y$，其中只包含一个未来时刻的信息。

> [!NOTE] 32 维全局条件与局部空间变化之间的瓶颈
> $\hat z$ 仅含 32 个标量，却要条件生成含 $256\times768=196{,}608$ 个标量的末帧特征图 $\widehat Y$（压缩比 $1:6144$），且经 AdaLN 沿 256 个空间位置相同广播。解码器依赖当前特征 $X$ 提供的物体布局与层内自注意力，将全局运动码映射为局部区域位移；该单帧瓶颈也决定了 $\hat z$ 难以表达脱离 $X$ 线索的新出现细节或中途绕行路径。

### 2.5 动作专家的交替注意力

动作专家将完整的 $H$ 投影至 768 维，按当前特征 $X$、预测特征 $\widehat Y$、投影后的 $H$ 的顺序拼接成 `[B,512+L,768]` 的条件序列。默认 `flow_use_state=false`、`flow_num_target_vision_tokens=-1`，因此查询序列仅由 50 个带噪动作 token 组成，隐藏维度为 1024（[flowmatching_expert.py#L414](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L414)）。

动作专家 `AlternateVLDiT` 在偶数层使用交叉注意力，在奇数层使用动作自注意力。各交叉注意力层接收同一条完整条件序列，按层选择视觉或语义掩码，再与原始填充掩码取交集。默认 `flow_attend_text_every_n_blocks=2`，16 层从 0 编号，每 4 层重复一次下列模式（[cross_attention_dit.py#L383](../../../lerobot/src/lerobot/policies/lawam/vlas/cross_attention_dit.py#L383)）：

| 层编号 | 可读取的内容 | 作用 |
|---|---|---|
| 0、4、8、12 | $H$ 中的有效 token | 结合指令与多视角上下文确定任务 |
| 1、5、9、13 | 有效动作 token | 在各动作步之间交换任务信息 |
| 2、6、10、14 | $X$ 与 $\widehat Y$ 的 512 个空间 token | 对照当前布局与视觉子目标 |
| 3、7、11、15 | 有效动作 token | 将视觉变化传递给其他动作步 |

> [!NOTE] 交叉注意力为何按层拆分视觉与语义
> 16 层中，语义交叉注意力占 4 层、视觉交叉注意力占 4 层、动作自注意力占 8 层。虽然条件序列统一拼接为 $[X,\widehat Y,\operatorname{proj}(H)]$ 以复用同一套键值投影，但按层掩码可将定长 512 个视觉 token 与变长 $L$ 个语义 token 的 softmax 归一化彼此隔离，再借夹在中间的奇数层动作自注意力在各动作步之间融合两路信息。

## 3. 训练目标与损失细节

### 3.1 流匹配时间与动作速度监督

物理时间 $t_i$ 描述动作在控制序列中的执行时刻，流匹配时间 $\tau$ 描述带噪动作沿插值路径的进度。默认每条轨迹独立抽取一个标量 $b\sim\mathrm{Beta}(1.5,1)$，同一轨迹的各步共享 $\tau$。记 $\epsilon$ 为与补齐后的示范动作 $a$ 同形状的标准高斯噪声，则插值状态与目标速度分别为（[flowmatching_expert.py#L330](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L330)）：

$$
\tau=0.999(1-b),\qquad x_\tau=(1-\tau)\epsilon+\tau a,\qquad v^\star=a-\epsilon.
$$

> [!NOTE] 噪声时间分布偏置与流向约定
> 由 $b\sim\mathrm{Beta}(1.5,1)$ 可得 $\mathbb E[\tau]\approx 0.40$，约 $64.7\%$ 的训练样本落在 $\tau<0.5$ 的高噪声区间，使训练算力偏向决定轨迹走向的早期积分阶段；上界 $0.999$ 则避免网络在 $\tau=1$ 处直接看到零噪声动作。此处约定 $\tau=0$ 为纯噪声并正向积分，与下一章 [[algorithms/world/longwam|Long-WAM]] 的 $\sigma:1\to0$ 反向积分约定相反。

当 $\tau$ 从 0 增至 1 时，$x_\tau$ 从噪声移向示范动作。训练时，只要某一步有任一有效通道，该步就能参与动作自注意力。速度损失则逐元素计算预测速度 $\hat v$ 与 $v^\star$ 的平方误差，将掩码选出的误差之和除以全批有效标量数，分母下限为 1。本例每条完整示范的有效区为前 8 步的前 7 维，共 $8\times7=56$ 个标量（[flowmatching_expert.py#L524](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L524)）。

> [!WARNING] 回合末尾的补齐与机器人编号
> 1. **时间补齐**：`_prepare_actions` 按输入张量的实际步数和动作维度生成 `actions_mask`，未合并数据集的 `pad.time.action`。若回合末尾已用重复值补足 8 步，重复部分也会计入监督（[processor_lawam.py#L424](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L424)，参见 [[algorithms/training/sampling|时间窗与采样]]）。
> 2. **机器人编号**：`embodiment_id` 决定按机器人类别选用的动作投影，LIBERO 示例取 25。速度损失的掩码还要乘以 `embodiment_id != 0`，因此编号为 0 的样本对该项的分子和分母均无贡献，仍可参与未来特征和蒸馏监督（[flowmatching_expert.py#L69](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L69)）。

### 3.2 联合损失与梯度路径

微调同时约束机器人动作的速度、末帧的空间特征和策略预测的潜在动作。后两项默认都采用均方误差，权重 `perceptual_weight` 与 `lam_encoder_distill_weight` 均为 0.1。记 $\operatorname{sg}$ 为停止梯度算子，它在前向计算中保留输入数值，反向传播时导数为零。默认总损失为（[lawam.py#L652](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L652)）：

$$
\mathcal L=
\mathcal L_{\rm flow}(a;H,X,\operatorname{sg}(\widehat Y))
+0.1\,\operatorname{MSE}(\widehat Y,Y)
+0.1\,\operatorname{MSE}(\hat z,z^\star).
$$

例如，若三项原始损失依次为 0.30、0.80 和 0.20，则 `loss_total` 为 $0.30+0.1\times0.80+0.1\times0.20=0.40$。返回字典保留各项加权前的数值。`loss_vlm` 固定为零，表示微调没有额外的语言建模损失，Qwen 主干仍可通过下列路径获得梯度。

| 损失项 | 默认反向传播路径 | 可更新的参数 |
|---|---|---|
| 动作速度误差 | 从动作专家经语义投影回传至完整的 $H$ | 动作专家、语义投影与主干中的可训练参数 |
| 未来特征误差 | 从 $\widehat Y$ 经世界模型解码器回传至 $\hat z$ | 解码器、潜在动作聚合模块与主干中的可训练参数 |
| 潜在动作蒸馏误差 | 从 $\hat z$ 回传至第一组查询的隐藏状态 | 潜在动作聚合模块与主干中的可训练参数；教师固定 |

> [!NOTE] 为何默认截断子目标梯度却不能在推理时省略解码
> 默认 `detach_future_feature=true` 防止权重高出 10 倍的动作速度损失把 $\widehat Y$ 拉离冻结 DINOv3 的特征流形（主干仍可通过 $H$ 接收动作梯度）。但截断梯度不等于移除前向依赖：动作专家在训练期读取的始终是解码器预测的 $\widehat Y$ 而非真值 $Y$，若部署时跳过解码，其视觉交叉注意力输入会偏离训练分布。

**停止梯度只作用于传给动作专家的那一份 $\widehat Y$**。默认 `detach_future_feature=true` 时，动作速度误差仍可经 $H$ 更新主干，未来特征误差也仍可训练解码器。若保持这一设置并将 `perceptual_weight` 置零，解码器就会同时失去动作速度误差和未来特征误差提供的训练信号（[lawam.py#L526](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L526)）。

> [!NOTE] 参数冻结与输入梯度
> 参数冻结决定优化器可以更新哪些权重。策略先冻结整个 LAM，默认再按 `unfreeze_lam_decoder=true` 解冻解码器。若保留冻结的解码器并关闭梯度截断，动作速度误差仍可通过解码器对输入的导数回传至 $\hat z$，从而更新产生潜在动作的网络（[freeze_policy.py#L88](../../../lerobot/src/lerobot/policies/lawam/latent_world/runtime/freeze_policy.py#L88)）。

## 4. 推理与闭环执行

### 4.1 子目标复用与 Euler 积分

每次重规划时，策略从当前多视角图像和指令计算 $H$ 与 $\hat z$，用 DINOv3 编码当前主视角，再解码一次得到 $\widehat Y$。动作专家在整个积分过程中复用这些条件。默认引导系数为 1，10 步显式 Euler 积分每步计算一次速度，沿正时间方向加上 $0.1\hat v$，并将有效时间范围以外的动作重新清零（[lawam.py#L748](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L748)，[flowmatching_expert.py#L580](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L580)）。

```text
predict_action_chunk(当前多视角图像, 指令, 采样频率, 机器人编号):
    H, ẑ ← 编码图文并聚合第一组查询
    X ← DINOv3(当前主视角图像)
    Ŷ ← 世界模型解码器(X, ẑ)
    条件序列 ← 拼接(X, Ŷ, 语义投影(H))
    物理时间网格 ← [i / 采样频率，i = 0, ..., 49]
    有效掩码 ← 图文填充掩码与仅前 8 步有效的动作掩码
    x ← 标准高斯噪声 [B, 50, 32]
    x[:, 8:, :] ← 0
    for j = 0, ..., 9:
        τ ← j / 10
        v̂ ← 动作专家(x, τ, 物理时间网格, 条件序列, 有效掩码, 机器人编号)
        x ← x + 0.1 × v̂
        x[:, 8:, :] ← 0
    动作块 ← x[:, :8, :]                 # [B, 8, 32]
    return 动作块[:, :, :7]             # [B, 8, 7]
```

> [!NOTE] 引导系数与占位特征
> 当 `flow_cfg_guidance_scale` 取值不等于 1 时，每步积分还要计算第二路速度。该分支只将 $\widehat Y$ 替换为可学习的占位特征，保留当前图像与语言条件。两路速度之差反映替换子目标对动作的影响。默认训练丢弃概率 `flow_cfg_drop_prob=0`，调整引导系数前应核对检查点训练时占位特征是否获得过监督（[flowmatching_expert.py#L623](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L623)）。

### 4.2 动作裁剪与执行队列

流匹配动作头先按有效步数截取 `[B,8,32]`，外层策略的 `predict_action_chunk` 再按机器人动作维度裁至 `[B,8,7]`。单步接口 `select_action` 在队列为空时预测整块，将前 `n_action_steps` 步入队，每个控制周期返回一步。若在 20 Hz 下执行全部 8 步，策略每 0.40 秒才根据新观测更新一次视觉子目标（[modeling_lawam.py#L294](../../../lerobot/src/lerobot/policies/lawam/modeling_lawam.py#L294)）。

> [!WARNING] LIBERO 夹爪命令的两次阈值判断
> LIBERO 配方先在归一化空间将夹爪分量按 `>=0.5` 映射为 1 或 0，再对动作反归一化。此后，夹爪值严格大于 `0.5` 时输出 `+1`，否则输出 `-1`。两次比较对等号的处理不同，且阈值分属两个数值空间，迁移夹爪量纲时需分别核对（[processor_lawam.py#L597](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L597)）。

## 5. 实现细节、局限与实验对照

### 5.1 论文与发布检查点的差异

复现 [LaWAM 论文](https://arxiv.org/abs/2606.15768)时，网络层数应与待加载的检查点一致，训练目标则需按训练阶段区分。跨帧率迁移还涉及动作步数、目标图像的末帧偏移和动作的物理时间编码。即使两段轨迹的总时长相同，采用不同的时间编号起点也会使同一步对应的时刻相差一个采样周期。

| 对照项 | 论文 | LeRobot 0.7.2 与 LIBERO SFT 检查点 |
|---|---|---|
| 世界模型层数 | 逆动力学编码器与解码器均为 24 层 | 编码器 24 层、解码器 12 层（[configuration_lawam.py#L87](../../../lerobot/src/lerobot/policies/lawam/configuration_lawam.py#L87)） |
| 物理时间 | 式 (6) 按目标时长 $\Delta$ 和频率 $f$ 计算 $T=\operatorname{round}(\Delta f)$，从 1 开始编号 | 显式配置有效动作步数，从 0 开始编号 |
| 训练目标 | 第一阶段还使用状态预测辅助项与 KL 正则，训练配方见[上游 LaWAM](https://github.com/RLinf/LaWAM) | LAM 保留状态预测头，策略微调仅组合动作速度、未来特征与潜在动作蒸馏三项损失（[lam_model.py#L99](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/lam_model.py#L99)，[lawam.py#L716](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L716)） |

### 5.2 张量规模与计算开销

以批大小 $B=1$、语义序列长度 $L=256$ 为例，一幅预测特征图有 $256\times768$ 个标量，恰好与一幅 RGB 图像的 $3\times256^2=196{,}608$ 个标量相同。虽然潜在动作只有 32 维，动作专家实际读取的是解码后的整幅特征图。下表统一按 FP32 估算各张量的存储量。

| 张量 | 形状或计算方式 | 存储量 |
|---|---|---:|
| 潜在动作 | `[1,32]` | 128 字节 |
| 单幅预测特征图 | `[256,768]` | 0.75 MiB |
| 单份条件序列 | `[768,768]` | $(512+256)\times768\times4\,\mathrm{B}=2.25\,\mathrm{MiB}$ |
| 动作训练中重复两次的条件序列 | `repeated_diffusion_steps=2` | 4.5 MiB |
| 原始示范动作 | `[8,7]` | 224 字节 |
| 补齐后的动作 | `[50,32]` | 6,400 字节 |

训练时，共享编码阶段先提取主视角视频特征，蒸馏教师又在 `get_latent_action` 中对视频编码一次。动作训练默认沿批维度重复两份条件、示范和掩码，分别采样噪声与流匹配时间。即使只有 8 个有效动作步，输入投影和大部分隐藏张量仍按 50 个动作 token 分配（[lawam.py#L679](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L679)）。

> [!NOTE] 重复采样条件与补齐步数的算力取舍
> `repeated_diffusion_steps=2` 仅沿批维复制动作专家输入（条件由 2.25 MiB 增至 4.5 MiB），将一次昂贵的图文与解码器前向分摊给两组独立噪声采样，以低于加倍批大小的代价降低流匹配方差。同时，有效动作仅占补齐张量的 $56/1600=3.5\%$，按 50 步分配是为保持跨构型检查点的形状兼容。

推理时省去逆动力学教师，只预测一个未来时刻并复用一次解码的结果。与 [[algorithms/world/longwam|Long-WAM]] 对未来视频进行多步去噪相比，LaWAM 的重复计算集中在动作专家。单幅子目标也限制了可表达的路径信息：积木从障碍物两侧绕行都可能到达盒口，仅凭终点特征图难以区分中途经过的路线。

### 5.3 视觉子目标的消融对照

评估视觉子目标时，可以分别考察教师监督对预测质量的影响、动作损失的反向传播路径，以及动作专家对预测特征的依赖。前两项改变训练信号，第三项直接改变动作专家读取的视觉内容。以默认配置为基准，每次改变一个开关，可得到以下对照（[lawam.py#L579](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L579)）：

| 配置变化 | 训练信号的变化 | 动作专家读取的视觉条件 |
|---|---|---|
| `enable_loss_distill=false` | 跳过逆动力学教师与蒸馏损失，保留未来特征监督 | 当前特征与预测子目标 |
| `detach_future_feature=false` | 允许动作速度误差经子目标回传至解码器及其输入 | 当前特征与预测子目标 |
| `future_prediction=false` | 令 $\widehat Y=X$，未来特征损失置零 | 两份当前特征，视觉序列仍有 512 个 token |

若目标是考察推理时子目标本身的作用，可固定模型权重、当前观测与初始噪声，比较使用预测特征和重复当前特征时生成的动作块；其中 `future_prediction=false` 用重复的 $X$ 占位而非删去 256 个 token，是为了在消融中保持视觉序列长度与计算量不变，并不会降低动作专家的视觉交叉注意力开销。若部署时希望完全省去未来表示的生成，可对比阅读 [[algorithms/world/jepa|VLA-JEPA 的训练辅助目标]]。LaWAM 在每次重规划时保留一次解码，使动作专家在各步积分中都能利用预测的空间变化。
