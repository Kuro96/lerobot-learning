# LaWAM：切断动作损失的梯度后，预测的视觉子目标还有什么用？
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/world/index|世界模型卷]] · [[algorithms/world/longwam|下一章：Long-WAM]]

让夹爪把积木推向盒口，未来图像里最有用的信息可能是积木相对边缘的位置。LaWAM 先预测这样一幅**空间特征图**，再让动作头看当前图与预测图之间的变化。默认的 `detach_future_feature=true` 截断一条反向传播路径，动作头在前向计算时仍然读取预测图。替换这幅图会改变动作条件，冻结生成它的参数则只改变训练时谁能更新。

[Chen 等的 LaWAM 论文](https://arxiv.org/abs/2606.15768)把这个接口分两阶段学出来。第一阶段用当前和未来观测反推动作的潜在表示，再让解码器根据当前特征和潜在动作预测未来。第二阶段学习只凭当前观测和指令产生潜在动作，使同一个解码器能在线工作。LeRobot 的 `lawam` 提供[原生权重加载、策略微调和推理](../../../lerobot/docs/source/lawam.mdx#L33)。先从第二阶段的一次微调前向看清三个不同的「动作」。

## 谁能看到示范的最后一帧

沿用 [LIBERO SFT 检查点](https://huggingface.co/jialei02/lawam-libero-sft-lerobot/blob/main/config.json)的例子：两台相机、每帧 $256\times256$、7 维动作、`action_horizon=8`。`image` 是主视角，`image2` 是腕部视角，`lam_image_feature` 选择 `image`。[角色校验](../../../lerobot/src/lerobot/policies/lawam/configuration_lawam.py#L197)保证每台相机恰有一个角色，世界模型的输入相机必须属于主视角。

[图像偏移](../../../lerobot/src/lerobot/policies/lawam/configuration_lawam.py#L260)把 `num_video_frames` 个采样点均匀布置在 0 到 `action_horizon-1` 之间并取整。默认两帧取 `[0,7]`，状态取 `[0]`，动作取 `[0,…,7]`。[数据集工厂](../../../lerobot/src/lerobot/datasets/factory.py#L64)分别解析这三组偏移。到处理器时，时间轴分流：

- [Qwen 输入](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L278)只取各相机的第 0 帧，连同指令构造多模态消息。
- [潜在动作模型（LAM）输入](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L438)取指定主相机，复制后按 ImageNet 通道统计量归一化。训练读 `primary_video`，推理读 `primary_image`。腕部末帧不会参与世界模型目标。
- [动作准备](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L414)把示范写入固定宽度和长度的 `actions`，同步创建逐元素的 `actions_mask`。标准训练入口要求的是这个复数字段。

```mermaid
flowchart TD
    O[当前多视角和指令] --> Q[Qwen3-VL]
    Q --> Z[策略预测的潜在动作]
    Q --> H[完整语义序列]
    I[当前主视角] --> X[当前 DINOv3 特征]
    F[示范末帧] --> Y[目标 DINOv3 特征]
    I --> T[冻结的逆动力学教师]
    F --> T
    T --> D[潜在动作蒸馏损失]
    Z --> D
    Z --> W[LaWM 解码器]
    X --> W
    W --> P[预测视觉子目标]
    P --> L[未来特征损失]
    Y --> L
    P -->|默认在此停止梯度| A[动作 DiT]
    X --> A
    H --> A
    N[加噪的机器人动作] --> A
    A --> R[动作速度损失]
```

图中的教师只提供蒸馏标签，真实末帧特征只用于监督。即使训练时已经有一幅完美的未来图，送给动作头的也始终是策略自己预测的子目标。这样动作头在训练时就能接触到预测误差。

## 三种动作和两组查询

| 对象 | 本例形状 | 由谁产生 | 用途 |
|---|---|---|---|
| 教师潜在动作 $z^\star$ | `[B,1,32]` | 当前与未来主视角的逆动力学编码器 | 蒸馏目标 |
| 策略潜在动作 $\hat z$ | `[B,1,32]` | Qwen 隐藏状态经查询聚合 | 驱动世界解码器 |
| 机器人动作 $a$ | `[B,8,7]` | 示范或动作头的最终输出 | 监督和控制 |

### 教师路径：`quantized` 保存的是连续向量

文件名 [`vjepa_encoder.py`](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/vjepa_encoder.py#L23) 容易引起误解。这里实际构造冻结的 DINOv3。它把 `[B,2,3,256,256]` 展成 `[2B,3,256,256]` **逐帧**编码，默认取隐藏状态索引 `-2`，去掉 1 个分类位置和 4 个寄存器位置，保留每帧 $16\times16=256$ 个 768 维特征，恢复成 `[B,2,256,768]`。两帧第一次显式交互发生在后续的[逆动力学编码器](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/lam_encoder.py#L105)中。

教师先把图像特征投影到 1024 维，加入时空位置编码。[查询先交叉读取全部 512 个图像位置](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/modules.py#L157)，随后与它们拼成 513 个位置，经过 24 层编码。默认模态掩码允许同模态互读，查询行可以读全部模态。最后只取末尾的查询输出并投影到 32 维。

[`get_latent_action`](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/lam_model.py#L125)将这个结果交给 `VAEQuantizer.inference`。尽管输出键叫 `quantized`，[当前实现](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/vq.py#L40)对查询求均值、归一化、线性映射后直接返回高斯后验均值 $\mu$。没有离散码本查找。训练蒸馏时，[教师输出会脱离梯度图并复制](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L449)，默认以均方误差拟合该连续目标。

### 时空位置编码的一处对称性

[逆动力学编码器](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/lam_encoder.py#L105)对配置中的完整帧数使用三维编码，单帧回退使用二维编码。[三维实现](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/pos_embs.py#L43)默认把 1024 维预算分成时间 512、行 256、列 256。三个向量分别从第 0 维写起，在末尾补零到 1024，再逐元素相加。用 $P_d$ 表示宽度为 $d$ 的正余弦编码，$Z$ 表示右侧补零：

$$
E(t,h,w)=Z(P_{512}(t))+Z(P_{256}(h))+Z(P_{256}(w)).
$$

因此前 256 维含三轴之和，接下来的 256 维只含时间，后 512 维没有额外位置项。在方形网格里，`(t,2,5)` 与 `(t,5,2)` 的**这份附加编码**相同。原因是行列用相同频率且逐元素相加。[二维解码器使用的版本](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/pos_embs.py#L93)同样从索引 0 开始相加。要区分这两个位置，还能依赖上游视觉特征本身携带的空间信息。若做位置消融，需区分原图编码器和这一级附加坐标。

### 策略路径：16 个占位符怎样得到一个潜在动作

[处理器恢复](../../../lerobot/src/lerobot/policies/lawam/latent_world/processor_utils.py#L45)按模型来源和版本载入文本处理器。若聊天模板只存在于分词器上，就将其传给外层处理器。随后把潜在动作占位符注册为特殊词元，查询实际 ID。这样，后面的分组逻辑可以在展开的序列中按一个 ID 寻找所有位置。

[消息顺序](../../../lerobot/src/lerobot/policies/lawam/latent_world/vlm_adapter.py#L74)是「主视角 → 指令和 8 个潜在动作查询 → 腕部图 → 策略提示和 8 个动作查询」。两组都使用 `<ACT_PH>`；[按出现顺序分组](../../../lerobot/src/lerobot/policies/lawam/latent_world/batch_utils.py#L25)后，分别注入两套可训练向量。前一组查询在因果语言主干里读到主视角和指令；后一组还可读腕部图。把相机从主视角改成腕部视角，会同时改变查询能用的证据与世界模型可选的输入。

[本地按配置保留 Qwen 语言主干前 16 层](../../../lerobot/src/lerobot/policies/lawam/vlas/qwen3vl.py#L84)。设完整输出为 $H\in\mathbb R^{B\times L\times2048}$。[`_run_vlm_stage`](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L414)只从第一组取出 `[B,8,2048]` 交给 [`VLMToLAMQFormer`](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L128)。后者用一个可学习的 32 维查询，通过 8 头交叉注意力读这 8 个位置，做残差、前馈和归一化，输出 $\hat z$。完整的 $H$ 则保留下来供动作专家读取。第二组查询只是 $H$ 的一部分，动作头还看得到其他有效位置。

因此 `num_action_queries=8`、`flow_action_num_queries=8`、`lam_num_queries=1` 各司其职。恰好预测 8 步动作与查询数量没有绑定关系。未来预测入口会[显式检查潜在动作的查询轴长度为 1](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L493)。

## 从 32 维运动描述恢复 256 个空间位置

记当前和目标特征为 $X,Y\in\mathbb R^{B\times256\times768}$。策略预测

$$
\widehat Y=D_\theta(X,\hat z).
$$

解码器[把 $X$ 投影到 1024 维并加二维位置编码](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/lam_decoder.py#L136)，把 $\hat z$ 单独投影到 `[B,1024]`。每个 [AdaLN 块](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/utils/lam_decoder.py#L61)用这个条件产生六组参数，注意力与前馈分支各用一套平移、缩放、门控。以注意力子层为例：

$$
U=(1+s(\hat z))\odot\operatorname{LN}(X_l)+b(\hat z),\qquad
X'_l=X_l+g(\hat z)\odot\operatorname{Attn}(U,U,U).
$$

同一组运动条件广播到所有空间位置。不同位置的输入包含各自的图像特征和附加坐标，自注意力又允许远距离的信息交换，所以一个全局向量也能引导不同位置产生不同变化。末层把特征投影回 768 维，返回 `[B,1,256,768]`，策略去掉单一时间维获得 $\widehat Y$。一次解码只给一个未来时刻的特征图。要判断积木中途是否绕过障碍，仅凭这一张终点特征图会丢失路径信息。

### 截断的是哪条梯度

[策略前向](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L652)按本地默认权重计算

$$
\mathcal L=
\mathcal L_{\rm flow}(a;H,X,\operatorname{sg}(\widehat Y))
+0.1\,\operatorname{MSE}(\widehat Y,Y)
+0.1\,\operatorname{MSE}(\hat z,z^\star).
$$

$\operatorname{sg}$ 保留输入数值，反传导数为零。假设三个原始分量依次为 0.30、0.80、0.20，则 `loss_total` 为 0.40。返回字典保留原始分量，`loss_vlm` 固定为零。这个零表示没有额外的语言建模损失；共享 Qwen 仍能从下列路径学习：

| 来源 | 默认可以沿哪些边更新 |
|---|---|
| 动作速度误差 | 动作专家、语义投影、完整 $H$ 所连接的可训练主干参数 |
| 未来特征误差 | 世界解码器、生成 $\hat z$ 的聚合模块和主干 |
| 蒸馏误差 | 生成 $\hat z$ 的聚合模块和主干；教师固定 |

[冻结策略](../../../lerobot/src/lerobot/policies/lawam/latent_world/runtime/freeze_policy.py#L88)先冻结 LAM，再按 `unfreeze_lam_decoder` 重新打开解码器参数。[`detach_future_feature`](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L526)只作用于送往动作头的那一份 $\widehat Y$。例如关闭该截断，即便解码器权重仍冻结，动作误差也可以通过它对输入的导数改变 $\hat z$。反过来，若保留截断并把 `perceptual_weight` 置零，解码器便失去了这两项对其参数的有效训练信号。

另两个开关的效果也不同。`enable_loss_distill=false` 跳过逆动力学教师，保留前向预测。`future_prediction=false` 则在[共享编码阶段](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L579)让 $\widehat Y=X$，未来特征损失置零。动作头此时收到两份当前特征，视觉序列的长度仍为 512。由此可以区分「预测质量」「动作梯度去向」和「动作头能否读到预测」三种实验问题。

## 动作专家交替看什么

[动作头](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L414)先把整个 $H$ 投影到 768 维，再将条件按 `[当前 X，预测 Ŷ，投影后的 H]` 拼成 `[B,512+L,768]`。默认 `flow_use_state=false`，`flow_num_target_vision_tokens=-1`，动作查询序列只有 50 个位置，每个 1024 维。实际喂给策略的关节状态在这套配置下会被[处理器忽略](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L450)。

[`AlternateVLDiT`](../../../lerobot/src/lerobot/policies/lawam/vlas/cross_attention_dit.py#L383)在同一条条件序列上换掩码。默认 `flow_attend_text_every_n_blocks=2`，16 层从 0 编号，每 4 层重复一次：

| 层 | 查询读取的内容 | 作用 |
|---|---|---|
| 0、4、8、12 | $H$ 中的有效位置 | 从语义与多视角上下文确定任务 |
| 1、5、9、13 | 有效动作位置 | 在动作时间轴上交换信息 |
| 2、6、10、14 | $X$ 与 $\widehat Y$ 的 512 个位置 | 对照当前布局与预测子目标 |
| 3、7、11、15 | 有效动作位置 | 把视觉变化传给其他动作位置 |

掩码与原始文本填充掩码取交集。实现把完整条件张量传入各交叉注意力层，变的是可见性。若取 $L=256$、批量 1，以 FP32 计，单份条件张量占 $(512+256)\times768\times4=2.25$ MiB，其中一幅预测图占 0.75 MiB，32 维潜在动作仅占 128 字节。默认[重复两次动作训练](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L679)后，拼接条件按同一精度约占 4.5 MiB。相比之下，256 像素的单张 RGB 图恰好也有 $3\times256^2=196{,}608$ 个标量，与 $256\times768$ 相同。计算节省的主要来源是只预测一个特征时刻、只解码一次，随后复用条件。

训练还有一项容易遗漏的代价：共享编码先提取主视频特征，蒸馏教师的 `get_latent_action` 内又调用一次视觉编码。上线时[推理入口](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L748)只为当前主图提取特征并解码一次，省去教师路径。与 [[algorithms/world/longwam|Long-WAM]] 的多步未来视频去噪相比，这里重复计算集中在动作专家。

## 50 个位置、8 个动作、两种时间

[配置映射](../../../lerobot/src/lerobot/policies/lawam/modeling_lawam.py#L139)把外层 `chunk_size=50` 传给内部 `action_horizon`，外层 `action_horizon=8` 传给内部 `effective_action_horizon`。因此训练时 `[B,8,7]` 会补成 `[B,50,32]`；默认只监督每条样本前 $8\times7=56$ 个标量。动作查询的时间掩码由每步是否有任一有效通道决定，损失则按逐元素掩码求均值。以 FP32 计，单份 `[50,32]` 占 6,400 字节，原始 `[8,7]` 仅 224 字节。即使有效动作很短，投影和大部分隐藏张量仍按 50 项分配。

这里有两个会改变实际监督量的边界：

1. [`_prepare_actions`](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L424)按输入张量的实际长度和宽度标记有效区，未合并数据集的 `pad.time.action`。如果回合末尾已经用重复值补满 8 步，重复部分仍落在有效区内。采样策略见 [[algorithms/training/sampling|时间窗与采样]]。
2. [速度损失](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L524)另乘 `embodiment_id != 0`。编号 0 对动作损失的分子和分母都无贡献，仍可参与未来特征和蒸馏监督。LIBERO 示例使用 25；编号还决定[按机器人类别选择的动作投影](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L69)。

**物理时间**告诉模型第 $i$ 个动作对应何时。[`build_time_grid`](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L45)取 $t_i=i/f$，从 0 编号；[训练处理器](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L563)从数据集 FPS 取得 $f$。在 20 Hz 下，第 7 项是 0.35 秒，完成 8 个控制周期用时 0.40 秒。换为 25 Hz 且仍取 8 步，第 7 项改为 0.28 秒。若意图维持 0.40 秒的控制周期总长，应配成 10 步，此时图像目标在 $9/25=0.36$ 秒，可对照[数据集偏移案例](../../../lerobot/tests/policies/lawam/test_lawam.py#L661)。

**流匹配时间**告诉模型当前动作混入多少噪声。默认每条轨迹[抽同一个时间](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L330)，令 $b\sim\mathrm{Beta}(1.5,1)$：

$$
\tau=0.999(1-b),\qquad x_\tau=(1-\tau)\epsilon+\tau a,\qquad v^\star=a-\epsilon.
$$

推理时[起始噪声](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L580)也按 `[B,50,32]` 准备，有效时间以外的部分清零。10 步 Euler 积分每次加 $0.1\hat v$ 并重新清零无效位置。默认引导系数为 1，每步算一次。若改用其他系数，第二路[仅把预测图换成可学习的占位特征](../../../lerobot/src/lerobot/policies/lawam/vlas/flowmatching_expert.py#L623)，保留当前图和语言；两路速度之差表示子目标带来的变化。默认训练丢弃概率为 0，改变引导系数前应核对检查点怎样训练了占位特征。

流头先返回 `[B,8,32]`，[策略包装器](../../../lerobot/src/lerobot/policies/lawam/modeling_lawam.py#L294)再裁到 `[B,8,7]`，`select_action` 按 `n_action_steps` 排队。LIBERO 配方[在反归一化前后分别处理夹爪](../../../lerobot/src/lerobot/policies/lawam/processor_lawam.py#L597)：先以 `>=0.5` 映射到 0 或 1，再用反归一化后的值与 `0.5` 做严格大于比较，产生 `-1/+1` 命令。换夹爪量纲时应重新核对这两个比较所在的空间。

## 从论文复现到本地检查点

[论文架构与物理时间附录](https://arxiv.org/abs/2606.15768)和发布权重有两处值得单独记录。论文把逆动力学编码器、解码器都写成 24 层；[本地配置](../../../lerobot/src/lerobot/policies/lawam/configuration_lawam.py#L87)与上面的 LIBERO 检查点均为编码器 24 层、解码器 12 层。重建权重结构时按检查点选层数。论文式 (6) 按 $T=\operatorname{round}(\Delta f)$ 对齐不同频率，时间标号从 1 开始；本地的有效长度显式配置，时间标号从 0 开始。迁移数据时需分别对齐动作长度、图像末帧和物理时间编码。

论文第一阶段还使用状态预测辅助项与 KL 正则。[本地 LAM 类保留状态预测头](../../../lerobot/src/lerobot/policies/lawam/lam_core/core/lam_model.py#L99)，策略微调的[总损失](../../../lerobot/src/lerobot/policies/lawam/vlas/lawam.py#L716)只组合动作、未来特征和潜在动作蒸馏三项。研究第一阶段的训练配方可查[上游 LaWAM](https://github.com/RLinf/LaWAM)。若部署目标是完全跳过未来表示的生成，可对照 [[algorithms/world/jepa|VLA-JEPA 的训练辅助目标]]；LaWAM 的取舍是多保留一次解码，让动作专家在每次去噪时都看得到预测的空间变化。
