# X-VLA：换一台机器人，32 个软提示能改变什么？
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/dm05|下一章：DM0.5]]

把同一张图、同一句“夹起杯子”和同一条关节向量交给两个域，令 `domain_id` 分别为 0、1。即使把 `len_soft_prompts` 设为 0，模型仍有途径给出不同动作。原因在于同一个域编号还选择了动作输入矩阵和输出矩阵。反过来，如果两个数据集都经过默认处理器写成域 0，即使设置了 30 个可选域，模型用到的仍是同一行提示。

[X-VLA 论文](https://arxiv.org/abs/2510.10274)讨论用可学习的连续提示适配不同机体。LeRobot 的实现把这个问题拆成三个具体决定：域编号从哪来，视觉和动作在何处汇合，哪些输出分量有物理含义。以下沿 [`XVLAPolicy.forward`](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L435) 走一次训练，再用相同条件生成一块动作。

## 域编号先于软提示

[标准处理器](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L63)分词、把图像转成浮点数并按 ImageNet 统计量归一化，再调用 `XVLAAddDomainIdProcessorStep`。它从观测推断批大小，直接写入 `[domain_id] * B`，默认值为 0。模型的 [`_get_domain_id`](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L387) 则先查配置指定的 `domain_feature_key`，其次读 `domain_id`，缺省仍取全零。高维候选值按样本展平后只取第一项。

因此，多域训练要沿处理器**输出**核对编号。例如希望同批两个样本分别用 3、7 号域，可以让独立的 `domain_feature_key` 在最终批次中保留 `[3,7]`。只在原始补充数据里写 `domain_id=[3,7]`，会被[默认写入步骤](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L374)覆盖。默认 30 个域的有效索引为 0 到 29，域表按整数查找，任务文本本身不负责选域。

模型保留三类域参数：

| 参数 | 默认形状或作用 | 切换域时发生什么 |
|---|---|---|
| `soft_prompt_hub` | `[30,32×1024]` | 每个样本读出 32 个 1024 维向量 |
| `action_encoder` / `action_decoder` | 每域一套输入、输出仿射映射 | 分别决定状态、时间、动作如何进入共享层，以及共享表示如何变回动作 |
| `vlm_proj` / `aux_visual_proj` | 默认各自共享 | 开启 `use_hetero_proj` 后，这两处也按域选矩阵 |

[`DomainAwareLinear`](../../../lerobot/src/lerobot/policies/xvla/soft_transformer.py#L215) 把整块权重拉平存在嵌入表里，查表后恢复成 `[B,I,O]`，对 `[B,T,I]` 做批量矩阵乘法，偏置在时间轴广播。按[本地配置默认值](../../../lerobot/src/lerobot/policies/xvla/configuration_xvla.py#L90)，`ee6d` 的输入宽度是动作 20、状态 32、时间 32，合计 84。每个域的动作编码器有 $84\times1024+1024=87\,040$ 个参数，解码器有 $1024\times20+20=20\,500$ 个，软提示有 $32\times1024=32\,768$ 个。仅更新提示和连同两端投影一起更新，对新机体的适配能力与参数量都不同。[参数构造](../../../lerobot/src/lerobot/policies/xvla/soft_transformer.py#L321)

## 主相机和腕部相机走两条路

`_prepare_images` 按配置顺序筛出批次中实际存在的相机。若带时间轴，只取最后一帧。启用等比例缩放和填边时先统一尺寸，再堆成 `[B,V,3,H,W]`，缺少的视角在**末尾**补零，另有 `[B,V]` 布尔掩码。若主相机缺失、腕部相机仍在，腕部相机会移到位置 0。这会改变融合路径，尽管最终的 $V$ 保持不变。[图像准备](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L355)

设每幅图产生 $P$ 个宽度为 $F$ 的视觉向量，分词后长度为 $L$。Florence-2 的语言解码器在[模型初始化](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L91)时被移除。[`forward_vlm`](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L160) 做以下变换：

1. 展平批次和视角轴，只对掩码为真的图片运行视觉塔，再把结果填回 `[B,V,P,F]` 的零张量。整批有效图像总数为 0 时抛错。
2. 第 0 路图像与指令词嵌入拼成 `[B,P+L,F]`，通过 Florence-2 语言编码器。这里现场构造全 1 注意力掩码，因此分词补齐位置也参与编码。
3. 其余视角直接重排为 `[B,(V-1)P,F]`，等到策略 Transformer 才同指令交互。缺失视角在视觉塔前被跳过，恢复后的零位置仍占序列长度；后续投影偏置和位置嵌入可使这些位置产生非零特征。

动作端将同一个本体状态和正弦时间向量复制到未来每一步。若有 $T$ 个动作，策略 Transformer 的输入顺序如下：

```text
[ T 个动作位置 | P+L 个主图与文字位置 | (V−1)P 个辅助图位置 ] + 位置嵌入
                         ↓ 在末尾追加
[ 上述全部位置 | S 个域软提示 ] → 24 层双向自注意力 → 只解码最前 T 项
```

先检查 $T+VP+L\leq\texttt{max_len_seq}$，再加软提示，所以真正参与注意力的长度多出 $S$。双向注意力使排在末尾的提示能在第一层就影响动作。提示没有加前面那张绝对位置表；每个向量由查表结果中的不同切片给出。见[序列构造](../../../lerobot/src/lerobot/policies/xvla/soft_transformer.py#L375)与[注意力计算](../../../lerobot/src/lerobot/policies/xvla/soft_transformer.py#L126)。

**算例。** 设 $T=32,V=3,L=64,S=32$，假设视觉塔每视角返回 $P=100$ 个位置。位置表覆盖 396 项，注意力处理 428 项，默认 16 头、每头 64 维。如果每视角改为 140 项，位置表需覆盖 516 项，超过默认 512。此时把软提示从 32 减到 8 仍会触发长度错误。应检查实际图像编码长度、保留的视角数和分词长度。

## 为什么训练看到了噪声，损失却和干净动作比较

设经过处理器的动作目标为 $A$，噪声为 $\epsilon$。批量大小为 $B$ 时，每批只抽一个均匀偏移 $u$，样本 $b$ 的时间为

$$
t_b=(u+b/B)\bmod(1-10^{-5}),\qquad X_t=t\epsilon+(1-t)A.
$$

例如 $B=4,u=0.1$ 时，四个时间约为 0.10、0.35、0.60、0.85。这样同批动作分布在不同噪声强度上。模型拿到 `action_space.preprocess` 处理过的状态与 $X_t$，直接输出干净动作估计 $\widehat A$，交给 `compute_loss(pred_action, action)`。这和 [[algorithms/vla/groot|GR00T 的速度目标]] 在输出含义和噪声端点上都有差别。[训练插值](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L209)

包装器把标签补齐或截断为 `[B,chunk_size,dim_action]`，将动作空间返回的所有损失直接相加。时间上短缺的部分由零填充，这条路径没有把 `pad.time.action` 传给损失函数。若 32 步里只有 24 步是真实标签，后 8 步仍会影响均值。通道的有效性由各动作空间自己定义。[目标整理和求和](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L410) · [时间补齐](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L627)

### 同样是 20 维，梯度可以完全不同

默认 [`ee6d`](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L113) 每臂占 10 维：位置 3、旋转 6、夹爪 1。索引从 0 开始，两臂夹爪位于 9、19。输入端把状态和带噪动作的这两个通道清零，标签保留。夹爪在训练时用 logits，推理结束后做 sigmoid。记每臂的位置和旋转均方误差为 $E^p_j,E^r_j$，夹爪二元交叉熵为 $C_j$，则

$$
\mathcal L=500(E^p_1+E^p_2)+10(E^r_1+E^r_2)+\tfrac12(C_1+C_2).
$$

若两臂每个位置分量误差均为 0.01，旋转分量误差均为 0.1，两夹爪 logits 均为 0，则损失为 $0.1+0.2+\ln 2\approx0.9931$。位置单位若从米改为毫米而保持同一倍率，位置平方项将放大一百万倍。夹爪采用二元交叉熵时还应检查归一化后的标签是否在 $[0,1]$ 内。不同控制器的旋转和夹爪约定见 [[algorithms/training/actions|动作表示]]。

| `action_mode` | 模型宽度 → 返回宽度 | 训练与推理的关键差异 |
|---|---|---|
| [`joint`](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L175) | 14 → 14 | 夹爪 6、13 输入置零，平均二元交叉熵乘 0.1；其余关节一起算 MSE |
| [`agibot_ee6d`](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L220) | 20 → 20 | 位置与旋转沿用上述分组，夹爪 MSE 乘 10，保留输入夹爪，输出连续值 |
| [`franka_joint7`](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L270) | 20 → 7 | 只监督、返回最前 7 项 |
| [`auto`](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L345) | `max_action_dim` → 实际宽度 | 从动作特征取真实宽度，仅对前缀算 MSE；要保证模型宽度足够容纳真实通道 |
| [`so101_bimanual`](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L488) | 20 → 12 | 全 12 维、左 6 维、右 6 维、两夹爪各算一项 MSE，夹爪输出再做 sigmoid |

最后一行尤其值得手算。设只有一个时刻、一个样本，一个普通关节误差为 1，其余为 0，总损失为 $1/12+1/6=0.25$。换成夹爪误差为 1，还会多出 $1/2$，总计 0.75。`left_arm_loss` 和 `right_arm_loss` 都参与反向传播。另一个容易碰到的边界是该模式的[状态补齐](../../../lerobot/src/lerobot/policies/xvla/action_hub.py#L468)：只接收 12 或 20 维并产出 20 维。策略已先按 `max_state_dim` 整理状态，编码器也按该值建层，因而这一组合应对齐到 20；保留默认 32 会在动作空间中报错。`ee6d` 同样要让状态向量容纳索引 19，直接关闭本体状态会使清零操作越界。

## 推理复用哪一份噪声

[`generate_actions`](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L252) 先算一次图文特征，抽一次 `[B,T,D]` 噪声，令估计值初始为零。默认迭代 10 次，传入小于 1 的步数会被提升到 1。下列伪代码保留了更新式中最重要的依赖：

```text
ε ← 固定的初始噪声
估计 ← 0
对 i 从 N 递减到 1：
    t ← i / N
    X ← t × ε + (1 − t) × 估计
    状态输入, 动作输入 ← 本动作空间的预处理(状态, X)
    估计 ← Transformer(域, 图文特征, 状态输入, 动作输入, t)
返回 本动作空间的后处理(估计)
```

令 $N=2$，单个连续通道初始噪声为 0.8。第一轮输入 0.8，若预测 0.2，则第二轮输入为 $0.5\times0.8+0.5\times0.2=0.5$。最终使用第二轮预测值。整个循环反复混合同一个噪声端点和最新的干净动作估计；直接改成累加网络输出会把位置估计当速度。`predict_action_chunk` 返回整块，`select_action` 在队列空时取前 `n_action_steps` 步，`reset` 清队列。[队列入口](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L445)

## 迁移一个检查点时，先查哪几项

**看实际处理器。** 本地 `XVLAConfig` 默认块长 32、分词长度 64、状态宽度 32，通用归一化映射为 `IDENTITY`。作为对照，[公开基础模型配置](https://huggingface.co/lerobot/xvla-base/blob/cdb7964e4fe842935d671bfab5a5ebe00a96648c/config.json)列出块长 30、状态上限 20、动作 `MEAN_STD` 和分词上限 1024；其[保存的预处理器](https://huggingface.co/lerobot/xvla-base/blob/cdb7964e4fe842935d671bfab5a5ebe00a96648c/policy_preprocessor.json)却按 50 分词。若按配置重新构造并填到 1024，光文本就会超过 512 的位置表。复现时应把权重和处理器固定到同一修订，跟踪最终 `input_ids.shape`。

**看参数名。** [冻结开关](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L127)默认允许训练视觉、语言、策略层和提示。关闭 `train_policy_transformer` 会冻结其中除提示外的策略参数；`freeze_vision_encoder` 控制视觉塔，`freeze_language_encoder` 同时控制语言编码器和共享词嵌入，视觉语言投影还需单独核对。[专用 AdamW](../../../lerobot/src/lerobot/optim/optimizers.py#L188)按名称中是否含 `vlm`、`soft_prompt` 分组。基础学习率 $10^{-4}$ 下，`vlm` 组初始化为 $10^{-5}$，连 `transformer.vlm_proj` 也匹配；提示按倍率设置，其他参数用基础值。更多训练取舍见 [[algorithms/training/adaptation|参数适配]]。

**看权重布局和环境。** [`xvla` 额外依赖](../../../lerobot/pyproject.toml#L249)引入 Transformers；本地使用原生 Florence-2，需同时有视觉和文字配置。[旧版配置翻译](../../../lerobot/src/lerobot/policies/xvla/configuration_xvla.py#L170)与[旧权重迁移](../../../lerobot/src/lerobot/policies/xvla/modeling_xvla.py#L536)会处理旧键名、转置图像投影、补共享词嵌入，最终调用 `strict=True` 加载。切换动作宽度或域表大小时，相应权重也须匹配。

在 LIBERO，[环境工厂](../../../lerobot/src/lerobot/envs/factory.py#L66)还会选择专门的适配步骤：[8 维观测](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L104)中的位置和轴角转为控制器坐标系下的 3+6 维状态，主相机以外的图像翻转两个空间轴；[单步动作](../../../lerobot/src/lerobot/policies/xvla/processor_xvla.py#L422)只读第一臂前 10 项，旋转转回轴角，夹爪大于 0.5 时取 +1，否则取 −1，合成 7 维。若新机器人只有 7 个关节指令，`auto` 或匹配的关节模式通常更直接；把 7 个数补到 20 并选择 `ee6d` 会把部分关节读作旋转分量。域提示无法替代这一步坐标定义。
