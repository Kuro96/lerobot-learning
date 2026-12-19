# SmolVLA：小型动作专家怎样交替读取场景和动作
[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|VLA 卷]] · [[algorithms/vla/evo1|下一章：Evo-1]]

让机械臂把积木放进盒子，需要同时解决两个问题：盒子在哪里，下一步又该怎样接上已经规划的接近、抓取和抬升动作？SmolVLA 把这两类信息交换分配给不同层。交叉注意力让每个动作位置直接读取场景；带因果掩码的自注意力让后续动作还能读取前面的动作。一次前向仍会同时给出整块动作的速度。

[SmolVLA 论文](https://arxiv.org/abs/2506.01844)从视觉 token 数、语言模型深度、专家宽度和控制调度四处削减成本。本地实现中，[SmolVLAPolicy](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L144)负责观测、损失归约与动作队列，[VLAFlowMatching](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L545)负责连续动作与流时间，[SmolVLMWithExpertModel](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L75)决定每一层读哪些键值。理解第三层代码，才能判断一次推理究竟省去了什么。

## 先确定用的是哪套权重

[本地策略配置](../../../lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py#L65)默认 `load_vlm_weights=False`、`train_expert_only=True`、`train_state_proj=True`。这三个开关控制不同的环节：

- [构造 VLM](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L91)时，`load_vlm_weights=True` 从指定 VLM 加载预训练参数；为假时读取结构配置并新建网络。两条路径都会加载对应处理器。
- [加载完整策略](../../../lerobot/src/lerobot/policies/pretrained.py#L238)时，先构造实例，再把检查点文件中的参数写入实例。因此只看 `load_vlm_weights` 无法确定最终参数的来源。若直接[新建策略](../../../lerobot/src/lerobot/policies/factory.py#L458)、沿用默认开关且没有随后加载权重，就会冻结一个新初始化的 VLM，失去预训练视觉语言知识带来的优势。
- [梯度开关](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L156)默认冻结整个 VLM；专家、动作与时间投影以及[状态投影](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L594)仍可训练。即使关闭 `train_expert_only`，代码依然冻结语言输出头、最终归一化权重和末尾指定层，视觉塔还受 `freeze_vision_encoder` 独立控制。

例：[公开的 smolvla_base 配置快照](https://huggingface.co/lerobot/smolvla_base/blob/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6/config.json)使用 `load_vlm_weights=true`、`pad_language_to="max_length"`；本地新建配置则默认按批内最长文本补齐。对比两次前向的形状时，首先看实际加载的配置。预训练策略的相机键映射示例见[微调文档](../../../lerobot/docs/source/smolvla.mdx#L54)。

## 把两台相机、一个任务和当前状态排成前缀

设 $B=2$，每路原图为 `[2,3,480,640]`，状态和动作各 6 维，动作窗口 $H=50$。以[默认骨干的配置快照](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/blob/4cde9d208e19519c36917aa170fffc7e381aa0ad/config.json)为例：视觉 patch 边长 16，连接器缩放因子 4，文本宽度 $d=960$，查询头数 15，键值头数 5，每头宽 64。以下计算假设两台相机都有效，文本张量长 12，关闭图像特殊标记。

### 图像怎样从 1024 个 patch 变成 64 个位置

[prepare_images](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L399) 遇到五维输入只取最后一帧。`uint8` 先除以 255，浮点输入按已有的 `[0,1]` 处理。默认目标尺寸为 [512×512](../../../lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py#L44)。原图等比缩成 384×512，再在**上方**补 128 行；窄图则在左边补列。[补边函数](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L232)将内容靠右下对齐，随后像素经 $2I-1$ 映射，黑边变为 −1。使用 [[algorithms/vla/pi0|π0]] 的居中补边会让同一个物体出现在不同的 patch 行。

[embed_image](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L206) 直接调用视觉塔，再把 `last_hidden_state` 交给连接器。每张全图产生 $32\times32=1024$ 个 patch。[连接器实现](https://github.com/huggingface/transformers/blob/v5.22.2/src/transformers/models/smolvlm/modeling_smolvlm.py#L410)将相邻 $4\times4$ 个 patch 的通道重排到一起，再投影到文本宽度，于是得到 $8\times8=64$ 个位置。视觉塔仍先处理 1024 个位置；节省发生在后续语言层和专家读前缀时。对尺寸很小的相邻物体，增加近处腕部视角可能比单纯延长动作块更有用。

若缺相机，[实现](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L415)最多补 `empty_cameras` 路全 −1 图像并配假掩码，默认上限是 0。现有相机传入的 `<相机键>_padding_mask` 会直接转成布尔值并展开到整路图像；在这里真表示可见。部署时[至少要有一路已知 RGB 相机](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L356)。用全黑有效帧代替缺失相机，会让模型读到一整组本该屏蔽的特征。

### 状态是被缓存的连续 token

[处理器](../../../lerobot/src/lerobot/policies/smolvla/processor_smolvla.py#L63)给任务补换行，用骨干 tokenizer 右补齐，默认上限 48；状态和动作默认按均值、标准差归一化。观测偏移仅为 `[0]`；[prepare_state](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L462) 有时间维时也只取最新状态。即使骨干名称里有 `Video`，此路径的观测条件仍是当前图像和当前状态。需要显式运动历史时可对照 [[algorithms/vla/pi05|π0.5 的 MEM]]。

[embed_prefix](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L632) 将图像和语言嵌入分别乘以 $\sqrt d$，状态补到 32 维后通过 `state_proj` 映射到 960 维。示例的前缀如下：

| 内容 | 形状 | 分段标志 |
|---|---|---|
| 两路图像 | `[2,128,960]` | 全 0 |
| 文本 | `[2,12,960]` | 全 0 |
| 当前状态 | `[2,1,960]` | 1 |
| 拼接结果 | `[2,141,960]` | 图文同组，状态另起一组 |

打开 `add_image_special_tokens` 会给每路图像增加两个起始位置和一个结束位置。`prefix_length` 仅在现有前缀更短时向右补齐，默认 −1。掩码决定有效位置，`cumsum(valid)-1` 决定旋转位置编号。例如第二条文本只有 8 个有效词元，状态虽在物理索引 140，其位置编号是 $128+8=136$。

## 动作后缀：一个时间标量控制整块噪声

记专家宽度为 $d_e$。[构造器](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L106)截取骨干 32 个文本层的前 16 层，复制配置给专家，再取 $d_e=\lfloor0.75d\rfloor=720$。默认专家也是 16 层。[前馈中间宽度](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L68)先取 $4\lfloor2d_e/3\rfloor=1920$，再向上补到 256 的倍数，得到 2048。残差宽度缩小，查询和键值的头布局仍能与骨干配合。

[VLAFlowMatching.forward](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L741) 接受归一化后补齐到 `[2,50,32]` 的动作 $A$。若调用者没有提供 `noise` 和 `time`，会采样同形标准高斯噪声 $\epsilon$ 和每条样本一个的[流时间](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L598) $t=0.001+0.999z,\ z\sim\mathrm{Beta}(1.5,1)$。

论文以 $\tau$ 表示数据所占比例，混合式为 $\tau A+(1-\tau)\epsilon$，并将预测目标写作 $\epsilon-A$。为使插值、导数、采样方向一致，读本地代码时把时间写成噪声占比 $t=1-\tau$。[共享构造函数](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L246)于是给出

$$
x_t=(1-t)A+t\epsilon,\qquad u_t=\frac{dx_t}{dt}=\epsilon-A.
$$

[动作嵌入](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L705)先将 $x_t$ 投影到 `[2,50,720]`。标量 $t$ 用周期从 0.004 到 4 的正弦、余弦展开成 `[2,720]`，沿 50 步广播。逐位置拼出 1440 维向量，经过线性层、SiLU 和第二个线性层，得到 `[2,50,720]`。流时间对同一块的所有动作相同，各动作在序列中的先后由 RoPE 和掩码区分。

## 交替注意力：逐层画出实际可见范围

策略默认 `attention_mode="cross_attn"`，`self_attn_every_n_layers=2`。[层分派](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L445)按从 0 开始的骨干层号判断。联合训练和后缀去噪时，0、2、4……层走自注意力（SA），1、3、5……层走交叉注意力（CA）。另外，推理预填充时所有层统一用前缀自注意力。

### 偶数层：动作之间只向过去读

前缀里图文的分段标志为 0、状态为 1，后缀给[每个动作都写 1](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L734)。[共享掩码函数](../../../lerobot/src/lerobot/policies/common/vla_utils.py#L86)累加标志，允许查询读取组号小于等于自己的有效键。把所有图文缩成一个块 $P$，用 $q$ 表示当前状态，三个动作的可见性展开为：

```text
查询 \ 键    P   q  a0  a1  a2
P           1   0   0   0   0
q           1   1   0   0   0
a0          1   1   1   0   0
a1          1   1   1   1   0
a2          1   1   1   1   1
```

[forward_attn_layer](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L239) 对两支分别归一化、投影，再沿序列轴合并 $Q,K,V$，统一应用 RoPE 和掩码。示例中训练查询形状 `[2,191,15,64]`，键值各为 `[2,191,5,64]`。[分组查询注意力](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L532)让每 3 个查询头共用一组键值，计算分数时将查询和键转到浮点 32 位。最后按序列长度切回两支，各自做输出投影、残差和前馈。

这里的因果性限制的是信息方向。采样一开始就有 50 个噪声向量，因此能并行算 50 个位置。与 [[algorithms/vla/fast|π0-FAST]] 每生成一个新 token 才获得下一次输入的过程不同。若需要早期动作根据后面整段的带噪计划反复修正，π0 的双向动作注意力提供了另一种依赖关系。

### 奇数层：专家直接读取这一层的前缀键值

[forward_cross_attn_layer](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L317) 训练时先对前缀单独运行本层自注意力，获得已旋转的 $K_P$ 和对应 $V_P$。专家从动作隐藏状态生成查询，把前缀的 5 个键值头展平成 $5\times64=320$ 维，再用[专用键值投影](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L126)映射回专家的键值头空间。它读取的是这一层的键值特征，因而能利用骨干不同深度的场景信息。

用 $H$ 表示动作数、$P$ 表示含状态的前缀长度，单头的简化计算为

$$
Y_A=\mathrm{softmax}\!\left(
\frac{\mathrm{RoPE}(Q_A)\,(W_K K_P)^\top}{\sqrt{64}}+M_{A,P}
\right)W_VV_P .
$$

[动作查询的位置](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L380)减去本行最小值，从 0 开始；掩码只取最后 $H$ 行和前缀对应的列。于是该层动作查询的分数矩阵是 `[2,15,50,141]`。它可以重新定位盒子边缘，动作之间的依赖由前面 SA 层和残差传递。

若仅数每个头每轮去噪的分数，SA 是 $50\times191=9550$，CA 是 $50\times141=7050$。8 层各一种合计 132800 个，全部使用 SA 则为 152800 个。这个比较只覆盖后缀注意力矩阵；CA 仍需对缓存的前缀键值再投影。实际时延还包含视觉编码、前馈网络和内存访问。

### 减少专家层数时要重新推一遍层号

`num_expert_layers` 为正时，[构造器要求](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L117)骨干深度能被专家深度整除。[get_model_layers](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L404) 在 16 层骨干配 8 层专家时，只把专家接到骨干的 0、2、4……14 层。未接专家的层直接透传动作隐藏状态。

这里有个容易忽略的配置风险：替换 CA 的键值投影时按**专家层号**取模，运行时却按**骨干层号**取模。以上述 16 配 8、间隔 2 为例，骨干第 2 层会让专家第 1 层执行 SA；但这层的键投影已经按 CA 改成接收 320 维，SA 传入的却是 720 维隐藏状态。仅满足整除条件仍有维度冲突。改深度前应同时核对实际层对应关系、每层分派与投影输入宽度。

## 训练损失：为什么日志中的几个均值不同

训练时两支同进，关闭缓存。专家最后 $H$ 个位置转回浮点 32 位，经 `action_out_proj` 得到 $v_\theta$。[核心网络](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L762)返回逐元素平方误差 `[B,H,32]`，[策略层](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L321)先切到真实动作宽度 $D$，再把 `pad.time.action` 标出的时间步清零。令 $m_{bh}$ 表示有效时间步，最终标量为

$$
L=\frac{\sum_{b,h}\sum_{d=1}^{D}m_{bh}\left(v_{\theta,bhd}-(\epsilon-A)_{bhd}\right)^2}
{\max(1,D\sum_{b,h}m_{bh})}.
$$

例如只有一条样本、一维动作，三个位置的平方误差为 `[1,3,8]`，最后一个是跨 episode 的补位。`losses_after_forward` 为 4；掩掉末步后，`losses_after_in_ep_bound` 仍按三个位置求均值，得到 $4/3$；最终 `loss` 按两个有效位置求均值，得到 2。`reduction="none"` 逐条按本条有效元素数归约，便于外部按样本加权。

动作掩码本身也改变了边界行为。若补位全出现在窗口尾部，较早的有效动作在 SA 中看不到这些未来位置，CA 又只读取前缀。因此尾部补位不会沿上述注意力路径反向影响更早的动作预测。

## 缓存只保留观测，为什么每轮还要裁剪

[sample_actions](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L796) 传入 `[prefix,None]`，首次启用缓存会创建 `DynamicCache`。每一层都走前缀自注意力，让全部 16 层产生自己的 $K,V$；本例每份是 `[2,5,141,64]`。随后 [Euler 循环](../../../lerobot/src/lerobot/policies/common/flow_matching.py#L348)从 $t=1$ 的噪声出发，默认 `num_steps=10`，每轮更新 $x\leftarrow x-v_\theta/10$。若某维 $A=0.6,\epsilon=-0.4$，则在 $t=0.8$ 时 $x=-0.2$、目标速度为 −1，按精确速度走一步得到 −0.1。

每轮 [denoise_step](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L835) 构造 `[B,H,P+H]` 的掩码，只传 `[None,suffix]`。两类层对同一份缓存的操作不同：

| 时点 | SA 层键值长度 | CA 层键值长度 |
|---|---:|---:|
| 预填充完毕 | 141 | 141 |
| 计算本轮动作时 | 191，原地追加本轮动作 | 141，只读已存前缀 |
| 本轮结束后 | 141，裁掉刚追加的 50 个 | 141，移除 0 个 |

[SA 层更新缓存](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L276)，[CA 层只读缓存](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L346)。为保留各层的相同前缀，[裁剪参数](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L855)是 `prefix_len - layer.get_seq_length()`，本例分别为 −50 和 0。[仓库锁定的版本](../../../lerobot/uv.lock#L7782)中，[动态层的 crop](https://github.com/huggingface/transformers/blob/v5.22.2/src/transformers/cache_utils.py#L163) 对负值从尾部移除指定数量，对 0 保持原样。下一轮表示同一时间窗口的新噪声水平，保留上一轮动作键值会让序列长度逐轮增长，并引入过期的动作特征。

`use_cache=False` 在联合训练时成立，因为两段同时存在。默认交替结构的分段采样依赖缓存：关闭它后，首次前缀调用跳过 `fill_kv_cache` 分支，遇到 CA 层会[尝试归一化缺失的动作输入](../../../lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L355)。在此实现上，关闭缓存无法自动切换成每轮重算前后缀的慢速采样。

## 执行速度还有一个独立的决定因素

[整块接口](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L213)在积分完成后裁到真实动作宽度。若启用了 `adapt_to_pi_aloha`，还会对[特定关节和夹爪](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L435)做符号和几何转换；另一个名字相近的 `use_delta_joint_actions_aloha` 在[配置阶段](../../../lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py#L119)会触发 `NotImplementedError`。接入新机械臂时应按实际关节顺序和夹爪量纲确定映射。

[select_action](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L270) 在队列为空时才同步规划，取前 `n_action_steps` 步入队。论文的异步控制另有客户端与策略服务器：当剩余动作比例低于阈值时提前请求新块，并按关节空间相似度过滤近似重复观测。这里有一个可以手算的调度下界。设控制周期为 $\Delta$，从发送观测到下一块可用耗时为 $\ell$，需要至少预留 $\lceil\ell/\Delta\rceil$ 步。以 30 Hz、假设端到端延迟 0.18 秒为例，要预留 6 步；50 步块中相当于 12%。若按严格小于阈值才触发，还要留出跨过阈值那一步和延迟波动的余量。

本地要重叠规划与执行，可沿 [RTCInferenceEngine](../../../lerobot/src/lerobot/inference/rtc.py#L108) 追踪整块请求与队列调度；[采样入口](../../../lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py#L811)将上一块余量、推理延迟和执行窗口传给积分器。[[algorithms/methods/rtc|实时动作分块]]解释怎样约束两块交界，[[architecture/inference|推理架构]]解释队列由谁持有。若动作块内部已经平滑、每逢队列耗尽却停一下，优先检查请求时刻和端到端延迟；若同一块里夹爪就提前闭合，则应回到相机视角、状态映射、示范时序和动作专家。
