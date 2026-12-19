# 第四卷 · 世界模型与视频动作模型

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/vla/index|上一卷：VLA]] · [[algorithms/rl/index|下一卷：强化学习]]

在机器人控制中，预测未来视觉动态既可作为训练期的表征约束，也可作为推理期动作生成必须读取的中间视觉子目标或潜视频上下文。本卷 8 章按“从纯训练辅助监督到视频-动作联合推理”的谱系展开，重点追踪每类模型在训练前向、损失反传与部署推理三张依赖图上的差异。

## 章节目录

1. [[algorithms/world/jepa|VLA-JEPA]]　预测潜在视觉表征，分析因果预测器掩码与视频编码器时空感受野之间的未来信息泄漏边界。
2. [[algorithms/world/fastwam|Fast-WAM 与 Faster-WAM]]　通过首帧因果掩码证明动作分支对未来视频分支的前向独立性，推导首帧 KV 缓存与跨层浅融合。
3. [[algorithms/world/lawam|LaWAM]]　以潜在动作与预测视觉子目标衔接世界模型和控制，分析停止梯度下的双路监督与蒸馏。
4. [[algorithms/world/longwam|Long-WAM]]　长历史观测的采样、存储与位置编码，对比逆动力学（IDM）与扩散条件（CoD）的计算依赖。
5. [[algorithms/world/cosmos|Cosmos 3 Nano 与 Edge]]　两款变体的注意力差异、视频与动作双时间网格对齐以及联合损失归约。
6. [[algorithms/world/flux|FLUX.3 Action]]　命令增量参考点、稀疏观测快照、联合注意力与视频-动作损失分母平衡。
7. [[algorithms/world/lingbot_va|LingBot-VA]]　分块因果视频-动作联合建模，分析想象缓存何时并如何被真实观测覆盖。
8. [[algorithms/world/praxis|Praxis-1]]　93 行训练窗口、逐层视频特征读取、稀疏混合专家（MoE）、末步视频解码省略，以及 Triton 融合算子与数值路由稳定性。

## 反事实依赖分析：前向条件与梯度传播

判断一个世界模型的部署开销与视频监督作用，最直接的方法是对训练前向、反向梯度与推理前向分别画依赖图，并检视“删除预测视频节点后动作是否改变”。

设共享观测表征为 $h = f_\theta(o)$，未来视觉/视频分支为 $z = g_\phi(h)$，动作分支为 $a = u_\psi(h, z)$，总损失为 $L = L_a + \lambda L_z$。忽略其他旁路时，视频分支参数 $\phi$ 接收的梯度为：

$$
\nabla_\phi L = J_{g,\phi}^{\top}\left(J_{u,z}^{\top}\nabla_a L_a + \lambda \nabla_z L_z\right).
$$

上式清晰区分了三种常被混为一谈的“未来预测”机制：
- **训练期截断梯度（`stop_gradient(z)`）**：第一项 $J_{u,z}^{\top}\nabla_a L_a$ 消失，动作误差不再更新 $\phi$，但推理前向时动作头仍必须计算并读取 $z$（典型代表为 [[algorithms/world/lawam|LaWAM]]）。
- **结构上移除前向依赖（$u$ 仅读 $h$）**：不仅动作不读未来预测 $z$，部署求动作时还可完全剪除未来视频去噪分支，仅保留生成共享表征 $h$ 的首帧主干（典型代表为 [[algorithms/world/fastwam|Fast-WAM]]）。
- **编码器侧隐式时间混叠**：若视频编码器跨帧池化或卷积，即便下游预测器采用因果掩码，早期时间块的特征仍可能携带后续帧信息（典型代表为 [[algorithms/world/jepa|VLA-JEPA]]）。

下表汇总全卷 8 个模型在依赖图上的核心区分点：

| 模型 | 关键依赖边 | 部署与排查核心问题 |
|---|---|---|
| [[algorithms/world/jepa\|VLA-JEPA]] | 视频特征 → 世界预测损失；具身表征 → 动作头 | 未来视频仅在训练出现时，视频编码器是否引入跨块信息泄漏 |
| [[algorithms/world/fastwam\|Fast-WAM / Faster-WAM]] | 首帧条件 → 动作；未来视频 → 视频监督 | `first_frame_causal` 如何保证部署时可剪除未来视频去噪 |
| [[algorithms/world/lawam\|LaWAM]] | 预测视觉子目标 → 动作头（默认截断梯度） | 子目标前向必算但动作梯度不回传，如何平衡蒸馏与控制 |
| [[algorithms/world/longwam\|Long-WAM]] | 真实历史缓存 → 当前动作与未来想象 | 动作队列非空时若跳过帧输入，历史时间步距如何失真 |
| [[algorithms/world/lingbot_va\|LingBot-VA]] | 视频与动作块 → 分块因果历史缓存 | 哪些 KV 缓存来自想象、何时由真实相机画面覆盖重写 |
| [[algorithms/world/cosmos\|Cosmos 3]] | 视频潜帧网格与动作步网格 → 联合主干 | 两路采样频率不同，物理时间如何精确对齐 |
| [[algorithms/world/flux\|FLUX.3 Action]] | 命令增量与稀疏视觉快照 → 联合注意力 | 增量参考点是上一条命令还是当前传感测量值 |
| [[algorithms/world/praxis\|Praxis-1]] | 视频主干选定中间层 → 动作专家 | 末次去噪可否省略视频解码；算子融合舍入如何改变 MoE 路由 |

若需要在潜空间中显式展开多条候选动作轨迹并按长期回报打分，而非仅预测单条条件未来，可继续阅读 [[algorithms/rl/tdmpc|TD-MPC]]。
