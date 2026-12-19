# 第三卷 · 视觉、语言与动作模型

[[../../index|书架]] · [[algorithms/index|算法目录]] · [[algorithms/imitation/index|上一卷：模仿学习]] · [[algorithms/world/index|下一卷：世界模型]]

视觉语言动作模型（VLA）要同时处理三种关系：图像与指令对应哪个目标，当前机体能做什么，动作序列怎样在可用时间内交付。读本卷时，可以拿同一个问题走过十六章：**如果替换指令、相机或机体，下一个动作最早会在哪一层改变？**

## 一　图文条件与连续生成

1. [[algorithms/vla/pi0|π0]]　图文、状态与动作怎样分配给两个专家；哪些表示可跨去噪步缓存。
2. [[algorithms/vla/pi05|π0.5]]　状态离散化、时间条件、自适应归一化、训练期 RTC 和 MEM 短时记忆。
3. [[algorithms/vla/smolvla|SmolVLA]]　交替注意力、视觉层选择、动作专家缩小与异步执行。
4. [[algorithms/vla/evo1|Evo-1]]　两阶段训练、跨时间池化、均匀初始噪声与正向积分。

## 二　动作如何变成词元

5. [[algorithms/vla/fast|π0-FAST]]　离散余弦变换、量化、字节对编码、逆变换和动作重建。
6. [[algorithms/vla/nat|NAT-VLA]]　多尺度神经量化、潜变量覆盖区间、分组、流式解码和前缀续写。
7. [[algorithms/vla/wallx|WALL-X]]　因果语言生成与双向动作注意力怎样共享模型；离散和连续分支怎样分配标签。
8. [[algorithms/vla/wall05|WALL-OSS 0.5]]　端点误差与路径速度的联系，如何复用图文前缀。

## 三　机体适配与条件读取

9. [[algorithms/vla/groot|GR00T N1.7]]　从原生 40×132 动作到指定机体的命令，逐项核对掩码与解码顺序。
10. [[algorithms/vla/xvla|X-VLA]]　软提示、域专用投影、控制表示与环境适配。
11. [[algorithms/vla/dm05|DM0.5]]　逐层读取视觉语言上下文，动作预填怎样影响掩码与损失。
12. [[algorithms/vla/lingbot_vla2|LingBot-VLA 2.0]]　共享的 55 维槽位、双流注意力、混合专家和双查询蒸馏。

## 四　语言反馈怎样参与动作

13. [[algorithms/vla/eo1|EO-1]]　交错图文消息、稀疏语言目标和连续动作去噪如何共同前向。
14. [[algorithms/vla/fineart|FineART-VLA]]　分层指令、离散动作和连续动作的三项监督如何隔离梯度。
15. [[algorithms/vla/molmoact2|MolmoAct2]]　逐层键值条件、训练阶段、可选动作模式与深度推理入口。
16. [[algorithms/vla/g05|OpenGalaxea G0.5]]　动作编码器、历史观测与推理文本如何共同约束两种输出。

## 横向复核

| 比较任务 | 先固定什么 | 补充材料 |
|---|---|---|
| 对照 π0 与 π0.5 | 状态数值、离散化范围、记忆窗口和生成步数 | [[algorithms/foundations/flow\|流匹配]] |
| 对照 FAST 与 NAT | 同一动作轨迹、采集频率、动作宽度和首步交付条件 | [[algorithms/foundations/representations\|表示误差]] |
| 对照 GR00T、X-VLA 与 LingBot | 关节名、机体编号、有效掩码与反变换顺序 | [[algorithms/training/adaptation\|适配]] |
| 对照 EO-1、FineART 与 G0.5 | 完整消息、目标消息索引、部署时还能看到的提示 | [[architecture/language\|消息与模板]] |
| 对照视觉教师和显式未来视频 | 当前与未来图像的使用位置、梯度流向、部署耗时 | [[algorithms/vla/lingbot_vla2\|视觉蒸馏]] |

模型能回答问题、能生成动作、能接受后台查询是三个独立条件。沿 [[architecture/inference|推理引擎]] 和 [[algorithms/control/planning|分层规划]] 查看答案何时才会改变物理执行。
