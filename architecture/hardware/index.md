# 第二卷 · 硬件抽象与数据采集

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/core/index|上一卷：系统边界与核心契约]] · [[architecture/data/index|下一卷：数据集存储、读取与标注]]

本卷追踪物理世界中的传感与执行如何接入 LeRobot：从电机总线寄存器校准与多线程相机采集，到各类机械臂、移动底盘与人形机器人的统一设备抽象，最终落到示范录制、动作限幅标签选择与回合提交。

## 章节目录

1. [[architecture/hardware/devices|电机与相机]]　总线通信、关节校准、异步相机读帧线程与深度传感接口的实时性保证。
2. [[architecture/hardware/embodiment|机器人与遥操作器]]　单臂、双臂、全向移动底盘、人形机器人及组合遥操作器的特征映射与驱动装配。
3. [[architecture/hardware/recording|采集与回放]]　录制主循环时钟、请求目标与驱动实际发送命令（`record_sent_action`）的语义区分，以及回合提交与回放。

采集落盘后的文件布局、时间窗解码与标注管线，在 [[architecture/data/index|第三卷：数据集存储、读取与标注]] 中继续追踪。
