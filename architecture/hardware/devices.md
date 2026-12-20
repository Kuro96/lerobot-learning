# 电机与相机：关节校准、总线反馈与异步读帧

[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/hardware/index|硬件与采集卷]] · [[architecture/core/policies|上一章：策略工厂]] · [[architecture/hardware/embodiment|下一章：机器人与遥操作器]]

硬件层将控制循环中的关节目标转换为总线命令，并向机器人提供电机反馈和相机图像。LeRobot 0.7.2 通过 `MotorsBusBase` 统一电机访问接口，由相机工厂按配置创建相机，机器人持有这些设备实例并通过 `get_observation()` 汇总观测。一次调用可以返回六个关节的位置、两张彩色图和一张深度图；总线按各关节的配置换算位置单位，各路设备独立刷新读数，因此同一份观测可能包含不同时刻的采样结果。

## 1. 设备接口与状态所有权

机型定义了关节名与总线地址的对应关系。以 `SOFollower` 为例，`elbow_flex` 和 `gripper` 分别绑定到 3 号和 6 号 `sts3215` 舵机，两个关节可以采用不同的数值范围。上层通过 `elbow_flex.pos` 读写肘关节位置，总线根据关节名查找电机 ID，并在上层位置值与编码器读数之间进行转换（[so_follower.py#L68](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L68)）。

| 数据结构或接口 | 状态归属与解释规则 | 源码 |
|---|---|---|
| `Motor(id, model, norm_mode, motor_type_str, recv_id)` | 机型为每个关节指定电机。串口总线按型号查找寄存器，CAN 驱动还可区分发送 ID 与反馈 ID，并按型号确定物理量程。 | [motors_bus.py#L148](../../../lerobot/src/lerobot/motors/motors_bus.py#L148) |
| `MotorCalibration(id, drive_mode, homing_offset, range_min, range_max)` | 设备按关节名索引校准记录并保存为 JSON，具体总线决定哪些字段写入硬件。 | [motors_bus.py#L139](../../../lerobot/src/lerobot/motors/motors_bus.py#L139) |
| `MotorsBusBase` | 公共接口约定连接、单电机读写、成组读写、扭矩控制与校准。各总线子类定义附加参数、反馈刷新方式与控制模式。 | [motors_bus.py#L50](../../../lerobot/src/lerobot/motors/motors_bus.py#L50) |

本地串口总线在构造时就能确定每个关节可访问的寄存器。`SerialMotorsBus` 调用 `rustypot.find_model(model)` 查找型号定义，据此建立型号表、ID 到关节名的映射以及各电机的寄存器表，直到调用连接接口时才打开端口（[motors_bus.py#L199](../../../lerobot/src/lerobot/motors/motors_bus.py#L199)）。

> [!NOTE] 串口驱动的兼容入口
> `FeetechMotorsBus` 与 `DynamixelMotorsBus` 是已弃用的兼容入口。接入混合型号的串口链时，应逐一检查 `SerialMotorsBus` 查得的型号定义，确认每种舵机都具备本次操作所需的寄存器（[feetech.py#L42](../../../lerobot/src/lerobot/motors/feetech/feetech.py#L42)，[dynamixel.py#L44](../../../lerobot/src/lerobot/motors/dynamixel/dynamixel.py#L44)）。

相机工厂按配置名创建 `opencv`、`intelrealsense`、`zmq` 或扩展相机。通过 `RobotConfig` 配置相机时，须提供宽度、高度与帧率。机器人据此在打开设备之前就能声明图像特征，数据集也可以预先确定各图像列的形状（[utils.py#L25](../../../lerobot/src/lerobot/cameras/utils.py#L25)，[config.py#L29](../../../lerobot/src/lerobot/robots/config.py#L29)）。

## 2. 设备发现、地址设置与连接

主机通过串口接入总线，同一条总线上的电机由各自的 ID 区分。初次装配时，先确定设备所在的端口，再为各电机设置与机型定义相符的地址和通信速率。日常连接时，总线按已有映射逐台握手，确认指定地址上的电机能够响应且型号相符。

| 阶段 | 操作与校验范围 | 源码 |
|---|---|---|
| 发现设备 | 比较移除设备前后的端口集合以确定串口；相机通过独立入口枚举。 | [lerobot_find_port.py#L45](../../../lerobot/src/lerobot/scripts/lerobot_find_port.py#L45)，[lerobot_find_cameras.py#L89](../../../lerobot/src/lerobot/scripts/lerobot_find_cameras.py#L89) |
| 选择设置对象 | 在机器人与遥操作器中选择其一，调用该设备的 `setup_motors()`。 | [lerobot_setup_motors.py#L79](../../../lerobot/src/lerobot/scripts/lerobot_setup_motors.py#L79) |
| 设置单台电机 | 一次只接入一台待设置的电机，以区分出厂 ID 相同的设备。查找当前速率与 ID，依次修改 ID 和速率，最后按新 ID 校验型号。 | [motors_bus.py#L498](../../../lerobot/src/lerobot/motors/motors_bus.py#L498) |
| 连接与握手 | 默认速率为 1,000,000 波特，超时为 50 ms。逐 ID 核验型号，分别报告无响应与型号错误；握手失败时关闭端口并重新抛出异常。 | [motors_bus.py#L414](../../../lerobot/src/lerobot/motors/motors_bus.py#L414) |
| 核查固件一致性 | 仅在有对应版本寄存器的同一组型号定义内比较固件版本，例如 STS 与 SCS 分组检查。 | [motors_bus.py#L373](../../../lerobot/src/lerobot/motors/motors_bus.py#L373) |

校准有两种调用时序。独立校准入口先调用 `connect(calibrate=False)`，待设备连通后显式调用 `calibrate()`，最后断开设备。SO 机械臂在常规连接过程中先接通总线，若校准文件与设备状态不匹配，就进入校准流程，随后再连接相机并配置舵机（[lerobot_calibrate.py#L100](../../../lerobot/src/lerobot/scripts/lerobot_calibrate.py#L100)，[so_follower.py#L112](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L112)）。

> [!WARNING] 部分设备连接失败时的资源释放
> SO 的 `is_connected` 仅在总线与全部相机都已连接时返回真。如果一台相机初始化失败，总线和先前连接的相机可能仍处于打开状态。扩展设备时，应在初始化失败处释放已经取得的资源，避免以整机连接状态作为清理的前提。

## 3. 校准状态与位置换算

### 3.1 校准文件、总线缓存与电机寄存器

校准信息分布在文件、内存和电机寄存器中。设备构造时从文件加载按关节名索引的记录，存入 `calibration`，再将这组记录传给总线，供读写时换算位置。电机只保存其寄存器支持的字段，因此串口总线在连接时须按型号确定可比较的校准项。

| 状态 | 持有者与更新规则 | 源码 |
|---|---|---|
| 校准文件 `<id>.json` | 机器人与遥操作器各自从指定的 `calibration_dir` 或所属类别的默认目录加载文件，默认目录还按设备 `name` 区分。 | [robot.py#L63](../../../lerobot/src/lerobot/robots/robot.py#L63)，[teleoperator.py#L52](../../../lerobot/src/lerobot/teleoperators/teleoperator.py#L52) |
| 设备记录与总线缓存 | 沿用旧文件时，设备先关闭扭矩，再调用串口总线的 `write_calibration()`，写入可用的 `Homing_Offset` 和行程上下限，默认同时更新缓存。 | [robot.py#L190](../../../lerobot/src/lerobot/robots/robot.py#L190)，[motors_bus.py#L790](../../../lerobot/src/lerobot/motors/motors_bus.py#L790) |
| 电机寄存器 | `is_calibrated` 先核对关节名集合，再比较行程上下限；仅当相应寄存器存在时才比较偏移和方向。记录中的 `id` 不参与相等判断，地址和型号由握手校验。 | [motors_bus.py#L719](../../../lerobot/src/lerobot/motors/motors_bus.py#L719) |

> [!WARNING] 校准文件与实际安装位置的对应关系
> SO100 与 SO101 在此版本中共用 `SOFollower`，目录和设备 ID 相同时会加载同一份文件。两台同型设备交换 USB 端口后，沿用原 ID 仍会选中原文件。若互换的是两台同型号舵机的机械安装位置，还须逐一核对物理关节与电机 ID 的映射。

### 3.2 编码器半圈偏移与机械行程

重新校准时，`record_calibration()` 先校验所选电机集合，关闭扭矩，再设置工作模式与方向。对于支持 `Drive_Mode` 的型号，总线在此阶段单独写入方向寄存器；沿用旧文件时，`write_calibration()` 只写回偏移与行程。Feetech 的软件反向信息则保存在校准文件中（[motors_bus.py#L970](../../../lerobot/src/lerobot/motors/motors_bus.py#L970)）。

半圈偏移的作用是将机械行程放在编码器的可用区间内。操作者将关节置于行程中部后，总线清除旧偏移，读取原始位置，计算使读数尽量接近编码器半圈的偏移量。设编码器每圈有 $N$ 步，原始位置为 $p$，型号定义的偏移符号为 $s\in\{-1,1\}$，则偏移量和校正后的读数为（[motors_bus.py#L854](../../../lerobot/src/lerobot/motors/motors_bus.py#L854)）：

$$
h=s\left(\left\lfloor\frac{N-1}{2}\right\rfloor-p\right),\qquad p_{\rm reported}=p+s h.
$$

例如，取 $N=4096$、$p=3000$，目标读数为 2047。Dynamixel 的 $s=1$，偏移为 −953；Feetech 的 $s=-1$，偏移为 953。若 Feetech 的原始位置为 4095，所需偏移为 2048，但寄存器为符号位保留了一位，幅值最大为 2047。将偏移截断到 2047 后，实际读数为 2048，与目标相差一步。

写入偏移后，总线才记录实际行程。普通关节在运动过程中跟踪最小值与最大值，两者相同时校准报错；整圈关节直接采用 $[0,N-1]$，例如 SO 的 `wrist_roll`。SO 收到校准表后将其写回总线并保存为文件（[motors_bus.py#L925](../../../lerobot/src/lerobot/motors/motors_bus.py#L925)，[so_follower.py#L138](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L138)）。

> [!NOTE] 缺少工作模式或偏移寄存器的型号
> 这类电机需要按硬件能力调整行程测量和方向记录方式。例如，Hope Jr 手部将五指分组，通过 `RangeFinderGUI` 编辑各关节的行程范围，并单独保存需要反向的关节信息（[hope_jr_hand.py#L144](../../../lerobot/src/lerobot/robots/hope_jr/hope_jr_hand.py#L144)，[calibration_gui.py#L339](../../../lerobot/src/lerobot/motors/calibration_gui.py#L339)）。

### 3.3 百分比与角度的双向换算

手动摆放的参考姿态若偏离实际行程中点，编码器半圈对应的姿态就会与实测中点不同。`RANGE_M100_100` 和 `DEGREES` 以实测上下限的平均值为零点，`RANGE_0_100` 则将同一中点映射为 50。串口总线默认只对 `Present_Position` 与 `Goal_Position` 执行位置换算。

设校准范围为 $[a,b]$，寄存器值为 $v$。两种百分比模式先将读数限制在校准范围内，再计算当前位置距下限的距离占总行程的比例 $u=(\operatorname{clip}(v,a,b)-a)/(b-a)$。角度模式直接按编码器分辨率换算原始读数与行程中点之差。三种模式的读写规则如下（[motors_bus.py#L1010](../../../lerobot/src/lerobot/motors/motors_bus.py#L1010)，[motors_bus.py#L1039](../../../lerobot/src/lerobot/motors/motors_bus.py#L1039)）：

| 模式 | 正向读取 | 写入前的处理 |
|---|---|---|
| `RANGE_M100_100` | $200u-100$；软件反向时再取负 | 先处理方向，将目标值限制在 $[-100,100]$ 内，线性映射回行程，再取整数。 |
| `RANGE_0_100` | $100u$；软件反向时取 $100-100u$ | 先处理方向，将目标值限制在 $[0,100]$ 内，再映射回行程。 |
| `DEGREES` | $(v-(a+b)/2)\,360/(N-1)$ | 直接用目标角度计算寄存器值：$\operatorname{int}(\theta(N-1)/360+(a+b)/2)$。 |

例如，取 $a=1000,b=3000,v=2500,N=4096$，关节位于校准行程的 75% 处，按表中顺序换算得到 50、75 和约 43.96°。若该关节支持软件反向且方向位为 1，两种百分比读数分别变为 −50 和 25，角度分支仍使用原始读数。

> [!WARNING] 方向反转与角度写入
> Dynamixel 通过自身的方向寄存器反转。只有缺少该寄存器的型号才使用软件反向，且角度分支不应用百分比模式的软件反向与限幅。模型要求度数时，直接重命名百分比列会保留错误的数值尺度；写入角度目标前还须核查驱动的范围保护与工作模式（[motors_bus.py#L289](../../../lerobot/src/lerobot/motors/motors_bus.py#L289)）。

## 4. 总线命令与反馈刷新

### 4.1 串口成组读写与扭矩控制

串口总线通过 `sync_read` 将一组电机 ID 传给底层，收到结果后再把 ID 映射回关节名并换算单位。传输失败会引发 `ConnectionError`，若按型号定义解读的状态码表示电机拒绝读取，则引发 `RuntimeError`。`num_retry` 指定首次尝试之外的重试次数，每次重试覆盖整组电机（[motors_bus.py#L1229](../../../lerobot/src/lerobot/motors/motors_bus.py#L1229)）。

成组写入时，`sync_write` 按协议、寄存器地址和大小分组发包，省去逐台等待应答的时间。驱动可以报告端口错误，但单台舵机漏收命令时可能没有错误信号。因此，控制循环要确认关节实际到达的位置，须在写入目标后另行读取 `Present_Position`（[motors_bus.py#L1254](../../../lerobot/src/lerobot/motors/motors_bus.py#L1254)）。

> [!WARNING] 工作模式的部分更新
> 总线先验证全部所选电机是否支持目标模式，通过后再逐台写入。如果通信在写入后半程中断，先前写入的电机可能已经切换模式。恢复通信后，应逐台核查工作模式，再决定哪些电机还需配置（[motors_bus.py#L626](../../../lerobot/src/lerobot/motors/motors_bus.py#L626)）。

> [!WARNING] 关闭扭矩后的保持力与退出状态
> 有重力负载的机械臂在关闭扭矩时会失去保持力，SO 的连接流程要求机械臂预先处于可安全释放扭矩的位置。串口总线的 `torque_disabled()` 在 `finally` 中重新使能扭矩，即使进入时扭矩已关闭也会如此（[motors_bus.py#L701](../../../lerobot/src/lerobot/motors/motors_bus.py#L701)）。
>
> 校准与断开连接各有独立的退出规则。`record_calibration()` 返回时，所选电机的扭矩保持关闭，由后续配置流程决定何时重新使能。`disconnect()` 可选择在断开前关闭扭矩，即使关闭扭矩时发生异常，仍会释放端口（[motors_bus.py#L452](../../../lerobot/src/lerobot/motors/motors_bus.py#L452)）。

### 4.2 CAN 位置命令的编码与物理量程

Damiao 与 Robstride 的 `Goal_Position` 均接受以度为单位的目标位置。写入 `Kp`、`Kd` 时，驱动先在本地保存刚度与阻尼增益。随后发送位置命令时，驱动将这两个增益与目标位置、零目标速度和零前馈力矩一起编码为 8 字节的控制帧（[damiao.py#L439](../../../lerobot/src/lerobot/motors/damiao/damiao.py#L439)，[robstride.py#L690](../../../lerobot/src/lerobot/motors/robstride/robstride.py#L690)）。

编码时，驱动先将角度和角速度换算为弧度制，再按型号规定的范围截断各物理量并线性量化。位置占 16 位，速度、刚度、阻尼和力矩各占 12 位。例如，$K_p=250$ 在 $[0,500]$ 范围内对应的 12 位无符号整数为 $\lfloor 0.5\times4095\rfloor=2047$。解码同样依赖型号量程，位置量程不同时，同一位置码可对应不同角度。

> [!NOTE] 混合型号总线上的速度与力矩解码
> OpenArm 主臂的肩、肘、腕关节在同一条总线上使用多种型号的电机。以 Damiao 的 DM4310 与 DM4340 为例，两者的位置上限均为 12.5 rad，速度上限分别为 30 和 8 rad/s，力矩上限分别为 10 和 28 N·m（[config_openarm_leader.py#L46](../../../lerobot/src/lerobot/teleoperators/openarm_leader/config_openarm_leader.py#L46)，[tables.py#L98](../../../lerobot/src/lerobot/motors/damiao/tables.py#L98)）。
>
> 若录制的速度码对应正向半量程，按 DM4310 解码约为 15 rad/s，按 DM4340 解码则约为 4 rad/s。由于两者的位置量程相同，误用另一型号的配置时，解码得到的位置仍可能正常，速度与力矩却会按错误的比例还原。

### 4.3 CAN 反馈缓存与主动查询

两种 CAN 驱动都在本地保存电机状态，但发起刷新请求的条件不同。Damiao 每次向所选电机请求反馈，Robstride 则先检查各电机上次反馈的时间。控制循环取得的位置、速度和力矩可能来自本次收到的消息，也可能来自驱动保留的上次反馈。

| 读取路径 | 刷新与丢包行为 | 源码 |
|---|---|---|
| `Damiao.sync_read_all_states` | 向所选电机发送刷新请求，按 `recv_id` 收集反馈并更新位置、速度、力矩等缓存。缺少回复时发出警告，返回该电机上次状态的副本。 | [damiao.py#L667](../../../lerobot/src/lerobot/motors/damiao/damiao.py#L667) |
| `Robstride._batch_refresh` | 距上次反馈不足 20 ms 时跳过主动查询；对其余电机通过 `CAN_CMD_CLEAR_FAULT` 请求状态，再处理到达的消息。丢包时沿用缓存。 | [robstride.py#L924](../../../lerobot/src/lerobot/motors/robstride/robstride.py#L924)，[tables.py#L121](../../../lerobot/src/lerobot/motors/robstride/tables.py#L121) |

> [!NOTE] 主动查询间隔与反馈时效
> 在 100 Hz 的读取循环中，相邻两次调用只相隔 10 ms。若 Robstride 在前一次调用时刚收到反馈，下一次就可能直接返回相同的缓存值。20 ms 只决定何时再次发出查询，连续丢包时，返回的反馈距当前时刻可能远超 20 ms。

Damiao 与 Robstride 的校准写入主要更新本地缓存，设置电机零位另有操作入口，因此串口总线逐项比对硬件寄存器的校验方式不适用于这两种驱动（[damiao.py#L746](../../../lerobot/src/lerobot/motors/damiao/damiao.py#L746)，[robstride.py#L949](../../../lerobot/src/lerobot/motors/robstride/robstride.py#L949)）。控制器使用反馈、选择增益和保持目标的机制见 [[algorithms/control/control|真机控制与限幅]]。

## 5. 相机的帧缓存与读取时序

### 5.1 图像规格与旋转

相机公共配置约定宽度、高度与帧率等基本参数，各后端再定义颜色、旋转和预热方式。OpenCV 默认输出 RGB 图像，不旋转，预热 1 秒。配置构造时会把颜色、旋转方式和采集后端转换为枚举值；若指定 `fourcc`，其长度必须为四个字符（[configuration_opencv.py#L61](../../../lerobot/src/lerobot/cameras/opencv/configuration_opencv.py#L61)）。

> [!NOTE] 旋转枚举与采集尺寸
> `ROTATE_270` 对应的枚举值是 `-90`，直接传入数值 `270` 会在打开相机前触发配置错误。核查旋转后的图像列尺寸时，还需区分设备采集的宽、高与输出数组按高、宽排列的前两维（[configs.py#L33](../../../lerobot/src/lerobot/cameras/configs.py#L33)）。
>
> 例如，配置输出宽 480、高 640，并旋转 90° 时，OpenCV 先交换宽高，以宽 640、高 480 采集原图。经过旋转后，输出图像的高度为 640、宽度为 480，三通道数组的形状为 `(640,480,3)`（[camera_opencv.py#L129](../../../lerobot/src/lerobot/cameras/opencv/camera_opencv.py#L129)，[camera_opencv.py#L440](../../../lerobot/src/lerobot/cameras/opencv/camera_opencv.py#L440)）。

### 5.2 OpenCV 的新帧通知与缓存读取

OpenCV 后台线程只保留最新一帧。每次完成图像转换后，线程用 `perf_counter()` 记录本地时间，在同一把锁的保护下更新图像与时间戳，再设置新帧事件。控制循环既可以直接读取缓存，也可以等待下一次通知，两种调用的时序如下（[camera_opencv.py#L475](../../../lerobot/src/lerobot/cameras/opencv/camera_opencv.py#L475)）：

```mermaid
sequenceDiagram
    participant H as 图像来源
    participant B as 后台读取线程
    participant C as 控制循环
    H->>B: 一帧
    B->>B: 转换，持锁更新图像与本地时间，置事件
    C->>B: read_latest
    B-->>C: 检查年龄后返回缓存
    C->>B: read_latest
    B-->>C: 可返回同一帧
    C->>B: read
    B->>B: 清事件并等待
    H->>B: 下一帧
    B-->>C: 返回新缓存
```

| 读取接口 | 取帧条件与事件处理 | 默认时间限制与异常 | 源码 |
|---|---|---|---|
| `read()` | 先清除事件，再调用 `async_read` 等待后续通知。 | 最多等待 10 秒。 | [camera_opencv.py#L408](../../../lerobot/src/lerobot/cameras/opencv/camera_opencv.py#L408) |
| `async_read()` | 等待新帧事件；若事件已置位，可立即取帧，取完清除事件。 | 默认等待上限为 200 ms。 | [camera_opencv.py#L568](../../../lerobot/src/lerobot/cameras/opencv/camera_opencv.py#L568) |
| `read_latest()` | 持锁读取图像和时间戳，检查图像时效后返回缓存引用。 | 线程已停止或首帧尚未到达时抛出运行时错误；距上次本地缓存更新超过默认的 500 ms 时抛出 `TimeoutError`。 | [camera_opencv.py#L603](../../../lerobot/src/lerobot/cameras/opencv/camera_opencv.py#L603) |

> [!NOTE] 多个消费者共享事件和图像
> 各消费者共用一个新帧事件，没有各自独立的帧队列。一个消费者取帧后清除事件，另一个随后调用 `async_read()` 的消费者可能需要等到下一帧。`read_latest()` 返回缓存中的图像引用，若要在图像上原地绘制标注，应先复制图像。

### 5.3 RealSense 的彩色与深度帧组

RealSense 要求 RGB 与深度至少启用一路，手动曝光、增益和白平衡均依赖彩色流。当两路都启用时，后台线程从同一帧组提取彩色图与深度图，将二维深度数组补为 `(H,W,1)`，并在一次加锁期间写入两张图和共同的时间戳（[configuration_realsense.py#L79](../../../lerobot/src/lerobot/cameras/realsense/configuration_realsense.py#L79)，[camera_realsense.py#L685](../../../lerobot/src/lerobot/cameras/realsense/camera_realsense.py#L685)）。

> [!NOTE] 预热重试的适用范围
> 预热阶段发生超时或连接错误时，驱动释放本次尝试占用的资源，最多尝试三次，并在最后一次尝试前请求硬件重置。打开采集管线的操作发生在预热异常处理范围之外，打开管线时的错误不会进入这套重试流程（[camera_realsense.py#L281](../../../lerobot/src/lerobot/cameras/realsense/camera_realsense.py#L281)）。

> [!WARNING] 两次读取可能跨越帧组
> 彩色与深度的异步读取共用新帧事件。先读取彩色图并清除事件后，接下来的深度读取可能一直等到下一组图像到达。即使生产者在一次加锁期间更新了两路缓存，消费者分两次等待事件仍可能取得不同帧组的图像（[camera_realsense.py#L776](../../../lerobot/src/lerobot/cameras/realsense/camera_realsense.py#L776)）。
>
> SO 根据 `DepthCamera` 协议和深度开关声明 `<相机名>_depth`，随后分两次读取最新的彩色与深度缓存。若后台线程恰在两次调用之间更新缓存，两张图也会跨组。高宽相同只说明栅格尺寸相同，逐像素联合计算还须核对帧组标识、相机内外参与空间配准（[so_follower.py#L92](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L92)，[so_follower.py#L176](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L176)）。

### 5.4 ZMQ 的图像发布与视角选择

图像服务器按各路相机的最新时间戳筛选自上次发布以来更新的图像，将时间戳和图像分别写入 `timestamps` 与 `images`，其中图像以 JPEG 的 Base64 文本传输。客户端订阅时启用 `CONFLATE`，收到消息后再按相机名称选图（[image_server.py#L147](../../../lerobot/src/lerobot/cameras/zmq/image_server.py#L147)，[camera_zmq.py#L127](../../../lerobot/src/lerobot/cameras/zmq/camera_zmq.py#L127)）。

> [!WARNING] 消息缺少指定视角时的回退
> 当 `images` 缺少指定名称时，客户端在字典非空的情况下取第一张图，字典为空时报错。例如，慢速腕部相机本轮没有新图，消息中只有头部图像，即使 `camera_name` 配置正确，腕部订阅者也可能取到头部图像。两路图像尺寸相同时，数据列的形状校验无法识别视角替换（[camera_zmq.py#L192](../../../lerobot/src/lerobot/cameras/zmq/camera_zmq.py#L192)）。

客户端完成解码后，以本机时间更新缓存。`read_latest` 根据距上次缓存更新的时间判断图像是否过期，默认上限为 1000 ms。由于计时从解码完成后开始，这一时长不包含图像在网络中传输、等待解码和实际解码的耗时（[camera_zmq.py#L256](../../../lerobot/src/lerobot/cameras/zmq/camera_zmq.py#L256)，[camera_zmq.py#L341](../../../lerobot/src/lerobot/cameras/zmq/camera_zmq.py#L341)）。

### 5.5 Asimov 的视频流与控制连接

Asimov 的视频与控制共用一条 SDK 连接。机器人先核对视频配置中的主机与控制目标，避免多机连接时把另一台机器人的画面与当前动作配对，再向 `AsimovCamera` 注入机载视频流。单独调用相机的 `connect()` 会报错；断开相机时只清除流引用，共用连接由机器人关闭（[asimov.py#L187](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L187)，[camera_asimov.py#L71](../../../lerobot/src/lerobot/robots/asimov/camera_asimov.py#L71)）。

相机检查图像的 `rgb8` 格式、`uint8` 数据类型和三通道形状。若图像尺寸与配置不符，相机通过双线性插值将其缩放到指定大小，默认输出形状为 `(480,640,3)`。读取最新帧时，`read_latest()` 直接使用 SDK 返回的 `age_s` 判断图像是否过期（[camera_asimov.py#L96](../../../lerobot/src/lerobot/robots/asimov/camera_asimov.py#L96)）。

> [!WARNING] 等待新图期间的速度命令失效
> 缺帧、`age_s` 为非有限值或超过默认的 500 ms 时，相机抛出 `TimeoutError`。机器人捕获异常后改用 `read()` 等待新图，默认最多等待 2 s。若图像在 0.8 s 后恢复，先前的速度命令已超过默认的 0.25 s 有效期，因此观测流程会重新读取机身状态再组帧（[asimov.py#L241](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L241)）。

## 6. 跨设备观测的故障定位

一次 `get_observation()` 调用将多路读数归入同一控制周期，排查时需要区分采样、缓存更新与录制的时间基准。以网络相机为例，发布端记录图像更新时间，客户端在解码后记录本地缓存更新时间，进入 [[architecture/hardware/recording|采集与回放]] 后，写入器再按帧序号生成数据集时间戳。各机型对状态时效与命令有效期的处理见 [[architecture/hardware/embodiment|机器人与遥操作器]]。

| 现象 | 核查顺序 |
|---|---|
| 关节方向或行程异常 | 从物理关节查到电机 ID 与型号，再核查校准文件、方向寄存器或软件反向设置，最后对照百分比和角度的换算规则。 |
| 写入目标后位置未变 | 先区分端口发送结果与电机反馈。串口另读 `Present_Position`；CAN 查最近一次反馈时间及丢包情况，判断读数是否来自缓存。 |
| 图像重复或 `observe` 偶尔等待一整帧 | 30 Hz 控制循环读取 15 Hz 相机时，连续两轮可能取得同一帧。先确认机器人调用的是缓存读取还是等待新帧的接口，再检查超时后是否回退到阻塞读取。 |
| 网络图像滞后或视角错误 | 定位滞后时，对照发布端时间和客户端更新时间，并计入两端时钟差；定位视角错误时，先核查实际消息中的相机键，再检查按名称选图的回退路径。 |
| 等待图像后机身状态与动作不符 | 将等待时长与命令有效期比较，核查组帧前是否重新读取机身状态。 |
