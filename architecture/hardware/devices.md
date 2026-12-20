# 电机和相机：一次读取能保证什么
[[../../index|书架]] · [[architecture/index|架构目录]] · [[architecture/hardware/embodiment|下一章：机器人与遥操作器]]

`get_observation()` 可以把六个关节、两张彩色图和一张深度图放在同一个字典里。要判断这些值能否一起用来控制机器人，得分别追踪三个问题：**谁定义物理单位，谁保留上次读数，谁决定读数已经过期**。串口舵机、CAN 电机、相机线程对这三个问题给出了不同答案。

## 从关节名到总线地址

机器人拥有设备对象。以 [SOFollower 初始化](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L68) 为例，它把 `elbow_flex` 绑定到 3 号 `sts3215`，把 `gripper` 绑定到 6 号同型号舵机。两者可以采用不同的数值范围。上层只见 `elbow_flex.pos`，总线负责把名字翻译成地址、把位置翻译成编码器读数。

| 数据 | 定义位置 | 谁解释它 |
|---|---|---|
| `Motor(id, model, norm_mode, motor_type_str, recv_id)` | [电机描述](../../../lerobot/src/lerobot/motors/motors_bus.py#L148) | 串口按型号查寄存器；CAN 驱动还能区分发送 ID 和反馈 ID、型号对应的物理范围。 |
| `MotorCalibration(id, drive_mode, homing_offset, range_min, range_max)` | [校准记录](../../../lerobot/src/lerobot/motors/motors_bus.py#L139) | 以关节名索引，设备保存为 JSON；具体总线决定哪些量写入硬件。 |
| `MotorsBusBase` | [公共接口](../../../lerobot/src/lerobot/motors/motors_bus.py#L50) | 约定连接、单读写、成组读写、扭矩和校准；附加参数、刷新方式、控制模式由子类提供。 |

本地串口实现集中在 [SerialMotorsBus](../../../lerobot/src/lerobot/motors/motors_bus.py#L199)。[FeetechMotorsBus](../../../lerobot/src/lerobot/motors/feetech/feetech.py#L42) 与 [DynamixelMotorsBus](../../../lerobot/src/lerobot/motors/dynamixel/dynamixel.py#L44) 都是已弃用的兼容入口。实际查表从 `rustypot.find_model(model)` 开始：构造时建立型号表、ID 到关节名和寄存器定义的映射；连接时才打开端口。要接入一条混合型号的串口链，先检查每个型号的定义与目标寄存器。

### 发现设备、设置地址、校准行程是三件事

1. [端口发现](../../../lerobot/src/lerobot/scripts/lerobot_find_port.py#L45) 比较设备移除前后的端口集合。[相机发现](../../../lerobot/src/lerobot/scripts/lerobot_find_cameras.py#L89) 走独立的枚举路径。端口标识的是通信入口，关节名到电机 ID 的映射仍由机型指定。
2. [设置入口](../../../lerobot/src/lerobot/scripts/lerobot_setup_motors.py#L79) 要求机器人或遥操作器两者选一，调用其 `setup_motors()`。串口链的[单电机设置](../../../lerobot/src/lerobot/motors/motors_bus.py#L498)查找当前速率和 ID，改 ID、改速率，最后按新 ID 校验型号。一次只接入一个待设电机，才能区分出厂 ID 相同的设备。
3. 正常连接使用 [握手](../../../lerobot/src/lerobot/motors/motors_bus.py#L414)：默认 1,000,000 波特、超时配置 50 ms。逐 ID 对照型号，区分无响应与型号错误；[固件一致性](../../../lerobot/src/lerobot/motors/motors_bus.py#L373)只在有对应版本寄存器的同一组定义内比较，例如 STS 与 SCS 分组。握手失败即关闭端口并重新抛错。
4. [独立校准入口](../../../lerobot/src/lerobot/scripts/lerobot_calibrate.py#L100) 先 `connect(calibrate=False)`，随后显式 `calibrate()`，最终断开。普通 SO 连接会在文件与设备不匹配时进入校准，再连接相机并配置舵机。一个相机初始化失败时，总线可能已经打开；[SO 的 is_connected](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L112) 要求总线与全部相机都连上。扩展设备时，应在局部初始化失败处释放已成功打开的资源。

## 校准状态分布在三个地方

[Robot 构造器](../../../lerobot/src/lerobot/robots/robot.py#L63) 从指定的 `calibration_dir` 或默认的机器人分类目录加载 `<id>.json`；[遥操作器](../../../lerobot/src/lerobot/teleoperators/teleoperator.py#L52) 使用自己的目录。默认目录还按 `name` 区分。SO100 和 SO101 在此版本共用 `SOFollower`，同目录同 ID 会选中同一份文件。两个同型设备交换 USB 端口后，若仍用原 ID，程序仍会取原文件。

文件进入设备的 `calibration`，再交给总线作数值转换的缓存。第三份状态位于电机可用的寄存器中。[is_calibrated](../../../lerobot/src/lerobot/motors/motors_bus.py#L719) 先比较关节名集合，再比较上下限，并仅在相应寄存器存在时比较偏移和方向。记录里的 `id` 不参与相等判断，型号与地址由握手把关。两台同型号舵机在机械上的安装位置若互换，识别这个偏差还要对照物理关节与映射。

选择沿用旧文件时，[设备先关扭矩再写校准](../../../lerobot/src/lerobot/robots/robot.py#L190)。串口 [write_calibration](../../../lerobot/src/lerobot/motors/motors_bus.py#L790) 写可用的 `Homing_Offset`、上下限并默认更新缓存。`Drive_Mode` 在新校准流程中单独写，Feetech 的软件方向保留在文件中。因此“读旧文件”和“重新测量并设方向”有不同的写入范围。

### 半圈偏移和行程中点为什么都要算

[record_calibration](../../../lerobot/src/lerobot/motors/motors_bus.py#L970) 先校验电机集合，关扭矩，设工作模式与方向。把关节置于行程中部时，程序清除旧偏移并读原始位置，令读数尽量接近编码器半圈。设每圈有 $N$ 步，原始位置为 $p$，型号给出的偏移符号为 $s\in\{-1,1\}$。按 [偏移计算](../../../lerobot/src/lerobot/motors/motors_bus.py#L854)：

$$
h=s\left(\left\lfloor\frac{N-1}{2}\right\rfloor-p\right),\qquad p_{\rm reported}=p+s h.
$$

取 $N=4096$、$p=3000$，目标为 2047。Dynamixel 的 $s=1$，偏移为 −953；Feetech 的 $s=-1$，偏移为 953。若原位置为 4095，后者需要 2048，但带符号位的幅值最多 2047，代码将它截到 2047，最终读数为 2048。这个单步偏差来自寄存器表示。

接着才记录实际行程。普通关节跟踪极值，相同的最小、最大读数会[触发错误](../../../lerobot/src/lerobot/motors/motors_bus.py#L925)。整圈关节使用 $[0,N-1]$，例如 SO 的 [wrist_roll](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L138)。返回校准表后，SO 再写回总线并保存文件。缺少工作模式或偏移寄存器的型号要走适配流程，例如 [Hope Jr 手](../../../lerobot/src/lerobot/robots/hope_jr/hope_jr_hand.py#L144)把五指分组交给 [RangeFinderGUI](../../../lerobot/src/lerobot/motors/calibration_gui.py#L339) 编辑行程，另存反向关节信息。

**半圈偏移把机械行程放在编码器的可用区间内；记录的行程中点决定上层数值零点。** 手动摆放的参考姿态若偏离实际行程中点，两个量就会不同。

### 同一读数的三种数值

串口默认只对 `Present_Position`、`Goal_Position` 做位置转换。设记录的范围是 $[a,b]$，当前寄存器值为 $v$，令 $u=(\operatorname{clip}(v,a,b)-a)/(b-a)$。对照 [读取转换](../../../lerobot/src/lerobot/motors/motors_bus.py#L1010) 与 [写入转换](../../../lerobot/src/lerobot/motors/motors_bus.py#L1039)：

| 模式 | 正向读取 | 写入前的处理 |
|---|---|---|
| `RANGE_M100_100` | $200u-100$；软件反向时再取负 | 先处理方向，夹到 $[-100,100]$，线性映射回行程，再取整数。 |
| `RANGE_0_100` | $100u$；软件反向时取 $100-100u$ | 先处理方向，夹到 $[0,100]$，再映射回行程。 |
| `DEGREES` | $(v-(a+b)/2)\,360/(N-1)$ | $\operatorname{int}(\theta(N-1)/360+(a+b)/2)$，此分支直接使用角度。 |

例如 $a=1000,b=3000,v=2500,N=4096$，三个数分别是 50、75、约 43.96°。若关节支持软件反向且方向位为 1，前两项变成 −50 和 25。**角度分支用原读数，也没有套用百分比模式的软件反向**。Dynamixel 通过自身方向寄存器反转；[软件反向条件](../../../lerobot/src/lerobot/motors/motors_bus.py#L289) 是缺少该寄存器。模型若要求度数，不能把百分比值直接改个列名；角度写入也要另查驱动的范围保护与工作模式。

## 发送命令后，哪一层拿到了反馈

串口 [sync_read](../../../lerobot/src/lerobot/motors/motors_bus.py#L1229) 把 ID 列表交给底层，传输失败转成 `ConnectionError`，若型号定义判定状态码表示拒绝读取，则抛 `RuntimeError`。`num_retry` 是额外重试次数，重试覆盖整组。返回后才把 ID 翻译回关节名、做单位转换。

[sync_write](../../../lerobot/src/lerobot/motors/motors_bus.py#L1254) 按协议、寄存器地址和大小分组发包，省去了逐个等待回包的时间。端口错误可被报告，单个舵机漏收则可能没有信号。要观察实际位置需另读 `Present_Position`。设置[工作模式](../../../lerobot/src/lerobot/motors/motors_bus.py#L626)时，先对全部所选电机验证模式可用，再逐台写，后半程若通信失败，先前各台已经可能改变模式。

串口的 [torque_disabled()](../../../lerobot/src/lerobot/motors/motors_bus.py#L701) 在 `finally` 中重新使能，即使进入时已处于关扭矩状态也会如此。`record_calibration()` 则让所选电机保持关闭，交给后续配置处理。[disconnect](../../../lerobot/src/lerobot/motors/motors_bus.py#L452) 可选关闭扭矩，即使该操作报错也会释放端口。对有重力负载的机械臂，释放扭矩会失去保持力；SO 的连接流程明确假设机械臂已处在可安全释放的位置。

### 两种 CAN 驱动复用动作语义，刷新策略不同

Damiao 和 Robstride 的 `Goal_Position` 接受度数。`Kp`、`Kd` 写入驱动保存的增益，之后的位置命令把它们与目标位置、零目标速度、零前馈力矩打包。看 [Damiao 打包](../../../lerobot/src/lerobot/motors/damiao/damiao.py#L439) 与 [Robstride 打包](../../../lerobot/src/lerobot/motors/robstride/robstride.py#L690)：角度和角速度先换算到弧度制，位置占 16 位，速度、刚度、阻尼、力矩各占 12 位，恰好 8 字节。物理量按型号范围截断再线性量化。例如 $K_p=250$ 在 $[0,500]$ 范围内，12 位无符号整数为 $\lfloor 0.5\times4095\rfloor=2047$。同样的二进制位置码在不同量程下可表示不同角度。

| 读取路径 | 刷新与丢包行为 |
|---|---|
| [Damiao.sync_read_all_states](../../../lerobot/src/lerobot/motors/damiao/damiao.py#L667) | 向选定电机发刷新请求，按 `recv_id` 收集反馈，更新位置、速度、力矩等缓存。缺回复时警告并返回该电机上次状态的副本。 |
| [Robstride._batch_refresh](../../../lerobot/src/lerobot/motors/robstride/robstride.py#L924) | 上次反馈距今短于 [20 ms](../../../lerobot/src/lerobot/motors/robstride/tables.py#L121) 时跳过主动查询；其余通过 `CAN_CMD_CLEAR_FAULT` 请求状态，再处理到达的消息。丢包也沿用缓存。 |

因此 100 Hz 的读取循环里，一对相邻读数完全相同可能源于缓存。20 ms 决定何时再发查询；连续丢包时，返回值可以更旧。两条总线的 [Damiao 校准写入](../../../lerobot/src/lerobot/motors/damiao/damiao.py#L746) 和 [Robstride 校准写入](../../../lerobot/src/lerobot/motors/robstride/robstride.py#L949) 均以本地缓存为主，零位操作另有入口。串口的“硬件寄存器逐项比对”不能直接套到这两种驱动上。控制器如何使用反馈、选择增益和保持目标，见 [[algorithms/control/control|真机控制与限幅]]。

[Damiao 量程表](../../../lerobot/src/lerobot/motors/damiao/tables.py#L98)还能解释为什么同一段总线录制换型号解读后，位置看似正常，速度却异常。DM4310 与 DM4340 的位置上限都是 12.5 rad；速度上限分别是 30 和 8 rad/s，力矩上限分别是 10 和 28 N·m。若速度码对应正向半量程，两套配置还原的速度约为 15 和 4 rad/s。对照 [OpenArm 主臂的映射](../../../lerobot/src/lerobot/teleoperators/openarm_leader/config_openarm_leader.py#L46)，同一条总线上肩部、肘部、腕部就会出现多种型号。

## 相机的消费者拿到哪个时刻

相机公共配置只约定宽、高和帧率等基本量。[旋转枚举](../../../lerobot/src/lerobot/cameras/configs.py#L33)把 `ROTATE_270` 的数值定义为 `-90`。[OpenCV 配置](../../../lerobot/src/lerobot/cameras/opencv/configuration_opencv.py#L61)默认 RGB、无旋转、预热 1 秒，构造时把颜色、旋转和后端转换为枚举。`fourcc` 若指定必须是四个字符。因此将选项名字中的 `270` 原样作为数值传入，会在打开相机之前就触发配置错误。

[相机构造工厂](../../../lerobot/src/lerobot/cameras/utils.py#L25) 按配置名生成 `opencv`、`intelrealsense`、`zmq` 或扩展设备。通过 [RobotConfig](../../../lerobot/src/lerobot/robots/config.py#L29) 的相机需提供宽、高和帧率，这让数据集在设备打开前就能确定形状。以 OpenCV 为例，配置宽 480、高 640、转 90° 时，[采集尺寸](../../../lerobot/src/lerobot/cameras/opencv/camera_opencv.py#L129)交换为宽 640、高 480；[处理后](../../../lerobot/src/lerobot/cameras/opencv/camera_opencv.py#L440)的数组形状为 `(640,480,3)`。若旋转相机后图像列尺寸异常，先分清原始采集宽高与输出数组的高宽顺序。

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

以 [OpenCV 读取线程](../../../lerobot/src/lerobot/cameras/opencv/camera_opencv.py#L475) 为例，缓存只有最新一帧。生产者在转换后记录 `perf_counter()`，在锁内一起更新帧和时间，再设置事件。消费者有三种选择：

- [read()](../../../lerobot/src/lerobot/cameras/opencv/camera_opencv.py#L408) 先清事件，调用 `async_read` 等后续通知，上限 10 秒。
- [async_read()](../../../lerobot/src/lerobot/cameras/opencv/camera_opencv.py#L568) 等事件，默认 200 ms；事件已置位就能直接取，取完清事件。多个消费者共享事件，各自没有独立帧队列。
- [read_latest()](../../../lerobot/src/lerobot/cameras/opencv/camera_opencv.py#L603) 持锁读取帧和时间，线程死亡或初帧尚未到来时报运行时错误，年龄超过默认 500 ms 抛 `TimeoutError`。它返回缓存引用，后续若要在画面上原地绘图，宜先复制。

30 Hz 控制循环读取 15 Hz 的相机，连续两轮取到同一帧很常见；年龄阈值衡量的是距本地缓存更新的时间。若 `observe` 偶尔等待一整帧，查机器人实际调的是哪一个方法，再看是否有额外的超时回退。

### RealSense：一起更新，分开读取

[配置](../../../lerobot/src/lerobot/cameras/realsense/configuration_realsense.py#L79) 要求 RGB 与深度至少启用一路；手动曝光、增益、白平衡需要彩色流。[预热](../../../lerobot/src/lerobot/cameras/realsense/camera_realsense.py#L281) 遇到超时或连接错误时释放该次资源，最多尝试三次，最后一次之前会请求硬件重置。打开管线本身在预热异常处理范围外。

[后台循环](../../../lerobot/src/lerobot/cameras/realsense/camera_realsense.py#L685) 从同一帧组取彩色与深度，把二维深度补成 `(H,W,1)`，在一次加锁内写入两张图和共同时间。彩色、深度的 [异步读取](../../../lerobot/src/lerobot/cameras/realsense/camera_realsense.py#L776) 共用新帧事件；先取彩色并清掉事件，接下来的深度读取可能等到下一组。SO 通过 [DepthCamera 协议和开关](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L92)声明 `<相机名>_depth`，实际[分两次读取最新缓存](../../../lerobot/src/lerobot/robots/so_follower/so_follower.py#L176)。线程若恰在中间更新，两张图也能跨组。需要逐像素联合计算时，还要核对帧组标识、内外参和空间配准；相同的高宽只说明栅格尺寸相同。

### ZMQ：相机名字也会影响数据质量

[图像服务器](../../../lerobot/src/lerobot/cameras/zmq/image_server.py#L147)按每路最新时间挑出自上次发布后更新的图，组成 `timestamps` 与 `images`，图像是 JPEG 的 Base64 文本。客户端[订阅时启用 CONFLATE](../../../lerobot/src/lerobot/cameras/zmq/camera_zmq.py#L127)，随后[按名称选图](../../../lerobot/src/lerobot/cameras/zmq/camera_zmq.py#L192)：找不到指定名字而字典非空时，取第一张；空字典报错。假设慢速腕部相机这一轮没有新图，消息只有头部相机，即使 `camera_name` 配置正确，腕部订阅者也可能取到头部图。尺寸相同时，列形状校验发现不了视角替换。

客户端解码后以本机时间[刷新缓存](../../../lerobot/src/lerobot/cameras/zmq/camera_zmq.py#L256)，`read_latest` 的默认年龄上限是 [1000 ms](../../../lerobot/src/lerobot/cameras/zmq/camera_zmq.py#L341)。要定位网络滞后，应另看发布端时间和时钟差；要定位错视角，应先核对实际消息键。进入 [[architecture/hardware/recording|采集与回放]] 后，写入器再按帧序号生成数据集时间戳，这已经是第三个时间基准。

### Asimov：视频与控制共用一条 SDK 连接

[AsimovCamera](../../../lerobot/src/lerobot/robots/asimov/camera_asimov.py#L71) 由机器人注入机载视频流，单独调用 `connect()` 会报错。机器人先[核对视频配置中的主机与控制目标](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L187)，避免同时连接多台设备时把另一台的画面配给当前动作。相机检查 `rgb8`、`uint8` 和三通道形状，尺寸不符时用双线性插值缩放到配置大小，默认输出 `(480,640,3)`。

[read_latest()](../../../lerobot/src/lerobot/robots/asimov/camera_asimov.py#L96) 直接检查 SDK 返回的 `age_s`。缺帧、年龄非有限或超过默认 500 ms 时抛 `TimeoutError`。机身捕获该异常，改用 `read()` 等一张新图，默认最多 2 s。若等了 0.8 s 才恢复，之前的速度命令按默认 0.25 s 已经过期；[观测代码](../../../lerobot/src/lerobot/robots/asimov/asimov.py#L241)会重新取机身状态再组帧。断开相机只清掉流引用，共用连接由机器人关闭。不同机身如何决定状态时效与命令的有效期，见 [[architecture/hardware/embodiment|机器人与遥操作器]]。
