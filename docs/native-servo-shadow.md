# 方案 B 的原生 Servo 验证

原生核心和 Python 转接通过现有 `HardwareTxOwner` 的发送代码运行。Shadow 用模拟 SDK 验证发送路径，支持模拟数据和真机 HOLD 的只读反馈。生产服务在启动时读取环境变量 `NERO_NATIVE_SERVO_TRACKING=1` 或 `config/osc.json` 中的 `runtime.native_servo_tracking: true` 来启用原生 Tracking，Web、PICO 和 π₀.₅ 继续经现有 OSC 会话入口。

## 构建和验证

```powershell
.\scripts\build-native-servo.ps1 -Zig 'C:\path\to\zig.exe' -Test
.\.venv\Scripts\python.exe scripts/benchmark-native-servo-shadow.py --duration 8 --capture-dir runtime/native_servo/shadow-100hz
.\.venv\Scripts\python.exe scripts/benchmark-native-servo-shadow.py --duration 8 --servo-hz 250 --capture-dir runtime/native_servo/shadow-250hz
.\.venv\Scripts\python.exe scripts/benchmark-native-servo-shadow.py --duration 8 --live-feedback --capture-dir runtime/native_servo/hold-100hz
```

构建依赖项目 Python 3.12、pybind11 和 Windows x64 Zig。每轮请使用新的采集目录。

## 线程和安全边界

- C++ Servo 按单调时钟固定节拍生成七关节参考。它读取容量为一的目标、反馈和重力缓冲，发布最新参考，并异步接收完整批次的发送结果。Python 转接线程等待参考时释放 GIL。
- 转接通过现有 `HardwareTxOwner` 提交。调度及最终检查复用 epoch、控制权和发送代际屏障，对原生参考额外校验有效期、反馈新鲜度和位移连续性。MIT 继续用原 SDK 的位置、速度、增益和力矩字段。现有重力管理器已限幅的 SDK 力矩可以直接传入核心，以维持 MIT 切入支撑。
- 普通运动和制动参考均使用有界缓冲。原生普通运动不得替换待发的 Python 或制动参考。部分发送失败会影响本 epoch 的继续发送。制动还需完整批次提交、静止反馈和外部 HOLD 回读确认。
- Shadow 的 SDK 耗时包括 Python 发送路径和模拟 SDK 调用。真机反馈模式仍经过 HTTP 缓存，周期和反馈年龄以各自的时间基准统计。针对此路径获得的 SEND 样本数和耗时仅适用于离线验证。

## 真机接入

启用后，OSC 进入 RUNNING 时创建原生转接并提交同一轮控制采样的关节反馈、目标和 SDK 空间重力。接收时间取该组关节和电机缓存中最旧的时间戳。进入停止或切换 epoch 时撤销转接，原有 Python 安全路径接续最后一批完整发送的参考，负责制动、模式切换和 HOLD 确认。重力平衡实验沿用专用入口。

仅在控制台显示 `HOLD / NORMAL / IDLE` 且已完成现场确认后启用真机试跑。会话切入前检查原生扩展可加载。试验可通过服务端 `osc_send_timing` 的 `native_servo_reference` 字段识别原生批次。发送诊断中的 `native_servo` 提供当前 epoch 的拍数、跳拍、确认数和核心耗时。
