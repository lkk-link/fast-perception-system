# T159-N5 Orin NX 交付

核心以 n5_verified_inputs.json 与原始 T159-N5.zip 的 76 文件哈希核验为准。交付仅增加打印、可选计时、相机输入适配与滑窗启动开关；不修改 PanopticNDT 评分脚本。原始 N5 的前70场景结果不代表新相机或 Jetson 已通过。

## ARM64 / sm_87

优先复用 12月17日机载环境，不照搬 docs/reproduction.md 的桌面 x86 CUDA 12.8/PyTorch 安装命令。现场记录 JetPack/L4T、Python、torch、CUDA、nvblox 和模型哈希。必须在 Jetson 上编译 native_online、native_stream、native_rolling 适配器；不得复制 5090 的 .so。nvblox 构建使用 CMAKE_CUDA_ARCHITECTURES=87、TORCH_CUDA_ARCH_LIST=8.7，工具链取现场兼容版本。build.py 复用本地 compile_commands.json，禁止带入桌面构建缓存。运行不依赖桌面窗口；Open3D 仅导出网格也须核实 ARM64 可用。

FAST_PERCEPTION_ROOT 指向本机资产目录；源码与资产可分离。模型由 model-lock.json 锁定。启动脚本需要资产目录 env-unified/bin/python、env-unified.sh 与 runs；若现场不同，创建独立交付资产目录或明确配置，不能覆盖现役环境。CUDA_HOME 显式指向现场 CUDA。

## 相机配置

run_workstation.sh 接收配置文件。必填 COLOR_TOPIC、DEPTH_TOPIC、INFO_TOPIC、ODOM_TOPIC、ODOM_PARENT、ODOM_CHILD、OPTICAL_FRAME、CALIBRATION。DEPTH_SCALE 必须用现场驱动确认值（米/整数深度单位），不能因默认0.001就视作已核实。支持 rgb8/bgr8 和16UC1/32FC1；内参逐帧来自 camera_info。新适配取消传感器640×480硬限制，将同分辨率已对齐 RGB/深度及内参一致缩放至模型固定640×480网格；该尺寸是模型输入协议，不是旧相机内参。原始录包保留原分辨率。

输入必须已经对齐到彩色光学坐标，且已去畸变。RECTIFIED_INPUT=1 仅描述已去畸变图像，不执行去畸变。CALIBRATION 是4×4嵌套 JSON 数组 T_body_camera，满足 p_body=T_body_camera*p_camera。若现场提供 T_lidar_camera，须先确认 FAST-LIO body 与 MID360 坐标关系并组合；不得仅改文件名或擅自转置。单位米。

组帧仍采用严格相等 RGB/Depth/CameraInfo 源时间戳；现场须开启驱动同步/对齐并检查。如果不同，不可伪造同一时间戳，先解决同步或另行验证有界近似同步适配。D555 NativeROS 可能直接发布带序列号话题，禁止沿用D435i默认名。

在线启动配置 ROLLING_MAIN_MAP=1、MAIN_KEEP_RADIUS_M=3.5、PUBLISH_SIDE_M=3；4cm地图、75³发布缓存。KEEP_INPUT_FRAMES=1 保留回放输入。测试者负责遥控运动。

## 精度与计时

首个分辨率进入真实 Linear 输出 hook，强制检查 torch.float16，打印 IRSA_FP16_LINEAR；每个新推理网格8个探针，错误立即退出。不得用关闭门禁来解决环境问题。tf32_irsa 开关并不等于核心实际TF32，实证以hook为准。

bench_onboard_orin.py 默认N5配置，--resolution-policy dense_480 为FP16稠密对照；--rolling-main-map 启用主图滑窗。--cuda-events 额外输出六个互斥区间：schedule、irsa、geometry_semantics、instances、rolling_refinement、cube_query。它们是同一CUDA stream的事件区间，含CPU提交空隙，不能称纯kernel耗时；不包含文件解码、记录、ROS传输。主性能与能耗用未开启该选项的同输入运行，剖析单独运行。正式端到端指标必须另测传感器到订阅端。

参考：NVIDIA tegrastats 的 interval 单位是毫秒：https://docs.nvidia.com/jetson/archives/r36.4.3/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html 。D555话题以现场及官方NativeROS文档为准：https://github.com/realsenseai/RealSenseNativeROS/blob/main/README.md 。
