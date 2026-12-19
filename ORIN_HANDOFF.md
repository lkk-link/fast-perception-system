# G1 Orin NX 16 GB · T159-N8-P 现场操作

先读 [执行任务](TEAMMATE_PROMPT.md) 和 [验证范围](VALIDATION.md)。在单独的源码目录和独立结果目录中运行。在 ROS 2 端使用系统 Python，在建图端使用模型环境 Python。以下各段在同一 Bash 终端、源码根目录运行，尖括号替换为现场实值。

## 1. 核对环境与源码

先记录当前软件版本、服务、功耗模式、连接方式和回退命令。优先复用已有可用的 G1 资产环境。不安装桌面版轮子，不替换现役驱动和服务，不在旧目录切分支。

```bash
git rev-parse HEAD
git status --short
uname -m
cat /etc/nv_tegra_release
nvpmodel -q --verbose
export FAST_PERCEPTION_ROOT='<现场资产绝对路径>'
export CUDA_HOME='<现场核实的 CUDA 根目录>'
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ASSETS="$(realpath -e "$FAST_PERCEPTION_ROOT")"
source "$ASSETS/env-unified.sh"
test "$FAST_PERCEPTION_ROOT" = "$ASSETS" || { echo '资产根目录改变，请先核实'; exit 1; }
PY="$ASSETS/env-unified/bin/python"
"$PY" -B deploy/g1/check_n8p.py
"$PY" -B -c 'import sys, torch, platform; print(sys.version, platform.machine(), torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
"$CUDA_HOME/bin/nvcc" --version
```

建图 Python 要支持 `hashlib.file_digest`（Python 3.11+），ROS 2 使用其配套的系统 Python。Orin 必须是 aarch64、计算能力 (8, 7)。检查项目实际加载的 nvblox 绑定、torch ABI、CUDA、Open3D、模型和适配器。确认项目根目录和资产路径没有被旧 PYTHONPATH、用户安装包或配置文件覆盖。清除指向旧版本的 `FAST_PERCEPTION_LOCAL_PROFILE` 覆盖。不要用 Python 的 -O 跳过测试断言。

## 2. 本机编译与自检

建图使用四个库。online 和 stream 适配器从资产根读取，rolling 可单独指定，N8-P 的表面查询库只能从当前检出目录的 `native_n8_surface/` 加载。

- 已有 online、stream 库可在确认源码、ARM64、sm_87、ABI 与 nvblox 匹配后复用。online 优先读取 `variants/unified/native_online_adapter/`，其次读 `native_online_adapter/`。stream 读 `native_stream_adapter/`。核对实际命中的文件。
- 若需要重建这些库，使用独立的本机资产副本和本机生成的 nvblox 编译清单。原生脚本从脚本所在目录推导资产根。先检查源码版本 `7f4d5de40102d921460030f915a9a8deb48e35d8`、`variants/unified/build/nvblox-python/compile_commands.json`、绑定和 CUDA 架构。使用本分支的适配器源码，在对应资产布局下依次运行 `native_online_adapter/build.py` 与 `native_stream_adapter/build.py`，不要把 x86 的 .so、编译缓存或旧机的绝对路径带到 Orin。缺少依赖时先列出实际缺项。
- 下面将滑窗库构建到新的目录。已有核验通过的匹配版本可直接导出其绝对路径为 `FAST_PERCEPTION_ROLLING_LIB`。切换终端后也须重新导出。N8-P 库必须在本次独立源码检出中构建。

```bash
export CMAKE_CUDA_ARCHITECTURES=87 TORCH_CUDA_ARCH_LIST=8.7
BUILD="$(mktemp -d "$ASSETS/runs/n8p_build_XXXXXXXX")"
export FAST_PERCEPTION_ROLLING_LIB="$BUILD/libfast_perception_rolling.so"
"$PY" -B native_rolling_adapter/build.py "$ASSETS" --output "$FAST_PERCEPTION_ROLLING_LIB"
"$PY" -B native_n8_surface/build.py
"$PY" -B deploy/g1/check_n8p.py --device
"$PY" -B tests_n8p/test_links.py cuda
"$PY" -B tests_n8p/test_protected_snapshot.py cuda
"$PY" -B tests_n8p/test_publish.py cuda
"$PY" -B tests_n8p/test_wire.py
"$PY" -B deploy/g1/refinement/test_orin.py
"$PY" -B deploy/g1/refinement/test_rolling_main_map.py
( source /opt/ros/humble/setup.bash && /usr/bin/python3 -B deploy/g1/test_d555_grid.py )
```

逐条核查返回码。保留 `N8P_SOURCE_OK`、`MODELS_OK`、四个 `NATIVE` 路径与哈希、`N8P_LIBRARY_OK`、编译清单和测试日志。设备检查校验 ELF 机型、源码、模型、N8-P 库及构建记录，仍需用 `file`、`ldd` 和本机 CUDA 构建记录确认其他库的依赖及目标架构。严禁在 Orin 上用 `--workstation-test` 绕过检查。

## 3. 阶段 A 的同输入命令

历史分支 `orin-nx-bench-20261217` 的完整提交为 `ec4ccbab06a526826b153498b493b4085ac57a78`。可在队友电脑用独立检出取回 `G1_实走与功耗_20261217/G1_实走交付_20261217/runs/field01/input_received/`，传到 Orin 新目录。包内 `deploy/g1/field01.sha256` 来自该提交的 `G1_功耗补充实验_20261217/logs/field01.sha256`。校验器逐一核对 194 个文件和原始文件名，禁止重新编号。

```bash
INPUT='<机载 field01/input_received 绝对路径>'
"$PY" -B deploy/g1/check_n8p.py --input-dir "$INPUT"
SERIES="$(mktemp -d "$ASSETS/runs/n8p_offline_XXXXXXXX")"
run_n8p_trial() {
    local name="$1"
    shift
    "$PY" -B deploy/g1/app/bench_onboard_orin.py --input-dir "$INPUT" \
        --run "$SERIES/$name" --warmup 30 --frames 150 --rolling-main-map \
        --main-keep-radius-m 3.5 --publish-side-m 3 "$@"
}
```

每种功耗模式新建 SERIES，按提示词要求先接好监测，再分别执行。实测组默认低分辨率 384×512；历史口径的低分辨率为 320×416。两者分开命名。

```bash
run_n8p_trial dense_480 --resolution-policy dense_480
run_n8p_trial N8P --resolution-policy map_certified
run_n8p_trial matched_320 --resolution-policy map_certified --low-res 320x416
run_n8p_trial profile_dense --resolution-policy dense_480 --cuda-events
run_n8p_trial profile_N8P --resolution-policy map_certified --cuda-events
```

按实际输入网格逐项检查 `$SERIES/<组名>/irsa_direct.log` 内的 `IRSA_FP16_LINEAR` 与 `result.json` 内的 `fp16_linear_hits`。每个用到的推理尺寸都须有 8 个核心 Linear 探针，实际 dtype 必须为 `torch.float16`。首帧或切换分辨率报错立即停止本组并保留现场。不要用全局 TF32 标志代替 Linear 的真实输出，也不要关闭 FP16 门禁。

`frames.jsonl` 的第一条计量帧是第 31 条。按 `total_ms` 计算处理均值、P95 及 FPS，保留 `measure_begin_monotonic_s` 和 `measure_end_monotonic_s`。若能耗使用第 31 帧开始到第 180 帧结束的连续区间，包含帧间等待，另外给出该区间吞吐率，注明与处理耗时的差别。六段事件在 `cuda_stage_ms`，包含 CPU 提交间隙。主速度、功耗与剖析分开。用 `input_sha256` 确认各组同帧配对，文件哈希用上面的清单核对。

## 4. 阶段 B 的 D555 + FAST-LIO

复制 `deploy/g1/site.example.sh` 到源码目录外的新文件。只使用现场核实的配置，明确填写 COLOR_TOPIC、DEPTH_TOPIC、INFO_TOPIC、ODOM_TOPIC、ODOM_PARENT、ODOM_CHILD、OPTICAL_FRAME、CALIBRATION、DEPTH_SCALE、RECTIFIED_INPUT 和实际 QoS。CALIBRATION 指向 4×4 嵌套数组 JSON，单位米，满足 `p_body = T_body_camera * p_camera`。核实 FAST-LIO 里程计子坐标系和 MID360 的关系，勿将反向外参直接套用。

输入为已对齐、已去畸变、同一光学坐标和同一尺寸的 RGB/深度/CameraInfo。RGB 支持 rgb8 或 bgr8，16UC1 用核实后的米/单位，32FC1 应为米。驱动的 RGB、深度、CameraInfo 源时间戳须逐组三者相同且跨组递增。内参随实际图像一起缩放到模型的 640×480 输入网格。RECTIFIED_INPUT 仅声明上游处理状态。原始录制保留原分辨率。

现场配置中设置 `ROLLING_MAIN_MAP=1`、`MAIN_KEEP_RADIUS_M=3.5`、`PUBLISH_SIDE_M=3`、`KEEP_INPUT_FRAMES=1`。不要覆盖已导出的 FAST_PERCEPTION_ROOT 或 FAST_PERCEPTION_ROLLING_LIB。先静止核验，必须由现场人员确认标定和静止结果后才能进行下一阶段。配置文件如指定 FRAMES，会覆盖下面的环境值。

```bash
CFG='<核对过的配置文件绝对路径>'
FRAMES=30 bash deploy/g1/run_workstation.sh stationary "$CFG"
```

另起一次新运行，现场人员负责遥控和安全。仅在人员授权并已开始传感器记录后执行以下感知命令。

```bash
FRAMES=180 bash deploy/g1/run_workstation.sh walk "$CFG"
```

FRAMES 是目标有效输入包数量。以实际处理和订阅数为准。保存各启动进程日志、`irsa_direct.log`、`input_received/`、`source-result.json`、`reader.json`、`result.json`、`last_received_map.npz`、`fused_final.npz`、`instances_final.npz`、两张 .blox、末帧 PLY 与属性 NPZ。保持传感器运行到导出成功。接收端保留 10 个字段，若需全景掩码，按 `app/panoptic_output.py` 的 `panoptic_void` 单独重建，未知体素不得视为空闲。

## 5. 回退

测试前记录现场原进程、启动方式、资产路径、功耗和配置快照。只停止本次测试启动的进程，保留日志，恢复现场原有功耗与环境。原服务若由现场人员管理，按其授权和原流程恢复。新代码、CUDA 库和测试数据均独立放置，无需覆盖旧版或重置对方的工作树。
