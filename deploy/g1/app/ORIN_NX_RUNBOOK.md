# G1 · Orin NX 16 GB 离线测试

**推荐用同一段有位移的录制数据，开滑窗跑一次 `full`。** 全程离线回放，不发运动命令，不需要 ROS。先确认机器人处于安全静止状态、供电散热正常，关闭无关负载。脚本只查询功耗模式和时钟，不调频、不安装包、不下载权重。

## 1　上机前核对

- 在交付的仓库根目录操作，保留 Git 元数据。T127 起点为 `ba22786b1f6dcbe630814d38971331ebfb847553`。保持 `profile.json` 和 `model-lock.json` 原始字节，避免复制时转换换行。
- 预先备好 Orin 本机 Python 3.10+、CUDA PyTorch、IRSAFormer 源码、锁定的两个权重与缓存、模型参数、nvblox_torch，以及 online、stream、feature_pool、rolling 四个原生适配器。用本机 aarch64 / sm_87 构建，勿带入 5090 的 sm_120 专用库。确认 `cuobjdump`、`nvpmodel`、`jetson_clocks`、`tegrastats` 可用，当前账号可读 `dmesg`。缺权限请现场管理员处理，勿关闭保护。
- 输入选一个 ScanNet v4 `.sens` 文件，或 G1 的 `input_received` 目录。目录仅放按序编号的 `.npz` 帧，包含 `frame_id timestamp_ns rgb depth_m rgb_valid K T_map_camera`。深度单位米，480×640 对齐，时间戳严格递增。默认需至少 180 个可用帧。长测建议用走出 3.5 m 再回访的轨迹。

## 2　按顺序运行

把输入路径和 CUDA 目录换成本机实际值。若运行资产另放，先在资产目录加载其环境，确认 `FAST_PERCEPTION_ROOT` 指向含 `models`、`src`、`runs` 和原生库的目录，再回交付仓库执行脚本。

```bash
export CUDA_HOME=/usr/local/cuda
source ./env-unified.sh
py="$FAST_PERCEPTION_ROOT/env-unified/bin/python"
bench=deploy/g1/app/bench_onboard_orin.py
clip=/data/scene0000_00/scene0000_00.sens
# 也可用 clip=/data/g1/input_received
"$py" -B "$bench" --preflight --input "$clip" --rolling-main-map
```

看到 `preflight` 为 `OK` 后核对提交、脏文件、版本、温度条件和功耗模式。发现异常先处理。单独自检不启动模型。完整测试也会强制重新自检。

```bash
"$py" -B "$bench" --suite full --input "$clip" --rolling-main-map --frames 180
```

保持前台运行，等到打印 `Verified archive`。只需要某一段时把 `full` 换成 `smoke`、`p0`、`p1` 或 `p2`。每次生成独立 UTC 时间戳目录。默认使用 T127 的 TF32 设置，低清 320×416、票重 1.0，高清 480×640、票重 2.0，无衰减。可单独加 `--low-res 384x512` 或 `--precision fp32|fp16`，分开标注批次。FP16 使用 IRSA 前向自动混合精度，地图证据仍是 FP32。

| 阶段 | 现场核对项 |
| --- | --- |
| smoke | 同一输入、画布、随机状态对照 FP32 与 FP16，各 5 张高清和低清。每对均须有限、有效区 IoU ≥ 0.99、共同有效区类别一致率 ≥ 95%、概率平均绝对误差 ≤ 0.01。任一失败停止后续组。阈值是本包的工程筛查值，不能作为 PQ 验收。 |
| idle | 无模型进程时采 30 秒空载，tegrastats 间隔 100 ms，至少 270 个输入功率样本。 |
| P0 | T058 式全算力 480、均匀 384、均匀 320、v3 地图触发、同预算固定间隔。保留 T127 建图路径。末组分别匹配地图组预热段和计时段的高清帧数。 |
| P1 | 先 384 后 480，仅测速。480 全图 300 个 2×2 块。384 全合并仅有 192 个，故中心 12×12 原样保留，外围 156 块均值合并，合计 300。两组均保留 5 个前缀和 64 维头，压缩仅经过 blocks[2..20]。384 失败不跑 480，P1 未通过不进长测。 |
| P2 | 强制滑窗，预热后连续 600 秒，输入耗尽后接续时间戳循环，不重置地图。看回收量、池大小、系统内存、频率、温度与首尾延迟。若 `evicted_blocks=0`，这段数据未覆盖回收。 |

每个模型组启动独立进程，先对 480 和 320 各预热 3 次，涉及 384 时也预热 384。P0/P1 总帧数可设 150–300，含 30 帧建图预热。默认评测不启用滑窗或 K300。G1 启动器可用 `G1_ROLLING_MAIN_MAP=1`，或在 `run_sim_mapping.py` 原有网关参数上追加 `--rolling-main-map`、`--low-res 320x416|384x512`、`--amr-mode map_certified|fixed_interval|dense_480|uniform_384|uniform_320`。仅 `dense_480` 或 `uniform_384` 可加 `--probe-k300`。普通 fixed_interval 仍每 4 帧高清一次。

## 3　红线与读数

**1 Hz 看门狗只管理当前组，不自动重试。** 组前 MemAvailable < 3072 MiB 记 SKIP。系统已用量（MemTotal 减 MemAvailable）> 14 GiB、相对组前 swap 增长 > 512 MiB、温度 ≥ 95 °C（可用 `--temp-c 90` 收紧）、负载期 GR3D 比本组观测峰值下降超过 20% 持续 30 秒、主证据池 > 700 MiB、新 OOM/NVRM 或关键监控失效均中止该组。遇异常可按 Ctrl+C，保留 ABORT、SKIP 和原始日志，不要手动强行升档。

- 4 cm 滑窗按相机到块包围盒的最短距离保留 3.5 m，发布 3 m 立方体。8192 个固定槽含语义、实例体素和块坐标，共 668.1875 MiB，首帧及每 100 帧上报。模型、原生池、实例目录、临时张量和系统内存另计。完全离窗的实例再出现可获新 ID。
- `wall_clock_ms` 从帧已解码到更新、3 m 查询、发布数组就绪和 CUDA 同步，不含解码、落盘和 ROS。六段 CUDA Event 依次覆盖块 0–1、2–20、21–23、解码与后处理、拷贝与描述子、建图与查询。事件间隔含同步等待，前处理部分在六段之外。`f_Orin` 取计时段中间 19 块总耗时除以总墙钟时间。`probed` 是地图风险探测，`probe_k300` 指压缩实验。
- `tegrastats.log` 按 epoch 纳秒和阶段标记，功率按输入轨采样，净单帧能耗扣除同批空载。P2 要结合 `watchdog.jsonl` 判断整机内存增长。一次回放不能证明全场景精度或长期无泄漏。

## 4　回传

每个目录都有 `manifest.json`、`frames.csv`、`tegrastats.log`、`summary.json`、`status.json`、`stderr.log`、`dmesg_tail.log`。未运行的阶段可能只有文件头。程序会重算成功组统计、生成内部 `SHA256SUMS`、逐项回读压缩包，再生成外部校验文件。出现 ABORT 或 SKIP 时退出码非零，仍需回传。按终端显示替换时间戳，检查 `suite.json` 和校验结果。

```bash
cd results
stamp=替换为本次UTC目录名
cat "$stamp/suite.json"
sha256sum -c "$stamp.tar.gz.sha256"
(cd "$stamp" && sha256sum -c SHA256SUMS)
```

回传同批 **`.tar.gz` 和 `.tar.gz.sha256`**，注明输入、供电散热条件和异常。即便失败也保留首轮包。包内含主机路径和内核日志，只交项目授权人员。
