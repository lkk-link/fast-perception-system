# 复核说明 · T159-N8-P

## 测试在哪里运行

感知推理、几何融合、实例关联、滚动地图查询及功耗采集都在 G1 的 Orin NX 16 GB 上运行。工作站只转发 SSH，队友电脑做文件校验、离线统计与可视化。测量容器关闭网络，仅读取历史输入，没有启动运动、导航、雷达或相机。主测速度仅覆盖机载处理，ROS 订阅端出图速度仍待实测。

| 项目 | 本轮记录 |
|---|---|
| 新代码 | [orin-nx-t159n8p-fp16 · 10d026f0c7aaf07c2e68fbaa82412ab8c51e873a](https://github.com/lkk-link/fast-perception-system/tree/10d026f0c7aaf07c2e68fbaa82412ab8c51e873a) |
| 旧归档 | [orin-nx-bench-20261217 · ec4ccbab06a526826b153498b493b4085ac57a78](https://github.com/lkk-link/fast-perception-system/tree/ec4ccbab06a526826b153498b493b4085ac57a78)，12 月 17 日 field01 的 81 ms 补充轮 |
| 系统 | aarch64 · L4T R35.3.1 · Orin SM 8.7 · CUDA 12.2 · nvcc 12.2.140 |
| 容器环境 | Python 3.10.12 · Torch 2.3.0 · C++11 ABI 1 · Open3D 0.20.0 · nvblox `7f4d5de40102d921460030f915a9a8deb48e35d8` |
| 核验 | 90 份锁定文件，backbone、checkpoint，原生库及其构建清单。online、stream、rolling 复用经过核验的机载构建，N8 surface 在本次检出中重新编译 |
| 本机编译产物 SHA-256 | `59eda90613363ba421c2d7d136fc46785d7c9896b9495b526e35fabfe0db24d5` |
| 输入 | 194 项原始 LF 清单 SHA-256 为 `a771ef01af245a7edc730249b40f9d050091008161dc5226f157bb28c66d8fb3`。使用原顺序前 180 项，子清单 SHA-256 为 `2833e8a7d8ce7584b3f8bf14bc5cd1e59ce4ffe0e41ccf99122ce0fad1975e8b` |
| 地图 | 4 cm 体素，3 m 局部立方体，75³ 即 421,875 个查询点，3.5 m 主图保留半径 |

## 兼容性与失败记录

1. Windows 首次检出触发行尾转换，原检查器报告文件不符。重新用 LF 独立检出，同一提交在本地 Python 3.11 的原版检查器通过源码和输入校验。
2. 机载原检查器要求 Python ≥3.11。复用环境为 3.10.12，原检查失败。在源码树外的检查器副本中将版本条件改为 3.10 及以上并要求 `hashlib.file_digest` 可调用，提供流式实现并核对空串、短串、大样本的摘要。源码、模型、架构、设备和库检查保留。结论限于这个兼容环境，原生 3.11 机载环境尚未验证。
3. 第一次机载测试遇到 Torch 2.3 无法接收设备名的 autocast 状态接口。部署层把 CPU 与 CUDA 查询分别转给对应原生接口，未硬编码返回值或修改精度策略。随后通过 links、protected_snapshot、publish 的 CUDA 测试，wire 测试，7 项 Orin 自检，18 项滑窗测试以及 ROS 2 合成 D555 网格检查。
4. 首次启动全高清组时 Git 拒绝跨用户读取工作树，未进入推理。改由检出目录所有者验证提交和工作树，保留失败记录后从新目录重测。以上变更均限部署层，未修改算法、权重、几何、FP16 门禁或评分脚本。
5. 每个实际网格都在首次出现时核验 8 个 Linear 的 `torch.float16`，结束后复核 `result.json` 中的各层命中。见[原始探针行与计数](A_same_input/fp16.log)，每组的探针行按网格首次出现顺序记录。此次验证不据此推断所有算子都是 FP16。

## 运行参数

以下为容器内实际计量命令的可移植写法。环境和资产按锁定提交的 ORIN_HANDOFF 设置。`PY` 指向模型环境，`INPUT` 指向已核验的 input_received，`SERIES` 每种模式使用独立新目录。每组单独起进程和监测器，批次之间不复用模型状态。

```bash
export CUDA_HOME=/usr/local/cuda CMAKE_CUDA_ARCHITECTURES=87 TORCH_CUDA_ARCH_LIST=8.7
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
"$PY" -B native_n8_surface/build.py
trial() {
  local name="$1"
  shift
  "$PY" -B deploy/g1/app/bench_onboard_orin.py --input-dir "$INPUT" --run "$SERIES/$name" \
    --warmup 30 --frames 150 --rolling-main-map --main-keep-radius-m 3.5 --publish-side-m 3 "$@"
}
trial dense_480 --resolution-policy dense_480
trial N8P --resolution-policy map_certified
trial matched_320 --resolution-policy map_certified --low-res 320x416
trial profile_dense --resolution-policy dense_480 --cuda-events
trial profile_N8P --resolution-policy map_certified --cuda-events
trial profile_matched_320 --resolution-policy map_certified --low-res 320x416 --cuda-events
```

第三组剖析是补充对照。设备模式从现场的 `nvpmodel -q --verbose` 及配置核定，MAXN 为 0，25W 为 3。仅在静止授权期间用 `sudo nvpmodel -m 3` 临时切换，退出时执行 `sudo nvpmodel -m 0` 并再次检查。没有锁频或修改保护阈值。Docker、带电源轨的 tegrastats 和模式切换用机载授权，模型进程使用普通用户。

## 数值口径

- 使用原装相机实走中实际处理的 194 个包，未取同步源的 234 包前缀。主测与剖析逐帧核对 ID、时间戳和载荷哈希。预热 30 帧后计量从 `000037.npz` 到 `000216.npz` 共 150 帧。处理 FPS 等于 1000 除以 `total_ms` 均值。P95 用排序后 0.95 × (n−1) 位置线性插值。连续吞吐按 150 除以第 31 帧开始至第 180 帧结束的时间，包含帧间开销。剖析事件覆盖 CPU 提交间隔。
- 每组独立运行 `tegrastats --interval 81`。按主机接收的单调时间，取 VDD_IN 斜杠前的瞬时毫瓦值，除以 1000 后按相邻实测间隔梯形积分，两端在相邻实测点间线性插值。空闲基线按本模式至少 60 秒总焦耳数除以实测时长。总 J/帧 = 计量连续窗总焦耳数 ÷ 150，净 J/帧 = (总焦耳数 − 空闲瓦数 × 窗长) ÷ 150。该口径对应 [NVIDIA R35.3.1 的模块输入电源轨](https://docs.nvidia.com/jetson/archives/r35.3.1/DeveloperGuide/text/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)，不加总子电源轨，不含整台机器人运动耗电。81 ms 是命令参数，真实间隔由采样记录决定。
- 系统统一内存按 MemTotal 减 MemAvailable 采样。进程 RSS 来自主进程，Torch 峰值取初始化后重置的分配统计，含预热。三者有重叠，不能相加。证据池用峰值容量块数 × (167 × 512 + 24) 字节估算。表中 MiB 为 2²⁰ 字节。主表单列计量段，另保留全程峰值以覆盖加载。
- 现场保护覆盖启动前可用内存 3 GiB、最高温 95°C、系统已用 14 GiB、Swap 增长 512 MiB、主池 700 MiB、内核日志中的 OOM、杀进程、NVRM 关键词和 GPU 低于运行峰值 80% 持续 30 秒。OC1、OC2、OC3 另由硬件计数器记录。OC3 保护已启用。[NVIDIA R35.4.1 同机型事件表](https://docs.nvidia.com/jetson/archives/r35.4.1/DeveloperGuide/text/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)将 OC3 对应到瞬时功耗限制。机载系统版本更早，事件解释仅作参考。计量窗内界取窗内首末计数差，外界取包围该窗的两点差。事件次数不能换算成限频时长，约 10 Hz 的频率记录也可能漏掉短时变化。

## 回退复核

结束后 nvpmodel 详细输出与测试前逐行一致，MAXN 0，GPU 上限 918 MHz。备用恢复定时器与临时任务均已退出，前后 Docker 运行列表一致。新旧代码均保持在各自锁定提交，工作树无已跟踪改动。原运行服务列表仅固件更新守护进程 fwupd 有差异，系统日志记录其成功退出，未对其执行停止或重启。旧部署原位保留，需要时回到旧检出目录即可。[自检与模式记录](environment/checks.log)
