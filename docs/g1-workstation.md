# G1 工作站建图

G1 上的相机驱动发布彩色图、对齐深度和内参，FAST-LIO 发布里程计。工作站按图像采集时间插值位姿，经相机安装外参得到相机位姿，再做三维建图和局部精修。本文的命令从仓库根目录执行。

工作站使用 Isaac 的同钟原始雷达、IMU 和 RGB-D 验收了这条链路。点云按 Unitree MID-360 的 `PointCloud2` 格式发布，深度使用 `16UC1` 毫米编码。FAST-LIO 新算出 **146 条位姿**，60 帧 RGB-D 全部组帧并发布 60 个地图包，第 **49 个地图包**首次带有精修版本。G1 实机、现场网络、安装外参和真实轨迹精度仍待现场验收。

## 准备工作站

复用 Ubuntu 工作站上的 ROS 2 Humble 和 GPU 建图环境，或按[环境配置与复现](reproduction.md)准备。ROS 节点使用系统 Python，建图进程使用 `env-unified`。下列变量均可通过工作站环境设置。

| 变量 | 值 |
| --- | --- |
| `FAST_PERCEPTION_ROOT` | 工作站资产根，默认仓库根。该目录包含 `env-unified.sh`、GPU 环境、建图模型及原生库，运行产物写入其 `runs/`。 |
| `FAST_PERCEPTION_REFINEMENT_ASSETS` | PTv3 和 SuperCluster 资产目录，默认 `$FAST_PERCEPTION_ROOT/refinement-assets`。 |
| `FAST_PERCEPTION_ROLLING_LIB` | 滚动地图扩展，默认 `$FAST_PERCEPTION_ROOT/native_rolling_adapter/libfast_perception_rolling.so`。 |
| `FAST_PERCEPTION_FASTLIO_ROOT` | 工作站原始传感器回放使用的 FAST-LIO 工作区。回放前显式设置，需要其中的 `env.sh` 和 `ws/install/fast_lio/lib/fast_lio/fastlio_mapping`。 |

精修资产沿用以下相对布局。SuperCluster 的 Python 依赖可来自 `supercluster_trial/env/` 或已有的 `supercluster_torch211/` 覆盖环境。

```text
refinement-assets/
  comparators/ptv3/{deps/,ptv3_scannet.pth}
  supercluster_trial/{source/,supercluster_scannet.ckpt}
  supercluster_torch211/
```

启动器自动读取仓库中的 [profile.json](../deploy/g1/profile.json)。自定义资产目录时，保留模型入口使用的相对结构。

G1 运行时使用在线融合、地图查询、特征回收和滚动地图四个原生库。前三项按[环境配置与复现](reproduction.md)准备。滚动地图库从同一 nvblox 构建的在线融合适配器清单复用 ABI 与编译参数。

```bash
runtime="${FAST_PERCEPTION_ROOT:-$PWD}"
FAST_PERCEPTION_ROOT="$runtime" "$runtime/env-unified/bin/python" native_rolling_adapter/build.py
```

精修模型按照对应上游许可获取。当前配置使用四线程 CPU 的 PTv3 和 GPU SuperCluster。

| 模型 | 已验收版本 | 权重 SHA-256 |
| --- | --- | --- |
| PTv3 ScanNet20 | 包 `0.1.2`，代码 `4e277e6802eb3a6299fd71f707394d918b96f5fc`，[权重](https://huggingface.co/Pointcept/PointTransformerV3/tree/5e25cfaf759289b03db1f90f143b3dc5172929d3/scannet-semseg-pt-v3m1-0-base/model) | `40206376ff2f83f48e4d1bc27d5c5d96be7c87c5d11eb45fe7be501959040e7f` |
| SuperCluster ScanNet | 代码 `8519525674c1606efdbc98f52ea23aa671f7cbb6`，[权重](https://zenodo.org/records/10689038) | `24d568d3b694982645ae551c52d130cafdd45397a8213c2c7605040dc2d8f319` |

## 配置现场话题和标定

```bash
cp deploy/g1/site.example.sh mapping.local.sh
export FAST_PERCEPTION_ROOT=/absolute/path/to/workstation-assets
```

编辑 [mapping.local.sh 模板](../deploy/g1/site.example.sh)的副本，在工作站终端用 `ros2 topic list -t` 和 `ros2 topic info -v` 核对四路话题的真实名称、类型与 QoS。实时接入时，工作站和 G1 使用匹配的 ROS 域和可达的 DDS 网卡。

- 彩色图用 `rgb8` 或 `bgr8`，深度对齐到彩色相机。当前入口使用 640×480，彩色、深度和内参必须有相同的非零采集时间戳和光学坐标系。毫米 `16UC1` 使用 `DEPTH_SCALE=0.001`，米制 `32FC1` 直接读取。
- 用现场实际的 `Odometry.header.frame_id` 和 `child_frame_id` 填 `ODOM_PARENT` 和 `ODOM_CHILD`。相机和里程计使用可比较的时钟。组帧使用前后两条位姿，插值间隔上限为 200 毫秒。
- `CALIBRATION` 指向实装的 4×4 JSON 矩阵，方向是**相机彩色光学坐标到里程计子坐标**，平移单位为米。若上游已对图像去畸变但 `CameraInfo.d` 仍非零，设置 `RECTIFIED_INPUT=1`，并确认 `R` 为单位阵、`P` 是与当前图像对应的单目投影。

- `PUBLISH_SIDE_M` 设置局部发布立方体的边长，默认 3 米。支持 2–5 米，步长 0.05 米。每个已处理帧发布一个完整 5 cm 体素立方体，保留未知格。边长为 2、3、5 米时，地图包分别包含 64,000、216,000、1,000,000 个体素。

## 启动与收尾

先静止短测，确认四路输入、有效组帧和地图订阅。需要检查精修时再启动较长的一轮，精修从第 40 个已处理帧开始调度。

```bash
bash deploy/g1/run_workstation.sh stationary /absolute/path/to/mapping.local.sh
FRAMES=240 bash deploy/g1/run_workstation.sh walk /absolute/path/to/mapping.local.sh
```

保持输入到脚本收齐指定有效帧包，等待终端打印 `Mapping completed`。如需结束现场输入，先停稳并保持传感器数据直到建图正常收尾。运行中断可能只留日志和部分输出。

运行目录中，`source-result.json`、`reader.json` 和 `result.json` 记录组帧、订阅和处理结果。`reader.jsonl` 可查看在线地图包的 `refinement_revision`。只将**最后收到的局部三维精修包**持久化为 `last_received_map.npz`，其他局部包随流发布。最终 PLY、`tsdf.blox`、`occupancy.blox`、`fused_final.npz` 和 `instances_final.npz` 是原生地图快照。`frame_*_surface_attributes.npz` 按 PLY 顶点顺序保存语义和实例标注，在末帧立方体内沿用已发布的有效精修结果。

## 局部地图查看器

在运行建图的工作站另开一个终端，载入与建图终端一致的 ROS 环境和站点配置。将下方路径换成建图启动时打印的 `Run directory`。

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 -B deploy/g1/map_viewer.py --run /absolute/path/to/run
```

在工作站浏览器打开终端打印的本机地址。默认端口为 8765，可以用 `--port` 修改。按住图形拖动可旋转，滚轮可缩放，点击「占据」「语义」或「实例」切换同一批体素的着色。界面显示收到的地图版本和精修版本。若一直等待地图，先确认两个终端加载了相同的 DDS 配置和 ROS 域，以及建图仍在发布。

实时模式单独订阅生产地图包。查看器从最新立方体包中选取已观测体素显示，最多显示 20,000 个。下游 ROS 2 订阅仍可读取包中的完整数据。服务只监听工作站的回环地址，默认用工作站桌面浏览器查看。

建图正常结束后，也可以直接打开保存的末帧局部包。离线查看只需要 NumPy。

```bash
/usr/bin/python3 -B deploy/g1/map_viewer.py --snapshot /absolute/path/to/run/last_received_map.npz
```

## 复验原始传感器回放

已有同源归档时，让 `RAW_DIR` 指向含 `scans_and_imu.npz` 和 `rgbd_ros.npz` 的目录。夹具保留仿真内参与外参、原始同钟时间戳和逐点激光时间，回放时启动 FAST-LIO 重新计算里程计。目标结果目录应尚未创建。

```bash
export FAST_PERCEPTION_FASTLIO_ROOT=/absolute/path/to/fastlio
RAW_DIR=/absolute/path/to/raw-archive
NEW_RESULT_DIR=/absolute/path/to/new-result
bash deploy/g1/replay_fastlio_workstation.sh \
  "$RAW_DIR" deploy/g1/replay_fixture deploy/g1 "$NEW_RESULT_DIR"
runtime="${FAST_PERCEPTION_ROOT:-$PWD}"
"$runtime/env-unified/bin/python" -B deploy/g1/replay_fixture/verify_fastlio_replay.py \
  "$RAW_DIR" deploy/g1/replay_fixture/calibration.json "$NEW_RESULT_DIR" --require-refinement
```

[回放脚本](../deploy/g1/replay_fastlio_workstation.sh)使用本机隔离 ROS 域，可用 `G1_REPLAY_DOMAIN_ID` 选择空闲域。[验收脚本](../deploy/g1/replay_fixture/verify_fastlio_replay.py)复核位姿插值、深度量化、末帧订阅和精修提交。
