# 快感知系统

具身 Agent 的局部三维感知模块。输入是配准后的 RGB-D、相机内参、相机位姿和帧时间。nvblox 更新几何与占据，IRSAFormer-L 对每帧做语义和实例分割，融合层输出 5 cm 局部三维占据、语义和实例地图。

ScanNet 十房评测从空图出发，使用官方位姿，处理了 19,404 个有效帧。每项独立去掉最高和最低房间后，8 房均值为占据 IoU 55.42%、表面 F1@5 cm 82.11%、语义 mIoU 48.96%、实例 F1 45.36%。已验证的 ROS2 链路使用同机数据集回放，输出预选体素快照。长程底图接入、真机采集和整机 State 接口仍待联调。逐房数值、评测口径和测速见 [实验结果](results/README.md)。

## 入口

| 位置 | 用途 |
| --- | --- |
| `app/rgbd_frame.py`、`app/ros2_wire.py` | 单帧输入格式与 ROS2 帧包编解码 |
| `app/run_ten_room_mapping.py` | 单房 ScanNet .sens 离线建图，支持完整序列 |
| `app/evaluate_ten_room.py` | 有官方网格与标注时单房评测 |
| `app/run_ros2_mapping.py`、`app/ros2_nodes.py` | 有界 ROS2 同机回放与地图快照 |
| `native_*_adapter/` | 投影缓存刷新、长序列显存回收及体素查询 |

发布目录包含本组建图和评测源码，第三方代码、权重、数据、安装产物与实验缓存由下列流程单独准备。第三方资源按各自许可和数据使用条款获取。

## 运行现有工作站环境

可复用已经建好的 Linux 运行目录。将路径替换为自己的工作区，代码位于当前 Git 仓库，运行数据与输出仍留在原工作区。

```bash
export FAST_PERCEPTION_ROOT="/path/to/runtime"
source "$FAST_PERCEPTION_ROOT/env-unified.sh"
runtime="$FAST_PERCEPTION_ROOT"
"$runtime/env-unified/bin/python" app/run_ten_room_mapping.py --check
(cd "$runtime" && "$runtime/env-unified/bin/python" /path/to/checkout/app/run_ten_room_mapping.py \
  --input "$runtime/data/scene.sens" --output "$runtime/runs/quick-check" \
  --instances --local-adaptation --max-frames 10 --save-predictions 0 \
  --feature-pool-library "$runtime/native_feature_pool_adapter/libfast_perception_feature_pool.so")
```

回放按原始顺序检查帧，跳过无效官方位姿。输出目录须为新目录。短测通过后，去掉 `--max-frames` 可处理整个序列。长序列使用特征块回收库，防止临时特征块持续占用显存。结束时检查 `result.json`、`tsdf.blox`、`occupancy.blox`、`fused_final.npz` 和 `instances_final.npz`。

## 新 Linux 环境准备

已验证的组合为 Ubuntu 22.04、Python 3.12.2、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、NumPy 2.2.6、CUDA 12.8，使用 RTX 5090。ROS2 回放节点另用 Humble 的 Python 3.10。CUDA 编译架构随 GPU 调整，RTX 5090 对应 120。以下步骤在仓库根目录执行。

### 1. 获取上游源码并安装 Python 依赖

```bash
source ./env-unified.sh
python3.12 -m venv env-unified
py="$PWD/env-unified/bin/python"
"$py" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
"$py" -m pip install numpy==2.2.6 timm==1.0.24 scipy==1.15.2 \
  matplotlib==3.10.1 opencv-python==4.12.0.88 gdown==5.2.0 loralib==0.1.2 \
  pillow plyfile trimesh transforms3d==0.4.2 imageio==2.37.2 open3d==0.20.0 \
  einops==0.8.2 nvtx==0.2.16 'setuptools<81' wheel
mkdir -p src variants/unified/src data runs manifests
git clone --no-checkout https://github.com/nvidia-isaac/nvblox.git variants/unified/src/nvblox
git -C variants/unified/src/nvblox checkout --detach refs/tags/v0.0.10
test "$(git -C variants/unified/src/nvblox rev-parse HEAD)" = 7f4d5de40102d921460030f915a9a8deb48e35d8
git -C variants/unified/src/nvblox submodule update --init --recursive
ln -s ../variants/unified/src/nvblox src/nvblox
git clone https://github.com/TUI-NICR/IRSAFormer.git src/IRSAFormer
git -C src/IRSAFormer checkout --detach fbac402c024569a62cfa2fd6d56a38b406384aab
git -C src/IRSAFormer submodule update --init --recursive
"$py" -m pip install \
  'alpha-clip @ https://codeload.github.com/Tripton/AlphaCLIP/zip/307c56cd461d8c8b65d6157199ea86e8c2998497' \
  -e src/IRSAFormer/lib/nicr-multitask-scene-analysis \
  -e src/IRSAFormer/lib/nicr-scene-analysis-datasets
```

### 2. 构建 nvblox 与本仓库适配器

需安装 CMake、Ninja、C++ 编译器和确保 `CUDA_HOME` 指向 CUDA 12.8。上游 PyTorch wrapper 的 `pyproject.toml` 默认把 PyTorch 上限固定为 2.9.1、NumPy 上限固定为 1.27。工作站验证使用的独立副本将上限分别放宽至 2.11.0、3，保留算法源码。以下只修改独立副本的安装声明，随后用 `--no-deps` 注册绑定。

```bash
src="$PWD/variants/unified/src/nvblox"
build="$PWD/variants/unified/build/nvblox-python"
"$py" - "$src/nvblox_torch/pyproject.toml" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text()
for original, patched in [("torch<=2.9.1", "torch<=2.11.0"), ("numpy>=1.24,<1.27", "numpy>=1.24,<3")]:
    assert text.count(original) == 1, original
    text = text.replace(original, patched)
path.write_text(text)
PY
mkdir -p "$build"
ln -s "$build" "$src/build"
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME" -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_PREFIX_PATH="$("$py" -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
  -DPython3_EXECUTABLE="$py" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DBUILD_PYTORCH_WRAPPER=ON -DBUILD_RENDERER=OFF -DBUILD_TESTING=OFF -DBUILD_BENCHMARKS=OFF
cmake --build "$build" --target py_nvblox --parallel 2
"$py" -m pip install --no-deps --no-build-isolation -e "$src/nvblox_torch"
"$py" native_online_adapter/build.py
"$py" native_feature_pool_adapter/build.py
# 仅 ROS2 查询和回放需要
"$py" native_stream_adapter/build.py
```

### 3. 放置模型文件和数据

- 下载 [IRSAFormer 作者发布的 Large RGB-D 全景权重包](https://drive.google.com/file/d/1gzvsONvsoYXZbInjKbiwtF7jvpc4odbw/view)，校验包 SHA-256 为 `840f9b763bb0990629af6c6b75f052ad6e7fff4cf41af50fe59f96ba0bd63567`，把解包的 `irsaformer_panoptic_large_rgbd` 文件夹放在 `models/irsaformer/`。须保留包内的 `model_args.txt`。
- 从 [timm DINOv3 模型发布页](https://huggingface.co/timm/vit_large_patch16_dinov3_qkvb.lvd1689m/tree/3653d393df9fd16a9c1bae8a6c5a514f683b70ce) 获取固定版本的 `config.json` 和 `model.safetensors`，存入 `model-lock.json` 对应的 Hugging Face 缓存快照目录。运行前把该模型缓存目录下的 `refs/main` 指向固定 revision，并用 `HF_HUB_OFFLINE=1` 启动模型，确保按锁定版本加载。
- 依法从 [ScanNet 官方项目](https://www.scan-net.org/) 获取 640×480 深度、v4 格式的 `.sens`，放入 `data/`。评测时还需同场景的官方参考网格、标签、实例标注及独立 Open3D Python 环境。单独建图只需要 `.sens`。

模型 SHA-256 由 `model-lock.json` 校验。运行前执行上述短序列检查，`--check` 只检查输入契约，完整建图须在 GPU 环境用真实数据执行。

## 单房评测

在独立评测环境安装 `trimesh==4.7.4`、`embreex==2.17.7.post6`、`plyfile`、`scipy` 与 Open3D。参考目录应含场景的 `*_vh_clean_2.ply`、`*_vh_clean_2.labels.ply`、`*_vh_clean_2.0.010000.segs.json`、`*.aggregation.json` 及 `scannetv2-labels.combined.tsv`。用 `app/evaluate_ten_room.py --check` 自检，再通过 `--run`、`--truth`、`--output`、`--scene` 指定完整建图结果、参考目录、新的评分输出目录及场景名。

## ROS2 回放

使用同一 `.sens` 的已完成离线地图作为 `--baseline`，提供预选查询位置。四个进程用同一个新建的 `runs/...` 目录，按 gateway、reader、GPU worker、sender 启动。分别在使用 ROS2 Humble 的系统 Python 和统一 GPU Python 的终端执行对应命令。ROS2 终端的系统 Python 还需 NumPy 和 OpenCV，例如 Ubuntu 的 `python3-numpy`、`python3-opencv`。

```bash
# 四个终端中设定相同的路径。图中的基准来自离线入口输出。
run="$PWD/runs/ros2-check"
input="$PWD/data/scene.sens"
baseline="$PWD/runs/quick-check"
mkdir -p "$run"

# 终端 1 和 2：ROS2 gateway 与预选体素订阅端
source /opt/ros/humble/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=83
python3 app/ros2_nodes.py gateway --run "$run" --frames 10
python3 app/ros2_nodes.py reader  --run "$run" --frames 10

# 终端 3：GPU worker，使用统一环境
source ./env-unified.sh
env-unified/bin/python app/run_ros2_mapping.py --run "$run" --frames 10 --rate 10 \
  --input "$input" --baseline "$baseline"

# 终端 4：输入发布端，最后启动
source /opt/ros/humble/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=83
python3 app/ros2_nodes.py sender  --run "$run" --frames 10 --rate 10 --input "$input" --decode-workers 2
```

`run`、`input`、`baseline` 使用绝对路径。先选择已知位姿有效的前缀。帧包字段见 `app/rgbd_frame.py`，固定位置快照发布的是占据、语义、实例及地图版本。个别模块还保留早期评测的辅助入口，作为源码参考。

