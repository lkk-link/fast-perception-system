# 工作站运行环境

可复用已有 Linux 工作站环境。新工作站从仓库根目录按下文准备 GPU 环境及模型，再按 [G1 工作站手册](g1-workstation.md)配置 ROS 2 输入、启动建图和查看局部图。获取第三方源码和权重前请核对其许可。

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

模型 SHA-256 由 `model-lock.json` 校验。准备好上述资产后，按 [G1 手册](g1-workstation.md)配置 PTv3、SuperCluster 和滚动地图库，再运行静止短测或原始传感器回放。
