set -e
export CUDA_HOME=/usr/local/cuda
source "$TEST/assets/env-unified.sh"
V="$FAST_PERCEPTION_ROOT/env-unified"
NV="$FAST_PERCEPTION_ROOT/variants/unified/src/nvblox"
BUILD="$FAST_PERCEPTION_ROOT/variants/unified/build/nvblox-python"
IR="$FAST_PERCEPTION_ROOT/src/IRSAFormer"
export PATH="$V/bin:$PATH"
export LD_LIBRARY_PATH="$TEST/runtime/tegra/usr/lib/aarch64-linux-gnu:$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
export LIBRARY_PATH="$TEST/runtime/tegra/usr/lib/aarch64-linux-gnu:$CUDA_HOME/lib64"
export PYTHONPATH="$TEST/runtime/pure:$NV/nvblox_torch:$IR:$IR/lib/nicr-multitask-scene-analysis/src:$IR/lib/nicr-scene-analysis-datasets/src"
export TORCH_CUDA_ARCH_LIST=8.7 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export CUDNN_INCLUDE_DIR="$CUDA_HOME/include" CUDNN_LIBRARY="$TEST/runtime/tegra/usr/lib/aarch64-linux-gnu/libcudnn.so"
export CUDACXX="$CUDA_HOME/bin/nvcc"
py="$V/bin/python"
bench=deploy/g1/app/bench_onboard_orin.py
