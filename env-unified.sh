# Source this file from Bash; run the Python in env-unified explicitly.
export FAST_PERCEPTION_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export HF_HOME="$FAST_PERCEPTION_ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export PATH="$CUDA_HOME/bin:$PATH"
nvblox_build="$FAST_PERCEPTION_ROOT/variants/unified/build/nvblox-python"
export LD_LIBRARY_PATH="$nvblox_build/nvblox:$nvblox_build/nvblox_torch/cpp${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset nvblox_build
