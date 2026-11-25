// Read-only occupancy access retaining allocation validity discarded by the official multi-query.
#include <c10/cuda/CUDAGuard.h>
#include "nvblox_torch/cuda_stream.h"
#include "nvblox_torch/py_mapper.h"

namespace {
__global__ void query_kernel(int64_t n,
    nvblox::Index3DDeviceHashMapType<nvblox::OccupancyBlock> hash,
    float block_size, const float* positions, float* output) {
  const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  nvblox::Vector3f p(positions[3*i], positions[3*i+1], positions[3*i+2]);
  nvblox::OccupancyVoxel* voxel = nullptr;
  const bool found = nvblox::getVoxelAtPosition<nvblox::OccupancyVoxel>(
      hash, p, block_size, &voxel);
  output[2*i] = found ? voxel->log_odds : 0.0f;
  output[2*i+1] = found ? 1.0f : 0.0f;
}

torch::Tensor query_occupancy(c10::intrusive_ptr<pynvblox::Mapper> wrapper,
                            torch::Tensor positions, int64_t mapper_id) {
  TORCH_CHECK(positions.is_cuda() && positions.scalar_type() == torch::kFloat32 &&
              positions.is_contiguous() && positions.dim() == 2 && positions.size(1) == 3,
              "Expected contiguous CUDA float32 Nx3 positions");
  TORCH_CHECK(mapper_id >= 0 && mapper_id < wrapper->getNumMappers(), "Invalid mapper ID");
  c10::cuda::CUDAGuard guard(positions.device());
  auto output = torch::zeros({positions.size(0), 2}, positions.options());
  if (positions.size(0) == 0) return output;
  auto mapper = wrapper->getNvbloxMapper(mapper_id);
  auto stream = pynvblox::getCurrentStream();
  auto& layer = mapper->occupancy_layer();
  auto& view = layer.getGpuLayerView(stream);
  constexpr int threads = 128;
  query_kernel<<<(positions.size(0)+threads-1)/threads, threads, 0, stream>>>(
      positions.size(0), view.getHash().impl_, layer.block_size(),
      positions.data_ptr<float>(), output.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  stream.synchronize();
  return output;
}
}  // namespace

TORCH_LIBRARY(fast_perception_stream, module) {
  module.def("query_occupancy", &query_occupancy);
}
