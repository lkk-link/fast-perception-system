// Return per-frame scratch feature blocks to the existing nvblox block pool.
// Caller must subsequently run the existing layer.clear() before any feature
// insertion/query. That reset discards the pending GPU removal cache while the
// old nonempty hash still takes its normal destruction path.
#include "nvblox_torch/py_mapper.h"

namespace {
int64_t recycle_feature_blocks(c10::intrusive_ptr<pynvblox::Mapper> wrapper,
                               int64_t mapper_id) {
  TORCH_CHECK(wrapper, "A live mapper wrapper is required");
  TORCH_CHECK(mapper_id >= 0, "Use one explicit mapper ID");
  auto mapper = wrapper->getNvbloxMapper(mapper_id);
  TORCH_CHECK(mapper, "Missing native mapper");
  auto& layer = mapper->feature_layer();
  const auto indices = layer.getAllBlockIndices();
  if (indices.empty()) {
    return 0;
  }
  nvblox::CudaStreamOwning stream;
  layer.clearBlocksAsync(indices, stream);
  stream.synchronize();
  TORCH_CHECK(layer.numBlocks() == 0, "Feature block recycling was incomplete");
  // Do not flush getGpuLayerView here: the caller's existing clear/reset is
  // next, and GPUHashImpl skips destroying hashes after their size becomes0.
  return static_cast<int64_t>(indices.size());
}
}  // namespace

TORCH_LIBRARY(fast_perception_feature_pool, module) {
  module.def("recycle_feature_blocks", &recycle_feature_blocks);
}
