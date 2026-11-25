// Per-depth-frame invalidation: depth-derived block lists cannot be keyed only
// by pose and intrinsics. Keep the shared cache object for within-frame reuse.
#include "nvblox_torch/py_mapper.h"

namespace {
void clear_depth_view_cache(c10::intrusive_ptr<pynvblox::Mapper> wrapper,
                           int64_t mapper_id) {
  auto mapper = wrapper->getNvbloxMapper(mapper_id);
  auto reset = [](auto& integrator) {
    auto cache = integrator.view_calculator().get_viewpoint_cache(
        nvblox::ViewCalculator::CalculationType::kRaycasting);
    TORCH_CHECK(cache, "Missing raycasting viewpoint cache");
    *cache = nvblox::ViewpointCache{};
  };
  reset(mapper->getTsdfIntegrator<nvblox::Camera>());
  reset(mapper->getOccupancyIntegrator<nvblox::Camera>());
  reset(mapper->getTsdfIntegrator<nvblox::Lidar>());
  reset(mapper->getOccupancyIntegrator<nvblox::Lidar>());
}
}  // namespace

TORCH_LIBRARY(fast_perception_online, module) {
  module.def("clear_depth_view_cache", &clear_depth_view_cache);
}
