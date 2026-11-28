#include <cmath>
#include <limits>

#include "nvblox_torch/py_mapper.h"

namespace {
int64_t clear_outside_radius(c10::intrusive_ptr<pynvblox::Mapper> wrapper,
                             int64_t mapper_id, double x, double y, double z,
                             double radius) {
  constexpr double kMaxFloat = std::numeric_limits<float>::max();
  TORCH_CHECK(wrapper && mapper_id >= 0 &&
                  mapper_id <= std::numeric_limits<int>::max(),
              "Expected an explicit native mapper ID");
  TORCH_CHECK(std::abs(x) <= kMaxFloat && std::abs(y) <= kMaxFloat &&
                  std::abs(z) <= kMaxFloat && radius > 0 && radius <= kMaxFloat,
              "Expected finite world coordinates and a positive finite radius");
  const float radius_m = static_cast<float>(radius);
  TORCH_CHECK(radius_m > 0.f, "Radius rounds to zero in native coordinates");

  auto mapper = wrapper->getNvbloxMapper(static_cast<int>(mapper_id));
  TORCH_CHECK(mapper, "Native mapper unavailable");
  const nvblox::Vector3f center(static_cast<float>(x), static_cast<float>(y),
                               static_cast<float>(z));
  mapper->clearOutsideRadius(center, radius_m);
  // This mapper publishes full local snapshots. It owns and drains native
  // deletion notices so the visualizer bookkeeping stays bounded.
  return static_cast<int64_t>(mapper->getClearedBlocks({}).size());
}
}  // namespace

TORCH_LIBRARY(fast_perception_rolling, module) {
  module.def("clear_outside_radius", &clear_outside_radius);
}
