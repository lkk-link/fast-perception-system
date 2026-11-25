// Reference-only Amanatides-Woo traversal. No prediction enters this function.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <omp.h>

static inline void mark(uint8_t* cell, uint8_t flag) {
    if ((__atomic_load_n(cell, __ATOMIC_RELAXED) & flag) == 0)
        __atomic_fetch_or(cell, flag, __ATOMIC_RELAXED);
}

extern "C" void observe(const double* depth, const uint8_t* valid, int height, int width,
                        const double* k, const double* pose, const int64_t* low,
                        const int64_t* shape, const uint8_t* surface, uint8_t* evidence,
                        double voxel, double max_depth, int threads, int64_t* counts) {
    int64_t accepted = 0, no_hit = 0, outside = 0, off_surface = 0, broken = 0;
    const double origin[3] = {pose[3], pose[7], pose[11]};
    const int64_t start[3] = {int64_t(std::floor(origin[0]/voxel)),
                             int64_t(std::floor(origin[1]/voxel)),
                             int64_t(std::floor(origin[2]/voxel))};
    const int64_t yz = shape[1]*shape[2];
    const int64_t max_steps = shape[0]+shape[1]+shape[2]+3;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:accepted,no_hit,outside,off_surface,broken)
    for (int pixel = 0; pixel < height*width; ++pixel) {
        const double end_t = depth[pixel];
        if (!valid[pixel] || !std::isfinite(end_t) || end_t <= 0 || end_t > max_depth) {
            ++no_hit; continue;
        }
        const double x = (pixel%width+.5-k[2])/k[0];
        const double y = (pixel/width+.5-k[5])/k[4];
        const double direction[3] = {pose[0]*x+pose[1]*y+pose[2],
                                     pose[4]*x+pose[5]*y+pose[6],
                                     pose[8]*x+pose[9]*y+pose[10]};
        int64_t end[3];
        bool in_bounds = true;
        for (int axis = 0; axis < 3; ++axis) {
            end[axis] = int64_t(std::floor((origin[axis]+end_t*direction[axis])/voxel));
            in_bounds &= end[axis] >= low[axis] && end[axis] < low[axis]+shape[axis];
        }
        if (!in_bounds) { ++outside; continue; }
        const int64_t endpoint = (end[0]-low[0])*yz+(end[1]-low[1])*shape[2]+end[2]-low[2];
        // Float32 rendered depth can land across a voxel boundary. An unsupported
        // endpoint supplies no free-space evidence rather than inventing a hit.
        if (!surface[endpoint]) { ++off_surface; continue; }
        int64_t cell[3] = {start[0],start[1],start[2]};
        int step[3];
        double next[3], delta[3];
        for (int axis = 0; axis < 3; ++axis) {
            step[axis] = (direction[axis] > 0) - (direction[axis] < 0);
            if (!step[axis]) {
                next[axis] = delta[axis] = std::numeric_limits<double>::infinity();
            } else {
                const double boundary = (cell[axis]+(step[axis] > 0))*voxel;
                next[axis] = (boundary-origin[axis])/direction[axis];
                delta[axis] = voxel/std::abs(direction[axis]);
            }
        }
        bool arrived = false;
        for (int64_t iteration = 0; iteration < max_steps; ++iteration) {
            bool inside = true;
            for (int axis = 0; axis < 3; ++axis)
                inside &= cell[axis] >= low[axis] && cell[axis] < low[axis]+shape[axis];
            if (!inside) break;
            const int64_t flat = (cell[0]-low[0])*yz+(cell[1]-low[1])*shape[2]+cell[2]-low[2];
            if (cell[0] == end[0] && cell[1] == end[1] && cell[2] == end[2]) {
                mark(evidence+flat, 2); arrived = true; break;
            }
            const double crossing = std::min(next[0], std::min(next[1], next[2]));
            // Zero-length camera-boundary contacts do not assert free space.
            if (crossing > 0) mark(evidence+flat, 1);
            if (!std::isfinite(crossing) || crossing > end_t+1e-10) break;
            for (int axis = 0; axis < 3; ++axis) {
                // Step all tied axes: edge/corner-only touching is not a ray
                // segment through the side cells (half-open floor grid).
                if (std::abs(next[axis]-crossing) <= 1e-12) {
                    cell[axis] += step[axis]; next[axis] += delta[axis];
                }
            }
        }
        if (arrived) ++accepted; else ++broken;
    }
    counts[0]=accepted; counts[1]=no_hit; counts[2]=outside;
    counts[3]=off_surface; counts[4]=broken;
}
