"""Opt-in, owner-thread eviction after a complete semantic/instance commit."""
import math

import numpy as np
import torch

from map_cube import DEFAULT_SIDE_CELLS, VOXEL_SIZE_M


def add_rolling_options(parser):
    parser.add_argument('--rolling-main-map', action='store_true',
                        help='Retain a local map only. Final snapshots omit evicted geometry.')
    parser.add_argument('--main-keep-radius-m', type=float, default=3.5)


class RollingMainMap:
    def __init__(self, radius_m=3.5, side_cells=DEFAULT_SIDE_CELLS):
        # Include the furthest cell and a full block diagonal for the native
        # block selection. Never clip corners of the published cube.
        minimum = math.sqrt(3) * (side_cells // 2 + 1 + 8) * VOXEL_SIZE_M
        if not math.isfinite(radius_m) or radius_m < minimum:
            raise ValueError(f'Main keep radius must cover the published cube (at least {minimum:g} m)')
        self.radius_m = radius_m
        self.evicted_blocks = self.native_cleared_blocks = 0
        self._loaded = False

    def _clear_native(self, mapping, center):
        if not self._loaded:
            from refinement_config import ROLLING_LIBRARY
            torch.ops.load_library(str(ROLLING_LIBRARY))
            self._loaded = True
        torch.cuda.current_stream(mapping.device).synchronize()
        native = mapping.mapper.get_c_mapper()
        for layer in (0, 1):
            self.native_cleared_blocks += torch.ops.fast_perception_rolling.clear_outside_radius(
                native, layer, *map(float, center), self.radius_m)
        torch.cuda.synchronize(mapping.device)

    @torch.no_grad()
    def advance(self, mapping, instances, center, overlay=None):
        state = mapping.state
        if (instances.semantic_state is not state or mapping.voxel_size != VOXEL_SIZE_M
                or mapping._last_frame_id != instances._last_frame_id
                or mapping._last_timestamp_ns != instances._last_timestamp_ns):
            raise RuntimeError('Rolling requires committed geometry and instances on the same grid')
        center = np.asarray(center, dtype=np.float64)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError('Expected finite camera center')
        self._clear_native(mapping, center)
        # Bind the cache policy on first advance, even when no block leaves the window.
        if not instances.bounded_reid:
            instances.bounded_reid = True
            instances._prune_missing(mapping._last_timestamp_ns)
        blocks = np.asarray(state.block_keys, dtype=np.int64).reshape(-1, 3)
        size = mapping.voxel_size * 8
        # Shortest distance to each closed block, including negative coordinates.
        distance = np.maximum(np.abs((blocks + .5)*size - center) - size/2, 0.)
        evict = (distance**2).sum(1) > self.radius_m**2
        drop = np.flatnonzero(evict)
        if not len(drop):
            return 0

        # Move only kept tail blocks into dropped prefix slots. Reuse capacity
        # and clear every unused field, including blocked and clearance history.
        end = len(blocks) - len(drop)
        holes = drop[drop < end]
        tail = np.flatnonzero(~evict[end:]) + end
        removed, dst, src = (torch.as_tensor(a, device=state.device) for a in (drop, holes, tail))
        if overlay is not None and (overlay._entries or overlay._ticket or overlay._mesh_surface):
            for part in removed.split(64):
                keys = state._gpu_block_keys[part, None]*8 + state._local[None]
                overlay.invalidate(keys.reshape(-1, 3).cpu().numpy())
        # Bound temporary vote tables even after a large camera displacement.
        for part in removed.split(512):
            candidates = instances.candidate_ids.view(-1, 512, 3)[part]
            instances._support_delta(candidates, candidates[:0])
        instances._prune_missing(mapping._last_timestamp_ns)
        fields = [getattr(state, name) for name in state.fields]
        fields.extend((instances.candidate_ids, instances.candidate_counts, instances.other_count))
        for field in fields:
            view = field.view(-1, 512, *field.shape[1:])
            view[dst] = view[src]
            view[end:len(blocks)].zero_()
        state._gpu_block_keys[dst] = state._gpu_block_keys[src]
        state._gpu_block_keys[end:len(blocks)].zero_()
        for slot in drop:
            del state.block_to_slot[state.block_keys[slot]]
        for slot, source in zip(holes.tolist(), tail.tolist()):
            key = state.block_keys[source]
            state.block_keys[slot] = key
            state.block_to_slot[key] = slot
        del state.block_keys[end:]
        # A later allocation can restore the old length with different keys.
        mapping._block_count = -1
        self.evicted_blocks += len(drop)
        return len(drop)
