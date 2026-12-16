"""4 cm camera-local evidence. Flat slots are private to one committed frame."""
import os
from pathlib import Path

import numpy as np
import torch

from online_semantic_state import OnlineSemanticState

RADIUS_M = 3.5
SLOTS = 8192
LIMIT_MIB = 668.1875
INSTANCE_FIELDS = ('candidate_ids', 'candidate_counts', 'other_count')


def evidence_mib(state, instances):
    """Actual storage for 127 semantic + 40 instance bytes/cell, and int64 block XYZ."""
    tensors = [getattr(state, field) for field in state.fields] + [state._gpu_block_keys]
    tensors.extend(getattr(instances, name) for name in INSTANCE_FIELDS)
    return sum(t.untyped_storage().nbytes() for t in tensors) / 2**20


class RollingState(OnlineSemanticState):
    def __init__(self, voxel_size, device, *, initial_blocks=SLOTS):
        if voxel_size != .04:
            raise ValueError('Rolling main map requires 4 cm voxels')
        if not 1 <= initial_blocks <= SLOTS:
            raise ValueError('Checkpoint exceeds the rolling pool')
        super().__init__(voxel_size, device, initial_blocks=SLOTS)
        self.slot_revision = self.evicted = self.native_cleared = self.recycled = 0
        self.center = None

    def _grow(self, required):
        if required > SLOTS:
            raise MemoryError(f'Rolling pool overflow: {required} > {SLOTS} blocks')
        if not self.capacity_blocks:
            super()._grow(SLOTS)

    def load_native(self, root):
        rolling = os.environ.get('FAST_PERCEPTION_ROLLING_LIB',
                                 Path(root) / 'native_rolling_adapter/libfast_perception_rolling.so')
        torch.ops.load_library(str(rolling))
        torch.ops.load_library(str(Path(root) / 'native_feature_pool_adapter/libfast_perception_feature_pool.so'))

    def inside(self, blocks, center):
        # Minimum distance to the *closed* block AABB. Include tangencies and
        # use the same boundary for eviction and admission (also at negative XYZ).
        size = self.voxel_size * 8
        offset = abs((blocks + .5) * size - center) - size / 2
        distance = offset.clamp_min(0) if torch.is_tensor(offset) else np.maximum(offset, 0)
        return (distance ** 2).sum(1) <= (RADIUS_M + 1.e-5) ** 2

    @torch.no_grad()
    def move(self, center, instances):
        if instances.semantic_state is not self:
            raise ValueError('Instance pool belongs to another map')
        center = np.asarray(center, np.float64)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError('Expected a finite camera center')
        self.center = center.copy()
        n = len(self.block_keys)
        if not n:
            return 0
        keep = self.inside(np.asarray(self.block_keys, np.float64), center)
        gone = np.flatnonzero(~keep)
        if not len(gone):
            return 0
        # Fill just the holes with surviving tail blocks. No second full pool.
        end = n - len(gone)
        holes = gone[gone < end]
        tail = end + np.flatnonzero(keep[end:])
        src = torch.as_tensor(tail, device=self.device)
        dst = torch.as_tensor(holes, device=self.device)
        ids = instances.candidate_ids.view(SLOTS, 512, 3)
        for start in range(0, len(gone), 128):
            removed = ids.index_select(0, torch.as_tensor(gone[start:start+128], device=self.device))
            instances._support_delta(removed, removed[:0])
        # No reidentification from an evicted appearance. Never reuse a global
        # number, even on a return visit. Partially surviving tracks stay intact.
        support = instances._support[:instances.next_id].cpu().tolist()
        for ident in list(instances.objects):
            if not support[ident]:
                del instances.objects[ident]
                instances.pending_reidentifications.pop(ident, None)

        def compact(tensor):
            blocks = tensor.view(SLOTS, -1)
            for start in range(0, len(src), 128):
                part = slice(start, start + 128)
                blocks.index_copy_(0, dst[part], blocks.index_select(0, src[part]))
            blocks[end:n].zero_()

        for name in self.fields:
            compact(getattr(self, name))
        for name in INSTANCE_FIELDS:
            compact(getattr(instances, name))
        compact(self._gpu_block_keys)
        for i in gone:
            del self.block_to_slot[self.block_keys[i]]
        for i, j in zip(holes.tolist(), tail.tolist()):
            key = self.block_keys[i] = self.block_keys[j]
            self.block_to_slot[key] = i
        del self.block_keys[end:]
        self.slot_revision += 1
        self.evicted += len(gone)
        return len(gone)

    def finish_native(self, mapper):
        # No borrowed FeatureLayer tensors survive OnlineMapping.update().
        # Recycle then immediately clear before touching the native hash again.
        native = mapper.get_c_mapper()
        self.recycled += torch.ops.fast_perception_feature_pool.recycle_feature_blocks(native, 0)
        mapper.feature_layer_view(0).clear()
        for layer in (0, 1):
            self.native_cleared += torch.ops.fast_perception_rolling.clear_outside_radius(
                native, layer, *map(float, self.center), RADIUS_M)
        torch.cuda.synchronize(self.device)
