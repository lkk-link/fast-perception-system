"""Read-only, self-contained fixed-ROI query snapshots; call only on the GPU owner after commit."""
from pathlib import Path

from project_paths import ROOT

import numpy as np
import torch

_LIBRARY = ROOT/'native_stream_adapter/libfast_perception_stream.so'
_loaded = False


def load_query_library(path=_LIBRARY):
    global _loaded
    if not _loaded:
        torch.ops.load_library(str(path))
        _loaded = True


@torch.no_grad()
def query_snapshot(mapping, instances, voxel_keys, *, cube=None):
    """Return independent NumPy arrays. Unknown remains explicit and never means free.

    This is an ROI query, not a broadcast of every voxel in the map. The caller
    attaches the committed frame ID/source timestamp/version to the whole packet.
    If cube=(lower, count) is supplied, keys must be in dense x/y/z order.
    """
    load_query_library()
    keys = torch.as_tensor(voxel_keys, device=mapping.device)
    if keys.dtype != torch.int64 or keys.ndim != 2 or keys.shape[1] != 3:
        raise ValueError('Expected Nx3 int64 world voxel keys')
    if instances is not None and (instances._last_frame_id != mapping._last_frame_id or
                                  instances._last_timestamp_ns != mapping._last_timestamp_ns):
        raise RuntimeError('Publish only after geometry, semantics and instances commit the same frame')
    positions = ((keys.float()+.5)*mapping.voxel_size).contiguous()
    torch.cuda.synchronize(mapping.device)
    occupancy = torch.ops.fast_perception_stream.query_occupancy(mapping.mapper.get_c_mapper(), positions, 1)
    odds, allocated = occupancy[:, 0], occupancy[:, 1] > 0
    known = allocated & (odds != 0)
    state = torch.zeros(len(keys), dtype=torch.uint8, device=mapping.device)
    state[known & (odds < 0)] = 1
    state[known & (odds > 0)] = 2
    source = mapping.state
    if cube is None:
        ids, exists = source.addresses(keys, allocate=False)
    else:
        lower, count = cube
        if type(count) is not int or count <= 0 or len(keys) != count ** 3:
            raise ValueError('Cube key count does not match its side length')
        ids, exists = source.cube_addresses(lower, count)
    safe = ids.clamp_min(0)
    weight = torch.where(exists, source.weight[safe], 0)
    semantic_known = exists & (weight > 0) & ~source.blocked[safe]
    weight = torch.where(semantic_known, weight, 0)
    probability = torch.zeros((len(keys), 20), dtype=torch.float32, device=mapping.device)
    normalized = source.weighted_sum[safe[semantic_known]] / weight[semantic_known, None]
    probability[semantic_known] = normalized
    labels = torch.full((len(keys),), -1, dtype=torch.int64, device=mapping.device)
    labels[semantic_known] = normalized.argmax(1)
    instance_id = torch.zeros(len(keys), dtype=torch.int64, device=mapping.device)
    if instances is not None:
        rows = torch.nonzero(exists, as_tuple=True)[0]
        if len(rows):
            slots = ids[rows]
            if int(slots.max()) >= len(instances.other_count):
                raise RuntimeError('Instance layer was not committed after semantic growth')
            counts, candidates = instances.candidate_counts[slots], instances.candidate_ids[slots]
            largest, column = counts.max(1)
            winners = candidates.gather(1, column[:, None])[:, 0]
            winners = torch.where(largest > instances.other_count[slots], winners, 0)
            stable = torch.zeros(instances.next_id, dtype=torch.bool, device=mapping.device)
            stable[[i for i, obj in instances.objects.items() if obj['confirmed'] and obj['status'] != 'missing']] = True
            instance_id[rows] = torch.where(stable[winners], winners, 0)
    result = {'voxel_indices': keys, 'occupancy_state': state, 'occupancy_log_odds': odds,
              'occupancy_allocated': allocated, 'geometry_known': known,
              'semantic_probability': probability, 'semantic_weight': weight,
              'semantic_known': semantic_known, 'semantic_label': labels, 'instance_id': instance_id}
    torch.cuda.synchronize(mapping.device)
    arrays = {name: value.cpu().numpy().copy() for name, value in result.items()}
    for value in arrays.values(): value.setflags(write=False)
    return arrays
