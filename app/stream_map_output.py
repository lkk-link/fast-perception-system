"""Read-only, self-contained fixed-ROI query snapshots; call only on the GPU owner after commit."""
from map_cube import CubeKeys
from project_paths import ROOT
from surface_completion import address_query, complete_snapshot
from panoptic_output import panoptic_void
from fragment_links import links, relabel
from surface_links import enhance
from protect_edges import protect

import torch

_LIBRARY = ROOT/'native_stream_adapter/libfast_perception_stream.so'
_loaded = False


class Snapshot(dict):
    """Keep the wire-format dictionary unchanged; the extra mask is local."""
    __slots__ = ('panoptic_void',)


def _publish(result, mask):
    """Give each array independent ownership and synchronize the whole copy once."""
    device = result['instance_id'].device
    if device.type == 'cuda':
        # Pinned allocations can be reused only after the last NumPy owner
        # releases them. Do not overwrite a packet held by another thread.
        def transfer(tensor):
            buf = torch.empty_like(tensor, device='cpu', pin_memory=True,
                                   memory_format=torch.contiguous_format)
            return buf.copy_(tensor, non_blocking=True).numpy()
    else:
        def transfer(tensor):
            return tensor.to('cpu', copy=True, memory_format=torch.contiguous_format).numpy()
    arrays = Snapshot((name, transfer(value)) for name, value in result.items())
    arrays.panoptic_void = transfer(mask) if mask is not None else None
    if device.type == 'cuda':
        torch.cuda.current_stream(device).synchronize()
    for value in arrays.values(): value.setflags(write=False)
    if arrays.panoptic_void is not None: arrays.panoptic_void.setflags(write=False)
    return arrays


def load_query_library(path=_LIBRARY):
    global _loaded
    if not _loaded:
        torch.ops.load_library(str(path))
        _loaded = True


def _cube_buffers(mapping, grid):
    # One size per map owner. Only the three int64 origin coordinates cross
    # the input boundary. Do integer addition before conversion to FP32.
    cache = getattr(mapping, '_cube_cache', None)
    if cache is None or cache[0] != grid.count:
        axis = torch.arange(grid.count, device=mapping.device)
        relative = torch.cartesian_prod(axis, axis, axis).contiguous()
        keys = torch.empty_like(relative)
        positions = torch.empty_like(relative, dtype=torch.float32)
        mapping._cube_cache = (grid.count, relative, keys, positions)
    else:
        _, relative, keys, positions = cache
    torch.add(relative, torch.tensor(grid.lower, device=mapping.device), out=keys)
    positions.copy_(keys).add_(.5).mul_(mapping.voxel_size)
    return keys, positions


def _query_occupancy(mapping, positions):
    load_query_library()
    torch.cuda.current_stream(mapping.device).synchronize()
    return torch.ops.fast_perception_stream.query_occupancy(mapping.mapper.get_c_mapper(), positions, 1)


@torch.no_grad()
def query_snapshot(mapping, instances, voxel_keys, *, cube=None):
    """Return independent NumPy arrays. Unknown remains explicit and never means free.

    This is an ROI query, not a broadcast of every voxel in the map. The caller
    attaches the committed frame ID/source timestamp/version to the whole packet.
    If cube=(lower, count) is supplied, keys must be in dense x/y/z order.
    """
    if instances is not None and (instances._last_frame_id != mapping._last_frame_id or
                                  instances._last_timestamp_ns != mapping._last_timestamp_ns):
        raise RuntimeError('Publish only after geometry, semantics and instances commit the same frame')
    if isinstance(voxel_keys, CubeKeys):
        if cube is not None and (tuple(cube[0]), cube[1]) != (voxel_keys.lower, voxel_keys.count):
            raise ValueError('Cube bounds differ from requested keys')
        cube = voxel_keys.lower, voxel_keys.count
        keys, positions = _cube_buffers(mapping, voxel_keys)
    else:
        keys = torch.as_tensor(voxel_keys, device=mapping.device)
        if keys.dtype != torch.int64 or keys.ndim != 2 or keys.shape[1] != 3:
            raise ValueError('Expected Nx3 int64 world voxel keys')
        positions = ((keys.float()+.5)*mapping.voxel_size).contiguous()
    occupancy = _query_occupancy(mapping, positions)
    odds, allocated = occupancy[:, 0], occupancy[:, 1] > 0
    known = allocated & (odds != 0)
    state = torch.zeros(len(keys), dtype=torch.uint8, device=mapping.device)
    state[known & (odds < 0)] = 1
    state[known & (odds > 0)] = 2
    source = mapping.state
    ids, exists, halo = address_query(source, keys, cube)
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
        # Cleared and unobserved cells cannot publish a stale instance vote.
        rows = torch.nonzero(semantic_known, as_tuple=True)[0]
        if len(rows):
            slots = ids[rows]
            if int(slots.max()) >= len(instances.other_count):
                raise RuntimeError('Instance layer was not committed after semantic growth')
            counts, candidates = instances.candidate_counts[slots], instances.candidate_ids[slots]
            largest, column = counts.max(1)
            winners = candidates.gather(1, column[:, None])[:, 0]
            winners = torch.where(largest > instances.other_count[slots], winners, 0)
            instance_id[rows] = instances.published_ids(winners)
    complete_snapshot(source, instances, keys, halo, ids, state,
                      probability, weight, semantic_known, labels, instance_id)
    if instances is not None and instances.measured_shape:
        if getattr(instances, 'n8_surface', True):
            was_empty = instance_id == 0
            enhance(source, instances, keys, state, probability, weight, semantic_known, labels, instance_id)
            protect(was_empty, labels, instance_id)
        if getattr(instances, 'n8_merge', True):
            relabel(instance_id, links(instances))
    result = {'voxel_indices': keys, 'occupancy_state': state, 'occupancy_log_odds': odds,
              'occupancy_allocated': allocated, 'geometry_known': known,
              'semantic_probability': probability, 'semantic_weight': weight,
              'semantic_known': semantic_known, 'semantic_label': labels, 'instance_id': instance_id}
    # Preserve the independent semantic output and the occupancy map.
    mask = panoptic_void(labels, instance_id) if instances is not None else None
    return _publish(result, mask)
