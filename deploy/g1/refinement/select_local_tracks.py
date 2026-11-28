"""Capture the committed local stable-instance prior without other map layers."""

import json

import numpy as np
import torch


def track_catalog(instances, ids, compact=False):
    """Capture the full catalog or the fields required by local refinement."""
    catalog = {int(i): instances.objects[int(i)] for i in np.unique(ids)}
    if not compact:
        return catalog
    return {i: {'global_id': record['global_id'], 'class_counts': record['class_counts'].copy(),
                'observations': record['observations'], 'confirmed': record['confirmed'],
                'status': record['status']} for i, record in catalog.items()}


@torch.no_grad()
def local_tracks(mapping, instances, lower, upper, path, *, compact_catalog=False):
    """Write the same track NPZ as local_runtime.local_tracks on the map owner."""
    blocks = np.asarray(mapping.state.block_keys, dtype=np.int64).reshape(-1, 3)
    nearby = ((blocks * 8 < upper) & ((blocks + 1) * 8 > lower)).all(1)
    if not nearby.any():
        return None
    keys, slots, exists = mapping.state.keys_for_blocks(blocks[nearby])
    candidates = instances.candidate_ids[slots.clamp_min(0)]
    rows = torch.nonzero(exists & candidates.any(1), as_tuple=True)[0]
    if not len(rows):
        return None
    if (instances._last_frame_id != mapping._last_frame_id or
            instances._last_timestamp_ns != mapping._last_timestamp_ns):
        raise RuntimeError('Publish only after geometry, semantics and instances commit the same frame')
    slots = slots[rows]
    if int(slots.max()) >= len(instances.other_count):
        raise RuntimeError('Instance layer was not committed after semantic growth')
    keys = keys[rows]
    counts, candidates = instances.candidate_counts[slots], candidates[rows]
    largest, column = counts.max(1)
    winners = candidates.gather(1, column[:, None])[:, 0]
    winners = torch.where(largest > instances.other_count[slots], winners, 0)
    stable = torch.zeros(instances.next_id, dtype=torch.bool, device=keys.device)
    stable[[i for i, obj in instances.objects.items() if obj['confirmed'] and obj['status'] != 'missing']] = True
    lower_gpu = torch.as_tensor(lower, device=keys.device)
    upper_gpu = torch.as_tensor(upper, device=keys.device)
    selected = (winners > 0) & stable[winners] & ((keys >= lower_gpu) & (keys < upper_gpu)).all(1)
    selected_tracks = torch.cat((keys, winners[:, None]), dim=1)[selected].cpu().numpy()
    if not len(selected_tracks):
        return None
    indices, ids = selected_tracks[:, :3], selected_tracks[:, 3]
    catalog = track_catalog(instances, ids, compact=compact_catalog)
    np.savez_compressed(path, voxel_indices=indices, instance_id=ids,
                        catalog_json=np.asarray(json.dumps(catalog, sort_keys=True)))
    return path
