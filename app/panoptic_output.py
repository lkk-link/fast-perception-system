"""N7 output policy. No scene metadata, annotation or trajectory input."""
import numpy as np


def promote_if_supported(tracker, obj, identifier, label, probability):
    """Confirm a repeatedly matched track even if occlusions reset its streak."""
    if obj['confirmed'] or not tracker.measured_shape:
        return
    if abs(tracker.semantic_state.voxel_size-.04) > .0001 or int(label) < 3:
        return
    n = obj['observations']
    if n < 4 or 5*obj['class_counts'][label] < 4*n or probability < .30:
        return
    # Require support that already existed before integrating the current mask.
    if tracker._support.get(identifier, 0) < 320:
        return
    obj.update(confirmed=True, status='active', n7_promoted_step=tracker._step)


def panoptic_void(semantic_channel, instance_id):
    """Applies to the panoptic branch only. Works on either Torch or NumPy."""
    return (semantic_channel < 0) | ((semantic_channel >= 2) & (instance_id == 0))


def export_panoptic(channel, instance, obj_ids, obj_cls, benchmark_ids, *, abstain=True):
    """Encode per-vertex model output without changing semantic or instance arrays."""
    lookup = np.asarray(benchmark_ids, dtype=np.int64)
    if len(lookup) != 20 or np.any((channel < -1) | (channel >= 20)):
        raise ValueError('Expected the original 20-channel semantic vocabulary')
    if np.any(instance < 0) or np.any(instance >= 65536) or np.any((obj_cls < 2) | (obj_cls >= 20)):
        raise ValueError('Invalid instance data')
    if not np.array_equal(obj_ids, np.unique(instance[instance > 0])):
        raise ValueError('Instance metadata does not match active IDs')
    table = np.zeros(65536, dtype=np.int64)
    table[obj_ids] = lookup[obj_cls]
    sem = np.where(instance > 0, table[instance], lookup[channel])
    encoded = sem*65536 + instance
    invalid = panoptic_void(channel, instance) if abstain else (channel < 0)
    encoded[invalid] = 0
    return encoded
