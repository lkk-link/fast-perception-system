"""Instance selection and splitting on the live 5 cm world grid."""

from collections import defaultdict
import json

import numpy as np
from scipy.spatial import cKDTree


MIN_PTV3_CONFIDENCE = .65
ONLINE = 'online_support15'
SUPER = 'supercluster_fine'
MINIMUM_OVERLAP_VOXELS = 30
MINIMUM_MASK_PERCENT = 10
MINIMUM_SEED_SEPARATION_VOXELS = 7  # 0.35 m on the fixed 5 cm grid


def class_grid(path):
    with np.load(path, allow_pickle=False) as data:
        keys, probabilities = data['voxel_indices'], data['class_probability']
        if (probabilities.shape != (len(keys), 20) or not np.isfinite(probabilities).all()
                or (probabilities < 0).any()):
            raise ValueError('Expected a finite ScanNet20 posterior per PTv3 voxel')
        confidence = probabilities.max(axis=1)
        classes = probabilities.argmax(axis=1) + 1
    keep = confidence >= np.float32(MIN_PTV3_CONFIDENCE)
    return dict(zip(map(tuple, keys[keep].tolist()), classes[keep].tolist()))


def agreement(path, semantic, thing_count):
    with np.load(path, allow_pickle=False) as data:
        keys, ids = data['voxel_indices'], data['instance_id']
        catalog = json.loads(data['catalog_json'].item())
    labels = {}
    for identifier in np.unique(ids[ids > 0]):
        frequencies = {int(label): n for label, n in catalog[str(identifier)]['class_counts'].items()}
        labels[int(identifier)] = min(frequencies, key=lambda label: (-frequencies[label], label))
    claims = correct = 0
    for key, identifier in zip(keys[ids > 0].tolist(), ids[ids > 0].tolist()):
        reference_class = semantic.get(tuple(key))
        if reference_class is not None:
            claims += 1
            correct += reference_class >= 3 and reference_class == labels[identifier]
    divisor = thing_count + claims
    return {'class_correct': correct, 'candidate_labeled': claims, 'ptv3_confident_thing': thing_count,
            'voxel_f1': 2 * correct / divisor if divisor else 0.}


def with_observation_support(instance_map):
    """Require 15 accepted associations, half a second of nominal 30 Hz samples."""
    minimum_observations = 15
    catalog = json.loads(str(instance_map['catalog_json'].item()))
    published = instance_map['instance_id'].copy()
    removed_ids = [int(identifier) for identifier in np.unique(published[published > 0])
        if catalog[str(identifier)]['observations'] < minimum_observations]
    removed = np.isin(published, removed_ids)
    published[removed] = 0
    return {**instance_map, 'instance_id': published}, {'minimum_observations': minimum_observations,
        'suppressed_ids': removed_ids, 'suppressed_map_voxels': int(removed.sum())}


def load_npz(path):
    with np.load(path, allow_pickle=False) as bundle:
        return dict(bundle)


def chosen_class(catalog, identifier):
    counts = catalog[str(identifier)]['class_counts']
    return int(min(counts, key=lambda label: (-counts[label], int(label))))


def split_instances(base, tracks):
    """Partition only base masks with distinct, well-separated online seeds."""
    keys, identifiers = base['voxel_indices'], base['instance_id']
    catalog = json.loads(str(base['catalog_json'].item()))
    online = json.loads(str(tracks['catalog_json'].item()))
    for prediction in (base, tracks):
        voxels, ids = prediction['voxel_indices'], prediction['instance_id']
        if (voxels.dtype != np.int64 or voxels.ndim != 2 or voxels.shape[1] != 3 or
                len(np.unique(voxels, axis=0)) != len(voxels) or ids.shape != (len(voxels),) or
                not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any()):
            raise ValueError('Expected unique 5 cm grid keys and nonnegative aligned IDs')
    base_classes = {int(i): chosen_class(catalog, int(i)) for i in np.unique(identifiers[identifiers > 0])}
    track_ids = tracks['instance_id']
    track_classes = {int(i): chosen_class(online, int(i)) for i in np.unique(track_ids[track_ids > 0])}
    if any(online[str(i)]['observations'] < 15 for i in track_classes):
        raise ValueError('Expected the existing support-15 online publication')
    lookup = {tuple(key): int(i) for key, i in zip(tracks['voxel_indices'], track_ids) if i > 0}
    overlaps = defaultdict(list)
    for row in np.flatnonzero(identifiers):
        base_id = int(identifiers[row])
        track = lookup.get(tuple(keys[row]))
        if track is not None and track_classes[track] == base_classes[base_id]:
            overlaps[base_id, track].append(int(row))

    # A track contributes to just the largest same-class intersection. ID breaks ties.
    owners = {}
    for (base_id, track), rows in overlaps.items():
        owners[track] = max(owners.get(track, (0, 0)), (len(rows), -base_id))
    groups = defaultdict(list)
    unique_ids, sizes = np.unique(identifiers, return_counts=True)
    mask_sizes = dict(zip(map(int, unique_ids), map(int, sizes)))
    for (base_id, track), rows in overlaps.items():
        if (owners[track][1] == -base_id and len(rows) >= MINIMUM_OVERLAP_VOXELS and
                100 * len(rows) >= MINIMUM_MASK_PERCENT * mask_sizes[base_id]):
            groups[base_id].append((track, rows))

    published = identifiers.copy()
    next_id = max([0, *map(int, catalog), *base_classes]) + 1
    splits = []
    affected = np.zeros(len(keys), dtype=bool)
    for base_id, candidates in sorted(groups.items()):
        selected, medians = [], []
        for track, rows in sorted(candidates, key=lambda item: (-len(item[1]), item[0])):
            center = np.median(keys[rows], axis=0)
            if all(np.linalg.norm(center - previous) >= MINIMUM_SEED_SEPARATION_VOXELS for previous in medians):
                selected.append((track, rows))
                medians.append(center)
        if len(selected) < 2:
            continue
        mask = np.flatnonzero(identifiers == base_id)
        distances = [cKDTree(keys[rows]).query(keys[mask])[0] for _, rows in selected]
        assigned = np.argmin(distances, axis=0)
        affected[mask] = True
        children = []
        parent = catalog[str(base_id)]
        for index, (track, rows) in enumerate(selected):
            child = base_id if index == 0 else next_id
            next_id += int(index > 0)
            part = mask[assigned == index]
            if not len(part):
                raise AssertionError('An exact disjoint seed set must retain some voxels')
            published[part] = child
            catalog[str(child)] = {**parent, 'global_id': child, 'split_parent_id': base_id,
                                   'class_counts': {str(base_classes[base_id]): len(part)},
                                   'count_source': 'Parent semantic label weighted by child voxels'}
            children.append({'id': child, 'seed_track': track, 'seed_voxels': len(rows), 'mask_voxels': len(part),
                             'seed_grid_median': medians[index].tolist()})
        splits.append({'parent': base_id, 'class': base_classes[base_id], 'before_voxels': len(mask), 'children': children})
    np.testing.assert_array_equal(published > 0, identifiers > 0)
    np.testing.assert_array_equal(published[~affected], identifiers[~affected])
    return {**base, 'instance_id': published, 'catalog_json': np.asarray(json.dumps(catalog))}, splits
