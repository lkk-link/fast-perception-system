"""Visible-region 3D instance diagnostics, explicitly not official ScanNet AP.

Use the exact GT vertices selected by the existing 3D semantic evaluation.
Missing predictions remain in the denominator. Walls/floor remain in the
prediction-mask denominator but are not GT objects. No prediction confidence
ranking, full-room AP, or temporal ID-switch accuracy is claimed.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np

from project_paths import ROOT
NYU40_IDS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39], np.int64)
INSTANCE_IDS = NYU40_IDS[2:]
INSTANCE_NAMES = ['cabinet', 'bed', 'chair', 'sofa', 'table', 'door', 'window', 'bookshelf',
    'picture', 'counter', 'desk', 'curtain', 'refrigerator', 'shower curtain', 'toilet', 'sink',
    'bathtub', 'otherfurniture']
IOU = .5
DIAGNOSTIC_GT_FRACTION = .2
DIAGNOSTIC_MIN_VERTICES = 5
OFFICIAL_SOURCES = [
    'https://github.com/ScanNet/ScanNet/blob/master/BenchmarkScripts/3d_evaluation/evaluate_semantic_instance.py',
    'https://github.com/ScanNet/ScanNet/blob/master/BenchmarkScripts/3d_helpers/export_train_mesh_for_evaluation.py',
    'https://github.com/ScanNet/ScanNet/blob/master/BenchmarkScripts/util.py']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''): h.update(block)
    return h.hexdigest()


def labels_from_segments(seg_indices, groups, label_map, mesh_labels, diagnostics=None):
    """Match the official exporter's repeated per-vertex assignment, with audit."""
    seg_indices, mesh_labels = np.asarray(seg_indices), np.asarray(mesh_labels)
    if seg_indices.ndim != 1 or seg_indices.shape != mesh_labels.shape or not np.issubdtype(seg_indices.dtype, np.integer):
        raise ValueError('Segmentation and semantic mesh must use the same vertex order')
    segments, inverse, sizes = np.unique(seg_indices, return_inverse=True, return_counts=True)
    seg_sizes = dict(zip(segments.tolist(), sizes.tolist()))
    seg_owner, object_class, object_raw = {}, {}, {}
    overwritten, same_object_repetitions, object_order = [], 0, []
    for group in groups:
        identifier = int(group['objectId'])+1
        label = group['label']
        if identifier <= 0 or label not in label_map: raise ValueError('Unknown object/category in aggregation: '+str(group))
        semantic = int(label_map[label])
        if identifier in object_class and object_class[identifier] != semantic:
            raise ValueError('One objectId has conflicting classes')
        if identifier not in object_class: object_order.append(identifier)
        object_class[identifier], object_raw[identifier] = semantic, label
        for segment in group['segments']:
            segment = int(segment)
            if segment in seg_owner and seg_owner[segment] != identifier:
                previous = seg_owner[segment]
                overwritten.append({'segment': segment, 'previous_instance_id': previous,
                    'assigned_instance_id': identifier, 'vertices': int(seg_sizes.get(segment, 0)),
                    'previous_raw_category': object_raw[previous], 'assigned_raw_category': label})
            elif segment in seg_owner:
                same_object_repetitions += 1
            seg_owner[segment] = identifier
    # Official Python2 exporter iterates an integer-key object dict. For the
    # affected ScanNet room its keys are exactly1..62: dict order and annotation
    # order agree. Fail unfamiliar ambiguous orders rather than choose by scores.
    if overwritten and object_order != list(range(1, len(object_order)+1)):
        raise ValueError('Overlapping GT requires verification of official object iteration order')
    instance_by_segment = np.asarray([seg_owner.get(int(s), 0) for s in segments], np.int64)
    ids = instance_by_segment[inverse]
    mapped_class = np.asarray([object_class.get(int(i), 0) for i in instance_by_segment], np.int64)[inverse]
    assigned = ids > 0
    if not np.array_equal(mapped_class[assigned], mesh_labels[assigned]):
        raise ValueError('Aggregation/segment classes disagree with semantic PLY labels')
    eligible = np.isin(mesh_labels, INSTANCE_IDS)
    if (eligible & ~assigned).any(): raise ValueError('An eligible GT semantic vertex has no object annotation')
    ids[~eligible] = 0
    if diagnostics is not None:
        overlapped_segments = {item['segment'] for item in overwritten}
        present_ids = set(instance_by_segment.tolist())-{0}
        diagnostics.update(rule='Official export assignment overwrite: later traversed object writes the same segment vertices again; raw GT files unchanged',
            source=OFFICIAL_SOURCES[1], object_iteration_ids=object_order,
            repeated_same_object_segment_references=same_object_repetitions,
            cross_object_overwrite_events=len(overwritten), overlapping_unique_segments=len(overlapped_segments),
            overlapping_vertices=sum(seg_sizes.get(s, 0) for s in overlapped_segments),
            overwritten_segments=overwritten,
            object_ids_without_vertices_after_official_assignment=sorted(set(object_class)-present_ids))
    return ids, object_class, object_raw


def catalog_classes(catalog, published_ids, class_map):
    result, records = {}, {}
    for identifier in published_ids:
        identifier = int(identifier)
        obj = catalog.get(str(identifier))
        if obj is None or obj.get('global_id') != identifier or not obj.get('confirmed') or obj.get('status') == 'missing':
            raise ValueError('Published instance lacks a confirmed nonmissing catalog record')
        counts = {int(k): float(v) for k, v in obj['class_counts'].items()}
        if not counts or any(k not in class_map or not np.isfinite(v) or v <= 0 for k, v in counts.items()):
            raise ValueError('Invalid predicted class observation counts')
        chosen = min(counts, key=lambda k: (-counts[k], k))
        result[identifier] = int(class_map[chosen])
        records[str(identifier)] = {'dataset_label': chosen, 'nyu40id': result[identifier],
            'selection': 'Maximum catalog class observation count; lowest label breaks ties',
            'class_counts': counts, 'status': obj['status']}
    return result, records


def query_ids(keys, instance_ids, vertices, voxel_size=.05):
    keys, instance_ids, vertices = map(np.asarray, (keys, instance_ids, vertices))
    if keys.dtype != np.int64 or keys.ndim != 2 or keys.shape[1] != 3 or instance_ids.shape != (len(keys),):
        raise ValueError('Expected int64 voxel keys and aligned instance IDs')
    if not np.issubdtype(instance_ids.dtype, np.integer) or (instance_ids < 0).any(): raise ValueError('Invalid instance IDs')
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all(): raise ValueError('Invalid GT vertices')
    lookup = {tuple(k): int(i) for k, i in zip(keys, instance_ids)}
    if len(lookup) != len(keys): raise ValueError('Duplicate voxel keys in instance map')
    query = np.floor(vertices/voxel_size).astype(np.int64)
    ids = np.fromiter((lookup.get(tuple(k), 0) for k in query), np.int64, count=len(query))
    return ids, query


def counts_and_scores(gt, predicted, gt_class, pred_class):
    """Disjoint masks and strict IoU>0.5 guarantee at most one valid match each."""
    gt, predicted = np.asarray(gt, np.int64), np.asarray(predicted, np.int64)
    if gt.shape != predicted.shape or gt.ndim != 1 or (gt < 0).any() or (predicted < 0).any():
        raise ValueError('Expected aligned nonnegative per-vertex IDs')
    gids = np.unique(gt[gt > 0]); pids = np.unique(predicted[predicted > 0])
    gi = np.searchsorted(np.r_[0, gids], gt); pi = np.searchsorted(np.r_[0, pids], predicted)
    table = np.bincount(gi*(len(pids)+1)+pi, minlength=(len(gids)+1)*(len(pids)+1)).reshape(len(gids)+1, len(pids)+1)
    gs, ps = table.sum(1)[1:], table.sum(0)[1:]
    intersection = table[1:, 1:]
    union = gs[:, None]+ps[None, :]-intersection
    iou = np.divide(intersection, union, out=np.zeros(intersection.shape, np.float64), where=union > 0)
    gc = np.asarray([gt_class[int(i)] for i in gids], np.int64)
    pc = np.asarray([pred_class[int(i)] for i in pids], np.int64)

    def score(require_class):
        valid = iou > IOU
        if require_class: valid &= gc[:, None] == pc[None, :]
        pairs = np.argwhere(valid)
        if len(pairs) and (len(np.unique(pairs[:, 0])) != len(pairs) or len(np.unique(pairs[:, 1])) != len(pairs)):
            raise AssertionError('Disjoint strict-IoU>0.5 matches must be one-to-one')
        tp = len(pairs); fp, fn = len(pids)-tp, len(gids)-tp
        precision = tp/len(pids) if len(pids) else (0. if len(gids) else None)
        recall = tp/len(gids) if len(gids) else None
        f1 = 2*tp/(len(gids)+len(pids)) if len(gids)+len(pids) else None
        matched_g = set(pairs[:, 0].tolist()); matched_p = set(pairs[:, 1].tolist())
        matches = [{'gt_id': int(gids[g]), 'pred_id': int(pids[p]), 'iou': float(iou[g, p]),
                    'gt_class': int(gc[g]), 'pred_class': int(pc[p]), 'intersection_vertices': int(intersection[g, p])}
                   for g, p in pairs]
        return {'precision': precision, 'recall': recall, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn,
            'gt_instances': len(gids), 'pred_instances': len(pids),
            'mean_matched_iou': float(np.mean([m['iou'] for m in matches])) if matches else None,
            'matches': matches, 'missed_gt_ids': [int(gids[i]) for i in range(len(gids)) if i not in matched_g],
            'unmatched_pred_ids': [int(pids[i]) for i in range(len(pids)) if i not in matched_p]}

    supported = (intersection >= DIAGNOSTIC_MIN_VERTICES) & (intersection >= DIAGNOSTIC_GT_FRACTION*gs[:, None])
    merge_rows = np.flatnonzero(supported.sum(0) >= 2)
    split_rows = np.flatnonzero(supported.sum(1) >= 2)
    diagnostics = {'possibly_merged_prediction_count': len(merge_rows),
        'possibly_split_gt_count': len(split_rows),
        'merged_predictions': [{'pred_id': int(pids[p]), 'gt_ids': gids[supported[:, p]].tolist()} for p in merge_rows],
        'split_gt_instances': [{'gt_id': int(gids[g]), 'pred_ids': pids[supported[g]].tolist()} for g in split_rows],
        'definition': 'Diagnostic overlap >=5 visible vertices and >=20% of that visible GT object; >=2 overlaps indicate possible merge/split. Not an official benchmark error definition.'}
    eligible = gt > 0
    result = {'class_aware_at_iou_05': score(True), 'class_agnostic_at_iou_05': score(False),
        'object_vertex_instance_coverage': float((predicted[eligible] > 0).mean()) if eligible.any() else None,
        'object_vertices': int(eligible.sum()), 'object_vertices_without_instance': int((eligible & (predicted == 0)).sum()),
        'predicted_instance_vertices_on_stuff': int(((gt == 0) & (predicted > 0)).sum()),
        'grouping_diagnostics': diagnostics,
        'gt_visible_vertex_counts': {str(i): int(n) for i, n in zip(gids, gs)},
        'prediction_visible_vertex_counts': {str(i): int(n) for i, n in zip(pids, ps)}}
    return result, {'gt_ids': gids, 'pred_ids': pids, 'intersection_with_zero': table,
        'iou': iou, 'gt_class': gc, 'pred_class': pc, 'gt_sizes': gs, 'pred_sizes': ps}


def evaluate_instances(run, truth, scene, semantic_evaluation, output):
    from plyfile import PlyData
    run, truth, semantic_evaluation, output = map(Path, (run, truth, semantic_evaluation, output))
    if output.exists(): raise FileExistsError('Use a fresh instance evaluation directory')
    output.mkdir(parents=True)
    source_paths = [run/'result.json', run/'command.json', run/'instances_final.npz',
        truth/(scene+'_vh_clean_2.labels.ply'), truth/(scene+'_vh_clean_2.0.010000.segs.json'),
        truth/(scene+'.aggregation.json'), truth/'scannetv2-labels.combined.tsv',
        semantic_evaluation/'result.json', semantic_evaluation/'semantic_3d.npz',
        semantic_evaluation/'visibility_reference.npz']
    hashes = {str(p): sha(p) for p in source_paths}
    producer = json.loads((run/'result.json').read_text())
    if not producer['passed'] or not producer['instance_fusion_enabled'] or producer['frames'] != 300:
        raise ValueError('Require successful 300-frame instance-enabled map')
    if json.loads((run/'command.json').read_text())['exit_code'] != 0: raise ValueError('Producer failed')
    if producer['output_hashes'].get('instances_final.npz') != hashes[str(run/'instances_final.npz')]:
        raise ValueError('Instance map differs from producer manifest')
    class_map = {int(c['dataset_label']): int(c['benchmark_id']) for c in producer['irsa']['classes']}
    if [class_map.get(i) for i in range(1, 21)] != NYU40_IDS.tolist(): raise ValueError('Unexpected IRSA/ScanNet class map')
    semantic_report = json.loads((semantic_evaluation/'result.json').read_text())
    if not semantic_report['passed']: raise ValueError('3D semantic evaluation failed')
    if (semantic_report['scene'] != scene or Path(semantic_report['run']).resolve() != run.resolve()
            or semantic_report['frames'] != producer['frames']):
        raise ValueError('Semantic domain belongs to another scene/run')
    if not Path(producer['input']['path']).name.startswith(scene): raise ValueError('Producer input belongs to another room')
    expected_semantic_sha = semantic_report.get('output_hashes', {}).get('semantic_3d.npz')
    if expected_semantic_sha and expected_semantic_sha != hashes[str(semantic_evaluation/'semantic_3d.npz')]:
        raise ValueError('Semantic evaluation domain changed')
    mesh = PlyData.read(truth/(scene+'_vh_clean_2.labels.ply'))['vertex']
    xyz = np.column_stack([mesh[k] for k in ['x', 'y', 'z']]).astype(np.float64)
    labels = np.asarray(mesh['label'], np.int64)
    segmentation = json.loads((truth/(scene+'_vh_clean_2.0.010000.segs.json')).read_text())
    aggregation = json.loads((truth/(scene+'.aggregation.json')).read_text())
    raw_to_nyu, duplicates = {}, []
    with (truth/'scannetv2-labels.combined.tsv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if not {'raw_category', 'nyu40id'}.issubset(reader.fieldnames or []): raise ValueError('Invalid official TSV headers')
        for row in reader:
            raw, nyu = row['raw_category'], int(row['nyu40id'])
            if raw in raw_to_nyu: duplicates.append({'raw_category': raw, 'before': raw_to_nyu[raw], 'after': nyu})
            raw_to_nyu[raw] = nyu  # Same last-row-wins mapping as official util.py.
    gt_assignment = {}
    gt_full, gt_class, gt_raw = labels_from_segments(np.asarray(segmentation['segIndices'], np.int64),
        aggregation['segGroups'], raw_to_nyu, labels, diagnostics=gt_assignment)
    with np.load(semantic_evaluation/'visibility_reference.npz', allow_pickle=False) as visibility:
        visible_mask, visible_ids = visibility['semantic_visible'], visibility['semantic_frame_ids']
        if visible_mask.shape != (len(xyz),) or visible_mask.dtype != bool: raise ValueError('Invalid GT visibility mask')
        if visible_ids.tolist() != list(range(producer['frames'])): raise ValueError('Require all original frame views for final-map scoring')
        if semantic_report['semantic_frame_ids'] != visible_ids.tolist(): raise ValueError('Visibility/report frame IDs disagree')
        expected_indices = np.flatnonzero(visible_mask & np.isin(labels, NYU40_IDS))
    with np.load(semantic_evaluation/'semantic_3d.npz', allow_pickle=False) as visible:
        indices = visible['gt_vertex_indices']
        if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or len(np.unique(indices)) != len(indices)
                or (indices < 0).any() or (indices >= len(xyz)).any()): raise ValueError('Invalid semantic vertex domain')
        np.testing.assert_array_equal(visible['vertices'], xyz[indices])
        np.testing.assert_array_equal(visible['gt_nyu40'], labels[indices])
        np.testing.assert_array_equal(indices, expected_indices)
        if not np.isin(labels[indices], NYU40_IDS).all(): raise ValueError('Domain differs from ScanNet20 semantic scoring')
    with np.load(run/'instances_final.npz', allow_pickle=False) as saved:
        keys, ids = saved['voxel_indices'], saved['instance_id']
        predicted, query = query_ids(keys, ids, xyz[indices])
        published = np.unique(ids[ids > 0])
        catalog = json.loads(str(saved['catalog_json'].item()))
        pred_class, catalog_records = catalog_classes(catalog, published, class_map)
    gt = gt_full[indices]
    scores, contingency = counts_and_scores(gt, predicted, gt_class, pred_class)
    full_ids, full_counts = np.unique(gt_full[gt_full > 0], return_counts=True)
    full_sizes = dict(zip(full_ids.tolist(), full_counts.tolist()))
    scores['gt_object_details'] = [{'gt_id': int(i), 'nyu40id': int(gt_class[int(i)]), 'raw_category': gt_raw[int(i)],
        'visible_vertices': int(n), 'full_room_vertices': int(full_sizes[int(i)]),
        'visible_fraction': float(n/full_sizes[int(i)])} for i, n in zip(contingency['gt_ids'], contingency['gt_sizes'])]
    np.savez_compressed(output/'instance_vertices.npz', gt_vertex_indices=indices, vertices=xyz[indices],
        voxel_indices=query, gt_nyu40=labels[indices], gt_instance_id=gt, predicted_instance_id=predicted)
    np.savez_compressed(output/'instance_contingency.npz', **contingency)
    shutil.copy2(__file__, output/'evaluate_map_instances.py')
    if hashes != {p: sha(p) for p in hashes}: raise RuntimeError('Read-only source changed during scoring')
    (output/'gt_instance_assignment.json').write_text(json.dumps(gt_assignment, indent=2)+'\n')
    result = {'passed': True, 'scene': scene, 'run': str(run), 'semantic_evaluation': str(semantic_evaluation),
        'scores': scores, 'predicted_catalog_classes': catalog_records, 'duplicate_tsv_raw_category_rows': duplicates,
        'gt_instance_assignment': gt_assignment,
        'protocol': {'domain': 'Exactly semantic_3d.npz all-frame GT-visible and RGB-valid ScanNet20 vertex domain; not prediction-covered-only',
            'visible_frame_ids': visible_ids.tolist(),
            'gt_objects': '18 ScanNet instance classes; every GT object with >=1 visible vertex is counted; segments assigned by objectId+1 with official repeated-write overwrite semantics, logged independently of predictions',
            'predictions': 'Serving instance_id only (confirmed/nonmissing), exact floor(world/0.05) voxel query; unknown/missing predicts0',
            'prediction_class': 'Majority catalog observation count mapped through actual IRSA ScanNet20 class table, no GT label inference',
            'matching': 'One-to-one disjoint masks with strict IoU>0.5; class-aware main and class-agnostic diagnostic; P/R/F1, not AP',
            'stuff': 'Wall/floor are not GT objects but their visible vertices remain in predicted mask areas, penalizing instance leakage',
            'tiny_objects': 'No official100-vertex filter because partial visible masks change sizes; all visible objects included in main score',
            'official_difference': 'Official benchmark scores full mesh masks/confidences with minimum100 vertices and AP across thresholds. This is a custom observed-region diagnostic.',
            'not_measured': 'Full-room official AP, unseen region accuracy, temporal ID switches and moving-object ReID accuracy'},
        'official_sources': OFFICIAL_SOURCES, 'official_class_ids': INSTANCE_IDS.tolist(), 'official_class_names': INSTANCE_NAMES,
        'source_hashes_before': hashes, 'source_hashes_after': {p: sha(p) for p in hashes},
        'evaluator_sha256': sha(__file__)}
    result['output_hashes'] = {p.name: sha(p) for p in output.iterdir() if p.is_file()}
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def check():
    classes = {1: 5, 2: 5}
    gt = np.r_[np.ones(10, np.int64), np.full(10, 2, np.int64), np.zeros(5, np.int64)]
    perfect = np.where(gt == 1, 11, np.where(gt == 2, 12, 0))
    scores, _ = counts_and_scores(gt, perfect, classes, {11: 5, 12: 5})
    assert scores['class_aware_at_iou_05']['f1'] == 1
    missing = perfect.copy(); missing[gt == 2] = 0
    scores, _ = counts_and_scores(gt, missing, classes, {11: 5})
    assert scores['class_aware_at_iou_05']['fn'] == 1 and scores['class_aware_at_iou_05']['recall'] == .5
    merged = np.where(gt > 0, 11, 0)
    scores, _ = counts_and_scores(gt, merged, classes, {11: 5})
    assert scores['class_aware_at_iou_05']['tp'] == 0  # Exactly0.5 must fail the official strict comparator.
    assert scores['grouping_diagnostics']['possibly_merged_prediction_count'] == 1
    scores, _ = counts_and_scores(np.ones(20, np.int64), np.r_[np.ones(10, np.int64), np.full(10, 2)], {1: 5}, {1: 5, 2: 5})
    assert scores['grouping_diagnostics']['possibly_split_gt_count'] == 1
    scores, _ = counts_and_scores(gt, perfect, classes, {11: 3, 12: 3})
    assert scores['class_aware_at_iou_05']['f1'] == 0 and scores['class_agnostic_at_iou_05']['f1'] == 1
    leaking = np.ones(20, np.int64)
    scores, _ = counts_and_scores(np.r_[np.ones(10, np.int64), np.zeros(10, np.int64)], leaking, {1: 5}, {1: 5})
    assert scores['class_aware_at_iou_05']['tp'] == 0 and scores['predicted_instance_vertices_on_stuff'] == 10
    ids, query = query_ids(np.array([[-1, 0, 0]], np.int64), np.array([7]), np.array([[-.001, .01, .01], [.1, .01, .01]]))
    np.testing.assert_array_equal(ids, [7, 0]); np.testing.assert_array_equal(query[0], [-1, 0, 0])
    gt_ids, gt_class, _ = labels_from_segments(np.array([7, 7, 12, 12, 99]),
        [{'objectId': 3, 'label': 'chair', 'segments': [7, 12]}, {'objectId': 0, 'label': 'wall', 'segments': [99]}],
        {'chair': 5, 'wall': 1}, np.array([5, 5, 5, 5, 1]))
    np.testing.assert_array_equal(gt_ids, [4, 4, 4, 4, 0]); assert gt_class[4] == 5
    assignment = {}
    gt_ids, _, _ = labels_from_segments(np.array([7, 7, 12, 12]),
        [{'objectId': 0, 'label': 'chair', 'segments': [7, 7, 12]},
         {'objectId': 1, 'label': 'chair', 'segments': [7, 12]}],
        {'chair': 5}, np.array([5, 5, 5, 5]), diagnostics=assignment)
    np.testing.assert_array_equal(gt_ids, [2, 2, 2, 2])
    assert assignment['repeated_same_object_segment_references'] == 1
    assert assignment['overlapping_unique_segments'] == 2 and assignment['overlapping_vertices'] == 4
    class_map = dict(enumerate(NYU40_IDS.tolist(), 1))
    predicted_classes, _ = catalog_classes({'7': {'global_id': 7, 'confirmed': True, 'status': 'unobserved',
        'class_counts': {'5': 2, '4': 2}}}, [7], class_map)
    assert predicted_classes[7] == 4  # Prediction-only deterministic tie, no GT class leakage.
    try:
        catalog_classes({'7': {'global_id': 7, 'confirmed': True, 'status': 'missing', 'class_counts': {'5': 2}}}, [7], class_map)
    except ValueError: pass
    else: raise AssertionError('A missing object must not be published')
    empty, _ = counts_and_scores(np.zeros(2, np.int64), np.zeros(2, np.int64), {}, {})
    assert empty['class_aware_at_iou_05']['f1'] is None
    print('MAP_INSTANCE_EVALUATION_CHECK_OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--truth', type=Path)
    parser.add_argument('--scene')
    parser.add_argument('--semantic-evaluation', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check: check(); raise SystemExit(0)
    if any(value is None for value in [args.run, args.truth, args.scene, args.semantic_evaluation, args.output]):
        parser.error('--run --truth --scene --semantic-evaluation --output are required')
    if Path.cwd().resolve() != ROOT or any(not p.resolve().is_relative_to(ROOT) for p in
                                          [args.run, args.truth, args.semantic_evaluation, args.output]):
        parser.error('Use the authorized personal project and paths inside it')
    if args.output.exists(): parser.error('Use a fresh instance evaluation directory; existing outputs are read-only')
    command = {'argv': sys.argv, 'started_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Read-only GT/prediction score, new personal output directory only'}
    try:
        result = evaluate_instances(args.run.resolve(), args.truth.resolve(), args.scene,
            args.semantic_evaluation.resolve(), args.output.resolve())
        command['exit_code'] = 0
        print(json.dumps({'passed': True, 'scene': args.scene, 'scores': result['scores']}), flush=True)
    except BaseException:
        command['exit_code'] = 1
        if args.output.exists(): (args.output/'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        command['finished_utc'] = datetime.now(timezone.utc).isoformat()
        if args.output.exists(): (args.output/'command.json').write_text(json.dumps(command, indent=2)+'\n')
