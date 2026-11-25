"""Full-sequence observed-region ScanNet evaluation with independent 5cm voxel GT.

Geometry: triangle-intersection occupancy and first-hit free-space evidence;
surface F1: original seeded area samples. Semantics/instances retain the existing
visible-reference-vertex definitions, including missing predictions as errors.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import sys
import tempfile
import time
import traceback
import zlib

import numpy as np

from verify_local_tsdf_adaptation import exact_read, unpack

from project_paths import ROOT
SAMPLES = 200_000
SEED = 0
MAX_DEPTH = 7.
VISIBILITY_TOLERANCE = .025


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rigid_pose(pose):
    r = pose[:3, :3]
    return (np.isfinite(pose).all() and
            np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6) and
            np.allclose(r.T @ r, np.eye(3), atol=1e-4) and
            np.isclose(np.linalg.det(r), 1, atol=1e-4))


def independent_frames(path, metadata, limit=None):
    """Read original records without using the mapper's decoder or JPEG outputs."""
    with Path(path).open('rb') as stream:
        if unpack(stream, 'I')[0] != 4:
            raise ValueError('Expected original ScanNet v4 sensor stream')
        length = unpack(stream, 'Q')[0]
        if length > 4096:
            raise ValueError('Invalid raw sensor-name length')
        exact_read(stream, length)
        matrices = [np.asarray(unpack(stream, '16f'), np.float32).reshape(4, 4)
                    for _ in range(4)]
        if unpack(stream, 'ii') != (2, 1):
            raise ValueError('Expected JPEG color/zlib ushort depth')
        cw, ch, width, height = unpack(stream, 'IIII')
        shift, count = unpack(stream, 'f')[0], unpack(stream, 'Q')[0]
        if ([cw, ch] != metadata['color_wh'] or [width, height] != metadata['depth_wh'] or
                count != metadata['frames'] or not np.isfinite(shift) or shift <= 0 or
                shift != metadata['depth_shift']):
            raise ValueError('Independent raw header differs from the mapping manifest')
        for matrix, name in zip(matrices, ['intrinsic_color_raw', 'extrinsic_color',
                                            'intrinsic_depth_raw', 'extrinsic_depth']):
            np.testing.assert_array_equal(matrix, np.asarray(metadata[name], np.float32))
        K = matrices[2][:3, :3].copy(); K[:2, 2] += .5
        if limit is not None and not 1 <= limit <= count:
            raise ValueError('Invalid requested original-record limit')
        for index in range(count if limit is None else limit):
            pose = np.asarray(unpack(stream, '16f'), np.float32).reshape(4, 4)
            tc, td, color_bytes, depth_bytes = unpack(stream, 'QQQQ')
            if color_bytes > 64 * 1024**2 or depth_bytes > width * height * 4:
                raise ValueError('Invalid compressed original record sizes')
            exact_read(stream, color_bytes)
            blob = exact_read(stream, depth_bytes)
            item = dict(index=index, pose=pose, K=K, tc=tc, td=td,
                        timestamp_ns=index * 10**9 // 30, end_offset=stream.tell())
            if rigid_pose(pose):
                raw = np.frombuffer(zlib.decompress(blob), '<u2')
                if raw.size != width * height:
                    raise ValueError('Original depth size differs from calibration')
                item['depth'] = raw.astype(np.float32).reshape(height, width) / np.float32(shift)
            yield item


def check_binding(ids, poses, K, rgb_bits, sensor_bits, frames, rejected, total, shape):
    h, w = shape
    if (ids.dtype != np.int64 or ids.ndim != 1 or len(ids) == 0 or
            not np.array_equal(ids, np.unique(ids)) or (ids < 0).any() or (ids >= total).any()):
        raise ValueError('Expected sorted unique nonempty original valid frame IDs')
    if (poses.dtype != np.float32 or poses.shape != (len(ids), 4, 4) or
            not all(rigid_pose(pose) for pose in poses) or
            K.dtype != np.float32 or K.shape != (3, 3) or not np.isfinite(K).all()):
        raise ValueError('Invalid frozen camera inputs')
    columns = (h * w + 7) // 8
    for bits in [rgb_bits, sensor_bits]:
        if bits.dtype != np.uint8 or bits.shape != (len(ids), columns):
            raise ValueError('Every valid frame must have one complete packed mask row')
    if len(frames) != len(ids) or [int(item['index']) for item in frames] != ids.tolist():
        raise ValueError('Original valid frames differ from the saved camera/mask rows')
    rejected_ids = [int(item['index']) for item in rejected]
    if (len(rejected_ids) != len(set(rejected_ids)) or
            sorted(ids.tolist() + rejected_ids) != list(range(total))):
        raise ValueError('Accepted plus explicitly rejected IDs must cover every original record exactly once')


def mask_row(bits, index, shape):
    return np.unpackbits(bits[index], bitorder='little', count=int(np.prod(shape))).reshape(shape).astype(bool)


def accumulate_visibility(points, keep, K, pose, depth, valid, *, first_surface):
    """Union is monotone: already-seen points need no later projection."""
    from accuracy_geometry import visibility, _ray_support
    ids = np.flatnonzero(~keep)
    if not len(ids):
        return
    if first_surface:
        keep[ids] |= visibility(points[ids], K, pose, depth, valid,
                                tolerance=VISIBILITY_TOLERANCE)
    else:
        supported, _, _ = _ray_support(points[ids], K, pose, depth, valid)
        keep[ids[supported]] = True  # No depth-agreement filtering of incorrect predicted surfaces.


def surface_report(gt_all, pred_all, gt_keep, pred_keep, output):
    from scipy.spatial import cKDTree
    gt, pred = gt_all[gt_keep], pred_all[pred_keep]
    p_to_g = cKDTree(gt).query(pred, workers=4)[0] if len(gt) and len(pred) else np.full(len(pred), np.inf)
    g_to_p = cKDTree(pred).query(gt, workers=4)[0] if len(gt) and len(pred) else np.full(len(gt), np.inf)
    thresholds = {}
    for threshold in [.05, .1]:
        p = float((p_to_g <= threshold).mean()) if len(pred) else 0.
        r = float((g_to_p <= threshold).mean()) if len(gt) else None
        thresholds[str(threshold)] = {'precision': p if len(gt) else None, 'recall': r,
            'f1': (2*p*r/(p+r) if p+r else 0.) if r is not None else None}
    distances = {}
    for name, values in [('prediction_to_gt', p_to_g), ('gt_to_prediction', g_to_p)]:
        distances[name] = {'mean_m': float(values.mean()) if len(values) and np.isfinite(values).all() else None,
            'median_m': float(np.median(values)) if len(values) and np.isfinite(values).all() else None,
            'p95_m': float(np.quantile(values, .95)) if len(values) and np.isfinite(values).all() else None}
    np.savez_compressed(output/'surface_samples.npz', gt_points=gt, prediction_points=pred,
        all_gt_samples=gt_all, all_prediction_samples=pred_all, gt_visible=gt_keep,
        prediction_supported=pred_keep, prediction_to_gt_distance=p_to_g, gt_to_prediction_distance=g_to_p)
    return {'sample_count_per_mesh': SAMPLES, 'seed': SEED, 'visible_gt_samples': len(gt),
        'supported_prediction_samples': len(pred), 'thresholds_m': thresholds, **distances,
        'scope': 'Area-uniform sampled point-cloud distances; first-surface-visible GT; prediction limited by fixed valid reference rays, never depth agreement',
        'empty_prediction_policy': 'With valid reference and no prediction, precision/recall/F1=0; no valid reference is undefined'}


def instance_report(run, truth, scene, xyz, labels, visible, mapping_report, output):
    from evaluate_map_instances import (NYU40_IDS, INSTANCE_IDS, labels_from_segments,
        catalog_classes, query_ids, counts_and_scores)
    import csv
    output.mkdir()
    segmentation = read(truth/(scene+'_vh_clean_2.0.010000.segs.json'))
    aggregation = read(truth/(scene+'.aggregation.json'))
    raw_to_nyu = {}
    with (truth/'scannetv2-labels.combined.tsv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            raw_to_nyu[row['raw_category']] = int(row['nyu40id'])
    assignment = {}
    gt_full, gt_class, gt_raw = labels_from_segments(np.asarray(segmentation['segIndices'], np.int64),
        aggregation['segGroups'], raw_to_nyu, labels, diagnostics=assignment)
    indices = np.flatnonzero(visible & np.isin(labels, NYU40_IDS))
    class_map = {int(c['dataset_label']): int(c['benchmark_id']) for c in mapping_report['irsa']['classes']}
    if [class_map.get(i) for i in range(1, 21)] != NYU40_IDS.tolist():
        raise ValueError('IRSA class table differs from fixed ScanNet20')
    with np.load(run/'instances_final.npz', allow_pickle=False) as data:
        keys, ids = data['voxel_indices'], data['instance_id']
        predicted, query = query_ids(keys, ids, xyz[indices])
        catalog = json.loads(str(data['catalog_json'].item()))
        pred_class, catalog_records = catalog_classes(catalog, np.unique(ids[ids > 0]), class_map)
    gt = gt_full[indices]
    scores, contingency = counts_and_scores(gt, predicted, gt_class, pred_class)
    np.savez_compressed(output/'instance_vertices.npz', gt_vertex_indices=indices, vertices=xyz[indices],
        voxel_indices=query, gt_nyu40=labels[indices], gt_instance_id=gt, predicted_instance_id=predicted)
    np.savez_compressed(output/'instance_contingency.npz', **contingency)
    (output/'gt_instance_assignment.json').write_text(json.dumps(assignment, indent=2)+'\n')
    result = {'scores': scores, 'predicted_catalog_classes': catalog_records, 'gt_assignment': assignment,
        'class_ids': INSTANCE_IDS.tolist(), 'protocol': {'domain': 'Same all-valid-frame GT-visible RGB-valid ScanNet20 reference vertices as 3D semantics',
        'gt_objects': '18 object classes, at least1 visible vertex; walls/floor remain in predicted-mask denominator',
        'matching': 'Class-correct strict visible-vertex IoU>0.5, naturally one-to-one for disjoint masks',
        'scope_limit': 'Predicted instances absent from all evaluated GT vertices are outside this vertex diagnostic, not counted as instance FP; not official ScanNet AP or temporal identity accuracy'}}
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def evaluate(run, truth, output, scene, open3d_python=None, threads=8):
    from plyfile import PlyData
    import trimesh
    from accuracy_geometry import load_mesh, render_depth
    from accuracy_geometry_voxel import ObservedVoxelReference
    from accuracy_semantics import semantic_3d
    from occupancy_snapshot import read_occupancy_snapshot
    from rgbd_frame import register_rgb_to_depth

    started = time.perf_counter()
    report, command = read(run/'result.json'), read(run/'command.json')
    if (not report['passed'] or command['exit_code'] != 0 or not report['instance_fusion_enabled'] or
            report['worker_shutdown'] != {'exit_code': 0, 'forced_termination': False}):
        raise ValueError('Require successful complete instance-enabled replay and normal worker shutdown')
    metadata = report['input']; total = int(report.get('original_records_requested', metadata['frames']))
    if report.get('full_sequence') != (total == int(metadata['frames'])):
        raise ValueError('Full-sequence scope flag disagrees with requested/header record counts')
    source = Path(metadata['path']).resolve()
    if not source.is_relative_to(ROOT/'data') or not source.name.startswith(scene):
        raise ValueError('Source must belong to this personal project and requested room')
    if sha(source) != report['input_sha256']:
        raise ValueError('Original sensor stream changed after mapping')
    for name, expected in report['output_hashes'].items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or sha(run/name) != expected:
            raise ValueError('Frozen mapping output changed: '+name)
    for name, expected in report['source_hashes'].items():
        if sha(run/'runtime_sources'/name) != expected:
            raise ValueError('Frozen mapping source changed: '+name)
    for model in report['model_files'].values():
        if isinstance(model, dict) and 'path' in model and 'sha256' in model and sha(model['path']) != model['sha256']:
            raise ValueError('Frozen model changed: '+str(model['path']))
    with np.load(run/'camera_inputs.npz', allow_pickle=False) as data:
        ids, poses, K = data['frame_ids'], data['poses'], data['K']
        if str(data['bitorder'].item()) != 'little' or data['depth_wh'].tolist() != metadata['depth_wh']:
            raise ValueError('Mask packing/calibration dimensions differ')
    h, w = metadata['depth_wh'][::-1]
    rgb_bits = np.load(run/'rgb_valid_bits.npy', mmap_mode='r', allow_pickle=False)
    sensor_bits = np.load(run/'sensor_valid_bits.npy', mmap_mode='r', allow_pickle=False)
    frames, rejected = read(run/'frames.json'), read(run/'rejected_frames.json')
    check_binding(ids, poses, K, rgb_bits, sensor_bits, frames, rejected, total, (h, w))
    if report['frames'] != len(ids):
        raise ValueError('Mapper count differs from complete valid input list')
    rejected_by_id = {int(item['index']): item for item in rejected}
    mesh_path = truth/(scene+'_vh_clean_2.labels.ply')
    color_mesh_path = truth/(scene+'_vh_clean_2.ply')
    mesh = load_mesh(mesh_path)
    color_mesh = load_mesh(color_mesh_path)
    if (not np.array_equal(mesh.vertices, color_mesh.vertices) or
            not np.array_equal(mesh.faces, color_mesh.faces)):
        raise ValueError('Original colored and annotation reference meshes must have identical ordered vertices and faces')
    del color_mesh
    labels = np.asarray(PlyData.read(mesh_path)['vertex']['label'], np.int64)
    if len(labels) != len(mesh.vertices):
        raise ValueError('Official labels and reference vertices differ')
    final_mesh = Path(report.get('final_mesh', run/'final_surface.ply'))
    if not final_mesh.is_absolute():
        final_mesh = run/final_mesh
    if not final_mesh.resolve().is_relative_to(run.resolve()):
        raise ValueError('Final predicted mesh must stay inside its mapping run')
    pred_mesh = trimesh.load_mesh(str(final_mesh), process=False)
    if not isinstance(pred_mesh, trimesh.Trimesh) or not np.isfinite(pred_mesh.vertices).all():
        raise ValueError('Expected a finite predicted triangular mesh')
    gt_all, _ = trimesh.sample.sample_surface(mesh, SAMPLES, seed=SEED)
    pred_all = (trimesh.sample.sample_surface(pred_mesh, SAMPLES, seed=SEED)[0]
                if len(pred_mesh.faces) else np.empty((0, 3), np.float64))
    gt_keep, pred_keep = np.zeros(len(gt_all), bool), np.zeros(len(pred_all), bool)
    semantic_visible = np.zeros(len(mesh.vertices), bool)
    reference = ObservedVoxelReference(mesh, output/'voxel_reference', poses=poses,
        voxel_size=.05, max_depth=MAX_DEPTH, open3d_python=open3d_python, threads=threads)
    inputs = [source, mesh_path, color_mesh_path, truth/(scene+'_vh_clean_2.0.010000.segs.json'),
        truth/(scene+'.aggregation.json'), truth/'scannetv2-labels.combined.tsv', final_mesh,
        run/'fused_final.npz', run/'instances_final.npz', run/'occupancy.blox', run/'tsdf.blox',
        run/'result.json', run/'command.json', run/'frames.json', run/'rejected_frames.json',
        run/'camera_inputs.npz', run/'rgb_valid_bits.npy', run/'sensor_valid_bits.npy']
    hashes = {str(path): sha(path) for path in inputs}
    runtime = output/'runtime_sources'; runtime.mkdir()
    names = ['evaluate_ten_room.py', 'accuracy_geometry_voxel.py', 'accuracy_geometry_voxel_dda.cpp', 'accuracy_geometry.py',
        'accuracy_semantics.py', 'evaluate_map_instances.py', 'occupancy_snapshot.py',
        'verify_local_tsdf_adaptation.py', 'rgbd_frame.py']
    for name in names:
        shutil.copy2(Path(__file__).with_name(name), runtime/name)
    kc = np.asarray(metadata['intrinsic_color_raw'], np.float32)[:3, :3].copy(); kc[:2, 2] += .5
    transform = (np.linalg.inv(np.asarray(metadata['extrinsic_color'], np.float32)) @
                 np.asarray(metadata['extrinsic_depth'], np.float32))
    blank_rgb = np.zeros((*metadata['color_wh'][::-1], 3), np.uint8)
    diagnostic_ids = set(ids[np.rint(np.linspace(0, len(ids)-1, min(30, len(ids)))).astype(int)].tolist())
    diagnostics, depth_samples, reference_samples, sample_ids = [], [], [], []
    used = 0
    for item in independent_frames(source, metadata, limit=total):
        index = item['index']
        if not rigid_pose(item['pose']):
            if index not in rejected_by_id:
                raise ValueError('Mapper accepted independently invalid official pose: '+str(index))
            continue
        if index in rejected_by_id:
            raise ValueError('Mapper rejected an independently valid official pose: '+str(index))
        if used >= len(ids) or ids[used] != index:
            raise ValueError('Raw valid original IDs differ from frozen input rows')
        np.testing.assert_array_equal(item['pose'], poses[used])
        np.testing.assert_array_equal(item['K'], K)
        saved = frames[used]
        np.testing.assert_array_equal(item['pose'], np.asarray(saved['camera_to_world'], np.float32))
        for field, raw_field in [('raw_color_timestamp_us', 'tc'), ('raw_depth_timestamp_us', 'td'),
                                 ('timestamp_ns', 'timestamp_ns'), ('end_offset', 'end_offset')]:
            if int(saved[field]) != int(item[raw_field]):
                raise ValueError('Original frame metadata changed: '+str(index)+' '+field)
        valid, rgb_valid = mask_row(sensor_bits, used, (h, w)), mask_row(rgb_bits, used, (h, w))
        np.testing.assert_array_equal(valid, item['depth'] > 0)
        _, independent_rgb_valid = register_rgb_to_depth(blank_rgb, item['depth'], K, kc, transform)
        np.testing.assert_array_equal(rgb_valid, independent_rgb_valid)
        reference_depth = render_depth(mesh, K, item['pose'], h, w)
        reference.add_view(K, item['pose'], reference_depth, valid, index)
        accumulate_visibility(mesh.vertices, semantic_visible, K, item['pose'], reference_depth,
                              valid & rgb_valid, first_surface=True)
        accumulate_visibility(gt_all, gt_keep, K, item['pose'], reference_depth, valid, first_surface=True)
        accumulate_visibility(pred_all, pred_keep, K, item['pose'], reference_depth, valid, first_surface=False)
        if index in diagnostic_ids:
            compared = np.isfinite(reference_depth) & (item['depth'] > 0)
            delta = np.abs(reference_depth[compared]-item['depth'][compared])
            diagnostics.append({'frame_id': index, 'compared_pixels': int(compared.sum()),
                'median_abs_depth_difference_m': float(np.median(delta)) if len(delta) else None,
                'p95_abs_depth_difference_m': float(np.quantile(delta, .95)) if len(delta) else None})
            depth_samples.append(item['depth'].copy()); reference_samples.append(reference_depth.copy()); sample_ids.append(index)
        used += 1
        if used % 100 == 0 or used == len(ids):
            print(json.dumps({'reference_views': used, 'of': len(ids), 'original_id': index,
                'visible_semantic_vertices': int(semantic_visible.sum()),
                'visible_surface_samples': int(gt_keep.sum())}), flush=True)
    if used != len(ids):
        raise ValueError('Independent source scan did not visit every frozen valid frame')
    np.savez_compressed(output/'reference_depth_samples.npz', frame_ids=np.asarray(sample_ids, np.int64),
        measured_depth=np.stack(depth_samples), reference_depth=np.stack(reference_samples), K=K,
        camera_inputs_sha256=np.asarray(hashes[str(run/'camera_inputs.npz')]))
    (output/'gt_depth_alignment_diagnostic.json').write_text(json.dumps(diagnostics, indent=2)+'\n')
    medians = [d['median_abs_depth_difference_m'] for d in diagnostics if d['median_abs_depth_difference_m'] is not None]
    if not medians or float(np.median(medians)) > .5:
        raise RuntimeError('Gross GT/input alignment exceeds fixed0.5m diagnostic guard; investigate without tuning scores')
    centers, scores, occupancy_counts = read_occupancy_snapshot(run/'occupancy.blox')
    if not np.isclose(occupancy_counts['voxel_size_m'], .05):
        raise ValueError('Native occupancy resolution differs from fixed5cm reference')
    keys = np.rint(centers/.05-.5).astype(np.int64)
    occupancy = reference.evaluate(keys, scores)
    semantic = semantic_3d(mesh.vertices, labels, semantic_visible, run/'fused_final.npz', output)
    np.savez_compressed(output/'visibility_reference.npz', semantic_visible=semantic_visible,
        semantic_frame_ids=ids, camera_inputs_sha256=np.asarray(hashes[str(run/'camera_inputs.npz')]),
        sensor_valid_sha256=np.asarray(hashes[str(run/'sensor_valid_bits.npy')]),
        rgb_valid_sha256=np.asarray(hashes[str(run/'rgb_valid_bits.npy')]))
    instances = instance_report(run, truth, scene, mesh.vertices, labels, semantic_visible,
                                report, output/'instances')
    surface = surface_report(gt_all, pred_all, gt_keep, pred_keep, output)
    if hashes != {name: sha(name) for name in hashes}:
        raise RuntimeError('Read-only source/GT/predictions changed during evaluation')
    result = {'passed': True, 'scene': scene, 'run': str(run), 'truth': str(truth),
        'frames': used, 'original_records': total, 'source_records': int(metadata['frames']),
        'full_sequence': total == int(metadata['frames']), 'rejected_frame_count': len(rejected),
        'semantic_frame_ids': ids.tolist(), 'occupancy': occupancy, 'surface_geometry': surface,
        'semantic_3d': semantic, 'instances': instances, 'original_occupancy_counts': occupancy_counts,
        'reference_mesh': {'path': str(mesh_path), 'original_color_mesh': str(color_mesh_path),
            'vertices': len(mesh.vertices), 'faces': len(mesh.faces),
            'ordered_vertices_identical': True, 'ordered_faces_identical': True,
            'geometry_check': 'Exact coordinate and face-index equality before reference generation; both files hashed before and after scoring'},
        'geometry_configuration': {'voxel_size_m': .05, 'origin': [0., 0., 0.], 'max_depth_m': MAX_DEPTH,
            'visibility_tolerance_m': VISIBILITY_TOLERANCE, 'surface_samples_per_mesh': SAMPLES, 'seed': SEED},
        'input_file_hashes_before': hashes, 'input_file_hashes_after': {name: sha(name) for name in hashes},
        'source_hashes': {name: sha(runtime/name) for name in names},
        'mapping_configuration': {name: report.get(name) for name in ['runtime_mode', 'local_adaptation_enabled',
            'local_adaptation_config', 'instance_fusion_enabled', 'instance_shape_source', 'instance_config',
            'policy_config', 'pose_error_m', 'angular_error_rad', 'native_feature_pool_reuse']},
        'mapping_timing': report.get('timing'), 'model_files': report.get('model_files'),
        'mapping_source_revisions': report.get('source_revisions'),
        'wall_seconds_with_render_and_scoring': time.perf_counter()-started,
        'protocol': 'All requested original valid source records and fixed official poses; independent raw calibration/depth/mask checks.5cm triangle-intersection occupancy with first-hit free rays, no thickness inflation; GT-unknown excluded, missing prediction is FN. Surface F1 at5/10cm uses original area samples and fixed seed.3D semantics and class-aware strictIoU>0.5 instance F1 retain all-view visible-reference-vertex definitions; no covered-only denominator filtering, no ICP or per-room tuning.',
        'scope': ('Full-sequence' if total == int(metadata['frames']) else 'Explicit bounded-prefix smoke-test')+
            ' known-pose RGB-D mapping diagnostic, not SLAM pose accuracy, Go2 simulation, official volumetric GT, or official ScanNet instance AP'}
    result['output_hashes'] = {str(path.relative_to(output)): sha(path) for path in output.rglob('*')
        if path.is_file() and path not in {output/'command.json', output/'result.json'}}
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'passed': True, 'scene': scene, 'frames': used, 'occupancy_iou': occupancy['iou'],
        'surface_f1_5cm': surface['thresholds_m']['0.05']['f1'],
        'surface_f1_10cm': surface['thresholds_m']['0.1']['f1'],
        'semantic_3d_miou': semantic['all_visible']['miou'],
        'instance_f1': instances['scores']['class_aware_at_iou_05']['f1']}), flush=True)


def check():
    ids = np.array([0, 2], np.int64)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0)
    K = np.eye(3, dtype=np.float32)
    masks = np.array([[0b00001101], [0b00000110]], np.uint8)
    frames, rejected = [{'index': 0}, {'index': 2}], [{'index': 1, 'reason': 'non-finite pose'}]
    check_binding(ids, poses, K, masks, masks, frames, rejected, 3, (2, 2))
    np.testing.assert_array_equal(mask_row(masks, 0, (2, 2)), [[True, False], [True, True]])
    bad = poses[0].copy(); bad[0, 0] = 2
    assert not rigid_pose(bad)
    for wrong_ids, wrong_frames, wrong_rejected in [
        (ids[::-1], frames, rejected), (ids, frames, []),
        (ids, frames, rejected+[rejected[0]]), (ids, frames[::-1], rejected)]:
        try:
            check_binding(wrong_ids, poses, K, masks, masks, wrong_frames, wrong_rejected, 3, (2, 2))
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid or incomplete source/mask binding was accepted')
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix='.ten-room-score-check-') as directory:
        directory = Path(directory)
        path = directory/'source.sens'
        matrix = np.eye(4, dtype=np.float32)
        matrices = [matrix.copy() for _ in range(4)]
        metadata = {'color_wh': [2, 2], 'depth_wh': [2, 2], 'frames': 3, 'depth_shift': 1000.,
            **{name: value.tolist() for name, value in zip(['intrinsic_color_raw', 'extrinsic_color',
                 'intrinsic_depth_raw', 'extrinsic_depth'], matrices)}}
        missing = matrix.copy(); missing[0, 0] = np.nan
        nonrigid = matrix.copy(); nonrigid[0, 0] = 2.
        blob = zlib.compress(np.array([[0, 1000], [2000, 3000]], dtype='<u2').tobytes())
        with path.open('wb') as stream:
            stream.write(struct.pack('<IQ', 4, 1)); stream.write(b'x')
            for value in matrices:
                stream.write(struct.pack('<16f', *value.ravel()))
            stream.write(struct.pack('<iiIIIIfQ', 2, 1, 2, 2, 2, 2, 1000., 3))
            for index, value in enumerate([matrix, missing, nonrigid]):
                stream.write(struct.pack('<16fQQQQ', *value.ravel(), index, index+10, 1, len(blob)))
                stream.write(b'x'); stream.write(blob)
        records = list(independent_frames(path, metadata))
        assert [item['index'] for item in records] == [0, 1, 2]
        np.testing.assert_array_equal(records[0]['depth'], [[0., 1.], [2., 3.]])
        assert all('depth' not in item for item in records[1:])
        assert records[-1]['end_offset'] == path.stat().st_size
        assert len(list(independent_frames(path, metadata, limit=1))) == 1
        gt = np.array([[0., 0., 0.], [1., 0., 0.]])
        predicted = np.array([[0., 0., 0.], [1.07, 0., 0.]])
        keep = np.ones(2, bool)
        surface = surface_report(gt, predicted, keep, keep, directory)
        assert surface['thresholds_m']['0.05']['f1'] == .5
        assert surface['thresholds_m']['0.1']['f1'] == 1.
        empty = surface_report(gt, np.empty((0, 3)), keep, np.zeros(0, bool), directory)
        assert empty['thresholds_m']['0.05']['f1'] == 0.
    print('TEN_ROOM_EVALUATION_PROTOCOL_CHECK_OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--truth', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--scene')
    parser.add_argument('--open3d-python', type=Path)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        check(); raise SystemExit(0)
    if any(item is None for item in [args.run, args.truth, args.output, args.scene]):
        parser.error('--run --truth --output --scene are required')
    if not re.fullmatch(r'scene\d{4}_\d{2}', args.scene) or args.threads < 1:
        parser.error('Use a valid scene ID and positive thread count')
    if (Path.cwd().resolve() != ROOT or not args.run.resolve().is_relative_to(ROOT/'runs') or
            not args.output.resolve().is_relative_to(ROOT/'runs') or not args.truth.resolve().is_relative_to(ROOT/'data')):
        parser.error('Use the authorized personal project and run/data paths')
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    command = {'argv': sys.argv, 'started_utc': datetime.now(timezone.utc).isoformat(), 'output': str(output),
        'rollback': 'New evaluation directory only; original inputs, mapping runs, algorithms and environments unchanged'}
    print('RUN_DIR='+str(output), flush=True)
    try:
        evaluate(args.run.resolve(), args.truth.resolve(), output, args.scene,
                 open3d_python=args.open3d_python, threads=args.threads)
        command['exit_code'] = 0
    except BaseException:
        command['exit_code'] = 1; (output/'error.txt').write_text(traceback.format_exc()); raise
    finally:
        command['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (output/'command.json').write_text(json.dumps(command, indent=2)+'\n')
        with (ROOT/'manifests/commands.jsonl').open('a') as stream:
            stream.write(json.dumps(command)+'\n')
