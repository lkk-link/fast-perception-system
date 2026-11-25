"""CPU geometry evaluation against visible mesh-derived reference, not solid-room GT."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np
from scipy.spatial import cKDTree
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

VOXEL = .05
HALF_WIDTH = .1
MAX_DEPTH = 7.
MAX_CANDIDATES = 10_000_000
CHUNK = 131_072


def load_mesh(path):
    mesh = trimesh.load_mesh(str(path), process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.vertices) or not len(mesh.faces):
        raise ValueError('Expected a nonempty triangle mesh')
    if not np.isfinite(mesh.vertices).all() or np.asarray(mesh.faces).shape[1] != 3:
        raise ValueError('Mesh must contain finite vertices and triangular faces')
    return mesh


def _camera_inputs(K, pose):
    K, pose = np.asarray(K, np.float64), np.asarray(pose, np.float64)
    if K.shape != (3, 3) or pose.shape != (4, 4) or not np.isfinite(K).all() or not np.isfinite(pose).all():
        raise ValueError('Expected finite 3x3 intrinsics and 4x4 camera-to-world pose')
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError('Invalid intrinsics or camera pose')
    return K, pose


def render_depth(mesh, K, pose, h=480, w=640):
    """Render first-hit optical z; an Embree face ID is intersected analytically."""
    K, pose = _camera_inputs(K, pose)
    rows, cols = np.indices((h, w), dtype=np.float64)
    local = np.column_stack(((cols.ravel()+.5-K[0, 2])/K[0, 0],
                             (rows.ravel()+.5-K[1, 2])/K[1, 1], np.ones(h*w)))
    directions = np.ascontiguousarray(local @ pose[:3, :3].T)
    origins = np.broadcast_to(pose[:3, 3], directions.shape).copy()
    # trimesh caches mesh.ray, so all frames reuse the same Embree acceleration structure.
    intersector = mesh.ray
    if not isinstance(intersector, RayMeshIntersector):
        raise RuntimeError('Embree acceleration is required for this CPU renderer')
    faces = intersector.intersects_first(origins, directions)
    hit = faces >= 0
    depth = np.full(h*w, np.inf, np.float64)
    normals = mesh.face_normals[faces[hit]]
    centers = mesh.triangles_center[faces[hit]]
    numerator = ((centers-pose[:3, 3])*normals).sum(1)
    denominator = (directions[hit]*normals).sum(1)
    z = np.divide(numerator, denominator, out=np.full(len(numerator), np.inf),
                  where=np.abs(denominator) > 1e-12)
    z[(z <= 0) | ~np.isfinite(z)] = np.inf
    depth[hit] = z
    return depth.reshape(h, w).astype(np.float32)


def _pixels(points, K, pose, h, w):
    camera = (np.asarray(points, np.float64)-pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    usable = (z > 0) & (z <= MAX_DEPTH)
    uv = np.zeros((len(points), 2), np.float64)
    uv[usable] = camera[usable, :2]/z[usable, None]*[K[0, 0], K[1, 1]] + K[:2, 2]
    xy = np.floor(uv).astype(np.int64)
    usable &= (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    return z, xy, usable


def _ray_support(points, K, pose, depth, valid_sensor):
    z, xy, usable = _pixels(points, K, pose, *depth.shape)
    indices = np.flatnonzero(usable)
    x, y = xy[indices].T
    valid = valid_sensor[y, x] & np.isfinite(depth[y, x]) & (depth[y, x] > 0)
    indices = indices[valid]
    x, y = xy[indices].T
    return indices, z[indices], depth[y, x]


def visibility(points, K, pose, depth, valid_sensor, tolerance=.025):
    """GT surface visibility only; never inspect any prediction value."""
    points = np.asarray(points)
    K, pose = _camera_inputs(K, pose)
    depth, valid_sensor = np.asarray(depth), np.asarray(valid_sensor)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Expected finite Nx3 points')
    if depth.ndim != 2 or valid_sensor.shape != depth.shape or valid_sensor.dtype != bool:
        raise ValueError('Depth and boolean sensor mask must share an HxW grid')
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Visibility tolerance must be finite and nonnegative')
    index, z, d = _ray_support(points, K, pose, depth, valid_sensor)
    visible = np.zeros(len(points), bool)
    visible[index] = np.abs(z-d) <= tolerance
    return visible


def _views(K, poses, depths, valid_sensor):
    poses, depths, valid_sensor = np.asarray(poses), np.asarray(depths), np.asarray(valid_sensor)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not len(poses):
        raise ValueError('Expected at least one 4x4 camera pose')
    if depths.ndim != 3 or len(depths) != len(poses) or valid_sensor.shape != depths.shape or valid_sensor.dtype != bool:
        raise ValueError('Expected matching frame/depth/mask arrays')
    for pose in poses:
        _camera_inputs(K, pose)
    return np.asarray(K, np.float64), poses.astype(np.float64), depths, valid_sensor


def _ratio(numerator, denominator):
    return float(numerator/denominator) if denominator else None


def evaluate_occupancy(keys, scores, gt_vertices, K, poses, depths, sensor_valid, output):
    """Occupancy-band IoU on an independent, conservatively observed GT domain."""
    keys, scores, gt_vertices = np.asarray(keys), np.asarray(scores), np.asarray(gt_vertices)
    if keys.ndim != 2 or keys.shape[1] != 3 or keys.dtype != np.int64 or scores.shape != (len(keys),):
        raise ValueError('Expected Nx3 int64 prediction keys and N scores')
    if not np.isfinite(scores).all() or len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError('Prediction keys must be unique and scores finite')
    if gt_vertices.ndim != 2 or gt_vertices.shape[1] != 3 or not len(gt_vertices) or not np.isfinite(gt_vertices).all():
        raise ValueError('Expected finite GT mesh vertices')
    K, poses, depths, sensor_valid = _views(K, poses, depths, sensor_valid)
    bounds_points = np.vstack([gt_vertices, poses[:, :3, 3], (keys[scores != 0]+.5)*VOXEL])
    low = np.floor((bounds_points.min(0)-.2)/VOXEL).astype(np.int64)
    high = np.ceil((bounds_points.max(0)+.2)/VOXEL).astype(np.int64)
    shape = high-low+1
    count = int(shape[0])*int(shape[1])*int(shape[2])
    if count > MAX_CANDIDATES:
        raise RuntimeError(f'Candidate grid has {count} voxels, exceeds fixed {MAX_CANDIDATES} cap; no region was truncated')
    yz = int(shape[1])*int(shape[2])
    in_box = ((keys >= low) & (keys <= high)).all(1)
    assert not ((scores != 0) & ~in_box).any()
    lookup_keys, lookup_scores = keys[in_box], scores[in_box]
    prediction_flat = (lookup_keys[:, 0]-low[0])*yz + (lookup_keys[:, 1]-low[1])*shape[2] + lookup_keys[:, 2]-low[2]
    order = np.argsort(prediction_flat)
    prediction_flat, sorted_scores = prediction_flat[order], lookup_scores[order]
    kept_keys, kept_gt, kept_pred = [], [], []
    confusion = np.zeros((2, 3), np.int64)  # GT free/occupied; pred unknown/free/occupied
    # ponytail: bounded dense candidates + chunks; larger regions need sparse frustum traversal.
    for start in range(0, count, CHUNK):
        flat = np.arange(start, min(start+CHUNK, count), dtype=np.int64)
        chunk_keys = np.column_stack([flat//yz, (flat//shape[2]) % shape[1], flat % shape[2]])+low
        points = (chunk_keys+.5)*VOXEL
        occupied, free = np.zeros(len(flat), bool), np.zeros(len(flat), bool)
        for pose, depth, sensor in zip(poses, depths, sensor_valid):
            index, z, d = _ray_support(points, K, pose, depth, sensor)
            occupied[index] |= (z > d-HALF_WIDTH) & (z <= d+HALF_WIDTH)
            free[index] |= z <= d-HALF_WIDTH
        known = occupied | free
        gt = occupied[known]
        pred = np.full(int(known.sum()), -1, np.int8)
        if len(prediction_flat):
            position = np.searchsorted(prediction_flat, flat[known])
            present = position < len(prediction_flat)
            present[present] &= prediction_flat[position[present]] == flat[known][present]
            values = sorted_scores[position[present]]
            pred[present] = np.where(values > 0, 1, np.where(values < 0, 0, -1))
        np.add.at(confusion, (gt.astype(np.int64), pred.astype(np.int64)+1), 1)
        kept_keys.append(chunk_keys[known]); kept_gt.append(gt); kept_pred.append(pred)
        if start == 0 or start+CHUNK >= count or (start//CHUNK+1) % 8 == 0:
            print(json.dumps({'occupancy_candidates_done': min(start+CHUNK, count),
                              'total': count, 'known_so_far': int(confusion.sum())}), flush=True)
    known_keys, gt, pred = np.concatenate(kept_keys), np.concatenate(kept_gt), np.concatenate(kept_pred)
    if not len(known_keys) or not gt.any():
        raise RuntimeError('No GT-known occupied reference voxels were found')
    tp, fp = int(confusion[1, 2]), int(confusion[0, 2])
    fn = int(confusion[1, :2].sum())
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    file = output / 'occupancy_reference.npz'
    if file.exists(): raise FileExistsError(file)
    np.savez_compressed(file, voxel_indices=known_keys, gt_occupied=gt, pred_state=pred,
                        voxel_size_m=VOXEL, candidate_low_key=low, candidate_high_key=high)
    return {'iou': _ratio(tp, tp+fp+fn), 'precision': _ratio(tp, tp+fp), 'recall': _ratio(tp, tp+fn),
            'tp': tp, 'fp': fp, 'fn': fn, 'fn_unknown': int(confusion[1, 0]),
            'known_coverage': _ratio(int((pred >= 0).sum()), len(pred)),
            'occupied_coverage': _ratio(int(((pred >= 0) & gt).sum()), int(gt.sum())),
            'gt_known_voxels': len(gt), 'gt_occupied_voxels': int(gt.sum()), 'gt_free_voxels': int((~gt).sum()),
            'gt_unknown_candidate_voxels': count-len(gt),
            'prediction_occupied_unscored': int((scores > 0).sum())-tp-fp,
            'confusion_gt_free_occupied_by_pred_unknown_free_occupied': confusion.tolist(),
            'candidate_voxels': count, 'candidate_shape': shape.tolist(),
            'candidate_low_key': low.tolist(), 'candidate_high_key': high.tolist(), 'file': str(file),
            'reference': 'Mesh-derived first-hit optical-z bands, half-width0.1m; any occupied view wins; sensor-valid rays only, z<=7m; hidden/holes unknown',
            'scope': 'Custom observed-region occupancy reference, not official volumetric ScanNet GT; missing predicted GT-occupied voxels are FN'}


def surface_metrics(gt_mesh, pred_mesh, K, poses, depths, valid, output):
    K, poses, depths, valid = _views(K, poses, depths, valid)
    gt_all, _ = trimesh.sample.sample_surface(gt_mesh, 200_000, seed=0)
    pred_all, _ = trimesh.sample.sample_surface(pred_mesh, 200_000, seed=0)
    gt_keep, pred_keep = np.zeros(len(gt_all), bool), np.zeros(len(pred_all), bool)
    for pose, depth, sensor in zip(poses, depths, valid):
        gt_keep |= visibility(gt_all, K, pose, depth, sensor, tolerance=.025)
        index, _, _ = _ray_support(pred_all, K, pose, depth, sensor)
        pred_keep[index] = True  # Do not discard a wrong surface by depth agreement with GT.
    gt, pred = gt_all[gt_keep], pred_all[pred_keep]
    if not len(gt) or not len(pred):
        raise RuntimeError(f'Insufficient visible surface samples: GT={len(gt)}, prediction={len(pred)}')
    p_to_g = cKDTree(gt).query(pred, workers=4)[0]
    g_to_p = cKDTree(pred).query(gt, workers=4)[0]
    result = {'sample_count_per_mesh': 200_000, 'seed': 0,
              'visible_gt_samples': len(gt), 'supported_prediction_samples': len(pred), 'thresholds_m': {}}
    for threshold in [.05, .1]:
        precision, recall = float((p_to_g <= threshold).mean()), float((g_to_p <= threshold).mean())
        result['thresholds_m'][str(threshold)] = {'precision': precision, 'recall': recall,
                                                'f1': 2*precision*recall/(precision+recall) if precision+recall else 0.}
    for name, distance in [('prediction_to_gt', p_to_g), ('gt_to_prediction', g_to_p)]:
        result[name] = {'mean_m': float(distance.mean()), 'median_m': float(np.median(distance)),
                        'p95_m': float(np.percentile(distance, 95))}
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    file = output / 'surface_samples.npz'
    if file.exists(): raise FileExistsError(file)
    np.savez_compressed(file, gt_points=gt, prediction_points=pred,
                        prediction_to_gt_distance=p_to_g, gt_to_prediction_distance=g_to_p)
    result.update(file=str(file), scope='Area-uniform sampled point-cloud distances; visible GT only; prediction ray support does not reject depth errors')
    return result


def check(output):
    angle = .7
    pose = np.eye(4); pose[:3, :3] = [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
    pose[:3, 3] = [-3.07, 1.23, -4.06]
    local = np.array([[-2, -1.5, 2], [2, -1.5, 2], [2, 1.5, 2], [-2, 1.5, 2]])
    mesh = trimesh.Trimesh(local @ pose[:3, :3].T+pose[:3, 3], [[0, 1, 2], [0, 2, 3]], process=False)
    K = np.array([[64, 0, 32], [0, 64, 24], [0, 0, 1]], float)
    depth = render_depth(mesh, K, pose, 48, 64)
    np.testing.assert_allclose(depth, 2, rtol=0, atol=2e-6)
    sensor = np.ones(depth.shape, bool)
    probes = np.array([[0, 0, 2], [.1, .1, 2.02], [.1, .1, 2.03], [4, 0, 2], [0, 0, 8.]])
    world = probes @ pose[:3, :3].T+pose[:3, 3]
    np.testing.assert_array_equal(visibility(world, K, pose, depth, sensor), [True, True, False, False, False])
    _, xy, _ = _pixels(world[:1], K, pose, 48, 64)
    sensor[xy[0, 1], xy[0, 0]] = False
    assert not visibility(world[:1], K, pose, depth, sensor)[0]
    z, d = np.array([1.899, 1.9, 1.9001, 2.1, 2.1001]), np.float64(2)
    np.testing.assert_array_equal((z > d-HALF_WIDTH) & (z <= d+HALF_WIDTH), [False, False, True, True, False])
    np.testing.assert_array_equal(z <= d-HALF_WIDTH, [True, True, False, False, False])
    empty = evaluate_occupancy(np.empty((0, 3), np.int64), np.empty(0), mesh.vertices, K, pose[None],
                               depth[None], np.ones((1, 48, 64), bool), Path(output)/'empty')
    assert empty['iou'] == 0 and empty['known_coverage'] == 0 and empty['fn_unknown'] == empty['gt_occupied_voxels']
    with np.load(empty['file'], allow_pickle=False) as reference:
        keys, scores = reference['voxel_indices'], np.where(reference['gt_occupied'], 1., -1.)
    exact = evaluate_occupancy(keys, scores, mesh.vertices, K, pose[None], depth[None],
                               np.ones((1, 48, 64), bool), Path(output)/'exact')
    assert exact['iou'] == exact['precision'] == exact['recall'] == exact['known_coverage'] == 1
    return {'passed': True, 'render_optical_depth_max_error': float(np.abs(depth-2).max()),
            'rotated_translated_plane': True, 'visibility_mask_and_depth_limit': True,
            'native_band_boundaries': True, 'empty_prediction_unknown_fn': True,
            'exact_reference_query': True, 'negative_world_keys': bool((keys < 0).any()),
            'trimesh': trimesh.__version__, 'numpy': np.__version__, 'python': sys.version,
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.check: parser.error('Use --check or import evaluation functions')
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'passed': False, 'started_utc': datetime.now(timezone.utc).isoformat(), 'argv': sys.argv}
    try:
        report.update(check(args.output), exit_code=0)
    except Exception:
        report.update(error=traceback.format_exc(), exit_code=1)
        raise
    finally:
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, indent=2), flush=True)
