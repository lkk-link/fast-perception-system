"""Independent 5cm triangle/voxel reference and first-hit observed occupancy IoU.

Open3D performs triangle-box intersections once in its existing environment.
The tiny C++ helper traverses all valid pixel rays; no prediction controls GT.
"""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

VOXEL = .05
MAX_DEPTH = 7.
MAX_GRID_VOXELS = 200_000_000
from project_paths import ROOT

_VOXELIZE = r'''
import json, sys
from pathlib import Path
import numpy as np
import open3d as o3d
data = np.load(sys.argv[1], allow_pickle=False)
mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(data['vertices']),
                               o3d.utility.Vector3iVector(data['faces']))
voxel = float(data['voxel'])
low, high = data['low'], data['high']
grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
    mesh, voxel, low.astype(float)*voxel, (high.astype(float)+1)*voxel)
np.testing.assert_allclose(grid.origin, low*voxel, rtol=0, atol=1e-10)
keys = np.asarray([v.grid_index for v in grid.get_voxels()], np.int64).reshape(-1, 3)+low
keys = np.unique(keys, axis=0)
if not len(keys) or not ((keys >= low) & (keys <= high)).all():
    raise RuntimeError('Empty or out-of-bounds triangle voxelization')
np.save(sys.argv[2], keys, allow_pickle=False)
print(json.dumps({'open3d_version': o3d.__version__, 'numpy_version': np.__version__,
    'python': sys.version, 'surface_voxels': len(keys), 'origin': grid.origin.tolist(),
    'voxel_size': grid.voxel_size,
    'source': 'https://www.open3d.org/docs/release/tutorial/geometry/voxelization.html#from-triangle-mesh'}))
'''


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024**2), b''): h.update(chunk)
    return h.hexdigest()


def _ratio(numerator, denominator):
    return float(numerator/denominator) if denominator else None


def _validate_view(K, pose, depth, valid):
    K, pose = np.asarray(K, np.float64), np.asarray(pose, np.float64)
    depth, valid = np.asarray(depth), np.asarray(valid)
    if K.shape != (3, 3) or pose.shape != (4, 4) or not np.isfinite(K).all() or not np.isfinite(pose).all():
        raise ValueError('Expected finite 3x3 K and 4x4 camera-to-world pose')
    if (K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1], atol=1e-10)
            or not np.allclose(K[[0, 1], [1, 0]], 0, atol=1e-10)
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(pose[:3, :3].T@pose[:3, :3], np.eye(3), atol=1e-3)):
        raise ValueError('Unsupported intrinsics or invalid rigid pose')
    if depth.ndim != 2 or valid.shape != depth.shape or valid.dtype != bool:
        raise ValueError('Reference depth and boolean sensor validity must share HxW')
    return np.ascontiguousarray(K), np.ascontiguousarray(pose), depth, valid


class ObservedVoxelReference:
    def __init__(self, mesh, output, poses=None, voxel_size=VOXEL, max_depth=MAX_DEPTH,
                 open3d_python=None, threads=8):
        if voxel_size != VOXEL or not np.isfinite(max_depth) or max_depth <= 0:
            raise ValueError('Protocol requires 5cm voxels and positive fixed depth range')
        self.voxel, self.max_depth = float(voxel_size), float(max_depth)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.build = self.output/'occupancy_geometry_build'
        self.build.mkdir(exist_ok=False)
        self.threads = min(max(1, int(threads)), os.cpu_count() or 1)
        vertices, faces = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int32)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
                or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
                or not len(faces) or (faces < 0).any() or (faces >= len(vertices)).any()):
            raise ValueError('Expected a nonempty finite triangle mesh')
        bounds = [vertices]
        if poses is not None:
            poses = np.asarray(poses, np.float64)
            if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
                raise ValueError('Bounds require all valid camera poses, independent of predictions')
            bounds.append(poses[:, :3, 3])
        points = np.concatenate(bounds)
        # One-cell padding handles a triangle exactly on a grid boundary. It
        # changes candidate bounds only, never dilates triangle occupancy.
        self.low = np.floor(points.min(0)/self.voxel).astype(np.int64)-1
        self.high = np.floor(points.max(0)/self.voxel).astype(np.int64)+1
        self.shape = self.high-self.low+1
        count = int(np.prod(self.shape, dtype=np.int64))
        if count <= 0 or count > MAX_GRID_VOXELS:
            raise RuntimeError(f'Reference grid {count} exceeds fixed {MAX_GRID_VOXELS} cap; no truncation')
        self.evidence = np.zeros(count, np.uint8)
        self.surface = np.zeros(count, np.uint8)
        source = self.build/'triangles.npz'
        np.savez(source, vertices=vertices, faces=faces, low=self.low, high=self.high, voxel=self.voxel)
        surface_file = self.build/'triangle_surface_keys.npy'
        python = Path(open3d_python) if open3d_python else ROOT/'env-unified/bin/python'
        command = [str(python), '-c', _VOXELIZE, str(source), str(surface_file)]
        tick = time.perf_counter()
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        (self.build/'open3d.stdout.log').write_text(result.stdout)
        (self.build/'open3d.stderr.log').write_text(result.stderr)
        voxelize_record = {'argv': command, 'exit_code': result.returncode,
                          'seconds': time.perf_counter()-tick, 'input_sha256': _sha(source)}
        (self.build/'open3d-command.json').write_text(json.dumps(voxelize_record, indent=2)+'\n')
        result.check_returncode()
        self.open3d = json.loads(result.stdout.strip().splitlines()[-1])
        self.surface_keys = np.load(surface_file, allow_pickle=False)
        self.surface[self._flat(self.surface_keys)] = 1
        cpp = Path(__file__).with_name('accuracy_geometry_voxel_dda.cpp')
        local_cpp = self.build/cpp.name
        local_cpp.write_bytes(cpp.read_bytes())
        library = self.build/'accuracy_geometry_voxel_dda.so'
        command = ['g++', '-std=c++17', '-O3', '-fPIC', '-shared', '-fopenmp', str(local_cpp), '-o', str(library)]
        version = subprocess.check_output(['g++', '--version'], text=True)
        tick = time.perf_counter()
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        (self.build/'compiler.stdout.log').write_text(result.stdout)
        (self.build/'compiler.stderr.log').write_text(result.stderr)
        self.compiler = {'argv': command, 'version': version, 'exit_code': result.returncode,
                         'seconds': time.perf_counter()-tick, 'source_sha256': _sha(local_cpp)}
        (self.build/'compiler-command.json').write_text(json.dumps(self.compiler, indent=2)+'\n')
        result.check_returncode()
        self.compiler['library_sha256'] = _sha(library)
        self.library = ctypes.CDLL(str(library))
        array = np.ctypeslib.ndpointer
        self.library.observe.argtypes = [array(np.float64, flags='C_CONTIGUOUS'),
            array(np.uint8, flags='C_CONTIGUOUS'), ctypes.c_int, ctypes.c_int,
            array(np.float64, flags='C_CONTIGUOUS'), array(np.float64, flags='C_CONTIGUOUS'),
            array(np.int64, flags='C_CONTIGUOUS'), array(np.int64, flags='C_CONTIGUOUS'),
            array(np.uint8, flags='C_CONTIGUOUS'), array(np.uint8, flags='C_CONTIGUOUS'),
            ctypes.c_double, ctypes.c_double, ctypes.c_int, array(np.int64, flags='C_CONTIGUOUS')]
        self.library.observe.restype = None
        self.frames, self.counts = [], np.zeros(5, np.int64)

    def _flat(self, keys):
        keys = np.asarray(keys, np.int64)
        if not ((keys >= self.low) & (keys <= self.high)).all():
            raise ValueError('Keys exceed independently fixed reference bounds')
        return ((keys[:, 0]-self.low[0])*int(self.shape[1])*int(self.shape[2])
                +(keys[:, 1]-self.low[1])*int(self.shape[2])+keys[:, 2]-self.low[2])

    def add_view(self, K, pose, reference_depth, sensor_valid, frame_id):
        K, pose, depth, valid = _validate_view(K, pose, reference_depth, sensor_valid)
        frame_id = int(frame_id)
        if self.frames and frame_id <= self.frames[-1]['frame_id']:
            raise ValueError('Reference views must have strictly increasing original frame IDs')
        origin = np.floor(pose[:3, 3]/self.voxel).astype(np.int64)
        if not ((origin >= self.low) & (origin <= self.high)).all():
            raise ValueError('Camera lies outside fixed bounds; supply all valid poses at construction')
        counts = np.zeros(5, np.int64)
        tick = time.perf_counter()
        self.library.observe(np.ascontiguousarray(depth, dtype=np.float64),
            np.ascontiguousarray(valid, dtype=np.uint8), *depth.shape, K, pose,
            self.low, self.shape, self.surface, self.evidence, self.voxel, self.max_depth,
            self.threads, counts)
        record = {'frame_id': frame_id, 'accepted_hit_rays': int(counts[0]),
            'invalid_or_no_reference_hit_rays': int(counts[1]), 'hit_outside_bounds': int(counts[2]),
            'hit_not_in_triangle_surface_voxel': int(counts[3]), 'broken_traversals': int(counts[4]),
            'seconds': time.perf_counter()-tick}
        self.frames.append(record); self.counts += counts
        if counts[2] or counts[4]:
            raise RuntimeError('Reference ray left fixed bounds or failed DDA; no silent truncation')
        return record

    def evaluate(self, keys, scores, output=None):
        keys, scores = np.asarray(keys), np.asarray(scores)
        if (keys.ndim != 2 or keys.shape[1] != 3 or keys.dtype != np.int64
                or scores.shape != (len(keys),) or not np.isfinite(scores).all()
                or len(np.unique(keys, axis=0)) != len(keys)):
            raise ValueError('Expected unique int64 voxel keys and aligned finite native log odds')
        if not self.frames: raise RuntimeError('Reference needs actual input views')
        output = Path(output) if output is not None else self.output
        output.mkdir(parents=True, exist_ok=True)
        file = output/'occupancy_reference.npz'
        if file.exists(): raise FileExistsError(file)
        flat = np.flatnonzero(self.evidence)
        yz = int(self.shape[1])*int(self.shape[2])
        gt_keys = np.column_stack([flat//yz, (flat//self.shape[2]) % self.shape[1], flat % self.shape[2]])+self.low
        gt = self.surface[flat].astype(bool)
        if not len(flat) or not gt.any(): raise RuntimeError('No observable occupied reference voxels')
        prediction = np.full(len(flat), -1, np.int8)
        inside = ((keys >= self.low) & (keys <= self.high)).all(1)
        pred_flat = self._flat(keys[inside])
        order = np.argsort(pred_flat)
        sorted_flat, sorted_scores = pred_flat[order], scores[inside][order]
        if len(sorted_flat):
            position = np.searchsorted(sorted_flat, flat)
            present = position < len(sorted_flat)
            present[present] &= sorted_flat[position[present]] == flat[present]
            values = sorted_scores[position[present]]
            prediction[present] = np.where(values > 0, 1, np.where(values < 0, 0, -1))
        confusion = np.bincount(gt.astype(np.int64)*3+prediction.astype(np.int64)+1,
                                minlength=6).reshape(2, 3)
        tp, fp, fn = int(confusion[1, 2]), int(confusion[0, 2]), int(confusion[1, :2].sum())
        protocol = {'voxel_size_m': self.voxel, 'world_grid_origin_m': [0., 0., 0.],
            'grid_index': 'floor(world_xyz/0.05), cells half-open [i*s,(i+1)*s)',
            'candidate_bounds': 'Reference mesh and all provided camera origins, one-cell bounds-only padding; independent of predictions',
            'surface_occupancy': 'Open3D triangle-box intersections, not vertices/bounding boxes; no dilation or signed-distance band',
            'surface_boundary_convention': 'Surface keys follow the recorded installed Open3D triangle-AABB factory boundary convention; ray traversal and world indices use floor half-open cells. No added epsilon or dilation modifies surface occupancy.',
            'observed_domain': 'Union of positive-length first-hit ray traversal cells and first-hit endpoint cells only',
            'free': 'Cells before endpoint voxel; triangle occupancy takes precedence wherever any reliable ray observes a cell',
            'unknown': 'No valid reference first hit => whole ray ignored; outside observed ray cells remains unscored, even if globally on mesh',
            'numerical_rule': 'Float64 world DDA with all axes tied within1e-12 stepped together; endpoint=floor(rendered first-hit point/0.05); endpoints unsupported by triangle voxelization reject the whole ray',
            'sensor_mask': 'Caller supplies prediction-independent valid sensor mask; optical first-hit z in (0,max_depth]',
            'max_optical_depth_m': self.max_depth,
            'native_prediction': 'Positive native log odds=occupied; negative=free; zero/unallocated=unknown; missing occupied GT is FN',
            'counter_order': ['accepted_hit_rays', 'invalid_or_no_reference_hit_rays', 'hit_outside_bounds',
                              'hit_not_in_triangle_surface_voxel', 'broken_traversals'],
            'threads': self.threads, 'open3d': self.open3d, 'compiler': self.compiler}
        np.savez_compressed(file, voxel_indices=gt_keys, gt_occupied=gt, pred_state=prediction,
            observation_bits=self.evidence[flat], voxel_size_m=self.voxel, world_grid_origin_m=np.zeros(3),
            candidate_low_key=self.low, candidate_high_key=self.high,
            surface_voxel_indices=self.surface_keys, input_frame_ids=np.asarray([r['frame_id'] for r in self.frames], np.int64),
            confusion=confusion, protocol_json=np.asarray(json.dumps(protocol)))
        (output/'occupancy_reference_frames.json').write_text(json.dumps(self.frames, indent=2)+'\n')
        return {'iou': _ratio(tp, tp+fp+fn), 'precision': _ratio(tp, tp+fp), 'recall': _ratio(tp, tp+fn),
            'tp': tp, 'fp': fp, 'fn': fn, 'fn_unknown': int(confusion[1, 0]),
            'known_coverage': _ratio(int((prediction >= 0).sum()), len(prediction)),
            'occupied_coverage': _ratio(int(((prediction >= 0) & gt).sum()), int(gt.sum())),
            'gt_known_voxels': len(gt), 'gt_occupied_voxels': int(gt.sum()), 'gt_free_voxels': int((~gt).sum()),
            'gt_unknown_candidate_voxels': len(self.evidence)-len(gt),
            'global_mesh_surface_voxels': len(self.surface_keys),
            'observed_direct_hit_surface_voxels': int(((self.evidence[flat] & 2) != 0).sum()),
            'prediction_occupied_unscored': int((scores > 0).sum())-tp-fp,
            'confusion_gt_free_occupied_by_pred_unknown_free_occupied': confusion.tolist(),
            'candidate_voxels': len(self.evidence), 'candidate_shape': self.shape.tolist(),
            'candidate_low_key': self.low.tolist(), 'candidate_high_key': self.high.tolist(),
            'ray_counts': dict(zip(protocol['counter_order'], self.counts.tolist())),
            'file': str(file), 'sha256': _sha(file), 'protocol': protocol,
            'reference': 'Independent5cm triangle-intersection voxels, first-hit observed domain; no occupancy band',
            'scope': 'Custom observed-region reference, not official volumetric ScanNet GT'}


def evaluate_occupancy(keys, scores, gt_mesh, K, poses, depths, sensor_valid, output, frame_ids=None):
    poses, depths, sensor_valid = np.asarray(poses), np.asarray(depths), np.asarray(sensor_valid)
    if len(poses) != len(depths) or depths.shape != sensor_valid.shape:
        raise ValueError('Mismatched actual view arrays')
    frame_ids = np.arange(len(poses)) if frame_ids is None else np.asarray(frame_ids)
    if frame_ids.shape != (len(poses),): raise ValueError('One original frame ID per view required')
    reference = ObservedVoxelReference(gt_mesh, output, poses=poses)
    intrinsics = np.asarray(K)
    for index, frame_id in enumerate(frame_ids):
        reference.add_view(intrinsics if intrinsics.shape == (3, 3) else intrinsics[index],
                           poses[index], depths[index], sensor_valid[index], frame_id)
    return reference.evaluate(keys, scores)


def check(output):
    import trimesh
    # A large triangle must fill interior surface cells, not just vertices or its bbox.
    mesh = trimesh.Trimesh([[-.413, -.413, .913], [.413, -.413, .913], [-.413, .413, .913]], [[0, 1, 2]], process=False)
    pose = np.eye(4); pose[:3, 3] = [-.1, -.1, -.137]
    reference = ObservedVoxelReference(mesh, Path(output)/'reference', poses=pose[None], threads=2)
    surface = set(map(tuple, reference.surface_keys.tolist()))
    assert (-2, -2, 18) in surface and (7, 7, 18) not in surface
    assert all(key[2] == 18 for key in surface)
    assert len(surface) > 100 and min(key[0] for key in surface) < 0
    K = np.array([[100., 0, .5], [0, 100., .5], [0, 0, 1.]])
    reference.add_view(K, pose, np.array([[1.05]]), np.ones((1, 1), bool), 0)
    before = reference.evidence.copy()
    reference.add_view(K, pose, np.array([[np.inf]]), np.ones((1, 1), bool), 1)
    np.testing.assert_array_equal(before, reference.evidence)
    report = reference.evaluate(np.empty((0, 3), np.int64), np.empty(0))
    assert report['iou'] == 0 and report['fn_unknown'] == report['gt_occupied_voxels'] == 1
    with np.load(report['file'], allow_pickle=False) as saved:
        keys, gt = saved['voxel_indices'], saved['gt_occupied']
        assert keys[~gt, 2].max() == 17 and keys[gt, 2].tolist() == [18]
        assert (keys[:, 2] < 19).all() and keys[:, 2].min() == -3
    exact = reference.evaluate(keys, np.where(gt, 1., -1.), Path(output)/'exact')
    assert exact['iou'] == exact['precision'] == exact['recall'] == 1
    # Occupied geometry wins even when another valid ray passes that same voxel.
    occupied_flat = reference._flat(keys[gt])
    reference.evidence[occupied_flat] |= 1
    priority = reference.evaluate(keys, np.where(gt, 1., -1.), Path(output)/'priority')
    assert priority['gt_occupied_voxels'] == 1 and priority['iou'] == 1
    return {'passed': True, 'triangle_interior_not_vertices_or_bbox': True,
        'first_hit_stops_without_unknown_ray_carving': True, 'negative_floor_keys': True,
        'missing_prediction_is_fn': True, 'occupied_priority': True, 'exact_prediction_iou': 1.,
        'ray_counts': report['ray_counts'], 'source_sha256': _sha(__file__),
        'dda_source_sha256': _sha(Path(__file__).with_name('accuracy_geometry_voxel_dda.cpp'))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if not args.check: parser.error('Use --check or import ObservedVoxelReference')
    args.output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    report = check(args.output)
    report.update(started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat())
    (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
