"""Chronological native geometry plus sparse GPU semantic evidence and clearing."""
import itertools
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from nvblox_torch.constants import constants
from nvblox_torch.mapper import Mapper, QueryType
from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType as Type

from map_cube import VOXEL_SIZE_M
from mc_amr import fusion_weights
from online_clearing import ClearancePolicy
from online_semantic_state import OnlineSemanticState


class OnlineMapping:
    def __init__(self, voxel_size=VOXEL_SIZE_M, device='cuda', policy_config=None, cache_adapter_path=None,
                 local_adaptation=False):
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('Native online mapping requires CUDA')
        self.voxel_size = float(voxel_size)
        options = dict(policy_config or {})
        self.pose_error_m = options.pop('pose_error_m', .02)
        self.angular_error_rad = options.pop('angular_error_rad', .005)
        options.setdefault('voxel_size_m', self.voxel_size)
        self.policy = ClearancePolicy(**options)
        self.mapper = Mapper([self.voxel_size]*2, [Type.TSDF, Type.OCCUPANCY])
        self.cache_adapter_path = (Path(cache_adapter_path) if cache_adapter_path is not None else
            Path(__file__).resolve().parents[1]/'native_online_adapter/libfast_perception_online.so')
        if not self.cache_adapter_path.is_file():
            raise RuntimeError('Build native_online_adapter/build.py before online mapping')
        torch.ops.load_library(str(self.cache_adapter_path))
        self.native_adapter_info = dict(path=str(self.cache_adapter_path),
            library_sha256=hashlib.sha256(self.cache_adapter_path.read_bytes()).hexdigest(),
            source_sha256=hashlib.sha256(self.cache_adapter_path.with_name('cache_adapter.cu').read_bytes()).hexdigest(),
            clearing_policy='Per-depth-frame raycasting cache reset; shared object and plane caches preserved')
        self.state = OnlineSemanticState(self.voxel_size, self.device)
        self._local = torch.cartesian_prod(*[torch.arange(8, device=self.device)]*3)
        self._block_array, self._block_count = np.empty((0, 3), np.int32), 0
        self._last_timestamp_ns, self._last_frame_id = None, None
        self.local_adaptation = None
        self.last_adaptation_audit = None
        self.last_adaptation_evidence = None
        if local_adaptation:
            from local_tsdf_adaptation import LocalTsdfAdaptation
            self.local_adaptation = LocalTsdfAdaptation(self.voxel_size)

    def _affected_blocks(self, frame):
        """Host block metadata only; GPU voxel work stays in a conservative frustum."""
        if not self.state.block_keys:
            return np.empty((0, 3), np.int32)
        size = 8*self.voxel_size
        h, w = frame.depth_m.shape
        K, pose = frame.K.astype(np.float64), frame.T_map_camera.astype(np.float64)
        far = self.policy.config['max_depth_m']
        directions = np.array([[(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], 1.]
                               for u, v in itertools.product([0., float(w)], [0., float(h)])])
        points = np.vstack([pose[:3, 3], directions*far @ pose[:3, :3].T+pose[:3, 3]])
        padding = 4*self.voxel_size+.1
        low = np.floor((points.min(0)-padding)/size).astype(np.int64)
        high = np.floor((points.max(0)+padding)/size).astype(np.int64)
        count = int(np.prod(high-low+1))
        if count < len(self.state.block_keys):
            keys = [key for key in itertools.product(*[range(int(a), int(b)+1) for a, b in zip(low, high)])
                    if key in self.state.block_to_slot]
            candidates = np.asarray(keys, np.int32).reshape(-1, 3)
        else:
            if self._block_count != len(self.state.block_keys):
                self._block_array = np.asarray(self.state.block_keys, np.int32)
                self._block_count = len(self.state.block_keys)
            candidates = self._block_array[((self._block_array >= low) & (self._block_array <= high)).all(1)]
        if not len(candidates):
            return candidates
        # Conservative block/frustum plane clipping, enlarged for the surface-anchor band.
        offsets = np.asarray(list(itertools.product([-1., 1.], repeat=3)))
        corners = (candidates[:, None, :]+.5)*size+offsets[None]*(size/2+padding)
        camera = (corners-pose[:3, 3]) @ pose[:3, :3]
        x, y, z = camera.transpose(2, 0, 1)
        planes = [z, far+padding-z, K[0, 0]*x+K[0, 2]*z,
                  -K[0, 0]*x+(w-K[0, 2])*z, K[1, 1]*y+K[1, 2]*z,
                  -K[1, 1]*y+(h-K[1, 2])*z]
        keep = np.logical_and.reduce([(p >= 0).any(1) for p in planes])
        return candidates[keep]

    def _margin(self, z):
        c = self.policy.config
        return (math.sqrt(3)*self.voxel_size/2+c['depth_error_base_m']+
                c['depth_error_scale']*z.square()+self.pose_error_m+self.angular_error_rad*z)

    def _policy(self, ids, anchors, depth, K, pose, timestamp_ns):
        native = self.mapper.query_layer(QueryType.OCCUPANCY, anchors.contiguous(), mapper_id=-1)[:, 0]
        old = {key: getattr(self.state, key)[ids] for key in self.policy.STATE_DTYPES}
        result = self.policy.evaluate(anchors, depth, K, pose, native, timestamp_ns, old,
            pose_error_m=self.pose_error_m, angular_error_rad=self.angular_error_rad)
        for key, value in result['state'].items(): getattr(self.state, key)[ids] = value
        clear_ids = ids[result['clear_mask']]
        self.state.clear_ids(clear_ids)
        return result, clear_ids

    @torch.no_grad()
    def update(self, frame, probabilities, semantic_valid, audit=False, instance_trace=False, *,
               high_resolution=None):
        if torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu'):
            raise RuntimeError('OnlineMapping requires FP32 with autocast disabled')
        started = time.perf_counter()
        if (self._last_timestamp_ns is not None and frame.timestamp_ns <= self._last_timestamp_ns
                or frame.frame_id == self._last_frame_id):
            raise ValueError('Online frames must have new IDs and strictly increasing timestamps')
        p = (probabilities.detach().to(self.device) if isinstance(probabilities, torch.Tensor)
             else torch.tensor(probabilities, device=self.device))
        valid = (semantic_valid.detach().to(self.device) if isinstance(semantic_valid, torch.Tensor)
                 else torch.tensor(semantic_valid, device=self.device))
        h, w = frame.depth_m.shape
        if p.dtype != torch.float32 or p.shape != (20, h, w) or valid.shape != (h, w):
            raise ValueError('Expected complete FP32 20xHxW probabilities and aligned semantic validity')
        valid = valid.bool()
        if not torch.isfinite(p).all() or (p < 0).any() or not torch.allclose(
                p.sum(0)[valid], torch.ones_like(p.sum(0)[valid]), atol=2e-5, rtol=0):
            raise ValueError('Valid probabilities must be finite, nonnegative, and sum to one')
        inputs = frame.nvblox_inputs()
        depth, K = inputs['depth'], torch.tensor(frame.K, device=self.device)
        pose = torch.tensor(frame.T_map_camera, device=self.device)
        adaptation_stats, adaptation_seconds = None, 0.
        if self.local_adaptation is not None:
            tick = time.perf_counter()
            adaptation_stats = self.local_adaptation.update(self, frame, depth, K, pose, audit=audit)
            torch.cuda.current_stream(self.device).synchronize()
            adaptation_seconds = time.perf_counter()-tick
        # Native Mapper owns a CUDA stream not exposed by this binding.  Explicit
        # boundaries preserve correctness; timings include these synchronizations.
        torch.cuda.current_stream(self.device).synchronize()
        # Block lists depend on this frame's depth, even when the camera stands still.
        for mapper_id in [0, 1]:
            torch.ops.fast_perception_online.clear_depth_view_cache(self.mapper.get_c_mapper(), mapper_id)
        self.mapper.add_depth_frame(depth, inputs['pose'], inputs['sensor'], mapper_id=0)
        self.mapper.add_depth_frame(depth, inputs['pose'], inputs['sensor'], mapper_id=1)
        self.mapper.add_color_frame(inputs['rgb'], inputs['pose'], inputs['sensor'], inputs['color_mask'], mapper_id=0)
        torch.cuda.synchronize(self.device)
        geometry_done = time.perf_counter()
        affected = self._affected_blocks(frame)
        keys, ids, exists = self.state.keys_for_blocks(affected)
        selected = exists & self.state.anchor_valid[ids.clamp_min(0)]
        keys, ids = keys[selected], ids[selected]
        cleared_keys = keys[:0]
        reopened_keys = keys[:0]
        observed_anchors = 0
        if len(ids):
            anchors = self.state.surface_anchor_world[ids]
            previously_blocked = self.state.blocked[ids].clone()
            decision, cleared = self._policy(ids, anchors, depth, K, pose, frame.timestamp_ns)
            cleared_keys = keys[decision['clear_mask']]
            reopened_keys = keys[previously_blocked & ~decision['state']['blocked']]
            observed_anchors = int(decision['observed'].sum())
        torch.cuda.synchronize(self.device)
        clearing_done = time.perf_counter()

        # The native projector uses TSDF-rendered depth.  Compare it with actual
        # depth first; a stale TSDF surface must never acquire a background anchor.
        ray_x = max(abs((.5-float(frame.K[0, 2]))/float(frame.K[0, 0])),
                    abs((w-.5-float(frame.K[0, 2]))/float(frame.K[0, 0])))
        ray_y = max(abs((.5-float(frame.K[1, 2]))/float(frame.K[1, 1])),
                    abs((h-.5-float(frame.K[1, 2]))/float(frame.K[1, 1])))
        ray_max = self.policy.config['max_depth_m']*math.sqrt(1+ray_x**2+ray_y**2)
        rendered = self.mapper.get_c_mapper().render_depth_image(
            inputs['pose'], torch.tensor(frame.K), h, w, ray_max, 1000, 0)
        joined = (valid & torch.tensor(frame.rgb_valid, device=self.device) & (depth > 0)
                  & (depth <= self.policy.config['max_depth_m']) & (rendered > 0)
                  & ((rendered-depth).abs() <= self._margin(depth)))
        safe = -F.max_pool2d(-joined.float()[None, None], 3, 1, 1)[0, 0] > .5
        safe[[0, -1], :] = False; safe[:, [0, -1]] = False
        capacity = int(constants.feature_array_num_elements())
        if capacity < 20: raise RuntimeError('Native FeatureLayer cannot fit the20 classes')
        feature = torch.zeros((h, w, capacity), dtype=torch.float16, device=self.device)
        feature[..., :20] = p.permute(1, 2, 0).half()
        layer = self.mapper.feature_layer_view(0)
        layer.clear()
        torch.cuda.current_stream(self.device).synchronize()
        self.mapper.add_feature_frame(feature, inputs['pose'], inputs['sensor'], safe.byte(), mapper_id=0)
        torch.cuda.synchronize(self.device)
        blocks, indices = layer.get_all_blocks()
        if blocks:
            values = torch.stack(blocks).reshape(-1, capacity+1)
            block_keys = torch.stack(indices).to(device=self.device, dtype=torch.int64)
            candidate_keys = (block_keys[:, None]*8+self._local[None]).reshape(-1, 3)
            written = values[:, -1] > 0
            candidate_keys, raw = candidate_keys[written], values[written, :20].float()
        else:
            candidate_keys = torch.empty((0, 3), dtype=torch.int64, device=self.device)
            raw = torch.empty((0, 20), device=self.device)
        centers = (candidate_keys.float()+.5)*self.voxel_size
        camera = (centers-pose[:3, 3]) @ pose[:3, :3]
        uv = camera[:, :2]/camera[:, 2:].clamp_min(1e-6)*K.diag()[:2]+K[:2, 2]
        xy = torch.floor(uv).long()
        x, y = xy[:, 0].clamp(0, w-1), xy[:, 1].clamp(0, h-1)
        anchor_z = depth[y, x]
        local = torch.stack(((x+.5-K[0, 2])/K[0, 0]*anchor_z,
                             (y+.5-K[1, 2])/K[1, 1]*anchor_z, anchor_z), 1)
        anchors = local @ pose[:3, :3].T+pose[:3, 3]
        accepted = ((camera[:, 2] > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < w)
                    & (xy[:, 1] >= 0) & (xy[:, 1] < h) & safe[y, x]
                    & torch.isfinite(raw).all(1) & (raw >= 0).all(1) & (raw.sum(1) > 0))
        candidate_keys, raw, anchors, centers = (a[accepted] for a in (candidate_keys, raw, anchors, centers))
        probabilities = raw/raw.sum(1, keepdim=True)
        ids, _ = self.state.addresses(candidate_keys, allocate=True)
        has_anchor = self.state.anchor_valid[ids]
        previously_blocked = self.state.blocked[ids].clone()
        allowed = torch.ones(len(ids), dtype=torch.bool, device=self.device)
        reset_keys = candidate_keys[:0]
        if has_anchor.any():
            positions = torch.nonzero(has_anchor, as_tuple=True)[0]
            old_anchors = self.state.surface_anchor_world[ids[positions]]
            decision, _ = self._policy(ids[positions], old_anchors, depth, K, pose, frame.timestamp_ns)
            cleared_keys = torch.unique(torch.cat((cleared_keys, candidate_keys[positions[decision['clear_mask']]])), dim=0)
            # One voxel stores one surface owner.  A physically nearer new owner
            # may replace band-overlap cells, but cannot steal old-surface cells.
            margin = decision['margin_m']
            moved = torch.linalg.vector_norm(anchors[positions]-old_anchors, dim=1) > margin
            old_distance = torch.linalg.vector_norm(centers[positions]-old_anchors, dim=1)
            new_distance = torch.linalg.vector_norm(centers[positions]-anchors[positions], dim=1)
            new_generation = moved & (new_distance+margin < old_distance)
            reset_ids = ids[positions[new_generation]]
            self.state.clear_ids(reset_ids, block=False)
            self.state.reset_policy(reset_ids)
            reset_keys = candidate_keys[positions[new_generation]]
            allowed[positions] = decision['write_allowed'] | new_generation
        reopened_keys = torch.unique(torch.cat((reopened_keys, candidate_keys[allowed & previously_blocked])), dim=0)
        candidate_keys, probabilities, anchors, ids = (a[allowed] for a in (candidate_keys, probabilities, anchors, ids))
        # Retain the exact projected pixel selection across both rejection
        # stages. Geometry, clearing and semantic normalization are unchanged.
        weights = instance_weights = None
        if high_resolution is not None:
            weight_image = fusion_weights(p, depth, high_resolution)
            weights = weight_image[y[accepted], x[accepted]][allowed]
            if instance_trace:
                # Semantic edges must not weaken the instance votes of thin objects.
                instance_weights = torch.full_like(weights, 2. if high_resolution else 1.)
        self.state.reopen_ids(ids)
        torch.cuda.synchronize(self.device)
        projection_done = time.perf_counter()
        update = self.state.update(candidate_keys, probabilities, frame.timestamp_ns, frame.frame_id,
                                   weights=weights, anchors=anchors)
        assert update['blocked_voxels'] == 0 and update['updated_voxels'] == len(candidate_keys)
        projected_count = int(written.sum()) if blocks else 0
        safe_count = int(safe.sum())
        audit_trace = None
        if audit:
            audit_trace = {'voxel_indices': candidate_keys.clone(), 'class_probability': probabilities.clone(),
                'surface_anchor_world': anchors.clone(), 'cleared_voxel_indices': cleared_keys.clone(),
                'reset_voxel_indices': reset_keys.clone(), 'reopened_voxel_indices': reopened_keys.clone()}
            if weights is not None:
                audit_trace['weights'] = weights.clone()
        torch.cuda.synchronize(self.device)
        finished = time.perf_counter()
        self._last_timestamp_ns, self._last_frame_id = frame.timestamp_ns, frame.frame_id
        result = {'frame_id': frame.frame_id, 'timestamp_ns': frame.timestamp_ns,
            'cleared_voxels': len(cleared_keys), 'generation_resets': len(reset_keys),
            'observed_anchors': observed_anchors, 'affected_blocks': len(affected),
            'native_projected_voxels': projected_count,
            'accepted_voxels': len(candidate_keys), 'safe_pixels': safe_count, **update,
            'geometry_seconds': geometry_done-started, 'clearing_seconds': clearing_done-geometry_done,
            'projection_seconds': projection_done-clearing_done, 'fusion_seconds': finished-projection_done,
            'total_mapping_seconds': finished-started,
            'timing': {'geometry_s': geometry_done-started, 'clearing_s': clearing_done-geometry_done,
                       'projection_s': projection_done-clearing_done, 'accumulation_s': finished-projection_done,
                       'total_s': finished-started},
            'synchronization': 'Torch/native-stream device barriers are included; no full-map probability CPU export'}
        if audit:
            result['audit'] = audit_trace
        if instance_trace:
            # Borrow this frame's accepted GPU tensors; no audit clone or full-map export.
            result['instance_projection'] = {
                'voxel_indices': candidate_keys, 'surface_anchor_world': anchors,
                'cleared_voxel_indices': cleared_keys, 'reset_voxel_indices': reset_keys}
            if instance_weights is not None:
                result['instance_projection']['weights'] = instance_weights
        if self.local_adaptation is not None:
            result['adaptation_seconds'] = adaptation_seconds
            result['adaptation'] = adaptation_stats
        return result
