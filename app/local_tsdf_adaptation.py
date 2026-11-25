"""Confirm new foreground in world voxels, then cap only its old TSDF weight."""
import math
import torch
import torch.nn.functional as F

from nvblox_torch.mapper import QueryType
from tsdf_local_views import relax_tsdf


class LocalTsdfAdaptation:
    def __init__(self, voxel_size=.05, stride=4, confirm_frames=3, weight_cap=.25,
                 min_old_weight=2., min_discrepancy_m=.12, max_gap_s=.2):
        self.config = dict(voxel_size=voxel_size, stride=stride, confirm_frames=confirm_frames,
            weight_cap=weight_cap, min_old_weight=min_old_weight,
            min_discrepancy_m=min_discrepancy_m, max_gap_s=max_gap_s)
        if stride < 1 or confirm_frames < 2 or min(voxel_size, min_old_weight, min_discrepancy_m, max_gap_s) <= 0:
            raise ValueError('Positive geometry/evidence settings and at least two confirmations required')
        if not 0 <= weight_cap < min_old_weight:
            raise ValueError('Weight cap must be below the established-voxel weight')
        self.previous_codes = self.previous_counts = self.last_pose = None
        self.last_timestamp_ns = None
        self._grid = None

    @staticmethod
    def encode(keys):
        # Exact integer world-voxel identity, bounded to +/-52km at 5cm.
        if ((keys < -(2**20)) | (keys >= 2**20)).any():
            raise ValueError('Adaptation world voxel coordinate outside supported range')
        x, y, z = (keys+2**20).unbind(1)
        return (x*2**21+y)*2**21+z

    @staticmethod
    def decode(codes):
        return torch.stack((codes//2**42, (codes//2**21) % 2**21, codes % 2**21), 1)-2**20

    @torch.no_grad()
    def update(self, mapping, frame, depth, K, pose, audit=False):
        empty = torch.empty((0, 3), dtype=torch.int64, device=depth.device)
        output = {'voxel_indices': empty, 'old_distance': depth.new_empty(0),
                  'old_weight': depth.new_empty(0), 'new_weight': depth.new_empty(0)}
        mapping.last_adaptation_audit = output
        mapping.last_adaptation_evidence = None
        c = self.config
        h, w = depth.shape
        if self._grid is None or self._grid[0].shape != depth.shape:
            yy, xx = torch.meshgrid(torch.arange(h, device=depth.device), torch.arange(w, device=depth.device), indexing='ij')
            self._grid = yy, xx
        yy, xx = self._grid
        valid = torch.isfinite(depth) & (depth > 0) & (depth <= mapping.policy.config['max_depth_m'])
        lo = -F.max_pool2d(-torch.where(valid, depth, torch.inf)[None, None], 3, 1, 1)[0, 0]
        hi = F.max_pool2d(torch.where(valid, depth, -torch.inf)[None, None], 3, 1, 1)[0, 0]
        reliable = (F.avg_pool2d(valid.float()[None, None], 3, 1, 1)[0, 0] > .999)
        reliable &= (hi-lo) <= mapping.policy.config['edge_tolerance_m']
        reliable[[0, -1], :] = False; reliable[:, [0, -1]] = False
        stride = min(c['stride'], max(1, int(min(float(frame.K[0, 0]), float(frame.K[1, 1]))*
            c['voxel_size']/mapping.policy.config['max_depth_m'])))
        sampled = reliable[stride//2::stride, stride//2::stride]
        x = xx[stride//2::stride, stride//2::stride][sampled]
        y = yy[stride//2::stride, stride//2::stride][sampled]
        z = depth[y, x]
        # A TSDF surface needs support on both sides of its zero crossing.
        # The containing cell alone can lie wholly on the camera side.
        ray = torch.stack(((x+.5-K[0, 2])/K[0, 0], (y+.5-K[1, 2])/K[1, 1], torch.ones_like(z)), 1)
        offsets = depth.new_tensor([-c['voxel_size'], 0., c['voxel_size']])
        local = (ray[:, None]*(z[:, None]+offsets)[..., None]).reshape(-1, 3)
        world = local @ pose[:3, :3].T+pose[:3, 3]
        codes = torch.unique(self.encode(torch.floor(world/c['voxel_size']).long()), sorted=True)
        keys = self.decode(codes)
        centers = (keys.float()+.5)*c['voxel_size']
        torch.cuda.current_stream(depth.device).synchronize()
        # Official batched GPU hash query; fresh zero output prevents missing-key carryover.
        values = (mapping.mapper.query_layer(QueryType.TSDF, centers.contiguous(), mapper_id=0)
                  if len(keys) else depth.new_zeros((0, 2)))
        exists = values[:, 1] > 0
        camera = (centers-pose[:3, 3]) @ pose[:3, :3]
        xy = torch.floor(camera[:, :2]/camera[:, 2:].clamp_min(1e-6)*K.diag()[:2]+K[:2, 2]).long()
        px, py = xy[:, 0].clamp(0, w-1), xy[:, 1].clamp(0, h-1)
        inside = (camera[:, 2] > 0) & (xy[:, 0] >= 1) & (xy[:, 0] < w-1) & (xy[:, 1] >= 1) & (xy[:, 1] < h-1)
        raw_z = depth[py, px]
        signed = raw_z-camera[:, 2]
        margin = mapping._margin(raw_z)
        # Only establish a new measured surface inside old known-free TSDF space.
        # Existing/occluded surfaces and old-foreground removal use existing clearing rules.
        candidate = (inside & reliable[py, px] & exists & (values[:, 1] >= c['min_old_weight'])
            & (values[:, 0] > margin) & (signed.abs() <= math.sqrt(3)*c['voxel_size'])
            & ((values[:, 0]-signed).abs() > torch.maximum(2*margin, margin.new_full(margin.shape, c['min_discrepancy_m']))))
        codes, keys = codes[candidate], keys[candidate]
        counts = torch.ones(len(codes), dtype=torch.int64, device=depth.device)
        continuity = self.last_timestamp_ns is not None and 0 < frame.timestamp_ns-self.last_timestamp_ns <= c['max_gap_s']*1e9
        if continuity and self.last_pose is not None:
            continuity = bool((pose[:3, 3]-self.last_pose[:3, 3]).norm() <= .2 and
                (pose[:3, :3]-self.last_pose[:3, :3]).norm() <= .2)
        if continuity and self.previous_codes is not None and len(self.previous_codes):
            index = torch.searchsorted(self.previous_codes, codes)
            safe = index.clamp_max(len(self.previous_codes)-1)
            match = (index < len(self.previous_codes)) & (self.previous_codes[safe] == codes)
            counts[match] += self.previous_counts[safe[match]]
        self.previous_codes, self.previous_counts = codes, counts
        self.last_timestamp_ns, self.last_pose = frame.timestamp_ns, pose.clone()
        if audit:
            mapping.last_adaptation_evidence = {'voxel_indices': keys, 'counts': counts,
                'old_distance': values[candidate, 0], 'old_weight': values[candidate, 1],
                'raw_signed_distance': signed[candidate], 'error_margin_m': margin[candidate]}
        confirmed = keys[counts >= c['confirm_frames']]
        if len(confirmed):
            result = relax_tsdf(mapping.mapper, confirmed, c['weight_cap'], audit=audit)
            changed = result['changed_mask']
            output = {name: result[name][changed] for name in output}
            mapping.last_adaptation_audit = output
        return {'candidate_voxels': len(keys), 'confirmed_voxels': len(confirmed),
            'relaxed_voxels': len(output['voxel_indices']), 'effective_stride': stride, 'config': c}
