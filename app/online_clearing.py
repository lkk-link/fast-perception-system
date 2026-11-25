"""GPU-friendly measured-surface evidence; never infer free space from query misses.

The caller supplies persistent measured surface anchors, not TSDF-band voxel
centers.  Clearing a class vector/weight and filtering native projected writes
are the caller's responsibilities; ``blocked`` survives the semantic reset.
"""
import math

import torch


class ClearancePolicy:
    """Temporal, depth-neighborhood-consistent evidence on aligned anchor slots.

    Error values are explicit conservative bounds to calibrate for the sensor
    and pose provider, not calibrated probabilities.  Unknown observations do
    not erase semantics or create free-space evidence.  No whole-map traversal
    or CPU tensor transfer occurs in ``evaluate``.
    """

    STATE_DTYPES = {'free_evidence_s': torch.float32, 'last_evidence_ns': torch.int64,
                    'free_visible_previous': torch.bool, 'blocked': torch.bool}

    def __init__(self, voxel_size_m=.05, max_depth_m=7., free_confirm_s=.15,
                 max_gap_s=.20, max_step_s=.05, depth_error_base_m=.005,
                 depth_error_scale=.001, edge_tolerance_m=.05):
        self.config = dict(voxel_size_m=voxel_size_m, max_depth_m=max_depth_m,
            free_confirm_s=free_confirm_s, max_gap_s=max_gap_s, max_step_s=max_step_s,
            depth_error_base_m=depth_error_base_m, depth_error_scale=depth_error_scale,
            edge_tolerance_m=edge_tolerance_m)
        if any(not math.isfinite(float(v)) or v < 0 for v in self.config.values()):
            raise ValueError('Clearance bounds and time intervals must be finite and nonnegative')
        if min(voxel_size_m, max_depth_m, free_confirm_s, max_gap_s, max_step_s) <= 0 or max_step_s > max_gap_s:
            raise ValueError('Positive size/time limits and max_step_s <= max_gap_s are required')
        self._last_timestamp_ns = None
        self._offsets = {}

    @classmethod
    def initial_state(cls, positions):
        return {key: torch.zeros(len(positions), dtype=dtype, device=positions.device)
                for key, dtype in cls.STATE_DTYPES.items()}

    def evaluate(self, positions, depth, K, T_map_camera, occupancy_log_odds,
                 timestamp_ns, state=None, *, position_valid=None,
                 pose_error_m=.02, angular_error_rad=.005):
        """Return clear/write masks and replacement state, all on input device.

        ``occupancy_log_odds > 0`` vetoes free confirmation.  A negative value,
        including nvblox's missing-block sentinel, contributes *no* free evidence;
        reliable current raw-depth rays are the only source of that evidence.
        The caller must not replace anchors from an unsupported TSDF ghost.
        """
        if positions.ndim != 2 or positions.shape[1] != 3 or depth.ndim != 2:
            raise ValueError('Expected Nx3 positions and HxW optical-z depth in meters')
        if K.shape != (3, 3) or T_map_camera.shape != (4, 4) or occupancy_log_odds.shape != (len(positions),):
            raise ValueError('Mismatched camera or occupancy tensor shapes')
        if min(depth.shape) < 3:
            raise ValueError('Depth image needs a 3x3 neighborhood')
        if not isinstance(timestamp_ns, int) or timestamp_ns < 0:
            raise ValueError('Expected a nonnegative integer nanosecond timestamp')
        if self._last_timestamp_ns is not None and timestamp_ns < self._last_timestamp_ns:
            raise ValueError('Out-of-order frame timestamp')
        if not all(math.isfinite(float(v)) and v >= 0 for v in (pose_error_m, angular_error_rad)):
            raise ValueError('Pose error bounds must be finite and nonnegative')
        device, n = positions.device, len(positions)
        if any(x.device != device for x in (depth, K, T_map_camera, occupancy_log_odds)):
            raise ValueError('All camera and geometry tensors must share the positions device')
        state = self.initial_state(positions) if state is None else state
        for key, dtype in self.STATE_DTYPES.items():
            if key not in state or state[key].shape != (n,) or state[key].dtype != dtype or state[key].device != device:
                raise ValueError('Invalid aligned policy state: '+key)
        if position_valid is None:
            position_valid = torch.ones(n, dtype=torch.bool, device=device)
        elif position_valid.shape != (n,) or position_valid.dtype != torch.bool or position_valid.device != device:
            raise ValueError('position_valid must be an aligned boolean tensor')

        camera = (positions.float()-T_map_camera[:3, 3].float()) @ T_map_camera[:3, :3].float()
        z = camera[:, 2]
        valid_position = position_valid & torch.isfinite(camera).all(1) & (z > 0) & (z <= self.config['max_depth_m'])
        uv = camera[:, :2]/z.clamp_min(1e-6)[:, None]*K.diag()[:2]+K[:2, 2]
        # nvblox's K is converted to half-pixel centers by RGBDFrame.
        xy = torch.floor(torch.nan_to_num(uv, nan=-1., posinf=-1., neginf=-1.)).long()
        h, w = depth.shape
        x, y = xy[:, 0], xy[:, 1]
        inside = valid_position & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        sampled = depth[y.clamp(0, h-1), x.clamp(0, w-1)].float()
        observed = inside & torch.isfinite(sampled) & (sampled > 0) & (sampled <= self.config['max_depth_m'])
        if device not in self._offsets:
            offsets = torch.arange(-1, 2, device=device)
            yy, xx = torch.meshgrid(offsets, offsets, indexing='ij')
            self._offsets[device] = (xx.reshape(1, 9), yy.reshape(1, 9))
        dx, dy = self._offsets[device]
        patch = depth[(y[:, None]+dy).clamp(0, h-1), (x[:, None]+dx).clamp(0, w-1)].float()
        patch_valid = torch.isfinite(patch) & (patch > 0) & (patch <= self.config['max_depth_m'])
        minimum = torch.where(patch_valid, patch, torch.inf).amin(1)
        maximum = torch.where(patch_valid, patch, -torch.inf).amax(1)
        depth_error = self.config['depth_error_base_m']+self.config['depth_error_scale']*z.clamp_min(0).square()
        margin = (math.sqrt(3)*self.config['voxel_size_m']/2+depth_error+pose_error_m
                  +angular_error_rad*z.clamp_min(0))
        neighborhood = (observed & (x >= 1) & (x < w-1) & (y >= 1) & (y < h-1)
                        & patch_valid.all(1)
                        & ((maximum-minimum) <= self.config['edge_tolerance_m']+2*depth_error))
        # A single contradictory pixel is enough to suspend writes, but never
        # enough to erase data: clearing requires the consistent full patch.
        look_through = observed & (sampled > z+margin)
        surface_supported = neighborhood & ((patch-z[:, None]).abs().amax(1) <= margin)
        occluded = observed & (sampled < z-margin)
        occupied_veto = ~torch.isfinite(occupancy_log_odds) | (occupancy_log_odds > 0)
        reliable_free = neighborhood & (minimum > z+margin)

        elapsed = ((timestamp_ns-state['last_evidence_ns']).double()*1e-9).float().clamp_min(0)
        recent = elapsed <= self.config['max_gap_s']
        # No unobserved/occluded interval is credited.  A long gap restarts a free
        # hypothesis on the next directly observed free ray, never deletes data.
        base = torch.where(recent, state['free_evidence_s'], 0.)
        step = torch.where(state['free_visible_previous'] & recent,
                           elapsed.clamp_max(self.config['max_step_s']), 0.)
        evidence = torch.where(reliable_free, base+step, state['free_evidence_s'])
        evidence = torch.where(surface_supported, 0., evidence)
        evidence = evidence.clamp_max(2*self.config['free_confirm_s'])
        confirmed = reliable_free & ~occupied_veto & (evidence >= self.config['free_confirm_s'])
        clear = confirmed & ~state['blocked']
        blocked = (state['blocked'] | confirmed) & ~surface_supported
        updated = {'free_evidence_s': evidence,
                   'last_evidence_ns': torch.where(reliable_free, timestamp_ns, state['last_evidence_ns']),
                   'free_visible_previous': reliable_free, 'blocked': blocked}
        # Suppress contradictory writes immediately, before destructive clearing.
        write_allowed = observed & ~blocked & ~look_through & ~occluded
        self._last_timestamp_ns = timestamp_ns
        return {'state': updated, 'clear_mask': clear, 'free_confirmed': confirmed,
                'write_allowed': write_allowed, 'reliable_free': reliable_free,
                'look_through': look_through, 'surface_supported': surface_supported,
                'observed': observed, 'occluded': occluded, 'margin_m': margin,
                'neighborhood_reliable': neighborhood, 'occupied_veto': occupied_veto}


def self_check(device='cpu'):
    """Known rays exercise moving, unknown, occluded, noisy and returning surfaces."""
    device = torch.device(device)
    k = torch.tensor([[100., 0, 4.5], [0, 100., 4.5], [0, 0, 1]], device=device)
    pose = torch.eye(4, device=device)
    positions = torch.tensor([[0., 0., 2.]], device=device)
    unknown_occ = torch.full((1,), -6.906755, device=device)
    old_occ = torch.ones(1, device=device)
    policy = ClearancePolicy()
    state = policy.initial_state(positions)
    plane = lambda value: torch.full((9, 9), value, device=device)
    tick = 0
    def sample(d, occ=unknown_occ, valid=None):
        nonlocal state, tick
        result = policy.evaluate(positions, d, k, pose, occ, tick, state, position_valid=valid)
        state = result['state']; tick += 50_000_000
        return result
    for _ in range(8):
        result = sample(plane(2.), old_occ)
        assert result['surface_supported'].all() and not result['clear_mask'].any()
        assert result['write_allowed'].all()
    for value in [1., 0., float('nan')]:
        for _ in range(5):
            result = sample(plane(value))
            assert not result['clear_mask'].any() and not result['reliable_free'].any()
    noisy = plane(4.); noisy[4, 4] = 2.
    assert not sample(noisy)['reliable_free'].any()  # Single bad depth/edge cannot clear.
    noisy = plane(2.); noisy[4, 4] = 4.
    result = sample(noisy)
    assert result['look_through'].all() and not result['reliable_free'].any() and not result['write_allowed'].any()
    for value in [2.03, 1.97, 2.01, 1.99]*3:
        result = sample(plane(value), old_occ)
        assert result['surface_supported'].all() and not result['clear_mask'].any()
    for _ in range(8):
        result = sample(plane(4.), old_occ)
        assert not result['clear_mask'].any()  # Positive native evidence vetoes even direct rays.
    # Independent raw-ray evidence is not delayed until the native prior flips.
    assert sample(plane(4.))['clear_mask'].all()
    assert sample(plane(2.))['surface_supported'].all()
    result = sample(plane(4.))
    assert result['look_through'].all() and not result['write_allowed'].any() and not result['clear_mask'].any()
    clears = []
    for _ in range(5): clears.append(sample(plane(4.))['clear_mask'])
    assert torch.stack(clears).sum() == 1 and state['blocked'].all()
    for value in [4., 0., 1.]:
        result = sample(plane(value))
        assert state['blocked'].all() and not result['write_allowed'].any()
    result = sample(plane(2.))
    assert result['surface_supported'].all() and not state['blocked'].any() and result['write_allowed'].all()
    assert not state['free_evidence_s'].any()
    # A missing occupancy query alone and a long unseen interval never cause deletion.
    for _ in range(2): sample(plane(4.))
    tick += 5_000_000_000
    result = sample(plane(4.))
    assert not result['clear_mask'].any() and not state['free_evidence_s'].any()
    result = sample(plane(4.), valid=torch.zeros(1, dtype=torch.bool, device=device))
    assert not result['observed'].any() and not result['clear_mask'].any()
    empty = ClearancePolicy().evaluate(positions[:0], plane(2.), k, pose, unknown_occ[:0], 0)
    assert empty['clear_mask'].shape == (0,)
    moved_pose = torch.eye(4, device=device)
    moved_pose[:3, :3] = torch.tensor([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]], device=device)
    moved_pose[:3, 3] = torch.tensor([1., -2., 3.], device=device)
    moved_anchor = positions @ moved_pose[:3, :3].T+moved_pose[:3, 3]
    transformed = ClearancePolicy().evaluate(moved_anchor, plane(2.), k, moved_pose, old_occ, 0)
    assert transformed['surface_supported'].all() and transformed['write_allowed'].all()
    try:
        policy.evaluate(positions, plane(2.), k, pose, unknown_occ, 0, state)
    except ValueError:
        pass
    else:
        raise AssertionError('Out-of-order frames must be rejected')
    if device.type == 'cuda': torch.cuda.synchronize()
    print('CLEARANCE_POLICY_CHECK_OK device='+str(device), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    self_check(parser.parse_args().device)
