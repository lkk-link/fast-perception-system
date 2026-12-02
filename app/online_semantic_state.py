"""Sparse-block FP32 semantic accumulation; only block metadata leaves the device."""
import argparse
import hashlib
import json
import math
import operator
from pathlib import Path

import numpy as np
import torch


class OnlineSemanticState:
    """One chronological RGB-D stream; external geometry controls clear/reopen.

    Slots and flat IDs survive growth. Tensor views do not: read them again after
    addresses(..., allocate=True). Native FeatureLayer snapshots store a presence
    weight of one; the FP32 weight here is authoritative for all future fusion.
    """
    fields = {'weighted_sum': (torch.float32, 20), 'weight': (torch.float32, 1),
              'observation_count': (torch.int64, 1), 'last_timestamp_ns': (torch.int64, 1),
              'blocked': (torch.bool, 1), 'surface_anchor_world': (torch.float32, 3),
              'anchor_valid': (torch.bool, 1), 'free_evidence_s': (torch.float32, 1),
              'last_evidence_ns': (torch.int64, 1), 'free_visible_previous': (torch.bool, 1)}

    def __init__(self, voxel_size=.05, device='cuda', initial_blocks=32):
        if not math.isfinite(voxel_size) or voxel_size <= 0:
            raise ValueError('voxel_size must be finite and positive')
        if isinstance(initial_blocks, bool) or not isinstance(initial_blocks, int) or initial_blocks < 1:
            raise ValueError('initial_blocks must be a positive integer')
        self.voxel_size, self.device = float(voxel_size), torch.device(device)
        self.block_to_slot, self.block_keys = {}, []
        self.capacity_blocks = 0
        self._last_update_ns, self._last_frame_id = None, None
        self._local = torch.cartesian_prod(*[torch.arange(8, device=self.device)]*3)
        self._grow(initial_blocks)

    @torch.no_grad()
    def _grow(self, required):
        if required <= self.capacity_blocks:
            return
        # ponytail: stable sparse slots + geometric growth; bounded map paging is a separate policy.
        capacity = max(required, max(1, self.capacity_blocks*2))
        for name, (dtype, width) in self.fields.items():
            shape = (capacity*512, width) if width > 1 else (capacity*512,)
            value = torch.zeros(shape, dtype=dtype, device=self.device)
            if self.capacity_blocks:
                value[:self.capacity_blocks*512].copy_(getattr(self, name))
            setattr(self, name, value)
        keys = torch.zeros((capacity, 3), dtype=torch.int64, device=self.device)
        if self.capacity_blocks:
            keys[:self.capacity_blocks].copy_(self._gpu_block_keys)
        self._gpu_block_keys, self.capacity_blocks = keys, capacity

    @torch.no_grad()
    def block_ids(self, block_indices, allocate=False):
        """CPU/NumPy block triples -> GPU stable slots and existence mask."""
        values = torch.as_tensor(block_indices)
        if values.ndim != 2 or values.shape[1] != 3 or values.dtype not in (torch.int32, torch.int64):
            raise ValueError('block_indices must be Bx3 integer triples')
        values = values.detach().cpu().to(torch.int64)
        limit = torch.iinfo(torch.int32)
        if ((values < limit.min) | (values > limit.max)).any():
            raise ValueError('Native block indices must fit int32')
        keys = [tuple(row) for row in values.tolist()]
        if allocate:
            missing = list(dict.fromkeys(key for key in keys if key not in self.block_to_slot))
            self._grow(len(self.block_keys)+len(missing))
            start = len(self.block_keys)
            if missing:
                self._gpu_block_keys[start:start+len(missing)] = torch.tensor(missing, device=self.device)
                self.block_keys.extend(missing)
                self.block_to_slot.update((key, start+i) for i, key in enumerate(missing))
        slots = torch.tensor([self.block_to_slot.get(key, -1) for key in keys],
                             dtype=torch.int64, device=self.device)
        return slots, slots >= 0

    @torch.no_grad()
    def addresses(self, voxel_indices, allocate=False):
        """Current-batch voxel keys -> flat IDs; missing blocks return -1/False."""
        keys = torch.as_tensor(voxel_indices, device=self.device)
        if keys.dtype != torch.int64 or keys.ndim != 2 or keys.shape[1] != 3:
            raise ValueError('voxel_indices must be Nx3 int64')
        if not len(keys):
            return (torch.empty(0, dtype=torch.int64, device=self.device),
                    torch.empty(0, dtype=torch.bool, device=self.device))
        blocks, inverse = torch.unique(torch.div(keys, 8, rounding_mode='floor'),
                                       dim=0, sorted=True, return_inverse=True)
        slots, exists = self.block_ids(blocks, allocate=allocate)
        local = keys.remainder(8)
        offset = local[:, 0]*64+local[:, 1]*8+local[:, 2]
        known = exists[inverse]
        ids = slots[inverse]*512+offset
        return torch.where(known, ids, -1), known

    @torch.no_grad()
    def cube_addresses(self, lower, count):
        """Return flat IDs in x/y/z cube order, with z varying fastest."""
        if len(lower) != 3 or type(count) is not int or count <= 0:
            raise ValueError('Expected three cube coordinates and a positive cell count')
        starts = [operator.index(value) for value in lower]
        block_axes = [torch.arange(first // 8, (first + count - 1) // 8 + 1)
                      for first in starts]
        blocks = torch.cartesian_prod(*block_axes)
        slots, _ = self.block_ids(blocks)
        slots = slots.view(*(len(axis) for axis in block_axes))

        cell = torch.arange(count, dtype=torch.int64, device=self.device)
        relative = [cell + (first % 8) for first in starts]
        x, y, z = [torch.div(axis, 8, rounding_mode='floor') for axis in relative]
        cube_slots = slots[x[:, None, None], y[None, :, None], z[None, None, :]]
        dx, dy, dz = [axis.remainder(8) for axis in relative]
        offsets = dx[:, None, None] * 64 + dy[None, :, None] * 8 + dz[None, None, :]
        known = cube_slots >= 0
        ids = torch.where(known, cube_slots * 512 + offsets, -1)
        return ids.reshape(-1), known.reshape(-1)

    @torch.no_grad()
    def keys_for_blocks(self, block_indices, allocate=False):
        """Return dense local voxel triples/flat IDs/known for the supplied blocks."""
        slots, known = self.block_ids(block_indices, allocate)
        keys = torch.as_tensor(block_indices, dtype=torch.int64, device=self.device)
        voxels = (keys[:, None, :]*8+self._local[None]).reshape(-1, 3)
        exists = known[:, None].expand(-1, 512).reshape(-1)
        ids = (slots[:, None]*512+torch.arange(512, device=self.device)).reshape(-1)
        return voxels, torch.where(exists, ids, -1), exists

    def _ids(self, flat_ids):
        ids = torch.as_tensor(flat_ids, device=self.device)
        if ids.dtype != torch.int64 or ids.ndim != 1:
            raise ValueError('flat_ids must be a 1D int64 tensor')
        if ((ids < 0) | (ids >= len(self.block_keys)*512)).any():
            raise ValueError('flat_ids must refer to allocated slots')
        return ids

    @torch.no_grad()
    def clear_ids(self, flat_ids, block=True):
        """Clear class evidence and history; block until geometry explicitly reopens."""
        ids = self._ids(flat_ids)
        for name in ['weighted_sum', 'weight', 'observation_count', 'last_timestamp_ns']:
            getattr(self, name)[ids] = 0
        self.blocked[ids] = bool(block)

    @torch.no_grad()
    def reopen_ids(self, flat_ids):
        """Caller must first establish current real-surface support (not stale TSDF)."""
        self.blocked[self._ids(flat_ids)] = False

    @torch.no_grad()
    def reset_policy(self, flat_ids):
        """Start a new real-surface generation; blocked is controlled by geometry policy."""
        ids = self._ids(flat_ids)
        self.free_evidence_s[ids] = 0
        self.last_evidence_ns[ids] = 0
        self.free_visible_previous[ids] = False

    @torch.no_grad()
    def update(self, voxel_indices, probabilities, timestamp_ns, frame_id, weights=None, anchors=None):
        if not isinstance(frame_id, str) or not frame_id or frame_id == self._last_frame_id:
            raise ValueError('frame_id must identify a new frame')
        if isinstance(timestamp_ns, (bool, np.bool_)):
            raise TypeError('timestamp_ns must be an integer')
        timestamp_ns = operator.index(timestamp_ns)
        if not 0 <= timestamp_ns <= torch.iinfo(torch.int64).max:
            raise ValueError('timestamp_ns must be a nonnegative int64')
        if self._last_update_ns is not None and timestamp_ns <= self._last_update_ns:
            raise ValueError('Online frames must have strictly increasing timestamps')
        keys = torch.as_tensor(voxel_indices, device=self.device)
        p = torch.as_tensor(probabilities, device=self.device)
        if keys.dtype != torch.int64 or keys.ndim != 2 or keys.shape[1] != 3:
            raise ValueError('voxel_indices must be Nx3 int64')
        if p.dtype != torch.float32 or p.shape != (len(keys), 20):
            raise ValueError('probabilities must be Nx20 float32')
        if not torch.isfinite(p).all() or (p < 0).any() or not torch.allclose(
                p.sum(1), torch.ones(len(p), dtype=torch.float32, device=self.device), atol=2e-5, rtol=0):
            raise ValueError('Each complete class probability must be finite, nonnegative and sum to one')
        if len(torch.unique(keys, dim=0)) != len(keys):
            raise ValueError('A frame must contribute at most once per voxel')
        anchors = None if anchors is None else torch.as_tensor(anchors, device=self.device)
        if anchors is not None and (anchors.dtype != torch.float32 or anchors.shape != (len(keys), 3)
                                    or not torch.isfinite(anchors).all()):
            raise ValueError('anchors must be finite Nx3 float32 current real-surface points')
        w = (torch.ones(len(keys), dtype=torch.float32, device=self.device) if weights is None
             else torch.as_tensor(weights, device=self.device))
        if w.shape != (len(keys),) or not torch.isfinite(w).all() or (w < 0).any():
            raise ValueError('weights must be a finite nonnegative N-vector')
        w = w.float()
        if not torch.isfinite(w).all():
            raise ValueError('weights exceed float32 range')
        selected = w > 0
        if anchors is not None: anchors = anchors[selected]
        keys, p, w = keys[selected], p[selected], w[selected]
        ids, _ = self.addresses(keys, allocate=True)
        allowed = ~self.blocked[ids]
        ids, p, w = ids[allowed], p[allowed], w[allowed]
        if anchors is not None: anchors = anchors[allowed]
        if len(ids):
            total, weight = self.weighted_sum[ids]+p*w[:, None], self.weight[ids]+w
            if not torch.isfinite(total).all() or not torch.isfinite(weight).all():
                raise ValueError('Accumulated evidence exceeds float32 range')
            # Keys are unique within this frame: indexed assignment is deterministic.
            self.weighted_sum[ids], self.weight[ids] = total, weight
            self.observation_count[ids] += 1
            self.last_timestamp_ns[ids] = timestamp_ns
            if anchors is not None:
                self.surface_anchor_world[ids] = anchors
                self.anchor_valid[ids] = True
        self._last_update_ns, self._last_frame_id = timestamp_ns, frame_id
        return {'updated_voxels': len(ids), 'blocked_voxels': int((~allowed).sum()),
                'blocks': len(self.block_keys), 'capacity_blocks': self.capacity_blocks}

    @torch.no_grad()
    def query(self, voxel_indices):
        ids, exists = self.addresses(voxel_indices)
        safe = ids.clamp_min(0)
        known = exists & (self.weight[safe] > 0) & ~self.blocked[safe]
        probabilities = self.weighted_sum[safe]/self.weight[safe, None].clamp_min(1e-30)
        return {'class_probability': torch.where(known[:, None], probabilities, 0),
                'weight': torch.where(known, self.weight[safe], 0), 'known': known,
                'observation_count': torch.where(known, self.observation_count[safe], 0),
                'last_timestamp_ns': torch.where(known, self.last_timestamp_ns[safe], 0),
                'blocked': exists & self.blocked[safe], 'flat_ids': ids,
                'surface_anchor_world': self.surface_anchor_world[safe],
                'anchor_valid': exists & self.anchor_valid[safe]}

    @torch.no_grad()
    def export(self):
        """Checkpoint-only full traversal and CPU copies; never needed per frame."""
        ids = torch.nonzero((self.weight[:len(self.block_keys)*512] > 0) &
                            ~self.blocked[:len(self.block_keys)*512], as_tuple=True)[0]
        slot, local = ids//512, ids % 512
        keys = self._gpu_block_keys[slot]*8+self._local[local]
        values = {'voxel_indices': keys, 'weighted_sum': self.weighted_sum[ids], 'weight': self.weight[ids],
                  'observation_count': self.observation_count[ids], 'last_timestamp_ns': self.last_timestamp_ns[ids],
                  'class_probability': self.weighted_sum[ids]/self.weight[ids, None],
                  'surface_anchor_world': self.surface_anchor_world[ids], 'anchor_valid': self.anchor_valid[ids],
                  'blocked': self.blocked[ids]}
        arrays = {name: value.cpu().numpy().copy() for name, value in values.items()}
        order = np.lexsort(arrays['voxel_indices'].T[::-1])
        return {name: value[order] for name, value in arrays.items()}

    @torch.no_grad()
    def checkpoint(self):
        """Full restart state, including cleared/blocked cells; CPU copies only here."""
        used = len(self.block_keys)*512
        return {'block_indices': self._gpu_block_keys[:len(self.block_keys)].cpu().numpy().copy(),
                'voxel_size_m': np.float64(self.voxel_size),
                'last_update_ns': np.int64(-1 if self._last_update_ns is None else self._last_update_ns),
                'last_frame_id': np.asarray(self._last_frame_id or ''),
                **{name: getattr(self, name)[:used].cpu().numpy().copy() for name in self.fields}}

    @classmethod
    @torch.no_grad()
    def from_checkpoint(cls, data, device='cuda'):
        """Load only this module's explicit tensor schema, never pickle."""
        keys = np.asarray(data['block_indices'])
        if keys.ndim != 2 or keys.shape[1] != 3 or len(np.unique(keys, axis=0)) != len(keys):
            raise ValueError('Checkpoint block indices must be unique Bx3 triples')
        state = cls(float(data['voxel_size_m']), device, initial_blocks=max(1, len(keys)))
        state.block_ids(keys, allocate=True)
        used = len(keys)*512
        for name, (dtype, width) in state.fields.items():
            value = torch.as_tensor(np.asarray(data[name]))
            shape = (used, width) if width > 1 else (used,)
            if value.dtype != dtype or tuple(value.shape) != shape:
                raise ValueError('Checkpoint field shape or dtype differs: '+name)
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError('Checkpoint contains nonfinite values: '+name)
            getattr(state, name)[:used].copy_(value.to(state.device))
        if (state.weight < 0).any() or (state.weighted_sum < 0).any() or (state.observation_count < 0).any():
            raise ValueError('Checkpoint contains negative semantic evidence')
        if (state.weight[state.blocked] > 0).any():
            raise ValueError('Blocked checkpoint cells must have cleared semantic weight')
        if (state.free_evidence_s < 0).any() or (state.last_evidence_ns < 0).any():
            raise ValueError('Checkpoint contains negative clearance evidence or timestamp')
        last = operator.index(np.asarray(data['last_update_ns']).item())
        if last < -1: raise ValueError('Invalid checkpoint stream timestamp')
        state._last_update_ns = None if last == -1 else last
        state._last_frame_id = str(np.asarray(data['last_frame_id']).item()) or None
        return state

    @torch.no_grad()
    def write_native_layer(self, layer):
        """Checkpoint serving layer: FP16 means + weight1 presence; FP32 state remains authoritative."""
        if self.device.type != 'cuda' or not math.isclose(layer.voxel_size(), self.voxel_size, abs_tol=1e-7):
            raise ValueError('Native snapshot needs CUDA and matching voxel size')
        capacity = int(layer.num_elements_per_voxel())-1
        if capacity < 20 or layer.block_dim_in_voxels != 8:
            raise ValueError('Expected native eight-cube feature blocks with at least20 channels')
        torch.cuda.synchronize(self.device)
        layer.clear()
        indices = [torch.tensor(key, dtype=torch.int32) for key in self.block_keys]
        for index in indices: layer.allocate_block_at_index(index)
        for slot, index in enumerate(indices):
            view = layer.get_block_at_index(index)
            view.zero_()
            section = slice(slot*512, (slot+1)*512)
            w = self.weight[section]
            valid = (w > 0) & ~self.blocked[section]
            packed = view.reshape(512, capacity+1)
            packed[valid, :20] = (self.weighted_sum[section][valid]/w[valid, None]).half()
            packed[valid, -1] = 1
        torch.cuda.synchronize(self.device)
        return {'blocks': len(indices), 'weight_encoding': 'presence1; cumulative FP32 weights are in state.export()'}


def check(device='cpu'):
    state = OnlineSemanticState(device=device, initial_blocks=1)
    keys = torch.tensor([[-9, -1, 0], [0, 0, 0]], dtype=torch.int64, device=device)
    p = torch.zeros((2, 20), device=device); p[:, :2] = torch.tensor([[.8, .2], [.6, .4]], device=device)
    anchors = (keys.float()+.5)*.05
    state.update(keys, p, 1, 'a', torch.tensor([1., 2.], device=device), anchors=anchors)
    ids, _ = state.addresses(keys)
    state.update(keys[:1], p[:1].flip(1), 2, 'b', torch.tensor([3.], device=device))
    np.testing.assert_allclose(state.export()['class_probability'][0, [0, 1, 18, 19]], [.2, .05, .15, .6], atol=1e-6)
    # Force growth and verify stable IDs plus untouched old probabilities.
    more = torch.tensor([[80, -80, 7]], dtype=torch.int64, device=device)
    before = state.query(keys)['class_probability'].clone()
    state.update(more, p[:1], 3, 'c')
    assert torch.equal(ids, state.addresses(keys)[0]) and torch.equal(before, state.query(keys)['class_probability'])
    state.free_evidence_s[ids[:1]] = .45
    state.last_evidence_ns[ids[:1]] = 3
    state.free_visible_previous[ids[:1]] = True
    state.clear_ids(ids[:1])
    torch.testing.assert_close(state.surface_anchor_world[ids], anchors)
    assert state.free_visible_previous[ids[0]] and state.last_evidence_ns[ids[0]] == 3
    state.update(keys[:1], p[:1], 4, 'blocked')
    assert not state.query(keys[:1])['known'].any() and state.weight[ids[0]] == 0
    state.reopen_ids(ids[:1])
    state.reset_policy(ids[:1])
    assert not state.free_visible_previous[ids[0]] and state.free_evidence_s[ids[0]] == 0
    state.update(keys[:1], p[:1], 5, 'new_surface')
    torch.testing.assert_close(state.query(keys[:1])['class_probability'], p[:1])
    assert state.query(keys[:1])['observation_count'].item() == 1
    checkpoint = state.checkpoint()
    restored = OnlineSemanticState.from_checkpoint(checkpoint, device)
    for name, value in state.export().items(): np.testing.assert_array_equal(restored.export()[name], value)
    # A separately blocked voxel must remain blocked after a restart.
    state.clear_ids(ids[1:])
    restored = OnlineSemanticState.from_checkpoint(state.checkpoint(), device)
    assert restored.query(keys[1:])['blocked'].all() and not restored.query(keys[1:])['known'].any()
    unknown = state.query(torch.tensor([[800, 0, 0]], dtype=torch.int64, device=device))
    assert not unknown['known'].any() and not unknown['class_probability'].any()
    saved = state.export()
    for arguments in [(keys[[0, 0]], p, 6, 'duplicate'), (keys, p*2, 6, 'unnormalized'),
                      (keys, p, 4, 'old_time'), (keys.float(), p, 6, 'float_key')]:
        try: state.update(*arguments)
        except (ValueError, TypeError): pass
        else: raise AssertionError('Accepted invalid update')
    for name, value in saved.items(): np.testing.assert_array_equal(state.export()[name], value)
    empty = OnlineSemanticState(device=device)
    assert empty.export()['class_probability'].shape == (0, 20)
    return {'passed': True, 'device': str(device), 'torch': torch.__version__,
        'checks': ['weighted_mean', 'negative_keys', 'growth_stable_ids', 'clear_blocks_rewrite',
                   'anchor_and_policy_survive_clear', 'reopen_fresh_history', 'checkpoint_with_blocked_state',
                   'missing_unknown', 'invalid_no_state_change', 'empty_export'],
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--check-output', type=Path)
    args = parser.parse_args()
    if not args.check: parser.error('Use --check for the runnable self-check')
    result = check(args.device)
    if args.check_output: args.check_output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
