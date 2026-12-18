"""Model-free regression checks for sparse IDs, owner eviction and ROI packets."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'app'))
import stream_map_output as stream
from batched_instance_evidence import install
from map_cube import DEFAULT_SIDE_CELLS, VOXEL_SIZE_M, camera_cube, validate_cube
from online_instances import OnlineInstances
from online_semantic_state import OnlineSemanticState
from rolling_main_map import RollingMainMap, add_rolling_options
from ros2_wire import encode, MAX_MAP_PACKET


def scene(start=1, *, batched=False, config=None, device='cpu', bounded_reid=False):
    state = OnlineSemanticState(VOXEL_SIZE_M, device, initial_blocks=1)
    instances = OnlineInstances(state, config, bounded_reid=bounded_reid)
    instances.next_id = start
    if batched:
        install(instances)
    mapping = NS(state=state, device=state.device, voxel_size=VOXEL_SIZE_M, _block_count=0,
                 _last_frame_id=None, _last_timestamp_ns=None)
    return mapping, instances


def commit(mapping, instances, step, block, *, split=False, clear=False, descriptor=None):
    # One plane, one point per pixel, all in a single nonzero z block.
    x, y = np.meshgrid(np.arange(6), np.arange(4))
    keys = torch.tensor(np.stack((x+8*block, y, x*0+25), -1).reshape(-1, 3), device=mapping.device)
    points = (keys.float()+.5)*VOXEL_SIZE_M
    pose = np.eye(4, dtype=np.float32)
    pose[0, 3] = block*8*VOXEL_SIZE_M
    frame = NS(frame_id=str(step), timestamp_ns=step, depth_m=np.full((4, 6), 1.02, np.float32),
               K=np.diag([25.5, 25.5, 1]).astype(np.float32), T_map_camera=pose)
    probability = torch.zeros((len(keys), 20), device=mapping.device)
    probability[:, 4] = 1
    mapping.state.update(keys, probability, step, frame.frame_id, anchors=points)
    mapping._last_frame_id, mapping._last_timestamp_ns = frame.frame_id, step
    trace = dict(voxel_indices=keys, surface_anchor_world=points,
                 cleared_voxel_indices=keys if clear else keys[:0], reset_voxel_indices=keys[:0])
    mask = np.ones((4, 6), np.int64)
    if split:
        mask[:, 3:] = 2
    segments = [dict(frame_instance_id=int(i), dataset_label=5) for i in np.unique(mask)]
    descriptors = {1: descriptor} if descriptor is not None else None
    return instances.update(frame, mask, segments, trace, descriptors, audit=True)


class SparseIDs(unittest.TestCase):
    def test_sparse_checkpoint_and_high_id(self):
        base = 2**42
        mapping, instances = scene(base, batched=True)
        for step in range(1, 4):
            row = commit(mapping, instances, step, -1)
            self.assertEqual(row['associations'][0]['global_id'], base)
        self.assertEqual(instances._support, {base: 24})
        saved = instances.checkpoint()
        restored = OnlineInstances.from_checkpoint(saved, mapping.state)
        self.assertEqual(restored.next_id, base+1)
        self.assertEqual(restored._support, instances._support)
        self.assertEqual(set(restored.export()['instance_id']), {base})
        for key, value in instances.export().items():
            np.testing.assert_array_equal(restored.export()[key], value)
        for name, value in [('catalog_json', np.asarray('{}')), ('next_id', np.int64(base)),
                            ('missing_steps_json', np.asarray(json.dumps({base: 2})))]:
            with self.assertRaises(ValueError):
                OnlineInstances.from_checkpoint({**saved, name: value}, mapping.state)

    def test_reverse_vote_uses_both_masks(self):
        mapping, instances = scene(2**42)
        commit(mapping, instances, 1, 0)
        row = commit(mapping, instances, 2, 0, split=True)
        self.assertEqual([r['reason'] for r in row['associations']], ['reverse_geometry_conflict']*2)
        self.assertEqual(row['updated_voxels'], 0)

    def test_top_three_eviction_and_partial_clear(self):
        mapping, instances = scene()
        commit(mapping, instances, 1, 0)
        rows = torch.nonzero(instances.candidate_ids[:, 0] == 1).flatten()
        for i in range(2, 5):
            instances.objects[i] = dict(instances.objects[1], global_id=i)
            instances._write(rows, torch.full_like(rows, i))
        instances._prune_missing(1)
        self.assertEqual(instances._support, {2: 24, 3: 24, 4: 24})
        self.assertEqual(instances.objects[1]['status'], 'missing')
        instances._clear(instances._voxel_keys(rows[:8]))
        self.assertEqual(instances._support, {2: 16, 3: 16, 4: 16})
        self.assertTrue((instances.other_count[rows[8:]] == 1).all())

    def test_cache_bounded_and_confirmation_priority(self):
        mapping, instances = scene(config={'reid_cache_size': 2}, bounded_reid=True)
        for t in range(1, 4):
            commit(mapping, instances, t, 0, clear=True)
        instances.pending_reidentifications[1] = dict(step=3)
        instances._clear(instances._voxel_keys(torch.arange(512)))
        instances._prune_missing(3)
        self.assertEqual(set(instances.objects), {1, 3})
        instances.pending_reidentifications.clear()
        instances._step = 8
        instances._prune_missing(8)
        self.assertFalse(instances.objects or instances._support or instances._missing_steps)
        self.assertEqual(instances.next_id, 4)

    def test_invalid_cache_limits(self):
        for name in ('reid_cache_frames', 'reid_cache_size'):
            for bad in (0, -2, 1.5, True):
                with self.assertRaises(ValueError):
                    scene(config={name: bad})

    def test_full_map_reidentifies_after_long_gap(self):
        m, ids = scene(batched=True)
        for t in range(1, 4):
            commit(m, ids, t, 0, descriptor=[1., 0.])
        # A different object replaces the entire surface for ten observations.
        for t in range(4, 14):
            commit(m, ids, t, 0, clear=t == 4, descriptor=[0., 1.])
        self.assertEqual(ids._support, {2: 24})
        self.assertEqual(ids.objects[1]['status'], 'missing')
        self.assertEqual(ids.objects[1]['missing_since_ns'], 4)
        self.assertEqual(set(ids.export()['instance_id']), {2})
        row = commit(m, ids, 14, 1, descriptor=[1., 0.])
        self.assertEqual(row['associations'][0]['reason'], 'pending_reidentification_confirmation')
        ids = OnlineInstances.from_checkpoint(ids.checkpoint(), m.state)
        row = commit(m, ids, 15, 1, descriptor=[1., 0.])
        self.assertEqual(row['reidentified_ids'], [1])
        self.assertEqual(ids._support, {1: 24, 2: 24})
        self.assertFalse(ids._missing_steps)
        self.assertEqual(ids.next_id, 3)

    def test_rolling_four_frame_expiration_and_128_entry_cap(self):
        m, ids = scene()
        commit(m, ids, 1, 0)
        sample = ids.objects[1]
        ids.objects.update({i: dict(sample, global_id=i) for i in range(2, 152)})
        ids.next_id = 152
        ids._prune_missing(1)
        self.assertEqual(len(ids._missing_steps), 150)
        # Even a stationary rolling map must bound objects lost without eviction.
        rolling = RollingMainMap()
        with patch.object(rolling, '_clear_native'):
            self.assertEqual(rolling.advance(m, ids, [0]*3), 0)
        self.assertEqual(len(ids._missing_steps), 128)
        self.assertEqual(len(ids.objects), 129)
        ids = OnlineInstances.from_checkpoint(ids.checkpoint(), m.state)
        ids._step = 4
        ids._prune_missing(4)
        self.assertEqual(len(ids._missing_steps), 128)
        ids._step = 5
        ids._prune_missing(5)
        self.assertEqual(set(ids.objects), {1})
        self.assertEqual(ids.next_id, 152)

    def test_recovery_self_check(self):
        from online_instances import check
        self.assertTrue(check()['passed'])


class RollingTests(unittest.TestCase):
    def test_explicit_opt_in_and_radius(self):
        parser = argparse.ArgumentParser()
        add_rolling_options(parser)
        self.assertFalse(parser.parse_args([]).rolling_main_map)
        self.assertTrue(parser.parse_args(['--rolling-main-map']).rolling_main_map)
        for bad in (2.6, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                RollingMainMap(bad)

    def test_clears_both_native_layers(self):
        mapping, _ = scene()
        mapping.mapper = NS(get_c_mapper=lambda: 'native')
        rolling = RollingMainMap()
        with (patch.object(torch.ops, 'load_library') as load, patch.object(torch.cuda, 'current_stream'),
              patch.object(torch.cuda, 'synchronize'),
              patch.object(torch.ops.fast_perception_rolling, 'clear_outside_radius', create=True,
                           return_value=3) as clear):
            rolling._clear_native(mapping, [1, 2, 3])
        load.assert_called_once()
        self.assertEqual([c.args for c in clear.call_args_list],
                         [('native', i, 1., 2., 3., 3.5) for i in (0, 1)])
        self.assertEqual(rolling.native_cleared_blocks, 6)

    def test_kept_and_reused_slots_all_fields(self):
        m, ids = scene(2**42)
        rolling = RollingMainMap()
        for t, block in enumerate((-100, -2, 100, 0, 2), 1):
            commit(m, ids, t, block)
        used = len(m.state.block_keys)*512
        m.state.free_evidence_s[:used:3] = .17
        m.state.last_evidence_ns[:used:5] = 123
        m.state.free_visible_previous[:used:2] = True
        m.state.blocked[:used:11] = True
        before = ids.checkpoint() | m.state.checkpoint()
        with patch.object(rolling, '_clear_native'):
            self.assertEqual(rolling.advance(m, ids, [0]*3), 2)
        self.assertEqual(m._block_count, -1)
        self.assertEqual(set(ids._support), {2**42+t for t in (1, 3, 4)})
        self.assertEqual(m.state.block_keys, list(map(tuple, m.state._gpu_block_keys[:3].tolist())))
        for key, slot in m.state.block_to_slot.items():
            old = np.flatnonzero((before['block_indices'] == key).all(1)).item()
            for name in list(m.state.fields) + ['candidate_ids', 'candidate_counts', 'other_count']:
                value = getattr(m.state if name in m.state.fields else ids, name).numpy()
                np.testing.assert_array_equal(value[slot*512:(slot+1)*512], before[name][old*512:(old+1)*512])
                self.assertFalse(value[3*512:].any(), name)
        self.assertEqual(commit(m, ids, 6, -100)['created_ids'], [2**42+5])

    def test_long_walk_storage_independent_of_history(self):
        peaks = []
        for base in (1, 2**42):
            m, ids = scene(base, batched=True)
            rolling = RollingMainMap()
            peak = 0
            with patch.object(rolling, '_clear_native'):
                for t in range(1, 81):
                    commit(m, ids, t, t*20)
                    rolling.advance(m, ids, [t*20*8*.04, 0, 0])
                    self.assertEqual(ids._support, {base+t-1: 24})
                    self.assertEqual(len(m.state.block_keys), 1)
                    self.assertLessEqual(len(ids.objects), 5)
                    peak = max(peak, len(ids.other_count))
            self.assertEqual(ids.next_id, base+80)
            self.assertEqual(rolling.evicted_blocks, 79)
            peaks.append(peak)
        self.assertEqual(peaks, [1024, 1024])

    def test_published_cube_matches_unbounded_map_after_evictions(self):
        full, full_ids = scene(2**42)
        local, local_ids = scene(2**42, batched=True)
        rolling = RollingMainMap()
        tick = 0
        with patch.object(rolling, '_clear_native'), patch.object(stream, '_query_occupancy', occupancy):
            for block in (-20, 0, 2, 24, 26):
                center = [block*8*.04, 0., 0.]
                for _ in range(3):
                    tick += 1
                    commit(full, full_ids, tick, block)
                    commit(local, local_ids, tick, block)
                    rolling.advance(local, local_ids, center)
                lower, keys = camera_cube(center, 75)
                reference = stream.query_snapshot(full, full_ids, np.asarray(keys).copy(), cube=(lower, 75))
                actual = stream.query_snapshot(local, local_ids, keys, cube=(lower, 75))
                self.assertTrue(actual['instance_id'].any())
                for field, value in reference.items():
                    self.assertTrue(value.tobytes() == actual[field].tobytes(), (block, field))
        self.assertEqual(rolling.evicted_blocks, 3)
        self.assertEqual(len(local.state.block_keys), 2)
        self.assertEqual(len(full.state.block_keys), 5)


def occupancy(mapping, positions):
    # Include unallocated, allocated with zero odds, free and occupied.
    pattern = torch.floor(positions[:, 0] * 25).long().remainder(4)
    return torch.stack(((pattern == 3).float() - (pattern == 2).float(), (pattern > 0).float()), 1)


class QueryTests(unittest.TestCase):
    def test_current_stream_handoff(self):
        m, _ = scene()
        m.mapper = NS(get_c_mapper=lambda: 'mapper')
        positions = torch.zeros(3, 3)
        with (patch.object(stream, 'load_query_library'), patch.object(torch.cuda, 'synchronize') as device,
              patch.object(torch.cuda, 'current_stream') as current,
              patch.object(torch.ops.fast_perception_stream, 'query_occupancy', create=True) as query):
            stream._query_occupancy(m, positions)
        device.assert_not_called()
        current.assert_called_once_with(m.device)
        current.return_value.synchronize.assert_called_once()
        query.assert_called_once_with('mapper', positions, 1)

    def test_host_conversion_and_side_change(self):
        m, _ = scene()
        for side in (50, 75, 50):
            lower, grid = camera_cube([0, 0, 0], side)
            self.assertNotIn('_host', vars(grid))
            keys, _ = stream._cube_buffers(m, grid)
            self.assertNotIn('_host', vars(grid))
            expected = np.indices((side,)*3, dtype=np.int64).reshape(3, -1).T + lower
            np.testing.assert_array_equal(keys.numpy(), expected)
            np.testing.assert_array_equal(np.asarray(grid), expected)
            self.assertEqual(len(grid), side**3)
            self.assertTrue(np.shares_memory(grid[3:8], grid[:8]))

    def compare(self, device):
        m, ids = scene(2**42, device=device)
        for t in range(1, 4):
            commit(m, ids, t, -1)
        previous, saved, pointers = None, None, None
        for center in ((0, 0, 0), (-.02, .06, .1), (.32, -.32, 0), (-1., .2, .4), (9., 8., -7.)):
            lower, lazy = camera_cube(center, DEFAULT_SIDE_CELLS)
            meta = dict(cube_lower=lower, cube_side_cells=75, voxel_size_m=VOXEL_SIZE_M)
            grid = np.indices((75,)*3, dtype=np.int64).reshape(3, -1).T.copy() + lower
            with patch.object(stream, '_query_occupancy', occupancy):
                reference = stream.query_snapshot(m, ids, grid, cube=(lower, 75))
                with patch.object(type(lazy), '__array__', side_effect=AssertionError('host cube')):
                    actual = stream.query_snapshot(m, ids, lazy, cube=(lower, 75))
            self.assertEqual(len(actual), 10)
            validate_cube(meta, actual['voxel_indices'])
            for name in reference:
                a, b = actual[name], reference[name]
                self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
                self.assertFalse(a.flags.writeable)
                self.assertTrue(a.tobytes() == b.tobytes(), name)
            self.assertTrue(encode(meta, reference, max_packet=MAX_MAP_PACKET)
                            == encode(meta, actual, max_packet=MAX_MAP_PACKET))
            current = tuple(value.data_ptr() for value in m._cube_cache[1:])
            if pointers is not None:
                self.assertEqual(current, pointers)
                self.assertTrue(previous.tobytes() == saved)
            else:
                self.assertEqual(set(actual['instance_id']), {0, 2**42})
            previous, pointers = actual['voxel_indices'], current
            saved = previous.tobytes()
        self.assertTrue((actual['semantic_label'] == -1).all())
        self.assertFalse(actual['instance_id'].any() or actual['semantic_probability'].any())

    def test_cube_five_positions_all_fields_and_packets(self):
        self.compare('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA tensor path requires a CUDA build')
    def test_cuda_cube_buffers(self):
        self.compare('cuda')

    def test_commit_and_bounds_guard(self):
        m, ids = scene()
        lower, keys = camera_cube([0]*3, 75)
        with self.assertRaises(ValueError):
            stream.query_snapshot(m, ids, keys, cube=(lower, 50))
        m._last_timestamp_ns = 123
        with self.assertRaises(RuntimeError):
            stream.query_snapshot(m, ids, keys)
        with self.assertRaises(RuntimeError):
            RollingMainMap().advance(m, ids, [0]*3)


if __name__ == '__main__':
    unittest.main()
