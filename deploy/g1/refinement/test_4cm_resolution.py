"""CPU checks. Run with python -B deploy/g1/refinement/test_4cm_resolution.py -v."""

import argparse
import importlib
import inspect
from itertools import product
import json
from pathlib import Path
import sys
from textwrap import dedent
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'app'))
sys.path.insert(0, str(ROOT / 'deploy/g1/app'))

from batched_instance_evidence import _REPLACEMENTS
from map_cube import DEFAULT_SIDE_CELLS, VOXEL_SIZE_M, camera_cube, side_cells, validate_cube
from online_instances import OnlineInstances
from online_semantic_state import OnlineSemanticState
from refinement_options import add_options
from rgbd_frame import RGBDFrame
from ros2_wire import MAX_HEADER, MAX_MAP_PACKET


class ResolutionCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Replace CUDA-only bindings. Sampling, semantic fusion and association use real CPU tensors.
        stubs = {
            'nvblox_torch': SimpleNamespace(),
            'nvblox_torch.constants': SimpleNamespace(constants=None),
            'nvblox_torch.mapper': SimpleNamespace(Mapper=None, QueryType=SimpleNamespace(TSDF=object())),
            'nvblox_torch.projective_integrator_types': SimpleNamespace(
                ProjectiveIntegratorType=SimpleNamespace(TSDF=object(), OCCUPANCY=object())),
        }
        with patch.dict(sys.modules, stubs):
            cls.mapping = importlib.import_module('online_mapping')
            cls.runtime = importlib.import_module('local_runtime')
            cls.sim = importlib.import_module('run_sim_mapping')

    def make_refinement(self, **overrides):
        defaults = vars(self.sim.add_local_defaults(add_options))
        profile = json.loads((ROOT / 'deploy/g1/profile.json').read_text(encoding='utf-8'))
        self.assertLessEqual(profile.keys(), defaults.keys())
        self.assertIs(profile['background_refinement'], False)
        options = argparse.Namespace(**(defaults | profile | overrides))
        with patch.object(torch.ops, 'load_library'), patch.object(self.runtime, 'Mapper') as mapper:
            local = self.runtime.LocalRefinement(ROOT, 'cpu', options)
        self.addCleanup(local.close)
        if options.fine_geometry:
            mapper.assert_called_once_with([0.025], [self.runtime.Type.TSDF])
        else:
            mapper.assert_not_called()
            self.assertIsNone(local.fine)
        self.assertIsNone(local.pool)
        self.assertIsNone(local.models)
        return local

    def test_base_grid_and_cube(self):
        default = inspect.signature(self.mapping.OnlineMapping).parameters['voxel_size'].default
        self.assertEqual(default, VOXEL_SIZE_M)
        self.assertEqual(VOXEL_SIZE_M, 0.04)
        self.assertEqual(DEFAULT_SIDE_CELLS, 75)
        self.assertEqual(DEFAULT_SIDE_CELLS * VOXEL_SIZE_M, 3.0)
        for meters, count in ((2.0, 50), (3.0, 75), (5.0, 125)):
            with self.subTest(meters=meters):
                self.assertEqual(side_cells(meters), count)
                lower, keys = camera_cube([-.02, .06, .1], count)
                np.testing.assert_array_equal(keys.reshape(count, count, count, 3)[count // 2, count // 2, count // 2],
                                              [-1, 1, 2])
                validate_cube(dict(cube_side_cells=count, cube_lower=lower, voxel_size_m=default), keys)
        with self.assertRaises(ValueError):
            side_cells(2.05)
        self.assertGreaterEqual(MAX_MAP_PACKET, 125**3 * 132 + MAX_HEADER + 4)

    def test_profile_bypasses_fine_geometry(self):
        self.assertIs(self.sim.add_local_defaults(add_options).fine_geometry, True)
        with patch.object(self.runtime, 'FineGeometry') as fine:
            local = self.make_refinement()
        fine.assert_not_called()
        self.assertIs(local.options.fine_geometry, False)
        self.assertEqual(local.voxel_size, .04)
        stages = {}
        local.advance(None, None, None, {}, stages)
        local.submit(None, None, None)
        self.assertEqual(stages['fine_integration_ms'], 0.)
        arrays = dict(voxel_indices=np.arange(9, dtype=np.int64).reshape(3, 3),
                      occupancy_state=np.array([0, 1, 2], np.uint8),
                      occupancy_log_odds=np.array([0., -1., 1.], np.float32),
                      occupancy_allocated=np.array([False, True, True]),
                      geometry_known=np.array([False, True, True]),
                      semantic_label=np.array([-1, -1, 4]), instance_id=np.array([0, 0, 9]))
        before = self.sim.arrays_digest(arrays)
        self.assertEqual(self.sim.arrays_digest(local.query(arrays)), before)
        control = {}
        for result in local.query(arrays, compare_semantics=True, mesh_control=control):
            self.assertEqual(self.sim.arrays_digest(result), before)
        for key in self.runtime.OCCUPANCY_FIELDS:
            np.testing.assert_array_equal(control[key], arrays[key])

    def test_foreground_window_and_fine_samples(self):
        local = self.make_refinement(fine_geometry=True)
        self.assertEqual((local.half_cells, local.halo_cells), (25, 10))
        pose = np.eye(4, dtype=np.float32)
        pose[:3, 3] = [-.01, .045, .11]
        lower, upper = local.bounds(SimpleNamespace(T_map_camera=pose))
        np.testing.assert_array_equal(lower, [-26, -24, -23])
        np.testing.assert_array_equal(upper, [24, 26, 27])
        self.assertEqual(self.make_refinement(radius_m=1.5, keep_radius_m=4.0).half_cells, 37)
        with self.assertRaisesRegex(ValueError, 'Keep radius'):
            self.make_refinement(keep_radius_m=2.7)

        keys = np.array([[-2, 0, 3], [1, -4, 0]], dtype=np.int64)
        distances = torch.tensor([-.01, .01] + [.1] * 14)
        query = local.fine.mapper.query_layer
        query.return_value = torch.stack((distances, torch.ones_like(distances)), 1)
        crosses, complete = local.fine.surface(keys)
        samples = query.call_args.args[1].numpy().reshape(-1, 8, 3)
        offsets = np.array(list(product((.01, .03), repeat=3)))
        np.testing.assert_allclose(samples, keys[:, None, :] * .04 + offsets, rtol=0, atol=2e-8)
        np.testing.assert_array_equal(crosses, [True, False])
        np.testing.assert_array_equal(complete, [True, True])

    def test_batched_install_and_synthetic_cpu_frames(self):
        source = dedent(inspect.getsource(inspect.unwrap(OnlineInstances.update)))
        self.assertEqual(len(_REPLACEMENTS), 5)
        for before, _ in _REPLACEMENTS:
            self.assertEqual(source.count(before), 1)
        local = self.make_refinement(freeze_startup_gc=False)
        state = OnlineSemanticState(VOXEL_SIZE_M, device='cpu', initial_blocks=1)
        original = OnlineInstances(state, measured_shape=True)
        batched = OnlineInstances(state, measured_shape=True)
        self.assertEqual(batched.config['min_voxels'], 12)
        local.start_pipeline(batched)
        self.assertIsNot(original.update.__func__, batched.update.__func__)

        height, width = 20, 24
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        depth = np.full((height, width), 2.0, dtype=np.float32)
        intrinsics = np.array([[30, 0, 12], [0, 30, 10], [0, 0, 1]], dtype=np.float32)
        mask = np.zeros((height, width), dtype=np.int64)
        mask[4:16, 3:10] = 7
        mask[4:16, 14:21] = 8
        y, x = np.nonzero(mask)
        anchors = torch.tensor(np.column_stack(((x+.5-12)/15, (y+.5-10)/15, depth[y, x])), dtype=torch.float32)
        keys = torch.floor(anchors / VOXEL_SIZE_M).long()
        projection = dict(voxel_indices=keys, surface_anchor_world=anchors,
                          cleared_voxel_indices=keys[:0], reset_voxel_indices=keys[:0])
        segments = [dict(frame_instance_id=label, dataset_label=5) for label in (7, 8)]
        probabilities = torch.zeros((len(keys), 20))
        probabilities[:, 4] = 1.0
        for frame_id in range(1, 4):
            frame = RGBDFrame(str(frame_id), frame_id * 1_000_000, rgb, depth, intrinsics, np.eye(4))
            state.update(keys, probabilities, frame.timestamp_ns, frame.frame_id, anchors=anchors)
            expected = original.update(frame, mask, segments, projection, audit=True)
            with patch.object(batched, '_write', wraps=batched._write) as write:
                actual = batched.update(frame, mask, segments, projection, audit=True)
            write.assert_called_once()
            self.assertEqual(actual['updated_voxels'], len(keys))
            expected_audit, actual_audit = expected.pop('audit'), actual.pop('audit')
            self.assertEqual(actual, expected)
            for name in expected_audit:
                torch.testing.assert_close(actual_audit[name], expected_audit[name])
        self.assertEqual(batched.objects, original.objects)
        self.assertEqual(set(batched.export()['instance_id']), {1, 2})


if __name__ == '__main__':
    unittest.main()
