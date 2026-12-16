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
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'app'))
sys.path.insert(0, str(ROOT / 'deploy/g1/app'))

from batched_instance_evidence import _REPLACEMENTS
from irsa_frame import FRAME_HW, INFERENCE_HW, PATCH_GRID, IRSAFrameModel, configure_backbone_grid
from map_cube import DEFAULT_SIDE_CELLS, VOXEL_SIZE_M, camera_cube, side_cells, validate_cube
from online_instance_features import InstanceFeatureCapture
from online_irsa import DESCRIPTOR_DIM
from online_instances import OnlineInstances
from online_semantic_state import OnlineSemanticState
from refinement_options import add_options
from rgbd_frame import RGBDFrame
from ros2_wire import MAX_HEADER, MAX_MAP_PACKET


class IRSAResolutionCheck(unittest.TestCase):
    def test_frame_resize_and_restore(self):
        self.assertEqual(FRAME_HW, (480, 640))
        self.assertEqual(INFERENCE_HW, (320, 416))
        columns = torch.arange(640, dtype=torch.float32)
        batch = dict(rgb=columns.expand(1, 3, 480, 640), depth=columns.expand(1, 1, 480, 640),
                     _applied_preprocessing=[[dict(type='Resize', new_height=480, new_width=640)]])
        large_id = 2**40 + 17
        scores = torch.zeros(1, 20, 320, 416)
        scores[0, 2, :, 1:] = 3
        scores[0, 5, :, 1:] = 1
        panoptic = torch.full((1, 320, 416), large_id, dtype=torch.long)
        panoptic[..., 0] = 0
        model = Mock(return_value=dict(token_semantic_dense_softmax_scores_fullres=scores,
                                       token_semantic_dense_idx_fullres=scores.argmax(1),
                                       token_panoptic_segmentation=panoptic))
        prediction = IRSAFrameModel.predict(SimpleNamespace(model=model), batch)
        downsized, = model.call_args.args
        self.assertEqual(model.call_args.kwargs, {'do_postprocessing': True})
        for key, channels in (('rgb', 3), ('depth', 1)):
            self.assertEqual(downsized[key].shape, (1, channels, 320, 416))
            self.assertIs(downsized[key + '_fullres'], downsized[key])
        self.assertAlmostEqual(downsized['rgb'][0, 0, 0, 0].item(), 0.5 * 640 / 416 - 0.5)
        self.assertEqual(downsized['depth'][0, 0, 0, :3].tolist(), [0, 2, 3])
        resize, = downsized['_applied_preprocessing'][0]
        self.assertEqual((resize['new_height'], resize['new_width']), (320, 416))
        self.assertEqual(resize['valid_region_slice_y'], slice(0, 320))
        self.assertEqual(resize['valid_region_slice_x'], slice(0, 416))

        probability = prediction['token_semantic_dense_softmax_scores_fullres']
        valid = prediction['token_semantic_dense_valid_fullres']
        self.assertEqual(probability.shape, (1, 20, 480, 640))
        self.assertFalse(valid[..., 0].any())
        self.assertTrue(valid[..., 1:].all())
        torch.testing.assert_close(probability.sum(1), valid.float())
        self.assertTrue((prediction['token_semantic_dense_idx_fullres'][valid] == 2).all())
        torch.testing.assert_close(probability[0, [2, 5], 479, 639], torch.tensor([.75, .25]))
        restored = prediction['token_panoptic_segmentation_fullres']
        self.assertEqual(restored.shape, (1, 480, 640))
        self.assertEqual(restored.dtype, torch.long)
        self.assertTrue((restored[..., :2] == 0).all())
        self.assertTrue((restored[..., 2:] == large_id).all())

    def test_backbone_grid_and_rope_contract(self):
        self.assertEqual(PATCH_GRID, (20, 26))
        for dynamic in (True, False):
            with self.subTest(dynamic=dynamic):
                grid = (30, 40)
                rope = SimpleNamespace(feat_shape=grid, pos_embed_cached=torch.zeros(1200, 8),
                                       get_embed=Mock(side_effect=lambda shape: torch.zeros(np.prod(shape), 8)))
                eva = SimpleNamespace(rope=rope, dynamic_img_size=dynamic,
                                      patch_embed=SimpleNamespace(flatten=False, output_fmt='NHWC'))

                def set_input_size(height, width, *, patch_height, patch_width):
                    nonlocal grid
                    grid = (height // patch_height, width // patch_width)
                    if not dynamic:
                        rope.feat_shape = grid
                        rope.pos_embed_cached = torch.zeros(np.prod(grid), 8)

                backbone = SimpleNamespace(model=eva, set_input_size=Mock(side_effect=set_input_size),
                                           backbone_meta=lambda: dict(grid_size=grid, patch_size=(16, 16)))
                for _ in range(2):
                    configure_backbone_grid(backbone)
                    self.assertEqual(grid, (20, 26))
                    backbone.set_input_size.assert_called_with(320, 416, patch_height=16, patch_width=16)
                if dynamic:
                    self.assertEqual(rope.get_embed.call_count, 2)
                    rope.get_embed.assert_called_with(shape=(20, 26))
                    rope.get_embed.side_effect = None
                    rope.get_embed.return_value = torch.zeros(1200, 8)
                else:
                    self.assertEqual(rope.pos_embed_cached.shape[0], 520)
                    backbone.set_input_size.side_effect = None
                    rope.pos_embed_cached = torch.zeros(1200, 8)
                with self.assertRaisesRegex(ValueError, 'image token count'):
                    configure_backbone_grid(backbone)

    def test_instance_pooling_splits_boundary_pixels_and_covers_full_width(self):
        labels = [SimpleNamespace(class_name='void', is_thing=False),
                  SimpleNamespace(class_name='chair', is_thing=True)]
        backbone = SimpleNamespace(embed_dim=DESCRIPTOR_DIM,
                                   backbone_meta=lambda: dict(grid_size=(20, 26), n_prefix_tokens=1))
        encoder = Mock()
        adapter = SimpleNamespace(model=SimpleNamespace(token_query_modality='rgbd', encoder=encoder,
                                                        _encoder_backbone_refs={'rgbd': backbone}),
                                  config=SimpleNamespace(semantic_label_list=labels), max_instances=100,
                                  delta_metadata={'backbone_name': 'synthetic'})
        capture = InstanceFeatureCapture(adapter)
        self.addCleanup(capture.close)
        frame = SimpleNamespace(depth_m=np.ones((480, 640)), rgb_valid=np.ones((480, 640), dtype=bool))
        capture.begin(frame, dict(rgb=torch.zeros(1, 3, 480, 640), depth=torch.ones(1, 1, 480, 640)))
        tokens = torch.zeros(1, 521, DESCRIPTOR_DIM)
        tokens[0, 1, 0] = 1
        tokens[0, 2, 1] = 1
        tokens[0, 1 + 26 + 25, 2] = 1
        hook, = encoder.register_forward_hook.call_args.args
        hook(None, None, ({'rgbd': tokens}, None, None))
        panoptic = torch.zeros(1, 480, 640, dtype=torch.long)
        panoptic[0, :24, 24] = 100
        panoptic[0, 24:48, 639] = 100
        predicted = dict(token_panoptic_segmentation_fullres=panoptic,
                         token_panoptic_score_dicts=[{100: 1.0}], token_panoptic_query_dicts=[{100: 0}])
        mask, segments, descriptors = capture.finish(predicted, torch.ones(480, 640, dtype=torch.bool), frame)
        self.assertEqual(capture.metadata['patch_grid_hw'], [20, 26])
        self.assertEqual(segments[0]['valid_pixels'], 48)
        self.assertEqual(int(mask.sum()), 48)
        expected = np.zeros(DESCRIPTOR_DIM, dtype=np.float32)
        expected[:3] = [16, 10, 26]
        np.testing.assert_allclose(descriptors[1], expected / np.linalg.norm(expected), rtol=1e-6)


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
