"""CPU resolution, boundary and projection checks without loading IRSA or nvblox."""
import argparse
from contextlib import nullcontext
import importlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'app'))
sys.path.insert(0, str(ROOT/'deploy/g1/app'))

import mc_amr as amr
from batched_instance_evidence import install
from irsa_device_handoff import install as device_output
from irsa_frame import IRSAFrameModel, inference_grid
from online_instance_features import InstanceFeatureCapture
from online_instances import OnlineInstances
from online_irsa_direct import IRSADirect, input_binding
from online_semantic_state import OnlineSemanticState
from refinement_options import add_options
from rgbd_frame import RGBDFrame
from test_irsa_inference import EntryPoints, adapter_fixture, cpu_amp, tokens


def native_frame():
    rgb = np.zeros((480, 640, 3), np.uint8)
    depth = np.ones(amr.FULL, np.float32)
    depth[100:200, 300:400] = 2.
    depth[120:140] = 0.
    valid = np.ones(amr.FULL, bool)
    valid[:, 250:260] = False
    K = np.array([[550, 0, 320], [0, 550, 240], [0, 0, 1]], np.float32)
    return RGBDFrame('7', 7, rgb, depth, K, np.eye(4), valid)


class ScheduleTests(unittest.TestCase):
    def test_profile(self):
        parser = argparse.ArgumentParser()
        add_options(parser)
        defaults = parser.parse_args([])
        profile = json.loads((ROOT/'deploy/g1/profile.json').read_text())
        for opts in (vars(defaults), profile):
            self.assertEqual(opts['resolution_policy'], 'map_certified')
            self.assertEqual(opts['low_res'], '384x512')
            self.assertIsNone(opts['fixed_interval'])
        self.assertEqual(parser.parse_args(['--low-res', '320x416']).low_res, '320x416')

    def test_saturated_budget_matches_fixed_on_every_prefix(self):
        adaptive = amr.ResolutionSchedule()
        fixed = amr.ResolutionSchedule('fixed_interval')
        self.assertEqual(adaptive.credit, 1.)
        hits = []
        with patch.object(amr, 'map_risk', return_value=.18) as risk:
            for n in range(1, 401):
                shape = adaptive.select(None, n)
                self.assertEqual(fixed.select(None, None), shape)
                if shape == amr.FULL:
                    hits.append(n-1)
                expected = 1 + (7*n)//25
                self.assertEqual(len(hits), expected)
                self.assertEqual(adaptive.high_frames, expected)
                self.assertEqual(fixed.high_frames, expected)
                self.assertEqual(adaptive.credit, (7*n % 25)/25)
        self.assertEqual(set(np.diff(hits)), {3, 4})
        # No risk query for fixed, startup or unaffordable frames.
        self.assertEqual(risk.call_count, 112)

    def test_low_risk_saves_credit_and_refreshes(self):
        schedule = amr.ResolutionSchedule()
        balances = {0: .28, 9: 2.8, 10: 2., 14: 3., 19: 3.}
        with patch.object(amr, 'map_risk', return_value=.1799):
            for i in range(41):
                shape = schedule.select(None, i)
                self.assertEqual(shape, (384, 512) if i % 10 else amr.FULL)
                if i in balances:
                    self.assertEqual(schedule.credit, balances[i])
        self.assertEqual(schedule.high_frames, 5)

    def test_new_view_spends_saved_credit_immediately_for_three_frames(self):
        schedule = amr.ResolutionSchedule()
        fixed = amr.ResolutionSchedule('fixed_interval')
        with patch.object(amr, 'map_risk', side_effect=lambda m, i: float(i >= 8)):
            hits = [i for i in range(25) if schedule.select(None, i) == amr.FULL]
        control = [i for i in range(25) if fixed.select(None, None) == amr.FULL]
        self.assertEqual(hits, [0, 8, 9, 10, 14, 17, 21, 24])
        self.assertEqual(control, [0, 3, 7, 10, 14, 17, 21, 24])
        self.assertEqual(schedule.credit, fixed.credit)

    def test_mixed_views_stay_within_budget_and_max_gap(self):
        schedule = amr.ResolutionSchedule()
        risks = np.random.default_rng(159).random(1000) < .25
        hits = []
        with patch.object(amr, 'map_risk', side_effect=lambda m, i: float(risks[i])):
            for i in range(len(risks)):
                if schedule.select(None, i) == amr.FULL:
                    hits.append(i)
                self.assertLessEqual(len(hits), 1 + (i+1)*7//25)
                self.assertTrue(0 <= schedule.credit <= 3.)
                self.assertLess(i - hits[-1], 10)
        self.assertEqual(schedule.high_frames, len(hits))

    def test_fixed_and_dense(self):
        fixed = amr.ResolutionSchedule('fixed_interval', '320x416', 3)
        dense = amr.ResolutionSchedule('dense_480')
        for i in range(100):
            self.assertEqual(fixed.select(None, None), (320, 416) if i%3 else amr.FULL)
            self.assertEqual(dense.select(None, None), amr.FULL)
        for args in [('wrong',), ('fixed_interval', '320x480'), ('fixed_interval', '320x416', True),
                     ('map_certified', '384x512', 0)]:
            with self.assertRaises(ValueError):
                amr.ResolutionSchedule(*args)

    def test_map_certification_reads_only_prior_evidence(self):
        frame = native_frame()
        m = NS(voxel_size=.04, state=OnlineSemanticState(.04, 'cpu', initial_blocks=1))
        self.assertEqual(amr.map_risk(m, frame), 1.)
        self.assertEqual(len(m.state.block_keys), 0)
        with patch.object(m.state, 'query', wraps=m.state.query) as query:
            amr.map_risk(m, frame)
        keys = torch.tensor(np.unique(query.call_args.args[0], axis=0))
        p = torch.zeros(len(keys), 20)
        p[:, 4] = 1.
        m.state.update(keys, p, 1, '1')
        self.assertEqual(amr.map_risk(m, frame), 0.)
        m.state.clear_ids(m.state.addresses(keys)[0])
        self.assertEqual(amr.map_risk(m, frame), 1.)

    def test_uncertified_thin_foreground_between_centers_tips_risk(self):
        # Ten tiles, one weak semantic margin. A one-pixel leg in another
        # tile should cross the trigger threshold even between grid centers.
        depth = np.full((16, 160), 2., np.float32)
        frame = NS(depth_m=depth, rgb_valid=np.ones_like(depth, bool),
                   K=np.diag([100., 100., 1.]), T_map_camera=np.eye(4))
        m = NS(voxel_size=.04, state=OnlineSemanticState(.04, 'cpu'))
        with patch.object(m.state, 'query', wraps=m.state.query) as query:
            self.assertEqual(amr.map_risk(m, frame), 1.)
        keys = torch.tensor(query.call_args.args[0])
        p = torch.zeros(10, 20)
        p[:, 0] = 1.
        p[0, :2] = torch.tensor([.55, .45])
        m.state.update(keys, p, 1, '1')
        self.assertEqual(amr.map_risk(m, frame), .1)
        for z in (0., np.nan, np.inf, 1.82):
            depth[:, 19] = z
            self.assertEqual(amr.map_risk(m, frame), .1)
        depth[:, 19] = 1.
        frame.rgb_valid[:, 19] = False
        self.assertEqual(amr.map_risk(m, frame), .1)
        frame.rgb_valid[:, 19] = True
        with patch.object(m.state, 'query', wraps=m.state.query) as query:
            self.assertEqual(amr.map_risk(m, frame), .2)
        query.assert_called_once()
        probes = torch.tensor(query.call_args.args[0])
        leg = probes[probes[:, 2] == 25]
        self.assertEqual(len(leg), 1)
        m.state.update(leg, p[1:2], 2, '2', weights=torch.tensor([.5]))
        self.assertEqual(amr.map_risk(m, frame), .2)
        m.state.update(leg, p[1:2], 3, '3', weights=torch.tensor([.5]))
        self.assertEqual(amr.map_risk(m, frame), .1)
        depth.fill(0.)
        self.assertEqual(amr.map_risk(m, frame), 0.)


class GridTests(unittest.TestCase):
    def test_preprocessors_share_dataset_and_keep_native_args(self):
        adapter = IRSAFrameModel.__new__(IRSAFrameModel)
        adapter.args = NS(validation_input_height=480, validation_input_width=640, tasks=('panoptic',))
        adapter.dataset = object()
        adapter.dataset_type = type(adapter.dataset)
        adapter._preprocessors = {amr.FULL: lambda sample: sample}
        built = []

        def build(args, dataset, phase, unused):
            self.assertIs(dataset, adapter.dataset)
            self.assertEqual((phase, args.tasks), ('test', ()))
            built.append((args.validation_input_height, args.validation_input_width))
            return lambda sample: sample

        imports = {'irsaformer.preprocessing': NS(get_preprocessor=build),
                   'nicr_mt_scene_analysis.data': NS(mt_collate=lambda items: items[0],
                                                      move_batch_to_device=lambda batch, device: batch)}
        frame = native_frame()
        with patch.dict(sys.modules, imports):
            for shape in (amr.FULL, *amr.LOW.values(), *amr.LOW.values(), amr.FULL):
                view = amr.inference_frame(frame, shape)
                batch = adapter.prepare(view)
                np.testing.assert_array_equal(batch['depth'], view.depth_m * 1000)
                self.assertEqual(batch['rgb'].shape, (*shape, 3))
        self.assertEqual(built, list(amr.LOW.values()))
        self.assertEqual(adapter.args.tasks, ('panoptic',))
        self.assertEqual((adapter.args.validation_input_height, adapter.args.validation_input_width), amr.FULL)

    def test_registration_and_input_ownership(self):
        frame = native_frame()
        before = input_binding(frame)
        self.assertIs(amr.inference_frame(frame, amr.FULL), frame)
        for shape in amr.LOW.values():
            sample = amr.inference_frame(frame, shape)
            self.assertEqual(sample.rgb.shape, (*shape, 3))
            self.assertEqual(sample.depth_m.shape, shape)
            self.assertEqual(set(np.unique(sample.depth_m)), {0., 1., 2.})
            self.assertFalse(sample.rgb_valid.all())
            np.testing.assert_allclose(sample.K[:2, 2], shape[::-1]*np.array([.5, .5]))
            np.testing.assert_array_equal(sample.T_map_camera, frame.T_map_camera)
            self.assertEqual(input_binding(frame), before)

    def test_grid_rollback_after_exception(self):
        embed = NS(img_size=amr.FULL, grid_size=(30, 40), num_patches=1200)
        controller = NS(_grid_size=(30, 40))
        net = NS(training=False, modules=lambda: [embed], mask_attention_controller=controller)
        for shape in amr.LOW.values():
            with self.assertRaises(ArithmeticError), inference_grid(net, shape):
                self.assertEqual((embed.img_size, embed.grid_size),
                                 (shape, tuple(n//16 for n in shape)))
                self.assertEqual(embed.num_patches, int(np.prod(shape))//256)
                self.assertEqual(controller._grid_size, embed.grid_size)
                raise ArithmeticError()
            self.assertEqual((embed.img_size, embed.grid_size, embed.num_patches), (amr.FULL, (30, 40), 1200))
            self.assertEqual(controller._grid_size, (30, 40))

    def test_rotary_buffer_and_metadata_restored_on_reuse(self):
        from unittest.mock import Mock
        cache = {}
        rotary = NS(feat_shape=(30, 40))
        rotary.update_feat_shape = lambda grid: setattr(rotary, 'feat_shape', grid)
        net = NS(training=False, modules=Mock(return_value=[rotary]))
        for _ in range(3):
            with inference_grid(net, (384, 512), cache):
                self.assertEqual(rotary.feat_shape, (24, 32))
            self.assertEqual(rotary.feat_shape, (30, 40))
        net.modules.assert_called_once()

    @patch.object(torch, 'autocast', cpu_amp)
    def test_each_grid_must_prove_fp16(self):
        net = EntryPoints()
        net.modules = lambda: []
        adapter = adapter_fixture(net)
        self.addCleanup(adapter.close)
        adapter.predict(tokens())
        for shape in amr.LOW.values():
            with net.pan.head.register_forward_hook(lambda module, args, out: out.float()):
                with self.assertRaisesRegex(RuntimeError, 'expected torch.float16'):
                    adapter.predict(tokens(), inference_shape=shape)
            adapter.predict(tokens(), inference_shape=shape)
        self.assertEqual(set(adapter._inference.verified_shapes), {amr.FULL, *amr.LOW.values()})
        self.assertEqual(set(adapter.inference_metadata['fp16_linear_hits_by_grid']),
                         {'480x640', '384x512', '320x416'})
        json.dumps(adapter.inference_metadata, allow_nan=False)
        for hits in adapter._inference.verified_shapes.values():
            self.assertEqual(len(hits), 8)
            self.assertTrue(all(hits.values()))

    def test_descriptor_grid_switches(self):
        capture = InstanceFeatureCapture.__new__(InstanceFeatureCapture)
        capture.native_grid, capture.modality, capture.n_prefix = (30, 40), 'rgbd', 5
        for shape in (amr.FULL, *amr.LOW.values(), amr.FULL):
            frame = NS(depth_m=np.zeros(shape))
            batch = dict(rgb=torch.empty(1, 3, *shape), depth=torch.empty(1, 1, *shape))
            capture.begin(frame, batch)
            n = int(np.prod(shape))//256
            capture._capture(None, None, ({'rgbd': torch.zeros(1, n+5, 1024)}, {}, {}))
            self.assertEqual(capture.features.shape, (shape[0]//16, shape[1]//16, 1024))
            self.assertEqual(capture.calls, 1)
            with self.assertRaisesRegex(ValueError, 'grid'):
                capture._capture(None, None, ({'rgbd': torch.zeros(1, n+6, 1024)}, {}, {}))

    def test_bilinear_semantics_and_invalid_mass(self):
        p = torch.tensor([[[[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]]]])
        valid = torch.ones((1, 2, 2), dtype=torch.bool)
        out, ok = amr.restore_semantics(p, valid, (4, 4))
        self.assertTrue(ok.all())
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(out[0, 0, 1, 1].item(), .625)
        valid[:, 1] = False
        out, ok = amr.restore_semantics(p, valid, (4, 4))
        self.assertEqual(out[0, 0, 1, 1].item(), .75)
        self.assertFalse(ok[:, -1].any() or out[:, :, -1].any())
        torch.testing.assert_close(out.sum(1), ok.float())
        with self.assertRaises(ValueError):
            amr.restore_semantics(p.half(), valid)

    def test_four_votes_not_numeric_label_interpolation(self):
        # The nearest corner has .36, the two adjacent 17s jointly have .48.
        mask = torch.tensor([[8001, 17], [17, 42]])
        self.assertEqual(amr.vote_instances(mask, (10, 10))[4, 4].item(), 17)
        self.assertEqual(amr.vote_instances(torch.tensor([[8, 9], [10, 11]]), (3, 3))[1, 1].item(), 8)
        self.assertEqual(amr.vote_instances(torch.tensor([[8, 0], [0, 11]]), (3, 3))[1, 1].item(), 0)

    def test_vote_against_integer_oracle(self):
        rng = np.random.default_rng(147)
        for h, w, H, W in ((2, 2, 7, 5), (3, 5, 6, 19), (8, 13, 12, 20), (1, 5, 4, 7)):
            mask = rng.integers(0, 6, (h, w))
            actual = amr.vote_instances(torch.tensor(mask), (H, W))
            for y, x in np.ndindex(H, W):
                votes = {}
                for j, i in np.ndindex(2, 2):
                    a, b = divmod((2*y+1)*h-H, 2*H)
                    c, d = divmod((2*x+1)*w-W, 2*W)
                    value = mask[min(h-1, max(0, a+j)), min(w-1, max(0, c+i))]
                    votes[value] = votes.get(value, 0) + (b if j else 2*H-b)*(d if i else 2*W-d)
                self.assertEqual(actual[y, x].item(), max(votes, key=votes.get))

    def test_direct_worker_binding_single_pass_host_and_device(self):
        frame = native_frame()
        worker = IRSADirect.__new__(IRSADirect)
        worker.shape, worker.exit_code, worker.sequence = amr.FULL, None, 0
        worker.torch, worker.log, worker._isolated_rng = torch, io.StringIO(), nullcontext
        worker.metadata = {'descriptor_source': 'fixture'}
        seen = []

        def predict(sample, *, inference_shape):
            self.assertEqual(sample.depth_m.shape, inference_shape)
            seen.append(inference_shape)
            p = torch.zeros(1, 20, *inference_shape)
            p[:, 4] = 1
            return dict(token_semantic_dense_softmax_scores_fullres=p, token_semantic_dense_idx_fullres=p.argmax(1))

        def finish(predicted, valid, sample):
            self.assertEqual(tuple(valid.shape), sample.depth_m.shape)
            mask = np.ones(sample.depth_m.shape, np.uint16)
            record = dict(is_thing=True, frame_instance_id=1, valid_pixels=mask.size)
            return mask, [record], {1: np.array([1.], np.float32)}

        worker.model = NS(prepare=lambda x: x, predict=predict)
        worker.feature_capture = NS(begin=lambda sample, batch: None, finish=finish, calls=1)
        with patch.object(torch.cuda, 'synchronize'):
            for i, shape in enumerate(amr.LOW.values()):
                if i:
                    device_output(worker, verify=True)
                prob, valid, msg = worker.predict(frame, inference_shape=shape)
                self.assertEqual(isinstance(prob, torch.Tensor), bool(i))
                self.assertEqual(tuple(prob.shape), (20, *amr.FULL))
                self.assertTrue(valid.all())
                self.assertEqual(msg['input_sha256'], input_binding(frame))
                self.assertEqual(msg['encoder_forward_calls'], 1)
                self.assertEqual(msg['sequence'], i)
                mask = worker.instance_output['frame_instance_id']
                self.assertEqual(mask.shape, amr.FULL)
                self.assertFalse(mask[~frame.rgb_valid | (frame.depth_m == 0)].any())
                self.assertEqual(msg['segments'][0]['valid_pixels'], int(mask.sum()))
        self.assertEqual(seen, list(amr.LOW.values()))


class BoundaryTests(unittest.TestCase):
    def test_depth_and_semantic_boundaries(self):
        depth = torch.ones(8, 16)
        depth[:, 11:] = 1.4
        p = torch.zeros(20, 8, 16)
        p[3, :, :6], p[4, :, 6:] = 1., 1.
        expected = torch.ones_like(depth)
        expected[:, [5, 6, 10, 11]] = .5
        torch.testing.assert_close(amr.fusion_weights(p, depth, False), expected, atol=0, rtol=0)
        self.assertTrue((amr.fusion_weights(p, depth, True) == 2).all())
        depth[2, 2] = float('nan')
        self.assertTrue((amr.fusion_weights(p, depth, False)[1:4, 1:4] == .5).all())

    def test_slope_and_depth_relative_occlusions(self):
        p = torch.zeros(20, 3, 5)
        p[3] = 1.
        # At 4 cm per pixel the 3x3 depth range on this wall is 8 cm.
        wall = (2. + .04 * torch.arange(5)).expand(3, 5)
        self.assertTrue((amr.fusion_weights(p, wall, False) == 1.).all())
        for z, jump, expected in ((1., .18, 1.), (1., .22, .5), (2.5, .25, 1.),
                                  (3., .26, 1.), (3., .32, .5)):
            with self.subTest(z=z, jump=jump):
                depth = torch.full((3, 5), z)
                depth[:, 3:] += jump
                self.assertEqual(amr.fusion_weights(p, depth, False)[1, 2].item(), expected)

    @staticmethod
    def project(high):
        # Test the actual projection and acceptance filters with a synthetic
        # native feature layer. Pixel x=0 must be rejected before gathering W.
        constants = NS(feature_array_num_elements=lambda: 20)
        stubs = {'nvblox_torch': NS(), 'nvblox_torch.constants': NS(constants=constants),
                 'nvblox_torch.mapper': NS(Mapper=None, QueryType=None),
                 'nvblox_torch.projective_integrator_types': NS(ProjectiveIntegratorType=None)}
        with patch.dict(sys.modules, stubs):
            mod = importlib.import_module('online_mapping')
        depth = torch.full((16, 16), 1.02)
        depth[:, 11:] = 1.4
        p = torch.zeros((20, 16, 16))
        p[3, :, :6] = 1.
        p[4, :, 6:] = 1.
        frame = NS(frame_id='1', timestamp_ns=1, depth_m=depth.numpy(), rgb_valid=np.ones((16, 16), bool),
                   K=np.diag([25.5, 25.5, 1]).astype(np.float32), T_map_camera=np.eye(4, dtype=np.float32),
                   nvblox_inputs=lambda: dict(depth=depth, pose=None, sensor=None, rgb=None, color_mask=None))
        blocks = torch.zeros(2, 8, 8, 8, 21)
        for x in (0, 3, 5, 6, 8, 10, 11, 13):
            blocks[x//8, x%8, 4, 1, :20] = p[:, 4, x]
            blocks[x//8, x%8, 4, 1, 20] = 1.
        layer = NS(clear=lambda: None, get_all_blocks=lambda: (
            list(blocks), [torch.tensor([i, 0, 3]) for i in range(2)]))
        native = NS(render_depth_image=lambda *args: depth)
        ignore = lambda *args, **kw: None
        m = mod.OnlineMapping.__new__(mod.OnlineMapping)
        m.mapper = NS(get_c_mapper=lambda: native, feature_layer_view=lambda i: layer,
                      add_depth_frame=ignore, add_color_frame=ignore, add_feature_frame=ignore)
        m.device, m.voxel_size, m.local_adaptation = torch.device('cpu'), .04, None
        m.policy = mod.ClearancePolicy(voxel_size_m=.04)
        m.pose_error_m, m.angular_error_rad = .02, .005
        m.state = OnlineSemanticState(.04, 'cpu')
        m._local = m.state._local
        m._last_timestamp_ns = m._last_frame_id = None
        with (patch.object(mod, 'constants', constants), patch.object(torch.cuda, 'synchronize'),
              patch.object(torch.cuda, 'current_stream'),
              patch.object(torch.ops.fast_perception_online, 'clear_depth_view_cache', create=True)):
            result = m.update(frame, p, torch.ones_like(depth, dtype=torch.bool),
                              audit=True, instance_trace=True, high_resolution=high)
        return frame, m.state, result['instance_projection']

    def test_weights_after_rejection_and_batched_instance_write(self):
        for high, semantic in ((False, [1., .5, .5, 1., .5, .5, 1.]), (True, [2.]*7), (None, [1.]*7)):
            frame, state, trace = self.project(high)
            keys = trace['voxel_indices']
            self.assertEqual(keys[:, 0].tolist(), [3, 5, 6, 8, 10, 11, 13])
            self.assertEqual(state.query(keys)['weight'].tolist(), semantic)
            self.assertEqual('weights' in trace, high is not None)
            votes = [2. if high else 1.]*len(keys)
            if high is not None:
                self.assertEqual(trace['weights'].tolist(), votes)
            mask = np.ones((16, 16), np.int64)
            mask[:, :7] = 2
            segments = [dict(frame_instance_id=i, dataset_label=5) for i in (1, 2)]
            for batched in (True, False):
                ids = OnlineInstances(state, {'min_voxels': 1})
                if batched:
                    install(ids)
                audit = ids.update(frame, mask, segments, trace, audit=True)['audit']
                self.assertEqual(audit['assigned_weights'].tolist(), votes)
                self.assertEqual(ids.export()['candidate_counts'][:, 0].tolist(), votes)
                self.assertEqual(ids._support, {1: 4, 2: 3})

    def test_invalid_weights_fail_before_mutating(self):
        frame, state, trace = self.project(False)
        ids = OnlineInstances(state)
        for bad in (torch.zeros(7), torch.ones(6), torch.ones(7).half(), torch.full((7,), float('nan'))):
            with self.assertRaisesRegex(ValueError, 'weight'):
                ids.update(frame, np.zeros((16, 16), np.int64), [], dict(trace, weights=bad))
        self.assertEqual(ids._step, 0)

    def test_native_feature_staging_patch_preserves_weight_option(self):
        import inspect
        from native_feature_inputs import install as stage
        stubs = {'nvblox_torch': NS(), 'nvblox_torch.constants': NS(constants=None),
                 'nvblox_torch.mapper': NS(Mapper=None, QueryType=None),
                 'nvblox_torch.projective_integrator_types': NS(ProjectiveIntegratorType=None)}
        with patch.dict(sys.modules, stubs):
            cls = importlib.import_module('online_mapping').OnlineMapping
        for reuse in (False, True):
            mapping = cls.__new__(cls)
            stage(mapping, reuse_image=reuse)
            self.assertIn('high_resolution', inspect.signature(mapping.update).parameters)
            with torch.autocast('cpu'), self.assertRaisesRegex(RuntimeError, 'FP32'):
                mapping.update(None, None, None, high_resolution=False)


if __name__ == '__main__':
    unittest.main()
