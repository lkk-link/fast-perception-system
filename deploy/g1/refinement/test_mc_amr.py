"""No weights or native extensions. Run python -B deploy/g1/refinement/test_mc_amr.py -v."""
import argparse
import contextlib
import importlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / path) for path in ('deploy/g1/app', 'deploy/g1/refinement', 'app', 'tools')]

import irsa_device_handoff
from batched_instance_evidence import install as batch_writes
from irsa_frame import FRAME_HW, INFERENCE_HW, IRSAFrameModel
from map_cube import VOXEL_SIZE_M
from mc_amr import MCAMR
from online_clearing import ClearancePolicy
from online_instance_features import InstanceFeatureCapture
from online_instances import OnlineInstances
from online_irsa import DESCRIPTOR_DIM
from online_irsa_direct import IRSADirect
from online_semantic_state import OnlineSemanticState
from rgbd_frame import RGBDFrame


def frame(t=0, depth=2.02, dz=0.):
    pose = np.eye(4)
    pose[2, 3] = dz
    return RGBDFrame(str(t), t * 10000000, np.zeros((*FRAME_HW, 3), np.uint8),
                     np.broadcast_to(np.float32(depth), FRAME_HW),
                     np.array([[404, 0, 320], [0, 404, 240], [0, 0, 1]]), pose)


def plane(device='cpu'):
    state = OnlineSemanticState(VOXEL_SIZE_M, device=device, initial_blocks=1)
    y, x = torch.meshgrid(torch.arange(8, 480, 16, device=device),
                          torch.arange(8, 640, 16, device=device), indexing='ij')
    anchors = torch.stack(((x + .5 - 320) / 200, (y + .5 - 240) / 200,
                           torch.full_like(x, 2.02, dtype=torch.float32)), 2).reshape(-1, 3)
    keys = (anchors / VOXEL_SIZE_M).floor().long()
    p = torch.zeros(len(keys), 20, device=device)
    p[:, 0] = 1
    state.update(keys, p, 0, 'plane', anchors=anchors)
    return state, OnlineInstances(state), keys


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.state, self.instances, self.keys = plane()
        self.amr = MCAMR('cpu')
        self.probe = self.amr.probe
        self.frame = frame()
        self.assertEqual(self.amr.choose(), FRAME_HW)
        self.amr.remember(self.frame, torch.tensor(self.frame.depth_m))

    def measure(self, current=None):
        with patch.object(self.state, 'addresses', side_effect=AssertionError('host lookup')):
            self.amr.enqueue(current or self.frame, self.state, self.instances, 7.)
        return self.probe.result.tolist()

    def test_sparse_ids_negative_misses_and_growth(self):
        self.assertEqual(self.probe.pixels.shape, (1200, 3))
        keys = torch.cat((self.keys, torch.tensor([[-900, -1, -8], [900, 0, 807]])))
        for allocate in (False, True):
            ids, found = self.state.addresses(keys, allocate=allocate)
            safe, actual = self.probe._lookup(self.state, keys)
            self.assertEqual(safe.dtype, torch.int64)
            self.assertTrue((safe >= 0).all())
            torch.testing.assert_close(actual, found)
            torch.testing.assert_close(safe[found], ids[found])
        self.assertEqual(self.measure(), [0., 0., 0.])
        self.assertEqual(self.measure(frame(depth=0)), [0., 0., 0.])

    def test_c2_semantic_instance_and_unknown(self):
        ids, _ = self.state.addresses(self.keys)
        self.state.weighted_sum[ids, 0] = .60
        self.state.weighted_sum[ids, 1] = .40
        self.assertEqual(self.measure(), [0., 1., 0.])
        self.state.weighted_sum[ids] = 0
        self.state.weighted_sum[ids, 4] = 1
        self.assertEqual(self.measure(), [0., 1., 0.])
        self.instances.candidate_ids[ids, 0] = 1
        self.instances.candidate_counts[ids, 0] = 1.
        self.assertEqual(self.measure(), [0., 0., 0.])
        self.instances.other_count[ids] = .75
        self.assertEqual(self.measure(), [0., 1., 0.])
        self.instances.other_count[ids] = 0
        self.state.weight[ids] = .99
        self.assertEqual(self.measure(), [0., 1., 0.])
        self.state.blocked[ids] = True
        self.assertEqual(self.measure(), [1., 0., 0.])
        self.assertEqual(self.amr.choose(), FRAME_HW)

    def test_instance_growth_lag_cannot_certify_missing_rows(self):
        ids = torch.tensor([0, 1, 1023], dtype=torch.int64)
        for size in (0, 1, 2):
            layer = NS(candidate_counts=torch.zeros(size, 3), other_count=torch.zeros(size))
            layer.candidate_counts[:, 0] = 1.
            supported = self.probe._instance_support(layer, ids, 1024)
            torch.testing.assert_close(supported, ids < size)

    def test_motion_compensation_and_dynamic_occlusion(self):
        self.assertEqual(self.measure(frame(depth=1.62, dz=.4))[2], 0.)
        self.measure()
        self.assertEqual(self.amr.choose(), INFERENCE_HW)
        d = self.frame.depth_m.copy()
        d[:, :64] = 1.1
        unknown, weak, changed = self.measure(frame(depth=d))
        self.assertAlmostEqual(unknown, .1)
        self.assertEqual(weak, 0.)
        self.assertAlmostEqual(changed, .1)
        self.assertEqual(self.amr.choose(), FRAME_HW)
        self.assertEqual(self.amr.weight, 2.)

    def test_stable_risky_and_alternating_budget(self):
        for risks in ([(0, 0, 0)], [(0, 1, 0)], [(0, 0, 0), (1, 0, 1)]):
            amr = MCAMR('cpu')
            high = []
            for i in range(400):
                amr.probe.result[:] = torch.tensor(risks[i % len(risks)])
                native = amr.choose() == FRAME_HW
                self.assertEqual(amr.weight, 2. if native else 1.)
                if native:
                    high.append(i)
                if (i + 1) % 25 == 0:
                    self.assertEqual(len(high), 6 * ((i + 1) // 25))
            self.assertEqual(high[0], 0)
            self.assertLessEqual(max(np.diff(high)), 8)
            self.assertEqual(amr.summary()['high_ratio'], .24)
            self.assertLessEqual(amr.summary()['probes'], 130)

    def test_reveal_advances_refresh_without_raising_budget(self):
        schedules = []
        for reveal in (False, True):
            amr = MCAMR('cpu')
            high = []
            for i in range(25):
                amr.probe.result.zero_()
                if reveal and i == 8:
                    amr.probe.result[2] = .1
                if amr.choose() == FRAME_HW:
                    high.append(i)
            schedules.append(high)
        stable, changed = schedules
        self.assertEqual(stable[:3], [0, 5, 9])
        self.assertEqual(changed[:3], [0, 5, 8])
        self.assertEqual(changed[3:], stable[3:])

    def test_probe_uses_last_render_even_across_skipped_frames(self):
        amr = MCAMR('cpu')
        depth = torch.empty(FRAME_HW)
        measured = []
        with patch.object(amr.probe, 'remember', wraps=amr.probe.remember) as remember, \
                patch.object(amr.probe, 'enqueue', wraps=amr.probe.enqueue) as enqueue:
            for i in range(100):
                amr.probe.result.fill_(float('nan'))
                amr.enqueue(self.frame, self.state, self.instances, 7.)
                self.assertEqual(enqueue.call_count, remember.call_count)
                amr.choose()
                if enqueue.call_count > len(measured):
                    measured.append(float(i % 2))
                    self.assertEqual(amr.previous_risk, (0., 0., measured[-1]))
                # Change the borrowed buffer immediately after returning it.
                depth.fill_(2.02 if i % 2 else 1.62)
                amr.remember(self.frame, depth)
                depth.zero_()
        self.assertGreater(len(measured), 20)
        self.assertLessEqual(len(measured), 35)
        self.assertEqual(amr.summary()['probes'], len(measured))
        self.assertEqual(amr.summary()['changed']['mean'], sum(measured) / len(measured))

    def test_new_object_in_last_three_low_frames(self):
        # A reveal just after the cold start spends the next refresh early.
        self.probe.result[:] = torch.tensor([1., 0., 0.])
        self.assertEqual(self.amr.choose(), FRAME_HW)
        self.probe.result.zero_()
        keys = self.keys[:32]
        slots, _ = self.state.addresses(keys)
        projection = dict(voxel_indices=keys, surface_anchor_world=self.state.surface_anchor_world[slots],
                          cleared_voxel_indices=keys[:0], reset_voxel_indices=keys[:0])
        mask = np.full(FRAME_HW, 7, dtype=np.int64)
        records = [dict(frame_instance_id=7, dataset_label=5)]
        batched = OnlineInstances(self.state)
        batch_writes(batched)
        for i in range(1, 8):
            self.assertEqual(self.amr.choose(), INFERENCE_HW)
            self.assertEqual(self.amr.weight, 1.)
            if i < 5:
                continue
            # No prior instance support. The first vote alone must suffice to
            # associate the next view, even this late in the low run.
            projection['evidence_weight'] = self.amr.weight
            for layer in (self.instances, batched):
                row = layer.update(frame(i), mask, records, projection, {7: [1., 0.]}, audit=True)
                match, = row['associations']
                self.assertEqual(match['global_id'], 1)
                self.assertEqual(match['confirmed'], i == 7)
                self.assertEqual(layer.objects[1]['confirmation_streak'], i - 4)
                self.assertTrue((row['audit']['assigned_weights'] == 1.).all())
                self.assertTrue((layer.candidate_counts[slots, 0] == i - 4).all())
                if i > 5:
                    self.assertEqual(match['geometry_probability'], 1.)
        self.assertEqual(self.amr.choose(), FRAME_HW)
        self.assertTrue((batched.export()['instance_id'] == 1).all())

    def test_weight_validation(self):
        for invalid in (0., -1., 2.01, float('inf'), float('nan')):
            with self.assertRaisesRegex(ValueError, 'evidence weight'):
                self.instances.update(self.frame, None, [], dict(evidence_weight=invalid))

    def test_fixed_interval_has_no_probe(self):
        with patch('mc_amr.MapProbe', side_effect=AssertionError('map access')):
            fixed = MCAMR('cpu', 'fixed_interval')
            for i in range(20):
                fixed.enqueue(None, None, None, None)
                self.assertEqual(fixed.choose(), FRAME_HW if i % 4 == 0 else INFERENCE_HW)
                self.assertEqual(fixed.weight, 2. if i % 4 == 0 else 1.)
                fixed.remember(None, None)
        self.assertEqual(fixed.summary()['high_ratio'], .25)
        with self.assertRaises(ValueError):
            MCAMR('cpu', 'misspelled')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_probe_with_sync_debugging(self):
        state, instances, _ = plane('cuda')
        amr = MCAMR('cuda')
        amr.choose()
        amr.remember(self.frame, torch.tensor(self.frame.depth_m, device='cuda'))
        original = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode('error')
            amr.enqueue(self.frame, state, instances, 7.)
        finally:
            torch.cuda.set_sync_debug_mode(original)
        torch.cuda.synchronize()
        self.assertEqual(amr.choose(), INFERENCE_HW)
        self.assertEqual(amr.previous_risk, (0., 0., 0.))


def mock_rope(shape):
    # Nonconstant coordinate values expose stale or corrupted cache entries.
    h, w = shape
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    phase = torch.stack((x, y, x/w, y/h), -1).reshape(-1, 4)
    return torch.cat((phase.sin(), phase.cos()), 1)


class MockIRSAFormer:
    """A sticky stage-0 RoPE plus live TokenEncoder, EoMT and decoder grid checks."""
    token_query_modality = 'rgbd'
    pid = 2**40

    def __init__(self, dynamic):
        self.grids = []
        self.encoder = NS(register_forward_hook=Mock())
        self.mask_attention_controller = NS(progress=14/25, build_mask=Mock(side_effect=self.build_mask))
        self.patch = NS(flatten=not dynamic, output_fmt='NHWC' if dynamic else 'NLC')
        self.rope = NS(feat_shape=None, get_embed=Mock(side_effect=mock_rope))
        self.backbone = NS(embed_dim=DESCRIPTOR_DIM, backbone_meta=self.meta,
                           set_input_size=self.set_size,
                           model=NS(dynamic_img_size=dynamic, patch_embed=self.patch, rope=self.rope))
        self.encoder.backbone = self.backbone
        if dynamic:
            self._encoder_backbone_refs = {'rgbd': self.backbone}
        self.set_size(*INFERENCE_HW, patch_height=16, patch_width=16)

    def meta(self):
        return dict(grid_size=self.patch.grid_size, patch_size=(16, 16), n_prefix_tokens=5)

    def build_mask(self, patch_tokens, grid_size):
        assert patch_tokens.shape[1] == grid_size[0] * grid_size[1]
        return torch.ones(1, 2, *grid_size, dtype=torch.bool)

    def set_size(self, h, w, *, patch_height, patch_width):
        self.patch.img_size = (h, w)
        self.patch.grid_size = (h // patch_height, w // patch_width)
        self.patch.num_patches = int(np.prod(self.patch.grid_size))
        if not self.backbone.model.dynamic_img_size:
            self.rope.feat_shape = self.patch.grid_size
            self.rope.pos_embed_cached = self.rope.get_embed(self.patch.grid_size)

    def __call__(self, batch, *, do_postprocessing):
        h, w = batch['rgb'].shape[2:]
        grid = h // 16, w // 16
        assert do_postprocessing and self.patch.img_size == (h, w)
        assert batch['depth'].shape == (1, 1, h, w)
        assert self.patch.grid_size == grid and self.patch.num_patches == np.prod(grid)
        resize = batch['_applied_preprocessing'][0][0]
        assert (resize['new_height'], resize['new_width']) == (h, w)
        if (h, w) == FRAME_HW:
            assert batch is self.original
        else:
            assert batch['rgb_fullres'] is batch['rgb']
        # Stricter than upstream: simulate a stage that reuses its first tensor.
        if getattr(self.backbone, '_rope', None) is None:
            self.backbone._rope = self.rope.get_embed(grid)
        assert self.backbone._rope.shape[0] == self.patch.num_patches
        if not self.backbone.model.dynamic_img_size:
            assert self.rope.feat_shape == grid
            assert self.rope.pos_embed_cached.shape[0] == self.patch.num_patches
        assert self.mask_attention_controller.progress == 14/25
        self.grids.append(grid)
        # Same physical quadrants at either grid. Reverse patch magnitudes
        # across resolutions to expose missing per-patch normalization.
        tokens = torch.zeros(1, 5 + self.patch.num_patches, DESCRIPTOR_DIM)
        patches = tokens[0, 5:].view(*grid, DESCRIPTOR_DIM)
        mid_y, mid_x = grid[0] // 2, grid[1] // 2
        scale = 8. if (h, w) == FRAME_HW else .125
        patches[:mid_y, :mid_x, 0] = patches[:mid_y, mid_x:, 2] = scale
        patches[mid_y:, :mid_x, 1] = patches[mid_y:, mid_x:, 3] = 1. / scale
        mask = self.mask_attention_controller.build_mask(tokens[:, 5:], self.meta()['grid_size'])
        assert mask.shape[2:] == grid
        hook, = self.encoder.register_forward_hook.call_args.args
        features = dict(rgbd=tokens, _encoder_meta={'rgbd': self.meta()})
        hook(self.encoder, (), (features, {}, {}))
        meta = features['_encoder_meta']['rgbd']
        assert tuple(g * p for g, p in zip(meta['grid_size'], meta['patch_size'])) == (h, w)
        scores = torch.zeros(1, 20, h, w)
        label = 4 if (h, w) == FRAME_HW else 5
        scores[:, label] = 3
        ids = torch.full((1, h, w), self.pid, dtype=torch.long)
        ids[:, :, 352 if w == 640 else 224:] += 1
        return dict(token_panoptic_segmentation=ids,
                    token_panoptic_score_dicts=[{self.pid: 1., self.pid+1: .9}],
                    token_panoptic_query_dicts=[{self.pid: 0, self.pid+1: 1}],
                    token_semantic_dense_softmax_scores_fullres=scores,
                    token_semantic_dense_idx_fullres=torch.full_like(ids, label))


def mock_worker(dynamic=True):
    worker = IRSADirect.__new__(IRSADirect)
    worker.torch, worker.log = torch, io.StringIO()
    worker._isolated_rng = contextlib.nullcontext
    worker.exit_code, worker.shape, worker.sequence = None, FRAME_HW, 0
    adapter = worker.model = IRSAFrameModel.__new__(IRSAFrameModel)
    model = adapter.model = MockIRSAFormer(dynamic)
    adapter.inference_hw = INFERENCE_HW
    adapter.dynamic_rope = {}
    adapter.delta_metadata = dict(backbone_name='mock')
    adapter.max_instances = model.pid
    adapter.config = NS(semantic_label_list=[None, NS(is_thing=True, class_name='chair')])
    model.original = dict(rgb=torch.zeros(1, 3, *FRAME_HW), depth=torch.ones(1, 1, *FRAME_HW),
                          _applied_preprocessing=[[dict(type='Resize', new_height=480, new_width=640)]])
    adapter.prepare = lambda _: model.original
    worker.feature_capture = InstanceFeatureCapture(adapter)
    worker.metadata = dict(descriptor_source=worker.feature_capture.metadata)
    return worker


class SwitchingTest(unittest.TestCase):
    @patch.object(torch.cuda, 'synchronize')
    def test_direct_default_after_native_frame(self, sync):
        worker = mock_worker()
        self.addCleanup(worker.close)
        sample = frame()
        worker.predict(sample, amr=MCAMR('cpu', 'fixed_interval'))
        # Private name missing on the next switch. Stage 0 recreates the
        # tensor, and the encoder's public reference identifies the backbone.
        model = worker.model.model
        del model.backbone._rope, model._encoder_backbone_refs
        probability, _, info = worker.predict(sample)
        self.assertEqual(model.grids, [(30, 40), (20, 26)])
        self.assertEqual(probability.shape, (20, *FRAME_HW))
        self.assertEqual(info['encoder_forward_calls'], 1)

    @patch.object(torch.cuda, 'synchronize')
    def test_same_instance_twenty_alternations(self, sync):
        for dynamic in (True, False):
            worker = mock_worker(dynamic)
            self.addCleanup(worker.close)
            if dynamic:
                irsa_device_handoff.install(worker, verify=True)
            model = worker.model.model
            controller = model.mask_attention_controller
            plan = MCAMR('cpu', 'fixed_interval')
            state, instances, keys = plane()
            slots, _ = state.addresses(keys)
            trace = dict(voxel_indices=keys, surface_anchor_world=state.surface_anchor_world[slots],
                         cleared_voxel_indices=keys[:0], reset_voxel_indices=keys[:0])
            for i in range(20):
                sample = frame(i)
                hw = FRAME_HW if i % 2 == 0 else INFERENCE_HW
                plan.choose = lambda: hw
                plan.weight = 2. if hw == FRAME_HW else 1.
                p, valid, info = worker.predict(sample, amr=plan)
                self.assertEqual(p.shape, (20, *FRAME_HW))
                self.assertTrue(valid.all())
                self.assertEqual(info['encoder_forward_calls'], 1)
                self.assertEqual(info['descriptor_count'], 2)
                self.assertEqual(info['inference_hw'], hw)
                out = worker.instance_output
                self.assertEqual(out['frame_instance_id'].shape, FRAME_HW)
                self.assertEqual(out['segments'][1]['panoptic_id'], 2**40 + 1)
                self.assertEqual(out['descriptor_source']['patch_grid_hw'], list(model.grids[-1]))
                expected_rope = mock_rope(model.grids[-1])
                cached = worker.model.dynamic_rope[hw] if dynamic else model.rope.pos_embed_cached
                torch.testing.assert_close(cached, expected_rope, rtol=0, atol=0)
                torch.testing.assert_close(model.backbone._rope, expected_rope, rtol=0, atol=0)
                # A shifting vertical boundary changes the physical area by
                # seven columns. The patch count and scale must cancel out.
                extra = 32 if hw == FRAME_HW else 25
                for identifier, area in ((1, [320, 320, extra, extra]), (2, [0, 0, 1, 1])):
                    expected = np.zeros(DESCRIPTOR_DIM, np.float32)
                    expected[:4] = area
                    np.testing.assert_allclose(out['descriptors'][identifier],
                                               expected / np.linalg.norm(expected), atol=1e-6)
                trace['evidence_weight'] = info['evidence_weight']
                row = instances.update(sample, out['frame_instance_id'], out['segments'],
                                       trace, out['descriptors'])
                self.assertEqual([a['global_id'] for a in row['associations']], [1, 2])
                self.assertEqual(row['active_objects'], 2 if i >= 2 else 0)
            self.assertEqual([o['observations'] for o in instances.objects.values()], [20, 20])
            self.assertIs(model.mask_attention_controller, controller)
            self.assertEqual(controller.build_mask.call_count, 20)
            self.assertEqual(model.grids, [(30, 40), (20, 26)] * 10)
            self.assertEqual(model.encoder.register_forward_hook.call_count, 1)
            if dynamic:
                self.assertEqual(set(worker.model.dynamic_rope), {FRAME_HW, INFERENCE_HW})
                self.assertEqual(model.rope.get_embed.call_count, 3)
            else:
                self.assertFalse(worker.model.dynamic_rope)


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep the deployment and evaluator entry points real. Only unavailable
        # native bindings are stubbed at import. Never run the evaluator bootstrap.
        stubs = {
            'nvblox_torch': NS(),
            'nvblox_torch.constants': NS(constants=NS(feature_array_num_elements=lambda: 20)),
            'nvblox_torch.mapper': NS(Mapper=None, QueryType=NS(OCCUPANCY=1)),
            'nvblox_torch.projective_integrator_types': NS(
                ProjectiveIntegratorType=NS(TSDF=0, OCCUPANCY=1)),
        }
        modules = patch.dict(sys.modules, stubs)
        modules.start()
        cls.addClassCleanup(modules.stop)
        cls.sim = importlib.import_module('run_sim_mapping')
        cls.runtime = importlib.import_module('local_runtime')
        with patch.object(sys, 'argv', ['td_evaluate.py', '--no-bootstrap']):
            cls.evaluator = importlib.import_module('td_evaluate')
        cls.profile = ROOT / 'deploy/g1/profile.json'

    def local(self, options):
        with patch.object(torch.ops, 'load_library'), patch.object(
                self.runtime, 'ResidentModels', side_effect=AssertionError('unexpected model')):
            local = self.runtime.LocalRefinement(ROOT, 'cpu', options)
        self.addCleanup(local.close)
        self.assertIsNone(local.models)
        self.assertIsNone(local.pool)
        return local

    def test_both_real_profile_loaders(self):
        # Stop evaluate_online at the first dataset read, after both the
        # whitelist and Namespace construction, before scratch files or IRSA.
        class EndOfConfig(Exception):
            pass

        options = self.sim.load_local_profile(self.profile)
        self.assertEqual(options.amr_mode, 'map_certified')
        self.assertTrue(options.batch_instance_evidence)
        self.assertFalse(options.background_refinement)
        manifest = Mock()
        manifest.read_text.return_value = '{"scenes":[]}'
        tsv = Mock()
        tsv.open.side_effect = EndOfConfig()
        namespace = Mock(side_effect=argparse.Namespace)
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(self.evaluator, 'TSV_PATH', tsv), \
                patch.object(self.evaluator, 'argparse', NS(Namespace=namespace)):
            with self.assertRaises(EndOfConfig):
                self.evaluator.evaluate_online(manifest, None, None)
        namespace.assert_called_once_with(**vars(options))
        local = self.local(argparse.Namespace(**namespace.call_args.kwargs))
        self.assertEqual(local.voxel_size, .04)
        # Optional control uses the same registered default, no file edit.
        alternate = Mock()
        profile = json.loads(self.profile.read_text(encoding='utf-8'))
        alternate.read_text.return_value = json.dumps(dict(profile, amr_mode='fixed_interval'))
        self.assertEqual(self.sim.load_local_profile(alternate).amr_mode, 'fixed_interval')
        alternate.read_text.return_value = '{"unregistered":true}'
        with self.assertRaisesRegex(ValueError, 'Unknown key'):
            self.sim.load_local_profile(alternate)

    def mapping(self):
        mapping = self.sim.OnlineMapping.__new__(self.sim.OnlineMapping)
        mapping.device, mapping.voxel_size = torch.device('cpu'), VOXEL_SIZE_M
        mapping.policy = ClearancePolicy(voxel_size_m=VOXEL_SIZE_M)
        mapping.pose_error_m, mapping.angular_error_rad = .02, .005
        mapping.state = OnlineSemanticState(VOXEL_SIZE_M, 'cpu', initial_blocks=1)
        mapping._local = mapping.state._local
        mapping._block_count = 0
        mapping._last_timestamp_ns = mapping._last_frame_id = None
        mapping.amr = mapping.local_adaptation = None
        native = mapping.mapper = Mock()
        native.get_c_mapper().render_depth_image.return_value = torch.full(FRAME_HW, 2.02)
        native.query_layer.side_effect = lambda q, points, mapper_id: torch.ones(len(points), 2)

        def project(features, pose, sensor, mask, mapper_id):
            self.assertEqual(features.shape, (*FRAME_HW, 20))
            self.assertEqual(mask.shape, FRAME_HW)
            # 8x8 distinct 4 cm surface cells at z=2.02, in block [0,0,6].
            block = torch.zeros(8, 8, 8, 21)
            block[:, :, 2, :20] = features[240, 320]
            block[:, :, 2, 20] = 1
            native.feature_layer_view(0).get_all_blocks.return_value = [block], [torch.tensor([0, 0, 6])]
        native.add_feature_frame.side_effect = project
        return mapping

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(torch.cuda, 'synchronize'))
        stack.enter_context(patch.object(torch.cuda, 'current_stream'))
        stack.enter_context(patch.object(torch.ops.fast_perception_online, 'clear_depth_view_cache',
                                         create=True))
        stack.enter_context(patch.object(torch.ops.fast_perception_feature_pool, 'recycle_feature_blocks',
                                         create=True, return_value=0))

    def send(self, tick, mapping, instances, worker, local):
        sample = frame(tick)
        inputs = dict(depth=torch.tensor(sample.depth_m), pose=torch.tensor(sample.T_map_camera),
                      rgb=torch.tensor(sample.rgb), color_mask=torch.tensor(sample.rgb_valid), sensor=None)
        with patch.object(RGBDFrame, 'nvblox_inputs', return_value=inputs):
            stats, info, _, _ = self.sim.update(mapping, instances, worker, sample, local)
        self.assertEqual(stats['accepted_voxels'], 64)
        self.assertEqual(mapping.mapper.add_depth_frame.call_count, 2 * (tick + 1))
        self.assertIs(mapping.mapper.add_depth_frame.call_args.args[0], inputs['depth'])
        return info

    def test_batched_resolution_weights_and_scene_reset(self):
        worker = mock_worker()
        self.addCleanup(worker.close)
        options = self.sim.load_local_profile(self.profile)
        options.freeze_startup_gc = False
        local = self.local(options)
        mapping = self.mapping()
        instances = OnlineInstances(mapping.state)
        local.start_pipeline(instances)
        first = self.send(0, mapping, instances, worker, local)
        self.assertEqual(first['inference_hw'], FRAME_HW)
        self.assertEqual(first['evidence_weight'], 2.)
        # Almost all of this synthetic map is unknown. The second frame
        # triggers an early refresh, then seven consecutive low frames.
        second = self.send(1, mapping, instances, worker, local)
        self.assertEqual(second['inference_hw'], FRAME_HW)
        self.assertFalse(instances.objects[1]['confirmed'])
        cell = torch.tensor([[3, 0, 50]])
        slot = mapping.state.addresses(cell)[0][0]
        for low in range(1, 8):
            info = self.send(low + 1, mapping, instances, worker, local)
            self.assertEqual(info['inference_hw'], INFERENCE_HW)
            self.assertEqual(info['evidence_weight'], 1.)
            # The mock moves one boundary voxel and flips the semantic
            # label. Two native votes beat three lows, but not five.
            self.assertTrue(instances.objects[1]['confirmed'])
            self.assertEqual(mapping.state.observation_count[slot], 2 + low)
            self.assertEqual(mapping.state.weight[slot], 4 + low)
            self.assertEqual(mapping.state.weighted_sum[slot, 4:6].tolist(), [4., low])
            self.assertEqual(instances.candidate_ids[slot].tolist(), [1, 2, 0])
            self.assertEqual(instances.candidate_counts[slot].tolist(), [4., low, 0.])
        self.assertEqual(worker.metadata['mc_amr']['high'], 2)
        # The evaluator retains this same worker across scenes.
        worker.sequence = 0
        new_map = self.mapping()
        info = self.send(0, new_map, OnlineInstances(new_map.state), worker, None)
        self.assertEqual(info['inference_hw'], FRAME_HW)
        self.assertEqual(worker.metadata['mc_amr']['low'], 0)
        self.assertIsNot(mapping.amr, new_map.amr)

    def test_fixed_mode_through_deployment(self):
        worker = mock_worker()
        self.addCleanup(worker.close)
        options = self.sim.load_local_profile(self.profile)
        options.amr_mode = 'fixed_interval'
        local = self.local(options)
        mapping = self.mapping()
        instances = OnlineInstances(mapping.state)
        with patch('mc_amr.MapProbe', side_effect=AssertionError('unexpected probe')):
            records = [self.send(i, mapping, instances, worker, local) for i in range(5)]
        sizes = [row['inference_hw'] for row in records]
        self.assertEqual(sizes, [FRAME_HW, INFERENCE_HW, INFERENCE_HW, INFERENCE_HW, FRAME_HW])
        self.assertEqual([row['evidence_weight'] for row in records], [2., 1., 1., 1., 2.])
        slot = mapping.state.addresses(torch.tensor([[3, 0, 50]]))[0][0]
        self.assertEqual(mapping.state.weighted_sum[slot, 4:6].tolist(), [4., 3.])
        self.assertEqual(instances.candidate_counts[slot].tolist(), [4., 3., 0.])


if __name__ == '__main__':
    unittest.main()
