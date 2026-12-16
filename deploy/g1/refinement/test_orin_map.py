"""CPU-only regression for T133. No IRSA weights or native extensions."""
import contextlib
import inspect
from pathlib import Path
import sys
import tempfile
from textwrap import dedent
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import test_mc_amr as fixtures  # sets paths and exposes the existing CPU stubs
from batched_instance_evidence import _REPLACEMENTS
from irsa_frame import FRAME_HW, MEDIUM_HW, INFERENCE_HW
from mc_amr import MCAMR, MapProbe
from online_instances import OnlineInstances
from online_semantic_state import OnlineSemanticState
from probe_k300 import ProbeK300
from rolling_main_map import RollingState, evidence_mib, SLOTS


class Resolutions(unittest.TestCase):
    def test_switches(self):
        for mode, hw in [('dense_480', FRAME_HW), ('uniform_384', MEDIUM_HW), ('uniform_320', INFERENCE_HW)]:
            amr = MCAMR('cpu', mode)
            for _ in range(5):
                self.assertEqual(amr.choose(), hw)
                self.assertEqual(amr.weight, 2. if hw == FRAME_HW else 1.)
                self.assertEqual(amr.probes, 0)
        for mode in ('fixed_interval', 'map_certified'):
            amr = MCAMR('cpu', mode, '384x512')
            if amr.probe:
                amr.probe.result.zero_()
            self.assertEqual([amr.choose(), amr.choose()], [FRAME_HW, MEDIUM_HW])
        with self.assertRaises(ValueError):
            MCAMR('cpu', low_res='bad')

    @patch.object(torch.cuda, 'synchronize')
    def test_medium_grid_rope_restore_and_pooling(self, sync):
        for dynamic in (True, False):
            worker = fixtures.mock_worker(dynamic)
            self.addCleanup(worker.close)
            for mode in ('uniform_384', 'dense_480', 'uniform_320', 'uniform_384'):
                p, valid, info = worker.predict(fixtures.frame(), amr=MCAMR('cpu', mode))
                self.assertTrue(valid.all())
                self.assertEqual(p.shape, (20, 480, 640))
                self.assertEqual(info['descriptor_count'], 2)
            self.assertEqual(worker.model.model.grids, [(24, 32), (30, 40), (20, 26), (24, 32)])
            self.assertEqual(worker.instance_output['frame_instance_id'][0, 279:281].tolist(), [1, 2])

    def test_batched_anchors(self):
        source = dedent(inspect.getsource(inspect.unwrap(OnlineInstances.update)))
        self.assertEqual([source.count(a) for a, _ in _REPLACEMENTS], [1]*5)


class Rolling(unittest.TestCase):
    def setUp(self):
        self.state = RollingState(.04, 'cpu')
        self.instances = OnlineInstances(self.state)

    def test_fixed_pool_401_moves(self):
        s, objects = self.state, self.instances
        def pointers():
            tensors = [getattr(s, name) for name in s.fields] + [
                s._gpu_block_keys, objects.candidate_ids, objects.candidate_counts, objects.other_count]
            return [t.data_ptr() for t in tensors]
        ptr = pointers()
        # Admit more unique coordinates than capacity without growing any storage.
        for i in range(401):
            center = (i*.32, 0., 0.)
            s.move(center, objects)
            keys = torch.cartesian_prod(torch.tensor([i + 8]), torch.arange(-3, 4), torch.arange(-3, 4))
            self.assertTrue(s.inside(keys.double(), torch.tensor(center, dtype=torch.float64)).all())
            slots, exists = s.block_ids(keys, allocate=True)
            self.assertTrue(exists.all())
            self.assertFalse(s.weight[slots*512].any())
            s.weight[slots*512] = 1.
            self.assertEqual(evidence_mib(s, objects), 668.1875)
            self.assertEqual(s.capacity_blocks, 8192)
            self.assertEqual(ptr, pointers())
            self.assertEqual(len(s.block_keys), len(s.block_to_slot))
        self.assertEqual(s.evicted + len(s.block_keys), 401*49)
        self.assertGreater(s.evicted, SLOTS)
        self.assertEqual(s._gpu_block_keys[:len(s.block_keys)].tolist(), list(map(list, s.block_keys)))
        self.assertTrue((s.weight[:len(s.block_keys)*512:512] == 1).all())
        with self.assertRaises(MemoryError):
            s._grow(SLOTS+1)
        self.assertEqual(evidence_mib(s, objects), 668.1875)

    def test_compaction_retains_live_ids_retires_dead_and_refreshes_cache(self):
        s, obj = self.state, self.instances
        blocks = torch.tensor([[-10, 0, 0], [0, 0, 0], [2, 0, 0]])
        s.block_ids(blocks, allocate=True)
        obj.next_id = 3
        obj.objects = {i: dict(global_id=i, status='active', confirmed=True, descriptor=[],
                               points_world=[[0., 0., 0.]]) for i in (1, 2)}
        obj.pending_reidentifications = {1: {}, 2: {}}
        obj._write(torch.tensor([0, 1, 1024]), torch.tensor([1, 2, 2]))
        obj.other_count[1024] = 3.
        for name in s.fields:
            getattr(s, name)[1024] = 1
        s.blocked[1024] = False
        probe = MapProbe('cpu')
        probe._lookup(s, blocks*8)
        self.assertEqual(s.move([2., 0., 0.], obj), 1)
        s.block_ids(torch.tensor([[5, 0, 0]]), allocate=True)
        ids, hit = probe._lookup(s, torch.tensor([[-80, 0, 0], [16, 0, 0], [40, 0, 0]]))
        self.assertEqual(hit.tolist(), [False, True, True])
        self.assertEqual(ids[1:].tolist(), [0, 1024])
        for name in s.fields:
            self.assertFalse(getattr(s, name)[1024:].any())
            if name != 'blocked':
                self.assertTrue((getattr(s, name)[0] == 1).all())
        self.assertFalse(obj.candidate_ids[1024:].any())
        self.assertEqual(obj.candidate_ids[0, 0], 2)
        self.assertEqual(obj.candidate_counts[0, 0], 1.)
        self.assertEqual(obj.other_count[0], 3.)
        self.assertEqual(obj._support[:3].tolist(), [0, 0, 1])
        self.assertEqual(set(obj.objects), {2})
        self.assertEqual(set(obj.pending_reidentifications), {2})
        self.assertEqual(obj.next_id, 3)
        restored = OnlineSemanticState.from_checkpoint(s.checkpoint(), device='cpu')
        copy = OnlineInstances.from_checkpoint(obj.checkpoint(), restored)
        self.assertEqual(copy.objects, obj.objects)
        self.assertEqual(copy._support[2], 1)
        self.assertEqual(s.move([20., 0., 0.], obj), 3)
        self.assertFalse(obj.objects)
        self.assertEqual(obj.next_id, 3)

    def test_closed_radius_and_native_layers(self):
        s = self.state
        with self.assertRaises(ValueError):
            RollingState(.05, 'cpu')
        blocks = np.asarray([[-12, 0, 0], [-11, 0, 0], [10, 0, 0], [11, 0, 0]])
        self.assertEqual(s.inside(blocks, np.zeros(3)).tolist(), [False, True, True, False])
        self.assertTrue(s.inside(blocks, np.array([.02, 0, 0]))[-1])
        s.move([0., 0., 0.], self.instances)
        trace = []
        mapper = Mock()
        mapper.feature_layer_view.return_value.clear.side_effect = lambda: trace.append('clear')
        def recycle(*args):
            trace.append('recycle')
            return 3
        def trim(native, i, x, y, z, radius):
            trace.append((i, radius))
            return 2
        with patch.object(torch.ops.fast_perception_feature_pool, 'recycle_feature_blocks',
                          create=True, side_effect=recycle), \
             patch.object(torch.ops.fast_perception_rolling, 'clear_outside_radius',
                          create=True, side_effect=trim), patch.object(torch.cuda, 'synchronize'):
            s.finish_native(mapper)
        self.assertEqual(trace, ['recycle', 'clear', (0, 3.5), (1, 3.5)])
        self.assertEqual((s.recycled, s.native_cleared), (3, 4))


class Block(torch.nn.Module):
    def __init__(self, i):
        super().__init__()
        self.i = i
        self.attn = NS(num_heads=16, head_dim=64)
        self.seen = []

    def forward(self, x, rope=None, attn_mask=None):
        self.seen.append((x, rope, attn_mask))
        return x + 1 if self.i == 20 else x


def fake_eva(grid):
    blocks = torch.nn.ModuleList(Block(i) for i in range(24))
    backbone = NS(embed_dim=1024, model=NS(blocks=blocks),
                  backbone_meta=lambda: dict(n_prefix_tokens=5, grid_size=grid))
    return NS(encoder=NS(backbone=backbone)), backbone, blocks


class K300(unittest.TestCase):
    def test_lengths_queries_rope_residual_dtype_and_removal(self):
        for grid, dtype in [((30, 40), torch.float16), ((24, 32), torch.float32)]:
            model, backbone, blocks = fake_eva(grid)
            n = grid[0]*grid[1]
            # Half-integer tile means plus one must be exactly representable in FP16.
            x = (torch.arange(n+5, dtype=dtype) % 512)[None, :, None].expand(1, -1, 64).contiguous()
            rope = backbone._rope = torch.arange(n).view(n, 1).expand(n, 128)
            probe = ProbeK300(model)
            tokens = x
            for i, block in enumerate(blocks):
                if i == 21:
                    torch.testing.assert_close(tokens, x+1, rtol=0, atol=0)
                    tokens = torch.cat((tokens, tokens[:, :9]), dim=1)
                if dtype == torch.float16:
                    tokens = block(tokens, rope=backbone._rope, attn_mask=None)
                else:
                    tokens = block(tokens, backbone._rope, None)
                seen, pos, mask = block.seen[0]
                self.assertEqual(seen.dtype, dtype)
                self.assertIsNone(mask)
                self.assertEqual(seen.shape[1], n + 5 if i < 2 else 305 if i <= 20 else n + 14)
                self.assertEqual(pos.shape[0], 300 if 2 <= i <= 20 else n)
                if i == 2:
                    self.assertTrue(torch.equal(seen[:, :5], x[:, :5]))
                    self.assertEqual(pos[:3, 0].tolist(), [0, 2, 4])
                    self.assertEqual(seen[0, 5, 0], 5 + (grid[1]+1)*.5)
                    if n == 768:
                        self.assertEqual(pos[156, 0], 6*32+10)
                        self.assertEqual(seen[0, 161, 0], 6*32+15)
            self.assertIs(backbone._rope, rope)
            self.assertEqual(probe.calls, 1)
            probe.close()
            self.assertIs(blocks[2](x, rope=rope), x)

    def test_reject_unexpected_native_path(self):
        model, backbone, blocks = fake_eva((30, 40))
        blocks[5].attn.head_dim = 32
        with self.assertRaises(ValueError):
            ProbeK300(model)
        blocks[5].attn.head_dim = 64
        probe = ProbeK300(model)
        self.addCleanup(probe.close)
        backbone._rope = torch.ones(1200, 128)
        with self.assertRaises(RuntimeError):
            blocks[2](torch.zeros(1, 1205, 64), rope=backbone._rope, attn_mask=torch.ones(1))


class WorkerIntegration(unittest.TestCase):
    def test_smoke_from_switching_to_csv_with_native_stubs(self):
        """Exercise the real frame loop, six boundaries, map commits and ten gated pairs."""
        import bench_onboard_orin as bench
        import orin_records as records
        import orin_worker as worker
        import project_paths
        helper = fixtures.PipelineTest('test_fixed_mode_through_deployment')
        # Only the native binding stubs are needed here. The evaluator suite
        # unloads its SciPy imports after its own tests and must not be reloaded.
        modules = patch.dict(sys.modules, {'td_evaluate': NS()})
        modules.start()
        self.addCleanup(modules.stop)
        self.addCleanup(helper.doClassCleanups)
        helper.setUpClass()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        mapping = helper.mapping()
        mapping.rolling = mapping.state = RollingState(.04, 'cpu')
        direct = fixtures.mock_worker()
        direct.k300 = None
        net = direct.model.model
        net.backbone.model.blocks = torch.nn.ModuleList(Block(i) for i in range(24))
        original = type(net).__call__
        def forward(model, batch, **kwargs):
            x = torch.zeros(1, 2, 1)
            for block in model.backbone.model.blocks:
                x = block(x)
            return original(model, batch, **kwargs)
        net.forward = forward
        options = helper.sim.load_local_profile(helper.profile)
        options.freeze_startup_gc = False
        spec = list(bench.plan(bench.parse(['--suite', 'smoke', '--rolling-main-map'])))[-1]
        spec['input'] = 'stub'
        def inputs(sample):
            return dict(depth=torch.tensor(sample.depth_m), pose=torch.tensor(sample.T_map_camera),
                        rgb=torch.tensor(sample.rgb), color_mask=torch.tensor(sample.rgb_valid), sensor=None)
        with contextlib.ExitStack() as stack:
            tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=records.APP))
            root = Path(tmp)
            folder = root / 'smoke'
            records.prepare(folder, spec)
            for ctx in (patch.object(project_paths, 'ROOT', root),
                        patch('online_irsa_direct.IRSADirect', return_value=direct),
                        patch('online_mapping.OnlineMapping', return_value=mapping),
                        patch('run_sim_mapping.load_local_profile', return_value=options),
                        patch('stream_map_output.query_snapshot', return_value={'score': np.ones(1)}),
                        patch('local_runtime.LocalRefinement.query', side_effect=lambda arrays: arrays),
                        patch.object(torch, 'autocast', return_value=lambda f: f),
                        patch.object(torch.cuda, 'Event', side_effect=lambda **kw: Mock(elapsed_time=lambda e: .5)),
                        patch.object(torch.cuda, 'reset_peak_memory_stats'),
                        patch.object(torch.cuda, 'memory_allocated', return_value=0),
                        patch.object(torch.cuda, 'memory_reserved', return_value=0),
                        patch.object(torch.cuda, 'max_memory_allocated', return_value=0),
                        patch.object(torch.ops, 'load_library'),
                        patch.object(torch.ops.fast_perception_rolling, 'clear_outside_radius',
                                     create=True, return_value=0),
                        patch.object(type(net), '__call__', forward),
                        patch.object(fixtures.RGBDFrame, 'nvblox_inputs', inputs),
                        patch.object(worker, 'frames', return_value=(fixtures.frame(i) for i in range(10)))):
                stack.enter_context(ctx)
            previous = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
            stack.callback(torch.set_float32_matmul_precision, previous[0])
            stack.callback(setattr, torch.backends.cudnn, 'allow_tf32', previous[1])
            worker.run(folder)
            report = records.summarize_csv(folder, spec)
            self.assertEqual(report['selected_res'], {'480x640': 5, '320x416': 5})
            self.assertEqual(report['evidence_pool_mib']['maximum'], 668.1875)
            self.assertEqual(report['measured'], 10)
            self.assertEqual(mapping.mapper.add_depth_frame.call_count, 20)
            self.assertEqual(len(net.grids), 26)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
