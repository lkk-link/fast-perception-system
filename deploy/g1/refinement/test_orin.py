"""Verify the onboard owner, precision gates and timing accounting without a model."""
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'deploy/g1/app'))
import bench_onboard_orin as bench
import orin_worker
from irsa_frame import IRSAOptions
from mc_amr import FULL, LOW
from test_irsa_inference import EntryPoints, adapter_fixture, cpu_amp, tokens
from test_mc_amr import native_frame


def options(*args):
    return bench.parse_args(['--run', str(bench.ROOT/'runs'/'orin_test'), '--input-dir', '.', *args])


class OnboardTests(unittest.TestCase):
    def test_profile_and_controls(self):
        args = options()
        self.assertTrue(args.fp16_irsa and args.vectorize_irsa_panoptic and args.prune_irsa_aux)
        self.assertFalse(args.rolling_main_map or args.fine_geometry or args.background_refinement)
        self.assertEqual((args.publish_side_cells, args.resolution_policy, args.low_res),
                         (75, 'map_certified', '384x512'))
        args = options('--rolling-main-map', '--low-res', '320x416', '--resolution-policy', 'fixed_interval',
                       '--fixed-interval', '5', '--no-fp16-irsa', '--no-prune-irsa-aux')
        self.assertEqual((args.rolling_main_map, args.low_res, args.fixed_interval), (True, '320x416', 5))
        self.assertFalse(args.fp16_irsa or args.prune_irsa_aux)
        self.assertTrue(args.vectorize_irsa_panoptic)

    @patch.object(torch, 'autocast', cpu_amp)
    def test_verified_probe_counts_per_shape(self):
        net = EntryPoints()
        net.modules = lambda: []
        adapter = adapter_fixture(net)
        self.addCleanup(adapter.close)
        opts = IRSAOptions()
        adapter.configure_inference(opts)
        for shape in (FULL, *LOW.values()):
            with self.assertRaisesRegex(RuntimeError, 'not verified'):
                orin_worker.checked_hits(adapter, shape, opts)
            adapter.predict(tokens(), inference_shape=shape)
            hits = orin_worker.checked_hits(adapter, shape, opts)
            self.assertEqual(len(hits), 8)
            self.assertTrue(all(hits.values()))
        for bad in ({'x': 1}, {**hits, 'mask_head.0': 0}, {f'other{i}': 1 for i in range(8)}):
            with patch.dict(adapter._inference.verified_shapes, {FULL: bad}):
                with self.assertRaisesRegex(RuntimeError, 'eight'):
                    orin_worker.checked_hits(adapter, FULL, opts)
        with self.assertRaises(RuntimeError):
            orin_worker.checked_hits(adapter, FULL, IRSAOptions(False))

    def test_explicit_fp32_control(self):
        adapter = adapter_fixture(EntryPoints())
        self.addCleanup(adapter.close)
        options = IRSAOptions(fp16_irsa=False)
        adapter.configure_inference(options)
        adapter.predict(tokens())
        self.assertEqual(orin_worker.checked_hits(adapter, FULL, options), {})

    def test_timing_skips_warmup_only_in_summary(self):
        rows = [dict(resolution=shape, blocks=10, capacity_blocks=12, supported_ids=7, cached_ids=1,
                     irsa_ms=v, model_ms=v, mapping_ms=v, instance_and_rolling_ms=v, query_ms=v, total_ms=v)
                for shape, v in (('480x640', 1000), ('384x512', 10), ('480x640', 20))]
        result = bench.summarize(rows, 1, 2)
        self.assertEqual(result['resolutions'], {'384x512': 1, '480x640': 1})
        self.assertEqual(result['timing']['total_ms']['mean'], 15)
        self.assertEqual(result['timing']['query_ms']['p95'], 19.5)
        for warmup, requested in ((3, 0), (1, 3)):
            with self.assertRaises(ValueError):
                bench.summarize(rows, warmup, requested)

    def test_read_native_packets_in_numeric_order(self):
        frame = native_frame()
        source = NS(glob=lambda pattern: [Path('10.npz'), Path('2.npz')])
        data = dict(**frame.wire_arrays(), frame_id=np.array('2'), timestamp_ns=np.int64(2))
        with patch.object(np, 'load') as load:
            load.return_value.__enter__.return_value = data
            received = list(bench.frames(NS(input_dir=source)))
            self.assertEqual([call.args[0].name for call in load.call_args_list], ['2.npz', '10.npz'])
            self.assertTrue(all(not call.kwargs['allow_pickle'] for call in load.call_args_list))
        np.testing.assert_array_equal(received[0].depth_m, frame.depth_m)

    @classmethod
    def setUpClass(cls):
        stubs = {'nvblox_torch': NS(), 'nvblox_torch.constants': NS(constants=None),
                 'nvblox_torch.mapper': NS(Mapper=None, QueryType=None),
                 'nvblox_torch.projective_integrator_types': NS(ProjectiveIntegratorType=None)}
        with patch.dict(sys.modules, stubs):
            cls.sim = importlib.import_module('run_sim_mapping')
            cls.local = importlib.import_module('local_runtime')

    def test_real_owner_routes_shapes_weights_and_rolls_after_vote(self):
        frame = native_frame()
        args = options('--rolling-main-map')
        args.freeze_startup_gc = args.recycle_native_features = False
        local = self.local.LocalRefinement(ROOT, 'cpu', args)
        self.addCleanup(local.close)
        events = []
        instances = NS(update=lambda *a, **kw: events.append('vote'))
        rolling = NS(advance=lambda *a: events.append('evict') or 3)
        mapping = NS(update=Mock(side_effect=lambda *a, **kw: {'instance_projection': {}}))
        worker = NS(model=Mock(), predict=Mock(return_value=(None, None, {})),
                    instance_output=dict(frame_instance_id=None, segments=[], descriptors={}))
        with patch.object(torch.cuda, 'synchronize'):
            for expected in (FULL, (384, 512)):
                stats, _, _, _ = self.sim.update(mapping, instances, worker, frame, local, rolling=rolling)
                worker.model.configure_inference.assert_called_with(IRSAOptions())
                self.assertEqual(worker.predict.call_args.kwargs['inference_shape'], expected)
                self.assertIs(mapping.update.call_args.kwargs['high_resolution'], expected == FULL)
                self.assertEqual(stats['evicted_blocks'], 3)
            local.resolution.policy = 'dense_480'
            self.sim.update(mapping, instances, worker, frame, local)
            self.assertIsNone(mapping.update.call_args.kwargs['high_resolution'])
            self.assertEqual(worker.predict.call_args.kwargs['inference_shape'], FULL)
        self.assertEqual(events, ['vote', 'evict', 'vote', 'evict', 'vote'])

    def test_owner_initializes_shared_adapter_and_closes_it_on_failure(self):
        args = options()
        fake = Mock()
        stubs = {'local_runtime': NS(LocalRefinement=Mock(side_effect=RuntimeError('setup failure'))),
                 'online_mapping': NS(OnlineMapping=Mock(return_value=NS(state=Mock(), device='cpu'))),
                 'run_sim_mapping': self.sim}
        with (patch.dict(sys.modules, stubs), patch.object(orin_worker, 'OnlineInstances'),
              patch.object(orin_worker, 'IRSADirect', return_value=fake) as direct,
              patch.object(orin_worker, 'online_adapter_path')):
            with self.assertRaisesRegex(RuntimeError, 'setup failure'):
                orin_worker.OrinWorker(args)
        direct.assert_called_once_with(args.run, FULL, instances=True)
        fake.model.configure_inference.assert_called_once_with(IRSAOptions())
        fake.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
