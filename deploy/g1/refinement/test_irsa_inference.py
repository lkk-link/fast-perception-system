"""CPU tensor/contract tests. No checkpoints, IRSA initialization or CUDA required.

Run with python -B deploy/g1/refinement/test_irsa_inference.py -v.
diagnose_aux_pruning also accepts the inputs of an existing, unpruned eval
decoder (before its forward_pre_hook). It never reruns the encoder.
"""
import argparse
from contextlib import ExitStack
import importlib
from itertools import product
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'app'))

from batched_instance_evidence import install as batch_evidence
from irsa_frame import IRSAFrameModel, IRSAInference, IRSAOptions, _drop_auxiliary_skips
from irsa_panoptic import assemble_panoptic, panoptic_inference
from online_instances import OnlineInstances
from refinement_options import add_options


@torch.inference_mode()
def diagnose_aux_pruning(mask, panoptic, x, skips, batch):
    """Compare both main outputs on the very same tokens, before postprocessing."""
    if mask.training or panoptic.training:
        raise ValueError('Use eval mode for the decoder diagnostic')

    def measure():
        with patch.object(mask, 'compute_mask_logits', wraps=mask.compute_mask_logits) as logits:
            masks, side_masks = mask(x, skips, batch, do_postprocessing=False)
            classes, side_classes = panoptic(x, skips=skips, batch=batch, do_postprocessing=False)
        return logits.call_count, (masks, classes), (len(side_masks), len(side_classes))

    before, original, sides = measure()
    with ExitStack() as hooks:
        for decoder in (mask, panoptic):
            hooks.enter_context(decoder.register_forward_pre_hook(_drop_auxiliary_skips, with_kwargs=True))
        after, pruned, remaining = measure()
    errors = [(a - b).abs().max().item() for a, b in zip(original, pruned)]
    print(f'compute_mask_logits {before} -> {after}, auxiliary {sides} -> {remaining}, '
          f'mask_max_abs={errors[0]}, panoptic_max_abs={errors[1]}', flush=True)
    if not (before > after == 1 and min(sides) > 0 and remaining == (0, 0)):
        raise AssertionError('Expected both auxiliary branches to be removed, and one main mask call')
    for a, b in zip(original, pruned):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def post_config(overlap=.5):
    return NS(_classes_is_thing=(False, True, False), _mask_threshold=.5,
              _mask_pixel_threshold=.5, _overlap_threshold=overlap,
              max_instances_per_category=100)


def reference(post, masks, scores, labels):
    """Independent NumPy oracle using one mask at a time in original query order."""
    masks, scores, labels = (t.numpy() for t in (masks, scores, labels))
    kept = np.flatnonzero(scores > post._mask_threshold)
    output = np.zeros(masks.shape[1:], np.int64)
    ids, confidence, source, stuff = {}, {}, {}, {}
    if len(kept):
        winners = np.argmax(scores[kept, None, None] * masks[kept], axis=0)
        for k, q in enumerate(kept):
            original = masks[q] >= post._mask_pixel_threshold
            won = winners == k
            intersection = won & original
            if not intersection.any() or int(won.sum()) / int(original.sum()) < post._overlap_threshold:
                continue
            label = int(labels[q])
            if label in stuff:
                output[intersection] = stuff[label]
                continue
            segment = len(ids)
            pid = (label + 1) * post.max_instances_per_category + segment
            ids[pid], confidence[pid], source[pid] = segment, float(scores[q]), int(q)
            if not post._classes_is_thing[label]:
                stuff[label] = pid
            output[intersection] = pid
    return torch.from_numpy(output), ids, confidence, source


class PanopticTests(unittest.TestCase):
    def compare(self, post, masks, scores, labels):
        inputs = (torch.as_tensor(masks, dtype=torch.float32),
                  torch.as_tensor(scores, dtype=torch.float32), torch.as_tensor(labels, dtype=torch.long))
        expected = reference(post, *inputs)
        actual = assemble_panoptic(post, *inputs)
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        for got, want in zip(actual[1:], expected[1:]):
            self.assertEqual(list(got.items()), list(want.items()))
        return actual

    def test_order_ties_stuff_first_score_and_query(self):
        masks = [[[1, 1, 1, 1, 1, 1]], [[1, 0, 0, 0, 0, 0]], [[0, 1, 0, 0, .5, 0]],
                 [[0, 0, 1, 0, 0, 0]], [[0, 0, 0, 1, 0, 0]], [[0, 0, 0, 0, 1, 0]],
                 [[0, 1, 0, 0, 0, 0]]]
        image, ids, scores, queries = self.compare(
            post_config(), masks, [.5, .75, .75, 1., .875, .75, .75], [1, 0, 1, 0, 1, 2, 1])
        self.assertEqual(image.tolist(), [[100, 201, 100, 202, 303, 0]])
        self.assertEqual(ids, {100: 0, 201: 1, 202: 2, 303: 3})
        self.assertEqual(scores[100], .75)
        self.assertEqual(queries, {100: 1, 201: 2, 202: 4, 303: 5})

    def test_exact_ratio_uses_all_won_pixels_and_no_reassignment(self):
        masks = [[[.5, .5, .5, 0]], [[0, 1, 1, 0]]]
        # First query wins 2, intersects 1, and had 3 pixels above threshold.
        for threshold, first in ((2/3, 200), (math.nextafter(2/3, 1.), 0)):
            image = self.compare(post_config(threshold), masks, [1., 1.], [1, 2])[0]
            self.assertEqual(image[0, 0], first)
        image = self.compare(post_config(), [[[1, .5, .5, .5]], [[.5, 1, 1, 1]]],
                             [1., 1.], [0, 1])[0]
        self.assertEqual(image.tolist(), [[0, 200, 200, 200]])
        # First query has both areas nonzero but no intersection.
        image = self.compare(post_config(), [[[.49, .5]], [[.5, 1.]]], [1., .75], [0, 1])[0]
        self.assertEqual(image.tolist(), [[0, 200]])

    def test_empty_and_randomized_differential(self):
        self.compare(post_config(), torch.empty(0, 2, 4), [], [])
        self.compare(post_config(), torch.ones(3, 2, 4), [0, .5, .1], [0, 0, 1])
        self.compare(post_config(), torch.zeros(3, 2, 4), [1, 1, 1], [0, 0, 1])
        gen = torch.Generator().manual_seed(139)
        for i in range(200):
            n = i % 17 + 1
            post = post_config((0., .3, .5, .8, 1.)[i % 5])
            masks = torch.rand((n, 9, 7), generator=gen).transpose(1, 2)
            scores = torch.rand(n, generator=gen)
            if i % 2:
                masks, scores = (masks * 4).round() / 4, (scores * 4).round() / 4
            else:
                post._mask_threshold, post._mask_pixel_threshold = .8, .1
            self.compare(post, masks, scores, torch.randint(3, (n,), generator=gen))

    def test_480x640_without_per_query_scalar_reads(self):
        gen = torch.Generator().manual_seed(58)
        post = post_config(.15)
        masks = torch.rand(12, 480, 640, generator=gen)
        scores = torch.linspace(.65, 1., 12)
        labels = torch.arange(12) % 3
        expected = reference(post, masks, scores, labels)
        self.assertTrue(expected[1])
        with patch.object(torch.Tensor, 'item', side_effect=AssertionError('scalar synchronization')):
            actual = assemble_panoptic(post, masks, scores, labels)
        self.assertTrue(torch.equal(actual[0], expected[0]))
        self.assertEqual(actual[1:], expected[1:])

    def test_shared_semantics_and_fullres(self):
        post = post_config()
        batch = {'frame': 9}
        out = {'token_mask_probs': torch.ones(2, 1, 3, 4)}
        data = (torch.ones(2, 1, 3), ())

        def semantic(owner, args, frame, *, out_dict):
            self.assertIs(owner, post)
            self.assertIs(args, data)
            self.assertIs(frame, batch)
            out_dict.update(token_semantic_segmentation_score=torch.tensor([[.9], [.5]]),
                            token_semantic_segmentation_idx=torch.tensor([[1], [2]]))
            return out_dict

        def resize(image, *, valid_region_slices, shape, mode):
            self.assertEqual((shape, mode), ((2, 6), 'nearest'))
            return image[:, valid_region_slices, 1:].repeat_interleave(2, dim=2)

        post._crop_to_valid_region_and_resize_prediction = resize
        imports = {
            'nicr_mt_scene_analysis.model.postprocessing.token_based':
                NS(TokenSemanticPostprocessing=NS(_postprocess_inference=semantic)),
            'nicr_mt_scene_analysis.data.preprocessing.resize':
                NS(get_fullres_key=lambda key: key + '_fullres',
                   get_valid_region_slices_and_fullres_shape=lambda b, key: (slice(1, 3), (2, 6))),
        }
        with patch.dict(sys.modules, imports):
            self.assertIs(panoptic_inference(post, data, batch, out_dict=out), out)
        full = out['token_panoptic_segmentation_fullres']
        self.assertEqual(full.shape, (2, 2, 6))
        self.assertTrue((full[0] == 200).all() and (full[1] == 0).all())
        self.assertEqual(out['token_panoptic_query_dicts'], [{200: 0}, {}])
        self.assertEqual(out['token_panoptic_id_dicts'], [{200: 0}, {}])
        self.assertEqual(out['token_panoptic_score_dicts'], [{200: float(np.float32(.9))}, {}])


def linear():
    op = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        op.weight.copy_(torch.eye(4))
    return op


def tokens():
    patches = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4) / 16
    queries = torch.eye(4)[None, :2]
    skips = {i: {'rgbd': patches + i, '_extra_tokens': {'rgbd': queries + i}} for i in range(4)}
    return {'rgbd': patches}, skips, {'rgbd': queries}


class DecoderOps(nn.Module):
    """Tensor fixture for the two raw decoder call signatures, not an IRSA checkpoint."""
    def __init__(self, mask):
        super().__init__()
        if mask:
            self.mask_head = nn.Sequential(linear())
        else:
            self.head = linear()
            self.postprocessing = NS(_postprocess_inference=lambda: None)
        self.eval()

    def compute_mask_logits(self, queries, patches, grid):
        logits = torch.einsum('bqd,bpd->bqp', self.mask_head(queries), patches)
        return logits.unflatten(-1, grid)

    def _forward_training(self, x, skips):
        features, _, queries = x
        main = self.compute_mask_logits(queries['rgbd'], features['rgbd'], (2, 2))
        side = tuple(self.compute_mask_logits(s['_extra_tokens']['rgbd'], s['rgbd'], (2, 2))
                     for s in skips.values())
        return main, side

    def _forward_inference(self, x, skips):
        if hasattr(self, 'head'):
            return self.head(x[2]['rgbd']), tuple(self.head(s['_extra_tokens']['rgbd']) for s in skips.values())
        raw = self._forward_training(x, skips)
        self.before_resize = raw[0].dtype, torch.is_autocast_enabled('cpu')
        return raw

    def forward(self, x, skips, batch, do_postprocessing=True):
        return self._forward_inference(x, skips)


class EntryPoints:
    """Exercise actual linear hooks under a CPU substitute for the CUDA context."""
    training = False
    token_query_modality = 'rgbd'

    def __init__(self):
        self.mask, self.pan = DecoderOps(True), DecoderOps(False)
        self.decoders = {'mask_decoder': self.mask, 'panoptic_decoder': self.pan}
        self.blocks = {i: NS(attn=NS(proj=linear()), mlp=NS(fc1=linear())) for i in (0, 21, 23)}
        self._encoder_backbone_refs = {'rgbd': NS(model=NS(blocks=self.blocks))}
        self.controller = self.mask.compute_mask_logits
        self.controller_calls = 0
        self.encoder = nn.Identity().eval()
        self.encoder.forward = self.encode

    def encode(self, x):
        hidden = x[0]['rgbd']
        for block in self.blocks.values():
            hidden = block.mlp.fc1(block.attn.proj(hidden))
        self.controller(x[2]['rgbd'], hidden, (2, 2))
        self.controller_calls += 1
        return {'rgbd': hidden}, x[1], x[2]

    def __call__(self, batch, do_postprocessing):
        with torch.amp.autocast('cpu', enabled=False):
            x = self.encoder(batch)
            return self.mask(x, x[1], {}), self.pan(x, skips=x[1], batch={})


def cpu_amp(device, *, dtype, enabled):
    if (device, dtype, enabled) != ('cuda', torch.float16, True):
        raise AssertionError('Expected inner CUDA FP16 autocast request')
    return torch.amp.autocast('cpu', dtype=dtype)


def adapter_fixture(net):
    adapter = IRSAFrameModel.__new__(IRSAFrameModel)
    adapter.model, adapter._inference, adapter.inference_metadata = net, None, {}
    return adapter


class InferenceTests(unittest.TestCase):
    def test_prune_diagnostic(self):
        x = tokens()
        mask, pan = DecoderOps(True), DecoderOps(False)
        print('Synthetic CPU decoder inputs', end='  ')
        diagnose_aux_pruning(mask, pan, x, x[1], {})
        self.assertEqual(len(x[1]), 4)
        self.assertEqual(len(mask(x, x[1], {})[1]), 4)

    @patch.object(torch, 'autocast', cpu_amp)
    def test_all_switches_and_first_frame_proof(self):
        adapter = adapter_fixture(EntryPoints())
        self.addCleanup(adapter.close)
        net, x = adapter.model, tokens()
        original = net.encoder.forward
        for amp, prune, vector in product((False, True), repeat=3):
            options = IRSAOptions(amp, prune, vector)
            with self.subTest(options=options):
                adapter.configure_inference(options)
                before = net.controller_calls
                for _ in range(2):
                    (mask, mask_aux), (head, head_aux) = adapter.predict(x)
                    self.assertEqual(net.mask.before_resize, (torch.float32, False))
                    for output in (mask, head, *mask_aux, *head_aux):
                        self.assertEqual(output.dtype, torch.float32)
                    self.assertFalse(torch.is_autocast_enabled('cpu'))
                    self.assertEqual((len(mask_aux), len(head_aux)), (0, 0) if prune else (4, 4))
                    self.assertEqual(len(x[1]), 4)
                    postprocess = net.pan.postprocessing._postprocess_inference
                    self.assertEqual(getattr(postprocess, '__func__', None) is panoptic_inference, vector)
                    hits = adapter.inference_metadata['fp16_linear_hits']
                    self.assertEqual(len(hits), 8 if amp else 0)
                    if amp:
                        self.assertEqual(hits['mask_head.0'], 1 if prune else 5)
                        self.assertTrue(all(hits.values()))
                    self.assertFalse(net.mask.mask_head[0]._forward_hooks)
                    adapter.configure_inference(options)
                self.assertEqual(net.controller_calls, before + 2)
                self.assertFalse(net.pan.head._forward_hooks)
        adapter.close()
        self.assertIs(net.encoder.forward, original)
        self.assertNotIn('_forward_training', vars(net.mask))
        self.assertNotIn('_forward_inference', vars(net.pan))
        self.assertFalse(net.mask._forward_pre_hooks or net.pan._forward_pre_hooks)

    @patch.object(torch, 'autocast', cpu_amp)
    def test_gate_wrong_dtype_zero_hits_and_exception_cleanup(self):
        net = EntryPoints()
        adapter = adapter_fixture(net)
        self.addCleanup(adapter.close)
        with net.pan.head.register_forward_hook(lambda module, args, out: out.float()):
            with self.assertRaisesRegex(RuntimeError, 'panoptic_decoder.head expected torch.float16'):
                adapter.predict(tokens())
        self.assertFalse(net.pan.head._forward_hooks)
        self.assertFalse(torch.is_autocast_enabled('cpu'))
        # Even a successful EoMT mask call cannot fake a hit on the main head.
        with patch.object(net.mask, '_forward_inference', return_value=(torch.ones(1), ())):
            with self.assertRaisesRegex(RuntimeError, 'never reached: mask_head.0'):
                adapter.predict(tokens())
        with patch.object(net.blocks[21].attn, 'proj', nn.Identity()):
            with self.assertRaisesRegex(RuntimeError, 'blocks.21.attn.proj'):
                adapter.predict(tokens())
        adapter.predict(tokens())
        self.assertTrue(all(adapter.inference_metadata['fp16_linear_hits'].values()))

    def test_instance_isolation_rollback_and_training(self):
        net, other = EntryPoints(), EntryPoints()
        original = net.encoder.forward
        with patch.object(net.pan.postprocessing, '_postprocess_inference', None):
            with self.assertRaisesRegex(RuntimeError, 'postprocessing entry'):
                IRSAInference(net, IRSAOptions())
        self.assertIs(net.encoder.forward, original)
        self.assertFalse(net.mask._forward_pre_hooks or net.pan._forward_pre_hooks)
        patches = IRSAInference(net, IRSAOptions())
        self.addCleanup(patches.close)
        self.assertFalse(other.mask._forward_pre_hooks or other.pan._forward_pre_hooks)
        net.mask.train()
        x = tokens()
        self.assertEqual(len(net.mask(x, x[1], {})[1]), 4)
        self.assertIsNone(other.pan.postprocessing._postprocess_inference())


class ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stubs = {
            'nvblox_torch': NS(), 'nvblox_torch.constants': NS(constants=None),
            'nvblox_torch.mapper': NS(Mapper=None, QueryType=None),
            'nvblox_torch.projective_integrator_types': NS(ProjectiveIntegratorType=None),
        }
        with patch.dict(sys.modules, stubs):
            cls.mapping = importlib.import_module('online_mapping')
            cls.runtime = importlib.import_module('local_runtime')

    def test_profile_to_worker(self):
        parser = argparse.ArgumentParser()
        add_options(parser)
        profile = json.loads((ROOT / 'deploy/g1/profile.json').read_text(encoding='utf-8'))
        defaults = vars(parser.parse_args([]))
        for key in vars(IRSAOptions()):
            self.assertIs(defaults[key], True)
            self.assertIs(profile[key], True)
            with self.assertRaisesRegex(ValueError, key):
                IRSAOptions(**{key: 'false'})
        options = argparse.Namespace(**(defaults | profile | dict(recycle_native_features=False,
                                      fp16_irsa=False, vectorize_irsa_panoptic=False)))
        runtime = self.runtime.LocalRefinement(ROOT, 'cpu', options)
        self.addCleanup(runtime.close)
        adapter = adapter_fixture(EntryPoints())
        self.addCleanup(adapter.close)
        worker = NS(model=adapter, predict=adapter.predict)
        precision = torch.get_float32_matmul_precision()
        runtime.predict_frame(worker, tokens())
        self.assertEqual(torch.get_float32_matmul_precision(), precision)
        self.assertEqual(adapter._inference.options, IRSAOptions(False, True, False))
        options.fp16_irsa, options.bf16_irsa_encoder, options.tf32_irsa = True, True, False
        with self.assertRaisesRegex(ValueError, 'BF16'):
            self.runtime.LocalRefinement(ROOT, 'cpu', options)

    def test_fusion_rejects_autocast_before_state_changes(self):
        mapping = self.mapping.OnlineMapping.__new__(self.mapping.OnlineMapping)
        instances = OnlineInstances.__new__(OnlineInstances)
        with torch.autocast('cpu'):
            with self.assertRaisesRegex(RuntimeError, 'OnlineMapping requires FP32'):
                mapping.update(None, None, None)
            for batched in (False, True):
                if batched:
                    batch_evidence(instances)
                with self.assertRaisesRegex(RuntimeError, 'OnlineInstances requires FP32'):
                    instances.update(None, None, None, None)


if __name__ == '__main__':
    unittest.main()
