"""Single-frame adapter and reversible, instance-local IRSA inference options."""
from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import asdict, dataclass
from functools import partial, wraps
from pathlib import Path
import shlex
import sys
from types import MethodType
from model_lock import verify_models

import numpy as np
import torch
from torch.utils._pytree import tree_map_only

from irsa_panoptic import panoptic_inference
from mc_amr import FULL, LOW


@dataclass(frozen=True)
class IRSAOptions:
    fp16_irsa: bool = True
    prune_irsa_aux: bool = True
    vectorize_irsa_panoptic: bool = True

    def __post_init__(self):
        for name, enabled in asdict(self).items():
            if not isinstance(enabled, bool):
                raise ValueError(f'{name} must be a boolean')


def _drop_auxiliary_skips(decoder, args, kwargs):
    # x also contains a reference to the skips. Leave that tuple, its contents,
    # the encoder's attention controller and the shared out_dict untouched.
    if decoder.training:
        return
    if 'skips' in kwargs:
        return args, {**kwargs, 'skips': {}}
    if len(args) < 2:
        raise RuntimeError('Expected IRSA decoder(x, skips, batch, ...)')
    return (args[0], {}, *args[2:]), kwargs


def _replace(stack, owner, name, method):
    """Restore even an existing instance override, or reveal the class method."""
    original = vars(owner).get(name)
    overridden = name in vars(owner)
    setattr(owner, name, method)
    if overridden:
        stack.callback(setattr, owner, name, original)
    else:
        stack.callback(delattr, owner, name)


def _float32(tensor):
    return tensor.float() if tensor.is_floating_point() else tensor


def _grid_changes(net, shape):
    # The patch embedder, token decoders and mask attention controller can
    # each own a copy of these constants. Scan modules once for each size.
    old = tuple(n//16 for n in FULL)
    grid = tuple(n//16 for n in shape)
    modules = list(net.modules())
    controller = getattr(net, 'mask_attention_controller', None)
    if controller is not None and all(controller is not obj for obj in modules):
        modules.append(controller)
    for obj in modules:
        fields = getattr(obj, '__dict__', {})
        for name, before, after in (
            ('img_size', FULL, shape), ('input_size', FULL, shape),
            ('_input_size', FULL, shape), ('image_size', FULL, shape),
            ('grid_size', old, grid), ('_grid_size', old, grid),
            ('patch_grid_size', old, grid), ('_patch_grid_size', old, grid),
        ):
            original = fields.get(name)
            if isinstance(original, (list, tuple)) and tuple(original) == before:
                yield obj, name, type(original)(after)
        for name in ('num_patches', 'n_patches', '_n_patches'):
            if type(fields.get(name)) is int and fields[name] == old[0]*old[1]:
                yield obj, name, grid[0]*grid[1]
        feat_shape = fields.get('feat_shape')
        if (isinstance(feat_shape, (list, tuple)) and tuple(feat_shape) == old
                and callable(getattr(obj, 'update_feat_shape', None))):
            yield obj, 'feat_shape', grid


@contextmanager
def inference_grid(net, shape, cache=None):
    """Temporarily align cached patch16 metadata without changing network weights."""
    if shape == FULL:
        yield
        return
    if shape not in LOW.values() or net.training:
        raise ValueError('Unsupported IRSA inference grid')
    if cache is None:
        cache = {}
    if shape not in cache:
        cache[shape] = tuple(_grid_changes(net, shape))
    with ExitStack() as stack:
        for obj, name, value in cache[shape]:
            if name == 'feat_shape':
                # Static rotary position buffers must be rebuilt together.
                stack.callback(obj.update_feat_shape, obj.feat_shape)
                obj.update_feat_shape(value)
            else:
                _replace(stack, obj, name, value)
        yield


class IRSAInference:
    """Patch one eval network. Never change global classes, weights or AMP policy."""

    def __init__(self, net, options):
        self.net, self.options = net, options
        self.hits = {}
        self.verified = False
        self.verified_shapes = {}
        self._grid_cache = {}
        mask = net.decoders['mask_decoder']
        panoptic = net.decoders['panoptic_decoder']
        with ExitStack() as stack:
            if options.fp16_irsa:
                backbone = net._encoder_backbone_refs[net.token_query_modality]
                blocks = backbone.model.blocks
                probes = {}
                for i in (0, 21, 23):
                    probes[f'blocks.{i}.attn.proj'] = blocks[i].attn.proj
                    probes[f'blocks.{i}.mlp.fc1'] = blocks[i].mlp.fc1
                self._wrap_amp(stack, net.encoder, 'forward', probes, decoder=False)
                # The mask inference method calls _forward_training, then resizes.
                # Leave that interpolation and both postprocessors in FP32.
                self._wrap_amp(stack, mask, '_forward_training', {'mask_head.0': mask.mask_head[0]})
                self._wrap_amp(stack, panoptic, '_forward_inference', {'panoptic_decoder.head': panoptic.head})
            if options.prune_irsa_aux:
                for decoder in (mask, panoptic):
                    stack.enter_context(decoder.register_forward_pre_hook(
                        _drop_auxiliary_skips, with_kwargs=True))
            if options.vectorize_irsa_panoptic:
                post = panoptic.postprocessing
                if not callable(getattr(post, '_postprocess_inference', None)):
                    raise RuntimeError('Missing IRSA panoptic postprocessing entry')
                _replace(stack, post, '_postprocess_inference', MethodType(panoptic_inference, post))
            self._patches = stack.pop_all()

    def _record(self, name, module, args, out):
        if not isinstance(out, torch.Tensor) or out.dtype != torch.float16:
            raise RuntimeError(f'IRSA {name} expected torch.float16, got {getattr(out, "dtype", type(out))}')
        if self.hits[name] == 0:
            print(f'IRSA_FP16_LINEAR {name}: {out.dtype}', flush=True)
        self.hits[name] += 1

    def _wrap_amp(self, stack, owner, name, probes, *, decoder=True):
        original = getattr(owner, name)
        for key, layer in probes.items():
            if not isinstance(layer, torch.nn.Linear):
                raise TypeError(f'IRSA {key} must be a Linear layer')
            self.hits[key] = 0

        @wraps(original)
        def run(*args, **kwargs):
            if owner.training:
                return original(*args, **kwargs)
            # IRSAFormer disables its outer autocast in eval. Re-enter it only
            # inside the numeric kernels, never around the decoder's forward.
            with torch.autocast('cuda', dtype=torch.float16, enabled=self.options.fp16_irsa):
                if self.verified:
                    output = original(*args, **kwargs)
                else:
                    # Scope the mask probe to this decoder: an earlier call by
                    # the encoder's EoMT controller cannot satisfy its gate.
                    with ExitStack() as hooks:
                        for key, layer in probes.items():
                            hooks.enter_context(layer.register_forward_hook(partial(self._record, key)))
                        output = original(*args, **kwargs)
            return tree_map_only(torch.Tensor, _float32, output) if decoder else output

        _replace(stack, owner, name, run)

    def predict(self, batch, shape=FULL):
        if self.net.training:
            raise RuntimeError('IRSA frame prediction requires eval mode')
        self.verified = shape in self.verified_shapes
        if not self.verified:
            self.hits.update(dict.fromkeys(self.hits, 0))
        else:
            self.hits.update(self.verified_shapes[shape])
        with inference_grid(self.net, shape, self._grid_cache):
            output = self.net(batch, do_postprocessing=True)
        if torch.is_autocast_enabled('cuda'):
            raise RuntimeError('IRSA leaked CUDA autocast into FP32 postprocessing')
        if not self.verified:
            missing = [key for key, count in self.hits.items() if not count]
            if missing:
                raise RuntimeError('IRSA FP16 probes never reached: ' + ', '.join(missing))
            self.verified_shapes[shape] = self.hits.copy()
            self.verified = True
        return output

    def close(self):
        self._patches.close()


def normalize_semantic_scores(scores):
    """Upstream dense mask/class sums -> full class probability, with validity."""
    if scores.ndim != 4 or not torch.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Expected finite nonnegative BxCxHxW scores')
    scores = scores.float()
    total = scores.sum(dim=1, keepdim=True)
    valid = total[:, 0] > 1e-12
    return scores / total.clamp_min(1e-12), valid


def instance_map(panoptic, labels, max_instances):
    """Frame-local IDs only; a raw segment suffix of zero can be a valid thing."""
    result = np.zeros(panoptic.shape, dtype=np.uint16)
    segments = []
    next_instance = 1
    for pan_id in np.unique(panoptic):
        if pan_id == 0:
            continue
        class_id = int(pan_id) // max_instances
        label = labels[class_id]
        is_thing = bool(label.is_thing)
        frame_instance = next_instance if is_thing else 0
        mask = panoptic == pan_id
        if is_thing:
            result[mask] = frame_instance
            next_instance += 1
        segments.append({'panoptic_id': int(pan_id), 'dataset_label': class_id,
                         'segment_suffix': int(pan_id) % max_instances,
                         'class_name': label.class_name, 'is_thing': is_thing,
                         'frame_instance_id': frame_instance, 'pixels': int(mask.sum())})
    return result, segments


class IRSAFrameModel:
    def __init__(self, root):
        root = Path(root)
        repo = root / 'src/IRSAFormer'
        sys.path.insert(0, str(repo))
        from irsaformer.args import ArgParserIRSAFormer
        from irsaformer.data import get_dataset
        from irsaformer.model import IRSAFormer
        from irsaformer.preprocessing import get_preprocessor
        from irsaformer.weights import load_weights
        folder = root / 'models/irsaformer/irsaformer_panoptic_large_rgbd'
        self.weights = folder / 'irsaformer_panoptic_large_rgbd.pth'
        self.model_files = verify_models(root)
        options = shlex.split((folder / 'model_args.txt').read_text())
        options += ['--dataset', 'scannet', '--validation-split', 'valid',
                    '--scannet-semantic-n-classes', '20', '--raw-depth',
                    '--validation-input-height', '480', '--validation-input-width', '640',
                    '--weights-filepath', str(self.weights), '--no-pretrained-backbone',
                    '--device', 'cuda']
        self.args = ArgParserIRSAFormer().parse_args(options, verbose=False)
        self.dataset = get_dataset(self.args, 'valid')
        self.config = self.dataset.config
        self.dataset_type = type(self.dataset)
        self.model = IRSAFormer(self.args, dataset_configs={self.dataset_type.__name__: self.config})
        checkpoint = torch.load(self.weights, map_location='cpu')
        self.delta_metadata = checkpoint.get('_delta')
        if not self.delta_metadata or not self.delta_metadata.get('backbone_name') or not self.delta_metadata.get('delta_prefixes'):
            raise ValueError('Expected the official delta checkpoint and its backbone metadata')
        if 'large' not in self.delta_metadata['backbone_name'] or 'rgbd' not in self.args.input_modalities:
            raise ValueError('Checkpoint/config is not the selected Large RGB-D model')
        from nicr_scene_analysis_datasets import ScanNet
        canonical = {key.replace('_orig_mod.', ''): value for key, value in checkpoint['state_dict'].items()}
        class_mask = torch.tensor([value != 0 for key, value in
                                   ScanNet.SEMANTIC_CLASSES_40_MAPPING_TO_BENCHMARK.items() if key != 0])
        expected_heads = {}
        self.head_checks = {}
        for key, current in self.model.state_dict().items():
            if 'panoptic_decoder' not in key or 'head' not in key:
                continue
            trained = canonical[key]
            source_shape = list(trained.shape)
            if trained.shape[0] == len(class_mask) and trained.shape != current.shape:
                trained = trained[class_mask]
            if trained.shape != current.shape:
                raise ValueError('Refusing the upstream random-head fallback: ' + key)
            expected_heads[key] = trained
            self.head_checks[key] = {'source_shape': source_shape, 'loaded_shape': list(current.shape)}
        if not expected_heads:
            raise ValueError('No trained panoptic classifier heads found')
        load_weights(self.args, self.model, checkpoint['state_dict'], verbose=True,
                     delta_meta=self.delta_metadata)
        for key, expected in expected_heads.items():
            torch.testing.assert_close(self.model.state_dict()[key], expected, rtol=0, atol=0)
            self.head_checks[key]['exactly_matches_trained_head'] = True
        self.epoch = checkpoint.get('epoch')
        self.attention_progress = None
        if self.epoch is not None and self.model.mask_attention_controller is not None:
            self.attention_progress = min(1.0, max(0.0, int(self.epoch) / max(1, self.args.n_epochs)))
            self.model.update_mask_attention_controller(self.attention_progress)
        self.model.eval().to('cuda')
        self.max_instances = int(self.model.decoders['panoptic_decoder'].postprocessing.max_instances_per_category)
        tasks = self.args.tasks
        self.args.tasks = ()  # Official no-GT sample recipe: do not generate targets.
        try:
            self.preprocessor = get_preprocessor(self.args, self.dataset, 'test', None)
        finally:
            self.args.tasks = tasks
        del checkpoint
        self._inference = None
        self.inference_metadata = {}
        self._preprocessors = {FULL: self.preprocessor}

    def configure_inference(self, options):
        if self._inference is not None and self._inference.options == options:
            return
        self.close()
        self._inference = IRSAInference(self.model, options)
        self.inference_metadata.update(asdict(options), fp16_linear_hits=self._inference.hits,
                                       fp16_linear_hits_by_grid={})

    def close(self):
        if self._inference is not None:
            self._inference.close()
            self._inference = None

    def prepare(self, frame):
        from nicr_mt_scene_analysis.data import mt_collate, move_batch_to_device
        shape = frame.depth_m.shape
        if shape not in self._preprocessors:
            from irsaformer.preprocessing import get_preprocessor
            if shape not in LOW.values():
                raise ValueError('Unexpected IRSA input resolution')
            args = copy(self.args)
            args.tasks = ()
            args.validation_input_height, args.validation_input_width = shape
            self._preprocessors[shape] = get_preprocessor(args, self.dataset, 'test', None)
        # The official ScanNet stats are in millimeters; geometry stays in meters.
        sample = self._preprocessors[shape]({'rgb': np.array(frame.rgb, copy=True),
                                    'depth': frame.depth_m.copy() * 1000,
                                    'identifier': frame.frame_id})
        batch = move_batch_to_device(mt_collate([sample]), device=torch.device('cuda'))
        if 'meta' not in batch:
            batch['meta'] = [{'dataset_type': self.dataset_type}]
        return batch

    @torch.inference_mode()
    def predict(self, batch, *, inference_shape=FULL):
        if self._inference is None:
            self.configure_inference(IRSAOptions())
        outputs = self._inference.predict(batch, inference_shape)
        label = f'{inference_shape[0]}x{inference_shape[1]}'
        self.inference_metadata['fp16_linear_hits_by_grid'][label] = self._inference.verified_shapes[inference_shape]
        return outputs


def check():
    from types import SimpleNamespace
    scores = torch.tensor([[[[2., 0.]], [[1., 0.]]]])
    probability, valid = normalize_semantic_scores(scores)
    torch.testing.assert_close(probability[0, :, 0, 0], torch.tensor([2/3, 1/3]))
    assert valid.tolist() == [[[True, False]]]
    assert probability[..., 1].sum() == 0
    labels = [SimpleNamespace(class_name='void', is_thing=False),
              SimpleNamespace(class_name='wall', is_thing=False),
              SimpleNamespace(class_name='chair', is_thing=True)]
    panoptic = np.array([[0, 65536, 2 * 65536], [0, 65536, 2 * 65536 + 1]])
    instances, segments = instance_map(panoptic, labels, 65536)
    np.testing.assert_array_equal(instances, [[0, 0, 1], [0, 0, 2]])
    assert segments[1]['segment_suffix'] == 0 and segments[1]['frame_instance_id'] == 1
    print('IRSA_ADAPTER_CHECK_OK')


if __name__ == '__main__':
    if sys.argv[1:] != ['--check']:
        raise SystemExit('Use --check, or import IRSAFrameModel')
    check()
