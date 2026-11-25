"""Thin single-frame adapter; model/preprocessing/postprocessing stay upstream."""
from pathlib import Path
import shlex
import sys
from model_lock import verify_models

import numpy as np
import torch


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

    def prepare(self, frame):
        from nicr_mt_scene_analysis.data import mt_collate, move_batch_to_device
        # The official ScanNet stats are in millimeters; geometry stays in meters.
        sample = self.preprocessor({'rgb': np.array(frame.rgb, copy=True),
                                    'depth': frame.depth_m.copy() * 1000,
                                    'identifier': frame.frame_id})
        batch = move_batch_to_device(mt_collate([sample]), device=torch.device('cuda'))
        if 'meta' not in batch:
            batch['meta'] = [{'dataset_type': self.dataset_type}]
        return batch

    @torch.inference_mode()
    def predict(self, batch):
        return self.model(batch, do_postprocessing=True)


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
