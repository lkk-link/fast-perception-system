"""Run one IRSAFormer at either native or reduced resolution per frame."""
from pathlib import Path
import shlex
import sys
from model_lock import verify_models

import numpy as np
import torch
import torch.nn.functional as F


FRAME_HW = (480, 640)
INFERENCE_HW = (320, 416)
MEDIUM_HW = (384, 512)
PATCH_HW = (16, 16)
PATCH_GRID = tuple(size // patch for size, patch in zip(INFERENCE_HW, PATCH_HW))
MEDIUM_GRID = tuple(size // patch for size, patch in zip(MEDIUM_HW, PATCH_HW))
NATIVE_GRID = tuple(size // patch for size, patch in zip(FRAME_HW, PATCH_HW))


def normalize_semantic_scores(scores):
    """Upstream dense mask/class sums -> full class probability, with validity."""
    if scores.ndim != 4 or not torch.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Expected finite nonnegative BxCxHxW scores')
    return _normalize_class_mass(scores.float())


def _normalize_class_mass(scores):
    total = scores.sum(dim=1, keepdim=True)
    valid = total[:, 0] > 1e-12
    return scores / total.clamp_min(1e-12), valid


def token_backbone(model):
    # Single RGB-D TokenEncoder. Some wrappers expose only the public backbone.
    refs = getattr(model, '_encoder_backbone_refs', None)
    backbone = refs.get(model.token_query_modality) if isinstance(refs, dict) else None
    if backbone is None:
        backbone = getattr(getattr(model, 'encoder', None), 'backbone', None)
    if backbone is None:
        raise ValueError('Expected a single RGB-D token backbone')
    return backbone


def configure_backbone_grid(backbone, hw=INFERENCE_HW, *, dynamic_rope=None):
    if hw not in (INFERENCE_HW, MEDIUM_HW, FRAME_HW):
        raise ValueError(f'Unsupported IRSA canvas {hw}')
    grid = tuple(size // patch for size, patch in zip(hw, PATCH_HW))
    if tuple(backbone.backbone_meta()['patch_size']) != PATCH_HW:
        raise ValueError('Expected the DINOv3 patch16 backbone')
    # NICR 8081d3f: TokenEncoder creates fresh per-forward stage state. Both
    # EoMT.build_mask and TokenMaskDecoder consume this backbone's current
    # metadata. Keep the controller, progress and learned patch size intact.
    backbone.set_input_size(*hw, patch_height=PATCH_HW[0], patch_width=PATCH_HW[1])
    if tuple(backbone.backbone_meta()['grid_size']) != grid:
        raise ValueError(f'IRSAFormer backbone did not adopt patch grid {grid}')
    eva = backbone.model
    patch = getattr(eva, 'patch_embed', None)
    for field, expected in (('img_size', hw), ('grid_size', grid)):
        actual = getattr(patch, field, None)
        if actual is not None and tuple(actual) != expected:
            raise ValueError(f'Stale patch {field} for {hw}')
    count = grid[0] * grid[1]
    if getattr(patch, 'num_patches', count) != count:
        raise ValueError(f'Stale patch count for {hw}')
    rope = getattr(eva, 'rope', None)
    if rope is None:
        raise ValueError('Expected DINOv3 rotary position embeddings')
    dynamic = getattr(eva, 'dynamic_img_size', getattr(rope, 'feat_shape', None) is None)
    if dynamic:
        # The locked ViT-L uses NHWC patch output. EVA._pos_embed reads H/W
        # from it and creates RoPE from that shape on every stage-0 call.
        if getattr(patch, 'flatten', False) or getattr(patch, 'output_fmt', 'NHWC') != 'NHWC':
            raise ValueError('Dynamic DINOv3 RoPE requires NHWC patch output')
        # Stage 0 still generates its own RoPE. Avoid an additional timm
        # coordinate upload for validation on every subsequent switch.
        embedding = dynamic_rope.get(hw) if dynamic_rope is not None else None
        if embedding is None:
            get_embed = getattr(rope, 'get_embed', None)
            if not callable(get_embed):
                raise ValueError('Dynamic DINOv3 requires shape-aware RoPE')
            embedding = get_embed(shape=grid)
    else:
        # EVA.set_input_size calls update_feat_shape on the static cache.
        if tuple(getattr(rope, 'feat_shape', grid) or ()) != grid:
            raise ValueError('DINOv3 RoPE cache still uses the old patch grid')
        embedding = getattr(rope, 'pos_embed_cached', None)
        if embedding is None and callable(getattr(rope, 'get_embed', None)):
            embedding = rope.get_embed()
    if embedding is None or embedding.shape[0] != count:
        raise ValueError('DINOv3 RoPE does not match the image token count')
    if dynamic and dynamic_rope is not None:
        dynamic_rope[hw] = embedding
    # _EvaStyleBackbone normally overwrites this transient tensor at stage 0.
    # Refresh an existing plain tensor too, without requiring a private field
    # on a fresh model or assigning through a wrapper's read-only property.
    if (isinstance(getattr(backbone, '_rope', None), torch.Tensor)
            and not isinstance(getattr(type(backbone), '_rope', None), property)):
        backbone._rope = embedding


def resize_inference_batch(batch, hw=INFERENCE_HW):
    rgb, depth = batch['rgb'], batch['depth']
    if rgb.shape != (1, 3, *FRAME_HW) or depth.shape != (1, 1, *FRAME_HW):
        raise ValueError('IRSA input must be one 480x640 RGB-D frame')
    rgb = F.interpolate(rgb, size=hw, mode='bilinear', align_corners=False)
    depth = F.interpolate(depth, size=hw, mode='nearest-exact')

    # Upstream no-GT postprocessing uses these copies for shape and reads the
    # valid crop from Resize metadata. Give it the unpadded inference canvas.
    h, w = hw
    preprocessing, = batch['_applied_preprocessing']
    preprocessing = [dict(step, new_height=h, new_width=w,
                          valid_region_slice_y=slice(0, h), valid_region_slice_x=slice(0, w))
                     if step['type'] == 'Resize' else step for step in preprocessing]
    return {**batch, 'rgb': rgb, 'depth': depth, 'rgb_fullres': rgb, 'depth_fullres': depth,
            '_applied_preprocessing': [preprocessing]}


def restore_frame_prediction(predicted, hw=INFERENCE_HW):
    scores = predicted['token_semantic_dense_softmax_scores_fullres']
    panoptic = predicted['token_panoptic_segmentation']
    if scores.shape != (1, 20, *hw) or panoptic.shape != (1, *hw):
        raise ValueError(f'IRSA postprocessing must return inference canvas {hw}')
    probability, valid = normalize_semantic_scores(scores)
    semantic_index = predicted['token_semantic_dense_idx_fullres'].long()
    in_range = (semantic_index >= 0) & (semantic_index < probability.shape[1])
    selected = probability.gather(1, semantic_index.clamp(0, probability.shape[1]-1)[:, None])[:, 0]
    if (valid & (~in_range | (selected != probability.amax(1)))).any():
        raise RuntimeError('IRSA semantic index is not maximal on the inference grid')
    probability = probability.masked_fill(~valid[:, None], 0)
    if hw == FRAME_HW:
        predicted.update(token_semantic_dense_output_fullres=probability,
                         token_semantic_dense_softmax_scores_fullres=probability,
                         token_semantic_dense_score_fullres=selected.masked_fill(~valid, 0),
                         token_semantic_dense_valid_fullres=valid,
                         token_panoptic_segmentation_fullres=panoptic)
        return predicted
    probability = F.interpolate(probability, size=FRAME_HW, mode='bilinear', align_corners=False)
    probability, valid = _normalize_class_mass(probability)
    score, semantic_index = probability.max(dim=1)

    # Integer pixel-center nearest neighbor, matching nearest-exact without casting IDs.
    h, w = FRAME_HW
    src_h, src_w = hw
    rows = ((2*torch.arange(h, device=panoptic.device) + 1)*src_h) // (2*h)
    cols = ((2*torch.arange(w, device=panoptic.device) + 1)*src_w) // (2*w)
    panoptic = panoptic.index_select(-2, rows).index_select(-1, cols)
    predicted.update(token_semantic_dense_output_fullres=probability,
                     token_semantic_dense_softmax_scores_fullres=probability,
                     token_semantic_dense_idx_fullres=semantic_index,
                     token_semantic_dense_score_fullres=score,
                     token_semantic_dense_valid_fullres=valid,
                     token_panoptic_segmentation_fullres=panoptic)
    return predicted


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
        backbone_name = self.delta_metadata['backbone_name']
        if 'dinov3_large' not in backbone_name or 'rgbd' not in self.args.input_modalities:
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
        if self.epoch is not None and getattr(self.model, 'mask_attention_controller', None) is not None:
            self.attention_progress = min(1.0, max(0.0, int(self.epoch) / max(1, self.args.n_epochs)))
            self.model.update_mask_attention_controller(self.attention_progress)
        self.model.eval()
        configure_backbone_grid(token_backbone(self.model))
        self.inference_hw = INFERENCE_HW
        self.model.to('cuda')
        # Keep CPU startup validation separate from this instance's device tensors.
        self.dynamic_rope = {}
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
    def predict(self, batch, inference_hw=INFERENCE_HW):
        if inference_hw != getattr(self, 'inference_hw', INFERENCE_HW):
            configure_backbone_grid(token_backbone(self.model), inference_hw,
                                    dynamic_rope=getattr(self, 'dynamic_rope', None))
            self.inference_hw = inference_hw
        inputs = batch if inference_hw == FRAME_HW else resize_inference_batch(batch, inference_hw)
        return restore_frame_prediction(self.model(inputs, do_postprocessing=True), inference_hw)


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
