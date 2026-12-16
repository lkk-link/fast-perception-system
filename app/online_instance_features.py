"""Read-only pooling of the already-computed RGB-D encoder patch features.

These descriptors are appearance candidates, not a separately trained ReID
head.  No extra model, random projection, or second forward is used.
"""
import numpy as np
import torch
import torch.nn.functional as F

from irsa_frame import FRAME_HW, MEDIUM_GRID, NATIVE_GRID, PATCH_GRID, instance_map, token_backbone
from online_irsa import DESCRIPTOR_DIM, INSTANCE_CAPACITY


def _column_weights(gw):
    # At width 26 a patch spans 640/26 pixels. Split fractional boundaries
    # in units of 1/gw pixels. The native grid reduces to 16-pixel averages.
    width = FRAME_HW[1]
    pixel_left = torch.arange(width)[:, None] * gw
    patch_left = torch.arange(gw) * width
    overlap = torch.minimum(pixel_left + gw, patch_left + width) - torch.maximum(pixel_left, patch_left)
    return overlap.clamp_min(0).float() / width


class InstanceFeatureCapture:
    def __init__(self, adapter):
        self.adapter, self.calls, self.features = adapter, 0, None
        model = adapter.model
        self.modality = model.token_query_modality
        self.backbone = backbone = token_backbone(model)
        meta = backbone.backbone_meta()
        self.grid_size = tuple(int(v) for v in meta['grid_size'])
        self._weights = {grid: _column_weights(grid[1]) for grid in (PATCH_GRID, NATIVE_GRID)}
        if self.grid_size == MEDIUM_GRID:
            self._weights[MEDIUM_GRID] = _column_weights(MEDIUM_GRID[1])
        if self.grid_size not in self._weights:
            raise ValueError(f'Unexpected appearance grid {self.grid_size}')
        self.n_prefix = int(meta['n_prefix_tokens'])
        if int(backbone.embed_dim) != DESCRIPTOR_DIM:
            raise ValueError('Selected Large encoder no longer has1024 channels')
        self.metadata = {'kind': 'same_forward_encoder_patch_mask_pool',
            'modality': self.modality, 'dimension': DESCRIPTOR_DIM,
            'backbone': str(adapter.delta_metadata['backbone_name']),
            'patch_grid_hw': list(self.grid_size), 'prefix_tokens_removed': self.n_prefix,
            'pooling': 'L2-normalize patch vectors; area-weight valid full-resolution instance mask; mean then L2',
            'identity_validation': 'Appearance candidate only; not a trained ReID head',
            'additional_network_forwards': 0}
        self.handle = model.encoder.register_forward_hook(self._capture)

    def _capture(self, module, inputs, outputs):
        self.calls += 1
        if len(outputs) != 3 or self.modality not in outputs[0]:
            raise ValueError('Unexpected encoder output structure')
        tokens = outputs[0][self.modality]
        # begin() gets the original full frame for both resolutions. Select
        # pooling from the same per-forward metadata as the mask decoder.
        meta = outputs[0].get('_encoder_meta', {}).get(self.modality)
        if meta is None:
            meta = self.backbone.backbone_meta()
        self.grid_size = tuple(meta['grid_size'])
        if self.grid_size == MEDIUM_GRID and MEDIUM_GRID not in self._weights:
            self._weights[MEDIUM_GRID] = _column_weights(MEDIUM_GRID[1]).to(tokens.device)
        if self.grid_size not in self._weights or int(meta['n_prefix_tokens']) != self.n_prefix:
            raise ValueError('Unexpected IRSA encoder grid or prefix count')
        self.metadata['patch_grid_hw'] = list(self.grid_size)
        gh, gw = self.grid_size
        if tokens.shape != (1, gh*gw+self.n_prefix, DESCRIPTOR_DIM):
            raise ValueError('Encoder token grid/prefix mismatch: '+str(tuple(tokens.shape)))
        # Only retain the patch tensor until this frame's pooling has finished.
        self.features = tokens[:, self.n_prefix:].detach().float().reshape(gh, gw, DESCRIPTOR_DIM)

    def begin(self, frame, batch):
        self.calls, self.features = 0, None
        if frame.depth_m.shape != FRAME_HW or batch['rgb'].shape != (1, 3, *FRAME_HW):
            raise ValueError('Appearance pooling requires the original 480x640 frame grid')
        if batch['depth'].shape != (1, 1, *FRAME_HW):
            raise ValueError('Appearance depth grid differs from the original frame')
        for grid, weights in self._weights.items():
            self._weights[grid] = weights.to(device=batch['rgb'].device)

    def finish(self, predicted, semantic_valid, frame):
        if self.calls != 1 or self.features is None:
            raise RuntimeError('Expected exactly one encoder forward for this frame')
        if getattr(self, 'check_finite', False) and not torch.isfinite(self.features).all():
            raise ValueError('Non-finite encoder features')
        panoptic = predicted['token_panoptic_segmentation_fullres'][0].cpu().numpy()
        if panoptic.shape != frame.depth_m.shape:
            raise ValueError('Panoptic frame grid differs from the RGB-D frame')
        mask, segments = instance_map(panoptic, self.adapter.config.semantic_label_list,
                                      self.adapter.max_instances)
        if int(mask.max()) > INSTANCE_CAPACITY:
            raise ValueError('Frame exceeds bounded IPC instance capacity')
        valid = (np.asarray(frame.rgb_valid) & np.isfinite(frame.depth_m) & (frame.depth_m > 0)
                 & semantic_valid.detach().cpu().numpy())
        mask[~valid] = 0
        descriptors = {}
        features = F.normalize(self.features, dim=-1, eps=1e-12)
        for item in segments:
            pid = item['panoptic_id']
            item['class_score'] = float(predicted['token_panoptic_score_dicts'][0][pid])
            item['query_id'] = int(predicted['token_panoptic_query_dicts'][0][pid])
            identifier = int(item['frame_instance_id'])
            item['valid_pixels'] = int((mask == identifier).sum()) if item['is_thing'] else 0
            item['descriptor_valid'] = False
            if not item['is_thing'] or item['valid_pixels'] < 16:
                continue
            pixels = torch.as_tensor(mask == identifier, device=features.device, dtype=torch.float32)
            pool_height = FRAME_HW[0] // self.grid_size[0]
            row_averages = F.avg_pool2d(pixels[None, None], kernel_size=(pool_height, 1))[0, 0]
            weights = row_averages @ self._weights[self.grid_size]
            value = (features*weights[..., None]).sum((0, 1))/weights.sum().clamp_min(1e-12)
            norm = torch.linalg.vector_norm(value)
            if not torch.isfinite(value).all() or float(norm) <= 1e-12:
                continue
            descriptors[identifier] = (value/norm).cpu().numpy()
            item['descriptor_valid'] = True
        self.features = None
        return mask, segments, descriptors

    def close(self):
        self.handle.remove()
        self.features = None
