"""Read-only pooling of the already-computed RGB-D encoder patch features.

These descriptors are appearance candidates, not a separately trained ReID
head.  No extra model, random projection, or second forward is used.
"""
import numpy as np
import torch
import torch.nn.functional as F

from irsa_frame import instance_map
from mc_amr import FULL, LOW
from online_irsa import DESCRIPTOR_DIM, INSTANCE_CAPACITY


class InstanceFeatureCapture:
    def __init__(self, adapter):
        self.adapter, self.calls, self.features = adapter, 0, None
        model = adapter.model
        self.modality = model.token_query_modality
        backbone = model._encoder_backbone_refs[self.modality]
        meta = backbone.backbone_meta()
        self.grid_size = tuple(int(v) for v in meta['grid_size'])
        self.native_grid = self.grid_size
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
        gh, gw = self.grid_size
        if tokens.shape != (1, gh*gw+self.n_prefix, DESCRIPTOR_DIM):
            raise ValueError('Encoder token grid/prefix mismatch: '+str(tuple(tokens.shape)))
        # Only retain the patch tensor until this frame's pooling has finished.
        self.features = tokens[:, self.n_prefix:].detach().float().reshape(gh, gw, DESCRIPTOR_DIM)

    def begin(self, frame, batch):
        self.calls, self.features = 0, None
        shape = frame.depth_m.shape
        if shape != FULL and (shape not in LOW.values() or self.native_grid != (30, 40)):
            raise ValueError('Unexpected patch16 grid for reduced IRSA inference')
        self.grid_size = self.native_grid if shape == FULL else tuple(n//16 for n in shape)
        # The installed no-GT preprocessor uses exactly the original depth grid.
        # Reject a later resizing/padding change instead of silently misaligning masks.
        if tuple(batch['rgb'].shape) != (1, 3, *frame.depth_m.shape):
            raise ValueError('Appearance pooling requires the unchanged input grid')
        if tuple(batch['depth'].shape) != (1, 1, *frame.depth_m.shape):
            raise ValueError('Appearance depth grid differs from the original frame')

    def finish(self, predicted, semantic_valid, frame):
        if self.calls != 1 or self.features is None:
            raise RuntimeError('Expected exactly one encoder forward for this frame')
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
            weights = F.interpolate(torch.as_tensor(mask == identifier, device=features.device,
                dtype=torch.float32)[None, None], size=self.grid_size, mode='area')[0, 0]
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
