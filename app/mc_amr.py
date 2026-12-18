"""Single-pass, map-directed resolution selection and full-grid evidence."""
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from rgbd_frame import RGBDFrame


FULL = (480, 640)
LOW = {'384x512': (384, 512), '320x416': (320, 416)}
POLICIES = ('map_certified', 'dense_480', 'fixed_interval')


def map_risk(mapping, frame):
    """Uncertified depth samples per observed tile, with an extra vote at foreground edges."""
    import cv2
    depth = frame.depth_m
    h, w = depth.shape
    valid = (depth > 0) & np.isfinite(depth) & frame.rgb_valid
    y, x = np.mgrid[:h:16, :w:16]
    y, x = np.minimum(y+8, h-1), np.minimum(x+8, w-1)
    observed = valid[y, x]
    y, x = y[observed], x[observed]

    # Thin foreground objects can fall between grid centers. Keep the first
    # near-side pixel per tile with a significantly farther valid 3x3 neighbor.
    clean = depth if valid.all() else np.where(valid, depth, 0.)
    limit = .10*clean
    np.maximum(limit, .20, out=limit)
    limit += clean
    edge = valid & (cv2.dilate(clean, None) > limit)
    ey, ex = np.divmod(np.flatnonzero(edge), w)
    tiles, first = np.unique((ey//16)*observed.shape[1] + ex//16, return_index=True)
    observed.flat[tiles] = True
    y, x = np.concatenate((y, ey[first])), np.concatenate((x, ex[first]))
    if not len(y):
        return 0.
    z = depth[y, x]
    K, pose = frame.K, frame.T_map_camera
    camera = np.stack(((x+.5-K[0, 2])*z/K[0, 0], (y+.5-K[1, 2])*z/K[1, 1], z), 1)
    world = camera @ pose[:3, :3].T + pose[:3, 3]
    keys = np.floor(world / mapping.voxel_size).astype(np.int64)
    values = mapping.state.query(keys)
    top = values['class_probability'].topk(2, dim=1).values
    certified = values['known'] & (values['weight'] >= 1) & (top[:, 0] - top[:, 1] >= .15)
    return min(1., int((~certified).sum()) / int(observed.sum()))


class ResolutionSchedule:
    """Per scene, count accepted frames only. No lookahead or second forward."""
    # Integer units keep the 0.28 refill exact at every 25-frame boundary.
    _TOKEN = 25
    _REFILL = 7
    _CAPACITY = 3 * _TOKEN

    def __init__(self, policy='map_certified', low_res='384x512', fixed_interval=None):
        if policy not in POLICIES or low_res not in LOW:
            raise ValueError('Unknown resolution policy or low_res')
        if fixed_interval is not None and (type(fixed_interval) is not int or fixed_interval < 1):
            raise ValueError('fixed_interval must be a positive integer')
        self.policy, self.low, self.fixed_interval = policy, LOW[low_res], fixed_interval
        self.frames = self.high_frames = 0
        self._credit = self._TOKEN
        self._last_high = 0

    @property
    def credit(self):
        return self._credit / self._TOKEN

    def select(self, mapping, frame):
        i = self.frames
        if self.policy == 'dense_480':
            high = True
        elif self.policy == 'fixed_interval' and self.fixed_interval is not None:
            high = i % self.fixed_interval == 0
        else:
            # Matched fixed control spends each token immediately (3/4-frame gaps).
            credit = min(self._CAPACITY, self._credit + self._REFILL)
            high = credit >= self._TOKEN and (
                self.policy == 'fixed_interval' or i == 0 or i - self._last_high >= 10
                or map_risk(mapping, frame) >= .18)
            self._credit = credit - self._TOKEN * int(high)
        self.frames += 1
        if high:
            self.high_frames += 1
            self._last_high = i
        return FULL if high else self.low


def inference_frame(frame, shape):
    """Scale the no-GT model sample only. Real depth, calibration and pose stay native."""
    if shape == frame.depth_m.shape:
        return frame
    if frame.depth_m.shape != FULL or shape not in LOW.values():
        raise ValueError('Expected registered 480x640 input and a supported IRSA grid')
    import cv2
    h, w = shape
    K = frame.K.copy()
    K[0] *= w/FULL[1]
    K[1] *= h/FULL[0]
    return RGBDFrame(frame.frame_id, frame.timestamp_ns,
        cv2.resize(frame.rgb, (w, h), interpolation=cv2.INTER_AREA),
        cv2.resize(frame.depth_m, (w, h), interpolation=cv2.INTER_NEAREST_EXACT),
        K, frame.T_map_camera,
        cv2.resize(frame.rgb_valid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST_EXACT))


def restore_semantics(probability, valid, shape=FULL):
    """Bilinearly interpolate valid evidence, excluding void mass before normalization."""
    if probability.dtype != torch.float32 or valid.dtype != torch.bool:
        raise ValueError('Expected FP32 probabilities and boolean validity')
    p = F.interpolate(probability.masked_fill(~valid[:, None], 0), size=shape,
                      mode='bilinear', align_corners=False)
    total = p.sum(1, keepdim=True)
    return p / total.clamp_min(1e-12), total[:, 0] > 1e-12


@lru_cache(maxsize=2)
def _neighbors(source, target, device):
    # Exact half-pixel coordinates using integer numerators. All four vote
    # weights have the same denominator, so ties are independent of roundoff.
    axes = []
    for n, m in zip(source, target):
        pos = ((2*torch.arange(m, device=device)+1)*n-m).clamp_(0, (n-1)*2*m)
        lo = pos // (2*m)
        frac = pos.remainder(2*m)
        axes.append(((lo, 2*m-frac), ((lo+1).clamp_max(n-1), frac)))
    indices, weights = [], []
    for y, wy in axes[0]:
        for x, wx in axes[1]:
            indices.append(y[:, None]*source[1] + x[None])
            weights.append((wy[:, None]*wx[None]).int())
    return torch.stack(indices), torch.stack(weights)


def vote_instances(mask, target=FULL):
    """Sum four bilinear votes per discrete ID, including zero. Raster-first ties."""
    if mask.ndim != 2 or mask.dtype not in (torch.int32, torch.int64):
        raise ValueError('Expected an integer HxW frame instance map')
    indices, weights = _neighbors(tuple(mask.shape), tuple(target), mask.device)
    labels = mask.reshape(-1)[indices]
    scores = torch.stack([((labels == candidate)*weights).sum(0, dtype=torch.int32)
                          for candidate in labels])
    return labels.gather(0, scores.argmax(0, keepdim=True))[0]


def restore_instances(mask, segments, descriptors, valid, frame):
    ids = torch.as_tensor(mask, dtype=torch.int32, device=valid.device)
    restored = vote_instances(ids, frame.depth_m.shape).masked_fill_(~valid, 0)
    result = restored.cpu().numpy().astype(np.uint16)
    pixels = np.bincount(result.ravel(), minlength=int(mask.max())+1)
    result[~frame.rgb_valid | ~(frame.depth_m > 0)] = 0
    counts = np.bincount(result.ravel(), minlength=len(pixels))
    for record in segments:
        if record['is_thing']:
            i = record['frame_instance_id']
            record['pixels'] = int(pixels[i]) if i < len(pixels) else 0
            record['valid_pixels'] = int(counts[i]) if i < len(counts) else 0
            if not record['valid_pixels']:
                descriptors.pop(i, None)
                record['descriptor_valid'] = False
    return result


def fusion_weights(probability, depth, high):
    """Full-grid semantic weights. Tolerate local depth variation on sloped surfaces."""
    if high:
        return torch.full_like(depth, 2., dtype=torch.float32)
    labels = probability.argmax(0).float()
    depth = torch.where(torch.isfinite(depth) & (depth > 0), depth, 0.)
    values = torch.stack((labels, depth))
    spread = F.max_pool2d(values, 3, 1, 1) + F.max_pool2d(-values, 3, 1, 1)
    boundary = (spread[0] > 0) | (spread[1] > torch.clamp(0.10 * depth, min=0.20))
    return torch.where(boundary, .5, 1.).float()
