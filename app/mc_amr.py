"""Per-map resolution scheduling. Only the IRSA canvas changes, never geometry."""
import numpy as np
import torch

from irsa_frame import FRAME_HW, INFERENCE_HW, MEDIUM_HW, NATIVE_GRID, PATCH_HW


DEFAULT_MODE = 'map_certified'
LOW_RES = {'320x416': INFERENCE_HW, '384x512': MEDIUM_HW}
UNIFORM = {'dense_480': FRAME_HW, 'uniform_384': MEDIUM_HW, 'uniform_320': INFERENCE_HW}
MODES = ('map_certified', 'fixed_interval', *UNIFORM)


def _block_code(blocks):
    # 21 bits per axis in typical maps. Verify all three coordinates on a
    # hit, so even an out-of-range collision cannot certify a different cell.
    x, y, z = blocks.unbind(1)
    return (x << 42) + (y << 21) + z


class MapProbe:
    """One sample per native patch. All depth and map tests have fixed shapes."""

    def __init__(self, device):
        device = torch.device(device)
        pinned = device.type == 'cuda'
        self.count = NATIVE_GRID[0] * NATIVE_GRID[1]
        self.host = torch.empty(self.count + 4 * 6, dtype=torch.float32, device='cpu', pin_memory=pinned)
        self.packet = torch.empty(self.host.shape, dtype=self.host.dtype, device=device)
        self.result = torch.empty(3, dtype=torch.float32, device='cpu', pin_memory=pinned)
        # nvblox pixel centers are at (u+.5, v+.5).
        self.samples = tuple(slice(p // 2, None, p) for p in PATCH_HW)
        i = torch.arange(self.count, device=device, dtype=torch.int64)
        x = (i % NATIVE_GRID[1]) * PATCH_HW[1] + self.samples[1].start
        y = (i // NATIVE_GRID[1]) * PATCH_HW[0] + self.samples[0].start
        self.pixels = torch.stack((x + .5, y + .5, torch.ones_like(i)), 1).float()
        self.index_size = 0
        self.previous = None

    def remember(self, frame, rendered):
        # Own the previous TSDF render. The native renderer can reuse storage.
        self.previous = (frame.K, frame.T_map_camera, rendered.detach().reshape(FRAME_HW).clone())

    def _lookup(self, state, keys):
        # OnlineSemanticState.addresses does a host round trip for allocation.
        # Rebuild even on equal-length block replacement in rolling mode.
        n = len(state.block_keys)
        if not n:
            return torch.zeros_like(keys[:, 0]), torch.zeros_like(keys[:, 0], dtype=torch.bool)
        blocks = state._gpu_block_keys[:n]
        revision = getattr(state, 'slot_revision', 0)
        if n != self.index_size or revision != getattr(self, 'index_revision', 0):
            self.codes, self.slots = _block_code(blocks).sort()
            self.index_size = n
            self.index_revision = revision
        block = keys >> 3
        pos = torch.searchsorted(self.codes, _block_code(block)).clamp_max_(n - 1)
        slots = self.slots.index_select(0, pos)
        found = (blocks.index_select(0, slots) == block).all(1)
        x, y, z = (keys & 7).unbind(1)
        return slots * 512 + x * 64 + y * 8 + z, found

    def _project(self, frame):
        # Pack the strided CPU frame samples and two small calibration transforms
        # into one pinned upload. No CPU access to map tensors or device scalars.
        old_k, old_pose, old_depth = self.previous
        k, pose = frame.K, frame.T_map_camera
        packet = self.host.numpy()
        depth = packet[:self.count].reshape(NATIVE_GRID)
        np.multiply(frame.depth_m[self.samples], frame.rgb_valid[self.samples], out=depth)
        transform = packet[self.count:].reshape(4, 6)
        inv_k = np.array([[1/k[0, 0], 0, -k[0, 2]/k[0, 0]],
                          [0, 1/k[1, 1], -k[1, 2]/k[1, 1]], [0, 0, 1]], dtype=np.float32)
        transform[:3, :3] = (pose[:3, :3] @ inv_k).T
        transform[3, :3] = pose[:3, 3]
        old_projection = old_pose[:3, :3] @ old_k.T
        transform[:3, 3:] = transform[:3, :3] @ old_projection
        transform[3, 3:] = (pose[:3, 3] - old_pose[:3, 3]) @ old_projection
        self.packet.copy_(self.host, non_blocking=True)
        d = self.packet[:self.count]
        matrix = self.packet[self.count:].view(4, 6)
        points = torch.addmm(matrix[3], self.pixels * d[:, None], matrix[:3])
        # Project the current measurement into the previous camera, comparing
        # optical z there, so camera motion alone is not a depth discontinuity.
        z = points[:, 5]
        uv = (points[:, 3:5] / z[:, None].clamp_min(1e-6)).floor().long()
        x, y = uv.unbind(1)
        h, w = FRAME_HW
        inside = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        prior = old_depth[y.clamp(0, h-1), x.clamp(0, w-1)]
        changed = inside & (prior > 0) & ((z - prior).abs() > .08 + .002 * z.square())
        return points[:, :3], d, changed

    @staticmethod
    def _instance_support(instances, ids, capacity):
        # The instance layer can lag newly allocated semantic blocks. Never
        # issue an out-of-range CUDA gather, even for a row masked out later.
        size = len(instances.other_count)
        if not size:
            return torch.zeros_like(ids, dtype=torch.bool)
        rows = ids if size >= capacity else ids.clamp_max(size - 1)
        counts = instances.candidate_counts.index_select(0, rows)
        other = instances.other_count.index_select(0, rows)
        votes = counts.topk(2, dim=1).values
        total = counts.sum(1) + other
        gap = votes[:, 0] - torch.maximum(votes[:, 1], other)
        supported = (total >= 1) & (gap >= .25 * total)
        return supported if size >= capacity else supported & (ids < size)

    @torch.no_grad()
    def enqueue(self, frame, state, instances, max_depth):
        xyz, depth, changed = self._project(frame)
        valid = (depth > 0) & (depth <= max_depth)
        ids, found = self._lookup(state, (xyz / state.voxel_size).floor().long())
        mass = state.weight.index_select(0, ids)
        known = (found & state.anchor_valid.index_select(0, ids)
                 & ~state.blocked.index_select(0, ids) & (mass > 0))
        # C2: at least one vote and a top-two gap of 25% of the total mass.
        # Wall/floor need only semantic evidence. For things include evicted
        # candidate mass as a possible competing instance.
        sem, labels = state.weighted_sum.index_select(0, ids).topk(2, dim=1)
        semantic_ok = (mass >= 1) & (sem[:, 0] - sem[:, 1] >= .25 * mass)
        instance_ok = self._instance_support(instances, ids, len(state.weight))
        certified = semantic_ok & ((labels[:, 0] < 2) | instance_ok)
        flags = torch.stack((~known, known & ~certified, changed, valid))
        counts = (flags & valid).sum(1, dtype=torch.float32)
        fractions = counts[:3] / counts[3].clamp_min(1)
        self.result.copy_(fractions, non_blocking=True)


class MCAMR:
    """One serial mapping stream. Risk moves a refresh within a fixed budget."""

    # Charge 25 units for a native frame, earn 6 per frame at every risk level.
    # Probe only near the nominal refresh: early on a reveal, on budget for
    # persistent risk, or unconditionally after half a frame of extra credit.
    EARN, COST = 6, 25
    EARLY, DEADLINE = 20, 28
    MAX_GAP = 8

    def __init__(self, device, mode=DEFAULT_MODE, low_res='320x416', *, fixed_high_frames=None):
        if mode not in MODES:
            raise ValueError(f'Unknown MC-AMR mode {mode!r}')
        if low_res not in LOW_RES:
            raise ValueError(f'Unknown low resolution {low_res!r}')
        if fixed_high_frames is not None and mode != 'fixed_interval':
            raise ValueError('Fixed budget applies only to fixed_interval')
        self.low_hw = LOW_RES[low_res]
        self.fixed_high_frames = fixed_high_frames
        self.mode = mode
        self.probe = MapProbe(device) if mode == 'map_certified' else None
        self.frames = self.high = self.credit = self.lows = self.probes = 0
        self.weight = 1.
        self.previous_risk = (0., 0., 0.)
        self.totals = np.zeros(3)
        self.peaks = np.zeros(3)

    def _needs_probe(self):
        # Same decision at previous render, current enqueue and pre-forward
        # fence. At startup allow an immediate second refresh on a sudden reveal.
        if self.probe is None or not self.frames or self.lows >= self.MAX_GAP - 1:
            return False
        earliest = self.EARN if self.high == 1 else self.EARLY
        return earliest <= self.credit + self.EARN < self.DEADLINE

    def enqueue(self, frame, state, instances, max_depth):
        if self._needs_probe():
            self.probe.enqueue(frame, state, instances, max_depth)

    def remember(self, frame, rendered):
        if self._needs_probe():
            self.probe.remember(frame, rendered)

    def choose(self):
        """Called only after IRSADirect's existing pre-forward CUDA fence."""
        if self.mode in UNIFORM:
            native = self.mode == 'dense_480'
        elif self.probe is None:
            native = (self.frames % 4 == 0 if self.fixed_high_frames is None
                      else self.frames in self.fixed_high_frames)
        elif self.frames == 0:
            native = True
        else:
            credit = self.credit + self.EARN
            native = credit >= self.DEADLINE or self.lows >= self.MAX_GAP - 1
            if self._needs_probe():
                unknown, weak, changed = self.probe.result.tolist()
                risk = (unknown, weak, changed)
                self.probes += 1
                self.totals += risk
                self.peaks = np.maximum(self.peaks, risk)
                risky = unknown >= .18 or weak >= .25 or changed >= .05
                urgent = (unknown - self.previous_risk[0] >= .18 or
                          changed - self.previous_risk[2] >= .05)
                self.previous_risk = risk
                native = urgent or (risky and credit >= self.COST)
            self.credit = credit
            if native:
                self.credit -= self.COST
        self.frames += 1
        self.high += int(native)
        # Evidence mass only. Each observation still counts as one frame.
        self.weight = 2. if native else 1.
        self.lows = 0 if native else self.lows + 1
        return UNIFORM.get(self.mode, FRAME_HW if native else self.low_hw)

    def summary(self):
        stats = dict(mode=self.mode, high=self.high, low=self.frames - self.high,
                     high_ratio=self.high / max(1, self.frames))
        if self.probe is not None:
            stats['probes'] = self.probes
            for i, key in enumerate(('unknown', 'weak', 'changed')):
                stats[key] = dict(mean=float(self.totals[i]) / max(1, self.probes),
                                  peak=float(self.peaks[i]))
        return stats
