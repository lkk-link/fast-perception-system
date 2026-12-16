"""Opt-in timing probe. Only EVA blocks 2..20 see 5 + 300 tokens."""
import torch

from irsa_frame import MEDIUM_GRID, NATIVE_GRID, token_backbone


def _pack(reduced, full):
    if reduced.shape[1:3] == (15, 20):
        return reduced.flatten(1, 2)
    # 24x32 cannot yield 300 groups by uniform 2x2 pooling (it gives 192).
    # Use 156 disjoint 2x2 tiles and keep all 144 central patches individually.
    return torch.cat((reduced[:, :3].flatten(1, 2), reduced[:, 9:].flatten(1, 2),
                      reduced[:, 3:9, :5].flatten(1, 2), reduced[:, 3:9, 11:].flatten(1, 2),
                      full[:, 6:18, 10:22].flatten(1, 2)), dim=1)


def _expand(delta, grid):
    batch, _, dim = delta.shape
    if grid == NATIVE_GRID:
        tiles = delta.view(batch, 15, 20, dim)
    else:
        top, bottom, left, right, middle = delta.split((48, 48, 30, 30, 144), dim=1)
        tiles = delta.new_zeros(batch, 12, 16, dim)
        tiles[:, :3] = top.view(batch, 3, 16, dim)
        tiles[:, 9:] = bottom.view(batch, 3, 16, dim)
        tiles[:, 3:9, :5] = left.view(batch, 6, 5, dim)
        tiles[:, 3:9, 11:] = right.view(batch, 6, 5, dim)
    expanded = tiles.repeat_interleave(2, dim=2)[:, :, None, :, :]
    if grid == MEDIUM_GRID:
        expanded = expanded.expand(-1, -1, 2, -1, -1).clone()
        expanded[:, 3:9, :, 10:22] = middle.view(batch, 6, 2, 12, dim)
    return expanded


class ProbeK300:
    def __init__(self, model):
        self.backbone = token_backbone(model)
        blocks = self.backbone.model.blocks
        if len(blocks) != 24 or self.backbone.backbone_meta()['n_prefix_tokens'] != 5:
            raise ValueError('K300 requires the locked 24-block EVA with 5 prefix tokens')
        for block in blocks[2:21]:
            attn = block.attn
            heads = getattr(attn, 'num_heads', None)
            dim = getattr(attn, 'head_dim', None)
            if dim is None and heads:
                dim = self.backbone.embed_dim // heads
            if dim != 64:
                raise ValueError('K300 requires native 64-dimensional attention heads')
        self.saved = None
        self.calls = 0
        self.handles = [blocks[2].register_forward_pre_hook(self.merge, with_kwargs=True),
                        blocks[20].register_forward_hook(self.restore)]

    def merge(self, module, args, kwargs):
        x = args[0]
        grid = tuple(self.backbone.backbone_meta()['grid_size'])
        h, w = grid
        rope = kwargs.get('rope') if 'rope' in kwargs else (args[1] if len(args) > 1 else None)
        mask = kwargs.get('attn_mask', args[2] if len(args) > 2 else None)
        if (grid not in (NATIVE_GRID, MEDIUM_GRID) or x.shape[1] != h*w + 5 or
                mask is not None or self.saved is not None or not torch.is_tensor(rope) or
                rope.ndim != 2 or rope.shape[0] != h*w or getattr(self.backbone, '_rope', None) is None):
            raise RuntimeError('Unexpected EVA grid, mask or RoPE at block 2')
        patches = x[:, 5:].reshape(x.shape[0], h, w, -1)
        reduced = patches.reshape(x.shape[0], h//2, 2, w//2, 2, -1).mean((2, 4))
        pooled = _pack(reduced, patches)
        positions = rope.reshape(1, h, w, -1)
        short = _pack(positions[:, ::2, ::2], positions)[0]
        self.saved = (patches, pooled, grid, self.backbone._rope)
        self.backbone._rope = short
        merged = torch.cat((x[:, :5], pooled), dim=1)
        if 'rope' in kwargs:
            return (merged, *args[1:]), dict(kwargs, rope=short)
        return (merged, short, *args[2:]), kwargs

    def restore(self, module, args, out):
        patches, pooled, grid, self.backbone._rope = self.saved
        self.saved = None
        if out.shape[1] != 305 or out.dtype != pooled.dtype:
            raise RuntimeError('Unexpected K300 block 20 output')
        h, w = grid
        # Original patch + deep group change preserves shallow residuals.
        full = patches.reshape(out.shape[0], h//2, 2, w, -1) + _expand(out[:, 5:] - pooled, grid)
        self.calls += 1
        return torch.cat((out[:, :5], full.flatten(1, 3)), dim=1)

    def close(self):
        if self.saved is not None:
            self.backbone._rope = self.saved[-1]
            self.saved = None
        for handle in self.handles:
            handle.remove()
