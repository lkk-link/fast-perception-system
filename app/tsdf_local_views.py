"""Local zero-copy TSDF access using the official block-view API.

Only requested block coordinates/counts leave the GPU. The caller must
synchronize native and Torch streams before access and before native integration.
Views are reacquired on every call and must not survive mapper integration.
"""
import math
import sys


def _key_parts(keys):
    # Both Torch and NumPy integer // use floor division, including negative keys.
    return keys // 8, keys % 8


def _torch_keys(keys):
    import torch
    if (not isinstance(keys, torch.Tensor) or keys.dtype != torch.int64 or
            not keys.is_cuda or keys.ndim != 2 or keys.shape[1] != 3):
        raise ValueError('Expected CUDA int64 voxel keys with shape Nx3')
    return torch


def _views(mapper, keys, mapper_id):
    """Yield input rows, local xyz and existing native block GPU views."""
    import torch
    block_keys, local = _key_parts(keys)
    blocks, inverse, counts = torch.unique(block_keys, dim=0, return_inverse=True,
                                          return_counts=True)
    order = torch.argsort(inverse)
    metadata = torch.cat((blocks, counts[:, None]), dim=1).cpu().tolist()
    layer = mapper.tsdf_layer_view(mapper_id)
    start = 0
    for bx, by, bz, count in metadata:
        rows = order[start:start+count]
        start += count
        if any(not -(2**31) <= value < 2**31 for value in (bx, by, bz)):
            raise ValueError('Native block coordinate is outside int32')
        view = layer.get_block_at_index(torch.tensor([bx, by, bz], dtype=torch.int32))
        if view is None or view.numel() == 0:
            continue
        if view.shape != (8, 8, 8, 2) or view.dtype != torch.float32 or view.device != keys.device:
            raise RuntimeError('Unexpected native TSDF block layout/device')
        xyz = local[rows]
        yield rows, (xyz[:, 0], xyz[:, 1], xyz[:, 2]), view


def read_tsdf(mapper, keys, mapper_id=0):
    """Return distance/weight Nx2 and block-existence N; missing values are zero.

    An allocated voxel can still have zero weight and be unobserved. Existence
    denotes allocation only. No blocks are allocated by this function.
    """
    torch = _torch_keys(keys)
    values = torch.zeros((len(keys), 2), dtype=torch.float32, device=keys.device)
    exists = torch.zeros(len(keys), dtype=torch.bool, device=keys.device)
    if len(keys):
        for rows, xyz, view in _views(mapper, keys, mapper_id):
            values[rows] = view[xyz]
            exists[rows] = True
    return values, exists


def relax_tsdf(mapper, keys, weight_cap, mapper_id=0, audit=False):
    """Cap only selected voxel weights in-place; keep all distances unchanged.

    Return compact per-request GPU audit fields in either mode. The audit flag
    is accepted for the common caller API; it never triggers full-map copying.
    Repeated keys receive the same cap; callers should pass unique keys when
    interpreting changed_mask.sum() as a count of physical voxels.
    """
    torch = _torch_keys(keys)
    if isinstance(weight_cap, bool) or not math.isfinite(float(weight_cap)) or weight_cap < 0:
        raise ValueError('weight_cap must be finite and nonnegative')
    before = torch.zeros((len(keys), 2), dtype=torch.float32, device=keys.device)
    after = torch.zeros(len(keys), dtype=torch.float32, device=keys.device)
    exists = torch.zeros(len(keys), dtype=torch.bool, device=keys.device)
    if len(keys):
        with torch.no_grad():
            for rows, xyz, view in _views(mapper, keys, mapper_id):
                current = view[xyz]
                new_weight = current[:, 1].clamp_max(float(weight_cap))
                before[rows] = current
                after[rows] = new_weight
                exists[rows] = True
                view[xyz+(1,)] = new_weight
    return {'voxel_indices': keys, 'old_distance': before[:, 0],
            'old_weight': before[:, 1], 'new_weight': after,
            'changed_mask': exists & (after < before[:, 1]), 'exists': exists}


def check_keys():
    import numpy as np
    keys = np.array([[-17, -9, -8], [-7, -1, 0], [1, 7, 8], [9, 15, 16]], np.int64)
    blocks, local = _key_parts(keys)
    np.testing.assert_array_equal(blocks*8+local, keys)
    np.testing.assert_array_equal(blocks, [[-3, -2, -1], [-1, -1, 0], [0, 0, 1], [1, 1, 2]])
    assert ((local >= 0) & (local < 8)).all()
    assert _key_parts(np.empty((0, 3), np.int64))[0].shape == (0, 3)
    print('TSDF_LOCAL_KEY_CHECK_OK')


def check_gpu():
    import torch
    from nvblox_torch.mapper import Mapper, QueryType
    from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType
    mapper = Mapper([.05], [ProjectiveIntegratorType.TSDF])
    layer = mapper.tsdf_layer_view(0)
    indices = [torch.tensor(key, dtype=torch.int32) for key in [(-1, -1, 0), (0, 0, 0)]]
    for index in indices:
        layer.allocate_block_at_index(index)
    torch.cuda.synchronize()
    original = []
    for index in indices:
        view = layer.get_block_at_index(index)
        view[..., 0] = torch.arange(512, device='cuda').reshape(8, 8, 8)/1000-.2
        view[..., 1] = 3.
        original.append(view.clone())
    keys = torch.tensor([[-1, -8, 7], [0, 0, 0], [1, 2, 3], [800, 800, 800]],
                        dtype=torch.int64, device='cuda')
    initial, exists = read_tsdf(mapper, keys)
    assert exists.tolist() == [True, True, True, False]
    torch.cuda.synchronize()
    batch = mapper.query_layer(QueryType.TSDF, ((keys.float()+.5)*.05).contiguous(), mapper_id=0)
    torch.testing.assert_close(batch, initial, rtol=0, atol=0)
    block_count = layer.num_blocks()
    audit = relax_tsdf(mapper, keys, .25, audit=True)
    values, present = read_tsdf(mapper, keys)
    torch.testing.assert_close(values[:, 0], initial[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(values[:3, 1], torch.full((3,), .25, device='cuda'), rtol=0, atol=0)
    assert audit['changed_mask'].tolist() == [True, True, True, False]
    assert torch.equal(present, exists) and layer.num_blocks() == block_count
    original[0][7, 0, 7, 1] = .25
    original[1][0, 0, 0, 1] = .25
    original[1][1, 2, 3, 1] = .25
    for index, expected in zip(indices, original):
        torch.testing.assert_close(layer.get_block_at_index(index), expected, rtol=0, atol=0)
    assert not relax_tsdf(mapper, keys, .25)['changed_mask'].any()
    empty, empty_present = read_tsdf(mapper, keys[:0])
    assert empty.shape == (0, 2) and empty_present.shape == (0,)
    assert relax_tsdf(mapper, keys[:0], .25)['new_weight'].shape == (0,)
    torch.cuda.synchronize()
    print('TSDF_LOCAL_GPU_VIEW_CHECK_OK')


if __name__ == '__main__':
    check_keys()
    if sys.argv[1:] == ['--check-gpu']:
        check_gpu()
    elif sys.argv[1:] != ['--check']:
        raise SystemExit('Use --check or --check-gpu')
