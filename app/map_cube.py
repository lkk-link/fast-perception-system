"""World-aligned cube used by the G1 map publisher and readers."""
import math

import numpy as np


VOXEL_SIZE_M = 0.04
MIN_SIDE_M, MAX_SIDE_M = 2, 5


def side_cells(value):
    meters = float(value)
    if not MIN_SIDE_M <= meters <= MAX_SIDE_M:
        raise ValueError('Publish side must be between 2 and 5 meters')
    count = round(meters / VOXEL_SIZE_M)
    if not math.isclose(meters, count * VOXEL_SIZE_M, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f'Publish side must be a multiple of {VOXEL_SIZE_M:g} meters')
    return count


MIN_SIDE_CELLS = side_cells(MIN_SIDE_M)
MAX_SIDE_CELLS = side_cells(MAX_SIDE_M)
DEFAULT_SIDE_CELLS = side_cells(3.0)


def _axis(lower, count, axis):
    shape = [1, 1, 1]
    shape[axis] = count
    return (np.arange(count, dtype=np.int64) + lower).reshape(shape)


def camera_cube(position, count):
    center = np.floor(np.asarray(position, dtype=np.float64) / VOXEL_SIZE_M).astype(np.int64)
    lower = (center - count // 2).tolist()
    grid = np.empty((count, count, count, 3), dtype=np.int64)
    for axis, start in enumerate(lower):
        grid[..., axis] = _axis(start, count, axis)
    return lower, grid.reshape(-1, 3)


def validate_cube(meta, keys):
    count, lower = meta.get('cube_side_cells'), meta.get('cube_lower')
    if (type(count) is not int or not MIN_SIDE_CELLS <= count <= MAX_SIDE_CELLS
            or not isinstance(lower, list) or len(lower) != 3
            or any(type(value) is not int or not -(2**63) <= value <= 2**63-count for value in lower)
            or meta.get('voxel_size_m') != VOXEL_SIZE_M
            or keys.shape != (count**3, 3)):
        raise ValueError('Invalid cube bounds, resolution or voxel count')
    grid = keys.reshape(count, count, count, 3)
    for axis, start in enumerate(lower):
        if not (grid[..., axis] == _axis(start, count, axis)).all():
            raise ValueError('Map cube is missing or misordering voxel coordinates')
