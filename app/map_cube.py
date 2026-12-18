"""World-aligned cube used by the G1 map publisher and readers."""
import math
from dataclasses import dataclass
from functools import cached_property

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


@dataclass(frozen=True)
class CubeKeys:
    """Deferred grid for the owner. NumPy consumers can materialize it on demand."""
    lower: tuple
    count: int
    dtype = np.dtype(np.int64)
    ndim = 2

    def __len__(self):
        return self.count**3

    @property
    def shape(self):
        return len(self), 3

    @cached_property
    def _host(self):
        grid = np.empty((self.count,)*3 + (3,), dtype=np.int64)
        for axis, start in enumerate(self.lower):
            grid[..., axis] = _axis(start, self.count, axis)
        grid.setflags(write=False)
        return grid.reshape(-1, 3)

    def __array__(self, dtype=None, copy=None):
        if copy is False and dtype is not None and np.dtype(dtype) != self.dtype:
            raise ValueError('A different cube dtype requires copying')
        return np.array(self._host, dtype=dtype, copy=True) if copy else np.asarray(self._host, dtype=dtype)

    def reshape(self, *shape):
        return self._host.reshape(*shape)

    def __getitem__(self, item):
        return self._host[item]


def camera_cube(position, count):
    if type(count) is not int or count <= 0:
        raise ValueError('Expected a positive integer cube side')
    center = np.floor(np.asarray(position, dtype=np.float64) / VOXEL_SIZE_M).astype(np.int64)
    lower = (center - count // 2).tolist()
    return lower, CubeKeys(tuple(lower), count)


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
