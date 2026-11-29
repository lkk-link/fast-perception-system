"""Shared array layout for the direct IRSAFormer worker."""
import numpy as np

from project_paths import ROOT

INSTANCE_CAPACITY, DESCRIPTOR_DIM = 256, 1024


def arrays(memory, h, w, instances=False):
    offset, views, input_end = 0, {}, 0
    fields = [('rgb', np.uint8, (h, w, 3)), ('depth_m', np.float32, (h, w)),
              ('rgb_valid', np.bool_, (h, w)), ('K', np.float32, (3, 3)),
              ('T_map_camera', np.float32, (4, 4)),
              ('class_probability', np.float32, (20, h, w)), ('semantic_valid', np.bool_, (h, w))]
    if instances:
        fields += [('frame_instance_id', np.uint16, (h, w)),
                   ('instance_descriptor', np.float32, (INSTANCE_CAPACITY, DESCRIPTOR_DIM)),
                   ('descriptor_valid', np.bool_, (INSTANCE_CAPACITY,))]
    for name, dtype, shape in fields:
        offset = (offset+63)//64*64
        if name == 'class_probability': input_end = offset
        if memory is not None: views[name] = np.ndarray(shape, dtype=dtype, buffer=memory, offset=offset)
        offset += int(np.prod(shape))*np.dtype(dtype).itemsize
    return views, offset, input_end
