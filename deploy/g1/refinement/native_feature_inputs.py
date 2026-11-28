"""Stage per-frame feature inputs before handing them to the native mapper stream."""

import inspect
from textwrap import dedent
from types import MethodType

import torch


_ORIGINAL = (
    "    layer.clear()\n"
    "    torch.cuda.current_stream(self.device).synchronize()\n"
    "    self.mapper.add_feature_frame(feature, inputs['pose'], inputs['sensor'], safe.byte(), mapper_id=0)\n"
)
_ORDERED = (
    "    layer.clear()\n"
    "    feature_mask = safe.byte()\n"
    "    torch.cuda.current_stream(self.device).synchronize()\n"
    "    self.mapper.add_feature_frame(feature, inputs['pose'], inputs['sensor'], feature_mask, mapper_id=0)\n"
)
_ALLOCATE = "    feature = torch.zeros((h, w, capacity), dtype=torch.float16, device=self.device)\n"


def staging_image(mapping, height, width, channels):
    shape = (height, width, channels)
    image = getattr(mapping, '_frame_feature_staging', None)
    if image is None or image.shape != shape or image.device != mapping.device:
        image = torch.zeros(shape, dtype=torch.float16, device=mapping.device)
        mapping._frame_feature_staging = image
    return image


def install(mapping, *, reuse_image=False):
    original = inspect.unwrap(type(mapping).update)
    source = dedent(inspect.getsource(original))
    if source.count(_ORIGINAL) != 1 or source.count(_ALLOCATE) != 1:
        raise ValueError('Unexpected frozen OnlineMapping feature preparation')
    source = source.replace(_ORIGINAL, _ORDERED)
    if reuse_image:
        # Native feature integration reads this image. Existing device fencing
        # ends that read before the next frame overwrites its first 20 channels.
        source = source.replace(_ALLOCATE, '    feature = staging_image(self, h, w, capacity)\n')
    namespace = {}
    scope = dict(original.__globals__, staging_image=staging_image)
    exec(compile(source, inspect.getsourcefile(original), 'exec'), scope, namespace)
    mapping.update = MethodType(namespace[original.__name__], mapping)
