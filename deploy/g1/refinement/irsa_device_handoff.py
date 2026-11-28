"""Opt in to the native mapper's tensor input for direct IRSA semantics."""

import inspect
from textwrap import dedent
from types import MethodType

import torch


_HOST_OUTPUT = ('        probability_out = probability[0].cpu().numpy()\n'
                '        valid_out = valid[0].cpu().numpy()\n')
_DEVICE_OUTPUT = ('        probability_out = probability[0]\n'
                  '        valid_out = valid[0]\n')


def _verify_device_input(probability, valid):
    """Check the same tensor conversion OnlineMapping applies to the old host output."""
    for tensor in (probability, valid):
        legacy = torch.tensor(tensor.detach().cpu().numpy(), device=tensor.device)
        if tensor.dtype == torch.float32:
            tensor = tensor.contiguous().view(torch.int32)
            legacy = legacy.contiguous().view(torch.int32)
        if not torch.equal(tensor, legacy):
            raise AssertionError('IRSA tensor differs from the original NumPy round trip')


def _device_predict(original, verify):
    source = dedent(inspect.getsource(original))
    if source.count(_HOST_OUTPUT) != 1:
        raise RuntimeError('Unexpected IRSADirect host output block')
    output = _DEVICE_OUTPUT
    if verify:
        output += '        _verify_device_input(probability_out, valid_out)\n'
    declarations = {}
    scope = dict(original.__globals__, _verify_device_input=_verify_device_input)
    exec(compile(source.replace(_HOST_OUTPUT, output), inspect.getsourcefile(original), 'exec'),
         scope, declarations)
    return declarations[original.__name__]


def install(worker, *, verify=False):
    """Return device tensors from this worker for a consumer using OnlineMapping.update."""
    worker.predict = MethodType(_device_predict(type(worker).predict, verify), worker)
    worker.metadata['semantic_output_transfer'] = 'device_tensor_verified' if verify else 'device_tensor'
