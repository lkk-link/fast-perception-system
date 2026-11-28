"""Paths and model service setup for G1 local refinement."""

import hashlib
import json
import os
from pathlib import Path


CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('FAST_PERCEPTION_ROOT', CODE.parents[2])).expanduser().resolve()
ASSETS = Path(os.environ.get('FAST_PERCEPTION_REFINEMENT_ASSETS', ROOT / 'refinement-assets')).expanduser().resolve()
ROLLING_LIBRARY = Path(os.environ.get(
    'FAST_PERCEPTION_ROLLING_LIB', ROOT / 'native_rolling_adapter/libfast_perception_rolling.so'
)).expanduser().resolve()


def save(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def model_options(method, unified):
    if method == 'ptv3':
        installation = ASSETS / 'comparators/ptv3'
        deps = installation / 'deps'
        if not deps.is_dir():
            raise FileNotFoundError(deps)
        return unified, installation / 'ptv3_scannet.pth', [], 'predictions.npz', {'PYTHONPATH': str(deps)}
    installation = ASSETS / 'supercluster_trial'
    overlay = ASSETS / 'supercluster_torch211'
    if (overlay / 'install_ok').is_file():
        paths = [str(path) for path in (overlay / 'pyg23', overlay / 'packages') if path.is_dir()]
        if not paths:
            raise FileNotFoundError(overlay / 'packages')
        model_python, extra_env = unified, {'PYTHONPATH': os.pathsep.join(paths)}
    else:
        model_python, extra_env = installation / 'env/bin/python', {}
    source = installation / 'source'
    if not source.is_dir():
        raise FileNotFoundError(source)
    return model_python, installation / 'supercluster_scannet.ckpt', ['--source', source], 'prediction.npz', extra_env
