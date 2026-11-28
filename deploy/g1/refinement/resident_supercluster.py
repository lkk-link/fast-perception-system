"""Serve the existing SuperCluster predictor with a single resident model."""

import argparse
from copy import deepcopy
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace


_LOAD_BLOCK = '''    model = hydra.utils.instantiate(config.model)
    # The hash-verified official checkpoint stores OmegaConf and optimizer objects.
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    model = model._load_from_checkpoint(str(args.checkpoint), map_location="cpu", strict=True)
    model = model.eval().to(nag.device)
'''
_RESIDENT_BLOCK = '''    model = _resident_model
    if nag.device != _resident_device:
        raise RuntimeError("SuperCluster graph differs from the resident model device")
'''
_CONFIG_BUILD = '    config = init_config(overrides=["experiment=panoptic/scannet"])\n'
_CONFIG_CACHED = '    config = _clone_cached_config()\n'


def bind_existing_predictor(cold, model, device, feature_chunk=None, *, cached_config=None):
    """Reuse startup state while retaining per-request transforms and inference."""
    original = inspect.getsource(cold.predict)
    if original.count(_LOAD_BLOCK) != 1:
        raise RuntimeError('Unexpected SuperCluster predictor load block')
    namespace = dict(vars(cold), _resident_model=model, _resident_device=device)
    if feature_chunk is not None:
        namespace['FEATURE_CHUNK_SIZE'] = feature_chunk
    if cached_config is not None:
        if original.count(_CONFIG_BUILD) != 1:
            raise RuntimeError('Unexpected SuperCluster predictor config composition')
        # The original request updates graph chunk settings. Keep that mutation local.
        namespace['_clone_cached_config'] = lambda: deepcopy(cached_config)
        original = original.replace(_CONFIG_BUILD, _CONFIG_CACHED)
    filename = inspect.getsourcefile(cold.predict)
    exec(compile(original.replace(_LOAD_BLOCK, _RESIDENT_BLOCK), filename, 'exec'), namespace)
    return namespace['predict']


def redirect_diagnostics():
    """Duplicate the protocol FD before redirecting both Python and native stdout."""
    sys.stdout.flush()
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf-8', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    return protocol


def write_response(protocol, **payload):
    protocol.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + '\n')
    protocol.flush()


def startup(source, checkpoint, feature_chunk=None, *, cache_config=False):
    import predict_supercluster as cold
    import hydra
    import numpy as np
    from omegaconf import OmegaConf
    import torch

    git = ['git', '-C', str(source)]
    revision = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
    if revision != cold.SOURCE_REVISION or cold.sha256(checkpoint) != cold.CHECKPOINT_SHA256:
        raise ValueError('Expected the pinned repository and verified official ScanNet checkpoint')
    source_changes = subprocess.check_output([*git, 'status', '--porcelain', '-uno'], text=True).splitlines()
    os.chdir(source)
    sys.path.insert(0, str(source))
    from src.datasets.scannet_config import NYU40_IDS, STUFF_CLASSES
    from src.utils import init_config

    if tuple(NYU40_IDS) != cold.NYU40_IDS or list(STUFF_CLASSES) != [0, 1]:
        raise RuntimeError('Unexpected ScanNet20 label order')
    if not torch.cuda.is_available():
        raise RuntimeError('The official SuperCluster graph preprocessing requires CUDA')
    torch.manual_seed(0)
    np.random.seed(0)
    torch.cuda.init()
    device = torch.device('cuda', torch.cuda.current_device())
    config = init_config(overrides=['experiment=panoptic/scannet'])
    if not config.datamodule.instance or config.datamodule.trainval:
        raise RuntimeError('Unexpected ScanNet train/validation configuration')
    config_yaml = OmegaConf.to_yaml(config, resolve=False)
    config_hash = hashlib.sha256(config_yaml.encode('utf-8')).hexdigest()
    cached_config = deepcopy(config) if cache_config else None

    start = time.perf_counter()
    model = hydra.utils.instantiate(config.model)
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    model = model._load_from_checkpoint(str(checkpoint), map_location='cpu', strict=True)
    model = model.eval().to(device)
    torch.cuda.synchronize(device)
    chunk = cold.FEATURE_CHUNK_SIZE if feature_chunk is None else feature_chunk
    predict = bind_existing_predictor(cold, model, device, chunk, cached_config=cached_config)
    return cold, predict, {
        'source_revision': revision, 'source_changes': source_changes,
        'checkpoint': str(checkpoint), 'checkpoint_sha256': cold.CHECKPOINT_SHA256,
        'resident_model_load_seconds': time.perf_counter() - start,
        'feature_chunk_size': chunk,
        'request_config_cached': cache_config,
        'startup_request_config_sha256': config_hash,
    }


def serve(protocol, source, checkpoint, directory, feature_chunk=None, *, cache_config=False):
    try:
        cold, predict, metadata = startup(source, checkpoint, feature_chunk, cache_config=cache_config)
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        write_response(protocol, kind='error', ok=False, phase='startup', error=str(error),
                       feature_chunk_size=feature_chunk)
        return 1
    write_response(protocol, kind='ready', ok=True, **metadata)

    import torch

    for line in sys.stdin:
        start = time.perf_counter()
        mesh = output = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict) or any(not isinstance(request.get(key), str) or not request[key]
                                                     for key in ('mesh', 'output')):
                raise ValueError('Expected a JSON request with nonempty mesh and output paths')
            mesh = (directory / request['mesh']).resolve()
            output = (directory / request['output']).resolve()
            before = cold.sha256(mesh)
            output.mkdir(parents=True, exist_ok=False)
            import_path = list(sys.path)
            try:
                report = predict(SimpleNamespace(source=source, checkpoint=checkpoint, mesh=mesh, output=output))
            finally:
                sys.path[:] = import_path
                # Keep model weights resident; release unused graph allocation segments.
                torch.cuda.empty_cache()
            if cold.sha256(mesh) != before:
                raise RuntimeError('Mesh changed during resident prediction')
            report.update(metadata, mesh=str(mesh), mesh_sha256=before, resident=True,
                          request_wall_seconds=time.perf_counter() - start)
            pending = output / 'result.json.tmp'
            pending.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            pending.replace(output / 'result.json')
            write_response(protocol, kind='result', ok=True, mesh=str(mesh), output=str(output), mesh_sha256=before,
                           feature_chunk_size=metadata['feature_chunk_size'],
                           request_wall_seconds=time.perf_counter() - start)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            write_response(protocol, kind='error', ok=False, error=str(error),
                           feature_chunk_size=metadata['feature_chunk_size'],
                           mesh=str(mesh) if mesh is not None else None,
                           output=str(output) if output is not None else None)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--feature-chunk', type=int,
                        help='Set both graph preprocessing chunks (frozen default: 16384)')
    parser.add_argument('--cache-config', action='store_true',
                        help='Clone the pinned startup Hydra config for each request')
    args = parser.parse_args()
    if args.feature_chunk is not None and args.feature_chunk < 1:
        parser.error('--feature-chunk must be positive')
    with redirect_diagnostics() as protocol:
        raise SystemExit(serve(protocol, args.source.resolve(), args.checkpoint.resolve(), Path.cwd(),
                               args.feature_chunk, cache_config=args.cache_config))
