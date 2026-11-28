"""Keep the frozen PTv3 model resident and serve one mesh per JSON line."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback


def load_predictor(args):
    import numpy as np
    import point_transformer_v3 as ptv3
    import torch

    from predict_ptv3 import (CLASSES, NYU40_IDS, PACKAGE_REVISION, PACKAGE_VERSION,
                              PRESET, WEIGHTS_REVISION, WEIGHTS_SHA256, WEIGHTS_URL,
                              read_mesh, sha256)

    if ptv3.__version__ != PACKAGE_VERSION:
        raise RuntimeError(f'Expected point-transformer-v3 {PACKAGE_VERSION}')
    preset = ptv3.PRESETS[PRESET]
    if (preset.weights.revision != WEIGHTS_REVISION or preset.weights.sha256 != WEIGHTS_SHA256
            or tuple(preset.heads['scannet20'].class_names) != CLASSES):
        raise RuntimeError('Unexpected model source or ScanNet20 class ordering')
    if sha256(args.checkpoint) != WEIGHTS_SHA256:
        raise ValueError('PTv3 checkpoint SHA256 does not match the official artifact')

    torch.manual_seed(0)
    device = torch.device(args.device)
    cuda = device.type == 'cuda'
    if cuda:
        torch.cuda.init()
    tick = time.perf_counter()
    model = ptv3.load(PRESET, device=device, precision=args.precision,
                     weights=args.checkpoint, head='scannet20', warmup=False)
    if cuda:
        torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - tick
    # The one-shot command seeds Torch before loading, which can advance its RNG.
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if cuda else None
    metadata = {
        'model': PRESET, 'package_version': ptv3.__version__, 'torch': torch.__version__,
        'package_source_revision': PACKAGE_REVISION, 'class_names': CLASSES,
        'checkpoint_url': WEIGHTS_URL, 'checkpoint_sha256': WEIGHTS_SHA256,
        'semantic_label_offset': 0, 'device': str(device), 'precision': args.precision,
        'seed': 0, 'load_seconds': load_seconds, 'resident_model': True,
    }

    def predict(mesh, output):
        if output.exists():
            raise FileExistsError(output)
        points, colors, normals, _ = read_mesh(mesh)
        points_f32 = points.astype(np.float32)
        colors_255 = colors * np.float32(255)
        mesh_sha256 = sha256(mesh)
        torch.set_rng_state(cpu_rng)
        if cuda:
            torch.cuda.set_rng_state(cuda_rng, device)
            torch.cuda.reset_peak_memory_stats(device)
        tick = time.perf_counter()
        with torch.inference_mode():
            logits = model.predict(points_f32, colors_255, normals)
            if logits.shape != (len(points), len(CLASSES)) or not torch.isfinite(logits).all():
                raise RuntimeError('Unexpected PTv3 per-point logits')
            probability = logits.float().softmax(dim=1).cpu().numpy()
        prediction_seconds = time.perf_counter() - tick
        np.testing.assert_allclose(probability.sum(axis=1), 1, rtol=0, atol=2e-6)

        output.mkdir()
        prediction = output / 'predictions.npz'
        np.savez_compressed(prediction, points_world=points, class_probability=probability,
                            semantic_label=probability.argmax(axis=1).astype(np.uint8),
                            nyu40_ids=np.asarray(NYU40_IDS, dtype=np.uint8))
        record = {
            **metadata, 'mesh': str(mesh), 'mesh_sha256': mesh_sha256, 'points': len(points),
            'prediction_sha256': sha256(prediction), 'prediction_seconds': prediction_seconds,
            'cold_prediction_seconds': prediction_seconds,
            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if cuda else None,
            'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if cuda else None,
        }
        (output / 'result.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        return {'ok': True, 'output': str(output), 'mesh_sha256': mesh_sha256,
                'prediction_seconds': prediction_seconds}

    return predict, load_seconds


def serve(args, protocol):
    sys.path.insert(0, str(args.predictor_dir))
    predict, load_seconds = load_predictor(args)

    def reply(response):
        print(json.dumps(response, allow_nan=False), file=protocol, flush=True)

    reply({'ready': True, 'load_seconds': load_seconds})
    for line in sys.stdin.buffer:
        request = None
        try:
            request = json.loads(line)
            response = predict(Path(request['mesh']), Path(request['output']))
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            response = {'ok': False, 'error': str(error), 'error_type': type(error).__name__}
        if isinstance(request, dict) and type(request.get('id')) in (str, int):
            response['id'] = request['id']
        reply(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--predictor-dir', type=Path,
                        default=Path(__file__).resolve().parent)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', default='auto', choices=('auto', 'fp32', 'fp16', 'bf16'))
    args = parser.parse_args()
    # Preserve stdout for replies, including when native dependencies log to fd 1.
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf-8') as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        serve(args, protocol)


if __name__ == '__main__':
    main()
