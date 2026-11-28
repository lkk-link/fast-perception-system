"""Run the published PTv3 ScanNet20 head on a predicted color TSDF mesh."""

import argparse
import json
from pathlib import Path
import time

from predict_supercluster import NYU40_IDS, read_mesh, sha256


PACKAGE_VERSION = '0.1.2'
PACKAGE_REVISION = '4e277e6802eb3a6299fd71f707394d918b96f5fc'
PRESET = 'ptv3_scannet'
WEIGHTS_REVISION = '5e25cfaf759289b03db1f90f143b3dc5172929d3'
WEIGHTS_SHA256 = '40206376ff2f83f48e4d1bc27d5c5d96be7c87c5d11eb45fe7be501959040e7f'
WEIGHTS_URL = (
    'https://huggingface.co/Pointcept/PointTransformerV3/resolve/'
    f'{WEIGHTS_REVISION}/scannet-semseg-pt-v3m1-0-base/model/model_best.pth'
)
CLASSES = ('wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
           'window', 'bookshelf', 'picture', 'counter', 'desk', 'curtain',
           'refrigerator', 'shower curtain', 'toilet', 'sink', 'bathtub', 'otherfurniture')


def predict(args):
    import numpy as np
    import point_transformer_v3 as ptv3
    import torch

    if args.output.exists():
        raise FileExistsError(args.output)
    if ptv3.__version__ != PACKAGE_VERSION:
        raise RuntimeError(f'Expected point-transformer-v3 {PACKAGE_VERSION}')
    preset = ptv3.PRESETS[PRESET]
    if (preset.weights.revision != WEIGHTS_REVISION or preset.weights.sha256 != WEIGHTS_SHA256
            or tuple(preset.heads['scannet20'].class_names) != CLASSES):
        raise RuntimeError('Unexpected model source or ScanNet20 class ordering')
    if sha256(args.checkpoint) != WEIGHTS_SHA256:
        raise ValueError('PTv3 checkpoint SHA256 does not match the official artifact')

    points, colors, normals, _ = read_mesh(args.mesh)
    points_f32 = points.astype(np.float32)
    colors_255 = colors * np.float32(255)
    mesh_sha256 = sha256(args.mesh)
    torch.manual_seed(0)
    device = torch.device(args.device)
    cuda = device.type == 'cuda'
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    tick = time.perf_counter()
    model = ptv3.load(PRESET, device=device, precision=args.precision,
                     weights=args.checkpoint, head='scannet20', warmup=False)
    if cuda:
        torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    with torch.inference_mode():
        logits = model.predict(points_f32, colors_255, normals)
        if logits.shape != (len(points), len(CLASSES)) or not torch.isfinite(logits).all():
            raise RuntimeError('Unexpected PTv3 per-point logits')
        probability = logits.float().softmax(dim=1).cpu().numpy()
    predict_seconds = time.perf_counter() - tick
    np.testing.assert_allclose(probability.sum(axis=1), 1, rtol=0, atol=2e-6)

    args.output.mkdir()
    prediction = args.output / 'predictions.npz'
    np.savez_compressed(prediction, points_world=points, class_probability=probability,
                        semantic_label=probability.argmax(axis=1).astype(np.uint8),
                        nyu40_ids=np.asarray(NYU40_IDS, dtype=np.uint8))
    record = {
        'model': PRESET, 'package_version': ptv3.__version__, 'torch': torch.__version__,
        'package_source_revision': PACKAGE_REVISION, 'class_names': CLASSES,
        'checkpoint_url': WEIGHTS_URL, 'checkpoint_sha256': WEIGHTS_SHA256,
        'mesh': str(args.mesh), 'mesh_sha256': mesh_sha256, 'points': len(points),
        'prediction_sha256': sha256(prediction), 'semantic_label_offset': 0,
        'device': str(device), 'precision': args.precision, 'seed': 0,
        'load_seconds': load_seconds, 'cold_prediction_seconds': predict_seconds,
        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if cuda else None,
        'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if cuda else None,
    }
    (args.output / 'result.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(record))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh', required=True, type=Path, help='Mapping output final_surface.ply')
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path, help='Fresh output directory')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', default='auto', choices=('auto', 'fp32', 'fp16', 'bf16'))
    predict(parser.parse_args())
