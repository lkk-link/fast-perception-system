"""CPU scoring against ScanNet annotations; prediction and GT grids stay separate."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

NYU40_IDS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39], np.int64)
CLASS_NAMES = ['wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door', 'window',
               'bookshelf', 'picture', 'counter', 'desk', 'curtain', 'refrigerator',
               'shower curtain', 'toilet', 'sink', 'bathtub', 'otherfurniture']
UNKNOWN = 20


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def _channels(nyu40):
    result = np.full(np.shape(nyu40), UNKNOWN, np.uint8)
    for channel, identifier in enumerate(NYU40_IDS):
        result[np.asarray(nyu40) == identifier] = channel
    return result


def confusion_matrix(gt, predicted):
    gt, predicted = np.asarray(gt), np.asarray(predicted)
    if gt.shape != predicted.shape or not np.issubdtype(gt.dtype, np.integer) or not np.issubdtype(predicted.dtype, np.integer):
        raise ValueError('Matching integer GT/prediction arrays are required')
    if ((gt < 0) | (gt >= 20)).any() or ((predicted < 0) | (predicted > UNKNOWN)).any():
        raise ValueError('GT must be channel0..19; prediction may additionally be unknown20')
    return np.bincount(gt.astype(np.int64).ravel() * 21 + predicted.astype(np.int64).ravel(),
                       minlength=20 * 21).reshape(20, 21).astype(np.int64)


def metrics(confusion):
    cm = np.asarray(confusion)
    if cm.shape != (20, 21) or not np.issubdtype(cm.dtype, np.integer) or (cm < 0).any():
        raise ValueError('Expected a nonnegative 20x21 integer confusion matrix')
    tp = np.diag(cm[:, :20])
    support = cm.sum(1)
    union = support + cm[:, :20].sum(0) - tp
    iou = [float(a / b) if b else None for a, b in zip(tp, union)]
    total = int(support.sum())
    return {'miou': float(np.mean([v for v in iou if v is not None])) if (union > 0).any() else None,
            'pixel_accuracy': float(tp.sum() / total) if total else None,
            'evaluated_count': total, 'prediction_covered_count': int(cm[:, :20].sum()),
            'coverage': float(cm[:, :20].sum() / total) if total else None,
            'classes_with_union': int((union > 0).sum()), 'class_iou': iou,
            'class_support': support.tolist(), 'confusion_matrix': cm.tolist(),
            'class_names': CLASS_NAMES, 'nyu40_ids': NYU40_IDS.tolist(), 'unknown_column': UNKNOWN,
            'mean_definition': 'Mean over classes with positive union; unknown predictions count as false negatives'}


def _label_on_depth(raw_labels, depth, kd, kc, transform, rgb_valid):
    """Exactly the floor projection used by register_rgb_to_depth, gated by its mask."""
    rows, cols = np.indices(depth.shape, dtype=np.float32)
    p = np.stack(((cols + .5 - kd[0, 2]) / kd[0, 0] * depth,
                  (rows + .5 - kd[1, 2]) / kd[1, 1] * depth, depth), axis=-1)
    p = p @ transform[:3, :3].T + transform[:3, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = (p @ kc.T)[..., :2] / p[..., 2, None]
    h, w = raw_labels.shape
    projected = (depth > 0) & (p[..., 2] > 0) & np.isfinite(uv).all(-1)
    projected &= (uv[..., 0] >= 0) & (uv[..., 0] < w) & (uv[..., 1] >= 0) & (uv[..., 1] < h)
    if (rgb_valid & ~projected).any():
        raise ValueError('Stored RGB registration mask contains an out-of-grid projection')
    valid = rgb_valid & projected
    result = np.zeros(depth.shape, np.int32)
    ix, iy = np.floor(uv[valid]).astype(np.int64).T
    result[valid] = raw_labels[iy, ix]
    return result


def semantic_2d(input_run: Path, gt_zip: Path, tsv: Path, metadata: dict, output: Path) -> dict:
    input_run, gt_zip, tsv, output = map(Path, (input_run, gt_zip, tsv, output))
    manifest = json.loads((input_run / 'manifest.json').read_text())
    records = manifest['frames']
    ids = [int(record['frame_id']) for record in records]
    if not ids or len(set(ids)) != len(ids) or ids != manifest['expected_frame_ids']:
        raise ValueError('Prediction manifest is incomplete or has duplicate frame IDs')
    kd = np.asarray(metadata['intrinsic_depth_raw'], np.float32)[:3, :3].copy()
    kc = np.asarray(metadata['intrinsic_color_raw'], np.float32)[:3, :3].copy()
    ec, ed = (np.asarray(metadata[name], np.float32) for name in ('extrinsic_color', 'extrinsic_depth'))
    if kd.shape != (3, 3) or kc.shape != (3, 3) or ec.shape != (4, 4) or ed.shape != (4, 4):
        raise ValueError('Invalid camera calibration shapes')
    if not all(np.isfinite(a).all() for a in (kd, kc, ec, ed)) or min(kd[0, 0], kd[1, 1], kc[0, 0], kc[1, 1]) <= 0:
        raise ValueError('Invalid camera calibration values')
    kd[:2, 2] += .5; kc[:2, 2] += .5
    transform = np.linalg.inv(ec) @ ed
    mapping = np.full(65536, UNKNOWN, np.uint8)
    nyu_by_raw = np.full(65536, -1, np.int16)
    duplicate_rows = []
    with tsv.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if not {'id', 'nyu40id'}.issubset(reader.fieldnames or []):
            raise ValueError('TSV must map id to nyu40id')
        for csv_line, row in enumerate(reader, 2):
            raw, nyu = int(row['id']), int(row['nyu40id'])
            if not 0 <= raw < len(mapping) or not 0 <= nyu <= 40:
                raise ValueError('Invalid TSV label ID')
            if nyu_by_raw[raw] >= 0:
                duplicate_rows.append({'csv_line': csv_line, 'raw_id': raw,
                                       'previous_nyu40id': int(nyu_by_raw[raw]), 'new_nyu40id': nyu,
                                       'conflict': bool(nyu_by_raw[raw] != nyu)})
            # Official util.read_label_mapping assigns every row to the dict: last row wins.
            mapping[raw] = _channels(np.array([nyu]))[0]; nyu_by_raw[raw] = nyu
    mapping[0] = UNKNOWN; nyu_by_raw[0] = 0  # Official zero is unannotated/no depth.
    classes = manifest['classes']
    if [c['channel'] for c in classes] != list(range(20)) or [c['benchmark_id'] for c in classes] != NYU40_IDS.tolist():
        raise ValueError('IRSA channels differ from official ScanNet20 ordering')
    palette = np.asarray([c['color'] for c in classes] + [[180, 180, 180]], np.uint8)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'semantic_2d_summary.npz').exists():
        raise FileExistsError('Use a fresh accuracy output directory')
    per_frame, confusions = [], []
    with zipfile.ZipFile(gt_zip) as archive:
        members = {}
        for name in archive.namelist():
            path = Path(name)
            if path.suffix.lower() == '.png':
                if not path.stem.isdigit() or int(path.stem) in members:
                    raise ValueError('Ambiguous label ZIP frame IDs')
                members[int(path.stem)] = name
        for record, identifier in zip(records, ids):
            file = (input_run / record['file']).resolve()
            if file.parent != input_run.resolve() or _digest(file) != record['sha256']:
                raise ValueError('Prediction path or content differs from manifest')
            with np.load(file, allow_pickle=False) as data:
                depth, k = data['depth_m'], data['K']
                rgb_valid, valid = data['rgb_valid'], data['semantic_valid']
                p = data['class_probability']
                if (str(data['frame_id'].item()) != str(identifier) or
                        int(data['timestamp_ns'].item()) != record['source']['timestamp_ns']):
                    raise ValueError('Frame metadata differs from manifest')
                if (tuple(depth.shape) != tuple(metadata['depth_wh'][::-1]) or depth.dtype != np.float32 or
                        not np.isfinite(depth).all() or (depth < 0).any() or
                        rgb_valid.shape != depth.shape or rgb_valid.dtype != bool or
                        valid.shape != depth.shape or valid.dtype != bool):
                    raise ValueError('Invalid frame depth or masks')
                np.testing.assert_allclose(k, kd, rtol=0, atol=1e-6)
                if p.shape != (20, *depth.shape) or p.dtype != np.float32 or not np.isfinite(p).all() or (p < 0).any():
                    raise ValueError('Expected complete finite float32 class probabilities')
                np.testing.assert_allclose(p.sum(0)[valid], 1, rtol=0, atol=2e-6)
                predicted = p.argmax(0).astype(np.uint8)
                predicted[~valid | ~rgb_valid] = UNKNOWN
                if identifier not in members:
                    raise ValueError(f'Official label ZIP has no frame{identifier}')
                with archive.open(members[identifier]) as stream, Image.open(stream) as image:
                    raw = np.asarray(image).copy()
                if (raw.shape != tuple(metadata['color_wh'][::-1]) or not np.issubdtype(raw.dtype, np.integer) or
                        (raw < 0).any() or (raw >= 65536).any()):
                    raise ValueError('Official raw annotation must use the original color grid and 16-bit IDs')
                if (nyu_by_raw[np.unique(raw)] < 0).any():
                    raise ValueError('Official label image contains IDs absent from the TSV')
                sampled = _label_on_depth(raw, depth, kd, kc, transform, rgb_valid)
                gt = mapping[sampled]
            evaluated = gt < UNKNOWN
            cm = confusion_matrix(gt[evaluated], predicted[evaluated])
            report = {'frame_id': str(identifier), 'label_zip_member': members[identifier],
                      'registered_pixels': int(rgb_valid.sum()), 'ignored_gt_registered_pixels': int((rgb_valid & ~evaluated).sum()),
                      **metrics(cm)}
            per_frame.append(report); confusions.append(cm)
            np.savez_compressed(output / f'semantic_2d_{identifier:06d}.npz', gt_channel=gt,
                                pred_channel=predicted, evaluation_mask=evaluated, confusion=cm)
            if identifier in (ids[0], ids[-1]):
                Image.fromarray(palette[gt]).save(output / f'semantic_2d_{identifier:06d}_gt.png')
                Image.fromarray(palette[predicted]).save(output / f'semantic_2d_{identifier:06d}_pred.png')
    aggregate = np.sum(confusions, axis=0, dtype=np.int64)
    np.savez_compressed(output / 'semantic_2d_summary.npz', frame_ids=np.asarray(ids, np.int64),
                        confusion=aggregate, per_frame_confusion=np.stack(confusions))
    return {'frame_count': len(ids), 'per_frame': per_frame, 'aggregate': metrics(aggregate),
            'registration': 'Original RGB label grid -> existing calibrated depth grid, same float32 projection/floor sampling and stored rgb_valid; no resize',
            'labels': 'Official raw16-bit ZIP id -> TSV nyu40id -> fixed20 channels; ignored GT excluded, invalid prediction counts as unknown',
            'mapping_policy': 'ScanNet BenchmarkScripts/util.py read_label_mapping(id,nyu40id): last TSV row wins',
            'mapping_duplicate_rows': duplicate_rows,
            'mapping_conflict_count': sum(row['conflict'] for row in duplicate_rows),
            'input_manifest_sha256': _digest(input_run / 'manifest.json'),
            'gt_zip_sha256': _digest(gt_zip), 'tsv_sha256': _digest(tsv)}


def semantic_3d(vertices, gt_nyu40, visible_mask, fused_npz: Path, output: Path) -> dict:
    vertices, gt_nyu40, visible_mask = map(np.asarray, (vertices, gt_nyu40, visible_mask))
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError('Expected finite Nx3 mesh vertices')
    if (gt_nyu40.shape != (len(vertices),) or not np.issubdtype(gt_nyu40.dtype, np.integer) or
            visible_mask.shape != (len(vertices),) or visible_mask.dtype != bool):
        raise ValueError('Per-vertex integer NYU40 labels and boolean GT visibility are required')
    gt_channels = _channels(gt_nyu40)
    selected = visible_mask & (gt_channels < UNKNOWN)
    xyz, gt = vertices[selected], gt_channels[selected]
    with np.load(fused_npz, allow_pickle=False) as data:
        keys, probabilities = data['voxel_indices'], data['class_probability']
        if (keys.ndim != 2 or keys.shape[1] != 3 or keys.dtype != np.int64 or
                probabilities.shape != (len(keys), 20) or probabilities.dtype != np.float32 or
                not np.isfinite(probabilities).all() or (probabilities < 0).any()):
            raise ValueError('Invalid complete FP32 semantic voxel state')
        np.testing.assert_allclose(probabilities.sum(1), 1, rtol=0, atol=2e-6)
        if 'weight' in data and (data['weight'].shape != (len(keys),) or
                                 not np.isfinite(data['weight']).all() or (data['weight'] <= 0).any()):
            raise ValueError('Semantic state contains an unobserved or invalid weight')
        # ponytail: exact-key dict fits one scene; vectorize only if larger-map profiling warrants it.
        lookup = {tuple(key): int(label) for key, label in zip(keys, probabilities.argmax(1))}
    if len(lookup) != len(keys):
        raise ValueError('Semantic state contains duplicate voxel keys')
    voxel_keys = np.floor(xyz / .05).astype(np.int64)
    predicted = np.fromiter((lookup.get(tuple(key), UNKNOWN) for key in voxel_keys), np.uint8, count=len(xyz))
    covered = predicted < UNKNOWN
    cm = confusion_matrix(gt, predicted)
    covered_cm = confusion_matrix(gt[covered], predicted[covered])
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    file = output / 'semantic_3d.npz'
    if file.exists():
        raise FileExistsError('Use a fresh accuracy output directory')
    np.savez_compressed(file, vertices=xyz, gt_vertex_indices=np.flatnonzero(selected),
                        gt_nyu40=gt_nyu40[selected], gt_channel=gt,
                        pred_channel=predicted, covered=covered, voxel_indices=voxel_keys,
                        confusion=cm, covered_only_confusion=covered_cm)
    return {'all_visible': metrics(cm), 'covered_only': metrics(covered_cm),
            'coverage': float(covered.mean()) if len(covered) else None,
            'visible_gt_vertices': int(visible_mask.sum()), 'evaluated_gt_vertices': len(gt),
            'ignored_visible_gt_vertices': int((visible_mask & (gt_channels == UNKNOWN)).sum()),
            'fused_state_sha256': _digest(fused_npz), 'voxel_size_m': .05,
            'query': 'Exact floor(xyz/0.05) key; missing voxels predict unknown20 and count as false negatives',
            'covered_only_note': 'Diagnostic on predicted-covered vertices; not the primary all-visible score'}


def check():
    gt = np.array([0, 1, 4, 19], np.uint8)
    pred = np.array([0, 1, 20, 20], np.uint8)
    report = metrics(confusion_matrix(gt, pred))
    assert report['miou'] == .5 and report['pixel_accuracy'] == .5 and report['coverage'] == .5
    assert metrics(np.zeros((20, 21), np.int64))['miou'] is None
    np.testing.assert_array_equal(_channels(np.array([0, 1, 13, 14, 39, 40])), [20, 0, 20, 12, 19, 20])
    kd = np.array([[1, 0, 1], [0, 1, 1], [0, 0, 1]], np.float32)
    kc = np.array([[2, 0, 1.6], [0, 1, 1], [0, 0, 1]], np.float32)
    valid = np.array([[True, True], [True, False]])
    sampled = _label_on_depth(np.arange(1, 9).reshape(2, 4), np.ones((2, 2), np.float32),
                              kd, kc, np.eye(4, dtype=np.float32), valid)
    np.testing.assert_array_equal(sampled, [[1, 3], [5, 0]])
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='.accuracy-check-') as folder:
        folder = Path(folder)
        assert folder.resolve().parent == Path(__file__).resolve().parent
        p = np.zeros((2, 20), np.float32); p[0, 0] = p[1, 1] = 1
        file = folder / 'state.npz'
        np.savez(file, voxel_indices=np.array([[-1, 0, 0], [0, 0, 0]], np.int64), class_probability=p)
        xyz = np.array([[-.001, .001, .001], [.001, .001, .001], [.051, .001, .001], [.001, .051, .001]])
        report = semantic_3d(xyz, np.array([1, 2, 5, 39]), np.ones(4, bool), file, folder)
        assert report['all_visible']['miou'] == .5 and report['coverage'] == .5
        assert report['covered_only']['miou'] == 1
        input_run = folder / 'input'; input_run.mkdir()
        p2 = np.zeros((20, 2, 2), np.float32)
        p2[0, 0, 0] = p2[1, 0, 1] = p2[0, 1, 1] = 1
        frame = input_run / 'frame.npz'
        np.savez(frame, depth_m=np.ones((2, 2), np.float32), K=kd, rgb_valid=valid,
                 semantic_valid=np.array([[True, True], [False, True]]), class_probability=p2,
                 frame_id='7', timestamp_ns=np.int64(7 * 10**9 // 30))
        classes = [{'channel': i, 'benchmark_id': int(n), 'color': [i, 0, 0]} for i, n in enumerate(NYU40_IDS)]
        manifest = {'expected_frame_ids': [7], 'classes': classes,
                    'frames': [{'frame_id': '7', 'source': {'timestamp_ns': 7 * 10**9 // 30},
                                'file': frame.name, 'sha256': _digest(frame)}]}
        (input_run / 'manifest.json').write_text(json.dumps(manifest))
        label_zip, tsv = folder / 'labels.zip', folder / 'labels.tsv'
        png = io.BytesIO(); Image.fromarray(np.arange(1, 9, dtype=np.uint16).reshape(2, 4)).save(png, format='PNG')
        with zipfile.ZipFile(label_zip, 'w') as archive:
            archive.writestr('label-filt/7.png', png.getvalue())
        tsv.write_text('id\tnyu40id\n' + ''.join(f'{i}\t{ {1: 1, 3: 14, 5: 5}.get(i, 0)}\n' for i in range(1, 9))
                       + '1\t1\n')  # Synonyms may repeat an unchanged raw-ID mapping.
        kd_raw, kc_raw = kd.copy(), kc.copy(); kd_raw[:2, 2] -= .5; kc_raw[:2, 2] -= .5
        metadata = {'intrinsic_depth_raw': kd_raw, 'intrinsic_color_raw': kc_raw,
                    'extrinsic_depth': np.eye(4), 'extrinsic_color': np.eye(4),
                    'depth_wh': [2, 2], 'color_wh': [4, 2]}
        result = semantic_2d(input_run, label_zip, tsv, metadata, folder / '2d')
        assert result['aggregate']['evaluated_count'] == 3
        assert result['aggregate']['miou'] == .25 and result['aggregate']['pixel_accuracy'] == 1/3
        with np.load(folder / '2d/semantic_2d_000007.npz') as data:
            np.testing.assert_array_equal(data['gt_channel'], [[0, 12], [4, 20]])
            assert data['pred_channel'][1, 0] == UNKNOWN
        conflict = folder / 'conflict.tsv'
        conflict.write_text(tsv.read_text() + '1\t2\n2\t13\n')
        last_wins = semantic_2d(input_run, label_zip, conflict, metadata, folder / 'last_wins')
        assert last_wins['mapping_conflict_count'] == 2
        assert len(last_wins['mapping_duplicate_rows']) == 3
        with np.load(folder / 'last_wins/semantic_2d_000007.npz') as data:
            assert data['gt_channel'][0, 0] == 1  # The final row remaps raw1 from wall to floor.
    print('SEMANTIC_ACCURACY_CPU_CHECK_OK')


if __name__ == '__main__':
    if sys.argv[1:] != ['--check']:
        raise SystemExit('Use --check, or import semantic_2d/semantic_3d')
    check()
