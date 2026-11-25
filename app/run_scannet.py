"""Small real-sequence geometry check, using official nvblox integrations only."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
from project_paths import ROOT
import subprocess
import sqlite3
import sys
import time
import traceback
import cv2
import numpy as np
import torch
from nvblox_torch.mapper import Mapper
from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType as Type
from scannet_sequence import ScanNetSequence
from occupancy_snapshot import read_occupancy_snapshot, write_occupied_ply


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            result.update(block)
    return result.hexdigest()


def check_database(path, layer):
    with sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True) as database:
        if database.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise RuntimeError('Invalid native map snapshot: ' + str(path))
        table = {'occupancy': 'occupancy_layer_data', 'tsdf': 'tsdf_layer_data'}[layer]
        if database.execute('SELECT COUNT(*) FROM ' + table).fetchone()[0] <= 0:
            raise RuntimeError('Empty native layer: ' + layer)


def run(args, output):
    sequence = ScanNetSequence(args.input)
    mapper = Mapper([args.voxel, args.voxel], [Type.TSDF, Type.OCCUPANCY])
    records, checkpoints, positions = [], [], []
    started = time.monotonic()
    for frame, info in sequence.frames(args.frames):
        if frame is None:
            records.append(info)
            continue
        a = frame.nvblox_inputs()
        mapper.add_depth_frame(a['depth'], a['pose'], a['sensor'], mapper_id=0)
        mapper.add_depth_frame(a['depth'], a['pose'], a['sensor'], mapper_id=1)
        mapper.add_color_frame(a['rgb'], a['pose'], a['sensor'], a['color_mask'], mapper_id=0)
        torch.cuda.synchronize()
        info.update(valid_depth_pixels=int((frame.depth_m > 0).sum()),
                    valid_rgb_pixels=int(frame.rgb_valid.sum()),
                    camera_to_world=frame.T_map_camera.tolist())
        records.append(info)
        positions.append(frame.T_map_camera[:3, 3].tolist())
        index = info['index']
        if not checkpoints or index in (args.frames // 2 - 1, args.frames - 1):
            # Checkpoints retain native values; no TSDF/occupancy conflict or cleanup policy.
            stem = f'frame_{index:04d}'
            snapshot = output / (stem + '_occupancy.blox')
            mapper.save_map(str(snapshot), mapper_id=1)
            check_database(snapshot, 'occupancy')
            _, _, occupancy_metadata = read_occupancy_snapshot(snapshot)
            mapper.update_color_mesh(mapper_id=0)
            mesh = mapper.get_color_mesh(mapper_id=0)
            mesh.save(str(output / (stem + '_surface.ply')))
            checkpoints.append({'frame': index, 'vertices': len(mesh.vertices()),
                                'triangles': len(mesh.triangles()), 'stem': stem,
                                'occupancy': occupancy_metadata, 'occupancy_sha256': sha256(snapshot)})
            cv2.imwrite(str(output / (stem + '_rgb.png')),
                        cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
            depth_view = cv2.applyColorMap(np.uint8(np.clip(frame.depth_m / 5, 0, 1) * 255),
                                           cv2.COLORMAP_TURBO)
            depth_view[frame.depth_m == 0] = 0
            cv2.imwrite(str(output / (stem + '_depth.png')), depth_view)
        if (index + 1) % 50 == 0:
            print(f'Integrated record {index + 1}/{args.frames}', flush=True)
    integrated = sum('skipped' not in record for record in records)
    if len(records) != args.frames or not integrated:
        raise RuntimeError('Incomplete or empty replay')
    mapper.save_map(str(output / 'tsdf.blox'), mapper_id=0)
    mapper.save_map(str(output / 'occupancy.blox'), mapper_id=1)
    check_database(output / 'tsdf.blox', 'tsdf')
    check_database(output / 'occupancy.blox', 'occupancy')
    centers, scores, occupancy_metadata = read_occupancy_snapshot(output / 'occupancy.blox')
    if not occupancy_metadata['positive_voxels'] or not occupancy_metadata['negative_voxels']:
        raise RuntimeError('No occupied/free evidence in final native snapshot')
    if len(checkpoints) < 2 or len({c['occupancy_sha256'] for c in checkpoints}) != len(checkpoints):
        raise RuntimeError('No independently saved occupancy update between checkpoints')
    np.savez_compressed(output / 'occupancy_voxels.npz', centers=centers, log_odds=scores,
                        voxel_size_m=occupancy_metadata['voxel_size_m'])
    write_occupied_ply(output / 'occupied_centers.ply', centers, scores)
    (output / 'frames.json').write_text(json.dumps(records, indent=2) + '\n')
    result = {
        'input': sequence.metadata, 'requested_records': args.frames,
        'read_records': len(records), 'integrated_frames': integrated,
        'skipped_frames': args.frames - integrated, 'voxel_size_m': args.voxel,
        'checkpoints': checkpoints, 'trajectory_positions': positions,
        'occupancy': occupancy_metadata,
        'camera_translation_span_m': np.ptp(positions, axis=0).tolist(),
        'wall_seconds_including_io_mesh_and_snapshot': time.monotonic() - started,
        'timing_note': 'Correctness check with sync, I/O and exports; not a formal FPS benchmark',
        'source_hashes': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')},
        'native_commit': subprocess.check_output(
            ['git', '-C', str(args.root / 'src/nvblox'), 'rev-parse', 'HEAD'], text=True).strip(),
        'native_git_status': subprocess.check_output(
            ['git', '-C', str(args.root / 'src/nvblox'), 'status', '--porcelain'], text=True),
        'scope': 'Native geometry only. No semantics, instances, cross-layer decisions or cleanup.',
    }
    result['outputs'] = {p.name: {'bytes': p.stat().st_size, 'sha256': sha256(p)}
                         for p in output.iterdir() if p.is_file() and p.name != 'command.json'}
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('read_records', 'integrated_frames',
                                           'skipped_frames', 'checkpoints')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=200)
    parser.add_argument('--voxel', type=float, default=0.05)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.root.resolve() != ROOT:
        parser.error('Use the authorized personal project')
    if not np.isfinite(args.voxel) or args.voxel <= 0:
        parser.error('voxel must be positive and finite')
    output = args.root / 'runs' / ('scannet_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    command = {'started': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'argv': sys.argv, 'output': str(output), 'scope': str(args.root),
               'rollback': 'New unique run only; no shared configuration changed.'}
    (output / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
    print('RUN_DIR=' + str(output), flush=True)
    try:
        run(args, output)
        command['exit_code'] = 0
    except Exception:
        command['exit_code'] = 1
        (output / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        command['finished'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with (args.root / 'manifests/commands.jsonl').open('a') as log:
            log.write(json.dumps(command) + '\n')
        (output / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
