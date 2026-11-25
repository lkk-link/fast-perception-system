"""Complete ScanNet sequence replay using the unchanged five-room mapping core.

Original IDs stay original; invalid official poses are recorded, never repaired.
Packed validity masks keep complete-sequence evidence out of the RAM working set.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

from rgbd_frame import _pose

from project_paths import ROOT, online_adapter_path


def unpack_record(stream, fmt):
    size = struct.calcsize('<'+fmt)
    data = stream.read(size)
    if len(data) != size: raise EOFError('Truncated original ScanNet record header')
    return struct.unpack('<'+fmt, data)


def scan_pose_records(sequence, limit):
    """Inspect every original record boundary before choosing diagnostic samples."""
    accepted, rejected = [], []
    file_size = sequence.path.stat().st_size
    with sequence.path.open('rb') as stream:
        stream.seek(sequence.offset)
        for index in range(limit):
            pose = np.asarray(unpack_record(stream, '16f'), np.float32).reshape(4, 4)
            tc, td, color_bytes, depth_bytes = unpack_record(stream, 'QQQQ')
            if color_bytes > 64*1024**2 or depth_bytes > sequence.dw*sequence.dh*4:
                raise ValueError(f'Invalid compressed sizes at original frame {index}')
            end = stream.tell()+color_bytes+depth_bytes
            if end > file_size:
                raise EOFError(f'Truncated original frame {index}')
            stream.seek(end)
            reason = None
            if not np.isfinite(pose).all():
                reason = 'non-finite official camera pose'
            else:
                try: _pose(pose)
                except ValueError as error: reason = 'invalid official rigid camera pose: '+str(error)
            if reason:
                rejected.append({'index': index, 'frame_id': str(index), 'reason': reason,
                    'raw_color_timestamp_us': tc, 'raw_depth_timestamp_us': td, 'end_offset': end})
            else:
                accepted.append(index)
    return accepted, rejected


def contiguous_ranges(ids):
    if not ids: return
    start = previous = ids[0]
    for identifier in ids[1:]:
        if identifier != previous+1:
            yield start, previous+1
            start = identifier
        previous = identifier
    yield start, previous+1


def accepted_frames(sequence, ids):
    # ponytail: reuse the trusted decoder; only rare rejected-pose gaps reread a prefix.
    for start, stop in contiguous_ranges(ids):
        yield from sequence.frames(stop, start=start)


def run(args, output):
    import torch
    from online_irsa_direct import IRSADirect
    from online_mapping import OnlineMapping
    from online_instances import OnlineInstances
    from run_five_room_mapping import snapshot
    from run_scannet import sha256
    from scannet_sequence import ScanNetSequence

    sequence = ScanNetSequence(args.input)
    limit = sequence.count if args.max_frames is None else args.max_frames
    if not 1 <= limit <= sequence.count: raise ValueError('Invalid original-record limit')
    if (sequence.dh, sequence.dw) != (480, 640): raise ValueError('Keep the validated native640x480 input')
    accepted, rejected = scan_pose_records(sequence, limit)
    (output/'rejected_frames.json').write_text(json.dumps(rejected, indent=2)+'\n')
    if not accepted: raise ValueError('No valid official poses in the requested sequence')
    prediction_ids = set(np.asarray(accepted)[np.rint(np.linspace(0, len(accepted)-1,
        min(args.save_predictions, len(accepted)))).astype(int)].tolist()) if args.save_predictions else set()
    adapter = online_adapter_path()
    if Path(sys.executable).parent.parent != ROOT/'env-unified':
        raise RuntimeError('Use the already validated env-unified/bin/python')
    mapping = OnlineMapping(cache_adapter_path=adapter, local_adaptation=args.local_adaptation)
    pool_library = getattr(args, 'feature_pool_library', None)
    memory_reuse = {'enabled': False}
    if pool_library is not None:
        pool_library = Path(pool_library).resolve()
        if not pool_library.is_relative_to(ROOT) or not pool_library.is_file():
            raise ValueError('Use the isolated personal feature-pool adapter')
        torch.ops.load_library(str(pool_library))
        memory_reuse = {'enabled': True, 'library': str(pool_library),
            'library_sha256': sha256(pool_library),
            'build_manifest_sha256': sha256(pool_library.with_name('build_manifest.json')),
            'operation': 'Return prior-frame scratch feature blocks to the existing native pool before unchanged mapping.update; original internal clear remains'}
    instances = OnlineInstances(mapping.state, measured_shape=args.local_adaptation) if args.instances else None
    predictions = output/'predictions'; predictions.mkdir()
    sources = output/'runtime_sources'; sources.mkdir()
    source_names = [Path(__file__).name, 'run_five_room_mapping.py', 'online_irsa_direct.py',
        'online_irsa.py', 'online_mapping.py', 'online_clearing.py', 'online_semantic_state.py',
        'irsa_frame.py', 'rgbd_frame.py', 'scannet_sequence.py', 'run_scannet.py', 'project_paths.py', 'model_lock.py']
    if args.instances: source_names += [p.name for p in Path(__file__).parent.glob('online_instance*.py')]
    if args.local_adaptation: source_names += ['local_tsdf_adaptation.py', 'tsdf_local_views.py']
    for name in source_names: shutil.copy2(Path(__file__).with_name(name), sources/name)
    width_bytes = (sequence.dh*sequence.dw+7)//8
    rgb_bits = np.lib.format.open_memmap(output/'rgb_valid_bits.npy', mode='w+', dtype=np.uint8,
        shape=(len(accepted), width_bytes))
    sensor_bits = np.lib.format.open_memmap(output/'sensor_valid_bits.npy', mode='w+', dtype=np.uint8,
        shape=(len(accepted), width_bytes))
    frames, rows, poses, prediction_records = [], [], [], []
    worker = None
    started = time.perf_counter()
    try:
        worker = IRSADirect(output, (sequence.dh, sequence.dw), instances=args.instances)
        model_metadata = worker.metadata
        model_files = worker.model_files
        iterator = iter(accepted_frames(sequence, accepted))
        with (output/'timing.jsonl').open('w') as timing:
            for ordinal, original_id in enumerate(accepted):
                frame_start = time.perf_counter()
                try: frame, info = next(iterator)
                except Exception as error:
                    raise RuntimeError(f'Decode failed at original frame {original_id}; input corruption is not silently skipped') from error
                if frame is None or info['index'] != original_id or frame.frame_id != str(original_id):
                    raise RuntimeError('Decoded original frame differs from the fixed accepted list')
                decode_s = time.perf_counter()-frame_start
                tick = time.perf_counter()
                probability, valid, inference = worker.predict(frame)
                irsa_s = time.perf_counter()-tick
                recycle_s, recycled_blocks = 0., 0
                if memory_reuse['enabled']:
                    tick = time.perf_counter()
                    recycled_blocks = torch.ops.fast_perception_feature_pool.recycle_feature_blocks(mapping.mapper.get_c_mapper(), 0)
                    recycle_s = time.perf_counter()-tick
                stats = mapping.update(frame, probability, valid, audit=False, instance_trace=args.instances)
                instance_input = None
                if instances is not None:
                    instance_input = worker.instance_output
                    if instance_input is None: raise RuntimeError('Bound instance output missing')
                    projection = stats.pop('instance_projection')
                    tick = time.perf_counter()
                    instance_stats = instances.update(frame, instance_input['frame_instance_id'],
                        instance_input['segments'], projection, descriptors=instance_input['descriptors'], audit=False)
                    torch.cuda.synchronize()
                    stats['instance_seconds'] = time.perf_counter()-tick
                    instance_stats.pop('audit', None)
                    stats['instances'] = instance_stats
                compute_s = time.perf_counter()-frame_start
                export_start = time.perf_counter()
                stats.pop('audit', None)
                rgb_bits[ordinal] = np.packbits(frame.rgb_valid.ravel(), bitorder='little')
                sensor = frame.depth_m > 0
                sensor_bits[ordinal] = np.packbits(sensor.ravel(), bitorder='little')
                info.update(frame_id=frame.frame_id, camera_to_world=frame.T_map_camera.tolist(),
                    K=frame.K.tolist(), valid_depth_pixels=int(sensor.sum()), valid_rgb_pixels=int(frame.rgb_valid.sum()))
                frames.append(info); poses.append(frame.T_map_camera)
                if original_id in prediction_ids:
                    file = predictions/f'frame_{original_id:06d}.npz'
                    payload = {key: getattr(frame, key) for key in
                        ['rgb', 'depth_m', 'rgb_valid', 'K', 'T_map_camera', 'frame_id', 'timestamp_ns']}
                    if instance_input is not None:
                        payload['frame_instance_id'] = instance_input['frame_instance_id']
                        payload['segments_json'] = np.asarray(json.dumps(instance_input['segments']))
                    np.savez_compressed(file, **payload, class_probability=probability, semantic_valid=valid)
                    prediction_records.append({'frame_id': original_id, 'file': file.name,
                        'sha256': sha256(file), 'source': info.copy()})
                    del payload
                row = {**stats, 'ordinal': ordinal, 'original_frame_id': original_id,
                    'decode_seconds': decode_s, 'irsa_roundtrip_seconds': irsa_s,
                    'irsa_model_seconds': inference['model_seconds'],
                    'feature_pool_recycle_seconds': recycle_s, 'feature_pool_recycled_blocks': recycled_blocks,
                    'processing_seconds_including_decode_ipc': compute_s,
                    'audit_and_snapshot_seconds': time.perf_counter()-export_start,
                    'wall_frame_seconds': time.perf_counter()-frame_start,
                    'input_binding_sha256': inference['input_sha256']}
                timing.write(json.dumps(row)+'\n'); timing.flush(); rows.append(row)
                if (ordinal+1) % 25 == 0 or ordinal == len(accepted)-1:
                    rgb_bits.flush(); sensor_bits.flush()
                    print(json.dumps({'processed': ordinal+1, 'valid_total': len(accepted),
                        'original_frame_id': original_id, 'rejected': len(rejected),
                        'processing_ms': 1000*compute_s}), flush=True)
                del probability, valid, instance_input
        try: next(iterator)
        except StopIteration: pass
        else: raise RuntimeError('Unexpected extra accepted record')
        checkpoint_summary = snapshot(mapping, output, accepted[-1], final=True, instances=instances)
        (output/f'frame_{accepted[-1]:04d}_surface.ply').rename(output/'final_surface.ply')
    finally:
        rgb_bits.flush(); sensor_bits.flush()
        if worker is not None: worker.close()
    if worker.exit_code != 0 or worker.forced_termination: raise RuntimeError('IRSA shutdown failed')
    if checkpoint_summary['semantic_voxels'] == 0: raise RuntimeError('No final semantic map')
    np.savez_compressed(output/'camera_inputs.npz', frame_ids=np.asarray(accepted, np.int64),
        poses=np.asarray(poses, np.float32), K=sequence.kd, depth_wh=np.array([sequence.dw, sequence.dh]),
        bitorder=np.asarray('little'))
    (output/'frames.json').write_text(json.dumps(frames, indent=2)+'\n')
    mask_metadata = {'shape': [len(accepted), sequence.dh, sequence.dw],
        'storage_shape': [len(accepted), width_bytes], 'dtype': 'uint8', 'bitorder': 'little',
        'packing': 'Per-frame C-order HxW mask, np.packbits(mask.ravel(), bitorder=little)',
        'files': {'rgb_valid': 'rgb_valid_bits.npy', 'sensor_valid': 'sensor_valid_bits.npy'},
        'sensor_valid_definition': 'Actual decoded depth_m>0; geometric max-depth clipping is evaluation config',
        'binding': 'Row order equals camera_inputs.npz/frame_ids and frames.json original IDs'}
    (output/'mask_metadata.json').write_text(json.dumps(mask_metadata, indent=2)+'\n')
    manifest = {'expected_frame_ids': [x['frame_id'] for x in prediction_records],
        'frames': prediction_records, 'classes': model_metadata['classes'], 'input_source': sequence.metadata,
        'irsa_metadata': model_metadata, 'scope': 'Uniform samples of valid original IDs for illustration; all valid original records contribute to final map.'}
    (predictions/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    warmup = min(5, len(rows)-1); warm = rows[warmup:]
    names = ['geometry_seconds', 'clearing_seconds', 'projection_seconds', 'fusion_seconds',
        'total_mapping_seconds', 'irsa_roundtrip_seconds', 'processing_seconds_including_decode_ipc', 'wall_frame_seconds']
    if args.instances: names.append('instance_seconds')
    if args.local_adaptation: names.append('adaptation_seconds')
    timings = {name: {'mean_ms': 1000*float(np.mean([r[name] for r in warm])),
        'median_ms': 1000*float(np.median([r[name] for r in warm])),
        'p95_ms': 1000*float(np.quantile([r[name] for r in warm], .95))} for name in names}
    processing_total = sum(r['processing_seconds_including_decode_ipc'] for r in warm)
    result = {'passed': True, 'input': sequence.metadata, 'input_sha256': sha256(args.input),
        'frames': len(frames), 'original_records_requested': limit, 'source_records': sequence.count,
        'full_sequence': limit == sequence.count, 'rejected_records': len(rejected),
        'accepted_original_frame_ids': accepted, 'checkpoints': [checkpoint_summary],
        'input_manifest': str(predictions/'manifest.json'), 'policy_config': mapping.policy.config,
        'pose_error_m': mapping.pose_error_m, 'angular_error_rad': mapping.angular_error_rad,
        'timing': timings, 'warmup_frames_excluded_from_summary': warmup,
        'processing_fps': len(warm)/processing_total, 'processing_seconds_after_warmup': processing_total,
        'audit_enabled': False, 'irsa': model_metadata, 'model_files': model_files,
        'worker_shutdown': {'exit_code': worker.exit_code, 'forced_termination': worker.forced_termination},
        'wall_seconds_with_load_audit_exports': time.perf_counter()-started,
        'native_feature_weight_meaning': 'Presence=1; authoritative FP32 state remains in online_state.npz',
        'native_adapter': mapping.native_adapter_info,
        'environment': {'python': sys.version, 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name()},
        'source_hashes': {name: sha256(sources/name) for name in source_names},
        'source_revisions': {name: subprocess.check_output(['git', '-C', str(ROOT/'src'/name),
            'rev-parse', 'HEAD'], text=True).strip() for name in ['nvblox', 'IRSAFormer']},
        'instance_fusion_enabled': args.instances, 'instance_config': instances.config if instances else None,
        'instance_shape_source': 'reliable_current_depth' if args.local_adaptation else 'accepted_projection',
        'runtime_mode': 'unified', 'local_adaptation_enabled': args.local_adaptation,
        'native_feature_pool_reuse': memory_reuse,
        'local_adaptation_config': mapping.local_adaptation.config if mapping.local_adaptation else None,
        'scope': 'Complete chronological valid-record replay under official poses. No SLAM pose estimation, simulator or robot motion. Synthetic30Hz input timestamps; processing_fps excludes diagnostic export/model load.'}
    result['output_hashes'] = {str(p.relative_to(output)): sha256(p) for p in output.rglob('*')
        if p.is_file() and p.name not in ['command.json', 'irsa_ipc.bin']}
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print('COMPLETE_SEQUENCE_MAPPING_OK', flush=True)


def check():
    from types import SimpleNamespace
    assert list(contiguous_ranges([0, 1, 3, 6, 7])) == [(0, 2), (3, 4), (6, 8)]
    assert list(contiguous_ranges([])) == []
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix='.full-sequence-check-') as directory:
        file = Path(directory)/'records.bin'
        bad, missing = np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)
        bad[0, 0] = 2; missing[1, 1] = np.nan
        with file.open('wb') as stream:
            for index, pose in enumerate([np.eye(4, dtype=np.float32), missing, bad, np.eye(4, dtype=np.float32)]):
                stream.write(struct.pack('<16f', *pose.ravel()))
                stream.write(struct.pack('<QQQQ', index, index, 1, 1)); stream.write(b'xx')
        valid, rejected = scan_pose_records(SimpleNamespace(path=file, offset=0, dw=2, dh=2), 4)
        assert valid == [0, 3] and [r['index'] for r in rejected] == [1, 2]
        assert 'non-finite' in rejected[0]['reason'] and 'rigid' in rejected[1]['reason']
        mask = np.array([[1, 0, 1], [0, 1, 0]], bool)
        np.testing.assert_array_equal(np.unpackbits(np.packbits(mask.ravel(), bitorder='little'),
            bitorder='little', count=mask.size).reshape(mask.shape).astype(bool), mask)
    print('COMPLETE_SEQUENCE_INPUT_CHECK_OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--instances', action='store_true')
    parser.add_argument('--local-adaptation', action='store_true')
    parser.add_argument('--runtime', choices=['unified'], default='unified')
    parser.add_argument('--save-predictions', type=int, default=30)
    parser.add_argument('--max-frames', type=int, help='Explicit prefix smoke check only; omitted for full-sequence scoring')
    parser.add_argument('--feature-pool-library', type=Path, help='Isolated native scratch-block reuse; no mapping/model change')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check: check(); raise SystemExit(0)
    if args.input is None or not args.input.resolve().is_relative_to(ROOT/'data'):
        parser.error('Use a personal ScanNet input under project/data')
    if Path.cwd().resolve() != ROOT or args.save_predictions < 0:
        parser.error('Use the personal project and a nonnegative diagnostic sample count')
    output = args.output or ROOT/'runs'/('ten_room_mapping_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'))
    if not output.resolve().is_relative_to(ROOT/'runs') or output.exists():
        parser.error('Use a fresh personal runs directory')
    output.mkdir(parents=True)
    (ROOT/'manifests').mkdir(exist_ok=True)
    command = {'started_utc': datetime.now(timezone.utc).isoformat(), 'argv': sys.argv, 'output': str(output),
        'rollback': 'New application entry and new runs only; existing algorithms/environments/inputs/results unchanged.'}
    print('RUN_DIR='+str(output), flush=True)
    try: run(args, output); command['exit_code'] = 0
    except BaseException:
        command['exit_code'] = 1; (output/'error.txt').write_text(traceback.format_exc()); raise
    finally:
        command['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (output/'command.json').write_text(json.dumps(command, indent=2)+'\n')
        with (ROOT/'manifests/commands.jsonl').open('a') as stream: stream.write(json.dumps(command)+'\n')
