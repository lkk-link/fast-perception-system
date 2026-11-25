"""Five-room test entry: unchanged online algorithm, uniform30 predictions and all300 RGB-valid masks."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from online_irsa import IRSAProcess
from online_mapping import OnlineMapping
from run_scannet import check_database, sha256
from scannet_sequence import ScanNetSequence

from project_paths import ROOT, online_adapter_path


def snapshot(mapping, output, index, *, final=False, instances=None):
    state = mapping.state.export()
    if len(state['voxel_indices']):
        np.testing.assert_allclose(state['class_probability'].sum(1), 1, atol=2e-6, rtol=0)
    np.savez_compressed(output/f'fused_{index+1:04d}.npz', **state)
    if final:
        np.savez_compressed(output/'fused_final.npz', **state)
        np.savez_compressed(output/'online_state.npz', **mapping.state.checkpoint())
        # Native snapshot stores class means + presence; FP32 sums/W remain in online_state.npz.
        native = mapping.state.write_native_layer(mapping.mapper.feature_layer_view(0))
        mapping.mapper.save_map(str(output/'tsdf.blox'), mapper_id=0)
        mapping.mapper.save_map(str(output/'occupancy.blox'), mapper_id=1)
        check_database(output/'tsdf.blox', 'tsdf'); check_database(output/'occupancy.blox', 'occupancy')
        mapping.mapper.update_color_mesh(mapper_id=0)
        mesh = mapping.mapper.get_color_mesh(mapper_id=0)
        mesh.save(str(output/f'frame_{index:04d}_surface.ply'))
    else: native = None
    instance_summary = None
    if instances is not None:
        exported = instances.export()
        np.savez_compressed(output/f'instances_{index+1:04d}.npz', **exported)
        if final:
            np.savez_compressed(output/'instances_final.npz', **exported)
            np.savez_compressed(output/'instances_state.npz', **instances.checkpoint())
        instance_summary = json.loads(str(exported['catalog_json'].item()))
    return {'frame': index, 'semantic_voxels': len(state['voxel_indices']),
            'blocks': len(mapping.state.block_keys), 'native_feature_snapshot': native,
            'instance_catalog': instance_summary}


def run(args, output):
    assert args.frames == 300 and args.save_predictions == 30
    prediction_ids = set(np.rint(np.linspace(0, 299, 30)).astype(int).tolist())
    rgb_valid_all = []
    sequence = ScanNetSequence(args.input)
    assert args.frames <= sequence.count and sequence.dh == 480 and sequence.dw == 640
    adapter_path = (online_adapter_path()
                    if args.runtime != 'dual' else None)
    if args.runtime != 'dual' and Path(sys.executable).parent.parent != ROOT/'env-unified':
        raise RuntimeError('Unified trial must run with env-unified/bin/python')
    mapping = OnlineMapping(cache_adapter_path=adapter_path, local_adaptation=args.local_adaptation)
    instances = None
    if args.instances:
        from online_instances import OnlineInstances
        instances = OnlineInstances(mapping.state, measured_shape=args.local_adaptation)
    predictions = output/'predictions'; predictions.mkdir()
    audits = output/'audit'; audits.mkdir()
    instance_audits = output/'instance_audit'
    if args.instances and args.audit: instance_audits.mkdir()
    sources = output/'runtime_sources'; sources.mkdir()
    source_names = [Path(__file__).name, 'online_irsa.py', 'online_mapping.py', 'online_clearing.py',
                    'online_semantic_state.py', 'irsa_frame.py', 'rgbd_frame.py', 'scannet_sequence.py']
    if args.instances:
        source_names += [p.name for p in Path(__file__).parent.glob('online_instance*.py')]
    if args.runtime == 'unified': source_names.append('online_irsa_direct.py')
    if args.local_adaptation: source_names += ['local_tsdf_adaptation.py', 'tsdf_local_views.py']
    for name in source_names: (sources/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    frames, rows, checkpoints, prediction_records = [], [], [], []
    adaptation_audits = output/'adaptation_audit'
    if args.local_adaptation and args.audit: adaptation_audits.mkdir()
    worker = None
    started = time.perf_counter()
    try:
        if args.runtime == 'unified':
            from online_irsa_direct import IRSADirect
            worker = IRSADirect(output, (sequence.dh, sequence.dw), instances=args.instances)
        else:
            python = ROOT/'env-unified/bin/python' if args.runtime == 'unified-process' else None
            worker = IRSAProcess(output, (sequence.dh, sequence.dw), instances=args.instances, python=python)
        model_metadata = worker.metadata
        model_files = model_metadata['model_files']
        iterator = iter(sequence.frames(args.frames))
        with (output/'timing.jsonl').open('w') as timing:
            for index in range(args.frames):
                frame_start = time.perf_counter()
                frame, info = next(iterator)
                if frame is None or info['index'] != index: raise RuntimeError('Missing or invalid original frame')
                decode_s = time.perf_counter()-frame_start
                tick = time.perf_counter()
                probability, valid, inference = worker.predict(frame)
                rpc_s = time.perf_counter()-tick
                stats = mapping.update(frame, probability, valid, audit=args.audit,
                                       instance_trace=args.instances)
                instance_input, instance_trace = None, None
                if instances is not None:
                    instance_input = worker.instance_output
                    if instance_input is None: raise RuntimeError('Bound instance output missing')
                    projection = stats.pop('instance_projection')
                    tick = time.perf_counter()
                    instance_stats = instances.update(frame, instance_input['frame_instance_id'],
                        instance_input['segments'], projection,
                        descriptors=instance_input['descriptors'], audit=args.audit)
                    torch.cuda.synchronize()
                    stats['instance_seconds'] = time.perf_counter()-tick
                    instance_trace = instance_stats.pop('audit', None)
                    stats['instances'] = instance_stats
                compute_s = time.perf_counter()-frame_start
                export_start = time.perf_counter()
                trace = stats.pop('audit', None)
                if trace is not None:
                    np.savez_compressed(audits/f'frame_{index:06d}.npz',
                        **{key: value.detach().cpu().numpy() for key, value in trace.items()})
                if args.local_adaptation and args.audit:
                    payload = {key: value.detach().cpu().numpy() for key, value in mapping.last_adaptation_audit.items()}
                    if mapping.last_adaptation_evidence is not None:
                        payload.update({'evidence_'+key: value.detach().cpu().numpy()
                            for key, value in mapping.last_adaptation_evidence.items()})
                    np.savez_compressed(adaptation_audits/f'frame_{index:06d}.npz', **payload)
                    del payload
                if args.instances and args.audit:
                    descriptor_ids = sorted(instance_input['descriptors'])
                    descriptor_values = np.asarray([instance_input['descriptors'][k] for k in descriptor_ids],
                        np.float32).reshape(len(descriptor_ids), -1) if descriptor_ids else np.empty((0, 1024), np.float32)
                    observed = {key: value.detach().cpu().numpy() for key, value in projection.items()}
                    if instance_trace is not None:
                        for key, value in instance_trace.items():
                            observed['instance_'+key] = (value.detach().cpu().numpy()
                                if isinstance(value, torch.Tensor) else np.asarray(value))
                    np.savez_compressed(instance_audits/f'frame_{index:06d}.npz', **observed,
                        frame_instance_id=instance_input['frame_instance_id'],
                        segments_json=np.asarray(json.dumps(instance_input['segments'])),
                        descriptor_ids=np.asarray(descriptor_ids, np.int64), descriptors=descriptor_values,
                        associations_json=np.asarray(json.dumps(stats['instances']['associations'])))
                rgb_valid_all.append(frame.rgb_valid.copy())
                if index in prediction_ids:
                    file = predictions/f'frame_{index:06d}.npz'
                    payload = {key: getattr(frame, key) for key in
                        ['rgb', 'depth_m', 'rgb_valid', 'K', 'T_map_camera', 'frame_id', 'timestamp_ns']}
                    if instance_input is not None:
                        payload['frame_instance_id'] = instance_input['frame_instance_id']
                        payload['segments_json'] = np.asarray(json.dumps(instance_input['segments']))
                    np.savez_compressed(file, **payload, class_probability=probability, semantic_valid=valid)
                    prediction_records.append({'frame_id': frame.frame_id, 'file': file.name,
                        'sha256': sha256(file), 'source': info})
                    del payload
                if index == 0 or (index+1) % args.save_every == 0 or index == args.frames-1:
                    checkpoints.append(snapshot(mapping, output, index, final=index == args.frames-1,
                                                instances=instances))
                info.update(camera_to_world=frame.T_map_camera.tolist())
                frames.append(info)
                row = {**stats, 'decode_seconds': decode_s, 'irsa_roundtrip_seconds': rpc_s,
                       'irsa_model_seconds': inference['model_seconds'],
                       'processing_seconds_including_decode_ipc': compute_s,
                       'audit_and_snapshot_seconds': time.perf_counter()-export_start,
                       'wall_frame_seconds': time.perf_counter()-frame_start,
                       'input_binding_sha256': inference['input_sha256']}
                timing.write(json.dumps(row)+'\n'); timing.flush(); rows.append(row)
                if (index+1) % 10 == 0: print(json.dumps({'processed': index+1, 'of': args.frames,
                    'accepted': stats.get('accepted_voxels'), 'cleared': stats.get('cleared_voxels'),
                    'processing_ms': 1000*compute_s}), flush=True)
                del probability, valid, instance_input
    finally:
        if worker is not None: worker.close()
    assert len(frames) == args.frames
    assert worker.exit_code == 0 and not worker.forced_termination
    if not checkpoints or checkpoints[-1]['semantic_voxels'] == 0:
        raise RuntimeError('Chronological replay produced no semantic map')
    np.savez_compressed(output/'rgb_valid_300.npz', rgb_valid=np.stack(rgb_valid_all),
                        frame_ids=np.arange(args.frames, dtype=np.int64))
    (output/'frames.json').write_text(json.dumps(frames, indent=2)+'\n')
    manifest = {'expected_frame_ids': [int(x['frame_id']) for x in prediction_records],
        'frames': prediction_records, 'classes': model_metadata['classes'], 'input_source': sequence.metadata,
        'irsa_metadata': model_metadata, 'scope': 'Uniform30 inference samples across0..299 for2D scoring; all300 frames contribute to map and final3D scoring visibility.'}
    (predictions/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    warm = rows[min(5, len(rows)-1):]
    timing_names = ['geometry_seconds', 'clearing_seconds', 'projection_seconds', 'fusion_seconds',
                   'total_mapping_seconds', 'irsa_roundtrip_seconds', 'processing_seconds_including_decode_ipc', 'wall_frame_seconds']
    if args.instances: timing_names.append('instance_seconds')
    if args.local_adaptation: timing_names.append('adaptation_seconds')
    timings = {name: {'median_ms': 1000*float(np.median([r[name] for r in warm])),
                     'p95_ms': 1000*float(np.quantile([r[name] for r in warm], .95))}
               for name in timing_names}
    result = {'passed': True, 'input': sequence.metadata, 'input_sha256': sha256(args.input),
        'frames': args.frames, 'input_manifest': str(predictions/'manifest.json'), 'checkpoints': checkpoints,
        'policy_config': mapping.policy.config, 'pose_error_m': mapping.pose_error_m,
        'angular_error_rad': mapping.angular_error_rad, 'timing': timings,
        'warmup_frames_excluded_from_summary': min(5, len(rows)-1), 'audit_enabled': args.audit,
        'total_cleared_events': sum(r.get('cleared_voxels', 0) for r in rows),
        'total_generation_resets': sum(r.get('generation_resets', 0) for r in rows),
        'irsa': model_metadata, 'model_files': model_files,
        'worker_shutdown': {'exit_code': worker.exit_code, 'forced_termination': worker.forced_termination},
        'wall_seconds_with_load_audit_exports': time.perf_counter()-started,
        'native_feature_weight_meaning': 'Presence=1 in saved native layer; authoritative FP32 cumulative W and policy in online_state.npz',
        'native_adapter': mapping.native_adapter_info,
        'environment': {'python': sys.version, 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name()},
        'source_hashes': {name: sha256(sources/name) for name in source_names},
        'source_revisions': {name: subprocess.check_output(['git', '-C', str(ROOT/'src'/name), 'rev-parse', 'HEAD'], text=True).strip()
                             for name in ['nvblox', 'IRSAFormer']},
        'instance_fusion_enabled': args.instances,
        'instance_config': instances.config if instances is not None else None,
        'instance_shape_source': 'reliable_current_depth' if args.local_adaptation else 'accepted_projection',
        'runtime_mode': args.runtime,
        'local_adaptation_enabled': args.local_adaptation,
        'local_adaptation_config': mapping.local_adaptation.config if mapping.local_adaptation is not None else None,
        'scope': 'Actual frame-bound IRSA and chronological geometry/semantics, with optional instance fusion. Replay timestamps are synthetic30Hz; timing is measured processing, not sensor-rate guarantee. Optional isolated unified runtime; no old map import. Instance identity accuracy requires separate controlled/GT evaluation.'}
    result['output_hashes'] = {str(p.relative_to(output)): sha256(p) for p in output.rglob('*')
                             if p.is_file() and p.name not in ['command.json', 'irsa_ipc.bin']}
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print('ONLINE_MAPPING_OK', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=200)
    parser.add_argument('--save-every', type=int, default=50)
    parser.add_argument('--save-predictions', type=int, default=10)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--instances', action='store_true', help='Fuse bound frame-local masks into persistent map identities')
    parser.add_argument('--runtime', choices=['dual', 'unified-process', 'unified'], default='dual',
                        help='Preserve dual environments by default; opt into isolated unified trial')
    parser.add_argument('--local-adaptation', action='store_true',
                        help='After temporal confirmation, cap TSDF weight only near a new measured foreground')
    args = parser.parse_args()
    if (Path.cwd().resolve() != ROOT or not args.input.resolve().is_relative_to(ROOT/'data')
            or args.frames < 1 or args.save_every < 1 or not 0 <= args.save_predictions <= args.frames):
        parser.error('Use the personal project and positive bounded frame options')
    prefix = 'five_room_mapping_'
    output = ROOT/'runs'/(prefix+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'))
    output.mkdir()
    command = {'started_utc': datetime.now(timezone.utc).isoformat(), 'argv': sys.argv, 'output': str(output),
               'rollback': 'New application modules/runs only; native code, environments, input, GT and previous results untouched.'}
    print('RUN_DIR='+str(output), flush=True)
    try: run(args, output); command['exit_code'] = 0
    except Exception:
        command['exit_code'] = 1; (output/'error.txt').write_text(traceback.format_exc()); raise
    finally:
        command['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (output/'command.json').write_text(json.dumps(command, indent=2)+'\n')
        with (ROOT/'manifests/commands.jsonl').open('a') as f: f.write(json.dumps(command)+'\n')
