"""Build a map from complete RGB-D frame packets received over the local gateway."""
import argparse
import json
import os
from pathlib import Path
import socket
import threading
import time
import traceback

import numpy as np
import torch

from online_irsa_direct import IRSADirect
from online_mapping import OnlineMapping
from online_instances import OnlineInstances
from mc_amr import DEFAULT_MODE, LOW_RES, MODES, MCAMR
from paced_stream import LatestSlot, arrays_digest, receive_frames, validate
from map_cube import DEFAULT_SIDE_CELLS, VOXEL_SIZE_M, camera_cube, side_cells
from ros2_wire import MAX_MAP_PACKET, encode, send_packet
from map_snapshot import snapshot
from stream_map_output import query_snapshot

from project_paths import ROOT, online_adapter_path


def update(mapping, instances, worker, frame, refinement=None):
    started = time.perf_counter()
    rolling = getattr(mapping, 'rolling', None)
    if rolling is not None and rolling.move(frame.T_map_camera[:3, 3], instances):
        mapping._block_count = 0
    # The evaluator reuses one IRSA worker across scenes, but creates a new
    # mapping for each. Never carry depth, sparse indices or credit across maps.
    if mapping.amr is None:
        mode = getattr(refinement.options, 'amr_mode', DEFAULT_MODE) if refinement is not None else DEFAULT_MODE
        low = getattr(refinement.options, 'low_res', '320x416') if refinement is not None else '320x416'
        mapping.amr = MCAMR(mapping.device, mode, low)
    amr = mapping.amr
    amr.enqueue(frame, mapping.state, instances, mapping.policy.config['max_depth_m'])
    if refinement is None:
        probability, valid, inference = worker.predict(frame, amr=amr)
    else:
        frame = refinement.prepare_frame(frame)
        probability, valid, inference = refinement.predict_frame(worker, frame, amr=amr)
        refinement.before_mapping(mapping)
    irsa_s = time.perf_counter()-started
    stats = mapping.update(frame, probability, valid, instance_trace=True)
    if rolling is not None:
        rolling.finish_native(mapping.mapper)
        if refinement is not None:
            refinement.recycled_feature_blocks = rolling.recycled
    item = worker.instance_output
    started = time.perf_counter()
    projection = stats.pop('instance_projection')
    instances.update(frame, item['frame_instance_id'], item['segments'],
                     projection, descriptors=item['descriptors'])
    if refinement is not None:
        refinement.advance(frame, mapping, instances, projection)
    torch.cuda.synchronize()
    if rolling is not None and (amr.frames == 1 or amr.frames % 100 == 0):
        from rolling_main_map import evidence_mib, LIMIT_MIB
        size = evidence_mib(rolling, instances)
        stats['evidence_pool_mib'] = size
        print(json.dumps(dict(frame_count=amr.frames, evidence_pool_mib=size,
                              live_blocks=len(rolling.block_keys), evicted=rolling.evicted)), flush=True)
        if size > LIMIT_MIB:
            raise MemoryError(f'Rolling evidence pool {size} MiB exceeds {LIMIT_MIB} MiB')
    return stats, inference, irsa_s, time.perf_counter()-started


def add_local_defaults(add_options):
    parser = argparse.ArgumentParser(add_help=False)
    add_options(parser)
    # Both profile readers validate keys against these defaults. Older profiles used the fine TSDF.
    parser.set_defaults(fine_geometry=True, amr_mode=DEFAULT_MODE, low_res='320x416')
    return parser.parse_args([])


def load_local_profile(path):
    from refinement_options import add_options
    defaults = vars(add_local_defaults(add_options))
    chosen = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(chosen, dict) or not set(chosen) <= defaults.keys():
        raise ValueError("Unknown key in local profile")
    return argparse.Namespace(**(defaults | chosen))


def run(args):
    output = args.run
    mapping = OnlineMapping(cache_adapter_path=online_adapter_path(),
                            local_adaptation=True, rolling_main_map=args.rolling_main_map)
    if mapping.voxel_size != VOXEL_SIZE_M:
        raise ValueError(f'G1 cube publishing requires a {VOXEL_SIZE_M:g} m base voxel size')
    instances = OnlineInstances(mapping.state, measured_shape=True)
    refinement = None
    worker, receiver, connection = None, None, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    slot, input_result, processed, stamps, rows = LatestSlot(), {}, [], [], []
    if not args.skip_input_audit:
        (output/'input_received').mkdir()
    try:
        connection.settimeout(180)
        deadline = time.monotonic()+60
        while not (output/'bridge.sock').exists():
            if time.monotonic() > deadline: raise TimeoutError('ROS2 gateway socket unavailable')
            time.sleep(.02)
        connection.connect(str(output/'bridge.sock'))
        options = load_local_profile(args.local_profile) if args.local_profile is not None else None
        mode = args.amr_mode or getattr(options, 'amr_mode', DEFAULT_MODE)
        low = args.low_res or getattr(options, 'low_res', '320x416')
        mapping.amr = MCAMR(mapping.device, mode, low)
        if args.probe_k300 and mode not in ('dense_480', 'uniform_384'):
            raise ValueError('Use --probe-k300 with dense_480 or uniform_384')
        worker = IRSADirect(output, (480, 640), instances=True, probe_k300=args.probe_k300)
        if args.local_profile is not None:
            from local_runtime import LocalRefinement
            refinement = LocalRefinement(output, mapping.device, options)
            refinement.start_pipeline(instances)
        receiver = threading.Thread(target=receive_frames, args=(connection, slot, output, input_result))
        receiver.start()
        send_packet(connection, encode(dict(kind='ready', frames=args.frames), {}))
        while True:
            try: packet = slot.get()
            except StopIteration: break
            frame = validate(packet, processed[-1] if processed else -1, stamps[-1] if stamps else -1)
            begin = time.perf_counter_ns()
            values = frame.wire_arrays()
            input_sha = arrays_digest(values)
            # Audit copies do not feed the online mapping; the live frame came through DDS/socket.
            if not args.skip_input_audit:
                np.savez(output/'input_received'/f'{int(frame.frame_id):06d}.npz', **values,
                         frame_id=frame.frame_id, timestamp_ns=np.int64(frame.timestamp_ns))
            stats, inference, irsa_s, instance_s = update(mapping, instances, worker, frame, refinement)
            committed = time.perf_counter_ns()
            lower, keys = camera_cube(frame.T_map_camera[:3, 3], args.publish_side_cells)
            arrays = query_snapshot(mapping, instances, keys, cube=(lower, args.publish_side_cells))
            if refinement is not None:
                arrays = refinement.query(arrays)
            published = time.perf_counter_ns()
            version, index = len(processed)+1, packet['source_index']
            meta = dict(kind='map', source_index=index, source_timestamp_ns=frame.timestamp_ns,
                        map_version=version, scheduled_ns=packet['scheduled_ns'], published_ns=packet['published_ns'],
                        output_published_ns=published, cube_lower=lower,
                        cube_side_cells=args.publish_side_cells, voxel_size_m=VOXEL_SIZE_M)
            if refinement is not None:
                meta['refinement_revision'] = refinement.revision
            payload = encode(meta, arrays, max_packet=MAX_MAP_PACKET)
            send_packet(connection, payload, max_packet=MAX_MAP_PACKET)
            del payload
            if refinement is not None and index < args.frames - 1:
                refinement.submit(frame, mapping, instances)
            rows.append(dict(source_index=index, source_timestamp_ns=frame.timestamp_ns,
                             frame_arrays_sha256=input_sha, input_binding_sha256=inference['input_sha256'],
                             map_arrays_sha256=arrays_digest(arrays), map_version=version,
                             begin_ns=begin, committed_ns=committed,
                             processing_ms=(committed-begin)/1e6, irsa_seconds=irsa_s,
                             instance_seconds=instance_s, mapping_seconds=stats['total_mapping_seconds'],
                             coarse_stages_seconds=stats['timing'],
                             coarse_adaptation_seconds=stats.get('adaptation_seconds', 0.),
                             query_voxels=len(keys), semantic_query_voxels=int(arrays['semantic_known'].sum())))
            processed.append(index); stamps.append(frame.timestamp_ns)
            print(json.dumps({'processed':version, 'source_index':index}), flush=True)
        receiver.join(timeout=10)
        assert not receiver.is_alive() and input_result.get('passed'), input_result
        assert processed and processed[-1] == args.frames-1
        send_packet(connection, encode(dict(kind='finish', last_source_index=processed[-1],
                                           last_map_version=len(processed)), {}))
        checkpoint = snapshot(mapping, output, processed[-1], final=True, instances=instances,
                              local_map=arrays, refinement_revision=meta.get('refinement_revision', 0))
        upstream = input_result['end']
        received_ids = [json.loads(line)['source_index'] for line in (output/'worker_input.jsonl').read_text().splitlines()]
        assert received_ids == upstream['delivered_source_indices']
        assert sorted(processed+slot.replaced) == sorted(received_ids)
        assert sorted(upstream['delivered_source_indices']+upstream['replaced_source_indices']) == sorted(upstream['received_source_indices'])
        result = dict(passed=True, frames_expected=args.frames, processed_source_indices=processed,
                      source_timestamps_ns=stamps, gateway=upstream,
                      worker_replaced=slot.replaced, checkpoint=checkpoint, irsa=worker.metadata,
                      output_scope='Camera-centered world-aligned cube',
                       cube_side_cells=args.publish_side_cells, voxel_size_m=VOXEL_SIZE_M,
                      input_scope='RGB-D, camera calibration and timestamped camera poses received as frame packets.')
        (output/'processed.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        if refinement is not None:
            (output/'local_refinement_events.json').write_text(json.dumps(refinement.events, indent=2))
            cleared = refinement.fine.cleared_blocks if refinement.fine is not None else 0
            result['local_refinement'] = {'revision': refinement.revision, 'attempts': refinement.attempts,
                                          'fine_blocks_cleared': cleared,
                                          'recycled_feature_blocks': refinement.recycled_feature_blocks,
                                          'frozen_startup_objects': refinement.frozen_startup_objects}
        result['retained_rgbd_audit'] = not args.skip_input_audit
        (output/'result.json').write_text(json.dumps(result, indent=2))
    finally:
        slot.close()
        try: connection.shutdown(socket.SHUT_RDWR)
        except OSError: pass
        connection.close()
        if receiver is not None: receiver.join(timeout=10)
        if refinement is not None: refinement.close()
        if worker is not None: worker.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--frames', type=int, required=True)
    parser.add_argument('--local-profile', type=Path)
    parser.add_argument('--rolling-main-map', action=argparse.BooleanOptionalAction,
                        default=os.environ.get('G1_ROLLING_MAIN_MAP') == '1')
    parser.add_argument('--low-res', '--low_res', choices=LOW_RES)
    parser.add_argument('--amr-mode', '--amr_mode', choices=MODES)
    parser.add_argument('--probe-k300', '--probe_k300', action='store_true')
    parser.add_argument('--skip-input-audit', action='store_true')
    parser.add_argument('--publish-side-m', type=side_cells, dest='publish_side_cells', metavar='METERS',
                        default=DEFAULT_SIDE_CELLS,
                        help=f'Map cube side in meters, 2–5 in {VOXEL_SIZE_M:g} m steps (default: 3)')
    args = parser.parse_args()
    if not args.run.resolve().is_relative_to(ROOT/'runs') or not args.run.is_dir() or args.frames < 1:
        parser.error('Use a fresh personal run and a positive frame count')
    if args.rolling_main_map and args.publish_side_cells > DEFAULT_SIDE_CELLS:
        parser.error('Rolling main map supports publication up to 3 m')
    try: run(args)
    except BaseException:
        (args.run/'worker.failure.txt').write_text(traceback.format_exc())
        raise
