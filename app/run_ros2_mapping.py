"""Unchanged GPU mapping owner, fed by the isolated ROS2 gateway over a local socket."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import socket
import sys
import threading
import time
import traceback

import numpy as np
import torch

from online_irsa_direct import IRSADirect
from online_mapping import OnlineMapping
from online_instances import OnlineInstances
from paced_stream import LatestSlot, validate, arrays_digest
from rgbd_frame import RGBDFrame
from ros2_wire import encode, decode, send_packet, recv_packet
from run_online_mapping import snapshot
from run_paced_mapping import probe_keys
from run_scannet import sha256
from scannet_sequence import ScanNetSequence
from stream_map_output import query_snapshot

from project_paths import ROOT, online_adapter_path


def receive_frames(connection, slot, output, result):
    rows = []
    try:
        while True:
            raw = recv_packet(connection); received = time.perf_counter_ns()
            meta, arrays = decode(raw)
            if meta['kind'] == 'end':
                result['end'] = meta
                break
            if meta['kind'] != 'frame': raise ValueError('Unexpected gateway packet')
            # Decode and immutable frame ownership are on this receiver thread, not the GPU owner.
            frame = RGBDFrame(str(meta['source_index']), meta['source_timestamp_ns'], **arrays)
            packet = dict(meta, frame=frame, worker_received_ns=received)
            slot.put(packet)
            rows.append(dict(source_index=meta['source_index'], source_timestamp_ns=frame.timestamp_ns,
                             received_ns=received, queued_ns=time.perf_counter_ns(), packet_bytes=len(raw)))
        result['passed'] = True
    except BaseException:
        result.update(passed=False, error=traceback.format_exc()); slot.close(result['error'])
    finally:
        slot.close()
        (output/'worker_input.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))


def run(args):
    output = args.run
    sequence = ScanNetSequence(args.input)
    baseline = args.baseline
    assert sequence.count >= args.frames and (sequence.dh, sequence.dw) == (480, 640)
    assert args.input.resolve() == Path(json.loads((baseline/'result.json').read_text())['input']['path']).resolve()
    probe = probe_keys(baseline); np.save(output/'query_voxel_indices.npy', probe)
    gpu_keys = torch.tensor(probe, device='cuda', dtype=torch.int64)
    mapping = OnlineMapping(cache_adapter_path=online_adapter_path(), local_adaptation=True)
    instances = OnlineInstances(mapping.state, measured_shape=True)
    sources = output/'runtime_sources'; sources.mkdir()
    names = ['run_ros2_mapping.py', 'ros2_wire.py', 'ros2_nodes.py', 'parallel_scannet_sequence.py', 'run_paced_mapping.py', 'paced_stream.py',
             'stream_map_output.py', 'online_mapping.py', 'online_instances.py', 'online_clearing.py',
             'online_semantic_state.py', 'online_irsa_direct.py', 'online_instance_features.py',
             'local_tsdf_adaptation.py', 'tsdf_local_views.py', 'rgbd_frame.py', 'scannet_sequence.py', 'irsa_frame.py', 'project_paths.py', 'model_lock.py']
    for name in names: shutil.copy2(Path(__file__).with_name(name), sources/name)
    hashes = {name:sha256(sources/name) for name in names}
    worker = None; receiver = None; connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    slot = LatestSlot(); input_result = {}; processed = []; rejected = []; rows = []; frames = []
    try:
        connection.settimeout(180)
        deadline = time.monotonic()+30
        while not (output/'bridge.sock').exists():
            if time.monotonic() > deadline: raise TimeoutError('ROS2 gateway did not listen')
            time.sleep(.05)
        connection.connect(str(output/'bridge.sock'))
        worker = IRSADirect(output, (480, 640), instances=True)
        tick = time.perf_counter()
        warm_frame, _ = next(sequence.frames(1))
        probability, valid, _ = worker.predict(warm_frame)
        stats = mapping.update(warm_frame, probability, valid, instance_trace=True)
        item = worker.instance_output
        instances.update(warm_frame, item['frame_instance_id'], item['segments'], stats.pop('instance_projection'), descriptors=item['descriptors'])
        query_snapshot(mapping, instances, gpu_keys)
        del stats, item, probability, valid, warm_frame, instances, mapping
        mapping = OnlineMapping(cache_adapter_path=online_adapter_path(), local_adaptation=True)
        instances = OnlineInstances(mapping.state, measured_shape=True)
        worker.rng_state = None; worker.sequence = 0; worker.instance_output = None
        warmup_seconds = time.perf_counter()-tick
        receiver = threading.Thread(target=receive_frames, args=(connection, slot, output, input_result), name='ros2-input')
        receiver.start()
        send_packet(connection, encode({'kind':'ready', 'frames':args.frames}, {}))
        while True:
            try: packet = slot.get()
            except StopIteration: break
            begin = time.perf_counter_ns()
            try: frame = validate(packet, processed[-1] if processed else -1, frames[-1]['timestamp_ns'] if frames else -1)
            except ValueError as error:
                rejected.append(dict(source_index=packet['source_index'], reason=str(error))); continue
            tick = time.perf_counter(); probability, valid, inference = worker.predict(frame); irsa_s = time.perf_counter()-tick
            stats = mapping.update(frame, probability, valid, audit=False, instance_trace=True)
            item = worker.instance_output; projection = stats.pop('instance_projection')
            tick = time.perf_counter()
            instances.update(frame, item['frame_instance_id'], item['segments'], projection, descriptors=item['descriptors'], audit=False)
            torch.cuda.synchronize(); instance_s = time.perf_counter()-tick
            committed = time.perf_counter_ns()
            arrays = query_snapshot(mapping, instances, gpu_keys)
            published = time.perf_counter_ns(); index = packet['source_index']; version = len(processed)+1
            meta = dict(kind='map', source_index=index, source_timestamp_ns=frame.timestamp_ns, map_version=version,
                        scheduled_ns=packet['scheduled_ns'], published_ns=packet['published_ns'], output_published_ns=published)
            raw = encode(meta, arrays); encoded = time.perf_counter_ns(); send_packet(connection, raw); sent = time.perf_counter_ns()
            rows.append(dict(source_index=index, source_timestamp_ns=frame.timestamp_ns, map_version=version,
                             scheduled_ns=packet['scheduled_ns'], input_published_ns=packet['published_ns'], begin_ns=begin,
                             committed_ns=committed, output_published_ns=published, worker_received_ns=packet['worker_received_ns'],
                             queue_wait_ms=(begin-packet['published_ns'])/1e6, processing_ms=(committed-begin)/1e6,
                             query_publish_ms=(published-committed)/1e6, output_encode_ms=(encoded-published)/1e6,
                             output_socket_ms=(sent-encoded)/1e6, irsa_seconds=irsa_s, instance_seconds=instance_s,
                             mapping_seconds=stats['total_mapping_seconds'], input_binding_sha256=inference['input_sha256'],
                             map_arrays_sha256=arrays_digest(arrays), cleared_voxels=stats['cleared_voxels'], generation_resets=stats['generation_resets']))
            processed.append(index); frames.append(dict(packet['source_info'], camera_to_world=frame.T_map_camera.tolist()))
            if len(processed)%30 == 0: print(json.dumps({'processed':len(processed), 'source_index':index, 'rate_hz':args.rate}), flush=True)
        stream_end = time.perf_counter_ns()
        receiver.join(timeout=10); assert not receiver.is_alive() and input_result.get('passed'), input_result
        assert processed and processed[-1] == args.frames-1
        send_packet(connection, encode(dict(kind='finish', last_source_index=processed[-1], last_map_version=len(processed)), {}))
        checkpoint = snapshot(mapping, output, processed[-1], final=True, instances=instances)
        metadata = worker.metadata
    finally:
        slot.close()
        try: connection.shutdown(socket.SHUT_RDWR)
        except OSError: pass
        connection.close()
        if receiver is not None: receiver.join(timeout=10)
        if worker is not None: worker.close()
    (output/'processed.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    (output/'frames.json').write_text(json.dumps(frames, indent=2))
    upstream = input_result['end']
    received_ids = [row['source_index'] for row in map(json.loads, (output/'worker_input.jsonl').read_text().splitlines())]
    assert received_ids == upstream['delivered_source_indices']
    assert sorted(upstream['delivered_source_indices']+upstream['replaced_source_indices']) == sorted(upstream['received_source_indices'])
    assert sorted(processed+slot.replaced+[r['source_index'] for r in rejected]) == sorted(received_ids)
    transport_missing = sorted(set(range(args.frames))-set(upstream['received_source_indices']))
    dropped = sorted(transport_missing+upstream['replaced_source_indices']+slot.replaced)
    assert sorted(processed+dropped+[r['source_index'] for r in rejected]) == list(range(args.frames))
    result = dict(passed=True, input=sequence.metadata, input_sha256=sha256(args.input), frames=args.frames, wall_rate_hz=args.rate,
                  replay_mode='ros2_external_publisher_gateway_worker_subscriber', baseline=str(baseline),
                  source_time_policy='Original source index*1e9//30; rate controls wall-clock replay only.',
                  processed_source_indices=processed, dropped_source_indices=dropped, rejected=rejected,
                  drop_stages=dict(dds_not_received=transport_missing, gateway_replaced=upstream['replaced_source_indices'], worker_replaced=slot.replaced),
                  max_pending_inputs=slot.maximum_pending, worker_input=input_result, query_voxels=len(probe),
                  output_scope='Same fixed3055 voxel query snapshots, not whole-map broadcasts.', startup_warmup_seconds=warmup_seconds,
                  warmup_isolation='Disposable warm map discarded; IRSA RNG/sequence reset; real mapping starts empty.',
                  checkpoint=checkpoint, irsa=metadata, source_hashes=hashes, worker_exit_code=worker.exit_code,
                  stream_finished_ns=stream_end, geometry_policy=mapping.policy.config,
                  scope='Existing ROS2 Humble Python3.10 nodes and local Unix socket to unchanged Python3.12 GPU backend; all transport included in subscriber latency.')
    (output/'result.json').write_text(json.dumps(result, indent=2)); print('ROS2_MAPPING_OK '+str(output), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True, help='Completed offline map of the same ScanNet input')
    parser.add_argument('--frames', type=int, default=300)
    parser.add_argument('--rate', type=float, default=10); args = parser.parse_args()
    assert args.run.resolve().is_relative_to(ROOT/'runs') and args.input.resolve().is_relative_to(ROOT/'data')
    assert args.run.is_dir() and 6 <= args.frames <= 300 and 0 < args.rate <= 120
    command = dict(argv=sys.argv, started_utc=datetime.now(timezone.utc).isoformat(), exit_code=None)
    try: run(args); command['exit_code'] = 0
    except BaseException:
        command['exit_code'] = 1; (args.run/'worker-failure.txt').write_text(traceback.format_exc()); raise
    finally:
        command['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (args.run/'command.json').write_text(json.dumps(command, indent=2))
