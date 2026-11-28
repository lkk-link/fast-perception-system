"""ROS 2 frame replay, gateway and map-query reader for the GPU worker.

The gateway receives complete frames. Live image and odometry pairing happens
in the source before this handoff.
"""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
import queue
import socket
import sys
import threading
import time
import traceback

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import UInt8MultiArray

from paced_stream import LatestSlot, arrays_digest
from rgbd_frame import WIRE_ARRAY_FIELDS
from ros2_wire import encode, decode, send_packet, recv_packet

from project_paths import ROOT
QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                 reliability=ReliabilityPolicy.RELIABLE,
                 durability=DurabilityPolicy.VOLATILE)


def topics(run):
    namespace = '/fast_perception/run_' + hashlib.sha256(str(run.resolve()).encode()).hexdigest()[:12]
    return namespace + '/frame', namespace + '/map'


def marker(path, value):
    # Control/readiness metadata only: frame/map data always travels via ROS2/socket.
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False))
    temporary.replace(path)


def wait_until(predicate, timeout=120, node=None, reason='readiness'):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError('Timed out waiting for ' + reason)
        if node is None:
            time.sleep(.01)
        else:
            rclpy.spin_once(node, timeout_sec=.01)


def publish(publisher, payload):
    message = UInt8MultiArray()
    message.data = array('B', payload)
    publisher.publish(message)


def ack(publisher):
    if hasattr(publisher, 'wait_for_all_acked'):
        if not publisher.wait_for_all_acked(Duration(seconds=30)):
            raise TimeoutError('ROS2 reliable publisher did not receive final ACK')
        return True
    return False


def frame_fields(meta, arrays):
    if meta.get('kind') != 'frame' or set(arrays) != set(WIRE_ARRAY_FIELDS):
        raise ValueError('Incomplete atomic RGBD frame')
    for key in ['source_index', 'source_timestamp_ns', 'scheduled_ns', 'published_ns']:
        if type(meta.get(key)) is not int or meta[key] < 0:
            raise ValueError('Invalid frame ' + key)
    if not isinstance(meta.get('source_info'), dict) or meta['source_info'].get('index') != meta['source_index']:
        raise ValueError('Frame metadata is not bound to source index')
    depth = arrays['depth_m']
    if depth.dtype != np.float32 or depth.ndim != 2 or min(depth.shape) <= 0:
        raise ValueError('Depth must be HxW float32 meters')
    for name, dtype, shape in [('rgb', np.uint8, (*depth.shape, 3)),
                               ('rgb_valid', np.bool_, depth.shape),
                               ('K', np.float32, (3, 3)), ('T_map_camera', np.float32, (4, 4))]:
        if arrays[name].dtype != dtype or arrays[name].shape != shape:
            raise ValueError('Invalid RGBD ' + name)
    return meta['source_index']


def map_fields(meta, arrays):
    if meta.get('kind') != 'map':
        raise ValueError('Expected map packet')
    required = {'voxel_indices', 'occupancy_state', 'occupancy_log_odds', 'occupancy_allocated',
                'geometry_known', 'semantic_probability', 'semantic_weight', 'semantic_known',
                'semantic_label', 'instance_id'}
    if set(arrays) != required:
        raise ValueError('Incomplete geometry/semantic/instance query snapshot')
    for key in ['source_index', 'source_timestamp_ns', 'map_version', 'scheduled_ns',
                'published_ns', 'output_published_ns']:
        if type(meta.get(key)) is not int or meta[key] < 0:
            raise ValueError('Invalid map ' + key)
    n = len(arrays['voxel_indices'])
    for name, dtype, shape in [('voxel_indices', np.int64, (n, 3)),
                               ('occupancy_state', np.uint8, (n,)),
                               ('occupancy_log_odds', np.float32, (n,)),
                               ('occupancy_allocated', np.bool_, (n,)),
                               ('geometry_known', np.bool_, (n,)),
                               ('semantic_probability', np.float32, (n, 20)),
                               ('semantic_weight', np.float32, (n,)),
                               ('semantic_known', np.bool_, (n,)),
                               ('semantic_label', np.int64, (n,)),
                               ('instance_id', np.int64, (n,))]:
        if arrays[name].dtype != dtype or arrays[name].shape != shape:
            raise ValueError('Invalid map array ' + name)
    known = arrays['semantic_known']
    if not np.isin(arrays['occupancy_state'], [0, 1, 2]).all() or (arrays['instance_id'] < 0).any():
        raise ValueError('Invalid map state/ID')
    if not np.isfinite(arrays['semantic_probability']).all() or not np.isfinite(arrays['semantic_weight']).all():
        raise ValueError('Non-finite semantic result')
    np.testing.assert_allclose(arrays['semantic_probability'][known].sum(1), 1, rtol=0, atol=2e-6)
    if arrays['semantic_probability'][~known].any() or arrays['semantic_weight'][~known].any():
        raise ValueError('Unknown semantics contain evidence')
    return n


def source_frames(sequence, count, prefetch=False):
    """One-frame lookahead overlaps decoding with publication; source order never changes."""
    if not prefetch:
        iterator = iter(sequence.frames(count))
        while True:
            begin = time.perf_counter_ns()
            try: frame, info = next(iterator)
            except StopIteration: return
            yield frame, info, (time.perf_counter_ns()-begin)/1e6
        return
    pending = queue.Queue(maxsize=1); stopped = threading.Event()
    def put(value):
        while not stopped.is_set():
            try: pending.put(value, timeout=.1); return
            except queue.Full: pass
    def decode_frames():
        try:
            iterator = iter(sequence.frames(count))
            while not stopped.is_set():
                begin = time.perf_counter_ns()
                try: frame, info = next(iterator)
                except StopIteration: break
                put((frame, info, (time.perf_counter_ns()-begin)/1e6))
            put(None)
        except BaseException: put(RuntimeError(traceback.format_exc()))
    thread = threading.Thread(target=decode_frames, name='rgbd-prefetch'); thread.start()
    try:
        while True:
            item = pending.get(timeout=120)
            if item is None: break
            if isinstance(item, BaseException): raise item
            yield item
    finally:
        stopped.set(); thread.join(timeout=5)
        if thread.is_alive(): raise RuntimeError('Source decoder did not stop')


def sender(args):
    from scannet_sequence import ScanNetSequence
    if args.decode_workers == 2:
        from parallel_scannet_sequence import ParallelScanNetSequence
        sequence = ParallelScanNetSequence(args.input, workers=2)
    else:
        sequence = ScanNetSequence(args.input)
    if args.frames > sequence.count:
        raise ValueError('Not enough source frames')
    selected = None
    if args.ids_from:
        selected = json.loads(args.ids_from.read_text())['processed_source_indices']
        if not selected or selected != sorted(set(selected)) or selected[-1] != args.frames - 1:
            raise ValueError('Matched IDs must be increasing and retain the final source frame')
        selected = set(selected)
    node = rclpy.create_node('fast_perception_sender')
    publisher = node.create_publisher(UInt8MultiArray, topics(args.run)[0], QOS)
    rows = []
    try:
        wait_until(lambda: (args.run / 'gateway.ready').exists() and (args.run / 'reader.ready').exists()
                   and publisher.get_subscription_count() > 0, node=node, reason='GPU/reader/discovery')
        start_ns = time.perf_counter_ns() + 200_000_000
        with (args.run / 'sender.jsonl').open('x', buffering=1) as log:
            for frame, info, decode_ms in source_frames(sequence, args.frames, args.prefetch):
                index = info['index']
                if selected is not None and index not in selected:
                    continue
                if frame is None:
                    raise ValueError('Source frame has invalid pose: ' + str(index))
                nominal = start_ns + round(index * 1e9 / args.rate)
                scheduled = nominal
                if args.no_catchup and rows:
                    previous = rows[-1]
                    spacing = round((index - previous['source_index']) * 1e9 / args.rate)
                    scheduled = max(nominal, previous['published_ns'] + spacing)
                remaining = (scheduled - time.perf_counter_ns()) / 1e9
                if remaining > 0:
                    time.sleep(remaining)
                published = time.perf_counter_ns()
                meta = dict(kind='frame', source_index=index, source_timestamp_ns=frame.timestamp_ns,
                            source_info=info, scheduled_ns=scheduled, published_ns=published)
                arrays = frame.wire_arrays()
                payload = encode(meta, arrays)
                encoded = time.perf_counter_ns()
                publish(publisher, payload)
                returned = time.perf_counter_ns()
                row = dict(source_index=index, source_timestamp_ns=frame.timestamp_ns,
                           scheduled_ns=scheduled, published_ns=published,
                           encoded_ns=encoded, ros_publish_return_ns=returned, decode_ms=decode_ms,
                           wall_ns=time.time_ns(), packet_bytes=len(payload),
                           frame_arrays_sha256=arrays_digest(arrays),
                           payload_sha256=hashlib.sha256(payload).hexdigest(),
                           send_lateness_ms=(published - scheduled) / 1e6,
                           nominal_scheduled_ns=nominal,
                           replay_pace_shift_ms=(scheduled - nominal) / 1e6)
                log.write(json.dumps(row) + '\n'); rows.append(row)
        acknowledged = ack(publisher)
        wait_until(lambda: (args.run / 'gateway.last_frame.ready').exists(), node=node,
                   reason='last source frame callback')
        publish(publisher, encode(dict(kind='end', last_source_index=args.frames - 1,
                                       sent_source_indices=[r['source_index'] for r in rows]), {}))
        ack(publisher)
        result = dict(passed=True, sent=len(rows), source_indices=[r['source_index'] for r in rows],
                      publisher_wait_for_all_acked=acknowledged, start_ns=start_ns,
                      input=str(args.input), rate_hz=args.rate, prefetch=args.prefetch, max_prefetched_frames=1 if args.prefetch else 0,
                      decode_workers=args.decode_workers)
        (args.run / 'sender.json').write_text(json.dumps(result, indent=2))
        return result
    finally:
        node.destroy_node()


def gateway(args):
    node = rclpy.create_node('fast_perception_gateway')
    publisher = node.create_publisher(UInt8MultiArray, topics(args.run)[1], QOS)
    slot = LatestSlot()
    received, delivered, output_rows, errors = [], [], [], []
    stopped, finished = threading.Event(), threading.Event()
    input_log = (args.run / 'gateway_input.jsonl').open('x', buffering=1)
    output_log = (args.run / 'gateway_output.jsonl').open('x', buffering=1)
    socket_log = (args.run / 'gateway_socket_input.jsonl').open('x', buffering=1)
    connection = None
    threads = []

    def receive(message):
        callback_ns = time.perf_counter_ns()
        try:
            payload = bytes(message.data)
            meta, arrays = decode(payload)
            if meta.get('kind') == 'end':
                if arrays or meta.get('last_source_index') != args.frames - 1 or not slot.closed:
                    raise ValueError('End arrived before final frame')
                return
            index = frame_fields(meta, arrays)
            if received and index <= received[-1]:
                raise ValueError('Out-of-order source frame')
            received.append(index)
            row = dict(source_index=index, callback_ns=callback_ns,
                       callback_decoded_ns=time.perf_counter_ns(), packet_bytes=len(payload),
                       arrays_sha256=arrays_digest(arrays), payload_sha256=hashlib.sha256(payload).hexdigest())
            input_log.write(json.dumps(row) + '\n')
            slot.put(dict(source_index=index, payload=payload, payload_sha256=row['payload_sha256']))
            if index == args.frames - 1:
                slot.close()
                marker(args.run / 'gateway.last_frame.ready', row)
        except BaseException:
            errors.append(traceback.format_exc()); slot.close(errors[-1]); finished.set()

    subscription = node.create_subscription(UInt8MultiArray, topics(args.run)[0], receive, QOS)

    def spin():
        try:
            while not stopped.is_set():
                rclpy.spin_once(node, timeout_sec=.05)
        except BaseException:
            errors.append(traceback.format_exc()); slot.close(errors[-1]); finished.set()

    def send_input():
        try:
            while True:
                try:
                    packet = slot.get()
                except StopIteration:
                    break
                begin_ns = time.perf_counter_ns()
                send_packet(connection, packet['payload'])
                delivered.append(packet['source_index'])
                socket_log.write(json.dumps(dict(source_index=packet['source_index'],
                                   socket_send_begin_ns=begin_ns, socket_send_return_ns=time.perf_counter_ns(),
                                   payload_sha256=packet['payload_sha256'])) + '\n')
            send_packet(connection, encode(dict(kind='end', last_source_index=args.frames - 1,
                        received_source_indices=received, delivered_source_indices=delivered,
                        replaced_source_indices=slot.replaced), {}))
        except BaseException:
            errors.append(traceback.format_exc()); finished.set()

    def receive_output():
        try:
            last_index, last_version = -1, 0
            while True:
                payload = recv_packet(connection)
                received_ns = time.perf_counter_ns()
                meta, arrays = decode(payload)
                kind = meta.get('kind')
                if kind == 'ready':
                    if arrays:
                        raise ValueError('Unexpected ready arrays')
                    wait_until(lambda: publisher.get_subscription_count() > 0, reason='map subscriber discovery')
                    marker(args.run / 'gateway.ready', dict(ready=True, gpu=meta))
                    continue
                if kind == 'map':
                    map_fields(meta, arrays)
                    if meta['source_index'] <= last_index or meta['map_version'] <= last_version:
                        raise ValueError('Out-of-order committed map')
                    publish(publisher, payload)
                    row = dict(source_index=meta['source_index'], map_version=meta['map_version'],
                               source_timestamp_ns=meta['source_timestamp_ns'],
                               output_published_ns=meta['output_published_ns'],
                               socket_received_ns=received_ns, ros_publish_return_ns=time.perf_counter_ns(),
                               packet_bytes=len(payload), arrays_sha256=arrays_digest(arrays),
                               payload_sha256=hashlib.sha256(payload).hexdigest())
                    output_log.write(json.dumps(row) + '\n'); output_rows.append(row)
                    last_index, last_version = meta['source_index'], meta['map_version']
                elif kind == 'finish':
                    if arrays or meta.get('last_source_index') != last_index or \
                            meta.get('last_map_version') != last_version or last_index != args.frames - 1:
                        raise ValueError('Incomplete final map before finish')
                    ack(publisher)
                    wait_until(lambda: (args.run / 'reader.last_map.ready').exists(), reason='last map ROS receipt')
                    publish(publisher, payload)
                    ack(publisher)
                    wait_until(lambda: (args.run / 'reader.done').exists(), reason='reader finish receipt')
                    finished.set(); break
                else:
                    raise ValueError('Unknown GPU control kind: ' + str(kind))
        except BaseException:
            errors.append(traceback.format_exc()); slot.close(errors[-1]); finished.set()

    socket_path = args.run / 'bridge.sock'
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        if socket_path.exists():
            raise FileExistsError('Do not reuse a previous run socket')
        listener.bind(str(socket_path)); listener.listen(1); listener.settimeout(120)
        thread = threading.Thread(target=spin, name='ros2-executor'); thread.start(); threads.append(thread)
        connection, _ = listener.accept(); connection.settimeout(180)
        for function in [send_input, receive_output]:
            thread = threading.Thread(target=function, name=function.__name__)
            thread.start(); threads.append(thread)
        if not finished.wait(args.session_timeout):
            raise TimeoutError(f'ROS2 gateway run exceeded {args.session_timeout:g} seconds')
        if errors:
            raise RuntimeError('\n'.join(errors))
        result = dict(passed=True, received_source_indices=received, socket_delivered_source_indices=delivered,
                      replaced_source_indices=slot.replaced, max_pending_inputs=slot.maximum_pending,
                      map_versions=[row['map_version'] for row in output_rows], query_only=True,
                      scope='Reliable keep-last1 volatile atomic RGBD/query packets; ROS2+Unixsocket, no full map broadcast')
        (args.run / 'gateway.json').write_text(json.dumps(result, indent=2))
        return result
    finally:
        stopped.set(); slot.close()
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            connection.close()
        listener.close()
        for thread in threads:
            thread.join(timeout=5)
        input_log.close(); output_log.close(); socket_log.close()
        node.destroy_subscription(subscription); node.destroy_node()
        if socket_path.exists():
            socket_path.unlink()


def reader(args):
    node = rclpy.create_node('fast_perception_reader')
    rows, errors = [], []
    done = threading.Event()
    last = None
    log = (args.run / 'reader.jsonl').open('x', buffering=1)

    def receive(message):
        nonlocal last
        received_ns = time.perf_counter_ns()
        try:
            payload = bytes(message.data)
            meta, arrays = decode(payload)
            if meta.get('kind') == 'finish':
                if arrays or last is None or meta.get('last_source_index') != last[0]['source_index'] or \
                        meta.get('last_map_version') != last[0]['map_version'] or last[0]['source_index'] != args.frames - 1:
                    raise ValueError('Finish without final map receipt')
                np.savez_compressed(args.run / 'last_received_map.npz', **last[1],
                                    frame_id=str(last[0]['source_index']),
                                    source_timestamp_ns=np.int64(last[0]['source_timestamp_ns']),
                                    map_version=np.int64(last[0]['map_version']))
                result = dict(passed=True, messages=len(rows), last_source_index=last[0]['source_index'],
                              last_map_version=last[0]['map_version'], query_voxels=len(last[1]['voxel_indices']))
                (args.run / 'reader.json').write_text(json.dumps(result, indent=2))
                marker(args.run / 'reader.done', result); done.set(); return
            n = map_fields(meta, arrays)
            if last is not None and (meta['source_index'] <= last[0]['source_index'] or
                                     meta['map_version'] <= last[0]['map_version']):
                raise ValueError('Out-of-order subscriber map')
            row = dict(meta, received_ns=received_ns, packet_bytes=len(payload),
                       capture_to_read_ms=(received_ns - meta['scheduled_ns']) / 1e6,
                       send_to_read_ms=(received_ns - meta['published_ns']) / 1e6,
                       output_to_read_ms=(received_ns - meta['output_published_ns']) / 1e6,
                       arrays_sha256=arrays_digest(arrays), query_voxels=n,
                       known_occupancy=int((arrays['occupancy_state'] > 0).sum()),
                       known_semantic=int(arrays['semantic_known'].sum()),
                       instance_voxels=int((arrays['instance_id'] > 0).sum()))
            log.write(json.dumps(row) + '\n'); rows.append(row); last = meta, arrays
            if meta['source_index'] == args.frames - 1:
                marker(args.run / 'reader.last_map.ready', dict(source_index=meta['source_index'],
                                                               map_version=meta['map_version']))
        except BaseException:
            errors.append(traceback.format_exc()); done.set()

    subscription = node.create_subscription(UInt8MultiArray, topics(args.run)[1], receive, QOS)
    try:
        wait_until(lambda: node.count_publishers(topics(args.run)[1]) > 0, node=node, reason='map publisher discovery')
        marker(args.run / 'reader.ready', dict(ready=True))
        wait_until(done.is_set, timeout=args.session_timeout, node=node, reason='final map and finish')
        if errors:
            raise RuntimeError('\n'.join(errors))
        return json.loads((args.run / 'reader.json').read_text())
    finally:
        log.close(); node.destroy_subscription(subscription); node.destroy_node()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=['sender', 'gateway', 'reader'])
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=300)
    parser.add_argument('--session-timeout', type=float, default=600.)
    parser.add_argument('--no-catchup', action='store_true')
    parser.add_argument('--input', type=Path)
    parser.add_argument('--rate', type=float, default=10)
    parser.add_argument('--ids-from', type=Path)
    parser.add_argument('--prefetch', action='store_true')
    parser.add_argument('--decode-workers', type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    if not args.run.resolve().is_relative_to(ROOT / 'runs') or not args.run.is_dir() or \
            args.frames < 1 or not 0 < args.rate <= 120 or not 0 < args.session_timeout < float("inf"):
        parser.error('Use a fresh existing personal run and valid frame count/rate')
    if args.role == 'sender' and (args.input is None or not args.input.resolve().is_relative_to(ROOT / 'data')):
        parser.error('Sender requires input inside personal data directory')
    rclpy.init()
    try:
        result = globals()[args.role](args)
        print(json.dumps(result), flush=True)
    except BaseException:
        (args.run / (args.role + '.failure.txt')).write_text(traceback.format_exc())
        raise
    finally:
        rclpy.try_shutdown()
