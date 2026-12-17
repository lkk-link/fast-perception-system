"""Publish only freshly captured, pose-bracketed D435i frames to a G1 gateway.

Start the original gateway, reader and worker with the same --run and --frames.
Wait for source.ready, then create live.start and let both sensors keep recording
until live.finished. The source archive contains all sent inputs. The worker
archive contains only those actually taken from LatestSlot for processing.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace as NS
import zipfile

import numpy as np


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'run', 'camera', 'odom', 'body-from-camera'):
        p.add_argument('--' + key, required=True, type=Path)
    p.add_argument('--frames', type=int, default=180)
    p.add_argument('--hz', type=float, default=8.)
    p.add_argument('--optical-frame', default='camera_color_optical_frame')
    p.add_argument('--odom-parent', required=True)
    p.add_argument('--body-frame', required=True)
    p.add_argument('--start-file', type=Path)
    p.add_argument('--idle-timeout', type=float, default=45.)
    p.add_argument('--max-age-ms', type=float, default=1500.)
    p.add_argument('--calibration-note', default='Extrinsic accuracy not independently verified')
    p.add_argument('--inverted-lidar-world', action='store_true',
                   help='Map axes are x forward, y left, z up. Retain unmodified raw camera_init poses.')
    a = p.parse_args()
    if not (a.frames >= 1 and 0 < a.hz <= 15 and 0 < a.idle_timeout < 175 and 0 < a.max_age_ms <= 3000):
        p.error('Invalid frame count, rate, timeout or age')
    a.run = a.run.resolve()
    a.start_file = a.start_file or a.run / 'live.start'
    if a.camera.name != 'frames' or a.start_file.exists():
        p.error('Point --camera to the new frames directory and create start marker only after source.ready')
    return a


def describe(vals):
    if not vals:
        return None
    return dict(min=float(min(vals)), median=float(np.median(vals)), max=float(max(vals)))


def header(stamp, frame):
    sec, ns = divmod(stamp, 10**9)
    return NS(frame_id=frame, stamp=NS(sec=sec, nanosec=ns))


class PoseTail:
    """Read complete appended records only. Never substitute arrival for acquisition."""
    def __init__(self, a, start_ns):
        self.a, self.start_ns = a, start_ns
        self.offset = a.odom.stat().st_size if a.odom.exists() else 0
        self.partial = False
        if self.offset:
            with a.odom.open('rb') as stream:
                stream.seek(self.offset-1)
                self.partial = stream.read(1) != b'\n'
        self.delays = []

    def poll(self, assembler):
        from ros2_rgbd_odom_source import odom_sample
        if not self.a.odom.exists():
            return
        with self.a.odom.open('rb') as stream:
            if os.fstat(stream.fileno()).st_size < self.offset:
                raise RuntimeError('Odometry file was truncated')
            stream.seek(self.offset)
            while True:
                line = stream.readline()
                if not line.endswith(b'\n'):
                    return
                self.offset += len(line)
                if self.partial:
                    self.partial = False
                    continue
                r = json.loads(line)
                t, arrival = r['timestamp_ns'], r['arrival_ns']
                if type(t) is not int or type(arrival) is not int:
                    raise ValueError('Require integer nanosecond odometry stamps')
                if min(t, arrival) < self.start_ns:
                    continue
                x, y, z = r['p']
                qx, qy, qz, qw = r['q']
                pose = NS(position=NS(x=x, y=y, z=z), orientation=NS(x=qx, y=qy, z=qz, w=qw))
                msg = NS(header=header(t, r['parent']), child_frame_id=r['child'], pose=NS(pose=pose))
                sample_ns, position, q = odom_sample(msg, self.a.odom_parent, self.a.body_frame)
                if self.a.inverted_lidar_world:
                    # T_map_init = Rx(pi), q_map_init (xyzw) = (1,0,0,0).
                    # Left multiplication changes world convention only, never body extrinsics.
                    position = position * [1., -1., -1.]
                    q = np.array([q[3], -q[2], q[1], -q[0]])
                assembler.add_pose((sample_ns, position, q))
                self.delays.append((arrival-t)/1e6)


def newest_pair(a, assembler, start_ns, previous):
    """Choose the latest published atomic file already covered by odometry."""
    if not assembler.poses or not a.camera.is_dir():
        return None
    now = time.time_ns()
    earliest = max(start_ns, now - int(a.max_age_ms*1e6))
    latest_pose = assembler.poses[-1][0]
    if latest_pose < earliest:
        return None
    with os.scandir(a.camera) as scan:
        files = [d for d in scan if re.fullmatch(r'\d{6}\.npz', d.name)
                 and int(d.name[:6]) > previous and d.is_file(follow_symlinks=False)]
    for entry in sorted(files, key=lambda d: d.name, reverse=True):
        if entry.stat(follow_symlinks=False).st_mtime_ns < earliest:
            break
        with np.load(entry.path, allow_pickle=False) as data:
            stamp = data['timestamp_ns'].item()
            if type(stamp) is not int:
                raise ValueError('Require integer nanosecond color stamp')
            if stamp < earliest:
                break
            if stamp > latest_pose:
                continue
            rgb, z, k = data['rgb'], data['depth_m'], data['K_ros']
        if (rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8 or
                z.shape != (480, 640) or z.dtype != np.float32 or k.shape != (3, 3)):
            raise ValueError('Require synchronized aligned 640x480 RGB8, 32FC1 in meters and K_ros')
        h = header(stamp, a.optical_frame)
        receipt = time.perf_counter_ns()
        for field, encoding, arr in [('color','rgb8',rgb), ('depth','32FC1',z)]:
            msg = NS(header=h, encoding=encoding, width=640, height=480,
                     step=arr.nbytes//480, is_bigendian=False, data=arr.tobytes(order='C'))
            assembler.add_image(field, msg, receipt)
        info = NS(header=h, width=640, height=480, d=[0.] * 5, k=k.ravel().tolist())
        assembler.add_image('camera_info', info, receipt)
        return int(entry.name[:6]), stamp
    return None


def pair_quality(path, samples):
    """Join only this live selection to the camera's flushed metadata, if present."""
    if not path.is_file():
        return dict(matched=0)
    rows = []
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row.get('status') != 'saved' or not row.get('index'):
                continue
            idx = int(row['index'])
            if idx in samples and int(row['color_ns']) == samples[idx]:
                rows.append(abs(int(row['color_ns']) - int(row['depth_ns'])) / 1e6)
                if len(rows) == len(samples):
                    break
    return dict(matched=len(rows), absolute_rgb_depth_skew_ms=describe(rows))


def check_peers(run):
    for path in run.glob('*.failure.txt'):
        raise RuntimeError(f'Peer failed: {path.name}')


def wait(node, run, condition, limit, reason):
    import rclpy
    deadline = time.monotonic() + limit
    while not condition():
        check_peers(run)
        if time.monotonic() >= deadline:
            raise TimeoutError(reason)
        rclpy.spin_once(node, timeout_sec=0.025)


def stream(a, node, pub, report, log, dst):
    import rclpy
    from ros2_nodes import ack, frame_fields, marker, publish
    from ros2_rgbd_odom_source import FrameAssembler
    from ros2_wire import encode

    run = a.run
    matrix = json.loads(a.body_from_camera.read_text(encoding='utf-8'))
    assembler = FrameAssembler(matrix, a.optical_frame, 200_000_000, 8, 256)
    report.update(body_from_camera=matrix, calibration_note=a.calibration_note, max_odom_gap_ms=200,
                  T_map_camera_init=(np.diag([1.,-1.,-1.,1.]) if a.inverted_lidar_world else np.eye(4)).tolist(),
                  optical_frame=a.optical_frame, odom_parent=a.odom_parent, body_frame=a.body_frame)
    wait(node, run, lambda: (run/'gateway.ready').is_file() and (run/'reader.ready').is_file()
         and pub.get_subscription_count() == 1, 360., 'Gateway/reader not ready')
    if json.loads((run/'gateway.ready').read_text())['gpu']['frames'] != a.frames:
        raise ValueError('All peers must have the same --frames')
    if (run/'input_received').is_dir() is False:
        raise RuntimeError('Worker input audit is required')
    marker(run/'source.ready', dict(ready=True, frames=a.frames, hz=a.hz))
    print('Ready. Waiting for', a.start_file, flush=True)
    wait(node, run, a.start_file.is_file, 125., 'Start trigger timeout')
    start_ns = time.time_ns()
    tail = PoseTail(a, start_ns)
    report['start_unix_ns'] = start_ns
    gaps, ages, valid, chosen = [], [], [], {}
    previous = last_selected = -1
    dropped = Counter()
    due = time.monotonic()
    deadline = due + a.idle_timeout
    try:
        while report['sent'] < a.frames:
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError(f'No live synchronized sample for {a.idle_timeout}s. '
                                   f'Odom count {len(tail.delays)}, latest camera index {previous}')
            check_peers(run)
            if now < due:
                rclpy.spin_once(node, timeout_sec=min(due-now, 0.05))
                continue
            tail.poll(assembler)
            candidate = newest_pair(a, assembler, start_ns, previous)
            if candidate is None:
                rclpy.spin_once(node, timeout_sec=0.01)
                continue
            previous, stamp = candidate
            i = report['sent']
            item = assembler.next_frame(i)
            if item is None:
                dropped['sync_rejected'] += 1
                continue
            frame, receipt, (lo, hi) = item
            if frame.timestamp_ns != stamp or not lo <= stamp <= hi:
                raise ValueError('Unexpected source stamp or odometry bracket')
            fraction = float((frame.depth_m > 0).mean())
            if not fraction:
                dropped['empty_depth'] += 1
                continue
            if pub.get_subscription_count() != 1:
                raise RuntimeError('Lost sole gateway subscription')
            arrays = frame.wire_arrays()
            info = dict(index=i, source='live_d435i_aligned', camera_index=previous,
                        optical_frame=a.optical_frame, odom_parent_frame=a.odom_parent,
                        body_frame=a.body_frame, odom_bracket_ns=[lo, hi])
            meta = dict(kind='frame', source_index=i, source_timestamp_ns=stamp, source_info=info,
                        scheduled_ns=receipt, published_ns=time.perf_counter_ns())
            frame_fields(meta, arrays)
            payload = encode(meta, arrays)
            age = (time.time_ns()-stamp)/1e6
            if age > a.max_age_ms:
                dropped['expired'] += 1
                continue
            due = time.monotonic() + 1/a.hz
            publish(pub, payload)
            report['sent'] += 1
            target = dst/f'{i:06d}.npz'
            tmp = target.with_suffix('.part')
            with tmp.open('xb') as output:
                np.savez(output, **arrays, frame_id=frame.frame_id, timestamp_ns=np.int64(stamp))
            tmp.rename(target)
            report['saved'] += 1
            if last_selected >= 0:
                dropped['unselected_camera_indices'] += previous-last_selected-1
            chosen[previous] = stamp
            last_selected = previous
            gaps.append((hi-lo)/1e6)
            ages.append(age)
            valid.append(fraction)
            log.write(json.dumps(dict(meta, packet_bytes=len(payload), age_ms=age,
                                     payload_sha256=hashlib.sha256(payload).hexdigest(),
                                     depth_valid_fraction=fraction, odom_gap_ms=gaps[-1])) + '\n')
            deadline = time.monotonic() + a.idle_timeout
            if i == 0 or (i+1) % 10 == 0 or i+1 == a.frames:
                print(f'Live {i+1}/{a.frames} camera={previous} age={age:.1f}ms gap={gaps[-1]:.1f}ms', flush=True)
        ack(pub)
        wait(node, run, (run/'gateway.last_frame.ready').is_file, 120, 'Missing final gateway receipt')
        publish(pub, encode(dict(kind='end', last_source_index=a.frames-1,
                                sent_source_indices=list(range(a.frames))), {}))
        ack(pub)
        report['gateway_last_frame_received'] = True
    finally:
        marker(run/'live.finished', dict(sent=report['sent'], saved=report['saved'],
                                         complete=report.get('gateway_last_frame_received', False)))
        report.update(assembler_drops=dict(assembler.drops), camera_selection=dict(dropped),
                      pose_samples=len(tail.delays), odom_arrival_minus_stamp_ms=describe(tail.delays),
                      odom_bracket_gap_ms=describe(gaps), capture_to_publish_ms=describe(ages),
                      valid_depth_fraction=describe(valid))
        if chosen:
            times = list(chosen.values())
            report.update(first_ns=times[0], last_ns=times[-1], duration_s=(times[-1]-times[0])/1e9)
            if len(times)>1:
                report['selected_hz'] = (len(times)-1)*1e9/(times[-1]-times[0])
            try:
                report['pair_quality'] = pair_quality(a.camera.parent/'metadata.csv', chosen)
            except (OSError, ValueError, TypeError, KeyError, csv.Error) as e:
                report['pair_metadata_error'] = str(e)


def main():
    a = arguments()
    if (os.environ.get('ROS_DOMAIN_ID') != '78' or os.environ.get('ROS_LOCALHOST_ONLY') != '1'
            or os.environ.get('ROS_DISTRO') != 'humble'):
        raise RuntimeError('Require ROS 2 Humble with ROS_DOMAIN_ID=78 ROS_LOCALHOST_ONLY=1')
    repo = a.repo.resolve()
    sys.path[:0] = [str(repo/'deploy/g1/app'), str(repo/'app')]
    import rclpy
    from project_paths import ROOT
    from ros2_nodes import QOS, marker, topics
    from std_msgs.msg import UInt8MultiArray

    run = a.run
    topic = topics(run)[0]
    if (ROOT/'runs' not in run.parents or not run.is_dir() or
            not re.fullmatch(r'/fast_perception/run_[0-9a-f]{12}/frame', topic)):
        raise ValueError('Require a new project run and its generated frame namespace')
    dst = run/'live_capture'/'input_received'
    dst.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, sent=0, saved=0, expected=a.frames, requested_hz=a.hz, topic=topic,
                  archive='live_capture/input_received', time_source='D435i global color epoch, raw odometry stamp',
                  scope='Fresh source archive and gateway delivery only. See result.json for worker processing.')
    node = None
    rclpy.init(args=[])
    try:
        node = rclpy.create_node('live_d435i_source', namespace=topic.rsplit('/',1)[0],
                                 enable_rosout=False, start_parameter_services=False, use_global_arguments=False)
        pub = node.create_publisher(UInt8MultiArray, topic, QOS)
        with (run/'source.jsonl').open('x', encoding='utf-8', buffering=1) as log:
            stream(a, node, pub, report, log, dst)
        with (run/'gateway_input.jsonl').open() as g, (run/'source.jsonl').open() as s:
            received = [(r['source_index'], r['payload_sha256']) for r in map(json.loads,g)]
            sent = [(r['source_index'], r['payload_sha256']) for r in map(json.loads,s)]
        report.update(gateway_received=len(received), gateway_hashes_match=received==sent,
                      worker_audit_at_source_exit=len(list((run/'input_received').glob('*.npz'))))
        for i in range(a.frames):
            with zipfile.ZipFile(dst/f'{i:06d}.npz') as z:
                if len(z.namelist()) != 7:
                    raise ValueError('Incomplete live input archive')
        report['passed'] = len(sent) == a.frames and sent == received and report['saved'] == a.frames
        if not report['passed']:
            raise RuntimeError('Archive or gateway delivery mismatch')
    except BaseException as e:
        report['error'] = str(e)
        raise
    finally:
        if not (run/'live.finished').exists():
            marker(run/'live.finished', dict(complete=False, sent=report['sent'], saved=report['saved']))
        marker(run/'source-result.json', report)
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
