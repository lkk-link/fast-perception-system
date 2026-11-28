"""Assemble normalized ROS2 RGB-D and FAST-LIO odometry into the existing frame wire."""

import argparse
from bisect import bisect_left
from collections import Counter, deque
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from rgbd_frame import RGBDFrame, _pose
from ros2_wire import encode


FIELDS = ('color', 'depth', 'camera_info')


def stamp_ns(header):
    stamp = header.stamp
    if stamp.sec < 0 or not 0 <= stamp.nanosec < 1_000_000_000:
        raise ValueError('Invalid source stamp')
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def image_array(msg, encoding, dtype, channels):
    height, width, stride = msg.height, msg.width, msg.step
    dtype = np.dtype(dtype).newbyteorder('>' if msg.is_bigendian else '<')
    row_bytes = width * channels * dtype.itemsize
    if msg.encoding != encoding or min(height, width) <= 0 or stride < row_bytes or \
            len(msg.data) != height * stride:
        raise ValueError(f'Expected valid {encoding} image and row stride')
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(height, stride)
    pixels = np.ascontiguousarray(rows[:, :row_bytes]).view(dtype)
    shape = (height, width, channels) if channels > 1 else (height, width)
    return pixels.reshape(shape).astype(dtype.newbyteorder('='), copy=False)


def odom_sample(msg, parent, body):
    if msg.header.frame_id != parent or msg.child_frame_id != body:
        raise ValueError(f'Expected odometry {parent} -> {body}, got '
                         f'{msg.header.frame_id} -> {msg.child_frame_id}')
    pose = msg.pose.pose
    p = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=np.float64)
    q = np.array([pose.orientation.x, pose.orientation.y,
                  pose.orientation.z, pose.orientation.w], dtype=np.float64)
    norm = np.linalg.norm(q)
    if not np.isfinite(p).all() or not np.isfinite(norm) or not np.isclose(norm, 1, atol=1e-3):
        raise ValueError('Odometry must have finite translation and a unit quaternion')
    return stamp_ns(msg.header), p, q / norm


def slerp(left, right, fraction):
    dot = float(np.dot(left, right))
    if dot < 0:
        right, dot = -right, -dot
    if dot > 0.9995:
        # The limiting form avoids dividing by a tiny sine.
        q = left + fraction * (right - left)
        return q / np.linalg.norm(q)
    angle = np.arccos(dot)
    return (np.sin((1 - fraction) * angle) * left + np.sin(fraction * angle) * right) / np.sin(angle)


def body_pose(p, q):
    x, y, z, w = q
    transform = np.eye(4)
    transform[:3, :3] = [
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ]
    transform[:3, 3] = p
    return transform


def camera_frame(index, stamp, messages, transform):
    color, depth, info = (messages[name] for name in FIELDS)
    rgb = image_array(color, 'rgb8', np.uint8, 3)
    depth_m = image_array(depth, '32FC1', np.float32, 1)
    if (info.height, info.width) != depth_m.shape or np.any(np.asarray(info.d)):
        raise ValueError('CameraInfo must describe the exact rectified image grid with zero distortion')
    k = np.array(info.k, dtype=np.float32).reshape(3, 3)
    # ROS CameraInfo's integer pixel centers -> nvblox's half-integer centers.
    k[:2, 2] += 0.5
    return RGBDFrame(str(index), stamp, rgb, depth_m, k, transform)


class FrameAssembler:
    """Single-threaded, timestamp-ordered streams from one publisher per input."""

    def __init__(self, body_from_camera, optical, max_gap_ns, rgbd_capacity, odom_capacity):
        self.body_from_camera = _pose(body_from_camera)
        self.optical = optical
        self.max_gap_ns = max_gap_ns
        self.rgbd_capacity = rgbd_capacity
        self.poses = deque(maxlen=odom_capacity)
        self.pending = {}
        self.seen = dict.fromkeys(FIELDS, -1)
        self.closed_stamp = -1
        self.drops = Counter()

    def add_image(self, field, msg, receipt_ns):
        if msg.header.frame_id != self.optical:
            raise ValueError(f'{field} must be in the configured optical frame {self.optical}')
        stamp = stamp_ns(msg.header)
        if stamp <= self.seen[field] or stamp <= self.closed_stamp:
            self.drops[f'{field}_stale'] += 1
            return
        self.seen[field] = stamp
        _, messages = self.pending.setdefault(stamp, (receipt_ns, {}))
        messages[field] = msg
        if len(self.pending) > self.rgbd_capacity:
            self.discard(min(self.pending), 'rgbd_buffer_full')

    def add_pose(self, sample):
        if self.poses and sample[0] <= self.poses[-1][0]:
            self.drops['odometry_stale'] += 1
            return
        self.poses.append(sample)

    def discard(self, stamp, reason):
        self.closed_stamp = stamp
        del self.pending[stamp]
        if reason:
            self.drops[reason] += 1

    def next_frame(self, index):
        while self.pending:
            stamp = min(self.pending)
            receipt_ns, messages = self.pending[stamp]
            missing = [name for name in FIELDS if name not in messages]
            if missing:
                if not any(self.seen[name] > stamp for name in missing):
                    return None
                self.discard(stamp, 'missing_rgbd_field')
                continue
            right = bisect_left(self.poses, stamp, key=lambda sample: sample[0])
            if right == len(self.poses):
                return None
            upper, p, q = self.poses[right]
            lower = upper
            if upper != stamp:
                if right == 0:
                    self.discard(stamp, 'no_earlier_odometry')
                    continue
                lower, p0, q0 = self.poses[right - 1]
                if upper - lower > self.max_gap_ns:
                    self.discard(stamp, 'odometry_gap')
                    continue
                fraction = (stamp - lower) / (upper - lower)
                p = p0 + fraction * (p - p0)
                q = slerp(q0, q, fraction)
            frame = camera_frame(index, stamp, messages, body_pose(p, q) @ self.body_from_camera)
            self.discard(stamp, None)
            return frame, receipt_ns, (lower, upper)
        return None


def run(args):
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import UInt8MultiArray
    from ros2_nodes import ROOT, QOS, ack, frame_fields, marker, publish, topics, wait_until

    run_dir = args.run.resolve()
    if not run_dir.is_dir() or not run_dir.is_relative_to(ROOT / 'runs'):
        raise ValueError('Use an existing fresh directory under the personal runs directory')
    matrix = json.loads(args.body_from_camera.read_text(encoding='utf-8'))
    assembler = FrameAssembler(matrix, args.optical_frame, round(args.max_odom_gap_ms * 1e6),
                               args.rgbd_buffer, args.odom_buffer)
    rclpy.init(args=[])
    node = None
    sent = 0
    result = dict(passed=False, expected=args.frames)
    try:
        node = rclpy.create_node('fast_perception_rgbd_odom_source')
        output = node.create_publisher(UInt8MultiArray, topics(run_dir)[0], QOS)
        with (run_dir / 'source.jsonl').open('x', buffering=1) as log:
            try:
                wait_until(lambda: (run_dir / 'gateway.ready').exists()
                           and (run_dir / 'reader.ready').exists()
                           and output.get_subscription_count() > 0,
                           timeout=180, node=node, reason='GPU/gateway/reader discovery')
                for field, msg_type in [('color', Image), ('depth', Image), ('camera_info', CameraInfo)]:
                    node.create_subscription(
                        msg_type, getattr(args, field + '_topic'),
                        lambda msg, field=field: assembler.add_image(field, msg, time.perf_counter_ns()),
                        QoSProfile(depth=args.rgbd_buffer, reliability=ReliabilityPolicy.RELIABLE),
                    )
                node.create_subscription(
                    Odometry, args.odom_topic,
                    lambda msg: assembler.add_pose(odom_sample(msg, args.odom_parent_frame, args.body_frame)),
                    QoSProfile(depth=args.odom_buffer, reliability=ReliabilityPolicy.BEST_EFFORT),
                )
                marker(run_dir / 'source.ready', dict(ready=True))
                deadline = time.monotonic() + args.idle_timeout
                while sent < args.frames:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f'No synchronized frame for {args.idle_timeout:g}s. '
                                           f'Sent {sent}/{args.frames}, drops={dict(assembler.drops)}, '
                                           f'rgbd_latest={assembler.seen}, '
                                           f'odom_latest={assembler.poses[-1][0] if assembler.poses else None}')
                    rclpy.spin_once(node, timeout_sec=0.05)
                    while sent < args.frames and (item := assembler.next_frame(sent)) is not None:
                        frame, receipt_ns, bracket = item
                        arrays = frame.wire_arrays()
                        meta = dict(kind='frame', source_index=sent, source_timestamp_ns=frame.timestamp_ns,
                                    source_info=dict(index=sent, source='ros2_rgbd_fast_lio',
                                                     optical_frame=args.optical_frame,
                                                     odom_parent_frame=args.odom_parent_frame,
                                                     body_frame=args.body_frame,
                                                     odom_bracket_ns=list(bracket)),
                                    scheduled_ns=receipt_ns, published_ns=time.perf_counter_ns())
                        frame_fields(meta, arrays)
                        payload = encode(meta, arrays)
                        publish(output, payload)
                        log.write(json.dumps(dict(meta, packet_bytes=len(payload))) + '\n')
                        sent += 1
                        deadline = time.monotonic() + args.idle_timeout
                ack(output)
                wait_until(lambda: (run_dir / 'gateway.last_frame.ready').exists(),
                           node=node, reason='final source frame receipt')
                publish(output, encode(dict(kind='end', last_source_index=sent - 1,
                                            sent_source_indices=list(range(sent))), {}))
                ack(output)
                result['passed'] = True
            except Exception as error:
                result['error'] = str(error)
                raise
            finally:
                result.update(sent=sent, drops=dict(assembler.drops),
                              scheduled_ns_definition='local first matching RGB-D message receipt')
                marker(run_dir / 'source-result.json', result)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def check():
    def header(t, frame):
        return SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=t), frame_id=frame)

    def image(t, encoding, data, step, big_endian=False):
        return SimpleNamespace(header=header(t, 'optical'), height=1, width=2, step=step,
                               encoding=encoding, is_bigendian=big_endian, data=data)

    def rgbd(queue, t, include_color=True):
        if include_color:
            queue.add_image('color', image(t, 'rgb8', bytes(range(8)), 8), 1000 + t)
        depth = np.array([2, np.nan, 7], dtype='>f4').tobytes()
        queue.add_image('depth', image(t, '32FC1', depth, 12, True), 2000 + t)
        queue.add_image('camera_info', SimpleNamespace(header=header(t, 'optical'),
                        height=1, width=2, d=[], k=[2, 0, 1, 0, 2, 0, 0, 0, 1]), 3000 + t)

    identity = np.array([0, 0, 0, 1])
    turn = np.array([0, 0, -1, 0])
    extrinsic = np.eye(4)
    extrinsic[0, 3] = 1
    queue = FrameAssembler(extrinsic, 'optical', 30, 2, 4)
    rgbd(queue, 10, include_color=False)
    rgbd(queue, 20)
    queue.add_pose((10, np.zeros(3), identity))
    assert queue.next_frame(0) is None
    queue.add_pose((30, np.array([2, 0, 0]), turn))
    frame, receipt, bracket = queue.next_frame(0)
    assert (frame.frame_id, frame.timestamp_ns, receipt, bracket) == ('0', 20, 1020, (10, 30))
    assert queue.drops == {'missing_rgbd_field': 1}
    np.testing.assert_allclose(frame.T_map_camera[:3, 3], [1, -1, 0], atol=1e-6)
    np.testing.assert_allclose(frame.K[:2, 2], [1.5, 0.5])
    np.testing.assert_array_equal(frame.rgb, [[[0, 1, 2], [3, 4, 5]]])
    np.testing.assert_array_equal(frame.depth_m, [[2, 0]])
    np.testing.assert_allclose(slerp(identity, -identity, 0.5), identity)
    rgbd(queue, 30)
    assert queue.next_frame(1)[2] == (30, 30)
    rgbd(queue, 40)
    queue.add_pose((100, np.zeros(3), identity))
    assert queue.next_frame(2) is None and queue.drops['odometry_gap'] == 1
    queue = FrameAssembler(extrinsic, 'optical', 30, 2, 2)
    for t in [10, 20, 30]:
        rgbd(queue, t)
    for t in [20, 40, 50]:
        queue.add_pose((t, np.zeros(3), identity))
    assert len(queue.pending) == 2 and len(queue.poses) == 2
    assert queue.next_frame(0) is None and queue.drops == {'rgbd_buffer_full': 1, 'no_earlier_odometry': 2}
    print('RGBD_ODOMETRY_ASSEMBLER_CHECK_OK')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Run the CPU-only synchronization and geometry check')
    parser.add_argument('--run', type=Path, help='Fresh personal run directory shared by gateway, worker and reader')
    parser.add_argument('--frames', type=int, help='Number of valid frames to publish, matching gateway/worker/reader')
    parser.add_argument('--body-from-camera', type=Path,
                        help='JSON file with row-major nested 4x4 matrix mapping optical points into FAST-LIO body in meters')
    parser.add_argument('--optical-frame', help='Expected common frame_id of aligned color, depth and CameraInfo')
    parser.add_argument('--color-topic', default='/fast_perception/input/color', help='Rectified rgb8 image')
    parser.add_argument('--depth-topic', default='/fast_perception/input/depth', help='Aligned 32FC1 optical Z in meters')
    parser.add_argument('--camera-info-topic', default='/fast_perception/input/camera_info',
                        help='Rectified CameraInfo.K, same source timestamp as both images')
    parser.add_argument('--odom-topic', default='/Odometry_loc', help='FAST-LIO nav_msgs/Odometry on the same source clock')
    parser.add_argument('--odom-parent-frame', default='camera_init')
    parser.add_argument('--body-frame', default='body', help='Expected odometry child_frame_id')
    parser.add_argument('--max-odom-gap-ms', type=float, default=200,
                        help='Maximum interval between odometry samples bracketing capture time')
    parser.add_argument('--rgbd-buffer', type=int, default=8, help='Maximum pending RGB-D timestamps')
    parser.add_argument('--odom-buffer', type=int, default=256, help='Maximum retained odometry samples')
    parser.add_argument('--idle-timeout', type=float, default=30, help='Seconds without an assembled frame before failure')
    args = parser.parse_args()
    if args.check:
        check()
        return
    if not all((args.run, args.body_from_camera, args.optical_frame)) or (args.frames or 0) < 1:
        parser.error('Provide --run, a positive --frames count, --body-from-camera and --optical-frame')
    if args.rgbd_buffer < 1 or args.odom_buffer < 2 or not all(
            np.isfinite(value) and value > 0 for value in (args.max_odom_gap_ms, args.idle_timeout)):
        parser.error('Use positive finite timing limits, RGB-D buffer >=1 and odometry buffer >=2')
    run(args)


if __name__ == '__main__':
    main()
