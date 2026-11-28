"""Replay Isaac scene rays and IMU through the local Humble FAST-LIO process."""
import json
from pathlib import Path
import sys
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from builtin_interfaces.msg import Time
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2, PointField

NS = 1_000_000_000


def stamp(value):
    seconds, nanoseconds = divmod(int(value), NS)
    return Time(sec=seconds, nanosec=nanoseconds)


def unitree_fields(records):
    layout = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"),
        ("ring", "<u2"), ("time", "<f4"),
    ])
    if records.dtype != layout or records.ndim != 1:
        raise ValueError(f"Expected the Unitree 22-byte MID-360 PointCloud2 layout, got {records.dtype}")
    return [PointField(name=name, offset=layout.fields[name][1], count=1,
                       datatype=PointField.UINT16 if name == "ring" else PointField.FLOAT32)
            for name in layout.names]


def depth_millimetres(depth):
    rounded = np.rint(np.asarray(depth, dtype=np.float64) * 1000)
    if not np.isfinite(rounded).all() or np.any((rounded < 0) | (rounded > 65535)):
        raise ValueError("Source depth cannot be represented as unsigned millimetres")
    return rounded.astype("<u2")


def main(data_path, result_path, images_path):
    with np.load(images_path) as camera:
        order = dict(zip(camera['camera_stamp_ns'], range(len(camera['rgb']))))
        colors, depths = camera['rgb'], camera['depth_m']
        camera_K = camera['K_ros']
    sent_images = 0
    with np.load(data_path) as data:
        records = data["lidar_points"]
        split_indices = np.cumsum(data["lidar_sizes"])[:-1]
        scans = dict(zip(data["lidar_stamp_ns"], np.split(records, split_indices)))
        scans_by_end = {key + int(points["time"][-1]): (key, points) for key, points in scans.items()}
        imu_replay = dict(zip(data["imu_stamp_ns"], zip(
            data["imu_angular_velocity"], data["imu_linear_acceleration"],
        )))
        ticks = data["clock_ns"]
        pose_reference = data["T_world_lidar_reference"]

    fields = unitree_fields(records)
    rclpy.init()
    node = rclpy.create_node("isaac_physx_fastlio_replay")
    clock_pub = node.create_publisher(Clock, "/clock", qos_profile_sensor_data)
    imu_pub = node.create_publisher(Imu, "/utlidar/imu_livox_mid360", qos_profile_sensor_data)
    lidar_pub = node.create_publisher(
        PointCloud2, "/utlidar/cloud_livox_mid360", qos_profile_sensor_data,
    )
    color_pub = node.create_publisher(Image, '/fast_perception/input/color', 8)
    depth_pub = node.create_publisher(Image, '/fast_perception/input/depth', 8)
    camera_pub = node.create_publisher(CameraInfo, '/fast_perception/input/camera_info', 8)
    odometry = []
    node.create_subscription(Odometry, "/Odometry_loc", odometry.append, 20)

    try:
        until = monotonic() + 65
        while not all(pub.get_subscription_count() for pub in (clock_pub, imu_pub, lidar_pub, color_pub, depth_pub, camera_pub)):
            if monotonic() >= until:
                raise RuntimeError("FAST-LIO did not subscribe to clock, IMU, and cloud")
            rclpy.spin_once(node, timeout_sec=0.05)
        for tick in ticks:
            current = stamp(tick)
            clock_pub.publish(Clock(clock=current))
            if tick in imu_replay:
                omega, acc = imu_replay[tick]
                msg = Imu()
                msg.header.stamp = current
                msg.header.frame_id = "g1_diagnostic_imu"
                msg.orientation_covariance[0] = -1.0
                msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = omega.tolist()
                msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = acc.tolist()
                imu_pub.publish(msg)
            if tick in scans_by_end:
                scan_start, scan = scans_by_end[tick]
                msg = PointCloud2(
                    height=1, width=len(scan), fields=fields,
                    point_step=scan.itemsize, row_step=scan.nbytes,
                    data=scan.tobytes(), is_bigendian=False, is_dense=True,
                )
                msg.header.stamp = stamp(scan_start)
                msg.header.frame_id = "g1_diagnostic_lidar"
                lidar_pub.publish(msg)
            if tick in order:
                index = order[tick]
                height, width = depths[index].shape
                K = camera_K[index] if camera_K.ndim == 3 else camera_K
                info = CameraInfo(width=width, height=height, distortion_model='plumb_bob',
                                  k=K.ravel().tolist())
                info.header.stamp = current
                info.header.frame_id = 'diagnostic_g1_camera_optical'
                camera_pub.publish(info)
                for publisher, encoding, array, stride in [
                    (color_pub, 'rgb8', colors[index], 3),
                    (depth_pub, '16UC1', depth_millimetres(depths[index]), 2),
                ]:
                    img = Image(width=width, height=height, encoding=encoding, step=width*stride,
                                data=array.tobytes(), is_bigendian=0)
                    img.header = info.header
                    publisher.publish(img)
                sent_images += 1
                rclpy.spin_once(node, timeout_sec=0.0)
                sleep(0.09)
            rclpy.spin_once(node, timeout_sec=0.0)
            sleep(0.012)
        drain_until = monotonic() + 1.0
        while monotonic() < drain_until:
            rclpy.spin_once(node, timeout_sec=0.03)
        if len(odometry) < 25:
            raise RuntimeError(f"FAST-LIO produced only {len(odometry)} odometry messages")
        times = np.array([msg.header.stamp.sec * NS + msg.header.stamp.nanosec for msg in odometry])
        frames = sorted({(msg.header.frame_id, msg.child_frame_id) for msg in odometry})
        poses = np.asarray([
            [msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z]
            for msg in odometry
        ])
        references = np.clip(np.searchsorted(ticks, [times[0], times[-1]]), 0, len(ticks)-1)
        world_initial, world_final = pose_reference[references]
        first = odometry[0].pose.pose.orientation
        map_from_body = Rotation.from_quat([first.x, first.y, first.z, first.w]).as_matrix()
        map_from_world = map_from_body @ world_initial[:3,:3].T
        expected = map_from_world @ (world_final[:3,3] - world_initial[:3,3])
        observed = poses[-1] - poses[0]
        error = np.linalg.norm(observed - expected)
        result = {
            "pass": bool(
                frames == [("camera_init", "body")] and np.all(np.diff(times) > 0)
                and np.isfinite(poses).all()
            ),
            "data": str(data_path), "scans_sent": len(scans_by_end),
            "imu_samples_sent": len(imu_replay), "odometry_count": len(odometry),
            "first_odometry_stamp_ns": int(times[0]), "last_odometry_stamp_ns": int(times[-1]),
            "frames": frames, "estimated_delta_m": observed.tolist(),
            "reference_delta_m": expected.tolist(), "delta_error_m": error,
        }
        assert sent_images == len(order), (sent_images, len(order))
        quaternions = [[m.pose.pose.orientation.x, m.pose.pose.orientation.y, m.pose.pose.orientation.z,
                        m.pose.pose.orientation.w] for m in odometry]
        np.savez(result_path.with_name('fastlio_poses.npz'), stamp_ns=times, xyz=poses, quat=quaternions)
        result['camera_frames_sent'] = sent_images
        result['rgbd_depth_encoding'] = '16UC1_millimetres'
        result['lidar_point_step_bytes'] = records.dtype.itemsize
        result['lidar_topic'] = '/utlidar/cloud_livox_mid360'
        result['imu_topic'] = '/utlidar/imu_livox_mid360'
        result_path.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
        assert result["pass"]
        print("ISAAC_PHYSX_FASTLIO_REPLAY_OK", flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
