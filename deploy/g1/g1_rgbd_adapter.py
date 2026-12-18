"""Read G1 driver topics and expose the existing ROS 2 mapper input format."""

import argparse
from copy import deepcopy
import math
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

from rgbd_frame import _intrinsics, depth_to_meters
from ros2_rgbd_odom_source import image_array, stamp_ns





def image_message(source, pixels, encoding):
    message = Image()
    message.header = source.header
    message.height, message.width = pixels.shape[:2]
    message.encoding = encoding
    message.is_bigendian = 0
    message.step = pixels.nbytes // message.height
    message.data = pixels.tobytes(order='C')
    return message


def color_message(source):
    if source.encoding == 'rgb8':
        image_array(source, 'rgb8', np.uint8, 3)
        return source
    if source.encoding != 'bgr8':
        raise ValueError(f'Expected rgb8 or bgr8, got {source.encoding}')
    pixels = image_array(source, 'bgr8', np.uint8, 3)
    return image_message(source, pixels[:, :, ::-1], 'rgb8')


def depth_message(source, depth_scale):
    if source.encoding == '16UC1':
        pixels = image_array(source, '16UC1', np.uint16, 1)
        depth = depth_to_meters(pixels, 1.0 / depth_scale)
    elif source.encoding == '32FC1':
        depth = depth_to_meters(image_array(source, '32FC1', np.float32, 1), 1.0)
    else:
        raise ValueError(f'Expected 16UC1 or 32FC1 optical Z, got {source.encoding}')
    return image_message(source, depth.astype('<f4', copy=False), '32FC1')


def camera_info_message(source, rectified_input):
    if not np.isfinite(source.d).all():
        raise ValueError('CameraInfo.D must be finite')
    if not rectified_input:
        if np.any(source.d):
            raise ValueError('CameraInfo has distortion. Use rectified input images and their calibration.')
        _intrinsics(np.asarray(source.k).reshape(3, 3))
        return source

    # This changes the description of images already rectified upstream. Keeping
    # the color optical frame requires a monocular projection with no rotation.
    projection = np.asarray(source.p).reshape(3, 4)
    roi = source.roi
    cropped = roi.x_offset or roi.y_offset or (roi.width, roi.height) not in ((0, 0), (source.width, source.height))
    if cropped or source.binning_x > 1 or source.binning_y > 1 or not np.allclose(
        source.r, np.eye(3).ravel(), atol=1e-6
    ) or not np.allclose(projection[:, 3], 0, atol=1e-6):
        raise ValueError('Rectified calibration requires full-size monocular P and identity R')
    _intrinsics(projection[:, :3])
    output = deepcopy(source)
    output.k = projection[:, :3].ravel().tolist()
    output.d = [0.0] * 5
    output.distortion_model = 'plumb_bob'
    return output


def normalize_grid(output, field):
    # Sensor grid is dynamic; the frozen IRSA model consumes 640x480.
    # Resize aligned streams together, retaining calibrated pixel centers.
    if (output.width, output.height) != (640, 480):
        import cv2
        sx, sy = 640 / output.width, 480 / output.height
        if field == 'camera_info':
            output = deepcopy(output)
            k = np.asarray(output.k).reshape(3, 3).copy()
            k[0] *= sx; k[1] *= sy
            k[0, 2] += (sx - 1) / 2
            k[1, 2] += (sy - 1) / 2
            output.k = k.ravel().tolist()
            projection = np.zeros((3, 4)); projection[:, :3] = k
            output.p = projection.ravel().tolist()
            output.width, output.height = 640, 480
        else:
            color = field == 'color'
            pixels = image_array(output, 'rgb8' if color else '32FC1',
                                 np.uint8 if color else np.float32, 3 if color else 1)
            pixels = cv2.resize(pixels, (640, 480), interpolation=
                                cv2.INTER_AREA if color else cv2.INTER_NEAREST_EXACT)
            output = image_message(output, pixels, output.encoding)
    return output


def run(args):
    input_topics = [args.color_topic, args.depth_topic, args.camera_info_topic]
    fields = ['color', 'depth', 'camera_info']
    output_topics = [f'{args.output_prefix}/{field}' for field in fields]
    if not all(topic.startswith('/') for topic in [*input_topics, *output_topics]):
        raise ValueError('Use absolute ROS 2 topic names')
    if len(set([*input_topics, *output_topics])) != 6:
        raise ValueError('Three distinct inputs and three distinct outputs are required')

    rclpy.init(args=[])
    node = rclpy.create_node('g1_rgbd_driver_adapter')
    received = dict.fromkeys(fields, 0)
    source_sizes = {}
    try:
        output_qos = QoSProfile(depth=8, reliability=ReliabilityPolicy.RELIABLE)
        input_qos = (output_qos if args.reliable_input
                     else QoSProfile(depth=8, reliability=ReliabilityPolicy.BEST_EFFORT))

        def relay(field, message, convert, publisher):
            if message.header.frame_id != args.optical_frame:
                raise ValueError(f'{field}: expected {args.optical_frame}, got {message.header.frame_id}')
            if min(message.width, message.height) <= 0:
                raise ValueError(f'{field}: invalid image dimensions')
            source_sizes[field] = (message.width, message.height)
            if len(set(source_sizes.values())) != 1:
                raise ValueError('RGB, aligned depth and CameraInfo must share the native grid')
            timestamp = stamp_ns(message.header)
            if timestamp == 0:
                raise ValueError(f'{field}: received a zero acquisition timestamp')
            output = convert(message)
            output = normalize_grid(output, field)
            publisher.publish(output)
            received[field] += 1
            if received[field] == 1:
                node.get_logger().info(f'First {field}: stamp_ns={timestamp} frame={args.optical_frame}')

        info_converter = lambda info: camera_info_message(info, args.rectified_input)
        depth_converter = lambda image: depth_message(image, args.depth_scale)
        for field, message_type, source, destination, convert in zip(
            fields, (Image, Image, CameraInfo), input_topics, output_topics,
            (color_message, depth_converter, info_converter)
        ):
            publisher = node.create_publisher(message_type, destination, output_qos)

            def callback(message, field=field, convert=convert, publisher=publisher):
                relay(field, message, convert, publisher)

            # image_proc publishes both rectified images reliably. Direct driver
            # inputs and CameraInfo can also come from BEST_EFFORT publishers.
            subscription_qos = output_qos if args.rectified_input and message_type is Image else input_qos
            node.create_subscription(message_type, source, callback, subscription_qos)
            node.get_logger().info(f'{source} -> {destination}')

        if args.ready_file is not None:
            args.ready_file.touch(exist_ok=False)
        node.get_logger().info('G1_RGBD_ADAPTER_READY')
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        print(f'G1 RGB-D driver messages relayed: {received}', flush=True)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--color-topic', required=True)
    parser.add_argument('--depth-topic', required=True, help='Depth aligned to the color grid')
    parser.add_argument('--camera-info-topic', required=True)
    parser.add_argument('--optical-frame', required=True)
    parser.add_argument('--depth-scale', type=float, default=0.001, help='Meters per integer depth unit')
    parser.add_argument('--rectified-input', action='store_true',
                        help='Input image topics are already rectified using CameraInfo.P')
    parser.add_argument('--reliable-input', action='store_true',
                        help='Require RELIABLE input when all three camera publishers offer it')
    parser.add_argument('--output-prefix', default='/fast_perception/input')
    parser.add_argument('--ready-file', type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.depth_scale) or args.depth_scale <= 0:
        parser.error('--depth-scale must be finite and positive')
    run(args)
