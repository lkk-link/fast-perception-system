"""Streaming ScanNet v4 .sens -> the existing RGBDFrame contract.

Layout/reference: ScanNet/ScanNet SensReader/python/SensorData.py and
SensReader/c++/src/sensorData.h; exact upstream revision is in the data manifest.
"""
from pathlib import Path
import struct
import zlib
import cv2
import numpy as np
from rgbd_frame import RGBDFrame, depth_to_meters, register_rgb_to_depth


def read_exact(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise EOFError(f'Truncated .sens record: expected {count}, got {len(data)} bytes')
    return data


def unpack(stream, fmt):
    return struct.unpack('<' + fmt, read_exact(stream, struct.calcsize('<' + fmt)))


class ScanNetSequence:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open('rb') as stream:
            if unpack(stream, 'I')[0] != 4:
                raise ValueError('Only ScanNet .sens version 4 is supported')
            name_length = unpack(stream, 'Q')[0]
            if name_length > 4096:
                raise ValueError('Invalid sensor name length')
            sensor_name = read_exact(stream, name_length).decode('utf-8')
            matrices = [np.asarray(unpack(stream, '16f'), dtype=np.float32).reshape(4, 4)
                        for _ in range(4)]
            self.kc, ec, self.kd, ed = matrices
            if unpack(stream, 'ii') != (2, 1):
                raise ValueError('Expected JPEG color and zlib_ushort depth')
            self.cw, self.ch, self.dw, self.dh = unpack(stream, 'IIII')
            self.depth_shift = unpack(stream, 'f')[0]
            self.count = unpack(stream, 'Q')[0]
            self.offset = stream.tell()
        if min(self.cw, self.ch, self.dw, self.dh) <= 0 or max(
                self.cw, self.ch, self.dw, self.dh) > 8192 or self.count == 0:
            raise ValueError('Invalid sensor dimensions/frame count')
        self.T_color_depth = np.linalg.inv(ec) @ ed
        self.metadata = {
            'path': str(self.path), 'sensor_name': sensor_name, 'frames': self.count,
            'color_wh': [self.cw, self.ch], 'depth_wh': [self.dw, self.dh],
            'depth_shift': self.depth_shift, 'intrinsic_color_raw': self.kc.tolist(),
            'intrinsic_depth_raw': self.kd.tolist(), 'extrinsic_color': ec.tolist(),
            'extrinsic_depth': ed.tolist(), 'pose': 'camera_to_world of depth camera',
            'pixel_conversion': 'Add 0.5 to both raw principal points for nvblox pixel centers',
            'clock': 'Synthetic replay: index * 1e9 // 30 ns; not sensor time or measured FPS',
            'registration': 'Project raw RGB onto the native depth grid; no resize shortcut',
        }
        # ScanNet uses integer pixel centers; nvblox uses u+0.5, v+0.5.
        self.kc, self.kd = self.kc[:3, :3].copy(), self.kd[:3, :3].copy()
        self.kc[:2, 2] += 0.5
        self.kd[:2, 2] += 0.5

    def frames(self, limit, start=0):
        if not 0 <= start < limit <= self.count:
            raise ValueError(f'Expected 0 <= start < limit <= {self.count}')
        # ponytail: stream one record; no intermediate image export or full-file RAM copy.
        with self.path.open('rb') as stream:
            stream.seek(self.offset)
            for index in range(limit):
                pose = np.asarray(unpack(stream, '16f'), dtype=np.float32).reshape(4, 4)
                tc, td, color_bytes, depth_bytes = unpack(stream, 'QQQQ')
                if color_bytes > 64 * 1024**2 or depth_bytes > self.dw * self.dh * 4:
                    raise ValueError('Invalid compressed frame sizes')
                color_blob = read_exact(stream, color_bytes)
                depth_blob = read_exact(stream, depth_bytes)
                info = {'index': index, 'raw_color_timestamp_us': tc,
                        'raw_depth_timestamp_us': td, 'timestamp_ns': index * 10**9 // 30,
                        'end_offset': stream.tell()}
                if index < start:
                    continue  # Read exact records, but avoid decoding frames outside the requested window.
                if not np.isfinite(pose).all():
                    yield None, info | {'skipped': 'non-finite official camera pose'}
                    continue
                bgr = cv2.imdecode(np.frombuffer(color_blob, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape != (self.ch, self.cw, 3):
                    raise ValueError('Decoded color does not match sensor header')
                raw_depth = np.frombuffer(zlib.decompress(depth_blob), dtype='<u2')
                if raw_depth.size != self.dw * self.dh:
                    raise ValueError('Decoded depth does not match sensor header')
                depth = depth_to_meters(raw_depth.reshape(self.dh, self.dw), self.depth_shift)
                rgb, valid = register_rgb_to_depth(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                                  depth, self.kd, self.kc, self.T_color_depth)
                yield RGBDFrame(str(index), info['timestamp_ns'], rgb, depth,
                                self.kd, pose, valid), info
