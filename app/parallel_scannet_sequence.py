"""Two bounded decoder threads; same ScanNet records, pixels, registration and order.

The original sequential adapter remains unchanged. Only compressed-record decode
is concurrent; header parsing, byte reading and yielded frame order are serial.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import tempfile
import zlib

import cv2
import numpy as np

from rgbd_frame import RGBDFrame, depth_to_meters, register_rgb_to_depth
from scannet_sequence import ScanNetSequence, read_exact, unpack


class ParallelScanNetSequence(ScanNetSequence):
    def __init__(self, path, workers=2):
        if type(workers) is not int or workers not in (1, 2):
            raise ValueError('Use one or two bounded decode workers')
        super().__init__(path)
        self.decode_workers = workers

    def _decode(self, index, pose, info, color_blob, depth_blob):
        # Same operations/checks as the original adapter; no camera/model changes.
        if not np.isfinite(pose).all():
            return None, info | {'skipped': 'non-finite official camera pose'}
        bgr = cv2.imdecode(np.frombuffer(color_blob, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (self.ch, self.cw, 3):
            raise ValueError('Decoded color does not match sensor header')
        raw_depth = np.frombuffer(zlib.decompress(depth_blob), dtype='<u2')
        if raw_depth.size != self.dw * self.dh:
            raise ValueError('Decoded depth does not match sensor header')
        depth = depth_to_meters(raw_depth.reshape(self.dh, self.dw), self.depth_shift)
        rgb, valid = register_rgb_to_depth(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                          depth, self.kd, self.kc, self.T_color_depth)
        return RGBDFrame(str(index), info['timestamp_ns'], rgb, depth,
                         self.kd, pose, valid), info

    def frames(self, limit, start=0):
        if not 0 <= start < limit <= self.count:
            raise ValueError(f'Expected 0 <= start < limit <= {self.count}')
        pending = deque()
        # ponytail: at most two compressed records/futures, not a cached sequence.
        with ThreadPoolExecutor(max_workers=self.decode_workers) as executor, self.path.open('rb') as stream:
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
                    continue
                pending.append(executor.submit(self._decode, index, pose, info, color_blob, depth_blob))
                if len(pending) == 2:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()


def check():
    """Tiny valid .sens plus invalid-pose and truncated-file branches, no dataset."""
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / 'tiny.sens'
        h, w, count = 6, 8, 4
        camera = np.eye(4, dtype='<f4')
        camera[0, 0] = camera[1, 1] = 100
        camera[0, 2], camera[1, 2] = w / 2, h / 2
        identity = np.eye(4, dtype='<f4')
        name = b'parallel-decoder-selfcheck'
        with path.open('wb') as stream:
            stream.write(struct.pack('<IQ', 4, len(name)) + name)
            for matrix in [camera, identity, camera, identity]:
                stream.write(matrix.tobytes())
            stream.write(struct.pack('<iiIIIIfQ', 2, 1, w, h, w, h, 1000., count))
            for index in range(count):
                pose = identity.copy(); pose[0, 3] = index / 10
                if index == 1:
                    pose[0, 3] = np.nan
                success, image = cv2.imencode('.jpg', np.full((h, w, 3), index * 40, np.uint8))
                assert success
                color = image.tobytes()
                depth = zlib.compress(np.full((h, w), 1000 + index, dtype='<u2').tobytes())
                stream.write(pose.tobytes() + struct.pack('<QQQQ', index * 33333,
                             index * 33333, len(color), len(depth)) + color + depth)
        original = ScanNetSequence(path)
        for workers in [1, 2]:
            parallel = ParallelScanNetSequence(path, workers=workers)
            assert parallel.metadata == original.metadata
            for start in [0, 1]:
                expected = list(original.frames(count, start))
                actual = list(parallel.frames(count, start))
                assert len(actual) == len(expected) == count - start
                for (left, left_info), (right, right_info) in zip(expected, actual):
                    assert left_info == right_info
                    if left is None:
                        assert right is None
                        continue
                    assert (left.frame_id, left.timestamp_ns) == (right.frame_id, right.timestamp_ns)
                    for name in ['rgb', 'depth_m', 'rgb_valid', 'K', 'T_map_camera']:
                        np.testing.assert_array_equal(getattr(left, name), getattr(right, name))
        truncated = Path(temporary) / 'truncated.sens'
        truncated.write_bytes(path.read_bytes()[:-1])
        for cls in [ScanNetSequence, ParallelScanNetSequence]:
            try:
                list(cls(truncated).frames(count))
            except EOFError:
                pass
            else:
                raise AssertionError('Truncated compressed record accepted')
        return dict(passed=True, ordered_pixel_and_metadata_equality=True,
                    one_and_two_workers=True, start_offset_and_invalid_pose_preserved=True,
                    truncated_record_rejected=True, max_pending_futures=2)


if __name__ == '__main__':
    print(json.dumps(check()))
