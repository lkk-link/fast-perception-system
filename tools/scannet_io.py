"""Self-contained ScanNet .sens streaming reader and binary PLY vertex loader."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import zlib

import cv2
import numpy as np

from rgbd_frame import RGBDFrame, depth_to_meters, register_rgb_to_depth

PLY_TYPES = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}


def read_ply_vertices(path: Path) -> np.ndarray:
    """Read Nx3 float64 vertex coordinates from a binary_little_endian PLY file."""
    with Path(path).open("rb") as f:
        fmt = None
        n_verts = 0
        props = []
        in_vertex = False
        while True:
            raw = f.readline()
            if not raw:
                raise EOFError(f"Missing end_header in {path}")
            line = raw.decode("ascii").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    n_verts = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError(f"Unsupported list property in vertex: {path}")
                props.append((parts[1], parts[2]))
        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format {fmt!r} in {path}")
        dtype = np.dtype([(name, "<" + PLY_TYPES[t]) for t, name in props])
        buf = f.read(n_verts * dtype.itemsize)
        if len(buf) != n_verts * dtype.itemsize:
            raise EOFError(f"Truncated PLY vertex data in {path}")
        arr = np.frombuffer(buf, dtype=dtype)
        return np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float64, copy=True)


def _read_exact(stream, count: int) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise EOFError(f"Truncated .sens record: expected {count}, got {len(data)} bytes")
    return data


def _unpack(stream, fmt: str):
    return struct.unpack("<" + fmt, _read_exact(stream, struct.calcsize("<" + fmt)))


class ScanNetSensReader:
    """Read selected frames from a ScanNet v4 .sens file with native RGB->depth projection."""

    def __init__(self, path: Path, workers: int = 2):
        self.path = Path(path)
        self.workers = int(workers)
        with self.path.open("rb") as stream:
            if _unpack(stream, "I")[0] != 4:
                raise ValueError("Only ScanNet .sens version 4 is supported")
            name_length = _unpack(stream, "Q")[0]
            if name_length > 4096:
                raise ValueError("Invalid sensor name length")
            self.sensor_name = _read_exact(stream, name_length).decode("utf-8")
            matrices = [np.asarray(_unpack(stream, "16f"), dtype=np.float32).reshape(4, 4) for _ in range(4)]
            kc, ec, kd, ed = matrices
            if _unpack(stream, "ii") != (2, 1):
                raise ValueError("Expected JPEG color and zlib_ushort depth")
            self.cw, self.ch, self.dw, self.dh = _unpack(stream, "IIII")
            self.depth_shift = _unpack(stream, "f")[0]
            self.count = _unpack(stream, "Q")[0]
            self.offset = stream.tell()
        if min(self.cw, self.ch, self.dw, self.dh) <= 0 or self.count == 0:
            raise ValueError("Invalid sensor dimensions or empty frame count")
        self.T_color_depth = np.linalg.inv(ec) @ ed
        # ScanNet uses integer pixel centers; nvblox uses (u + 0.5, v + 0.5).
        self.kc = kc[:3, :3].copy()
        self.kd = kd[:3, :3].copy()
        self.kc[:2, 2] += 0.5
        self.kd[:2, 2] += 0.5

    def _decode(self, index: int, pose: np.ndarray, timestamp_ns: int, color_blob: bytes, depth_blob: bytes):
        if not np.isfinite(pose).all():
            return None
        bgr = cv2.imdecode(np.frombuffer(color_blob, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (self.ch, self.cw, 3):
            raise ValueError(f"Decoded color shape mismatch at frame {index}")
        raw_depth = np.frombuffer(zlib.decompress(depth_blob), dtype="<u2")
        if raw_depth.size != self.dw * self.dh:
            raise ValueError(f"Decoded depth size mismatch at frame {index}")
        depth = depth_to_meters(raw_depth.reshape(self.dh, self.dw), self.depth_shift)
        rgb, valid = register_rgb_to_depth(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth, self.kd, self.kc, self.T_color_depth
        )
        return RGBDFrame(str(index), timestamp_ns, rgb, depth, self.kd, pose, valid)

    def iter_selected(self, frame_ids):
        selected = set(frame_ids)
        if not selected or frame_ids != sorted(selected) or frame_ids[0] < 0 or frame_ids[-1] >= self.count:
            raise ValueError("Expected strictly increasing valid ScanNet frame IDs")
        cv2.setNumThreads(1)
        pending = deque()
        with self.path.open("rb") as stream, ThreadPoolExecutor(max_workers=self.workers) as pool:
            stream.seek(self.offset)
            for idx in range(frame_ids[-1] + 1):
                pose = _unpack(stream, "16f")
                _tc, _td, c_bytes, d_bytes = _unpack(stream, "QQQQ")
                if c_bytes > 64 * 1024**2 or d_bytes > self.dw * self.dh * 4:
                    raise ValueError(f"Invalid compressed frame size at {idx}")
                if idx not in selected:
                    stream.seek(c_bytes + d_bytes, 1)
                    continue
                c_blob = _read_exact(stream, c_bytes)
                d_blob = _read_exact(stream, d_bytes)
                ts_ns = idx * 10**9 // 30
                fut = pool.submit(self._decode, idx, np.asarray(pose, np.float32).reshape(4, 4), ts_ns, c_blob, d_blob)
                pending.append((idx, fut))
                if len(pending) == self.workers:
                    yield pending[0][0], pending.popleft()[1].result()
            while pending:
                yield pending[0][0], pending.popleft()[1].result()
