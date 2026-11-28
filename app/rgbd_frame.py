"""Shared RGB-D frame: rectified pinhole images, native nvblox pixel convention."""
from dataclasses import dataclass
import numpy as np


WIRE_ARRAY_FIELDS = ("rgb", "depth_m", "rgb_valid", "K", "T_map_camera")


def _matrix(value, shape, name):
    a = np.array(value, dtype=np.float32, copy=True, order="C")
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(name + " has invalid shape or non-finite values")
    return a


def _intrinsics(value):
    k = _matrix(value, (3, 3), "K")
    if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(
        k[[0, 1, 2, 2, 2], [1, 0, 0, 1, 2]], [0, 0, 0, 0, 1], atol=1e-6
    ):
        raise ValueError("K must describe an undistorted, zero-skew pinhole camera")
    return k


def _pose(value):
    t = _matrix(value, (4, 4), "T")
    r = t[:3, :3]
    if not np.allclose(t[3], [0, 0, 0, 1], atol=1e-6) or not np.allclose(
        r.T @ r, np.eye(3), atol=1e-4
    ) or not np.isclose(np.linalg.det(r), 1, atol=1e-4):
        raise ValueError("T must be a rigid camera-to-map transform")
    return t


def depth_to_meters(raw_depth, units_per_meter):
    if not np.isfinite(units_per_meter) or units_per_meter <= 0:
        raise ValueError("units_per_meter must be positive")
    d = np.array(raw_depth, dtype=np.float32, copy=True, order="C")
    if d.ndim != 2 or not all(d.shape):
        raise ValueError("depth must be a non-empty HxW image")
    d /= units_per_meter
    d[~np.isfinite(d) | (d <= 0)] = 0
    return d


@dataclass(frozen=True)
class RGBDFrame:
    """Owned aligned images; depth is optical z in meters, not ray length.

    Camera axes: +x right, +y down, +z forward. Pixel (u,v) has center
    (u+0.5,v+0.5), matching nvblox. T_map_camera maps camera points into map.
    Source adapters must supply matching capture metadata; equal image sizes
    alone cannot prove physical registration or synchronization.
    """
    frame_id: str
    timestamp_ns: int
    rgb: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    T_map_camera: np.ndarray
    rgb_valid: np.ndarray | None = None

    def __post_init__(self):
        if not isinstance(self.frame_id, str) or not self.frame_id:
            raise ValueError("frame_id must be a non-empty string")
        if isinstance(self.timestamp_ns, (bool, np.bool_)) or not isinstance(
            self.timestamp_ns, (int, np.integer)
        ) or not 0 <= int(self.timestamp_ns) < 2**63:
            raise ValueError("timestamp_ns must be a non-negative signed int64")
        if np.asarray(self.rgb).dtype != np.uint8:
            raise ValueError("rgb must be uint8 RGB, not BGR or normalized floats")
        if np.asarray(self.depth_m).dtype != np.float32:
            raise ValueError("depth_m must be float32 meters; convert raw depth explicitly")
        depth = depth_to_meters(self.depth_m, 1.0)
        rgb = np.array(self.rgb, copy=True, order="C")
        if rgb.shape != (*depth.shape, 3):
            raise ValueError("RGB and depth must share the registered pixel grid")
        valid = np.ones(depth.shape, dtype=bool) if self.rgb_valid is None else np.array(
            self.rgb_valid, dtype=bool, copy=True, order="C"
        )
        if valid.shape != depth.shape:
            raise ValueError("rgb_valid must match the depth grid")
        values = {"rgb": rgb, "depth_m": depth, "K": _intrinsics(self.K),
                  "T_map_camera": _pose(self.T_map_camera), "rgb_valid": valid}
        # ponytail: one ownership copy avoids reused SDK buffers corrupting queued frames.
        for name, value in values.items():
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "timestamp_ns", int(self.timestamp_ns))

    def wire_arrays(self):
        """Return the array fields of one frame, without copying image data."""
        return {name: getattr(self, name) for name in WIRE_ARRAY_FIELDS}

    def nvblox_inputs(self):
        """Copy to official tensor layouts; RGB validity never masks geometric depth."""
        import torch
        from nvblox_torch.sensor import Sensor
        h, w = self.depth_m.shape
        return {
            "depth": torch.tensor(self.depth_m, device="cuda", dtype=torch.float32),
            "rgb": torch.tensor(self.rgb, device="cuda", dtype=torch.uint8),
            "pose": torch.tensor(self.T_map_camera, device="cpu", dtype=torch.float32),
            "sensor": Sensor.from_camera(
                fu=float(self.K[0, 0]), fv=float(self.K[1, 1]),
                cu=float(self.K[0, 2]), cv=float(self.K[1, 2]), width=w, height=h
            ),
            "color_mask": torch.tensor(
                self.rgb_valid & (self.depth_m > 0), device="cuda", dtype=torch.uint8
            ),
        }


def register_rgb_to_depth(rgb, depth_m, K_depth, K_rgb, T_rgb_depth, occlusion_m=0.01):
    """Rectified RGB -> depth grid; return aligned RGB and an explicit valid mask.

    K uses nvblox continuous pixel coordinates. T_rgb_depth maps depth-camera
    points into the RGB camera. Distortion correction belongs to the source SDK.
    """
    rgb = np.asarray(rgb)
    if np.asarray(depth_m).dtype != np.float32:
        raise ValueError("depth_m must be float32 meters; convert raw depth explicitly")
    depth = depth_to_meters(depth_m, 1.0)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not all(rgb.shape[:2]):
        raise ValueError("RGB must be HxWx3 uint8")
    if not np.isfinite(occlusion_m) or occlusion_m < 0:
        raise ValueError("occlusion_m must be non-negative")
    kd, kr, t = _intrinsics(K_depth), _intrinsics(K_rgb), _pose(T_rgb_depth)
    v, u = np.indices(depth.shape, dtype=np.float32)
    p = np.stack(((u + 0.5 - kd[0, 2]) / kd[0, 0] * depth,
                  (v + 0.5 - kd[1, 2]) / kd[1, 1] * depth, depth), axis=-1)
    p = p @ t[:3, :3].T + t[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = (p @ kr.T)[..., :2] / p[..., 2, None]
    h, w = rgb.shape[:2]
    valid = (depth > 0) & (p[..., 2] > 0) & np.isfinite(xy).all(axis=-1)
    valid &= (xy[..., 0] >= 0) & (xy[..., 0] < w) & (xy[..., 1] >= 0) & (xy[..., 1] < h)
    rows, cols = np.nonzero(valid)
    ij = np.floor(xy[valid]).astype(np.int64)
    indices = ij[:, 1] * w + ij[:, 0]
    nearest_z = np.full(h * w, np.inf, dtype=np.float32)
    np.minimum.at(nearest_z, indices, p[valid, 2])
    visible = p[valid, 2] <= nearest_z[indices] + occlusion_m
    valid[rows[~visible], cols[~visible]] = False
    aligned = np.zeros((*depth.shape, 3), dtype=np.uint8)
    aligned[rows[visible], cols[visible]] = rgb[ij[visible, 1], ij[visible, 0]]
    return aligned, valid
