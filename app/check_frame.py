"""Meaningful contract checks and real official nvblox GPU handoff."""
import argparse
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from rgbd_frame import RGBDFrame, depth_to_meters, register_rgb_to_depth

K = np.array([[4, 0, 1.2], [0, 5, 0.7], [0, 0, 1]], dtype=np.float32)
OBSERVATIONS = {}


def frame(rgb=None, depth=None, pose=None, valid=None):
    if depth is None:
        depth = np.full((3, 4), 2, dtype=np.float32)
    if rgb is None:
        rgb = np.arange(depth.size * 3, dtype=np.uint8).reshape(*depth.shape, 3)
    return RGBDFrame("capture-17", 1700000000123456789, rgb, depth, K,
                     np.eye(4, dtype=np.float32) if pose is None else pose, valid)


class FrameTests(unittest.TestCase):
    def test_raw_units_invalid_values_and_owned_buffers(self):
        raw = np.array([[2000, 0, -1, np.nan, np.inf]], dtype=np.float32)
        np.testing.assert_array_equal(depth_to_meters(raw, 1000), [[2, 0, 0, 0, 0]])
        f = frame()
        source = np.full((3, 4), 2, dtype=np.float32)
        rgb = np.full((3, 4, 3), [200, 30, 5], dtype=np.uint8)
        t = np.eye(4, dtype=np.float32)
        f = frame(rgb, source, t)
        source[:] = 99; rgb[:] = 0; t[:3, 3] = 99
        self.assertEqual(float(f.depth_m[0, 0]), 2)
        np.testing.assert_array_equal(f.rgb[0, 0], [200, 30, 5])
        np.testing.assert_array_equal(f.T_map_camera, np.eye(4))
        with self.assertRaises(ValueError):
            f.depth_m[0, 0] = 0

    def test_bad_calibration_shape_units_and_timestamp_rejected(self):
        f = frame()
        changes = [
            {"rgb": f.rgb.astype(np.float32)}, {"rgb": f.rgb[:, :-1]},
            {"depth_m": np.ones((3, 4), dtype=np.uint16)},
            {"K": np.zeros((3, 3))}, {"K": [[4, 1, 0], [0, 4, 0], [0, 0, 1]]},
            {"T_map_camera": np.diag([-1, 1, 1, 1])},
            {"T_map_camera": np.ones((4, 4))}, {"timestamp_ns": -1},
            {"timestamp_ns": 1.5}, {"rgb_valid": np.ones((1, 1), bool)},
        ]
        args = {name: getattr(f, name) for name in f.__dataclass_fields__}
        for change in changes:
            with self.subTest(change=list(change)):
                with self.assertRaises(ValueError):
                    RGBDFrame(**(args | change))
        with self.assertRaises(ValueError):
            depth_to_meters(f.depth_m, 0)
        with self.assertRaises(ValueError):
            register_rgb_to_depth(f.rgb, np.full((3, 4), 2000, np.uint16), K, K, np.eye(4))

    def test_registration_identity_and_subpixel_translation(self):
        f = frame()
        rgb, valid = register_rgb_to_depth(f.rgb, f.depth_m, K, K, np.eye(4))
        np.testing.assert_array_equal(rgb, f.rgb)
        self.assertTrue(valid.all())
        t = np.eye(4); t[0, 3] = 0.375  # fx * tx / z = 0.75 pixel, not an integer.
        rgb, valid = register_rgb_to_depth(f.rgb, f.depth_m, K, K, t)
        np.testing.assert_array_equal(rgb[:, :-1], f.rgb[:, 1:])
        self.assertTrue(valid[:, :-1].all())
        self.assertFalse(valid[:, -1].any())

    def test_registration_resolution_and_camera_behind(self):
        depth = np.full((2, 3), 2, dtype=np.float32)
        rgb = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        kd = np.eye(3); kr = np.diag([2, 2, 1])
        aligned, valid = register_rgb_to_depth(rgb, depth, kd, kr, np.eye(4))
        np.testing.assert_array_equal(aligned, rgb[1::2, 1::2])
        self.assertTrue(valid.all())
        t = np.eye(4); t[2, 3] = -3
        aligned, valid = register_rgb_to_depth(rgb, depth, kd, kr, t)
        self.assertFalse(valid.any())
        self.assertFalse(aligned.any())

    def test_occlusion_mask_does_not_erase_geometric_depth(self):
        rgb = np.array([[[231, 17, 55]]], dtype=np.uint8)
        d = np.array([[1, 3]], dtype=np.float32)
        aligned, valid = register_rgb_to_depth(rgb, d, np.eye(3),
                                               np.diag([0.1, 0.1, 1]), np.eye(4))
        np.testing.assert_array_equal(valid, [[True, False]])
        f = RGBDFrame("occlusion", 0, aligned, d, np.eye(3), np.eye(4), valid)
        np.testing.assert_array_equal(f.depth_m, [[1, 3]])
        np.testing.assert_array_equal(f.rgb[0, 0], rgb[0, 0])


class NvbloxTests(unittest.TestCase):
    def _input(self, translation, rgb_valid=None):
        t = np.eye(4, dtype=np.float32)
        t[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        t[:3, 3] = translation
        d = np.full((12, 16), 2, dtype=np.float32)
        k = np.array([[16, 0, 8], [0, 16, 6], [0, 0, 1]], dtype=np.float32)
        rgb = np.full((12, 16, 3), [210, 40, 15], dtype=np.uint8)
        f = RGBDFrame("gpu-capture", 99, rgb, d, k, t, rgb_valid)
        args = f.nvblox_inputs()
        return f, args

    def test_real_tsdf_handoff_pose_and_negative_map_coordinates(self):
        import torch
        from nvblox_torch.mapper import Mapper, QueryType
        from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType as Type
        self.assertTrue(torch.cuda.is_available())
        for translation in [[3, -2, 1], [-3.07, 1.23, -4.06]]:
            f, a = self._input(translation, np.zeros((12, 16), dtype=bool))
            self.assertTrue(a["depth"].is_cuda and a["depth"].is_contiguous())
            self.assertEqual(a["depth"].dtype, torch.float32)
            self.assertTrue(a["pose"].is_cpu)
            self.assertTrue(torch.equal(a["rgb"][0, 0].cpu(), torch.tensor([210, 40, 15], dtype=torch.uint8)))
            self.assertEqual(int(a["color_mask"].sum().item()), 0)
            mapper = Mapper(0.05, Type.TSDF)
            mapper.add_depth_frame(a["depth"], a["pose"], a["sensor"])
            mapper.add_color_frame(a["rgb"], a["pose"], a["sensor"], a["color_mask"])
            local = np.array([[0, 0, 2], [0, 0, 1], [20, 20, 20]], dtype=np.float32)
            world = local @ f.T_map_camera[:3, :3].T + f.T_map_camera[:3, 3]
            q = torch.tensor(world, device="cuda")
            result = mapper.query_layer(QueryType.TSDF, q, mapper_id=0).cpu().numpy()
            self.assertGreater(float(result[0, 1]), 0)
            self.assertLess(abs(float(result[0, 0])), 0.06)
            self.assertGreater(float(result[1, 1]), 0)
            self.assertGreater(float(result[1, 0]), 0)
            self.assertEqual(float(result[2, 1]), 0)
            torch.cuda.synchronize()

    def test_real_occupancy_handoff_same_frame_and_optical_depth(self):
        import torch
        from nvblox_torch.mapper import Mapper, QueryType
        from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType as Type
        f, a = self._input([3, -2, 1])
        mapper = Mapper(0.05, Type.OCCUPANCY)
        local = np.array([[0, 0, 2], [0, 0, 1], [20, 20, 20]], dtype=np.float32)
        world = local @ f.T_map_camera[:3, :3].T + f.T_map_camera[:3, 3]
        query = torch.tensor(world, device="cuda")
        before = mapper.query_layer(QueryType.OCCUPANCY, query, mapper_id=-1).cpu().numpy()
        mapper.add_depth_frame(a["depth"], a["pose"], a["sensor"])
        values = mapper.query_layer(QueryType.OCCUPANCY, query, mapper_id=-1).cpu().numpy()
        self.assertGreater(float(values[0, 0]), 0)
        self.assertLess(float(values[1, 0]), 0)
        self.assertNotEqual(float(values[0, 0]), float(before[0, 0]))
        self.assertNotEqual(float(values[1, 0]), float(before[1, 0]))
        # Native multi-query returns a minimum log-odds sentinel for absent blocks,
        # not an observation-valid flag. This is handoff validation, not tri-state export.
        self.assertEqual(float(values[2, 0]), float(before[2, 0]))
        OBSERVATIONS["occupancy_query"] = {
            "before": before[:, 0].tolist(), "after": values[:, 0].tolist(),
            "missing_query_has_validity_mask": False,
        }
        self.assertEqual(f.timestamp_ns, 99)
        torch.cuda.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FrameTests)
    if not args.cpu_only:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(NvbloxTests))
    expected = suite.countTestCases()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {"expected": expected, "executed": result.testsRun,
              "failures": len(result.failures), "errors": len(result.errors),
              "skipped": len(result.skipped), "gpu_included": not args.cpu_only,
              "observations": OBSERVATIONS,
              "test_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256(Path(__file__).with_name("rgbd_frame.py").read_bytes()).hexdigest()}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(not (result.wasSuccessful() and result.testsRun == expected and not result.skipped))
