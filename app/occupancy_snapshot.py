"""Offline reader for native nvblox v0.0.10 occupancy .blox snapshots.

Reads allocated SQLite blocks, never the multi-query missing-value sentinel.
PLY output contains occupied voxel centers, not a surface mesh or filled cubes.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np


def read_occupancy_snapshot(path):
    """Return (centers[N,3], raw_log_odds[N], metadata) for nonzero voxels.

    Exact-zero allocated voxels are omitted and counted as unconfirmed, not free.
    Unallocated space is absent. This parser is tied to the pinned x86-64 native
    snapshot layout: eight voxels per side, little-endian float32, [x,y,z] order.
    """
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    positions, values = [], []
    count = zero_count = 0
    local = np.moveaxis(np.indices((8, 8, 8)), 0, -1)
    with sqlite3.connect(uri, uri=True) as db:
        block_size = db.execute(
            "SELECT value_float FROM occupancy_layer_metadata WHERE param_name='block_size'"
        ).fetchone()
        if block_size is None or not np.isfinite(block_size[0]) or block_size[0] <= 0:
            raise ValueError("snapshot has no valid occupancy block_size")
        voxel_size = float(block_size[0]) / 8
        for x, y, z, blob in db.execute(
            "SELECT index_x,index_y,index_z,data FROM occupancy_layer_data "
            "ORDER BY index_x,index_y,index_z"
        ):
            if len(blob) != 8 ** 3 * 4:
                raise ValueError("occupancy block is not 512 float32 voxels")
            block = np.frombuffer(blob, dtype="<f4").reshape(8, 8, 8)
            if not np.isfinite(block).all():
                raise ValueError("occupancy block contains non-finite log-odds")
            nonzero = block != 0
            zero_count += int(np.count_nonzero(~nonzero))
            count += 1
            positions.append(((np.array([x, y, z]) * 8 + local[nonzero] + 0.5)
                              * voxel_size).astype(np.float32))
            values.append(block[nonzero])
    # ponytail: offline arrays suffice for small validation runs; stream blocks if maps outgrow RAM.
    centers = np.concatenate(positions) if positions else np.empty((0, 3), np.float32)
    log_odds = np.concatenate(values) if values else np.empty(0, np.float32)
    metadata = {
        "voxel_size_m": voxel_size, "allocated_blocks": count,
        "allocated_voxels": count * 512,
        "positive_voxels": int(np.count_nonzero(log_odds > 0)),
        "negative_voxels": int(np.count_nonzero(log_odds < 0)),
        "zero_unconfirmed_voxels": zero_count,
        "unallocated_space": "absent, unconfirmed",
        "representation": "nonzero raw occupancy log-odds and voxel centers",
    }
    return centers, log_odds, metadata


def write_occupied_ply(path, centers, log_odds):
    """Write positive-log-odds voxel centers and probabilities as an ASCII PLY."""
    points = np.asarray(centers)
    scores = np.asarray(log_odds)
    if points.shape != (len(scores), 3) or not np.isfinite(points).all() or not np.isfinite(scores).all():
        raise ValueError("finite Nx3 centers and N log-odds are required")
    occupied = scores > 0
    probability = 1 / (1 + np.exp(-scores[occupied]))
    with Path(path).open("x", encoding="ascii") as file:
        file.write("ply\nformat ascii 1.0\ncomment occupied voxel centers, not surface mesh\n"
                   f"element vertex {int(occupied.sum())}\nproperty float x\nproperty float y\n"
                   "property float z\nproperty float occupancy_probability\nend_header\n")
        np.savetxt(file, np.column_stack((points[occupied], probability)), fmt="%.8g")
    return int(occupied.sum())


def check(run):
    """Check the offline layout against a real rotated, translated GPU plane map."""
    import torch
    from nvblox_torch.mapper import Mapper, QueryType
    from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType as Type
    from rgbd_frame import RGBDFrame

    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    snapshot = run / "plane.blox"
    report_path = run / "check.json"
    if snapshot.exists() or report_path.exists():
        raise FileExistsError("use a new check run directory")
    report = {"argv": sys.argv, "started_utc": datetime.now(timezone.utc).isoformat(),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "snapshot": str(snapshot), "passed": False}
    try:
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        pose[:3, 3] = [-3.07, 1.23, -4.06]
        frame = RGBDFrame(
            "snapshot-plane", 0, np.full((12, 16, 3), 128, np.uint8),
            np.full((12, 16), 2, np.float32),
            np.array([[16, 0, 8], [0, 16, 6], [0, 0, 1]], np.float32), pose,
        )
        args = frame.nvblox_inputs()
        mapper = Mapper(0.05, Type.OCCUPANCY)
        mapper.add_depth_frame(args["depth"], args["pose"], args["sensor"])
        torch.cuda.synchronize()
        assert mapper.get_c_mapper().output_blox_map(str(snapshot), 0)
        centers, scores, metadata = read_occupancy_snapshot(snapshot)
        size = metadata["voxel_size_m"]
        assert np.isclose(size, 0.05)
        assert metadata["positive_voxels"] > 0 and metadata["negative_voxels"] > 0
        assert metadata["zero_unconfirmed_voxels"] > 0
        assert len(scores) + metadata["zero_unconfirmed_voxels"] == metadata["allocated_voxels"]
        assert (scores != 0).all()
        local = np.array([[0, 0, 2], [0, 0, 1], [.25, .15, 2], [.25, .15, 1]], np.float32)
        world = local @ pose[:3, :3].T + pose[:3, 3]
        query_centers = ((np.floor(world / size) + 0.5) * size).astype(np.float32)
        queried = mapper.query_layer(QueryType.OCCUPANCY,
                                     torch.tensor(query_centers, device="cuda"),
                                     mapper_id=-1).cpu().numpy()[:, 0]
        raw = []
        for center in query_centers:
            index = np.flatnonzero(np.all(np.isclose(centers, center, atol=1e-6), axis=1))
            assert len(index) == 1, "known observed voxel missing from actual blocks"
            raw.append(float(scores[index[0]]))
        np.testing.assert_allclose(raw, queried, rtol=0, atol=1e-6)
        assert all(raw[i] > 0 for i in [0, 2]) and all(raw[i] < 0 for i in [1, 3])
        far_index = np.floor(np.full(3, 100) / size).astype(np.int64)
        assert not np.any(np.all(np.floor(centers / size).astype(np.int64) == far_index, axis=1))
        with sqlite3.connect(snapshot.resolve().as_uri() + "?mode=ro", uri=True) as db:
            assert db.execute(
                "SELECT COUNT(*) FROM occupancy_layer_data "
                "WHERE index_x=? AND index_y=? AND index_z=?",
                tuple(int(i) for i in far_index // 8),
            ).fetchone()[0] == 0
        ply_count = write_occupied_ply(run / "occupied_centers.ply", centers, scores)
        assert ply_count == metadata["positive_voxels"]
        report.update(passed=True, metadata=metadata, native_query=queried.tolist(),
                      snapshot_values=raw, query_centers=query_centers.tolist(),
                      occupied_ply_points=ply_count,
                      unknown_policy="zero/unallocated remain unconfirmed; no missing query classification")
    except Exception as error:
        report["error"] = repr(error)
        raise
    finally:
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if not args.check:
        parser.error("use --check or import read_occupancy_snapshot/write_occupied_ply")
    run = args.run_dir or (Path(__file__).resolve().parents[1] / "runs" /
                          ("occ_snapshot_check_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")))
    check(run)
