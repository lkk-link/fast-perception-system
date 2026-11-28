"""Run the official ScanNet SuperCluster checkpoint on a predicted color TSDF mesh."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from unittest.mock import patch


SOURCE_REVISION = "8519525674c1606efdbc98f52ea23aa671f7cbb6"
CHECKPOINT_SHA256 = "24d568d3b694982645ae551c52d130cafdd45397a8213c2c7605040dc2d8f319"
NYU40_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39)
# CUDA 12.8's batched symmetric eigensolver on the RTX 5090 rejected 32,768 matrices.
FEATURE_CHUNK_SIZE = 16_384


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_mesh(path):
    import numpy as np
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_triangles() or not mesh.has_vertex_colors():
        raise ValueError("Expected a reconstructed colored triangle mesh")
    points = np.asarray(mesh.vertices).copy()
    colors = np.asarray(mesh.vertex_colors).astype(np.float32)
    faces = np.asarray(mesh.triangles).astype(np.int32)
    if not np.isfinite(points).all() or not np.isfinite(colors).all() or (colors < 0).any() or (colors > 1).any():
        raise ValueError("Invalid mesh coordinates or RGB")
    if (faces < 0).any() or (faces >= len(points)).any():
        raise ValueError("Invalid triangle index")
    mesh.compute_vertex_normals(normalized=True)
    normals = np.asarray(mesh.vertex_normals).astype(np.float32)
    invalid = ~np.isfinite(normals).all(axis=1) | (np.linalg.norm(normals, axis=1) < 1e-6)
    normals[invalid] = (0, 0, 1)
    return points, colors, normals, faces


def make_graph(points, colors, normals, cfg):
    import torch
    from src.data import Data
    from src.transforms import GroundElevation, NAGRemoveKeys, instantiate_datamodule_transforms
    from src.transforms import point as point_transforms

    def ground_candidates(pos, threshold):
        z = pos[:, 2]
        lower = torch.quantile(z, 0.01)
        return (z >= lower) & (z < lower + threshold)

    data = Data(pos=torch.from_numpy(points.astype("float32")),
                pos_offset=torch.zeros(3, dtype=torch.float32),
                rgb=torch.from_numpy(colors), normal=torch.from_numpy(normals))
    transforms = instantiate_datamodule_transforms(cfg.datamodule)
    ground_plane_methods = []
    for transform in transforms["pre_transform"].transforms:
        if not isinstance(transform, GroundElevation) or transform.model != "ransac" or transform.scale <= 0:
            data = transform(data)
            continue
        try:
            data = transform(data)
            ground_plane_methods.append("official_cuda_ransac")
        except TypeError as error:
            origin = traceback.extract_tb(error.__traceback__)[-1]
            if (str(error) != "'NoneType' object is not subscriptable" or
                    origin.name != "single_plane_model" or "result.equation" not in (origin.line or "")):
                raise
            # The minimum-height filter can retain isolated points below the floor.
            # Retry the same official plane fitter with a robust lower height bound.
            with patch.object(point_transforms, "filter_by_z_distance_of_global_min", ground_candidates):
                data = transform(data)
            ground_plane_methods.append("cuda_ransac_from_first_height_percentile")
    nag = data
    # SaveNodeIndex and GridSampling3D retained the official point-to-2 cm-voxel
    # correspondence before the model's loader filters attributes.
    raw_to_level0 = nag[0].sub.to_super_index().long()
    if (raw_to_level0.shape != (len(points),) or (raw_to_level0 < 0).any() or
            (raw_to_level0 >= nag[0].num_points).any()):
        raise RuntimeError("The graph lost the original predicted mesh vertex correspondence")
    for level, tag, setting in ((0, 0, "point_load_keys"), (1, "1+", "segment_load_keys")):
        load_keys = cfg.datamodule.get(setting)
        if load_keys is not None:
            remove = [key for key in nag[level].keys if key not in load_keys]
            nag = NAGRemoveKeys(level=tag, keys=remove)(nag)
    nag = transforms["on_device_test_transform"](nag.cuda())
    if nag[1].obj_edge_index is None or nag[1].obj_edge_index.shape[1] < 2:
        raise RuntimeError("Predicted geometry did not produce a usable instance graph")
    return nag, raw_to_level0.to(nag.device), ground_plane_methods


def predict(args):
    started = time.perf_counter()
    import hydra
    import numpy as np
    from omegaconf import OmegaConf
    import torch

    # Hydra uses the repository root for its official config and transforms.
    os.chdir(args.source)
    sys.path.insert(0, str(args.source))
    from src.datasets.scannet_config import NYU40_IDS as official_ids, STUFF_CLASSES
    from src.utils import init_config

    if tuple(official_ids) != NYU40_IDS or list(STUFF_CLASSES) != [0, 1]:
        raise RuntimeError("Unexpected ScanNet20 label order")
    if not torch.cuda.is_available():
        raise RuntimeError("The official SuperCluster graph preprocessing requires CUDA")
    torch.manual_seed(0)
    np.random.seed(0)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    config = init_config(overrides=["experiment=panoptic/scannet"])
    if not config.datamodule.instance or config.datamodule.trainval:
        raise RuntimeError("Unexpected ScanNet train/validation configuration")
    for name in ("PointFeatures", "RadiusHorizontalGraph"):
        transform, = (step for step in config.datamodule.pre_transform if step.transform == name)
        OmegaConf.update(transform, "params.chunk_size", FEATURE_CHUNK_SIZE, force_add=True)
    setup_seconds = time.perf_counter() - started

    tick = time.perf_counter()
    points, colors, normals, faces = read_mesh(args.mesh)
    mesh_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    with torch.no_grad():
        nag, raw_to_level0, ground_plane_methods = make_graph(points, colors, normals, config)
    torch.cuda.synchronize()
    graph_seconds = time.perf_counter() - tick

    tick = time.perf_counter()
    model = hydra.utils.instantiate(config.model)
    # The hash-verified official checkpoint stores OmegaConf and optimizer objects.
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    model = model._load_from_checkpoint(str(args.checkpoint), map_location="cpu", strict=True)
    model = model.eval().to(nag.device)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - tick

    tick = time.perf_counter()
    with torch.no_grad():
        output = model(nag)
    torch.cuda.synchronize()
    forward_seconds = time.perf_counter() - tick
    if not output.has_instance_pred:
        raise RuntimeError("The official forward did not produce the panoptic partition")

    tick = time.perf_counter()
    level0_to_level1 = nag[0].super_index.long()
    level1_logits = output.logits[0] if output.multi_stage else output.logits
    class_probability = level1_logits.float().softmax(dim=1)[level0_to_level1[raw_to_level0]].cpu().numpy()
    panoptic_label, instance, _ = output.full_res_panoptic_pred(
        super_index_level0_to_level1=level0_to_level1,
        super_index_raw_to_level0=raw_to_level0)
    panoptic_label = panoptic_label.long().cpu().numpy()
    instance = instance.long().cpu().numpy()
    if (panoptic_label.shape != (len(points),) or instance.shape != (len(points),) or
            class_probability.shape != (len(points), len(NYU40_IDS)) or
            not np.isfinite(class_probability).all() or (panoptic_label < 0).any() or
            (panoptic_label >= len(NYU40_IDS)).any() or (instance < 0).any()):
        raise RuntimeError("The panoptic output is incomplete or invalid")
    np.testing.assert_allclose(class_probability.sum(axis=1), 1, rtol=0, atol=2e-6)
    thing = ~np.isin(panoptic_label, STUFF_CLASSES)
    instance_id = np.zeros_like(instance)
    if thing.any():
        _, consecutive = np.unique(instance[thing], return_inverse=True)
        instance_id[thing] = consecutive + 1
    torch.cuda.synchronize()
    remap_seconds = time.perf_counter() - tick

    tick = time.perf_counter()
    prediction = args.output / "prediction.npz"
    np.savez_compressed(prediction, points_world=points, mesh_faces=faces,
                        class_probability=class_probability,
                        semantic_label=class_probability.argmax(axis=1).astype(np.uint8),
                        panoptic_semantic_label=panoptic_label.astype(np.uint8),
                        instance_id=instance_id)
    export_seconds = time.perf_counter() - tick
    return {
        "prediction": str(prediction),
        "prediction_sha256": sha256(prediction),
        "nyu40_class_order": NYU40_IDS,
        "thing_instance_ids": int(instance_id.max()),
        "input_mesh_vertices": len(points),
        "input_mesh_triangles": len(faces),
        "input_exact_default_gray_fraction": float(np.mean((colors == np.float32(127 / 255)).all(axis=1))),
        "level0_voxels": int(nag[0].num_points),
        "level1_superpoints": int(nag[1].num_points),
        "partitioner": {name: config.model.partitioner[name]
                        for name in ("regularization", "x_weight", "cutoff")},
        "seed": 0,
        "elapsed_seconds": {"setup": setup_seconds, "read_mesh_and_normals": mesh_seconds,
                            "superpoint_graph": graph_seconds, "load_model": load_seconds,
                            "forward_and_partition": forward_seconds, "remap_output": remap_seconds,
                            "export": export_seconds, "total": time.perf_counter() - started},
        "geometric_feature_chunk_size": FEATURE_CHUNK_SIZE,
        "horizontal_graph_chunk_size": FEATURE_CHUNK_SIZE,
        "ground_plane_methods": ground_plane_methods,
        "gpu": {"name": torch.cuda.get_device_name(), "torch_version": str(torch.__version__),
                "cuda_version": torch.version.cuda, "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved()},
        "mode": "Final colored reconstructed mesh, official unlabeled graph and model, no GT inputs",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in ("mesh", "source", "checkpoint", "output"):
        setattr(args, name, getattr(args, name).resolve())
    git = ["git", "-C", str(args.source)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if revision != SOURCE_REVISION or sha256(args.checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Expected the pinned repository and verified official ScanNet checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    report = predict(args)
    report.update(mesh=str(args.mesh), mesh_sha256=sha256(args.mesh), checkpoint=str(args.checkpoint),
                  checkpoint_sha256=CHECKPOINT_SHA256, source_revision=revision,
                  source_changes=subprocess.check_output([*git, "status", "--porcelain", "-uno"], text=True).splitlines())
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
