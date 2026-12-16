#!/usr/bin/env python3
"""Fixed TeamDesk evaluator for G1 online 3D semantic/instance/panoptic mapping.

Runs the pinned repository checkout against a frozen ScanNet v2 validation manifest
(stride-10 RGB-D frames from raw .sens files, official GT mesh vertices, ScanNet20
20-class semantics, 18-class instances, 20-class panoptic quality, surface geometry,
and per-frame native update+query latency).

Optional switches in deploy/g1/profile.json (for clean ablations without changing
this immutable evaluator):
  - "enabled": false           -> disable LocalRefinement completely (foreground only)
  - "local_adaptation": false  -> disable OnlineMapping local TSDF adaptation
Optional per-object confidence in OnlineInstances.objects[id]:
  - "confidence" (or "score")  -> float in (0, 1] used to rank AP; defaults to 1.0
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_ROOT = Path("/home/nebula/lky/fast-perception-system")
REFINEMENT_ASSETS = ASSETS_ROOT / "runs/scannet_accuracy_20261128"
ROLLING_LIB = ASSETS_ROOT / "runs/g1_github_verify_PUVI6I2O/libfast_perception_rolling.so"
TSV_PATH = ASSETS_ROOT / "data/scannet_v2_val_20261128/scene0217_00/scannetv2-labels.combined.tsv"
CUDA_HOME = Path("/usr/local/cuda-12.8")


def _bootstrap_if_needed() -> None:
    if os.environ.get("_TD_EVAL_BOOTSTRAPPED") == "1":
        return
    if "--no-bootstrap" in sys.argv:
        return
    env = dict(os.environ)
    env["FAST_PERCEPTION_ROOT"] = str(ASSETS_ROOT)
    env["FAST_PERCEPTION_REFINEMENT_ASSETS"] = str(REFINEMENT_ASSETS)
    env["FAST_PERCEPTION_ROLLING_LIB"] = str(ROLLING_LIB)
    env["CUDA_HOME"] = str(CUDA_HOME)
    ld_parts = [
        str(ASSETS_ROOT / "variants/unified/build/nvblox-python/nvblox"),
        str(ASSETS_ROOT / "variants/unified/build/nvblox-python/nvblox_torch/cpp"),
        str(ASSETS_ROOT / "install/lib"),
        str(ASSETS_ROOT / "install/lib/nvblox"),
        str(CUDA_HOME / "lib64"),
    ]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    # Place the evaluated checkout FIRST; never expose legacy checkout app/ dirs.
    py_parts = [
        str(REPO_ROOT / "deploy/g1/app"),
        str(REPO_ROOT / "deploy/g1/refinement"),
        str(REPO_ROOT / "app"),
        str(REPO_ROOT / "tools"),
    ]
    env["PYTHONPATH"] = ":".join(py_parts)
    env["PATH"] = f"{ASSETS_ROOT / 'env-unified/bin'}:{CUDA_HOME / 'bin'}:{env.get('PATH', '')}"
    cache = ASSETS_ROOT / "cache"
    env["XDG_CACHE_HOME"] = str(cache)
    env["HF_HOME"] = str(cache / "huggingface")
    env["HF_HUB_CACHE"] = str(cache / "huggingface/hub")
    env["HF_HUB_OFFLINE"] = "1"
    env["TORCH_HOME"] = str(cache / "torch")
    env["TORCH_EXTENSIONS_DIR"] = str(cache / "torch_extensions")
    env["CUDA_CACHE_PATH"] = str(cache / "cuda")
    env["MPLCONFIGDIR"] = str(cache / "matplotlib")
    env["OPEN3D_DATA_ROOT"] = str(cache / "open3d")
    env["TMPDIR"] = str(ASSETS_ROOT / "tmp")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["YOLO_AUTOINSTALL"] = "false"
    env["_TD_EVAL_BOOTSTRAPPED"] = "1"
    os.execve(sys.executable, [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]], env)


_bootstrap_if_needed()

import argparse
from collections import defaultdict
import csv
import gc
import hashlib
import json
import math
import shutil
import tempfile
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

for _p in (REPO_ROOT / "app", REPO_ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scannet_io import ScanNetSensReader, read_ply_vertices

NYU40_IDS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39], dtype=np.int64)
CLASS_NAMES = [
    "wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window",
    "bookshelf", "picture", "counter", "desk", "curtain", "refrigerator",
    "shower curtain", "toilet", "sink", "bathtub", "otherfurniture",
]
STUFF_CHANNELS = (0, 1)
THING_CHANNELS = tuple(range(2, 20))
UNKNOWN_CH = 20
MIN_REGION_VERTS = 100
AP_THRESHOLDS = [0.50 + 0.05 * i for i in range(10)]


def load_raw_id_to_channel(tsv_path: Path) -> np.ndarray:
    """Map raw ScanNet label id -> channel 0..19, or -1 for ignored classes."""
    nyu_to_ch = {int(n): i for i, n in enumerate(NYU40_IDS)}
    lut = np.full(65536, -1, dtype=np.int64)
    with tsv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            raw_s, nyu_s = row.get("id", ""), row.get("nyu40id", "")
            if raw_s.isdigit() and nyu_s.isdigit():
                raw_id, nyu_id = int(raw_s), int(nyu_s)
                if 0 < raw_id < len(lut):
                    lut[raw_id] = nyu_to_ch.get(nyu_id, -1)
    return lut


def load_gt_annotations(gt_txt: Path, lut: np.ndarray):
    """Return (gt_ch int64 in -1..19, gt_inst int64 where 0 = no thing instance)."""
    raw = np.loadtxt(gt_txt, dtype=np.int64)
    if raw.ndim != 1:
        raw = raw.reshape(-1)
    sem_raw = np.where(raw >= 1000, raw // 1000, raw)
    sem_raw = np.where((sem_raw >= 0) & (sem_raw < len(lut)), sem_raw, 0)
    gt_ch = lut[sem_raw]
    is_thing = (gt_ch >= 2) & (raw >= 1000)
    gt_inst = np.where(is_thing, raw, 0)
    return gt_ch, gt_inst


def atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class BenchmarkAccumulator:
    """Accumulates ScanNet20 semantic, instance (AP), panoptic (PQ), and geometry metrics."""

    def __init__(self) -> None:
        self.conf = np.zeros((20, 21), dtype=np.int64)
        self.pq_tp = np.zeros(20, dtype=np.int64)
        self.pq_fp = np.zeros(20, dtype=np.int64)
        self.pq_fn = np.zeros(20, dtype=np.int64)
        self.pq_iou = np.zeros(20, dtype=np.float64)
        # AP bookkeeping: per thing channel, list of dicts for preds and total valid GT count
        self.gt_counts = {c: 0 for c in THING_CHANNELS}
        self.preds_by_class: dict[int, list[dict]] = {c: [] for c in THING_CHANNELS}
        self.geo_acc: list[float] = []
        self.geo_comp: list[float] = []
        self.geo_f1: list[float] = []
        self.scene_rows: list[dict] = []

    def add_scene(
        self,
        scene: str,
        gt_verts: np.ndarray,
        gt_ch: np.ndarray,
        gt_inst: np.ndarray,
        pred_verts: np.ndarray,
        pred_sem_ch: np.ndarray,
        pred_inst_id: np.ndarray,
        inst_class_map: dict[int, int],
        inst_score_map: dict[int, float],
        extra: dict | None = None,
    ) -> dict:
        n_gt = len(gt_verts)
        if len(pred_verts) == 0:
            raise RuntimeError(f"Scene {scene} produced an empty surface mesh")

        # Bidirectional nearest-neighbor mapping
        pred_tree = cKDTree(pred_verts)
        d_g2p, nn_idx = pred_tree.query(gt_verts, workers=1)
        gt_tree = cKDTree(gt_verts)
        d_p2g, _ = gt_tree.query(pred_verts, workers=1)

        acc_cm = float(d_p2g.mean() * 100.0)
        comp_cm = float(d_g2p.mean() * 100.0)
        prec5 = float((d_p2g <= 0.05).mean())
        rec5 = float((d_g2p <= 0.05).mean())
        f1_5 = float(2.0 * prec5 * rec5 / (prec5 + rec5) * 100.0) if (prec5 + rec5) > 0 else 0.0
        self.geo_acc.append(acc_cm)
        self.geo_comp.append(comp_cm)
        self.geo_f1.append(f1_5)

        p_sem = pred_sem_ch[nn_idx]
        p_inst = pred_inst_id[nn_idx]
        valid_gt = gt_ch >= 0

        # 1. Semantics (20x21 confusion matrix on valid GT vertices; pred=-1 -> unknown col 20)
        p_sem_eval = np.where((p_sem >= 0) & (p_sem < 20), p_sem, UNKNOWN_CH)
        scene_conf = np.bincount(
            gt_ch[valid_gt] * 21 + p_sem_eval[valid_gt], minlength=20 * 21
        ).reshape(20, 21)
        self.conf += scene_conf

        # 2. Stuff PQ (wall=0, floor=1)
        for c in STUFF_CHANNELS:
            g_m = gt_ch == c
            p_m = (p_sem == c) & valid_gt
            g_n, p_n = int(g_m.sum()), int(p_m.sum())
            if g_n > 0 and p_n > 0:
                inter = int((g_m & p_m).sum())
                iou = inter / float(g_n + p_n - inter)
                if iou > 0.5:
                    self.pq_tp[c] += 1
                    self.pq_iou[c] += iou
                else:
                    self.pq_fp[c] += 1
                    self.pq_fn[c] += 1
            elif g_n > 0:
                self.pq_fn[c] += 1
            elif p_n >= MIN_REGION_VERTS:
                self.pq_fp[c] += 1

        # 3. Things: extract GT and Pred instances
        gt_uids, gt_inv, gt_sizes = np.unique(gt_inst, return_inverse=True, return_counts=True)
        gt_valid_info: dict[int, tuple[int, int, int]] = {}  # compact_g -> (uid, ch, size)
        gt_compact = np.zeros(n_gt, dtype=np.int64)
        next_g = 1
        for k, (uid, sz) in enumerate(zip(gt_uids.tolist(), gt_sizes.tolist())):
            if uid == 0 or sz < MIN_REGION_VERTS:
                continue
            first_pos = int(np.argmax(gt_inv == k))
            ch = int(gt_ch[first_pos])
            if ch < 2:
                continue
            gt_compact[gt_inv == k] = next_g
            gt_valid_info[next_g] = (uid, ch, sz)
            self.gt_counts[ch] += 1
            next_g += 1

        p_uids, p_inv, p_sizes = np.unique(p_inst, return_inverse=True, return_counts=True)
        p_valid_info: dict[int, tuple[int, int, int, int, float]] = {}  # compact_p -> (pid, ch, raw_sz, void_sz, score)
        p_compact = np.zeros(n_gt, dtype=np.int64)
        next_p = 1
        void_mask = ~valid_gt
        for k, (pid, sz) in enumerate(zip(p_uids.tolist(), p_sizes.tolist())):
            if pid == 0 or sz < MIN_REGION_VERTS:
                continue
            mask = p_inv == k
            ch = inst_class_map.get(pid, -1)
            if ch < 2 or ch >= 20:
                # Fallback: majority vote of predicted vertex semantic labels on this instance
                votes = p_sem[mask]
                votes = votes[(votes >= 0) & (votes < 20)]
                if len(votes) == 0:
                    continue
                ch = int(np.bincount(votes, minlength=20).argmax())
                if ch < 2:
                    continue
            void_sz = int((mask & void_mask).sum())
            score = float(inst_score_map.get(pid, 1.0))
            if not math.isfinite(score):
                score = 1.0
            p_compact[mask] = next_p
            p_valid_info[next_p] = (pid, ch, sz, void_sz, score)
            next_p += 1

        # Pairwise intersections using 1D bincount
        overlap_by_p: dict[int, list[tuple[str, float, int]]] = defaultdict(list)
        if next_p > 1 and next_g > 1:
            both = (p_compact > 0) & (gt_compact > 0)
            if both.any():
                stride = next_g
                pairs = p_compact[both] * stride + gt_compact[both]
                uniq_pairs, counts = np.unique(pairs, return_counts=True)
                for pair_code, inter in zip(uniq_pairs.tolist(), counts.tolist()):
                    cp = pair_code // stride
                    cg = pair_code % stride
                    _pid, pch, psz, _pvoid, _pscore = p_valid_info[cp]
                    guid, gch, gsz = gt_valid_info[cg]
                    if pch == gch:
                        iou = inter / float(psz + gsz - inter)
                        overlap_by_p[cp].append((f"{scene}:{guid}", iou, cg))

        # PQ matching for things (strict IoU > 0.5 guarantees 1-to-1)
        matched_g: set[int] = set()
        for cp, (pid, pch, psz, pvoid, pscore) in p_valid_info.items():
            void_ratio = pvoid / float(psz)
            overlaps = overlap_by_p.get(cp, [])
            best_iou, best_cg = 0.0, 0
            for _gk, iou, cg in overlaps:
                if iou > best_iou:
                    best_iou, best_cg = iou, cg
            if best_iou > 0.5 and best_cg not in matched_g:
                matched_g.add(best_cg)
                self.pq_tp[pch] += 1
                self.pq_iou[pch] += best_iou
            elif void_ratio <= 0.5 and (psz - pvoid) >= MIN_REGION_VERTS:
                self.pq_fp[pch] += 1

            self.preds_by_class[pch].append({
                "key": (-pscore, scene, pid),
                "void_ratio": void_ratio,
                "valid_sz": psz - pvoid,
                "matches": [(gk, iou) for gk, iou, _cg in overlaps],
            })

        for cg, (_guid, gch, _gsz) in gt_valid_info.items():
            if cg not in matched_g:
                self.pq_fn[gch] += 1

        tp_s = np.diag(scene_conf[:, :20])
        u_s = scene_conf.sum(1) + scene_conf[:, :20].sum(0) - tp_s
        miou_s = float(np.mean(tp_s[u_s > 0] / u_s[u_s > 0]) * 100.0) if (u_s > 0).any() else 0.0
        row = {
            "scene": scene,
            "semantic_miou": round(miou_s, 4),
            "geo_acc_cm": round(acc_cm, 4),
            "geo_comp_cm": round(comp_cm, 4),
            "geo_f1_5cm": round(f1_5, 4),
            "gt_instances": next_g - 1,
            "pred_instances": next_p - 1,
            "pred_vertices": int(len(pred_verts)),
        }
        if extra:
            row.update(extra)
        self.scene_rows.append(row)
        return row

    @staticmethod
    def _compute_ap(preds: list[dict], n_gt: int, thr: float) -> float:
        if n_gt == 0:
            return float("nan")
        if not preds:
            return 0.0
        matched: set[str] = set()
        tps: list[int] = []
        fps: list[int] = []
        for item in preds:
            best_gk = None
            best_iou = 0.0
            for gk, iou in item["matches"]:
                if iou >= thr and gk not in matched and iou > best_iou:
                    best_iou = iou
                    best_gk = gk
            if best_gk is not None:
                matched.add(best_gk)
                tps.append(1)
                fps.append(0)
            elif item["valid_sz"] >= MIN_REGION_VERTS and item["void_ratio"] < thr:
                tps.append(0)
                fps.append(1)
        if not tps:
            return 0.0
        tp_c = np.cumsum(tps, dtype=np.float64)
        fp_c = np.cumsum(fps, dtype=np.float64)
        rec = tp_c / float(n_gt)
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-12)
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([0.0], prec, [0.0]))
        for i in range(len(mpre) - 2, -1, -1):
            if mpre[i] < mpre[i + 1]:
                mpre[i] = mpre[i + 1]
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]) * 100.0)

    def summarize(self) -> dict:
        tp = np.diag(self.conf[:, :20]).astype(np.float64)
        sup = self.conf.sum(1).astype(np.float64)
        pred_sum = self.conf[:, :20].sum(0).astype(np.float64)
        union = sup + pred_sum - tp
        class_iou = [float(tp[c] / union[c] * 100.0) if union[c] > 0 else None for c in range(20)]
        class_acc = [float(tp[c] / sup[c] * 100.0) if sup[c] > 0 else None for c in range(20)]
        sem_miou = float(np.mean([v for v in class_iou if v is not None])) if any(v is not None for v in class_iou) else 0.0
        sem_macc = float(np.mean([v for v in class_acc if v is not None])) if any(v is not None for v in class_acc) else 0.0

        pq_vals, sq_vals, rq_vals = [], [], []
        class_pq = {}
        for c in range(20):
            denom = self.pq_tp[c] + 0.5 * self.pq_fp[c] + 0.5 * self.pq_fn[c]
            if denom <= 0:
                class_pq[CLASS_NAMES[c]] = None
                continue
            sq = float(self.pq_iou[c] / self.pq_tp[c] * 100.0) if self.pq_tp[c] > 0 else 0.0
            rq = float(self.pq_tp[c] / denom * 100.0)
            pq = sq * rq / 100.0
            class_pq[CLASS_NAMES[c]] = round(pq, 4)
            pq_vals.append((c, pq))
            sq_vals.append((c, sq))
            rq_vals.append((c, rq))
        pan_pq = float(np.mean([v for _, v in pq_vals])) if pq_vals else 0.0
        pan_sq = float(np.mean([v for _, v in sq_vals])) if sq_vals else 0.0
        pan_rq = float(np.mean([v for _, v in rq_vals])) if rq_vals else 0.0
        pq_st = float(np.mean([v for c, v in pq_vals if c in STUFF_CHANNELS])) if any(c in STUFF_CHANNELS for c, _ in pq_vals) else 0.0
        pq_th = float(np.mean([v for c, v in pq_vals if c in THING_CHANNELS])) if any(c in THING_CHANNELS for c, _ in pq_vals) else 0.0

        for c in THING_CHANNELS:
            self.preds_by_class[c].sort(key=lambda item: item["key"])
        ap_25_list, ap_50_list, ap_all_list = [], [], []
        class_ap50 = {}
        for c in THING_CHANNELS:
            n_gt = self.gt_counts[c]
            if n_gt == 0:
                class_ap50[CLASS_NAMES[c]] = None
                continue
            preds = self.preds_by_class[c]
            a25 = self._compute_ap(preds, n_gt, 0.25)
            a_range = [self._compute_ap(preds, n_gt, t) for t in AP_THRESHOLDS]
            ap_25_list.append(a25)
            ap_50_list.append(a_range[0])
            ap_all_list.append(float(np.mean(a_range)))
            class_ap50[CLASS_NAMES[c]] = round(a_range[0], 4)

        return {
            "panoptic_pq": round(pan_pq, 4),
            "panoptic_sq": round(pan_sq, 4),
            "panoptic_rq": round(pan_rq, 4),
            "pq_stuff": round(pq_st, 4),
            "pq_things": round(pq_th, 4),
            "semantic_miou": round(sem_miou, 4),
            "semantic_macc": round(sem_macc, 4),
            "instance_ap": round(float(np.mean(ap_all_list)) if ap_all_list else 0.0, 4),
            "instance_ap50": round(float(np.mean(ap_50_list)) if ap_50_list else 0.0, 4),
            "instance_ap25": round(float(np.mean(ap_25_list)) if ap_25_list else 0.0, 4),
            "geo_acc_cm": round(float(np.mean(self.geo_acc)) if self.geo_acc else 0.0, 4),
            "geo_comp_cm": round(float(np.mean(self.geo_comp)) if self.geo_comp else 0.0, 4),
            "geo_f1_5cm": round(float(np.mean(self.geo_f1)) if self.geo_f1 else 0.0, 4),
            "class_iou": {CLASS_NAMES[c]: (None if class_iou[c] is None else round(class_iou[c], 4)) for c in range(20)},
            "class_pq": class_pq,
            "class_ap50": class_ap50,
            "scenes_evaluated": len(self.scene_rows),
        }


def _extract_instance_metadata(instances, refinement) -> tuple[dict[int, int], dict[int, float]]:
    """Extract (global_id -> channel 0..19, global_id -> confidence) from OnlineInstances & overlay."""
    class_map: dict[int, int] = {}
    score_map: dict[int, float] = {}
    for gid, obj in instances.objects.items():
        if not obj.get("confirmed") or obj.get("status") == "missing":
            continue
        gid = int(gid)
        counts = obj.get("class_counts") or {}
        if counts:
            best_label_str = min(counts.keys(), key=lambda k: (-counts[k], int(k)))
            ch = int(best_label_str) - 1  # dataset_label is 1..20 -> channel 0..19
            if 0 <= ch < 20:
                class_map[gid] = ch
        if "confidence" in obj and obj["confidence"] is not None:
            score_map[gid] = float(obj["confidence"])
        elif "score" in obj and obj["score"] is not None:
            score_map[gid] = float(obj["score"])
        else:
            score_map[gid] = 1.0
    if refinement is not None and hasattr(refinement, "overlay"):
        for entry in refinement.overlay._entries.values():
            eid = int(getattr(entry, "instance_id", 0))
            if eid > 0 and eid not in class_map:
                ech = int(getattr(entry, "instance_class", 0)) - 1
                if 2 <= ech < 20:
                    class_map[eid] = ech
                score_map.setdefault(eid, 1.0)
    return class_map, score_map


def _export_final_mesh(mapping, instances, refinement, options):
    from stream_map_output import query_snapshot

    mapping.mapper.update_color_mesh(mapper_id=0)
    mesh = mapping.mapper.get_color_mesh(mapper_id=0)
    verts = mesh.vertices().cpu().numpy().astype(np.float64, copy=True)
    if len(verts) == 0:
        return verts, np.empty(0, np.int64), np.empty(0, np.int64)
    v_keys = np.floor(verts / mapping.voxel_size).astype(np.int64)
    uniq_keys, inv = np.unique(v_keys, axis=0, return_inverse=True)
    sem = np.full(len(uniq_keys), -1, dtype=np.int64)
    inst = np.zeros(len(uniq_keys), dtype=np.int64)
    use_overlay = refinement is not None and bool(getattr(refinement.overlay, "_entries", None))
    fill_unknown = bool(getattr(options, "fill_unknown_semantics", False)) if options is not None else False
    for start in range(0, len(uniq_keys), 100_000):
        chunk = uniq_keys[start : start + 100_000]
        snap = query_snapshot(mapping, instances, chunk)
        if use_overlay:
            # Apply the persistent world-grid overlay without clipping distant cells via rolling fine TSDF.
            snap = refinement.overlay.overlay_query(snap, fill_unknown=fill_unknown)
        sem[start : start + len(chunk)] = snap["semantic_label"]
        inst[start : start + len(chunk)] = snap["instance_id"]
    return verts, sem[inv], inst[inv]


def evaluate_online(manifest_path: Path, output_dir: Path, progress_path: Path | None, max_scenes: int = 0) -> dict:
    import torch
    from local_runtime import LocalRefinement
    from map_cube import DEFAULT_SIDE_CELLS, VOXEL_SIZE_M, camera_cube
    from online_instances import OnlineInstances
    from online_irsa_direct import IRSADirect
    from online_mapping import OnlineMapping
    from project_paths import online_adapter_path
    from refinement_options import add_options
    from run_sim_mapping import add_local_defaults, update
    from stream_map_output import query_snapshot

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this workstation")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["scenes"]
    if max_scenes > 0:
        entries = entries[:max_scenes]

    profile_path = REPO_ROOT / "deploy/g1/profile.json"
    raw_profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if not isinstance(raw_profile, dict):
        raise ValueError("profile.json must be a JSON object")
    profile = dict(raw_profile)
    refinement_enabled = bool(profile.pop("enabled", True))
    local_adaptation = bool(profile.pop("local_adaptation", True))
    defaults = vars(add_local_defaults(add_options))
    unknown_keys = set(profile) - set(defaults)
    if unknown_keys:
        raise ValueError(f"Unknown keys in profile.json: {sorted(unknown_keys)}")
    options = argparse.Namespace(**(defaults | profile)) if refinement_enabled else None

    lut = load_raw_id_to_channel(TSV_PATH)
    acc = BenchmarkAccumulator()
    all_frame_ms: list[float] = []
    total_ref_attempts = 0
    total_ref_commits = 0
    total_ref_failures = 0

    # IRSADirect enforces that its run directory lives under FAST_PERCEPTION_ROOT/runs.
    tmp_base = ASSETS_ROOT / "runs" / "td_scratch"
    tmp_base.mkdir(parents=True, exist_ok=True)
    worker_dir = Path(tempfile.mkdtemp(prefix="td_irsa_", dir=tmp_base))
    worker = None
    try:
        worker = IRSADirect(worker_dir, (480, 640), instances=True)
        for idx, item in enumerate(entries, 1):
            worker.rng_state = None
            worker.sequence = 0
            scene = item["scene"]
            sens_path = Path(item["sens"])
            ply_path = Path(item["gt_ply"])
            gt_txt = Path(item["gt_txt"])
            frame_ids = item["accepted_frame_ids"]
            reader = ScanNetSensReader(sens_path, workers=2)
            if reader.count != item["raw_frame_count"]:
                raise ValueError(f"{scene}: .sens frame count mismatch ({reader.count} vs {item['raw_frame_count']})")

            scene_dir = Path(tempfile.mkdtemp(prefix=f"td_{scene}_", dir=tmp_base))
            mapping = OnlineMapping(cache_adapter_path=online_adapter_path(), local_adaptation=local_adaptation)
            if mapping.voxel_size != VOXEL_SIZE_M:
                raise ValueError(f"Expected 5 cm base voxel size, got {mapping.voxel_size}")
            instances = OnlineInstances(mapping.state, measured_shape=True)
            refinement = None
            scene_ms: list[float] = []
            try:
                if refinement_enabled:
                    refinement = LocalRefinement(scene_dir, mapping.device, options)
                    refinement.start_pipeline(instances)
                torch.cuda.synchronize(mapping.device)
                seen = 0
                for source_id, frame in reader.iter_selected(frame_ids):
                    if frame is None:
                        raise ValueError(f"{scene}: accepted frame {source_id} decoded as None")
                    t0 = perf_counter()
                    update(mapping, instances, worker, frame, refinement)
                    lower, keys = camera_cube(frame.T_map_camera[:3, 3], DEFAULT_SIDE_CELLS)
                    arrays = query_snapshot(mapping, instances, keys, cube=(lower, DEFAULT_SIDE_CELLS))
                    if refinement is not None:
                        refinement.query(arrays)
                    torch.cuda.synchronize(mapping.device)
                    scene_ms.append((perf_counter() - t0) * 1000.0)
                    if refinement is not None and source_id != frame_ids[-1]:
                        refinement.submit(frame, mapping, instances)
                    seen += 1
                if seen != len(frame_ids):
                    raise ValueError(f"{scene}: expected {len(frame_ids)} frames, processed {seen}")

                pred_verts, pred_sem, pred_inst = _export_final_mesh(mapping, instances, refinement, options)
                inst_cls, inst_score = _extract_instance_metadata(instances, refinement)
                ref_att = refinement.attempts if refinement is not None else 0
                ref_rev = refinement.revision if refinement is not None else 0
                ref_fail = (
                    sum(1 for e in refinement.events if e.get("status") == "failed")
                    if refinement is not None
                    else 0
                )
            finally:
                if refinement is not None:
                    refinement.close()
                del refinement, instances, mapping
                gc.collect()
                torch.cuda.empty_cache()
                shutil.rmtree(scene_dir, ignore_errors=True)

            gt_verts = read_ply_vertices(ply_path)
            gt_ch, gt_inst = load_gt_annotations(gt_txt, lut)
            if len(gt_verts) != len(gt_ch):
                raise ValueError(f"{scene}: GT ply vertices ({len(gt_verts)}) != GT txt lines ({len(gt_ch)})")

            total_ref_attempts += ref_att
            total_ref_commits += ref_rev
            total_ref_failures += ref_fail
            all_frame_ms.extend(scene_ms)

            acc.add_scene(
                scene, gt_verts, gt_ch, gt_inst, pred_verts, pred_sem, pred_inst,
                inst_cls, inst_score,
                extra={
                    "frames": len(scene_ms),
                    "native_ms_mean": round(float(np.mean(scene_ms)), 3),
                    "native_ms_p95": round(float(np.percentile(scene_ms, 95)), 3),
                    "ref_attempts": ref_att,
                    "ref_commits": ref_rev,
                    "ref_failures": ref_fail,
                },
            )
            if progress_path is not None:
                atomic_write_json(progress_path, {
                    "scenes_done": idx,
                    "frames_done": len(all_frame_ms),
                    "avg_ms": round(float(np.mean(all_frame_ms)), 2),
                })
    finally:
        if worker is not None:
            worker.close()
        shutil.rmtree(worker_dir, ignore_errors=True)

    summary = acc.summarize()
    summary.update({
        "dataset": manifest.get("name", os.environ.get("TD_DATASET", "")),
        "stage": os.environ.get("TD_STAGE", "manual"),
        "manifest_sha256": sha256_file(manifest_path),
        "profile_sha256": sha256_file(profile_path),
        "refinement_enabled": refinement_enabled,
        "local_adaptation": local_adaptation,
        "total_frames": len(all_frame_ms),
        "native_ms": round(float(np.mean(all_frame_ms)), 4) if all_frame_ms else 0.0,
        "native_p95_ms": round(float(np.percentile(all_frame_ms, 95)), 4) if all_frame_ms else 0.0,
        "refinement_attempts": total_ref_attempts,
        "refinement_commits": total_ref_commits,
        "refinement_failures": total_ref_failures,
        "per_scene": acc.scene_rows,
    })
    return summary


def evaluate_offline_review(manifest_path: Path, review_g1_dir: Path, max_scenes: int = 0) -> dict:
    """CPU-only self-check against pre-existing archived review/g1 stage_100 outputs."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["scenes"][:max_scenes] if max_scenes > 0 else manifest["scenes"]
    lut = load_raw_id_to_channel(TSV_PATH)
    acc = BenchmarkAccumulator()
    for item in entries:
        scene = item["scene"]
        attr_path = review_g1_dir / scene / "stage_100_attributes.npz"
        with np.load(attr_path, allow_pickle=False) as z:
            pred_verts = z["vertices"].astype(np.float64, copy=False)
            pred_sem = z["semantic_label"].astype(np.int64, copy=False)
            pred_inst = z["instance_id"].astype(np.int64, copy=False)
        gt_verts = read_ply_vertices(Path(item["gt_ply"]))
        gt_ch, gt_inst = load_gt_annotations(Path(item["gt_txt"]), lut)
        acc.add_scene(scene, gt_verts, gt_ch, gt_inst, pred_verts, pred_sem, pred_inst, {}, {})
    return acc.summarize()


def main() -> None:
    parser = argparse.ArgumentParser(description="TeamDesk fixed ScanNet v2 evaluator")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-scenes", type=int, default=0)
    parser.add_argument("--offline-review-dir", type=Path)
    parser.add_argument("--no-bootstrap", action="store_true")
    args = parser.parse_args()

    manifest_path = args.manifest or Path(os.environ["TD_MANIFEST"])
    if args.offline_review_dir is not None:
        summary = evaluate_offline_review(manifest_path, args.offline_review_dir, args.max_scenes)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    output_dir = args.output or Path(os.environ["TD_OUTPUT"])
    output_dir.mkdir(parents=True, exist_ok=True)
    result_env = os.environ.get("TD_RESULT")
    progress_env = os.environ.get("TD_PROGRESS")
    summary = evaluate_online(
        manifest_path,
        output_dir,
        Path(progress_env) if progress_env else None,
        max_scenes=args.max_scenes,
    )
    atomic_write_json(output_dir / "summary.json", summary)
    metrics = {
        "panoptic_pq": summary["panoptic_pq"],
        "semantic_miou": summary["semantic_miou"],
        "instance_ap50": summary["instance_ap50"],
        "instance_ap": summary["instance_ap"],
        "instance_ap25": summary["instance_ap25"],
        "geo_f1_5cm": summary["geo_f1_5cm"],
        "native_ms": summary["native_ms"],
    }
    if result_env:
        atomic_write_json(Path(result_env), metrics)
    else:
        print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
