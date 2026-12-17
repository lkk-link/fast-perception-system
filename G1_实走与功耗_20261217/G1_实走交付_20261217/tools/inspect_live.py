"""Read-only audit of a single D435i run. Python 3.8 + NumPy, no ROS/GPU.

Usage: python3 tools/inspect_live.py assets/runs/field01 inputs/field01
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np


WIRE = {"rgb": (np.uint8, (480, 640, 3)), "depth_m": (np.float32, (480, 640)),
        "rgb_valid": (np.bool_, (480, 640)), "K": (np.float32, (3, 3)),
        "T_map_camera": (np.float32, (4, 4))}


def number(v):
    return round(float(v), 5) if np.isfinite(v) else None


def stats(values):
    a = [x for x in values if isinstance(x, (int, float)) and math.isfinite(x)]
    if not a:
        return None
    return dict(n=len(a), mean=number(np.mean(a)), median=number(np.median(a)),
                p95=number(np.percentile(a, 95)), maximum=number(max(a)))


def rate(times):
    if len(times) > 1 and all(isinstance(x, int) for x in times) and all(
            x < y for x, y in zip(times, times[1:])):
        return number((len(times) - 1) * 1e9 / (times[-1] - times[0]))
    return None


def motion(samples):
    if not samples:
        return None
    t, xyz = zip(*samples)
    p = np.asarray(xyz, dtype=float)
    d = np.linalg.norm(p - p[0], axis=1)
    xy = np.linalg.norm((p - p[0])[:, :2], axis=1)
    i = int(np.argmax(d))
    later = d[i+1:]
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return dict(samples=len(t), first_ns=t[0], last_ns=t[-1], span_s=number((t[-1]-t[0])/1e9),
                hz=rate(t), start_xyz_m=p[0].round(5).tolist(), end_xyz_m=p[-1].round(5).tolist(),
                delta_xyz_m=(p[-1]-p[0]).round(5).tolist(), span_xyz_m=np.ptp(p, axis=0).round(5).tolist(),
                path_m=number(step.sum()), max_step_m=number(step.max()) if len(step) else None,
                furthest_m=number(d[i]), furthest_xy_m=number(xy.max()), furthest_ns=t[i],
                end_from_start_m=number(d[-1]), min_after_furthest_m=number(later.min()) if later.size else None,
                beyond_3_5m=bool(d[i] > 3.5), back_within_1m_after_peak=bool(d[i] > 3.5 and np.any(later <= 1.)))


def read_frame(path):
    with np.load(str(path), allow_pickle=False) as packet:
        if len(packet.files) != 7 or set(packet.files) != set(WIRE) | {"frame_id", "timestamp_ns"}:
            raise ValueError("expected exactly seven fields")
        index = int(path.stem)
        frame_id, t = packet["frame_id"].item(), packet["timestamp_ns"].item()
        if str(frame_id) != str(index) or type(t) is not int or not 0 <= t < 2**63:
            raise ValueError("invalid frame ID or timestamp")
        digest = hashlib.sha256()
        for key in sorted(WIRE):
            a = np.ascontiguousarray(packet[key])
            dtype, shape = WIRE[key]
            if a.dtype != dtype or a.shape != shape:
                raise ValueError("wrong dtype or shape for " + key)
            if key == "depth_m" and (not np.isfinite(a).all() or a.min() < 0 or a.max() <= 0):
                raise ValueError("depth has nonfinite, negative or only zero values")
            if key == "K" and (not np.isfinite(a).all() or min(a[0, 0], a[1, 1]) <= 0 or
                    not np.allclose(a[[0, 1, 2, 2, 2], [1, 0, 0, 1, 2]], [0, 0, 0, 0, 1], atol=1e-6)):
                raise ValueError("invalid pinhole intrinsics")
            if key == "T_map_camera":
                r = a[:3, :3]
                if (not np.isfinite(a).all() or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-6)
                        or not np.allclose(r.T @ r, np.eye(3), atol=1e-4)
                        or not np.isclose(np.linalg.det(r), 1., atol=1e-4)):
                    raise ValueError("invalid rigid pose")
                position = a[:3, 3].tolist()
            # Identical to app/paced_stream.py arrays_digest.
            digest.update(key.encode() + str(a.dtype).encode() + str(a.shape).encode())
            digest.update(memoryview(a).cast("B"))
    return index, (t, digest.hexdigest(), position)


def archive(folder):
    paths = sorted(folder.glob("*.npz"), key=lambda p: (len(p.stem), p.stem))
    frames, bad = {}, []
    last = -1
    for path in paths:
        try:
            i, data = read_frame(path)
            if i in frames or data[0] <= last:
                raise ValueError("duplicate index or non-increasing timestamp")
            frames[i], last = data, data[0]
        except (OSError, EOFError, ValueError, TypeError, KeyError, zipfile.BadZipFile) as exc:
            bad.append([path.name, str(exc)[:120]])
    samples = [(t, pos) for t, _, pos in frames.values()]
    report = dict(directory=str(folder), present=folder.is_dir(), files=len(paths), valid=len(frames),
                  invalid=len(bad), errors=bad[:3], format_eligible_180=len(frames) >= 180 and not bad,
                  camera_motion=motion(samples))
    if len(samples) > 180:
        report["first_180_camera_motion"] = motion(samples[:180])
    return frames, report


def inspect(run, sensors):
    warnings = []

    def read(path, lines=False):
        data = []
        try:
            with path.open(encoding="utf-8") as f:
                if not lines:
                    obj = json.load(f)
                    if not isinstance(obj, dict):
                        raise ValueError("expected JSON object")
                    return obj
                for line in f:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected JSONL object")
                    data.append(row)
        except (OSError, ValueError) as exc:
            warnings.append(path.name + ": " + str(exc)[:120])
        return data if lines else {}

    src, gw, work, proc, reader = [read(run / name, True) for name in
        ("source.jsonl", "gateway_input.jsonl", "worker_input.jsonl", "processed.jsonl", "reader.jsonl")]
    source, gateway, result, viewed = [read(run / name) for name in
        ("source-result.json", "gateway.json", "result.json", "reader.json")]
    raw_path = sensors / "poses" / "Odometry_loc.jsonl"
    raw = read(raw_path, True)
    live, a = archive(run / "live_capture" / "input_received")
    worker, b = archive(run / "input_received")

    def ids(rows):
        return [r.get("source_index") for r in rows]

    def hz(rows, name):
        return rate([r.get(name) for r in rows])

    def stat(rows, name, factor=1):
        return stats([r[name]*factor for r in rows if isinstance(r.get(name), (int, float))])

    def linked(rows, frames, digest_key=None):
        for row in rows:
            frame = frames.get(row.get("source_index"))
            if (not frame or row.get("source_timestamp_ns") != frame[0]
                    or (digest_key and row.get(digest_key) != frame[1])):
                return False
        return bool(rows)

    matches = [i for i in worker if live.get(i) == worker[i]]
    source_ids = ids(src)
    expected = source.get("expected", result.get("frames_expected"))
    source_complete = (bool(src) and expected == len(src) and source_ids == list(range(len(src)))
                       and list(live) == source_ids and linked(src, live) and not a["invalid"])
    reported_live = bool(src) and all((r.get("source_info") or {}).get("source") ==
                                      "live_d435i_aligned" for r in src)
    gateway_agrees = (bool(gw) and ids(gw) == source_ids and all(
        s.get("payload_sha256") and s["payload_sha256"] == g.get("payload_sha256") and
        live.get(i, (None, None))[1] == g.get("arrays_sha256") for i, s, g in zip(source_ids, src, gw)))
    worker_agrees = (bool(worker) and not b["invalid"] and len(matches) == len(worker)
                     and list(worker) == ids(proc) == result.get("processed_source_indices")
                     and linked(proc, worker, "frame_arrays_sha256"))
    maps = {r.get("source_index"): r.get("map_arrays_sha256") for r in proc}
    reader_agrees = (bool(reader) and viewed.get("messages") == len(reader) and
                     all(r.get("arrays_sha256") and maps.get(r.get("source_index")) == r["arrays_sha256"]
                         for r in reader))
    positions, malformed = [], 0
    for row in raw:
        try:
            t, p = row["timestamp_ns"], np.asarray(row["p"], dtype=float)
            if (type(t) is not int or p.shape != (3,) or not np.isfinite(p).all() or
                    row.get("parent") != source.get("odom_parent", "camera_init") or
                    row.get("child") != source.get("body_frame", "body")):
                raise ValueError("invalid or other odometry frame")
            positions.append((t, p))
        except (ValueError, KeyError, TypeError):
            malformed += 1
    stamps = {t for t, _ in positions}
    brackets = 0
    for row in src:
        try:
            lo, hi = row["source_info"]["odom_bracket_ns"]
            if (lo in stamps and hi in stamps and lo <= row["source_timestamp_ns"] <= hi
                    and 0 <= hi-lo <= 200000000):
                brackets += 1
        except (TypeError, KeyError, ValueError):
            pass
    window = []
    if live:
        times = [v[0] for v in live.values()]
        window = [(t, p) for t, p in positions if times[0] <= t <= times[-1]]
    passed = {k: obj.get("passed") for k, obj in
              (("source", source), ("gateway", gateway), ("worker", result), ("reader", viewed))}
    provenance = (reported_live and source_complete and gateway_agrees and passed["source"] is True
                  and brackets == len(src) and not any(w.startswith(("source.jsonl:", "gateway_input.jsonl:"))
                                                       for w in warnings))
    a["live_suite_candidate_180"] = bool(provenance and a["format_eligible_180"])
    b["live_suite_candidate_180"] = bool(provenance and b["format_eligible_180"] and worker_agrees)
    elapsed = None
    if proc and isinstance(proc[0].get("begin_ns"), int) and isinstance(proc[-1].get("committed_ns"), int):
        elapsed = (proc[-1]["committed_ns"]-proc[0]["begin_ns"])/1e9
    return dict(
        run=str(run), passed=passed, warnings=warnings, failures=[x.name for x in run.glob("*.failure.txt")],
        counts=dict(expected=expected, source_logged=len(src), gateway_received=len(gw),
                    gateway_delivered=len(gateway.get("socket_delivered_source_indices", [])),
                    gateway_replaced=len(gateway.get("replaced_source_indices", [])),
                    worker_received=len(work), worker_replaced=len(result.get("worker_replaced", [])),
                    worker_processed=len(proc), reader_maps=len(reader), last_map_version=viewed.get("last_map_version")),
        checks=dict(source_frames_and_stamps=source_complete, reported_live_d435i=reported_live,
                    source_gateway_payload_and_array_hashes=gateway_agrees,
                    worker_received_agrees=bool(work) and ids(work) == gateway.get("socket_delivered_source_indices")
                    and linked(work, live), worker_files_matching_source=len(matches),
                    worker_files_missing_or_different=[i for i in worker if i not in matches][:10],
                    processed_worker_and_source_agree=worker_agrees, reader_map_hashes=reader_agrees,
                    snapshot=(run/"last_received_map.npz").is_file(), odom_brackets_verified=brackets),
        rates_hz=dict(source_capture=hz(src,"source_timestamp_ns"), source_publish=hz(src,"published_ns"),
                      gateway_receive=hz(gw,"callback_ns"), worker_receive=hz(work,"received_ns"),
                      worker_commit=hz(proc,"committed_ns"), reader_receive=hz(reader,"received_ns"),
                      processed_per_elapsed_s=number(len(proc)/elapsed) if elapsed and elapsed > 0 else None),
        processing=dict(first_begin_to_last_commit_s=number(elapsed) if elapsed is not None else None,
                        processed_fraction_of_source=number(len(proc)/len(src)) if src else None,
                        begin_to_commit_ms=stat(proc,"processing_ms"), irsa_ms=stat(proc,"irsa_seconds",1000),
                        mapping_ms=stat(proc,"mapping_seconds",1000), instance_ms=stat(proc,"instance_seconds",1000),
                        scheduled_to_reader_ms=stat(reader,"capture_to_read_ms"),
                        capture_to_publish_age_ms=stat(src,"age_ms"), odom_gap_ms=stat(src,"odom_gap_ms"),
                        rgb_depth_skew=source.get("pair_quality")),
        trajectory=dict(body_file=str(raw_path), camera_file="T_map_camera in each NPZ",
                        raw_rows=len(raw), discarded_rows=malformed, full_body_motion=motion(positions),
                        body_motion_in_source_window=motion(window), calibration=source.get("calibration_note")),
        source_archive=a, worker_archive=b,
        limits=["Rates are observed live throughput, not benchmark FPS. A missing final log may mean an unfinished run.",
                "Body positions are odometry estimates. Camera motion includes the supplied extrinsic. No ground truth.",
                "Path sums include jitter. Return within 1 m after exceeding 3.5 m is a descriptive heuristic.",
                "Live provenance checks logs, timestamps and arrays, not physical calibration or synchronization.",
                "A candidate still needs the official preflight. Worker files cover selected inputs only."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.run, args.inputs), ensure_ascii=False, allow_nan=False, indent=2))
