"""Independent NumPy audit of recorded local TSDF evidence and geometry-gated votes.

Reads saved outputs and raw ScanNet depth/poses; never imports the producer or Torch.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import struct
import sys
import traceback
import zlib

import numpy as np

from project_paths import ROOT


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(4*1024**2), b''): value.update(part)
    return value.hexdigest()


def triples(value):
    array = np.asarray(value)
    if array.dtype != np.int64 or array.ndim != 2 or array.shape[1] != 3:
        raise ValueError('Expected int64 Nx3 voxel keys')
    result = [tuple(int(v) for v in row) for row in array]
    if len(set(result)) != len(result): raise ValueError('Duplicate voxel key in one audited key group')
    return result


def read_npz(path):
    with np.load(path, allow_pickle=False) as data: return {key: data[key] for key in data.files}


def exact_read(stream, length):
    value = stream.read(length)
    if len(value) != length: raise EOFError('Truncated raw ScanNet record')
    return value


def unpack(stream, fmt):
    return struct.unpack('<'+fmt, exact_read(stream, struct.calcsize('<'+fmt)))


def raw_frames(path, count):
    """Independent minimal .sens v4 reader: JPEG bytes skipped, depth decoded with zlib."""
    with Path(path).open('rb') as stream:
        assert unpack(stream, 'I')[0] == 4
        name_length = unpack(stream, 'Q')[0]
        assert name_length <= 4096
        exact_read(stream, name_length)
        matrices = [np.asarray(unpack(stream, '16f'), np.float32).reshape(4, 4) for _ in range(4)]
        assert unpack(stream, 'ii') == (2, 1)
        cw, ch, width, height = unpack(stream, 'IIII')
        depth_shift = unpack(stream, 'f')[0]
        assert min(cw, ch, width, height) > 0 and max(cw, ch, width, height) <= 8192
        assert np.isfinite(depth_shift) and depth_shift > 0 and unpack(stream, 'Q')[0] >= count
        K = matrices[2][:3, :3].copy(); K[:2, 2] += .5
        for index in range(count):
            pose = np.asarray(unpack(stream, '16f'), np.float32).reshape(4, 4)
            tc, td, color_size, depth_size = unpack(stream, 'QQQQ')
            assert color_size <= 64*1024**2 and depth_size <= width*height*4
            exact_read(stream, color_size)
            raw = np.frombuffer(zlib.decompress(exact_read(stream, depth_size)), '<u2')
            assert raw.size == width*height and np.isfinite(pose).all()
            depth = raw.astype(np.float32).reshape(height, width)/np.float32(depth_shift)
            yield dict(index=index, pose=pose, K=K, depth=depth, tc=tc, td=td,
                       timestamp_ns=index*10**9//30, end_offset=stream.tell())


def input_sha(arrays):
    digest, offset = hashlib.sha256(), 0
    for key in ['rgb', 'depth_m', 'rgb_valid', 'K', 'T_map_camera']:
        value = np.ascontiguousarray(arrays[key])
        padding = (-offset) % 64
        digest.update(bytes(padding)); digest.update(value.tobytes())
        offset += padding+value.nbytes
    digest.update(bytes((-offset) % 64))
    return digest.hexdigest()


def replay_counts(previous, keys, continuity):
    return {key: previous.get(key, 0)+1 if continuity else 1 for key in keys}


def physical_evidence(audit, raw, report, config):
    """Recompute signed distance, sensor margin and depth-neighborhood reliability."""
    keys = audit['evidence_voxel_indices']
    if not len(keys): return {'max_signed_error_m': 0., 'max_margin_error_m': 0.}
    size = np.float32(config['voxel_size'])
    centers = (keys.astype(np.float32)+np.float32(.5))*size
    pose, K, depth = raw['pose'], raw['K'], raw['depth']
    camera = (centers-pose[:3, 3]) @ pose[:3, :3]
    uv = camera[:, :2]/np.maximum(camera[:, 2:], np.float32(1e-6))*K.diagonal()[:2]+K[:2, 2]
    xy = np.floor(uv).astype(np.int64)
    h, w = depth.shape
    assert ((camera[:, 2] > 0) & (xy[:, 0] >= 1) & (xy[:, 0] < w-1) & (xy[:, 1] >= 1) & (xy[:, 1] < h-1)).all()
    x, y = xy.T
    z = depth[y, x]
    signed = z-camera[:, 2]
    neighbors = np.stack([depth[y+dy, x+dx] for dy in [-1, 0, 1] for dx in [-1, 0, 1]])
    policy = report['policy_config']
    assert (np.isfinite(neighbors) & (neighbors > 0) & (neighbors <= policy['max_depth_m'])).all()
    assert ((neighbors.max(0)-neighbors.min(0)) <= policy['edge_tolerance_m']+2e-6).all()
    margin = (math.sqrt(3)*config['voxel_size']/2+policy['depth_error_base_m']+
        policy['depth_error_scale']*z.astype(np.float64)**2+report['pose_error_m']+report['angular_error_rad']*z)
    np.testing.assert_allclose(audit['evidence_raw_signed_distance'], signed, rtol=0, atol=1e-5)
    np.testing.assert_allclose(audit['evidence_error_margin_m'], margin, rtol=0, atol=1e-6)
    return {'max_signed_error_m': float(np.abs(audit['evidence_raw_signed_distance']-signed).max(initial=0)),
            'max_margin_error_m': float(np.abs(audit['evidence_error_margin_m']-margin).max(initial=0))}


def verify(run, output):
    result_file = run/'result.json'
    report = json.loads(result_file.read_text())
    command = json.loads((run/'command.json').read_text())
    assert report['passed'] and command['exit_code'] == 0
    assert report['audit_enabled'] and report['local_adaptation_enabled'] and report['instance_fusion_enabled']
    assert report['worker_shutdown'] == {'exit_code': 0, 'forced_termination': False}
    assert report['instance_shape_source'] == 'reliable_current_depth'
    config = report['local_adaptation_config']
    assert config['confirm_frames'] == 3 and config['min_old_weight'] == 2. and config['min_discrepancy_m'] == .12
    assert 0 <= config['weight_cap'] < config['min_old_weight'] and config['max_gap_s'] > 0
    assert config['voxel_size'] > 0
    recorded_hashes = report['output_hashes']
    for relative, expected in recorded_hashes.items():
        name = PurePosixPath(relative)
        assert not name.is_absolute() and '..' not in name.parts
        path = (run/relative).resolve()
        assert path.is_relative_to(run) and sha(path) == expected, relative
    for name, expected in report['source_hashes'].items():
        assert sha(run/'runtime_sources'/name) == expected, name
    for record in report['model_files'].values():
        if isinstance(record, dict) and 'path' in record: assert sha(Path(record['path'])) == record['sha256']
    source = Path(report['input']['path'])
    source = source if source.is_absolute() else ROOT/source
    assert source.resolve().is_relative_to(ROOT/'data') and sha(source) == report['input_sha256']
    frames = json.loads((run/'frames.json').read_text())
    timing = [json.loads(line) for line in (run/'timing.jsonl').read_text().splitlines() if line.strip()]
    count = int(report['frames'])
    assert len(frames) == len(timing) == count and count > 0
    expected_names = {f'frame_{i:06d}.npz' for i in range(count)}
    for folder in ['adaptation_audit', 'audit', 'instance_audit']:
        assert {p.name for p in (run/folder).glob('*.npz')} == expected_names, folder
        assert all(f'{folder}/{name}' in recorded_hashes for name in expected_names)
    previous, previous_raw, rows = {}, None, []
    total_candidates = total_confirmed = total_changed = total_votes = saved_bindings = 0
    max_signed = max_margin = 0.
    for raw, frame, row in zip(raw_frames(source, count), frames, timing):
        index, timestamp, pose = raw['index'], raw['timestamp_ns'], raw['pose']
        assert frame['index'] == index and str(row['frame_id']) == str(index)
        assert frame['timestamp_ns'] == row['timestamp_ns'] == timestamp
        assert frame['raw_color_timestamp_us'] == raw['tc'] and frame['raw_depth_timestamp_us'] == raw['td']
        assert frame['end_offset'] == raw['end_offset']
        np.testing.assert_array_equal(np.asarray(frame['camera_to_world']), pose)
        binding = row['input_binding_sha256']
        assert len(binding) == 64 and all(c in '0123456789abcdef' for c in binding)
        filename = f'frame_{index:06d}.npz'
        predicted = run/'predictions'/filename
        if predicted.exists():
            saved = read_npz(predicted)
            assert str(saved['frame_id'].item()) == str(index) and int(saved['timestamp_ns']) == timestamp
            np.testing.assert_array_equal(saved['depth_m'], raw['depth'])
            np.testing.assert_array_equal(saved['K'], raw['K'])
            np.testing.assert_array_equal(saved['T_map_camera'], pose)
            assert input_sha(saved) == binding
            saved_bindings += 1
        audit = read_npz(run/'adaptation_audit'/filename)
        evidence_keys, changed_keys = triples(audit['evidence_voxel_indices']), triples(audit['voxel_indices'])
        for field in ['counts', 'old_distance', 'old_weight', 'raw_signed_distance', 'error_margin_m']:
            value = audit['evidence_'+field]
            assert value.shape == (len(evidence_keys),) and np.isfinite(value).all(), field
        assert audit['evidence_counts'].dtype == np.int64
        for field in ['old_distance', 'old_weight', 'new_weight']:
            value = audit[field]
            assert value.shape == (len(changed_keys),) and np.isfinite(value).all(), field
        old_d, old_w, signed, margin = (audit['evidence_'+name] for name in
            ['old_distance', 'old_weight', 'raw_signed_distance', 'error_margin_m'])
        assert (old_w >= config['min_old_weight']).all(), 'Unknown/weak old voxel accepted'
        assert (old_d > margin).all()
        assert (np.abs(signed) <= np.float32(math.sqrt(3)*config['voxel_size'])).all()
        assert (np.abs(old_d-signed) > np.maximum(2*margin, np.float32(config['min_discrepancy_m']))).all()
        continuity = previous_raw is not None and 0 < timestamp-previous_raw['timestamp_ns'] <= config['max_gap_s']*1e9
        if continuity:
            continuity = bool(np.linalg.norm(pose[:3, 3]-previous_raw['pose'][:3, 3]) <= .2 and
                np.linalg.norm(pose[:3, :3]-previous_raw['pose'][:3, :3]) <= .2)
        counts = replay_counts(previous, evidence_keys, continuity)
        np.testing.assert_array_equal(audit['evidence_counts'], [counts[key] for key in evidence_keys])
        confirmed = {key for key in evidence_keys if counts[key] >= config['confirm_frames']}
        assert set(changed_keys) <= confirmed, 'Unconfirmed voxel was changed'
        assert set(changed_keys) == confirmed, 'Confirmed established voxel omitted from actual weight cap'
        positions = {key: i for i, key in enumerate(evidence_keys)}
        selected = np.asarray([positions[key] for key in changed_keys], np.int64)
        np.testing.assert_array_equal(audit['old_distance'], old_d[selected])
        np.testing.assert_array_equal(audit['old_weight'], old_w[selected])
        assert (audit['old_weight'] > audit['new_weight']).all()
        np.testing.assert_array_equal(audit['new_weight'], np.full(len(changed_keys), config['weight_cap'], np.float32))
        stats = row['adaptation']
        assert stats['config'] == config
        assert stats['candidate_voxels'] == len(evidence_keys) and stats['confirmed_voxels'] == len(confirmed)
        assert stats['relaxed_voxels'] == len(changed_keys)
        physical = physical_evidence(audit, raw, report, config)
        max_signed = max(max_signed, physical['max_signed_error_m']); max_margin = max(max_margin, physical['max_margin_error_m'])
        geometry = read_npz(run/'audit'/filename)
        instance = read_npz(run/'instance_audit'/filename)
        accepted = triples(geometry['voxel_indices'])
        assert set(triples(instance['voxel_indices'])) == set(accepted)
        assigned = triples(instance['instance_assigned_voxel_indices'])
        assert set(assigned) <= set(accepted), 'Measured instance shape bypassed safe geometry projection'
        assert row['accepted_voxels'] == len(accepted) and row['instances']['updated_voxels'] == len(assigned)
        assert len(instance['instance_assigned_global_ids']) == len(assigned)
        assert (instance['instance_assigned_global_ids'] > 0).all()
        total_candidates += len(evidence_keys); total_confirmed += len(confirmed)
        total_changed += len(changed_keys); total_votes += len(assigned)
        rows.append(dict(frame=index, continuity=continuity, evidence=len(evidence_keys),
                         confirmed=len(confirmed), changed=len(changed_keys), instance_votes=len(assigned)))
        previous, previous_raw = counts, raw
    assert len(rows) == count
    summary = dict(passed=True, run=str(run), frames=count, verified_output_files=len(recorded_hashes),
        actual_raw_depth_and_pose_frames=count, saved_rgbd_input_bindings_recomputed=saved_bindings,
        total_evidence_records=total_candidates, total_confirmed_records=total_confirmed,
        total_actually_relaxed_voxels=total_changed, geometry_gated_instance_votes=total_votes,
        max_signed_depth_recalculation_error_m=max_signed, max_margin_recalculation_error_m=max_margin,
        adaptation_config=config, producer_result_sha256=sha(result_file), verifier_sha256=sha(__file__),
        scope='Independent CPU audit of logged evidence, exact consecutive world-key counts, local weight writes and safe projection membership. Raw depth/pose independently decoded for every frame; saved RGBD input hashes independently recomputed. No native pre-update TSDF full snapshot: does not prove completeness of all qualifying candidate voxels or real identity accuracy.')
    (output/'frames.json').write_text(json.dumps(rows, indent=2)+'\n')
    (output/'result.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


def check():
    a, b = (-1, 2, -3), (0, 0, 0)
    assert replay_counts({}, [a, b], False) == {a: 1, b: 1}
    assert replay_counts({a: 2, b: 5}, [a], True) == {a: 3}
    assert replay_counts({a: 2}, [a], False) == {a: 1}
    assert replay_counts({a: 2}, [b], True) == {b: 1}
    triples(np.empty((0, 3), np.int64))
    try: triples(np.array([a, a], np.int64))
    except ValueError: pass
    else: raise AssertionError('Duplicate key was not rejected')
    arrays = dict(rgb=np.zeros((2, 3, 3), np.uint8), depth_m=np.ones((2, 3), np.float32),
        rgb_valid=np.ones((2, 3), bool), K=np.eye(3, dtype=np.float32), T_map_camera=np.eye(4, dtype=np.float32))
    expected = input_sha(arrays)
    arrays['K'][0, 0] = 2
    assert input_sha(arrays) != expected


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(); check()
    if args.check: print('LOCAL_TSDF_INDEPENDENT_AUDIT_CHECK_OK'); raise SystemExit()
    if args.run is None or args.output is None: parser.error('--run and new --output directory required')
    run, output = args.run.resolve(), args.output.resolve()
    if not run.is_relative_to(ROOT/'runs') or not output.is_relative_to(ROOT): parser.error('Use the personal workstation project')
    output.mkdir()
    shutil.copy2(__file__, output/Path(__file__).name)
    command = dict(argv=sys.argv, started_utc=datetime.now(timezone.utc).isoformat())
    try: verify(run, output); command['exit_code'] = 0
    except BaseException:
        command['exit_code'] = 1; (output/'error.txt').write_text(traceback.format_exc()); raise
    finally:
        command['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (output/'command.json').write_text(json.dumps(command, indent=2)+'\n')
