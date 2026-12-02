"""Verify the fresh FAST-LIO, RGB-D, and subscriber receipts from a deployment replay."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def arrays_digest(values):
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        data = np.ascontiguousarray(value)
        digest.update(name.encode() + str(data.dtype).encode() + str(data.shape).encode())
        digest.update(memoryview(data).cast('B'))
    return digest.hexdigest()


def verify(raw, calibration, result, require_refinement):
    run = Path((result / 'mapping-directory.txt').read_text().strip())
    lio = read(result / 'fastlio-result.json')
    assert lio['rgbd_depth_encoding'] == '16UC1_millimetres'
    assert lio['lidar_point_step_bytes'] == 22
    assert lio['lidar_topic'] == '/utlidar/cloud_livox_mid360'
    assert lio['imu_topic'] == '/utlidar/imu_livox_mid360'
    source = read(run / 'source-result.json')
    worker = read(run / 'result.json')
    reader = read(run / 'reader.json')
    sent = records(run / 'source.jsonl')
    received = records(run / 'reader.jsonl')
    with np.load(raw / 'rgbd_ros.npz', allow_pickle=False) as archive:
        rgb, depth, stamps, intrinsics = (archive[key] for key in ('rgb', 'depth_m', 'camera_stamp_ns', 'K_ros'))
    with np.load(result / 'fastlio_poses.npz', allow_pickle=False) as archive:
        times, xyz, quaternions = (archive[key] for key in ('stamp_ns', 'xyz', 'quat'))
    frames = len(stamps)
    np.testing.assert_array_equal([row['source_timestamp_ns'] for row in sent], stamps)
    assert lio['pass'] and lio['frames'] == [['camera_init', 'body']] and len(times) == lio['odometry_count']
    assert source['passed'] and source['sent'] == lio['camera_frames_sent'] == frames and not source['drops']
    assert worker['passed'] and reader['passed'] and reader['last_source_index'] == frames - 1
    indices = [row['source_index'] for row in received]
    assert indices == worker['processed_source_indices'] == sorted(set(indices))
    assert indices == list(range(frames)) and reader['messages'] == len(received)
    for row in received:
        assert row['source_timestamp_ns'] == stamps[row['source_index']]
    assert np.all(np.diff(times) > 0) and times[0] < stamps[0] and times[-1] > stamps[-1]

    extrinsic = np.asarray(read(calibration))
    seconds = (times - times[0]) * 1e-9
    capture_seconds = (stamps - times[0]) * 1e-9
    slerp = Slerp(seconds, Rotation.from_quat(quaternions))
    expected = np.repeat(np.eye(4)[None], frames, axis=0)
    expected[:, :3, :3] = slerp(capture_seconds).as_matrix()
    expected[:, :3, 3] = np.column_stack([np.interp(capture_seconds, seconds, col) for col in xyz.T])
    expected @= extrinsic
    maximum_error = 0.
    maximum_depth_quantisation_m = 0.
    for ordinal in indices:
        before = np.searchsorted(times, stamps[ordinal], side='right') - 1
        after = np.searchsorted(times, stamps[ordinal], side='left')
        assert sent[ordinal]['source_info']['odom_bracket_ns'] == [times[before], times[after]]
        with np.load(run / 'input_received' / f'{ordinal:06d}.npz', allow_pickle=False) as packet:
            assert packet['timestamp_ns'].item() == stamps[ordinal]
            np.testing.assert_array_equal(packet['rgb'], rgb[ordinal])
            d = depth[ordinal]
            rounded = np.rint(d.astype(np.float64) * 1000)
            assert np.isfinite(rounded).all() and np.all((rounded >= 0) & (rounded <= 65535))
            expected_depth = rounded.astype(np.float32) / np.float32(1000)
            np.testing.assert_array_equal(packet['depth_m'], expected_depth)
            maximum_depth_quantisation_m = max(maximum_depth_quantisation_m,
                                               float(np.max(np.abs(expected_depth - d))))
            k = intrinsics.copy() if intrinsics.ndim == 2 else intrinsics[ordinal].copy()
            k[:2, 2] += .5
            np.testing.assert_allclose(packet['K'], k, atol=1e-5, rtol=0)
            maximum_error = max(maximum_error, np.max(np.abs(expected[ordinal] - packet['T_map_camera'])))
    assert maximum_error < 4e-6, maximum_error
    with np.load(run / 'last_received_map.npz', allow_pickle=False) as last:
        assert last['frame_id'].item() == str(frames - 1)
        assert last['source_timestamp_ns'].item() == stamps[-1]
        metadata = {'frame_id', 'source_timestamp_ns', 'map_version',
                    'cube_lower', 'cube_side_cells', 'voxel_size_m', 'refinement_revision'}
        payload = {name: last[name] for name in last.files if name not in metadata}
        assert arrays_digest(payload) == received[-1]['arrays_sha256']
    events = read(run / 'local_refinement_events.json')
    commits = [event for event in events if event.get('mesh_occupancy_candidate_voxels')]
    for event in commits:
        assert int(event['mesh_occupancy_committed_at_frame']) in indices
    if require_refinement:
        assert commits and received[-1]['refinement_revision'] > 0
    return {'run': str(run), 'raw_lidar_scans': lio['scans_sent'], 'raw_imu_samples': lio['imu_samples_sent'],
            'rgbd_depth_encoding': lio['rgbd_depth_encoding'],
            'depth_max_quantisation_m': maximum_depth_quantisation_m,
            'fresh_fastlio_poses': len(times), 'assembled_rgbd_frames': frames, 'map_messages': len(received),
            'last_source_index': received[-1]['source_index'], 'pose_matrix_max_abs_error': float(maximum_error),
            'first_refined_map_index': next((row['source_index'] for row in received if row['refinement_revision']), None),
            'last_refinement_revision': received[-1]['refinement_revision'],
            'mesh_updates_seen': len(commits), 'final_map_sha256': received[-1]['arrays_sha256'],
            'sha256': {name: hashlib.sha256((run / name).read_bytes()).hexdigest()
                       for name in ('source-result.json', 'result.json', 'reader.json', 'local_refinement_events.json',
                                    'last_received_map.npz')}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('raw_dir', 'calibration', 'result_dir'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--require-refinement', action='store_true')
    args = parser.parse_args()
    print(json.dumps(verify(args.raw_dir, args.calibration, args.result_dir, args.require_refinement), indent=2))
