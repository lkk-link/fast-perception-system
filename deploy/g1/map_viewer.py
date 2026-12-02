"""Serve the latest released map query on this machine."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Thread
from urllib.parse import urlsplit
from zipfile import BadZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
DISPLAY_LIMIT = 20_000
DISPLAY_ARRAYS = ('voxel_indices', 'occupancy_state', 'semantic_label', 'instance_id')
MAP_ARRAYS = {
    'voxel_indices': (np.int64, (3,)),
    'occupancy_state': (np.uint8, ()),
    'occupancy_log_odds': (np.float32, ()),
    'occupancy_allocated': (np.bool_, ()),
    'geometry_known': (np.bool_, ()),
    'semantic_probability': (np.float32, (20,)),
    'semantic_weight': (np.float32, ()),
    'semantic_known': (np.bool_, ()),
    'semantic_label': (np.int64, ()),
    'instance_id': (np.int64, ()),
}


def validate_labels_and_geometry(arrays, *, ordered_cube=False):
    keys = arrays['voxel_indices']
    if not ordered_cube and len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError('Duplicate map voxel indices')
    known = arrays['semantic_known']
    labels = arrays['semantic_label']
    probabilities = arrays['semantic_probability']
    if np.any(labels[~known] != -1) or not np.array_equal(labels[known], probabilities[known].argmax(1)):
        raise ValueError('Semantic labels disagree with the known probabilities')
    if (probabilities < 0).any() or (arrays['semantic_weight'] < 0).any():
        raise ValueError('Negative semantic evidence')
    if (arrays['instance_id'] < 0).any():
        raise ValueError('Invalid instance ID')
    odds = arrays['occupancy_log_odds']
    state = arrays['occupancy_state']
    if (not np.isfinite(odds).all()
            or not np.array_equal(state, np.where(odds > 0, 2, np.where(odds < 0, 1, 0)))
            or not np.array_equal(state != 0, arrays['geometry_known'])
            or np.any((state != 0) & ~arrays['occupancy_allocated'])):
        raise ValueError('Occupancy state disagrees with geometry evidence')


class LatestMap:
    """Only the ROS executor or offline startup writes the immutable packet."""

    def __init__(self):
        self.packet = None

    def publish(self, source_index, map_version, refinement_revision, arrays, *, offline=False, ordered_cube=False):
        if (type(source_index) is not int or source_index < 0
                or type(map_version) is not int or map_version < 0
                or (refinement_revision is not None and
                    (type(refinement_revision) is not int or refinement_revision < 0))):
            raise ValueError('Invalid map identity')
        previous = self.packet
        if previous is not None and (source_index <= previous[0] or map_version <= previous[1]):
            raise ValueError('Out-of-order map')
        validate_labels_and_geometry(arrays, ordered_cube=ordered_cube)
        rows = slice(None)
        total = len(arrays['voxel_indices'])
        if total > DISPLAY_LIMIT:
            visible = np.flatnonzero((arrays['occupancy_state'] == 2) | arrays['semantic_known']
                                     | (arrays['instance_id'] > 0))
            if not len(visible):
                visible = np.flatnonzero(arrays['geometry_known'])
            rows = visible[::max(1, (len(visible) + DISPLAY_LIMIT - 1) // DISPLAY_LIMIT)]
        data = dict(source_index=source_index, map_version=map_version,
                    refinement_revision=refinement_revision, voxel_size_m=.05, total_voxels=total,
                    **{key: arrays[key][rows].tolist() for key in DISPLAY_ARRAYS})
        if offline:
            data['offline'] = True
        body = json.dumps(data, separators=(',', ':'), allow_nan=False).encode('utf-8')
        self.packet = source_index, map_version, body


def load_snapshot(path, latest):
    with np.load(path, allow_pickle=False) as saved:
        required = MAP_ARRAYS.keys() | {'frame_id', 'map_version'}
        if not required <= set(saved.files):
            raise ValueError('Expected a last_received_map.npz snapshot')
        arrays = {key: saved[key] for key in MAP_ARRAYS}
        size = len(arrays['voxel_indices'])
        for key, (dtype, dimensions) in MAP_ARRAYS.items():
            if arrays[key].dtype != dtype or arrays[key].shape != (size, *dimensions):
                raise ValueError('Invalid snapshot array ' + key)
        known = arrays['semantic_known']
        probability = arrays['semantic_probability']
        weight = arrays['semantic_weight']
        if (not np.isfinite(probability).all() or not np.isfinite(weight).all()
                or probability[~known].any() or weight[~known].any()
                or not np.allclose(probability[known].sum(1), 1, rtol=0, atol=2e-6)):
            raise ValueError('Invalid snapshot semantic evidence')
        metadata = {'frame_id', 'map_version', 'refinement_revision'} & set(saved.files)
        if any(saved[key].ndim != 0 for key in metadata):
            raise ValueError('Invalid snapshot scalar metadata')
        source_index = saved['frame_id'].item()
        if isinstance(source_index, str) and source_index.isascii() and source_index.isdecimal():
            source_index = int(source_index)
        revision = saved['refinement_revision'].item() if 'refinement_revision' in saved.files else None
        latest.publish(source_index, saved['map_version'].item(), revision, arrays, offline=True)


def handler_for(latest, page):
    class MapHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/api/map':
                snapshot = latest.packet
                if snapshot is None:
                    self.send_response(204)
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    return
                body, content_type = snapshot[2], 'application/json; charset=utf-8'
            elif path in ('/', '/viewer.html'):
                body, content_type = page, 'text/html; charset=utf-8'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return MapHandler


def live_receiver(latest, decode, map_fields, log_warning):
    def receive(message):
        try:
            meta, arrays = decode(bytes(message.data))
            if meta.get('kind') == 'finish':
                return
            map_fields(meta, arrays)
            latest.publish(meta['source_index'], meta['map_version'], meta.get('refinement_revision'), arrays,
                           ordered_cube='cube_side_cells' in meta)
        except (ValueError, TypeError, AssertionError, OverflowError, RecursionError) as error:
            log_warning(f'Ignoring invalid map: {error}')

    return receive


def serve_live(server, latest, run):
    sys.path[:0] = [str(HERE / 'app'), str(HERE.parents[1] / 'app')]
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from ros2_nodes import QOS, map_fields, topics
    from functools import partial
    from ros2_wire import MAX_MAP_PACKET, decode
    from std_msgs.msg import UInt8MultiArray

    rclpy.init(args=[])
    node = None
    worker = None
    try:
        node = rclpy.create_node('fast_perception_map_viewer')
        topic = topics(run)[1]
        receive = live_receiver(latest, partial(decode, max_packet=MAX_MAP_PACKET), map_fields,
                                node.get_logger().warning)
        node.create_subscription(UInt8MultiArray, topic, receive, QOS)
        print(f'Subscribed to {topic}', flush=True)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if worker is not None and worker.ident is not None:
            server.shutdown()
            worker.join()
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--run', type=Path, help='Run directory identifying the released live ROS map topic')
    inputs.add_argument('--snapshot', type=Path, help='Saved last_received_map.npz')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')

    if args.run is not None and not args.run.is_dir():
        parser.error('--run must be the directory printed by the mapping launcher')

    latest = LatestMap()
    if args.snapshot is not None:
        try:
            load_snapshot(args.snapshot, latest)
        except (OSError, ValueError, TypeError, BadZipFile, EOFError) as error:
            parser.error(str(error))
    page = (HERE / 'viewer.html').read_bytes()
    with ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(latest, page)) as server:
        print(f'Map viewer at http://127.0.0.1:{args.port}/', flush=True)
        if args.run is None:
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        else:
            serve_live(server, latest, args.run)


if __name__ == '__main__':
    main()
