"""Refine one bounded mesh snapshot with the frozen high-accuracy models."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from refinement_config import CODE, ROOT, model_options, save, sha
from refinement_projection import query_ids, surface_keys, voxelize_predictions


def crop_mesh(source, destination, lower, upper, halo_cells, point_cap, cluster_at_cap=False):
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(source))
    # Crop in world coordinates and keep triangles entirely inside the halo.
    low = (lower - halo_cells) * .05
    high = (upper + halo_cells) * .05
    cropped = mesh.crop(o3d.geometry.AxisAlignedBoundingBox(low, high))
    original_vertices = len(cropped.vertices)
    if cluster_at_cap and original_vertices > point_cap:
        # Cluster fine-mesh vertices only for inference. The fine TSDF continues
        # to determine occupied cells and validate publication at full resolution.
        voxel_size = .025 * max(1.2, np.sqrt(original_vertices / point_cap))
        reduced = cropped
        while len(reduced.vertices) > point_cap and voxel_size <= .2:
            reduced = cropped.simplify_vertex_clustering(voxel_size,
                                                          o3d.geometry.SimplificationContraction.Average)
            voxel_size *= 1.25
        cropped = reduced
    vertices = len(cropped.vertices)
    if not cropped.has_vertex_colors() or not cropped.has_triangles() or not 3 <= vertices <= point_cap:
        raise ValueError(f'Local mesh has {vertices} vertices or lacks usable colored faces; cap={point_cap}')
    if not o3d.io.write_triangle_mesh(str(destination), cropped):
        raise OSError(f'Could not save cropped mesh: {destination}')
    return vertices, len(cropped.triangles), original_vertices


def predict(method, mesh, output, timeout):
    python, weights, options, prediction_file, dependencies = model_options(method, ROOT / 'env-unified/bin/python')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1') | dependencies
    model = output / method
    command = [str(item) for item in [python, '-B', '-u', CODE / f'predict_{method}.py',
               '--mesh', mesh, '--checkpoint', weights, '--output', model, *options]]
    start = time.perf_counter()
    with (output / f'{method}.log').open('x') as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)
    report = json.loads((model / 'result.json').read_text())
    if report['mesh_sha256'] != sha(mesh):
        raise ValueError(f'{method} prediction used a different snapshot')
    return model / prediction_file, time.perf_counter() - start


def prepare_online_comparison(semantic, tracks, output):
    from refinement_instances import agreement, class_grid, load_npz, with_observation_support

    online, _ = with_observation_support(load_npz(tracks))
    online_path = output / 'qualified_tracks.npz'
    np.savez_compressed(online_path, **online)
    semantics = class_grid(semantic)
    thing = sum(label >= 3 for label in semantics.values())
    return online, online_path, semantics, agreement(online_path, semantics, thing)


def supercluster_skip_reason(online_proxy):
    thing = online_proxy['ptv3_confident_thing']
    if thing == 0:
        return 'no_ptv3_confident_thing_voxels'
    if online_proxy['class_correct'] == online_proxy['candidate_labeled'] == thing:
        return 'perfect_online_agreement'
    return None


def choose_instances(semantic, supercluster, tracks, output, *, online_comparison=None):
    from refinement_instances import ONLINE, SUPER, agreement, load_npz, split_instances

    if tracks is None:
        return supercluster, {'chosen': SUPER, 'split_parents': []}
    if online_comparison is None:
        online_comparison = prepare_online_comparison(semantic, tracks, output)
    online, online_path, semantics, online_proxy = online_comparison
    proxy = {ONLINE: online_proxy, SUPER: agreement(supercluster, semantics, online_proxy['ptv3_confident_thing'])}
    if proxy[ONLINE]['voxel_f1'] >= proxy[SUPER]['voxel_f1']:
        return online_path, {'chosen': ONLINE, 'proxy': proxy, 'split_parents': []}
    split, parents = split_instances(load_npz(supercluster), online)
    selected = output / 'split_instances.npz'
    np.savez_compressed(selected, **split)
    return selected, {'chosen': SUPER, 'proxy': proxy, 'split_parents': parents}


def refine(source, output, lower, upper, tracks=None, *, halo_cells=8, point_cap=45_000,
           timeout=15., semantics_only=False, models=None, cluster_at_cap=False, skip_unneeded_sc=False,
           mesh_surface_ready=None):
    """Keep inference context at the edge and return keys in world coordinates."""
    start = time.perf_counter()
    output.mkdir()
    mesh = output / 'local.ply'
    vertices, faces, original_vertices = crop_mesh(source, mesh, lower, upper, halo_cells, point_cap, cluster_at_cap)
    surface = None
    if mesh_surface_ready is not None:
        surface = surface_keys(mesh)
        mesh_surface_ready(surface)
    run = predict if models is None else models.predict
    semantic_model, semantic_seconds = run('ptv3', mesh, output, timeout)
    semantic_path, _ = voxelize_predictions(semantic_model, output, mesh)
    with np.load(semantic_path, allow_pickle=False) as data:
        keys, probabilities = data['voxel_indices'], data['class_probability']
    ids = np.zeros(len(keys), dtype=np.int64)
    catalog = np.asarray('{}')
    instance_seconds = None
    decision = {'chosen': 'none'}
    if not semantics_only:
        online_comparison = (prepare_online_comparison(semantic_path, tracks, output)
                             if skip_unneeded_sc and tracks is not None else None)
        skip_reason = supercluster_skip_reason(online_comparison[3]) if online_comparison is not None else None
        if skip_reason is not None:
            from refinement_instances import ONLINE

            _, selected, _, online_proxy = online_comparison
            instance_seconds = None
            decision = {'chosen': ONLINE, 'proxy': {ONLINE: online_proxy}, 'split_parents': [],
                        'supercluster_skipped': skip_reason}
        else:
            try:
                panoptic_model, instance_seconds = run('supercluster', mesh, output, timeout)
            except RuntimeError as error:
                if not re.fullmatch(r'supercluster: Input NAG only has 1 node at level=\d+\. '
                                    r'Cannot compute radius-based horizontal graph\.', str(error)):
                    raise
                selected = None
                decision = {'chosen': 'ptv3_without_instances', 'instance_fallback': str(error)}
            else:
                projection = output / 'panoptic'
                projection.mkdir()
                _, sc_path = voxelize_predictions(panoptic_model, projection, mesh)
                selected, decision = choose_instances(semantic_path, sc_path, tracks, output,
                                                      online_comparison=online_comparison)
        if selected is not None:
            with np.load(selected, allow_pickle=False) as data:
                centers = (keys.astype(np.float64) + .5) * .05
                ids, derived = query_ids(data['voxel_indices'], data['instance_id'], centers)
                np.testing.assert_array_equal(derived, keys)
                catalog = data['catalog_json'].copy()
    path = output / 'proposal.npz'
    np.savez_compressed(path, voxel_indices=keys, semantic_probability=probabilities,
                        semantic_known=np.ones(len(keys), dtype=bool), instance_id=ids,
                        catalog_json=catalog, fine_surface_keys=surface if surface is not None else surface_keys(mesh))
    record = {'vertices': vertices, 'faces': faces, 'vertices_before_cap': original_vertices,
              'mesh_sha256': sha(mesh), 'proposal_sha256': sha(path),
              'ptv3_seconds': semantic_seconds, 'supercluster_seconds': instance_seconds,
              'wall_seconds': time.perf_counter() - start, 'decision': decision}
    save(output / 'result.json', record)
    return path, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--lower', type=int, nargs=3, required=True)
    parser.add_argument('--upper', type=int, nargs=3, required=True)
    parser.add_argument('--tracks', type=Path)
    parser.add_argument('--halo-cells', type=int, default=8)
    parser.add_argument('--point-cap', type=int, default=45_000)
    parser.add_argument('--cluster-mesh-at-cap', action='store_true')
    parser.add_argument('--timeout', type=float, default=15.)
    parser.add_argument('--semantics-only', action='store_true')
    args = parser.parse_args()
    lower, upper = np.array(args.lower), np.array(args.upper)
    if (lower >= upper).any() or args.halo_cells < 0 or args.point_cap < 3 or args.timeout <= 0:
        parser.error('Require increasing voxel bounds and positive inference limits')
    _, result = refine(args.source.resolve(), args.output.resolve(), lower, upper, args.tracks,
                       halo_cells=args.halo_cells, point_cap=args.point_cap,
                       timeout=args.timeout, semantics_only=args.semantics_only,
                       cluster_at_cap=args.cluster_mesh_at_cap)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
