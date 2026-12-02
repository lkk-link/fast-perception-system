"""Save and verify the G1 mapping session's native outputs."""
import json
from pathlib import Path
import sqlite3

import numpy as np


def check_database(path, layer):
    with sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True) as database:
        if database.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise RuntimeError('Invalid native map snapshot: ' + str(path))
        table = {'occupancy': 'occupancy_layer_data', 'tsdf': 'tsdf_layer_data'}[layer]
        if database.execute('SELECT COUNT(*) FROM ' + table).fetchone()[0] <= 0:
            raise RuntimeError('Empty native layer: ' + layer)


def save_mesh_attributes(mesh_path, vertices, mapping, instances, local_map, refinement_revision):
    from stream_map_output import query_snapshot

    vertex_keys = np.floor(vertices / mapping.voxel_size).astype(np.int64)
    keys, vertex_rows = np.unique(vertex_keys, axis=0, return_inverse=True)

    # Reuse the exact last published labels where available, including accepted refinements.
    # Compare complete voxel keys without making a Python object for each map cell.
    key_record = np.dtype((np.void, keys.dtype.itemsize * keys.shape[1]))
    local_keys = np.ascontiguousarray(local_map['voxel_indices'])
    _, mesh_rows, local_rows = np.intersect1d(
        keys.view(key_record).ravel(), local_keys.view(key_record).ravel(),
        assume_unique=True, return_indices=True,
    )
    labels = np.full(len(keys), -1, dtype=np.int64)
    instance_ids = np.zeros(len(keys), dtype=np.int64)
    labels[mesh_rows] = local_map['semantic_label'][local_rows]
    instance_ids[mesh_rows] = local_map['instance_id'][local_rows]

    needs_native = np.ones(len(keys), dtype=bool)
    needs_native[mesh_rows] = False
    native_rows = np.flatnonzero(needs_native)
    for start in range(0, len(native_rows), 100_000):
        rows = native_rows[start:start + 100_000]
        native = query_snapshot(mapping, instances, keys[rows])
        labels[rows] = native['semantic_label']
        instance_ids[rows] = native['instance_id']

    attributes = mesh_path.with_name(mesh_path.stem + '_attributes.npz')
    np.savez_compressed(
        attributes, vertices=vertices, voxel_indices=vertex_keys,
        semantic_label=labels[vertex_rows], instance_id=instance_ids[vertex_rows],
        mesh_filename=np.asarray(mesh_path.name), refinement_revision=np.int64(refinement_revision),
    )
    return attributes.name


def snapshot(mapping, output, index, *, final=False, instances=None,
             local_map=None, refinement_revision=0):
    state = mapping.state.export()
    if len(state['voxel_indices']):
        np.testing.assert_allclose(state['class_probability'].sum(1), 1, atol=2e-6, rtol=0)
    np.savez_compressed(output/f'fused_{index+1:04d}.npz', **state)
    mesh_attributes = None
    if final:
        np.savez_compressed(output/'fused_final.npz', **state)
        np.savez_compressed(output/'online_state.npz', **mapping.state.checkpoint())
        # Native snapshot stores class means + presence; FP32 sums/W remain in online_state.npz.
        native = mapping.state.write_native_layer(mapping.mapper.feature_layer_view(0))
        mapping.mapper.save_map(str(output/'tsdf.blox'), mapper_id=0)
        mapping.mapper.save_map(str(output/'occupancy.blox'), mapper_id=1)
        check_database(output/'tsdf.blox', 'tsdf'); check_database(output/'occupancy.blox', 'occupancy')
        mapping.mapper.update_color_mesh(mapper_id=0)
        mesh = mapping.mapper.get_color_mesh(mapper_id=0)
        mesh_path = output/f'frame_{index:04d}_surface.ply'
        mesh.save(str(mesh_path))
        if local_map is not None:
            # ColorMesh.save passes these vertices to Open3D in their original order.
            vertices = mesh.vertices().cpu().numpy().astype(np.float64, copy=False)
            mesh_attributes = save_mesh_attributes(
                mesh_path, vertices, mapping, instances, local_map, refinement_revision,
            )
    else: native = None
    instance_summary = None
    if instances is not None:
        exported = instances.export()
        np.savez_compressed(output/f'instances_{index+1:04d}.npz', **exported)
        if final:
            np.savez_compressed(output/'instances_final.npz', **exported)
            np.savez_compressed(output/'instances_state.npz', **instances.checkpoint())
        instance_summary = json.loads(str(exported['catalog_json'].item()))
    summary = {'frame': index, 'semantic_voxels': len(state['voxel_indices']),
            'blocks': len(mapping.state.block_keys), 'native_feature_snapshot': native,
            'instance_catalog': instance_summary}
    if mesh_attributes is not None:
        summary['mesh_attributes'] = mesh_attributes
    return summary
