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


def snapshot(mapping, output, index, *, final=False, instances=None):
    state = mapping.state.export()
    if len(state['voxel_indices']):
        np.testing.assert_allclose(state['class_probability'].sum(1), 1, atol=2e-6, rtol=0)
    np.savez_compressed(output/f'fused_{index+1:04d}.npz', **state)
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
        mesh.save(str(output/f'frame_{index:04d}_surface.ply'))
    else: native = None
    instance_summary = None
    if instances is not None:
        exported = instances.export()
        np.savez_compressed(output/f'instances_{index+1:04d}.npz', **exported)
        if final:
            np.savez_compressed(output/'instances_final.npz', **exported)
            np.savez_compressed(output/'instances_state.npz', **instances.checkpoint())
        instance_summary = json.loads(str(exported['catalog_json'].item()))
    return {'frame': index, 'semantic_voxels': len(state['voxel_indices']),
            'blocks': len(mapping.state.block_keys), 'native_feature_snapshot': native,
            'instance_catalog': instance_summary}
