"""World-grid projection for color TSDF mesh predictions."""

import json

import numpy as np
import open3d as o3d


VOXEL = .05


def surface_keys(path):
    mesh = o3d.io.read_triangle_mesh(str(path))
    vertices = np.asarray(mesh.vertices)
    if not len(vertices) or not len(mesh.triangles):
        raise ValueError('Expected a triangulated prediction')
    low = np.floor(vertices.min(axis=0) / VOXEL).astype(np.int64) - 1
    high = np.ceil(vertices.max(axis=0) / VOXEL).astype(np.int64) + 1
    grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh, VOXEL, low * VOXEL, high * VOXEL)
    return np.asarray([voxel.grid_index for voxel in grid.get_voxels()], np.int64) + low


def sample_faces(points, probability, instance_ids, instance_labels, mesh):
    from predict_supercluster import read_mesh

    mesh_points, _, _, triangles = read_mesh(mesh)
    np.testing.assert_array_equal(mesh_points, points)
    face_xyz, face_probability = points[triangles], probability[triangles]
    sampled_points = [face_xyz.mean(axis=1)]
    sampled_probs = [face_probability.mean(axis=1)]
    sampled_ids, sampled_labels = [], []
    if instance_ids is not None:
        face_ids, face_labels = instance_ids[triangles], instance_labels[triangles]
        # A face that straddles instance boundaries has no single interior ID.
        stable = np.all(face_ids == face_ids[:, :1], axis=1)
        sampled_ids.append(np.where(stable, face_ids[:, 0], 0))
        sampled_labels.append(face_labels[:, 0])
    for a, b in ((0, 1), (1, 2), (2, 0)):
        sampled_points.append((face_xyz[:, a] + face_xyz[:, b]) * .5)
        sampled_probs.append((face_probability[:, a] + face_probability[:, b]) * .5)
        if instance_ids is not None:
            sampled_ids.append(np.where(face_ids[:, a] == face_ids[:, b], face_ids[:, a], 0))
            sampled_labels.append(face_labels[:, a])
    sampled_xyz = np.concatenate(sampled_points)
    keys = np.floor(points / .05).astype(np.int64)
    sampled_keys = np.floor(sampled_xyz / .05).astype(np.int64)
    dtype = np.dtype([('x', 'i8'), ('y', 'i8'), ('z', 'i8')])
    missing = ~np.isin(sampled_keys.view(dtype).ravel(), keys.view(dtype).ravel())
    if instance_ids is not None:
        instance_ids = np.concatenate((instance_ids, np.concatenate(sampled_ids)[missing]))
        instance_labels = np.concatenate((instance_labels, np.concatenate(sampled_labels)[missing]))
    return (np.concatenate((points, sampled_xyz[missing])),
            np.concatenate((probability, np.concatenate(sampled_probs)[missing])),
            instance_ids, instance_labels)


def voxelize_predictions(prediction, output, mesh=None):
    with np.load(prediction, allow_pickle=False) as bundle:
        points, probability = bundle['points_world'], bundle['class_probability']
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or probability.shape != (len(points), 20)
                or not np.isfinite(points).all() or not np.isfinite(probability).all()
                or (probability < 0).any()):
            raise ValueError('Expected aligned finite 3D points and ScanNet20 probabilities')
        np.testing.assert_allclose(probability.sum(axis=1), 1, rtol=0, atol=2e-6)
        instance_ids, instance_labels = None, None
        if 'instance_id' in bundle.files:
            instance_ids = np.asarray(bundle['instance_id'], dtype=np.int64)
            instance_labels = np.asarray(bundle['panoptic_semantic_label'], dtype=np.int64)
            if (instance_ids.shape != (len(points),) or instance_labels.shape != instance_ids.shape
                    or (instance_ids < 0).any() or (instance_labels < 0).any() or (instance_labels >= 20).any()
                    or not np.array_equal(instance_ids > 0, instance_labels >= 2)):
                raise ValueError('Invalid point-level panoptic predictions')
        if mesh is not None:
            points, probability, instance_ids, instance_labels = sample_faces(
                points, probability, instance_ids, instance_labels, mesh)
        points_keys = np.floor(points / .05).astype(np.int64)
        keys, inverse, counts = np.unique(points_keys, axis=0, return_inverse=True, return_counts=True)
        combined = np.zeros((len(keys), 20), dtype=np.float64)
        np.add.at(combined, inverse, probability)
        fused = output / 'fused_final.npz'
        np.savez_compressed(fused, voxel_indices=keys,
                            class_probability=(combined / counts[:, None]).astype(np.float32))
        if instance_ids is None:
            return fused, None
        joints, support = np.unique(np.column_stack((inverse, instance_ids)), axis=0, return_counts=True)
        order = np.lexsort((joints[:, 1], -support, joints[:, 0]))
        rows = joints[order]
        first = np.r_[True, rows[1:, 0] != rows[:-1, 0]]
        published = rows[first, 1]
        catalog = {}
        for identifier in np.unique(published[published > 0]):
            classes, frequency = np.unique(instance_labels[instance_ids == identifier], return_counts=True)
            catalog[str(identifier)] = {
                'global_id': int(identifier), 'confirmed': True, 'status': 'active',
                'class_counts': {str(c + 1): int(n) for c, n in zip(classes, frequency)},
                'count_source': 'Mesh vertices assigned to the instance',
            }
        instance = output / 'instances_final.npz'
        np.savez_compressed(instance, voxel_indices=keys, instance_id=published,
                            catalog_json=np.asarray(json.dumps(catalog)))
        return fused, instance


def query_ids(keys, instance_ids, vertices, voxel_size=.05):
    keys, instance_ids, vertices = map(np.asarray, (keys, instance_ids, vertices))
    if keys.dtype != np.int64 or keys.ndim != 2 or keys.shape[1] != 3 or instance_ids.shape != (len(keys),):
        raise ValueError('Expected int64 voxel keys and aligned instance IDs')
    if not np.issubdtype(instance_ids.dtype, np.integer) or (instance_ids < 0).any(): raise ValueError('Invalid instance IDs')
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all(): raise ValueError('Invalid query vertices')
    lookup = {tuple(k): int(i) for k, i in zip(keys, instance_ids)}
    if len(lookup) != len(keys): raise ValueError('Duplicate voxel keys in instance map')
    query = np.floor(vertices/voxel_size).astype(np.int64)
    ids = np.fromiter((lookup.get(tuple(k), 0) for k in query), np.int64, count=len(query))
    return ids, query
