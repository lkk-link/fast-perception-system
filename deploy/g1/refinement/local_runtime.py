"""One in-flight local refinement plus owner-thread publication for RGB-D mapping."""

from concurrent.futures import Future, ThreadPoolExecutor
import gc
import json
import math
import os
import select
import shutil
import subprocess
import time

import numpy as np
import torch
from nvblox_torch.mapper import Mapper, QueryType
from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType as Type

from irsa_frame import IRSAOptions
from local_overlay import LocalOverlay
from map_cube import VOXEL_SIZE_M
from mc_amr import ResolutionSchedule
from refinement_config import CODE, ROLLING_LIBRARY, ROOT, model_options, sha
OCCUPANCY_FIELDS = ('occupancy_state', 'occupancy_log_odds', 'occupancy_allocated', 'geometry_known')


class ResidentModels:
    def __init__(self, output, sc_chunk=None, cache_sc_config=False, ptv3_cpu_threads=None):
        self.output, self.processes, self.load_seconds = output, {}, {}
        self.method_files = {}
        self.sc_chunk = sc_chunk
        self.cache_sc_config = cache_sc_config
        self.ptv3_cpu_threads = ptv3_cpu_threads

    @staticmethod
    def receive(process, timeout):
        if not select.select([process.stdout], [], [], timeout)[0]:
            raise TimeoutError(f'Model reply timed out for process {process.pid}')
        line = process.stdout.readline()
        if not line:
            raise RuntimeError(f'Model server stopped with code {process.poll()}')
        return json.loads(line)

    def start(self, method):
        python, weights, flags, filename, deps = model_options(method, ROOT / 'env-unified/bin/python')
        path = CODE / f'resident_{method}.py'
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1') | deps
        env['PYTHONPATH'] = os.pathsep.join(filter(None, [env.get('PYTHONPATH'), str(CODE)]))
        if method == 'ptv3':
            flags += ['--predictor-dir', CODE]
            if self.ptv3_cpu_threads is not None:
                flags += ['--device', 'cpu', '--precision', 'fp32']
                n = str(self.ptv3_cpu_threads)
                env.update(OMP_NUM_THREADS=n, MKL_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n,
                           CUDA_VISIBLE_DEVICES='')
        else:
            if self.sc_chunk is not None:
                flags += ['--feature-chunk', self.sc_chunk]
            if self.cache_sc_config:
                flags += ['--cache-config']
        command = list(map(str, [python, '-B', '-u', path, '--checkpoint', weights, *flags]))
        with (self.output / f'resident_{method}.log').open('a') as log:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=log, text=True, env=env)
        self.processes[method] = process
        self.method_files[method] = filename
        try:
            ready = self.receive(process, 60.)
            if not (ready.get('ready') or ready.get('kind') == 'ready'):
                raise RuntimeError(f'{method} worker is not ready: {ready}')
            self.load_seconds[method] = ready.get('load_seconds', ready.get('resident_model_load_seconds'))
        except Exception:
            self.stop(method)
            raise

    def predict(self, method, mesh, output, timeout):
        if method not in self.processes:
            self.start(method)
        process = self.processes[method]
        target = output / method
        start = time.perf_counter()
        try:
            process.stdin.write(json.dumps({'mesh': str(mesh), 'output': str(target)}) + '\n')
            process.stdin.flush()
            result = self.receive(process, timeout)
            if not result.get('ok'):
                raise RuntimeError(f'{method}: {result.get("error")}')
            with (target / 'result.json').open() as stream:
                report = json.load(stream)
            if report['mesh_sha256'] != sha(mesh):
                raise ValueError('Resident prediction does not match the submitted mesh')
            return target / self.method_files[method], time.perf_counter() - start
        except (BrokenPipeError, TimeoutError, json.JSONDecodeError):
            self.stop(method)
            raise

    def stop(self, method):
        process = self.processes.pop(method)
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            process.wait(timeout=1.)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdout.close()

    def close(self):
        for method in list(self.processes):
            self.stop(method)


class SharedNativeInputs:
    """Scope one prepared native RGB-D tuple to the owner thread's current frame."""

    def __init__(self, frame):
        self.frame = frame
        self.inputs = None

    def __getattr__(self, name):
        return getattr(self.frame, name)

    def nvblox_inputs(self):
        if self.inputs is None:
            self.inputs = self.frame.nvblox_inputs()
        return self.inputs


class FineGeometry:
    def __init__(self, keep_radius, device, voxel_size):
        torch.ops.load_library(str(ROLLING_LIBRARY))
        self.mapper = Mapper([.025], [Type.TSDF])
        self.device, self.keep_radius = device, keep_radius
        self.previous_center = None
        self.frames = self.cleared_blocks = 0
        self.voxel_size = voxel_size
        axis_offsets = torch.tensor([.25, .75], dtype=torch.float32, device=device) * voxel_size
        self.offsets = torch.cartesian_prod(axis_offsets, axis_offsets, axis_offsets)

    @torch.no_grad()
    def update(self, frame):
        inputs = frame.nvblox_inputs()
        torch.cuda.current_stream(self.device).synchronize()
        own_mapper = self.mapper.get_c_mapper()
        torch.ops.fast_perception_online.clear_depth_view_cache(own_mapper, 0)
        self.mapper.add_depth_frame(inputs['depth'], inputs['pose'], inputs['sensor'], mapper_id=0)
        self.mapper.add_color_frame(inputs['rgb'], inputs['pose'], inputs['sensor'], inputs['color_mask'], mapper_id=0)
        self.frames += 1
        center = frame.T_map_camera[:3, 3]
        if (self.previous_center is None or self.frames % 15 == 0 or
                np.linalg.norm(center - self.previous_center) >= .25):
            self.cleared_blocks += torch.ops.fast_perception_rolling.clear_outside_radius(
                own_mapper, 0, *map(float, center), self.keep_radius)
            self.previous_center = center.copy()
        torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def surface(self, keys, margin_m=0., *, retention_margin_m=None):
        if not len(keys):
            empty = np.empty(0, bool), np.empty(0, bool)
            return empty if retention_margin_m is None else (*empty, np.empty(0, bool))
        pos = torch.tensor(np.asarray(keys) * self.voxel_size, dtype=torch.float32, device=self.device)
        samples = (pos[:, None] + self.offsets[None]).reshape(-1, 3).contiguous()
        result = self.mapper.query_layer(QueryType.TSDF, samples, mapper_id=0).reshape(-1, 8, 2)
        known = result[..., 1] > 0
        distance = result[..., 0]
        crosses = ((known & (distance >= 0)).any(1) & (known & (distance < 0)).any(1))
        if retention_margin_m is not None:
            absolute = distance.abs()
            retained = crosses | (known & (absolute <= retention_margin_m)).any(1)
            if margin_m > 0:
                crosses |= (known & (absolute <= margin_m)).any(1)
            return tuple(torch.stack((crosses, known.all(1), retained)).cpu().numpy())
        if margin_m > 0:
            crosses |= (known & (distance.abs() <= margin_m)).any(1)
        return crosses.cpu().numpy(), known.all(1).cpu().numpy()

    def snapshot(self, path=None):
        self.mapper.update_color_mesh(mapper_id=0)
        mesh = self.mapper.get_color_mesh(mapper_id=0)
        if path is None:
            # Copy the reused native serializer buffers before the owner advances.
            return mesh.to_open3d()
        mesh.save(str(path))


def refine_captured_mesh(mesh_path, captured_mesh, *args, **kwargs):
    from open3d import io
    from refine_local_mesh import refine

    started = time.monotonic_ns()
    if not io.write_triangle_mesh(str(mesh_path), captured_mesh):
        raise OSError(f'Could not save captured mesh: {mesh_path}')
    save_ms = (time.monotonic_ns()-started)/1e6
    path, details = refine(mesh_path, *args, **kwargs)
    return path, {**details, 'background_snapshot_save_ms': save_ms}


def with_fine_geometry(arrays, crosses, complete):
    state = arrays['occupancy_state']
    promote = crosses & (state == 0)
    # A fully sampled cell away from the fine surface is unknown unless free was observed.
    suppress = complete & ~crosses & (state == 2)
    if not (promote.any() or suppress.any()):
        return arrays
    output = arrays.copy()
    for field in OCCUPANCY_FIELDS:
        output[field] = arrays[field].copy()
    output['occupancy_state'][promote], output['occupancy_state'][suppress] = 2, 0
    output['occupancy_log_odds'][promote], output['occupancy_log_odds'][suppress] = 1, 0
    output['geometry_known'][promote], output['geometry_known'][suppress] = True, False
    output['occupancy_allocated'][promote] = True
    return output


def catalog_classes(catalog):
    return {int(i): min(record['class_counts'],
                        key=lambda label: (-record['class_counts'][label], int(label)))
            for i, record in catalog.items() if record.get('class_counts') and record.get('confirmed')
            and record.get('status') != 'missing'}


def read_patch_proposal(path):
    with np.load(path, allow_pickle=False) as data:
        raw = {name: data[name] for name in ('voxel_indices', 'instance_id', 'semantic_probability', 'semantic_known')}
        catalog = json.loads(data['catalog_json'].item())
    return raw, {key: int(value) for key, value in catalog_classes(catalog).items()}


def refine_with_prepared_proposal(operation, *args, **kwargs):
    path, details = operation(*args, **kwargs)
    started = time.monotonic_ns()
    proposal = read_patch_proposal(path)
    return proposal, {**details, 'background_proposal_read_ms': (time.monotonic_ns()-started)/1e6}


def remove_patch_directory(directory):
    started = time.monotonic_ns()
    shutil.rmtree(directory)
    return (time.monotonic_ns()-started)/1e6


def local_tracks(mapping, instances, lower, upper, path, *, compact_catalog=False):
    from stream_map_output import query_snapshot

    blocks = np.asarray(mapping.state.block_keys, dtype=np.int64).reshape(-1, 3)
    nearby = ((blocks * 8 < upper) & ((blocks + 1) * 8 > lower)).all(1)
    if not nearby.any():
        return None
    keys, slots, exists = mapping.state.keys_for_blocks(blocks[nearby])
    valid = exists & instances.candidate_ids[slots.clamp_min(0)].any(1)
    if not valid.any():
        return None
    arrays = query_snapshot(mapping, instances, keys[valid])
    indices, ids = arrays['voxel_indices'], arrays['instance_id']
    selected = (ids > 0) & ((indices >= lower) & (indices < upper)).all(1)
    if not selected.any():
        return None
    if compact_catalog:
        from select_local_tracks import track_catalog

        catalog = track_catalog(instances, ids[selected], compact=True)
    else:
        catalog = {int(i): instances.objects[int(i)] for i in np.unique(ids[selected])}
    np.savez_compressed(path, voxel_indices=indices[selected], instance_id=ids[selected],
                        catalog_json=np.asarray(json.dumps(catalog, sort_keys=True)))
    return path


class LocalRefinement:
    """The foreground owns native geometry and commits only completed current jobs."""
    def __init__(self, output, device, options):
        self.output, self.options, self.device = output, options, device
        background_refinement = getattr(options, 'background_refinement', True)
        fine_geometry = getattr(options, 'fine_geometry', True)
        if not isinstance(fine_geometry, bool):
            raise ValueError('fine_geometry must be a boolean')
        if background_refinement and not fine_geometry:
            raise ValueError('background_refinement requires fine_geometry for mesh snapshots')
        self.occupancy_retention_margin_m = getattr(options, 'occupancy_retention_margin_m', None)
        margin = self.occupancy_retention_margin_m
        if margin is not None and (not options.refine_occupancy or isinstance(margin, bool)
                                   or not isinstance(margin, (int, float))
                                   or not 0 <= options.surface_margin_m < margin <= .05):
            raise ValueError('Occupancy retention requires occupancy refinement and a margin above the surface margin, at most 0.05 m')
        self.voxel_size = VOXEL_SIZE_M
        max_half_cells = math.floor(1.5 / self.voxel_size)
        self.half_cells = min(round(options.radius_m / self.voxel_size), max_half_cells)
        self.halo_cells = round(options.halo_m / self.voxel_size)
        if options.radius_m > 1.5 or self.half_cells < 1 or self.halo_cells < 0:
            raise ValueError('Require a core half-width at most 1.5 m and a nonnegative halo')
        if options.keep_radius_m <= math.sqrt(3) * (self.half_cells + self.halo_cells) * self.voxel_size + .3:
            raise ValueError('Keep radius must contain the core, halo and camera motion margin')
        if options.interval_seconds <= 0 or options.max_patch_age <= 0 or options.point_cap < 3:
            raise ValueError('Expected positive refinement limits')
        # Retain the baseline TF32 setting for the remaining FP32 matmuls.
        self.irsa_options = IRSAOptions(
            fp16_irsa=getattr(options, 'fp16_irsa', True),
            prune_irsa_aux=getattr(options, 'prune_irsa_aux', True),
            vectorize_irsa_panoptic=getattr(options, 'vectorize_irsa_panoptic', True))
        self.resolution = ResolutionSchedule(options.resolution_policy, options.low_res, options.fixed_interval)
        if (options.tf32_irsa or self.irsa_options.fp16_irsa) and options.bf16_irsa_encoder:
            raise ValueError('IRSA BF16 encoder requires disabling FP16 and TF32')
        if options.bf16_irsa_encoder and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError('Encoder BF16 requires native hardware support')
        if (background_refinement and options.ptv3_cpu_threads is not None and
                (not options.resident or options.ptv3_cpu_threads < 1)):
            raise ValueError('PTv3 CPU option needs a resident worker and a positive thread count')
        if options.correct_weak_semantics and not options.fill_unknown_semantics:
            raise ValueError('Weak-label correction extends fill-only publication')
        self.fine = FineGeometry(options.keep_radius_m, device, self.voxel_size) if fine_geometry else None
        self.overlay = LocalOverlay(max_age_ns=round(options.max_patch_age * 1e9),
                                    overwrite_conflicting_ids=options.overwrite_ids,
                                    correct_weak_semantics=options.correct_weak_semantics,
                                    extend_stable_matches=getattr(options, 'extend_stable_matches', False),
                                    require_neighbor_semantic_support=getattr(options, 'require_neighbor_semantic_support', False))
        self.overlay.set_context(str(output), 0)
        self.models = (ResidentModels(output, options.sc_feature_chunk, options.cache_sc_config, options.ptv3_cpu_threads)
                       if background_refinement and options.resident else None)
        if options.recycle_native_features:
            library = ROOT / 'native_feature_pool_adapter/libfast_perception_feature_pool.so'
            torch.ops.load_library(str(library))
        if self.models is not None:
            try:
                for method in ('ptv3',) if options.semantics_only else ('ptv3', 'supercluster'):
                    self.models.start(method)
            except Exception:
                self.models.close()
                raise
        self.pool = ThreadPoolExecutor(max_workers=1) if background_refinement else None
        self.jobs = output / 'local_jobs'
        if self.pool is not None:
            self.jobs.mkdir()
        self.pending = None
        self.events = []
        self.last_start = 0
        self.last_instance_start = 0
        self.revision = 0
        self.attempts = 0
        self.recycled_feature_blocks = 0
        self.native_feature_inputs_installed = False
        self.original_irsa_encoder = None
        self.frozen_startup_objects = 0
        self.prior_frozen_objects = 0
        self.archive_jobs = options.archive_jobs
        self.background_proposal_io = getattr(options, 'background_proposal_io', False)
        self.patch_cleanup = None
        self.mesh_occupancy_completion = fine_geometry and getattr(options, 'mesh_occupancy_completion', False)
        self.pending_mesh_surface = None
        self.mesh_surface_report = {}

    def prepare_frame(self, frame):
        return SharedNativeInputs(frame) if self.options.reuse_native_inputs else frame

    def start_pipeline(self, instances):
        if self.options.batch_instance_evidence:
            from batched_instance_evidence import install

            install(instances)
        if self.options.freeze_startup_gc:
            # Keep normal collection for objects created while frames arrive.
            # First discard any unreachable cycles created during model startup.
            self.prior_frozen_objects = gc.get_freeze_count()
            gc.collect()
            gc.freeze()
            self.frozen_startup_objects = gc.get_freeze_count() - self.prior_frozen_objects

    def predict_frame(self, worker, frame, *, inference_shape=None):
        worker.model.configure_inference(self.irsa_options)
        if self.options.device_irsa_output and 'semantic_output_transfer' not in worker.metadata:
            from irsa_device_handoff import install

            install(worker)
        if self.options.bf16_irsa_encoder and self.original_irsa_encoder is None:
            from torch.utils._pytree import tree_map_only

            encoder = worker.model.model.encoder
            original = encoder.forward

            def bf16_encoder(*args, **kwargs):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    outputs = original(*args, **kwargs)
                return tree_map_only(torch.Tensor, lambda t: t.float() if t.is_floating_point() else t, outputs)

            encoder.forward = bf16_encoder
            self.original_irsa_encoder = encoder, original
        request = {} if inference_shape is None else dict(inference_shape=inference_shape)
        if not self.options.tf32_irsa:
            return worker.predict(frame, **request)
        before = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision('high')
            return worker.predict(frame, **request)
        finally:
            torch.set_float32_matmul_precision(before)

    def before_mapping(self, mapping):
        if (self.options.ordered_feature_mask or self.options.reuse_feature_image) and not self.native_feature_inputs_installed:
            from native_feature_inputs import install

            install(mapping, reuse_image=self.options.reuse_feature_image)
            self.native_feature_inputs_installed = True
        if self.options.recycle_native_features:
            self.recycled_feature_blocks += torch.ops.fast_perception_feature_pool.recycle_feature_blocks(
                mapping.mapper.get_c_mapper(), 0)

    def bounds(self, frame):
        center = np.floor(frame.T_map_camera[:3, 3].astype(np.float64) / self.voxel_size).astype(np.int64)
        return center - self.half_cells, center + self.half_cells

    def query(self, arrays, *, compare_semantics=False, mesh_control=None):
        original = arrays
        retained = None
        if self.fine is not None and self.options.refine_occupancy:
            keys, margin = arrays['voxel_indices'], self.options.surface_margin_m
            if self.occupancy_retention_margin_m is None:
                arrays = with_fine_geometry(arrays, *self.fine.surface(keys, margin))
            else:
                crosses, complete, retained = self.fine.surface(keys, margin,
                                                               retention_margin_m=self.occupancy_retention_margin_m)
                arrays = with_fine_geometry(arrays, crosses, complete)
                retained &= (original['occupancy_state'] == 2) & (arrays['occupancy_state'] == 0)
        if compare_semantics:
            conservative = self.overlay.overlay_query(arrays, fill_unknown=self.options.fill_unknown_semantics,
                                                       allow_correction=False)
        corrected = self.overlay.overlay_query(arrays, fill_unknown=self.options.fill_unknown_semantics)
        if retained is not None and retained.any():
            # Both overlay branches share the copied geometry from with_fine_geometry.
            # Restore only after drawing their labels from the original surface policy.
            for field in OCCUPANCY_FIELDS:
                arrays[field][retained] = original[field][retained]
        if mesh_control is not None:
            mesh_control.update({field: corrected[field] for field in OCCUPANCY_FIELDS})
        if self.mesh_occupancy_completion:
            candidates = (original['occupancy_state'] != 1) & (arrays['occupancy_state'] == 0)
            promoted = self.overlay.mesh_occupancy_rows(arrays['voxel_indices'], candidates, time.monotonic_ns())
            if promoted is not None and promoted.any():
                corrected = with_fine_geometry(corrected, promoted, np.zeros_like(promoted))
                if compare_semantics:
                    conservative = {**conservative, **{field: corrected[field] for field in OCCUPANCY_FIELDS}}
        return (corrected, conservative) if compare_semantics else corrected

    def advance(self, frame, mapping, instances, projection, stages=None):
        # Without the fine TSDF there are no mesh jobs or overlay entries to maintain.
        if self.fine is None:
            if stages is not None:
                stages.update(fine_integration_ms=0., invalidation_ms=0., patch_publication_ms=0.)
            return

        from stream_map_output import query_snapshot

        start = time.monotonic_ns()
        self.fine.update(frame)
        integrated = time.monotonic_ns()
        for name in ('cleared_voxel_indices', 'reset_voxel_indices'):
            events = projection[name]
            if len(events):
                self.overlay.invalidate(events.detach().cpu().numpy())
        now = time.monotonic_ns()
        lower, upper = self.bounds(frame)
        patch_done = self.pending is not None and self.pending[0].done()
        if self.pending_mesh_surface is not None and self.pending_mesh_surface.done():
            _, ticket, _ = self.pending
            cells = self.overlay.publish_mesh_surface(ticket, self.pending_mesh_surface.result(), now)
            self.pending_mesh_surface = None
            self.mesh_surface_report = {'mesh_occupancy_candidate_voxels': cells,
                                        'mesh_occupancy_committed_at_frame': frame.frame_id}
        if patch_done:
            future, ticket, directory = self.pending
            self.pending = None
            try:
                payload, details = future.result()
                raw, proposed_classes = payload if self.background_proposal_io else read_patch_proposal(payload)
                keys = raw['voxel_indices']
                in_view = ((keys >= lower) & (keys < upper)).all(1)
                proposal = {key: value[in_view] for key, value in raw.items()}
                keys = proposal['voxel_indices']
                if len(keys):
                    live = query_snapshot(mapping, instances, keys)
                    crosses, complete = self.fine.surface(keys, self.options.semantic_surface_margin_m)
                    if self.options.refine_occupancy:
                        if self.options.surface_margin_m == self.options.semantic_surface_margin_m:
                            live = with_fine_geometry(live, crosses, complete)
                        else:
                            live = with_fine_geometry(live, *self.fine.surface(keys, self.options.surface_margin_m))
                    live = {**live, 'fine_surface': crosses}
                    verdict = self.overlay.apply(ticket, proposal, live, now_ns=now,
                                                 proposed_classes=proposed_classes,
                                                 live_classes={key: int(value) for key, value in catalog_classes(instances.objects).items()})
                else:
                    verdict = {'status': 'outside_current_window'}
                if verdict['status'] == 'committed':
                    self.revision += 1
                details = {**details, **verdict}
            except Exception as error:
                details = {'status': 'failed', 'error': f'{type(error).__name__}: {error}'}
            details.update(self.mesh_surface_report)
            self.mesh_surface_report = {}
            self.pending_mesh_surface = None
            details.update(snapshot_frame=directory.name, committed_at_frame=frame.frame_id, revision=self.revision)
            self.events.append(details)
            # Normal streaming retains the overlay and telemetry; keep no old PLY or prediction files.
            if not self.archive_jobs and details['status'] != 'failed':
                if self.background_proposal_io:
                    self.patch_cleanup = self.pool.submit(remove_patch_directory, directory), details
                else:
                    shutil.rmtree(directory)
        if stages is not None:
            stages.update(fine_integration_ms=(integrated-start)/1e6, invalidation_ms=(now-integrated)/1e6,
                          patch_publication_ms=(time.monotonic_ns()-now)/1e6)

    def _finish_patch_cleanup(self, *, wait=False):
        if self.patch_cleanup is None:
            return True
        future, details = self.patch_cleanup
        if not wait and not future.done():
            return False
        self.patch_cleanup = None
        try:
            details['background_proposal_cleanup_ms'] = future.result()
        except OSError as error:
            details['background_proposal_cleanup_error'] = str(error)
        return True

    def submit(self, frame, mapping, instances, stages=None):
        """Capture the next snapshot after sending the current map packet."""
        if self.pool is None:
            return
        # Keep at most one cleanup outstanding and avoid taking a new snapshot while it blocks the worker.
        if self.patch_cleanup is not None and not self._finish_patch_cleanup():
            return
        now = time.monotonic_ns()
        if (self.pending is None and self.fine.frames >= self.options.warm_frames and
                now - self.last_start >= self.options.interval_seconds * 1e9):
            lower, upper = self.bounds(frame)
            self.attempts += 1
            self.last_start = now
            job = self.jobs / frame.frame_id
            if not frame.frame_id.isdecimal():
                raise ValueError('Local snapshot requires the existing decimal stream frame ID')
            job.mkdir()
            ticket = self.overlay.begin(session=str(self.output), pose_version=0, lower=lower, upper=upper, started_ns=now)
            mesh = job / 'surface.ply'
            before_mesh = time.monotonic_ns()
            if self.options.background_snapshot_io:
                operation = refine_captured_mesh
                captured = (mesh, self.fine.snapshot())
            else:
                from refine_local_mesh import refine

                operation = refine
                self.fine.snapshot(mesh)
                captured = (mesh,)
            after_mesh = time.monotonic_ns()
            with_instances = (not self.options.semantics_only and
                              now - self.last_instance_start >= self.options.instance_interval_seconds * 1e9)
            tracks = None
            if with_instances:
                self.last_instance_start = now
                gather_tracks = local_tracks
                if self.options.selective_local_tracks:
                    from select_local_tracks import local_tracks as selective_tracks

                    gather_tracks = selective_tracks
                tracks = gather_tracks(mapping, instances, lower-self.halo_cells, upper+self.halo_cells,
                                       job/'tracks.npz', compact_catalog=self.options.compact_track_catalog)
            if stages is not None:
                stages.update(snapshot_mesh_ms=(after_mesh-before_mesh)/1e6,
                              snapshot_tracks_ms=(time.monotonic_ns()-after_mesh)/1e6)
            if self.background_proposal_io:
                captured = (operation, *captured)
                operation = refine_with_prepared_proposal
            mesh_options = {}
            if self.mesh_occupancy_completion:
                self.pending_mesh_surface = Future()
                mesh_options['mesh_surface_ready'] = self.pending_mesh_surface.set_result
            future = self.pool.submit(operation, *captured, job/'prediction', lower, upper, tracks, halo_cells=self.halo_cells,
                                      point_cap=self.options.point_cap, timeout=self.options.timeout,
                                      semantics_only=not with_instances, models=self.models,
                                      cluster_at_cap=self.options.cluster_mesh_at_cap,
                                      skip_unneeded_sc=self.options.skip_unneeded_sc, **mesh_options)
            self.pending = future, ticket, job

    def close(self):
        try:
            self._finish_patch_cleanup(wait=True)
            if self.pool is not None:
                self.pool.shutdown(wait=True, cancel_futures=True)
            if self.models is not None:
                self.models.close()
            if self.original_irsa_encoder is not None:
                encoder, original = self.original_irsa_encoder
                encoder.forward = original
        finally:
            # gc.unfreeze cannot distinguish our objects from the interpreter's
            # preexisting frozen set. This option is for a dedicated worker.
            if self.frozen_startup_objects and not self.prior_frozen_objects:
                gc.unfreeze()
