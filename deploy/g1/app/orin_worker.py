"""Onboard owner of one IRSA adapter and one chronological map."""
from contextlib import ExitStack
from time import perf_counter

import torch

from irsa_frame import IRSAOptions
from map_cube import camera_cube
from mc_amr import FULL
from online_instances import OnlineInstances
from online_irsa_direct import IRSADirect
from project_paths import online_adapter_path
from rolling_main_map import RollingMainMap
from stream_map_output import query_snapshot


def checked_hits(adapter, shape, options):
    """Consume the real decoder-scoped dtype proof, never a configured AMP flag alone."""
    inference = adapter._inference
    if inference is None or inference.options != options or shape not in inference.verified_shapes:
        raise RuntimeError('Orin IRSA inference grid was not verified')
    hits = inference.verified_shapes[shape]
    if options.fp16_irsa:
        expected = {f'blocks.{i}.{layer}' for i in (0, 21, 23) for layer in ('attn.proj', 'mlp.fc1')}
        expected.update(('mask_head.0', 'panoptic_decoder.head'))
        if set(hits) != expected or any(count < 1 for count in hits.values()):
            raise RuntimeError('Orin requires all eight FP16 Linear probes per inference grid')
    return hits.copy()


class OrinWorker:
    def __init__(self, args):
        from local_runtime import LocalRefinement
        from online_mapping import OnlineMapping
        from run_sim_mapping import update

        self.update = update
        self.cuda_events = getattr(args, "cuda_events", False)
        self.count = args.publish_side_cells
        self.rolling = RollingMainMap(args.main_keep_radius_m, self.count) if args.rolling_main_map else None
        self.options = IRSAOptions(args.fp16_irsa, args.prune_irsa_aux, args.vectorize_irsa_panoptic)
        self.proofs = {}
        self.mapping = OnlineMapping(cache_adapter_path=online_adapter_path(), local_adaptation=args.local_adaptation)
        self.instances = OnlineInstances(self.mapping.state, measured_shape=True)
        with ExitStack() as stack:
            self.irsa = IRSADirect(args.run, FULL, instances=True)
            stack.callback(self.irsa.close)
            self.irsa.model.configure_inference(self.options)
            self.local = LocalRefinement(args.run, self.mapping.device, args)
            stack.callback(self.local.close)
            self.local.start_pipeline(self.instances)
            self.resources = stack.pop_all()

    def process(self, frame):
        begin = perf_counter()
        marks = [] if self.cuda_events else None
        stats, inference, irsa_s, instance_s = self.update(
            self.mapping, self.instances, self.irsa, frame, self.local, rolling=self.rolling, cuda_marks=marks)
        shape = tuple(inference['inference_shape'])
        label = f'{shape[0]}x{shape[1]}'
        if label not in self.proofs:
            self.proofs[label] = checked_hits(self.irsa.model, shape, self.options)
        committed = perf_counter()
        lower, keys = camera_cube(frame.T_map_camera[:3, 3], self.count)
        arrays = query_snapshot(self.mapping, self.instances, keys, cube=(lower, self.count))
        arrays = self.local.query(arrays)
        if marks is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            marks.append(event)
        torch.cuda.synchronize(self.mapping.device)
        published = perf_counter()
        row = dict(frame_id=frame.frame_id, timestamp_ns=frame.timestamp_ns, resolution=label,
                   measure_begin_monotonic_s=begin, measure_end_monotonic_s=published,
                   input_sha256=inference['input_sha256'], voxels=len(arrays['voxel_indices']),
                   irsa_ms=irsa_s*1000, model_ms=inference['model_seconds']*1000,
                   mapping_ms=stats['total_mapping_seconds']*1000, instance_and_rolling_ms=instance_s*1000,
                   query_ms=(published-committed)*1000, total_ms=(published-begin)*1000,
                   blocks=len(self.mapping.state.block_keys), capacity_blocks=self.mapping.state.capacity_blocks,
                   supported_ids=len(self.instances._support), cached_ids=len(self.instances._missing_steps),
                   next_id=self.instances.next_id, evicted_blocks=stats.get('evicted_blocks', 0))
        if marks is not None:
            names = ('schedule', 'irsa', 'geometry_semantics', 'instances', 'rolling_refinement', 'cube_query')
            row['cuda_stage_ms'] = dict(zip(names, (a.elapsed_time(b) for a,b in zip(marks, marks[1:]))))
        return row

    def close(self):
        self.resources.close()
