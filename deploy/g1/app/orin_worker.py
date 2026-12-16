"""One supervised Orin measurement process. No model construction on import."""
import contextlib
import csv
from dataclasses import replace
import itertools
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(path) for path in (ROOT/'app', HERE.parent/'refinement', ROOT/'tools')]

from orin_records import (COLUMNS, PROFILE, STAGES, check_smoke, fixed_schedule,
                          load, mark, save)


def source(path):
    """Decode sequentially, never preload a clip into the 16 GB shared memory."""
    if path.is_file() and path.suffix == '.sens':
        from scannet_io import ScanNetSensReader
        reader = ScanNetSensReader(path, workers=2)
        for _, frame in reader.iter_selected(list(range(reader.count))):
            if frame is not None:
                yield frame
    elif path.is_dir():
        import numpy as np
        from rgbd_frame import RGBDFrame, WIRE_ARRAY_FIELDS
        files = sorted(path.glob('*.npz'), key=lambda p: (len(p.stem), p.stem))
        for file in files:
            with np.load(file, allow_pickle=False) as packet:
                yield RGBDFrame(str(packet['frame_id'].item()), int(packet['timestamp_ns'].item()),
                                **{name: packet[name] for name in WIRE_ARRAY_FIELDS})
    else:
        raise ValueError('Expected a .sens file or a directory of G1 input_received/*.npz')


def frames(path, loop):
    offset = 0
    last = -1
    for cycle in itertools.count():
        seen = False
        for frame in source(path):
            if frame.depth_m.shape != (480, 640):
                raise ValueError('Expected aligned 480x640 RGB-D')
            if cycle and not seen:
                offset = last + 33_333_333 - frame.timestamp_ns
            seen = True
            if frame.timestamp_ns + offset <= last:
                raise ValueError('Input timestamps must increase within a pass')
            last = frame.timestamp_ns + offset
            yield (replace(frame, frame_id=f'{cycle}_{frame.frame_id}', timestamp_ns=last)
                   if cycle else frame)
        if not seen:
            raise ValueError('No usable RGB-D frames')
        if not loop:
            return


class Events:
    """Record once per boundary, read only after the publisher's end fence."""
    def __init__(self, worker):
        from irsa_frame import token_backbone
        self.events = [worker.torch.cuda.Event(enable_timing=True) for _ in range(7)]
        self.handles = []
        self.active = False
        blocks = token_backbone(worker.model.model).model.blocks
        if len(blocks) != 24:
            raise ValueError('Expected 24 EVA blocks')
        for slot, index in enumerate((0, 2, 21)):
            # Start before K300's merge, include restoration in stage 2.
            def begin(module, args, slot=slot):
                self.mark(slot)
            self.handles.append(blocks[index].register_forward_pre_hook(begin, prepend=True))
        self.handles.append(blocks[23].register_forward_hook(lambda *args: self.mark(3)))
        worker.stage_timer = self
        self.worker = worker

    def start(self):
        self.active, self.next = True, 0

    def mark(self, index):
        if self.active:
            if index != self.next:
                raise RuntimeError(f'CUDA Event order {index}, expected {self.next}')
            self.events[index].record()
            self.next += 1

    def finish(self):
        self.active = False
        if self.next != len(self.events):
            raise RuntimeError('Incomplete CUDA Event trace')
        return {key: self.events[i].elapsed_time(self.events[i+1]) for i, key in enumerate(STAGES)}

    def close(self):
        self.worker.stage_timer = None
        for handle in self.handles:
            handle.remove()


def smoke_metrics(reference, candidate):
    import numpy as np
    p, a = reference
    q, b = candidate
    if not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError('Non-finite FP32/FP16 probability')
    shared = a & b
    if not shared.any():
        raise ValueError('FP32/FP16 have no common valid pixels')
    iou = float(shared.sum()/(a | b).sum())
    match = float((p.argmax(0)[shared] == q.argmax(0)[shared]).mean())
    mae = float(np.abs(p-q)[:, shared].mean())
    check_smoke(iou, match, mae)
    return dict(valid_iou=iou, class_agreement=match, probability_mae=mae)


def check_finite(worker):
    import numpy as np
    item = worker.instance_output
    if (not all(math.isfinite(s['class_score']) for s in item['segments']) or
            not all(np.isfinite(x).all() for x in item['descriptors'].values())):
        raise ValueError('Non-finite instance output')


class TimedPredict:
    """Time the existing predict call without putting mapping inside autocast."""
    def __init__(self, worker, timer, smoke):
        self.worker, self.timer, self.smoke = worker, timer, smoke
        self.original = worker.predict
        self.output = None

    def __call__(self, frame, *, amr):
        p, valid, info = self.original(frame, amr=amr)
        self.timer.mark(5)
        if self.smoke:
            self.output = p, valid
        return p, valid, info


def warm_canvases(worker, local, frame, mode, low, probe):
    from mc_amr import MCAMR
    modes = ['dense_480', 'uniform_320']
    if mode == 'uniform_384' or low == '384x512':
        modes.append('uniform_384')
    for canvas in modes:
        for _ in range(3):
            local.predict_frame(worker, frame, amr=MCAMR('cuda', canvas))
    if probe:
        worker.enable_k300()
        for _ in range(3):
            local.predict_frame(worker, frame, amr=MCAMR('cuda', mode))
        if worker.k300.calls != 3:
            raise RuntimeError('Probe hooks inactive')
    worker.rng_state, worker.sequence = None, 0


def run(folder):
    import numpy as np
    import torch
    from local_runtime import LocalRefinement
    from map_cube import DEFAULT_SIDE_CELLS, camera_cube
    from mc_amr import MCAMR
    from online_instances import OnlineInstances
    from online_irsa_direct import IRSADirect
    from online_mapping import OnlineMapping
    from project_paths import ROOT as assets, online_adapter_path
    from rolling_main_map import evidence_mib
    from run_sim_mapping import load_local_profile, update
    from stream_map_output import query_snapshot

    spec = load(folder / 'manifest.json')
    smoke = spec['name'] == 'smoke'
    options = load_local_profile(PROFILE)
    options.low_res, options.amr_mode = spec['low_res'], spec['mode']
    if options.background_refinement or options.fine_geometry or options.device_irsa_output:
        raise ValueError('Unexpected profile, require T127 foreground and CPU handoff')
    if spec['precision'] != 'profile':
        options.tf32_irsa = False
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32 = False
    target = assets / 'runs' / ('orin_' + folder.parent.name) / folder.name
    target.mkdir(parents=True)
    stream = frames(Path(spec['input']), loop=bool(spec['seconds']))
    first = next(stream)
    with contextlib.ExitStack() as stack:
        stack.callback(stream.close)
        worker = IRSADirect(target, instances=True)
        stack.callback(worker.close)
        if smoke:
            worker.feature_capture.check_finite = True
        mapping = OnlineMapping(cache_adapter_path=online_adapter_path(), local_adaptation=True,
                                rolling_main_map=spec['rolling'])
        instances = OnlineInstances(mapping.state, measured_shape=True)
        local = LocalRefinement(target, mapping.device, options)
        stack.callback(local.close)
        local.start_pipeline(instances)
        fixed = None
        if options.amr_mode == 'fixed_interval':
            fixed = fixed_schedule(spec['warmup'], spec['frames'], spec['matched_high'])
        mapping.amr = MCAMR(mapping.device, options.amr_mode, options.low_res, fixed_high_frames=fixed)
        mark(folder, 'canvas_warmup')
        # Smoke compares identical inputs, deterministic RNG and identical canvases.
        net = worker.model.model
        fp32 = net.forward
        if spec['precision'] == 'fp16':
            fp16 = torch.autocast('cuda', dtype=torch.float16)(fp32)
            net.forward = fp16
        warm_canvases(worker, local, first, options.amr_mode, options.low_res, spec['probe_k300'])
        events = Events(worker)
        stack.callback(events.close)
        predict = TimedPredict(worker, events, smoke)
        worker.predict = predict
        torch.cuda.synchronize()
        mark(folder, 'warmup')
        clock = None
        count = 0
        with (folder / 'frames.csv').open('a', newline='', encoding='utf-8', buffering=1) as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            for i, frame in enumerate(itertools.chain((first,), stream)):
                if i == spec['warmup']:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    mark(folder, 'measure')
                    clock = time.monotonic()
                if smoke:
                    net.forward = fp32
                    rng = worker.rng_state
                    mode = 'dense_480' if i in fixed else ('uniform_384' if options.low_res == '384x512'
                                                          else 'uniform_320')
                    reference = predict.original(frame, amr=MCAMR('cuda', mode))[:2]
                    check_finite(worker)
                    worker.rng_state = rng
                    net.forward = fp16
                probes = mapping.amr.probes
                calls = worker.k300.calls if worker.k300 else 0
                events.start()
                epoch = time.time_ns()
                start = time.perf_counter()
                stats, info, _, _ = update(mapping, instances, worker, frame, local)
                lower, keys = camera_cube(frame.T_map_camera[:3, 3], DEFAULT_SIDE_CELLS)
                arrays = query_snapshot(mapping, instances, keys, cube=(lower, DEFAULT_SIDE_CELLS))
                arrays = local.query(arrays)
                events.mark(6)
                torch.cuda.synchronize(mapping.device)
                wall = (time.perf_counter() - start)*1000
                timings = events.finish()
                metrics = {}
                if smoke:
                    check_finite(worker)
                    if any(not np.isfinite(value).all() for value in arrays.values() if value.dtype.kind == 'f'):
                        raise ValueError('Non-finite map output')
                    metrics = smoke_metrics(reference, predict.output)
                    del reference
                    predict.output = None
                del arrays, keys
                if worker.k300 and worker.k300.calls != calls + 1:
                    raise RuntimeError('K300 did not run exactly once')
                hw = info['inference_hw']
                pool = evidence_mib(mapping.state, instances)
                if i == 0 or (i+1) % 100 == 0 or pool > 700:
                    save(folder / 'pool.json', dict(frames=i+1, evidence_pool_mib=pool, epoch_ns=time.time_ns()))
                if pool > 700:
                    raise MemoryError(f'evidence_pool_mib={pool} > 700')
                row = dict(frame_idx=i, source_id=frame.frame_id, epoch_ns=epoch,
                           phase='warmup' if clock is None else 'measure',
                           selected_res='%dx%d' % hw, probed=int(mapping.amr.probes != probes),
                           probe_k300=int(spec['probe_k300']), actual_k=300 if worker.k300 else hw[0]*hw[1]//256,
                           evidence_weight=info['evidence_weight'], wall_clock_ms=wall, **timings,
                           f_Orin=timings[STAGES[1]]/wall, evidence_pool_mib=pool, live_blocks=stats['blocks'],
                           evicted_blocks=getattr(mapping.state, 'evicted', 0),
                           cuda_allocated_mib=torch.cuda.memory_allocated()/2**20,
                           cuda_reserved_mib=torch.cuda.memory_reserved()/2**20,
                           cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20, **metrics)
                writer.writerow(row)
                count += 1
                if spec['seconds']:
                    if clock is not None and time.monotonic() - clock >= spec['seconds']:
                        break
                elif count == spec['frames']:
                    break
        if clock is None or (not spec['seconds'] and count != spec['frames']):
            raise ValueError(f'Input too short: {count} usable frames')
        duration = time.monotonic() - clock
        mark(folder, 'shutdown')
        save(folder / 'worker.json', dict(frames=count, duration_s=duration, amr=mapping.amr.summary(),
             irsa_log=str(target / 'irsa_direct.log'), recycled=local.recycled_feature_blocks,
             native_cleared=getattr(mapping.state, 'native_cleared', 0)))


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.stdin.readline().strip() != 'supervised':
        raise SystemExit('Use bench_onboard_orin.py')
    run(Path(sys.argv[1]))
