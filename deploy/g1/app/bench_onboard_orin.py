"""Time RGB-D update plus complete cube query on Orin, excluding input decoding.

Example with the deployment environment, from the checkout root:
python -B deploy/g1/app/bench_onboard_orin.py --input-dir RUN/input_received \
    --run runs/orin_trial --rolling-main-map --warmup 20 --frames 200
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CHECKOUT = HERE.parents[2]
sys.path[:0] = [str(CHECKOUT/'app'), str(HERE.parent/'refinement')]
from map_cube import DEFAULT_SIDE_CELLS, side_cells
from mc_amr import ResolutionSchedule
from project_paths import ROOT
from refinement_options import add_options
from rgbd_frame import RGBDFrame, WIRE_ARRAY_FIELDS
from rolling_main_map import RollingMainMap, add_rolling_options


def parse_args(argv=None):
    profile = argparse.ArgumentParser(add_help=False)
    profile.add_argument('--profile', type=Path, default=HERE.parent/'profile.json')
    chosen = json.loads(profile.parse_known_args(argv)[0].profile.read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(parents=[profile], description=__doc__)
    add_options(parser)
    parser.add_argument('--local-adaptation', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--fine-geometry', action=argparse.BooleanOptionalAction, default=True)
    if not isinstance(chosen, dict) or not chosen.keys() <= vars(parser.parse_args([])).keys():
        parser.error('Unknown profile keys')
    parser.set_defaults(**chosen)
    add_rolling_options(parser)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--input-dir', type=Path, help='Ordered G1 input_received NPZ packets')
    inputs.add_argument('--sens', type=Path, help='Local ScanNet RGB-D stream')
    parser.add_argument('--run', type=Path, required=True, help='New directory under FAST_PERCEPTION_ROOT/runs')
    parser.add_argument('--publish-side-m', type=side_cells, dest='publish_side_cells', default=DEFAULT_SIDE_CELLS)
    parser.add_argument('--frames', type=int, default=0, help='Measured frames after warmup, 0 for all remaining')
    parser.add_argument('--cuda-events', action='store_true', help='Separate six-stage profiling run')
    parser.add_argument('--warmup', type=int, default=0)
    args = parser.parse_args(argv)
    args.run = args.run.resolve()
    if args.warmup < 0 or args.frames < 0 or ROOT/'runs' not in args.run.parents:
        parser.error('Use nonnegative counts and a fresh output under FAST_PERCEPTION_ROOT/runs')
    if args.background_refinement:
        parser.error('Onboard foreground timing requires background_refinement=false')
    ResolutionSchedule(args.resolution_policy, args.low_res, args.fixed_interval)
    if args.rolling_main_map:
        RollingMainMap(args.main_keep_radius_m, args.publish_side_cells)
    return args


def frames(args):
    if args.input_dir is not None:
        for path in sorted(args.input_dir.glob('*.npz'), key=lambda p: int(p.stem)):
            with np.load(path, allow_pickle=False) as data:
                frame = RGBDFrame(str(data['frame_id'].item()), int(data['timestamp_ns'].item()),
                                  **{name: data[name] for name in WIRE_ARRAY_FIELDS})
            yield frame
    else:
        sys.path.insert(0, str(CHECKOUT/'tools'))
        from scannet_io import ScanNetSensReader
        reader = ScanNetSensReader(args.sens)
        for _, frame in reader.iter_selected(list(range(reader.count))):
            if frame is not None:
                yield frame


def summarize(rows, warmup, requested):
    measured = rows[warmup:]
    if not measured or (requested and len(measured) != requested):
        raise ValueError('Insufficient valid frames for requested warmup and measurement')
    timing = {}
    for name in ('irsa_ms', 'model_ms', 'mapping_ms', 'instance_and_rolling_ms', 'query_ms', 'total_ms'):
        values = np.asarray([r[name] for r in measured])
        timing[name] = dict(mean=float(values.mean()), median=float(np.median(values)),
                            p95=float(np.percentile(values, 95)))
    return dict(warmup=warmup, measured=len(measured), timing=timing,
                resolutions=dict(Counter(r['resolution'] for r in measured)),
                peaks={k: max(r[k] for r in rows) for k in
                       ('blocks', 'capacity_blocks', 'supported_ids', 'cached_ids')})


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('Onboard benchmark requires CUDA')
    from orin_worker import OrinWorker
    args.run.mkdir(parents=True, exist_ok=False)
    try:
        worker = OrinWorker(args)
        try:
            rows = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            with (args.run/'frames.jsonl').open('x', encoding='utf-8') as log:
                for frame in frames(args):
                    row = worker.process(frame)
                    rows.append(row)
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    if args.frames and len(rows) == args.warmup + args.frames:
                        break
            report = summarize(rows, args.warmup, args.frames)
            report.update(device=torch.cuda.get_device_name(), torch=torch.__version__,
                          options=vars(args), fp16_linear_hits=worker.proofs,
                          peak_torch_bytes=torch.cuda.max_memory_allocated(),
                          timing_scope='Committed map and full read-only cube. Excludes decode, logging and transport.')
        finally:
            worker.close()
        result = json.dumps(report, indent=2, default=str, allow_nan=False)
        (args.run/'result.json').write_text(result+'\n', encoding='utf-8')
        print(result)
    except BaseException:
        (args.run/'worker.failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise


if __name__ == '__main__':
    run(parse_args())
