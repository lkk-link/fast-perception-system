"""Offline Orin NX benchmark. The suite process never loads CUDA, weights or pip."""
import argparse
import contextlib
from datetime import datetime, timezone
import json
import math
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / 'app'), str(HERE.parent / 'refinement'), str(HERE.parents[2] / 'tools')]

from orin_guard import MIN_AVAILABLE, InsufficientMemory, memory, supervise
from orin_preflight import BASE, audit, environment
from orin_records import load, package, prepare, save, status, validate


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('preflight', 'smoke', 'p0', 'p1', 'p2', 'full'), default='preflight')
    parser.add_argument('--preflight', action='store_true', help='Default and mandatory for every suite')
    parser.add_argument('--input', '--sens', '--frames-dir', type=Path, help='ScanNet .sens or G1 input_received')
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--rolling-main-map', action=argparse.BooleanOptionalAction,
                        default=os.environ.get('G1_ROLLING_MAIN_MAP') == '1')
    parser.add_argument('--low-res', '--low_res', choices=('320x416', '384x512'), default='320x416')
    parser.add_argument('--frames', type=int, default=180, help='P0/P1 total incl. 30 warmup, 150..300')
    parser.add_argument('--temp-c', type=float, default=95.)
    parser.add_argument('--precision', choices=('profile', 'fp32', 'fp16'), default='profile')
    args = parser.parse_args(argv)
    if not 150 <= args.frames <= 300:
        parser.error('Expected 150..300 total frames')
    if not math.isfinite(args.temp_c) or args.temp_c <= 0:
        parser.error('Expected a finite positive thermal cutoff')
    return args


def plan(args):
    common = dict(suite=args.suite, input=str(args.input.resolve()) if args.input else None,
                  precision=args.precision, low_res=args.low_res, temp_c=args.temp_c,
                  frames=args.frames, warmup=30, seconds=0, probe_k300=False,
                  rolling=args.rolling_main_map, mode='map_certified')
    yield dict(common, name='preflight', warmup=0, frames=0,
               input_check=10 if args.suite in ('smoke', 'p2') else args.frames)
    if args.suite == 'preflight':
        return
    yield dict(common, name='smoke', warmup=0, frames=10, mode='fixed_interval',
               matched_high=[0, 5], precision='fp16')
    if args.suite == 'smoke':
        return
    yield dict(common, name='idle', frames=0, seconds=30, warmup=0)
    if args.suite in ('full', 'p0'):
        for mode in ('dense_480', 'uniform_384', 'uniform_320', 'map_certified', 'fixed_interval'):
            yield dict(common, name='p0_' + mode, mode=mode)
    if args.suite in ('full', 'p1'):
        for mode in ('uniform_384', 'dense_480'):
            yield dict(common, name='p1_k300_' + mode, mode=mode, probe_k300=True)
    if args.suite in ('full', 'p2'):
        yield dict(common, name='p2_rolling', rolling=True, frames=None, seconds=600)


def skip_reason(spec, states):
    if spec['name'] != 'preflight':
        for key in ('preflight', 'smoke', 'idle'):
            if key in states and states[key]['status'] != 'OK':
                return f'{key} did not pass'
    if spec['name'] == 'p0_fixed_interval' and states['p0_map_certified']['status'] != 'OK':
        return 'No verified map_certified HD budget'
    if spec['name'] == 'p1_k300_dense_480' and states['p1_k300_uniform_384']['status'] != 'OK':
        return '384 K300 did not pass; no escalation to 480'
    if spec['name'] == 'p2_rolling' and any(
            states[k]['status'] != 'OK' for k in states if k.startswith('p1_')):
        return 'P1 did not pass; no escalation to long test'


def record_failure(folder, exc):
    reason = f'{type(exc).__name__}: {exc}'
    with (folder / 'stderr.log').open('a', encoding='utf-8') as file:
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=file)
    status(folder, 'ABORT', reason)


def group(folder, spec):
    # A fresh spawned watchdog owns tegrastats and a separate CUDA process.
    with (folder / 'stderr.log').open('a', encoding='utf-8') as err, contextlib.redirect_stderr(err):
        try:
            if spec['name'] == 'preflight' and 'meminfo_mib' not in spec['environment']:
                raise RuntimeError('Jetson /proc/meminfo unavailable: ' + spec['environment']['meminfo_error'])
            initial = memory()
            if initial['available'] < MIN_AVAILABLE:
                status(folder, 'SKIP', f"MemAvailable={initial['available']:.3f} MiB < {MIN_AVAILABLE} MiB")
                return
            if spec['name'] == 'preflight':
                audit(folder, spec, spec['environment'].copy())
            else:
                supervise(folder, spec, initial)
            status(folder, 'OK')
            validate(folder)
        except InsufficientMemory as exc:
            status(folder, 'SKIP', str(exc))
        except BaseException as exc:
            record_failure(folder, exc)


def interrupted(signum, frame):
    raise KeyboardInterrupt(f'stop signal {signum}')


def watch_group(folder, spec):
    # Only the supervisor handles terminal Ctrl+C. Its SIGTERM request unwinds
    # supervise() through the same finally block as a watchdog violation.
    if os.name == 'posix':
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, interrupted)
    group(folder, spec)


def execute(folder, spec):
    process = multiprocessing.get_context('spawn').Process(target=watch_group, args=(folder, spec))
    process.start()
    try:
        process.join()
    except KeyboardInterrupt:
        if process.is_alive():
            process.terminate()
        process.join()
        raise
    if process.exitcode:
        raise RuntimeError(f'watchdog exit {process.exitcode}')


def main(argv=None):
    args = parse(argv)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PIP_NO_INDEX='1',
                      PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    args.results.mkdir(parents=True, exist_ok=True)
    host = environment(args.results)
    root = args.results.resolve() / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    root.mkdir()
    print(f'Results {root}', flush=True)
    states = {}
    interrupted = False
    for spec in plan(args):
        name = spec['name']
        folder = root / name
        spec.update(base=BASE, commit=host['commit'], git_dirty=host['git_dirty'],
                    config_sha256=host['config_sha256'], model_lock_sha256=host['model_lock_sha256'],
                    voxel_m=.04, cube_side_m=3., epoch_ns=time.time_ns())
        if name == 'preflight':
            spec['environment'] = host
        if spec['probe_k300']:
            spec['tiles'] = '156x2x2 + central 144x1x1' if spec['mode'] == 'uniform_384' else '300x2x2'
        reason = 'operator interrupted' if interrupted else skip_reason(spec, states)
        if not reason and name == 'p0_fixed_interval':
            spec['matched_high'] = load(root / 'p0_map_certified/summary.json')['high_by_phase']
        if not reason and 'idle' in states:
            spec['idle_w'] = load(root / 'idle/summary.json')['power_w']
        prepare(folder, spec)
        try:
            if reason:
                status(folder, 'SKIP', reason)
            else:
                print(f'Running {name}', flush=True)
                execute(folder, spec)
            validate(folder)
        except KeyboardInterrupt as exc:
            interrupted = True
            record_failure(folder, exc)
        except Exception as exc:
            record_failure(folder, exc)
        states[name] = load(folder / 'status.json')
        print(name, json.dumps(states[name], ensure_ascii=False), flush=True)
    for name in states:
        try:
            validate(root / name)
        except Exception as exc:
            record_failure(root / name, exc)
            states[name] = load(root / name / 'status.json')
    passed = all(info['status'] == 'OK' for info in states.values())
    save(root / 'suite.json', dict(passed=passed, suite=args.suite, groups=states))
    print('Verified archive', package(root), flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    if os.name == 'posix':
        signal.signal(signal.SIGTERM, interrupted)
    raise SystemExit(main())
