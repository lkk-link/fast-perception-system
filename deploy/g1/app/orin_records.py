"""Orin bench file contract. No CUDA or torch imports in the suite supervisor."""
import csv
from model_lock import sha256_stream
import json
import math
from pathlib import Path
import statistics
import tarfile
import time

APP = Path(__file__).resolve().parent
REPO = APP.parents[2]
PROFILE = APP.parent / 'profile.json'
STAGES = ('blocks_0_1_ms', 'blocks_2_20_ms', 'blocks_21_23_ms', 'decoder_ms',
          'copy_ms', 'nvblox_query_ms')
COLUMNS = ('frame_idx', 'source_id', 'epoch_ns', 'phase', 'selected_res', 'probed',
           'probe_k300', 'actual_k', 'evidence_weight', 'wall_clock_ms', *STAGES,
           'f_Orin', 'evidence_pool_mib', 'live_blocks', 'evicted_blocks',
           'cuda_allocated_mib', 'cuda_reserved_mib', 'cuda_peak_mib',
           'valid_iou', 'class_agreement', 'probability_mae')
FILES = ('manifest.json', 'frames.csv', 'tegrastats.log', 'summary.json',
         'status.json', 'stderr.log', 'dmesg_tail.log')
RES = {'480x640': 1200, '384x512': 768, '320x416': 520}
UNIFORM = {'dense_480': '480x640', 'uniform_384': '384x512', 'uniform_320': '320x416'}
SMOKE_MIN_IOU, SMOKE_MIN_MATCH, SMOKE_MAX_MAE = .99, .95, .01


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return sha256_stream(stream)


def mark(folder, phase):
    epoch = time.time_ns()
    save(folder / 'phase.json', dict(phase=phase, epoch_ns=epoch))
    # Also retain transitions shorter than one tegrastats sampling interval.
    with (folder / 'tegrastats.log').open('a', encoding='utf-8') as log:
        log.write(f'# {epoch} phase={phase}\n')


def status(folder, code, reason='', **extra):
    if code not in ('OK', 'SKIP', 'ABORT') or (code != 'OK' and not reason):
        raise ValueError('Invalid status or missing reason')
    save(folder / 'status.json', dict(status=code, reason=reason, epoch_ns=time.time_ns(), **extra))


def prepare(folder, spec):
    folder.mkdir()
    save(folder / 'manifest.json', spec)
    for filename in ('stderr.log', 'dmesg_tail.log', 'tegrastats.log', 'stdout.log'):
        (folder / filename).touch()
    with (folder / 'frames.csv').open('w', newline='', encoding='utf-8') as stream:
        csv.writer(stream).writerow(COLUMNS)
    save(folder / 'summary.json', dict(measured=0))
    status(folder, 'ABORT', 'group did not finish')
    mark(folder, 'startup')


def fixed_schedule(warmup, frames, counts):
    """Distribute exactly the preceding group's two counts on a regular grid."""
    result = set()
    for start, length, count in ((0, warmup, counts[0]), (warmup, frames-warmup, counts[1])):
        if not 0 <= count <= length:
            raise ValueError('Invalid matched HD budget')
        result.update(start + i*length//count for i in range(count))
    return result


def distribution(values):
    values = sorted(values)
    return dict(mean=statistics.fmean(values), p50=statistics.median(values),
                p95=values[math.ceil(.95*len(values))-1], maximum=values[-1])


def check_smoke(iou, match, mae):
    if not (SMOKE_MIN_IOU <= iou <= 1 and SMOKE_MIN_MATCH <= match <= 1 and 0 <= mae <= SMOKE_MAX_MAE):
        raise ValueError(f'FP32 vs FP16 failed: valid_iou={iou} class_agreement={match} probability_mae={mae}')


def summarize_csv(folder, spec):
    # Validate directly from the durable CSV, independent of worker counters.
    series = {key: [] for key in ('wall_clock_ms', *STAGES, 'evidence_pool_mib', 'cuda_peak_mib')}
    high = [0, 0]
    resolutions = {}
    probes = count = last = 0
    evicted = 0
    smoke = {key: [] for key in COLUMNS[-3:]} if spec['name'] == 'smoke' else {}
    expected = UNIFORM.get(spec['mode'])
    fixed = (fixed_schedule(spec['warmup'], spec['frames'], spec['matched_high'])
             if spec['mode'] == 'fixed_interval' else None)
    with (folder / 'frames.csv').open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError('Unexpected CSV header')
        for i, row in enumerate(reader):
            measured = i >= spec['warmup']
            if (int(row['frame_idx']) != i or not row['source_id'] or int(row['epoch_ns']) <= last
                    or row['phase'] != ('measure' if measured else 'warmup')):
                raise ValueError(f'Broken frame order or phase at {i}')
            last = int(row['epoch_ns'])
            res = row['selected_res']
            hd = res == '480x640'
            k300 = spec['probe_k300']
            if (res not in RES or (expected and res != expected) or
                    (not expected and not hd and res != spec['low_res']) or
                    int(row['probe_k300']) != int(k300) or int(row['actual_k']) != (300 if k300 else RES[res])
                    or float(row['evidence_weight']) != (2. if hd else 1.) or
                    (fixed is not None and hd != (i in fixed)) or row['probed'] not in ('0', '1') or
                    (row['probed'] == '1' and spec['mode'] != 'map_certified')):
                raise ValueError(f'Unexpected resolution, evidence, K or probe at {i}')
            for key in (*series, 'cuda_allocated_mib', 'cuda_reserved_mib', 'live_blocks', 'evicted_blocks'):
                value = float(row[key])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f'Invalid {key} at {i}')
                if measured and key in series:
                    series[key].append(value)
            wall = float(row['wall_clock_ms'])
            if wall <= 0 or not math.isclose(float(row['f_Orin']), float(row[STAGES[1]])/wall, abs_tol=1e-6):
                raise ValueError(f'Invalid f_Orin at {i}')
            pool = float(row['evidence_pool_mib'])
            if pool > 700 or (spec['rolling'] and (pool != 668.1875 or int(row['live_blocks']) > 8192)):
                raise ValueError(f'Unexpected evidence pool at {i}: {pool} MiB')
            if spec['name'] == 'smoke':
                check_smoke(*(float(row[k]) for k in COLUMNS[-3:]))
                for key in smoke:
                    smoke[key].append(float(row[key]))
            if int(row['evicted_blocks']) < evicted:
                raise ValueError('Nonmonotone eviction counter')
            evicted = int(row['evicted_blocks'])
            high[int(measured)] += int(hd)
            if measured:
                resolutions[res] = resolutions.get(res, 0) + 1
                probes += int(row['probed'])
            count += 1
    measured = count - spec['warmup']
    if measured <= 0 or (not spec['seconds'] and count != spec['frames']):
        raise ValueError(f'Incomplete CSV: {count} frames')
    report = load(folder / 'worker.json')
    if report['frames'] != count or report['duration_s'] < spec['seconds']:
        raise ValueError('Short run or mismatched frame count')
    if any(sum(series[key]) <= 0 for key in STAGES):
        raise ValueError('No CUDA Event time for one or more stages')
    total = sum(series['wall_clock_ms'])
    result = dict(frames=count, measured=measured, duration_s=report['duration_s'], evicted_blocks=evicted,
                  high_by_phase=high, selected_res=resolutions, probed=probes,
                  f_Orin=sum(series[STAGES[1]]) / total,
                  f_Orin_definition='sum(blocks_2_20_ms)/sum(wall_clock_ms), measured only',
                  encoder_fraction=sum(sum(series[key]) for key in STAGES[:3])/total,
                  fps=1000*measured/total, **{key: distribution(values) for key, values in series.items()})
    if smoke:
        result['worst_pair'] = dict(valid_iou=min(smoke['valid_iou']), class_agreement=min(smoke['class_agreement']),
                                    probability_mae=max(smoke['probability_mae']))
    if spec['seconds']:
        sample = max(1, measured//10)
        ms = series['wall_clock_ms']
        result['first_last_decile_ms'] = [statistics.fmean(ms[:sample]), statistics.fmean(ms[-sample:])]
    return result


def validate(folder):
    for name in FILES:
        if not (folder / name).is_file():
            raise ValueError(f'{folder.name} missing {name}')
    info = load(folder / 'status.json')
    spec = load(folder / 'manifest.json')
    summary = load(folder / 'summary.json')
    if info['status'] in ('ABORT', 'SKIP') and info['reason']:
        return  # Partial rows belong in the failure archive.
    if info['status'] != 'OK' or folder.name != spec['name']:
        raise ValueError(f'Invalid group {folder.name}')
    if folder.name == 'preflight':
        if summary.get('errors') or not summary.get('verified_v3'):
            raise ValueError('Failed preflight')
        return
    if summary.get('power_samples', 0) < 1 or not (folder / 'tegrastats.log').stat().st_size:
        raise ValueError('No measured tegrastats data')
    if folder.name == 'idle':
        if summary['duration_s'] < 30 or summary['power_samples'] < 270:
            raise ValueError('Insufficient 30 s idle samples')
        return
    for key, value in summarize_csv(folder, spec).items():
        if value != summary.get(key):
            raise ValueError(f'Recomputed {key} differs')


def package(root):
    """Hash every member and verify it again through the compressed stream."""
    paths = sorted(p for p in root.rglob('*') if p.is_file() and p != root / 'SHA256SUMS')
    hashes = {p.relative_to(root).as_posix(): sha(p) for p in paths}
    listing = root / 'SHA256SUMS'
    listing.write_text(''.join(f'{v}  {k}\n' for k, v in hashes.items()), encoding='utf-8')
    hashes['SHA256SUMS'] = sha(listing)
    archive = root.parent / (root.name + '.tar.gz')
    with tarfile.open(archive, 'w:gz', compresslevel=5) as tar:
        for name in hashes:
            tar.add(root / name, arcname=root.name + '/' + name, recursive=False)
    with tarfile.open(archive, 'r:gz') as tar:
        for entry in tar:
            key = entry.name.removeprefix(root.name + '/')
            with tar.extractfile(entry) as stream:
                if sha256_stream(stream) != hashes.pop(key):
                    raise ValueError(f'Corrupt tar member {key}')
    if hashes:
        raise ValueError(f'Missing tar members {list(hashes)}')
    Path(str(archive)+'.sha256').write_text(f'{sha(archive)}  {archive.name}\n', encoding='utf-8')
    return archive
