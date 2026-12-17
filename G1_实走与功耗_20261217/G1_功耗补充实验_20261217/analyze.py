"""Recompute power and throughput directly from logs; no inference or replay."""
from pathlib import Path
from statistics import fmean, median
import csv, json, re, math
from verify import ROOT, STANDARD, SUPPLEMENT, require

LABELS = {
    'smoke':'精度对照', 'idle':'空载',
    'p0_dense_480':'全高清 480', 'p0_uniform_384':'固定 384',
    'p0_uniform_320':'固定 320', 'p0_map_certified':'地图触发 v3',
    'p0_fixed_interval':'定间隔 · 同预算',
    'p1_k300_uniform_384':'K300 · 384', 'p1_k300_dense_480':'K300 · 480',
    'p2_rolling':'滚动长测 v3'
}
STAGES = ('blocks_0_1_ms','blocks_2_20_ms','blocks_21_23_ms','decoder_ms','copy_ms','nvblox_query_ms')
RAILS = re.compile(r'\b(VDD_IN|VDD_CPU_GPU_CV|VDD_SOC)\s+([0-9.]+)(m?W)/')
read = lambda path: json.loads(path.read_bytes())

def compare(actual, expected, label):
    require(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-8), (label,actual,expected))


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]


def save_csv(path, data):
    columns = dict.fromkeys(key for row in data for key in row)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        out = csv.DictWriter(f, fieldnames=columns)
        out.writeheader()
        out.writerows(data)


def samples(folder):
    selected = []
    with (folder / 'tegrastats.log').open(encoding='utf-8') as file:
        for line in file:
            if line.startswith('#') or not line.strip():
                continue
            t, phase, value = line.split(' ',2)
            if phase not in ('idle', 'measure'):
                continue
            rails = {k: float(v)/(1000 if unit=='mW' else 1) for k,v,unit in RAILS.findall(value)}
            if 'VDD_IN' not in rails:
                continue
            require('@' in value and 'GR3D_FREQ' in value, (folder.name, t))
            selected.append((int(t), rails['VDD_IN'], rails.get('VDD_CPU_GPU_CV'), rails.get('VDD_SOC')))
    return selected

def period_stats(ts):
    gaps = [(y-x)/1e6 for x,y in zip(ts,ts[1:])]
    require(gaps and min(gaps)>0, 'non-monotone or insufficient timestamps')
    return dict(power_samples=len(ts), power_span_s=(ts[-1]-ts[0])/1e9,
                effective_hz=1000/fmean(gaps), mean_gap_ms=fmean(gaps),
                median_gap_ms=median(gaps), p95_gap_ms=p95(gaps), max_gap_ms=max(gaps),
                intervals_over_200ms=sum(x>200 for x in gaps))


def study(folder, idle=None):
    s, spec, status = (read(folder/f'{key}.json') for key in ['summary','manifest','status'])
    row = dict(group=folder.name, label=LABELS[folder.name], status=status['status'], reason=status['reason'])
    if status['status']!='OK' and not s.get('power_samples'):
        return row
    data = samples(folder)
    row.update(period_stats([x[0] for x in data]))
    row['power_w'] = fmean(x[1] for x in data)
    row['energy_j'] = sum((a[1]+b[1])*.5*((b[0]-a[0])/1e9) for a,b in zip(data,data[1:]))
    for k in ('power_samples', 'power_span_s', 'power_w','energy_j'):
        compare(row[k], s[k], (folder.name, k))
    row.update(duration_s=s['duration_s'], time_weighted_w=row['energy_j']/row['power_span_s'],
               span_pct=100*row['power_span_s']/s['duration_s'],
               p95_power_w=p95([x[1] for x in data]), peak_sample_w=max(x[1] for x in data),
               max_temp_c=s['max_temp_c'], peak_used_mib=s['peak_used_mib'],
               peak_pool_mib=s['peak_pool_mib'], peak_swap_growth_mib=s['peak_swap_growth_mib'],
               peak_gr3d_mhz=s['peak_gr3d_mhz'])
    for col,key in [(2,'cpu_gpu_cv_w'),(3,'soc_w')]:
        if all(x[col] is not None for x in data):
            row[key] = fmean(x[col] for x in data)
    if row['status']!='OK' or folder.name=='idle':
        return row
    with (folder/'frames.csv').open(encoding='utf-8',newline='') as f:
        frames = list(csv.DictReader(f))
    timed = [x for x in frames if x['phase']=='measure']
    n = len(timed)
    require(n==s['measured'] and len(frames)==s['frames'] and len(frames)-n==spec['warmup'],folder)
    ms = [float(x['wall_clock_ms']) for x in timed]
    row.update(frames=len(frames), measured=n, warmup=spec['warmup'],
               fps=1000*n/sum(ms), overall_fps=n/s['duration_s'],
               mean_ms=fmean(ms), p50_ms=median(ms), p95_ms=p95(ms),
               gross_j_per_frame=row['energy_j']/n, evicted_blocks=s['evicted_blocks'],
               hd_warmup=s['high_by_phase'][0], hd_measured=s['high_by_phase'][1],
               probed=s['probed'], f_Orin=s['f_Orin'], cuda_peak_mib=s['cuda_peak_mib']['maximum'])
    compare(row['fps'], s['fps'], (folder.name, 'fps'))
    for key in STAGES:
        row[key] = fmean(float(x[key]) for x in timed)
        compare(row[key], s[key]['mean'], (folder.name,key))
    for key in ['mean','p50','p95']:
        compare(row[key+'_ms'],s['wall_clock_ms'][key],(folder.name,key))
    for res in ('480x640','384x512','320x416'):
        row['n_'+res] = sum(x['selected_res']==res for x in timed)
    if folder.name=='smoke':
        return row
    require(idle is not None and idle['status']=='OK', 'need a valid idle')
    base = idle['power_w']
    compare(base,s['idle_w'],'baseline')
    row['idle_w'] = base
    row['increment_w'] = row['power_w']-base
    row['net_j_per_frame'] = (row['energy_j']-base*row['power_span_s'])/n
    compare(row['net_j_per_frame'], s['net_j_per_frame'], (folder.name, 'net J/frame'))
    require(spec['input'].endswith('/runs/field01/input_received') and spec['temp_c']==95 and
            spec['rolling'] and spec['precision']=='profile' and spec['low_res']=='320x416'
            and not spec['git_dirty'] and spec['commit']=='77c7e1063b1711a7e0e6374dfc4e68e7d2319386',folder)
    if folder.name.startswith(('p0','p1')):
        require(len(frames)==180 and n==150 and spec['frames']==180, folder)
        require(all(int(x['actual_k'])==300 for x in frames) if spec['probe_k300'] else
                all(x['probe_k300']=='0' for x in frames),folder)
    if folder.name=='p2_rolling':
        require(s['duration_s']>=600 and spec['seconds']==600,folder)
        row['first_decile_ms'], row['last_decile_ms'] = s['first_last_decile_ms']
        logs = [json.loads(line) for line in (folder/'watchdog.jsonl').read_text(encoding='utf-8').splitlines()]
        logs = [x for x in logs if x['phase']=='measure']
        k = max(1,len(logs)//10)
        row['first_decile_used_mib'] = fmean(x['used'] for x in logs[:k])
        row['last_decile_used_mib'] = fmean(x['used'] for x in logs[-k:])
        row['first_decile_temp_c'] = fmean(x['temp_c'] for x in logs[:k])
        row['last_decile_temp_c'] = fmean(x['temp_c'] for x in logs[-k:])
        row['recycled'] = read(folder/'worker.json')['recycled']
    return row


def direct_windows():
    windows = []
    for line in (ROOT/'logs'/'period.jsonl').read_text(encoding='utf-8').splitlines():
        rec = json.loads(line)
        source = ROOT/'logs'/('direct_%s.log'%rec['command_ms'])
        ts = [int(s.split(' ',1)[0]) for s in source.read_text(encoding='utf-8').splitlines() if 'VDD_IN ' in s]
        stats = period_stats(ts)
        require(stats['power_span_s']<rec['window_s'] and stats['power_samples']==rec['valid'],source)
        compare(stats['mean_gap_ms'], rec['mean_ms'],source)
        windows.append(dict(command_ms=rec['command_ms'],**stats))
    return windows


def long_windows(folder, period):
    """Compare complete, phase-aligned passes over field01 after warm-up."""
    with (folder/'frames.csv').open(encoding='utf-8',newline='') as f:
        rows = [row for row in csv.DictReader(f) if row['phase']=='measure']
    logs = [json.loads(line) for line in (folder/'watchdog.jsonl').read_text(encoding='utf-8').splitlines()]
    logs = [r for r in logs if r['phase']=='measure']
    passes = [rows[k:k+period] for k in range(0,len(rows)-period+1,period)]
    require(len(passes)>=2, 'insufficient complete periods')
    sampled = samples(folder)
    origin = [r['source_id'].split('_')[-1] for r in passes[0]]
    windows = []
    for n,g in enumerate(passes):
        require([r['source_id'].split('_')[-1] for r in g]==origin, n)
        lo = int(g[0]['epoch_ns'])
        hi = int(rows[(n+1)*period]['epoch_ns']) if (n+1)*period < len(rows) else int(g[-1]['epoch_ns'])+int(float(g[-1]['wall_clock_ms'])*1e6)
        wd = [x for x in logs if lo<=x['epoch_ns']<hi]
        power = [x for x in sampled if lo<=x[0]<hi]
        win = dict(pass_no=n+1, first_measured=n*period+1, last_measured=(n+1)*period,
                   hd=sum(x['selected_res']=='480x640' for x in g),
                   probes=sum(int(x['probed']) for x in g),
                   mean_ms=fmean(float(x['wall_clock_ms']) for x in g),
                   power_w=fmean(x[1] for x in power), samples=len(power),
                   mean_used_mib=fmean(x['used'] for x in wd),
                   mean_temp_c=fmean(x['temp_c'] for x in wd),
                   mean_gr3d_mhz=fmean(x['gr3d_mhz'] for x in wd))
        for key in ['cuda_allocated_mib','cuda_reserved_mib']:
            win[key]=fmean(float(x[key]) for x in g)
        for res in ['320x416','480x640']:
            win['ms_'+res]=fmean(float(x['wall_clock_ms']) for x in g if x['selected_res']==res)
        windows.append(win)
    paired = [(a,b) for a,b in zip(passes[0],passes[-1])
              if a['selected_res']==b['selected_res'] and a['probed']==b['probed']]
    return dict(windows=windows,remaining=len(rows)%period, matched=len(paired),
                matched_hd=sum(x['selected_res']=='480x640' for x,y in paired),
                matched_probed=sum(x['probed']=='1' for x,y in paired),
                first_ms=fmean(float(a['wall_clock_ms']) for a,b in paired),
                last_ms=fmean(float(b['wall_clock_ms']) for a,b in paired))


def compare_groups(rows):
    pairs = []
    for test, base in [('p0_'+x,'p0_dense_480') for x in
                       ('uniform_384','uniform_320','map_certified','fixed_interval')] + [
                           ('p0_map_certified','p0_fixed_interval'),
                           ('p0_map_certified','p0_uniform_320'),
                           ('p1_k300_uniform_384','p0_uniform_384'),
                           ('p1_k300_dense_480','p0_dense_480')]:
        t, b = rows.get(test), rows.get(base)
        if not t or not b or t['status']!='OK' or b['status']!='OK':
            continue
        pair = dict(test=test,base=base)
        for k in ['power_w','net_j_per_frame','gross_j_per_frame','fps','p95_ms']:
            pair[k+'_delta'] = t[k]-b[k]
            pair[k+'_pct'] = 100*(t[k]/b[k]-1)
        pairs.append(pair)
    return pairs


def analyze():
    test = ROOT/'adjusted_81ms'/SUPPLEMENT
    std = ROOT/'standard_100ms'/STANDARD
    original = study(std/'idle')
    groups = read(test/'suite.json')['groups']
    rows, ids = {}, {}
    for name in LABELS:
        row = study(test/name, rows.get('idle'))
        require(row['status']==groups[name]['status'],name)
        rows[name] = row
        if row['status']=='OK' and name.startswith(('p0','p1')):
            with (test/name/'frames.csv').open(encoding='utf-8',newline='') as f:
                ids[name] = [int(x['source_id']) for x in csv.DictReader(f)]
    expected = [int(x.split('  ',1)[1].split('/')[-1].split('.')[0]) for x in
                (ROOT/'logs'/'field01.sha256').read_text(encoding='utf-8').splitlines()]
    require(len(expected)==194 and len(set(expected))==194 and all(seq==expected[:180] for seq in ids.values()),
            'input id mismatch')
    if rows['p2_rolling']['status']=='OK':
        with (test/'p2_rolling'/'frames.csv').open(encoding='utf-8',newline='') as f:
            long_ids = [x['source_id'] for x in csv.DictReader(f)]
        for i,frame in enumerate(long_ids):
            cycle, pos = divmod(i, len(expected))
            value = (f'{cycle}_' if cycle else '') + str(expected[pos])
            require(value==frame, ('long-test frame order',i,frame,value))
        rows['p2_rolling']['full_cycles'],rows['p2_rolling']['partial_cycle_frames'] = divmod(len(long_ids),len(expected))
    originals = read(std/'preflight'/'summary.json')
    current = read(test/'preflight'/'summary.json')
    for key in ['commit','git_dirty','config_sha256','model_lock_sha256','device','capability','verified_v3','inputs_checked']:
        require(originals[key]==current[key],('preflight difference',key))
    require(current['verified_v3'] and not current['errors'] and current['capability']==[8,7], 'preflight')
    require((ROOT/'logs'/'git-after.txt').read_text(encoding='utf-8').splitlines()==[current['commit']],'git after')
    mc,fx = rows['p0_map_certified'], rows['p0_fixed_interval']
    if fx['status']=='OK':
        require(all(mc[k]==fx[k] for k in ['hd_warmup','hd_measured']), 'HD budget mismatch')
    calls = [json.loads(s) for s in (ROOT/'logs'/'observer-full.log').read_text(encoding='utf-8').splitlines()
             if s.startswith('{')]
    require(all(c['requested']==['tegrastats','--interval','100'] and
                c['actual']==['/usr/bin/tegrastats','--interval','81'] for c in calls),'observer')
    require(len(calls)>=sum(x['status']=='OK' for x in rows.values()),'call count')
    comparisons = compare_groups(rows)
    report = dict(standard_100ms_idle=original, direct=direct_windows(), supplemental_81ms=rows,
                  comparisons=comparisons, checked_input_ids=list(ids),
                  observer_calls=len(calls), all_computations_verified=True)
    if rows['p2_rolling']['status']=='OK':
        report['long_diagnostics'] = long_windows(test/'p2_rolling',len(expected))
    return report


if __name__=='__main__':
    result = analyze()
    save_csv(ROOT/'groups.csv', list(result['supplemental_81ms'].values()))
    if result['comparisons']:
        save_csv(ROOT/'comparisons.csv', result['comparisons'])
    if 'long_diagnostics' in result:
        save_csv(ROOT/'p2_windows.csv',result['long_diagnostics']['windows'])
    (ROOT/'power_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Recomputed from raw samples. Matched input IDs:',result['checked_input_ids'])
