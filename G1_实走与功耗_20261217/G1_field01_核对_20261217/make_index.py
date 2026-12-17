"""Recreate frame_index.csv and batch_stats.json using logs only. Run from the unpacked bundle root."""
from pathlib import Path
import csv, json, statistics, math
walk=Path("G1_实走交付_20261217")
run=walk/'runs/field01'
power=Path("G1_功耗补充实验_20261217")
base=power/"adjusted_81ms/20261217T043752_427645Z"
def lines(f):
    return [json.loads(row) for row in f.read_text(encoding='utf-8').splitlines() if row.strip()]
def records(f):
    with f.open(encoding='utf-8-sig',newline='') as src:
        return list(csv.DictReader(src))
def keyed(name,key='source_index'):
    src=lines(run/(name+'.jsonl'))
    result={r[key]:r for r in src}
    if len(result)!=len(src): raise ValueError(name)
    return result
def check(x,label):
    if not x:raise ValueError(label)
source=keyed('source')
processed=keyed('processed')
gateway=keyed('gateway_output')
reader=keyed('reader')
cam={int(r['index']):r for r in records(walk/'inputs/field01/camera/metadata.csv') if r['index']}
check(len(cam)==2660 and len(source)==234 and len(processed)==194 and len(reader)==193,'live counts')
check(gateway.keys()==processed.keys() and reader.keys()<processed.keys()<=source.keys(),'live ids')
groups={p.name:records(p/'frames.csv') for p in sorted(base.iterdir()) if p.is_dir() and p.name.startswith(('p0_','p1_'))}
check(len(groups)==7,'P0/P1 group count')
for group,rr in groups.items():
    check([int(x['source_id']) for x in rr]==list(processed)[:180], group)
    check([x['phase'] for x in rr]==['warmup']*30+['measure']*150,group)
mc={int(row['source_id']):row for row in groups['p0_map_certified']}
fx={int(row['source_id']):row for row in groups['p0_fixed_interval']}
result=[]
for n,frame in source.items():
    i=frame['source_info']['camera_index']
    check(int(cam[i]['color_ns'])==frame['source_timestamp_ns'],i)
    proc,read=processed.get(n,{}),reader.get(n,{})
    if proc:
        check(proc['source_timestamp_ns']==frame['source_timestamp_ns'] and proc['map_version']==gateway[n]['map_version'],n)
        check((run/f'input_received/{n:06}.npz').is_file(),n)
    if read:
        check(read['map_version']==proc['map_version'] and read['arrays_sha256']==proc['map_arrays_sha256'],n)
    check((run/f'live_capture/input_received/{n:06}.npz').is_file(),n)
    m,f=mc.get(n,{}),fx.get(n,{})
    result.append(dict(source_index=n,camera_index=i,raw_file=f'inputs/field01/camera/frames/{i:06}.npz',
        t_from_start_s=round((frame['source_timestamp_ns']-source[0]['source_timestamp_ns'])/1e9,6),
        live_status='replaced' if not proc else ('received' if read else 'committed_not_received'),
        map_version=proc.get('map_version'),live_processing_ms=proc.get('processing_ms'),
        schedule_to_reader_ms=read.get('capture_to_read_ms'),odom_gap_ms=frame['odom_gap_ms'],
        audit_file=f'runs/field01/input_received/{n:06}.npz' if proc else '',
        p0_p1_frame_idx=m.get('frame_idx'),p0_p1_phase=m.get('phase'),
        p0_mc_res=m.get('selected_res'),p0_mc_probe=m.get('probed'),p0_fixed_res=f.get('selected_res')))
def timing(key):
    x=sorted(row[key] for row in result if row[key]!=None)
    at=.95*(len(x)-1)
    j=math.floor(at)
    return {'n':len(x),'median':statistics.median(x),'p95_linear':x[j]+(x[j+1]-x[j])*(at-j)}
meas=[x for x in result if x['p0_p1_phase']=='measure']
a={x['source_index'] for x in meas if x['p0_mc_res']=='480x640'}
b={x['source_index'] for x in meas if x['p0_fixed_res']=='480x640'}
check(len(a)==len(b)==36,'matched budget')
stats=dict(synced=len(source),processed=len(processed),received=len(reader),missing_after_commit=[dict(source_index=n,map_version=processed[n]['map_version']) for n in sorted(processed.keys()-reader.keys())],
           queue_replaced=len(source)-len(processed),last_short_test_source=meas[-1]['source_index'],
           short_test_order_verified=list(groups),short_test_hd_overlap=len(a&b),short_test_hd_only_mc=sorted(a-b),short_test_hd_only_fixed=sorted(b-a),
           processing_ms=timing('live_processing_ms'),scheduled_to_reader_ms=timing('schedule_to_reader_ms'))
out=Path(__file__).resolve().parent
with (out/'frame_index.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    w=csv.DictWriter(stream,fieldnames=result[0]);w.writeheader();w.writerows(result)
with (out/'different_hd_frames.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    w=csv.DictWriter(stream,fieldnames=result[0]);w.writeheader()
    w.writerows(row for row in meas if row['source_index'] in (a ^ b))
(out/'batch_stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(stats))
