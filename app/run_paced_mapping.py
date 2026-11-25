"""Fixed ScanNet input, independent wall-clock sender and committed voxel-query subscriber."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback

import numpy as np
import torch

from online_irsa_direct import IRSADirect
from online_mapping import OnlineMapping
from online_instances import OnlineInstances
from occupancy_snapshot import read_occupancy_snapshot
from paced_stream import LatestSlot, validate, send_frames, arrays_digest
from run_online_mapping import snapshot
from run_scannet import sha256
from scannet_sequence import ScanNetSequence

from project_paths import ROOT, online_adapter_path


def probe_keys(baseline):
    centers, log_odds, _ = read_occupancy_snapshot(baseline/'occupancy.blox')
    keys = np.rint(centers.astype(np.float64)/.05-.5).astype(np.int64)
    selected=[]
    for mask in [log_odds>0,log_odds<0]:
        part=keys[mask];selected.append(part[np.linspace(0,len(part)-1,min(1024,len(part))).astype(int)])
    with np.load(baseline/'fused_final.npz') as data:
        part=data['voxel_indices'];selected.append(part[np.linspace(0,len(part)-1,min(1024,len(part))).astype(int)])
    selected.append(np.array([[20000,20000,20000]],np.int64))
    return np.unique(np.vstack(selected),axis=0)


def subscriber(slot, output, result):
    previous_version=0;previous_source=-1;rows=[];last=None
    try:
        while True:
            try: message=slot.get()
            except StopIteration: break
            received=time.perf_counter_ns();a=message['arrays'];n=len(a['voxel_indices'])
            assert message['map_version']>previous_version and message['source_index']>previous_source
            assert a['voxel_indices'].shape==(n,3) and a['voxel_indices'].dtype==np.int64
            assert a['occupancy_state'].shape==(n,) and np.isin(a['occupancy_state'],[0,1,2]).all()
            assert a['semantic_probability'].shape==(n,20) and a['semantic_weight'].shape==(n,)
            known=a['semantic_known'];assert known.dtype==bool and known.shape==(n,)
            assert np.isfinite(a['semantic_probability']).all() and np.isfinite(a['semantic_weight']).all()
            np.testing.assert_allclose(a['semantic_probability'][known].sum(1),1,rtol=0,atol=2e-6)
            assert not a['semantic_probability'][~known].any() and not a['semantic_weight'][~known].any()
            assert a['instance_id'].shape==(n,) and (a['instance_id']>=0).all()
            assert a['occupancy_state'][np.all(a['voxel_indices']==20000,axis=1)].tolist()==[0]
            assert all(not value.flags.writeable for value in a.values())
            digest=arrays_digest(a)
            rows.append({'source_index':message['source_index'],'source_timestamp_ns':message['source_timestamp_ns'],
                'map_version':message['map_version'],'received_ns':received,'published_ns':message['published_ns'],
                'scheduled_ns':message['scheduled_ns'],'output_published_ns':message['output_published_ns'],
                'capture_to_read_ms':(received-message['scheduled_ns'])/1e6,
                'send_to_read_ms':(received-message['published_ns'])/1e6,
                'output_to_read_ms':(received-message['output_published_ns'])/1e6,'arrays_sha256':digest,
                'query_voxels':n,'known_occupancy':int((a['occupancy_state']>0).sum()),'known_semantic':int(known.sum()),
                'instance_voxels':int((a['instance_id']>0).sum())})
            previous_version=message['map_version'];previous_source=message['source_index'];last=message
        assert last is not None
        np.savez_compressed(output/'last_received_map.npz',**last['arrays'],frame_id=str(last['source_index']),
            source_timestamp_ns=np.int64(last['source_timestamp_ns']),map_version=np.int64(last['map_version']))
        result.update(passed=True,messages=len(rows),last_source_index=last['source_index'])
    except BaseException:
        result.update(passed=False,error=traceback.format_exc())
    finally:
        (output/'subscriber.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))


def run(args, output):
    from stream_map_output import query_snapshot
    sequence=ScanNetSequence(args.input)
    assert sequence.count>=args.frames and (sequence.dh,sequence.dw)==(480,640)
    baseline_paths=json.loads((ROOT/'manifests/five_rooms_paths.json').read_text())
    baseline=Path(baseline_paths['rooms']['scene0488_00']['mapping'])
    assert args.input.resolve()==Path(json.loads((baseline/'result.json').read_text())['input']['path']).resolve()
    probe=probe_keys(baseline);np.save(output/'query_voxel_indices.npy',probe)
    gpu_keys=torch.tensor(probe,device='cuda',dtype=torch.int64)
    mapping=OnlineMapping(cache_adapter_path=online_adapter_path(),local_adaptation=True)
    instances=OnlineInstances(mapping.state,measured_shape=True)
    sources=output/'runtime_sources';sources.mkdir()
    names=['run_paced_mapping.py','paced_stream.py','stream_map_output.py','online_mapping.py','online_instances.py',
           'online_clearing.py','online_semantic_state.py','online_irsa_direct.py','online_instance_features.py',
           'local_tsdf_adaptation.py','tsdf_local_views.py','rgbd_frame.py','scannet_sequence.py','irsa_frame.py']
    for name in names: shutil.copy2(Path(__file__).with_name(name),sources/name)
    source_hashes={name:sha256(sources/name) for name in names}
    sender_slot,output_slot=LatestSlot(),LatestSlot();sender=None;reader=None;worker=None;subscriber_result={}
    processed=[];rejected=[];rows=[];source_frames=[]
    subset=None
    if args.ids_from:
        prior=json.loads(args.ids_from.read_text());subset=prior['processed_source_indices']
    try:
        worker=IRSADirect(output,(480,640),instances=True)
        model=worker.metadata
        # Warm lazily initialized kernels on a disposable map; real replay still starts empty at RNG seed0.
        tick=time.perf_counter()
        warm_frame,_=next(sequence.frames(1))
        warm_probability,warm_valid,_=worker.predict(warm_frame)
        warm_stats=mapping.update(warm_frame,warm_probability,warm_valid,instance_trace=True)
        warm_instance=worker.instance_output
        instances.update(warm_frame,warm_instance['frame_instance_id'],warm_instance['segments'],
            warm_stats.pop('instance_projection'),descriptors=warm_instance['descriptors'])
        query_snapshot(mapping,instances,gpu_keys)
        del warm_stats,warm_instance,warm_probability,warm_valid,warm_frame,instances,mapping
        mapping=OnlineMapping(cache_adapter_path=online_adapter_path(),local_adaptation=True)
        instances=OnlineInstances(mapping.state,measured_shape=True)
        worker.rng_state=None;worker.sequence=0;worker.instance_output=None
        warmup_seconds=time.perf_counter()-tick
        # Source timestamps and subsequent IRSA random draws are identical to the unpaced baseline.
        if subset is None:
            start_ns=time.perf_counter_ns()+200_000_000
            sender=threading.Thread(target=send_frames,args=(sequence,args.frames,args.rate,sender_slot,output/'sender.jsonl',start_ns,args.missing_pose),name='rgbd-sender')
            sender.start()
        else:
            iterator=((f,i) for f,i in sequence.frames(args.frames) if i['index'] in set(subset))
        reader=threading.Thread(target=subscriber,args=(output_slot,output,subscriber_result),name='map-reader');reader.start()
        while True:
            if subset is None:
                try: packet=sender_slot.get()
                except StopIteration: break
            else:
                try: frame,info=next(iterator)
                except StopIteration: break
                now=time.perf_counter_ns();packet=dict(frame=frame,source_info=info,source_index=info['index'],scheduled_ns=now,published_ns=now,pose_missing=False)
            begin=time.perf_counter_ns()
            try: frame=validate(packet,processed[-1] if processed else -1,source_frames[-1]['timestamp_ns'] if source_frames else -1)
            except ValueError as error:
                rejected.append({'source_index':packet['source_index'],'reason':str(error)});continue
            tick=time.perf_counter();probability,valid,inference=worker.predict(frame);irsa_s=time.perf_counter()-tick
            stats=mapping.update(frame,probability,valid,audit=False,instance_trace=True)
            instance_input=worker.instance_output;projection=stats.pop('instance_projection')
            tick=time.perf_counter()
            instance_stats=instances.update(frame,instance_input['frame_instance_id'],instance_input['segments'],projection,descriptors=instance_input['descriptors'],audit=False)
            torch.cuda.synchronize();instance_s=time.perf_counter()-tick
            committed=time.perf_counter_ns()
            arrays=query_snapshot(mapping,instances,gpu_keys)
            published=time.perf_counter_ns();index=packet['source_index'];version=len(processed)+1
            output_slot.put({'source_index':index,'source_timestamp_ns':frame.timestamp_ns,'map_version':version,
                'scheduled_ns':packet['scheduled_ns'],'published_ns':packet['published_ns'],'output_published_ns':published,'arrays':arrays})
            rows.append(dict(source_index=index,source_timestamp_ns=frame.timestamp_ns,map_version=version,
                scheduled_ns=packet['scheduled_ns'],input_published_ns=packet['published_ns'],begin_ns=begin,
                committed_ns=committed,output_published_ns=published,queue_wait_ms=(begin-packet['published_ns'])/1e6,
                processing_ms=(committed-begin)/1e6,query_publish_ms=(published-committed)/1e6,
                irsa_seconds=irsa_s,instance_seconds=instance_s,mapping_seconds=stats['total_mapping_seconds'],
                input_binding_sha256=inference['input_sha256'],map_arrays_sha256=arrays_digest(arrays),
                cleared_voxels=stats['cleared_voxels'],generation_resets=stats['generation_resets']))
            processed.append(index);source_frames.append(dict(packet['source_info'],camera_to_world=frame.T_map_camera.tolist()))
            if len(processed)%30==0: print(json.dumps({'processed':len(processed),'source_index':index,'rate_hz':args.rate,'queue_wait_ms':rows[-1]['queue_wait_ms']}),flush=True)
        stream_end=time.perf_counter_ns()
        if sender is not None: sender.join(timeout=10);assert not sender.is_alive()
        output_slot.close();reader.join(timeout=10);assert not reader.is_alive() and subscriber_result.get('passed'),subscriber_result
        assert processed and processed[-1]==args.frames-1
        if subset is not None: assert processed==subset
        checkpoint=snapshot(mapping,output,processed[-1],final=True,instances=instances)
        metadata=worker.metadata
    finally:
        sender_slot.close();output_slot.close()
        if sender is not None: sender.join(timeout=10)
        if reader is not None: reader.join(timeout=10)
        if worker is not None: worker.close()
    (output/'processed.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    (output/'frames.json').write_text(json.dumps(source_frames,indent=2))
    assert sorted(processed+sender_slot.replaced+[x['source_index'] for x in rejected])==list(range(args.frames)) if subset is None else True
    result=dict(passed=True,input=sequence.metadata,input_sha256=sha256(args.input),frames=args.frames,wall_rate_hz=args.rate,
        replay_mode='offline_selected_ids' if subset is not None else 'independent_wall_clock_latest_only',
        source_time_policy='Unmodified original synthetic30Hz source timestamps; wall replay10/30Hz is a scheduling test.',
        baseline=str(baseline),processed_source_indices=processed,dropped_source_indices=sender_slot.replaced,rejected=rejected,
        max_pending_inputs=sender_slot.maximum_pending,output_versions_dropped=output_slot.replaced,subscriber=subscriber_result,
        query_voxels=len(probe),output_scope='Atomic read-only query snapshots at fixed baseline-selected voxel positions, not full-map incremental broadcast or ROS.',
        startup_warmup_seconds=warmup_seconds,warmup_isolation='Disposable map discarded; new empty geometry/semantic/instance state; IRSA RNG and sequence reset before actual sender starts.',
        checkpoint=checkpoint,irsa=metadata,source_hashes=source_hashes,worker_exit_code=worker.exit_code,
        stream_finished_ns=stream_end,geometry_policy=mapping.policy.config,
        scope='Same original models and mapping algorithms; bounded in-process thread transport. Full checkpoints happen only after sender/subscriber stop.')
    (output/'result.json').write_text(json.dumps(result,indent=2))
    print('PACED_STREAM_OK '+str(output),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);parser.add_argument('--rate',type=float,default=10)
    parser.add_argument('--frames',type=int,default=300);parser.add_argument('--missing-pose',type=int,nargs='*',default=[]);parser.add_argument('--ids-from',type=Path)
    args=parser.parse_args()
    if not 0<args.rate<=120 or not 6<=args.frames<=300 or not args.input.resolve().is_relative_to(ROOT/'data'):
        parser.error('Use own data and valid rate/count')
    output=ROOT/'runs'/('paced_stream_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'));output.mkdir()
    command={'argv':sys.argv,'started_utc':datetime.now(timezone.utc).isoformat(),'output':str(output)}
    print('PACED_RUN='+str(output),flush=True)
    try: run(args,output);command['exit_code']=0
    except BaseException:
        command['exit_code']=1;(output/'failure.txt').write_text(traceback.format_exc());raise
    finally:
        command['finished_utc']=datetime.now(timezone.utc).isoformat();(output/'command.json').write_text(json.dumps(command,indent=2))
