"""Bounded read-only N8 completion. All inputs are raw map evidence or N7 snapshots."""
import ctypes
from functools import lru_cache
from pathlib import Path
from itertools import product
import torch
from instance_conflicts import publishable


@lru_cache(maxsize=1)
def operator():
    # Build the device library separately from the frozen Python candidate.
    so = Path(__file__).resolve().parents[1]/'native_n8_surface'/'libn8_surface.so'
    lib = ctypes.CDLL(str(so))
    f = lib.surface_links
    f.argtypes = [ctypes.c_void_p]+[ctypes.c_int]*4+[ctypes.c_void_p]*16
    f.restype = ctypes.c_int
    return f


def live_objects(instances):
    result = []
    for gid,obj in instances.objects.items():
        v = obj.get('class_counts')
        if v and publishable(instances,gid,obj):
            result.append((gid,int(min(v,key=lambda k:(-v[k],int(k))))-1))
    return sorted(result)


def enhance(source, instances, keys, occupancy, probability, weight, known, label, ids):
    if not len(keys) or instances is None or abs(source.voxel_size-.04)>1e-6 or not instances.measured_shape:
        return
    live = live_objects(instances)
    if keys.device.type == 'cpu':
        return reference(source, instances, keys, occupancy, probability, weight, known, label, ids, live)
    nb = len(source.block_keys)
    if not nb:return
    if nb >= 1<<22 or len(keys)>=1<<29:
        raise ValueError('N8 query exceeds supported map size')
    size = 1 << (3*nb).bit_length()
    table = torch.full((size,),-1,device=keys.device,dtype=torch.int32)
    lookup = torch.tensor(live,dtype=torch.int64,device=keys.device).reshape(-1,2)
    args = (source._gpu_block_keys,instances.candidate_ids,instances.candidate_counts,instances.other_count,
            source.weight,source.weighted_sum,source.blocked,lookup,table,keys.contiguous(),occupancy,
            probability,weight,known,label,ids)
    i64,fp,b = torch.int64,torch.float32,torch.bool
    types = (i64,i64,fp,fp,fp,fp,b,i64,torch.int32,i64,torch.uint8,fp,fp,b,i64,i64)
    q = len(keys)
    sizes = (3*nb,nb*1536,nb*1536,nb*512,nb*512,nb*10240,nb*512,2*len(live),size,
             3*q,q,20*q,q,q,q,q)
    if any(t.dtype!=typ or t.device!=keys.device or not t.is_contiguous() or t.numel()<sz
           for t,typ,sz in zip(args,types,sizes)):
        raise ValueError('Incompatible N8 tensor layout')
    with torch.cuda.device(keys.device):
        err = operator()(torch.cuda.current_stream(keys.device).cuda_stream,nb,size-1,q,
                         len(live),*(t.data_ptr() for t in args))
    if err:raise RuntimeError('N8 query kernel returned '+str(err))


def reference(source, instances, keys, occ, prob, weight, known, label, ids, live):
    """Small CPU correctness tests. Keep all neighbourhood reads independent of output."""
    live = dict(live)
    delta = [d for d in product((-1,0,1),repeat=3) if any(d)]
    def slot(x,y,z):
        b = source.block_to_slot.get((x//8,y//8,z//8))
        return -1 if b is None else 512*b+(x%8)*64+(y%8)*8+z%8
    def cls(s):
        if s<0 or source.blocked[s] or source.weight[s]<=0:return -1
        return int(source.weighted_sum[s].argmax())
    for i,(x,y,z) in enumerate(keys.tolist()):
        at = slot(x,y,z)
        if occ[i]==1 or ids[i] or (at>=0 and source.blocked[at]):continue
        cl = int(label[i])
        if cl<0:
            ds = [slot(x+a,y+b,z+c) for a,b,c in delta if abs(a)+abs(b)+abs(c)>1]
            ds = [s for s in ds if cls(s)>=0]
            if len(ds)<2 or len({cls(s) for s in ds})!=1:continue
            j = max(ds,key=lambda s:float(source.weight[s]))
            cl=cls(j);label[i]=cl;known[i]=True;weight[i]=source.weight[j]
            prob[i]=source.weighted_sum[j]/source.weight[j]
        if cl<2:continue
        votes=[]
        for a,b,c in delta:
            for t in range(1,7):
                if t*t*(a*a+b*b+c*c)>36:break
                s=slot(x+t*a,y+t*b,z+t*c)
                if cls(s)!=cl:break
                w,j=instances.candidate_counts[s].max(0)
                g=int(instances.candidate_ids[s,j])
                if w<=instances.other_count[s] or g not in live:continue
                if live[g]==cl:votes.append(g)
                break
        if len(votes)>=2 and len(set(votes))==1:ids[i]=votes[0]
