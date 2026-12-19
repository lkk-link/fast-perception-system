"""Run CPU-only fixtures against the real T159-N7 snapshot entry point."""
import sys
from pathlib import Path
import numpy as np
import torch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'app'))
from online_semantic_state import OnlineSemanticState
from online_instances import OnlineInstances
import stream_map_output as stream

def setup():
    state=OnlineSemanticState(.04,'cpu',initial_blocks=1)
    pts=[(-1,0,0),(2,0,0),(2,1,0),(4,0,0),(6,0,0),(8,0,0),
         (10,0,0),(12,0,0),(14,0,0),(16,0,0),(18,0,0),(20,0,0)]
    labels=[4,4,5,4,4,5,4,4,4,4,4,4]
    keys=torch.tensor(pts)
    state.update(keys,torch.eye(20)[labels],1,'test')
    inst=OnlineInstances(state)
    addr,_=state.addresses(keys)
    for slot,gid,cl in zip(addr,[1,1,2,3,4,2,5,6,7,8,0,0],labels):
        if gid:
            inst.objects[gid]={'confirmed':gid!=5,'status':'missing' if gid==6 else 'active',
                               'class_counts':{str(cl+1):3}}
            inst.candidate_ids[slot,0]=gid
            inst.candidate_counts[slot,0]=3
    inst.other_count[addr[8]]=3
    state.clear_ids(addr[9:10])
    state.clear_ids(addr[-1:])
    inst._last_frame_id='test';inst._last_timestamp_ns=1
    return SimpleNamespace(state=state,device=torch.device('cpu'),voxel_size=.04,
               _last_frame_id='test',_last_timestamp_ns=1),inst

def occ(m,positions):
    keys=torch.floor(positions/.04).long()
    free=(keys==torch.tensor([0,0,1])).all(1)|(keys==torch.tensor([1,0,0])).all(1)
    return torch.stack((torch.where(free,-1.,1.),torch.ones(len(keys))),1)

def run():
    torch.set_num_threads(1)
    m,i=setup()
    stream._query_occupancy=occ
    def query(points,inst=i):
        return stream.query_snapshot(m,inst,np.asarray(points,dtype=np.int64).reshape(-1,3))
    def get(x,y=0,z=0):
        a=query([(x,y,z)])
        return int(a['semantic_label'][0]),int(a['instance_id'][0])
    assert get(0)==(4,1) and get(1)==(-1,0) and get(-1)==(4,1)
    assert get(-1,1,1)==(-1,0) and get(-3)==(-1,0)
    assert get(5)==(4,0) and get(8)==(5,2)
    assert get(10)==(4,0) and get(12)==(4,0) and get(14)==(4,0)
    assert get(16)==(-1,0)
    # Populate a labelled cell next to a blocked cell. The latter must stay empty.
    m.state.update(torch.tensor([[19,0,0]]),torch.eye(20)[[4]],2,'test2')
    off=m.state.addresses(torch.tensor([[19,0,0]]))[0]
    i.candidate_ids[off,0]=1;i.candidate_counts[off,0]=2
    assert get(18)==(4,1) and get(20)==(-1,0)
    i.objects[1]['class_counts']={'6':4}
    assert get(18)==(4,0)
    i.objects[1]['class_counts']={'5':4}
    assert query([(0,0,0)],None)['semantic_label'][0]==4
    assert len(query([])['semantic_label'])==0
    before={k:getattr(m.state,k).clone() for k in m.state.fields}
    iv=i.candidate_ids.clone()
    for low,n in [((0,0,0),1),((-3,-2,-1),9),((7,-4,-5),15),((-9,-7,-3),18)]:
        grid=stream.CubeKeys(low,n)
        a=stream.query_snapshot(m,i,grid)
        pts=np.asarray(grid).reshape(-1,3).copy()
        b=query(pts)
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])
            assert not a[k].flags.writeable
        np.testing.assert_allclose(a['semantic_probability'].sum(1),a['semantic_known'].astype(np.float32))
        assert np.array_equal(a['semantic_known'],a['semantic_weight']>0)
        assert np.array_equal(a['semantic_known'],a['semantic_label']>=0)
    assert all(torch.equal(v,getattr(m.state,k)) for k,v in before.items())
    assert torch.equal(i.candidate_ids,iv)
    print('PASS: exact, no cascade, boundaries, blocked, free, class, conflict, publication, dense/sparse, immutable')
if __name__=='__main__':run()
