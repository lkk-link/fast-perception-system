"""CPU oracle and GPU checks of N8 invariants."""
from pathlib import Path
import sys,copy,torch,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from online_semantic_state import OnlineSemanticState
from online_instances import OnlineInstances
from fragment_links import select, links, observe, relabel
from surface_links import enhance, reference, live_objects
from types import SimpleNamespace
def make_obj(g,cls=5):
    return dict(global_id=g,observations=10,status='active',class_counts={str(cls):10},
        last_observed_step=10,confirmed=True,descriptor=[1.,0.],points_world=[[0,0,.01*i] for i in range(12)])
def merge_test():
    t=SimpleNamespace(measured_shape=True,semantic_state=SimpleNamespace(voxel_size=.04),_step=10,
        objects={j:make_obj(j) for j in (1,2,3)},_support={1:300,2:150,3:100})
    for j in range(4):observe(t.objects,[dict(global_id=1,local_id=7)],{7:(2,20.)})
    assert links(t)=={2:1}
    assert relabel(torch.tensor([0,1,2,3]),links(t)).tolist()==[0,1,1,3]
    for k,v in [('split_from',1),('descriptor',[0.,1.]),('confirmed',False),('class_counts',{'8':10}),('points_world',[[2.,0.,0.]]*12)]:
        s=copy.deepcopy(t);s.objects[2][k]=v
        assert not select(s),k
    t.objects[2]['n8_contacts']={'3':[3,80.]}
    assert select(t)=={2:1}
    observe(t.objects,[dict(global_id=1,local_id=1),dict(global_id=2,local_id=2)],{})
    for j in range(9):observe(t.objects,[dict(global_id=1,local_id=7)],{7:(2,20.)})
    assert select(t)=={3:2}
    print('PASS coexistence, non-transitive, same-class, weak/appearance/split/space veto, existing vote preservation')
def surface_test(device):
    torch.manual_seed(9)
    s=OnlineSemanticState(.04,device=device,initial_blocks=1)
    pts=[[1,1,0],[-1,1,0],[11,1,0],[9,1,0],[21,1,0],[19,1,0],[31,1,0],[29,1,0],[30,0,0]]
    lab=[4,4,4,5,4,4,4,4,4]
    votes=[1,1,1,0,1,1,1,1,0]
    for x in [40,60,80]:
        for j in range(1,5):
            pts.extend([[x,j,0],[x,0,j]])
            lab.extend([4,5 if x==80 and j==2 else 4])
            votes.extend([1 if j==4 else 0,(2 if x==60 else 1) if j==4 else 0])
    rng=np.random.default_rng(110)
    for a in np.unique(rng.integers([-19,-19,-60],[18,18,-48],size=(580,3)),axis=0):
        pts.append(a.tolist());lab.append(int(rng.choice([0,4,4,5])));votes.append(int(rng.integers(0,4)))
    p=torch.tensor(pts,device=device)
    s.update(p,torch.eye(20,device=device)[lab],1,'a')
    obj=OnlineInstances(s,measured_shape=True); obj._step=10
    obj.objects={1:make_obj(1),2:make_obj(2),3:make_obj(3,6)}
    slots,_=s.addresses(p)
    obj.candidate_ids[slots,0]=torch.tensor(votes,device=device)
    obj.candidate_counts[slots,0]=3.
    s.clear_ids(slots[8:9])
    q=[[n,0,0] for n in (0,10,20,30,40,60,80,100)]
    q+=rng.integers([-19,-19,-61],[18,18,-47],size=(1000,3)).tolist()
    keys=torch.tensor(q,device=device)
    n=len(keys)
    occ=torch.zeros(n,dtype=torch.uint8,device=device);occ[2]=1
    ids=torch.zeros(n,dtype=torch.int64,device=device);ids[7]=2
    cl=torch.full((n,),-1,dtype=torch.int64,device=device);cl[4:8]=4
    def out():return [torch.zeros((n,20),device=device),torch.zeros(n,device=device),cl>=0,cl.clone(),ids.clone()]
    first,second=out(),out()
    reference(s,obj,keys,occ,*first,live_objects(obj))
    original=obj.candidate_ids.clone()
    enhance(s,obj,keys,occ,*second)
    for a,b in zip(first,second):torch.testing.assert_close(a,b)
    assert second[-1][:8].tolist()==[1,0,0,0,1,0,0,2]
    assert second[-2][:4].tolist()==[4,-1,-1,-1]
    assert torch.equal(original,obj.candidate_ids)
    print('PASS',device,n,'oracle, donor conflict, free, cleared, missing, class barrier, positive ID')
if __name__=='__main__':
    torch.set_num_threads(1)
    merge_test()
    surface_test(sys.argv[1] if len(sys.argv)>1 else 'cpu')
