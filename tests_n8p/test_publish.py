"""CPU and CUDA tests of packet compatibility and N7 confirmation."""
from pathlib import Path
import sys,torch
import numpy as np
from types import SimpleNamespace as NS
root=Path(__file__).resolve().parent.parent
app=root/'app'
sys.path.insert(0,str(app))
from stream_map_output import _publish
from panoptic_output import panoptic_void,export_panoptic,promote_if_supported
def check(device):
    n=75**3
    data={k:torch.zeros(*size,device=device,dtype=t) for k,t,size in [
        ('voxel_indices',torch.long,(n,3)),('occupancy_state',torch.uint8,(n,)),
        ('occupancy_log_odds',torch.float32,(n,)),('occupancy_allocated',torch.bool,(n,)),
        ('geometry_known',torch.bool,(n,)),('semantic_probability',torch.float32,(n,20)),
        ('semantic_weight',torch.float32,(n,)),('semantic_known',torch.bool,(n,)),
        ('semantic_label',torch.long,(n,)),('instance_id',torch.long,(n,))]}
    labels=data['semantic_label'];ids=data['instance_id']
    labels[:5]=torch.tensor([-1,0,1,4,4],device=device)
    ids[4]=8
    a=_publish(data,panoptic_void(labels,ids))
    assert set(a)==set(data) and len(a)==10 and not a.panoptic_void.flags.writeable
    assert all(np.array_equal(a[k],v.cpu().numpy()) and not a[k].flags.writeable for k,v in data.items())
    np.testing.assert_array_equal(a.panoptic_void[:5],[True,False,False,True,False])
    for _ in range(6):
        labels.add_(1)
        b=_publish(data,panoptic_void(labels,ids))
        assert not np.shares_memory(a['semantic_label'],b['semantic_label'])
        assert not np.shares_memory(a.panoptic_void,b.panoptic_void)
    np.testing.assert_array_equal(a['semantic_label'][:5],[-1,0,1,4,4])
    np.testing.assert_array_equal(a.panoptic_void[:5],[True,False,False,True,False])
    p=export_panoptic(a['semantic_label'][:5],a['instance_id'][:5],np.array([8]),np.array([4]),np.arange(1,21))
    np.testing.assert_array_equal(p,[0,65536,131072,0,5*65536+8])
    tracker=NS(measured_shape=True,semantic_state=NS(voxel_size=.04),_step=17,_support={2:320})
    for n,support,prob,votes,result in [(4,319,.7,4,False),(4,320,.3,4,True),(4,320,.299,4,False),
                                        (4,320,.31,3,False),(3,500,.9,3,False)]:
        tracker._support[2]=support
        obj=dict(confirmed=False,observations=n,class_counts={'5':votes})
        promote_if_supported(tracker,obj,2,'5',prob)
        assert obj['confirmed']==result
    print('PASS',device,n,'10 wire fields, owned snapshots, independent labels, void encoding, track guard')
if __name__=='__main__':check(sys.argv[1] if len(sys.argv)>1 else 'cpu')
