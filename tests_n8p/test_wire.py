"""N7 side-channel and the unchanged G1 wire-field validator, without a ROS master."""
from test_publish import *
import ast
from ros2_wire import encode,decode,MAX_MAP_PACKET
from map_cube import validate_cube
src=root/'deploy/g1/app/ros2_nodes.py'
fn=next(f for f in ast.parse(src.read_text(encoding='utf8')).body if getattr(f,'name',None)=='map_fields')
exec(compile(ast.Module(body=[fn],type_ignores=[]),str(src),'exec'))
n=75**3
data={k:torch.zeros(*size,dtype=t) for k,t,size in [
 ('voxel_indices',torch.long,(n,3)),('occupancy_state',torch.uint8,(n,)),
 ('occupancy_log_odds',torch.float32,(n,)),('occupancy_allocated',torch.bool,(n,)),
 ('geometry_known',torch.bool,(n,)),('semantic_probability',torch.float32,(n,20)),
 ('semantic_weight',torch.float32,(n,)),('semantic_known',torch.bool,(n,)),
 ('semantic_label',torch.long,(n,)),('instance_id',torch.long,(n,))]}
data['semantic_label'].fill_(-1)
data['semantic_label'][:4]=torch.tensor([0,1,4,4])
data['instance_id'][3]=9
data['semantic_known'][:4]=True
data['semantic_weight'][:4]=1
data['semantic_probability'][torch.arange(4),data['semantic_label'][:4]]=1.
data['voxel_indices'][:]=torch.cartesian_prod(*([torch.arange(75)]*3))
from stream_map_output import _publish
out=_publish(data,panoptic_void(data['semantic_label'],data['instance_id']))
meta=dict(kind='map',source_index=1,source_timestamp_ns=1,map_version=1,scheduled_ns=1,
    published_ns=1,output_published_ns=1,cube_lower=[0,0,0],cube_side_cells=75,voxel_size_m=.04)
raw=encode(meta,out,max_packet=MAX_MAP_PACKET)
header,decoded=decode(raw,max_packet=MAX_MAP_PACKET)
assert map_fields(header,decoded)==n
for name in out:np.testing.assert_array_equal(decoded[name],out[name])
assert len(decoded)==10
np.testing.assert_array_equal(out.panoptic_void,panoptic_void(decoded['semantic_label'],decoded['instance_id']))
print('G1 map_fields passed',n,len(raw))
