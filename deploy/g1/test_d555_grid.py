"""CPU-only sensor grid adaptation checks; run in sourced ROS2 Python."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'app'),str(ROOT/'deploy/g1/app')]
from sensor_msgs.msg import Image, CameraInfo
from g1_rgbd_adapter import normalize_grid, camera_info_message, depth_message, image_array

info=CameraInfo();info.width=1280;info.height=720
info.k=[800.,0.,639.5,0.,800.,359.5,0.,0.,1.]
info.d=[0.]*5
out=normalize_grid(camera_info_message(info,False),'camera_info')
assert (out.width,out.height)==(640,480)
np.testing.assert_allclose(np.array(out.k).reshape(3,3),[[400,0,319.5],[0,800*2/3,239.5],[0,0,1]])
msg=Image();msg.width=1280;msg.height=720;msg.encoding='16UC1';msg.step=2560
msg.data=np.full((720,1280),2000,dtype='<u2').tobytes()
depth=normalize_grid(depth_message(msg,.001),'depth')
assert (depth.width,depth.height)==(640,480)
np.testing.assert_allclose(image_array(depth,'32FC1',np.float32,1),2.)
print('D555_GRID_AND_DEPTH_SCALE_CHECK_OK')
