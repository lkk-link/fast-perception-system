"""Finite, read-only Odometry recording. Never creates command publishers."""
from pathlib import Path
from time import monotonic, time_ns
import sys, json, collections
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data

def main():
    path, duration = Path(sys.argv[1]), float(sys.argv[2])
    finished = Path(sys.argv[3]) if len(sys.argv)>3 else None
    path.mkdir(exist_ok=False)
    rclpy.init()
    node = rclpy.create_node('g1_perception_pose_observer')
    topics = ('/Odometry_loc', '/state_estimator/fusion_odom_torso', '/state_estimator/odom_torso')
    streams = {t:(path/(t.split('/')[-1]+'.jsonl')).open('x') for t in topics}
    counts = collections.Counter()
    def save(t, m):
        h, p, q = m.header, m.pose.pose.position, m.pose.pose.orientation
        row = dict(timestamp_ns=h.stamp.sec * 10**9+h.stamp.nanosec, arrival_ns=time_ns(),
                   parent=h.frame_id, child=m.child_frame_id, p=[p.x,p.y,p.z], q=[q.x,q.y,q.z,q.w])
        streams[t].write(json.dumps(row,allow_nan=False)+'\n')
        streams[t].flush()
        counts[t] += 1
    try:
        for t in topics:
            node.create_subscription(Odometry,t,lambda m, topic=t:save(topic,m),qos_profile_sensor_data)
        end=monotonic()+duration
        while rclpy.ok() and monotonic()<end:
            if finished is not None and finished.is_file(): break
            rclpy.spin_once(node,timeout_sec=.1)
        print(json.dumps(dict(counts=counts,topics=[(k,v,node.count_publishers(k)) for k,v in node.get_topic_names_and_types() if any(w in k for w in ('livox','lidar','/Odometry_loc','/servicestate'))])))
    finally:
        for f in streams.values(): f.close()
        node.destroy_node()
        rclpy.shutdown()
if __name__=='__main__': main()
