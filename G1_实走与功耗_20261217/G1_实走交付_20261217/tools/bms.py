"""Read current state of charge via DDS with a deadline."""
import rclpy, time
from unitree_hg.msg import BmsState
from rclpy.qos import qos_profile_sensor_data
rclpy.init()
n = rclpy.create_node('g1_perception_battery_observer')
data=[]
n.create_subscription(BmsState,'/lf/bmsstate',lambda m:data.append(int(m.soc)),qos_profile_sensor_data)
end=time.monotonic()+5
while time.monotonic() < end and not data:
    rclpy.spin_once(n,timeout_sec=0.25)
print(time.strftime('%FT%T%z'),'SOC %',data[:1],flush=True)
n.destroy_node()
rclpy.shutdown()
