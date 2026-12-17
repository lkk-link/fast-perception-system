"""Query Unitree robot_state via ROS 2. Only sensor start on explicit request."""
import json, sys, time
import rclpy
from unitree_api.msg import Request, Response
from rclpy.qos import qos_profile_sensor_data

def main():
    rclpy.init(args=[])
    node = rclpy.create_node('g1_check_lidar_service',enable_rosout=False,start_parameter_services=False)
    answers={}
    def recv(m):
        answers[(m.header.identity.id,m.header.identity.api_id)]=m
    sub=node.create_subscription(Response,'/api/robot_state/response',recv,qos_profile_sensor_data)
    pub=node.create_publisher(Request,'/api/robot_state/request',10)
    def spin(predicate,timeout):
        end=time.monotonic()+timeout
        while not predicate() and time.monotonic()<end: rclpy.spin_once(node,timeout_sec=.05)
        return predicate()
    def call(api, params):
        m=Request()
        mid=time.time_ns()
        m.header.identity.id=mid
        m.header.identity.api_id=api
        m.parameter=json.dumps(params)
        pub.publish(m)
        if not spin(lambda:(mid,api) in answers,4): raise TimeoutError(api)
        resp=answers[mid,api]
        print(time.time_ns(),api,resp.header.status.code,resp.data,flush=True)
        if resp.header.status.code!=0: raise RuntimeError(resp.header.status.code)
        return json.loads(resp.data)
    try:
        if not spin(lambda:pub.get_subscription_count() and node.count_publishers('/api/robot_state/response'),6):
            print(pub.get_subscription_count(),node.count_publishers('/api/robot_state/response'),flush=True)
            raise TimeoutError('No robot_state server')
        time.sleep(.4)
        entries=call(1003,{})
        if sys.argv[1:]==['--start-lidar-driver']:
            sensor=[e for e in entries if e['name']=='lidar_driver']
            if len(sensor)!=1 or sensor[0]['status']!=1 or sensor[0]['protect']!=False:
                raise RuntimeError('Expected one stopped, unprotected lidar_driver')
            call(1001,dict(name='lidar_driver',switch=1))
            time.sleep(2)
            call(1003,{})
    finally:
        node.destroy_node()
        rclpy.shutdown()
if __name__=='__main__': main()
