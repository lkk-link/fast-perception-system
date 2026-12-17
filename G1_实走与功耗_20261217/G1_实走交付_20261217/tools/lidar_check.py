"""Eight-second ROS 2 sensor subscriber. Output one JSON record, no control actions."""
import json
import math
import statistics
import struct
import time


def stats(values):
    values = [v for v in values if math.isfinite(v)]
    if not values:
        return None
    return dict(min=min(values), median=statistics.median(values),
                mean=statistics.mean(values), max=max(values))


def describe_cloud(m):
    n = int(m.width * m.height)
    result = dict(points=n, point_step=m.point_step, row_step=m.row_step,
                  width=m.width, height=m.height, is_bigendian=m.is_bigendian,
                  fields=[dict(name=f.name, offset=f.offset, type=f.datatype, count=f.count)
                          for f in m.fields])
    for f in m.fields:
        if f.name not in ('time', 't', 'timestamp', 'offset_time'):
            continue
        if not (1 <= f.datatype <= 8 and f.count == 1 and n):
            continue
        decoder = struct.Struct(('>' if m.is_bigendian else '<') + 'bBhHiIfd'[f.datatype-1])
        if (f.offset + decoder.size > m.point_step or m.row_step < m.width*m.point_step
                or m.height*m.row_step > len(m.data)):
            result['malformed_data'] = True
            continue
        stride = max(1, math.ceil(n/50000))
        data = memoryview(m.data)
        def point_time(index):
            row, column = divmod(index, m.width)
            return decoder.unpack_from(data, row*m.row_step + column*m.point_step + f.offset)[0]
        vals = [point_time(i) for i in range(0, n, stride)]
        if (n-1) % stride:
            vals.append(point_time(n-1))
        result['point_time_raw'] = dict(field=f.name, stride=stride, samples=len(vals),
                                        range=stats(vals), first=vals[0], last=vals[-1])
        break
    return result


class Stream:
    def __init__(self, name):
        self.name, self.stamps, self.recv, self.offsets = name, [], [], []
        self.frames, self.norms, self.imu, self.counts, self.cloud = set(), [], [], [], None
        self.positions = []

    def receive(self, m):
        now, wall = time.monotonic_ns(), time.time_ns()
        t = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
        self.stamps.append(t)
        self.recv.append(now)
        self.offsets.append((wall-t)/1e6)
        self.frames.add((m.header.frame_id, getattr(m, 'child_frame_id', '')))
        if self.name == 'cloud':
            self.counts.append(m.width*m.height)
            if not self.cloud or not self.cloud['points']:
                self.cloud = describe_cloud(m)
            return
        if self.name == 'imu':
            self.imu.append([getattr(v, k) for v in (m.linear_acceleration, m.angular_velocity)
                             for k in ('x', 'y', 'z')])
            q = m.orientation
        else:
            p, q = m.pose.pose.position, m.pose.pose.orientation
            self.positions.append([p.x, p.y, p.z])
        self.norms.append(math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w))

    def report(self):
        def frequency(t):
            return (len(t)-1)*1e9/(t[-1]-t[0]) if len(t)>1 and t[-1]>t[0] else None
        t = self.stamps
        dt = [(b-a)/1e6 for a,b in zip(t,t[1:])]
        d = dict(messages=len(t), frames=sorted(self.frames),
                 first_stamp_ns=t[0] if t else None, last_stamp_ns=t[-1] if t else None,
                 stamp_delta_ms=stats(dt), nonincreasing=sum(x<=0 for x in dt),
                 zero_stamps=t.count(0), stamp_hz=frequency(t), receipt_hz=frequency(self.recv),
                 receipt_wall_minus_stamp_ms=stats(self.offsets))
        if self.name != 'cloud':
            d['quaternion_norm'] = stats(self.norms)
        if self.imu:
            mean = [statistics.mean(col) for col in zip(*self.imu)]
            d.update(accel_xyz_mean=mean[:3], gyro_xyz_mean=mean[3:],
                     accel_mean_norm=math.sqrt(sum(v*v for v in mean[:3])))
        if self.positions:
            d.update(first_position=self.positions[0], last_position=self.positions[-1])
        if self.counts:
            d.update(points=stats(self.counts), first_nonempty_cloud=self.cloud)
        return d


def clean(v):
    if isinstance(v, dict):
        return {k:clean(x) for k,x in v.items()}
    if isinstance(v, (list,tuple)):
        return [clean(x) for x in v]
    return None if isinstance(v,float) and not math.isfinite(v) else v


def main():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, PointCloud2
    from nav_msgs.msg import Odometry
    specs = {'imu':(Imu, '/utlidar/imu_livox_mid360'),
             'cloud':(PointCloud2, '/utlidar/cloud_livox_mid360'),
             'odom':(Odometry, '/Odometry_loc')}
    rclpy.init(args=[])
    node = rclpy.create_node('g1_lidar_rx_check', enable_rosout=False, start_parameter_services=False)
    streams = {k:Stream(k) for k in specs}
    result = {'start_unix_ns':time.time_ns()}
    try:
        for k,(cls,topic) in specs.items():
            node.create_subscription(cls, topic, streams[k].receive, qos_profile_sensor_data)
        start = time.monotonic()
        while rclpy.ok():
            remaining = start+8-time.monotonic()
            if remaining <= 0:
                break
            rclpy.spin_once(node, timeout_sec=min(remaining, 0.1))
        result['elapsed_s'] = time.monotonic()-start
        for k,(_,topic) in specs.items():
            result[k] = dict(topic=topic, publishers=node.count_publishers(topic), **streams[k].report())
        result['last_stamp_differences_ms'] = {
            a+'_minus_'+b:(streams[a].stamps[-1]-streams[b].stamps[-1])/1e6
            for a,b in [('imu','cloud'),('odom','cloud'),('odom','imu')]
            if streams[a].stamps and streams[b].stamps}
        print(json.dumps(clean(result), allow_nan=False), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
