"""One pending immutable RGB-D packet: independent pacing, bounded latency, explicit loss."""
import hashlib
import json
from pathlib import Path
import threading
import time
import traceback

import numpy as np
from rgbd_frame import RGBDFrame
from ros2_wire import decode, recv_packet


class LatestSlot:
    """One waiting packet plus one in-flight caller; replacement never blocks a sender."""
    def __init__(self):
        self.condition = threading.Condition()
        self.pending = None
        self.closed = False
        self.error = None
        self.replaced = []
        self.maximum_pending = 0

    def put(self, value):
        with self.condition:
            if self.closed: raise RuntimeError('Slot already closed')
            if self.pending is not None: self.replaced.append(self.pending['source_index'])
            self.pending = value
            self.maximum_pending = 1
            self.condition.notify()

    def get(self):
        with self.condition:
            self.condition.wait_for(lambda: self.pending is not None or self.closed)
            if self.error is not None: raise RuntimeError(self.error)
            if self.pending is None: raise StopIteration
            value, self.pending = self.pending, None
            return value

    def close(self, error=None):
        with self.condition:
            self.closed, self.error = True, error
            self.condition.notify_all()


def frame_packet(frame, info, scheduled_ns, published_ns, *, pose_missing=False):
    return {'source_index': int(info['index']), 'frame': frame, 'source_info': info,
            'scheduled_ns': scheduled_ns, 'published_ns': published_ns, 'pose_missing': pose_missing}


def validate(packet, previous_index=-1, previous_stamp=-1):
    if packet.get('pose_missing'):
        raise ValueError('pose_unavailable')
    frame, index = packet['frame'], packet['source_index']
    if frame is None or frame.T_map_camera is None:
        raise ValueError('pose_unavailable')
    if int(frame.frame_id) != index or index <= previous_index or frame.timestamp_ns <= previous_stamp:
        raise ValueError('out_of_order_or_unbound_frame')
    return frame


def receive_frames(connection, slot, output, result):
    """Read complete frame packets for both live sources and ROS 2 replays."""
    rows = []
    try:
        while True:
            raw = recv_packet(connection)
            received = time.perf_counter_ns()
            meta, arrays = decode(raw)
            if meta['kind'] == 'end':
                result['end'] = meta
                break
            if meta['kind'] != 'frame':
                raise ValueError('Unexpected gateway packet')
            frame = RGBDFrame(str(meta['source_index']), meta['source_timestamp_ns'], **arrays)
            slot.put(dict(meta, frame=frame, worker_received_ns=received))
            rows.append(dict(source_index=meta['source_index'], source_timestamp_ns=frame.timestamp_ns,
                             received_ns=received, queued_ns=time.perf_counter_ns(), packet_bytes=len(raw)))
        result['passed'] = True
    except BaseException:
        result.update(passed=False, error=traceback.format_exc())
    finally:
        slot.close(result.get('error'))
        (output/'worker_input.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))


def send_frames(sequence, count, rate_hz, slot, output, start_ns, missing_pose=()):
    """Decode before each deadline; retain original source time regardless of wall rate."""
    rows = []
    try:
        for frame, info in sequence.frames(count):
            index = info['index']; due = start_ns+round(index*1e9/rate_hz)
            remaining = (due-time.perf_counter_ns())/1e9
            if remaining > 0: time.sleep(remaining)
            now = time.perf_counter_ns()
            slot.put(frame_packet(frame, info, due, now, pose_missing=index in missing_pose))
            rows.append({'source_index': index, 'source_timestamp_ns': None if frame is None else frame.timestamp_ns,
                         'scheduled_ns': due, 'published_ns': now, 'send_lateness_ms': (now-due)/1e6,
                         'pose_missing_injected': index in missing_pose})
        Path(output).write_text(''.join(json.dumps(row)+'\n' for row in rows))
        slot.close()
    except BaseException as error:
        slot.close(repr(error)); raise


def arrays_digest(values):
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        array = np.ascontiguousarray(value)
        digest.update(name.encode()+str(array.dtype).encode()+str(array.shape).encode())
        digest.update(memoryview(array).cast('B'))
    return digest.hexdigest()


def check():
    from types import SimpleNamespace
    slot = LatestSlot();slot.put({'source_index': 0});slot.put({'source_index': 1});slot.close()
    assert slot.get()['source_index'] == 1 and slot.replaced == [0]
    try: slot.get()
    except StopIteration: pass
    else: raise AssertionError('Closed queue did not end')
    frame = SimpleNamespace(frame_id='3',timestamp_ns=100,T_map_camera=np.eye(4))
    packet = frame_packet(frame,{'index':3},0,0)
    assert validate(packet,2,99) is frame
    for invalid in [dict(packet,pose_missing=True),dict(packet,source_index=4)]:
        try: validate(invalid,2,99)
        except ValueError: pass
        else: raise AssertionError('Accepted invalid pose/frame binding')
    slow = LatestSlot(); received=[]
    def producer():
        for i in range(18): slow.put({'source_index':i});time.sleep(.005)
        slow.close()
    thread=threading.Thread(target=producer);thread.start()
    while True:
        try: received.append(slow.get()['source_index']);time.sleep(.018)
        except StopIteration: break
    thread.join(timeout=2)
    assert not thread.is_alive() and received[-1]==17 and slow.replaced
    assert sorted(received+slow.replaced)==list(range(18)) and slow.maximum_pending==1
    return {'passed':True,'end_of_stream_drains_last':True,'pose_and_frame_rejected':True,
            'bounded_overload_and_thread_shutdown':True,'received':received,'dropped':slow.replaced}


if __name__=='__main__': print(json.dumps(check()))
