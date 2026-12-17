"""Capture stock D435i synchronized frames on the robot. No motion or ROS calls."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import pyrealsense2 as rs


SERIAL = '335222074405'
WIDTH, HEIGHT, FPS = 640, 480, 15
CSV_KEYS = ['index', 'status', 'color_no', 'depth_no', 'color_ns', 'depth_ns',
            'color_domain', 'depth_domain', 'color_minus_depth_ms',
            'receipt_unix_ns', 'receipt_monotonic_ns', 'receipt_minus_color_ms',
            'valid_fraction', 'min_m', 'median_m', 'max_m']


def intrinsics(profile):
    v = profile.as_video_stream_profile().get_intrinsics()
    return dict(width=v.width, height=v.height, fx=v.fx, fy=v.fy, cx=v.ppx, cy=v.ppy,
                model=str(v.model), coeffs=list(v.coeffs),
                distortion_all_zero=all(c == 0 for c in v.coeffs))


def extrinsics(source, target):
    v = source.get_extrinsics_to(target)
    return dict(rotation_column_major=list(v.rotation), translation_m=list(v.translation))


def dist(values):
    if not values:
        return None
    return dict(min=min(values), median=statistics.median(values), max=max(values))


def capture(out, count, finished=None):
    frames = out / 'frames'
    frames.mkdir()
    report = dict(serial=SERIAL, requested=count, fps=FPS, width=WIDTH, height=HEIGHT,
                  started_unix_ns=time.time_ns(), status='incomplete', saved=0,
                  timestamp_source='color global_time in ns', depth_alignment='color',
                  K_convention='ROS integer pixel centers', errors=[], rejects={},
                  warmup_pairs=0)
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(SERIAL)
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.rgb8, FPS)
    config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    align = rs.align(rs.stream.color)
    started = False
    stamps, deltas, offsets, valid, color_ids, depth_ids = [], [], [], [], [], []
    try:
        profile = pipeline.start(config)
        started = True
        dev = profile.get_device()
        name = dev.get_info(rs.camera_info.name)
        if dev.get_info(rs.camera_info.serial_number) != SERIAL or 'D435I' not in name.upper():
            raise RuntimeError('Unexpected device, refusing capture')
        scale = float(dev.first_depth_sensor().get_depth_scale())
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid depth scale')
        color_p = profile.get_stream(rs.stream.color)
        depth_p = profile.get_stream(rs.stream.depth)
        color = intrinsics(color_p)
        report.update(name=name, firmware=dev.get_info(rs.camera_info.firmware_version),
                      depth_scale_m=scale, color=color, depth=intrinsics(depth_p),
                      depth_to_color=extrinsics(depth_p, color_p),
                      color_to_depth=extrinsics(color_p, depth_p))
        k = np.asarray([[color['fx'], 0, color['cx']], [0, color['fy'], color['cy']],
                        [0, 0, 1]], dtype=np.float64)
        report['K_ros'] = k.tolist()
        last_c, last_d, last_ct, last_dt = -1, -1, -1, -1
        stable_offsets = []
        start = time.monotonic()
        deadline = start + 12
        ready = False
        with (out / 'metadata.csv').open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_KEYS)
            writer.writeheader()
            while len(stamps) < count:
                if finished and finished.is_file():
                    report['stopped_by_source'] = True
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError('Capture deadline' if ready else 'Global time warmup deadline')
                try:
                    pair = pipeline.wait_for_frames(1000)
                except RuntimeError as exc:
                    report['errors'].append(dict(receipt_unix_ns=time.time_ns(), message=str(exc)))
                    if len(report['errors']) >= 4:
                        raise
                    continue
                wall, mono = time.time_ns(), time.monotonic_ns()
                c, d = pair.get_color_frame(), pair.get_depth_frame()
                row = dict(receipt_unix_ns=wall, receipt_monotonic_ns=mono)
                reason = ''
                if not (c and d):
                    reason = 'missing_frame'
                else:
                    cn, dn = c.get_frame_number(), d.get_frame_number()
                    ct = int(round(c.get_timestamp()*1e6))
                    dt = int(round(d.get_timestamp()*1e6))
                    cd, dd = c.get_frame_timestamp_domain(), d.get_frame_timestamp_domain()
                    delta, offset = (ct-dt)/1e6, (wall-ct)/1e6
                    row.update(color_no=cn, depth_no=dn, color_ns=ct, depth_ns=dt,
                               color_domain=str(cd), depth_domain=str(dd),
                               color_minus_depth_ms=delta, receipt_minus_color_ms=offset)
                    if cd != rs.timestamp_domain.global_time or dd != rs.timestamp_domain.global_time:
                        reason = 'not_global_time'
                    elif ct <= 0 or dt <= 0 or abs(offset) > 1000:
                        reason = 'invalid_global_time'
                    elif abs(delta) > 1000/(2*FPS):
                        reason = 'pair_time_mismatch'
                    elif cn <= last_c or dn <= last_d or ct <= last_ct or dt <= last_dt:
                        reason = 'reused_or_stale'
                    else:
                        last_c, last_d, last_ct, last_dt = cn, dn, ct, dt
                if reason:
                    stable_offsets.clear()
                    report['rejects'][reason] = report['rejects'].get(reason, 0) + 1
                    row['status'] = reason
                elif not ready:
                    stable_offsets = (stable_offsets + [offset])[-10:]
                    report['warmup_pairs'] += 1
                    row['status'] = 'warmup'
                    if (len(stable_offsets) == 10 and time.monotonic()-start >= 2.0
                            and max(stable_offsets)-min(stable_offsets) < 75):
                        ready = True
                        report['warmup_s'] = time.monotonic()-start
                        deadline = time.monotonic()+max(10, count/FPS*2+5)
                else:
                    aligned = align.process(pair)
                    depth = aligned.get_depth_frame()
                    if not depth:
                        raise RuntimeError('Aligned depth missing')
                    rgb = np.asanyarray(c.get_data())
                    z16 = np.asanyarray(depth.get_data())
                    if (rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8
                            or z16.shape != (HEIGHT, WIDTH) or z16.dtype != np.uint16):
                        raise ValueError('Unexpected RGB or depth format')
                    depth_m = z16.astype(np.float32)*np.float32(scale)
                    z = depth_m[depth_m > 0]
                    fraction = z.size / float(HEIGHT*WIDTH)
                    index = len(stamps)
                    row.update(index=index, status='saved', valid_fraction=fraction)
                    if z.size:
                        row.update(min_m=float(z.min()), median_m=float(np.median(z)),
                                   max_m=float(z.max()))
                    else:
                        report['errors'].append(dict(index=index, message='No valid depth pixels'))
                    tmp = frames / ('%06d.part' % index)
                    with tmp.open('xb') as f:
                        np.savez(f, rgb=rgb, depth_m=depth_m, K_ros=k, timestamp_ns=np.int64(ct))
                    tmp.rename(tmp.with_suffix('.npz'))
                    stamps.append(ct)
                    deltas.append(abs(delta))
                    offsets.append(offset)
                    valid.append(fraction)
                    color_ids.append(cn)
                    depth_ids.append(dn)
                    report['saved'] = len(stamps)
                writer.writerow(row)
                stream.flush()
        report['status'] = 'complete'
    except BaseException as exc:
        report['errors'].append(dict(receipt_unix_ns=time.time_ns(),
                                     message=type(exc).__name__ + ': ' + str(exc)))
        raise
    finally:
        if started:
            try:
                pipeline.stop()
            except RuntimeError as exc:
                report['errors'].append(dict(message='pipeline.stop: '+str(exc)))
                report['status'] = 'stop_error'
        report.update(ended_unix_ns=time.time_ns(), abs_pair_delta_ms=dist(deltas),
                      receipt_minus_color_ms=dist(offsets), valid_fraction=dist(valid),
                      color_skipped=sum(b-a-1 for a,b in zip(color_ids,color_ids[1:])),
                      depth_skipped=sum(b-a-1 for a,b in zip(depth_ids,depth_ids[1:])))
        if stamps:
            report.update(first_stamp_ns=stamps[0], last_stamp_ns=stamps[-1],
                          saved_domain='global_time')
        if len(stamps)>1:
            report['saved_hz'] = (len(stamps)-1)*1e9/(stamps[-1]-stamps[0])
        result = json.dumps(report, indent=2, allow_nan=False)
        (out / 'summary.json').write_text(result+'\n', encoding='utf-8')
        print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--count', type=int, default=190)
    parser.add_argument('--finished', type=Path)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error('--count must be positive')
    args.out.mkdir(parents=True, exist_ok=False)
    capture(args.out, args.count, args.finished)
