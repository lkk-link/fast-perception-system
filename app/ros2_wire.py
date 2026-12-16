"""Bounded, lossless array packets shared by ROS2 Python3.10 and GPU Python3.12.

No pickle, compression, Torch or ROS import. Socket framing adds a uint32 length
around the same payload carried by std_msgs/UInt8MultiArray.
"""
import json
import math
import socket
import struct
import sys

import numpy as np

from map_cube import MAX_SIDE_CELLS

MAX_PACKET = 32 * 1024 * 1024
MAX_HEADER = 256 * 1024
_U32 = struct.Struct('<I')
MAX_MAP_PACKET = MAX_SIDE_CELLS**3 * 132 + MAX_HEADER + _U32.size  # 132 bytes per map voxel.


def _dtype(value):
    dtype = np.dtype(value)
    if dtype.kind not in 'biuf' or dtype.itemsize not in (1, 2, 4, 8) or dtype.hasobject:
        raise ValueError('Only plain numeric/bool arrays are allowed')
    if dtype.byteorder == '>' or (dtype.byteorder == '=' and sys.byteorder != 'little'):
        raise ValueError('Use little-endian array data')
    return dtype


def encode(meta, arrays, *, max_packet=MAX_PACKET):
    if not isinstance(meta, dict) or not isinstance(arrays, dict) or len(arrays) > 64:
        raise ValueError('Expected metadata and named arrays')
    descriptors, parts, offset = [], [], 0
    for name, value in arrays.items():
        if not isinstance(name, str) or not name or len(name) > 128:
            raise ValueError('Invalid array name')
        value = np.ascontiguousarray(value)
        _dtype(value.dtype)
        if value.ndim > 4 or any(n > max_packet for n in value.shape):
            raise ValueError('Invalid array shape')
        descriptors.append(dict(name=name, dtype=value.dtype.str, shape=list(value.shape),
                                offset=offset, nbytes=value.nbytes))
        parts.append(memoryview(value.reshape(-1)).cast('B'))
        offset += value.nbytes
        if offset > max_packet:
            raise ValueError('Packet exceeds its size limit')
    header = json.dumps(dict(version=1, meta=meta, arrays=descriptors),
                        separators=(',', ':'), allow_nan=False).encode('utf-8')
    if not 0 < len(header) <= MAX_HEADER or 4 + len(header) + offset > max_packet:
        raise ValueError('Oversized packet/header')
    return b''.join((_U32.pack(len(header)), header, *parts))


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def decode(payload, *, max_packet=MAX_PACKET):
    if not isinstance(payload, bytes):
        payload = bytes(payload)
    if not 4 <= len(payload) <= max_packet:
        raise ValueError('Invalid packet size')
    header_size = _U32.unpack_from(payload)[0]
    if not 0 < header_size <= MAX_HEADER or 4 + header_size > len(payload):
        raise ValueError('Invalid header size')
    def invalid_constant(value):
        raise ValueError('Non-finite JSON constant: ' + value)
    header = json.loads(payload[4:4 + header_size], object_pairs_hook=_object,
                        parse_constant=invalid_constant)
    if not isinstance(header, dict) or set(header) != {'version', 'meta', 'arrays'}:
        raise ValueError('Invalid packet header')
    if header['version'] != 1 or not isinstance(header['meta'], dict):
        raise ValueError('Invalid packet version/metadata')
    descriptors = header['arrays']
    if not isinstance(descriptors, list) or len(descriptors) > 64:
        raise ValueError('Invalid array list')
    data = memoryview(payload)[4 + header_size:]
    arrays, offset = {}, 0
    for item in descriptors:
        if not isinstance(item, dict) or set(item) != {'name', 'dtype', 'shape', 'offset', 'nbytes'}:
            raise ValueError('Invalid array descriptor')
        name, shape = item['name'], item['shape']
        if not isinstance(name, str) or not name or len(name) > 128 or name in arrays:
            raise ValueError('Invalid/duplicate array name')
        if not isinstance(shape, list) or len(shape) > 4 or any(
                type(n) is not int or not 0 <= n <= max_packet for n in shape):
            raise ValueError('Invalid array shape')
        dtype = _dtype(item['dtype'])
        count = math.prod(shape)
        size = count * dtype.itemsize
        if type(item['offset']) is not int or type(item['nbytes']) is not int or \
                item['offset'] != offset or item['nbytes'] != size or offset + size > len(data):
            raise ValueError('Invalid, overlapping or truncated array range')
        value = np.frombuffer(data, dtype=dtype, count=count, offset=offset).reshape(shape)
        value.setflags(write=False)
        arrays[name] = value
        offset += size
    if offset != len(data):
        raise ValueError('Unexpected trailing bytes')
    return header['meta'], arrays


def send_packet(stream, payload, *, max_packet=MAX_PACKET):
    if not isinstance(payload, bytes) or not 4 <= len(payload) <= max_packet:
        raise ValueError('Invalid outgoing packet')
    stream.sendall(_U32.pack(len(payload)))
    stream.sendall(payload)


def _read_exact(stream, size):
    result = bytearray(size)
    view = memoryview(result)
    offset = 0
    while offset < size:
        received = stream.recv_into(view[offset:])
        if not received:
            raise EOFError('Socket closed before complete packet')
        offset += received
    return bytes(result)


def recv_packet(stream, *, max_packet=MAX_PACKET):
    size = _U32.unpack(_read_exact(stream, 4))[0]
    if not 4 <= size <= max_packet:
        raise ValueError('Invalid socket packet length')
    return _read_exact(stream, size)


def check():
    arrays = {'rgb': np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
              'depth_m': np.arange(6, dtype=np.float32).reshape(2, 3),
              'rgb_valid': np.array([[True, False, True], [False, True, True]]),
              'K': np.eye(3, dtype=np.float32), 'T_map_camera': np.eye(4, dtype=np.float32)}
    meta = dict(kind='frame', source_index=3, source_timestamp_ns=100000000)
    payload = encode(meta, arrays)
    actual, decoded = decode(payload)
    assert actual == meta and set(decoded) == set(arrays)
    for name, value in arrays.items():
        np.testing.assert_array_equal(decoded[name], value)
        assert not decoded[name].flags.writeable
    left, right = socket.socketpair()
    try:
        send_packet(left, payload)
        assert recv_packet(right) == payload
        left.shutdown(socket.SHUT_WR)
        try:
            recv_packet(right)
        except EOFError:
            pass
        else:
            raise AssertionError('EOF accepted')
    finally:
        left.close(); right.close()
    invalid = [payload[:-1], payload + b'!', _U32.pack(MAX_HEADER + 1) + b'{}']
    for value in invalid:
        try:
            decode(value)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError('Malformed packet accepted')
    try:
        encode({'bad': float('nan')}, {})
    except ValueError:
        pass
    else:
        raise AssertionError('NaN metadata accepted')
    return dict(passed=True, lossless_readonly_arrays=True, socket_roundtrip=True,
                truncation_trailing_bytes_oversize_header_and_nan_rejected=True)


if __name__ == '__main__':
    print(json.dumps(check()))
