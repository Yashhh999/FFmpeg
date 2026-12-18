#!/usr/bin/env python3
"""Craft the TXD fixtures used by tests/oracle_mgsts_musx_txd_mtaf.rs.

There is no TXD muxer in FFmpeg 9.1 and no FATE sample is embedded, so the
files are built from the chunk logic of libavformat/txd.c:

    [u32le id][u32le size][u32le marker][size payload bytes] ...

The probe wants id 0x16 (file) with marker 0x1803ffff or 0x1003ffff. Ids
0x16 (file) and 0x15 (texture) are containers that are skipped, 0x03
(extra) is skipped, and 0x01 (info / texture data) is skipped when its size
is at most 100 - larger ones become packets.

Run this from tests/txd/ to (re)write the committed *.txd.hex inputs;
the matching *.ffprobe.txt references are captured separately with:

  ffprobe -f txd -show_format -show_streams -show_packets <file>
"""
import struct


def le32(v):
    return struct.pack('<I', v & 0xFFFFFFFF)


def payload(n, seed=0):
    return bytes(((seed + i) * 53 + 7) & 0xFF for i in range(n))


def chunk(cid, data, marker=0x1803ffff, size=None):
    return le32(cid) + le32(len(data) if size is None else size) + le32(marker) + data


CASES = {}
CASES['txd_basic'] = b''.join([
    chunk(0x16, b''),
    chunk(0x15, b''),
    chunk(0x01, payload(20, 1)),     # <= 100: skipped
    chunk(0x01, payload(200, 2)),    # > 100: packet
    chunk(0x01, payload(120, 3)),    # > 100: packet
])
CASES['txd_extra'] = b''.join([
    chunk(0x16, b''),
    chunk(0x03, payload(40, 4)),     # extra: skipped
    chunk(0x15, b''),
    chunk(0x01, payload(101, 5)),
])
CASES['txd_bad_marker'] = chunk(0x16, b'', marker=0x12345678)
CASES['txd_unknown_id'] = b''.join([
    chunk(0x16, b''),
    chunk(0x42, payload(10, 6)),
])
CASES['txd_marker2'] = b''.join([
    chunk(0x16, b'', marker=0x1003ffff),
    chunk(0x01, payload(150, 7), marker=0x1003ffff),
])
CASES['txd_trunc'] = b''.join([
    chunk(0x16, b''),
    chunk(0x01, payload(30, 8), size=300),
])
CASES['txd_empty'] = b''


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    with open(name + '.txd.hex', 'w', newline='\n') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))


if __name__ == '__main__':
    for name, data in CASES.items():
        write_hex(name, data)
