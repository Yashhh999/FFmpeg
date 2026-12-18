#!/usr/bin/env python3
"""Craft the MTAF fixtures used by tests/oracle_mgsts_musx_txd_mtaf.rs.

There is no MTAF muxer in FFmpeg 9.1 and no FATE sample is embedded, so the
files are built from the header logic of libavformat/mtaf.c:

    0x00  "MTAF"
    0x40  "HEAD"
    0x5c  u32le duration
    0x60  u8 unknown
    0x61  u8 stream count (channels = 2 * count)
    0x800 payload, read in block_align = 0x110 * channels / 2 chunks

Run this from tests/mtaf/ to (re)write the committed *.mtaf.hex inputs;
the matching *.ffprobe.txt references are captured separately with:

  ffprobe -f mtaf -show_format -show_streams -show_packets <file>
"""
import struct


def le32(v):
    return struct.pack('<I', v & 0xFFFFFFFF)


def payload(n, seed=0):
    return bytes(((seed + i) * 53 + 7) & 0xFF for i in range(n))


def mtaf(streams=1, duration=1234, data=b'', data_off=0x800):
    b = bytearray(b'MTAF')
    b += b'\x00' * (0x40 - 4)
    b += b'HEAD'
    b += b'\x00' * (0x5c - 0x44)
    b += le32(duration)
    b += b'\x00'
    b.append(streams & 0xFF)
    if len(b) < data_off:
        b += b'\x00' * (data_off - len(b))
    b += data
    return bytes(b)


CASES = {}
CASES['mtaf_basic'] = mtaf(streams=1, duration=4800, data=payload(0x110, 1))
CASES['mtaf_2streams'] = mtaf(streams=2, duration=9600, data=payload(0x220, 2))
CASES['mtaf_count0'] = mtaf(streams=0, duration=1, data=payload(16, 3))
CASES['mtaf_trunc'] = mtaf(streams=1, duration=10, data=payload(0x110 - 40, 4))
CASES['mtaf_partial'] = mtaf(streams=1, duration=10, data=payload(0x110 + 50, 5))
CASES['mtaf_empty'] = b''


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    with open(name + '.mtaf.hex', 'w', newline='\n') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))


if __name__ == '__main__':
    for name, data in CASES.items():
        write_hex(name, data)
