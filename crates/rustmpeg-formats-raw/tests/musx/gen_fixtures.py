#!/usr/bin/env python3
"""Craft the MUSX fixtures used by tests/oracle_mgsts_musx_txd_mtaf.rs.

There is no MUSX muxer in FFmpeg 9.1 and no FATE sample is embedded, so the
files are built from the header logic of libavformat/musx.c:

    "MUSX" u32(0) u32le version u32(0) <version specific body>
    [zero padding] <payload at the data offset>

Versions 4/5/6 read a little-endian type tag, skip 20 bytes and then a data
offset (big-endian for GC__, little-endian for PS2_/XB__). Version 10 fixes
the data offset at 0x800 with PS3_/WII_/XE__/PSP_/PS2_ bodies; version 201
stores its data offset at 24.

Run this from tests/musx/ to (re)write the committed *.musx.hex inputs;
the matching *.ffprobe.txt references are captured separately with:

  ffprobe -f musx -show_format -show_streams -show_packets <file>
"""
import struct


def le32(v):
    return struct.pack('<I', v & 0xFFFFFFFF)


def be32(v):
    return struct.pack('>I', v & 0xFFFFFFFF)


def payload(n, seed=0):
    return bytes(((seed + i) * 53 + 7) & 0xFF for i in range(n))


def musx(version, body=b'', data=b'', offset=0x800):
    b = bytearray(b'MUSX')
    b += le32(0)
    b += le32(version)
    b += le32(0)
    b += body
    if offset is not None and len(b) < offset:
        b += b'\x00' * (offset - len(b))
    b += data
    return bytes(b)


def musx_v10(type_tag, tail=b'', data=b''):
    return musx(10, type_tag + tail, data)


def musx_v6(type_tag, off_field, off=0x800, data=b'', be=False):
    body = type_tag + b'\x00' * 20 + (be32 if be else le32)(off_field)
    return musx(6, body, data, off)


CASES = {}
CASES['musx_v10_ps3_dat4'] = musx_v10(
    b'PS3_', b'\x00' * 44 + b'DAT4' + b'\x00' * 4 + le32(2) + le32(44100),
    data=payload(256 * 3, 1))
CASES['musx_v10_ps3_dat8'] = musx_v10(
    b'PS3_', b'\x00' * 44 + b'DAT8' + b'\x00' * 4 + le32(1) + le32(22050),
    data=payload(32 * 4, 2))
CASES['musx_v10_ps3_other_coding'] = musx_v10(
    b'PS3_', b'\x00' * 44 + b'XXXX', data=payload(64, 3))
CASES['musx_v10_wii_dat4'] = musx_v10(
    b'WII_', b'\x00' * 44 + b'DAT4' + b'\x00' * 4 + le32(2) + le32(32000),
    data=payload(64 * 2, 4))
CASES['musx_v10_wii_bad_coding'] = musx_v10(
    b'WII_', b'\x00' * 44 + b'ZZZZ', data=payload(64, 5))
CASES['musx_v10_xe'] = musx_v10(b'XE__', data=payload(64 * 2, 6))
CASES['musx_v10_psp'] = musx_v10(b'PSP_', data=payload(256 * 2, 7))
CASES['musx_v10_ps2'] = musx_v10(b'PS2_', data=payload(256 * 2, 8))
CASES['musx_v10_unknown_type'] = musx_v10(b'QQ__', data=payload(32, 9))
CASES['musx_v10_ch0'] = musx_v10(
    b'PS3_', b'\x00' * 44 + b'DAT4' + b'\x00' * 4 + le32(0) + le32(44100),
    data=payload(32, 10))
CASES['musx_v201'] = musx(
    201, b'\x00' * 8 + le32(0x800), data=payload(512 * 2, 11))
CASES['musx_v6_gc'] = musx_v6(b'GC__', 0x800, be=True, data=payload(64 * 2, 12))
CASES['musx_v6_ps2'] = musx_v6(b'PS2_', 0x800, data=payload(256 * 2, 13))
CASES['musx_v6_xb'] = musx_v6(b'XB__', 0x800, data=payload(64 * 2, 14))
CASES['musx_v6_unknown'] = musx_v6(b'QQ__', 0x800, data=payload(32, 15))
CASES['musx_bad_version'] = musx(7, data=payload(32, 16))
CASES['musx_offset_mid'] = musx_v6(b'XB__', 0x100, off=0x800, data=payload(64, 17))
CASES['musx_partial'] = musx_v10(b'XE__', data=payload(150, 19))
CASES['musx_short'] = b'MUSX' + b'\x00' * 6


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    with open(name + '.musx.hex', 'w', newline='\n') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))


if __name__ == '__main__':
    for name, data in CASES.items():
        write_hex(name, data)
