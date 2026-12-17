#!/usr/bin/env python3
"""Craft the WSD fixtures used by tests/oracle_misc_demuxers2.rs.

There is no WSD muxer in FFmpeg 9.1 and no FATE sample is embedded, so the
files are built from the header logic of libavformat/wsddec.c. Big-endian
fields:

    0   8 bytes ("1bit" + 4 unknown)
    8   u8 version (major << 4 | minor)
    9   11 unknown
    20  u32 text offset \\ only for version >= 0x10; older files use the
    24  u32 data offset / fixed 0x80 / 0x800
    28  u32 unknown
    32  u32 SMPTE timecode (24 bits used)
    36  u32 sample rate in bits/s
    40  u32 unknown
    44  u8  channel count (low nibble)
    45  3 unknown
    48  u32 channel assignment mask
    52  16 unknown
    68  u32 emphasis
    text offset + 128*5 + 32*3 + 512*2 fixed-size metadata strings
    data offset + raw DSD payload

Run this from tests/wsd/ to (re)write the committed *.wsd.hex inputs; the
matching *.ffprobe.txt references are captured separately with:

  ffprobe -f wsd -show_format -show_streams -show_packets <file>.wsd
"""
import struct


def rb32(v):
    return struct.pack('>I', v & 0xFFFFFFFF)


def wsd(version=0x10, text=0x80, data=0x800, rate=2822400, channels=2,
        assign=1, timecode=0x01020304, emphasis=0, payload=b'',
        text_area=b'', pad_to=None):
    b = bytearray(b'1bit' + b'\x00' * 4)
    b.append(version)
    b += b'\x00' * 11
    if version < 0x10:
        b += b'\x00' * 8
    else:
        b += rb32(text) + rb32(data)
    b += rb32(0)  # skip 4
    b += rb32(timecode)
    b += rb32(rate)
    b += rb32(0)  # skip 4
    b.append(channels & 0xFF)
    b += b'\x00' * 3
    b += rb32(assign)
    b += b'\x00' * 16
    b += rb32(emphasis)
    assert len(b) == 72, len(b)
    eff_text = text if version >= 0x10 else 0x80
    eff_data = data if version >= 0x10 else 0x800
    target = eff_data if pad_to is None else pad_to
    if len(b) < target:
        b += b'\x00' * (target - len(b))
    # real files pad the metadata area with spaces
    if target > eff_text:
        b[eff_text:target] = b' ' * (target - eff_text)
    if text_area:
        b[eff_text:eff_text + len(text_area)] = text_area
    b += payload
    return bytes(b)


def meta(*fields):
    """Build the metadata area: fixed-size space-padded fields in order."""
    out = b''
    for value, size in fields:
        v = value.encode('latin-1')[:size]
        out += v + b' ' * (size - len(v))
    return out


def payload(n, seed=0):
    return bytes(((seed + i) * 53 + 7) & 0xFF for i in range(n))


CASES = {}
CASES['wsd_v10_stereo'] = wsd(version=0x10, rate=2822400, channels=2, assign=1,
                             payload=payload(3000, 1))
CASES['wsd_v10_partial'] = wsd(version=0x10, rate=2822400, channels=2, assign=1,
                              payload=payload(1100, 2))
CASES['wsd_v10_empty'] = wsd(version=0x10, rate=2822400, channels=2, assign=1,
                            payload=b'')
CASES['wsd_v10_mask51'] = wsd(version=0x10, rate=2822400, channels=6,
                             assign=(1 << 30) | (1 << 2) | (1 << 4) | (1 << 6) |
                                    (1 << 24) | (1 << 26) | (1 << 28),
                             payload=payload(1024, 3))
CASES['wsd_v10_mask_reserved'] = wsd(version=0x10, rate=1411200, channels=3,
                                    assign=(1 << 3) | (1 << 5) | (1 << 7),
                                    payload=payload(64, 4))
CASES['wsd_v10_assign0'] = wsd(version=0x10, rate=1411200, channels=3,
                              assign=0, payload=payload(64, 5))
CASES['wsd_v10_assign_odd'] = wsd(version=0x10, rate=1411200, channels=4,
                                 assign=0b1011, payload=payload(64, 6))
CASES['wsd_old_v09'] = wsd(version=0x09, rate=5644800, channels=1,
                          assign=1, payload=payload(2000, 7))
CASES['wsd_metadata'] = wsd(version=0x10, text=0x80, data=0x800, rate=2822400,
                           channels=2, assign=1,
                           text_area=meta(('My Title', 128), ('', 128),
                                          ('Writer', 128), ('Artist X', 128),
                                          ('Album', 128), ('Rock', 32),
                                          ('2026', 32), ('Here', 32),
                                          ('A comment', 512), ('user1', 512)),
                           payload=payload(128, 8))
CASES['wsd_text_past_eof'] = wsd(version=0x10, text=0x1000, data=0x200,
                                rate=2822400, channels=2, assign=1,
                                payload=payload(128, 9))
CASES['wsd_data_past_eof'] = wsd(version=0x10, text=0x80, data=0x1000,
                                rate=2822400, channels=2, assign=1,
                                payload=b'')
CASES['wsd_ch0'] = wsd(version=0x10, rate=2822400, channels=0, assign=1,
                      payload=payload(64, 11))
CASES['wsd_ch15'] = wsd(version=0x10, rate=2822400, channels=15, assign=1,
                       payload=payload(64, 12))
CASES['wsd_rate0'] = wsd(version=0x10, rate=0, channels=2, assign=1,
                        payload=payload(64, 13))
CASES['wsd_emphasis'] = wsd(version=0x10, rate=2822400, channels=2, assign=1,
                           emphasis=1, payload=payload(64, 14))
# data offset > INT_MAX: avio_seek succeeds but the int return truncates
# negative, so wsd_read_header reports an error.
CASES['wsd_huge_offset'] = wsd(version=0x10, text=0x80, data=0x80000000,
                              rate=2822400, channels=2, assign=1,
                              pad_to=0x100, payload=payload(64, 15))
CASES['wsd_short'] = b'1bit' + b'\x00' * 10
CASES['wsd_probe_rate0'] = wsd(version=0x10, rate=0, channels=2, assign=1)
CASES['wsd_probe_ch0'] = wsd(version=0x10, rate=2822400, channels=0, assign=1)
CASES['wsd_probe_off'] = wsd(version=0x10, text=0x80, data=0x40, rate=2822400,
                            channels=2, assign=1)


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    with open(name + '.wsd.hex', 'w', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    for name, data in CASES.items():
        write_hex(name, data)
