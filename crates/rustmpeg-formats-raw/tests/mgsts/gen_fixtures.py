#!/usr/bin/env python3
"""Craft the MGSTS fixtures used by tests/oracle_mgsts_musx_txd_mtaf.rs.

There is no MGSTS muxer in FFmpeg 9.1 and no FATE sample is embedded, so the
files are built from the header logic of libavformat/mgsts.c. Big-endian
fields:

    0   u32 0x000E
    4   u32 chunk size (must be 0x50)
    8   u32 unknown
    12  u32 0x0034
    16  12 bytes unknown
    28  u32 frame count (stream nb_frames and duration)
    32  u32 fps as IEEE-754 f32 bits
    36  u32 width
    40  u32 height
    44  12 bytes unknown
    56  u32 codec tag (read big-endian; ff_codec_bmp_tags entries are
        little-endian MKTAGs, so e.g. Cinepak is stored as "divc")
    60  20 bytes unknown

then chunks of `[u32 0][u32 chunk_size][u32 0][u32 payload_size][payload]`
where chunk_size counts the 16-byte chunk header too.

Run this from tests/mgsts/ to (re)write the committed *.mgsts.hex inputs;
the matching *.ffprobe.txt references are captured separately with:

  ffprobe -f mgsts -show_format -show_streams -show_packets <file>
"""
import struct


def be32(v):
    return struct.pack('>I', v & 0xFFFFFFFF)


def f32(v):
    return struct.pack('>f', v)


def payload(n, seed=0):
    return bytes(((seed + i) * 53 + 7) & 0xFF for i in range(n))


def mgsts(frames=2, fps=30.0, width=320, height=200, tag=b'divc',
          chunks=(), hdr_chunk=0x50):
    b = bytearray()
    b += be32(0x000E) + be32(hdr_chunk) + be32(0) + be32(0x0034)
    b += be32(0) * 3
    b += be32(frames)
    b += f32(fps)
    b += be32(width) + be32(height)
    b += b'\x00' * 12
    b += be32(struct.unpack('>I', tag.ljust(4, b'\x00'))[0])
    b += b'\x00' * 20
    assert len(b) == 80, len(b)
    for c in chunks:
        data = c['data']
        pad = c.get('pad', 0)
        csize = c.get('csize', 16 + len(data) + pad)
        b += be32(0) + be32(csize) + be32(0) + be32(c.get('psize', len(data)))
        b += data + b'\x00' * pad
    return bytes(b)


CASES = {}
CASES['mgsts_basic'] = mgsts(
    frames=2, fps=30.0, width=320, height=200,
    chunks=[{'data': payload(100, 1)}, {'data': payload(50, 2)}])
CASES['mgsts_padding'] = mgsts(
    frames=1, fps=25.0, width=16, height=16,
    chunks=[{'data': payload(20, 3), 'pad': 44}])
CASES['mgsts_unknown_tag'] = mgsts(
    frames=1, fps=30.0, width=64, height=64, tag=b'ZZZZ',
    chunks=[{'data': payload(30, 4)}])
CASES['mgsts_tag_case'] = mgsts(
    frames=1, fps=30.0, width=64, height=64, tag=b'DIVC',
    chunks=[{'data': payload(30, 18)}])
CASES['mgsts_fps0'] = mgsts(
    frames=1, fps=0.0, width=64, height=64,
    chunks=[{'data': payload(10, 5)}])
CASES['mgsts_bad_chunk_size'] = mgsts(hdr_chunk=0x40)
CASES['mgsts_short_payload'] = mgsts(
    frames=1, fps=30.0, chunks=[{'data': payload(10, 6), 'psize': 1000}])
CASES['mgsts_trunc'] = mgsts(
    frames=1, fps=30.0, chunks=[{'data': payload(40, 7), 'psize': 100, 'csize': 116}])
CASES['mgsts_empty'] = b''


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    with open(name + '.mgsts.hex', 'w', newline='\n') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))


if __name__ == '__main__':
    for name, data in CASES.items():
        write_hex(name, data)
