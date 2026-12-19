#!/usr/bin/env python3
"""Craft the LAF fixtures used by tests/oracle_laf_ico.rs.

There is no LAF muxer in FFmpeg 9.1, so every file is built from the header
logic of libavformat/lafdec.c:

    0    9 bytes "LIMITLESS"
    9    u32be   MKBETAG('H','E','A','D')
    13   u8      quality (0 = u8, 1 = s16le, 2 = f32le, 3 = s24le)
    14   u8      mode
    15   u32le   stream count
         per stream: f32le vertical, f32le horizontal, u8 lfe
         u32le   sample rate
         u64le   duration (divided by the stream count)
    then data blocks: bitmask byte(s), then for each sample the stored
    streams' samples interleaved.

Run this from tests/laf/ to (re)write the committed *.hex inputs and
*.ffprobe.txt references (ffprobe 9.1 on PATH).
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def f32(v):
    return struct.pack('<f', v)


def laf(streams, quality=1, mode=0, sample_rate=8000, duration=8000,
        blocks=(), magic=b'LIMITLESS', head=b'HEAD'):
    b = bytearray(magic + head)
    b += bytes([quality, mode])
    b += struct.pack('<I', len(streams))
    for vert, horiz, lfe in streams:
        b += f32(vert) + f32(horiz) + bytes([lfe])
    b += struct.pack('<I', sample_rate)
    b += struct.pack('<Q', duration)
    bpp = {0: 1, 1: 2, 2: 4, 3: 3}.get(quality, 2)
    for mask, samples in blocks:
        b += bytes([mask])
        b += samples
    return bytes(b)


def block(samples_per_stream, stored, seed, bpp):
    """Interleaved samples for the stored streams of one block."""
    out = bytearray()
    for n in range(samples_per_stream):
        for k, s in enumerate(stored):
            v = (seed + n * 7 + k * 31) & ((1 << (8 * bpp)) - 1)
            out += v.to_bytes(bpp, 'little')
    return bytes(out)


def capture(path, extra=()):
    args = ["ffprobe", "-hide_banner", *extra, "-show_format", "-show_streams",
            "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


FIXTURES = {
    # one mono stream, one full block of s16 samples
    "laf_basic": laf([(0.0, 0.0, 0)], sample_rate=800,
                   duration=800, blocks=[(0b1, block(800, [0], 3, 2))]),
    # two streams: front left / front right, two blocks
    "laf_stereo": laf([(0.0, -30.0, 0), (0.0, 30.0, 0)], sample_rate=200,
                      duration=800,
                      blocks=[(0b11, block(200, [0, 1], 1, 2)),
                              (0b11, block(200, [0, 1], 11, 2))]),
    # lfe + front center + unknown position (mono fallback), sparse blocks
    "laf_sparse": laf([(0.0, 0.0, 1), (0.0, 0.0, 0), (45.0, 12.0, 0)],
                      sample_rate=100, duration=600,
                      blocks=[(0b101, block(100, [0, 2], 5, 2)),
                              (0b010, block(100, [1], 6, 2)),
                              (0b111, block(100, [0, 1, 2], 7, 2))]),
    # quality 0: unsigned 8-bit
    "laf_u8": laf([(0.0, 0.0, 0)], quality=0, sample_rate=64, duration=128,
                  blocks=[(0b1, block(64, [0], 9, 1)),
                          (0b1, block(64, [0], 10, 1))]),
    # quality 2: float 32
    "laf_f32": laf([(0.0, -110.0, 0), (0.0, 110.0, 0)], quality=2,
                   sample_rate=32, duration=64,
                   blocks=[(0b11, block(32, [0, 1], 13, 4))]),
    # quality 3: signed 24-bit
    "laf_s24": laf([(0.0, 30.0, 0)], quality=3, sample_rate=16, duration=32,
                   blocks=[(0b1, block(16, [0], 17, 3))]),
    # header only: first packet read hits EOF while reading the bitmask
    "laf_no_blocks": laf([(0.0, 0.0, 0)], sample_rate=8, duration=8),
    # a block that stores no stream at all -> AVERROR_INVALIDDATA
    "laf_zero_stored": laf([(0.0, 0.0, 0)], sample_rate=8, duration=8,
                           blocks=[(0b0, b'')]),
    # short block data -> ffio_read_size invalid data
    "laf_trunc_block": laf([(0.0, 0.0, 0)], sample_rate=8, duration=8,
                           blocks=[(0b1, b'\x01\x02\x03')]),
    # invalid header fields
    "laf_bad_quality": laf([(0.0, 0.0, 0)], quality=4),
    "laf_bad_mode": laf([(0.0, 0.0, 0)], mode=2),
    "laf_count0": laf([]),
    "laf_count_big": laf([(0.0, 0.0, 0)] * 4097),
    "laf_rate0": laf([(0.0, 0.0, 0)], sample_rate=0, duration=8),
    "laf_rate_huge": laf([(0.0, 0.0, 0)], sample_rate=0x40000000, duration=8),
    "laf_bad_magic": laf([(0.0, 0.0, 0)], magic=b'LIMITLESX'),
    "laf_bad_head": laf([(0.0, 0.0, 0)], head=b'HEAE'),
    "laf_short": b'LIMITLESSHEAD\x01',
}


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    (HERE / (name + '.laf.hex')).write_text('\n'.join(lines) + ('\n' if lines else ''),
                                           newline='\n')


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.laf"
        path.write_bytes(data)
        write_hex(name, data)
        ref = capture(path, extra=("-f", "laf"))
        (HERE / f"{name}.laf.ffprobe.txt").write_text(ref, newline='\n')
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.laf: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
