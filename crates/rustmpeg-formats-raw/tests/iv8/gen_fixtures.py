#!/usr/bin/env python3
"""Regenerate the IndigoVision 8000 (iv8) oracle fixtures.

Inputs are crafted from libavformat/iv8.c: a sequence of 16-byte
big-endian records (type, size, flags, packet number, pts, magic) followed
by `size - 12` payload bytes.  Expectations are real ffprobe 9.1 output
with `-fflags noparse` (iv8.c asks demux.c to parse MPEG-4, which would
otherwise rewrite the packets); `-f iv8` is passed for files that do not
start with the probe signature 01 01 03 b8 80 60.
"""

import os
import struct
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))


def iv8rec(type_, payload, flags=0, pts=0, size=None, magic=0x6A13E388):
    if size is None:
        size = 12 + len(payload)
    return struct.pack(">HHHHII", type_, size & 0xFFFF, flags, 0,
                       pts & 0xFFFFFFFF, magic) + payload


FIXTURES = {
    # Starts with 01 01 03 b8 80 60: the probe signature (size 952,
    # flags 0x8060), then a second record ending the frame.
    "iv8_probe": iv8rec(257, bytes(range(256)) * 3 + bytes(range(256))[:172],
                        flags=0x8060, pts=7)
                 + iv8rec(257, b"\xaa\xbb\xcc", flags=0x80, pts=8),
    "iv8_basic": iv8rec(257, b"\x00\x00\x01\xb6" + b"\xde\xad\xbe\xef",
                        flags=0x80, pts=1234),
    "iv8_multi": iv8rec(257, b"\x01\x02\x03\x04", flags=0, pts=100)
                 + iv8rec(257, b"\x05\x06\x07\x08\x09\x0a", flags=0x80, pts=999),
    "iv8_skip258": iv8rec(258, b"\xaa\xbb\xcc", flags=0, pts=5)
                   + iv8rec(257, b"\x11\x22\x33\x44\x55", flags=0x80, pts=77),
    "iv8_other_type": iv8rec(999, b"\x10\x20", flags=0, pts=3)
                      + iv8rec(257, b"\x30\x40\x50", flags=0x80, pts=4),
    "iv8_trunc": iv8rec(257, b"\xaa\xbb\xcc\xdd\xee", size=50, flags=0x80, pts=8),
    "iv8_bad_size": iv8rec(257, b"", size=12, flags=0x80, pts=9),
    "iv8_no_end": iv8rec(257, b"\x01\x02\x03\x04", flags=0, pts=10),
    "iv8_empty": b"",
    "iv8_258_only": iv8rec(258, b"\x01\x02", flags=0, pts=11),
    "iv8_probe_short": b"\x01\x01\x03",
    "iv8_neg_pts": iv8rec(257, b"\x01\x02", flags=0x80, pts=0xFFFFFFF0),
}


def hexdump(data):
    return "\n".join(" ".join(f"{b:02x}" for b in data[i:i + 32])
                     for i in range(0, len(data), 32)) + "\n"


for name, data in FIXTURES.items():
    path = os.path.join(HERE, name + ".iv8")
    with open(path, "wb") as f:
        f.write(data)
    cmd = ["ffprobe", "-hide_banner", "-fflags", "noparse"]
    if name != "iv8_probe":
        cmd += ["-f", "iv8"]
    cmd += ["-show_format", "-show_streams", "-show_packets", name + ".iv8"]
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    with open(os.path.join(HERE, name + ".iv8.ffprobe.txt"), "w", newline="\n") as f:
        f.write(p.stdout)
        f.write("[stderr]\n")
        f.write(p.stderr)
        f.write(f"[rc={p.returncode}]\n")
    with open(os.path.join(HERE, name + ".iv8.hex"), "w", newline="\n") as f:
        f.write(hexdump(data))
    os.remove(path)
