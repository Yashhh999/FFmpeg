#!/usr/bin/env python3
"""Regenerate the PDV oracle fixtures.

Inputs are crafted from libavformat/pdvdec.c: 16-byte magic, u16 frame
count, u16 zero, u32 frame-rate float bits, u16 width, u16 height, then
(nb_frames + 1) u32 table entries (byte offset << 2 | flags) followed by
the payload.  Expectations are real ffprobe 9.1 output (`-show_format
-show_streams -show_packets`, `-fflags noparse` so demux.c parsers do not
rewrite the packets) plus the system `pdv` muxer output (`ffmpeg -c copy
-max_frames N -f pdv`) for the byte-identical remux checks.
"""

import os
import struct
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
MAGIC = b"Playdate VID\x00\x00\x00\x00"


def f32bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def make(frames, fps=25.0, width=64, height=32, nb_frames=None, entries=None, truncate=None):
    if nb_frames is None:
        nb_frames = len(frames)
    offs = [0]
    for payload, _flags in frames:
        offs.append(offs[-1] + len(payload))
    if entries is None:
        entries = [(offs[i] << 2) | flags for i, (_payload, flags) in enumerate(frames)]
        entries.append(offs[-1] << 2)
    data = bytearray(MAGIC)
    data += struct.pack("<HHIHH", nb_frames & 0xFFFF, 0, f32bits(fps), width, height)
    for entry in entries:
        data += struct.pack("<I", entry & 0xFFFFFFFF)
    for payload, _flags in frames:
        data += payload
    if truncate is not None:
        data = data[:truncate]
    return bytes(data)


FIXTURES = {
    "pdv_basic": make([(b"\x11\x22\x33\x44\x55", 1), (b"\xaa" * 7, 2), (b"\x5a" * 3, 1)]),
    "pdv_no_key": make([(b"\x01" * 4, 2), (b"\x02" * 6, 2)], fps=30.0),
    "pdv_zero_flag": make([(b"\x10" * 4, 1), (b"\x20" * 4, 0), (b"\x30" * 4, 1)]),
    "pdv_empty": make([]),
    "pdv_fps_nan": make([(b"\x77" * 5, 1)], fps=float("nan")),
    "pdv_fps_frac": make([(b"\x77" * 5, 1)], fps=29.97),
    "pdv_trunc_header": make([], nb_frames=2, truncate=20),
    "pdv_beyond": make([(b"\xaa" * 4, 1), (b"\xbb" * 4, 1)],
                       entries=[0 << 2 | 1, 3 << 2 | 1, 100 << 2]),
    "pdv_size_zero": make([(b"\xaa" * 4, 1)], nb_frames=1,
                          entries=[0 << 2 | 1, 0 << 2 | 1, 0]),
}

# Byte-identical remux references: (fixture, max_frames).
REMUX = [("pdv_basic", 4), ("pdv_no_key", 2), ("pdv_zero_flag", 3)]


def hexdump(data):
    return "\n".join(" ".join(f"{b:02x}" for b in data[i:i + 32])
                     for i in range(0, len(data), 32)) + "\n"


def run(cmd, cwd=HERE):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


for name, data in FIXTURES.items():
    path = os.path.join(HERE, name + ".pdv")
    with open(path, "wb") as f:
        f.write(data)
    p = run(["ffprobe", "-hide_banner", "-fflags", "noparse",
             "-show_format", "-show_streams", "-show_packets", name + ".pdv"])
    with open(os.path.join(HERE, name + ".pdv.ffprobe.txt"), "w", newline="\n") as f:
        f.write(p.stdout)
        f.write("[stderr]\n")
        f.write(p.stderr)
        f.write(f"[rc={p.returncode}]\n")
    with open(os.path.join(HERE, name + ".pdv.hex"), "w", newline="\n") as f:
        f.write(hexdump(data))

for name, max_frames in REMUX:
    out = name + ".remux.pdv"
    # -copyinkf keeps leading non-key frames (pdv_no_key has no key frame at
    # all); without it ffmpeg drops them before the muxer sees them.
    p = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "pdv",
             "-i", name + ".pdv", "-c", "copy", "-copyinkf",
             "-max_frames", str(max_frames), "-f", "pdv", out, "-y"])
    if p.returncode != 0:
        raise SystemExit(f"remux {name} failed: {p.stderr}")
    with open(os.path.join(HERE, out), "rb") as f:
        data = f.read()
    os.remove(os.path.join(HERE, out))
    with open(os.path.join(HERE, name + ".remux.pdv.hex"), "w", newline="\n") as f:
        f.write(hexdump(data))

for name in FIXTURES:
    os.remove(os.path.join(HERE, name + ".pdv"))
