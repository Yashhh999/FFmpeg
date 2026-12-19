#!/usr/bin/env python3
"""Generate Simbiosis IMX fixtures + ffprobe 9.1 references (libavformat/imx.c logic).

Header (24 bytes): "IMAX", u32 frame count, u16 rate, 12 reserved.
Chunks: u32 size, u32 type. 0xAA97 video, 0xAA99 audio, 0xAA98 palette
(u8 r,g,b triples), 0xAAFF end.
"""
import os
import struct
import subprocess

OUT = os.path.dirname(os.path.abspath(__file__))


def hdr(frames=2, rate=15):
    # bytes 10..12 must read as 0x102 for the probe (the first reserved
    # bytes in a real file carry that marker)
    return b"IMAX" + struct.pack("<IH", frames, rate) + b"\x02\x01" + b"\x00" * 10


def chunk(ctype, payload):
    return struct.pack("<II", len(payload), ctype) + payload


def pal(entries):
    return chunk(0xAA98, b"".join(bytes(e) for e in entries))


cases = {}
cases["imx_basic"] = (
    hdr()
    + pal([(0x11, 0x22, 0x33), (0x44, 0x55, 0x66)])
    + chunk(0xAA97, b"\x01\x02\x03\x04")
    + chunk(0xAA99, b"\x10\x11\x12")
    + chunk(0xAA97, b"\x05\x06")
    + struct.pack("<II", 0, 0xAAFF)
)
# audio first, no palette: audio packet is KEY, video packet not KEY
cases["imx_audio_first"] = (
    hdr(frames=1, rate=24)
    + chunk(0xAA99, b"\xaa\xbb")
    + chunk(0xAA97, b"\xcc\xdd\xee")
    + struct.pack("<II", 0, 0xAAFF)
)
# palette chunk then second palette before video: side data keeps the last one
cases["imx_palette_after"] = (
    hdr(frames=1)
    + pal([(1, 2, 3)])
    + pal([(9, 8, 7)])
    + chunk(0xAA97, b"\x42")
    + struct.pack("<II", 0, 0xAAFF)
)
# palette size not a multiple of 3: two bytes stay in the stream and are
# parsed as the next chunk header (upstream behaviour)
cases["imx_pal_remainder"] = (
    hdr(frames=1)
    + chunk(0xAA98, b"\x01\x02\x03\x04\x05")
    + struct.pack("<II", 0, 0xAAFF)
)
cases["imx_bad_palette"] = hdr(frames=1) + chunk(0xAA98, b"\x00" * 769) + struct.pack("<II", 0, 0xAAFF)
cases["imx_bad_type"] = hdr(frames=1) + chunk(0x1234, b"\x00") + struct.pack("<II", 0, 0xAAFF)
cases["imx_bad_header"] = b"IMAX" + struct.pack("<IH", 0, 15) + b"\x00" * 12
cases["imx_trunc_chunk"] = hdr(frames=1) + struct.pack("<II", 10, 0xAA97) + b"\x00\x01"
cases["imx_no_header_rate"] = b"IMAX" + struct.pack("<IH", 1, 0) + b"\x00" * 12

for name, data in cases.items():
    path = os.path.join(OUT, name + ".imx")
    with open(path, "wb") as f:
        f.write(data)
    force = ["-f", "simbiosis_imx"] if name in ("imx_bad_header", "imx_no_header_rate") else []
    r = subprocess.run(
        ["ffprobe", "-v", "error", *force, "-show_format", "-show_streams",
         "-show_packets", "-show_data_hash", "md5", name + ".imx"],
        cwd=OUT, capture_output=True, text=True)
    ref = r.stdout + f"[rc={r.returncode}]\n[stderr]\n" + r.stderr
    with open(path + ".ffprobe.txt", "w", newline="\n") as f:
        f.write(ref)
    with open(path + ".hex", "w") as f:
        f.write(" ".join("%02x" % b for b in data) + "\n")
    print(name, "rc", r.returncode)
