#!/usr/bin/env python3
"""Regenerate the Microsoft Paint (MSP) oracle fixtures.

Inputs are crafted from libavformat/mspdec.c: a 32-byte header (magic
"DanM"/"LinS", u16 width/height, u16 SAR num/den, 20 skipped bytes, and a
16-bit XOR checksum of the first 24 bytes stored at offset 24) followed by
raw `monob` rows ("DanM") or MSP2 row-size words + compressed rows
("LinS").  Expectations are real ffprobe 9.1 output; `-f msp` is passed
only where the probe score is 0 by design (short or bad-checksum files).
"""

import os
import struct
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))


def msp(magic, w, h, sar_n=1, sar_d=1, pad=20, payload=b"", bad_sum=False):
    data = bytearray(magic + struct.pack("<HHHH", w, h, sar_n, sar_d) + b"\x00" * pad)
    checksum = 0
    for i in range(0, 24, 2):
        checksum ^= struct.unpack_from("<H", data, i)[0]
    if bad_sum:
        checksum ^= 1
    data[24:26] = struct.pack("<H", checksum & 0xFFFF)
    return bytes(data) + payload


FIXTURES = {
    "msp_danm_basic": msp(b"DanM", 16, 8, payload=bytes(range(16))),
    "msp_danm_odd": msp(b"DanM", 13, 9, payload=bytes(range(18)) + b"\xee" * 5),
    "msp_lins_basic": msp(b"LinS", 8, 4,
                          payload=struct.pack("<4H", 2, 3, 1, 4) + bytes(range(10))),
    "msp_lins_row_mismatch": msp(b"LinS", 8, 4, payload=b"\x01\x00\x02\x00"),
    "msp_lins_append_eof": msp(b"LinS", 8, 4, payload=struct.pack("<4H", 2, 3, 1, 4)),
    "msp_lins_append_partial": msp(b"LinS", 8, 4,
                                   payload=struct.pack("<4H", 2, 3, 1, 4) + b"\xab\xcd\xef\x01"),
    "msp_probe_bad_sum": msp(b"DanM", 16, 8, payload=bytes(range(16)), bad_sum=True),
    "msp_short": msp(b"DanM", 16, 8)[:8],
    "msp_empty": b"",
    # 33 bytes so the probe's `buf_size <= 32` early-out does not apply and
    # read_header itself is exercised.
    "msp_danm_zero": msp(b"DanM", 0, 0, payload=b"\x00"),
    "msp_lins_height0": msp(b"LinS", 8, 0, payload=b"\x00"),
}

# Forced format for files whose probe score is 0 by design.
FORCE = {"msp_probe_bad_sum", "msp_short", "msp_empty"}


def hexdump(data):
    return "\n".join(" ".join(f"{b:02x}" for b in data[i:i + 32])
                     for i in range(0, len(data), 32)) + "\n"


for name, data in FIXTURES.items():
    path = os.path.join(HERE, name + ".msp")
    with open(path, "wb") as f:
        f.write(data)
    cmd = ["ffprobe", "-hide_banner"]
    if name in FORCE:
        cmd += ["-f", "msp"]
    cmd += ["-show_format", "-show_streams", "-show_packets", name + ".msp"]
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    with open(os.path.join(HERE, name + ".msp.ffprobe.txt"), "w", newline="\n") as f:
        f.write(p.stdout)
        f.write("[stderr]\n")
        f.write(p.stderr)
        f.write(f"[rc={p.returncode}]\n")
    with open(os.path.join(HERE, name + ".msp.hex"), "w", newline="\n") as f:
        f.write(hexdump(data))
    os.remove(path)
