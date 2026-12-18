#!/usr/bin/env python3
"""Assemble the NC camera feed fixtures used by
tests/oracle_4xm_mtv_brstm.rs.

nc has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/ncdec.c. Run this from tests/nc/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Packet: 00 00 01 a5 | skipped byte | u16le size | 9 skipped | payload.
The probe checks the magic and (for a full score) the next packet magic at
16 + size.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def nc(payloads):
    out = b""
    for p in payloads:
        out += (b"\x00\x00\x01\xa5" + bytes([0x77]) + struct.pack("<H", len(p))
                + b"\x00" * 9 + p)
    return out


FIXTURES = {
    "nc_basic": nc([bytes(range(20)), bytes(range(20, 40))]),
    # zero size -> AVERROR(EAGAIN) from read_packet
    "nc_size0": (b"\x00\x00\x01\xa5" + b"\x77" + struct.pack("<H", 0)
                 + b"\x00" * 9),
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True, text=True)
    text = r.stdout.replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.replace("\r\n", "\n").strip().splitlines()
        text += f"[rc={r.returncode}]\n"
        if err:
            text += "[stderr=%s]\n" % err[-1].split(": ", 1)[-1]
    return text


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.nc"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        with open(HERE / f"{name}.nc.hex", "w", newline="\n") as f:
            f.write(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.nc.ffprobe.txt").write_text(ref, newline="\n")
        print(f"{name}.nc: {len(data)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
