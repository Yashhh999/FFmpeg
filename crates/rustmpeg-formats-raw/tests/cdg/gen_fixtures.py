#!/usr/bin/env python3
"""Generate the CDG fixtures used by tests/oracle_cdg_aptx_sdr2.rs.

Files are crafted from libavformat/cdg.c (FFmpeg 9.1): a CD+G file is a
sequence of 24-byte packets whose first byte, masked with 0x3F, is either the
command byte 0x09 or 0. There is no header. The probe score is one point per
leading command packet (capped at AVPROBE_SCORE_MAX), and returns 0 as soon
as a packet starts with anything else.

Run this from tests/cdg/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
FORCED = {"cdg_bad_cmd", "cdg_empty", "cdg_short_first"}


def pkt(b0, b1=0, b5=0, fill=0):
    return bytes([b0, b1, 0, 0, 0, b5]) + bytes([fill]) * 18


FIXTURES = {
    "cdg_basic": pkt(0x09, 0x01, 0x00) + pkt(0x09, 0x02, 0x01)
    + pkt(0x09, 0x01, 0x00) + pkt(0x09, 0x09, 0x0F),
    "cdg_zero_cmd": pkt(0x00) + pkt(0x09, 0x01, 0x00) + pkt(0x09, 0x01, 0x00),
    "cdg_partial": pkt(0x09, 0x01, 0x00) + b"\x09\x01\x00",
    "cdg_short_first": b"\x09\x01\x00",
    "cdg_bad_cmd": pkt(0x09, 0x01, 0x00) + pkt(0x08, 0x01, 0x00),
    "cdg_empty": b"",
}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if force:
        args += ["-f", "cdg"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    out = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")

    packets, streams, formats = [], [], []
    cur = None
    pkt = []
    for line in out.splitlines():
        if line == "[STREAM]":
            cur = []
            streams.append(cur)
        elif line == "[/STREAM]":
            cur = None
        elif line == "[FORMAT]":
            cur = []
            formats.append(cur)
        elif line == "[/FORMAT]":
            cur = None
        elif line == "[PACKET]":
            pkt = []
        elif line == "[/PACKET]":
            packets.append(pkt)
            pkt = []
        elif cur is not None:
            cur.append(line)
        elif pkt or line.strip():
            pkt.append(line)
    text = ""
    for p in packets:
        text += "[PACKET]\n" + "\n".join(p) + "\n[/PACKET]\n"
    for s in streams:
        text += "[STREAM]\n" + "\n".join(s) + "\n[/STREAM]\n"
    for f in formats:
        text += "[FORMAT]\n" + "\n".join(f) + "\n[/FORMAT]\n"
    text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.cdg"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.cdg.hex").write_text(hextext + ("\n" if data else ""))
        ref = capture(path, name in FORCED)
        (HERE / f"{name}.cdg.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.cdg: {len(data)} bytes, force={name in FORCED}, "
              f"ffprobe rc={rc}, packets={ref.count('[PACKET]')}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
