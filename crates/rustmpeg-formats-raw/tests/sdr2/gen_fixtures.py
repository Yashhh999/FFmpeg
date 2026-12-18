#!/usr/bin/env python3
"""Generate the SDR2 fixtures used by tests/oracle_cdg_aptx_sdr2.rs.

Files are crafted from libavformat/sdr2.c (FFmpeg 9.1), little-endian:

    [0..4)    "SRA\\x01"              (probe magic)
    [0..20)   skipped                (fps/width/height are read at 20/24/28)
    [20..24)  video frame rate
    [24..28)  video width
    [28..32)  video height
    [32..168) skipped up to FIRST = 0xA8

Packet records: [flags:u32][4 skipped][next:u32][6 skipped][is_video:u32]
[30 skipped][payload: next-52 bytes]. The first record at 0xA8 gets 24 bytes
of SPS/PPS prepended. There is no EOF check: a zero record header at the end
of the file yields AVERROR_INVALIDDATA.

References are captured with `-fflags noparse`: sdr2.c sets
AVSTREAM_PARSE_FULL on the H.264 stream, and noparse exposes the raw packets
the demuxer returns (the Rust port has no parser).

Run this from tests/sdr2/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
FORCED = {"sdr2_hdr_short", "sdr2_empty"}
FIRST = 0xA8


def le32(v):
    return struct.pack("<I", v & 0xFFFFFFFF)


def header(fps, width, height):
    out = b"SRA\x01" + bytes(16) + le32(fps) + le32(width) + le32(height)
    assert len(out) == 32
    return out + bytes(FIRST - len(out))


def rec(payload, is_video, flags=0, next_override=None):
    nxt = 52 + len(payload) if next_override is None else next_override
    out = (le32(flags) + bytes(4) + le32(nxt) + bytes(6) + le32(is_video)
           + bytes(30))
    assert len(out) == 52
    return out + payload


def h264ish(n, seed=0x41):
    # 00 00 00 01 NAL start code + filler (intentionally not a real stream:
    # the demuxer never parses H.264; ffprobe is only used with noparse).
    return b"\x00\x00\x00\x01" + bytes(((seed + 7 * i) & 0xFF) for i in range(n))


FIXTURES = {
    "sdr2_basic": header(25, 320, 240)
    + rec(h264ish(28), 1, 0x1000)
    + rec(bytes(range(16)), 0, 0x1000)
    + rec(h264ish(11, 0x60), 1, 0),
    "sdr2_audio_only": header(30, 640, 480)
    + rec(bytes(range(10)), 0)
    + rec(bytes(range(10, 20)), 0, 0x1000),
    "sdr2_no_key": header(25, 320, 240)
    + rec(h264ish(8), 1, 0)
    + rec(h264ish(9, 0x55), 1, 0x1000),
    "sdr2_bad_next": header(25, 320, 240) + rec(b"x", 1, next_override=52),
    "sdr2_trunc_first": header(25, 320, 240)
    + rec(b"", 1, 0x1000, next_override=100) + b"\x10" * 10,
    "sdr2_trunc_nonfirst": header(25, 320, 240)
    + rec(b"abc", 0, 0x1000) + rec(b"", 0, 0, next_override=100) + b"\x20" * 10,
    "sdr2_hdr_short": b"SRA\x01" + bytes(6),
    "sdr2_empty": b"",
    "sdr2_fps0": header(0, 320, 240) + rec(b"abcd", 0),
    "sdr2_huge_fps": header(0x80000000, 320, 240) + rec(b"abcd", 0),
}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-fflags", "noparse",
            "-show_format", "-show_streams", "-show_packets"]
    if force:
        args += ["-f", "sdr2"]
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
        path = HERE / f"{name}.sdr2"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.sdr2.hex").write_text(hextext + ("\n" if data else ""))
        ref = capture(path, name in FORCED)
        (HERE / f"{name}.sdr2.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.sdr2: {len(data)} bytes, force={name in FORCED}, "
              f"ffprobe rc={rc}, packets={ref.count('[PACKET]')}, "
              f"streams={ref.count('[STREAM]')}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
