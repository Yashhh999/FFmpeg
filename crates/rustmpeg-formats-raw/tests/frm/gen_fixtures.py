#!/usr/bin/env python3
"""Assemble the Megalux Frame fixtures used by tests/oracle_acm_eacdata_frm_qoa.rs.

FRM has no muxer in FFmpeg 9.1, so every file is crafted from the header logic
of libavformat/frmdec.c. Run this from tests/frm/ with ffprobe 9.1 on PATH to
(re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header:
  [0..3)  "FRM"
  [3]     pixel format tag + 1: 1 RGB555, 2 RGB0, 3 RGB24, 4 BGR0, 5 BGRA
  [4..6)  width (LE16)
  [6..8)  height (LE16)
Exactly one packet of av_image_get_buffer_size(format, w, h, 1) bytes follows;
BGRA alpha bytes are complemented by the demuxer.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

# tag byte -> bytes per pixel (av_image_get_buffer_size with align 1)
BPP = {1: 2, 2: 4, 3: 3, 4: 4, 5: 4}


def frm(tag=3, width=16, height=8, payload=None, tail=b""):
    if payload is None:
        n = width * height * BPP[tag]
        payload = bytes((i * 7 + tag) & 0xFF for i in range(n))
    return b"FRM" + bytes([tag]) + struct.pack("<HH", width, height) + payload + tail


FIXTURES = {
    # RGB0 (tag 2), 16x8
    "frm_rgb0": frm(tag=2),
    # RGB24 (tag 3), 10x6
    "frm_rgb24": frm(tag=3, width=10, height=6),
    # BGR0 (tag 4), 10x6
    "frm_bgr0": frm(tag=4, width=10, height=6),
    # BGRA (tag 5), 10x6: every alpha byte is complemented by the demuxer
    "frm_bgra": frm(tag=5, width=10, height=6),
    # tag byte 0 -> idx = UINT_MAX -> AVERROR_INVALIDDATA
    "frm_bad_idx0": frm(tag=3)[:3] + b"\x00" + frm(tag=3)[4:],
    # tag byte 6 -> idx 5 out of range
    "frm_bad_idx6": frm(tag=3)[:3] + b"\x06" + frm(tag=3)[4:],
    # RGB24 payload truncated: short packet with AV_PKT_FLAG_CORRUPT
    "frm_trunc": frm(tag=3, width=10, height=6, payload=b"\x01\x02\x03"),
    # trailing bytes after the single packet are never read (count guard)
    "frm_tail": frm(tag=3, width=4, height=4, payload=bytes(48), tail=b"EXTRA"),
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.frm"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.frm.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.frm.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.frm: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
