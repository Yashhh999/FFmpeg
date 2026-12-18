#!/usr/bin/env python3
"""Assemble the ACM fixtures used by tests/oracle_acm_eacdata_frm_qoa.rs.

ACM has no muxer in FFmpeg 9.1, so every file is crafted from the header logic
of libavformat/acm.c. Run this from tests/acm/ with ffprobe 9.1 on PATH to
(re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header (14 bytes, read as extradata from offset 0 by acm_read_header):
  [0..4)   magic 0x97280301 (checked by acm_probe, big-endian)
  [4..8)   duration numerator (LE32); st->duration = value / channels
  [8..10)  channels (LE16)
  [10..12) sample rate (LE16)
  [12..14) decoder level/rows
Payload follows and is consumed in 1024-byte ff_raw_read_partial_packet reads.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

MAGIC = struct.pack(">I", 0x97280301)


def acm(channels=2, rate=22050, duration_num=4000, tail=b"\x00\x21", payload=b""):
    return MAGIC + struct.pack("<IHH", duration_num, channels, rate) + tail + payload


def pattern(n, step=3):
    return bytes((i * step) & 0xFF for i in range(n))


FIXTURES = {
    # three raw packets: 1024, 1024 and a short 452-byte tail
    "acm_basic": acm(payload=pattern(2500)),
    # exact multiple of the raw packet size
    "acm_exact": acm(payload=pattern(2048, 5)),
    # mono 11.025 kHz: 1024 + 476
    "acm_odd": acm(channels=1, rate=11025, payload=pattern(1500, 7)),
    # header only: no packets, ffprobe still reports the stream
    "acm_hdr_only": acm(),
    # zero channels -> AVERROR_INVALIDDATA
    "acm_chan0": acm(channels=0, payload=pattern(100)),
    # zero sample rate -> AVERROR_INVALIDDATA
    "acm_rate0": acm(rate=0, payload=pattern(100)),
    # extradata read is short -> ffio_read_size: AVERROR_INVALIDDATA
    "acm_short": MAGIC + b"\x00\x00",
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
        path = HERE / f"{name}.acm"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.acm.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.acm.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.acm: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
