#!/usr/bin/env python3
"""Assemble the XMD fixtures used by tests/oracle_xmd_dfa_wsaud.rs.

XMD has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/xmd.c. Run this from tests/xmd/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header (little-endian):
  [0..3)  "xmd"
  [3]     channels
  [4..6)  sample rate
  [6..10) data size
  [10..17) padding
Payload is raw ADPCM_XMD (21 bytes per 32-sample block per channel).
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def header(channels=1, rate=22050, size=0, magic=b"xmd", pad=b"\x00" * 7):
    return magic + bytes([channels & 0xFF]) + struct.pack("<HI", rate & 0xFFFF, size & 0xFFFFFFFF) + pad


def craft(payload, **kw):
    return header(size=len(payload), **kw) + payload


def payload(n, seed=0xA5):
    return bytes((seed + 7 * i) & 0xFF for i in range(n))


FIXTURES = {
    # name: bytes
    "xmd_mono_22050": craft(payload(21 * 300), channels=1, rate=22050),
    "xmd_stereo_44100": craft(payload(42 * 200), channels=2, rate=44100),
    "xmd_ch8": craft(payload(21 * 8 * 40), channels=8, rate=48000),
    "xmd_ch10": craft(payload(21 * 10 * 30), channels=10, rate=32000),
    "xmd_ch9_unspec": craft(payload(21 * 9 * 30), channels=9, rate=16000),
    "xmd_ch0": header(channels=0, rate=8000, size=64) + payload(64),
    "xmd_rate0": header(channels=1, rate=0, size=64) + payload(64),
    "xmd_trunc": b"xmd",
    "xmd_magic_bad": craft(payload(100), magic=b"XMD"),
    # size not a multiple of block_align: duration truncates.
    "xmd_size_odd": header(channels=2, rate=8000, size=42 * 3 + 17) + payload(42 * 3 + 17),
    # last packet is short: ff_pcm_read_packet clears the CORRUPT flag.
    "xmd_partial": header(channels=1, rate=8000, size=21 * 200) + payload(21 * 200 - 5),
    "xmd_hdr_only": header(channels=2, rate=48000, size=0),
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-f", "xmd", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.xmd"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.xmd.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.xmd.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.xmd: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
