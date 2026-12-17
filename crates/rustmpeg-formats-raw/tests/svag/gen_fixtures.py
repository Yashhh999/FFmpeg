#!/usr/bin/env python3
"""Craft the SVAG fixtures used by tests/oracle_vag_family.rs.

No SVAG sample exists in the FATE suite or on samples.ffmpeg.org (searched
2026-12), so the files are built from the header logic of
libavformat/svag.c. Run this from tests/svag/ with ffprobe 9.1 on PATH to
(re)write the committed *.svag.hex inputs and *.svag.ffprobe.txt references:

    python gen_fixtures.py

Header layout (little-endian words):
  [0..4)   "Svag"
  [4..8)   size (drives the 32-bit duration computation)
  [8..12)  sample rate
  [12..16) channels
  [16..20) align (per-channel block size)
  [20..0x800) padding
Payload starts at 0x800; packets are align * channels bytes.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def craft(size=64, rate=22050, channels=1, align=16, payload=None,
          magic=b"Svag", extra=b""):
    out = bytearray()
    out += magic
    out += struct.pack("<I", size & 0xFFFFFFFF)
    out += struct.pack("<I", rate & 0xFFFFFFFF)
    out += struct.pack("<I", channels & 0xFFFFFFFF)
    out += struct.pack("<I", align & 0xFFFFFFFF)
    out += extra
    if len(out) < 0x800:
        out += bytes(0x800 - len(out))
    if payload:
        out += payload
    return bytes(out)


FIXTURES = {
    # name: (bytes, forced format or None)
    "svag_mono": (craft(payload=bytes(range(64))), None),
    "svag_stereo": (craft(size=128, rate=44100, channels=2, align=32,
                          payload=bytes(range(128))), None),
    "svag_ch8": (craft(size=0x100, rate=8000, channels=8, align=4,
                       payload=bytes(range(64))), None),
    "svag_partial": (craft(size=32, payload=bytes(range(10))), None),
    "svag_empty": (craft(size=32), None),
    "svag_rate0": (craft(rate=0), None),
    "svag_ch0": (craft(channels=0), None),
    "svag_ch9": (craft(channels=9), None),
    "svag_align0": (craft(align=0), None),
    "svag_align_over": (craft(channels=2, align=2**31 // 2 + 1), None),
    "svag_truncated": (b"Svag", None),
    "svag_short_hdr": (b"Svag" + struct.pack("<I", 22050), None),
}


def capture(path, forced):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if forced:
        args += ["-f", forced]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, (data, forced) in FIXTURES.items():
        path = HERE / f"{name}.svag"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.svag.hex").write_text(hextext + "\n")
        ref = capture(path, forced)
        (HERE / f"{name}.svag.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.svag: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
