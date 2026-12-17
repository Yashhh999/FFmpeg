#!/usr/bin/env python3
"""Assemble the FWSE fixtures used by tests/oracle_small_demuxers.rs.

FWSE has no muxer/encoder in FFmpeg 9.1, so every file is crafted from the
header logic of libavformat/fwse.c. Run this from tests/fwse/ with ffprobe 9.1
on PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header layout (little-endian):
  [0..4)   "FWSE"
  [4..8)   version (2 or 3)
  [8..12)  unknown
  [12..16) start offset of the audio payload
  [16..20) channel count (1 or 2)
  [20..24) duration in samples
  [24..28) sample rate
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def craft(version=2, unknown=0, start_offset=32, channels=1, duration=1000,
          rate=8000, payload=None, magic=b"FWSE"):
    if payload is None:
        payload = bytes(range(100))
    out = bytearray()
    out += magic
    out += struct.pack("<III", version & 0xFFFFFFFF, unknown & 0xFFFFFFFF,
                       start_offset & 0xFFFFFFFF)
    out += struct.pack("<II", channels & 0xFFFFFFFF, duration & 0xFFFFFFFF)
    out += struct.pack("<I", rate & 0xFFFFFFFF)
    if start_offset > len(out):
        out += b"\x55" * (start_offset - len(out))
    out += payload
    return bytes(out)


FIXTURES = {
    # name: (bytes, forced format or None)
    "fwse_v2_mono": (craft(), None),
    "fwse_v3_stereo": (craft(version=3, channels=2, rate=44100,
                             duration=5000, payload=bytes(range(200))), None),
    # start offset before the current position: avio_skip seeks backwards.
    "fwse_start_back": (craft(start_offset=20, payload=b"") , None),
    # start offset past EOF: seek succeeds, packet reads hit EOF.
    "fwse_start_past": (craft(start_offset=1000, payload=b""), None),
    "fwse_version_bad": (craft(version=4), "fwse"),
    "fwse_ch0": (craft(channels=0), "fwse"),
    "fwse_ch3": (craft(channels=3), "fwse"),
    "fwse_rate0": (craft(rate=0), "fwse"),
    "fwse_rate_neg": (craft(rate=0x80000000), "fwse"),
    "fwse_trunc": (b"FWSE" + bytes(6), "fwse"),
    "fwse_empty": (b"", "fwse"),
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
        path = HERE / f"{name}.fwse"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.fwse.hex").write_text(hextext + "\n")
        ref = capture(path, forced)
        (HERE / f"{name}.fwse.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.fwse: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
