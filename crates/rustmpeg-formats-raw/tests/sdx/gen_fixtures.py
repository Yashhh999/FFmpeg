#!/usr/bin/env python3
"""Assemble the SDX fixtures used by tests/oracle_small_demuxers.rs.

SDX has no muxer/encoder in FFmpeg 9.1, so every file is crafted from the
header logic of libavformat/sdxdec.c. Run this from tests/sdx/ with ffprobe 9.1
on PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header layout:
  [0..4)   "SDX:"
  ...      arbitrary bytes scanned until 0x1a
           0x1a, 0x01, u8 length, length bytes, 4 bytes skipped,
           u8 depth (8/16/24/32), u32le sample rate, 16 bytes skipped
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def craft(depth=16, rate=44100, length=4, marker=0x1A, after_marker=1,
          payload=None, magic=b"SDX:", skip16=bytes(16)):
    if payload is None:
        payload = bytes(range(64))
    out = bytearray()
    out += magic
    out += b"\x00\x11\x22"                      # filler before the marker
    out += bytes([marker & 0xFF, after_marker & 0xFF, length & 0xFF])
    out += b"\x77" * length                      # skipped
    out += b"\xde\xad\xbe\xef"                   # skipped
    out += bytes([depth & 0xFF])
    out += struct.pack("<I", rate & 0xFFFFFFFF)
    out += skip16
    out += payload
    return bytes(out)


FIXTURES = {
    # name: (bytes, forced format or None)
    "sdx_u8_8k": (craft(depth=8, rate=8000, payload=bytes(range(100))), None),
    "sdx_u16_44100": (craft(depth=16, rate=44100), None),
    "sdx_u24_32000": (craft(depth=24, rate=32000), None),
    "sdx_u32_48000": (craft(depth=32, rate=48000), None),
    "sdx_depth12": (craft(depth=12), "sdx"),
    "sdx_marker_not1": (craft(after_marker=2), "sdx"),
    "sdx_no_marker": (b"SDX:" + b"\x00" * 20, "sdx"),
    "sdx_trunc": (b"SDX:", "sdx"),
    "sdx_empty": (b"", "sdx"),
    # rate 0 is not validated by the demuxer; the decoder complains later.
    "sdx_rate0": (craft(rate=0), None),
    # payload not a multiple of block_align: last packet is short.
    "sdx_odd": (craft(depth=16, rate=8000, payload=bytes(range(101))), None),
    # length byte: skip exactly that many bytes after the 0x01.
    "sdx_len0": (craft(length=0), None),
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
        path = HERE / f"{name}.sdx"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.sdx.hex").write_text(hextext + "\n")
        ref = capture(path, forced)
        (HERE / f"{name}.sdx.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.sdx: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
