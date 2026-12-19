#!/usr/bin/env python3
"""Assemble the SER fixtures used by tests/oracle_ser_anm_rcwt.rs.

SER has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/serdec.c. Run this from tests/ser/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header layout (little-endian):
  [0..14)   "LUCAM-RECORDER"
  [14..18)  lu_id
  [18..22)  color_id
  [22..26)  endian (0 little, non-zero big for 16-bit formats)
  [26..30)  width
  [30..34)  height
  [34..38)  depth
  [38..42)  frame count
  [42..178) observer/instrument/telescope (120) + datetime (8) + utc (8)
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

MAGIC = b"LUCAM-RECORDER"


def ser(color_id=0, endian=0, w=4, h=3, depth=8, frames=2, payload=None,
        magic=MAGIC):
    out = bytearray()
    out += magic
    out += struct.pack("<I", 0)  # lu_id
    out += struct.pack("<I", color_id & 0xFFFFFFFF)
    out += struct.pack("<I", endian & 0xFFFFFFFF)
    out += struct.pack("<I", w & 0xFFFFFFFF)
    out += struct.pack("<I", h & 0xFFFFFFFF)
    out += struct.pack("<I", depth & 0xFFFFFFFF)
    out += struct.pack("<I", frames & 0xFFFFFFFF)
    out += bytes(136)  # observer/instrument/telescope + datetimes
    if payload is None:
        payload = bytes((i * 37 + 11) & 0xFF for i in range(4096))
    return bytes(out) + payload


# name: (bytes, forced format or None)
FIXTURES = {
    # 2 frames of 4x3 gray8: packet size 12.
    "ser_gray8_2f": (ser(frames=2, payload=bytes(range(24))), None),
    # 3 bytes per pixel: 3x2 rgb24 -> 18 bytes.
    "ser_rgb24": (ser(color_id=100, w=3, h=2, frames=1, payload=bytes(range(18))), None),
    # 16-bit big endian gray: 3x2 -> 12 bytes.
    "ser_gray16be": (ser(endian=1, w=3, h=2, depth=16, frames=1,
                         payload=bytes(range(12))), None),
    # Bayer RGGB 16-bit little endian.
    "ser_bayer_rggb16le": (ser(color_id=8, w=2, h=2, depth=16, frames=1,
                              payload=bytes(range(8))), None),
    "ser_bgr24": (ser(color_id=101, w=2, h=2, frames=1, payload=bytes(12)), None),
    # depth <= 8 wins over endian.
    "ser_depth8_endian1": (ser(endian=1, w=2, h=2, depth=8, frames=1,
                               payload=bytes(4)), None),
    # unsupported color id -> AVERROR_PATCHWELCOME.
    "ser_badcolor": (ser(color_id=2, payload=b""), "ser"),
    # 0 width -> av_image_check_size fails with EINVAL.
    "ser_zero_w": (ser(w=0, payload=b""), "ser"),
    # declared 2 frames, 1.5 frames of payload: second packet corrupt.
    "ser_trunc": (ser(frames=2, payload=bytes(range(18))), None),
    # declared 2 frames, 3 frames of payload: stops at the declared end.
    "ser_extra": (ser(frames=2, payload=bytes(range(36))), None),
    "ser_zero_frames": (ser(frames=0, payload=b""), None),
    # not the SER magic.
    "ser_empty": (b"", "ser"),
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
        path = HERE / f"{name}.ser"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.ser.hex").write_text(hextext + "\n")
        ref = capture(path, forced)
        (HERE / f"{name}.ser.ffprobe.txt").write_text(ref, newline="\n")
        path.unlink()
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.ser: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
