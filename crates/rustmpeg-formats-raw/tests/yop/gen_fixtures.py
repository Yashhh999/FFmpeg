#!/usr/bin/env python3
"""Assemble the YOP fixtures used by tests/oracle_bfi_bmv_yop.rs.

YOP has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/yop.c. Run this from tests/yop/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header:
  [0..2)   "YO"
  [2..6)   unknown
  [6]      frame rate
  [7]      frame size / 2048
  [8..10)  width
  [10..12) height
  [12..20) extradata: [0] palette colours, [1..3) first colours,
           [6..8) audio block length
Frames start at 2048: palette, 920-byte audio packet, audio padding,
video payload.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def yop(frames=2, frame_rate=10, width=16, height=16, num_pal=2,
        fc0=1, fc1=2, audio_block=1000, frame_units=4, tail=b""):
    frame_size = frame_units * 2048
    pal_size = num_pal * 3 + 4
    actual = frame_size - audio_block - pal_size
    if actual < 0:
        actual = 0
    hdr = (b"YO" + b"\x00\x00" + b"\x00\x00"
           + bytes([frame_rate & 0xFF, frame_units & 0xFF])
           + struct.pack("<HH", width & 0xFFFF, height & 0xFFFF)
           + bytes([num_pal & 0xFF, fc0 & 0xFF, fc1 & 0xFF, 0, 0, 0,
                    audio_block & 0xFF, (audio_block >> 8) & 0xFF]))
    assert len(hdr) == 20
    out = bytearray(hdr + b"\x00" * (2048 - 20))
    for i in range(frames):
        out += bytes((i * 7 + j) & 0xFF for j in range(pal_size))
        out += bytes((0x40 + i * 3 + j) & 0xFF for j in range(920))
        out += b"\x00" * (audio_block - 920)
        out += bytes((0x80 + i * 5 + j) & 0xFF for j in range(actual))
    return bytes(out + tail)


FIXTURES = {
    "yop_basic": yop(),
    "yop_rate0": yop(frame_rate=0),
    # audio block length 919 < 920 -> invalid header
    "yop_short_audio": yop(audio_block=919),
    # palette (255*3+4=769) + audio (7600) >= frame size 8192 -> invalid header
    "yop_palette_over": yop(num_pal=255, audio_block=7600),
    # only the 2048-byte header: the first palette read is short -> EOF
    "yop_trunc": yop()[:2048],
    # last frame's video payload cut by 100 bytes -> packet shrunk
    "yop_partial": yop()[:-100],
    "yop_small_frame": yop(frame_units=1, audio_block=1000, num_pal=2),
    # header cut inside the 8-byte extradata -> INVALIDDATA
    "yop_hdr_short": yop()[:15],
    # frame cut inside the audio packet: short audio packet (corrupt) and a
    # video packet with palette only.
    "yop_audio_short": yop()[:2048 + 10 + 500],
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-f", "yop", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.yop"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.yop.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.yop.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.yop: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
