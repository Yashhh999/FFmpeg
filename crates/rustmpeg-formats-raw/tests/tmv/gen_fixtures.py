#!/usr/bin/env python3
"""Assemble the TMV fixtures used by tests/oracle_small_demuxers.rs.

TMV has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/tmv.c. Run this from tests/tmv/ with ffprobe 9.1 on PATH
to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header layout (little-endian, 12 bytes):
  [0..4)  "TMAV"
  [4..6)  audio sample rate
  [6..8)  audio chunk size
  [8]     compression method (0 only)
  [9]     character columns
  [10]    character rows
  [11]    features (0x01 padding, 0x02 stereo)

Packets alternate video (cols*rows*2) / audio (audio chunk + padding).
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def header(rate=8000, audio_chunk=100, comp=0, cols=40, rows=25, features=0):
    return (b"TMAV" + struct.pack("<HH", rate & 0xFFFF, audio_chunk & 0xFFFF)
            + bytes([comp & 0xFF, cols & 0xFF, rows & 0xFF, features & 0xFF]))


def craft(body=b"", **kw):
    return header(**kw) + body


def chunks(cols=40, rows=25, audio_chunk=100, features=0, count=2,
           video_tail=0, audio_tail=0):
    video = cols * rows * 2
    pad = 0
    if features & 1:
        pad = ((video + audio_chunk + 511) & ~511) - (video + audio_chunk)
    out = bytearray()
    for i in range(count):
        out += bytes((0x30 + i,)) * video
        out += bytes((0x80 + i,)) * audio_chunk
        out += b"\xEE" * pad
    out += b"\x7f" * video_tail
    out += b"\x9f" * audio_tail
    return bytes(out)


FIXTURES = {
    # name: (bytes, forced format or None)
    "tmv_40x25_mono": (craft(chunks()), None),
    "tmv_stereo_pad": (craft(chunks(cols=20, rows=10, audio_chunk=50,
                                   features=3, count=3),
                             cols=20, rows=10, audio_chunk=50, features=3), None),
    "tmv_padding_odd": (craft(chunks(cols=13, rows=7, audio_chunk=33,
                                    features=1, count=2),
                             cols=13, rows=7, audio_chunk=33, features=1), "tmv"),
    "tmv_hdr_only": (header(), None),
    "tmv_partial_video": (craft(chunks(count=1, video_tail=500)), None),
    "tmv_partial_audio": (craft(chunks(count=1, audio_tail=40)), None),
    "tmv_cols0": (craft(chunks(cols=0, rows=10), cols=0, rows=10), "tmv"),
    "tmv_rows0": (craft(chunks(cols=10, rows=0), cols=10, rows=0), "tmv"),
    "tmv_comp1": (craft(chunks(), comp=1), "tmv"),
    "tmv_rate0": (craft(chunks(), rate=0), "tmv"),
    "tmv_audio0": (craft(chunks(), audio_chunk=0), "tmv"),
    "tmv_features4": (craft(chunks(), features=4), "tmv"),
    "tmv_bad_tag": (b"TMAX" + header()[4:] + chunks(), "tmv"),
    "tmv_trunc": (b"TMAV" + b"\x40\x1f", "tmv"),
    "tmv_empty": (b"", "tmv"),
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
        path = HERE / f"{name}.tmv"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.tmv.hex").write_text(hextext + "\n")
        ref = capture(path, forced)
        (HERE / f"{name}.tmv.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.tmv: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
