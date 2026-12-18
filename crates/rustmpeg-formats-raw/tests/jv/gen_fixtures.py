#!/usr/bin/env python3
"""Assemble the JV fixtures used by tests/oracle_mvi_jv_smush.rs.

JV has no muxer/encoder in FFmpeg 9.1, so every file is crafted from the
header logic of libavformat/jvdec.c. Run this from tests/jv/ with ffprobe 9.1
on PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header:
  [0..2)   "JV"
  [2..80)  banner " Compression by John M Phillips Copyright (C) 1995 The
           Bitmap Brothers Ltd." (MAGIC, probe requires it at offset 4),
           zero padded to 80 bytes
  [80..82) width, [82..84) height, [84..86) frame count,
  [86..88) video time base numerator (denominator 1000), [88..92) skip,
  [92..94) audio sample rate, [94..104) skip
  [0x68..) frame index, 16 bytes per frame:
           u32 total size, u32 audio size, u32 video size,
           u8 palette flag (nonzero -> 768 bytes), u8 audio codec,
           u8 video type, u8 skip
Frame payloads follow in index order: audio, video, palette, padding.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
MAGIC = b" Compression by John M Phillips Copyright (C) 1995 The Bitmap Brothers Ltd."


def craft(frames, width=320, height=200, rate=8000, tb_num=25,
          trailer=b"", truncate=0):
    """frames: list of dicts with audio/video/palette/pad/audio_codec/video_type."""
    n = len(frames)
    hdr = bytearray(b"JV\x00\x00" + MAGIC)
    hdr += bytes(80 - len(hdr))
    hdr += struct.pack("<HHHH", width & 0xFFFF, height & 0xFFFF, n & 0xFFFF,
                      tb_num & 0xFFFF)
    hdr += b"\x00" * 4
    hdr += struct.pack("<H", rate & 0xFFFF)
    hdr += b"\x00" * 10
    assert len(hdr) == 0x68
    index = bytearray()
    payload = bytearray()
    for i, f in enumerate(frames):
        audio = f.get("audio", 0)
        video = f.get("video", 0)
        palette = 768 if f.get("palette") else 0
        pad = f.get("pad", 0)
        total = f.get("index_size", audio + video + palette + pad)
        index += struct.pack("<III", total & 0xFFFFFFFF, audio & 0xFFFFFFFF,
                             video & 0xFFFFFFFF)
        index += bytes([1 if palette else 0, f.get("audio_codec", 0),
                        f.get("video_type", 0), 0])
        if "payload" in f:
            payload += f["payload"]
        else:
            payload += bytes((0x40 + i * 7 + j) & 0xFF for j in range(audio))
            payload += bytes((0x90 + i * 5 + j) & 0xFF for j in range(video))
            payload += bytes((0x10 + i + j) & 0xFF for j in range(palette))
            payload += bytes(pad)
    data = bytes(hdr + index + payload + trailer)
    if truncate:
        data = data[:-truncate]
    return data


FIXTURES = {
    # audio + video + palette + padding, then video-only and audio-only frames
    "jv_basic": craft([
        {"audio": 100, "video": 50, "pad": 6},
        {"video": 60, "palette": True, "pad": 2},
        {"audio": 200, "video": 0, "video_type": 1},
    ]),
    # one audio-only frame per index entry (timestamp accumulation)
    "jv_audio_only": craft([
        {"audio": 10}, {"audio": 20}, {"audio": 30},
    ]),
    # palette-only frame still emits a video packet (preamble + 768 bytes)
    "jv_palette_only": craft([
        {"palette": True, "pad": 4}, {"video": 8},
    ]),
    # video type 1 is not a keyframe
    "jv_video_type1": craft([
        {"video": 16, "video_type": 1}, {"video": 16, "video_type": 0},
    ]),
    # video_size with bits above 0xFFFFFF: sizes are zeroed (no AV_EF_EXPLODE)
    "jv_bad_sizes": craft([
        {"video": 32}, {"video": 0x1000000, "index_size": 4,
                        "payload": b"\xde\xad\xbe\xef"},
    ]),
    # total size smaller than the sum of the parts: sizes zeroed
    "jv_negative_size": craft([
        {"audio": 8, "video": 8, "index_size": 8, "payload": b"\x01" * 8},
    ]),
    # index claims more payload than the file has: short read -> corrupt flag
    "jv_trunc": craft([
        {"audio": 40, "video": 40},
    ], truncate=50),
    # zero index entries (with a trailing byte so C's eof flag stays false)
    "jv_nframes0": craft([], trailer=b"\x00"),
    # sample rate 0: set_pts_info fails, audio time base stays 0/1
    "jv_rate0": craft([{"audio": 32, "video": 8}], rate=0),
    # no streams are read; header still succeeds on an empty file
    "jv_empty": b"",
    # short file: probe needs the full banner
    "jv_short": b"JV",
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.jv"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.jv.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.jv.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.jv: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
