#!/usr/bin/env python3
"""Assemble the MVI fixtures used by tests/oracle_mvi_jv_smush.rs.

MVI has no muxer/encoder in FFmpeg 9.1, so every file is crafted from the
header logic of libavformat/mvi.c. Run this from tests/mvi/ with ffprobe 9.1
on PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header layout (little-endian, 30 bytes):
  u8  version (must be 7)
  u8  video extradata[0], u8 video extradata[1]
  u32 frame count
  u32 milliseconds per frame
  u16 width, u16 height
  u8  skipped
  u16 audio sample rate
  u32 audio data size
  u8  skipped
  u32 player version (must be <= 213)
  u16 skipped, u8 skipped

Payload: per frame [video size prefix][audio bytes][video bytes]; the prefix
is 16-bit when width*height < 65536 and 24-bit otherwise.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def craft(version=7, extradata=(0xAA, 0xBB), frames=4, msecs=40, w=8, h=8,
          rate=8000, audio=16001, player=200, video_sizes=(100, 110, 120, 130),
          audio_pad=0, truncate_video=0, header_override=None,
          payload_override=None):
    out = bytearray()
    out += bytes([version & 0xFF, extradata[0] & 0xFF, extradata[1] & 0xFF])
    out += struct.pack("<I", frames & 0xFFFFFFFF)
    out += struct.pack("<I", msecs & 0xFFFFFFFF)
    out += struct.pack("<H", w & 0xFFFF)
    out += struct.pack("<H", h & 0xFFFF)
    out += b"\x00"
    out += struct.pack("<H", rate & 0xFFFF)
    out += struct.pack("<I", audio & 0xFFFFFFFF)
    out += b"\x00"
    out += struct.pack("<I", player & 0xFFFFFFFF)
    out += b"\x00\x00"
    out += b"\x00"
    if header_override is not None:
        out[0:30] = header_override
    if payload_override is not None:
        return bytes(out) + payload_override

    mask = (1 << 64) - 1
    fs = ((audio & 0xFFFFFFFF) << 10) // frames if frames else 0
    counter = (((rate * 830) // fs) - 1) * fs if fs else 0
    counter &= mask
    left = audio
    for i, vs in enumerate(video_sizes):
        if w * h < (1 << 16):
            out += struct.pack("<H", vs & 0xFFFF)
        else:
            out += bytes([vs & 0xFF, (vs >> 8) & 0xFF, (vs >> 16) & 0xFF])
        count = ((counter + fs + 512) & mask) >> 10
        if count > left:
            count = left
        out += bytes((i * 37 + j) & 0xFF for j in range(count))
        left -= count
        counter = (counter + fs - (count << 10)) & mask
        n = vs
        if i == len(video_sizes) - 1 and truncate_video:
            n = max(0, vs - truncate_video)
        out += bytes((0x80 + i * 11 + j) & 0xFF for j in range(n))
    out += bytes(audio_pad)
    return bytes(out)


FIXTURES = {
    # happy path, 16-bit size prefix, interleaved audio/video
    "mvi_basic": craft(),
    # 24-bit size prefix: 256x256 = 65536 pixels
    "mvi_24bit": craft(w=256, h=256, video_sizes=(700, 800), frames=2,
                       audio=8001),
    # video size prefix 0: the packet loop keeps reading audio until the
    # audio budget is exhausted
    "mvi_zero_prefix": craft(video_sizes=(0, 0), frames=2, audio=8001),
    # truncate the last video packet: av_get_packet returns a short packet
    # with AV_PKT_FLAG_CORRUPT
    "mvi_trunc_video": craft(video_sizes=(100, 200), frames=2, audio=8001,
                             truncate_video=50),
    # extra bytes after the last frame: a short audio read hits EOF first
    "mvi_eof_audio": craft(audio_pad=16),
    # header errors (ffprobe cannot open the file)
    "mvi_version_bad": craft(version=6),
    "mvi_player_new": craft(player=214),
    "mvi_frames0": craft(frames=0),
    "mvi_audio0": craft(audio=0),
    "mvi_audio_tiny": craft(audio=1),
    "mvi_empty": b"",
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
        path = HERE / f"{name}.mvi"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.mvi.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.mvi.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.mvi: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
