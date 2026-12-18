#!/usr/bin/env python3
"""Assemble the FLI/FLC/FLX fixtures used by tests/oracle_vc1test_flic_mm.rs.

Files are crafted from the header logic of libavformat/flic.c:

    128-byte header:
      [0..4)   size (unused by the demuxer)
      [4..6)   magic 0xAF11 FLI / 0xAF12 FLC / 0xAF44 FLX
      [8..10)  width
      [10..12) height
      [0x10..) speed (u32); a 0xF1FA chunk magic here selects the
               "Magic Carpet" branch instead
    then chunks [size u32le][magic u16le][payload], with 0xF1FA/0xF5FA
    video chunks, 0xAAAA TFTD audio chunks and everything else skipped.

The whole header becomes extradata (12 bytes for Magic Carpet, where the
demuxer rewinds to offset 12). ffprobe can demux all of these; there is no
FLIC muxer.

Run this from tests/flic/ with ffmpeg/ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys


HERE = pathlib.Path(__file__).resolve().parent

FLIC_FILE_MAGIC_1 = 0xAF11
FLIC_FILE_MAGIC_2 = 0xAF12
FLIC_FILE_MAGIC_3 = 0xAF44
FLIC_CHUNK_MAGIC_1 = 0xF1FA
FLIC_CHUNK_MAGIC_2 = 0xF5FA
FLIC_TFTD_CHUNK_AUDIO = 0xAAAA


def rl16(v):
    return struct.pack("<H", v & 0xFFFF)


def rl32(v):
    return struct.pack("<I", v & 0xFFFFFFFF)


def header(magic=FLIC_FILE_MAGIC_1, width=320, height=200, speed=5):
    b = bytearray(128)
    b[0:4] = rl32(0)
    b[4:6] = rl16(magic)
    b[8:10] = rl16(width)
    b[10:12] = rl16(height)
    b[0x10:0x14] = rl32(speed)
    return b


def chunk(magic, payload):
    return rl32(6 + len(payload)) + rl16(magic) + payload


def payload(n, seed):
    return bytes((seed + 7 * i) & 0xFF for i in range(n))


FIXTURES = {}

# Plain FLI: video chunk, an ignored chunk, then a second video chunk.
FIXTURES["flic_fli"] = bytes(header(FLIC_FILE_MAGIC_1, 320, 200, 5) +
                            chunk(FLIC_CHUNK_MAGIC_1, payload(4, 1)) +
                            chunk(0xF100, payload(2, 2)) +
                            chunk(FLIC_CHUNK_MAGIC_2, payload(4, 3)))
# FLI with speed 0: the demuxer substitutes FLIC_DEFAULT_SPEED (5).
FIXTURES["flic_fli_speed0"] = bytes(header(FLIC_FILE_MAGIC_1, 64, 48, 0) +
                                   chunk(FLIC_CHUNK_MAGIC_1, payload(3, 4)))
# FLC: speed 7 -> time_base 7/1000.
FIXTURES["flic_flc"] = bytes(header(FLIC_FILE_MAGIC_2, 160, 120, 7) +
                            chunk(FLIC_CHUNK_MAGIC_1, payload(5, 5)))
# FLX (0xAF44) uses the same 1/1000 time base family.
FIXTURES["flic_flx"] = bytes(header(FLIC_FILE_MAGIC_3, 10, 20, 10) +
                            chunk(FLIC_CHUNK_MAGIC_1, payload(2, 6)))
# Width and height 0: the demuxer falls back to 640x480.
FIXTURES["flic_wh0"] = bytes(header(FLIC_FILE_MAGIC_1, 0, 0, 5) +
                            chunk(FLIC_CHUNK_MAGIC_1, payload(2, 7)))
# Only the width is 0.
FIXTURES["flic_w0"] = bytes(header(FLIC_FILE_MAGIC_1, 0, 100, 5) +
                           chunk(FLIC_CHUNK_MAGIC_1, payload(2, 8)))

# Magic Carpet: chunk magic at 0x10, first chunk at offset 12, extradata 12.
mc = header(FLIC_FILE_MAGIC_2, 80, 60, 0)
mc[0x10:0x14] = rl16(FLIC_CHUNK_MAGIC_1) + rl16(0)
mc[12:12 + 10] = chunk(FLIC_CHUNK_MAGIC_1, payload(4, 9))
mc[22:22 + 8] = chunk(0xF000, payload(2, 10))
# The demuxer starts at 12, so the rest of the 128-byte header is chunk data:
# a skip chunk that lands exactly on the trailing no-op chunk at 128.
mc[30:34] = rl32(98)
mc[34:36] = rl16(0)
mc += rl32(6) + rl16(0)
FIXTURES["flic_magicarp"] = bytes(mc)

# X-COM: Terror from the Deep: the 0xAAAA chunk size is the audio payload
# size (block_align); the 10-byte sub-header is not accounted for.
tftd = header(FLIC_FILE_MAGIC_1, 320, 200, 5)
tftd += rl32(20) + rl16(FLIC_TFTD_CHUNK_AUDIO) + b"\x00" * 10 + payload(20, 11)
tftd += chunk(FLIC_CHUNK_MAGIC_1, payload(4, 12))
FIXTURES["flic_tftd"] = bytes(tftd)

# TFTD audio chunk truncated: the audio read fails and the demuxer ends.
tftd_short = header(FLIC_FILE_MAGIC_1, 320, 200, 5)
tftd_short += rl32(40) + rl16(FLIC_TFTD_CHUNK_AUDIO) + b"\x00" * 10 + payload(8, 19)
FIXTURES["flic_tftd_short"] = bytes(tftd_short)

# Invalid file magic: read_header fails after a successful 128-byte read.
FIXTURES["flic_bad_magic"] = bytes(header(0xAF99, 320, 200, 5) +
                                  chunk(FLIC_CHUNK_MAGIC_1, payload(2, 13)))
# Short header: ffio_read_size fails.
FIXTURES["flic_short_header"] = bytes(header()[0:100])
# Header only: the preamble peek fails.
FIXTURES["flic_hdr_only"] = bytes(header())
# Header plus a 6-byte preamble: read_packet reads the chunk header and then
# hits EOF on the payload.
FIXTURES["flic_preamble_only"] = bytes(header()) + rl32(10) + rl16(FLIC_CHUNK_MAGIC_1)
# Video chunk truncated mid-payload.
FIXTURES["flic_trunc_video"] = bytes(header()) + rl32(20) + rl16(FLIC_CHUNK_MAGIC_1) + payload(8, 14)
# Chunk size <= 6 with a video magic: avio_skip(size - 6) seeks backwards,
# then the next preamble read runs off the end.
FIXTURES["flic_size_small"] = bytes(header()) + rl32(4) + rl16(FLIC_CHUNK_MAGIC_1)
# A packet after a skipped chunk: pkt->pos is the position captured before
# the scan, not the video chunk position.
FIXTURES["flic_skip_then_video"] = bytes(header()) + chunk(0xF000, payload(6, 15)) + \
                                   chunk(FLIC_CHUNK_MAGIC_1, payload(4, 16))
# Speed > 2000 makes the probe fail (RL32 at 0x10 > 2000), the header still
# accepts it (time_base 3000/1000 reduced to 3/1).
FIXTURES["flic_speed_big"] = bytes(header(FLIC_FILE_MAGIC_2, 32, 24, 3000) +
                                  chunk(FLIC_CHUNK_MAGIC_1, payload(2, 17)))
# Width > 4096 makes the probe fail; the header still stores it.
FIXTURES["flic_width_big"] = bytes(header(FLIC_FILE_MAGIC_1, 5000, 100, 5) +
                                  chunk(FLIC_CHUNK_MAGIC_1, payload(2, 18)))
# Fewer than 128 bytes: probe 0.
FIXTURES["flic_probe_short"] = bytes(header()[0:64])


# Probe returns 0 for these, so force the demuxer to exercise read_header.
FORCED = {"flic_bad_magic", "flic_short_header", "flic_hdr_only",
          "flic_speed_big", "flic_width_big", "flic_probe_short"}


def capture_probe(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", "flic"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + "[stderr]\n" + err + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.fli"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.fli.hex").write_text(hextext + "\n")
        force = name in FORCED
        ref = capture_probe(path, force)
        (HERE / f"{name}.fli.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.fli: {len(data)} bytes, force={force}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
