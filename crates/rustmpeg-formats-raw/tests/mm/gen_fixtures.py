#!/usr/bin/env python3
"""Assemble the American Laser Games MM fixtures used by
tests/oracle_vc1test_flic_mm.rs.

Files are crafted from the header logic of libavformat/mm.c:

    header chunk: [type u16le = 0][length u32le][total chunks u16]
                  [fps u16][bios mode u16][width u16][height u16]
                  [length - 10 unknown bytes]
    chunks:       [type u16le][length u16le][2 unknown bytes][payload]

length 0x16 = video only, 0x18/0x1a add the 8 kHz mono PCM_U8 audio stream.
The probe reads the chunk type at file offset `length`, i.e. inside the
header payload, so the fixtures park the first chunk type there.

Run this from tests/mm/ with ffmpeg/ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys


HERE = pathlib.Path(__file__).resolve().parent

MM_TYPE_RAW = 0x2
MM_TYPE_INTER = 0x5
MM_TYPE_INTRA = 0x8
MM_TYPE_INTRA_HH = 0xC
MM_TYPE_AUDIO2 = 0x14
MM_TYPE_AUDIO = 0x15
MM_TYPE_PALETTE = 0x31


def rl16(v):
    return struct.pack("<H", v & 0xFFFF)


def rl32(v):
    return struct.pack("<I", v & 0xFFFFFFFF)


def chunk(kind, payload, extra=b"\x00\x00"):
    return rl16(kind) + rl16(len(payload)) + extra + payload


def header(length=0x18, fps=15, width=320, height=200, first_chunk_type=8):
    payload = bytearray(length)
    payload[0:2] = rl16(99)       # total number of chunks
    payload[2:4] = rl16(fps)
    payload[4:6] = rl16(0x13)     # IBM-PC video BIOS mode
    payload[6:8] = rl16(width)
    payload[8:10] = rl16(height)
    if 0 <= length - 6 < length:
        payload[length - 6:length - 4] = rl16(first_chunk_type)
    return rl16(0) + rl32(length) + bytes(payload)


def payload(n, seed):
    return bytes((seed + 7 * i) & 0xFF for i in range(n))


FIXTURES = {}

FIXTURES["mm_video"] = header(0x16, first_chunk_type=MM_TYPE_INTRA) + \
    chunk(MM_TYPE_INTRA, payload(4, 1)) + \
    chunk(MM_TYPE_INTER, payload(3, 2)) + \
    chunk(MM_TYPE_RAW, payload(5, 3))

FIXTURES["mm_av"] = header(0x18, first_chunk_type=MM_TYPE_INTRA) + \
    chunk(MM_TYPE_INTRA, payload(4, 4)) + \
    chunk(MM_TYPE_AUDIO, payload(5, 5)) + \
    chunk(MM_TYPE_INTRA_HH, payload(2, 6)) + \
    chunk(MM_TYPE_AUDIO, payload(3, 7))

FIXTURES["mm_av2"] = header(0x1A, fps=24, first_chunk_type=MM_TYPE_PALETTE) + \
    chunk(MM_TYPE_PALETTE, payload(6, 8)) + \
    chunk(0xE, payload(2, 9))

# AUDIO2 and an unknown type are skipped, then a video packet is returned.
FIXTURES["mm_skip"] = header(0x18, first_chunk_type=MM_TYPE_AUDIO2) + \
    chunk(MM_TYPE_AUDIO2, payload(3, 10)) + \
    chunk(0x99, payload(2, 11)) + \
    chunk(MM_TYPE_RAW, payload(4, 12))

# Audio chunk without an audio stream: read_packet returns INVALIDDATA.
FIXTURES["mm_audio_no_stream"] = header(0x16, first_chunk_type=MM_TYPE_INTRA) + \
    chunk(MM_TYPE_INTRA, payload(4, 13)) + \
    chunk(MM_TYPE_AUDIO, payload(4, 20))

# Header chunk type is not 0.
FIXTURES["mm_bad_header"] = rl16(1) + rl32(0x18) + bytes(0x18)
# Header length below 10.
FIXTURES["mm_len_small"] = rl16(0) + rl32(8) + bytes(8)
# Header only: read_packet returns EOF.
FIXTURES["mm_hdr_only"] = header(0x18)
# Video chunk claims 10 bytes but only 4 are present.
FIXTURES["mm_short_payload"] = header(0x18, first_chunk_type=MM_TYPE_INTRA) + \
    chunk(MM_TYPE_INTRA, payload(4, 21)) + \
    rl16(MM_TYPE_INTRA) + rl16(10) + b"\x00\x00" + payload(4, 14)
# Audio chunk claims 10 bytes but only 4 are present: av_get_packet returns a
# 4-byte packet with AV_PKT_FLAG_CORRUPT and the demuxer sets duration 10.
FIXTURES["mm_audio_short"] = header(0x18, first_chunk_type=MM_TYPE_AUDIO) + \
    rl16(MM_TYPE_AUDIO) + rl16(10) + b"\x00\x00" + payload(4, 15)
# Unknown chunk only, then EOF (the parked probe type stays valid).
FIXTURES["mm_unknown_only"] = header(0x18, first_chunk_type=MM_TYPE_INTRA) + \
    chunk(0x99, payload(4, 16))
# 29 bytes: below the probe minimum (0x18 + 6).
FIXTURES["mm_probe_short"] = header(0x18)[:29]
# Zero frame rate: avpriv_set_pts_info leaves the stream time base at 0/1.
FIXTURES["mm_fps0"] = header(0x18, fps=0, first_chunk_type=MM_TYPE_INTRA) + \
    chunk(MM_TYPE_INTRA, payload(4, 17))
# Frame rate above 60 makes the probe fail; the header still takes it.
FIXTURES["mm_fps61"] = header(0x18, fps=61, first_chunk_type=MM_TYPE_INTRA) + \
    chunk(MM_TYPE_INTRA, payload(4, 18))
# Width 0 makes the probe fail; the header still takes it.
FIXTURES["mm_width0"] = header(0x18, width=0, first_chunk_type=MM_TYPE_INTRA) + \
    chunk(MM_TYPE_INTRA, payload(4, 19))


# Probe returns 0 for these, so force the demuxer to exercise read_header.
FORCED = {"mm_bad_header", "mm_len_small", "mm_probe_short", "mm_fps0",
          "mm_fps61", "mm_width0"}


def capture_probe(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", "mm"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + "[stderr]\n" + err + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.mm"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.mm.hex").write_text(hextext + "\n")
        force = name in FORCED
        ref = capture_probe(path, force)
        (HERE / f"{name}.mm.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.mm: {len(data)} bytes, force={force}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
