#!/usr/bin/env python3
"""Assemble the G.729 BIT fixtures used by tests/oracle_avr_epaf_bit.rs.

FFmpeg has both a BIT demuxer and muxer, so besides crafted inputs this
script also captures the muxer oracle: `ffmpeg -f bit -i <file> -c copy
-f bit out.bit` for the fixtures whose packets round-trip. The remux hex is
stored next to the input and the Rust muxer output must be byte-identical.

Frame layout (libavformat/bit.c):

    u16le sync (0x6b21)
    u16le size in bits (j)
    j x u16le words: 0x81 = bit 1, anything else = bit 0

Run this from tests/bit/ with ffmpeg/ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

SYNC = 0x6B21
BIT_0 = 0x7F
BIT_1 = 0x81


def bits(seed, n=80):
    out = []
    x = seed
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append((x >> 16) & 1)
    return out


def frame(bitlist):
    return struct.pack("<HH", SYNC, len(bitlist)) + b"".join(
        struct.pack("<H", BIT_1 if b else BIT_0) for b in bitlist)


def raw_frame(words, size_bits=None):
    if size_bits is None:
        size_bits = len(words)
    return struct.pack("<HH", SYNC, size_bits) + b"".join(
        struct.pack("<H", w) for w in words)


def frames(n, start=1):
    data = b""
    for k in range(n):
        data += frame(bits(start + k))
    return data


FIXTURES = {
    # 4 normal frames: probe 49 (EXTENSION - 1)
    "bit_4frames": frames(4),
    # 11 normal frames: probe 100
    "bit_11frames": frames(11, start=40),
    # a zero-length frame in the middle: an empty packet is emitted
    "bit_zero_mid": struct.pack("<HH", SYNC, 0) + frames(3, start=7),
    # ends exactly on a frame boundary: the next read reports INVALIDDATA
    "bit_exact_end": frames(3, start=9),
    # 4th frame truncated mid-payload
    "bit_trunc": frames(3, start=11) + struct.pack("<HH", SYNC, 80) + b"\x81\x00" * 15,
    # 4th frame declares 0x76 bits (= 14 bytes > MAX_FRAME_SIZE)
    "bit_big": frames(3, start=13) + raw_frame([BIT_1] * 112, size_bits=0x76),
    # non-canonical words: demux maps them to 0 bits, mux writes 0x7f
    "bit_weird_words": b"".join(raw_frame([0x1234] * 80) for _ in range(3)),
    # bad sync after the first frame: probe 0, forced -f bit still demuxes
    "bit_bad_sync_mid": frames(1, start=21) + struct.pack("<HH", 0, 80) + b"\x7f\x00" * 80,
    # header (sync + zero size) only: one empty packet, then INVALIDDATA
    "bit_hdr_only": struct.pack("<HH", SYNC, 0),
    # declares 10 bytes but only 30 payload bytes present
    "bit_short_words": struct.pack("<HH", SYNC, 80) + b"\x81\x00" * 15,
}

REMUX = {"bit_4frames", "bit_weird_words"}


def capture_probe(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", "bit"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def capture_remux(path):
    out = path.with_suffix(".remux.bit")
    if out.exists():
        out.unlink()
    args = ["ffmpeg", "-hide_banner", "-v", "error", "-f", "bit",
            "-i", path.name, "-c", "copy", "-f", "bit", "-y", out.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace"))
    data = out.read_bytes()
    out.unlink()
    return data


def main():
    for name, data in FIXTURES.items():
        force = name in {"bit_bad_sync_mid"}
        path = HERE / f"{name}.bit"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.bit.hex").write_text(hextext + "\n")
        ref = capture_probe(path, force)
        (HERE / f"{name}.bit.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        extra = ""
        if name in REMUX:
            remux = capture_remux(path)
            (HERE / f"{name}.remux.bit.hex").write_text("\n".join(
                " ".join(f"{b:02x}" for b in remux[i:i + 32])
                for i in range(0, len(remux), 32)) + "\n")
            extra = f", remux {len(remux)} bytes"
        print(f"{name}.bit: {len(data)} bytes, force={force}, "
              f"ffprobe rc={rc}{extra}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
