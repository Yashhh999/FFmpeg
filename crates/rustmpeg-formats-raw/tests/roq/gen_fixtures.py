#!/usr/bin/env python3
"""Assemble the id RoQ fixtures used by tests/oracle_mods_rka_roq.rs.

Inputs are crafted from libavformat/idroqdec.c; the mux reference for the
video-only file is the real ffmpeg 9.1 output

    ffmpeg -v error -i roq_video_only.roq -c copy -f roq out.roq

Run from tests/roq/ with ffmpeg/ffprobe 9.1 on PATH:

    python gen_fixtures.py

Chunk layout: u16 type, u32 size, u16 argument, payload.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

ROQ_INFO = 0x1001
ROQ_QUAD_CODEBOOK = 0x1002
ROQ_QUAD_VQ = 0x1011
ROQ_SOUND_MONO = 0x1020
ROQ_SOUND_STEREO = 0x1021


def header(fps=30, magic=b"\x84\x10\xff\xff\xff\xff"):
    return magic + struct.pack("<H", fps)


def chunk(ctype, payload, arg=0):
    return struct.pack("<HIH", ctype, len(payload), arg) + payload


def info(w=16, h=16, extra=b"\x00\x00\x00\x00"):
    return chunk(ROQ_INFO, struct.pack("<HH", w, h) + extra)


FIXTURES = {}


def add(name, data, forced=None):
    FIXTURES[name] = (data, forced)


video_only = header() + info() + chunk(ROQ_QUAD_VQ, b"\x01\x02\x03\x04\x05\x06\x07\x08") \
    + chunk(ROQ_QUAD_VQ, b"\x0a\x0b\x0c\x0d")
add("roq_video_only", video_only)

add("roq_av_mono", header() + info()
    + chunk(ROQ_QUAD_CODEBOOK, b"\xaa\xbb\xcc")
    + chunk(ROQ_QUAD_VQ, b"\x01\x02\x03\x04")
    + chunk(ROQ_SOUND_MONO, b"\x11\x22\x33\x44")
    + chunk(ROQ_SOUND_MONO, b"\x55\x66"))

add("roq_av_stereo", header() + info()
    + chunk(ROQ_QUAD_VQ, b"\x01\x02")
    + chunk(ROQ_SOUND_STEREO, b"\x11\x22\x33\x44\x55\x66\x77\x88"))

# VQ before any INFO chunk: no video stream yet.
add("roq_vq_first", header() + chunk(ROQ_QUAD_VQ, b"\x01\x02"))

# Codebook before any INFO chunk.
add("roq_codebook_first", header() + chunk(ROQ_QUAD_CODEBOOK, b"\xaa")
    + chunk(ROQ_QUAD_VQ, b"\x01"))

# Unknown chunk type.
add("roq_unknown", header() + info() + chunk(0x9999, b"\x00"))

# INFO payload shorter than the 8 extra bytes it reads.
add("roq_info_short", header() + chunk(ROQ_INFO, b"\x01\x02\x03"))

# INFO size below 8: after the 8-byte read, avio_skip seeks backwards.
add("roq_info_backseek", header() + struct.pack("<HIH", ROQ_INFO, 4, 0)
    + b"\x10\x00\x20\x00\x00\x00\x00\x00"
    + chunk(ROQ_QUAD_VQ, b"\x01\x02"))

# Declared VQ payload longer than the file.
add("roq_partial_vq", header() + info()
    + struct.pack("<HIH", ROQ_QUAD_VQ, 10, 0) + b"\x01\x02\x03")

# Truncated header / empty.
add("roq_trunc_header", header()[:4], "roq")
add("roq_empty", b"", "roq")

# Bad magic: probe 0, forced demux still reads the 8-byte header.
add("roq_bad_magic", b"\x00" * 7 + b"\x1e" + chunk(ROQ_QUAD_VQ, b"\x00"), "roq")


def capture_probe(path, forced):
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


def capture_mux():
    src = HERE / "roq_video_only.roq"
    src.write_bytes(FIXTURES["roq_video_only"][0])
    out = HERE / "roq_video_only.mux.roq"
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src.name,
                        "-c", "copy", "-copyinkf", "-r", "30", "-f", "roq",
                        out.name], cwd=HERE, capture_output=True)
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        raise SystemExit(f"mux reference failed: {err}")
    data = out.read_bytes()
    hextext = "\n".join(
        " ".join(f"{b:02x}" for b in data[i:i + 32])
        for i in range(0, len(data), 32)
    )
    (HERE / "roq_video_only.mux.roq.hex").write_text(hextext + "\n")
    out.unlink()
    src.unlink()
    print(f"roq_video_only.mux.roq: {len(data)} bytes (ffmpeg -c copy)")


def main():
    for name, (data, forced) in FIXTURES.items():
        path = HERE / f"{name}.roq"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.roq.hex").write_text(hextext + "\n")
        ref = capture_probe(path, forced)
        (HERE / f"{name}.roq.ffprobe.txt").write_text(ref, newline="\n")
        path.unlink()
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.roq: {len(data)} bytes, ffprobe rc={rc}")
    capture_mux()
    return 0


if __name__ == "__main__":
    sys.exit(main())
