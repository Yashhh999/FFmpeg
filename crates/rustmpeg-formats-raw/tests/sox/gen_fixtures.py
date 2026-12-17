#!/usr/bin/env python3
"""Generate the SoX native fixtures used by tests/oracle_misc_demuxers.rs.

SoX has both a muxer and a demuxer in FFmpeg 9.1, so the main fixtures are
genuine ffmpeg 9.1 output (they double as the byte-exact muxer reference).
The extra header-edge fixtures are crafted. Run this from tests/sox/ with
ffmpeg 9.1 on PATH to (re)write the committed *.sox.hex inputs; the matching
*.ffprobe.txt references are captured separately with:

  ffprobe -show_format -show_streams -show_packets <file>.sox

Header: u32 magic ('.SoX' little endian / 'XoS.' big endian), u32
header_size (28 + 8-aligned comment), u64 sample count, u64 sample rate as
an IEEE-754 double bit pattern, u32 channels, u32 comment size.
"""
import os
import struct
import subprocess


def pay(n, start=0):
    return bytes(((start + i) * 41 + 3) & 0xFF for i in range(n))


def cpay(n):
    """Payload bytes of the crafted header-edge fixtures."""
    return bytes((i * 37 + 11) & 0xFF for i in range(n))


def ffmpeg_mux(name, codec, payload, rate, channels, comment=None):
    srcfmt = {"pcm_s32le": "s32le", "pcm_s32be": "s32be"}[codec]
    raw = name + ".raw"
    open(raw, "wb").write(payload)
    cmd = ["ffmpeg", "-y", "-f", srcfmt, "-ar", str(rate), "-ac", str(channels),
           "-i", raw, "-c:a", codec, "-f", "sox"]
    if comment is not None:
        cmd += ["-metadata", "comment=" + comment]
    cmd.append(name + ".sox")
    subprocess.run(cmd, check=True, capture_output=True)
    os.remove(raw)
    data = open(name + ".sox", "rb").read()
    os.remove(name + ".sox")
    return data


def header(header_size, sample_count, rate, channels, comment_size, le=True):
    end = "<" if le else ">"
    magic = b".SoX" if le else b"XoS."
    return (magic + struct.pack(end + "I", header_size)
            + struct.pack(end + "Q", sample_count)
            + struct.pack(end + "d", rate)
            + struct.pack(end + "I", channels)
            + struct.pack(end + "I", comment_size))


def crafted():
    return {
        # fractional sample rate is truncated to int (8000)
        "sox_fractional_rate": header(28, 0, 8000.5, 1, 0) + cpay(100),
        # header_size 36 > 28: the demuxer skips the extra 8 bytes
        "sox_extra_skip": header(36, 0, 8000.0, 1, 0) + b"\xaa" * 8 + cpay(100),
        "sox_nan_rate": header(28, 0, float("nan"), 1, 0) + cpay(100),
        "sox_inf_rate": header(28, 0, float("inf"), 1, 0) + cpay(100),
        "sox_neg_rate": header(28, 0, -8000.0, 1, 0) + cpay(100),
        # (header_size + 4) & 7 != 0
        "sox_bad_align": header(29, 0, 8000.0, 1, 0) + cpay(100),
        "sox_hdr_lt_fixed": header(20, 0, 8000.0, 1, 0) + cpay(100),
        "sox_channels0": header(28, 0, 8000.0, 0, 0) + cpay(100),
        "sox_channels65536": header(28, 0, 8000.0, 65536, 0) + cpay(100),
        # declared comment 16 but the file ends after 3 comment bytes
        "sox_comment_truncated": header(44, 0, 8000.0, 1, 16) + b"abc",
        # comment_size > 0xFFFFFFFF - SOX_FIXED_HDR - 4
        "sox_comment_huge": header(28, 0, 8000.0, 1, 0)[:-4]
        + struct.pack("<I", 0xFFFFFFF0) + cpay(100),
        # big-endian stub: only the magic and 4 more bytes
        "sox_be_hdr_short": b"XoS." + struct.pack(">I", 28),
    }


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(" ".join(f"{b:02x}" for b in data[i:i + 32]))
    with open(name + ".sox.hex", "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    write_hex("sox_s32le_mono_8k", ffmpeg_mux("sox_s32le_mono_8k", "pcm_s32le", pay(4000), 8000, 1))
    write_hex("sox_s32le_stereo_44k1", ffmpeg_mux("sox_s32le_stereo_44k1", "pcm_s32le", pay(4000), 44100, 2))
    write_hex("sox_s32le_comment", ffmpeg_mux("sox_s32le_comment", "pcm_s32le", pay(1600), 8000, 1,
                                             comment="hello sox"))
    write_hex("sox_s32be_mono_8k", ffmpeg_mux("sox_s32be_mono_8k", "pcm_s32be", pay(1600), 8000, 1))
    write_hex("sox_s32le_empty", ffmpeg_mux("sox_s32le_empty", "pcm_s32le", b"", 8000, 1))
    for name, data in crafted().items():
        write_hex(name, data)
