#!/usr/bin/env python3
"""Generate the RSO fixtures used by tests/oracle_misc_demuxers.rs.

RSO has both a muxer and a demuxer in FFmpeg 9.1, so the main fixtures are
genuine ffmpeg 9.1 output (they double as the byte-exact muxer reference).
The extra header-edge fixtures are crafted. Run this from tests/rso/ with
ffmpeg 9.1 on PATH to (re)write the committed *.rso.hex inputs; the matching
*.ffprobe.txt references are captured separately with:

  ffprobe -f rso -show_format -show_streams -show_packets <file>.rso

Header (big endian, 8 bytes): u16 codec tag (0x0100 PCM U8,
0x0101 ADPCM IMA WAV), u16 data size, u16 sample rate, u16 play mode.
"""
import os
import struct
import subprocess


def pay(n, start=0):
    return bytes(((start + i) * 41 + 3) & 0xFF for i in range(n))


def cpay(n):
    """Payload bytes of the crafted header-edge fixtures."""
    return bytes((i * 37 + 11) & 0xFF for i in range(n))


def ffmpeg_mux(name, rate, payload):
    raw = name + ".raw"
    open(raw, "wb").write(payload)
    subprocess.run(
        ["ffmpeg", "-y", "-f", "u8", "-ar", str(rate), "-ac", "1", "-i", raw,
         "-c:a", "pcm_u8", "-f", "rso", name + ".rso"],
        check=True, capture_output=True,
    )
    os.remove(raw)
    data = open(name + ".rso", "rb").read()
    os.remove(name + ".rso")
    return data


def crafted():
    return {
        # rate 0 is accepted by the demuxer (time base stays 0/1)
        "rso_rate0": struct.pack(">HHHH", 0x0100, 100, 0, 0) + cpay(100),
        # ADPCM tag is rejected with AVERROR_PATCHWELCOME
        "rso_adpcm_tag": struct.pack(">HHHH", 0x0101, 100, 8000, 0) + cpay(100),
        # unknown tag -> codec NONE -> PATCHWELCOME
        "rso_unknown_tag": struct.pack(">HHHH", 0x0200, 100, 8000, 0) + cpay(100),
        "rso_odd_tag": struct.pack(">HHHH", 0x0141, 100, 8000, 0) + cpay(100),
        "rso_hdr_only": struct.pack(">HHHH", 0x0100, 0, 8000, 0),
        # 2 bytes: id ok, everything else reads 0 at EOF
        "rso_truncated": b"\x01\x00",
    }


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(" ".join(f"{b:02x}" for b in data[i:i + 32]))
    with open(name + ".rso.hex", "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    write_hex("rso_u8_mono_8k", ffmpeg_mux("rso_u8_mono_8k", 8000, pay(3000)))
    write_hex("rso_u8_mono_44k1", ffmpeg_mux("rso_u8_mono_44k1", 44100, pay(5000)))
    write_hex("rso_u8_empty", ffmpeg_mux("rso_u8_empty", 8000, b""))
    write_hex("rso_u8_exact_512", ffmpeg_mux("rso_u8_exact_512", 8000, pay(1024)))
    for name, data in crafted().items():
        write_hex(name, data)
