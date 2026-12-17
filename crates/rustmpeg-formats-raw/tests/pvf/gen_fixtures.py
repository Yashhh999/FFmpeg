#!/usr/bin/env python3
"""Craft the PVF fixtures used by tests/oracle_misc_demuxers.rs.

There is no PVF muxer/encoder in FFmpeg 9.1 and no PVF sample in the FATE
suite, so the files are built from the header logic of
libavformat/pvfdec.c. Run this from tests/pvf/ to (re)write the committed
*.pvf.hex inputs; the matching *.ffprobe.txt references are captured
separately with:

  ffprobe -show_format -show_streams -show_packets <file>.pvf

Layout: "PVF1\\n" then one text line "channels sample_rate bits_per_sample"
(read with ff_get_line into a 32-byte buffer), then raw PCM.
"""
import struct  # noqa: F401  (kept for parity with the other generators)


def pay(n, start=0):
    return bytes(((start + i) * 37 + 11) & 0xFF for i in range(n))


CASES = {
    "pvf_s16be_stereo": b"PVF1\n2 44100 16\n" + pay(5000),
    # bps 8 maps to PCM S8 (sflags 0xFFFF = signed)
    "pvf_u8_mono": b"PVF1\n1 8000 8\n" + pay(1200),
    "pvf_s24be_stereo": b"PVF1\n2 48000 24\n" + pay(1200),
    # 12 bits round up to a 16-bit codec, block_align stays 12*ch/8
    "pvf_bps12": b"PVF1\n1 8000 12\n" + pay(600),
    "pvf_bps20": b"PVF1\n1 8000 20\n" + pay(600),
    "pvf_bps32": b"PVF1\n1 8000 32\n" + pay(600),
    "pvf_bps64": b"PVF1\n1 8000 64\n" + pay(600),
    # bps > 64 -> ff_get_pcm_codec_id returns NONE, header still succeeds
    "pvf_bps65": b"PVF1\n1 8000 65\n" + pay(100),
    # block_align = 1*1/8 = 0 -> ff_pcm_default_packet_size EINVAL
    "pvf_bps1": b"PVF1\n1 8000 1\n" + pay(100),
    "pvf_bad_channels0": b"PVF1\n0 8000 16\n" + pay(100),
    "pvf_bad_channels513": b"PVF1\n513 8000 16\n" + pay(100),
    "pvf_bad_rate0": b"PVF1\n1 0 16\n" + pay(100),
    "pvf_bad_bps0": b"PVF1\n1 8000 0\n" + pay(100),
    "pvf_garbage_line": b"PVF1\nhello world\n" + pay(100),
    "pvf_short_line": b"PVF1\n1 8000\n" + pay(100),
    # ff_get_line stores at most maxlen-1 = 31 chars
    "pvf_long_line": b"PVF1\n" + b"1" * 31 + b" 8000 16\n" + pay(100),
    "pvf_crlf": b"PVF1\n1 8000 16\r\n" + pay(300),
    # lone '\r': the next byte is pushed back
    "pvf_cr_only": b"PVF1\n1 8000 16\r" + pay(300),
    "pvf_no_newline_eof": b"PVF1\n1 8000 16",
    "pvf_hdr_only": b"PVF1\n1 8000 16\n",
    "pvf_spaces": b"PVF1\n  2   44100   16  \n" + pay(600),
    "pvf_plus_sign": b"PVF1\n+2 +44100 +16\n" + pay(600),
    "pvf_negative": b"PVF1\n-1 8000 16\n" + pay(100),
    # sscanf stops after three conversions
    "pvf_extra_line": b"PVF1\n1 8000 16 junk\n" + pay(300),
    "pvf_max_rate": b"PVF1\n1 2147483647 16\n" + pay(100),
}


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(" ".join(f"{b:02x}" for b in data[i:i + 32]))
    with open(name + ".pvf.hex", "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    for name, data in CASES.items():
        write_hex(name, data)
