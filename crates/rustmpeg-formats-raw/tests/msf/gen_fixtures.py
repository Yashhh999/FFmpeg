#!/usr/bin/env python3
"""Craft the Sony MSF fixtures used by tests/oracle_misc_demuxers.rs.

There is no MSF muxer/encoder in FFmpeg 9.1 (and no MSF sample in the FATE
suite), so the files are built from the header logic of libavformat/msf.c.
Run this from tests/msf/ to (re)write the committed *.msf.hex inputs; the
matching *.ffprobe.txt references are captured separately with:

  ffprobe -show_format -show_streams -show_packets <file>.msf

Layout (big endian, 64-byte header, packets start at 0x40):
  [0..4)   "MSF\\0"  (probe only checks 'M','S','F')
  [4..8)   codec id (0/1 PCM S16BE/LE, 3 ADPCM PSX, 4/5/6 ATRAC3, 7 MP3)
  [8..12)  channels
  [12..16) data size (only feeds the stream duration estimate)
  [16..20) sample rate
  [20..64) zero padding
"""
import struct


def hdr(codec, channels, size, rate, magic=b"MSF\x00"):
    return magic + struct.pack(">IIII", codec, channels, size, rate) + b"\x00" * 44


def pay(n, start=0):
    return bytes(((start + i) * 37 + 11) & 0xFF for i in range(n))


CASES = {
    "msf_pcm16be_stereo": hdr(0, 2, 4096, 44100) + pay(5000),
    "msf_pcm16le_mono": hdr(1, 1, 1024, 8000) + pay(2048),
    "msf_adpcm_psx": hdr(3, 2, 4096, 48000) + pay(1024),
    "msf_atrac3_c4": hdr(4, 2, 1920, 44100) + pay(384),
    "msf_atrac3_c5": hdr(5, 1, 304, 22050) + pay(304),
    "msf_atrac3_c6": hdr(6, 1, 384, 32000) + pay(384),
    # 32 channels > UINT16_MAX / 2048 -> INVALIDDATA
    "msf_atrac3_ch32": hdr(4, 32, 2000, 8000) + pay(100),
    # codec 7 sets need_parsing = FULL_RAW; ffprobe packetises via the parser
    "msf_mp3": hdr(7, 2, 0, 44100) + pay(5000),
    "msf_mp3_lowrate": hdr(7, 1, 0, 22050) + pay(1000),
    # codec 2 is not handled -> AVERROR_PATCHWELCOME
    "msf_codec2": hdr(2, 1, 100, 8000) + pay(100),
    # codec > 16 lowers the probe score to 20
    "msf_unknown_codec": hdr(17, 1, 100, 8000) + pay(100),
    "msf_bad_channels": hdr(0, 0, 100, 8000) + pay(100),
    "msf_bad_rate": hdr(0, 1, 100, 0) + pay(100),
    "msf_hdr_only": hdr(0, 1, 100, 8000),
    "msf_truncated_header": b"MSF\x00" + b"\x00\x00\x00\x00" + b"\x00\x00",
    "msf_packet_partial": hdr(0, 1, 512, 8000) + pay(1500),
    # the demuxer never checks the magic
    "msf_magic_bad": hdr(0, 1, 100, 8000, magic=b"MSX\x00"),
}


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(" ".join(f"{b:02x}" for b in data[i:i + 32]))
    with open(name + ".msf.hex", "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    for name, data in CASES.items():
        write_hex(name, data)
