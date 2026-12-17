#!/usr/bin/env python3
"""Craft the Beam SIFF fixtures used by tests/oracle_misc_demuxers.rs.

The FATE suite has a real sample (SIFF/INTRO_B.VB, ~1.7 MB) which was used
as a development oracle, but it is too large to embed; the committed files
are therefore built from the header logic of libavformat/siff.c. Run this
from tests/siff/ to (re)write the committed *.vb.hex / *.son.hex inputs;
the matching *.ffprobe.txt references are captured separately with:

  ffprobe -show_format -show_streams -show_packets <file>.vb

VBV1 layout:
  'SIFF' u32le size 'VBV1'
  'VBHD' u32be 32 u16le version u16le width u16le height [4 bytes]
        u16le frames u16le bits u16le rate [16 bytes]
  'BODY' u32le size
  frames: u32le pktsize u16le flags [4-byte GMC] [u32le audio size]
          video bytes audio bytes
where pktsize counts the pktsize field itself, the flags, the optional
audio-size field and both payloads; the audio-size field counts itself plus
the audio payload.

SOUN layout:
  'SIFF' u32le size 'SOUN'
  'SHDR' u32be 8 [4 bytes] u16le rate u16le bits
  'BODY' u32le size
  payload
"""
import struct


def pay(n, start=0):
    return bytes(((start + i) * 37 + 11) & 0xFF for i in range(n))


def vbhd(width=320, height=200, frames=2, bits=8, rate=8000, version=1, chunk_size=32):
    return (b"VBHD" + struct.pack(">I", chunk_size)
            + struct.pack("<HHH", version, width, height) + b"\x00" * 4
            + struct.pack("<HHH", frames, bits, rate) + b"\x00" * 16)


def vbv1(frames_data, frames=2, bits=8, rate=8000, width=320, height=200,
         version=1, body=True, vbhd_size=32):
    b = b"SIFF" + struct.pack("<I", 0) + b"VBV1"
    b += vbhd(width, height, frames, bits, rate, version, vbhd_size)
    if body:
        b += b"BODY" + struct.pack("<I", 0)
    return b + frames_data


def shdr(rate=8000, bits=8, size_be=8):
    return b"SHDR" + struct.pack(">I", size_be) + b"\x00" * 4 + struct.pack("<HH", rate, bits)


def soun(payload, rate=8000, bits=8, body=True, shdr_size_be=8):
    b = b"SIFF" + struct.pack("<I", 0) + b"SOUN" + shdr(rate, bits, shdr_size_be)
    if body:
        b += b"BODY" + struct.pack("<I", 0)
    return b + payload


def frame(flags, video, audio=b"", gmc=b"\x11\x22\x33\x44"):
    pktsize = (4 + 2 + (4 if flags & 0x04 else 0) + (4 if flags & 0x01 else 0)
               + len(video) + len(audio))
    f = struct.pack("<IH", pktsize, flags)
    if flags & 0x01:
        f += gmc
    if flags & 0x04:
        f += struct.pack("<I", 4 + len(audio))
    return f + video + audio


CASES = {
    # (name, extension, bytes)
    "siff_vbv1_video_only": (".vb", vbv1(frame(0, pay(40, 1)) + frame(0, pay(60, 2)), frames=2, rate=0)),
    "siff_vbv1_av": (".vb", vbv1(frame(0x04, pay(50, 3), pay(100, 4)) + frame(0, pay(60, 5)), frames=2)),
    "siff_vbv1_gmc": (".vb", vbv1(frame(0x01, pay(40, 6)) + frame(0, pay(20, 7)), frames=2, rate=0)),
    "siff_vbv1_av_gmc": (".vb", vbv1(frame(0x05, pay(30, 8), pay(70, 9)) + frame(0, pay(20, 10)), frames=2)),
    "siff_vbv1_frames0": (".vb", vbv1(b"", frames=0)),
    "siff_vbv1_bad_vbhd": (".vb", b"SIFF" + struct.pack("<I", 0) + b"VBV1" + b"XBHD"
                          + struct.pack(">I", 32) + b"\x00" * 32 + b"BODY" + struct.pack("<I", 0)),
    "siff_vbv1_bad_size": (".vb", vbv1(frame(0, pay(10)), frames=1, vbhd_size=31)),
    "siff_vbv1_bad_version": (".vb", vbv1(frame(0, pay(10)), frames=1, version=2)),
    "siff_missing_body": (".vb", vbv1(frame(0, pay(10)), frames=1, body=False)),
    "siff_bad_tag": (".vb", b"SIFF" + struct.pack("<I", 0) + b"XXXX" + b"\x00" * 16),
    "siff_soun": (".son", soun(pay(9000), rate=8000, bits=8)),
    "siff_soun_rate0": (".son", soun(pay(100), rate=0, bits=8)),
    "siff_soun_bad_shdr": (".son", b"SIFF" + struct.pack("<I", 0) + b"SOUN" + b"XHDR"
                           + struct.pack(">I", 8) + b"\x00" * 8 + b"BODY" + struct.pack("<I", 0) + pay(10)),
    "siff_soun_bad_size": (".son", soun(pay(10), shdr_size_be=9)),
    "siff_vbv1_pktsize_lt4": (".vb", vbv1(struct.pack("<IH", 3, 0), frames=1, rate=0)),
    # ffio_limit() truncates the oversized video chunk to the bytes left
    "siff_vbv1_truncated_video": (".vb", vbv1(struct.pack("<IH", 4 + 2 + 100, 0) + pay(10), frames=1, rate=0)),
    # sndsize - 4 = -2 -> av_get_packet EINVAL
    "siff_vbv1_sndsize_lt4": (".vb", vbv1(struct.pack("<IH", 4 + 2 + 4 + 10, 0x04) + struct.pack("<I", 2) + pay(10), frames=1)),
    # short audio read, then the video chunk fails the pktsize sanity check
    "siff_vbv1_sndsize_gt_pkt": (".vb", vbv1(struct.pack("<IH", 4 + 2 + 4 + 10, 0x04) + struct.pack("<I", 100) + pay(10), frames=1)),
    # short audio read leaves AVIO at EOF: the zero-length video read returns
    # AVERROR_EOF -> INVALIDDATA
    "siff_vbv1_partial_audio": (".vb", vbv1(struct.pack("<IH", 4 + 2 + 4 + 10, 0x04) + struct.pack("<I", 14) + pay(3), frames=1)),
    # frames = 1: the extra frame is never read
    "siff_vbv1_extra_data": (".vb", vbv1(frame(0, pay(10)) + frame(0, pay(10)) + b"extra", frames=1, rate=0)),
}


def write_hex(name, ext, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(" ".join(f"{b:02x}" for b in data[i:i + 32]))
    with open(name + ext + ".hex", "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    for name, (ext, data) in CASES.items():
        write_hex(name, ext, data)
