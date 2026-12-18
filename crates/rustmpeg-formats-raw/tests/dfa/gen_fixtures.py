#!/usr/bin/env python3
"""Assemble the DFA fixtures used by tests/oracle_xmd_dfa_wsaud.rs.

DFA has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/dfa.c. Run this from tests/dfa/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header (little-endian, 128 bytes):
  [0..4)   "DFIA"
  [4..6)   version (extradata; 0x100 implies SAR 2:1)
  [6..8)   frame count
  [8..10)  width
  [10..12) height
  [12..16) milliseconds per frame (0 -> 100)
  [16..128) padding
Frames are chains of 12-byte chunks (tag, payload_size, unused) + payload;
an EOFR chunk ends the frame (its payload is skipped).
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def header(version=0x100, frames=2, width=320, height=200, mspf=0x80, pad4=b"\x00" * 4):
    return (b"DFIA" + struct.pack("<HHHH", version & 0xFFFF, frames & 0xFFFF,
                                 width & 0xFFFF, height & 0xFFFF)
            + struct.pack("<I", mspf & 0xFFFFFFFF) + pad4 + b"\x00" * (128 - 20))


def chunk(tag, payload=b"", size=None):
    return tag + struct.pack("<II", len(payload) if size is None else size, 0) + payload


def frame(tag, payload, eofr_payload=b""):
    return chunk(tag, payload) + chunk(b"EOFR", eofr_payload)


FIXTURES = {
    "dfa_basic": (header()
                  + frame(b"FRM1", b"\x11" * 8)
                  + frame(b"FRM2", b"\x22" * 4, eofr_payload=b"\xEE" * 6)),
    # probe checks the word at offset 16 (padding!), not mspf at 12.
    "dfa_probe_100": header(frames=1, pad4=b"\x80\x00\x00\x00") + frame(b"FRM1", b"\x12" * 8),
    "dfa_mspf0": header(mspf=0) + frame(b"FRM1", b"\x33" * 12),
    "dfa_version0": header(version=0, frames=1, width=16, height=16, mspf=40)
                     + frame(b"FRM1", b"\x44" * 3),
    "dfa_probe_25": header(mspf=0x81, pad4=b"\x55" * 4) + frame(b"FRM1", b"\x55" * 5),
    # last chunk payload is truncated: append reaches EOF and errors.
    "dfa_trunc_payload": header() + b"FRM1" + struct.pack("<II", 64, 0) + b"\x66" * 10,
    # a non-EOFR chunk header exactly at EOF: the next 12-byte append hits EOF.
    "dfa_exact_eof": header() + b"FRM1" + struct.pack("<II", 0, 0),
    # EOFR payload is skipped before the next frame.
    "dfa_eofr_skip": header(frames=2) + frame(b"FRM1", b"\x77" * 6, eofr_payload=b"\xAA" * 10)
                      + frame(b"FRM2", b"\x88" * 2),
    # frame_size > INT_MAX - 4 -> AVERROR_INVALIDDATA.
    "dfa_huge_chunk": header() + b"FRM1" + struct.pack("<II", 0x7FFFFFFC, 0),
    "dfa_hdr_only": header(),
    "dfa_bad_magic": b"DFIX" + header()[4:] + frame(b"FRM1", b"\x99" * 4),
    "dfa_empty": b"",
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-f", "dfa", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.dfa"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.dfa.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.dfa.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.dfa: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
