#!/usr/bin/env python3
"""Assemble the BMV fixtures used by tests/oracle_bfi_bmv_yop.rs.

BMV has no muxer in FFmpeg 9.1, so every file is crafted from the packet
logic of libavformat/bmv.c. Run this from tests/bmv/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Chunk layout: one type byte, a 24-bit little-endian payload size, payload.
Type 0 = nop, 1 = end, 0x20 bit = the chunk starts with an audio packet of
`payload[0] * 65 + 1` bytes. ffprobe needs `-f bmv` (the demuxer has no
probe function).
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def bmv(chunks, tail=b""):
    out = bytearray()
    for typ, payload in chunks:
        out.append(typ)
        if typ in (0, 1):
            continue
        n = len(payload)
        out += bytes([n & 0xFF, (n >> 8) & 0xFF, (n >> 16) & 0xFF])
        out += payload
    return bytes(out + tail)


def audio_chunk(n, fill=0x10):
    # payload[0] = n -> audio packet size n*65+1, duration n*32; the payload
    # must stay larger than the audio packet.
    return (0x20, bytes([n]) + bytes((fill + i) & 0xFF for i in range(199)))


FIXTURES = {
    "bmv_basic": bmv([
        (2, bytes(range(8))),
        audio_chunk(1),
        (3, b"\xAA" * 4),
        (1, b""),
    ]),
    "bmv_nop": bmv([(0, b""), (0, b""), (2, b"\x01\x02\x03"), (1, b"")]),
    "bmv_end_only": bmv([(1, b"")]),
    # trailing garbage after BMV_END is never read
    "bmv_tail": bmv([(2, b"\x05\x06"), (1, b"")], tail=b"garbage!"),
    "bmv_size0": bmv([(2, b"")]),
    # audio_size = 2*65+1 = 131 >= payload size 11
    "bmv_audio_bad": bmv([(0x20, bytes([2]) + b"\x00" * 10)]),
    # declared payload longer than the file: ffio_read_size -> INVALIDDATA
    "bmv_trunc": bmv([(2, b"ABCDEFGHIJ")])[:-4],
    # audio chunk followed by end: its video half is still emitted first
    "bmv_audio_then_end": bmv([audio_chunk(2, fill=0x40), (1, b"")]),
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-f", "bmv", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.bmv"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.bmv.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.bmv.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.bmv: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
