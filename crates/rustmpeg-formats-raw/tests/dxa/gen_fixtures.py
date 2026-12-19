#!/usr/bin/env python3
"""Craft the DXA fixtures used by tests/oracle_dxa.rs.

DXA has no muxer in FFmpeg 9.1, so files are built from the header logic of
libavformat/dxa.c:

  0  u32 'DEXA' (read LE), 4 u8 flags, 5 u16 BE frames, 7 i32 BE frame
  duration, 11 u16 BE width, 13 u16 BE height
  15 u32 'WAVE' (LE) for an embedded WAV stream:
       BE32 size (video chunks start at 23 + size), 16 skipped bytes,
       LE32 fmt size + fmt body, then chunks until 'data'
  video chunks: 'FRAM' u8 x BE32 size payload | 'NULL' | 'CMAP' + 768 bytes

Each fixture is written as `<name>.dxa` for the ffprobe capture and kept as
`<name>.dxa.hex`; the ffprobe reference is `<name>.dxa.ffprobe.txt`
(stdout + [stderr] + [rc=N]).

Run this from tests/dxa/ with ffprobe 9.1 on PATH.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def hdr(frames=3, fps=40, w=32, h=24, flags=0):
    return b"DEXA" + bytes([flags]) + struct.pack(">HiHH", frames, fps, w, h)


def fram(payload, extra0=0, size=None):
    sz = len(payload) if size is None else size
    return b"FRAM" + bytes([extra0]) + struct.pack(">I", sz) + payload


def null():
    return b"NULL"


def cmap(pal):
    assert len(pal) == 768
    return b"CMAP" + pal


def payload(n, seed=0):
    return bytes(((seed + i) * 37 + 11) & 0xFF for i in range(n))


def wav_section(data_size, block_align=4, rate=44100, ch=2, bits=16, tag=1,
                fmt_size=16, byte_rate=None):
    byterate = rate * block_align if byte_rate is None else byte_rate
    fmt = struct.pack("<HHIIHH", tag, ch, rate, byterate, block_align, bits)
    if fmt_size > 16:
        fmt += struct.pack("<H", fmt_size - 16) + b"\x00" * (fmt_size - 16)
    fmt = fmt[:fmt_size]
    body = b"\x00" * 16 + struct.pack("<I", fmt_size) + fmt + b"data" + struct.pack("<I", data_size)
    return b"WAVE" + struct.pack(">I", len(body) + data_size) + body


FIXTURES = {}
pal = bytes(range(256)) * 3
FIXTURES["dxa_nosound"] = (hdr(frames=3) + b"\x00\x00\x00\x00"
                          + fram(payload(10, 1)) + null() + fram(payload(7, 2)))
FIXTURES["dxa_cmap"] = (hdr(frames=2) + b"XXXX" + cmap(pal)
                       + fram(payload(6, 3)) + null())
adata = payload(8, 9)
FIXTURES["dxa_sound_pcm"] = (hdr(frames=2, fps=0, w=16, h=16)
                            + wav_section(len(adata)) + adata
                            + fram(payload(5, 4)) + fram(payload(5, 5)))
FIXTURES["dxa_flags"] = (hdr(frames=1, fps=-40000, w=32, h=24, flags=0xC0)
                        + b"\x00\x00\x00\x00" + fram(payload(4, 6)))
FIXTURES["dxa_bad_tag"] = hdr(frames=1) + b"\x00\x00\x00\x00" + b"BLAH" + payload(4)
FIXTURES["dxa_trunc"] = (hdr(frames=1) + b"\x00\x00\x00\x00" + b"FRAM"
                        + bytes([0]) + struct.pack(">I", 100) + payload(4))
FIXTURES["dxa_noframes"] = hdr(frames=0) + b"\x00\x00\x00\x00"
FIXTURES["dxa_badmagic"] = b"DEXB" + hdr()[4:]
FIXTURES["dxa_short"] = b"DEXA\x00"
# inconsistent nAvgBytesPerSec: compute_bitrate() overrides it
FIXTURES["dxa_sound_rate_override"] = (hdr(frames=1, fps=0, w=8, h=8)
                                       + wav_section(4, byte_rate=1234) + payload(4, 10)
                                       + fram(payload(3, 11)))
# WAVEFORMATEXTENSIBLE: channel mask + PCM subformat GUID
EXT_FMT = (struct.pack("<HHIIHH", 0xFFFE, 2, 48000, 48000 * 4, 4, 16)
           + struct.pack("<H", 22) + struct.pack("<H", 16)
           + struct.pack("<I", 0x3) + struct.pack("<H", 1)
           + bytes([0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]))
FIXTURES["dxa_sound_extensible"] = (hdr(frames=1, fps=0, w=8, h=8)
                                    + b"WAVE" + struct.pack(">I", 16 + 4 + len(EXT_FMT) + 8 + 4)
                                    + b"\x00" * 16 + struct.pack("<I", len(EXT_FMT)) + EXT_FMT
                                    + b"data" + struct.pack("<I", 4) + payload(4, 12)
                                    + fram(payload(3, 13)))


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    (HERE / (name + ".dxa.hex")).write_text('\n'.join(lines) + ('\n' if lines else ''),
                                           newline='\n')


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.dxa"
        path.write_bytes(data)
        write_hex(name, data)
        ref = capture(path)
        (HERE / f"{name}.dxa.ffprobe.txt").write_text(ref, newline='\n')
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.dxa: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
