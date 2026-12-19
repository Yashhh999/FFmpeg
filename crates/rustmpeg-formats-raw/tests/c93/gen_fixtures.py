#!/usr/bin/env python3
"""Craft the C93 fixtures used by tests/oracle_c93.rs.

C93 has no muxer in FFmpeg 9.1, so files follow the header logic of
libavformat/c93.c:

  2048-byte table: 512 x { u16le index; u8 length; u8 frames }
  block at index*2048: 32 x u32le frame offsets, then per frame
      { u16le video_size; video; u16le palette_size; palette;
        u16le audio_size; audio }
  audio_size > 42: 26-byte VOC header + VOC blocks (ff_voc_get_packet)

Run this from tests/c93/ with ffprobe 9.1 on PATH.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def records(entries):
    out = bytearray()
    for i in range(512):
        idx, ln, fr = entries[i] if i < len(entries) else (0, 0, 0)
        out += struct.pack("<HBB", idx, ln, fr)
    return bytes(out)


def frame(video, pal=b"", audio=b"", audio_size=None):
    asz = len(audio) if audio_size is None else audio_size
    return (struct.pack("<H", len(video)) + video
            + struct.pack("<H", len(pal)) + pal
            + struct.pack("<H", asz) + audio)


def payload(n, seed=0):
    return bytes(((seed + i) * 37 + 11) & 0xFF for i in range(n))


def block(entries):
    table, off = [], 128
    for e in entries:
        table.append(off)
        off += len(e)
    table += [0] * (32 - len(table))
    return (struct.pack("<32I", *table) + b"".join(entries)).ljust(2048, b"\x00")


def voc_chunk(body, rate_byte=0x80, codec_byte=0x00):
    return (b"x" * 26 + bytes([1]) + len(body).to_bytes(3, "little")
            + bytes([rate_byte, codec_byte]) + body)


def build(block0_entries, extra_blocks=3, rec_frames=None):
    """Block 0 holds block0_entries; records 0..3 chain (probe reads 16 bytes)."""
    blks = [block(block0_entries)]
    for b in range(extra_blocks):
        blks.append(block([frame(payload(2, 20 + b))]))
    recs = [(1 + i, 1, (len(block0_entries) if i == 0 else 1)) for i in range(len(blks))]
    return records(recs) + b"".join(blks)


pal = bytes((i * 7 + 3) & 0xFF for i in range(768))
FIXTURES = {
    "c93_video": build([frame(payload(5, 1)), frame(payload(6, 2))]),
    "c93_audio": build([frame(payload(4, 3), pal, voc_chunk(payload(16, 5)))]),
    "c93_audio_small": build([frame(payload(4, 4), b"", b"\x11" * 10)]),
    "c93_bad_pal": build([frame(payload(4, 6), b"\x00" * 10)]),
    "c93_pal_two": build([frame(payload(4, 8), pal), frame(payload(4, 9))]),
    "c93_voc_eof": build([frame(payload(4, 7), b"", b"y" * 26 + b"\x00" + (20).to_bytes(3, "little") + b"z" * 16)]),
    "c93_bad_frames": records([(1, 1, 33), (2, 1, 1), (3, 1, 1), (4, 1, 1)])
                      + block([frame(payload(4))]),
    "c93_short": b"\x01\x00\x00\x00",
    "c93_bad_probe": records([(1, 1, 1), (5, 0, 1)]) + block([frame(payload(0))]),
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-f", "c93", "-show_format",
            "-show_streams", "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    (HERE / (name + ".c93.hex")).write_text('\n'.join(lines) + ('\n' if lines else ''),
                                           newline='\n')


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.c93"
        path.write_bytes(data)
        write_hex(name, data)
        ref = capture(path)
        (HERE / f"{name}.c93.ffprobe.txt").write_text(ref, newline='\n')
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.c93: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
