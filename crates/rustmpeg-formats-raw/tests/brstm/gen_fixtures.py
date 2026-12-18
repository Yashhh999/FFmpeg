#!/usr/bin/env python3
"""Assemble the BRSTM/BFSTM fixtures used by tests/oracle_4xm_mtv_brstm.rs.

brstm has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/brstm.c. Run this from tests/brstm/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

BRSTM layout:
  [0..4) "RSTM"  [4..6) BOM  [6] major  [7] minor  [8..12) file size
  [12..14) header size  then "HEAD": codec/loop/channels/rate/duration/
  data offset/block counters, then SEEK or ADPC, then DATA.
BFSTM ("FSTM"/"CSTM") uses a section table (INFO/SEEK/DATA/REGN) and an
"INFO" chunk instead of "HEAD".
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def brstm_pcm(le=False, codec=1, channels=2, rate=32000, blocks=2,
              block_size=16, spb=8, last_used=8, last_samples=4, last_size=16,
              loop=0, loop_start=0):
    e = "<" if le else ">"
    head_size = 0x70
    out = bytearray()
    out += b"RSTM"
    out += b"\xff\xfe" if le else b"\xfe\xff"
    out += bytes([1, 0])
    out += b"\x00" * 4
    out += struct.pack(e + "H", 14)
    pos = len(out)
    assert pos == 14
    out += b"HEAD"
    head = bytearray(head_size - 4)
    struct.pack_into(e + "I", head, 0, head_size)
    struct.pack_into(e + "I", head, 8, 0x30)
    struct.pack_into(e + "I", head, 24, 32)
    head[52] = codec
    head[53] = loop
    head[54] = channels
    struct.pack_into(e + "H", head, 56, rate)
    if loop:
        struct.pack_into(e + "I", head, 60, loop_start)
    struct.pack_into(e + "I", head, 64, 1234)
    data_start = pos + head_size + 8
    struct.pack_into(e + "I", head, 68, data_start)
    struct.pack_into(e + "I", head, 72, blocks)
    struct.pack_into(e + "I", head, 76, block_size)
    struct.pack_into(e + "I", head, 80, spb)
    struct.pack_into(e + "I", head, 84, last_used)
    struct.pack_into(e + "I", head, 88, last_samples)
    struct.pack_into(e + "I", head, 92, last_size)
    out += bytes(head)
    assert len(out) == pos + head_size
    payload = bytes(
        (i * 7 + 3) & 0xFF
        for i in range((blocks - 1) * block_size * channels + last_size * channels)
    )
    out += b"DATA" + struct.pack(e + "I", len(payload) + 8) + payload
    return bytes(out)


def brstm_adpcm(le=False, channels=1, rate=22050, blocks=2, block_size=16,
                spb=14, last_used=16, last_samples=14, last_size=16):
    e = "<" if le else ">"
    head_size = 0xC0
    out = bytearray()
    out += b"RSTM"
    out += b"\xff\xfe" if le else b"\xfe\xff"
    out += bytes([1, 0])
    out += b"\x00" * 4
    out += struct.pack(e + "H", 14)
    pos = 14
    out += b"HEAD"
    head = bytearray(head_size - 4)
    struct.pack_into(e + "I", head, 0, head_size)
    struct.pack_into(e + "I", head, 8, 0x30)
    struct.pack_into(e + "I", head, 24, 32)
    struct.pack_into(e + "I", head, 44, 32)
    struct.pack_into(e + "I", head, 32, 96)
    for i in range(32):
        head[108 + i] = (0x40 + i) & 0xFF
    head[52] = 2  # ADPCM THP
    head[54] = channels
    struct.pack_into(e + "H", head, 56, rate)
    struct.pack_into(e + "I", head, 64, 999)
    adpc_size = blocks * channels * 4
    data_off = pos + head_size + 8 + adpc_size + 8
    struct.pack_into(e + "I", head, 68, data_off)
    struct.pack_into(e + "I", head, 72, blocks)
    struct.pack_into(e + "I", head, 76, block_size)
    struct.pack_into(e + "I", head, 80, spb)
    struct.pack_into(e + "I", head, 84, last_used)
    struct.pack_into(e + "I", head, 88, last_samples)
    struct.pack_into(e + "I", head, 92, last_size)
    out += bytes(head)
    adpc = bytes([(i * 3 + 1) & 0xFF for i in range(adpc_size)])
    out += b"ADPC" + struct.pack(e + "I", adpc_size + 8) + adpc
    payload = bytes(
        (i * 5 + 2) & 0xFF
        for i in range((blocks - 1) * block_size * channels + last_size * channels)
    )
    out += b"DATA" + struct.pack(e + "I", len(payload) + 8) + payload
    return bytes(out)


def bfstm(le=True, codec=1, channels=2, rate=32000, blocks=2, block_size=16,
          spb=8, last_used=8, last_samples=4, last_size=16):
    e = "<" if le else ">"
    info_off = 0x50
    head_size = 0x80 if codec != 2 else 0xB0
    adpc_size = blocks * channels * 4 if codec == 2 else 0
    data_chunk = info_off + head_size + (8 + adpc_size if adpc_size else 0)
    sections = b""
    sections += struct.pack(e + "HHII", 0x4000, 0, info_off, 0x100)
    sections += struct.pack(e + "HHII", 0x4001, 0, 0, 0)
    sections += struct.pack(e + "HHII", 0x4002, 0, data_chunk, 0)
    sections += struct.pack(e + "HHII", 0x4003, 0, 0, 0)
    out = bytearray()
    out += b"FSTM"
    out += b"\xff\xfe" if le else b"\xfe\xff"
    out += struct.pack(e + "H", 8 + 12 + len(sections))
    out += struct.pack(e + "I", 0x00030000)
    out += struct.pack(e + "I", 0)
    out += struct.pack(e + "H", 4)
    out += b"\x00\x00"
    out += sections
    out += b"\x00" * (info_off - len(out))
    pos = len(out)
    out += b"INFO"
    head = bytearray(head_size - 4)
    struct.pack_into(e + "I", head, 0, head_size)
    struct.pack_into(e + "I", head, 8, 0x30)
    struct.pack_into(e + "I", head, 24, 32)
    if codec == 2:
        struct.pack_into(e + "I", head, 44, 80)
        for i in range(32):
            head[116 + i] = (0x80 + i) & 0xFF
    head[52] = codec
    head[54] = channels
    struct.pack_into(e + "I", head, 56, rate)
    struct.pack_into(e + "I", head, 64, 777)
    struct.pack_into(e + "I", head, 68, blocks)
    struct.pack_into(e + "I", head, 72, block_size)
    struct.pack_into(e + "I", head, 76, spb)
    struct.pack_into(e + "I", head, 80, last_used)
    struct.pack_into(e + "I", head, 84, last_samples)
    struct.pack_into(e + "I", head, 88, last_size)
    out += bytes(head)
    assert len(out) == pos + head_size, (len(out), pos + head_size)
    if adpc_size:
        adpc = bytes([(i * 9 + 4) & 0xFF for i in range(adpc_size)])
        out += b"ADPC" + struct.pack(e + "I", adpc_size + 8) + adpc
    payload = bytes(
        (i * 11 + 5) & 0xFF
        for i in range((blocks - 1) * block_size * channels + last_size * channels)
    )
    if codec == 2:
        out += (b"DATA" + struct.pack(e + "I", 24 + len(payload) + 8)
                + b"\x00" * 24 + payload)
    else:
        out += b"DATA" + struct.pack(e + "I", len(payload) + 8) + payload
    return bytes(out)


FIXTURES = {
    "brstm_pcm16_be": brstm_pcm(),
    "brstm_pcm16_le": brstm_pcm(le=True),
    "brstm_pcm_loop": brstm_pcm(loop=1, loop_start=16000),
    "brstm_adpcm_be": brstm_adpcm(),
    "brstm_adpcm_le": brstm_adpcm(le=True),
    "bfstm_pcm16_le": bfstm(),
    "bfstm_adpcm_be": bfstm(le=False, codec=2, channels=1, rate=22050,
                           spb=14, last_used=16, last_samples=14, last_size=16),
}


def _mutate(base, off, data):
    d = bytearray(base)
    d[off:off + len(data)] = data
    return bytes(d)


_pcm = brstm_pcm()
FIXTURES["brstm_bom_bad"] = _mutate(_pcm, 4, b"\x12\x34")
FIXTURES["brstm_codec_bad"] = _mutate(_pcm, 70, b"\x03")
FIXTURES["brstm_size_small"] = _mutate(_pcm, 18, struct.pack(">I", 8))
FIXTURES["brstm_h1_big"] = _mutate(_pcm, 26, struct.pack(">I", 0x1000))


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True, text=True)
    text = r.stdout.replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.replace("\r\n", "\n").strip().splitlines()
        text += f"[rc={r.returncode}]\n"
        if err:
            text += "[stderr=%s]\n" % err[-1].split(": ", 1)[-1]
    return text


def main():
    for name, data in FIXTURES.items():
        ext = ".bfstm" if name.startswith("bfstm") else ".brstm"
        path = HERE / f"{name}{ext}"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        with open(HERE / f"{name}{ext}.hex", "w", newline="\n") as f:
            f.write(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}{ext}.ffprobe.txt").write_text(ref, newline="\n")
        print(f"{name}{ext}: {len(data)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
