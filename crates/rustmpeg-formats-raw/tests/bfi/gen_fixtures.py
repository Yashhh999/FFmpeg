#!/usr/bin/env python3
"""Assemble the BFI fixtures used by tests/oracle_bfi_bmv_yop.rs.

BFI has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/bfi.c. Run this from tests/bfi/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header (little-endian):
  [0..4)   "BF&I"
  [4..8)   unused
  [8..12)  chunk header offset (chunks start at chunk_header - 3)
  [12..16) frame count
  [16..28) unused
  [28..32) fps
  [32..44) unused
  [44..48) width
  [48..52) height
  [52..60) unused
  [60..828) palette
  [828..832) audio sample rate
Chunks on disk start with "IVAS" (the C accumulator compares against
MKTAG('S','A','V','I') byte-reversed), then five u32: chunk size, unused,
audio offset, unused, video offset. Audio data then video data follow.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

# A valid 8x8 BFI video packet: 4-byte unpacked size, then a fill run
# (code 3, length 32 -> 64 pixels) with two colours.
VID = b"\x00\x00\x00\x00" + bytes([0xC0 | 32, 0x11, 0x22])


def header(nframes=2, fps=10, width=8, height=8, rate=8000,
           chunk_header=None, palette=None, magic=b"BF&I", truncate=None):
    pal = palette if palette is not None else bytes((i * 3) & 0xFF for i in range(768))
    pre = (magic + b"\x00" * 4
           + struct.pack("<I", 0)
           + struct.pack("<I", nframes & 0xFFFFFFFF)
           + b"\x00" * 12
           + struct.pack("<I", fps & 0xFFFFFFFF)
           + b"\x00" * 12
           + struct.pack("<II", width & 0xFFFFFFFF, height & 0xFFFFFFFF)
           + b"\x00" * 8 + pal
           + struct.pack("<I", rate & 0xFFFFFFFF))
    if truncate is not None:
        return pre[:truncate]
    out = bytearray(pre)
    out[8:12] = struct.pack("<I", (len(pre) + 3 if chunk_header is None
                                  else chunk_header) & 0xFFFFFFFF)
    return bytes(out)


def chunk(audio, video, audio_offset=0, video_offset=None, chunk_size=None):
    vo = len(audio) if video_offset is None else video_offset
    cs = len(audio) + len(video) if chunk_size is None else chunk_size
    return (b"IVAS" + struct.pack("<IIIII", cs & 0xFFFFFFFF, 0,
                                 audio_offset & 0xFFFFFFFF, 0,
                                 vo & 0xFFFFFFFF) + audio + video)


FIXTURES = {
    "bfi_basic": header(nframes=2)
                 + chunk(b"\xAA" * 10, VID)
                 + chunk(b"\xBB" * 5, b"\x00\x00\x00\x00"),
    "bfi_fps0": header(nframes=1, fps=0) + chunk(b"\x11" * 4, VID),
    "bfi_rate0": header(nframes=1, rate=0) + chunk(b"\x11" * 4, VID),
    "bfi_chunk_hdr_small": header(nframes=1, chunk_header=2)
                           + chunk(b"\x11", VID),
    "bfi_nframes_neg": header(nframes=-1) + chunk(b"\x11", VID),
    # Palette extradata cut short: ff_get_extradata -> AVERROR_INVALIDDATA.
    "bfi_trunc_palette": header(nframes=1, truncate=500),
    # audio offset past video offset -> read_packet INVALIDDATA.
    "bfi_bad_offsets": header(nframes=1)
                       + chunk(b"\x22" * 6, VID, audio_offset=20, video_offset=10),
    # First chunk has no video payload (EAGAIN), second is normal.
    "bfi_video_zero": header(nframes=2)
                      + chunk(b"\x33" * 4, b"")
                      + chunk(b"\x44" * 3, VID),
    # More frames announced than chunks: the scan hits EOF -> INVALIDDATA.
    "bfi_nframes_extra": header(nframes=3) + chunk(b"\x55" * 4, VID),
    # Chunk payload cut short: the audio packet is short (CORRUPT), the
    # following video read hits EOF.
    "bfi_trunc_chunk": header(nframes=1) + chunk(b"\x66" * 10, VID)[:29],
    "bfi_empty": b"",
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-f", "bfi", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.bfi"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.bfi.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.bfi.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.bfi: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
