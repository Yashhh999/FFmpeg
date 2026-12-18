#!/usr/bin/env python3
"""Assemble the MTV fixtures used by tests/oracle_4xm_mtv_brstm.rs.

mtv has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/mtv.c. Run this from tests/mtv/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header (512 bytes, little-endian):
  [0..3)   "AMV"      [3..7) file size   [7..11) segments
  [43..46) audio id   [46..48) audio bitrate
  [48..51) color fmt  [51] bpp   [52..54) width
  [54..56) height     [56..58) image segment size   [62..64) audio subsegments
After the header each full segment is `subsegments` audio subchunks
(12 padding + 500 bytes) followed by one image segment.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def mtv(width, height, seg, br, sub, bpp=16, audio_payload=None, segments=2):
    hdr = bytearray(512)
    hdr[0:3] = b"AMV"
    struct.pack_into("<I", hdr, 3, 0)   # file size
    struct.pack_into("<I", hdr, 7, 0)   # segments
    hdr[43:46] = b"MP3"
    struct.pack_into("<H", hdr, 46, br)
    hdr[51] = bpp
    struct.pack_into("<H", hdr, 52, width)
    struct.pack_into("<H", hdr, 54, height)
    struct.pack_into("<H", hdr, 56, seg)
    struct.pack_into("<H", hdr, 62, sub)
    ap = audio_payload if audio_payload is not None else bytes([0xAA]) * 500
    assert len(ap) == 500
    data = bytes(hdr)
    for i in range(segments):
        for j in range(max(sub, 1)):
            data += b"\x00" * 12 + ap
        data += bytes([(i * 17 + j) & 0xFF for j in range(seg)])
    return data


FIXTURES = {
    "mtv_basic": mtv(8, 4, 64, 128, 2),
    # width derived from height/segment size
    "mtv_derived_width": mtv(0, 4, 64, 128, 2),
    # bpp != 16 -> probe score 25
    "mtv_bpp8": mtv(8, 4, 64, 128, 2, bpp=8),
    # no audio -> AVERROR_PATCHWELCOME
    "mtv_no_audio": mtv(8, 4, 64, 128, 0),
    # (audio_br / 4) / subsegments == 0
    "mtv_fps0": mtv(8, 4, 64, 0, 2),
    # width/height/segment size all invalid
    "mtv_bad_dims": mtv(0, 0, 0, 128, 2),
}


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
        path = HERE / f"{name}.mtv"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        with open(HERE / f"{name}.mtv.hex", "w", newline="\n") as f:
            f.write(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.mtv.ffprobe.txt").write_text(ref, newline="\n")
        print(f"{name}.mtv: {len(data)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
