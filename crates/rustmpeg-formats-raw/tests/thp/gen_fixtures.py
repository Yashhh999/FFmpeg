#!/usr/bin/env python3
"""Assemble the THP fixtures used by tests/oracle_thp.rs.

THP has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/thp.c. Run this from tests/thp/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header (big-endian u32): magic "THP\\0", version, max buffer size, max
samples, fps f32 bits, frame count, first frame size, max size, component
table offset, data offset, first frame offset, last frame offset.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
COMPOFF = 0x40
FIRST_FRAME = 0x100


def fps_bits(fps):
    return struct.unpack(">I", struct.pack(">f", fps))[0]


def header(version=0x10000, fps=30.0, framecnt=2, first_framesz=0,
           compoff=COMPOFF, first_frame=FIRST_FRAME, maxsize=0):
    return struct.pack(">12I", 0x54485000, version & 0xFFFFFFFF, 0x1000, 0x100,
                       fps_bits(fps), framecnt & 0xFFFFFFFF,
                       first_framesz & 0xFFFFFFFF, maxsize & 0xFFFFFFFF,
                       compoff & 0xFFFFFFFF, 0, first_frame & 0xFFFFFFFF, 0)


def comps(entries, version=0x10000, width=320, height=200, ch=1, rate=22050,
          dur=22050):
    out = struct.pack(">I", len(entries)) + bytes(entries + [0] * (16 - len(entries)))
    for t in entries:
        if t == 0:
            out += struct.pack(">II", width, height)
            if version == 0x11000:
                out += struct.pack(">I", 0xDEADBEEF)
        elif t == 1:
            out += struct.pack(">III", ch, rate, dur)
    return out


def frame(video, audio=None, prev=0):
    fields = struct.pack(">II", prev, len(video))
    if audio is not None:
        fields += struct.pack(">I", len(audio))
    total = 4 + len(fields) + len(video) + (len(audio) if audio else 0)
    return struct.pack(">I", total) + fields + video + (audio or b"")


def build(frames, entries=(0, 1), version=0x10000, fps=30.0, comp_table=None,
          framecnt=None, **kw):
    fdata = b"".join(frame(v, a) for v, a in frames)
    first_framesz = len(frames[0][0]) + len(frames[0][1] or b"") + 4 + 8 + (
        4 if frames[0][1] is not None else 0)
    hdr = header(version=version, fps=fps,
                 framecnt=len(frames) if framecnt is None else framecnt,
                 first_framesz=first_framesz)
    table = comp_table if comp_table is not None else comps(list(entries), version=version)
    return (hdr.ljust(COMPOFF, b"\x00") + table).ljust(FIRST_FRAME, b"\x00") + fdata


VID = b"\x10" * 20
VID2 = b"\x20" * 8
AUD = b"\x30" * 4 + struct.pack(">I", 0x1234) + b"\x31" * 6
AUD2 = b"\x40" * 10

FIXTURES = {
    "thp_basic": build([(VID, AUD), (VID2, AUD2)]),
    "thp_video_only": build([(VID, None), (VID2, None)], entries=(0,)),
    "thp_version_11000": build([(VID, None)], entries=(0,), version=0x11000),
    "thp_audio_first": build([(VID, AUD)], entries=(1, 0)),
    "thp_dup_video": build([(VID, None)], entries=(0, 0)),
    "thp_no_video": build([(b"", AUD)], entries=(1,)),
    "thp_comp17": build([(VID, None)], entries=(0,),
                        comp_table=struct.pack(">I", 17) + bytes(16)),
    "thp_comp_huge": build([(VID, None)], entries=(0,),
                           comp_table=struct.pack(">I", 0xFFFFFFFF) + bytes(16)),
    "thp_bad_fps": build([(VID, None)], entries=(0,), fps=float("nan")),
    "thp_fps0": build([(VID, None)], entries=(0,), fps=0.0),
    "thp_framecnt0": build([(VID, None)], entries=(0,), framecnt=0),
    # frame declares 20 bytes but only 5 are present.
    "thp_partial_video": (header(framecnt=1, first_framesz=21).ljust(COMPOFF, b"\x00")
                          + comps([0])).ljust(FIRST_FRAME, b"\x00")
                          + struct.pack(">III", 0, 0, 20) + b"\x01" * 5,
    "thp_trunc": b"THP\x00",
    "thp_empty": b"",
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-f", "thp", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.thp"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.thp.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.thp.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.thp: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
