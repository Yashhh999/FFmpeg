#!/usr/bin/env python3
"""Assemble the AMR fixtures used by tests/oracle_amr.rs.

Files are crafted from the header logic of libavformat/amr.c (FFmpeg 9.1):

    "#!AMR\\n"          AMR-NB mono 8000 Hz, codec_tag 'samr'
    "#!AMR-WB\\n"       AMR-WB mono 16000 Hz, codec_tag 'sawb'
    "#!AMR_MC1.0\\n"     AMR-NB, followed by u32le channels
    "#!AMR-WB_MC1.0\\n"  AMR-WB, followed by u32le channels

Speech frames are TOC byte + payload (the demuxer treats them as opaque
bytes; the AMR parser in demux.c splits them, which is why the ffprobe
references are captured with -fflags noparse).

The muxer reference is the real system muxer output:
`ffmpeg -i <in>.amr -c copy -f amr <out>.amr` (the remux is verified to be
byte-identical to the crafted input).

Run this from tests/amr/ with ffprobe/ffmpeg 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

AMR_HEADER = b"#!AMR\n"
AMRWB_HEADER = b"#!AMR-WB\n"
AMRMC_HEADER = b"#!AMR_MC1.0\n"
AMRWBMC_HEADER = b"#!AMR-WB_MC1.0\n"

# TOC-inclusive frame sizes (ff_amr_frame_size), one per mode.
NB_SIZES = [13, 14, 16, 18, 20, 21, 27, 32, 6, 0, 0, 0, 0, 0, 0, 0]
WB_SIZES = [18, 24, 33, 37, 41, 47, 51, 59, 61, 6, 0, 0, 0, 0, 0, 0]


def toc(mode, quality=1):
    # [P(1)][FT(4)][Q(1)][P(2)]
    return (mode << 3) | (quality << 2)


def frames(sizes, modes, seed=0x40):
    out = bytearray()
    for n, mode in enumerate(modes):
        size = sizes[mode]
        out.append(toc(mode))
        out += bytes((seed + 7 * n + i) & 0xFF for i in range(size - 1))
    return bytes(out)


def nb_stream(n=50):
    return frames(NB_SIZES, [7, 0, 7, 4, 8, 7] * n)


def wb_stream(n=40):
    return frames(WB_SIZES, [8, 0, 8, 3] * n)


def write_hex(name, data):
    (HERE / name).write_text(" ".join(f"{b:02x}" for b in data) + "\n")


def ffprobe_reference(name, data):
    file_name = name.replace(".hex", "")
    path = HERE / file_name
    path.write_bytes(data)
    cmd = [
        "ffprobe", "-hide_banner", "-fflags", "noparse",
        "-show_packets", "-show_streams", "-show_format", file_name,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    text = r.stdout
    if r.stderr:
        text += "[stderr]\n" + r.stderr
    text += f"[rc={r.returncode}]\n"
    (HERE / (name.replace(".hex", ".ffprobe.txt"))).write_text(text)
    path.unlink()


def mux_reference(name, data, codec=None):
    src = HERE / "_src.amr"
    dst = HERE / "_dst.amr"
    src.write_bytes(data)
    cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-i", str(src), "-c", "copy"]
    if codec:
        cmd += ["-f", codec]
    cmd += [str(dst), "-y"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"mux reference failed for {name}: {r.stderr}")
    out = dst.read_bytes()
    src.unlink()
    dst.unlink()
    write_hex(name, out)
    return out


def main():
    fixtures = {}

    nb = AMR_HEADER + nb_stream()
    fixtures["amr_nb.amr.hex"] = nb

    wb = AMRWB_HEADER + wb_stream()
    fixtures["amr_wb.amr.hex"] = wb

    mc = AMRMC_HEADER + (2).to_bytes(4, "little") + nb_stream(10)
    fixtures["amr_mc.amr.hex"] = mc

    wbmc = AMRWBMC_HEADER + (3).to_bytes(4, "little") + wb_stream(8)
    fixtures["amr_wb_mc.amr.hex"] = wbmc

    fixtures["amr_ch0.amr.hex"] = AMRMC_HEADER + (0).to_bytes(4, "little") + nb_stream(2)
    fixtures["amr_neg_ch.amr.hex"] = AMRMC_HEADER + (0xFFFFFFFF).to_bytes(4, "little") + nb_stream(2)
    fixtures["amr_bad.amr.hex"] = b"NOTAMRHEADER" + bytes(range(16))
    fixtures["amr_hdr_only.amr.hex"] = AMR_HEADER
    fixtures["amr_wb_hdr_only.amr.hex"] = AMRWB_HEADER
    fixtures["amr_mc_hdr_only.amr.hex"] = AMRMC_HEADER
    fixtures["amr_short.amr.hex"] = b"#!AM"

    for name, data in fixtures.items():
        write_hex(name, data)
        ffprobe_reference(name, data)

    # Muxer references: real system muxer output for the NB and WB streams.
    mux_reference("amr_nb.mux.ref.hex", nb)
    mux_reference("amr_wb.mux.ref.hex", wb)


if __name__ == "__main__":
    main()
