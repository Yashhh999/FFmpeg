#!/usr/bin/env python3
"""Generate the aptX / aptX HD fixtures used by tests/oracle_cdg_aptx_sdr2.rs.

Raw aptX has no header: libavformat/aptxdec.c only creates a stereo
AV_SAMPLE_FMT_S32P audio stream (sample_rate option, default 48000) and
reads 1024-byte chunks (aptX) / 1536-byte chunks (aptX HD) with
av_get_packet(). A packet whose size is a multiple of the block size
(4 / 6) has its corrupt flag cleared. The muxers in rawenc.c write packets
verbatim, so a system remux (`ffmpeg -c copy`) is byte-identical to the
input; the remux reference is stored next to each fixture.

Run this from tests/aptx/ with ffmpeg/ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import hashlib
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

FIXTURES = {
    "aptx_basic": ("aptx", bytes((i * 7 + 3) & 0xFF for i in range(1200))),
    "aptx_exact": ("aptx", bytes((i * 5) & 0xFF for i in range(1024))),
    "aptx_odd": ("aptx", bytes((i * 3) & 0xFF for i in range(1003))),
    "aptx_empty": ("aptx", b""),
    "aptx_hd_basic": ("aptx_hd", bytes((i * 11 + 1) & 0xFF for i in range(2000))),
    "aptx_hd_exact": ("aptx_hd", bytes((i * 13) & 0xFF for i in range(1536))),
    "aptx_hd_aligned": ("aptx_hd", bytes((i * 17) & 0xFF for i in range(1542))),
    "aptx_hd_empty": ("aptx_hd", b""),
}

EXT = {"aptx": "aptx", "aptx_hd": "aptxhd"}


def capture(path, fmt):
    args = ["ffprobe", "-hide_banner", "-f", fmt, "-show_format",
            "-show_streams", "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    out = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")

    packets, streams, formats = [], [], []
    cur = None
    pkt = []
    for line in out.splitlines():
        if line == "[STREAM]":
            cur = []
            streams.append(cur)
        elif line == "[/STREAM]":
            cur = None
        elif line == "[FORMAT]":
            cur = []
            formats.append(cur)
        elif line == "[/FORMAT]":
            cur = None
        elif line == "[PACKET]":
            pkt = []
        elif line == "[/PACKET]":
            packets.append(pkt)
            pkt = []
        elif cur is not None:
            cur.append(line)
        elif pkt or line.strip():
            pkt.append(line)
    text = ""
    for p in packets:
        text += "[PACKET]\n" + "\n".join(p) + "\n[/PACKET]\n"
    for s in streams:
        text += "[STREAM]\n" + "\n".join(s) + "\n[/STREAM]\n"
    for f in formats:
        text += "[FORMAT]\n" + "\n".join(f) + "\n[/FORMAT]\n"
    text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def remux(path, fmt):
    out = HERE / f"{path.stem}.remux.{path.suffix[1:]}"
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error",
                        "-f", fmt, "-i", path.name, "-map", "0", "-c", "copy",
                        "-f", fmt, out.name], cwd=HERE, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace"))
    data = out.read_bytes()
    out.unlink()
    return data


def hextext(data):
    return "\n".join(
        " ".join(f"{b:02x}" for b in data[i:i + 32])
        for i in range(0, len(data), 32)
    ) + ("\n" if data else "")


def main():
    for name, (fmt, data) in FIXTURES.items():
        ext = EXT[fmt]
        path = HERE / f"{name}.{ext}"
        path.write_bytes(data)
        (HERE / f"{name}.{ext}.hex").write_text(hextext(data))

        ref = capture(path, fmt)
        (HERE / f"{name}.{ext}.ffprobe.txt").write_text(ref, newline="\n")

        remuxed = remux(path, fmt)
        assert remuxed == data, f"{name}: system remux is not identical"
        (HERE / f"{name}.remux.{ext}.hex").write_text(hextext(remuxed))

        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.{ext}: {len(data)} bytes, ffprobe rc={rc}, "
              f"packets={ref.count('[PACKET]')}, "
              f"payload_md5={hashlib.md5(data).hexdigest()}, "
              f"remux_identical=True")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
