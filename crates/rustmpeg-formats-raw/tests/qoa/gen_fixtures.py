#!/usr/bin/env python3
"""Assemble the QOA fixtures used by tests/oracle_acm_eacdata_frm_qoa.rs.

QOA has no muxer in FFmpeg 9.1, so every file is crafted from the header logic
of libavformat/qoadec.c. Run this from tests/qoa/ with ffprobe 9.1 on PATH to
(re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Global header: "qoaf" + BE32 total samples.
Each frame: [channels u8][rate BE24][duration BE16][size BE16] + payload.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def frame(channels=2, rate=44100, duration=20, size=64, fill=0x11):
    hdr = bytes([channels]) + rate.to_bytes(3, "big")
    hdr += struct.pack(">HH", duration, size)
    return hdr + bytes([fill]) * max(0, size - 8)


def qoa(samples=1000, frames=()):
    return b"qoaf" + struct.pack(">I", samples) + b"".join(frames)


FIXTURES = {
    # two stereo 44.1 kHz frames
    "qoa_basic": qoa(frames=[frame(), frame(duration=20, size=64, fill=0x22)]),
    # one mono 22.05 kHz frame
    "qoa_mono": qoa(samples=500, frames=[frame(channels=1, rate=22050, duration=30, size=40)]),
    # second frame declares 64 bytes but the file ends after 20 payload bytes
    "qoa_short": qoa(frames=[frame(), frame()[:-44]]),
    # frame size 4 < the 8-byte header: read_packet returns AVERROR(EINVAL)
    "qoa_size4": qoa(frames=[frame(size=4)]),
    # trailing partial frame header: avio_read != 8 -> AVERROR_EOF
    "qoa_trailing": qoa(frames=[frame()]) + b"\x02\x00\x00",
    # probe rejects these; captures force -f qoa
    "qoa_chan0": qoa(frames=[frame(channels=0)]),
    "qoa_rate0": qoa(frames=[frame(rate=0)]),
    "qoa_samples0": qoa(samples=0, frames=[frame()]),
}


def capture(name, path):
    args = ["ffprobe", "-hide_banner"]
    if name in {"qoa_chan0", "qoa_rate0", "qoa_samples0"}:
        args += ["-f", "qoa"]
    args += ["-show_format", "-show_streams", "-show_packets", "-show_data",
             path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.qoa"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.qoa.hex").write_text(hextext + "\n")
        ref = capture(name, path)
        (HERE / f"{name}.qoa.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.qoa: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
