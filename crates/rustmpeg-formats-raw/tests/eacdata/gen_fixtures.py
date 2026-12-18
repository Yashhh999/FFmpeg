#!/usr/bin/env python3
"""Assemble the EA cdata fixtures used by tests/oracle_acm_eacdata_frm_qoa.rs.

EA cdata has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/eacdata.c. Run this from tests/eacdata/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header:
  [0..2)  channels tag (0x0400 mono, 0x0404 stereo, 0x040C quad,
          0x0414 5.1 back; anything else -> AVERROR(EPERM))
  [2..4)  sample rate
  [4]     flags (bit 0x20 -> 15-byte skip, else 11)
Packets are av_get_packet(76 * channels) reads with an incrementing pts.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def eacdata(tag=0x0404, rate=22050, flag=0, payload=b"", tail=b""):
    hdr = struct.pack(">HH", tag, rate) + bytes([flag])
    hdr += bytes(15 if flag & 0x20 else 11)
    return hdr + payload + tail


def pattern(n, step=3):
    return bytes((i * step) & 0xFF for i in range(n))


FIXTURES = {
    # 152-byte packets (76 * 2) plus a short corrupt tail
    "eacdata_stereo": eacdata(payload=pattern(400)),
    # mono 8 kHz, two short packets
    "eacdata_mono": eacdata(tag=0x0400, rate=8000, payload=pattern(200, 5)),
    # quad, 0x20 flag selects the 15-byte skip
    "eacdata_quad": eacdata(tag=0x040C, rate=32000, flag=0x20, payload=pattern(608, 7)),
    # 5.1 back, 456-byte packets
    "eacdata_51": eacdata(tag=0x0414, rate=44100, payload=pattern(922, 9)),
    # unknown tag -> read_header returns -1 (AVERROR(EPERM)); probe is 0 so the
    # capture forces -f ea_cdata
    "eacdata_bad_tag": eacdata(tag=0x0401, payload=pattern(10)),
}


def capture(name, path):
    args = ["ffprobe", "-hide_banner"]
    if name == "eacdata_bad_tag":
        args += ["-f", "ea_cdata"]
    args += ["-show_format", "-show_streams", "-show_packets", "-show_data",
             path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.cdata"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.cdata.hex").write_text(hextext + "\n")
        ref = capture(name, path)
        (HERE / f"{name}.cdata.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.cdata: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
