#!/usr/bin/env python3
"""Assemble the Maxis XA fixtures used by tests/oracle_g723_xa_nist.rs.

There is no XA muxer in FFmpeg 9.1, so every file is crafted from the
header logic of libavformat/xa.c (little-endian):

    [0..4)   "XA\\0\\0" (or "XAI\\0"/"XAJ\\0")
    [4..8)   output data size (packet-count limit; out_size / (15*ch))
    [8..10)  tag
    [10..12) channels
    [12..16) sample rate
    [16..20) average byte rate
    [20..22) block align
    [22..24) bits per sample

Packets are 15*channels bytes of ADPCM_EA_MAXIS_XA with duration 28.
Run this from tests/xa/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def header(tag=b"XA\x00\x00", out_size=0, channels=1, rate=22050,
           byte_rate=0, block_align=0, bps=4):
    return (tag + struct.pack("<I", out_size & 0xFFFFFFFF)
            + struct.pack("<H", 0x6464)
            + struct.pack("<H", channels & 0xFFFF)
            + struct.pack("<I", rate & 0xFFFFFFFF)
            + struct.pack("<I", byte_rate & 0xFFFFFFFF)
            + struct.pack("<H", block_align & 0xFFFF)
            + struct.pack("<H", bps & 0xFFFF))


def payload(n, seed=0x5A):
    return bytes((seed + 13 * i) & 0xFF for i in range(n))


def craft(out_packets=2, channels=1, rate=22050, nbytes=None, **kw):
    block = 15 * channels
    n = out_packets * block if nbytes is None else nbytes
    return header(out_size=out_packets * block, channels=channels,
                  rate=rate, **kw) + payload(n)


FIXTURES = {
    "xa_mono_22050": craft(3, channels=1, rate=22050),
    "xa_stereo_44100": craft(2, channels=2, rate=44100),
    "xa_ch8": craft(1, channels=8, rate=48000),
    # out_size 0: header opens, no packet is ever read
    "xa_out0": header(out_size=0) + payload(30),
    # out_size not a multiple of the block: last packet is short -> CORRUPT
    "xa_out_partial": header(out_size=45) + payload(40),
    # out_size claims more data than the file has: short packet, then EOF
    "xa_out_huge": header(out_size=1000) + payload(35),
    # invalid header fields
    "xa_ch0": header(channels=0),
    "xa_rate0": header(rate=0),
    # valid header, no payload
    "xa_hdr_only": header(out_size=2),
    # tag / bits-per-sample rejected by the probe but accepted by -f xa
    "xa_tag_bad": craft(1, tag=b"XB\x00\x00"),
    "xa_bps3": craft(1, bps=3),
    "xa_bps33": craft(1, bps=33),
    # negative rate: stored as-is, time base uses the unsigned int
    "xa_rate_neg": craft(1, rate=-22050),
    # short header: -f xa reads zeros -> channels 0
    "xa_short": b"XA\x00\x00",
    # 24-byte probe boundary
    "xa_probe24_bps4": header(channels=1, rate=8000, bps=4)[:24],
}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if force:
        args += ["-f", "xa"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        force = name in {
            "xa_ch0", "xa_rate0", "xa_tag_bad", "xa_bps3", "xa_bps33",
            "xa_short", "xa_rate_neg",
        }
        path = HERE / f"{name}.xa"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.xa.hex").write_text(hextext + "\n")
        ref = capture(path, force)
        (HERE / f"{name}.xa.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.xa: {len(data)} bytes, force={force}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
