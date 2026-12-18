#!/usr/bin/env python3
"""Assemble the Boa fixtures used by tests/oracle_boa.rs.

Files are crafted from the header logic of libavformat/boadec.c (FFmpeg 9.1):

    [0..4)   magic 1                     (probe)
    [8..12)  sample rate                (probe: <= 100000)
    [12..16) channels                   (probe: <= 8; header: 1..=512)
    [16..20) data offset                (probe: == 2096)
    [20]     skipped byte
    [21..25) block align                (probe: nonzero, divides [48])
    [25..27) u16 2096                   (probe, unaligned)
    [48..52) size                       (probe: multiple of block align)

The demuxer seeks to the data offset and reads block_align * channels bytes
per packet.

Run this from tests/boa/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def payload(n, seed=0x11):
    return bytes((seed + 3 * i) & 0xFF for i in range(n))


def craft(rate=22050, channels=2, block_align=64, data_offset=2096,
          magic=1, size_field=None, nbytes=200, seed=0x11):
    if size_field is None:
        size_field = (block_align * 4) & 0xFFFFFFFF
    hdr = bytearray(2096)
    hdr[0:4] = struct.pack("<I", magic)
    hdr[8:12] = struct.pack("<I", rate)
    hdr[12:16] = struct.pack("<I", channels)
    hdr[16:20] = struct.pack("<I", data_offset)
    hdr[20] = 0x7F
    hdr[21:25] = struct.pack("<I", block_align)
    hdr[25:27] = struct.pack("<H", 2096)
    hdr[48:52] = struct.pack("<I", size_field)
    data = bytes(hdr) + payload(nbytes, seed)
    if data_offset > 2096:
        data = data[:2096] + bytes(data_offset - 2096) + data[2096:]
    return data


FIXTURES = {
    # 2 channels * 64 = 128-byte packets; 200 bytes -> 128 + 72 (short).
    "boa_ok": craft(),
    "boa_mono": craft(rate=8000, channels=1, block_align=36, nbytes=72),
    "boa_four": craft(rate=48000, channels=4, block_align=16, nbytes=64),
    "boa_empty": craft(nbytes=0),
    # Header errors.
    "boa_ch0": craft(channels=0),
    "boa_ch_neg": craft(channels=0xFFFFFFFF),
    "boa_ch_over": craft(channels=513),
    "boa_align0": craft(block_align=0),
    "boa_align_neg": craft(block_align=0x80000000),
    "boa_align_over": craft(block_align=0x400000),
    # Probe succeeds only for [16] == 2096: force -f boa to test the seek.
    "boa_data_offset": craft(data_offset=3000, nbytes=100),
    # Probe failures (forced): magic, rate, channels, offset, size remainder.
    "boa_probe_magic": craft(magic=2, nbytes=64),
    "boa_probe_rate": craft(rate=100001, nbytes=64),
    "boa_probe_chan": craft(channels=9, nbytes=64),
    "boa_probe_off": craft(data_offset=1000, nbytes=64),
    "boa_probe_align": craft(block_align=0, nbytes=64),
    "boa_probe_size": craft(block_align=64, size_field=65, nbytes=64),
}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if force:
        args += ["-f", "boa"]
    args.append(path.name)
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


def main():
    forced = {
        "boa_data_offset", "boa_probe_magic", "boa_probe_rate",
        "boa_probe_chan", "boa_probe_off", "boa_probe_align",
        "boa_probe_size",
    }
    for name, data in FIXTURES.items():
        force = name in forced
        path = HERE / f"{name}.boa"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.boa.hex").write_text(hextext + "\n")
        ref = capture(path, force)
        (HERE / f"{name}.boa.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.boa: {len(data)} bytes, force={force}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
