#!/usr/bin/env python3
"""Assemble the RedSpark fixtures used by tests/oracle_redspark_boa_apc.rs.

Files are crafted from the header logic of libavformat/redspark.c (FFmpeg
9.1). The 4096-byte header is XOR-encrypted with the rolling key:

    key = data ^ 0x52656453          # data = first ciphertext big-endian word
    plain[0..4) = data ^ key         # always b"RedS"
    key = rol(key, 11)
    for each following word:
        key = (key + rol(key, 3)) & 0xffffffff
        plain = cipher ^ key

Decrypted layout:

    [0x00..0x08) "RedSpark"           (probe magic)
    [0x3c..0x40) sample rate (BE32)
    [0x40..0x44) duration / 14 (BE32)
    [0x44..0x4e) unused
    [0x4e]       channels
    [0x4f]       loop flag (moves the coefficient table by 16)
    [0x54 + ch*8 (+16)] coefficient tables: 32 bytes per channel,
                 14 bytes skipped between channels

Payload packets are 8*channels bytes with a fixed duration of 14.

Run this from tests/redspark/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def rol(value, bits):
    return ((value << bits) | (value >> (32 - bits))) & 0xFFFFFFFF


def payload(n, seed=0x11):
    return bytes((seed + 3 * i) & 0xFF for i in range(n))


def craft(rate=22050, count=4, channels=1, loop=0, nbytes=32, seed=0x11,
          coef_seed=0x40, truncate=None, magic_tail=b"park"):
    plain = bytearray(4096)
    # plain[0:4] is always b"RedS": the decryption forces the first word.
    plain[4:8] = magic_tail
    plain[0x3C:0x40] = struct.pack(">I", rate)
    plain[0x40:0x44] = struct.pack(">I", count)
    plain[0x4E] = channels
    plain[0x4F] = loop
    coef_off = 0x54 + channels * 8 + (16 if loop else 0)
    for i in range(channels):
        off = coef_off + i * 46
        plain[off:off + 32] = bytes((coef_seed + i + j) & 0xFF for j in range(32))
        plain[off + 32:off + 46] = bytes((0xA0 + j) & 0xFF for j in range(14))

    out = bytearray(4096)
    key = 0 ^ 0x52656453
    key = rol(key, 11)
    for i in range(4, 4096, 4):
        key = (key + rol(key, 3)) & 0xFFFFFFFF
        word = int.from_bytes(plain[i:i + 4], "big")
        out[i:i + 4] = (word ^ key).to_bytes(4, "big")
    data = bytes(out) + payload(nbytes, seed)
    if truncate is not None:
        data = data[:truncate]
    return data


FIXTURES = {
    "redspark_mono": craft(),
    "redspark_stereo_loop": craft(rate=44100, count=3, channels=2, loop=1, nbytes=48),
    "redspark_zero_count": craft(count=0, nbytes=16),
    "redspark_short_payload": craft(count=2, nbytes=8),
    "redspark_extra_payload": craft(count=1, nbytes=16),
    "redspark_hdr_only": craft(count=4, nbytes=0),
    "redspark_partial_pkt": craft(count=2, channels=2, nbytes=20),
    "redspark_rate0": craft(rate=0),
    "redspark_rate_over": craft(rate=96001),
    "redspark_ch0": craft(channels=0),
    "redspark_coef_over": craft(channels=100),
    "redspark_truncated": craft(truncate=100),
    # Valid header, probe magic broken: probe 0, parses when forced with -f.
    "redspark_probe_bad": craft(magic_tail=b"xxxx"),
}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if force:
        args += ["-f", "redspark"]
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
        text += "[PACKET]\n" + "\n".join(p).rstrip("\n") + "\n[/PACKET]\n"
    for s in streams:
        text += "[STREAM]\n" + "\n".join(s) + "\n[/STREAM]\n"
    for f in formats:
        text += "[FORMAT]\n" + "\n".join(f) + "\n[/FORMAT]\n"
    text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    # Probe score 0: force the demuxer so the header path still runs.
    forced = {"redspark_probe_bad"}
    for name, data in FIXTURES.items():
        force = name in forced
        path = HERE / f"{name}.rsd"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.rsd.hex").write_text(hextext + "\n")
        ref = capture(path, force)
        (HERE / f"{name}.rsd.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.rsd: {len(data)} bytes, force={force}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
