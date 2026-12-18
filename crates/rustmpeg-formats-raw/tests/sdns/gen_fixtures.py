#!/usr/bin/env python3
"""Generate the SDNS fixtures used by tests/oracle_alp_sdns_pmp.rs.

Files are crafted from the header logic of libavformat/sdns.c (FFmpeg 9.1):

    [0..4)   "SDNS"
    [4..8)   skipped
    [8..12)  sample rate                    (probe: > 0)
    [12..16) channel count                 (probe/demuxer: 1..=128)
    [16..0x1000) padding
    [0x1000..)  XMA1 payload, 2048-byte packets

No SDNS muxer exists in FFmpeg 9.1.

Run this from tests/sdns/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
FORCED = {"sdns_rate0", "sdns_highrate", "sdns_ch0", "sdns_ch129", "sdns_short"}


def payload(n, seed=0x33):
    return bytes((seed + 5 * i) & 0xFF for i in range(n))


def sdns(rate=48000, channels=2, body=b"", magic=b"SDNS"):
    hdr = magic + struct.pack("<I", 0x11223344) + struct.pack(">I", rate) + \
        struct.pack(">I", channels)
    return hdr + bytes(0x1000 - len(hdr)) + body


FIXTURES = {
    "sdns_stereo_48k": sdns(body=payload(4096)),
    "sdns_mono_22050": sdns(rate=22050, channels=1, body=payload(1000)),
    "sdns_5ch": sdns(channels=5, body=payload(100)),
    "sdns_6ch": sdns(rate=44100, channels=6, body=payload(2048)),
    "sdns_8ch": sdns(channels=8, body=payload(100)),
    "sdns_12ch": sdns(channels=12, body=payload(100)),
    "sdns_16ch": sdns(channels=16, body=payload(100)),
    "sdns_bad_magic": sdns(magic=b"SDNX", body=payload(100)),
    "sdns_rate0": sdns(rate=0, body=payload(10)),
    "sdns_highrate": sdns(rate=0x80000000, body=payload(10)),
    "sdns_ch0": sdns(channels=0, body=payload(10)),
    "sdns_ch129": sdns(channels=129, body=payload(10)),
    "sdns_hdr_only": sdns()[:16],
    "sdns_short": b"SDNS" + struct.pack("<I", 0),
}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if force:
        args += ["-f", "sdns"]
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


def payload_md5(path, fmt):
    import hashlib
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", fmt,
                        "-i", path.name, "-map", "0", "-c", "copy", "-f", "data", "-"],
                       cwd=HERE, capture_output=True)
    return hashlib.md5(r.stdout).hexdigest(), len(r.stdout)


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.sdns"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.sdns.hex").write_text(hextext + "\n")
        ref = capture(path, name in FORCED)
        (HERE / f"{name}.sdns.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        extra = ""
        if rc == "0":
            md5, n = payload_md5(path, "sdns")
            extra = f", payload_md5={md5} ({n} bytes)"
        print(f"{name}.sdns: {len(data)} bytes, force={name in FORCED}, ffprobe rc={rc}{extra}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
