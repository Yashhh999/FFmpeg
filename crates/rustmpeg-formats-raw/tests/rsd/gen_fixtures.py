#!/usr/bin/env python3
"""Assemble the GameCube RSD fixtures used by tests/oracle_rsd.rs.

Files are crafted from the header logic of libavformat/rsd.c (FFmpeg 9.1):

    [0..3)   "RSD"
    [3]      version digit '2'..'6'
    [4..8)   codec tag ("VAG ", "GADP", "WADP", "RADP", "XADP", "PCMB",
             "PCM ", "XMA ")
    [8..12)  channels
    [12..16) bit depth (skipped)
    [16..20) sample rate
    [20..24) unknown (skipped)

ADPCM-THP pads to 0x1A4 and stores 32 coefficient bytes + 8 skipped bytes per
channel; GADP stores a data offset + 32 extradata bytes; XADP (v2), PCM (v != 4)
and GADP read a data offset; XMA2 has its sizes/duration at the data offset.

Run this from tests/rsd/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def payload(n, seed=0x11):
    return bytes((seed + 3 * i) & 0xFF for i in range(n))


def craft(version=2, tag=b"VAG ", channels=2, rate=22050, start=None,
          data_start=None, payload_len=256, seed=0x11, thp_coefs=False,
          thp_le=False, xma2=False, truncate=None, data=None):
    hdr = bytearray()
    hdr += b"RSD" + bytes([ord("0") + version])
    hdr += tag
    hdr += struct.pack("<I", channels)
    hdr += struct.pack("<I", 16)          # bit depth
    hdr += struct.pack("<I", rate)
    hdr += struct.pack("<I", 0xDEADBEEF)  # unknown

    if thp_coefs:
        hdr += bytes(max(0, 0x1A4 - len(hdr)))
        for ch in range(channels):
            hdr += bytes((0x80 + ch + j) & 0xFF for j in range(32))
            hdr += bytes((0xC0 + j) & 0xFF for j in range(8))
        start = 0x800
    elif thp_le:
        hdr += struct.pack("<I", start)
        hdr += bytes((0x60 + j) & 0xFF for j in range(32))
    elif xma2:
        start = 0x800
    elif start is not None:
        hdr += struct.pack("<I", start)
    else:
        start = 0x800

    # Where the payload actually lives: the demuxer's data offset.
    if data_start is None:
        data_start = start
    if len(hdr) < data_start:
        hdr += bytes(data_start - len(hdr))
    if xma2:
        hdr += struct.pack(">II", 16, 8)
        hdr += bytes(24)
        hdr += struct.pack(">I", 12345)
    body = (data if data is not None else payload(payload_len, seed))
    out = bytes(hdr) + body
    if truncate is not None:
        out = out[:truncate]
    return out


FIXTURES = {
    # ADPCM PSX: block 16*2, duration 256/32*28.
    "rsd_psx_v2": craft(version=2, tag=b"VAG ", channels=2, payload_len=256),
    # Case-insensitive tag lookup: "vag " still maps to ADPCM_PSX.
    "rsd_psx_lower": craft(version=2, tag=b"vag ", channels=1, payload_len=64),
    # ADPCM IMA RAD: block 20*1, duration 320/20*32.
    "rsd_ima_rad": craft(version=2, tag=b"RADP", channels=1, payload_len=320),
    # ADPCM IMA WAV v2: data offset 0x600, block 36*2.
    "rsd_ima_wav_v2": craft(version=2, tag=b"XADP", channels=2, rate=32000,
                           start=0x600, payload_len=576),
    # v3: data offset field is not read, start stays 0x800.
    "rsd_ima_wav_v3": craft(version=3, tag=b"XADP", channels=2, rate=32000,
                           start=0x400, data_start=0x800, payload_len=144),
    # ADPCM THP stereo: interleaved 8-byte-per-channel packets.
    "rsd_thp": craft(version=2, tag=b"WADP", channels=2, rate=48000,
                     payload_len=256, thp_coefs=True),
    # ADPCM THP mono takes the generic 1024-byte packet path.
    "rsd_thp_mono": craft(version=2, tag=b"WADP", channels=1, rate=22050,
                          payload_len=100, thp_coefs=True),
    # ADPCM THP LE: 32-byte extradata, 0x500 data offset.
    "rsd_thp_le": craft(version=2, tag=b"GADP", channels=1, rate=44100,
                        start=0x500, payload_len=256, thp_le=True),
    # PCM 16-bit: v3 reads the data offset, v4 ignores it.
    "rsd_pcm_v3": craft(version=3, tag=b"PCM ", channels=1, rate=44100,
                        start=0x400, payload_len=200),
    "rsd_pcm_v4": craft(version=4, tag=b"PCM ", channels=1, rate=44100,
                        start=0x400, data_start=0x800, payload_len=400),
    "rsd_pcm_be": craft(version=4, tag=b"PCMB", channels=2, rate=8000,
                        payload_len=400),
    # XMA2: sizes at the data offset, skipped, then the duration.
    "rsd_xma2": craft(version=2, tag=b"XMA ", channels=1, rate=44100,
                      payload_len=100, xma2=True),
    # Header errors.
    "rsd_bad_tag": craft(tag=b"ZZZZ"),
    "rsd_ogg": craft(tag=b"OGG "),
    "rsd_ch0": craft(channels=0),
    "rsd_rate0": craft(rate=0),
    "rsd_start_neg": craft(version=3, tag=b"PCM ", start=0xFFFFFFFF,
                           data_start=0x800, payload_len=100),
    # 4-channel THP coefficient table cut short: ffio_read_size fails.
    "rsd_thp_trunc": craft(tag=b"WADP", channels=4, thp_coefs=True,
                           truncate=0x1A4 + 32 + 8 + 10),
}

PROBE_ONLY = {
    # Probe heuristics: "RSD" + version digit, then reduced scores.
    "rsd_probe_v1": craft(version=1),
    "rsd_probe_v7": craft(version=7),
    "rsd_probe_ch0": craft(channels=0),
    "rsd_probe_ch257": craft(channels=257),
    "rsd_probe_rate0": craft(rate=0),
    "rsd_probe_rate_over": craft(rate=8 * 48000 + 1),
    "rsd_probe_max": craft(),
}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if force:
        args += ["-f", "rsd"]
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


def write_hex(name, ext, data):
    hextext = "\n".join(
        " ".join(f"{b:02x}" for b in data[i:i + 32])
        for i in range(0, len(data), 32)
    )
    (HERE / f"{name}.{ext}.hex").write_text(hextext + "\n")


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.rsd"
        path.write_bytes(data)
        write_hex(name, "rsd", data)
        ref = capture(path, force=False)
        (HERE / f"{name}.rsd.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.rsd: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    for name, data in PROBE_ONLY.items():
        write_hex(name, "rsd", data)
        print(f"{name}.rsd: {len(data)} bytes (probe only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
