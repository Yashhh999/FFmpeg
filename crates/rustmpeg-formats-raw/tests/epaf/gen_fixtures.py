#!/usr/bin/env python3
"""Assemble the Ensoniq Paris Audio File fixtures used by
tests/oracle_avr_epaf_bit.rs.

There is no EPAF muxer in FFmpeg 9.1, so every file is crafted from the
header logic of libavformat/epafdec.c (data starts at offset 2048):

    [0..4)   "fap " (LE) or " paf" (BE) - probe only
    [4..8)   must be zero
    [8..12)  endianness flag (0 or 1)
    [12..16) sample rate
    [16..20) codec (0 = 16-bit PCM, 2 = 8-bit PCM, 1 = unsupported)
    [20..24) channels (1..=512)
    [24..2048) padding

Run this from tests/epaf/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def payload(n, seed=0xC3):
    return bytes((seed + 7 * i) & 0xFF for i in range(n))


def header(rate=44100, le=1, codec=0, channels=2, magic=b"fap ",
           word4=0, total=2048):
    h = bytearray(magic)
    h += struct.pack("<I", word4 & 0xFFFFFFFF)
    h += struct.pack("<I", le & 0xFFFFFFFF)
    pk = "<I" if le == 1 else ">I"
    h += struct.pack(pk, rate & 0xFFFFFFFF)
    h += struct.pack(pk, codec & 0xFFFFFFFF)
    h += struct.pack(pk, channels & 0xFFFFFFFF)
    h += bytes(max(0, total - len(h)))
    return bytes(h[:total])


def craft(nbytes, **kw):
    return header(**kw) + payload(nbytes)


FIXTURES = {
    # little-endian 16-bit stereo, 3 full packets + tail
    "epaf_le_s16": craft(3 * 16384 + 50, rate=44100, le=1, codec=0,
                        channels=2),
    # big-endian 16-bit mono
    "epaf_be_s16": craft(2 * 8192 + 9, rate=48000, le=0, codec=0,
                        channels=1, magic=b" paf"),
    # 8-bit PCM
    "epaf_s8": craft(1000, rate=22050, le=1, codec=2, channels=1),
    # codec 1 (24-bit) is requested then rejected with INVALIDDATA
    "epaf_codec1": craft(100, rate=44100, le=1, codec=1, channels=2),
    "epaf_codec3": craft(100, rate=44100, le=1, codec=3, channels=2),
    "epaf_ch0": craft(100, rate=44100, le=1, codec=0, channels=0),
    "epaf_ch513": craft(100, rate=44100, le=1, codec=0, channels=513),
    "epaf_rate0": craft(100, rate=0, le=1, codec=0, channels=2),
    # endianness flag other than 0/1
    "epaf_le2": craft(100, rate=44100, le=2, codec=0, channels=2),
    # non-zero word at offset 4
    "epaf_word4": craft(100, rate=44100, le=1, codec=0, channels=2,
                       word4=0x12345678),
    # big-endian probe variant: " paf" with le == 0
    "epaf_paf_probe": craft(512, rate=32000, le=0, codec=0, channels=2,
                           magic=b" paf"),
    # valid header, no payload
    "epaf_hdr_only": header(rate=44100, le=1, codec=0, channels=2),
    # file shorter than the header: the 2024-byte skip still succeeds on a
    # seekable file, so read_header opens and the first packet hits EOF
    "epaf_short": header(rate=44100, le=1, codec=0, channels=2)[:100],
    # read_header never checks the magic; force -f epaf
    "epaf_bad_magic": craft(500, rate=44100, le=1, codec=0, channels=2,
                           magic=b"ZZZZ"),
}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", "epaf"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        force = name in {"epaf_bad_magic", "epaf_short", "epaf_hdr_only",
                         "epaf_ch0", "epaf_rate0", "epaf_le2", "epaf_word4"}
        path = HERE / f"{name}.epaf"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.epaf.hex").write_text(hextext + "\n")
        ref = capture(path, force)
        (HERE / f"{name}.epaf.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.epaf: {len(data)} bytes, force={force}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
