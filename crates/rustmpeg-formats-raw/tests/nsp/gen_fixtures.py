#!/usr/bin/env python3
"""Assemble the NSP fixtures used by tests/oracle_apc_nsp_svs.rs.

There is no NSP muxer in FFmpeg 9.1, so every file is crafted from the
chunk logic of libavformat/nspdec.c:

    [0..12)  IFF prelude ("FORM" + 4 bytes + "DS16" for a normal file)
    then chunks: [4-byte BE tag][4-byte LE size][data]

    HEDR/HDR8  size >= 32, sample rate = LE32 at data offset 20
    NOTE       NUL-terminated comment, odd size gets a pad byte
    SDAB       stereo (data is NOT skipped: audio starts right after)
    SD_A/SDA_  mono

The probe compares the form type at offset 4 (the IFF size slot), so a
standards-compliant `FORM <size> DS16` file scores 0 and needs -f nsp.

Run this from tests/nsp/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def payload(n, seed=0x5A):
    return bytes((seed + 11 * i) & 0xFF for i in range(n))


def nsp(rate, ch, n, probe_hit=True, tag=None):
    h = bytearray()
    if probe_hit:
        h += b"FORM" + b"DS16" + struct.pack(">I", 0)
    else:
        h += b"FORM" + struct.pack(">I", 0) + b"DS16"
    h += b"HEDR" + struct.pack("<I", 32)
    hedr = bytearray(32)
    struct.pack_into("<I", hedr, 20, rate)
    h += hedr
    if tag:
        h += tag
    h += (b"SDAB" if ch == 2 else b"SD_A") + struct.pack("<I", 0)
    return bytes(h) + payload(n)


FIXTURES = {
    "nsp_stereo": nsp(44100, 2, 9000),
    "nsp_mono": nsp(8000, 1, 3000),
    "nsp_hdr_only": nsp(44100, 2, 0),
    # NOTE chunk (comment metadata is not modelled locally, but the string
    # must be consumed exactly so SDAB stays aligned)
    "nsp_note": nsp(22050, 2, 3000, tag=b"NOTE" + struct.pack("<I", 6) + b"hello\x00"),
    # HEDR size < 32 -> AVERROR_INVALIDDATA
    "nsp_short_hedr": b"FORM" + b"DS16" + bytes(4)
                      + b"HEDR" + struct.pack("<I", 16) + bytes(16),
    # standard IFF layout: probe misses, -f nsp still parses it
    "nsp_iff_probe_miss": nsp(44100, 2, 2000, probe_hit=False),
    # HEDR only: channels stay 0, ff_pcm_default_packet_size -> EINVAL
    "nsp_no_channels": b"FORM" + b"DS16" + bytes(4)
                       + b"HEDR" + struct.pack("<I", 32) + bytearray(32),
}

FORCE = {"nsp_iff_probe_miss", "nsp_no_channels"}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", "nsp"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + "[stderr]\n" + err + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.nsp"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.nsp.hex").write_text(hextext + "\n")
        ref = capture(path, name in FORCE)
        (HERE / f"{name}.nsp.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.nsp: {len(data)} bytes, force={name in FORCE}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
