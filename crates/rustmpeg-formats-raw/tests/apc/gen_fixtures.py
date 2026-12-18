#!/usr/bin/env python3
"""Assemble the CRYO APC fixtures used by tests/oracle_apc_nsp_svs.rs.

There is no APC muxer in FFmpeg 9.1, so every file is crafted from the
header logic of libavformat/apc.c:

    [0..4)   "CRYO"
    [4..8)   "_APC"
    [8..12)  "1.20"          (read and discarded, never validated)
    [12..16) number of samples (discarded)
    [16..20) sample rate
    [20..28) initial predictors (8 bytes of extradata)
    [28..32) channels flag: 0 = mono, non-zero = stereo
    [32..)   ADPCM IMA APC payload

Run this from tests/apc/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def payload(n, seed=0x5A):
    return bytes((seed + 11 * i) & 0xFF for i in range(n))


def apc(chflag, rate, n, extra=bytes([1, 2, 3, 4, 5, 6, 7, 8]), samples=123456):
    h = b"CRYO_APC" + b"1.20"
    h += struct.pack("<I", samples)
    h += struct.pack("<I", rate)
    h += extra
    h += struct.pack("<I", chflag)
    return h + payload(n)


FIXTURES = {
    # stereo, two packets: 4096 + a 904-byte corrupt tail
    "apc_stereo_tail": apc(1, 44100, 5000),
    # mono, exactly one full 4096-byte packet
    "apc_mono_exact": apc(0, 22050, 4096),
    # mono, single short packet
    "apc_mono_short": apc(0, 8000, 1000),
    # valid header, no payload
    "apc_hdr_only": apc(1, 44100, 0),
    # truncated extradata: ffio_read_size -> AVERROR_INVALIDDATA
    "apc_trunc_extra": apc(1, 44100, 0)[:24],
}

FORCE = {"apc_trunc_extra"}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", "apc"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + "[stderr]\n" + err + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.apc"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.apc.hex").write_text(hextext + "\n")
        ref = capture(path, name in FORCE)
        (HERE / f"{name}.apc.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.apc: {len(data)} bytes, force={name in FORCE}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
