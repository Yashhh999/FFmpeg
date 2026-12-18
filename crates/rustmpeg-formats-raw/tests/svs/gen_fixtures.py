#!/usr/bin/env python3
"""Assemble the Square SVS fixtures used by tests/oracle_apc_nsp_svs.rs.

There is no SVS muxer in FFmpeg 9.1, so every file is crafted from the
header logic of libavformat/svs.c:

    [0..4)   "SVS\0"           probe only
    [4..16)  unused
    [16..20) pitch (LE32): sample rate = pitch * 48000 / 4096, rounded away
             from zero (AV_ROUND_INF)
    [20..32) unused
    [32..)   ADPCM PSX payload (stereo, block align 32)

Run this from tests/svs/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def payload(n, seed=0x5A):
    return bytes((seed + 11 * i) & 0xFF for i in range(n))


def svs(pitch, n):
    return b"SVS\x00" + bytes(12) + struct.pack("<I", pitch) + bytes(12) + payload(n)


FIXTURES = {
    # 48000 Hz, two full 8192-byte packets + a 1000-byte tail
    "svs_48k": svs(4096, 8192 * 2 + 1000),
    # exact multiple of the packet size: no short-read CORRUPT clearing
    "svs_exact": svs(2048, 8192),
    # pitch 3763 -> 44098 Hz (rounded away from zero), one short packet
    "svs_441k": svs(3763, 100),
    # header only: duration 0, no packets
    "svs_hdr_only": svs(4096, 0),
    # pitch 0: sample rate 0, set_pts_info is rejected (time base stays 0/1)
    "svs_pitch_zero": svs(0, 100),
}

FORCE = {"svs_pitch_zero"}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", "svs"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + "[stderr]\n" + err + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.svs"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.svs.hex").write_text(hextext + "\n")
        ref = capture(path, name in FORCE)
        (HERE / f"{name}.svs.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.svs: {len(data)} bytes, force={name in FORCE}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
