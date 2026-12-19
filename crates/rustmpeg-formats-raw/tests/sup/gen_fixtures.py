#!/usr/bin/env python3
"""Craft the HDMV PGS (SUP) fixtures used by tests/oracle_iss_sga_sup.rs.

SUP layout (libavformat/supdec.c / supenc.c):

    "PG" u16be magic | u32be pts | u32be dts | u8 type | u16be len | payload

The PCS payload carries the video size (u16be width, u16be height) so the
pgssub decoder can validate the stream. For every valid input the byte
reference `<name>.remux.sup.hex` is the system ffmpeg 9.1 round trip

    ffmpeg -f sup -i <name>.sup -map 0:0 -c copy -copyts -f sup out.sup

(-copyts keeps the 90 kHz timestamps; without it ffmpeg shifts them to 0).

Run this from tests/sup/ with ffmpeg/ffprobe 9.1 on PATH.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def seg(ptype, payload, pts=3600, dts=3600):
    return (b"PG" + struct.pack(">II", pts & 0xFFFFFFFF, dts & 0xFFFFFFFF)
            + bytes([ptype]) + struct.pack(">H", len(payload)) + payload)


# A plausible display set: 1920x1080 epoch-start PCS, one window, a palette
# and an object.
PCS = struct.pack(">HHBHBBBB", 1920, 1080, 0x10, 0, 0x80, 0, 0, 1) + \
    struct.pack(">HBB", 0, 0, 0)
WDS = struct.pack(">H", 1) + struct.pack(">HHHH", 0, 0, 1920, 1080)
PDS = struct.pack(">HBB", 0, 0, 0) + bytes([0, 0, 0, 0, 0])
ODS = struct.pack(">HH", 0, 0) + b"\x00" * 16
END = b""


def display_set(pts, dts, pcs=PCS):
    return (seg(0x16, pcs, pts, dts) + seg(0x17, WDS, pts, dts)
            + seg(0x14, PDS, pts, dts) + seg(0x15, ODS, pts, dts)
            + seg(0x80, END, pts, dts))


def chain(n, pts_step=0):
    """n single-segment packets (probe count fixtures)."""
    return b"".join(seg(0x16, PCS, i * pts_step, i * pts_step) for i in range(n))


FIXTURES = {
    "sup_basic": display_set(3600, 3600),
    # dts 0 means unset -> AV_NOPTS_VALUE (ffprobe prints the pts instead).
    "sup_pts0": seg(0x16, PCS, 0, 0) + seg(0x80, END, 0, 0),
    "sup_odd_ts": seg(0x16, PCS, 1000, 100) + seg(0x80, END, 2000, 1500),
    # Probe score boundaries: 1 -> 12, 2 -> 25, 4 -> 50, 10 -> 100.
    "sup_one": chain(1),
    "sup_two": chain(2),
    "sup_four": chain(4),
    "sup_ten": chain(10, pts_step=1000),
    # A valid packet followed by a bad magic: probe 0, demux INVALIDDATA.
    "sup_bad_magic": seg(0x16, PCS) + b"XX" + seg(0x80, END)[2:],
    # Declared segment length beyond EOF: the packet is short + corrupt.
    "sup_len_overrun": b"PG" + struct.pack(">II", 10, 10) + b"\x16\x00\x64" + b"a" * 20,
    # Truncated second packet: probe counts the first, demux sees a short tail.
    "sup_truncated": seg(0x16, PCS) + seg(0x80, END)[:8],
    # Fewer than 13 bytes: probe 0; read_packet fails inside av_get_packet.
    "sup_half_hdr": b"PG" + b"\x00" * 5,
    "sup_empty": b"",
}


def capture(path):
    # No -f: the probe runs and its score is recorded in the [FORMAT]
    # section (av_probe_input_format reports 1 for the extension fallback).
    args = ["ffprobe", "-hide_banner", "-show_format",
            "-show_streams", "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    (HERE / name).write_text('\n'.join(lines) + ('\n' if lines else ''), newline='\n')


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.sup"
        path.write_bytes(data)
        write_hex(f"{name}.sup.hex", data)
        ref = capture(path)
        (HERE / f"{name}.sup.ffprobe.txt").write_text(ref, newline='\n')

        # Byte-identical mux reference for inputs ffmpeg can remux.
        dst = HERE / f"{name}.out.sup"
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "sup",
             "-i", path.name, "-map", "0:0", "-c", "copy", "-copyts",
             "-f", "sup", "-y", dst.name],
            cwd=HERE, capture_output=True)
        if r.returncode == 0:
            write_hex(f"{name}.remux.sup.hex", dst.read_bytes())
            mux = "remux ok"
        else:
            mux = "remux failed"
        dst.unlink(missing_ok=True)
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.sup: {len(data)} bytes, ffprobe rc={rc}, {mux}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
