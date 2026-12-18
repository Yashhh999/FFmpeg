#!/usr/bin/env python3
"""Build the pp_bnk fixtures used by tests/oracle_pp_bnk_mca.rs.

pp_bnk has no FFmpeg muxer, so every fixture is crafted from the C header
logic (libavformat/pp_bnk.c). Run from tests/pp_bnk/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py

Every fixture is written as <name>.pp_bnk.hex (committed embedded input) and
<name>.pp_bnk.ffprobe.txt (committed oracle output captured with
-show_format -show_streams -show_packets, forced with -f pp_bnk).
"""
import pathlib
import struct
import subprocess

HERE = pathlib.Path(__file__).resolve().parent


def hdr(bank_id, rate, always1, count, flags):
    return struct.pack("<IIIII", bank_id, rate, always1, count, flags)


def track(tid, size, rate, a1=1, a2=1):
    return struct.pack("<IIIII", tid, size, rate, a1, a2)


def capture(path, force=None):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", force]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    fixtures = {}
    fixtures["two_tracks"] = hdr(0x1234, 22050, 1, 2, 0) + track(1, 64, 22050) + bytes(range(64)) + track(2, 100, 22050) + bytes(range(100, 200))
    fixtures["music"] = hdr(0x1234, 44100, 1, 2, 2) + track(1, 40, 44100) + bytes(range(40)) + track(2, 40, 44100) + bytes(range(40, 80))
    fixtures["four_tracks"] = hdr(0, 11025, 1, 4, 0) + b"".join(
        track(i + 1, (i + 1) * 10, 11025) + bytes([0x41 + i]) * ((i + 1) * 10) for i in range(4))
    fixtures["long_tracks"] = hdr(7, 44100, 1, 2, 0) + track(1, 10000, 44100) + bytes((i * 7) & 0xFF for i in range(10000)) + track(2, 9000, 44100) + bytes((i * 3) & 0xFF for i in range(9000))
    fixtures["music_long"] = hdr(7, 22050, 1, 2, 2) + track(1, 5000, 22050) + bytes((i * 5) & 0xFF for i in range(5000)) + track(2, 5000, 22050) + bytes((i * 11) & 0xFF for i in range(5000))
    # Music bank whose second half is cut short: the first stereo read fails.
    fixtures["music_partial"] = hdr(0, 22050, 1, 2, 2) + track(1, 40, 22050) + bytes(40) + track(2, 40, 22050) + bytes(20)
    # Two empty tracks: header succeeds, the packet loop ends immediately.
    fixtures["zero_tracks"] = hdr(0, 11025, 1, 2, 0) + track(1, 0, 11025) + track(2, 0, 11025)
    fixtures["trunc_data"] = hdr(0, 5512, 1, 1, 0) + track(1, 500, 5512) + b"X" * 100
    fixtures["trunc_hdr"] = hdr(0, 5512, 1, 2, 0) + track(1, 10, 5512) + b"X" * 10 + track(2, 10, 5512)[:12]
    fixtures["hdr_only"] = hdr(0, 5512, 1, 1, 0)
    fixtures["nonone_header"] = hdr(0, 5512, 0, 1, 0) + track(1, 10, 5512) + b"X" * 10
    fixtures["nonone_track"] = hdr(0, 5512, 1, 1, 0) + track(1, 10, 5512, 0, 1) + b"X" * 10
    fixtures["track_rate_mismatch"] = hdr(0, 5512, 1, 1, 0) + track(1, 10, 44100) + b"X" * 10
    fixtures["rate0"] = hdr(0, 0, 1, 1, 0)
    fixtures["count0"] = hdr(0, 5512, 1, 0, 0)
    fixtures["empty"] = b""

    for name, data in fixtures.items():
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.pp_bnk.hex").write_text(hextext + "\n")
        binpath = HERE / f"{name}.pp_bnk"
        binpath.write_bytes(data)
        ref = capture(binpath, "pp_bnk")
        (HERE / f"{name}.pp_bnk.ffprobe.txt").write_text(ref, newline="\n")
        binpath.unlink()
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.pp_bnk: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
