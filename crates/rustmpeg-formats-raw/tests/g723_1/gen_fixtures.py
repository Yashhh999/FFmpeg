#!/usr/bin/env python3
"""Assemble the G.723.1 fixtures used by tests/oracle_g723_xa_nist.rs.

G.723.1 has no muxer in FFmpeg 9.1 (only an encoder) and no probe function,
so every file is a bare sequence of frames crafted from libavformat/g723_1.c:

    byte & 3 == 0 -> 24-byte frame
    byte & 3 == 1 -> 20-byte frame
    byte & 3 == 2 ->  4-byte frame
    byte & 3 == 3 ->  1-byte frame

Run this from tests/g723_1/ with ffprobe 9.1 on PATH to (re)write the
committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py
"""
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

FRAME_SIZE = [24, 20, 4, 1]


def encoded_frames():
    """Real g723_1 encoder output: encode a tone, mux to NUT, extract packets.

    FFmpeg 9.1 has a g723_1 encoder but no bare G.723.1 muxer, so the frames
    are carried through NUT and concatenated into an elementary stream.
    """
    nut = HERE / "_encoded.nut"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=8000:duration=0.2",
         "-c:a", "g723_1", "-f", "nut", str(nut)],
        check=True)
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_packets", "-show_data", str(nut)],
        capture_output=True, check=True).stdout.decode()
    nut.unlink()
    frames, cur = [], None
    for line in out.splitlines():
        if line == "data=":
            cur = []
        elif cur is not None:
            if not line.strip():
                frames.append(bytes.fromhex("".join(cur)))
                cur = None
            else:
                hexpart = line.split(": ", 1)[1].split("  ")[0]
                cur.append(hexpart.replace(" ", ""))
    return b"".join(frames)


def frame(size_idx, seed):
    size = FRAME_SIZE[size_idx]
    head = (size_idx | 0x40) & 0xFF
    return bytes([head]) + bytes((seed + 7 * i) & 0xFF for i in range(size - 1))


def stream(*frames):
    return b"".join(frames)


FIXTURES = {
    # every frame size, in one file
    "g723_all_sizes": stream(frame(0, 1), frame(1, 2), frame(2, 3), frame(3, 4)),
    # several full-size frames
    "g723_multi": stream(*(frame(0, 10 + i) for i in range(5))),
    # two frames then a truncated frame (avio_read short -> AVERROR_EOF)
    "g723_trunc": stream(frame(0, 20), frame(1, 21)) + b"\x00" + b"\xaa" * 10,
    # last byte selects a 24-byte frame but the file ends
    "g723_byte_eof": stream(frame(0, 30)) + b"\x00",
    # single 1-byte frame
    "g723_one": b"\x03",
    # empty file: header only
    "g723_empty": b"",
    # 1-byte frames only
    "g723_size1": b"\x03\x07\x0b\xff",
    # genuine encoder output (see encoded_frames)
    "g723_encoded": encoded_frames(),
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-f", "g723_1", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.tco"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.tco.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.tco.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.tco: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
