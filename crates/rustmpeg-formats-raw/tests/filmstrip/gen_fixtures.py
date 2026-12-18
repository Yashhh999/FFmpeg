#!/usr/bin/env python3
"""Build the Adobe Filmstrip fixtures used by
tests/oracle_ast_aea_filmstrip.rs.

Filmstrip has a real FFmpeg 9.1 muxer, so the "real" fixtures are genuine
ffmpeg output (rawvideo RGBA + 36-byte footer); the crafted ones patch the
footer or rebuild the frame area to exercise `leading` and error paths.

Run from tests/filmstrip/ with ffmpeg and ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def run(args):
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr.decode("utf-8", "replace"))
        raise SystemExit(f"command failed: {args}")


def ffmpeg_flm(name, size, rate, frames, src="testsrc2"):
    out = HERE / f"{name}.flm"
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", f"{src}=size={size}:rate={rate}",
         "-frames:v", str(frames), "-vf", "format=rgba",
         "-c:v", "rawvideo", "-pix_fmt", "rgba", "-f", "filmstrip", out.name])
    return bytearray(out.read_bytes())


def patch(data, off, new):
    data = bytearray(data)
    data[off:off + len(new)] = new
    return bytes(data)


def with_leading(data, leading, width, height):
    """Insert `leading` padding rows after every frame, update the footer."""
    footer = bytes(data[-36:])
    frames_area = bytes(data[:-36])
    frame = width * height * 4
    pad = width * leading * 4
    out = bytearray()
    for i in range(0, len(frames_area), frame):
        out += frames_area[i:i + frame] + b"\xaa" * pad
    out += patch(footer, 16, struct.pack(">H", leading))
    return bytes(out)


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    base = ffmpeg_flm("flm_32x24_5fps", "32x24", 5, 3)
    small = ffmpeg_flm("flm_16x16_10fps", "16x16", 10, 2)
    odd = ffmpeg_flm("flm_8x4_7fps", "8x4", 7, 4)

    footer = len(base) - 36
    fixtures = {
        "flm_32x24_5fps": bytes(base),
        "flm_16x16_10fps": bytes(small),
        "flm_8x4_7fps": bytes(odd),
        "flm_leading2": with_leading(base, 2, 32, 24),
        "flm_bad_magic": patch(base, footer, b"Xand"),
        "flm_pack1": patch(base, footer + 8, b"\x00\x01"),
        "flm_w0": patch(base, footer + 12, b"\x00\x00"),
        "flm_h0": patch(base, footer + 14, b"\x00\x00"),
        "flm_huge": patch(base, footer + 12, b"\xff\xff\xff\xff"),
        "flm_rate0": patch(base, footer + 18, b"\x00\x00"),
        # 20-byte file whose start looks like a footer: the seek to
        # (size - 36) fails and the C code reads the footer fields from 0.
        "flm_short_rand": (b"Rand" + struct.pack(">IHHHHHH", 1, 0, 0, 2, 2, 0, 5)),
        "flm_short": b"Rand",
        # frame area: one full frame, half a frame, then the original footer
        "flm_trunc_frame": bytes(base[:32 * 24 * 4 + 32 * 24 * 2]) + bytes(base[-36:]),
    }

    for name, data in fixtures.items():
        path = HERE / f"{name}.flm"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.flm.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.flm.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.flm: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
