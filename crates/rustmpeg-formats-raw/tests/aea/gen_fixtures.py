#!/usr/bin/env python3
"""Build the AEA (MD STUDIO audio) fixtures used by
tests/oracle_ast_aea_filmstrip.rs.

AEA has a real FFmpeg 9.1 muxer but no ATRAC1 encoder, so the "real" muxer
output is produced by remuxing a crafted AEA file with `-c:a copy`:

    ffmpeg -f aea -i crafted.aea -c:a copy -f aea real.aea

Run from tests/aea/ with ffmpeg and ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
AT1_SU = 212


def aea(title=b"", channels=2, blocks=4, block_count=None, payload=None):
    hdr = bytearray()
    hdr += struct.pack("<I", 0x800)
    t = title[:256]
    hdr += t + b"\x00" * (256 - len(t))
    hdr += struct.pack("<I", blocks if block_count is None else block_count)
    hdr += bytes([channels, 0])
    hdr += b"\x00" * 1782
    assert len(hdr) == 2048
    if payload is None:
        payload = bytearray((i * 7 + 3) & 0xFF for i in range(blocks * channels * AT1_SU))
        # Matching 16-bit prefixes at every 212-byte block start -> the
        # probe redundancy check (AV_RN16(buf+i) == AV_RN16(buf+i+212)).
        for k in range(0, len(payload) - 1, AT1_SU):
            payload[k:k + 2] = b"\x00\x00"
    return bytes(hdr) + bytes(payload)


def run(args):
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr.decode("utf-8", "replace"))
        raise SystemExit(f"command failed: {args}")


def patch(data, off, new):
    data = bytearray(data)
    data[off:off + len(new)] = new
    return bytes(data)


def capture(path, force=None):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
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
    crafted_stereo = aea(title=b"Hello AEA", channels=2, blocks=4)
    (HERE / "crafted_stereo.aea").write_bytes(crafted_stereo)
    run(["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
         "-f", "aea", "-i", "crafted_stereo.aea",
         "-c:a", "copy", "-f", "aea", "aea_stereo_real.aea"])

    fixtures = {
        # real FFmpeg muxer output (block count = 4 frames * 2 channels)
        "aea_stereo_real": (HERE.joinpath("aea_stereo_real.aea").read_bytes(), None),
        "aea_mono": (aea(title=b"AEA mono", channels=1, blocks=3), None),
        "aea_notitle": (aea(title=b"", channels=2, blocks=2), None),
        # title is a C string: only "abc" survives the NUL
        "aea_title_nul": (aea(title=b"abc\x00def", channels=1, blocks=2), None),
        # channels 3..8 are accepted by the demuxer (force the format)
        "aea_ch3": (aea(title=b"ch3", channels=3, blocks=2), "aea"),
        "aea_ch4": (aea(title=b"ch4", channels=4, blocks=2), "aea"),
        "aea_ch5": (aea(title=b"ch5", channels=5, blocks=2), "aea"),
        "aea_ch6": (aea(title=b"ch6", channels=6, blocks=2), "aea"),
        "aea_ch7": (aea(title=b"ch7", channels=7, blocks=2), "aea"),
        "aea_ch8": (aea(title=b"ch8", channels=8, blocks=2), "aea"),
        "aea_ch0": (aea(title=b"ch0", channels=0, blocks=2), "aea"),
        "aea_ch9": (aea(title=b"ch9", channels=9, blocks=2), "aea"),
        # truncated title -> ffio_read_size INVALIDDATA
        "aea_trunc": (aea(title=b"x", channels=2, blocks=1)[:100], "aea"),
        # header only, channels byte 0 -> INVALIDDATA
        "aea_hdr_only": (bytes(2048), "aea"),
        # last block cut short -> av_get_packet CORRUPT packet
        "aea_short_block": (aea(title=b"short", channels=2, blocks=3)[:-100], None),
        # broken redundancy bytes: probe 0 but the header still parses
        "aea_probe0": (patch(aea(title=b"p0", channels=2, blocks=3), 2048 + 424 + 1, b"\xff"), "aea"),
    }

    for name, (data, force) in fixtures.items():
        path = HERE / f"{name}.aea"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.aea.hex").write_text(hextext + "\n")
        ref = capture(path, force)
        (HERE / f"{name}.aea.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.aea: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
