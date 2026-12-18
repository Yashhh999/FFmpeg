#!/usr/bin/env python3
"""Assemble the VC-1 test bitstream fixtures used by
tests/oracle_vc1test_flic_mm.rs.

Files are crafted from the header logic of libavformat/vc1test.c:

    u24 frames | 0xC5 | u32 extradata_size | extradata (4 bytes)
    u32 height | u32 width | u32 0xC | u24 hrd_buffer | u8 0x80
    u32 hrd_rate | u32 fps (0xFFFFFFFF = VFR)

followed by frames of `u24 size | u8 flags | u32 pts | payload`.

The 4-byte extradata is a VC-1 advanced-profile sequence header
(profile=3, level=0, 4:2:0, max coded size from the bit writer below); the
wmv3 decoder parses it on open, so ffprobe can demux the file without a
decoder failure (garbage frame payloads only log decode errors).

Since FFmpeg also has a vc1test muxer, the script captures
`ffmpeg -f vc1test -i <file> -c copy -f vc1test` output; the Rust muxer must
reproduce those bytes exactly.

Run this from tests/vc1test/ with ffmpeg/ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys


HERE = pathlib.Path(__file__).resolve().parent


class BitWriter:
    def __init__(self):
        self.bits = []

    def put(self, value, count):
        for i in range(count - 1, -1, -1):
            self.bits.append((value >> i) & 1)

    def bytes(self):
        while len(self.bits) % 8:
            self.bits.append(0)
        out = bytearray()
        for i in range(0, len(self.bits), 8):
            b = 0
            for bit in self.bits[i:i + 8]:
                b = (b << 1) | bit
            out.append(b)
        return bytes(out)


def sequence_header(width, height):
    """Advanced-profile VC-1 sequence header bits (vc1.c:
    ff_vc1_decode_sequence_header). The demuxer stores exactly 4 bytes, so
    the tail (display/hrd flags) is cut off - get_bits() zero-pads and the
    decoder accepts it (it logs "Read N bits in overflow")."""
    bw = BitWriter()
    bw.put(3, 2)              # profile = advanced
    bw.put(0, 3)              # level
    bw.put(1, 2)              # chromaformat = 4:2:0
    bw.put(0, 3)              # frmrtq_postproc
    bw.put(0, 5)              # bitrtq_postproc
    bw.put(0, 1)              # postprocflag
    bw.put(width // 2 - 1, 12)  # max_coded_width
    bw.put(height // 2 - 1, 12)  # max_coded_height
    bw.put(0, 1)              # broadcast/pulldown
    bw.put(0, 1)              # interlace
    bw.put(0, 1)              # tfcntrflag
    bw.put(0, 1)              # finterpflag
    bw.put(0, 1)              # reserved
    bw.put(0, 1)              # psf
    bw.put(0, 1)              # display info
    bw.put(0, 1)              # hrd
    return bw.bytes()[:4]


def u24(v):
    return bytes([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF])


def u32(v):
    return struct.pack("<I", v & 0xFFFFFFFF)


def header(width=64, height=48, fps=25, frames=2, extradata=None,
           marker=0xC, magic=0xC5, extra_size=4):
    extra = sequence_header(width, height) if extradata is None else extradata
    return (u24(frames) + bytes([magic]) + u32(extra_size) + extra +
            u32(height) + u32(width) + u32(marker) + u24(0) + bytes([0x80]) +
            u32(0) + u32(fps))


def frame(payload, flags=0, pts=0):
    return u24(len(payload)) + bytes([flags]) + u32(pts) + payload


def payload(n, seed):
    return bytes((seed + 7 * i) & 0xFF for i in range(n))


FIXTURES = {
    # fps 25: time_base 1/25, st.duration = frame count, no packet pts.
    "vc1test_fps25": header(fps=25, frames=2) + frame(payload(10, 1), 0x80, 100) +
                     frame(payload(20, 2), 0x00, 110),
    # variable frame rate: time_base 1/1000, packet pts copied from the header.
    "vc1test_vfr": header(fps=0xFFFFFFFF, frames=3) +
                   frame(payload(8, 3), 0x80, 100) +
                   frame(payload(9, 4), 0x00, 250) +
                   frame(payload(10, 5), 0x80, 400),
    # zero fps: upstream logs and defaults to 1 fps.
    "vc1test_fps0": header(fps=0, frames=1) + frame(payload(6, 6), 0x80, 0),
    # odd fps: time_base reduction 1/30.
    "vc1test_fps30": header(fps=30, frames=1) + frame(payload(7, 7), 0x80, 0),
    # frame count 0 still sets st.duration = 0.
    "vc1test_frames0": header(fps=12, frames=0),
    # header only: read_packet hits EOF immediately.
    "vc1test_hdr_only": header(fps=25, frames=0),
    # frame size larger than the remaining data: av_get_packet returns a
    # short packet with AV_PKT_FLAG_CORRUPT.
    "vc1test_short_frame": header(fps=25, frames=1) + u24(64) + bytes([0x80]) +
                            u32(0) + payload(12, 8),
    # marker at offset 20 is not 0xC -> read_header fails.
    "vc1test_bad_marker": header(marker=0xB, fps=25, frames=1),
    # magic is not 0xC5 -> read_header fails.
    "vc1test_bad_magic": header(magic=0xC4, fps=25, frames=1),
    # extradata read runs past EOF -> ff_get_extradata fails.
    "vc1test_short_extra": u24(1) + bytes([0xC5]) + u32(4) + b"\x00\x01",
    # 23 bytes: below the 24-byte probe minimum.
    "vc1test_probe_short": header(fps=25, frames=1)[:23],
}


# Fixtures whose probe cannot identify the file, so ffprobe is forced.
FORCED = {"vc1test_bad_marker", "vc1test_bad_magic", "vc1test_short_extra",
          "vc1test_probe_short"}

# Fixtures that can be remuxed by the system vc1test muxer.
REMUX = {"vc1test_fps25", "vc1test_vfr", "vc1test_fps0", "vc1test_fps30",
         "vc1test_frames0", "vc1test_hdr_only", "vc1test_short_frame"}


def capture_probe(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", "vc1test"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + "[stderr]\n" + err + f"[rc={r.returncode}]\n"


def capture_remux(path):
    out = path.with_suffix(".remux.rcv")
    if out.exists():
        out.unlink()
    args = ["ffmpeg", "-hide_banner", "-v", "error", "-f", "vc1test",
            "-i", path.name, "-c", "copy", "-f", "vc1test", "-y", out.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace"))
    data = out.read_bytes()
    out.unlink()
    return data


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.rcv"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.rcv.hex").write_text(hextext + "\n")
        force = name in FORCED
        ref = capture_probe(path, force)
        (HERE / f"{name}.rcv.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        extra = ""
        if name in REMUX:
            remux = capture_remux(path)
            (HERE / f"{name}.remux.rcv.hex").write_text("\n".join(
                " ".join(f"{b:02x}" for b in remux[i:i + 32])
                for i in range(0, len(remux), 32)) + "\n")
            extra = f", remux {len(remux)} bytes"
        print(f"{name}.rcv: {len(data)} bytes, force={force}, ffprobe rc={rc}{extra}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
