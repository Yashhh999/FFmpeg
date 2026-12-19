#!/usr/bin/env python3
"""Assemble the MODS fixtures used by tests/oracle_mods_rka_roq.rs.

FFmpeg 9.1 has no MODS muxer, so every file is crafted from the header
logic of libavformat/mods.c. Run this from tests/mods/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header layout (little-endian):
  [0..8)   "MODSN3\\n\\0"
  [8..12)  frame count
  [12..16) width
  [16..20) height
  [20..24) fps numerator (time base = 0x1000000 / fps)
  [24..40) 16 unknown bytes
  [40..44) index position
  [44..48) keyframe count
Packets follow the header: u32 LE (size << 14 | bits) then payload.
The index sits at index_pos: (timestamp u32, position u32) pairs.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def packet(size, fill=0xAA, tag=0x2AAA):
    return struct.pack("<I", (size << 14) | tag) + bytes([fill]) * size


def craft(nb_frames=3, width=320, height=240, fps=30, packets=None,
          keyframes=None, index_extra=b"", index_count=None,
          magic=b"MODSN3\x0a\x00", index_pos=None):
    if packets is None:
        packets = [packet(100), packet(50), packet(20)]
    data = bytearray()
    data += magic
    data += struct.pack("<I", nb_frames & 0xFFFFFFFF)
    data += struct.pack("<I", width & 0xFFFFFFFF)
    data += struct.pack("<I", height & 0xFFFFFFFF)
    data += struct.pack("<I", fps & 0xFFFFFFFF)
    data += bytes(16)
    positions = []
    body = bytearray()
    for p in packets:
        positions.append(48 + len(body))
        body += p
    if index_pos is None:
        index_pos = 48 + len(body)
    data += struct.pack("<I", index_pos & 0xFFFFFFFF)
    if index_count is None:
        index_count = len(keyframes or [])
    data += struct.pack("<I", index_count & 0xFFFFFFFF)
    data += body
    assert len(data) == index_pos
    if keyframes is not None:
        for ts, pos in keyframes:
            data += struct.pack("<II", ts & 0xFFFFFFFF, pos & 0xFFFFFFFF)
    data += index_extra
    return bytes(data)


def basic_keyframes():
    packets = [packet(100), packet(50), packet(20)]
    positions = []
    off = 48
    for p in packets:
        positions.append(off)
        off += len(p)
    return packets, [(0, positions[0]), (10, positions[1]), (20, positions[2])]


FIXTURES = {}


def add(name, data, forced=None):
    FIXTURES[name] = (data, forced)


pk, kf = basic_keyframes()
add("mods_basic", craft(packets=pk, keyframes=kf))

# One keyframe only: the index lookup can never match after the first packet.
pk1 = [packet(40), packet(30)]
add("mods_single_kf", craft(nb_frames=2, packets=pk1, keyframes=[(7, 48)]))

# Keyframes whose positions do not line up with packet starts.
add("mods_kf_mismatch", craft(nb_frames=2, packets=[packet(40), packet(30)],
                             keyframes=[(5, 9999), (6, 8888)]))

# No index entry at all -> AVERROR_INVALIDDATA.
add("mods_no_index", craft(packets=[packet(40)], keyframes=[]))

# Declared 3 keyframes but the file stops after 1.5 entries.
add("mods_trunc_index", craft(packets=[packet(40)], keyframes=[(0, 48), (10, 148)],
                             index_count=3,
                             index_extra=struct.pack("<I", 20)))

# Index directly after the header: read_packet returns EOF immediately.
add("mods_hdr_only", craft(packets=[], keyframes=[(0, 48)], nb_frames=1))

# fps = 0: avpriv_set_pts_info rejects it, the 1/90000 default stays.
add("mods_fps0", craft(fps=0, packets=[packet(30)], keyframes=[(0, 48)]))

# Packet size larger than the remaining payload: short read, CORRUPT flag.
add("mods_partial", craft(nb_frames=1,
                         packets=[struct.pack("<I", (100 << 14) | 1) + b"\x55" * 10],
                         keyframes=[(0, 48)]))

# Magic and probe fields.
add("mods_bad_magic", craft(magic=b"MODSN4\x0a\x00", packets=[packet(30)],
                           keyframes=[(0, 48)]), "mods")

# Empty file.
add("mods_empty", b"", "mods")

# Packet with a huge declared size: av_get_packet reads to EOF, CORRUPT.
big = struct.pack("<I", (1000 << 14) | 1) + b"\x55" * 12
base = bytearray(craft(nb_frames=1, packets=[], keyframes=[(0, 48)]))
base[40:44] = struct.pack("<I", 48 + len(big))
add("mods_big_packet", bytes(base[:48]) + big + bytes(base[48:]))


def capture(path, forced):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if forced:
        args += ["-f", forced]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, (data, forced) in FIXTURES.items():
        path = HERE / f"{name}.mods"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.mods.hex").write_text(hextext + "\n")
        ref = capture(path, forced)
        (HERE / f"{name}.mods.ffprobe.txt").write_text(ref, newline="\n")
        path.unlink()
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.mods: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
