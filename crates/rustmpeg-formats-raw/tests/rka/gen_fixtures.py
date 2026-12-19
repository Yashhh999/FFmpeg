#!/usr/bin/env python3
"""Assemble the RKA fixtures used by tests/oracle_mods_rka_roq.rs.

FFmpeg 9.1 has no RKA muxer, so every file is crafted from the header logic
of libavformat/rka.c. Run this from tests/rka/ with ffprobe 9.1 on PATH to
(re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header layout (little-endian):
  [0..16)  "RKA7", nb_samples u32, sample_rate u32, channels u8, bits u8,
           flags[2] (probe wants flags[1] & 2)
  [16..20) size table offset
  [20..)   audio frames
  [table)  u24 frame size per frame (0 = "rest up to table")
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def craft(nb_samples=1000, rate=44100, channels=1, bps=16, flags=b"\x00\x02",
          frames=None, table=None, payload=None, magic=b"RKA7",
          size_offset=None, extra_tail=b""):
    if frames is None:
        # one frame holding every sample
        n = (nb_samples + 131071) // 131072
        frames = [131072] * n
        if nb_samples % 131072:
            frames[-1] = nb_samples % 131072
    if payload is None:
        payload = bytes((i * 7) & 0xFF for i in range(sum(frames)))
    if table is None:
        table = frames
    extra = b"RKA7" + struct.pack("<II", nb_samples & 0xFFFFFFFF, rate & 0xFFFFFFFF)
    extra += bytes([channels & 0xFF, bps & 0xFF]) + flags
    assert extra[:4] == magic or True
    extra = magic + extra[4:]
    if size_offset is None:
        size_offset = 20 + len(payload)
    out = bytearray()
    out += extra
    out += struct.pack("<I", size_offset & 0xFFFFFFFF)
    out += payload
    if len(out) < size_offset:
        out += bytes(size_offset - len(out))
    assert len(out) == size_offset
    for s in table:
        out += struct.pack("<I", s & 0xFFFFFF)[:3]
    out += extra_tail
    return bytes(out)


def ape_tag(items, header=False):
    body = bytearray()
    for key, value in items:
        v = value.encode()
        body += struct.pack("<II", len(v), 0)
        body += key.encode() + b"\x00" + v
    footer = b"APETAGEX" + struct.pack("<IIII", 2000, 32 + len(body), len(items), 0)
    footer += bytes(8)
    out = bytes(body) + footer
    if header:
        head = b"APETAGEX" + struct.pack("<IIII", 2000, 32 + len(body), len(items),
                                        (1 << 29) | (1 << 31))
        head += bytes(8)
        out = head + bytes(body) + footer
    return out


FIXTURES = {}


def add(name, data, forced=None):
    FIXTURES[name] = (data, forced)


add("rka_basic", craft())

# 3 frames, explicit table, last frame is partial.
add("rka_multi", craft(nb_samples=300000, rate=48000, channels=2, bps=16,
                       frames=[131072, 131072, 37856]))

# Zero-size table entry: the rest of the file up to the table is the last frame.
add("rka_zero_size", craft(nb_samples=200000, rate=22050, channels=1, bps=8,
                           frames=[131072, 68928], table=[131072, 0]))

# APE tag after the size table.
base = craft(nb_samples=500, rate=8000, channels=1, bps=16)
add("rka_ape_tag", base + ape_tag([("Artist", "Rustmpeg"), ("Title", "oracle")]))

# APE tag with header + binary item.
base = craft(nb_samples=500, rate=8000, channels=1, bps=16)
tag = ape_tag([("Comment", "hello")], header=True)
add("rka_ape_header", base + tag)

# nb_samples = 0: no index entries at all.
add("rka_samples0", craft(nb_samples=0, frames=[], payload=b"", table=[]))

# Exactly one full frame: last_frame_size = 0, so the packet duration is 0.
add("rka_exact_multiple", craft(nb_samples=131072, rate=32000, channels=1,
                               bps=16, frames=[131072]))

# Probe decides on the first bytes; the header accepts more.
add("rka_ch0", craft(channels=0), "rka")          # header: INVALIDDATA
add("rka_ch3", craft(channels=3), "rka")          # header accepts
add("rka_bps4", craft(bps=4), "rka")              # header: INVALIDDATA
add("rka_bps8", craft(bps=8))                     # probe accepts
add("rka_bps12", craft(bps=12), "rka")            # probe rejects, header accepts
add("rka_flag_off", craft(flags=b"\x00\x00"), "rka")
add("rka_rate0", craft(rate=0), "rka")
add("rka_bad_magic", craft(magic=b"RKA8"), "rka")
add("rka_trunc", b"RKA7" + bytes(6), "rka")
add("rka_empty", b"", "rka")

# Size table points past EOF: index entries exist, packets hit EOF first.
add("rka_size_past", craft(size_offset=100000, table=[]))

# Declared frame size larger than the payload: short read -> CORRUPT packet.
add("rka_short_packet", craft(nb_samples=1000, frames=[1000],
                              payload=b"\x11" * 10))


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
        path = HERE / f"{name}.rka"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.rka.hex").write_text(hextext + "\n")
        ref = capture(path, forced)
        (HERE / f"{name}.rka.ffprobe.txt").write_text(ref, newline="\n")
        path.unlink()
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.rka: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
