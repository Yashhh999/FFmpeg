#!/usr/bin/env python3
"""Assemble the TAK fixtures used by tests/oracle_tak.rs.

Files are crafted from libavformat/takdec.c + libavcodec/tak.c (FFmpeg 9.1):

    "tBaK"
    metadata blocks: u8 type, u24le size, (size-3) payload bytes, u24be CRC24
    type 0 END, 1 STREAMINFO, 4 ENCODER, 6 MD5 (size 19), 7 LAST_FRAME (11)
    audio payload

The CRC is AV_CRC_24_IEEE seeded with 0xCE04B7 (`tak_check_crc`); the table
generator below mirrors libavutil/crc.c bit-for-bit.

STREAMINFO is a little-endian bitstream:

    6  codec                 4  profile
    4  frame duration type
    35 samples
    3  data type             18 sample rate - 6000
    5  bps - 8               4  channels - 1
    1  has-valid-format
       5 valid bits, 1 has-layout, 6 channel-layout id per channel

LAST_FRAME is 8 LE-bit-packed bytes: 40-bit position, 24-bit size.

The ffprobe references are real ffprobe 9.1 output. There is no TAK muxer
in FFmpeg 9.1, so the fixtures are the oracle inputs.

Run this from tests/tak/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess

HERE = pathlib.Path(__file__).resolve().parent

TAK_METADATA_END = 0
TAK_METADATA_STREAMINFO = 1
TAK_METADATA_ENCODER = 4
TAK_METADATA_MD5 = 6
TAK_METADATA_LAST_FRAME = 7


# --- CRC24 (AV_CRC_24_IEEE) mirroring libavutil/crc.c -----------------------
def _gen_table(bits=24, poly=0x864CFB):
    table = []
    for i in range(256):
        c = i << 24
        for _ in range(8):
            if c & 0x80000000:
                c = ((c << 1) & 0xFFFFFFFF) ^ ((poly << (32 - bits)) & 0xFFFFFFFF)
            else:
                c = (c << 1) & 0xFFFFFFFF
        table.append(int.from_bytes(c.to_bytes(4, "little"), "big"))
    return table


_T24 = _gen_table()


def crc24(data, crc=0xCE04B7):
    for b in data:
        crc = _T24[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc


# --- little-endian bit writer ----------------------------------------------
class LeBitsOut:
    def __init__(self):
        self.bits = []

    def put(self, value, n):
        for i in range(n):
            self.bits.append((value >> i) & 1)

    def put1(self, value):
        self.put(value, 1)

    def bytes(self):
        out = bytearray((len(self.bits) + 7) // 8)
        for i, b in enumerate(self.bits):
            if b:
                out[i >> 3] |= 1 << (i & 7)
        return bytes(out)


def streaminfo(sample_rate=44100, channels=1, bps=16, samples=1000,
               frame_type=0, layout_ids=None):
    w = LeBitsOut()
    w.put(1, 6)            # codec
    w.put(0, 4)            # profile
    w.put(frame_type, 4)   # frame duration type
    w.put(samples, 35)
    w.put(0, 3)            # data type
    w.put(sample_rate - 6000, 18)
    w.put(bps - 8, 5)
    w.put(channels - 1, 4)
    if layout_ids is not None:
        w.put1(1)          # has valid format
        w.put(0, 5)        # valid bits
        w.put1(1)          # has layout
        for cid in layout_ids:
            w.put(cid, 6)
    else:
        w.put1(0)
    return w.bytes()


def block(type_, payload, crc_ok=True):
    crc = crc24(payload)
    if not crc_ok:
        crc ^= 1
    return (bytes([type_]) + (len(payload) + 3).to_bytes(3, "little")
            + payload + crc.to_bytes(3, "big"))


def last_frame(pos, size):
    w = LeBitsOut()
    w.put(pos, 40)
    w.put(size, 24)
    return w.bytes()


def ape_tag(fields):
    items = b""
    for key, value in fields:
        items += struct.pack("<II", len(value), 0) + key.encode() + b"\0" + value
    footer = b"APETAGEX" + struct.pack("<IIII", 2000, len(items) + 32,
                                      len(fields), 0) + bytes(8)
    return items + footer


def payload(n, seed=0xA5):
    return bytes((seed + 11 * i) & 0xFF for i in range(n))


def write_hex(name, data):
    (HERE / name).write_text(" ".join(f"{b:02x}" for b in data) + "\n")


def ffprobe_reference(name, data, force_tak=True):
    file_name = name.replace(".hex", "")
    path = HERE / file_name
    path.write_bytes(data)
    cmd = ["ffprobe", "-hide_banner", "-fflags", "noparse"]
    if force_tak:
        cmd += ["-f", "tak"]
    cmd += ["-show_packets", "-show_streams", "-show_format", file_name]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    text = r.stdout
    if r.stderr:
        text += "[stderr]\n" + r.stderr
    text += f"[rc={r.returncode}]\n"
    (HERE / (name.replace(".hex", ".ffprobe.txt"))).write_text(text)
    path.unlink()


def main():
    magic = b"tBaK"
    si = block(TAK_METADATA_STREAMINFO, streaminfo())
    end = bytes([TAK_METADATA_END, 0, 0, 0])

    fixtures = {}
    fixtures["tak_min.tak.hex"] = magic + si + end
    fixtures["tak_frames.tak.hex"] = magic + si + end + payload(1500)
    fixtures["tak_layout.tak.hex"] = magic + block(
        TAK_METADATA_STREAMINFO,
        streaminfo(sample_rate=48000, channels=2, bps=24, samples=12345,
                   layout_ids=[1, 2]),
    ) + end
    fixtures["tak_layout_zero.tak.hex"] = magic + block(
        TAK_METADATA_STREAMINFO,
        streaminfo(sample_rate=8000, channels=2, layout_ids=[0, 0]),
    ) + end
    fixtures["tak_last_frame.tak.hex"] = magic + si + block(
        TAK_METADATA_LAST_FRAME, last_frame(100, 50)
    ) + end + payload(300)
    fixtures["tak_encoder.tak.hex"] = magic + si + block(
        TAK_METADATA_ENCODER, b"\x01\x02\x03\x04\x05"
    ) + end
    fixtures["tak_md5.tak.hex"] = magic + si + block(
        TAK_METADATA_MD5, bytes(range(16))
    ) + end
    fixtures["tak_bad_crc.tak.hex"] = magic + block(
        TAK_METADATA_STREAMINFO, streaminfo(), crc_ok=False
    ) + end
    fixtures["tak_md5_bad_size.tak.hex"] = magic + si + block(
        TAK_METADATA_MD5, bytes(4)
    ) + end
    fixtures["tak_dup_streaminfo.tak.hex"] = magic + si + si + end
    fixtures["tak_last_frame_bad_size.tak.hex"] = magic + si + block(
        TAK_METADATA_LAST_FRAME, bytes(7)
    ) + end
    fixtures["tak_ape.tak.hex"] = magic + si + end + payload(64) + ape_tag(
        [("Title", b"TAK fixture"), ("Artist", b"rustmpeg")]
    )
    fixtures["tak_notak.tak.hex"] = b"NOPE" + payload(100)
    fixtures["tak_trunc.tak.hex"] = magic + bytes([TAK_METADATA_STREAMINFO, 0x40, 0, 0]) + bytes(8)
    fixtures["tak_hdr_only.tak.hex"] = magic
    fixtures["tak_probe_short.tak.hex"] = b"tBa"
    # END followed by stray bytes: the demuxer returns right after the 4-byte
    # block header, so the residue is demuxed as ordinary packets.
    fixtures["tak_end_extra.tak.hex"] = magic + si + end + b"\x11\x22\x33"

    for name, data in fixtures.items():
        write_hex(name, data)
        force = not name.startswith("tak_notak") and not name.startswith("tak_probe_short")
        ffprobe_reference(name, data, force_tak=force)


if __name__ == "__main__":
    main()
