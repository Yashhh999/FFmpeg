#!/usr/bin/env python3
"""Generate AIX (CRI AIX) fixtures + ffprobe 9.1 references.

Port source: libavformat/aixdec.c (release/9.1).  Layout:
  "AIXF", BE32 first-data offset (demuxer adds 8), 16 skipped, BE16 segments
  at 24; segment list (0x10 each) from 0x20; then stream list (u8 count,
  7 skipped, per stream BE32 rate + u8 channels + 3 skipped).  At the data
  offset: per stream "AIXP" + BE32 size + 8 skipped + extradata.  Packets are
  "AIXP" + BE32 size + u8 index + u8 stream count + BE16 duration + BE32
  sequence + payload; "AIXE" first skips a chunk per stream.

No AIX muxer exists in FFmpeg 9.1.
"""
import os
import struct
import subprocess

OUT = os.path.dirname(os.path.abspath(__file__))
SEG_ENTRY = 0x10


def aix(streams=((44100, 2),), segments=1, stream_count=None,
        first_offset_override=None, extradatas=None, tail=b"",
        stream_list_rate=None, extradata_tag=b"AIXP"):
    b = bytearray()
    b += b"AIXF" + b"\x00\x00\x00\x00"
    # Probe signature: bytes 8..12 = 0x01000014, 12..16 = 0x00000800.
    b += struct.pack(">I", 0x01000014) + struct.pack(">I", 0x00000800)
    b += b"\x00" * 8
    b += struct.pack(">H", segments)
    b += b"\x00" * (0x20 - len(b))
    b += b"\x00" * (SEG_ENTRY * segments)
    b += b"\x00" * 0x10
    stream_list_offset = len(b)
    count = len(streams) if stream_count is None else stream_count
    b += bytes([count]) + b"\x00" * 7
    for i, (rate, ch) in enumerate(streams):
        if stream_list_rate is not None and i == 0:
            rate = stream_list_rate
        b += struct.pack(">I", rate & 0xFFFFFFFF) + bytes([ch]) + b"\x00" * 3
    first_offset = len(b)
    b[4:8] = struct.pack(">I", ((first_offset if first_offset_override is None
                               else first_offset_override) - 8) & 0xFFFFFFFF)
    if extradatas is None:
        extradatas = [b"ADX" + bytes([i + 1]) * 5 for i in range(len(streams))]
    for ed in extradatas:
        b += extradata_tag + struct.pack(">I", 8 + len(ed)) + b"\x00" * 8 + ed
    b += tail
    return bytes(b)


def aixp(index=0, nstreams=1, duration=32, sequence=0, payload=b"",
         size=None, tag=b"AIXP"):
    if size is None:
        size = 8 + len(payload)
    return (tag + struct.pack(">I", size) + bytes([index & 0xFF,
            nstreams & 0xFF]) + struct.pack(">H", duration) +
            struct.pack(">I", sequence & 0xFFFFFFFF) + payload)


def aixe(nstreams, seg_payload=b"\x00" * 16, per_stream_payload=b"\x00" * 16):
    b = b"AIXE" + struct.pack(">I", len(seg_payload)) + seg_payload
    for _ in range(nstreams):
        b += b"AIXP" + struct.pack(">I", len(per_stream_payload)) + per_stream_payload
    return b


cases = {}
cases["aix_basic"] = aix(tail=aixp(payload=b"\x11\x22\x33\x44"))
cases["aix_2streams"] = aix(
    streams=((44100, 2), (22050, 1)),
    tail=aixp(index=0, nstreams=2, duration=10, payload=b"\x01\x02") +
         aixp(index=1, nstreams=2, duration=20, sequence=5, payload=b"\x03"))
cases["aix_aixe"] = aix(
    streams=((48000, 1), (32000, 2)),
    tail=aixe(2) + aixp(index=0, nstreams=2, payload=b"\xAA") +
         aixp(index=1, nstreams=2, payload=b"\xBB\xCC"))
cases["aix_seq_neg"] = aix(tail=aixp(sequence=0xFFFFFFFF, payload=b"\x01") +
                          aixp(payload=b"\x02"))
cases["aix_bad_index"] = aix(tail=aixp(index=5))
cases["aix_bad_count"] = aix(tail=aixp(nstreams=3))
cases["aix_bad_tag"] = aix(tail=aixp(tag=b"BAD!"))
cases["aix_size8"] = aix(tail=aixp(size=8))
cases["aix_trunc_payload"] = aix(tail=aixp(payload=b"\x01\x02", size=10)[:-5])
cases["aix_extradata_short"] = aix(extradatas=[b"\x01\x02\x03\x04"])[:-2]
cases["aix_hdr_nseg0"] = aix(segments=0)
cases["aix_hdr_streamlist_ge"] = aix(segments=1, first_offset_override=0x30)
cases["aix_hdr_nstreams0"] = aix(stream_count=0)
cases["aix_hdr_bad_aixp"] = aix(extradatas=[b"XX"], extradata_tag=b"BAD!")
cases["aix_hdr_size8"] = aix(extradatas=[b""])
cases["aix_rate_neg"] = aix(streams=((44100, 2),), stream_list_rate=0x80000000,
                           tail=aixp(payload=b"\x00"))
cases["aix_empty"] = b""
cases["aix_probe_short"] = b"AIXF"
cases["aix_probe_bad_magic"] = b"AIXG" + b"\x00" * 60
probe_bad = bytearray(aix(tail=aixp(payload=b"\x00")))
probe_bad[8:12] = b"\x00\x00\x00\x00"
cases["aix_probe_bad_8"] = bytes(probe_bad)
probe_bad2 = bytearray(aix(tail=aixp(payload=b"\x00")))
probe_bad2[12:16] = b"\x00\x00\x00\x00"
cases["aix_probe_bad_12"] = bytes(probe_bad2)

for name, data in cases.items():
    path = os.path.join(OUT, name + ".aix")
    with open(path, "wb") as f:
        f.write(data)
    force = ["-f", "aix"] if name.startswith("aix_probe") or name in (
        "aix_hdr_nseg0", "aix_hdr_streamlist_ge", "aix_hdr_nstreams0",
        "aix_hdr_bad_aixp", "aix_hdr_size8", "aix_empty") else []
    r = subprocess.run(
        ["ffprobe", "-v", "error", *force, "-show_format", "-show_streams",
         "-show_packets", "-show_data_hash", "md5", name + ".aix"],
        cwd=OUT, capture_output=True, text=True)
    ref = r.stdout + f"[rc={r.returncode}]\n[stderr]\n" + r.stderr
    with open(path + ".ffprobe.txt", "w", newline="\n") as f:
        f.write(ref)
    with open(path + ".hex", "w") as f:
        f.write(" ".join("%02x" % b for b in data) + "\n")
    print(name, "rc", r.returncode, "stderr", r.stderr.strip()[:110])
