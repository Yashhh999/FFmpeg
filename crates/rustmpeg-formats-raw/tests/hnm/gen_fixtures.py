#!/usr/bin/env python3
"""Generate HNM4 fixtures + ffprobe 9.1 references (libavformat/hnm.c logic).

Layout: "HNM4" + 4 bytes, u16 width, u16 height, u32 filesize, u32 frames,
44 reserved bytes; then superchunks (u24 size + pad) holding chunks
(u24 size + pad + u16 id + 2 pad + payload). PL/IZ/IU become packets, SD and
unknown ids are skipped, IZ/IU count frames.
"""
import os
import struct
import subprocess

OUT = os.path.dirname(os.path.abspath(__file__))
IZ, IU, PL, SD = 23113, 21833, 19536, 17491


def hdr(width=320, height=200, frames=2, filesize=0):
    b = b"HNM4" + b"\x00" * 4
    b += struct.pack("<HHII", width, height, filesize, frames)
    b += b"\x00" * 44
    assert len(b) == 64
    return b


def chunk(cid, payload):
    size = 8 + len(payload)
    return struct.pack("<I", size)[:3] + b"\x00" + struct.pack("<H", cid) + b"\x00\x00" + payload


def superchunk(chunks):
    body = b"".join(chunks)
    size = 4 + len(body)
    return struct.pack("<I", size)[:3] + b"\x00" + body


cases = {}
cases["hnm_basic"] = (
    hdr()
    + superchunk([chunk(IZ, bytes(range(10))), chunk(SD, b"\xaa\xbb")])
    + superchunk([chunk(PL, b"palpal"), chunk(IU, b"wxyz")])
)
cases["hnm_bad_res"] = hdr(width=100, height=100) + superchunk([chunk(IZ, b"0123456789")])
cases["hnm_short_sc"] = hdr(frames=1) + b"\x01\x00\x00\x00"
cases["hnm_unknown"] = hdr(frames=1) + superchunk([chunk(0x1234, b"abcd"), chunk(IZ, b"01234567")])
# chunk_size (20) > superchunk_remaining (10): the demuxer skips
# remaining-8 bytes, still returns the chunk via av_get_packet -> short read
# with AV_PKT_FLAG_CORRUPT.
cases["hnm_oversize_chunk"] = (
    hdr(frames=1)
    + struct.pack("<I", 14)[:3] + b"\x00"
    + struct.pack("<I", 20)[:3] + b"\x00" + struct.pack("<H", IZ) + b"\x00\x00"
    + b"\xde\xad"
)
# frames declared 2 but only one video chunk: second read hits EOF of data
cases["hnm_eof_frames"] = hdr(frames=2) + superchunk([chunk(IZ, b"0123456789")])
# truncated payload: chunk claims 10+8 but only 4 payload bytes
cases["hnm_trunc_payload"] = hdr(frames=1) + superchunk([chunk(IZ, b"0123456789")])[:-6]
# invalid chunk size (< 8)
bad = struct.pack("<I", 4)[:3] + b"\x00" + struct.pack("<H", IZ) + b"\x00\x00"
cases["hnm_bad_chunk"] = hdr(frames=1) + struct.pack("<I", 4 + len(bad))[:3] + b"\x00" + bad

for name, data in cases.items():
    path = os.path.join(OUT, name + ".hnm")
    with open(path, "wb") as f:
        f.write(data)
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams",
         "-show_packets", "-show_data_hash", "md5", name + ".hnm"],
        cwd=OUT, capture_output=True, text=True)
    ref = r.stdout + f"[rc={r.returncode}]\n[stderr]\n" + r.stderr
    with open(path + ".ffprobe.txt", "w", newline="\n") as f:
        f.write(ref)
    with open(path + ".hex", "w") as f:
        f.write(" ".join("%02x" % b for b in data) + "\n")
    print(name, "rc", r.returncode)
