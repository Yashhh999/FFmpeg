#!/usr/bin/env python3
"""Generate HCA (CRI HCA) fixtures + ffprobe 9.1 references.

Port source: libavformat/hca.c (release/9.1).  Header:
  0x00 "HCA\0" (masked 0x7f7f7f7f), BE16 version, BE16 data_offset (> 8)
  0x08 "fmt\0", u8 channels, BE24 sample_rate, BE32 block_count, 4 skipped,
       LE32 chunk ("comp" or "dec\0"), BE16 block_size (>= 8)
Data starts at data_offset in block_size blocks.  The demuxer synthesizes
extradata = "HCA\0" + version + data_offset + header[8..data_offset] + 10 key
bytes (hca_lowkey/hca_highkey/hca_subkey options, all 0 by default).

No HCA muxer exists in FFmpeg 9.1.
"""
import os
import struct
import subprocess

OUT = os.path.dirname(os.path.abspath(__file__))


def hca(ch=2, rate=44100, block_count=2, block_size=0x100, version=0x0200,
        data_offset=0x40, chunk=b"comp", fmt=b"fmt\x00", magic=b"HCA\x00",
        payload=None, hdr_pad=None, chunk_skip=b"\x00" * 4):
    hdr = bytearray()
    hdr += magic
    hdr += struct.pack(">H", version)
    hdr += struct.pack(">H", data_offset)
    hdr += fmt
    hdr += bytes([ch])
    hdr += struct.pack(">I", rate)[1:]
    hdr += struct.pack(">I", block_count)
    hdr += b"\x00" * 4
    hdr += chunk
    hdr += struct.pack(">H", block_size)
    hdr += chunk_skip
    if len(hdr) < data_offset:
        hdr += bytes((i * 3 + 1) & 0xFF for i in range(data_offset - len(hdr)))
    if hdr_pad is not None:
        hdr = hdr[:hdr_pad]
    if payload is None:
        payload = bytes((i * 5 + 2) & 0xFF for i in range(block_size * block_count))
    return bytes(hdr) + payload


cases = {}
# "dec" chunks are decoded as plain PCM by the HCA decoder, so ffprobe can
# show every field; "comp" (compressed) needs a channel layout the demuxer
# does not set, so those references only carry the decoder error.
cases["hca_basic"] = hca(ch=1, chunk=b"dec\x00")
cases["hca_stereo"] = hca(ch=2, chunk=b"dec\x00")
cases["hca_comp"] = hca(ch=2, chunk=b"comp")
cases["hca_dec"] = hca(ch=1, rate=48000, block_count=3, block_size=0x40,
                      chunk=b"dec\x00")
cases["hca_rate24"] = hca(ch=1, rate=0x123456, block_count=1, block_size=8,
                         chunk=b"dec\x00")
cases["hca_ch0"] = hca(ch=0, block_count=1, block_size=8, chunk=b"dec\x00")
cases["hca_offset8"] = hca(data_offset=8)
cases["hca_offset9"] = hca(ch=1, data_offset=9, block_size=8, block_count=1,
                          chunk=b"dec\x00")
cases["hca_bad_fmt"] = hca(fmt=b"fmX\x00")
cases["hca_bad_chunk"] = hca(chunk=b"xxxx")
cases["hca_blocksize7"] = hca(block_size=7)
cases["hca_trunc"] = hca(ch=1, block_count=2, block_size=0x100,
                        chunk=b"dec\x00", payload=b"\x01\x02\x03")
cases["hca_no_payload"] = hca(ch=1, block_count=2, block_size=0x100,
                             chunk=b"dec\x00", payload=b"")
cases["hca_probe_short"] = b"HCA\x00"
cases["hca_probe_bad_magic"] = b"HCAX" + b"\x00" * 60
cases["hca_probe_bad_fmt"] = b"HCA\x00" + b"\x00" * 4 + b"fmX\x00" + b"\x00" * 52
# data_offset declared past the actual header bytes: the extradata fill read
# hits EOF -> INVALIDDATA.
cases["hca_offset_past_eof"] = hca(data_offset=0x100, hdr_pad=0x40, payload=b"")
# st->duration = 1024 * block_count is unsigned 32-bit arithmetic: 1024 *
# 0x400000 wraps to 0.
cases["hca_blockcount_wrap"] = hca(ch=1, block_count=0x400000, block_size=8,
                                  chunk=b"dec\x00", payload=b"\x00" * 8)

for name, data in cases.items():
    path = os.path.join(OUT, name + ".hca")
    with open(path, "wb") as f:
        f.write(data)
    force = ["-f", "hca"] if name.startswith("hca_probe") or name in (
        "hca_bad_fmt", "hca_bad_chunk", "hca_offset8", "hca_blocksize7",
        "hca_offset_past_eof") else []
    r = subprocess.run(
        ["ffprobe", "-v", "error", *force, "-show_format", "-show_streams",
         "-show_packets", "-show_data_hash", "md5", name + ".hca"],
        cwd=OUT, capture_output=True, text=True)
    ref = r.stdout + f"[rc={r.returncode}]\n[stderr]\n" + r.stderr
    with open(path + ".ffprobe.txt", "w", newline="\n") as f:
        f.write(ref)
    with open(path + ".hex", "w") as f:
        f.write(" ".join("%02x" % b for b in data) + "\n")
    print(name, "rc", r.returncode, "stderr", r.stderr.strip()[:150])
