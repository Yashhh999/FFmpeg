#!/usr/bin/env python3
"""Generate KTX 1.0 (ASTC) fixtures + ffprobe/ffmpeg 9.1 references.

Port source: libavformat/ktxdec.c and ktxenc.c (release/9.1).  Header:
  12-byte magic, LE32 endianness (0x04030201), glType, glTypeSize, glFormat,
  glInternalFormat, glBaseInternalFormat, width, height, depth, array, faces,
  mips, bytesOfKeyValueData; then key/value entries, LE32 imageSize and the
  ASTC payload.  The demuxer synthesizes 16-byte .astc-style extradata.

`<name>.out.ktx` is the system ffmpeg 9.1 muxer output for
`ffmpeg -i <name>.ktx -c copy -f ktx`, i.e. the demux -> mux round trip.
"""
import os
import struct
import subprocess

OUT = os.path.dirname(os.path.abspath(__file__))
MAGIC = bytes([0xAB]) + b"KTX 11" + bytes([0xBB, 0x0D, 0x0A, 0x1A, 0x0A])
# Fixtures whose demuxed orientation is a plain S=r,T=d (no flips), so the
# system muxer output is reproducible without coded side data.
MUXABLE = {
    "ktx_basic", "ktx_linear", "ktx_flip", "ktx_srgb_flip", "ktx_unknown_key",
    "ktx_big_kv", "ktx_no_kv", "ktx_block_5x4", "ktx_block_6x5",
}


def kv_entry(key, value):
    raw = key.encode() + b"\x00" + value.encode()
    padded = raw + b"\x00" * ((4 - len(raw) % 4) % 4)
    return struct.pack("<I", len(raw)) + padded


def ktx(w=8, h=8, gl_internal=0x93D0, gl_type=0, gl_type_size=1, gl_format=0,
        gl_base=0x1908, endian=0x04030201, depth=0, array=0, faces=1, mips=1,
        kv=b"", image_size=None, payload=None, magic=MAGIC, extra_kv_bytes=b""):
    if payload is None:
        payload = bytes((i * 11 + 3) & 0xFF for i in range(
            ((w + 3) // 4) * ((h + 3) // 4) * 16))
    if image_size is None:
        image_size = len(payload)
    kvdata = len(kv) + len(extra_kv_bytes)
    hdr = magic
    hdr += struct.pack("<I", endian)
    hdr += struct.pack("<IIIII", gl_type, gl_type_size, gl_format, gl_internal,
                       gl_base)
    hdr += struct.pack("<IIIIII", w, h, depth, array, faces, mips)
    hdr += struct.pack("<I", kvdata)
    return hdr + kv + extra_kv_bytes + struct.pack("<I", image_size) + payload


cases = {}
cases["ktx_basic"] = ktx(kv=kv_entry("KTXorientation", "S=r,T=d"))
cases["ktx_linear"] = ktx(w=16, h=4, gl_internal=0x93B0, kv=kv_entry("KTXorientation", "S=r,T=d"))
cases["ktx_flip"] = ktx(w=8, h=8, gl_internal=0x93B0, kv=kv_entry("KTXorientation", "S=l,T=u"))
cases["ktx_srgb_flip"] = ktx(w=8, h=8, gl_internal=0x93D0, kv=kv_entry("KTXorientation", "S=l,T=d"))
cases["ktx_unknown_key"] = ktx(kv=kv_entry("KTXwriter", "rustmpeg") + kv_entry("KTXorientation", "S=r,T=d"))
cases["ktx_big_kv"] = ktx(kv=kv_entry("K", "v" * 300) + kv_entry("KTXorientation", "S=r,T=d"))
cases["ktx_no_kv"] = ktx(kv=b"")
cases["ktx_block_5x4"] = ktx(w=10, h=10, gl_internal=0x93B1,
                            payload=b"\x00" * 96,
                            kv=kv_entry("KTXorientation", "S=r,T=d"))
cases["ktx_block_6x5"] = ktx(w=12, h=10, gl_internal=0x93B3,
                            payload=b"\x00" * 64,
                            kv=kv_entry("KTXorientation", "S=r,T=d"))
# error cases
cases["ktx_bad_magic"] = ktx(magic=b"\x00" * 12, kv=kv_entry("KTXorientation", "S=r,T=d"))
cases["ktx_big_endian"] = ktx(endian=0x01020304)
cases["ktx_gl_type"] = ktx(gl_type=1)
cases["ktx_gl_type_size"] = ktx(gl_type_size=2)
cases["ktx_gl_format"] = ktx(gl_format=1)
cases["ktx_gl_base"] = ktx(gl_base=0x1907)
cases["ktx_w0"] = ktx(w=0)
cases["ktx_h0"] = ktx(h=0)
cases["ktx_depth"] = ktx(depth=1)
cases["ktx_array"] = ktx(array=1)
cases["ktx_faces2"] = ktx(faces=2)
cases["ktx_mips2"] = ktx(mips=2)
cases["ktx_bad_gl_internal"] = ktx(gl_internal=0x93C0)
cases["ktx_image_size0"] = ktx(image_size=0)
cases["ktx_image_size_mismatch"] = ktx(image_size=63)
cases["ktx_trunc_image"] = ktx(payload=b"\x01\x02\x03\x04")
cases["ktx_trunc_payload"] = ktx(image_size=64, payload=b"\x01\x02\x03")
cases["ktx_no_image"] = ktx(payload=b"")[:88]
# key/value error cases
cases["ktx_kv_zero_entry"] = ktx(kv=b"\x00\x00\x00\x00", image_size=64,
                                payload=b"\x00" * 64)
cases["ktx_kv_entry_gt_left"] = ktx(kv=struct.pack("<I", 100), image_size=64,
                                   payload=b"\x00" * 64)
cases["ktx_kv_padded_gt_left"] = ktx(kv=struct.pack("<I", 6) + b"a\x00b\x00c\x00",
                                    image_size=64, payload=b"\x00" * 64)
cases["ktx_kv_leftover"] = ktx(kv=b"", extra_kv_bytes=b"\x00\x00\x00",
                              image_size=64, payload=b"\x00" * 64)
cases["ktx_short_header"] = MAGIC[:20]
cases["ktx_probe_short"] = MAGIC

for name, data in cases.items():
    path = os.path.join(OUT, name + ".ktx")
    with open(path, "wb") as f:
        f.write(data)
    force = ["-f", "ktx"] if name.startswith("ktx_probe") or name in (
        "ktx_bad_magic", "ktx_big_endian", "ktx_gl_type", "ktx_gl_type_size",
        "ktx_gl_format", "ktx_gl_base", "ktx_w0", "ktx_h0", "ktx_depth",
        "ktx_array", "ktx_faces2", "ktx_mips2", "ktx_bad_gl_internal",
        "ktx_image_size0", "ktx_image_size_mismatch", "ktx_kv_zero_entry",
        "ktx_kv_entry_gt_left", "ktx_kv_padded_gt_left", "ktx_kv_leftover",
        "ktx_short_header") else []
    r = subprocess.run(
        ["ffprobe", "-v", "error", *force, "-show_format", "-show_streams",
         "-show_packets", "-show_data_hash", "md5", name + ".ktx"],
        cwd=OUT, capture_output=True, text=True)
    ref = r.stdout + f"[rc={r.returncode}]\n[stderr]\n" + r.stderr
    with open(path + ".ffprobe.txt", "w", newline="\n") as f:
        f.write(ref)
    with open(path + ".hex", "w") as f:
        f.write(" ".join("%02x" % b for b in data) + "\n")
    # The matching muxer reference: ffmpeg demuxes the crafted file and
    # muxes it back with -c copy.  Only for files the demuxer accepts and
    # whose orientation has no flips (the local AVCodecParameters has no
    # coded side data to carry a display matrix).
    if name in MUXABLE:
        out = name + ".out.ktx"
        rm = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", *force, "-i", name + ".ktx", "-c",
             "copy", "-f", "ktx", out],
            cwd=OUT, capture_output=True, text=True)
        if rm.returncode == 0:
            with open(os.path.join(OUT, out), "rb") as f:
                od = f.read()
            with open(os.path.join(OUT, out + ".hex"), "w") as f:
                f.write(" ".join("%02x" % b for b in od) + "\n")
        print(name, "rc", r.returncode, "mux", rm.returncode,
              rm.stderr.strip()[:80])
    else:
        print(name, "rc", r.returncode)
