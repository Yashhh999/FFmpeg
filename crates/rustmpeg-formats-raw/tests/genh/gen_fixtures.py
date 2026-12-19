#!/usr/bin/env python3
"""Generate GENH fixtures + ffprobe 9.1 references (libavformat/genh.c logic).

Header: "GENH", then LE32 fields: channels, interleave size, sample rate,
4 skipped, duration, codec, start offset, header size, coef[2], dsp int type,
coef type, coef split[2].
"""
import os
import struct
import subprocess

OUT = os.path.dirname(os.path.abspath(__file__))


def genh(ch=2, align=16, rate=44100, duration=1000, codec=0,
         start_offset=0x40, header_size=0x40, coef=(0, 0), dsp=0,
         coef_type=0, coef_split=(0, 0), skip=0):
    b = b"GENH"
    b += struct.pack("<IIII", ch, align, rate, skip)
    b += struct.pack("<II", duration, codec)
    b += struct.pack("<II", start_offset, header_size)
    b += struct.pack("<II", coef[0], coef[1])
    b += struct.pack("<II", dsp, coef_type)
    b += struct.pack("<II", coef_split[0], coef_split[1])
    return b


def payload(n, seed=0):
    return bytes((seed + i * 7) & 0xFF for i in range(n))


cases = {}
cases["genh_psx"] = genh() + payload(64)
cases["genh_ima_wav"] = genh(ch=1, align=8, rate=22050, codec=1) + payload(72, 1)
cases["genh_ima_wav11"] = genh(ch=2, align=4, rate=32000, codec=11) + payload(144, 2)
cases["genh_dtk"] = genh(ch=2, align=32, codec=2) + payload(64, 3)
cases["genh_s16be_planar"] = genh(ch=1, align=2, codec=3) + payload(32, 4)
cases["genh_s16le_planar"] = genh(ch=2, align=4, codec=4) + payload(32, 5)
cases["genh_s8_planar"] = genh(ch=1, align=1, codec=5) + payload(16, 6)
cases["genh_sdx2"] = genh(ch=2, align=8, codec=6) + payload(128, 7)
cases["genh_ima_ws"] = genh(ch=1, align=8, codec=7) + payload(48, 8)
cases["genh_aica"] = genh(ch=2, align=16, codec=10) + payload(48, 9)
cases["genh_u8"] = genh(ch=1, align=1, codec=13) + payload(20, 10)
cases["genh_ima_qt"] = genh(ch=1, align=34, codec=17) + payload(68, 11)

# THP: coefficients live at coef[] offsets, 32 bytes per channel.
thp = bytearray(genh(ch=2, align=8, codec=12, coef=(0x80, 0xA0), start_offset=0xC0,
                     header_size=0x48, dsp=0))
thp += b"\x00" * (0xC0 - len(thp))
thp[0x80:0x80 + 32] = bytes(range(32))
thp[0xA0:0xA0 + 32] = bytes(range(32, 64))
thp += payload(32, 12)
cases["genh_thp"] = bytes(thp)

cases["genh_thp_dsp1"] = genh(ch=2, align=2, codec=12, coef=(0x80, 0xA0),
                              start_offset=0xC0, header_size=0x48, dsp=1) + b"\x00" * (0xC0 - 0x48) + payload(16, 13)
# dsp=1 with interleave 3 is rejected (coefficients must be readable first)
cases["genh_thp_dsp1_badint"] = genh(ch=2, align=8, codec=12, dsp=1, coef=(0x80, 0xA0)) + payload(16)
thp3 = bytearray(genh(ch=2, align=3, codec=12, dsp=1, coef=(0x80, 0xA0), start_offset=0xC0, header_size=0x48))
thp3 += b"\x00" * (0xC0 - len(thp3))
cases["genh_thp_int3"] = bytes(thp3) + payload(16, 15)
# header_size 0 forces start_offset 0x800
h = bytearray(genh(ch=1, align=1, codec=13, start_offset=0x30, header_size=0))
h += b"\x00" * (0x800 - len(h))
h += payload(16, 14)
cases["genh_start800"] = bytes(h)

# error cases
cases["genh_ch0"] = genh(ch=0)
cases["genh_align_neg"] = genh(align=0x80000000)
cases["genh_rate_neg"] = genh(rate=0x80000000)
cases["genh_align0"] = genh(align=0)
cases["genh_bad_codec"] = genh(codec=99)
cases["genh_hdr_gt_start"] = genh(start_offset=0x20, header_size=0x40)
cases["genh_thp_ch3"] = genh(ch=3, codec=12, coef=(0x40, 0x40), start_offset=0x80, header_size=0x48)
cases["genh_thp_coef1"] = genh(ch=1, codec=12, coef_type=1, coef=(0x40, 0), start_offset=0x80, header_size=0x48)
cases["genh_probe_bad"] = b"GENH" + struct.pack("<II", 0, 4) + b"\x00" * 64
cases["genh_short"] = b"GENH" + struct.pack("<I", 1) + b"\x00\x00"

for name, data in cases.items():
    path = os.path.join(OUT, name + ".genh")
    with open(path, "wb") as f:
        f.write(data)
    force = ["-f", "genh"] if name in ("genh_probe_bad", "genh_short") else []
    r = subprocess.run(
        ["ffprobe", "-v", "error", *force, "-show_format", "-show_streams",
         "-show_packets", "-show_data_hash", "md5", name + ".genh"],
        cwd=OUT, capture_output=True, text=True)
    ref = r.stdout + f"[rc={r.returncode}]\n[stderr]\n" + r.stderr
    with open(path + ".ffprobe.txt", "w", newline="\n") as f:
        f.write(ref)
    with open(path + ".hex", "w") as f:
        f.write(" ".join("%02x" % b for b in data) + "\n")
    print(name, "rc", r.returncode)
