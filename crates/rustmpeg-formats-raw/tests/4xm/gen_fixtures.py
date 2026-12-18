#!/usr/bin/env python3
"""Assemble the 4XM fixtures used by tests/oracle_4xm_mtv_brstm.rs.

4xm has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/4xm.c. Run this from tests/4xm/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Header:
  [0..12)   RIFF <size> "4XMV"
  [12..20)  LIST <size> "HEAD"
  [20..)    header payload scanned for "std_" (fps float at +12),
            "vtrk" (0x44 bytes, width at +36, height at +40) and
            "strk" (0x28 bytes: track at +8, adpcm +12, channels +36,
            sample rate +40, bits +44 relative to the tag)
  then      LIST <size> "MOVI" followed by ifrm/snd_ chunks.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def fourxm(fps=10.0, width=16, height=16, channels=1, rate=22050, bits=16,
           adpcm=0, track=0):
    hp = bytearray()
    hp += b"std_" + struct.pack("<I", 16) + struct.pack("<I", 0)
    hp += struct.pack("<f", fps)
    vp = bytearray(0x44)
    struct.pack_into("<I", vp, 8, 0x12345678)   # video extradata
    struct.pack_into("<I", vp, 28, width)
    struct.pack_into("<I", vp, 32, height)
    hp += b"vtrk" + struct.pack("<I", 0x44) + bytes(vp) + b"\x00" * 8
    sp = bytearray(0x28)
    struct.pack_into("<I", sp, 0, track)
    struct.pack_into("<I", sp, 4, adpcm)
    struct.pack_into("<I", sp, 28, channels)
    struct.pack_into("<I", sp, 32, rate)
    struct.pack_into("<I", sp, 36, bits)
    hp += b"strk" + struct.pack("<I", 0x28) + bytes(sp)
    out = b"RIFF" + struct.pack("<I", 0) + b"4XMV"
    out += b"LIST" + struct.pack("<I", len(hp) + 4) + b"HEAD" + bytes(hp)
    movi = b""
    movi += b"LIST" + struct.pack("<I", 8) + b"JUNK"
    movi += b"ifrm" + struct.pack("<I", 16) + bytes(range(16))
    audio = bytes([1, 2, 3, 4, 5, 6, 7, 8])
    movi += (b"snd_" + struct.pack("<I", 8 + len(audio))
             + struct.pack("<I", track) + struct.pack("<I", 0) + audio)
    movi += b"LIST" + struct.pack("<I", 8) + b"JUNK"
    movi += b"ifrm" + struct.pack("<I", 16) + bytes(range(100, 116))
    out += b"LIST" + struct.pack("<I", len(movi)) + b"MOVI" + movi
    return out


def _bad_vtrk():
    hp = b"vtrk" + struct.pack("<I", 0x40) + bytes(0x40)
    return (b"RIFF" + struct.pack("<I", 0) + b"4XMV"
            + b"LIST" + struct.pack("<I", len(hp) + 4) + b"HEAD" + hp
            + b"LIST" + struct.pack("<I", 8) + b"MOVI")


FIXTURES = {
    "4xm_basic": fourxm(),
    "4xm_adpcm": fourxm(channels=2, adpcm=1, bits=4),
    "4xm_8bit": fourxm(channels=1, bits=8),
    # non-ADPCM audio with bits < 8
    "4xm_bits_bad": fourxm(channels=1, bits=4, adpcm=0),
    # track number >= max_streams (1000)
    "4xm_track_big": fourxm(track=1000),
    # vtrk payload size != 0x44
    "4xm_bad_vtrk": _bad_vtrk(),
    # header payload cut short
    "4xm_trunc": (b"RIFF" + struct.pack("<I", 0) + b"4XMV"
                  + b"LIST" + struct.pack("<I", 200) + b"HEAD"
                  + b"std_" + struct.pack("<I", 16)),
    # missing LIST-MOVI
    "4xm_no_movi": (b"RIFF" + struct.pack("<I", 0) + b"4XMV"
                    + b"LIST" + struct.pack("<I", 8) + b"HEAD" + b"\x00" * 4
                    + b"LIST" + struct.pack("<I", 8) + b"JUNK"),
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True, text=True)
    text = r.stdout.replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.replace("\r\n", "\n").strip().splitlines()
        text += f"[rc={r.returncode}]\n"
        if err:
            text += "[stderr=%s]\n" % err[-1].split(": ", 1)[-1]
    return text


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.4xm"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        with open(HERE / f"{name}.4xm.hex", "w", newline="\n") as f:
            f.write(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.4xm.ffprobe.txt").write_text(ref, newline="\n")
        print(f"{name}.4xm: {len(data)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
