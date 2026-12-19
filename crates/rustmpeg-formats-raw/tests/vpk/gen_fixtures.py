#!/usr/bin/env python3
"""Craft the VPK fixtures used by tests/oracle_apm_vpk_gdv.rs.

There is no VPK muxer in FFmpeg 9.1, so the files are built from the header
logic of libavformat/vpk.c. Run from this directory with ffprobe 9.1 on PATH:

    python gen_fixtures.py

Header (little-endian): magic (probe trap: AV_RL32 compared to
MKBETAG('V','P','K',' ')), u32 duration-unit, u32 data offset,
u32 block align, u32 sample rate, u32 channels, then the ADPCM PSX data.
"""
import pathlib
import struct
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent


def le32(v):
    return struct.pack('<I', v & 0xFFFFFFFF)


def payload(n, seed=0):
    return bytes(((seed + i) * 53 + 7) & 0xFF for i in range(n))


def vpk(sample_rate=32000, channels=2, block_align=512, duration=1000,
        offset=0x20, magic=b'VPK ', data=b''):
    b = bytearray()
    b += magic
    b += le32(duration)
    b += le32(offset)
    b += le32(block_align)
    b += le32(sample_rate)
    b += le32(channels)
    if len(b) < offset:
        b += b'\x00' * (offset - len(b))
    b += data
    return bytes(b)


CASES = {
    # duration 1000*28/16 = 1750 -> 4 blocks (448 samples each); the last
    # block is 464 bytes assembled per channel with the tail skipped.
    'vpk_basic': vpk(duration=1000, data=payload(4 * 512, 11)),
    'vpk_mono': vpk(channels=1, block_align=256, sample_rate=22050,
                    duration=500, data=payload(2 * 256, 12)),
    'vpk_one_block': vpk(duration=400, data=payload(2 * 512, 13)),
    # Only one full block present: the last-block read is short -> error.
    'vpk_trunc': vpk(duration=1000, data=payload(512, 18)),
    'vpk_rate0': vpk(sample_rate=0, data=payload(512, 14)),
    'vpk_align0': vpk(block_align=0, data=payload(512, 15)),
    'vpk_ch0': vpk(channels=0, data=payload(512, 16)),
    'vpk_offset_bad': vpk(offset=8, data=payload(512, 17)),
    'vpk_empty': b'',
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-f", "vpk", path.name]
    r = subprocess.run(args, cwd=path.parent, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="vpk_fix_"))
    for name, data in CASES.items():
        binpath = tmp / f"{name}.vpk"
        binpath.write_bytes(data)
        text = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.vpk.hex").write_text(text + ("\n" if text else ""),
                                             newline="\n")
        ref = capture(binpath)
        (HERE / f"{name}.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.vpk: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
