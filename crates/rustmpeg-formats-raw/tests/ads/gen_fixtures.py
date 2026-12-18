#!/usr/bin/env python3
"""Assemble the ADS/SS2 fixtures used by tests/oracle_ircam_afc_ads.rs.

Files are crafted from the header logic of libavformat/ads.c:

    [0..4)   "SShd"
    [8..12)  codec: 1 = PCM S16LE planar, else ADPCM PSX
    [12..16) sample rate
    [16..20) channels
    [20..24) alignment (block_align = channels * align)
    [32..36) "SSbd"
    [36..40) data size (PSX duration estimate)

Run this from tests/ads/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def payload(n, seed=0x11):
    return bytes((seed + 3 * i) & 0xFF for i in range(n))


def craft(codec=0, rate=44100, channels=2, align=16, size=0x1000, nbytes=96,
          magic=b"SShd", data_magic=b"SSbd", seed=0x11):
    h = bytearray(magic)
    h += bytes(4)
    h += struct.pack("<IIII", codec, rate, channels, align)
    # 8 skipped bytes, then "SSbd" (inside the demuxer's 12-byte skip), then size
    h += bytes(8)
    h += data_magic
    h += struct.pack("<I", size)
    return bytes(h) + payload(nbytes, seed)


FIXTURES = {
    # ADPCM PSX: duration = (size - 0x40) / 16 / channels * 28
    "ads_psx": craft(size=0x1000, nbytes=96),
    # codec 1 -> PCM S16LE planar, no duration estimate
    "ads_pcm_planar": craft(codec=1, rate=22050, channels=1, align=8,
                           size=0x1000, nbytes=64),
    # PSX but size < 0x40: no duration
    "ads_psx_small": craft(size=0x3F, nbytes=64),
    # mono PSX, block_align 16
    "ads_psx_mono": craft(channels=1, align=16, size=0x80, nbytes=64),
    # header errors
    "ads_rate0": craft(rate=0),
    "ads_chan0": craft(channels=0),
    "ads_align0": craft(align=0),
    # align > INT_MAX / channels
    "ads_align_overflow": craft(channels=2, align=0x40000000),
    # probe needs both magics: forced -f ads
    "ads_probe_short": craft(magic=b"SShd", data_magic=b"XXXX"),
    # header only
    "ads_hdr_only": craft(nbytes=0),
    # truncated: zero rate
    "ads_trunc": b"SShd" + bytes(16),
}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", "ads"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    forced = {"ads_probe_short", "ads_trunc"}
    for name, data in FIXTURES.items():
        force = name in forced
        path = HERE / f"{name}.ads"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.ads.hex").write_text(hextext + "\n")
        ref = capture(path, force)
        (HERE / f"{name}.ads.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.ads: {len(data)} bytes, force={force}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
