#!/usr/bin/env python3
"""Assemble the AVR fixtures used by tests/oracle_avr_epaf_bit.rs.

There is no AVR muxer in FFmpeg 9.1, so every file is crafted from the
header logic of libavformat/avr.c (128-byte header, big-endian fields):

    [0..4)    "2BIT"
    [4..12)   sample name
    [12..14)  channels: 0 = mono, 0xFFFF = stereo
    [14..16)  bits per coded sample
    [16..18)  sign flag
    [18..20)  loop
    [20..22)  midi note
    [22]      replay speed
    [23..26)  sample rate
    [26..128) padding

Run this from tests/avr/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def payload(n, seed=0x5A):
    return bytes((seed + 13 * i) & 0xFF for i in range(n))


def header(chan=0, bps=16, sign=0xFFFF, rate=44100, magic=b"2BIT",
           name=b"AVRName\x00", loop=0, midi=0, replay=0, pad=102):
    h = bytearray(magic + name)
    h += struct.pack(">HHH", chan & 0xFFFF, bps & 0xFFFF, sign & 0xFFFF)
    h += struct.pack(">HH", loop & 0xFFFF, midi & 0xFFFF)
    h += bytes([replay & 0xFF])
    h += (rate & 0xFFFFFF).to_bytes(3, "big")
    h += bytes(pad)
    return bytes(h)


def craft(nbytes, **kw):
    return header(**kw) + payload(nbytes)


FIXTURES = {
    # 3 full packets (16384 bytes each) + a short tail: stereo 16-bit 44.1k
    "avr_stereo_16be": craft(3 * 16384 + 100, chan=0xFFFF, bps=16,
                            sign=0xFFFF, rate=44100),
    # unsigned 8-bit mono; probe halves the score for channels == 0
    "avr_mono_u8": craft(3 * 512 + 17, chan=0, bps=8, sign=0, rate=8000),
    # signed 8-bit mono
    "avr_mono_s8": craft(200, chan=0, bps=8, sign=1, rate=8000),
    # probe accepts 1..256 channels but read_header only takes 0/0xFFFF
    "avr_chan2": craft(64, chan=2, bps=16, sign=0xFFFF, rate=44100),
    # bps 12 -> codec is 16-bit but bits_per_coded_sample/block_align use 12
    "avr_bps12": craft(5000, chan=0xFFFF, bps=12, sign=0xFFFF, rate=32000),
    "avr_bps24": craft(30000, chan=0xFFFF, bps=24, sign=0xFFFF, rate=48000),
    "avr_bps32_unsigned": craft(1000, chan=0, bps=32, sign=0, rate=44100),
    "avr_bps64": craft(20000, chan=0xFFFF, bps=64, sign=0xFFFF, rate=48000),
    # rate 0 -> AVERROR_INVALIDDATA
    "avr_rate0": craft(0, chan=0, bps=16, sign=0xFFFF, rate=0),
    # bps 0 -> ff_get_pcm_codec_id NONE -> AVERROR_PATCHWELCOME
    "avr_bps0": craft(64, chan=0xFFFF, bps=0, sign=0xFFFF, rate=44100),
    # header cut short: skip/read past EOF return zeros -> rate 0
    "avr_short": b"2BIT" + bytes(6),
    # bad magic: probe 0, forced -f avr reads a zero header -> rate 0
    "avr_bad_magic": header(magic=b"XXXX", rate=0),
    # valid header, no payload
    "avr_hdr_only": header(chan=0xFFFF, bps=16, sign=0xFFFF, rate=44100),
}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", "avr"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        force = name in {"avr_bad_magic"}
        path = HERE / f"{name}.avr"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.avr.hex").write_text(hextext + "\n")
        ref = capture(path, force)
        (HERE / f"{name}.avr.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.avr: {len(data)} bytes, force={force}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
