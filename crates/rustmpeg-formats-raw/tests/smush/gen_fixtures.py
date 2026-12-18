#!/usr/bin/env python3
"""Assemble the Smush fixtures used by tests/oracle_mvi_jv_smush.rs.

Smush has no muxer/encoder in FFmpeg 9.1, so every file is crafted from the
header logic of libavformat/smush.c. Run this from tests/smush/ with ffprobe
9.1 on PATH to (re)write the committed *.hex inputs and *.ffprobe.txt
references:

    python gen_fixtures.py

ANIM/AHDR (version 0):
  "ANIM", u32be movie size, "AHDR", u32be size,
  u16le subversion, u16le frame count, u16 pad, 256 * 3 palette bytes,
  [subversion > 1: u32le frame rate, u32le max FRME size, u32le sample rate],
  size padding, then FRME chunks.

SANM/SHDR (version 1):
  "SANM", u32be movie size, "SHDR", u32be size,
  u16le subversion, u32be frame count, u16 pad, u16le width, u16le height,
  u16 pad, size-14 bytes, then "FLHD", u32be size, chunk list
  (rb32 signature + rb32 size + payload; Wave payload starts with
  u32le sample rate and u32le channels), then Bl16/Wave/... packet chunks.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def be32(v):
    return struct.pack(">I", v & 0xFFFFFFFF)


def le16(v):
    return struct.pack("<H", v & 0xFFFF)


def le32(v):
    return struct.pack("<I", v & 0xFFFFFFFF)


def anim(subversion=0, nframes=2, fps=None, sample_rate=None, pad=2,
         packets=(), palette_seed=0):
    body = bytearray()
    body += le16(subversion)
    body += le16(nframes)
    body += b"\x00\x00"
    for i in range(256):
        body += bytes([(i + palette_seed) & 0xFF, (i * 3 + 1) & 0xFF,
                       (i * 7 + 2) & 0xFF])
    if subversion > 1:
        body += le32(0 if fps is None else fps)
        body += le32(1234)
        body += le32(0 if sample_rate is None else sample_rate)
    body += bytes(pad)
    out = bytearray(b"ANIM")
    out += be32(0)  # movie size (skipped)
    out += b"AHDR" + be32(len(body))
    out += body
    for p in packets:
        out += p
    return bytes(out)


def frme(payload):
    return b"FRME" + be32(len(payload)) + payload


def bl16(payload):
    return b"Bl16" + be32(len(payload)) + payload


def wave(payload):
    return b"Wave" + be32(len(payload)) + payload


def sanm(width=320, height=200, nframes=2, flhd_chunks=(), packets=(),
         sample_rate=22050, channels=2, shdr_size_pad=0, shdr_size_override=None):
    flhd = bytearray()
    for sig, payload in flhd_chunks:
        flhd += sig + be32(len(payload)) + payload
    shdr_body = bytearray()
    shdr_body += le16(1)          # subversion
    shdr_body += le32(nframes)
    shdr_body += b"\x00\x00"
    shdr_body += le16(width)
    shdr_body += le16(height)
    shdr_body += b"\x00\x00"
    shdr_body += bytes(shdr_size_pad)
    shdr_size = 14 + shdr_size_pad
    if shdr_size_override is not None:
        shdr_size = shdr_size_override
    out = bytearray(b"SANM")
    out += be32(0)
    out += b"SHDR" + be32(shdr_size)
    out += shdr_body
    out += b"FLHD" + be32(len(flhd))
    out += flhd
    for p in packets:
        out += p
    return bytes(out)


def wave_header_payload(rate=22050, channels=2, extra=b""):
    return le32(rate) + le32(channels) + extra


FIXTURES = {
    # ANIM version 0: palette extradata, two FRME video packets
    "smush_anim0": anim(packets=(frme(b"\x11" * 20), frme(b"\x22" * 30))),
    # ANIM subversion 2: frame rate / sample rate extension is parsed
    "smush_anim2": anim(subversion=2, nframes=1, fps=24, sample_rate=8000,
                        packets=(frme(b"\x33" * 12),)),
    # ANIM subversion 2 with out-of-range frame rate: falls back to 12
    "smush_anim_fps_bad": anim(subversion=2, nframes=1, fps=100,
                               packets=(frme(b"\x44" * 8),)),
    # SANM with audio: ANNO chunk, Wave header chunk, then video/audio packets
    "smush_sanm_av": sanm(
        flhd_chunks=((b"ANNO", b"hello"), (b"Wave", wave_header_payload())),
        packets=(
            bl16(b"\x55" * 16),
            wave(be32(0xFFFFFFFF) + be32(0) + be32(321) + b"\x00" * 4),
            b"JUNK" + be32(5) + b"junk!",
            bl16(b"\x66" * 8),
        ),
    ),
    # SANM without audio: FLHD only has a Bl16 chunk to skip
    "smush_sanm_noaudio": sanm(
        flhd_chunks=((b"Bl16", b"\x00" * 6),),
        packets=(bl16(b"\x77" * 10),),
    ),
    # SANM ignores FRME chunks (version 1) and continues with the next chunk
    # (kept out of the oracle table: ffprobe's stream-info probe consumes the
    # following packets and cannot seek back, so it lists none)
    # Bl16 packet shorter than the chunk size: av_get_packet keeps the bytes
    # and sets AV_PKT_FLAG_CORRUPT
    "smush_bl16_trunc": sanm(
        packets=(b"Bl16" + be32(10) + b"\x99" * 4,),
    ),
    # Wave packet at EOF: av_get_packet fails and read_packet maps it to
    # AVERROR_INVALIDDATA (the C check is `< 13` on the return value)
    "smush_wave_eof": sanm(
        flhd_chunks=((b"Wave", wave_header_payload()),),
        packets=(b"Wave" + be32(20),),
    ),
    # ANIM frame count 0 -> header error
    "smush_anim_nframes0": anim(nframes=0, packets=()),
    # SANM frame count 0 -> header error
    "smush_sanm_nframes0": sanm(nframes=0, packets=()),
    # SHDR size below 14 -> header error
    "smush_sanm_size_bad": sanm(shdr_size_override=10, packets=()),
    # Wave sample rate 0 -> header error
    "smush_sanm_rate0": sanm(
        flhd_chunks=((b"Wave", wave_header_payload(rate=0)),), packets=(),
    ),
    # Wave channels 0 -> header error
    "smush_sanm_ch0": sanm(
        flhd_chunks=((b"Wave", wave_header_payload(channels=0)),), packets=(),
    ),
    # unknown FLHD chunk -> header error
    "smush_sanm_bad_flhd": sanm(
        flhd_chunks=((b"XXXX", b"\x00" * 4),), packets=(),
    ),
    # Wave packet smaller than 13 bytes -> read_packet error
    "smush_wave_short": sanm(
        flhd_chunks=((b"Wave", wave_header_payload()),),
        packets=(wave(b"\x00" * 5),),
    ),
    # Wave packet claims 20 bytes but the file has only 5 -> av_get_packet
    # returns a short packet and read_packet reports invalid data
    "smush_wave_trunc": sanm(
        flhd_chunks=((b"Wave", wave_header_payload()),),
        packets=(b"Wave" + be32(20) + b"\x00" * 5,),
    ),
    # ANIM magic but no AHDR -> header error
    "smush_anim_no_ahdr": b"ANIM" + be32(0) + b"XXXX" + be32(0),
    # empty file -> header error
    "smush_empty": b"",
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.smush"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.smush.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.smush.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.smush: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
