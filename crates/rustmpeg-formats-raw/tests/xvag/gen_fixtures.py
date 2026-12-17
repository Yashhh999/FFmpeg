#!/usr/bin/env python3
"""Craft the XVAG fixtures used by tests/oracle_vag_family.rs.

No XVAG sample exists in the FATE suite or on samples.ffmpeg.org (searched
2026-12), so the files are built from the header logic of
libavformat/xvag.c. Run this from tests/xvag/ with ffprobe 9.1 on PATH to
(re)write the committed *.xvag.hex inputs and *.xvag.ffprobe.txt references:

    python gen_fixtures.py

Header layout (u32 words; endianness selected by the offset word):
  [0..4)   "XVAG"
  [4..8)   offset to the audio data
  [32..36) "fmat" (probe marker)
  [36..40) codec id (0x1c = PSX ADPCM)
  [40..44) channels
  [48..52) duration
  [60..64) sample rate
Payload starts at `offset`; packets are 16 * channels bytes, or 0x1000 bytes
when the data begins with the big-endian 0xFFFB MP3 marker.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

MP3_FRAME = b"\xff\xfb\x90\x64" + bytes(417 - 4)


def craft(offset=0x40, codec=0x1C, channels=2, duration=0x1234, rate=48000,
          payload=b"", be=False, fmat=b"fmat"):
    hdr = bytearray(0x40)
    hdr[0:4] = b"XVAG"
    hdr[32:36] = fmat
    fmt = ">" if be else "<"
    struct.pack_into(fmt + "I", hdr, 4, offset & 0xFFFFFFFF)
    struct.pack_into(fmt + "I", hdr, 36, codec & 0xFFFFFFFF)
    struct.pack_into(fmt + "I", hdr, 40, channels & 0xFFFFFFFF)
    struct.pack_into(fmt + "I", hdr, 48, duration & 0xFFFFFFFF)
    struct.pack_into(fmt + "I", hdr, 60, rate & 0xFFFFFFFF)
    out = bytearray(hdr)
    if len(out) < offset:
        out += bytes(offset - len(out))
    out += payload
    return bytes(out)


FIXTURES = {
    # name: (bytes, forced format or None)
    "xvag_le": (craft(payload=bytes(range(96))), None),
    "xvag_be": (craft(payload=bytes(range(96)), be=True), None),
    "xvag_ch512": (craft(channels=512, payload=b""), None),
    "xvag_ch513": (craft(channels=513), None),
    "xvag_ch0": (craft(channels=0), None),
    "xvag_rate0": (craft(rate=0), None),
    "xvag_codec_other": (craft(codec=0x1D), None),
    "xvag_mp3": (craft(payload=MP3_FRAME * 3), None),
    "xvag_offset0": (craft(offset=0, channels=1, payload=bytes(range(32))), None),
    "xvag_offset_past": (craft(offset=0x100), None),
    # offset 0x10000: stored LE, but 0x10000 > bswap(0x10000) = 0x100, so the
    # heuristic flips to big-endian and the header parse fails.
    "xvag_offset_swap": (craft(offset=0x10000), None),
    "xvag_partial": (craft(channels=1, payload=bytes(range(10))), None),
    "xvag_truncated": (b"XVAG", "xvag"),
}


def capture(path, forced):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets"]
    if forced:
        args += ["-f", forced]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, (data, forced) in FIXTURES.items():
        path = HERE / f"{name}.xvag"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.xvag.hex").write_text(hextext + "\n")
        ref = capture(path, forced)
        (HERE / f"{name}.xvag.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.xvag: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
