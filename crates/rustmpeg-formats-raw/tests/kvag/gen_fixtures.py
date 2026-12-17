#!/usr/bin/env python3
"""Assemble the KVAG fixtures used by tests/oracle_vag_family.rs.

Real samples (FATE suite, https://fate-suite.ffmpeg.org/kvag/):
  mull1_cut.vag    mono   ADPCM_IMA_SSI, used by fate-adpcm-ima-ssi-mono
  credits_cut.vag  stereo ADPCM_IMA_SSI, used by fate-adpcm-ima-ssi-stereo

The remaining files are crafted from the header logic of
libavformat/kvag.c. Run this from tests/kvag/ with ffprobe 9.1 on PATH to
(re)write the committed *.vag.hex inputs and *.vag.ffprobe.txt references:

    python gen_fixtures.py

Header layout (little-endian):
  [0..4)   "KVAG"
  [4..8)   data size
  [8..12)  sample rate
  [12..14) stereo flag (any nonzero value = 2 channels)
Packets are 4096-byte reads of the payload that follows.
"""
import pathlib
import struct
import subprocess
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
FATE_KVAG = "https://fate-suite.ffmpeg.org/kvag/"


def craft(rate=22050, stereo=0, data_size=100, payload=None, magic=b"KVAG"):
    out = bytearray()
    out += magic
    out += struct.pack("<I", data_size & 0xFFFFFFFF)
    out += struct.pack("<I", rate & 0xFFFFFFFF)
    out += struct.pack("<H", stereo & 0xFFFF)
    if payload is None:
        payload = bytes(range(100))
    out += payload
    return bytes(out)


def real(name):
    """Fetch a FATE sample once (kept next to this script while generating)."""
    path = HERE / name
    if not path.exists():
        print(f"downloading {FATE_KVAG + name}")
        urllib.request.urlretrieve(FATE_KVAG + name, path)
    return path.read_bytes()


FIXTURES = {
    # name: (bytes, forced format or None)
    "real_kvag_mull1": (real("mull1_cut.vag"), None),
    "real_kvag_credits": (real("credits_cut.vag"), None),
    "kvag_mono": (craft(payload=bytes(range(100))), None),
    "kvag_stereo": (craft(rate=44100, stereo=1, data_size=101,
                          payload=bytes(range(101))), None),
    "kvag_stereo_nonone": (craft(rate=32000, stereo=0x0200, data_size=10,
                                payload=bytes(range(10))), None),
    "kvag_multi": (craft(data_size=10000, payload=bytes(range(250)) * 40), None),
    "kvag_rate0": (craft(rate=0), None),
    "kvag_rate_neg": (craft(rate=0x80000000), None),
    "kvag_trunc": (b"KVAG" + bytes(6), None),
    "kvag_empty": (craft(data_size=100, payload=b""), None),
    "kvag_wrap": (craft(data_size=0xFFFFFFFF, payload=b""), None),
    # Bad magic: the KVAG probe is 0 and ".vag" is the *VAG* demuxer's
    # extension, so ffprobe needs -f kvag to reach this demuxer at all.
    "kvag_bad_magic": (craft(magic=b"KVAX"), "kvag"),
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
        path = HERE / f"{name}.vag"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.vag.hex").write_text(hextext + "\n")
        ref = capture(path, forced)
        (HERE / f"{name}.vag.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.vag: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
