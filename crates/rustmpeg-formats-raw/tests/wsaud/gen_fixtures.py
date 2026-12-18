#!/usr/bin/env python3
"""Assemble the Westwood AUD fixtures used by tests/oracle_xmd_dfa_wsaud.rs.

Two kinds of fixtures:

* real files written by the FFmpeg 9.1 `wsaud` muxer + `adpcm_ima_ws`
  encoder (`wsaud_gen_*`); they are also the byte-exact muxer references,
* crafted files from the header logic of libavformat/westwood_aud.c for the
  paths the muxer cannot produce (SND1, bad signature, truncation, ...).

Run this from tests/wsaud/ with ffmpeg/ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
SIG = 0xDEAF


def header(rate=22050, dsize=0, usize=0, flags=0, codec=99):
    return struct.pack("<HII", rate & 0xFFFF, dsize & 0xFFFFFFFF,
                       usize & 0xFFFFFFFF) + bytes([flags & 0xFF, codec & 0xFF])


def chunk(payload, out_size=None, sig=SIG, size=None):
    sz = len(payload) if size is None else size
    out = sz * 4 if out_size is None else out_size
    return struct.pack("<HHI", sz & 0xFFFF, out & 0xFFFF, sig) + payload


def blob(n, seed=0x5A):
    return bytes((seed + 3 * i) & 0xFF for i in range(n))


def gen_real():
    """Encoder output: mono 22.05 kHz and stereo 44.1 kHz IMA ADPCM."""
    cases = {
        "wsaud_gen_mono": ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=22050:duration=0.2"],
        "wsaud_gen_stereo": ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=0.2",
                             "-ac", "2"],
    }
    out = {}
    for name, args in cases.items():
        path = HERE / f"{name}.aud"
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *args,
               "-c:a", "adpcm_ima_ws", "-f", "wsaud", str(path), "-y"]
        subprocess.run(cmd, check=True)
        out[name] = path.read_bytes()
    return out


def main():
    fixtures = gen_real()
    fixtures.update({
        "wsaud_snd1_mono": header(rate=22050, flags=0, codec=1)
                            + chunk(blob(64), out_size=256) + chunk(blob(16), out_size=64),
        "wsaud_snd1_stereo": header(rate=22050, flags=1, codec=1) + chunk(blob(32)),
        "wsaud_codec_unknown": header(rate=22050, codec=2) + chunk(blob(32)),
        "wsaud_hdr_trunc": header()[:5],
        "wsaud_pre_trunc": header() + b"\x01\x02\x03",
        "wsaud_bad_sig": header() + chunk(blob(16), sig=0x1234),
        "wsaud_chunk_short": header() + chunk(blob(10), size=100),
        "wsaud_rate0": header(rate=0) + chunk(blob(21)),
        # Odd-size chunks: duration = size * 2 / channels.
        "wsaud_odd_mono": header(rate=8000) + chunk(blob(5)) + chunk(blob(7)),
        "wsaud_odd_stereo": header(rate=8000, flags=1) + chunk(blob(5)) + chunk(blob(9)),
        "wsaud_empty_chunk": header() + chunk(b"") + chunk(blob(4)),
        "wsaud_flags_reserved": header(flags=0xFC) + chunk(blob(8)),
        "wsaud_hdr_only": header(),
    })

    for name, data in fixtures.items():
        path = HERE / f"{name}.aud"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.aud.hex").write_text(hextext + "\n")
        args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
                "-show_packets", "-f", "wsaud", path.name]
        r = subprocess.run(args, cwd=HERE, capture_output=True)
        text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
            text += "[stderr]\n" + err
        text += f"[rc={r.returncode}]\n"
        (HERE / f"{name}.aud.ffprobe.txt").write_text(text, newline="\n")
        rc = text.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.aud: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
