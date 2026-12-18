#!/usr/bin/env python3
"""Capture byte-identical references for the OMA muxer test.

For each case an OMA input is crafted from the header logic of
libavformat/omadec.c + omaenc.c (FFmpeg 9.1), then remuxed with the system
ffmpeg 9.1 OMA demuxer/muxer:

    ffmpeg -f oma -i in.oma -c copy -fflags +bitexact -flags +bitexact \
           -map_metadata -1 -f oma out.oma

`-bitexact` keeps the output free of the "Lavf" encoder ID3 frame, exactly the
empty ID3v2.3 tag (10-byte header, size 10, 10 padding bytes) the Rust muxer
writes when there is no metadata.

Outputs, per case:
    <name>.oma.hex   reference muxer output
    <name>.pkt.hex   packet payloads fed to the muxer

Run this from tests/oma_mux/ with ffmpeg/ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
SRATE_TAB = [320, 441, 480, 882, 960, 0, 0, 0]


def payload(n, seed=0x40):
    return bytes((seed + i) & 0xFF for i in range(n))


def oma_input(codec_id, srate_idx, ch_or_js, block_align, payload_len):
    id3 = b"ea3" + bytes([3, 0, 0]) + bytes([0, 0, 0, 10]) + bytes(10)
    if codec_id == 0:
        params = (0 << 24) | (ch_or_js << 17) | (srate_idx << 13) | (block_align // 8)
    else:
        params = (1 << 24) | (srate_idx << 13) | (ch_or_js << 10) | (block_align // 8 - 1)
    ea3 = bytearray(
        b"EA3\x00" + bytes([96 >> 7, 96 & 0x7F]) + struct.pack("<H", 0xFFFF) + bytes(24)
    )
    ea3 += struct.pack(">I", params)
    ea3 += bytes(96 - 36)
    return id3 + bytes(ea3) + payload(payload_len)


CASES = {
    # ATRAC3, joint stereo off, three 192-byte packets.
    "oma_a3_js0": dict(codec_id=0, srate_idx=1, ch_or_js=0, block=192, payload_len=3 * 192),
    # ATRAC3, joint stereo on, last packet short.
    "oma_a3_js1": dict(codec_id=0, srate_idx=1, ch_or_js=1, block=192, payload_len=192 + 50),
    # ATRAC3+ stereo, two packets.
    "oma_a3p_st": dict(codec_id=1, srate_idx=1, ch_or_js=2, block=192, payload_len=2 * 192),
    # ATRAC3+ mono at 48 kHz, last packet short.
    "oma_a3p_mono": dict(codec_id=1, srate_idx=2, ch_or_js=1, block=64, payload_len=64 + 7),
}


def main():
    for name, c in CASES.items():
        src = HERE / f"{name}.in.oma"
        dst = HERE / f"{name}.out.oma"
        src.write_bytes(
            oma_input(c["codec_id"], c["srate_idx"], c["ch_or_js"], c["block"], c["payload_len"])
        )
        r = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "oma", "-i", src.name,
                "-c", "copy",
                "-fflags", "+bitexact", "-flags", "+bitexact",
                "-map_metadata", "-1",
                "-f", "oma", "-y", dst.name,
            ],
            cwd=HERE,
            capture_output=True,
        )
        if r.returncode != 0:
            sys.stderr.write(r.stderr.decode("utf-8", "replace"))
            return r.returncode
        out = dst.read_bytes()
        # 20-byte empty ID3v2.3 tag + 96-byte EA3 header + raw packets.
        assert out[:10] == b"ea3\x03\x00\x00\x00\x00\x00\x0a", out[:10]
        assert out[10:20] == bytes(10), out[10:20]
        assert out[20:24] == b"EA3\x00", out[20:24]
        assert out[20 + 96:] == payload(c["payload_len"]), "payload mismatch"
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in out[i:i + 32]) for i in range(0, len(out), 32)
        )
        (HERE / f"{name}.oma.hex").write_text(hextext + "\n")
        pkt = payload(c["payload_len"])
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in pkt[i:i + 32]) for i in range(0, len(pkt), 32)
        )
        (HERE / f"{name}.pkt.hex").write_text(hextext + "\n")
        print(f"{name}: input {src.stat().st_size} -> output {len(out)} bytes, block {c['block']}")
        src.unlink()
        dst.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
