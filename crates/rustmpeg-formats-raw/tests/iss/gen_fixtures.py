#!/usr/bin/env python3
"""Craft the Funcom ISS fixtures used by tests/oracle_iss_sga_sup.rs.

ISS has no muxer in FFmpeg 9.1, so files follow the header logic of
libavformat/iss.c:

    IMA_ADPCM_Sound <packet_size> <file_id> <out_size> <stereo>
        <unknown1> <rate_divisor> <unknown2> <version> <size>

followed by raw IMA ADPCM packets of packet_size bytes. Tokens are
space-separated; sscanf("%d") parses each numeric field.

Run this from tests/iss/ with ffprobe 9.1 on PATH.
"""
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def payload(n, seed=0):
    return bytes(((seed + i) * 13 + 7) & 0xFF for i in range(n))


def hdr(packet_size, file_id=0, out_size=0, stereo=0, unk1=0, rate_div=1,
        unk2=0, version=0, size=0):
    return (f"IMA_ADPCM_Sound {packet_size} {file_id} {out_size} {stereo} "
            f"{unk1} {rate_div} {unk2} {version} {size} ").encode()


FIXTURES = {
    # Two full mono packets: pts = byte offset / (channels * 2).
    "iss_mono": hdr(512) + payload(1024, 1),
    # Stereo: pts divides by 4 instead.
    "iss_stereo": hdr(256, stereo=1) + payload(512, 2),
    # rate_divisor 1000 -> sample_rate 44.
    "iss_rate1000": hdr(64, rate_div=1000) + payload(128, 3),
    # rate_divisor 0 keeps the 44100 default.
    "iss_rate0": hdr(64, rate_div=0) + payload(128, 4),
    # 44100 / 100000 == 0: time base stays 0/1 (avpriv_set_pts_info rejects it).
    "iss_rate_big": hdr(64, rate_div=100000) + payload(64, 5),
    # A short first packet (av_get_packet != packet_size -> INVALIDDATA).
    "iss_short": hdr(512) + payload(300, 6),
    # One full packet then a short tail.
    "iss_tail": hdr(512) + payload(512 + 100, 7),
    # packet_size <= 0 fails in read_header.
    "iss_bad_size": hdr(0) + payload(64),
    # Non-numeric packet size token.
    "iss_bad_token": b"IMA_ADPCM_Sound xyz 0 0 0 0 1 0 0 0 " + payload(64),
    # Non-numeric stereo token.
    "iss_bad_stereo": b"IMA_ADPCM_Sound 64 0 0 zz 0 1 0 0 0 " + payload(64),
    # Non-numeric rate divisor token.
    "iss_bad_rate": b"IMA_ADPCM_Sound 64 0 0 0 0 zz 0 0 0 " + payload(64),
    # Header only: the first read_packet hits EOF.
    "iss_hdr_only": hdr(128),
    # No trailing space after the last token: get_token eats payload bytes
    # looking for the token terminator, so sample_start_pos lands inside it.
    "iss_no_space": b"IMA_ADPCM_Sound 64 0 0 0 0 1 0 0 0" + payload(64),
}


def capture(path):
    # No -f: the probe runs and its score is recorded in the [FORMAT]
    # section (av_probe_input_format reports 1 for the extension fallback).
    args = ["ffprobe", "-hide_banner", "-show_format",
            "-show_streams", "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    (HERE / (name + ".iss.hex")).write_text('\n'.join(lines) + ('\n' if lines else ''),
                                           newline='\n')


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.iss"
        path.write_bytes(data)
        write_hex(name, data)
        ref = capture(path)
        (HERE / f"{name}.iss.ffprobe.txt").write_text(ref, newline='\n')
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.iss: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
