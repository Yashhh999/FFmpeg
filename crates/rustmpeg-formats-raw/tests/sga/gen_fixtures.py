#!/usr/bin/env python3
"""Craft the Digital Pictures SGA fixtures used by tests/oracle_iss_sga_sup.rs.

SGA has no muxer in FFmpeg 9.1, so files follow the sector/packet layout of
libavformat/sga.c: packets of the form

    video: [type][stream][u16be payload_size][payload_size bytes]
           (type in C1 C6 C7 C8 C9 CB CD E7; bytes 9/10/11 = palettes,
            tiles_w, tiles_h for the probe)
    audio: [type][stream][u16be payload_size][4 bytes][u16be clock]
           [01][00][payload_size - 8 data bytes]
           (type in A1 A2 A3 AA; sample rate = clock * 12500000 / 786432)

read in 2048-byte chunks. `pad()` fills each sector with zeros, which the
demuxer drains one byte at a time after the last packet of a chunk.

Run this from tests/sga/ with ffprobe 9.1 on PATH.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def audio_pkt(payload, clock=44100, stream=0, seed=0):
    assert payload >= 8
    data = bytes(((seed + i) * 11 + 3) & 0xFF for i in range(max(payload - 8, 0)))
    return (bytes([0xAA, stream]) + struct.pack(">H", payload)
            + b"\x00\x00\x00\x00" + struct.pack(">H", clock) + b"\x01\x00" + data)


def video_pkt(payload, ptype=0xC1, nb_pals=2, tw=10, th=5, seed=0):
    assert payload >= 8
    body = bytes(((seed + i) * 7 + 1) & 0xFF for i in range(payload))
    # sga_probe reads these at packet offsets 9/10/11 (body offsets 5/6/7).
    if payload >= 8:
        body = body[:5] + bytes([nb_pals, tw, th]) + body[8:]
    return bytes([ptype, 0]) + struct.pack(">H", payload) + body


def pad(b, n=2048):
    return b + bytes(n - len(b) % n if len(b) % n else 0)


FIXTURES = {
    # Audio then video in one sector: two packets, the video packet's pos is
    # the read position (2048) because the whole sector was consumed first.
    "sga_av": pad(audio_pkt(100, seed=1) + video_pkt(200, seed=2)),
    # Video first: read_header only finds the audio at sector 1, so the video
    # time base uses the audio-derived frame rate; the audio packet itself is
    # never returned (the leftover sector bytes are drained first).
    "sga_video_audio": pad(video_pkt(200, seed=3)) + pad(audio_pkt(100, seed=4)),
    # Four contiguous packets: two audio rates, an E7 video packet, audio.
    "sga_multi": pad(audio_pkt(64, seed=5) + audio_pkt(9, clock=22050, seed=6)
                    + video_pkt(13, ptype=0xE7, seed=7) + audio_pkt(300, seed=8)),
    # payload_size <= 8 is invalid for both packet kinds.
    "sga_bad_video": pad(video_pkt(8, seed=9)),
    "sga_bad_audio": pad(audio_pkt(8, seed=10)),
    # A zero padding sector before the first packet (probe score 0).
    "sga_zero_pad": bytes(2048) + pad(audio_pkt(40, seed=11)),
    # Shorter than one sector: read_header still parses the audio rate.
    "sga_short": audio_pkt(100, seed=12),
    # Non-integral Sega CD PCM clock -> rounded sample rate.
    "sga_rate": pad(audio_pkt(77, clock=32768, seed=13)),
    # clock 0: avpriv_set_pts_info rejects 1/0, the stream keeps 0/1.
    "sga_clock0": pad(audio_pkt(40, clock=0, seed=14)),
    # A real 16-bit sector header in front of the packet (sector_headers=1):
    # the two header bytes are dropped and the packet has no key flag.
    "sga_sector_hdr": pad(b"\x00\x01" + audio_pkt(100, seed=15))[:2048],
    # Video only: the default 15/1 frame rate branch, key flag from bit 15.
    "sga_video_only": pad(video_pkt(200, seed=16)),
    "sga_empty": b"",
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
    (HERE / (name + ".sga.hex")).write_text('\n'.join(lines) + ('\n' if lines else ''),
                                          newline='\n')


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.sga"
        path.write_bytes(data)
        write_hex(name, data)
        ref = capture(path)
        (HERE / f"{name}.sga.ffprobe.txt").write_text(ref, newline='\n')
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.sga: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
