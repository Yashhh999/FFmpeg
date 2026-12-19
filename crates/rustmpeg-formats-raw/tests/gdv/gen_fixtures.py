#!/usr/bin/env python3
"""Craft the GDV fixtures used by tests/oracle_apm_vpk_gdv.rs.

There is no GDV muxer in FFmpeg 9.1, so the files are built from the header
logic of libavformat/gdv.c. Run from this directory with ffprobe 9.1 on PATH:

    python gen_fixtures.py

Header: u32le 0x29111994, u16le size_id, u16le frames, u16le fps,
u16le sound flags, [u16le sample rate | 2 skipped bytes], u16le video depth,
4 skipped bytes, u16le width, u16le height, [768 palette bytes].
Packets alternate audio (stream 1) / video (stream 0); a video chunk is
u16le 0x1305, u16le size, then size+4 payload bytes.
"""
import pathlib
import struct
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent


def le16(v):
    return struct.pack('<H', v & 0xFFFF)


def le32(v):
    return struct.pack('<I', v & 0xFFFFFFFF)


def payload(n, seed=0):
    return bytes(((seed + i) * 53 + 7) & 0xFF for i in range(n))


def gdv(size_id=0, nb_frames=2, fps=12, snd_flags=0, sample_rate=11025,
        vid_depth=0, width=320, height=200, body=b''):
    b = bytearray()
    b += le32(0x29111994)
    b += le16(size_id)
    b += le16(nb_frames)
    b += le16(fps)
    b += le16(snd_flags)
    if snd_flags & 1:
        b += le16(sample_rate)
    else:
        b += le16(0)
    b += le16(vid_depth)
    b += le32(0)
    b += le16(width)
    b += le16(height)
    if vid_depth & 1:
        b += bytes((i * 7) & 0xFF for i in range(768))
    b += body
    return bytes(b)


def video_chunk(data):
    return le16(0x1305) + le16(len(data) - 4) + data


V1 = video_chunk(bytes(range(20)))
V2 = video_chunk(bytes(range(20, 40)))
# sample_rate/fps = 1200/12 = 100 bytes per audio packet
A1 = payload(100, 21)
A2 = payload(100, 22)

CASES = {
    'gdv_video_only': gdv(vid_depth=0, body=V1 + V2),
    'gdv_audio_video': gdv(snd_flags=1, sample_rate=1200, fps=12,
                          body=A1 + V1 + A2 + V2),
    'gdv_8bit_pal': gdv(vid_depth=1, body=V1),
    'gdv_fixed_size': gdv(size_id=2, width=0, height=0, body=V1),
    # Unknown id: the upstream lookup loop stops one entry early, so the
    # last table entry (320x240) wins.
    'gdv_fixed_unknown': gdv(size_id=99, width=0, height=0, body=V1),
    'gdv_s16_audio': gdv(snd_flags=1 | 4, sample_rate=1200, fps=12,
                        body=payload(200, 31) + V1),
    'gdv_dpcm_audio': gdv(snd_flags=1 | 8, sample_rate=1200, fps=12,
                         body=payload(50, 32) + V1),
    'gdv_chunk_short': gdv(body=le16(0x1305) + le16(40) + b'abcd'),
    'gdv_fps0': gdv(fps=0, body=V1),
    'gdv_bad_chunk': gdv(body=le16(0x1306) + le16(4) + b'abcd'),
    'gdv_empty': b'',
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-f", "gdv", path.name]
    r = subprocess.run(args, cwd=path.parent, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="gdv_fix_"))
    for name, data in CASES.items():
        binpath = tmp / f"{name}.gdv"
        binpath.write_bytes(data)
        text = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.gdv.hex").write_text(text + ("\n" if text else ""),
                                             newline="\n")
        ref = capture(binpath)
        (HERE / f"{name}.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.gdv: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
