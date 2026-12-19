#!/usr/bin/env python3
"""Craft the DSICIN fixtures used by tests/oracle_dsicin.rs.

DSICIN has no muxer in FFmpeg 9.1, so files are built from the header logic of
libavformat/dsicin.c:

  file header (20 bytes, LE):
    0 u32 0x55AA0000, 4 u32 video_frame_size, 8 u16 width, 10 u16 height,
    12 u32 audio_frequency (22050), 16 u8 audio_bits (16), 17 u8 stereo (0),
    18 u16 audio_frame_size
  frame header (16 bytes):
    u8 video_type, u8 audio_type, u16 pal_colors_count,
    u32 video_size, u32 audio_size, u32 0xAA55AA55
  then (palette_type + 3) * pal_colors_count + video_size bytes of video data
  and audio_size bytes of audio data.

Run this from tests/dsicin/ (ffprobe 9.1 on PATH).
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def file_header(width=320, height=200, freq=22050, bits=16, stereo=0,
                video_frame_size=0, audio_frame_size=0):
    return struct.pack('<IIHHIBBH', 0x55AA0000, video_frame_size, width,
                       height, freq, bits, stereo, audio_frame_size)


def frame(video_type=1, audio_type=2, pal=0, video=b'', audio=b'',
          marker=0xAA55AA55, video_size=None, audio_size=None):
    vs = len(video) if video_size is None else video_size
    aus = len(audio) if audio_size is None else audio_size
    hdr = struct.pack('<BBHII', video_type, audio_type, pal & 0xFFFF, vs, aus)
    return hdr + struct.pack('<I', marker) + video + audio


def payload(n, seed=0):
    return bytes(((seed + i) * 37 + 11) & 0xFF for i in range(n))


FIXTURES = {
    # one video + one audio packet
    "dsicin_basic": file_header()
                    + frame(video=payload(10, 1), audio=payload(6, 2)),
    # negative palette count: palette_type 1, count 2, 4*2 palette bytes
    "dsicin_palette": file_header()
                      + frame(pal=0xFFFE, video=payload(12, 3), audio=b''),
    # two frames, second one without audio
    "dsicin_multi": file_header()
                    + frame(video=payload(8, 4), audio=payload(5, 5))
                    + frame(video=payload(9, 6), audio=b''),
    # declared video size larger than the payload: packet is shrunk
    "dsicin_video_short": file_header()
                          + frame(video=payload(4, 7), audio=b'', video_size=100),
    # declared audio size larger than the payload: av_get_packet is partial
    "dsicin_audio_short": file_header()
                          + frame(video=payload(6, 8), audio=b'\x01\x02\x03',
                                  audio_size=10),
    # declared audio size with no audio payload: av_get_packet hits EOF
    "dsicin_audio_missing": file_header()
                             + frame(video=payload(4, 13), audio=b'',
                                     audio_size=5),
    # bad frame marker
    "dsicin_bad_marker": file_header()
                         + frame(video=payload(4, 9), marker=0x12345678),
    # bad file header: sample rate is rejected by read_header
    "dsicin_bad_rate": file_header(freq=11025)
                       + frame(video=payload(4, 10)),
    # bad file header: bits
    "dsicin_bad_bits": file_header(bits=8) + frame(video=payload(4, 11)),
    # bad file header: stereo
    "dsicin_stereo": file_header(stereo=1) + frame(video=payload(4, 12)),
    # truncated file header
    "dsicin_short": b'\x00\x00\xAA\x55',
    # empty
    "dsicin_empty": b'',
}


def capture(path, extra=()):
    args = ["ffprobe", "-hide_banner", *extra, "-show_format", "-show_streams",
            "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    (HERE / (name + '.cin.hex')).write_text('\n'.join(lines) + ('\n' if lines else ''),
                                           newline='\n')


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.cin"
        path.write_bytes(data)
        write_hex(name, data)
        ref = capture(path, extra=("-f", "dsicin"))
        (HERE / f"{name}.cin.ffprobe.txt").write_text(ref, newline='\n')
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.cin: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
