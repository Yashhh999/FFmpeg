# ANSI oracle data

Port of `libavcodec/ansi.c` from FFmpeg release/9.1. Samples are the real
FATE inputs:

* `TRE-IOM5.ANS` - <https://fate-suite.ffmpeg.org/ansi/TRE-IOM5.ANS>
* `ansi256.ans` - <https://fate-suite.ffmpeg.org/ansi/ansi256.ans>

FATE commands (tests/fate/video.mak):

    fate-ansi:    framecrc -chars_per_frame 44100 -i ansi/TRE-IOM5.ANS -pix_fmt rgb24 -vf scale
    fate-ansi256: framecrc -chars_per_frame 44100 -i ansi/ansi256.ans  -pix_fmt rgb24 -vf scale

Oracle used here (system FFmpeg 9.1):

    ffmpeg -chars_per_frame 44100 -i <sample> -map 0:v -c copy -f data <name>_packets.hex.bin
    ffmpeg -chars_per_frame 44100 -i <sample> -map 0:v -fps_mode passthrough \
           -f rawvideo -pix_fmt pal8 <name>_ref.pal8

The TTY demuxer strips SAUCE/EFI metadata and emits packets of
`chars_per_frame / 25` = 1764 bytes (25 fps default), hence the fixed split in
the test. Each raw PAL8 frame is 640x400 plane bytes followed by the
1024-byte palette.

Files:

* `*_packets.hex` - all TTY packets, concatenated (split at 1764 bytes).
* `*_md5.txt` - MD5 of every raw PAL8 frame (plane + palette), one per line.
  This pins every decoded frame exactly.
* `*_ref_prefix.rle.hex` - full frame bytes for the first two frames,
  run-length encoded as `(count-1, value)` byte pairs.
