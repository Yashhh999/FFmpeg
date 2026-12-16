# ARBC oracle data

Port of `libavcodec/arbc.c` from FFmpeg release/9.1.

**No ARBC sample exists in the FATE suite** (there is no `arbc/` directory in
<https://fate-suite.ffmpeg.org/> and no ARBC test in `tests/fate`). The
reference was therefore produced from a hand-written stream:

1. Six ARBC packets were composed to exercise every code path: all five tile
   resolutions (1024/256/64/16/4), multiple segments per packet, tiles
   outside the frame, mask bits whose rows are past the bottom (C's
   `FFMIN` produces negative overwrite counts), a tile-count rejection, a
   `nb_segments == 0` packet (no frame), and P-frame updates on top of the
   previous frame. The first packet covers the whole 64x48 frame because C
   leaves a fresh frame buffer uninitialized.
2. The packets were muxed into a minimal AVI (`vids`/`ARBC`,
   BITMAPINFOHEADER compression `ARBC`, 64x48, 24 bpp).
3. Oracle decode with system FFmpeg 9.1:

       ffmpeg -i arbc.avi -fps_mode passthrough -f rawvideo -pix_fmt rgb24 ref.rgb

Files:

* `arbc_packets.hex` - the six packets concatenated.
* `arbc_sizes.txt` - packet sizes in bytes (space separated).
* `arbc_ref.hex` - the five decoded RGB24 frames, 64x48x3 bytes each.
