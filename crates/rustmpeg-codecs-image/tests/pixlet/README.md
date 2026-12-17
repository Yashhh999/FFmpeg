# Pixlet oracle fixtures

Source: FATE sample `pixlet/pixlet_rgb.mov` from
<https://fate-suite.ffmpeg.org/pixlet/pixlet_rgb.mov> (single frame,
13x9, Apple Pixlet in QuickTime, `yuv420p16le`, depth 15).

Provenance of each file:

| File | Origin |
| --- | --- |
| `pixlet_rgb.mov` | unmodified FATE sample |
| `pixlet_rgb.pkt` | the single video packet, extracted with `ffmpeg -i pixlet_rgb.mov -map 0:v -c copy -f data` (1487 bytes = the packet `pktsize` field) |
| `pixlet_rgb.yuv420p16le.raw` | `ffmpeg -i pixlet_rgb.mov -map 0:v -f rawvideo -pix_fmt yuv420p16le` (374 bytes, tightly packed 13x9 Y + 7x5 U + 7x5 V, little-endian 16-bit) |

Oracle used: system `ffmpeg` 9.1 (`ffmpeg version 9.1-full_build`), i.e. the
same release the decoder is ported from.

The FATE reference `tests/ref/fate/pixlet-rgb` for

```
framecrc -i $(TARGET_SAMPLES)/pixlet/pixlet_rgb.mov -an -pix_fmt yuv420p16le -vf scale
```

contains `0, 0, 0, 1, 374, 0x93f1ba6d` for the frame. The `framecrc` muxer
checksums with adler32 initialised to 0; the test verifies
`adler32(0, ref) == 0x93f1ba6d`, which ties the embedded reference raw output
to the official FATE checksum (it does not use adler32's usual initial value
of 1).

The sample carries no extradata for the Pixlet stream, and `pixlet.c` never
reads `AVCodecContext.extradata` anyway: every parameter (dimensions, wavelet
level count, depth, band scaling) lives in the packet header.

Reference command lines:

```
ffmpeg -i pixlet_rgb.mov -map 0:v -f rawvideo -pix_fmt yuv420p16le ref.raw
ffmpeg -i pixlet_rgb.mov -an -pix_fmt yuv420p16le -vf scale -f framecrc -
```
