# Argo oracle data

Port of `libavcodec/argo.c` from FFmpeg release/9.1.

The FATE suite only has `argo-asf/` audio samples (used by `adpcm_argo`); there
is **no ARGO video sample**. References were produced from hand-written BRP
containers - the real demuxer for `AV_CODEC_ID_ARGO` is `argo_brp`
(`libavformat/argo_brp.c`):

* file header: `BRPP`, stream count, byte rate (12 bytes)
* stream header: codec `BVID`, id, duration, byte rate, extradata size 16
* BVID extradata: frame count, width, height, depth
* blocks: `[stream id i32][start ms u32][size u32][payload]`, terminated by
  stream id `-1`

Two streams were built:

* `argo_pal8` - 32x16, depth 8 (PAL8): PAL8 chunk, MAD1 types 6/8/5/7/2,
  AVCF, ALCD, RLEF, RLED, unknown chunk, second PAL8 chunk, MAD1 type 6.
* `argo_bgr0` - 48x24, depth 24 (BGR0): MAD1 types 8/7/12, RLEF (ignored for
  non-PAL8), PAL8 chunk (clears the frame, emits no frame), unknown chunk.

Dimensions are multiples of 16 (and 12 for the BGR0 type-8 tiles) so that the
C frame linesize equals the packed stride used by the port; every frame's
visible area is fully written by the stream, so the reference is
deterministic.

Oracle decode with system FFmpeg 9.1:

    ffmpeg -f argo_brp -i <name>.brp -fps_mode passthrough -f rawvideo -pix_fmt <pal8|bgr0> ref

Files:

* `*_packets.hex` - all packet payloads concatenated.
* `*_sizes.txt` - packet sizes in bytes (space separated).
* `*_ref.hex` - decoded frames: PAL8 = plane + 1024-byte palette,
  BGR0 = 4 bytes per pixel.
