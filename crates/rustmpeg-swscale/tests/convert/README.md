# Oracle fixtures for `oracle_swscale.rs`

Every fixture is a pair of raw frames plus a manifest line:

```
name src_fmt dst_fmt src_w src_h dst_w dst_h flags src_bytes ref_bytes
```

* `NAME.src` - raw input frame (rawvideo layout, tight linesizes).
* `NAME.ref` - raw output of the system FFmpeg 9.1 oracle.
* `flags` - the `SWS_*` scaler bits passed to the converter (1 = fast
  bilinear, 2 = bilinear, 4 = bicubic; the default).

## Generation

Sources come from `testsrc2` and are converted to the source pixel format
with FFmpeg (for odd sizes the source is `testsrc2=size=64x48,scale=WxH`
because `testsrc2` itself rounds odd sizes down):

```sh
ffmpeg -f lavfi -i testsrc2=size=64x48 -frames:v 1 -pix_fmt SRC -f rawvideo NAME.src
```

The reference is produced with the pure C swscale (`-cpuflags 0`), exactly
the code path this crate ports:

```sh
# same-size format conversion
ffmpeg -cpuflags 0 -f rawvideo -pix_fmt SRC -s WxH -i NAME.src \
       -vf format=DST -pix_fmt DST -f rawvideo NAME.ref

# scaled conversion
ffmpeg -cpuflags 0 -f rawvideo -pix_fmt SRC -s WxH -i NAME.src \
       -vf scale=DWxDH:flags=bicubic,format=DST -pix_fmt DST -f rawvideo NAME.ref
```

## Matrix

| fixture | path exercised |
| --- | --- |
| `yuv420p_to_rgb24/bgr24/rgba/bgra` | direct `yuv2rgb_c_24_*` / `yuv2rgb_c_32` (420) |
| `yuv422p_to_rgb24/bgr24` | direct converters (422) |
| `yuv420p_to_yuv420p`, `rgb24_to_rgb24` | unstrided same-format copy |
| `rgb24_to_bgr24` | `rgbToRgbWrapper`-class packed swap |
| `yuv420p_to_gray8`, `gray8_to_yuv420p` | planar copy + range conversion |
| `bgr24_to_yuv420p` | `ff_rgb24toyv12_c` |
| `yuv444p_to_rgb24/rgba` | full-chroma `yuv2packed*_full_*` |
| `gray8_to_rgb24` | gray chroma-ones path |
| `gray16le_to_rgb24` | 16-bit input hscale (`hScale16To15_c`) |
| `yuv420p_to_rgb24_{37x23,80x60,up_37x23_80x60}_bilinear` | hscale/vscale kernels + fast bilinear filters |
| `rgb24_to_yuv420p`, `rgb24_to_yuv420p_80x60_bicubic` | RGB -> YUV input conversion (8-bit and scaled) |
| `rgba_to_yuv420p` | 32-bit RGB -> YUV input conversion |
| `yuv420p_to_rgb24_{37x23,80x60,65x49}_bicubic` | multi-tap vertical bicubic (incl. full-chroma odd width) |
| `yuv420p_to_yuv420p_{37x23,80x60}_bicubic` | planar out, multi-tap vertical |
| `yuva420p_to_yuv420p` | alpha source, alpha destination absent |
| `gray16le_to_gray16le_80x60_bicubic`, `yuv420p16le_to_yuv420p16le_80x60_bicubic` | 16-bit planar output (2 bytes/sample rows) |
| `yuv420p16le_to_gray16le` | 16-bit range conversion (`*Range*16_c`) |
| `yuyv422_to_rgb24`, `uyvy422_to_rgb24`, `nv12_to_rgb24` | packed YUV / semi-planar input |
| `yuyv422_to_rgb24_80x60_bicubic`, `nv12_to_rgb24_37x23_bicubic` | packed YUV input, scaled |
| `yuyv422_to_rgb24_80x60_fastbilin` | packed YUV input, `SWS_FAST_BILINEAR` |
| `yuva420p_to_rgba/bgra` | direct `yuva2rgba_c` alpha converter |
| `yuva420p_to_rgba_80x60_bicubic`, `yuva420p_to_rgba_65x49_bicubic` | alpha plane through the general graph (X and full-chroma paths) |
| `yuva420p16le_to_rgba` | 16-bit alpha source |
| `gray16be_to_rgb24`, `yuv420p16be_to_rgb24`, `yuv422p16be_to_rgb24` | big-endian planar sources |
| `yuv420p10le_to_rgb24` | 10-bit planar source |
| `nv12_to_yuv420p`, `nv21_to_yuv420p` | `nv12ToPlanarWrapper` (semi-planar -> planar, both chroma orders) |
| `yuv420p_to_nv12`, `yuv420p_to_nv21`, `yuva420p_to_nv12` | `planarToNv12Wrapper` (alpha dropped) |
| `yuyv422_to_yuv420p`, `uyvy422_to_yuv420p` | `yuyv/uyvyToYuv420Wrapper` (chroma rows averaged vertically) |
| `yuyv422_to_yuva420p` | `yuyvToYuv420Wrapper` + alpha plane filled with 255 |
| `yuyv422_to_yuv422p`, `uyvy422_to_yuv422p` | `yuyv/uyvyToYuv422Wrapper` |
| `yuv422p_to_yuyv422`, `yuv422p_to_uyvy422` | `yuv422pToYuy2/UyvyWrapper` |
| `yuv420p_to_yuyv422_fastbilin`, `yuv420p_to_uyvy422_fastbilin` | `planarToYuy2/UyvyWrapper` (LQ path, `SWS_FAST_BILINEAR`) |
| `yuv420p16le/16be_to_yuv420p`, `yuv420p10le_to_yuv420p` | `planarCopyWrapper` dithered bit-depth reduction |
| `yuv420p_to_yuv420p16le/10le`, `yuv420p10le_to_yuv420p16le`, `gray8_to_gray16le` | `planarCopyWrapper` bit-depth increase |
| `gray16le_to_gray8` | `planarCopyWrapper` reduction with full-range luma (no shift-only path) |
| `rgb48le/be_to_yuv420p`, `bgr48le_to_yuv420p`, `rgba64le_to_yuv420p`, `rgb48le_to_yuv444p` | 16-bit packed RGB input (`rgb48ToY/UV*`, `rgb64ToY/UV*`) |

## Limits

* Packed YUV / NV12 outputs are only exact through the unscaled wrappers above:
  yuv420p -> yuyv422/uyvy422 needs `SWS_FAST_BILINEAR`/`SWS_POINT` (LQ path);
  with other scalers the general graph has no packed-YUV writer.
* Same-size conversions routed by upstream through unscaled wrappers this
  crate does not implement still fall back to the general graph: NV24/NV42,
  P010/P016, paletted formats, Bayer, planar 16-bit RGB, and `rgbToRgbWrapper`
  byte-RGB shuffles.
* 16-bit packed RGB is accepted as an input for YUV/planar destinations
  (`rgb48*`, `bgr48*`, `rgba64*`, `bgra64*`); packed RGB alpha input to an
  alpha destination is not ported and is rejected at context init.
* Same-size 16-bit endian swaps go through `planarCopyWrapper` here; upstream
  selects `bswap_16bpc` instead, whose slice semantics differ.
* The `yuv420p -> yuyv422/uyvy422` references are generated with
  `-filter_threads 1`: upstream's unscaled packed writer is not slice-safe
  (multi-threaded output differs by a few chroma bytes at slice boundaries),
  and this crate is single-threaded.
