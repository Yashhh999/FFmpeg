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
ffmpeg -cpuflags 0 -filter_threads 1 -f rawvideo -pix_fmt SRC -s WxH -i NAME.src \
       -vf format=DST -pix_fmt DST -f rawvideo NAME.ref

# scaled conversion
ffmpeg -cpuflags 0 -filter_threads 1 -f rawvideo -pix_fmt SRC -s WxH -i NAME.src \
       -vf scale=DWxDH:flags=bicubic,format=DST -pix_fmt DST -f rawvideo NAME.ref
```

`-filter_threads 1` pins the graph to a single slice. Several unscaled
wrappers are slice-dependent (they set `dst_slice_align`), so multi-threaded
references would depend on the machine's CPU count.

Bayer sources have no testsrc2 counterpart; their `.src` is a gray/gray16
ramp reinterpreted as raw Bayer data, and the reference is generated from
that exact file:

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
| `yuv444p_to_nv24/nv42`, `yuva444p_to_nv24` | `planarToNv24Wrapper` (alpha dropped) |
| `nv24_to_yuv444p`, `nv42_to_yuv444p` | `nv24ToPlanarWrapper` |
| `nv24_to_yuv420p`, `nv42_to_yuv420p` | `nv24ToYuv420Wrapper` (2x2 chroma box average) |
| `yuv410p_to_yuv420p` | `yvu9ToYv12Wrapper` (`planar2x` chroma upscale) |
| `rgb48le_to_rgb48be`, `rgba64le_to_rgba64be`, `gbrp16be_to_gbrp16le`, `gbrp16le_to_gbrp16be` | `bswap_16bpc` |
| `gbrpf32be_to_gbrpf32le` | `bswap_32bpc` |
| `yuv420p16be_to_yuv420p16le`, `gray16be_to_gray16le` | `planarCopyWrapper` endian swap (upstream's later simple-copy assignment overrides `bswap_16bpc`) |
| `gbrp_to_rgb24/bgr24/rgba/bgra/argb/abgr` | `planarRgbToRgbWrapper` |
| `gbrap_to_rgb24/rgba/bgra` | `planarRgbaToRgbWrapper` |
| `gbrp_to_gbrap`, `gbrap_to_gbrp` | `planarRgbToplanarRgbWrapper` (alpha filled with max) |
| `gbrp16le_to_rgb48le/rgba64le/bgra64le` | `planarRgb16ToRgb16Wrapper` |
| `rgb48le_to_gbrp16le`, `rgba64le_to_gbrp16le` | `Rgb16ToPlanarRgb16Wrapper` |
| `pal8_to_rgb24/rgba/bgra/argb/abgr/bgr24`, `gray8_to_rgba` | `palToRgbWrapper` |
| `pal8_to_gbrp` | `palToGbrpWrapper` |
| `yuv420p10le_to_p010le`, `yuv420p16le_to_p016le` | `planarToP01xWrapper` |
| `yuv420p_to_p010le/p016le` | `planar8ToP01xleWrapper` |
| `bgr24_to_rgb24`, `rgba_to_bgra`, `bgra_to_rgba`, `argb_to_abgr`, `abgr_to_argb`, `rgb24_to_rgb32`, `rgb32_to_rgb24`, `rgb48le_to_bgr48le`, `rgb48le_to_rgba64le`, `rgba64le_to_rgb48le`, `rgb555le_to_rgb24` | `rgbToRgbWrapper` kernels |
| `ayuv64be_to_ayuv64le` | `bswap_16bpc` (packed 4-component 16-bit) |
| `rgb24_to_gbrp`, `rgba_to_gbrap` | `rgbToPlanarRgbWrapper` / `rgbToPlanarRgbaWrapper` |
| `gbrp10le_to_rgb48le`, `rgb48le_to_gbrp10le` | 16-bit planar <-> packed with bit replication (`scale_high`/`scale_low`) |
| `bayer_bggr8_to_rgb24`, `bayer_grbg8_to_rgb24`, `bayer_bggr16le_to_rgb24`, `bayer_gbrg16be_to_rgb48le`, `bayer_bggr8_to_yuv420p` | Bayer wrappers (`bayer_template.c`) |

`rgb24_to_bgr24` is the same `rgbToRgbWrapper` class (`rgb24tobgr24`).

## Limits

* Packed YUV / NV12 / NV24 outputs are only exact through the unscaled
  wrappers above: yuv420p -> yuyv422/uyvy422 needs
  `SWS_FAST_BILINEAR`/`SWS_POINT` (LQ path); with other scalers the general
  graph has no packed-YUV writer.
* P010/P016 and NV24/NV42 are handled only in the directions the wrappers
  cover (YUV420 -> P01x, P01x-less planar -> NV24/NV42 and back); they are
  not accepted as inputs to the general graph, and NV24/NV42 scaling is not
  supported.
* Palette sources convert to byte RGB and GBRP/GBRAP only. The YA8 palette
  kernels exist upstream but are unreachable (`usePal` does not list YA8).
* Bayer -> RGB24/RGB48(LE)/YUV420P is ported for whole slices. References
  are generated with `-filter_threads 1`: when the graph runs
  multi-threaded upstream slices at `dst_slice_align` (2 for Bayer, 4 for
  yvu9), and the Bayer first/last-row edge handling then changes the output.
* `rgbToRgbWrapper` covers the ported kernel subset only. The
  `ALT32_CORR` pointer-adjustment cases (`*_1` RGB32 formats into
  non-RGBA32 destinations, and vice versa) fall back to the general graph,
  as do X2RGB10 conversions and the 15/16-bit BGR conversion kernels that
  are not ported.
* Packed RGB 15/16-bit *outputs* (`rgb555`, `rgb565`, ...) are produced by
  the 9.1 graph with its own converter rather than `rgbToRgbWrapper` (the
  oracle output is identical for every `-sws_flags`), so they are not
  ported and are rejected at context init.
* 16-bit packed RGB is accepted as an input for YUV/planar destinations
  (`rgb48*`, `bgr48*`, `rgba64*`, `bgra64*`); packed RGB alpha input to an
  alpha destination is not ported and is rejected at context init.
* Same-size 16-bit endian swaps of planar YUV formats go through
  `planarCopyWrapper`; upstream also ends there because the simple-copy
  assignment comes after `bswap_16bpc` in `ff_get_unscaled_swscale`.
  `bswap_16bpc`/`bswap_32bpc` fixtures cover packed RGB, GBRP and GBRPF32.
* Cross-endian 16-bit conversions that take the `rgbToRgbWrapper` slow path
  with `src_bswap`/`dst_bswap` only swap `src_w` samples per row upstream
  (not the full row), so they are not deterministic and have no fixtures.
* The `yuv420p -> yuyv422/uyvy422` references are generated with
  `-filter_threads 1`: upstream's unscaled packed writer is not slice-safe
  (multi-threaded output differs by a few chroma bytes at slice boundaries),
  and this crate is single-threaded.
