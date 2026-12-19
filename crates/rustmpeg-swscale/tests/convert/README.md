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

Newer additions (the second wave):

| fixture | path exercised |
| --- | --- |
| `yuv420p_to_{yuyv422,uyvy422,yvyu422}_bicubic`, `yuv444p_to_yuyv422_bicubic`, `yuv420p_to_yuyv422_80x60_{bicubic,bilinear}`, `yuv422p_to_uyvy422_80x60_bicubic`, `yuv420p_to_yvyu422_80x60_bicubic` | packed YUV422 *output* through the general graph (`yuv2422` X/2/1 writers) |
| `yuv420p_to_vyu444`, `yuv444p_to_vyu444`, `vyu444_to_yuv420p`, `vyu444_to_rgb24` | packed VYU444 input/output (`vyuToY/UV`, `yuv2vyu444_*`) |
| `yvyu422_to_yuv420p` | packed YVYU422 input (`yvy2ToUV`) |
| `yuv420p_to_ya8`, `yuva420p_to_ya8` | packed YA8 output (`yuv2ya8_*`; alpha 255 when the source has none) |
| `yuv444p_to_{nv12,nv21}`, `yuv422p_to_nv12`, `yuv420p_to_nv24` | interleaved semi-planar chroma output (`yuv2nv12cX`) |
| `p010le_to_{rgb24,yuv444p}`, `p016le_to_rgb24`, `p010le_to_yuv420p_80x60_bicubic` | P010/P016 as general-graph input (`p01x` readers) |
| `nv24_to_{rgb24,yuv422p}`, `nv42_to_yuv422p` | NV24/NV42 as general-graph input (`nv12/nv21` chroma readers) |
| `x2rgb10le_to_gbrp16le/_gbrp10le`, `x2bgr10le_to_gbrp16le`, `gbrp16le_to_x2rgb10le`, `gbrp10le_to_x2rgb10le` | X2RGB10 <-> planar RGB16 (`packed30togbra10`, `gbr16ptopacked30`) |
| `x2rgb10le_to_rgb48le/_bgr48le`, `x2bgr10le_to_rgb48le`, `x2rgb10le_to_rgba64le/_bgra64le` | `findRgbConvFn` X2RGB10 -> RGB48/RGBA64 kernels |
| `x2rgb10le_to_{yuv420p,yuv444p,rgb24}`, `x2bgr10le_to_{yuv420p,rgb24}`, `x2rgb10le_to_yuv420p_80x60_bicubic` | X2RGB10/X2BGR10 as general-graph input (`rgb30le`/`bgr30le`) |
| `yuv420p_to_x2rgb10le`, `yuv420p_to_x2bgr10le`, `yuv420p_to_x2rgb10le_65x49_bicubic`, `yuv444p_to_x2rgb10le`, `gray8_to_x2rgb10le`, `rgb48le_to_x2rgb10le`, `rgb48le_to_x2bgr10le` | X2RGB10/X2BGR10 as general-graph output (30-bit tables; full and non-full writers) |
| `yuv420p_to_{rgb565le,rgb555le,rgb444le,bgr565le,bgr555le,bgr444le}`, `yuv422p_to_{rgb565le,rgb555le,bgr565le}`, `yuv444p_to_rgb565le`, `gray8_to_rgb565le`, `yuv420p_to_rgb565le_80x60_bicubic` | 15/16/12-bit packed RGB output through the general graph (ordered dithers) |
| `yuv420p_to_{rgb565le,bgr555le,rgb444le}_67x48` | the partial-width tails (`dst_w & 4/2/1`) of the direct dither converters |
| `rgb565le_to_bgr24`, `bgr565le_to_rgb24`, `rgb555le_to_bgr24`, `bgr555le_to_rgb24`, `rgb555le_to_bgr32`, `rgb565le_to_bgr32` | `rgbToRgbWrapper` 15/16-bit kernels |
| `rgb444le_to_bgr444le`, `rgb555le_to_bgr555le`, `rgb565le_to_bgr555le`, `rgb565le_to_bgr565le`, `rgb555le_to_bgr565le`, `rgb555le_to_rgb565le`, `rgb565le_to_rgb555le`, `rgb444le_to_rgb555le` | 15/16-bit <-> 15/16-bit kernels |
| `abgr_to_rgb24`, `rgb24_to_abgr`, `rgb555le_to_bgr32_1` | `ALT32_CORR` pointer adjustments of `rgbToRgbWrapper` (`*_1` formats) |
| `ya8_to_rgba`, `ya8_to_bgra`, `ya8_to_rgb24`, `ya8_to_rgba_80x60_bicubic` | YA8 through the general graph (luma = even bytes, alpha = odd bytes) |

## Limits

* Planar RGB output (GBRP/GBRAP) from the general graph is not ported:
  `ya8 -> gbrp`, `x2rgb10le -> gbrp` and similar are rejected at context
  init.
* Packed-RGB alpha input to an alpha destination is not ported.
* 16-bit packed RGB sources are accepted by the general graph only in their
  little-endian variants (`rgb565le`, `rgb555le`, `rgb444le`, ...).
* The direct YUV -> packed RGB converters for 8-bit/4-bit and 48-bit RGB
  (`yuv2rgb_c_8_ordered_dither`, `yuv2rgb_c_4*`, `yuv2rgb_c_48`, ...) are not
  ported; only the 24/32-bit and 15/16/12-bit ordered-dither converters are.
* The YA8 kernels inside `palToRgbWrapper`/`palToGbrpWrapper` are
  unreachable in 9.1 (`usePal` does not list YA8); YA8 is handled by the
  general graph instead, with fixtures above.
* Odd-width packed YUV422/444 output is not oracle-comparable: upstream's
  last pixel pair reads an uninitialized padding luma sample. This crate
  clamps such reads to the row; fixtures use even widths.
* Bayer -> RGB24/RGB48(LE)/YUV420P is ported for whole slices. References
  are generated with `-filter_threads 1`: when the graph runs
  multi-threaded upstream slices at `dst_slice_align` (2 for Bayer, 4 for
  yvu9), and the Bayer first/last-row edge handling then changes the output.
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
* `rgbToRgbWrapper` kernels whose selection needs `SWS_FAST_BILINEAR`/
  `SWS_POINT` (dithered 24/32 -> 15/16-bit conversions) are covered by the
  dispatch unit test only: the 9.1 CLI oracle produces the same output for
  every `-sws_flags`, i.e. it never runs the wrapper for those pairs.

