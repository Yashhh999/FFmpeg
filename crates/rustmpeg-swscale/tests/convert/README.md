# Oracle fixtures for `oracle_swscale.rs`

Every fixture is a pair of raw frames plus a manifest line:

```
name src_fmt dst_fmt src_w src_h dst_w dst_h flags src_bytes ref_bytes
```

* `NAME.src` - raw input frame (rawvideo layout, tight linesizes).
* `NAME.ref` - raw output of the system FFmpeg 9.1 oracle.
* `flags` - the `SWS_*` scaler bits passed to the converter (2 = bilinear,
  4 = bicubic; the default).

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
