# SoX native demuxer/muxer fixtures

`tests/oracle_misc_demuxers.rs` drives `SoxDemuxer` / `SoxMuxer` (port of
`libavformat/soxdec.c` and `soxenc.c`, FFmpeg release/9.1) over these files.

## Provenance

SoX native has both a muxer and a demuxer in FFmpeg 9.1, so `sox_s32*` are
genuine FFmpeg 9.1 muxer output and double as the byte-exact muxer reference
(the port reproduces them, including the trailer sample-count patch). The
`sox_*_rate` / `sox_channels*` / `sox_comment*` header-edge fixtures are
crafted from the C logic. Each `*.ffprobe.txt` is the real ffprobe 9.1
output (`ffprobe -show_format -show_streams -show_packets`).

## Header

`u32 magic` (`.SoX` little endian / `XoS.` big endian), `u32 header_size`
(28 + 8-aligned comment), `u64 sample count`, `u64 sample rate` as an
IEEE-754 double bit pattern, `u32 channels`, `u32 comment size`, comment
bytes padded to 8, then 32-bit PCM payload.

## Fixtures

| name | covers |
| --- | --- |
| `sox_s32le_mono_8k` | real muxer output, PCM S32LE |
| `sox_s32le_stereo_44k1` | real muxer output, stereo |
| `sox_s32le_comment` | real muxer output with a 16-byte aligned comment |
| `sox_s32be_mono_8k` | real muxer output, PCM S32BE (`XoS.`) |
| `sox_s32le_empty` | header only |
| `sox_fractional_rate` | 8000.5 -> truncated to 8000 |
| `sox_extra_skip` | header_size 36 -> 8 extra bytes skipped |
| `sox_nan_rate` | NaN rate -> INVALIDDATA |
| `sox_inf_rate` | +inf rate -> INVALIDDATA |
| `sox_neg_rate` | negative rate -> INVALIDDATA |
| `sox_bad_align` | (header_size+4) & 7 != 0 -> INVALIDDATA |
| `sox_hdr_lt_fixed` | header_size < SOX_FIXED_HDR -> INVALIDDATA |
| `sox_channels0` | channels 0 -> INVALIDDATA (probe also 0) |
| `sox_channels65536` | channels > 65535 -> INVALIDDATA |
| `sox_comment_truncated` | comment read hits EOF -> INVALIDDATA |
| `sox_comment_huge` | comment_size > UINT_MAX-32 -> INVALIDDATA |
| `sox_be_hdr_short` | big-endian stub: reads 0 rate -> INVALIDDATA (probe 0) |

## Known limits

* `AVFormatContext` has no metadata dictionary, so the demuxed comment is
  exposed as `SoxDemuxer::comment` and the muxer takes it via
  `SoxMuxer::with_comment` instead of the upstream `comment` metadata entry.
* The muxer's trailer patch needs a seekable sink; `AvioWrite` is write-only,
  so it is exposed as `SoxMuxer::write_trailer_seekable` / `patch_header`.
* ffprobe packet pts/duration are interpolated by demux.c.

## Regenerating

```text
cd crates/rustmpeg-formats-raw/tests/sox
python gen_fixtures.py    # needs ffmpeg 9.1 on PATH; rewrites *.sox.hex
# re-capture each *.ffprobe.txt with ffprobe 9.1
```
