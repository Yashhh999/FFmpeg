# RSO demuxer/muxer fixtures

`tests/oracle_misc_demuxers.rs` drives `RsoDemuxer` / `RsoMuxer` (port of
`libavformat/rsodec.c`, `rso.c` and `rsoenc.c`, FFmpeg release/9.1) over
these files.

## Provenance

RSO has both a muxer and a demuxer in FFmpeg 9.1, so `rso_u8_*` are genuine
FFmpeg 9.1 muxer output and double as the byte-exact muxer reference (the
port reproduces them in odd-sized packet chunks). The header-edge fixtures
are crafted from the C logic. Each `*.ffprobe.txt` is the real ffprobe 9.1
output (`ffprobe -f rso -show_format -show_streams -show_packets`, always
forced because RSO has no probe function upstream).

## Header (big endian, 8 bytes)

`u16 codec tag` (0x0100 PCM U8, 0x0101 ADPCM IMA WAV), `u16 data size`
(written at trailer time by the muxer), `u16 sample rate`, `u16 play mode`.

## Fixtures

| name | covers |
| --- | --- |
| `rso_u8_mono_8k` | real muxer output; 512-byte PCM packets |
| `rso_u8_mono_44k1` | real muxer output; 4096-byte PCM packets |
| `rso_u8_empty` | header only; `AVStream.duration` 0 |
| `rso_u8_exact_512` | payload exactly two packets |
| `rso_rate0` | sample rate 0 -> `avpriv_set_pts_info` rejected, time_base 0/1 |
| `rso_adpcm_tag` | tag 0x0101 -> AVERROR_PATCHWELCOME |
| `rso_unknown_tag` | unknown tag -> codec NONE -> PATCHWELCOME |
| `rso_odd_tag` | 0x0141 -> PATCHWELCOME |
| `rso_hdr_only` | 8-byte header, no packets |
| `rso_truncated` | 2 bytes: rate reads 0 at EOF, header succeeds |

## Known limits

* `rso_rate0` / `rso_truncated` cannot be compared packet by packet: ffprobe
  aborts when opening the pcm decoder for sample rate 0. The test instead
  checks that every payload byte is returned and then EOF.
* AVPacket pts/dts/duration in ffprobe output are interpolated by demux.c
  (RSO demux packets carry no timestamps).
* The muxer's seekability check (`AVIO_SEEKABLE_NORMAL`) has no field in the
  local `AvioWrite`; the seek-back of `rso_write_trailer` is exposed as
  `RsoMuxer::write_trailer_seekable` / `patch_header`.

## Regenerating

```text
cd crates/rustmpeg-formats-raw/tests/rso
python gen_fixtures.py    # needs ffmpeg 9.1 on PATH; rewrites *.rso.hex
# re-capture each *.ffprobe.txt with ffprobe 9.1 (command above)
```
