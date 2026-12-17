# PVF demuxer fixtures

`tests/oracle_misc_demuxers.rs` drives `PvfDemuxer` (port of
`libavformat/pvfdec.c` - the file was `pvf.c` in older trees -, FFmpeg
release/9.1) over these files and compares stream fields and raw packets
against FFmpeg 9.1.

## Provenance

FFmpeg 9.1 has no PVF muxer/encoder, and the FATE suite has no PVF sample.
The inputs are crafted from the header logic of `pvfdec.c` by
`gen_fixtures.py`; each `*.ffprobe.txt` is the real ffprobe 9.1 output on
that exact file (`ffprobe -show_format -show_streams -show_packets`).

## Layout

`PVF1\n` followed by one text line `channels sample_rate bits_per_sample`
(read with `ff_get_line` into a 32-byte buffer), then raw PCM.

## Fixtures

| name | covers |
| --- | --- |
| `pvf_s16be_stereo` | 2 ch, 44.1 kHz, 16 bps -> PCM S16BE |
| `pvf_u8_mono` | bps 8 -> PCM **S8** (sflags 0xFFFF means signed) |
| `pvf_s24be_stereo` | 24 bps -> PCM S24BE, block_align 6 |
| `pvf_bps12` | 12 bps rounds up to a 16-bit codec, block_align 12*ch/8 |
| `pvf_bps20` | 20 bps -> S24BE, block_align 2 |
| `pvf_bps32` | 32 bps -> S32BE |
| `pvf_bps64` | 64 bps -> S64BE |
| `pvf_bps65` | bps > 64 -> codec NONE, header still succeeds |
| `pvf_bps1` | block_align 0 -> ff_pcm_read_packet returns EINVAL |
| `pvf_bad_channels0` | channels 0 -> INVALIDDATA |
| `pvf_bad_channels513` | channels > FF_SANE_NB_CHANNELS -> INVALIDDATA |
| `pvf_bad_rate0` | sample rate 0 -> INVALIDDATA |
| `pvf_bad_bps0` | bps 0 -> INVALIDDATA |
| `pvf_garbage_line` | sscanf != 3 -> INVALIDDATA |
| `pvf_short_line` | only two numbers -> INVALIDDATA |
| `pvf_long_line` | ff_get_line keeps 31 chars -> INVALIDDATA |
| `pvf_crlf` | `\r\n` line ending |
| `pvf_cr_only` | lone `\r`: next byte pushed back into the payload |
| `pvf_no_newline_eof` | line terminated by EOF |
| `pvf_hdr_only` | header only, no packets |
| `pvf_spaces` | leading/embedded/trailing whitespace |
| `pvf_plus_sign` | `+` signs |
| `pvf_negative` | negative channels -> INVALIDDATA |
| `pvf_extra_line` | sscanf stops after three conversions |
| `pvf_max_rate` | sample rate INT_MAX -> time_base 1/INT_MAX |

## Known limits

* ffprobe packet pts/duration are interpolated by demux.c; the test asserts
  the demuxer leaves pts/dts/duration at their defaults.
* The `read_seek` port is `ff_pcm_read_seek`; `AVFMT_GENERIC_INDEX` and the
  extension `pvf` have no field in the local trait.

## Regenerating

```text
cd crates/rustmpeg-formats-raw/tests/pvf
python gen_fixtures.py    # rewrites *.pvf.hex
# re-capture each *.ffprobe.txt with ffprobe 9.1
```
