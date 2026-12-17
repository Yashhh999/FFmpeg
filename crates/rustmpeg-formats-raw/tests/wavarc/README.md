# WavArc demuxer fixtures

`tests/oracle_wavarc.rs` drives `WavArcDemuxer` (port of
`libavformat/wavarc.c`, FFmpeg release/9.1) over these files and compares
every field and packet against FFmpeg 9.1.

## Provenance

No WavArc sample exists in the FATE suite (`fate-suite.ffmpeg.org` has no
`wavarc/` directory, and no test in the release/9.1 tree references one) or in
the `samples.ffmpeg.org` index. The inputs are therefore **crafted from the
header logic of `wavarc.c`** by `gen_fixtures.py`; the expectations are still
the real oracle: each `*.ffprobe.txt` is the output of FFmpeg 9.1 on that exact
file.

```text
ffprobe -show_format -show_streams -show_packets -show_data_hash md5 file.wa
```

Only stdout is kept (stderr messages such as "Packet corrupt" are not part of
the reference); the exit code is recorded as `[rc=N]` on the last line.

## Container layout

```text
u8   filename_len            (0 = invalid)
u8   filename[filename_len]  (skipped)
u8   0                       (must be zero)
u32  codec_tag               '0CPY'|'1DIF'|'2SLP'|'3NLP'|'4ALP'|'5ELP'
---- 36-byte block ----
[0..16)   opaque; [4..8) u32: data_end = tell_after_tag + 16 + value
[16..20)  'RIFF'   [20..24) RIFF size (ignored)
[24..28)  'WAVE'   [28..32) 'fmt '
[32..36)  fmt chunk size (fmt_len >= 12)
---- fmt body (fmt_len bytes) -> extradata[36..] ----
extradata[36..38) wFormatTag
extradata[38..40) channels       <- demuxer reads
extradata[40..44) sample rate    <- demuxer reads
extradata[44..48) byte rate
extradata[48..50) block align
extradata[50..52) bits per sample (decoder)
chunks: (u32 id, u32 size, size bytes)* until 'data', u32 size, payload
```

Packets are 1024-byte reads of `[payload_start, data_end)` with `pos` set
before the read; a short read (only possible when `data_end` exceeds the file)
sets `AV_PKT_FLAG_CORRUPT`. The format is `AVFMT_NOTIMESTAMPS`: no pts/dts/
duration is produced (ffprobe prints `N/A`, the test asserts
`AV_NOPTS_VALUE`/`AV_NOPTS_VALUE`/`0`). The KEY flag in ffprobe is added by
`demux.c`, not by this demuxer.

## Fixtures

| name | covers |
| --- | --- |
| `wa_0cpy_stereo_48k` | 0CPY, stereo, 48 kHz; packets 1024/1024/452 |
| `wa_0cpy_mono_8k_exact` | payload exactly 2x1024 -> data_end stops the stream |
| `wa_0cpy_u8_mono` | 8-bit fmt body; packets 1024/476 |
| `wa_1dif_stereo_44k1` | 1DIF codec variant |
| `wa_2slp_mono_16k` | 2SLP codec variant |
| `wa_5elp_stereo_22k` | 5ELP codec variant |
| `wa_tag_{0CPY,1DIF,2SLP,3NLP,4ALP,5ELP}` | all six probe magics |
| `wa_junk_chunk` | skips an unknown chunk before `data` |
| `wa_chunk_past_eof` | oversized junk size: AVIO short seek fails, sticky EOF, trailing `abc` becomes a 3-byte packet |
| `wa_no_data_chunk` | no `data` id: header succeeds, zero packets |
| `wa_data_end_before_data` | stored data_end before payload -> EOF at once |
| `wa_data_end_past_eof` | data_end past EOF -> short CORRUPT packet, then EOF |
| `wa_data_size_mismatch` | `data` size field 5 ignored |
| `wa_data_huge_declared` | `data` size field 0xFFFFFFFF ignored |
| `wa_long_name` | 40-byte filename prefix |
| `wa_bad_riff`, `wa_bad_wave`, `wa_bad_fmt` | INVALIDDATA after the stream is created |
| `wa_fmt_len_11` | INVALIDDATA before the stream is created |
| `wa_truncated_fmt` | short extradata read -> INVALIDDATA |
| `wa_empty_filename` | filename_len 0 -> INVALIDDATA (probe 0) |
| `wa_nonzero_sep` | nonzero separator -> INVALIDDATA (probe 0) |
| `wa_truncated_name` | filename seek past EOF; separator reads 0 at EOF; 36-byte read fails |
| `wa_probe_short`, `wa_probe_len0` | probe rejects (`len+6 >= size`, `len == 0`) |
| `wa_fmt_len_12` | header ok, extradata 48 < 52 -> decoder rejects; self-checked |
| `wa_channels_3` | header ok, layout "2.1"; decoder accepts only 1/2; self-checked |
| `wa_rate_0` | header ok, `avpriv_set_pts_info(1,0)` ignored -> time_base 0/1; self-checked |
| `wa_bad_id` | header ok, tag ZZZZ (probe 0, demuxer does not validate); self-checked |

## Known limits

* No real-world WavArc file was available; the oracle is ffprobe on crafted
  files. Header/probe/packet semantics are fully exercised.
* Format version, block size and the 1-bit/2-bit codec internals are decoded
  by `libavcodec/wavarc.c` from the extradata; that decoder is outside this
  crate. The demuxer only maps codec id/tag, channels and sample rate.
* `channel_layout_default` implements the first-match masks for 1..8
  channels (upstream has entries up to 22). Counts > 8 get mask 0; the WavArc
  decoder only accepts 1 or 2 channels anyway.
* The AVIO short-seek/EOF model in `wavarc.rs` assumes the seek buffer starts
  at 0 and spans the file (true for this sequential demuxer); it mirrors the
  observable behaviour of `aviobuf.c`'s `SHORT_SEEK_THRESHOLD` handling.
* The meaning of the 16-byte opaque prefix is undocumented in `wavarc.c`;
  fixtures set `[4..8)` to control `data_end` and zero the rest.

## Regenerating

```text
cd crates/rustmpeg-formats-raw/tests/wavarc
python gen_fixtures.py        # rewrites *.wa.hex
# then re-capture each *.ffprobe.txt with ffprobe 9.1 (command above)
```
