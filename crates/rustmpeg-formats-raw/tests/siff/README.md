# Beam Software SIFF demuxer fixtures

`tests/oracle_misc_demuxers.rs` drives `SiffDemuxer` (port of
`libavformat/siff.c`, FFmpeg release/9.1) over these files.

## Provenance

The FATE suite ships a real sample (`SIFF/INTRO_B.VB`, 1.7 MB: VBV1 video +
22050 Hz mono PCM in 1-second chunks). It was used as a development oracle
(stream layout and every packet size/position matched ffprobe 9.1) but is
far too large to embed, so the committed inputs are crafted from the header
logic of `siff.c` by `gen_fixtures.py`. Each `*.ffprobe.txt` is the real
ffprobe 9.1 output on that exact file
(`ffprobe -show_format -show_streams -show_packets`, `-f siff` for the
probe-0 bad-tag case).

## Layout

See the doc comment of `gen_fixtures.py` for the VBV1 / SOUN byte layout.
`VBV1` frames carry a video chunk and optionally a mono PCM U8 audio chunk;
`SOUN` is audio only.

## Fixtures

| name | covers |
| --- | --- |
| `siff_vbv1_video_only` | video only (rate 0), two frames |
| `siff_vbv1_av` | audio + video interleaved, two frames |
| `siff_vbv1_gmc` | GMC flag: 4 bytes copied into the packet |
| `siff_vbv1_av_gmc` | audio + GMC together |
| `siff_vbv1_frames0` | frame count 0 -> INVALIDDATA |
| `siff_vbv1_bad_vbhd` | wrong VBHD tag -> INVALIDDATA |
| `siff_vbv1_bad_size` | VBHD size != 32 -> INVALIDDATA |
| `siff_vbv1_bad_version` | version != 1 -> INVALIDDATA |
| `siff_missing_body` | no BODY tag -> INVALIDDATA |
| `siff_bad_tag` | tag XXXX -> INVALIDDATA (probe 0) |
| `siff_soun` | audio-only container; 8000 + 1000 (CORRUPT) |
| `siff_soun_rate0` | rate 0 -> block_align 0 -> immediate EOF |
| `siff_soun_bad_shdr` | wrong SHDR tag -> INVALIDDATA |
| `siff_soun_bad_size` | SHDR size != 8 -> INVALIDDATA |
| `siff_vbv1_pktsize_lt4` | frame size < 4 -> INVALIDDATA |
| `siff_vbv1_truncated_video` | ffio_limit truncates the chunk to file end |
| `siff_vbv1_sndsize_lt4` | audio size < 4 -> av_get_packet EINVAL |
| `siff_vbv1_sndsize_gt_pkt` | short audio read, then pktsize sanity error |
| `siff_vbv1_partial_audio` | short audio read leaves AVIO at EOF; the 0-byte video read is EOF -> INVALIDDATA |
| `siff_vbv1_extra_data` | frames = 1: extra frame never read |

## Known traps

* `siff_read_packet` returns `pkt->size`; `av_new_packet` video packets have
  `pos = -1` (ffprobe prints `N/A`), while `av_get_packet` audio packets carry
  `pos`.
* avio_read of zero bytes at a sticky EOF returns `AVERROR_EOF`, not 0
  (`aviobuf.c` checks `avio_feof`). The port models the sticky EOF in
  `SiffDemuxer` because the local `AvioRead` is stateless.
* ffprobe packet pts and the video `duration` are interpolated by demux.c;
  the audio `duration` (bytes) and the video key flag are set by siff.c.

## Regenerating

```text
cd crates/rustmpeg-formats-raw/tests/siff
python gen_fixtures.py    # rewrites *.vb.hex / *.son.hex
# re-capture each *.ffprobe.txt with ffprobe 9.1
```
