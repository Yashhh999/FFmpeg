# Rustmpeg

A clean-room, 1:1 Rust rewrite of the entire FFmpeg codebase
(`libavutil`, `libavcodec`, `libavformat`, `libavfilter`, `libswscale`,
`libswresample`, `libavdevice`, and the `fftools` CLI), targeting
**bit-exact parity** with upstream FFmpeg C behavior, zero memory-safety
bugs in safe layers, and superior-or-equal throughput via `std::arch`
SIMD intrinsics (AVX2 / AVX-512 / NEON) and lock-free multithreading.

Upstream pinned at `FFmpeg/FFmpeg@6f15ff6` (2026-12-14). Registry of all
4,007 tracked files (3,557 C + 420 asm + extras):
[`.rustmpeg/PROGRESS.json`](.rustmpeg/PROGRESS.json). Progress is tracked
per-file there; only modules with passing oracle/known-answer tests are
marked `DONE` (see `done_rule` in that file) — the full 1:1 rewrite is a
multi-wave effort and most registry entries are still `PENDING`.

## Status

Workspace: **315 tests passing** (oracle differential verification against
system FFmpeg 9.1 Gyan build where noted; see
[`.rustmpeg/ORACLE_MATRIX.md`](.rustmpeg/ORACLE_MATRIX.md)).

| Crate | Maps from | Highlights |
|---|---|---|
| `rustmpeg-util` | libavutil | AVERROR/`av_strerror`, `AVRational`/`av_rescale_*` (bit-exact incl. overflow sentinels), CRC (8 tables), pixdesc/pixfmt/pixscore, imgutils, `Arc`-pooled `AVFrame`/`AVPacket`, `av_bessel_i0` |
| `rustmpeg-bitstream` | libavcodec get/put_bits, golomb, inflate | BE/LE readers & writers with upstream cache/clamp semantics, Exp-Golomb (verbatim tables), RFC1951 DEFLATE/zlib |
| `rustmpeg-simd` | libav* asm kernels | Runtime dispatch + scalar-verified AVX2 kernels (invert, SAD, average) |
| `rustmpeg-swresample` | libswresample | Sample-format conversion matrix, rematrix, same-rate path (sinc resampler: in progress) |
| `rustmpeg-swscale` | libswscale | Bilinear/bicubic scaler init (Q14), literal `yuv2rgb` tables |
| `rustmpeg-codec-core` | libavcodec traits | Codec IDs (555), `AVCodecParameters`, send/receive traits + registry |
| `rustmpeg-codecs-audio` | libavcodec audio | PCM family, ADPCM (IMA/MS/Yamaha, oracle sample-exact), G.711, AAC LC decoder*, FLAC decoder (sample-exact vs oracle) |
| `rustmpeg-codecs-video` | libavcodec video | Rawvideo, MJPEG baseline decoder (oracle-verified) |
| `rustmpeg-codecs-image` | libavcodec image | PNG encode/decode incl. Adam7 (oracle-verified) |
| `rustmpeg-format-core` | libavformat traits | Streams/context timing, AVIO (memory/file), demux/mux traits |
| `rustmpeg-formats-wav` | RIFF WAV | Demux/mux; payload byte-identical to oracle |
| `rustmpeg-formats-raw` | rawvideo/PPM | Fixed-size packets, PPM P6 |
| `rustmpeg-formats-matroska` | EBML Matroska/WebM | Demux + mux, bidirectional oracle-verified |
| `rustmpeg-formats-mp4` | ISOBMFF MP4/M4A | Demux (stsd/stts/ctts/stsc/stsz/stco/co64, esds) + audio-scope mux; oracle ffprobe reads our files |
| `rustmpeg-filter` | libavfilter core | Graph format negotiation, null/format/scale/aresample filters, linear chain parser |
| `rustmpeg-cli` | fftools | `ffmpeg` (WAV/MKV/MP4/rawvideo/PNG/PPM transcode routing) + `ffprobe` (WAV/MKV/MP4 probing, csv/default) |

\* AAC has documented deviations on short-window transitions/TNS (see
`.rustmpeg/JOURNAL.md` wave-8/9); steady-state output is oracle-close.

Not yet implemented (registry `PENDING`): most individual codecs
(H.264/HEVC/VP9/AV1, MP3, Opus, …), most muxers/demuxers (MPEG-TS, AVI,
network protocols), most filters, `libavdevice`, `ffplay`, hardware
accel, and the full FATE suite. This is intentional incremental progress:
each wave lands only with tests, per the no-stubs rule in
[`.rustmpeg/MANIFEST.md`](.rustmpeg/MANIFEST.md).

## Architecture

See [`.rustmpeg/MANIFEST.md`](.rustmpeg/MANIFEST.md) for the crate map,
dependency graph, and the non-negotiable engineering invariants
(no stubs in merged code, bit-exact integer math, zero-copy frame pools,
CLI flag parity, unsafe quarantined to `rustmpeg-simd`/`rustmpeg-ffi`
with `// SAFETY:` comments). Chronological decisions:
[`.rustmpeg/JOURNAL.md`](.rustmpeg/JOURNAL.md).

Domain contexts for contributors/agents live in
[`.rustmpeg/contexts/`](.rustmpeg/contexts/):
`ctx_core_abi`, `ctx_bitstream`, `ctx_simd_asm`, `ctx_format_mux`,
`ctx_filter_graph`, `ctx_cli_compat`.

## Develop

```bash
cargo test --workspace
cargo test -p rustmpeg-util
```

Oracle differential tests use the system `ffmpeg`/`ffprobe` on `PATH`
(Wave-1 pinned Gyan FFmpeg 9.1-full). Edition 2024, MSRV aligned with
the workspace `rust-version`. Lock discipline: one worker per crate/file
via `.rustmpeg/locks/` — see the manifest. Append decisions to
`.rustmpeg/JOURNAL.md`.

## License

LGPL-2.1-or-later, matching upstream FFmpeg.
