# Rustmpeg

A clean-room, 1:1 Rust rewrite of the entire FFmpeg codebase
(`libavutil`, `libavcodec`, `libavformat`, `libavfilter`, `libswscale`,
`libswresample`, `libavdevice`, and the `fftools` CLI), targeting
**bit-exact parity** with upstream FFmpeg C behavior, zero memory-safety
bugs in safe layers, and superior-or-equal throughput via `std::arch`
SIMD intrinsics (AVX2 / AVX-512 / NEON) and lock-free multithreading.

Upstream pinned at `FFmpeg/FFmpeg@6f15ff6` (2026-12-14). Registry of all
4,008 tracked files (3,557 C + 420 asm + extras):
[`.rustmpeg/PROGRESS.json`](.rustmpeg/PROGRESS.json). Progress is tracked
per-file there; only modules with passing oracle/known-answer tests are
marked `DONE` (see `done_rule` in that file) - the full 1:1 rewrite is a
multi-wave effort and roughly a third of the registry is DONE so far
(42 crates, ~1M lines of Rust, 5,000+ tests).

## Built with SubQ Savant

This rewrite is developed with **SubQ Savant**, an agent model with a
**4M-token context window**, used two ways:

- **One long-lived orchestrator** that holds the whole project in context -
  the 4,008-entry registry, the journal of upstream traps, wave history,
  in-flight reports, commit state and the conventions of every crate - and
  makes cross-crate decisions without losing earlier ones.
- **Parallel subagent swarms**: each wave dispatches up to ~10 specialists
  at once on disjoint modules (one crate and one file set per agent, its own
  scratch directory), each instructed to port a specific set of C files
  literally and prove it with hermetic oracle tests. The orchestrator
  independently re-runs every oracle, checks for `todo!()`/`unsafe`, updates
  `.rustmpeg/PROGRESS.json` and `.rustmpeg/JOURNAL.md`, commits and pushes,
  then refills the freed slots with the next tasks. The huge context is what
  keeps hundreds of ports consistent across waves while the swarm scales
  horizontally.

## Status

Workspace: every committed crate ships **hermetic oracle suites** that
embed their fixtures and run without ffmpeg installed (differential
verification against system FFmpeg 9.1 Gyan build at capture time; see
[`.rustmpeg/ORACLE_MATRIX.md`](.rustmpeg/ORACLE_MATRIX.md)).
Format demuxers/muxers are compared packet-for-packet against `ffprobe`
and, where a system muxer exists, remuxed output is **byte-identical** to
`ffmpeg -c copy -fflags +bitexact`.

| Crate | Maps from | Highlights |
|---|---|---|
| `rustmpeg-util` | libavutil | AVERROR/`av_strerror`, `AVRational`/`av_rescale_*` (bit-exact incl. overflow sentinels), CRC (8 tables), pixdesc/pixfmt/pixscore, imgutils, `Arc`-pooled `AVFrame`/`AVPacket`, `av_bessel_i0` |
| `rustmpeg-bitstream` | libavcodec get/put_bits, golomb, inflate | BE/LE readers & writers with upstream cache/clamp semantics, Exp-Golomb (verbatim tables), RFC1951 DEFLATE/zlib |
| `rustmpeg-simd` | libav* asm kernels | Runtime dispatch + scalar-verified AVX2 kernels (invert, SAD, average) |
| `rustmpeg-swresample` | libswresample | Sample-format conversion matrix, rematrix, same-rate path (sinc resampler: in progress) |
| `rustmpeg-swscale` | libswscale | Bilinear/bicubic scaler init (Q14), literal `yuv2rgb` tables |
| `rustmpeg-codec-core` | libavcodec traits | Codec IDs (555), `AVCodecParameters`, send/receive traits + registry |
| `rustmpeg-codecs-audio` | libavcodec audio | PCM/ADPCM/G.711/G.722/G.726/G.728/G.729/GSM/AMR/EVRC/QCELP, MP3, AAC-LC/HE-AAC/HEv2 (+native AAC encoder), FLAC (+encoder), Vorbis (+encoder), ALAC (+encoder), WMA/WMA Pro/WMA Lossless (+WMA encoder), ATRAC1/3/3+/ATRAC9, AC-3/E-AC-3 (+encoder), DTS core, MLP/TrueHD, DST, TTA/TAK/WavPack/Monkey's Audio/Shorten/QOA/SBC (+SBC encoder)/aptX (+aptX & G.723.1 encoders), Musepack 7/8, Speex, QDM2/QDMC, WavArc, ALS, DSD/DST, MP2 (+encoder), and dozens more |
| `rustmpeg-codecs-video` | libavcodec video | MPEG-1/2, MPEG-4 Part 2, MJPEG, Theora/VP3/VP4, VP8, VP9, AV1, HEVC (Main/Main10), VC-1/WMV3, H.264 (8/10-bit), CAVS, Dirac/VC-2, DV, and ~80 legacy/game codecs (MSS2, MSCC, Mimic, Mobiclip, VB, AGM, BMV, KMV, TrueMotion 1/2/RT, SVQ1, HQX, NotchLC, Cinepak, ...); encoders HuffYUV/FFVHuff, Ut Video, v210/y41p/targa/RPZA, H.261, MPEG-1/2 |
| `rustmpeg-codecs-image` | libavcodec image | PNG (incl. Adam7), EXR, TIFF, JPEG-LS, SGI, Sun raster, XBM, XFace, PCX, GIF, XWD, BMP, WebP, PSD, IFF/ILBM, QTRLE, Photo CD, MagicYUV, ProRes, DXV, HAP, QOI, PNM/PAM, DPX, ...; TIFF/PCX/SGI/GIF/XWD/Sun raster/XBM/XFace/BMP/MagicYUV/ProRes/DXV/HAP/LJPEG/QOI/PNM/PAM/DPX/JPEG-LS/EXR/WBMP/HDR/VBN encoders |
| `rustmpeg-format-core` | libavformat traits | Streams/context timing, AVIO (memory/file), demux/mux traits |
| `rustmpeg-formats-wav` | RIFF WAV | Demux/mux; payload byte-identical to oracle |
| `rustmpeg-formats-aiff` | AIFF | Demux/mux, oracle byte-identical |
| `rustmpeg-formats-caf` | Core Audio Format | Demux/mux, oracle byte-identical |
| `rustmpeg-formats-au` | Sun AU | Demux/mux, oracle byte-identical |
| `rustmpeg-formats-voc` | Creative Voice | Demux/mux, oracle byte-identical |
| `rustmpeg-formats-w64` | Sony Wave64 | Demux/mux, oracle byte-identical |
| `rustmpeg-formats-mmf` | Yamaha SMAF | Demux/mux |
| `rustmpeg-formats-gxf` | SMPTE 360M GXF | Demux/mux, byte-identical remux |
| `rustmpeg-formats-avi` | AVI | Demux (idx1/OpenDML), oracle-verified |
| `rustmpeg-formats-matroska` | EBML Matroska/WebM | Demux + mux, bidirectional oracle-verified |
| `rustmpeg-formats-mp4` | ISOBMFF MP4/M4A | Demux (stsd/stts/ctts/stsc/stsz/stco/co64, esds) + audio-scope mux; oracle ffprobe reads our files |
| `rustmpeg-formats-mpegts` | MPEG-TS | Demux/mux (PAT/PMT/PES, PMT descriptors) |
| `rustmpeg-formats-mpegps` | MPEG-PS | Demux/mux |
| `rustmpeg-formats-flv` | FLV | Demux/mux incl. AAC/ADTS handling |
| `rustmpeg-formats-ogg` | Ogg | Vorbis, Opus, FLAC, Theora, VP8, Speex mappings; byte-identical remux |
| `rustmpeg-formats-flac` | FLAC | Demux/mux |
| `rustmpeg-formats-ac3` | AC-3 | Demux/mux |
| `rustmpeg-formats-mp3` | MP3 | Demux/mux |
| `rustmpeg-formats-tta` | TTA | Demux/mux, oracle byte-identical |
| `rustmpeg-formats-wavpack` | WavPack | Demux/mux, oracle byte-identical |
| `rustmpeg-formats-ape` | Monkey's Audio | Demux |
| `rustmpeg-formats-raw` | rawvideo/PPM/G.722/Shorten/G.726 | Fixed-size packets, PPM P6, elementary streams |
| `rustmpeg-formats-subs` | SubRip, WebVTT, ASS/SSA, MicroDVD, JACOsub, SAMI, SCC | Demux/mux, byte-identical remux (SAMI demux-only upstream) |
| `rustmpeg-formats-dsf` | DSF | Demux of DSD streams (MSB/LSB, ID3 skip), ffprobe-exact |
| `rustmpeg-formats-aac` | AAC ADTS | Demux/mux, byte-identical remux |
| `rustmpeg-formats-ivf` | IVF | Demux/mux; in progress |
| `rustmpeg-bsf` | libavcodec bitstream filters | h264_mp4toannexb, hevc_mp4toannexb, aac_adtstoasc, null, noise, chomp, dump_extra, mjpeg2jpeg, vp9_metadata/superframe/split/raw_reorder, dca_core, prores_metadata, h264_metadata, h265_metadata, extract_extradata, setts, showinfo, side_data, remove_extradata, movsub, imxdump, pcm_rechunk, filter_units, eia608 pair, mpeg4_unpack_bframes, av1_metadata/merge/split, eac3_core, truehd_core, mpeg2_metadata, opus_metadata, dv_error_marker, lcevc_merge/metadata, vvc_mp4toannexb, dovi_split, trace_headers |
| `rustmpeg-filter` | libavfilter core | Graph negotiation plus several hundred filters across 46 batches (scaling/cropping/colors, blur/denoise, palette, deinterlacing, blending, draw, stack, waveform/vectorscope, audio filters, ...), each with a byte-exact oracle suite |
| `rustmpeg-cli` | fftools | `ffmpeg` (WAV/MKV/MP4/AVI/rawvideo/PNG/PPM transcode routing; MPEG-1/2, MPEG-4, WMA Pro, ALAC, SpeedHQ, JPEG-LS, EXR, TIFF, Theora/VP3/VP4, MLP/TrueHD decode) + `ffprobe` (WAV/MKV/MP4 probing, csv/default) |

\* AAC has documented deviations on short-window transitions/TNS (see
`.rustmpeg/JOURNAL.md` wave-8/9); steady-state output is oracle-close.

Not yet implemented (registry `PENDING`): the remaining long tail of
codecs (Opus decoder, VVC, DCA XLL/EXSS, some float decoders, ...),
hardware acceleration, `libavdevice`, `ffplay`, network protocols, the
remaining muxers/demuxers and filters, and the full FATE runner. This is intentional incremental progress:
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
(Wave-1 pinned Gyan FFmpeg 9.1-full) when fixtures are captured; the
committed tests themselves are hermetic. Edition 2024, MSRV aligned with
the workspace `rust-version`. Lock discipline: one worker per crate/file
via `.rustmpeg/locks/` — see the manifest. Append decisions to
`.rustmpeg/JOURNAL.md`.

## License

LGPL-2.1-or-later, matching upstream FFmpeg.
