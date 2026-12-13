# Rustmpeg

A clean-room, 1:1 Rust rewrite of the entire FFmpeg codebase
(`libavutil`, `libavcodec`, `libavformat`, `libavfilter`, `libswscale`,
`libswresample`, `libavdevice`, and the `fftools` CLI), targeting
**bit-exact parity** with upstream FFmpeg C behavior, zero memory-safety
bugs in safe layers, and superior-or-equal throughput via `std::arch`
SIMD intrinsics (AVX2 / AVX-512 / NEON) and lock-free multithreading.

Upstream pinned at `FFmpeg/FFmpeg@6f15ff6`
(2026-12-14). Registry of all 3,977 tracked files (3,557 C + 420 asm):
[`.rustmpeg/PROGRESS.json`](.rustmpeg/PROGRESS.json).

## Status

| Crate | Maps from | Tests |
|---|---|---|
| `rustmpeg-util` | libavutil | 31 passing — AVERROR + `av_strerror`, `AVRational`/`av_reduce`/`av_d2q`, `av_rescale_*` (bit-exact incl. overflow sentinels), CRC (all 8 standard tables), CPU dispatch, `Arc`-pooled `AVFrame`/`AVPacket` |
| `rustmpeg-bitstream` | libavcodec get/put_bits, golomb | 16 passing — BE/LE readers & writers with upstream cache/clamp semantics, Exp-Golomb (ue/se/long/interleaved/dirac) with verbatim tables |
| `rustmpeg-simd` | libav* asm kernels | 5 passing — runtime dispatch + scalar-verified AVX2 kernels (invert, SAD, average) |

Workspace total: **52 tests passing**. Differential verification against a
system `ffmpeg` binary (FATE oracle) is blocked on installing the oracle
binary — see [`.rustmpeg/ORACLE_MATRIX.md`](.rustmpeg/ORACLE_MATRIX.md);
until then every module is verified against upstream-derived known-answer
vectors and round-trip properties.

## Architecture

See [`.rustmpeg/MANIFEST.md`](.rustmpeg/MANIFEST.md) for the crate map,
dependency graph, and the non-negotiable engineering invariants
(no stubs in merged code, bit-exact integer math, zero-copy frame pools,
CLI flag parity, unsafe quarantined to `rustmpeg-simd`/`rustmpeg-ffi`
with `// SAFETY:` comments).

Domain contexts for contributors/agents live in
[`.rustmpeg/contexts/`](.rustmpeg/contexts/):
`ctx_core_abi`, `ctx_bitstream`, `ctx_simd_asm`, `ctx_format_mux`,
`ctx_filter_graph`, `ctx_cli_compat`.

## Develop

```bash
cargo test --workspace
cargo test -p rustmpeg-util
```

Edition 2024, MSRV aligned with the workspace `rust-version`.
Lock discipline: one worker per crate/file via `.rustmpeg/locks/` —
see the manifest. Append decisions to `.rustmpeg/JOURNAL.md`.

## License

LGPL-2.1-or-later, matching upstream FFmpeg.
