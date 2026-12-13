# Rustmpeg — Global Manifest

Clean-room 1:1 Rust rewrite of FFmpeg. Goal: bit-exact parity with upstream
C behavior, zero memory-safety bugs in safe layers, superior-or-equal
throughput via `std::arch` SIMD and lock-free multithreading.

- Upstream pinned: `FFmpeg/FFmpeg@6f15ff604593a812df10eb506960fe870557fc76` (2026-12-14)
- Upstream tree: 11,836 files; 3,557 `.c` tracked in `PROGRESS.json` (3,466 in target libs + `compat`/`tools`); 420 asm kernels (non-test)
- Target repo: `Yashhh999/FFmpeg` (created 2026-12-14; this workspace pushes there)
- Oracle: system `ffmpeg` binary (FATE + differential hashes). Not installed on this host yet — see `ORACLE_MATRIX.md`.

## Crate topology

| Crate | Maps from | Status |
|---|---|---|
| `rustmpeg-util` | libavutil (225 .c) | IN_PROGRESS |
| `rustmpeg-bitstream` | libavcodec get/put_bits, vlc, golomb, cabac | IN_PROGRESS |
| `rustmpeg-simd` | libav* x86/arm asm kernels (420) | IN_PROGRESS |
| `rustmpeg-swresample` | libswresample (30 .c) | PENDING |
| `rustmpeg-swscale` | libswscale (91 .c) | PENDING |
| `rustmpeg-codec-core` | libavcodec traits/contexts | PENDING |
| `rustmpeg-codecs-*` | sharded decoders/encoders (1,677 .c) | PENDING |
| `rustmpeg-format-core` | libavformat traits/AVIO | PENDING |
| `rustmpeg-formats-*` | sharded mux/demux/protocols (633 .c) | PENDING |
| `rustmpeg-filter` | libavfilter (607 .c) | PENDING |
| `rustmpeg-device` | libavdevice (51 .c) | PENDING |
| `rustmpeg-ffi` | C-ABI drop-in layer | PENDING |
| `rustmpeg-cli` | fftools (32 .c): ffmpeg/ffprobe/ffplay | PENDING |

## Architectural invariants (non-negotiable)

1. **No stubs in merged code.** `DONE` in `PROGRESS.json` requires zero
   `todo!()`/`unimplemented!()`, `cargo test -p <crate>` green, and a
   differential oracle PASS (raw-frame MD5/CRC32, PTS/DTS, packet sizes).
2. **Bit-exact math.** C overflow semantics via `wrapping_*`/`saturating_*`;
   division/modulo sign behavior matched to C89 trunc-toward-zero (Rust
   already truncates — verify per site).
3. **Zero-copy buffers.** `AVFrame`/`AVPacket` use `Arc<AVBuffer>` pools with
   `make_mut` copy-on-write. Never clone pixel buffers across filter stages.
4. **CLI parity.** `rustmpeg-cli` parses `-i`, `-filter_complex`, `-map`,
   `-c:v`, `-b:v`, `-pix_fmt`, `-movflags`, ... identically to `ffmpeg_opt.c`.
5. **Unsafe quarantine.** `unsafe` only in `rustmpeg-simd` (intrinsics) and
   `rustmpeg-ffi`, each block carrying a `// SAFETY:` invariant comment.
6. **Lock discipline.** One agent per crate/file. `locks/lock_<module>.json`
   created before work, deleted on completion with PROGRESS+JOURNAL updates.

## Dependency graph

```
rustmpeg-util  <-  rustmpeg-bitstream  <-  everything
rustmpeg-util  <-  rustmpeg-simd       <-  codecs / swscale / swresample / filter
rustmpeg-util  <-  rustmpeg-swresample, rustmpeg-swscale
codec-core + codecs-*  <-  format-core + formats-*  <-  filter  <-  device
all of the above  <-  rustmpeg-cli (fftools)
rustmpeg-ffi  ->  wraps util/codec-core/format-core C ABI
```

## How to work this repo

1. Pick next `PENDING` entries in `.rustmpeg/PROGRESS.json` for your crate.
2. Acquire lock, read the domain context in `.rustmpeg/contexts/`, read the
   upstream C source (raw files under `upstream-refs/` for wave-0; fetch more
   via `gh api` / raw.githubusercontent.com — do NOT commit `upstream-refs/`).
3. Implement, `cargo test -p <crate>`, oracle-verify, update PROGRESS/JOURNAL,
   release lock, commit.
