# ctx_simd_asm — assembly → std::arch intrinsics mapping

Inject into every Agent-Assembly and any Agent-Codec writing DSP kernels.

## Runtime dispatch contract

- Detect once via `std::is_x86_feature_detected!` (avx2, avx512f, avx512bw,
  bmi2, fma, sse4.1, ssse3, popcnt, aes) / ARM NEON methods; cache in `OnceLock`.
- Mirror FFmpeg CPU flag semantics (libavutil/cpu.h): flags are a bitmask;
  `av_force_cpu_flags`/`av_set_cpu_flags_mask` can mask features off. Dispatch
  must respect the mask (tests use it to force the C path).
- Every kernel: scalar reference impl (always correct, used by tests) +
  optional SIMD impls. Scalar fallback is NOT a stub — it is the oracle.
- `#[target_feature(enable = "avx2")]` on every SIMD fn; callers check detected
  features. Unsafe contained in `rustmpeg-simd` with `// SAFETY:` comments.

## Translation rules (x86 asm → Rust intrinsics)

| asm | Rust |
|---|---|
| `movdqa/movdqu` load | `_mm_loadu_si128` / `_mm256_loadu_si256` (unaligned-safe) |
| `paddb/w/d/q`, `psub*` | `_mm256_add_epi16` etc. (wrapping = C asm wrapping) |
| `pmaddwd`, `pmulhuw`, `pmullw` | `_mm256_madd_epi16`, `_mm256_mulhi_epu16`, `_mm256_mullo_epi16` |
| `pavgw/b` | `_mm256_avg_epu16` |
| `packsswb/uswb` | `_mm256_packs_epi16` / `_mm256_packus_epi16` (saturating like asm) |
| `pshufb` | `_mm256_shuffle_epi8` |
| `psadbw` | `_mm256_sad_epu8` |
| saturating add/sub | `_mm256_adds_epu8` / `_mm256_subs_epu8` |
| shifts | `_mm256_slli_epi32` etc. (per-lane counts; variable shift = `_mm256_sllv_*` AVX2) |
| horizontal ops | `_mm256_hadd_*` sparingly; prefer shuffles (hadd is slow) |
| `crc32` instruction | `_mm_crc32_u64` (matches libavutil x86 crc path) |
| `popcnt` | `_mm_popcnt_u32/u64` |

- Overflow: asm integer ops wrap two's-complement; intrinsics do the same.
  Scalar refs MUST use `wrapping_add` etc. to match bit-for-bit.
- Loop tails: asm kernels process 16/32-byte blocks + scalar tail. Reproduce
  the tail handling EXACTLY (tests probe odd sizes 1,3,7,15,17,31,33,...).
- Alignment: FFmpeg asm assumes ≥16B (often 32B) alignment on some paths
  (`movdqa`!). Rust intrinsics use unaligned loads everywhere; results are
  identical, performance equal-or-better on modern CPUs. Never emit aligned
  loads on arbitrary frame pointers.

## NEON mapping

- `vld1q`→`core::arch::aarch64::vld1q_u8`; `vaddq`→`vaddq_u8`; `vqaddq`→
  `vqaddq_u8` (saturating); `vmulq` float→`vmulq_f32`; `vpaddlq`→`vpaddlq_u16`;
  `vqtbl1q`→`vtbl1q_u8`; pairwise `vpaddq`→`vpaddq`. Detection:
  `std::arch::is_aarch64_feature_detected!("neon")`.

## Verification

- Each kernel ships: (a) scalar-vs-SIMD equality test over random + edge
  buffers (if SIMD detected), (b) known-answer vectors from FATE where
  available, (c) `cargo test -p rustmpeg-simd` green on scalar-only builds
  (`RUSTFLAGS` without target-cpu=native still passes).
- Benchmark harness note (future): criterion benches per kernel vs C build.
