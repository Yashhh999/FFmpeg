# ctx_core_abi — AVFrame/AVPacket/error-code invariants

Inject into Agent-Core and any codec/format agent touching frame ownership.

## Error codes (libavutil/error.h, bit-exact)

- `AVERROR(e) = -(e)` for POSIX errno `e` (EDOM > 0 platforms); `AVUNERROR` inverts.
- Tag errors: `FFERRTAG(a,b,c,d) = -(MKTAG(a,b,c,d))`, `MKTAG = a | b<<8 | c<<16 | d<<24`
  (little-endian packing of the four chars as u8). E.g. `AVERROR_INVALIDDATA
  = -MKTAG('I','N','D','A')`. Constants are negative i32; Rust: `pub const X: i32`.
- `AVERROR_EOF`, `AVERROR_INVALIDDATA`, `AVERROR_BUG`, `AVERROR_BUFFER_TOO_SMALL`,
  `AVERROR_PATCHWELCOME`, `AVERROR_BSF/DECODER/DEMUXER/ENCODER/FILTER/MUXER/
  OPTION/PROTOCOL/STREAM_NOT_FOUND`, `AVERROR_EXPERIMENTAL=-0x2bb2afa8`,
  `AVERROR_INPUT_CHANGED=-0x636e6701`, `AVERROR_OUTPUT_CHANGED=-0x636e6702`,
  `AVERROR_HTTP_*` family.
- `av_strerror(errnum)` must return the exact upstream strings (error.c table)
  for tag errors, else fall back to `strerror(AVUNERROR(errnum))`-equivalent,
  else `"Error number %d occurred"`.
- C-facing helpers return `i32`; Rust internal APIs may use `Result<T, AvError>`
  but MUST map back to these exact i32 values at FFI/CLI boundaries.

## Buffers / frames (design contract)

- `AVBuffer` = atomic refcounted byte pool; `AVFrame`/`AVPacket` hold
  `Arc<AVBuffer>` (plus offsets). Clone = refcount bump only.
- Mutation requires `Arc::make_mut` (copy-on-write). Never clone pixel data
  between filter stages; negotiation guarantees ownership per pad.
- `AVFrame` fields that must exist from wave 0: `data[8]`/`buf[8]` views,
  `linesize[8]`, `width/height`, `nb_samples`, `format: i32` (AVPixelFormat /
  AVSampleFormat enum ints), `pts`, `pkt_duration`, `time_base: AVRational`.
- `AV_NOPTS_VALUE = i64::MIN`. Timestamps in i64 ticks of a time_base rational.

## Rationals & rescaling (libavutil/rational.*, mathematics.*)

- `AVRational { num: i32, den: i32 }`. `av_reduce` = continued-fraction
  reduction bounded by `max`; returns exactness flag. Port the C algorithm
  literally (a0/a1 convergents); do not substitute `num/gcd`.
- `av_rescale_rnd(a,b,c,rnd)`: returns `i64::MIN` on invalid args or overflow.
  Rounding modes: ZERO=0, INF=1, DOWN=2, UP=3, NEAR_INF=5, flag PASS_MINMAX=8192.
  Negative `a` recurses with flipped rounding bit: `rnd ^ ((rnd>>1)&1)`.
  The big-int fallback (b or c > i32::MAX) exists for a reason — port the
  C limb algorithm or use i128 with identical overflow sentinel behavior;
  results must be identical for ALL inputs, including overflow→i64::MIN.
- `av_compare_ts`, `av_compare_mod`, `av_rescale_q/q_rnd`, `av_rescale_delta`,
  `av_add_stable` follow the same literal-port rule.
- `av_d2q`: NaN→{0,0}; |d|>INT_MAX+3 → {±1,0}; else frexp-based. Rust
  `f64::frexp` does not exist — use `f64::to_bits` exponent extraction.

## Rules

- Every `unsafe` needs `// SAFETY:`. No `todo!()` in merged crates.
- Integer overflow in ports: `wrapping_*` where C wraps, `saturating_*` only
  where C saturates (`av_sat_add64`, `av_clip*`).
