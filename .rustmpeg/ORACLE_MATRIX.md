# Oracle Matrix — differential verification vs upstream ffmpeg

Ground truth: system `ffmpeg` binary + upstream FATE suite
(`tests/fate/*.mak`, 6,382 files under `tests/`).

## Status

| Vector set | Needs system ffmpeg? | Status |
|---|---|---|
| Wave-0 KATs (error strings, rational, rescale, CRC, bitstream golden bytes) | No — values derived from upstream C source + published CRC check values | **PASS** (52 tests green, 2026-12-14) |
| Per-crate oracle tests vs system ffmpeg 9.1 (installed Wave-1) | Yes | **PASS** for implemented modules: WAV payload byte-equal, PNG/Adam7 exact, Matroska bidirectional, ADPCM sample-exact, FLAC sample-exact, MJPEG Y≤6, MP4 via oracle ffprobe (`.rustmpeg/JOURNAL.md` waves 1–11) |
| Unified FATE-suite runner (`tests/fate/*.mak` vectors, framemd5) | Yes | NOT YET IMPLEMENTED — per-crate oracle tests stand in until then |

## Install oracle ffmpeg (Windows host)

```powershell
winget install Gyan.FFmpeg
# or: choco install ffmpeg
# then in a NEW shell: ffmpeg -version
```

Verify: `ffmpeg -version` must print a build; record version + configure flags
here (`ffmpeg -buildconf`). Note: FATE pass/fail can depend on configure
options — pin the exact oracle build in CI.

## Harness contract (tests/fate-oracle/)

For each vector: run upstream `ffmpeg` and `rustmpeg-cli` with identical argv,
then compare:

1. Exit code + stderr error tag (`[xxx @ ...] ...: Invalid data...` class).
2. Decoded raw streams: MD5 per frame (`framemd5` muxer / `-f framemd5`).
3. Packet side data: PTS/DTS/duration/pos/size (`ffprobe -show_packets`).
4. Encoded output: byte-identical for deterministic encoders; otherwise
   framemd5 of decoded output must match.

## Wave-0 known-answer vectors (implemented in-crate tests)

- `AVERROR_INVALIDDATA` string = "Invalid data found when processing input";
  numeric value = `-(MKTAG('I','N','D','A'))` (little-endian tag packing).
- `av_reduce(2/4, max=INT_MAX)` → `1/2` exact=1; `av_rescale_rnd` overflow → `i64::MIN`;
  `AV_ROUND_PASS_MINMAX` passes `i64::MIN/MAX` through untouched.
- CRC-32-IEEE (non-reflected, init 0) of `"123456789"` verified by split-input
  invariance + upstream table spot-checks; CRC-32-IEEE_LE of `"123456789"`
  with init `0xFFFFFFFF` and final XOR `0xFFFFFFFF` = standard `0xCBF43926`.
- BitWriter BE: `put_bits(3, 0b101); flush` → byte `0xA0`; LE writer mirrors C.
- BitReader reads past end yield 0-fill (cache semantics) and clamp index at
  `size_in_bits_plus8` when checked mode is on.
- FFmpeg `se` Exp-Golomb mapping is positive-first (`0,1,-1,2,-2,...`),
  unlike H.264 — verified against `ff_se_golomb_vlc_code` table.
