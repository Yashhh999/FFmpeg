# ctx_format_mux — demuxer/muxer/AVIO invariants

Inject into every Agent-Format.

## Core contracts (libavformat)

- `AVPacket { buf, data, size, pts, dts, duration, stream_index, flags
  (KEYFRAME=0x1, CORRUPT=0x2, DISCARD=0x4, TRUSTED=0x8, DISPOSABLE=0x10),
  pos, time_base }`. Timestamps are i64 in stream time_base; `AV_NOPTS_VALUE`
  (i64::MIN) = unknown. Rescaling ONLY via `av_rescale_q` family.
- `AVIOContext`: buffered reader/writer with `read_packet`/`write_packet`
  vtable, `seek` (whence: SEEK_SET/CUR/END/ABS/C_FORCE), `tell` = bytes read
  minus buffered unread. Implement `Read`/`Write`/`Seek` adapters faithfully;
  EOF reads return 0 bytes, never panic on short reads.
- Demuxer state machine: probe (score ≥ some threshold to win) → read_header
  → read_packet loop → read_seek/read_trailer. Probe scoring must match
  upstream heuristics per format or files misdetect.
- Muxer: write_header → write_packet (interleaving queue by DTS) →
  write_trailer. Interleave queue behavior (av_interleaved_write_frame)
  is observable in output packet order — port it, don't approximate.
- `AVStream` carries `index`, `id`, `time_base`, `avg_frame_rate`,
  `r_frame_rate`, `codecpar`, duration estimate. `framerate` strings parse
  via AVRational ("30000/1001").

## Timebase math traps

- `av_rescale_q` with PASS_MINMAX for NOPTS passthrough in mux paths.
- Stream vs container time_base conversions: never multiply i64 timestamps
  by rationals directly; always `av_rescale_q_rnd` (overflow semantics matter).
- DTS monotonicity: muxers clamp/reorder; demuxers expose raw DTS. Encoders
  output in decode order with delay (B-frame reordering) — packet `dts`
  handling in CLI must mirror fftools (`do_stream_out`, encoder delay queue).

## Protocols (libavformat/*proto.c, file.c, http.c...)

- URL parsing: `scheme://[auth@]host[:port]/path?query`, `file:` oddities
  (Windows drive letters, `pipe:0/1`), sub-protocols (`crypto:`, `concat:`).
- HTTP: redirects (≤20), Range resume, `icy-` metadata stripping.
- Tests must cover offline protocols first (file/pipe/data/crypto); network
  protocols tested against loopback servers only.

## Rules

- Byte-exact mux output is required for deterministic muxers (md5 of file).
  Box/table ordering, reserved zero fields, and padding MUST match upstream.
- Unknown/seekable flags: `AVFMT_BITEXACT` affects encoder headers (e.g.
  Lavc version strings) — CLI must honor it identically.
