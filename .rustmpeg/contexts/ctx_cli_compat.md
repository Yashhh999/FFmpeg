# ctx_cli_compat — fftools 1:1 CLI invariants

Inject into Agent-Core (cli crate) and Agent-Oracle.

## Option parsing (fftools/ffmpeg_opt.c, cmdutils.c)

- Global opts before `-i`: `-loglevel`, `-y/-n`, `-hide_banner`, `-benchmark`,
  `-stats`, `-v`/`-q`... Per-file opts attach to next input/output (stateful
  parser, NOT clap-style). Unknown option → `Unrecognized option '...'`
  + exit 1, matching upstream wording and exit codes.
- Output specifiers: `-map [spec]`, `-c[:type] codec`, `-b:v`, `-pix_fmt`,
  `-preset`, `-movflags`, `-metadata`, `-ss/-t/-to` (input vs output seeking
  semantics differ! Input `-ss` seeks demuxer; output `-ss` discards frames).
- Stream specifiers: `-map 0`, `-map 0:v`, `-map 0:1`, `-map -0:1` (negation),
  `[file:]stream_spec`. Selection order = map order; auto-selection picks
  best video/audio/subtitle per input when no `-map`.
- `-filter_complex "graph"` vs `-vf`/`-af` shorthand: `-vf` applies to every
  video output stream (with auto-inserted scale/aresample as needed).
- Codec names: native (`libx264` external vs `h264` native encoder),
  `copy` passthrough, short `-c` aliases (`-c:a`, `-c:s`). Unknown codec →
  `Unknown encoder 'x'` exit 1.

## Progress & logging output (observable behavior!)

- Banner (`ffmpeg version ... configuration: ...`) unless `-hide_banner`.
  Rustmpeg banner must print equivalent version/config lines (oracle tests
  usually use `-hide_banner`, but interactive parity matters).
- Status line: `frame= fps= q= SIZE= time= bitrate= speed=` with the exact
  field widths/spacing fftools uses, updated on `\r`. `-nostats`/`-loglevel`
  interactions preserved. `time=` uses elapsed media time (max output ts).
- Errors: `Error opening input file X.` / `Error opening output file Y.` /
  `Invalid data found when processing input` (via av_strerror) — exact strings.

## Exit codes

- 0 success; 1 options/IO errors; 255 on... (verify per-path in fftools/main).
  FATE harness compares exit codes. `ffmpeg -h` / `-help` / `-version`
  output formats ported from cmdutils (`print_usage`, `show_version`).

## Rules

- Parse like C: last option wins for scalars; accumulators (`-map`,
  `-metadata`) append. `-b:v 0` means lossless-ish per-codec semantics —
  pass through, don't reinterpret.
- Unit tests: feed argv vectors, assert parsed `InputFile`/`OutputFile`
  structs; integration tests shell out to the built binary vs oracle ffmpeg.
