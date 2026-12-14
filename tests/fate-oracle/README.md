# FATE oracle harness

Differential verification of `rustmpeg-cli` / crate decoders against the
system `ffmpeg` (pinned: Gyan FFmpeg 9.1-full on the dev host; contract in
`.rustmpeg/ORACLE_MATRIX.md`):

1. Identical argv to both binaries.
2. Compare exit code, stderr error tag, decoded `framemd5` hashes, and
   packet PTS/DTS/duration/size side data.

Current state: per-crate oracle tests live next to each crate
(`crates/*/tests/oracle_*.rs`) — WAV payload byte-equality, PNG Adam7,
Matroska bidirectional, ADPCM sample-exact, FLAC sample-exact, MJPEG
Y-plane tolerance, MP4 demux/mux via oracle ffprobe, CLI transcode
payload equality. A unified FATE-suite runner (upstream `tests/fate/*.mak`
vectors) is not yet implemented; registry entries are only marked `DONE`
once their in-crate oracle/KAT tests pass (see `.rustmpeg/PROGRESS.json`).
