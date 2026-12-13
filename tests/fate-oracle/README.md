# FATE oracle harness (placeholder until rustmpeg-cli lands)

Differential runner comparing `rustmpeg-cli` output against system
`ffmpeg` (see `.rustmpeg/ORACLE_MATRIX.md` for the contract):

1. Identical argv to both binaries.
2. Compare exit code, stderr error tag, decoded `framemd5` hashes,
   and packet PTS/DTS/duration/size side data.

Blocked on: (a) system `ffmpeg` installed on the host
(`winget install Gyan.FFmpeg`), (b) `rustmpeg-cli` crate.
Wave-0 verification currently lives in-crate as known-answer tests
derived from upstream C sources.
