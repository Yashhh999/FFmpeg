# mjpegenc_huffman oracle data

`huffman_oracle.txt` was produced by compiling upstream
`libavcodec/mjpegenc_huffman.c` at FFmpeg commit
`6f15ff604593a812df10eb506960fe870557fc76` with gcc 15.2 (MSYS2) and feeding
it the synthetic `val_count` distributions listed in each `IN` line. `BITS`
and `VAL` are the outputs of `ff_mjpeg_encode_huffman_close()` for that input.

The C file needs `libavutil/avassert.h`, `libavutil/qsort.h` and
`FF_ARRAY_ELEMS`; the harness supplied small shims for those and a `main()`
that calls `ff_mjpeg_encode_huffman_init/increment/close`. The same cases are
asserted in Rust by `tests/oracle_img_batch9.rs` (`huffman_*` tests).

Note: upstream sorts the probability table with `qsort` (unstable). The Rust
port uses a stable sort; the recorded cases use distinct probabilities, so
both sorts agree.
