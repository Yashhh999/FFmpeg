# ctx_bitstream — BitReader/BitWriter/Golomb/CABAC invariants

Inject into Agent-Core (bitstream crate) and every Agent-Codec.

## GetBitContext semantics (libavcodec/get_bits.h)

- Logical state: `{ buffer: &[u8], index: i32 (bits consumed), size_in_bits,
  size_in_bits_plus8 }`. Cache is a 32-bit window; next bit = MSB (BE) or LSB (LE).
- Checked mode (default): `index` clamps at `size_in_bits_plus8`; reads past
  the end return 0-filled bits and set no panic. Unchecked mode assumes the
  caller guarantees ≥8 bytes overread beyond `size_in_bits`.
- `get_bits(n)`: n in 0..=31 (32 via get_bits32 path). `get_sbits(n)`:
  sign-extends from bit n-1. `show_bits(n)`: peek without consuming.
  `skip_bits(n)`: advance; clamps at `size_in_bits_plus8` in checked mode.
- BE vs LE are distinct APIs (`get_bits_le`, `show_bits_le`, ...). Do not
  conflate: LE reader consumes LSB-first within each little-endian word.
- `init_get_bits`: `size_in_bits = 8*len`, `size_in_bits_plus8 = size_in_bits + 8`,
  index = 0. `init_get_bits_by_ref` copies the struct (for speculative parses).
- `get_bits_count()` = index. `get_bits_left()` = size_in_bits - index
  (may go negative by up to 8 after clamping reads — preserve).

## PutBitContext semantics (libavcodec/put_bits.h)

- State: `{ bit_buf: u32/u64, bit_left, buf_ptr, buf_end }`, `BUF_BITS` = 64 when
  `MIN_CACHE_BITS == 64`-style config else 32. Rustmpeg default: 64-bit buffer
  (matches `put_bits64` semantics); BE writer accumulates MSB-first.
- `put_bits(n, v)`: n ≤ 31; wider via put_bits32/63/64. Values masked to n bits
  (`av_zero_extend`). Buffer-too-small in C logs fatal + asserts; Rust MUST
  return/track an error state instead of writing OOB (safe layer).
- `flush_put_bits`: zero-pad to byte boundary, reset bit_left = BUF_BITS.
- `put_bits_count()` = bytes_written*8 + (BUF_BITS - bit_left).
- `align_put_bits`: pad with 0 to next byte. `skip_put_bits/skip_put_bytes`
  reserve space without writing (caller fills later).

## Golomb / Exp-Golomb (libavcodec/golomb.h)

- `get_ue_golomb`: count leading zeros via `get_bits1` loop or table;
  value = (1<<leading) - 1 + read(leading). Signed variants map via
  `(code_num+1)/2` with sign from LSB. Overread must behave as 0-bits.
- `get_ue_golomb_long`: caps leading zeros; on cap returns overread value
  exactly as C does (port literally, including the `error:` label behavior).

## VLC (libavcodec/vlc.c)

- Two-level tables: `vlc->bits`, table sized `1<<bits`, entries pack
  `{code, len, is_partial}`. `get_vlc2`: peek `nbits`, if partial load subtable.
  Port table construction (build_table) exactly — codes sorted by symbol then
  length; partial entries get `is_partial=1` and index into subtable.
- `get_vlc2_e` returns AVERROR_INVALIDDATA on missing code (n==-1 entry).

## CABAC / range coders

- Range coder state: `{ low: u32, range: u32, coders: [u32; 64] }` style; decode
  tables `ff_h264_cabac_tables` etc. Bit-exactness of probability adaptation
  (`trans_idx` tables) is mandatory — copy tables, don't recompute cleverly.

## Rules

- No panics on malformed input, ever. Overread = zeros (reader) / error flag
  (writer overflow). Fuzz targets must survive arbitrary bytes.
- Bit-order bugs are the #1 defect class: every codec test MUST include a
  golden byte-vector round-trip (write then read back + fixed bytes).
