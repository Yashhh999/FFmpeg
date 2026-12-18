//! VLC decode tables — port of `libavcodec/vlc.c` (`ff_init_vlc` /
//! modern `ff_vlc_init_sparse` / `ff_vlc_init_from_lengths`) and the
//! `get_vlc2` macro in `libavcodec/get_bits.h`.
//!
//! # Table format (upstream `VLCElem { sym, len }`)
//!
//! One flat table. The first level has `1 << bits` entries where `bits`
//! is the `nb_bits` passed at init (capped at 16 internally, see below).
//! Each entry is one of:
//!
//! - terminal: `len > 0`, `sym` = symbol, `len` = code bits remaining
//!   from this level (upstream level-relative length: `GET_VLC`
//!   skips each ancestor level, then this many); the entry is
//!   replicated over every peek pattern sharing the code.
//! - partial: `len < 0`, `sym` = offset of the subtable in the flat
//!   table, `len = -(subtable bits)`. This is exactly the upstream
//!   `GET_VLC` convention (`idx = SHOW_UBITS(nb_bits) + code`).
//! - invalid: `len == 0`, `sym == -1` (upstream fills unused slots with
//!   `sym = -1`; `get_vlc2` then returns -1 and consumes nothing).
//!
//! # Structural differences from upstream (documented, decode-identical)
//!
//! - The root is capped at 16 bits (`1 << nb_bits` for any `nb_bits`
//!   up to 16, as upstream). `nb_bits` in 17..=32 is accepted but the
//!   first level actually used is 16 bits, with longer codes reached
//!   through subtable levels. Upstream would allocate a flat
//!   `1 << nb_bits` root. Decode results are identical; callers that
//!   pass `nb_bits > 16` to `get_vlc2` must pass a `max_depth` that
//!   covers the extra level (the upstream checkerboard formula
//!   `(max_len + bits - 1) / bits` can yield 1 there — use
//!   [`VlcTable::decode`], which derives levels from the table, or
//!   [`VlcTable::max_depth`]).
//! - Each subtable uses at most 16 bits; codes needing more descend
//!   another level. Upstream sizes a subtable to the longest code in
//!   its group in one step and `GET_VLC` hardcodes at most 3 lookups.
//!   With the usual `nb_bits = 9` (JPEG/MJPEG, see
//!   `get_vlc2(..., 9, 2)` in mjpegdec) both layouts coincide:
//!   root 9 + one subtable of <= 7 bits for <= 16-bit codes.
//! - On an invalid code this port rewinds the reader to the entry
//!   position. Upstream leaves the position undefined for
//!   `max_depth > 1` (and consumes nothing for `max_depth == 1`,
//!   which we match). Success paths consume exactly the code length,
//!   identical to `GET_VLC`.
//! - Sparse `codes[i]` must fit in `bits[i]` bits; upstream truncates
//!   excess high bits via the 32-bit shift. A too-wide code is
//!   rejected with `AVERROR_INVALIDDATA` here (no legitimate table
//!   carries such codes).
//! - Big-endian readers only (`show_bits`), matching this crate's
//!   default `GetBitContext`. Upstream `VLC_INIT_INPUT_LE` /
//!   `VLC_INIT_OUTPUT_LE` bit-reversal is not ported.
//!
//! # Init semantics shared with upstream
//!
//! - `nb_bits <= 0` (or `> 32`) -> `AVERROR_INVALIDDATA`.
//! - Code lengths of 0 are skipped; lengths outside 1..=32 -> error.
//! - Oversubscribed tables (Kraft sum > 1, duplicate codes, or a code
//!   that is a prefix of another) -> `AVERROR_INVALIDDATA`.
//! - Incomplete tables are accepted; unused slots decode as invalid.
//! - `init_from_lengths`: lengths/symbols are consumed **in input
//!   order** ("left nodes in the corresponding tree first", i.e.
//!   canonical code order) and codes are assigned canonically — the
//!   input is *not* sorted. `len == 0` skips the entry, `len < 0`
//!   reserves an open subtree of length `-len` that decodes invalid
//!   (upstream incomplete-tree marker). `offset` is added to every
//!   emitted symbol, as upstream.
//! - Sparse init: `bits[i]`/`codes[i]`/`symbols[i]` are index-aligned;
//!   without a symbols array the symbol is the index `i` itself
//!   (classic `ff_init_vlc` behaviour).

use crate::reader::GetBitContext;
use crate::writer::PutBitContext;
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use std::collections::BTreeMap;

/// First-level bits used by JPEG/MJPEG static VLCs
/// (`get_vlc2(s, table, 9, 2)` in mjpegdec.c).
pub const VLC_DEFAULT_BITS: i32 = 9;

/// Maximum code length accepted (upstream tables are at most 32 bits).
pub const VLC_MAX_CODEBITS: i32 = 32;

/// Internal cap on first-level and per-subtable bits (see module docs).
const MAX_LEVEL_BITS: i32 = 16;

/// One `VLCElem` of the flat decode table (upstream `{ sym, len }`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VlcElem {
    /// Symbol for terminal entries; subtable offset for partial
    /// entries (`len < 0`); -1 for invalid entries.
    pub sym: i32,
    /// Remaining code length from this level for terminal entries,
    /// `-subtable_bits` for partial entries, 0 for invalid entries.
    pub len: i32,
}

impl VlcElem {
    /// Terminal entry: decode returns `sym`, consuming `len` bits.
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.len > 0
    }

    /// Partial entry: descend into the subtable at offset `sym`
    /// after peeking `-len` more bits.
    #[inline]
    pub const fn is_partial(&self) -> bool {
        self.len < 0
    }

    /// Invalid entry (`get_vlc2` returns -1 on these).
    #[inline]
    pub const fn is_invalid(&self) -> bool {
        self.len == 0
    }
}

/// Unused-slot filler, upstream `sym = -1, len = 0`.
pub const VLC_INVALID_ELEM: VlcElem = VlcElem { sym: -1, len: 0 };

/// One valid input code (kept for encode-side lookup, [`VlcTable::code_of`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VlcCode {
    pub sym: i32,
    pub len: i32,
    /// Codeword right-aligned in its low `len` bits (MSB = first bit).
    pub code: u32,
}

/// A built two-level (multi-level in general) VLC decode table.
/// Mirrors upstream `struct VLC { int bits; VLCElem *table; }`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VlcTable {
    /// First-level bits actually used (see module docs on the cap).
    bits: i32,
    table: Vec<VlcElem>,
    max_len: i32,
    entries: Vec<VlcCode>,
}

/// Work item during construction: remaining code/length at some level.
#[derive(Clone, Copy)]
struct Rem {
    sym: i32,
    rem_len: i32,
    rem_code: u32,
}

impl VlcTable {
    /// All-invalid table of `1 << nb_bits` entries (zero-init analogue).
    /// `nb_bits` is validated like every other constructor.
    pub fn empty(nb_bits: i32) -> Result<Self, i32> {
        build(nb_bits, &[])
    }

    /// Classic `ff_init_vlc`: explicit `(bits[], codes[])`, symbol of
    /// entry `i` is `i` itself. `bits[i] == 0` entries are skipped.
    pub fn init_from_codes(nb_bits: i32, bits: &[u8], codes: &[u32]) -> Result<Self, i32> {
        Self::init_sparse(nb_bits, bits, codes, None)
    }

    /// `ff_vlc_init_sparse`: explicit codes plus optional symbols.
    /// `symbols == None` means symbols are the entry indices.
    pub fn init_sparse(
        nb_bits: i32,
        bits: &[u8],
        codes: &[u32],
        symbols: Option<&[i32]>,
    ) -> Result<Self, i32> {
        if bits.len() != codes.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        if let Some(syms) = symbols {
            if syms.len() != bits.len() {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let mut items: Vec<VlcCode> = Vec::with_capacity(bits.len());
        for (i, (&len, &code)) in bits.iter().zip(codes.iter()).enumerate() {
            if len == 0 {
                continue; // upstream: entries == 0 are skipped
            }
            if len as i32 > VLC_MAX_CODEBITS {
                return Err(AVERROR_INVALIDDATA);
            }
            let sym = symbols.map_or(i as i32, |s| s[i]);
            items.push(VlcCode {
                sym,
                len: len as i32,
                code,
            });
        }
        build(nb_bits, &items)
    }

    /// `ff_vlc_init_sparse` with `VLC_INIT_LE` (= INPUT_LE|OUTPUT_LE):
    /// INPUT bitswaps the code, OUTPUT bitswaps again at placement, so
    /// the net root index of codeword `c` (len L) is `c` itself with
    /// stride `1 << L` replication — i.e. slot indices whose low L bits
    /// equal `c`, matching SHOW_UBITS_LE (first stream bit at bit 0).
    /// Root-only: codes longer than `nb_bits` are rejected (upstream
    /// subtables under LE use the same identity recursively; current
    /// LE consumers — ASV2 — have max len == nb_bits).
    pub fn init_sparse_le(
        nb_bits: i32,
        bits: &[u8],
        codes: &[u32],
        symbols: Option<&[i32]>,
    ) -> Result<Self, i32> {
        if bits.len() != codes.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        if let Some(syms) = symbols {
            if syms.len() != bits.len() {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if !(1..=VLC_MAX_CODEBITS).contains(&nb_bits) {
            return Err(AVERROR_INVALIDDATA);
        }
        let root_size = 1usize << nb_bits as u32;
        let mut table = vec![VLC_INVALID_ELEM; root_size];
        let mut entries: Vec<VlcCode> = Vec::new();
        for (i, (&len, &code)) in bits.iter().zip(codes.iter()).enumerate() {
            if len == 0 {
                continue;
            }
            let l = len as i32;
            if l > nb_bits {
                return Err(AVERROR_INVALIDDATA);
            }
            if (code as u64) >= (1u64 << l as u32) {
                return Err(AVERROR_INVALIDDATA);
            }
            let sym = symbols.map_or(i as i32, |s| s[i]);
            entries.push(VlcCode { sym, len: l, code });
            let mut slot = code as usize;
            while slot < root_size {
                if table[slot].len != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                table[slot] = VlcElem { sym, len: l };
                slot += 1usize << l as u32;
            }
        }
        let max_len = entries.iter().map(|e| e.len).max().unwrap_or(0);
        Ok(VlcTable {
            bits: nb_bits,
            table,
            max_len,
            entries,
        })
    }

    /// `get_vlc2` for LE readers: index = SHOW_UBITS_LE(level_bits).
    /// Max depth 1 semantics like upstream `asv2_get_vlc2`
    /// (single-level lookup; the tables used this way fit one level).
    pub fn get_vlc2_le(&self, gb: &mut GetBitContext) -> i32 {
        if self.table.is_empty() {
            return -1;
        }
        let idx = gb.show_bits_le(self.bits) as usize;
        let elem = match self.table.get(idx) {
            Some(e) => *e,
            None => return -1,
        };
        if elem.len <= 0 {
            return -1;
        }
        gb.skip_bits(elem.len);
        elem.sym
    }

    /// `get_vlc2` over a little-endian reader with subtable descent
    /// (`SHOW_UBITS_LE` + `GET_VLC` semantics, i.e. `VLC_INIT_OUTPUT_LE`
    /// tables). On failure the reader is rewound (as [`Self::get_vlc2`]).
    pub fn get_vlc2_le_depth(&self, gb: &mut GetBitContext, max_depth: i32) -> i32 {
        if max_depth < 1 || self.table.is_empty() {
            return -1;
        }
        let start = gb.get_bits_count();
        let mut base: usize = 0;
        let mut level_bits: i32 = self.bits;
        let mut lookups: i32 = 0;
        loop {
            lookups += 1;
            if !(1..=32).contains(&level_bits) {
                gb.skip_bits_long(start - gb.get_bits_count());
                return -1;
            }
            let idx = gb.show_bits_le(level_bits) as usize;
            let elem = match self.table.get(base.wrapping_add(idx)) {
                Some(e) => *e,
                None => {
                    gb.skip_bits_long(start - gb.get_bits_count());
                    return -1;
                }
            };
            if elem.len > 0 {
                gb.skip_bits(elem.len);
                return elem.sym;
            }
            if elem.len == 0 || lookups >= max_depth {
                gb.skip_bits_long(start - gb.get_bits_count());
                return -1;
            }
            gb.skip_bits(level_bits);
            base = elem.sym as usize;
            level_bits = -elem.len;
        }
    }

    /// `ff_vlc_init_from_lengths`: canonical codes are derived from
    /// `lens` **in input order** (upstream requires "left nodes in the
    /// corresponding tree first" — do not sort). `len == 0` skips,
    /// `len < 0` reserves an open (invalid) subtree of length `-len`.
    /// `symbols == None` uses entry indices; `offset` is added to all
    /// emitted symbols.
    pub fn init_from_lengths(
        nb_bits: i32,
        lens: &[i8],
        symbols: Option<&[i32]>,
        offset: i32,
    ) -> Result<Self, i32> {
        if !(1..=VLC_MAX_CODEBITS).contains(&nb_bits) {
            return Err(AVERROR_INVALIDDATA);
        }
        if let Some(syms) = symbols {
            if syms.len() != lens.len() {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let mut items: Vec<VlcCode> = Vec::with_capacity(lens.len());
        // Canonical assignment in input order (upstream algorithm):
        // align the running code to each entry's depth, emit, advance.
        let mut code: u64 = 0;
        let mut prev_len: i32 = 0;
        for (i, &l) in lens.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let d = (l as i32).abs();
            if d > VLC_MAX_CODEBITS {
                return Err(AVERROR_INVALIDDATA);
            }
            if d > prev_len {
                code <<= (d - prev_len) as u32;
            } else if d < prev_len {
                code >>= (prev_len - d) as u32;
            }
            if code >= (1u64 << d) {
                // Overfull: more codes than the depth admits.
                return Err(AVERROR_INVALIDDATA);
            }
            if l > 0 {
                let base = symbols.map_or(i as i32, |s| s[i]);
                items.push(VlcCode {
                    sym: base.wrapping_add(offset),
                    len: d,
                    code: code as u32,
                });
            }
            code += 1;
            prev_len = d;
        }
        build(nb_bits, &items)
    }

    /// JPEG/MJPEG Huffman table from the `bits[17]` count array and
    /// `vals[]` symbol array (`jpegtabs.h` layout: `bits[0]` unused,
    /// `bits[L]` = number of codes of length `L`), as in upstream
    /// `ff_mjpeg_build_vlc`; built via [`Self::init_from_lengths`] at
    /// the caller-supplied `nb_bits` (9 for MJPEG).
    pub fn from_jpeg_huffman(nb_bits: i32, bits: &[u8], vals: &[i32]) -> Result<Self, i32> {
        let total: usize = bits.iter().map(|&c| c as usize).sum();
        if total != vals.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut lens: Vec<i8> = Vec::with_capacity(vals.len());
        for (len, &count) in bits.iter().enumerate().skip(1) {
            for _ in 0..count {
                if len > i8::MAX as usize {
                    return Err(AVERROR_INVALIDDATA);
                }
                lens.push(len as i8);
            }
        }
        Self::init_from_lengths(nb_bits, &lens, Some(vals), 0)
    }

    /// First-level bits actually used (upstream `vlc->bits`).
    #[inline]
    pub const fn bits(&self) -> i32 {
        self.bits
    }

    /// The flat `VLCElem` table (upstream `vlc->table`).
    #[inline]
    pub fn table(&self) -> &[VlcElem] {
        &self.table
    }

    /// Table size including subtables (upstream `vlc->table_size`).
    #[inline]
    pub fn table_size(&self) -> i32 {
        self.table.len() as i32
    }

    /// Longest code length in the table (0 for an empty table).
    #[inline]
    pub const fn max_len(&self) -> i32 {
        self.max_len
    }

    /// Valid input codes in input order (encode-side data).
    #[inline]
    pub fn entries(&self) -> &[VlcCode] {
        &self.entries
    }

    /// `(code, len)` of the first entry carrying `sym`, if any.
    /// Encode-side convenience; upstream encoders keep separate tables.
    pub fn code_of(&self, sym: i32) -> Option<(u32, i32)> {
        self.entries
            .iter()
            .find(|e| e.sym == sym)
            .map(|e| (e.code, e.len))
    }

    /// Write `sym`'s codeword (first matching entry). Returns false
    /// without writing when the symbol has no code.
    pub fn put_vlc(&self, pb: &mut PutBitContext, sym: i32) -> bool {
        match self.code_of(sym) {
            Some((code, len)) => {
                pb.put_bits(len, code as u64);
                true
            }
            None => false,
        }
    }

    /// Upstream `max_depth = (max_vlc_length + bits - 1) / bits`
    /// evaluated for this table's actual first-level bits.
    #[inline]
    pub fn max_depth(&self) -> i32 {
        vlc_max_depth(self.bits, self.max_len)
    }

    /// `get_vlc2` — decode one symbol, upstream semantics: returns the
    /// symbol, or -1 when no code matches within `max_depth` table
    /// lookups. On failure the reader position is restored (upstream
    /// consumes nothing for `max_depth == 1`; see module docs).
    pub fn get_vlc2(&self, gb: &mut GetBitContext, max_depth: i32) -> i32 {
        match self.decode_inner(gb, max_depth, self.max_len) {
            Some((sym, _)) => sym,
            None => -1,
        }
    }

    /// `get_vlc2_e` — fallible `get_vlc2`: `AVERROR_INVALIDDATA` when
    /// no code matches within `max_depth` lookups.
    pub fn get_vlc2_e(&self, gb: &mut GetBitContext, max_depth: i32) -> Result<i32, i32> {
        match self.decode_inner(gb, max_depth, self.max_len) {
            Some((sym, _)) => Ok(sym),
            None => Err(AVERROR_INVALIDDATA),
        }
    }

    /// Decode one symbol as `Option<(symbol, len)>`: peeks level by
    /// level and returns the match iff its length is `<= maxbits`.
    /// The lookup depth is derived from the table itself, so this is
    /// the form to prefer when `nb_bits` was capped (see module
    /// docs). `maxbits <= 0` yields `None` without consuming; on any
    /// failure the reader position is restored.
    pub fn decode(&self, gb: &mut GetBitContext, maxbits: i32) -> Option<(i32, i32)> {
        if maxbits <= 0 {
            return None;
        }
        self.decode_inner(gb, i32::MAX, maxbits)
    }

    fn decode_inner(
        &self,
        gb: &mut GetBitContext,
        max_depth: i32,
        max_len_limit: i32,
    ) -> Option<(i32, i32)> {
        if max_depth < 1 || self.table.is_empty() {
            return None;
        }
        let start = gb.get_bits_count();
        let mut base: usize = 0;
        let mut level_bits: i32 = self.bits;
        let mut lookups: i32 = 0;
        // Bits skipped by ancestor-level descents; a terminal entry's
        // len is level-relative, so the full code length is this
        // accumulated sum plus elem.len (upstream GET_VLC accounting).
        let mut consumed: i32 = 0;
        loop {
            lookups += 1;
            if !(1..=32).contains(&level_bits) {
                gb.skip_bits_long(start - gb.get_bits_count());
                return None;
            }
            let idx = gb.show_bits(level_bits) as usize;
            let elem = match self.table.get(base.wrapping_add(idx)) {
                Some(e) => *e,
                None => {
                    gb.skip_bits_long(start - gb.get_bits_count());
                    return None;
                }
            };
            if elem.len > 0 {
                let total_len = consumed + elem.len;
                if total_len > max_len_limit {
                    gb.skip_bits_long(start - gb.get_bits_count());
                    return None;
                }
                gb.skip_bits(elem.len);
                return Some((elem.sym, total_len));
            }
            if elem.len == 0 || lookups >= max_depth {
                // Invalid slot, or partial entry with no depth left
                // (upstream leaves the latter undefined; we fail
                // cleanly after rewinding).
                gb.skip_bits_long(start - gb.get_bits_count());
                return None;
            }
            // Partial: skip this level, descend (GET_VLC macro).
            gb.skip_bits(level_bits);
            consumed += level_bits;
            base = elem.sym as usize;
            level_bits = -elem.len;
        }
    }
}

/// Upstream `max_depth = (max_vlc_length + bits - 1) / bits`.
/// Returns 0 for invalid `bits`/`max_len` (`bits <= 0` or no codes).
#[inline]
pub const fn vlc_max_depth(bits: i32, max_len: i32) -> i32 {
    if bits <= 0 || max_len <= 0 {
        0
    } else {
        (max_len + bits - 1) / bits
    }
}

/// Classic `ff_init_vlc` free-function form (see
/// [`VlcTable::init_from_codes`]).
pub fn ff_init_vlc(nb_bits: i32, bits: &[u8], codes: &[u32]) -> Result<VlcTable, i32> {
    VlcTable::init_from_codes(nb_bits, bits, codes)
}

/// Alias matching the `ff_init_vlc_from_codes` naming.
pub fn ff_init_vlc_from_codes(nb_bits: i32, bits: &[u8], codes: &[u32]) -> Result<VlcTable, i32> {
    ff_init_vlc(nb_bits, bits, codes)
}

/// `ff_vlc_init_sparse` free-function form.
pub fn ff_vlc_init_sparse(
    nb_bits: i32,
    bits: &[u8],
    codes: &[u32],
    symbols: Option<&[i32]>,
) -> Result<VlcTable, i32> {
    VlcTable::init_sparse(nb_bits, bits, codes, symbols)
}

/// `ff_vlc_init_from_lengths` free-function form.
pub fn ff_vlc_init_from_lengths(
    nb_bits: i32,
    lens: &[i8],
    symbols: Option<&[i32]>,
    offset: i32,
) -> Result<VlcTable, i32> {
    VlcTable::init_from_lengths(nb_bits, lens, symbols, offset)
}

/// `ff_mjpeg_build_vlc` free-function form (JPEG counts + values).
pub fn ff_mjpeg_build_vlc(nb_bits: i32, bits: &[u8], vals: &[i32]) -> Result<VlcTable, i32> {
    VlcTable::from_jpeg_huffman(nb_bits, bits, vals)
}

/// `get_vlc2(s, table, bits, max_depth)` free-function form.
pub fn get_vlc2(vlc: &VlcTable, gb: &mut GetBitContext, max_depth: i32) -> i32 {
    vlc.get_vlc2(gb, max_depth)
}

/// `get_vlc2_e` free-function form.
pub fn get_vlc2_e(vlc: &VlcTable, gb: &mut GetBitContext, max_depth: i32) -> Result<i32, i32> {
    vlc.get_vlc2_e(gb, max_depth)
}

fn build(nb_bits: i32, items: &[VlcCode]) -> Result<VlcTable, i32> {
    if !(1..=VLC_MAX_CODEBITS).contains(&nb_bits) {
        // Upstream quirk: nb_bits <= 0 is invalid data, not a panic.
        return Err(AVERROR_INVALIDDATA);
    }
    for it in items {
        if !(1..=VLC_MAX_CODEBITS).contains(&it.len) {
            return Err(AVERROR_INVALIDDATA);
        }
        if it.len < 32 && (it.code as u64) >= (1u64 << it.len as u32) {
            // Codeword wider than its declared length (upstream
            // truncates via the 32-bit shift; rejected here).
            return Err(AVERROR_INVALIDDATA);
        }
    }
    let root_bits = nb_bits.min(MAX_LEVEL_BITS);
    let root_size = 1usize << root_bits as u32;
    let mut table: Vec<VlcElem> = vec![VLC_INVALID_ELEM; root_size];
    let rem: Vec<Rem> = items
        .iter()
        .map(|e| Rem {
            sym: e.sym,
            rem_len: e.len,
            rem_code: e.code,
        })
        .collect();
    fill_level(&mut table, 0, root_bits, &rem)?;
    let max_len = items.iter().map(|e| e.len).max().unwrap_or(0);
    Ok(VlcTable {
        bits: root_bits,
        table,
        max_len,
        entries: items.to_vec(),
    })
}

/// Fill the level occupying `table[base .. base + (1 << level_bits)]`
/// (already allocated, invalid-filled) from `items`, appending
/// subtables. Terminal `len` stored is the level-relative remaining
/// length, as upstream.
fn fill_level(
    table: &mut Vec<VlcElem>,
    base: usize,
    level_bits: i32,
    items: &[Rem],
) -> Result<(), i32> {
    let mut groups: BTreeMap<u32, Vec<Rem>> = BTreeMap::new();
    for it in items {
        if it.rem_len <= level_bits {
            let shift = (level_bits - it.rem_len) as u32;
            let start = base + ((it.rem_code << shift) as usize);
            let count = 1usize << shift;
            for slot in start..start + count {
                if table[slot].len != 0 {
                    // Overfull: duplicate code, or a code that is a
                    // prefix of / prefixed by an earlier code.
                    return Err(AVERROR_INVALIDDATA);
                }
                table[slot] = VlcElem {
                    sym: it.sym,
                    len: it.rem_len,
                };
            }
        } else {
            let left = it.rem_len - level_bits;
            let prefix = it.rem_code >> left as u32;
            let rest = if left >= 32 {
                it.rem_code
            } else {
                it.rem_code & ((1u64 << left as u32) - 1) as u32
            };
            groups.entry(prefix).or_default().push(Rem {
                sym: it.sym,
                rem_len: left,
                rem_code: rest,
            });
        }
    }
    for (prefix, group) in groups {
        let slot = base + prefix as usize;
        if table[slot].len != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let max_rem = group.iter().map(|g| g.rem_len).max().unwrap_or(0);
        let child_bits = max_rem.min(MAX_LEVEL_BITS);
        if child_bits < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let child_offset = table.len();
        if child_offset > i32::MAX as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        table.resize(child_offset + (1usize << child_bits as u32), VLC_INVALID_ELEM);
        table[slot] = VlcElem {
            sym: child_offset as i32,
            len: -child_bits,
        };
        fill_level(table, child_offset, child_bits, &group)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Literal release/9.1 `vlc.c` API: flags, wrapped inputs, static tables.
//
// The functions above are the original wave-12e port used by the codecs.
// The API below follows upstream's `ff_vlc_init_*` signatures (including
// `VLC_INIT_*` flags and `wrap`/`size` table views) and the `build_table`
// algorithm literally (32-bit left-aligned codes, longer codes sorted
// first for sparse init, `VLC_INIT_OUTPUT_LE` placement via `bitswap_32`).
// ---------------------------------------------------------------------------

/// `VLC_INIT_USE_STATIC` (`vlc.h`).
pub const VLC_INIT_USE_STATIC: i32 = 1;
/// `VLC_INIT_STATIC_OVERLONG` (`vlc.h`).
pub const VLC_INIT_STATIC_OVERLONG: i32 = 2 | VLC_INIT_USE_STATIC;
/// `VLC_INIT_INPUT_LE` (`vlc.h`): LSB of the input code is the first bit
/// to be read.
pub const VLC_INIT_INPUT_LE: i32 = 4;
/// `VLC_INIT_OUTPUT_LE` (`vlc.h`): the table is for a little-endian
/// bitstream reader.
pub const VLC_INIT_OUTPUT_LE: i32 = 8;
/// `VLC_INIT_LE` = `INPUT_LE | OUTPUT_LE`.
pub const VLC_INIT_LE: i32 = VLC_INIT_INPUT_LE | VLC_INIT_OUTPUT_LE;

/// Safe-layer cap on the total number of `VLCElem`s a table may occupy.
/// Upstream would grow until the allocator fails; this returns
/// `AVERROR(ENOMEM)` instead (documented deviation). 16 Mi elements is
/// far above any table in the FFmpeg tree.
pub const VLC_MAX_TABLE_ELEMS: usize = 1 << 24;

/// A typed view over an input table, mirroring `GET_DATA(v, table, i,
/// wrap, size)` from `vlc.c`: `i` is the element index, `wrap` the
/// element stride (C's byte `wrap` divided by the element size), and
/// the element type encodes `size` (1, 2 or 4).
#[derive(Debug, Clone, Copy)]
pub enum VlcData<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
    U32(&'a [u32]),
    /// Signed 16-bit symbols; read back as their raw 16-bit pattern,
    /// exactly like `GET_DATA` into `int16_t`.
    I16(&'a [i16]),
}

impl VlcData<'_> {
    /// Element at index `i`, or `None` past the end (C would read out of
    /// bounds; the safe port reports invalid data instead).
    #[inline]
    fn get(self, i: usize) -> Option<u32> {
        match self {
            VlcData::U8(d) => d.get(i).map(|&v| v as u32),
            VlcData::U16(d) => d.get(i).map(|&v| v as u32),
            VlcData::U32(d) => d.get(i).copied(),
            VlcData::I16(d) => d.get(i).map(|&v| v as u16 as u32),
        }
    }
}

/// `GET_DATA` with a stride in elements.
#[inline]
fn get_data(table: VlcData<'_>, i: usize, wrap: usize) -> Option<u32> {
    table.get(i.checked_mul(wrap)?)
}

/// `VLCcode` from `vlc.c` (`code` is always left-aligned: first
/// bit-to-be-read in the MSB).
#[derive(Debug, Clone, Copy)]
struct InitCode {
    bits: u8,
    symbol: i32,
    code: u32,
}

/// `ZERO_ELEM` analogue of C's zero-initialized table memory (upstream
/// fills unused entries with `sym = -1` only at the end of each level).
const ZERO_ELEM: VlcElem = VlcElem { sym: 0, len: 0 };

fn alloc_table(table: &mut Vec<VlcElem>, size: usize) -> Result<usize, i32> {
    if table.len().saturating_add(size) > VLC_MAX_TABLE_ELEMS {
        return Err(rustmpeg_util::error::averror(12)); // ENOMEM
    }
    let index = table.len();
    table.resize(index + size, ZERO_ELEM);
    Ok(index)
}

/// `build_table` from `vlc.c` (recursive; appends subtables to `table`).
fn build_table_literal(
    table: &mut Vec<VlcElem>,
    table_nb_bits: i32,
    codes: &mut [InitCode],
    flags: i32,
) -> Result<usize, i32> {
    if table_nb_bits > 30 {
        return Err(rustmpeg_util::error::averror(22)); // EINVAL
    }
    let table_size = 1usize << table_nb_bits;
    let table_index = alloc_table(table, table_size)?;

    let mut i = 0usize;
    while i < codes.len() {
        let n0 = codes[i].bits as i32;
        let first_code = codes[i].code;
        let symbol = codes[i].symbol;
        let mut k = i + 1;

        if n0 <= table_nb_bits {
            /* no need to add another table */
            let mut j = (first_code >> (32 - table_nb_bits)) as usize;
            let nb = 1usize << (table_nb_bits - n0);
            let mut inc = 1usize;
            if flags & VLC_INIT_OUTPUT_LE != 0 {
                j = u32::reverse_bits(first_code) as usize; // bitswap_32
                inc = 1usize << n0;
            }
            for _ in 0..nb {
                if j >= table_size {
                    // Upstream indexes out of bounds here for malformed
                    // input; the safe port reports invalid data.
                    return Err(AVERROR_INVALIDDATA);
                }
                let old = table[table_index + j];
                if (old.len != 0 || old.sym != 0) && (old.len != n0 || old.sym != symbol) {
                    return Err(AVERROR_INVALIDDATA);
                }
                table[table_index + j] = VlcElem {
                    sym: symbol,
                    len: n0,
                };
                j += inc;
            }
        } else {
            /* fill auxiliary table recursively */
            let mut n = n0 - table_nb_bits;
            let code_prefix = first_code >> (32 - table_nb_bits);
            let mut subtable_bits = n;
            codes[i].bits = n as u8;
            codes[i].code = first_code.wrapping_shl(table_nb_bits as u32);
            while k < codes.len() {
                n = codes[k].bits as i32 - table_nb_bits;
                if n <= 0 {
                    break;
                }
                let code = codes[k].code;
                if code >> (32 - table_nb_bits) != code_prefix {
                    break;
                }
                codes[k].bits = n as u8;
                codes[k].code = code.wrapping_shl(table_nb_bits as u32);
                subtable_bits = subtable_bits.max(n);
                k += 1;
            }
            subtable_bits = subtable_bits.min(table_nb_bits);
            let j = if flags & VLC_INIT_OUTPUT_LE != 0 {
                (u32::reverse_bits(code_prefix) >> (32 - table_nb_bits)) as usize
            } else {
                code_prefix as usize
            };
            if j >= table_size {
                return Err(AVERROR_INVALIDDATA);
            }
            table[table_index + j].len = -subtable_bits;
            let index = build_table_literal(table, subtable_bits, &mut codes[i..k], flags)?;
            table[table_index + j].sym = index as i32;
        }

        i = k;
    }

    for e in &mut table[table_index..table_index + table_size] {
        if e.len == 0 {
            e.sym = -1;
        }
    }

    Ok(table_index)
}

/// `vlc_common_end` + `build_table` for an owned table.
fn vlc_finish(
    nb_bits: i32,
    mut codes: Vec<InitCode>,
    entries: Vec<VlcCode>,
    flags: i32,
) -> Result<VlcTable, i32> {
    if !(1..=30).contains(&nb_bits) {
        // Upstream has no check for nb_bits <= 0 (UB); > 30 fails in
        // build_table. The safe port rejects the whole range.
        return Err(AVERROR_INVALIDDATA);
    }
    let root_bits = nb_bits.min(MAX_LEVEL_BITS);
    let mut table = Vec::new();
    build_table_literal(&mut table, root_bits, &mut codes, flags)?;
    let max_len = entries.iter().map(|e| e.len).max().unwrap_or(0);
    Ok(VlcTable {
        bits: root_bits,
        table,
        max_len,
        entries,
    })
}

/// `ff_vlc_init_sparse` from release/9.1 with the full `VLC_INIT_*`
/// flags. Inputs are typed views with an element stride (`wrap`);
/// `nb_codes` entries are read. Returns `AVERROR(EINVAL)` for
/// too-long/oversized codes (as upstream), `AVERROR_INVALIDDATA` for
/// conflicting codes or short input, and `AVERROR(ENOMEM)` past
/// [`VLC_MAX_TABLE_ELEMS`].
pub fn ff_vlc_init_sparse_flags(
    nb_bits: i32,
    nb_codes: usize,
    bits: VlcData<'_>,
    bits_wrap: usize,
    codes: VlcData<'_>,
    codes_wrap: usize,
    symbols: Option<VlcData<'_>>,
    symbols_wrap: usize,
    flags: i32,
) -> Result<VlcTable, i32> {
    if !(1..=30).contains(&nb_bits) {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut buf: Vec<InitCode> = Vec::new();
    for pass in 0..2 {
        for i in 0..nb_codes {
            let len = get_data(bits, i, bits_wrap).ok_or(AVERROR_INVALIDDATA)?;
            let keep = if pass == 0 {
                len > nb_bits as u32
            } else {
                len != 0 && len <= nb_bits as u32
            };
            if !keep {
                continue;
            }
            if len > 3 * nb_bits as u32 || len > 32 {
                return Err(rustmpeg_util::error::averror(22)); // EINVAL
            }
            let code = get_data(codes, i, codes_wrap).ok_or(AVERROR_INVALIDDATA)?;
            if code as u64 >= 1u64 << len {
                return Err(rustmpeg_util::error::averror(22)); // EINVAL
            }
            let code = if flags & VLC_INIT_INPUT_LE != 0 {
                u32::reverse_bits(code) // bitswap_32
            } else {
                code << (32 - len)
            };
            let symbol = match symbols {
                Some(s) => {
                    // Assignment to VLCBaseType (int16_t).
                    (get_data(s, i, symbols_wrap).ok_or(AVERROR_INVALIDDATA)? as u16 as i16) as i32
                }
                None => (i as u16 as i16) as i32,
            };
            buf.push(InitCode {
                bits: len as u8,
                symbol,
                code,
            });
        }
        if pass == 0 {
            // AV_QSORT(compare_vlcspec): sort by code >> 1.
            buf.sort_by_key(|c| c.code >> 1);
        }
    }
    let entries = buf
        .iter()
        .map(|c| VlcCode {
            sym: c.symbol,
            len: c.bits as i32,
            code: c.code >> (32 - c.bits as u32),
        })
        .collect();
    vlc_finish(nb_bits, buf, entries, flags)
}

/// `ff_vlc_init_from_lengths` from release/9.1 with flags, `lens_wrap`
/// (in elements) and wrapped symbols. `VLC_INIT_INPUT_LE` is ignored,
/// as upstream documents.
pub fn ff_vlc_init_from_lengths_flags(
    nb_bits: i32,
    nb_codes: usize,
    lens: &[i8],
    lens_wrap: usize,
    symbols: Option<VlcData<'_>>,
    symbols_wrap: usize,
    offset: i32,
    flags: i32,
) -> Result<VlcTable, i32> {
    if !(1..=30).contains(&nb_bits) {
        return Err(AVERROR_INVALIDDATA);
    }
    let len_max = 32.min(3 * nb_bits);
    let mut code: u64 = 0;
    let mut buf: Vec<InitCode> = Vec::new();

    for i in 0..nb_codes {
        let idx = i.checked_mul(lens_wrap).ok_or(AVERROR_INVALIDDATA)?;
        let mut len = *lens.get(idx).ok_or(AVERROR_INVALIDDATA)? as i32;
        let sym = if len > 0 {
            match symbols {
                Some(s) => get_data(s, i, symbols_wrap).ok_or(AVERROR_INVALIDDATA)?,
                None => i as u32,
            }
        } else {
            0
        };
        if len > 0 {
            buf.push(InitCode {
                bits: len as u8,
                symbol: (sym.wrapping_add(offset as u32) as u16 as i16) as i32,
                code: code as u32,
            });
        } else if len < 0 {
            len = -len;
        } else {
            continue;
        }
        if len > len_max {
            return Err(AVERROR_INVALIDDATA);
        }
        let shift = (32 - len) as u32;
        if code & ((1u64 << shift) - 1) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        code += 1u64 << shift;
        if code > u32::MAX as u64 + 1 {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    let entries = buf
        .iter()
        .map(|c| VlcCode {
            sym: c.symbol,
            len: c.bits as i32,
            code: c.code >> (32 - c.bits as u32),
        })
        .collect();
    vlc_finish(nb_bits, buf, entries, flags)
}

/// `ff_vlc_init_table_from_lengths`: initialize one static table.
/// Returns `AVERROR(ENOMEM)` instead of aborting when `table` is too
/// small (`VLC_INIT_USE_STATIC` is added automatically).
#[allow(clippy::too_many_arguments)]
pub fn ff_vlc_init_table_from_lengths(
    table: &mut [VlcElem],
    nb_bits: i32,
    nb_codes: usize,
    lens: &[i8],
    lens_wrap: usize,
    symbols: Option<VlcData<'_>>,
    symbols_wrap: usize,
    offset: i32,
    flags: i32,
) -> Result<(), i32> {
    let vlc = ff_vlc_init_from_lengths_flags(
        nb_bits,
        nb_codes,
        lens,
        lens_wrap,
        symbols,
        symbols_wrap,
        offset,
        flags | VLC_INIT_USE_STATIC,
    )?;
    if vlc.table.len() > table.len() {
        return Err(rustmpeg_util::error::averror(12)); // ENOMEM (C aborts)
    }
    table[..vlc.table.len()].copy_from_slice(&vlc.table);
    Ok(())
}

/// `ff_vlc_init_table_sparse`: initialize one static table from codes.
#[allow(clippy::too_many_arguments)]
pub fn ff_vlc_init_table_sparse(
    table: &mut [VlcElem],
    nb_bits: i32,
    nb_codes: usize,
    bits: VlcData<'_>,
    bits_wrap: usize,
    codes: VlcData<'_>,
    codes_wrap: usize,
    symbols: Option<VlcData<'_>>,
    symbols_wrap: usize,
    flags: i32,
) -> Result<(), i32> {
    let vlc = ff_vlc_init_sparse_flags(
        nb_bits,
        nb_codes,
        bits,
        bits_wrap,
        codes,
        codes_wrap,
        symbols,
        symbols_wrap,
        flags | VLC_INIT_USE_STATIC,
    )?;
    if vlc.table.len() > table.len() {
        return Err(rustmpeg_util::error::averror(12)); // ENOMEM (C aborts)
    }
    table[..vlc.table.len()].copy_from_slice(&vlc.table);
    Ok(())
}

/// `VLCInitState` (`vlc.h`): a cursor over a static `VLCElem` array.
pub struct VlcInitState<'a> {
    table: &'a mut [VlcElem],
    pos: usize,
}

impl<'a> VlcInitState<'a> {
    /// `VLC_INIT_STATE(table)`.
    pub fn new(table: &'a mut [VlcElem]) -> Self {
        Self { table, pos: 0 }
    }

    /// Elements left after the tables initialized so far.
    pub fn remaining(&self) -> usize {
        self.table.len() - self.pos
    }

    /// Offset of the next table inside the original array.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// View of the tables initialized so far.
    pub fn initialized(&self) -> &[VlcElem] {
        &self.table[..self.pos]
    }

    fn push(&mut self, vlc: &VlcTable) -> Result<usize, i32> {
        let size = vlc.table.len();
        if size > self.remaining() {
            return Err(rustmpeg_util::error::averror(12)); // ENOMEM (C aborts)
        }
        let start = self.pos;
        self.table[start..start + size].copy_from_slice(&vlc.table);
        self.pos += size;
        Ok(start)
    }

    /// `ff_vlc_init_tables_from_lengths`: returns the offset of the
    /// initialized table. `VLC_INIT_STATIC_OVERLONG` is added.
    #[allow(clippy::too_many_arguments)]
    pub fn init_from_lengths(
        &mut self,
        nb_bits: i32,
        nb_codes: usize,
        lens: &[i8],
        lens_wrap: usize,
        symbols: Option<VlcData<'_>>,
        symbols_wrap: usize,
        offset: i32,
        flags: i32,
    ) -> Result<usize, i32> {
        let vlc = ff_vlc_init_from_lengths_flags(
            nb_bits,
            nb_codes,
            lens,
            lens_wrap,
            symbols,
            symbols_wrap,
            offset,
            flags | VLC_INIT_STATIC_OVERLONG,
        )?;
        self.push(&vlc)
    }

    /// `ff_vlc_init_tables_sparse`. `VLC_INIT_STATIC_OVERLONG` is added.
    #[allow(clippy::too_many_arguments)]
    pub fn init_sparse(
        &mut self,
        nb_bits: i32,
        nb_codes: usize,
        bits: VlcData<'_>,
        bits_wrap: usize,
        codes: VlcData<'_>,
        codes_wrap: usize,
        symbols: Option<VlcData<'_>>,
        symbols_wrap: usize,
        flags: i32,
    ) -> Result<usize, i32> {
        let vlc = ff_vlc_init_sparse_flags(
            nb_bits,
            nb_codes,
            bits,
            bits_wrap,
            codes,
            codes_wrap,
            symbols,
            symbols_wrap,
            flags | VLC_INIT_STATIC_OVERLONG,
        )?;
        self.push(&vlc)
    }
}

/// `ff_vlc_free`: release the table. In Rust the `Vec` is freed on drop;
/// this clears it explicitly (subsequent use decodes nothing).
pub fn ff_vlc_free(vlc: &mut VlcTable) {
    vlc.bits = 0;
    vlc.table = Vec::new();
    vlc.max_len = 0;
    vlc.entries = Vec::new();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golomb::{get_ue_golomb, put_ue_golomb};
    use crate::golomb_tables::{FF_GOLOMB_VLC_LEN, FF_UE_GOLOMB_VLC_CODE, FF_UE_GOLOMB_LEN};
    use crate::writer::PutBitContext;

    /// Pack hand-derived `(code, len)` pairs MSB-first.
    fn pack(codes: &[(u32, i32)]) -> Vec<u8> {
        let mut pb = PutBitContext::new();
        for &(code, len) in codes {
            pb.put_bits(len, code as u64);
        }
        pb.flush_put_bits();
        pb.output().to_vec()
    }

    fn gb(data: &[u8]) -> GetBitContext<'_> {
        GetBitContext::init_get_bits(data)
    }

    #[test]
    fn le_sparse_roundtrip() {
        // ASV2 level-table subset: codes written LSB-first (put_bits_le
        // order) must decode through init_sparse_le + get_vlc2_le.
        let bits: [u8; 4] = [2, 5, 4, 10];
        let codes: [u32; 4] = [0b11, 0b01001, 0b1110, 0x3F0];
        let t = VlcTable::init_sparse_le(10, &bits, &codes, None).unwrap();
        // stream: sym0 (11), sym1 (01001 LSB-first = bits 1,0,0,1,0),
        // sym3 (0x3F0 LSB-first)
        let mut data = vec![0u8; 8];
        let mut pos = 0usize;
        let mut put_le = |code: u32, len: u32, pos: &mut usize| {
            for i in 0..len {
                let bit = (code >> i) & 1;
                data[*pos / 8] |= (bit as u8) << (*pos % 8);
                *pos += 1;
            }
        };
        put_le(codes[0], 2, &mut pos);
        put_le(codes[1], 5, &mut pos);
        put_le(codes[3], 10, &mut pos);
        let mut r = crate::reader::GetBitContext::init_get_bits(&data);
        assert_eq!(t.get_vlc2_le(&mut r), 0);
        assert_eq!(t.get_vlc2_le(&mut r), 1);
        assert_eq!(t.get_vlc2_le(&mut r), 3);
    }

    #[test]
    fn nb_bits_invalid() {
        let bits = [1u8, 1];
        let codes = [0u32, 1];
        assert_eq!(ff_init_vlc(0, &bits, &codes), Err(AVERROR_INVALIDDATA));
        assert_eq!(ff_init_vlc(-3, &bits, &codes), Err(AVERROR_INVALIDDATA));
        assert_eq!(ff_init_vlc(33, &bits, &codes), Err(AVERROR_INVALIDDATA));
        assert_eq!(
            ff_vlc_init_from_lengths(0, &[1, 1], None, 0),
            Err(AVERROR_INVALIDDATA)
        );
        assert_eq!(VlcTable::empty(0), Err(AVERROR_INVALIDDATA));
        // mismatched parallel arrays
        assert_eq!(ff_init_vlc(9, &bits, &[0]), Err(AVERROR_INVALIDDATA));
        assert_eq!(
            ff_vlc_init_sparse(9, &bits, &codes, Some(&[7])),
            Err(AVERROR_INVALIDDATA)
        );
        // code length > 32, and code wider than its length
        assert_eq!(ff_init_vlc(9, &[33], &[0]), Err(AVERROR_INVALIDDATA));
        assert_eq!(ff_init_vlc(9, &[2], &[0b101]), Err(AVERROR_INVALIDDATA));
    }

    #[test]
    fn oversubscribed_rejected() {
        // Sparse: three 1-bit codes (Kraft 3/2), and a prefix conflict.
        assert_eq!(
            ff_init_vlc(4, &[1, 1, 1], &[0, 1, 0]),
            Err(AVERROR_INVALIDDATA)
        );
        assert_eq!(
            ff_init_vlc(4, &[2, 1], &[0b00, 0b0]),
            Err(AVERROR_INVALIDDATA)
        );
        // From lengths: three codes of length 1.
        assert_eq!(
            ff_vlc_init_from_lengths(4, &[1, 1, 1], None, 0),
            Err(AVERROR_INVALIDDATA)
        );
        // Duplicate identical code.
        assert_eq!(
            ff_init_vlc(4, &[3, 3], &[0b010, 0b010]),
            Err(AVERROR_INVALIDDATA)
        );
        // Length beyond 32 in from_lengths (i8 can express it).
        assert_eq!(
            ff_vlc_init_from_lengths(9, &[33], None, 0),
            Err(AVERROR_INVALIDDATA)
        );
    }

    /// JPEG DC luminance (K.3.3) from upstream-refs/jpegtabs.h:
    /// bits = {0,0,1,5,1,1,1,1,1,1,0,...}, vals = 0..=11.
    /// Hand-derived canonical codes (JPEG Annex C algorithm):
    /// sym0=00/2, sym1..5=010,011,100,101,110/3, sym6=1110/4,
    /// sym7=11110/5, sym8=111110/6, sym9=1111110/7,
    /// sym10=11111110/8, sym11=111111110/9. (Cross-check: sym0, sym6
    /// and sym11 against the standard table's canonical assignment.)
    const DC_LUM_BITS: [u8; 17] = [0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    const DC_LUM_HAND: [(i32, u32, i32); 12] = [
        (0, 0b00, 2),
        (1, 0b010, 3),
        (2, 0b011, 3),
        (3, 0b100, 3),
        (4, 0b101, 3),
        (5, 0b110, 3),
        (6, 0b1110, 4),
        (7, 0b11110, 5),
        (8, 0b111110, 6),
        (9, 0b1111110, 7),
        (10, 0b11111110, 8),
        (11, 0b111111110, 9),
    ];

    #[test]
    fn jpeg_dc_luminance() {
        let vals: Vec<i32> = (0..12).collect();
        let vlc = ff_mjpeg_build_vlc(VLC_DEFAULT_BITS, &DC_LUM_BITS, &vals).unwrap();
        assert_eq!(vlc.bits(), 9);
        assert_eq!(vlc.max_len(), 9);
        // Single level: max code 9 bits == nb_bits, no subtable.
        assert_eq!(vlc.table_size(), 512);
        for &(sym, code, len) in &DC_LUM_HAND {
            assert_eq!(vlc.code_of(sym), Some((code, len)), "sym={}", sym);
        }
        // Round-trip every hand code through get_vlc2(9, 2) — the exact
        // call shape mjpegdec.c:855 uses — and through decode().
        let pack_in: Vec<(u32, i32)> = DC_LUM_HAND.iter().map(|&(_, c, l)| (c, l)).collect();
        let bytes = pack(&pack_in);
        let mut r = gb(&bytes);
        for &(sym, _, _) in &DC_LUM_HAND {
            assert_eq!(vlc.get_vlc2(&mut r, 2), sym);
        }
        assert_eq!(
            r.get_bits_count(),
            DC_LUM_HAND.iter().map(|&(_, _, l)| l).sum::<i32>()
        );
        let mut r = gb(&bytes);
        for &(sym, _, len) in &DC_LUM_HAND {
            assert_eq!(vlc.decode(&mut r, 16), Some((sym, len)));
        }
        // Incomplete table (Kraft = 255/256): the all-ones 9-bit prefix
        // 111111111 is unassigned and must error without consuming.
        let bad = pack(&[(0b111111111, 9)]);
        let mut r = gb(&bad);
        assert_eq!(vlc.get_vlc2(&mut r, 2), -1);
        assert_eq!(r.get_bits_count(), 0);
        let mut r = gb(&bad);
        assert_eq!(vlc.get_vlc2_e(&mut r, 2), Err(AVERROR_INVALIDDATA));
        assert_eq!(r.get_bits_count(), 0);
        let mut r = gb(&bad);
        assert_eq!(vlc.decode(&mut r, 16), None);
        // maxbits gate: the 9-bit code is rejected at maxbits=4 (and the
        // reader is rewound), accepted at maxbits=9.
        let b11 = pack(&[(0b111111110, 9)]);
        let mut r = gb(&b11);
        assert_eq!(vlc.decode(&mut r, 4), None);
        assert_eq!(r.get_bits_count(), 0);
        assert_eq!(vlc.decode(&mut r, 9), Some((11, 9)));
        assert_eq!(vlc.decode(&mut r, 0), None);
    }

    /// Exp-Golomb ue fragment: lengths are FF_UE_GOLOMB_LEN[0..32]
    /// (verbatim from golomb_tables, i.e. upstream golomb.c), codes are
    /// the hand-derived Exp-Golomb codewords value+1 in (2*floor(log2
    /// (v+1))+1) bits: 0="1", 1="010", 2="011", 3="00100", 7="0001000".
    #[test]
    fn ue_fragment_sparse() {
        let bits: Vec<u8> = FF_UE_GOLOMB_LEN[..32].to_vec();
        let codes: Vec<u32> = (0..32u32).map(|v| v + 1).collect();
        let vlc = ff_init_vlc(9, &bits, &codes).unwrap();
        assert_eq!(vlc.max_len(), 11);
        // Cross-check all 32 codes against upstream's 9-bit lookup
        // tables (FF_GOLOMB_VLC_LEN / FF_UE_GOLOMB_VLC_CODE): the
        // top-9-bit prefix must map to the same (len, value). Three
        // spot codes by hand: v=0 idx=256 len1; v=7 idx=32 len7;
        // v=31 idx=8 len11 (partial in our table, terminal upstream
        // because its lookup covers 19 bits via the peeked length).
        for v in 0..32u32 {
            let len = bits[v as usize] as i32;
            let code = v + 1;
            let idx = if len <= 9 {
                (code << (9 - len)) as usize
            } else {
                (code >> (len - 9)) as usize
            };
            assert_eq!(FF_GOLOMB_VLC_LEN[idx] as i32, len, "v={} idx={}", v, idx);
            assert_eq!(FF_UE_GOLOMB_VLC_CODE[idx] as i32, v as i32, "v={}", v);
            assert_eq!(vlc.code_of(v as i32), Some((code, len)));
        }
        let hand: [(u32, u32, i32); 5] = [
            (0, 0b1, 1),
            (1, 0b010, 3),
            (2, 0b011, 3),
            (3, 0b00100, 5),
            (7, 0b0001000, 7),
        ];
        for &(v, c, l) in &hand {
            assert_eq!(vlc.code_of(v as i32), Some((c, l)));
        }
        // Two-level decode of all 32 values, and equivalence with the
        // golomb.rs Exp-Golomb reader on identical bytes.
        let pack_in: Vec<(u32, i32)> = (0..32u32)
            .map(|v| (v + 1, bits[v as usize] as i32))
            .collect();
        let bytes = pack(&pack_in);
        let mut r = gb(&bytes);
        for v in 0..32i32 {
            assert_eq!(vlc.get_vlc2_e(&mut r, 2).unwrap(), v);
        }
        let mut r = gb(&bytes);
        for v in 0..32i32 {
            assert_eq!(vlc.decode(&mut r, 32).unwrap().0, v);
        }
        let mut r = gb(&bytes);
        for v in 0..32i32 {
            assert_eq!(get_ue_golomb(&mut r).unwrap(), v);
        }
        // Same stream produced by the golomb writer decodes identically.
        let mut pb = PutBitContext::new();
        for v in 0..32u32 {
            put_ue_golomb(&mut pb, v);
        }
        pb.flush_put_bits();
        assert_eq!(pb.output(), bytes.as_slice());
    }

    #[test]
    fn incomplete_sparse_and_subtable() {
        // Root-level invalid: only 00 and 01 assigned at nb_bits=2.
        let vlc = ff_init_vlc(2, &[2, 2], &[0b00, 0b01]).unwrap();
        // Symbols are the indices: 0 -> "00", 1 -> "01".
        let bytes = pack(&[(0b00, 2), (0b01, 2), (0b10, 2)]);
        let mut r = gb(&bytes);
        assert_eq!(vlc.decode(&mut r, 8), Some((0, 2)));
        assert_eq!(vlc.decode(&mut r, 8), Some((1, 2)));
        let before = r.get_bits_count();
        assert_eq!(vlc.decode(&mut r, 8), None);
        assert_eq!(r.get_bits_count(), before);
        assert_eq!(vlc.get_vlc2_e(&mut r, 1), Err(AVERROR_INVALIDDATA));

        // Subtable invalid: single len-4 code 1010 under a 2-bit root.
        let vlc = VlcTable::init_sparse(2, &[4], &[0b1010], Some(&[7])).unwrap();
        assert!(vlc.table()[2].is_partial());
        let bytes = pack(&[(0b1010, 4), (0b1011, 4), (0b00, 2)]);
        let mut r = gb(&bytes);
        assert_eq!(vlc.get_vlc2(&mut r, 2), 7);
        assert_eq!(r.get_bits_count(), 4);
        // 1011: prefix hits the subtable but no code matches there.
        assert_eq!(vlc.get_vlc2_e(&mut r, 2), Err(AVERROR_INVALIDDATA));
        assert_eq!(r.get_bits_count(), 4); // rewound (documented)
        assert_eq!(vlc.decode(&mut r, 4), None);
        // 00...: root slot invalid.
        let root_bad = pack(&[(0b00, 2)]);
        let mut r2 = gb(&root_bad);
        assert_eq!(vlc.get_vlc2(&mut r2, 2), -1);
        assert_eq!(r2.get_bits_count(), 0);
    }

    #[test]
    fn from_lengths_open_end_and_offset() {
        // lens [1,-2,2]: sym5="0", open subtree "10x", sym6="11"
        // (canonical assignment in input order; -2 reserves "10").
        let vlc =
            ff_vlc_init_from_lengths(4, &[1, -2, 2], Some(&[5, 999, 6]), 0).unwrap();
        assert_eq!(vlc.code_of(5), Some((0b0, 1)));
        assert_eq!(vlc.code_of(6), Some((0b11, 2)));
        assert_eq!(vlc.code_of(999), None);
        let bytes = pack(&[(0b0, 1), (0b11, 2), (0b10, 2)]);
        let mut r = gb(&bytes);
        assert_eq!(vlc.decode(&mut r, 8), Some((5, 1)));
        assert_eq!(vlc.decode(&mut r, 8), Some((6, 2)));
        assert_eq!(vlc.decode(&mut r, 8), None); // open end

        // NULL symbols = indices, offset added to emitted symbols.
        let vlc = ff_vlc_init_from_lengths(4, &[1, 1], None, 100).unwrap();
        let bytes = pack(&[(0b0, 1), (0b1, 1)]);
        let mut r = gb(&bytes);
        assert_eq!(vlc.decode(&mut r, 4), Some((100, 1)));
        assert_eq!(vlc.decode(&mut r, 4), Some((101, 1)));

        // Explicit symbols with offset.
        let vlc = ff_vlc_init_from_lengths(4, &[1, 1], Some(&[7, 8]), 10).unwrap();
        let bytes = pack(&[(0b1, 1)]);
        let mut r = gb(&bytes);
        assert_eq!(vlc.decode(&mut r, 4), Some((18, 1)));

        // Zero lengths are skipped but keep index alignment.
        let vlc = ff_vlc_init_from_lengths(4, &[0, 1, 0, 1], None, 0).unwrap();
        assert_eq!(vlc.code_of(1), Some((0b0, 1)));
        assert_eq!(vlc.code_of(3), Some((0b1, 1)));
        assert_eq!(vlc.code_of(0), None);
    }

    #[test]
    fn sparse_zero_len_and_custom_symbols() {
        let vlc = VlcTable::init_sparse(4, &[0, 2, 0], &[0xFF, 0b01, 0xEE], None).unwrap();
        assert_eq!(vlc.code_of(1), Some((0b01, 2)));
        let bytes = pack(&[(0b01, 2), (0b00, 2)]);
        let mut r = gb(&bytes);
        assert_eq!(vlc.decode(&mut r, 4), Some((1, 2)));
        assert_eq!(vlc.decode(&mut r, 4), None);

        let vlc = VlcTable::init_sparse(
            4,
            &[2, 2],
            &[0b00, 0b01],
            Some(&[0xA0, 0xA1]),
        )
        .unwrap();
        let bytes = pack(&[(0b01, 2)]);
        let mut r = gb(&bytes);
        assert_eq!(vlc.get_vlc2(&mut r, 1), 0xA1);
    }

    /// JPEG AC luminance (K.3.4) counts/values, verbatim from
    /// upstream-refs/jpegtabs.h `ff_mjpeg_bits_ac_luminance` /
    /// `ff_mjpeg_val_ac_luminance` (162 symbols, lengths to 16 — the
    /// two-level case at nb_bits=9).
    const AC_LUM_BITS: [u8; 17] = [0, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
    const AC_LUM_VALS: [i32; 162] = [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
        0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
        0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
        0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
        0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
        0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
        0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
        0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
        0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
        0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
        0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
        0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
        0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
        0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4,
        0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
        0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
        0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
        0xf9, 0xfa,
    ];

    /// Independent JPEG Annex C canonical assignment, for round-trip
    /// cross-checking (the hand literals below anchor its first codes).
    fn jpeg_canonical(bits: &[u8; 17], vals: &[i32]) -> Vec<(i32, u32, i32)> {
        let mut out = Vec::with_capacity(vals.len());
        let mut code: u32 = 0;
        let mut vi = 0;
        for len in 1..17i32 {
            for _ in 0..bits[len as usize] {
                out.push((vals[vi], code, len));
                vi += 1;
                code += 1;
            }
            code <<= 1;
        }
        out
    }

    #[test]
    fn jpeg_ac_luminance_two_level() {
        let vlc = ff_mjpeg_build_vlc(9, &AC_LUM_BITS, &AC_LUM_VALS).unwrap();
        assert_eq!(vlc.max_len(), 16);
        assert_eq!(vlc.entries().len(), 162);
        // Two-level: root(9) plus subtable(s); white-box spot check
        // that some root slot is a partial marker.
        assert!(vlc.table().iter().take(512).any(|e| e.is_partial()));
        // Hand-derived first codes (JPEG K.3.4.2 canonical):
        // 0x01=00/2, 0x02=01/2, 0x03=100/3 (EOB 0x00)=1010/4,
        // 0x04=1011/4, 0x11=1100/4, 0x05=11010/5.
        let hand: [(i32, u32, i32); 7] = [
            (0x01, 0b00, 2),
            (0x02, 0b01, 2),
            (0x03, 0b100, 3),
            (0x00, 0b1010, 4),
            (0x04, 0b1011, 4),
            (0x11, 0b1100, 4),
            (0x05, 0b11010, 5),
        ];
        for &(sym, code, len) in &hand {
            assert_eq!(vlc.code_of(sym), Some((code, len)), "sym={:#x}", sym);
        }
        // Full round-trip: all 162 symbols via independent canonical
        // codes, decoded with get_vlc2(9, 2) and decode(.., 16).
        let canon = jpeg_canonical(&AC_LUM_BITS, &AC_LUM_VALS);
        assert_eq!(canon.len(), 162);
        for &(sym, code, len) in &canon {
            assert_eq!(vlc.code_of(sym), Some((code, len)), "sym={:#x}", sym);
        }
        let pack_in: Vec<(u32, i32)> = canon.iter().map(|&(_, c, l)| (c, l)).collect();
        let bytes = pack(&pack_in);
        let mut r = gb(&bytes);
        for &(sym, _, _) in &canon {
            assert_eq!(vlc.get_vlc2(&mut r, 2), sym);
        }
        let mut r = gb(&bytes);
        for &(sym, _, len) in &canon {
            assert_eq!(vlc.decode(&mut r, 16), Some((sym, len)));
        }
        // EOB (0x00) golden bytes: "1010" then padding zeros.
        let eob = pack(&[(0b1010, 4)]);
        assert_eq!(eob, [0xA0]);
        let mut r = gb(&eob);
        assert_eq!(vlc.get_vlc2(&mut r, 2), 0x00);
        assert_eq!(r.get_bits_count(), 4);
        // Counts/vals length mismatch is rejected.
        assert_eq!(
            ff_mjpeg_build_vlc(9, &AC_LUM_BITS, &AC_LUM_VALS[..161]),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn len32_and_single_level_16() {
        // 32-bit code under a 9-bit root: root9 + sub16 + sub7 levels.
        // NB: 0xDEADBEEF starts with bit 1, so the 1-bit companion
        // code must be "0" to avoid a prefix conflict.
        let vlc = VlcTable::init_sparse(
            9,
            &[32, 1],
            &[0xDEAD_BEEF, 0b0],
            Some(&[42, 1]),
        )
        .unwrap();
        assert_eq!(vlc.max_len(), 32);
        // Upstream formula with the requested 9 bits gives depth 4.
        assert_eq!(vlc_max_depth(9, 32), 4);
        let bytes = pack(&[(0xDEAD_BEEF, 32), (0b0, 1)]);
        assert_eq!(bytes, [0xDE, 0xAD, 0xBE, 0xEF, 0x00]);
        let mut r = gb(&bytes);
        assert_eq!(vlc.get_vlc2(&mut r, 4), 42);
        assert_eq!(r.get_bits_count(), 32);
        assert_eq!(vlc.get_vlc2(&mut r, 4), 1);
        let mut r = gb(&bytes);
        assert_eq!(vlc.decode(&mut r, 32), Some((42, 32)));
        assert_eq!(vlc.decode(&mut r, 32), Some((1, 1)));
        // maxbits below the code length rejects (and rewinds).
        let mut r = gb(&bytes);
        assert_eq!(vlc.decode(&mut r, 31), None);
        assert_eq!(r.get_bits_count(), 0);

        // Single level at nb_bits=16: flat 65536-entry table.
        let vlc = VlcTable::init_sparse(16, &[16], &[0xABCD], Some(&[7])).unwrap();
        assert_eq!(vlc.bits(), 16);
        assert_eq!(vlc.table_size(), 65536);
        let bytes = pack(&[(0xABCD, 16)]);
        let mut r = gb(&bytes);
        assert_eq!(vlc.get_vlc2(&mut r, 1), 7);

        // nb_bits=32 accepted; root internally capped at 16 (documented).
        let vlc = VlcTable::init_sparse(32, &[32], &[0xDEAD_BEEF], Some(&[9])).unwrap();
        assert_eq!(vlc.bits(), 16);
        let bytes = pack(&[(0xDEAD_BEEF, 32)]);
        let mut r = gb(&bytes);
        assert_eq!(vlc.decode(&mut r, 32), Some((9, 32)));
    }

    #[test]
    fn put_vlc_and_free_fns() {
        let vals: Vec<i32> = (0..12).collect();
        let vlc = ff_mjpeg_build_vlc(9, &DC_LUM_BITS, &vals).unwrap();
        let mut pb = PutBitContext::new();
        for sym in [0i32, 6, 11, 1] {
            assert!(vlc.put_vlc(&mut pb, sym));
        }
        assert!(!vlc.put_vlc(&mut pb, 99)); // no code: writes nothing
        pb.flush_put_bits();
        let mut r = gb(pb.output());
        assert_eq!(get_vlc2(&vlc, &mut r, 2), 0);
        assert_eq!(get_vlc2_e(&vlc, &mut r, 2), Ok(6));
        assert_eq!(get_vlc2(&vlc, &mut r, 2), 11);
        assert_eq!(get_vlc2(&vlc, &mut r, 2), 1);
        // Empty (all-zero) table builds and rejects everything.
        let vlc = ff_init_vlc(9, &[0, 0], &[0, 0]).unwrap();
        let mut r = gb(&[0x00]);
        assert_eq!(vlc.decode(&mut r, 16), None);
        assert_eq!(vlc.get_vlc2(&mut r, 2), -1);
    }
}
