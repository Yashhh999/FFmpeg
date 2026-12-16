//! MS-MPEG4 v1/v2/v3 and WMV1 decoder.
//!
//! Port of FFmpeg release/9.1:
//!   libavcodec/msmpeg4dec.c   (picture header, MB decode, block/DC decode,
//!                              MV decode, ext header)
//!   libavcodec/msmpeg4.c      (common init, DC predictor, coded-block pred)
//!   libavcodec/msmpeg4data.c  (RL / MV / DC / CBP tables)
//!   libavcodec/msmpeg4_vc1_data.c (WMV1 scan tables, MB type and DC tables)
//!   libavcodec/h263dec.c     (frame decode loop, slice loop)
//!   libavcodec/h263.c       (MV prediction, motion bookkeeping, loop filter)
//!   libavcodec/mpegvideo_dec.c (ff_mpv_reconstruct_mb)
//!   libavcodec/mpegvideo_motion.c (half-pel MC)
//!   libavcodec/mpegvideo_unquantize.c (H.263 intra dequant)
//!   libavcodec/mpeg4video.c  (AC/DC buffer cleaning)
//!   libavcodec/hpeldsp.c / videodsp_template.c (pixel ops, edge emulation)
//!
//! Supported: MSMPEG4 v1, v2, v3 and WMV1, yuv420p, I/P pictures with the
//! per-version block, DC/AC prediction, RL and motion tables, slice
//! structure, extradata/ext headers.
//!
//! Oracle coverage (tests/oracle_wmv.rs):
//! - MSMPEG4 v2, v3 and WMV1 are pixel-exact against the system FFmpeg 9.1
//!   decoder on 64x48/96x80/66x50 testsrc2 clips (low and high quality,
//!   odd sizes, and a 100 kbit/s WMV1 clip that enables `inter_intra_pred`).
//! - MSMPEG4 v1 has no encoder in the system FFmpeg build and no sample
//!   stream was available; its paths are ported literally but unverified
//!   beyond the never-panic test.
//! - Multi-slice streams are ported but unverified (the FFmpeg MSMPEG4
//!   encoder rejects more than one slice).
//!
//! Deliberately not supported (clean error / documented difference):
//! - Error concealment (`error_resilience.c`): clean streams are exact;
//!   after a mid-frame error only the macroblocks decoded so far are
//!   output.
//! - `lowres`, `AV_CODEC_FLAG_GRAY`, and non-yuv420p output.
//!
//! Blocks are kept in raster order (the IDCT is a raster IDCT), so every
//! `idct_permutation[...]` lookup of the C code collapses to the identity.

use crate::idct::{idct_add, idct_put};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_MSMPEG4V1, AV_CODEC_ID_MSMPEG4V2, AV_CODEC_ID_WMV1,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{pixfmt::*, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[path = "msmpeg4_tables.rs"]
pub(crate) mod tables;
use tables::*;

// ============================================================================
// Constants (mpegutils.h, h263dec.h, mpegvideo.h)
// ============================================================================

pub(crate) const AV_PICTURE_TYPE_I: i32 = 1;
pub(crate) const AV_PICTURE_TYPE_P: i32 = 2;

pub(crate) const MB_TYPE_INTRA: i32 = 1;
pub(crate) const MB_TYPE_16X16: i32 = 1 << 3;
pub(crate) const MB_TYPE_FORWARD_MV: i32 = 1 << 12;
pub(crate) const MB_TYPE_SKIP: i32 = 1 << 17;

pub(crate) const MV_DIR_FORWARD: i32 = 1;
pub(crate) const MV_TYPE_16X16: i32 = 0;

pub(crate) const DC_MAX: i32 = 119;

const II_BITRATE: i32 = 128 * 1024;
const MBAC_BITRATE: i32 = 50 * 1024;

/// `AVCodecContext.workaround_bugs` defaults to `FF_BUG_AUTODETECT` for the
/// CLI / decoder-trait invocation this port mirrors.
const WORKAROUND_BUGS_DEFAULT: bool = true;

/// `AVERROR_PATCHWELCOME` = -MKTAG('P','A','W','E').
pub(crate) const AVERROR_PATCHWELCOME: i32 = -0x4557_4150;

pub(crate) const FRAME_SKIPPED: i32 = 1;

/// Identity `ff_default_chroma_qscale_table`.
pub(crate) const DEFAULT_CHROMA_QSCALE_TABLE: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];

// ============================================================================
// Bit reader (GetBitContext with UNCHECKED_BITSTREAM_READER, zero padded)
// ============================================================================

#[derive(Clone)]
pub(crate) struct Gd<'a> {
    data: &'a [u8],
    index: i64,
    size_in_bits: i64,
}

impl<'a> Gd<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            index: 0,
            size_in_bits: (data.len() as i64) * 8,
        }
    }

    #[inline]
    pub(crate) fn get_bits_count(&self) -> i64 {
        self.index
    }

    #[inline]
    pub(crate) fn get_bits_left(&self) -> i64 {
        self.size_in_bits - self.index
    }

    #[inline]
    fn byte(&self, i: i64) -> u8 {
        if i >= 0 && (i as usize) < self.data.len() {
            self.data[i as usize]
        } else {
            0
        }
    }

    /// `UPDATE_CACHE`: `(uint32_t)(AV_RB64(buf + idx>>3) << (idx&7) >> 32)`.
    #[inline]
    fn cache(&self) -> u32 {
        let byte = self.index >> 3;
        let bit = (self.index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..8 {
            v = (v << 8) | self.byte(byte + k) as u64;
        }
        ((v << bit) >> 32) as u32
    }

    /// `SHOW_UBITS` for 0..=32 bits.
    #[inline]
    pub(crate) fn show_bits(&self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        if n >= 32 {
            return self.cache();
        }
        self.cache() >> (32 - n as u32)
    }

    #[inline]
    pub(crate) fn get_bits(&mut self, n: i32) -> u32 {
        let v = self.show_bits(n);
        self.index += n as i64;
        v
    }

    #[inline]
    pub(crate) fn get_bits1(&mut self) -> u32 {
        let byte = self.byte(self.index >> 3);
        let shift = (self.index & 7) as u32;
        self.index += 1;
        ((byte << shift) >> 7) as u32
    }

    #[inline]
    pub(crate) fn get_bits_long(&mut self, n: i32) -> u32 {
        self.get_bits(n)
    }

    #[inline]
    pub(crate) fn skip_bits(&mut self, n: i32) {
        self.index += n as i64;
    }

    /// `SHOW_SBITS(name, gb, n)`.
    #[inline]
    pub(crate) fn show_sbits(&self, n: i32) -> i32 {
        let v = self.show_bits(n) as i32;
        let shift = 32 - n as u32;
        (v << shift) >> shift
    }
}

// ============================================================================
// VLC (libavcodec/vlc.c build_table, multi-level)
// ============================================================================

#[derive(Clone, Copy, Default)]
pub(crate) struct VlcEntry {
    pub sym: i32,
    /// > 0: code length; < 0: number of bits of the sub-table at `sym`.
    pub len: i32,
}

#[derive(Clone)]
pub(crate) struct Vlc {
    pub bits: i32,
    pub table: Vec<VlcEntry>,
}

#[derive(Clone, Copy)]
struct VlcCode {
    bits: i32,
    code: u32,
    symbol: i32,
}

impl Vlc {
    fn alloc(&mut self, size: usize) -> usize {
        let idx = self.table.len();
        self.table.resize(idx + size, VlcEntry::default());
        idx
    }

    fn build(&mut self, table_nb_bits: i32, codes: &mut [VlcCode]) -> i32 {
        let table_size = 1usize << table_nb_bits;
        let table_index = self.alloc(table_size);
        let mut i = 0usize;
        while i < codes.len() {
            let n = codes[i].bits;
            let code = codes[i].code;
            let symbol = codes[i].symbol;
            if n <= table_nb_bits {
                let mut j = (code >> (32 - table_nb_bits)) as usize;
                let nb = 1usize << (table_nb_bits - n);
                for _ in 0..nb {
                    let e = &mut self.table[table_index + j];
                    e.len = n;
                    e.sym = symbol;
                    j += 1;
                }
                i += 1;
            } else {
                let n2 = n - table_nb_bits;
                let code_prefix = code >> (32 - table_nb_bits);
                let mut subtable_bits = n2;
                codes[i].bits = n2;
                codes[i].code = code << table_nb_bits;
                let mut k = i + 1;
                while k < codes.len() {
                    let nk = codes[k].bits - table_nb_bits;
                    if nk <= 0 {
                        break;
                    }
                    if codes[k].code >> (32 - table_nb_bits) != code_prefix {
                        break;
                    }
                    codes[k].bits = nk;
                    codes[k].code <<= table_nb_bits;
                    subtable_bits = subtable_bits.max(nk);
                    k += 1;
                }
                subtable_bits = subtable_bits.min(table_nb_bits);
                let j = code_prefix as usize;
                self.table[table_index + j].len = -subtable_bits;
                let index = self.build(subtable_bits, &mut codes[i..k]);
                self.table[table_index + j].sym = index;
                i = k;
            }
        }
        for t in table_index..table_index + table_size {
            if self.table[t].len == 0 {
                self.table[t].sym = -1;
            }
        }
        table_index as i32
    }

    /// `ff_vlc_init_sparse`: items are `(code, len, symbol)` in C table order.
    pub(crate) fn from_sparse(nb_bits: i32, items: &[(u32, u8, i32)]) -> Vlc {
        let mut codes: Vec<VlcCode> = Vec::with_capacity(items.len());
        for &(code, len, sym) in items {
            if len as i32 > nb_bits {
                codes.push(VlcCode {
                    bits: len as i32,
                    code: code << (32 - len as u32),
                    symbol: sym,
                });
            }
        }
        codes.sort_by_key(|c| c.code >> 1);
        for &(code, len, sym) in items {
            if len != 0 && len as i32 <= nb_bits {
                codes.push(VlcCode {
                    bits: len as i32,
                    code: code << (32 - len as u32),
                    symbol: sym,
                });
            }
        }
        let mut vlc = Vlc {
            bits: nb_bits,
            table: Vec::new(),
        };
        vlc.build(nb_bits, &mut codes);
        vlc
    }

    /// `ff_vlc_init_from_lengths`: canonical codes from code lengths.
    pub(crate) fn from_lengths(nb_bits: i32, lens: &[u8], symbols: &[u16]) -> Vlc {
        let mut codes: Vec<VlcCode> = Vec::with_capacity(lens.len());
        let mut code: u64 = 0;
        for (i, &l) in lens.iter().enumerate() {
            let len = l as i32;
            if len > 0 {
                codes.push(VlcCode {
                    bits: len,
                    code: code as u32,
                    symbol: symbols[i] as i32,
                });
            }
            if len == 0 {
                continue;
            }
            code += 1u64 << (32 - len);
        }
        let mut vlc = Vlc {
            bits: nb_bits,
            table: Vec::new(),
        };
        vlc.build(nb_bits, &mut codes);
        vlc
    }

    /// `get_vlc2`: at most `max_depth` levels.
    pub(crate) fn get(&self, gb: &mut Gd, max_depth: i32) -> i32 {
        let mut nb_bits = self.bits;
        let mut index = gb.show_bits(nb_bits) as usize;
        let mut e = self
            .table
            .get(index)
            .copied()
            .unwrap_or(VlcEntry { sym: -1, len: 0 });
        let mut depth = 1;
        while e.len < 0 && depth < max_depth {
            gb.skip_bits(nb_bits);
            nb_bits = -e.len;
            index = gb.show_bits(nb_bits) as usize + e.sym.max(0) as usize;
            e = self
                .table
                .get(index)
                .copied()
                .unwrap_or(VlcEntry { sym: -1, len: 0 });
            depth += 1;
        }
        gb.skip_bits(e.len);
        e.sym
    }
}

// ============================================================================
// RL tables (libavcodec/rl.c)
// ============================================================================

pub(crate) struct RlDef {
    pub n: usize,
    pub last: usize,
    pub vlc: &'static [[u16; 2]],
    pub run: &'static [i8],
    pub level: &'static [i8],
}

#[derive(Clone, Copy, Default)]
pub(crate) struct RlVlcEntry {
    pub len8: i32,
    pub level: i32,
    pub run: i32,
}

pub(crate) struct RlRuntime {
    pub max_level: [[i8; 65]; 2],
    pub max_run: [[i8; 65]; 2],
    /// One table per qscale (only q=0 for the intra tables).
    pub vlc: Vec<Vec<RlVlcEntry>>,
}

impl RlRuntime {
    fn new(def: &RlDef, all_qscales: bool) -> Self {
        let mut max_level = [[0i8; 65]; 2];
        let mut max_run = [[0i8; 65]; 2];
        for last in 0..2 {
            let (start, end) = if last == 0 {
                (0, def.last)
            } else {
                (def.last, def.n)
            };
            for i in start..end {
                let run = (def.run[i] as usize).min(64);
                let level = (def.level[i] as usize).min(64);
                if def.level[i] > max_level[last][run] {
                    max_level[last][run] = def.level[i];
                }
                if def.run[i] > max_run[last][level] {
                    max_run[last][level] = def.run[i];
                }
            }
        }

        let items: Vec<(u32, u8, i32)> = (0..=def.n)
            .map(|i| (def.vlc[i][0] as u32, def.vlc[i][1] as u8, i as i32))
            .collect();
        let root = Vlc::from_sparse(9, &items);

        let nq = if all_qscales { 32 } else { 1 };
        let mut vlc = Vec::with_capacity(nq);
        for q in 0..nq {
            let (qmul, qadd) = if q == 0 {
                (1, 0)
            } else {
                (q as i32 * 2, (q as i32 - 1) | 1)
            };
            let mut tab = Vec::with_capacity(root.table.len());
            for e in &root.table {
                let out = if e.len == 0 {
                    RlVlcEntry {
                        len8: 0,
                        level: 64,
                        run: 66,
                    }
                } else if e.len < 0 {
                    RlVlcEntry {
                        len8: e.len,
                        level: e.sym,
                        run: 0,
                    }
                } else if e.sym as usize == def.n {
                    RlVlcEntry {
                        len8: e.len,
                        level: 0,
                        run: 66,
                    }
                } else {
                    let idx = e.sym as usize;
                    let mut run = def.run[idx] as i32 + 1;
                    let level = def.level[idx] as i32 * qmul + qadd;
                    if idx >= def.last {
                        run += 192;
                    }
                    RlVlcEntry {
                        len8: e.len,
                        level,
                        run,
                    }
                };
                tab.push(out);
            }
            vlc.push(tab);
        }
        Self {
            max_level,
            max_run,
            vlc,
        }
    }

    /// `GET_RL_VLC(level, run, re, gb, table, 9, 2, ...)`.
    pub(crate) fn get(&self, q: usize, gb: &mut Gd) -> (i32, i32) {
        let tab = &self.vlc[q.min(self.vlc.len() - 1)];
        let mut idx = gb.show_bits(9) as usize;
        let mut e = tab.get(idx).copied().unwrap_or_default();
        if e.len8 < 0 {
            gb.skip_bits(9);
            idx = gb.show_bits(-e.len8) as usize + e.level.max(0) as usize;
            e = tab.get(idx).copied().unwrap_or_default();
        }
        gb.skip_bits(e.len8);
        (e.level, e.run)
    }
}

pub(crate) const RL_TABLES: [RlDef; 6] = [
    RlDef {
        n: 132,
        last: 85,
        vlc: &TABLE0_VLC,
        run: &TABLE0_RUN,
        level: &TABLE0_LEVEL,
    },
    RlDef {
        n: 185,
        last: 119,
        vlc: &TABLE2_VLC,
        run: &TABLE2_RUN,
        level: &TABLE2_LEVEL,
    },
    RlDef {
        n: 102,
        last: 67,
        vlc: &MPEG4_INTRA_VLC,
        run: &MPEG4_INTRA_RUN,
        level: &MPEG4_INTRA_LEVEL,
    },
    RlDef {
        n: 148,
        last: 81,
        vlc: &TABLE1_VLC,
        run: &TABLE1_RUN,
        level: &TABLE1_LEVEL,
    },
    RlDef {
        n: 168,
        last: 99,
        vlc: &TABLE4_VLC,
        run: &TABLE4_RUN,
        level: &TABLE4_LEVEL,
    },
    RlDef {
        n: 102,
        last: 58,
        vlc: &INTER_VLC,
        run: &INTER_RUN,
        level: &INTER_LEVEL,
    },
];

// ============================================================================
// Static decoder tables
// ============================================================================

pub(crate) struct Tables {
    pub mv: [Vlc; 2],
    pub v2_dc_lum: Vlc,
    pub v2_dc_chroma: Vlc,
    pub v2_intra_cbpc: Vlc,
    pub v2_mb_type: Vlc,
    pub mb_non_intra: [Vlc; 4],
    pub inter_intra: Vlc,
    pub msmp4_mb_i: Vlc,
    pub msmp4_dc: [[Vlc; 2]; 2],
    pub h263_intra_mcbpc: Vlc,
    pub h263_inter_mcbpc: Vlc,
    pub h263_cbpy: Vlc,
    pub h263_mv: Vlc,
    pub rl: Vec<RlRuntime>,
}

pub(crate) fn tables() -> &'static Tables {
    use std::sync::OnceLock;
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let pair_u8 = |t: &[[u8; 2]]| -> Vec<(u32, u8, i32)> {
            t.iter()
                .enumerate()
                .map(|(i, e)| (e[0] as u32, e[1], i as i32))
                .collect()
        };
        let pair_u16 = |t: &[[u16; 2]]| -> Vec<(u32, u8, i32)> {
            t.iter()
                .enumerate()
                .map(|(i, e)| (e[0] as u32, e[1] as u8, i as i32))
                .collect()
        };
        let pair_u32 = |t: &[[u32; 2]]| -> Vec<(u32, u8, i32)> {
            t.iter()
                .enumerate()
                .map(|(i, e)| (e[0], e[1] as u8, i as i32))
                .collect()
        };

        // init_h263_dc_for_msmpeg4: inverted H.263 DC codes.
        let v2_dc_tab = |src: &[[u8; 2]]| -> Vec<(u32, u8, i32)> {
            let mut out = Vec::with_capacity(512);
            for level in -256i32..256 {
                let size = if level == 0 {
                    0
                } else {
                    32 - level.unsigned_abs().leading_zeros() as i32
                };
                let l = if level < 0 {
                    (-level) ^ ((1 << size) - 1)
                } else {
                    level
                };
                let mut uni_code = src[size as usize][0] as u32;
                let mut uni_len = src[size as usize][1] as i32;
                uni_code ^= (1u32 << uni_len) - 1;
                if size > 0 {
                    uni_code <<= size;
                    uni_code |= l as u32;
                    uni_len += size;
                    if size > 8 {
                        uni_code <<= 1;
                        uni_code |= 1;
                        uni_len += 1;
                    }
                }
                out.push((uni_code, uni_len as u8, level + 256));
            }
            out
        };

        let mut rl = Vec::with_capacity(6);
        for (i, def) in RL_TABLES.iter().enumerate() {
            rl.push(RlRuntime::new(def, i >= 3));
        }

        Tables {
            mv: [
                Vlc::from_lengths(9, &MSMP4_MV_TABLE0_LENS, &MSMP4_MV_TABLE0),
                Vlc::from_lengths(9, &MSMP4_MV_TABLE1_LENS, &MSMP4_MV_TABLE1),
            ],
            v2_dc_lum: Vlc::from_sparse(9, &v2_dc_tab(&MPEG4_DCTAB_LUM)),
            v2_dc_chroma: Vlc::from_sparse(9, &v2_dc_tab(&MPEG4_DCTAB_CHROM)),
            v2_intra_cbpc: Vlc::from_sparse(3, &pair_u8(&V2_INTRA_CBPC)),
            v2_mb_type: Vlc::from_sparse(7, &pair_u8(&V2_MB_TYPE)),
            mb_non_intra: [
                Vlc::from_sparse(9, &pair_u32(&TABLE_MB_NON_INTRA2)),
                Vlc::from_sparse(9, &pair_u32(&TABLE_MB_NON_INTRA3)),
                Vlc::from_sparse(9, &pair_u32(&TABLE_MB_NON_INTRA4)),
                Vlc::from_sparse(9, &pair_u32(&TABLE_MB_NON_INTRA)),
            ],
            inter_intra: Vlc::from_sparse(3, &pair_u8(&TABLE_INTER_INTRA)),
            msmp4_mb_i: Vlc::from_sparse(9, &pair_u16(&MSMP4_MB_I_TABLE)),
            msmp4_dc: [
                [
                    Vlc::from_sparse(9, &pair_u32(&MSMP4_DC_TABLES[0][0])),
                    Vlc::from_sparse(9, &pair_u32(&MSMP4_DC_TABLES[0][1])),
                ],
                [
                    Vlc::from_sparse(9, &pair_u32(&MSMP4_DC_TABLES[1][0])),
                    Vlc::from_sparse(9, &pair_u32(&MSMP4_DC_TABLES[1][1])),
                ],
            ],
            h263_intra_mcbpc: Vlc::from_sparse(
                9,
                &H263_INTRA_MCBPC_CODE
                    .iter()
                    .zip(H263_INTRA_MCBPC_BITS.iter())
                    .enumerate()
                    .map(|(i, (&c, &b))| (c as u32, b, i as i32))
                    .collect::<Vec<_>>(),
            ),
            h263_inter_mcbpc: Vlc::from_sparse(
                9,
                &H263_INTER_MCBPC_CODE
                    .iter()
                    .zip(H263_INTER_MCBPC_BITS.iter())
                    .enumerate()
                    .map(|(i, (&c, &b))| (c as u32, b, i as i32))
                    .collect::<Vec<_>>(),
            ),
            h263_cbpy: Vlc::from_sparse(6, &pair_u8(&H263_CBPY_TAB)),
            h263_mv: Vlc::from_sparse(9, &pair_u8(&H263_MVTAB)),
            rl,
        }
    })
}

// ============================================================================
// Small helpers
// ============================================================================

#[inline]
pub(crate) fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    if a > b {
        if c > b {
            if c > a {
                a
            } else {
                c
            }
        } else {
            b
        }
    } else if b > c {
        if c > a {
            c
        } else {
            a
        }
    } else {
        b
    }
}

#[inline]
pub(crate) fn clip_i32(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `decode012`: 0 -> 0, 10 -> 1, 11 -> 2.
#[inline]
pub(crate) fn decode012(gb: &mut Gd) -> i32 {
    let n = gb.get_bits1() as i32;
    if n == 0 {
        0
    } else {
        gb.get_bits1() as i32 + 1
    }
}

/// `FASTDIV(a, b)`: `(uint32_t)(((uint64_t)a * ff_inverse[b]) >> 32)`.
#[inline]
pub(crate) fn fastdiv(a: i32, b: usize) -> i32 {
    let inv = FF_INVERSE[b.min(256)] as u64;
    let prod = ((a as i64) as u64).wrapping_mul(inv);
    ((prod >> 32) as u32) as i32
}

/// `ROUNDED_DIV(a, b)` for positive b.
#[inline]
pub(crate) fn rounded_div(a: i64, b: i64) -> i64 {
    if a >= 0 {
        (a + b / 2) / b
    } else {
        -((-a + b / 2) / b)
    }
}

// ============================================================================
// Version
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MsVersion {
    V1,
    V2,
    V3,
    Wmv1,
    Wmv2,
}

impl MsVersion {
    pub(crate) fn name(self) -> &'static str {
        match self {
            MsVersion::V1 => "msmpeg4v1",
            MsVersion::V2 => "msmpeg4v2",
            MsVersion::V3 => "msmpeg4",
            MsVersion::Wmv1 => "wmv1",
            MsVersion::Wmv2 => "wmv2",
        }
    }

    #[inline]
    pub(crate) fn at_least_wmv1(self) -> bool {
        matches!(self, MsVersion::Wmv1 | MsVersion::Wmv2)
    }
}

// ============================================================================
// Pixel ops (hpeldsp.c C paths)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PixOp {
    Put,
    PutNoRnd,
    #[allow(dead_code)]
    Avg,
}

#[inline]
pub(crate) fn avg2(a: u8, b: u8, rnd: bool) -> u8 {
    if rnd {
        ((a as u32 + b as u32 + 1) >> 1) as u8
    } else {
        ((a as u32 + b as u32) >> 1) as u8
    }
}

/// `put_pixels8_xy2_8_c` / `no_rnd` variant for one pixel.
#[inline]
pub(crate) fn xy2_pixel(a: u8, b: u8, c: u8, d: u8, rnd: bool) -> u8 {
    let (a, b, c, d) = (a as u32, b as u32, c as u32, d as u32);
    let r = if rnd { 2 } else { 1 };
    let l0 = (a & 3) + (b & 3) + r;
    let h0 = ((a & 0xFC) >> 2) + ((b & 0xFC) >> 2);
    let l1 = (c & 3) + (d & 3);
    let h1 = ((c & 0xFC) >> 2) + ((d & 0xFC) >> 2);
    (h0 + h1 + (((l0 + l1) >> 2) & 0x0F)) as u8
}

/// `pix_op[dxy](block, pixels, line_size, h)` for 8-pixel-wide blocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pix_op8(
    op: PixOp,
    dxy: usize,
    dst: &mut [u8],
    dst_off: usize,
    dst_ls: usize,
    src: &[u8],
    src_off: usize,
    src_ls: usize,
    hgt: usize,
) {
    let rnd = op != PixOp::PutNoRnd;
    for y in 0..hgt {
        let s = src_off + y * src_ls;
        let d = dst_off + y * dst_ls;
        if d + 8 > dst.len() {
            break;
        }
        for x in 0..8 {
            let v = match dxy {
                0 => src.get(s + x).copied().unwrap_or(0),
                1 => avg2(
                    src.get(s + x).copied().unwrap_or(0),
                    src.get(s + x + 1).copied().unwrap_or(0),
                    rnd,
                ),
                2 => avg2(
                    src.get(s + x).copied().unwrap_or(0),
                    src.get(s + src_ls + x).copied().unwrap_or(0),
                    rnd,
                ),
                _ => xy2_pixel(
                    src.get(s + x).copied().unwrap_or(0),
                    src.get(s + x + 1).copied().unwrap_or(0),
                    src.get(s + src_ls + x).copied().unwrap_or(0),
                    src.get(s + src_ls + x + 1).copied().unwrap_or(0),
                    rnd,
                ),
            };
            dst[d + x] = match op {
                PixOp::Avg => avg2(dst[d + x], v, true),
                _ => v,
            };
        }
    }
}

/// `emulated_edge_mc` (videodsp_template.c, 8-bit). `origin` locates the
/// source picture origin inside `src`; coordinates are relative to it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emulated_edge_mc(
    buf: &mut [u8],
    buf_ls: usize,
    src: &[u8],
    src_ls: usize,
    origin: usize,
    block_w: usize,
    block_h: usize,
    src_x: i32,
    src_y: i32,
    w: i32,
    h: i32,
) {
    if w == 0 || h == 0 {
        return;
    }
    let mut px = src_x;
    let mut py = src_y;
    if py >= h {
        py = h - 1;
    } else if py <= -(block_h as i32) {
        py = 1 - block_h as i32;
    }
    if px >= w {
        px = w - 1;
    } else if px <= -(block_w as i32) {
        px = 1 - block_w as i32;
    }
    let start_y = (-py).max(0) as usize;
    let start_x = (-px).max(0) as usize;
    let end_y = (block_h as i32).min(h - py).max(0) as usize;
    let end_x = (block_w as i32).min(w - px).max(0) as usize;
    let ww = end_x.saturating_sub(start_x);
    let read = |x: i32, y: i32| -> u8 {
        let idx = origin as i64 + y as i64 * src_ls as i64 + x as i64;
        if idx >= 0 && (idx as usize) < src.len() {
            src[idx as usize]
        } else {
            0
        }
    };
    for yy in 0..start_y {
        for xx in 0..ww {
            let sx = px + start_x as i32 + xx as i32;
            let d = yy * buf_ls + start_x + xx;
            if d < buf.len() {
                buf[d] = read(sx, py + start_y as i32);
            }
        }
    }
    for yy in start_y..end_y {
        for xx in 0..ww {
            let sx = px + start_x as i32 + xx as i32;
            let d = yy * buf_ls + start_x + xx;
            if d < buf.len() {
                buf[d] = read(sx, py + yy as i32);
            }
        }
    }
    let last = end_y as i32 - 1;
    for yy in end_y..block_h {
        for xx in 0..ww {
            let sx = px + start_x as i32 + xx as i32;
            let d = yy * buf_ls + start_x + xx;
            if d < buf.len() {
                buf[d] = if last >= 0 { read(sx, py + last) } else { 0 };
            }
        }
    }
    for yy in 0..block_h {
        let row_start = yy * buf_ls;
        if row_start + block_w > buf.len() {
            break;
        }
        for x in 0..start_x {
            buf[row_start + x] = if start_x < end_x {
                buf[row_start + start_x]
            } else {
                0
            };
        }
        for x in end_x..block_w {
            buf[row_start + x] = if end_x > start_x {
                buf[row_start + end_x - 1]
            } else {
                0
            };
        }
    }
}

// ============================================================================
// Picture
// ============================================================================

/// A decoded picture. `width`/`height` are the padded macroblock
/// dimensions (`h_edge_pos`/`v_edge_pos`); the visible frame is cropped on
/// output.
pub(crate) struct Pic {
    #[allow(dead_code)]
    pub width: i32,
    pub height: i32,
    pub planes: [Vec<u8>; 3],
    pub linesize: usize,
    pub uvlinesize: usize,
    /// `motion_val[0]`; `mv()` applies the C `+4` offset.
    pub motion: Vec<[i16; 2]>,
    pub mb_type: Vec<u32>,
    pub qscale: Vec<i8>,
    pub mbskip: Vec<u8>,
    pub reference: bool,
}

impl Pic {
    pub(crate) fn new(
        width: i32,
        height: i32,
        b8_array: usize,
        mv_table_size: usize,
        mb_array_size: usize,
        reference: bool,
    ) -> Self {
        let w = width as usize;
        let h = height as usize;
        let cw = w / 2;
        let ch = h / 2;
        Self {
            width,
            height,
            planes: [vec![0u8; w * h], vec![0u8; cw * ch], vec![0u8; cw * ch]],
            linesize: w,
            uvlinesize: cw,
            motion: vec![[0i16; 2]; b8_array + 4],
            mb_type: vec![0u32; mv_table_size],
            qscale: vec![0i8; mb_array_size],
            mbskip: vec![0u8; mb_array_size + 2],
            reference,
        }
    }

    #[inline]
    pub(crate) fn mv(&self, raw: i32) -> [i16; 2] {
        let i = raw + 4;
        if i >= 0 && (i as usize) < self.motion.len() {
            self.motion[i as usize]
        } else {
            [0, 0]
        }
    }

    #[inline]
    pub(crate) fn set_mv(&mut self, raw: i32, v: [i16; 2]) {
        let i = raw + 4;
        if i >= 0 && (i as usize) < self.motion.len() {
            self.motion[i as usize] = v;
        }
    }
}

// ============================================================================
// Decoder core state
// ============================================================================

pub(crate) struct MsCore {
    pub version: MsVersion,

    // geometry
    pub width: i32,
    pub height: i32,
    pub mb_width: i32,
    pub mb_height: i32,
    pub mb_stride: i32,
    pub mb_num: i32,
    pub b8_stride: i32,
    pub h_edge_pos: i32,
    pub v_edge_pos: i32,
    pub linesize: usize,
    pub uvlinesize: usize,
    pub b8_array: usize,
    pub mv_table_size: usize,
    pub mb_array_size: usize,
    pub yc_size: usize,
    pub prefix: usize,
    pub context_initialized: bool,

    // qscale state
    pub qscale: i32,
    pub chroma_qscale: i32,
    pub y_dc_scale: i32,
    pub c_dc_scale: i32,
    pub y_dc_scale_table: &'static [u8; 32],
    pub c_dc_scale_table: &'static [u8; 32],
    pub chroma_qscale_table: [u8; 32],

    // stream / header state
    pub pict_type: i32,
    pub no_rounding: i32,
    pub slice_height: i32,
    pub bit_rate: i32,
    pub flipflop_rounding: i32,
    pub mv_table_index: i32,
    pub rl_table_index: i32,
    pub rl_chroma_table_index: i32,
    pub dc_table_index: i32,
    pub use_skip_mb_code: i32,
    pub per_mb_rl_table: i32,
    pub esc3_level_length: i32,
    pub esc3_run_length: i32,
    pub inter_intra_pred: bool,
    pub h263_aic_dir: i32,

    // MB state
    pub mb_intra: bool,
    pub mb_skipped: bool,
    pub ac_pred: i32,
    pub mv_dir: i32,
    pub mv_type: i32,
    pub mv: [[[i32; 2]; 4]; 2],
    pub block: [[i16; 64]; 6],
    pub block_last_index: [i32; 6],
    pub block_index: [i32; 6],
    pub dest: [usize; 3],
    pub mb_x: i32,
    pub mb_y: i32,
    pub resync_mb_x: i32,
    pub resync_mb_y: i32,
    pub first_slice_line: bool,
    pub mspel: i32,
    pub loop_filter_flag: i32,
    pub last_dc: [i32; 3],

    // tables owned by the MpegEncContext
    pub dc_val: Vec<i16>,
    pub ac_val: Vec<[i16; 16]>,
    pub coded_block: Vec<u8>,
    pub mbintra_table: Vec<u8>,
    pub intra_scantable: [u8; 64],
    pub inter_scantable: [u8; 64],
    pub intra_raster_end: [u8; 64],
    pub perm_h: [u8; 64],
    pub perm_v: [u8; 64],

    // pictures
    pub cur: Option<Pic>,
    pub last: Option<Pic>,
}

impl MsCore {
    pub(crate) fn new(version: MsVersion) -> Self {
        let intra_scantable = if version.at_least_wmv1() {
            WMV1_SCANTABLE[1]
        } else {
            ZIGZAG
        };
        let inter_scantable = if version.at_least_wmv1() {
            WMV1_SCANTABLE[0]
        } else {
            ZIGZAG
        };
        let (perm_h, perm_v) = if version.at_least_wmv1() {
            (WMV1_SCANTABLE[2], WMV1_SCANTABLE[3])
        } else {
            (ALTERNATE_HORIZONTAL_SCAN, ALTERNATE_VERTICAL_SCAN)
        };
        let (y_dc_scale_table, c_dc_scale_table): (&'static [u8; 32], &'static [u8; 32]) =
            match version {
                MsVersion::V1 | MsVersion::V2 => {
                    (&MPEG12_DC_SCALE_TABLE[0], &MPEG12_DC_SCALE_TABLE[0])
                }
                MsVersion::V3 => {
                    // workaround_bugs defaults to FF_BUG_AUTODETECT.
                    if WORKAROUND_BUGS_DEFAULT {
                        (&OLD_Y_DC_SCALE, &WMV1_C_DC_SCALE)
                    } else {
                        (&MPEG4_Y_DC_SCALE, &MPEG4_C_DC_SCALE)
                    }
                }
                MsVersion::Wmv1 | MsVersion::Wmv2 => (&WMV1_Y_DC_SCALE, &WMV1_C_DC_SCALE),
            };
        let mut s = Self {
            version,
            width: 0,
            height: 0,
            mb_width: 0,
            mb_height: 0,
            mb_stride: 0,
            mb_num: 0,
            b8_stride: 0,
            h_edge_pos: 0,
            v_edge_pos: 0,
            linesize: 0,
            uvlinesize: 0,
            b8_array: 0,
            mv_table_size: 0,
            mb_array_size: 0,
            yc_size: 0,
            prefix: 0,
            context_initialized: false,
            qscale: 0,
            chroma_qscale: 0,
            y_dc_scale: 0,
            c_dc_scale: 0,
            y_dc_scale_table,
            c_dc_scale_table,
            chroma_qscale_table: DEFAULT_CHROMA_QSCALE_TABLE,
            pict_type: 0,
            no_rounding: 0,
            slice_height: 0,
            bit_rate: 0,
            flipflop_rounding: 0,
            mv_table_index: 0,
            rl_table_index: 0,
            rl_chroma_table_index: 0,
            dc_table_index: 0,
            use_skip_mb_code: 0,
            per_mb_rl_table: 0,
            esc3_level_length: 0,
            esc3_run_length: 0,
            inter_intra_pred: false,
            h263_aic_dir: 0,
            mb_intra: false,
            mb_skipped: false,
            ac_pred: 0,
            mv_dir: 0,
            mv_type: 0,
            mv: [[[0; 2]; 4]; 2],
            block: [[0; 64]; 6],
            block_last_index: [-1; 6],
            block_index: [0; 6],
            dest: [0; 3],
            mb_x: 0,
            mb_y: 0,
            resync_mb_x: 0,
            resync_mb_y: 0,
            first_slice_line: false,
            mspel: 0,
            loop_filter_flag: 0,
            last_dc: [128, 128, 128],
            dc_val: Vec::new(),
            ac_val: Vec::new(),
            coded_block: Vec::new(),
            mbintra_table: Vec::new(),
            intra_scantable,
            inter_scantable,
            intra_raster_end: [0; 64],
            perm_h,
            perm_v,
            cur: None,
            last: None,
        };
        let mut end = -1i32;
        for i in 0..64 {
            end = end.max(s.intra_scantable[i] as i32);
            s.intra_raster_end[i] = end as u8;
        }
        s
    }

    /// `ff_mpv_init_context_frame` (H.263/MPEG-4 relevant buffers).
    pub(crate) fn init_context_frame(&mut self, width: i32, height: i32) {
        self.width = width;
        self.height = height;
        self.mb_height = (height + 15) / 16;
        self.mb_width = (width + 15) / 16;
        self.mb_stride = self.mb_width + 1;
        self.b8_stride = self.mb_width * 2 + 1;
        self.h_edge_pos = self.mb_width * 16;
        self.v_edge_pos = self.mb_height * 16;
        self.mb_num = self.mb_width * self.mb_height;
        self.linesize = self.h_edge_pos as usize;
        self.uvlinesize = (self.h_edge_pos / 2) as usize;
        self.b8_array = (self.b8_stride * self.mb_height * 2) as usize;
        self.yc_size = self.b8_array + 2 * (self.mb_stride * (self.mb_height + 1)) as usize;
        self.mb_array_size = (self.mb_height * self.mb_stride) as usize;
        self.mv_table_size = ((self.mb_height + 2) * self.mb_stride + 1) as usize;
        self.prefix = (self.b8_stride + 1) as usize;

        self.dc_val = vec![1024i16; self.yc_size + self.prefix + 16];
        self.ac_val = vec![[0i16; 16]; self.yc_size + self.prefix + 16];
        self.mbintra_table = vec![0u8; self.mb_array_size];
        if self.version != MsVersion::V1 && self.version != MsVersion::V2 {
            self.coded_block = vec![0u8; self.yc_size + self.prefix + 16];
        }
        self.context_initialized = true;
    }

    pub(crate) fn dc_index(&self, raw: i32) -> usize {
        (raw + self.prefix as i32).max(0) as usize
    }

    #[inline]
    pub(crate) fn cb_index(&self, raw: i32) -> usize {
        (raw + self.prefix as i32).max(0) as usize
    }

    /// `ff_set_qscale`.
    pub(crate) fn set_qscale(&mut self, mut qscale: i32) {
        if qscale < 1 {
            qscale = 1;
        } else if qscale > 31 {
            qscale = 31;
        }
        self.qscale = qscale;
        self.chroma_qscale = self.chroma_qscale_table[qscale as usize] as i32;
        self.y_dc_scale = self.y_dc_scale_table[qscale as usize] as i32;
        self.c_dc_scale = self.c_dc_scale_table[self.chroma_qscale as usize] as i32;
    }

    /// `ff_init_block_index` (PICT_FRAME, 8-bit, lowres 0).
    pub(crate) fn init_block_index(&mut self) {
        let b8 = self.b8_stride;
        let mb = self.mb_stride;
        let mbh = self.mb_height;
        let (x, y) = (self.mb_x, self.mb_y);
        self.block_index[0] = b8 * (y * 2) - 2 + x * 2;
        self.block_index[1] = b8 * (y * 2) - 1 + x * 2;
        self.block_index[2] = b8 * (y * 2 + 1) - 2 + x * 2;
        self.block_index[3] = b8 * (y * 2 + 1) - 1 + x * 2;
        self.block_index[4] = mb * (y + 1) + b8 * mbh * 2 + x - 1;
        self.block_index[5] = mb * (y + mbh + 2) + b8 * mbh * 2 + x - 1;
    }

    /// `ff_update_block_index` + dest computation.
    pub(crate) fn update_block_index(&mut self) {
        let ls = self.linesize;
        let uvls = self.uvlinesize;
        let x = self.mb_x as usize;
        let y = self.mb_y as usize;
        self.dest[0] = x * 16 + y * 16 * ls;
        self.dest[1] = x * 8 + y * 8 * uvls;
        self.dest[2] = self.dest[1];
        for i in 0..4 {
            self.block_index[i] += 2;
        }
        self.block_index[4] += 1;
        self.block_index[5] += 1;
    }

    #[inline]
    pub(crate) fn block_wrap(&self, n: usize) -> i32 {
        if n < 4 {
            self.b8_stride
        } else {
            self.mb_stride
        }
    }

    pub(crate) fn clear_blocks(&mut self) {
        for b in self.block.iter_mut() {
            b.fill(0);
        }
    }

    // ------------------------------------------------------------------
    // Motion vectors
    // ------------------------------------------------------------------

    /// `ff_h263_pred_motion(s, block, 0, &px, &py)`: returns the mot_val
    /// raw index.
    pub(crate) fn pred_motion(&mut self, block: usize) -> (i32, i32, i32) {
        let wrap = self.b8_stride;
        let off = [2i32, 1, 1, -1];
        let mot_idx = self.block_index[block];
        let a;
        let px;
        let py;
        {
            let pic = self.cur.as_mut().unwrap();
            a = pic.mv(mot_idx - 1);
            if self.first_slice_line && block < 3 {
                if block == 0 {
                    if self.mb_x == self.resync_mb_x {
                        return (0, 0, mot_idx);
                    } else if self.mb_x + 1 == self.resync_mb_x {
                        let c = pic.mv(mot_idx + off[block] - wrap);
                        if self.mb_x == 0 {
                            return (c[0] as i32, c[1] as i32, mot_idx);
                        }
                        return (
                            mid_pred(a[0] as i32, 0, c[0] as i32),
                            mid_pred(a[1] as i32, 0, c[1] as i32),
                            mot_idx,
                        );
                    } else {
                        return (a[0] as i32, a[1] as i32, mot_idx);
                    }
                } else if block == 1 {
                    if self.mb_x + 1 == self.resync_mb_x {
                        let c = pic.mv(mot_idx + off[block] - wrap);
                        return (
                            mid_pred(a[0] as i32, 0, c[0] as i32),
                            mid_pred(a[1] as i32, 0, c[1] as i32),
                            mot_idx,
                        );
                    }
                    return (a[0] as i32, a[1] as i32, mot_idx);
                } else {
                    let b = pic.mv(mot_idx - wrap);
                    let c = pic.mv(mot_idx + off[block] - wrap);
                    let a = if self.mb_x == self.resync_mb_x {
                        pic.set_mv(mot_idx - 1, [0, 0]);
                        [0i16, 0]
                    } else {
                        a
                    };
                    return (
                        mid_pred(a[0] as i32, b[0] as i32, c[0] as i32),
                        mid_pred(a[1] as i32, b[1] as i32, c[1] as i32),
                        mot_idx,
                    );
                }
            }
            let b = pic.mv(mot_idx - wrap);
            let c = pic.mv(mot_idx + off[block] - wrap);
            px = mid_pred(a[0] as i32, b[0] as i32, c[0] as i32);
            py = mid_pred(a[1] as i32, b[1] as i32, c[1] as i32);
        }
        (px, py, mot_idx)
    }

    /// `msmpeg4v2_decode_motion` (H.263 MV VLC, f_code = 1).
    pub(crate) fn decode_motion_v2(&self, gb: &mut Gd, pred: i32) -> i32 {
        let code = tables().h263_mv.get(gb, 2);
        if code < 0 {
            return 0xffff;
        }
        if code == 0 {
            return pred;
        }
        let sign = gb.get_bits1() as i32;
        let mut val = code;
        if sign != 0 {
            val = -val;
        }
        val += pred;
        if val <= -64 {
            val += 64;
        } else if val >= 64 {
            val -= 64;
        }
        val
    }

    /// `ff_msmpeg4_decode_motion`.
    pub(crate) fn decode_motion(&self, gb: &mut Gd, mx_ptr: &mut i32, my_ptr: &mut i32) {
        let mv_vlc = &tables().mv[self.mv_table_index.min(1) as usize];
        let sym = mv_vlc.get(gb, 2);
        let (mut mx, mut my) = if sym != 0 {
            (sym >> 8, sym & 0xFF)
        } else {
            (gb.get_bits(6) as i32, gb.get_bits(6) as i32)
        };
        mx += *mx_ptr - 32;
        my += *my_ptr - 32;
        if mx <= -64 {
            mx += 64;
        } else if mx >= 64 {
            mx -= 64;
        }
        if my <= -64 {
            my += 64;
        } else if my >= 64 {
            my -= 64;
        }
        *mx_ptr = mx;
        *my_ptr = my;
    }

    /// `ff_h263_update_motion_val`.
    pub(crate) fn update_motion_val(&mut self) {
        if self.mv_type != MV_TYPE_16X16 {
            return;
        }
        let wrap = self.b8_stride;
        let xy = self.block_index[0];
        let (mx, my) = if self.mb_intra {
            (0i16, 0i16)
        } else {
            (self.mv[0][0][0] as i16, self.mv[0][0][1] as i16)
        };
        let pic = self.cur.as_mut().unwrap();
        for i in [xy, xy + 1, xy + wrap, xy + 1 + wrap] {
            pic.set_mv(i, [mx, my]);
        }
    }

    /// `ff_h263_clean_intra_table_entries(s, mb_xy)`.
    pub(crate) fn clean_intra_table_entries(&mut self, mb_xy: i32) {
        let idx = mb_xy as usize;
        if idx >= self.mbintra_table.len() || self.mbintra_table[idx] == 0 {
            return;
        }
        self.mbintra_table[idx] = 0;
        let wrap = self.b8_stride;
        let xy = self.block_index[0];
        let uxy = self.block_index[4];
        let vxy = self.block_index[5];
        for i in [xy, xy + 1, xy + wrap, xy + 1 + wrap, uxy, vxy] {
            let di = self.dc_index(i);
            if di < self.dc_val.len() {
                self.dc_val[di] = 1024;
            }
        }
        for i in [xy + 1, xy + wrap, xy + 1 + wrap, uxy, vxy] {
            let ai = self.dc_index(i);
            if ai < self.ac_val.len() {
                self.ac_val[ai] = [0; 16];
            }
        }
    }

    /// `ff_mpeg4_clean_buffers` (slice start for v1-v3).
    pub(crate) fn mpeg4_clean_buffers(&mut self) {
        let mb_height = self.mb_height;
        let l_wrap = self.b8_stride;
        let l_xy = (2 * self.mb_y - 1) * l_wrap + self.mb_x * 2 - 1;
        let c_wrap = self.mb_stride;
        let u_xy = 2 * mb_height * l_wrap + self.mb_y * c_wrap + self.mb_x - 1;
        let v_xy = u_xy + c_wrap * (mb_height + 1);
        for k in 0..(l_wrap * 2 + 1) {
            let i = self.dc_index(l_xy + k);
            if i < self.ac_val.len() {
                self.ac_val[i] = [0; 16];
            }
        }
        for k in 0..=c_wrap {
            let i = self.dc_index(u_xy + k);
            if i < self.ac_val.len() {
                self.ac_val[i] = [0; 16];
            }
            let i = self.dc_index(v_xy + k);
            if i < self.ac_val.len() {
                self.ac_val[i] = [0; 16];
            }
        }
    }

    /// `ff_msmpeg4_coded_block_pred`.
    pub(crate) fn coded_block_pred(&mut self, n: usize) -> (i32, i32) {
        let xy = self.block_index[n];
        let wrap = self.b8_stride;
        let get = |cb: &Vec<u8>, i: i32| -> i32 {
            let j = self.cb_index(i);
            if j < cb.len() {
                cb[j] as i32
            } else {
                0
            }
        };
        let a = get(&self.coded_block, xy - 1);
        let b = get(&self.coded_block, xy - 1 - wrap);
        let c = get(&self.coded_block, xy - wrap);
        let pred = if b == c { a } else { c };
        (pred, xy)
    }

    pub(crate) fn set_coded_block(&mut self, raw: i32, val: u8) {
        let i = self.cb_index(raw);
        if i < self.coded_block.len() {
            self.coded_block[i] = val;
        }
    }

    // ------------------------------------------------------------------
    // DC / AC prediction
    // ------------------------------------------------------------------

    /// `ff_msmpeg4_pred_dc`: returns `(pred, dir)`.
    pub(crate) fn pred_dc(&mut self, n: usize) -> (i32, i32) {
        let scale = if n < 4 {
            self.y_dc_scale
        } else {
            self.c_dc_scale
        };
        let wrap = self.block_wrap(n);
        let base = self.block_index[n];
        let get = |dv: &Vec<i16>, i: i32| -> i32 {
            let j = self.dc_index(i);
            if j < dv.len() {
                dv[j] as i32
            } else {
                1024
            }
        };
        let mut a = get(&self.dc_val, base - 1);
        let mut b = get(&self.dc_val, base - 1 - wrap);
        let mut c = get(&self.dc_val, base - wrap);

        if self.first_slice_line && (n & 2) == 0 && !self.version.at_least_wmv1() {
            b = 1024;
            c = 1024;
        }

        if scale == 8 {
            a = (a + 4) / 8;
            b = (b + 4) / 8;
            c = (c + 4) / 8;
        } else {
            a = fastdiv(a + (scale >> 1), scale as usize);
            b = fastdiv(b + (scale >> 1), scale as usize);
            c = fastdiv(c + (scale >> 1), scale as usize);
        }

        let dir;
        let pred;
        if self.version.at_least_wmv1() {
            if self.inter_intra_pred {
                if n == 1 {
                    pred = a;
                    dir = 0;
                } else if n == 2 {
                    pred = c;
                    dir = 1;
                } else if n == 3 {
                    if (a - b).abs() < (b - c).abs() {
                        pred = c;
                        dir = 1;
                    } else {
                        pred = a;
                        dir = 0;
                    }
                } else {
                    let bs = 8i32;
                    let (w2, dest, pidx) = if n < 4 {
                        (
                            self.linesize,
                            (((n as i32) >> 1) + 2 * self.mb_y) as usize
                                * bs as usize
                                * self.linesize
                                + (((n as i32) & 1) + 2 * self.mb_x) as usize * bs as usize,
                            0usize,
                        )
                    } else {
                        (
                            self.uvlinesize,
                            self.mb_y as usize * bs as usize * self.uvlinesize
                                + self.mb_x as usize * bs as usize,
                            n - 3,
                        )
                    };
                    let sc = scale * 8;
                    let plane = &self.cur.as_ref().unwrap().planes[pidx];
                    let get_dc = |x0: i32, y0: i32| -> i32 {
                        let mut sum = 0i32;
                        for y in 0..bs as usize {
                            for x in 0..bs as usize {
                                let xx = x0 as i64 + x as i64;
                                let yy = y0 as i64 + y as i64;
                                if xx >= 0 && yy >= 0 {
                                    let o = yy as usize * w2 + xx as usize;
                                    if o < plane.len() {
                                        sum += plane[o] as i32;
                                    }
                                }
                            }
                        }
                        fastdiv(sum + (sc >> 1), sc as usize)
                    };
                    let x0 = (dest % w2) as i32;
                    let y0 = (dest / w2) as i32;
                    let a2 = if self.mb_x == 0 {
                        (1024 + (scale >> 1)) / scale
                    } else {
                        get_dc(x0 - bs, y0)
                    };
                    let c2 = if self.mb_y == 0 {
                        (1024 + (scale >> 1)) / scale
                    } else {
                        get_dc(x0, y0 - bs)
                    };
                    if self.h263_aic_dir == 0 {
                        pred = a2;
                        dir = 0;
                    } else if self.h263_aic_dir == 1 {
                        if n == 0 {
                            pred = c2;
                            dir = 1;
                        } else {
                            pred = a2;
                            dir = 0;
                        }
                    } else if self.h263_aic_dir == 2 {
                        if n == 0 {
                            pred = a2;
                            dir = 0;
                        } else {
                            pred = c2;
                            dir = 1;
                        }
                    } else {
                        pred = c2;
                        dir = 1;
                    }
                }
            } else if (a - b).abs() < (b - c).abs() {
                pred = c;
                dir = 1;
            } else {
                pred = a;
                dir = 0;
            }
        } else if (a - b).abs() <= (b - c).abs() {
            pred = c;
            dir = 1;
        } else {
            pred = a;
            dir = 0;
        }
        (pred, dir)
    }

    /// `ff_mpeg4_pred_ac`.
    pub(crate) fn pred_ac(&mut self, block: &mut [i16; 64], n: usize, dir: i32) {
        let qscale_table_xy = {
            let xy = if dir == 0 {
                self.mb_x - 1 + self.mb_y * self.mb_stride
            } else {
                self.mb_x + self.mb_y * self.mb_stride - self.mb_stride
            };
            if xy < 0 {
                0
            } else {
                self.cur
                    .as_ref()
                    .and_then(|p| p.qscale.get(xy as usize).copied())
                    .unwrap_or(0) as i32
            }
        };
        let base = self.dc_index(self.block_index[n]);
        if self.ac_pred != 0 {
            if dir == 0 {
                let idx = base.saturating_sub(1);
                let av = self.ac_val.get(idx).copied().unwrap_or([0; 16]);
                if self.mb_x == 0 || self.qscale == qscale_table_xy || n == 1 || n == 3 {
                    for i in 1..8 {
                        block[i << 3] = block[i << 3].wrapping_add(av[i]);
                    }
                } else {
                    for i in 1..8 {
                        block[i << 3] = block[i << 3].wrapping_add(rounded_div(
                            av[i] as i64 * qscale_table_xy as i64,
                            self.qscale as i64,
                        )
                            as i16);
                    }
                }
            } else {
                let idx = base.saturating_sub(self.block_wrap(n) as usize);
                let av = self.ac_val.get(idx).copied().unwrap_or([0; 16]);
                if self.mb_y == 0 || self.qscale == qscale_table_xy || n == 2 || n == 3 {
                    for i in 1..8 {
                        block[i] = block[i].wrapping_add(av[i + 8]);
                    }
                } else {
                    for i in 1..8 {
                        block[i] = block[i].wrapping_add(rounded_div(
                            av[i + 8] as i64 * qscale_table_xy as i64,
                            self.qscale as i64,
                        ) as i16);
                    }
                }
            }
        }
        let mut ac = self.ac_val.get(base).copied().unwrap_or([0; 16]);
        for i in 1..8 {
            ac[i] = block[i << 3];
        }
        for i in 1..8 {
            ac[8 + i] = block[i];
        }
        if base < self.ac_val.len() {
            self.ac_val[base] = ac;
        }
    }

    // ------------------------------------------------------------------
    // DC / AC block decode
    // ------------------------------------------------------------------

    pub(crate) fn decode_dc(&mut self, gb: &mut Gd, n: usize, dir_ptr: &mut i32) -> i32 {
        let mut level;
        if matches!(self.version, MsVersion::V1 | MsVersion::V2) {
            level = if n < 4 {
                tables().v2_dc_lum.get(gb, 3)
            } else {
                tables().v2_dc_chroma.get(gb, 3)
            };
            if level < 0 {
                *dir_ptr = 0;
                return -1;
            }
            level -= 256;
        } else {
            level = tables().msmp4_dc[self.dc_table_index.min(1) as usize][usize::from(n >= 4)]
                .get(gb, 3);
            if level == DC_MAX {
                level = gb.get_bits(8) as i32;
                if gb.get_bits1() != 0 {
                    level = -level;
                }
            } else if level != 0 && gb.get_bits1() != 0 {
                level = -level;
            }
        }

        if self.version == MsVersion::V1 {
            let i = if n < 4 { 0 } else { n - 3 };
            let pred = self.last_dc[i];
            level += pred;
            self.last_dc[i] = level;
        } else {
            let (pred, dir) = self.pred_dc(n);
            *dir_ptr = dir;
            level += pred;
            let scale = if n < 4 {
                self.y_dc_scale
            } else {
                self.c_dc_scale
            };
            let idx = self.dc_index(self.block_index[n]);
            if idx < self.dc_val.len() {
                self.dc_val[idx] = (level * scale) as i16;
            }
        }
        level
    }

    /// `ff_msmpeg4_decode_block`.
    pub(crate) fn decode_block(
        &mut self,
        gb: &mut Gd,
        n: usize,
        coded: bool,
        scan_table: Option<&[u8; 64]>,
    ) -> i32 {
        let mut block = self.block[n];
        let mut i: i32;
        let mut dc_pred_dir = -1i32;
        let rl_idx: usize;
        let qmul: i32;
        let qadd: i32;
        let run_diff: i32;
        let q: usize;
        let scan: [u8; 64];

        if self.mb_intra {
            qmul = 1;
            qadd = 0;
            let mut level = self.decode_dc(gb, n, &mut dc_pred_dir);
            if level < 0 && self.inter_intra_pred {
                level = 0;
            }
            if n < 4 {
                rl_idx = self.rl_table_index.min(2) as usize;
                if level > 256 * self.y_dc_scale && !self.inter_intra_pred {
                    return -1;
                }
            } else {
                rl_idx = 3 + self.rl_chroma_table_index.clamp(0, 2) as usize;
                if level > 256 * self.c_dc_scale && !self.inter_intra_pred {
                    return -1;
                }
            }
            block[0] = level as i16;
            run_diff = i32::from(self.version.at_least_wmv1());
            i = 0;
            if !coded {
                self.pred_ac(&mut block, n, dc_pred_dir);
                self.block[n] = block;
                self.block_last_index[n] = i;
                return 0;
            }
            scan = if self.ac_pred != 0 {
                if dc_pred_dir == 0 {
                    self.perm_v
                } else {
                    self.perm_h
                }
            } else {
                self.intra_scantable
            };
            q = 0;
        } else {
            qmul = self.qscale << 1;
            qadd = (self.qscale - 1) | 1;
            i = -1;
            rl_idx = 3 + self.rl_table_index.clamp(0, 2) as usize;
            run_diff = if self.version == MsVersion::V2 { 0 } else { 1 };
            if !coded {
                self.block_last_index[n] = i;
                return 0;
            }
            scan = scan_table.copied().unwrap_or(self.inter_scantable);
            q = self.qscale.clamp(0, 31) as usize;
        }

        loop {
            let (mut level, mut run) = tables().rl[rl_idx].get(q, gb);
            if level == 0 {
                // escape
                let cache = gb.show_bits(32);
                if self.version == MsVersion::V1 || (cache & 0x8000_0000) == 0 {
                    if self.version == MsVersion::V1 || (cache & 0x4000_0000) == 0 {
                        // third escape
                        if self.version != MsVersion::V1 {
                            gb.skip_bits(2);
                        }
                        if !self.version.at_least_wmv1() {
                            let last = gb.show_bits(1) as i32;
                            gb.skip_bits(1);
                            run = gb.show_bits(6) as i32;
                            gb.skip_bits(6);
                            let lv = gb.show_sbits(8);
                            gb.skip_bits(8);
                            level = if lv > 0 {
                                lv * qmul + qadd
                            } else {
                                lv * qmul - qadd
                            };
                            i += run + 1;
                            if last != 0 {
                                i += 192;
                            }
                        } else {
                            let last = gb.show_bits(1) as i32;
                            gb.skip_bits(1);
                            if self.esc3_level_length == 0 {
                                let mut ll;
                                if self.qscale < 8 {
                                    ll = gb.show_bits(3) as i32;
                                    gb.skip_bits(3);
                                    if ll == 0 {
                                        ll = 8 + gb.show_bits(1) as i32;
                                        gb.skip_bits(1);
                                    }
                                } else {
                                    ll = 2;
                                    while ll < 8 && gb.show_bits(1) == 0 {
                                        ll += 1;
                                        gb.skip_bits(1);
                                    }
                                    if ll < 8 {
                                        gb.skip_bits(1);
                                    }
                                }
                                self.esc3_level_length = ll;
                                self.esc3_run_length = gb.show_bits(2) as i32 + 3;
                                gb.skip_bits(2);
                            }
                            run = gb.show_bits(self.esc3_run_length) as i32;
                            gb.skip_bits(self.esc3_run_length);
                            let sign = gb.show_bits(1);
                            gb.skip_bits(1);
                            let mut lv = gb.show_bits(self.esc3_level_length) as i32;
                            gb.skip_bits(self.esc3_level_length);
                            if sign != 0 {
                                lv = -lv;
                            }
                            level = if lv > 0 {
                                lv * qmul + qadd
                            } else {
                                lv * qmul - qadd
                            };
                            i += run + 1;
                            if last != 0 {
                                i += 192;
                            }
                        }
                    } else {
                        // second escape
                        gb.skip_bits(2);
                        let (l2, r2) = tables().rl[rl_idx].get(q, gb);
                        let max_run = {
                            let r = &tables().rl[rl_idx];
                            let last = ((r2 >> 7) & 1) as usize;
                            let lev = ((l2 / qmul.max(1)) as usize).min(64);
                            r.max_run[last][lev] as i32
                        };
                        i += r2 + max_run + run_diff;
                        let ss = gb.show_sbits(1);
                        level = (l2 ^ ss) - ss;
                        gb.skip_bits(1);
                    }
                } else {
                    // first escape
                    gb.skip_bits(1);
                    let (l2, r2) = tables().rl[rl_idx].get(q, gb);
                    i += r2;
                    let max_level = {
                        let r = &tables().rl[rl_idx];
                        let last = ((r2 >> 7) & 1) as usize;
                        let idx = (((r2 - 1) & 63) as usize).min(64);
                        r.max_level[last][idx] as i32
                    };
                    level = l2 + max_level * qmul;
                    let ss = gb.show_sbits(1);
                    level = (level ^ ss) - ss;
                    gb.skip_bits(1);
                }
            } else {
                i += run;
                let ss = gb.show_sbits(1);
                level = (level ^ ss) - ss;
                gb.skip_bits(1);
            }

            if i > 62 {
                i -= 192;
                if (i & !63) != 0 {
                    let left = gb.get_bits_left();
                    // err_recognition defaults to 0, so C only rejects the
                    // overflow when the reader is past the end of packet.
                    if left >= 0 {
                        i = 63;
                        break;
                    } else {
                        return -1;
                    }
                }
                let si = (i.clamp(0, 63)) as usize;
                block[scan[si] as usize & 63] = level as i16;
                break;
            }
            let si = (i.clamp(0, 63)) as usize;
            block[scan[si] as usize & 63] = level as i16;
        }

        if self.mb_intra {
            self.pred_ac(&mut block, n, dc_pred_dir);
        }
        self.block[n] = block;
        self.block_last_index[n] = i;
        0
    }

    /// `ff_msmpeg4_decode_block(ms, block, n, coded, scan_table)` into an
    /// external block buffer (WMV2 ABT second block).
    pub(crate) fn decode_block_into(
        &mut self,
        gb: &mut Gd,
        n: usize,
        block: &mut [i16; 64],
        coded: bool,
        scan_table: Option<&[u8; 64]>,
    ) -> i32 {
        let saved = self.block[n];
        self.block[n] = *block;
        let ret = self.decode_block(gb, n, coded, scan_table);
        *block = self.block[n];
        self.block[n] = saved;
        ret
    }

    // ------------------------------------------------------------------
    // Macroblock decode: v1/v2
    // ------------------------------------------------------------------

    pub(crate) fn decode_mb_v12(&mut self, gb: &mut Gd) -> i32 {
        let mb_type_slot = (self.mb_x + self.mb_y * self.mb_stride) as usize;
        let mut cbp;
        if self.pict_type == AV_PICTURE_TYPE_P {
            if self.use_skip_mb_code != 0 && gb.get_bits1() != 0 {
                self.mb_intra = false;
                self.block_last_index = [-1; 6];
                self.mv_dir = MV_DIR_FORWARD;
                self.mv_type = MV_TYPE_16X16;
                self.mv[0][0] = [0, 0];
                self.mb_skipped = true;
                self.set_mb_type(
                    mb_type_slot,
                    MB_TYPE_SKIP | MB_TYPE_FORWARD_MV | MB_TYPE_16X16,
                );
                return 0;
            }
            let code = if self.version == MsVersion::V2 {
                tables().v2_mb_type.get(gb, 1)
            } else {
                tables().h263_inter_mcbpc.get(gb, 2)
            };
            if !(0..=7).contains(&code) {
                return -1;
            }
            self.mb_intra = (code >> 2) != 0;
            cbp = code & 0x3;
        } else {
            self.mb_intra = true;
            cbp = if self.version == MsVersion::V2 {
                tables().v2_intra_cbpc.get(gb, 1)
            } else {
                tables().h263_intra_mcbpc.get(gb, 2)
            };
            if !(0..=3).contains(&cbp) {
                return -1;
            }
        }

        if !self.mb_intra {
            let cbpy = tables().h263_cbpy.get(gb, 1);
            if cbpy < 0 {
                return -1;
            }
            cbp |= cbpy << 2;
            if self.version == MsVersion::V1 || (cbp & 3) != 3 {
                cbp ^= 0x3C;
            }
            let (mut mx, mut my, _) = self.pred_motion(0);
            mx = self.decode_motion_v2(gb, mx);
            my = self.decode_motion_v2(gb, my);
            self.mv_dir = MV_DIR_FORWARD;
            self.mv_type = MV_TYPE_16X16;
            self.mv[0][0] = [mx, my];
            self.set_mb_type(mb_type_slot, MB_TYPE_FORWARD_MV | MB_TYPE_16X16);
        } else {
            if self.version == MsVersion::V2 {
                self.ac_pred = gb.get_bits1() as i32;
                let v = tables().h263_cbpy.get(gb, 1);
                if v < 0 {
                    return -1;
                }
                cbp |= v << 2;
            } else {
                self.ac_pred = 0;
                let v = tables().h263_cbpy.get(gb, 1);
                if v < 0 {
                    return -1;
                }
                cbp |= v << 2;
                if self.pict_type == AV_PICTURE_TYPE_P {
                    cbp ^= 0x3C;
                }
            }
            self.set_mb_type(mb_type_slot, MB_TYPE_INTRA);
        }

        self.clear_blocks();
        for i in 0..6 {
            if self.decode_block(gb, i, ((cbp >> (5 - i)) & 1) != 0, None) < 0 {
                return -1;
            }
        }
        0
    }

    // ------------------------------------------------------------------
    // Macroblock decode: v3 / WMV1
    // ------------------------------------------------------------------

    pub(crate) fn decode_mb_v34(&mut self, gb: &mut Gd) -> i32 {
        let mb_type_slot = (self.mb_x + self.mb_y * self.mb_stride) as usize;
        if gb.get_bits_left() <= 0 {
            return AVERROR_INVALIDDATA;
        }
        let mut cbp;
        if self.pict_type == AV_PICTURE_TYPE_P {
            if self.use_skip_mb_code != 0 && gb.get_bits1() != 0 {
                self.mb_intra = false;
                self.block_last_index = [-1; 6];
                self.mv_dir = MV_DIR_FORWARD;
                self.mv_type = MV_TYPE_16X16;
                self.mv[0][0] = [0, 0];
                self.mb_skipped = true;
                self.set_mb_type(
                    mb_type_slot,
                    MB_TYPE_SKIP | MB_TYPE_FORWARD_MV | MB_TYPE_16X16,
                );
                return 0;
            }
            let code = tables().mb_non_intra[3].get(gb, 3);
            self.mb_intra = ((!code & 0x40) >> 6) != 0;
            cbp = code & 0x3f;
        } else {
            self.mb_intra = true;
            let code = tables().msmp4_mb_i.get(gb, 2);
            cbp = 0;
            for i in 0..6 {
                let mut val = (code >> (5 - i)) & 1;
                if i < 4 {
                    let (pred, raw) = self.coded_block_pred(i);
                    val ^= pred;
                    self.set_coded_block(raw, val as u8);
                }
                cbp |= val << (5 - i);
            }
        }

        if !self.mb_intra {
            if self.per_mb_rl_table != 0 && cbp != 0 {
                self.rl_table_index = decode012(gb);
                self.rl_chroma_table_index = self.rl_table_index;
            }
            let (mut mx, mut my, _) = self.pred_motion(0);
            self.decode_motion(gb, &mut mx, &mut my);
            self.mv_dir = MV_DIR_FORWARD;
            self.mv_type = MV_TYPE_16X16;
            self.mv[0][0] = [mx, my];
            self.set_mb_type(mb_type_slot, MB_TYPE_FORWARD_MV | MB_TYPE_16X16);
        } else {
            self.ac_pred = gb.get_bits1() as i32;
            self.set_mb_type(mb_type_slot, MB_TYPE_INTRA);
            if self.inter_intra_pred {
                self.h263_aic_dir = tables().inter_intra.get(gb, 1);
            }
            if self.per_mb_rl_table != 0 && cbp != 0 {
                self.rl_table_index = decode012(gb);
                self.rl_chroma_table_index = self.rl_table_index;
            }
        }

        self.clear_blocks();
        for i in 0..6 {
            if self.decode_block(gb, i, ((cbp >> (5 - i)) & 1) != 0, None) < 0 {
                return -1;
            }
        }
        0
    }

    pub(crate) fn set_mb_type(&mut self, slot: usize, ty: i32) {
        if let Some(p) = self.cur.as_mut() {
            if slot < p.mb_type.len() {
                p.mb_type[slot] = ty as u32;
            }
        }
    }

    pub(crate) fn get_mb_type(&self, slot: usize) -> u32 {
        self.cur
            .as_ref()
            .and_then(|p| p.mb_type.get(slot).copied())
            .unwrap_or(0)
    }

    // ------------------------------------------------------------------
    // Picture header (msmpeg4dec.c)
    // ------------------------------------------------------------------

    pub(crate) fn decode_picture_header(&mut self, gb: &mut Gd) -> i32 {
        if gb.get_bits_left() * 8 < self.mb_width as i64 * self.mb_height as i64 {
            return AVERROR_INVALIDDATA;
        }
        if self.version == MsVersion::V1 {
            let start_code = gb.get_bits_long(32);
            if start_code != 0x0000_0100 {
                return -1;
            }
            gb.skip_bits(5);
        }
        self.pict_type = gb.get_bits(2) as i32 + 1;
        if self.pict_type != AV_PICTURE_TYPE_I && self.pict_type != AV_PICTURE_TYPE_P {
            return -1;
        }
        self.chroma_qscale = gb.get_bits(5) as i32;
        self.qscale = self.chroma_qscale;
        if self.qscale == 0 {
            return -1;
        }

        if self.pict_type == AV_PICTURE_TYPE_I {
            let code = gb.get_bits(5) as i32;
            if self.version == MsVersion::V1 {
                if code == 0 || code > self.mb_height {
                    return -1;
                }
                self.slice_height = code;
            } else {
                if code < 0x17 {
                    return -1;
                }
                self.slice_height = self.mb_height / (code - 0x16);
            }
            match self.version {
                MsVersion::V1 | MsVersion::V2 => {
                    self.rl_chroma_table_index = 2;
                    self.rl_table_index = 2;
                    self.dc_table_index = 0;
                }
                MsVersion::V3 => {
                    self.rl_chroma_table_index = decode012(gb);
                    self.rl_table_index = decode012(gb);
                    self.dc_table_index = gb.get_bits1() as i32;
                }
                MsVersion::Wmv1 => {
                    self.decode_ext_header(gb, 4);
                    if self.bit_rate > MBAC_BITRATE {
                        self.per_mb_rl_table = gb.get_bits1() as i32;
                    } else {
                        self.per_mb_rl_table = 0;
                    }
                    if self.per_mb_rl_table == 0 {
                        self.rl_chroma_table_index = decode012(gb);
                        self.rl_table_index = decode012(gb);
                    }
                    self.dc_table_index = gb.get_bits1() as i32;
                    self.inter_intra_pred = false;
                }
                MsVersion::Wmv2 => {}
            }
            self.no_rounding = 1;
        } else {
            match self.version {
                MsVersion::V1 | MsVersion::V2 => {
                    if self.version == MsVersion::V1 {
                        self.use_skip_mb_code = 1;
                    } else {
                        self.use_skip_mb_code = gb.get_bits1() as i32;
                    }
                    self.rl_table_index = 2;
                    self.rl_chroma_table_index = self.rl_table_index;
                    self.dc_table_index = 0;
                    self.mv_table_index = 0;
                }
                MsVersion::V3 => {
                    self.use_skip_mb_code = gb.get_bits1() as i32;
                    self.rl_table_index = decode012(gb);
                    self.rl_chroma_table_index = self.rl_table_index;
                    self.dc_table_index = gb.get_bits1() as i32;
                    self.mv_table_index = gb.get_bits1() as i32;
                }
                MsVersion::Wmv1 => {
                    self.use_skip_mb_code = gb.get_bits1() as i32;
                    if self.bit_rate > MBAC_BITRATE {
                        self.per_mb_rl_table = gb.get_bits1() as i32;
                    } else {
                        self.per_mb_rl_table = 0;
                    }
                    if self.per_mb_rl_table == 0 {
                        self.rl_table_index = decode012(gb);
                        self.rl_chroma_table_index = self.rl_table_index;
                    }
                    self.dc_table_index = gb.get_bits1() as i32;
                    self.mv_table_index = gb.get_bits1() as i32;
                    self.inter_intra_pred =
                        self.width * self.height < 320 * 240 && self.bit_rate <= II_BITRATE;
                }
                MsVersion::Wmv2 => {}
            }
            if self.flipflop_rounding != 0 {
                self.no_rounding ^= 1;
            } else {
                self.no_rounding = 0;
            }
        }
        self.esc3_level_length = 0;
        self.esc3_run_length = 0;
        0
    }

    /// `ff_msmpeg4_decode_ext_header`.
    pub(crate) fn decode_ext_header(&mut self, gb: &mut Gd, buf_size: i32) {
        let left = buf_size * 8 - gb.get_bits_count() as i32;
        let length = if matches!(self.version, MsVersion::V1 | MsVersion::V2) {
            16
        } else {
            17
        };
        if left >= length && left < length + 8 {
            gb.skip_bits(5); // fps
            self.bit_rate = gb.get_bits(11) as i32 * 1024;
            if length == 17 {
                self.flipflop_rounding = gb.get_bits1() as i32;
            } else {
                self.flipflop_rounding = 0;
            }
        } else if left < length + 8 {
            self.flipflop_rounding = 0;
        }
    }

    // ------------------------------------------------------------------
    // Frame / slice decode
    // ------------------------------------------------------------------

    pub(crate) fn frame_start(&mut self) {
        self.mb_skipped = false;
        self.last = self.cur.take();
        let pic = Pic::new(
            self.h_edge_pos,
            self.v_edge_pos,
            self.b8_array,
            self.mv_table_size,
            self.mb_array_size,
            true,
        );
        self.cur = Some(pic);
        if self.last.is_none() && self.pict_type != AV_PICTURE_TYPE_I {
            let mut dummy = Pic::new(
                self.h_edge_pos,
                self.v_edge_pos,
                self.b8_array,
                self.mv_table_size,
                self.mb_array_size,
                true,
            );
            for p in 0..3 {
                let pw = self.width.max(0) as usize >> usize::from(p > 0);
                let ph = self.height.max(0) as usize >> usize::from(p > 0);
                let ls = if p == 0 {
                    self.linesize
                } else {
                    self.uvlinesize
                };
                for y in 0..ph {
                    let o = y * ls;
                    let end = (o + pw).min(dummy.planes[p].len());
                    if o < end {
                        dummy.planes[p][o..end].fill(0x80);
                    }
                }
            }
            self.last = Some(dummy);
        }
    }

    pub(crate) fn frame_end(&mut self) {}

    /// One `decode_slice` pass (h263dec.c) for MSMPEG4 v1-v3 / WMV1.
    pub(crate) fn decode_slice(&mut self, gb: &mut Gd) -> i32 {
        self.first_slice_line = true;
        self.resync_mb_x = self.mb_x;
        self.resync_mb_y = self.mb_y;
        self.set_qscale(self.qscale);

        while self.mb_y < self.mb_height {
            if self.resync_mb_y + self.slice_height == self.mb_y {
                return 0;
            }
            if self.version == MsVersion::V1 {
                self.last_dc = [128, 128, 128];
            }
            self.init_block_index();
            while self.mb_x < self.mb_width {
                self.update_block_index();
                if self.resync_mb_x == self.mb_x && self.resync_mb_y + 1 == self.mb_y {
                    self.first_slice_line = false;
                }
                self.mv_dir = MV_DIR_FORWARD;
                self.mv_type = MV_TYPE_16X16;
                let ret = if matches!(self.version, MsVersion::V1 | MsVersion::V2) {
                    self.decode_mb_v12(gb)
                } else {
                    self.decode_mb_v34(gb)
                };
                let mb_xy = self.mb_y * self.mb_stride + self.mb_x;
                if !self.mb_intra {
                    self.clean_intra_table_entries(mb_xy);
                } else if (mb_xy as usize) < self.mbintra_table.len() {
                    self.mbintra_table[mb_xy as usize] = 1;
                }
                self.update_motion_val();
                if ret < 0 {
                    return AVERROR_INVALIDDATA;
                }
                self.reconstruct_mb();
                self.mb_x += 1;
            }
            self.mb_x = 0;
            self.mb_y += 1;
        }
        0
    }

    // ------------------------------------------------------------------
    // Motion compensation
    // ------------------------------------------------------------------

    /// `mpeg_motion_internal` for FMT_H263, frame based, 16x16.
    pub(crate) fn mpeg_motion(&mut self, motion_x: i32, motion_y: i32, h: i32, op: PixOp) {
        let linesize = self.linesize;
        let uvlinesize = self.uvlinesize;
        let dxy = (((motion_y & 1) << 1) | (motion_x & 1)) as usize;
        let src_x = self.mb_x * 16 + (motion_x >> 1);
        let src_y = (self.mb_y << 4) + (motion_y >> 1);
        let uvdxy = (dxy | ((motion_y & 2) as usize) | (((motion_x & 2) >> 1) as usize)) & 3;
        let uvsrc_x = src_x >> 1;
        let uvsrc_y = src_y >> 1;
        let h_edge = self.h_edge_pos;
        let v_edge = self.v_edge_pos;
        let do_emu = (src_x as u32) >= ((h_edge - (motion_x & 1) - 15).max(0) as u32)
            || (src_y as u32) >= ((v_edge - (motion_y & 1) - h + 1).max(0) as u32);
        let dest = self.dest;
        let last = self.last.as_ref().unwrap();
        let cur = self.cur.as_mut().unwrap();
        if do_emu {
            let mut ybuf = vec![0u8; 17 * 17];
            emulated_edge_mc(
                &mut ybuf,
                17,
                &last.planes[0],
                linesize,
                0,
                17,
                17,
                src_x,
                src_y,
                h_edge,
                v_edge,
            );
            pix_op8(
                op,
                dxy,
                &mut cur.planes[0],
                dest[0],
                linesize,
                &ybuf,
                0,
                17,
                h as usize,
            );
            pix_op8(
                op,
                dxy,
                &mut cur.planes[0],
                dest[0] + 8,
                linesize,
                &ybuf,
                8,
                17,
                h as usize,
            );
            for p in 1..3 {
                let mut cbuf = vec![0u8; 9 * 9];
                emulated_edge_mc(
                    &mut cbuf,
                    9,
                    &last.planes[p],
                    uvlinesize,
                    0,
                    9,
                    9,
                    uvsrc_x,
                    uvsrc_y,
                    h_edge >> 1,
                    v_edge >> 1,
                );
                let dst = if p == 1 {
                    &mut cur.planes[1]
                } else {
                    &mut cur.planes[2]
                };
                pix_op8(
                    op,
                    uvdxy,
                    dst,
                    dest[p],
                    uvlinesize,
                    &cbuf,
                    0,
                    9,
                    (h >> 1) as usize,
                );
            }
        } else {
            let yoff = src_y as usize * linesize + src_x as usize;
            let uvoff = uvsrc_y as usize * uvlinesize + uvsrc_x as usize;
            pix_op8(
                op,
                dxy,
                &mut cur.planes[0],
                dest[0],
                linesize,
                &last.planes[0],
                yoff,
                linesize,
                h as usize,
            );
            pix_op8(
                op,
                dxy,
                &mut cur.planes[0],
                dest[0] + 8,
                linesize,
                &last.planes[0],
                yoff + 8,
                linesize,
                h as usize,
            );
            pix_op8(
                op,
                uvdxy,
                &mut cur.planes[1],
                dest[1],
                uvlinesize,
                &last.planes[1],
                uvoff,
                uvlinesize,
                (h >> 1) as usize,
            );
            pix_op8(
                op,
                uvdxy,
                &mut cur.planes[2],
                dest[2],
                uvlinesize,
                &last.planes[2],
                uvoff,
                uvlinesize,
                (h >> 1) as usize,
            );
        }
    }

    /// `ff_mpv_motion` (non-OBMC, non-qpel, non-MPEG12, MV_TYPE_16X16).
    pub(crate) fn mpv_motion(&mut self, op: PixOp) {
        if self.mv_type == MV_TYPE_16X16 {
            self.mpeg_motion(self.mv[0][0][0], self.mv[0][0][1], 16, op);
        }
    }

    // ------------------------------------------------------------------
    // Reconstruction
    // ------------------------------------------------------------------

    pub(crate) fn dct_unquantize_intra(&self, block: &mut [i16; 64], n: usize, qscale: i32) {
        let qmul = qscale << 1;
        let qadd = (qscale - 1) | 1;
        block[0] = block[0].wrapping_mul(if n < 4 {
            self.y_dc_scale as i16
        } else {
            self.c_dc_scale as i16
        });
        let ncoeffs = if self.ac_pred != 0 {
            63
        } else {
            let idx = self.block_last_index[n].clamp(0, 63) as usize;
            self.intra_raster_end[idx] as i32
        };
        for i in 1..=ncoeffs {
            let mut level = block[i as usize] as i32;
            if level != 0 {
                if level < 0 {
                    level = level * qmul - qadd;
                } else {
                    level = level * qmul + qadd;
                }
                block[i as usize] = level as i16;
            }
        }
    }

    /// `ff_mpv_reconstruct_mb` for MSMPEG4 / WMV1.
    pub(crate) fn reconstruct_mb(&mut self) {
        let mb_xy = (self.mb_y * self.mb_stride + self.mb_x) as usize;
        {
            let cur = self.cur.as_mut().unwrap();
            if mb_xy < cur.qscale.len() {
                cur.qscale[mb_xy] = self.qscale as i8;
            }
            let skip = if self.mb_skipped || !cur.reference {
                1
            } else {
                0
            };
            if mb_xy < cur.mbskip.len() {
                cur.mbskip[mb_xy] = skip;
            }
        }
        self.mb_skipped = false;

        let d = self.dest;
        let ls = self.linesize;
        let uvls = self.uvlinesize;
        let q = self.qscale;
        let cq = self.chroma_qscale;

        if !self.mb_intra {
            let op = if self.no_rounding == 0 {
                PixOp::Put
            } else {
                PixOp::PutNoRnd
            };
            if self.mv_dir & MV_DIR_FORWARD != 0 {
                self.mpv_motion(op);
            }
            let block = self.block;
            let last_index = self.block_last_index;
            let cur = self.cur.as_mut().unwrap();
            let [p0, p1, p2] = &mut cur.planes;
            for (n, plane, off) in [
                (0usize, 0usize, d[0]),
                (1, 0, d[0] + 8),
                (2, 0, d[0] + 8 * ls),
                (3, 0, d[0] + 8 * ls + 8),
                (4, 1, d[1]),
                (5, 2, d[2]),
            ] {
                if last_index[n] >= 0 {
                    let p: &mut [u8] = match plane {
                        0 => p0,
                        1 => p1,
                        _ => p2,
                    };
                    let stride = if plane == 0 { ls } else { uvls };
                    idct_add_at(p, stride, off, &block[n]);
                }
            }
        } else {
            let mut block = self.block;
            for (n, qs) in [(0usize, q), (1, q), (2, q), (3, q), (4, cq), (5, cq)] {
                self.dct_unquantize_intra(&mut block[n], n, qs);
            }
            self.block = block;
            let cur = self.cur.as_mut().unwrap();
            let [p0, p1, p2] = &mut cur.planes;
            for (n, plane, off) in [
                (0usize, 0usize, d[0]),
                (1, 0, d[0] + 8),
                (2, 0, d[0] + 8 * ls),
                (3, 0, d[0] + 8 * ls + 8),
                (4, 1, d[1]),
                (5, 2, d[2]),
            ] {
                let p: &mut [u8] = match plane {
                    0 => p0,
                    1 => p1,
                    _ => p2,
                };
                let stride = if plane == 0 { ls } else { uvls };
                idct_put_at(p, stride, off, &self.block[n]);
            }
        }
    }

    // ------------------------------------------------------------------
    // H.263 loop filter (h263.c / h263dsp.c), used by WMV2
    // ------------------------------------------------------------------

    fn h263_h_loop_filter(src: &mut [u8], off: usize, stride: usize, qscale: i32) {
        const STRENGTH: [i32; 32] = [
            0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11,
            11, 11, 12, 12, 12,
        ];
        let strength = STRENGTH[(qscale & 31) as usize];
        for y in 0..8 {
            let base = off + y * stride;
            if base < 2 || base + 2 >= src.len() {
                continue;
            }
            let p0 = src[base - 2] as i32;
            let mut p1 = src[base - 1] as i32;
            let mut p2 = src[base] as i32;
            let p3 = src[base + 1] as i32;
            let d = (p0 - p3 + 4 * (p2 - p1)) / 8;
            let d1 = if d < -2 * strength {
                0
            } else if d < -strength {
                -2 * strength - d
            } else if d < strength {
                d
            } else if d < 2 * strength {
                2 * strength - d
            } else {
                0
            };
            p1 += d1;
            p2 -= d1;
            if p1 & 256 != 0 {
                p1 = !(p1 >> 31);
            }
            if p2 & 256 != 0 {
                p2 = !(p2 >> 31);
            }
            src[base - 1] = p1 as u8;
            src[base] = p2 as u8;
            let ad1 = d1.abs() >> 1;
            let d2 = clip_i32((p0 - p3) / 4, -ad1, ad1);
            src[base - 2] = (p0 - d2) as u8;
            src[base + 1] = (p3 + d2) as u8;
        }
    }

    fn h263_v_loop_filter(src: &mut [u8], off: usize, stride: usize, qscale: i32) {
        const STRENGTH: [i32; 32] = [
            0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11,
            11, 11, 12, 12, 12,
        ];
        let strength = STRENGTH[(qscale & 31) as usize];
        for x in 0..8 {
            let base = off + x;
            let p0i = base as i64 - 2 * stride as i64;
            if p0i < 0 || base + stride >= src.len() {
                continue;
            }
            let p0 = src[base - 2 * stride] as i32;
            let mut p1 = src[base - stride] as i32;
            let mut p2 = src[base] as i32;
            let p3 = src[base + stride] as i32;
            let d = (p0 - p3 + 4 * (p2 - p1)) / 8;
            let d1 = if d < -2 * strength {
                0
            } else if d < -strength {
                -2 * strength - d
            } else if d < strength {
                d
            } else if d < 2 * strength {
                2 * strength - d
            } else {
                0
            };
            p1 += d1;
            p2 -= d1;
            if p1 & 256 != 0 {
                p1 = !(p1 >> 31);
            }
            if p2 & 256 != 0 {
                p2 = !(p2 >> 31);
            }
            src[base - stride] = p1 as u8;
            src[base] = p2 as u8;
            let ad1 = d1.abs() >> 1;
            let d2 = clip_i32((p0 - p3) / 4, -ad1, ad1);
            src[base - 2 * stride] = (p0 - d2) as u8;
            src[base + stride] = (p3 + d2) as u8;
        }
    }

    /// `ff_h263_loop_filter`.
    pub(crate) fn h263_loop_filter(&mut self) {
        let linesize = self.linesize;
        let uvlinesize = self.uvlinesize;
        let xy = (self.mb_y * self.mb_stride + self.mb_x) as usize;
        let dest_y = self.dest[0];
        let dest_cb = self.dest[1];
        let dest_cr = self.dest[2];
        let ms = self.mb_stride.max(1) as usize;
        let (skip_cur, skip_top, skip_topleft, skip_left, q_top, q_topleft, q_left) = {
            let cur = self.cur.as_ref().unwrap();
            let skip = |x: usize| -> bool {
                cur.mb_type
                    .get(x)
                    .is_some_and(|t| t & (MB_TYPE_SKIP as u32) != 0)
            };
            let qat = |x: usize| -> i32 { cur.qscale.get(x).copied().unwrap_or(0) as i32 };
            (
                skip(xy),
                skip(xy.wrapping_sub(ms)),
                skip(xy.wrapping_sub(1 + ms)),
                skip(xy.wrapping_sub(1)),
                qat(xy.wrapping_sub(ms)),
                qat(xy.wrapping_sub(1 + ms)),
                qat(xy.wrapping_sub(1)),
            )
        };
        let qp_c = if skip_cur { 0 } else { self.qscale };
        if !skip_cur {
            let cur = self.cur.as_mut().unwrap();
            Self::h263_v_loop_filter(&mut cur.planes[0], dest_y + 8 * linesize, linesize, qp_c);
            Self::h263_v_loop_filter(
                &mut cur.planes[0],
                dest_y + 8 * linesize + 8,
                linesize,
                qp_c,
            );
        }
        if self.mb_y != 0 {
            let qp_tt = if skip_top { 0 } else { q_top };
            let qp_tc = if qp_c != 0 { qp_c } else { qp_tt };
            if qp_tc != 0 {
                let chroma_qp = self.chroma_qscale_table[(qp_tc & 31) as usize] as i32;
                let cur = self.cur.as_mut().unwrap();
                let [p0, p1, p2] = &mut cur.planes;
                Self::h263_v_loop_filter(p0, dest_y, linesize, qp_tc);
                Self::h263_v_loop_filter(p0, dest_y + 8, linesize, qp_tc);
                Self::h263_v_loop_filter(p1, dest_cb, uvlinesize, chroma_qp);
                Self::h263_v_loop_filter(p2, dest_cr, uvlinesize, chroma_qp);
            }
            if qp_tt != 0 {
                let cur = self.cur.as_mut().unwrap();
                Self::h263_h_loop_filter(
                    &mut cur.planes[0],
                    dest_y + 8 - 8 * linesize,
                    linesize,
                    qp_tt,
                );
            }
            if self.mb_x != 0 {
                let qp_dt = if qp_tt != 0 || skip_topleft {
                    qp_tt
                } else {
                    q_topleft
                };
                if qp_dt != 0 {
                    let chroma_qp = self.chroma_qscale_table[(qp_dt & 31) as usize] as i32;
                    let cur = self.cur.as_mut().unwrap();
                    let [p0, p1, p2] = &mut cur.planes;
                    Self::h263_h_loop_filter(p0, dest_y - 8 * linesize, linesize, qp_dt);
                    Self::h263_h_loop_filter(
                        p1,
                        dest_cb.saturating_sub(8 * uvlinesize),
                        uvlinesize,
                        chroma_qp,
                    );
                    Self::h263_h_loop_filter(
                        p2,
                        dest_cr.saturating_sub(8 * uvlinesize),
                        uvlinesize,
                        chroma_qp,
                    );
                }
            }
        }
        if qp_c != 0 {
            let last_row = self.mb_y + 1 == self.mb_height;
            let cur = self.cur.as_mut().unwrap();
            Self::h263_h_loop_filter(&mut cur.planes[0], dest_y + 8, linesize, qp_c);
            if last_row {
                Self::h263_h_loop_filter(
                    &mut cur.planes[0],
                    dest_y + 8 * linesize + 8,
                    linesize,
                    qp_c,
                );
            }
        }
        if self.mb_x != 0 {
            let qp_lc = if qp_c != 0 || skip_left { qp_c } else { q_left };
            if qp_lc != 0 {
                let last_row = self.mb_y + 1 == self.mb_height;
                let chroma_qp = self.chroma_qscale_table[(qp_lc & 31) as usize] as i32;
                let cur = self.cur.as_mut().unwrap();
                let [p0, p1, p2] = &mut cur.planes;
                Self::h263_h_loop_filter(p0, dest_y, linesize, qp_lc);
                if last_row {
                    Self::h263_h_loop_filter(p0, dest_y + 8 * linesize, linesize, qp_lc);
                    Self::h263_h_loop_filter(p1, dest_cb, uvlinesize, chroma_qp);
                    Self::h263_h_loop_filter(p2, dest_cr, uvlinesize, chroma_qp);
                }
            }
        }
    }
}

fn idct_put_at(plane: &mut [u8], ls: usize, off: usize, block: &[i16; 64]) {
    let mut tile = [0u8; 64];
    for r in 0..8 {
        let o = off + r * ls;
        if o + 8 <= plane.len() {
            tile[r * 8..r * 8 + 8].copy_from_slice(&plane[o..o + 8]);
        }
    }
    idct_put(&mut tile, 8, block);
    for r in 0..8 {
        let o = off + r * ls;
        if o + 8 <= plane.len() {
            plane[o..o + 8].copy_from_slice(&tile[r * 8..r * 8 + 8]);
        }
    }
}

fn idct_add_at(plane: &mut [u8], ls: usize, off: usize, block: &[i16; 64]) {
    let mut tile = [0u8; 64];
    for r in 0..8 {
        let o = off + r * ls;
        if o + 8 <= plane.len() {
            tile[r * 8..r * 8 + 8].copy_from_slice(&plane[o..o + 8]);
        }
    }
    idct_add(&mut tile, 8, block);
    for r in 0..8 {
        let o = off + r * ls;
        if o + 8 <= plane.len() {
            plane[o..o + 8].copy_from_slice(&tile[r * 8..r * 8 + 8]);
        }
    }
}

// ============================================================================
// Public MSMPEG4 / WMV1 decoder
// ============================================================================

pub struct Msmpeg4Decoder {
    s: MsCore,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    codec_id: i32,
    par: Option<AVCodecParameters>,
}

impl Msmpeg4Decoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        let version = match codec_id {
            AV_CODEC_ID_MSMPEG4V1 => MsVersion::V1,
            AV_CODEC_ID_MSMPEG4V2 => MsVersion::V2,
            AV_CODEC_ID_WMV1 => MsVersion::Wmv1,
            _ => MsVersion::V3,
        };
        Self {
            s: MsCore::new(version),
            queue: VecDeque::new(),
            flushed: false,
            codec_id,
            par: None,
        }
    }

    fn frame_from_pic(&self, pic: &Pic) -> AVFrame {
        let w = self.s.width as usize;
        let h = self.s.height as usize;
        let cw = (w + 1) / 2;
        let ch = (h + 1) / 2;
        let mut out: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for p in 0..3 {
            let (pw, ph) = if p == 0 { (w, h) } else { (cw, ch) };
            let mut plane = vec![0u8; pw * ph];
            let ls = if p == 0 { pic.linesize } else { pic.uvlinesize };
            let rows = ph.min(pic.height as usize >> usize::from(p > 0));
            for y in 0..rows {
                let n = pw.min(ls);
                plane[y * pw..y * pw + n].copy_from_slice(&pic.planes[p][y * ls..y * ls + n]);
            }
            out[p] = plane;
        }
        let mut frame = AVFrame::new();
        frame.width = self.s.width;
        frame.height = self.s.height;
        frame.format = AV_PIX_FMT_YUV420P;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out[0]));
        frame.linesize[0] = w as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&out[1]));
        frame.linesize[1] = cw as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&out[2]));
        frame.linesize[2] = cw as i32;
        frame
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<bool, i32> {
        if data.is_empty() {
            return Ok(false);
        }
        let mut buf = Vec::with_capacity(data.len() + 64);
        buf.extend_from_slice(data);
        buf.resize(data.len() + 64, 0);
        let mut gb = Gd::new(&buf);

        let ret = self.s.decode_picture_header(&mut gb);
        if ret == FRAME_SKIPPED {
            return Ok(false);
        }
        if ret < 0 {
            return Err(ret);
        }
        if !self.s.context_initialized {
            let (w, h) = (self.s.width, self.s.height);
            self.s.init_context_frame(w, h);
            self.s.slice_height = self.s.mb_height;
        }
        self.s.frame_start();
        self.s.mb_x = 0;
        self.s.mb_y = 0;
        let mut slice_ret = self.s.decode_slice(&mut gb);
        while self.s.mb_y < self.s.mb_height {
            if self.s.slice_height == 0
                || self.s.mb_x != 0
                || slice_ret < 0
                || (self.s.mb_y % self.s.slice_height) != 0
                || gb.get_bits_left() < 0
            {
                break;
            }
            if !matches!(self.s.version, MsVersion::Wmv1 | MsVersion::Wmv2) {
                self.s.mpeg4_clean_buffers();
            }
            if self.s.decode_slice(&mut gb) < 0 {
                slice_ret = AVERROR_INVALIDDATA;
            }
        }
        if !matches!(self.s.version, MsVersion::Wmv1 | MsVersion::Wmv2)
            && self.s.pict_type == AV_PICTURE_TYPE_I
        {
            self.s.decode_ext_header(&mut gb, data.len() as i32);
        }
        self.s.frame_end();
        Ok(true)
    }
}

impl Decoder for Msmpeg4Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        if par.width <= 0 || par.height <= 0 || par.width > 32768 || par.height > 32768 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.format >= 0 && par.format != AV_PIX_FMT_YUV420P {
            return Err(AVERROR_INVALIDDATA);
        }
        self.s.width = par.width;
        self.s.height = par.height;
        self.s.init_context_frame(par.width, par.height);
        self.s.slice_height = self.s.mb_height;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                self.flushed = false;
                match self.decode_packet(pkt.data()) {
                    Ok(true) => {
                        let pic = self.s.cur.as_ref().unwrap();
                        let f = self.frame_from_pic(pic);
                        self.queue.push_back(f);
                        Ok(())
                    }
                    Ok(false) => Ok(()),
                    Err(e) => Err(e),
                }
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.s.cur = None;
        self.s.last = None;
        self.s.mb_x = 0;
        self.s.mb_y = 0;
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        self.s.version.name()
    }
}
