//! SVQ1 (Sorenson Video 1) decoder - literal port of
//! `libavcodec/svq1dec.c`, with the shared tables of `libavcodec/svq1.c`,
//! `svq1_cb.h` and `svq1_vlc.h` (release/9.1).
//!
//! SVQ1 codes 16x16 macroblocks through a breadth-first quadtree over
//! vector-quantized codebooks. Inter frames additionally use half-pel motion
//! compensation from the previous frame (YUV410P, 4x4 chroma subsampling).
//!
//! The C implementation works on raw byte pointers and `uint32_t` views of
//! the codebooks and destination planes; those views are reproduced with
//! explicit little-endian reads/writes over `[u8]` slices, and every
//! out-of-range access is bounds-checked (truncated input must never panic).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{get_vlc2, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SVQ1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV410P;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

use crate::svq1_tables::*;

const SVQ1_BLOCK_SKIP: i32 = 0;
const SVQ1_BLOCK_INTER: i32 = 1;
const SVQ1_BLOCK_INTER_4V: i32 = 2;
const SVQ1_BLOCK_INTRA: i32 = 3;

/// `mid_pred` (libavcodec/mathops.h).
#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    if b > a {
        // median of a,b,c
        if c > b {
            b
        } else if c > a {
            c
        } else {
            a
        }
    } else if c > a {
        a
    } else if c > b {
        c
    } else {
        b
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct Pmv {
    x: i32,
    y: i32,
}

struct Tables {
    block_type: VlcTable,
    motion_component: VlcTable,
    intra_multistage: [VlcTable; 6],
    inter_multistage: [VlcTable; 6],
    intra_mean: VlcTable,
    inter_mean: VlcTable,
}

impl Tables {
    fn build() -> Result<Self, i32> {
        let block_type = VlcTable::init_sparse(
            3,
            &FF_SVQ1_BLOCK_TYPE_VLC.map(|e| e[1]),
            &FF_SVQ1_BLOCK_TYPE_VLC.map(|e| e[0] as u32),
            None,
        )?;
        let motion_component = VlcTable::init_sparse(
            7,
            &crate::h263_tables::MVTAB.map(|e| e[1]),
            &crate::h263_tables::MVTAB.map(|e| e[0] as u32),
            None,
        )?;

        let mut intra_multistage = Vec::new();
        let mut inter_multistage = Vec::new();
        for i in 0..6 {
            intra_multistage.push(VlcTable::init_sparse(
                4,
                &FF_SVQ1_INTRA_MULTISTAGE_VLC[i].map(|e| e[1]),
                &FF_SVQ1_INTRA_MULTISTAGE_VLC[i].map(|e| e[0] as u32),
                None,
            )?);
            inter_multistage.push(VlcTable::init_sparse(
                3,
                &FF_SVQ1_INTER_MULTISTAGE_VLC[i].map(|e| e[1]),
                &FF_SVQ1_INTER_MULTISTAGE_VLC[i].map(|e| e[0] as u32),
                None,
            )?);
        }
        let intra_mean = VlcTable::init_sparse(
            8,
            &FF_SVQ1_INTRA_MEAN_VLC.map(|e| e[1] as u8),
            &FF_SVQ1_INTRA_MEAN_VLC.map(|e| e[0] as u32),
            None,
        )?;
        let inter_mean = VlcTable::init_sparse(
            9,
            &FF_SVQ1_INTER_MEAN_VLC.map(|e| e[1] as u8),
            &FF_SVQ1_INTER_MEAN_VLC.map(|e| e[0] as u32),
            None,
        )?;

        Ok(Self {
            block_type,
            motion_component,
            intra_multistage: intra_multistage.try_into().unwrap_or_else(|_| unreachable!()),
            inter_multistage: inter_multistage.try_into().unwrap_or_else(|_| unreachable!()),
            intra_mean,
            inter_mean,
        })
    }
}

/// Previous decoded frame planes (kept for inter prediction).
#[derive(Clone, Debug)]
struct PrevFrame {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    stride_y: usize,
    stride_c: usize,
    width: i32,
    height: i32,
}

/// SVQ1 decoder.
#[derive(Debug)]
pub struct Svq1Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,

    width: i32,
    height: i32,
    frame_code: i32,
    nonref: bool,
    last_tempref: i32,
    extradata_size: usize,

    prev: Option<PrevFrame>,
}

impl Default for Svq1Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            frame_code: 0,
            nonref: false,
            last_tempref: 0xFF,
            extradata_size: 0,
            prev: None,
        }
    }
}

impl Svq1Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    // ------------------------------------------------------------------
    // Codebook / VLC driven vector decoding
    // ------------------------------------------------------------------

    /// One `SVQ1_CALC_CODEBOOK_ENTRIES` + `SVQ1_ADD_CODEBOOK` step.
    #[allow(clippy::too_many_arguments)]
    fn calc_entries(
        gb: &mut GetBitContext,
        level: i32,
        stages: usize,
        mut mean: u32,
        entries: &mut [usize; 6],
    ) -> u32 {
        let bit_cache = if stages > 0 {
            gb.get_bits((4 * stages) as i32)
        } else {
            0
        };
        for (j, entry) in entries.iter_mut().enumerate().take(stages) {
            let nib = (bit_cache >> (4 * (stages - j - 1))) & 0xF;
            *entry = ((nib + 16 * j as u32) as usize) << (level + 1);
        }
        mean = mean.wrapping_sub(stages as u32 * 128);
        (mean << 16).wrapping_add(mean)
    }

    /// `SVQ1_ADD_CODEBOOK`: sums codebook entries and clips to [0,255].
    fn add_codebook(
        cb: &[u8],
        cb_pos: usize,
        entries: &[usize; 6],
        stages: usize,
        mut n1: u32,
        mut n2: u32,
    ) -> (u32, u32) {
        for j in 0..stages {
            let idx = (cb_pos + entries[j]) * 4;
            let n3 = read_u32(cb, idx) ^ 0x8080_8080;
            n1 = n1.wrapping_add((n3 & 0xFF00_FF00) >> 8);
            n2 = n2.wrapping_add(n3 & 0x00FF_00FF);
        }

        if n1 & 0xFF00_FF00 != 0 {
            let n3 = ((n1 >> 15) & 0x0001_0001 | 0x0100_0100).wrapping_sub(0x0001_0001);
            n1 = n1.wrapping_add(0x7F00_7F00);
            n1 |= ((!n1 >> 15) & 0x0001_0001 | 0x0100_0100).wrapping_sub(0x0001_0001);
            n1 &= n3 & 0x00FF_00FF;
        }
        if n2 & 0xFF00_FF00 != 0 {
            let n3 = ((n2 >> 15) & 0x0001_0001 | 0x0100_0100).wrapping_sub(0x0001_0001);
            n2 = n2.wrapping_add(0x7F00_7F00);
            n2 |= ((!n2 >> 15) & 0x0001_0001 | 0x0100_0100).wrapping_sub(0x0001_0001);
            n2 &= n3 & 0x00FF_00FF;
        }
        (n1, n2)
    }

    // ------------------------------------------------------------------
    // Block decoding
    // ------------------------------------------------------------------

    /// `svq1_decode_block_intra`.
    fn decode_block_intra(
        gb: &mut GetBitContext,
        dst: &mut [u8],
        pitch: usize,
        tables: &Tables,
    ) -> Result<(), i32> {
        let mut list = [0usize; 63];
        list[0] = 0;

        let mut i = 0usize;
        let mut m = 1usize;
        let mut n = 1usize;
        let mut level = 5i32;

        while i < n {
            while level > 0 {
                if i == m {
                    m = n;
                    level -= 1;
                    if level == 0 {
                        break;
                    }
                }
                if gb.get_bits1() == 0 {
                    break;
                }
                if n + 2 > list.len() {
                    break;
                }
                list[n] = list[i];
                n += 1;
                let step = (if level & 1 != 0 { pitch } else { 1 }) << ((level >> 1) + 1);
                list[n] = list[i] + step;
                n += 1;
                i += 1;
            }

            let base = list[i];
            let width = 1usize << ((4 + level) / 2);
            let height = 1usize << ((3 + level) / 2);

            let stages_v = get_vlc2(&tables.intra_multistage[level as usize], gb, 2);
            let stages = stages_v - 1;

            if stages == -1 {
                for y in 0..height {
                    fill_bytes(dst, base + y * pitch, width, 0);
                }
                i += 1;
                continue;
            }
            if stages > 0 && level >= 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            debug_assert!(stages >= 0);
            let stages = stages as usize;

            let mean = get_vlc2(&tables.intra_mean, gb, 3) as u32;

            if stages == 0 {
                for y in 0..height {
                    fill_bytes(dst, base + y * pitch, width, mean as u8);
                }
            } else {
                let mut entries = [0usize; 6];
                let n4 = Self::calc_entries(gb, level, stages, mean, &mut entries);
                let cb = match level {
                    0 => &SVQ1_INTRA_CODEBOOK_4X2[..],
                    1 => &SVQ1_INTRA_CODEBOOK_4X4[..],
                    2 => &SVQ1_INTRA_CODEBOOK_8X4[..],
                    3 => &SVQ1_INTRA_CODEBOOK_8X8[..],
                    _ => &[],
                };
                let mut cb_pos = 0usize;
                for y in 0..height {
                    for x in 0..width / 4 {
                        let (n1, n2) = Self::add_codebook(cb, cb_pos, &entries, stages, n4, n4);
                        write_u32(dst, base + y * pitch + x * 4, (n1 << 8) | n2);
                        cb_pos += 1;
                    }
                }
            }
            i += 1;
        }
        Ok(())
    }

    /// `svq1_decode_block_non_intra`.
    fn decode_block_non_intra(
        gb: &mut GetBitContext,
        dst: &mut [u8],
        pitch: usize,
        tables: &Tables,
        buggy: bool,
    ) -> Result<(), i32> {
        let mut list = [0usize; 63];
        list[0] = 0;

        let mut i = 0usize;
        let mut m = 1usize;
        let mut n = 1usize;
        let mut level = 5i32;

        while i < n {
            while level > 0 {
                if i == m {
                    m = n;
                    level -= 1;
                    if level == 0 {
                        break;
                    }
                }
                if gb.get_bits1() == 0 {
                    break;
                }
                if n + 2 > list.len() {
                    break;
                }
                list[n] = list[i];
                n += 1;
                let step = (if level & 1 != 0 { pitch } else { 1 }) << ((level >> 1) + 1);
                list[n] = list[i] + step;
                n += 1;
                i += 1;
            }

            let base = list[i];
            let width = 1usize << ((4 + level) / 2);
            let height = 1usize << ((3 + level) / 2);

            let stages_v = get_vlc2(&tables.inter_multistage[level as usize], gb, 2);
            let stages = stages_v - 1;

            if stages == -1 {
                i += 1;
                continue;
            }
            if stages > 0 && level >= 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            debug_assert!(stages >= 0);
            let stages = stages as usize;

            let mut mean = (get_vlc2(&tables.inter_mean, gb, 3) - 256) as u32;
            if buggy {
                if mean == (-128i32) as u32 {
                    mean = 128;
                } else if mean == 128 {
                    mean = (-128i32) as u32;
                }
            }

            let mut entries = [0usize; 6];
            let n4 = Self::calc_entries(gb, level, stages, mean, &mut entries);
            let cb = match level {
                0 => &SVQ1_INTER_CODEBOOK_4X2[..],
                1 => &SVQ1_INTER_CODEBOOK_4X4[..],
                2 => &SVQ1_INTER_CODEBOOK_8X4[..],
                3 => &SVQ1_INTER_CODEBOOK_8X8[..],
                _ => &[],
            };
            let mut cb_pos = 0usize;
            for y in 0..height {
                for x in 0..width / 4 {
                    let off = base + y * pitch + x * 4;
                    let n3 = read_u32(dst, off);
                    let n1 = n4.wrapping_add((n3 & 0xFF00_FF00) >> 8);
                    let n2 = n4.wrapping_add(n3 & 0x00FF_00FF);
                    let (n1, n2) = Self::add_codebook(cb, cb_pos, &entries, stages, n1, n2);
                    write_u32(dst, off, (n1 << 8) | n2);
                    if !cb.is_empty() {
                        cb_pos += 1;
                    }
                }
            }
            i += 1;
        }
        Ok(())
    }

    /// `svq1_decode_motion_vector`.
    fn decode_motion_vector(
        gb: &mut GetBitContext,
        pmv: [Pmv; 3],
        tables: &Tables,
    ) -> Result<Pmv, i32> {
        let mut mv = Pmv::default();
        for i in 0..2 {
            let mut diff = get_vlc2(&tables.motion_component, gb, 2);
            if diff < 0 {
                return Err(AVERROR_INVALIDDATA);
            } else if diff != 0 && gb.get_bits1() != 0 {
                diff = -diff;
            }
            let pred = mid_pred(pmv[0].x.max(pmv[0].y) * 0, 0, 0);
            let _ = pred;
            if i == 1 {
                let p = mid_pred(pmv[0].y, pmv[1].y, pmv[2].y);
                mv.y = sign_extend(diff + p, 6);
            } else {
                let p = mid_pred(pmv[0].x, pmv[1].x, pmv[2].x);
                mv.x = sign_extend(diff + p, 6);
            }
        }
        Ok(mv)
    }

    // ------------------------------------------------------------------
    // Frame decoding
    // ------------------------------------------------------------------

    fn parse_string(gb: &mut GetBitContext) -> [u8; 257] {
        const STRING_TABLE: [u8; 256] = [
            0x00, 0xD5, 0x7F, 0xAA, 0xFE, 0x2B, 0x81, 0x54, 0x29, 0xFC, 0x56, 0x83, 0xD7, 0x02,
            0xA8, 0x7D, 0x52, 0x87, 0x2D, 0xF8, 0xAC, 0x79, 0xD3, 0x06, 0x7B, 0xAE, 0x04, 0xD1,
            0x85, 0x50, 0xFA, 0x2F, 0xA4, 0x71, 0xDB, 0x0E, 0x5A, 0x8F, 0x25, 0xF0, 0x8D, 0x58,
            0xF2, 0x27, 0x73, 0xA6, 0x0C, 0xD9, 0xF6, 0x23, 0x89, 0x5C, 0x08, 0xDD, 0x77, 0xA2,
            0xDF, 0x0A, 0xA0, 0x75, 0x21, 0xF4, 0x5E, 0x8B, 0x9D, 0x48, 0xE2, 0x37, 0x63, 0xB6,
            0x1C, 0xC9, 0xB4, 0x61, 0xCB, 0x1E, 0x4A, 0x9F, 0x35, 0xE0, 0xCF, 0x1A, 0xB0, 0x65,
            0x31, 0xE4, 0x4E, 0x9B, 0xE6, 0x33, 0x99, 0x4C, 0x18, 0xCD, 0x67, 0xB2, 0x39, 0xEC,
            0x46, 0x93, 0xC7, 0x12, 0xB8, 0x6D, 0x10, 0xC5, 0x6F, 0xBA, 0xEE, 0x3B, 0x91, 0x44,
            0x6B, 0xBE, 0x14, 0xC1, 0x95, 0x40, 0xEA, 0x3F, 0x42, 0x97, 0x3D, 0xE8, 0xBC, 0x69,
            0xC3, 0x16, 0xEF, 0x3A, 0x90, 0x45, 0x11, 0xC4, 0x6E, 0xBB, 0xC6, 0x13, 0xB9, 0x6C,
            0x38, 0xED, 0x47, 0x92, 0xBD, 0x68, 0xC2, 0x17, 0x43, 0x96, 0x3C, 0xE9, 0x94, 0x41,
            0xEB, 0x3E, 0x6A, 0xBF, 0x15, 0xC0, 0x4B, 0x9E, 0x34, 0xE1, 0xB5, 0x60, 0xCA, 0x1F,
            0x62, 0xB7, 0x1D, 0xC8, 0x9C, 0x49, 0xE3, 0x36, 0x19, 0xCC, 0x66, 0xB3, 0xE7, 0x32,
            0x98, 0x4D, 0x30, 0xE5, 0x4F, 0x9A, 0xCE, 0x1B, 0xB1, 0x64, 0x72, 0xA7, 0x0D, 0xD8,
            0x8C, 0x59, 0xF3, 0x26, 0x5B, 0x8E, 0x24, 0xF1, 0xA5, 0x70, 0xDA, 0x0F, 0x20, 0xF5,
            0x5F, 0x8A, 0xDE, 0x0B, 0xA1, 0x74, 0x09, 0xDC, 0x76, 0xA3, 0xF7, 0x22, 0x88, 0x5D,
            0xD6, 0x03, 0xA9, 0x7C, 0x28, 0xFD, 0x57, 0x82, 0xFF, 0x2A, 0x80, 0x55, 0x01, 0xD4,
            0x7E, 0xAB, 0x84, 0x51, 0xFB, 0x2E, 0x7A, 0xAF, 0x05, 0xD0, 0xAD, 0x78, 0xD2, 0x07,
            0x53, 0x86, 0x2C, 0xF9,
        ];
        let mut out = [0u8; 257];
        out[0] = gb.get_bits(8) as u8;
        let mut seed = STRING_TABLE[out[0] as usize];
        let mut i = 1;
        while i <= out[0] as usize {
            out[i] = gb.get_bits(8) as u8 ^ seed;
            seed = STRING_TABLE[(out[i] ^ seed) as usize];
            i += 1;
        }
        out[i] = 0;
        out
    }

    fn decode_frame_header(
        &mut self,
        gb: &mut GetBitContext,
        is_i: &mut bool,
        buggy: &mut bool,
    ) -> Result<(), i32> {
        let tempref = gb.get_bits(8) as i32;
        *buggy = tempref == 0 && self.last_tempref == 0 && self.extradata_size == 0;
        self.last_tempref = tempref;

        self.nonref = false;
        match gb.get_bits(2) {
            0 => {
                *is_i = true;
            }
            2 => {
                self.nonref = true;
                *is_i = false;
            }
            1 => {
                *is_i = false;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        let mut width = self.width;
        let mut height = self.height;
        if *is_i {
            if self.frame_code == 0x50 || self.frame_code == 0x60 {
                let _csum = gb.get_bits(16);
            }
            if (self.frame_code ^ 0x10) >= 0x50 {
                let _msg = Self::parse_string(gb);
            }
            gb.skip_bits(2);
            gb.skip_bits(2);
            gb.skip_bits1();
            let frame_size_code = gb.get_bits(3) as usize;
            if frame_size_code == 7 {
                width = gb.get_bits(12) as i32;
                height = gb.get_bits(12) as i32;
                if width == 0 || height == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            } else {
                width = i32::from(SVQ1_FRAME_SIZE_TABLE[frame_size_code][0]);
                height = i32::from(SVQ1_FRAME_SIZE_TABLE[frame_size_code][1]);
            }
        }

        if gb.get_bits1() != 0 {
            gb.skip_bits1();
            gb.skip_bits1();
            if gb.get_bits(2) != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        if gb.get_bits1() != 0 {
            gb.skip_bits1();
            gb.skip_bits(4);
            gb.skip_bits1();
            gb.skip_bits(2);
            if skip_1stop_8data_bits(gb) < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if gb.bits_left() <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.width = width;
        self.height = height;
        Ok(())
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut gb = GetBitContext::init_get_bits(data);

        self.frame_code = gb.get_bits(22) as i32;
        if (self.frame_code & !0x70) != 0 || (self.frame_code & 0x60) == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut swapped: Vec<u8>;
        if self.frame_code != 0x20 {
            if data.len() < 9 * 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            swapped = data.to_vec();
            for i in 0..4usize {
                let o = 4 + 4 * i;
                let r = 4 + 4 * (7 - i);
                let a = u32::from_le_bytes(swapped[o..o + 4].try_into().unwrap());
                let b = u32::from_le_bytes(swapped[r..r + 4].try_into().unwrap());
                let v = ((a << 16) | (a >> 16)) ^ b;
                swapped[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
            gb = GetBitContext::init_get_bits(&swapped);
            gb.skip_bits(22);
        }

        let mut is_i = false;
        let mut buggy = false;
        self.decode_frame_header(&mut gb, &mut is_i, &mut buggy)?;

        let w = self.width;
        let h = self.height;
        if w <= 0 || h <= 0 || w > 16384 || h > 16384 {
            return Err(AVERROR_INVALIDDATA);
        }
        let aw = (w as usize + 15) & !15;
        let ah = (h as usize + 15) & !15;
        let cw = ((w as usize / 4) + 15) & !15;
        let ch = ((h as usize / 4) + 15) & !15;
        let visible_cw = (w as usize + 3) >> 2;
        let visible_ch = (h as usize + 3) >> 2;
        let stride_y = aw;
        let stride_c = cw.max(visible_cw);
        let height_c = ch.max(visible_ch);

        if gb.bits_left() < (aw * ah / 256) as i32 {
            return Err(AVERROR_INVALIDDATA);
        }

        let tables = Tables::build()?;

        let mut y_plane = alloc_zeroed(stride_y * ah)?;
        let mut u_plane = alloc_zeroed(stride_c * height_c)?;
        let mut v_plane = alloc_zeroed(stride_c * height_c)?;

        let prev = self.prev.take();
        let use_prev = match &prev {
            Some(p) => !is_i && p.width == w && p.height == h,
            None => false,
        };

        for plane in 0..3usize {
            let (pw, ph) = if plane == 0 {
                (aw, ah)
            } else {
                (cw, ch)
            };
            let stride = if plane == 0 { stride_y } else { stride_c };
            let (cur, prev_plane, prev_stride) = match plane {
                0 => (
                    &mut y_plane,
                    prev.as_ref().map(|p| &p.y[..]),
                    prev.as_ref().map_or(0, |p| p.stride_y),
                ),
                1 => (
                    &mut u_plane,
                    prev.as_ref().map(|p| &p.u[..]),
                    prev.as_ref().map_or(0, |p| p.stride_c),
                ),
                _ => (
                    &mut v_plane,
                    prev.as_ref().map(|p| &p.v[..]),
                    prev.as_ref().map_or(0, |p| p.stride_c),
                ),
            };

            if is_i {
                for y in (0..ph).step_by(16) {
                    for x in (0..pw).step_by(16) {
                        let off = y * stride + x;
                        Self::decode_block_intra(&mut gb, &mut cur[off..], stride, &tables)?;
                    }
                }
            } else {
                let previous = if use_prev { prev_plane } else { None };
                if previous.is_none() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let previous = previous.unwrap_or(&[]);
                let mut pmv = vec![Pmv::default(); (pw / 8) + 3];
                for y in (0..ph).step_by(16) {
                    for x in (0..pw).step_by(16) {
                        let off = y * stride + x;
                        self.decode_delta_block(
                            &mut gb,
                            &mut cur[off..],
                            previous,
                            prev_stride,
                            stride,
                            &mut pmv,
                            x,
                            y,
                            pw,
                            ph,
                            buggy,
                            &tables,
                        )?;
                    }
                    pmv[0] = Pmv::default();
                }
            }
        }

        // The C decoder only keeps a reference frame for non-disposable frames.
        if !self.nonref {
            self.prev = Some(PrevFrame {
                y: y_plane.clone(),
                u: u_plane.clone(),
                v: v_plane.clone(),
                stride_y,
                stride_c,
                width: w,
                height: h,
            });
        } else {
            self.prev = prev;
        }

        let mut frame = AVFrame::new();
        frame.width = w;
        frame.height = h;
        frame.format = AV_PIX_FMT_YUV410P;
        frame.linesize[0] = stride_y as i32;
        frame.linesize[1] = stride_c as i32;
        frame.linesize[2] = stride_c as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y_plane));
        frame.buf[1] = Some(AVBuffer::from_bytes(&u_plane));
        frame.buf[2] = Some(AVBuffer::from_bytes(&v_plane));
        Ok(frame)
    }

    /// `svq1_decode_delta_block` + the motion-compensated variants.
    #[allow(clippy::too_many_arguments)]
    fn decode_delta_block(
        &self,
        gb: &mut GetBitContext,
        cur: &mut [u8],
        prev: &[u8],
        prev_stride: usize,
        pitch: usize,
        motion: &mut [Pmv],
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        buggy: bool,
        tables: &Tables,
    ) -> Result<(), i32> {
        let cur_off = 0usize;
        let block_type = get_vlc2(&tables.block_type, gb, 1);
        if block_type == SVQ1_BLOCK_SKIP || block_type == SVQ1_BLOCK_INTRA {
            motion[0] = Pmv::default();
            motion[x / 8 + 2] = Pmv::default();
            motion[x / 8 + 3] = Pmv::default();
        }

        match block_type {
            SVQ1_BLOCK_SKIP => {
                for j in 0..16usize {
                    let s = (y + j) * prev_stride + x;
                    let d = cur_off + j * pitch;
                    if s < prev.len() && d < cur.len() {
                        let n = 16.min(prev.len() - s).min(cur.len() - d);
                        cur[d..d + n].copy_from_slice(&prev[s..s + n]);
                    }
                }
                Ok(())
            }
            SVQ1_BLOCK_INTER => {
                self.motion_inter_block(gb, cur, cur_off, prev, prev_stride, pitch, motion, x, y, width, height, tables)?;
                Self::decode_block_non_intra(gb, &mut cur[cur_off..], pitch, tables, buggy)
            }
            SVQ1_BLOCK_INTER_4V => {
                self.motion_inter_4v_block(gb, cur, cur_off, prev, prev_stride, pitch, motion, x, y, width, height, tables)?;
                Self::decode_block_non_intra(gb, &mut cur[cur_off..], pitch, tables, buggy)
            }
            SVQ1_BLOCK_INTRA => Self::decode_block_intra(gb, &mut cur[cur_off..], pitch, tables),
            _ => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn motion_inter_block(
        &self,
        gb: &mut GetBitContext,
        cur: &mut [u8],
        cur_off: usize,
        prev: &[u8],
        prev_stride: usize,
        pitch: usize,
        motion: &mut [Pmv],
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        tables: &Tables,
    ) -> Result<(), i32> {
        let pmv = [
            motion[0],
            if y == 0 { motion[0] } else { motion[x / 8 + 2] },
            if y == 0 { motion[0] } else { motion[x / 8 + 4] },
        ];
        let mut mv = Self::decode_motion_vector(gb, pmv, tables)?;

        motion[0] = mv;
        motion[x / 8 + 2] = mv;
        motion[x / 8 + 3] = mv;

        mv.x = mv.x.clamp(-2 * x as i32, 2 * (width as i32 - x as i32 - 16));
        mv.y = mv.y.clamp(-2 * y as i32, 2 * (height as i32 - y as i32 - 16));

        let src = ((y as i32 + (mv.y >> 1)) * prev_stride as i32 + x as i32 + (mv.x >> 1)) as usize;
        let idx = (((mv.y & 1) << 1) | (mv.x & 1)) as usize;
        put_pixels(cur, cur_off, prev, src, pitch, prev_stride, 16, idx);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn motion_inter_4v_block(
        &self,
        gb: &mut GetBitContext,
        cur: &mut [u8],
        cur_off: usize,
        prev: &[u8],
        prev_stride: usize,
        pitch: usize,
        motion: &mut [Pmv],
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        tables: &Tables,
    ) -> Result<(), i32> {
        // (0)
        let p = [
            motion[0],
            if y == 0 { motion[0] } else { motion[x / 8 + 2] },
            if y == 0 { motion[0] } else { motion[x / 8 + 4] },
        ];
        let mv = Self::decode_motion_vector(gb, p, tables)?;

        // (1)
        let p = [
            mv,
            if y == 0 { mv } else { motion[x / 8 + 3] },
            if y == 0 { mv } else { motion[x / 8 + 4] },
        ];
        motion[0] = Self::decode_motion_vector(gb, p, tables)?;

        // (2)
        let p = [mv, motion[0], motion[x / 8 + 1]];
        motion[x / 8 + 2] = Self::decode_motion_vector(gb, p, tables)?;

        // (3)
        let p = [mv, motion[0], motion[x / 8 + 2]];
        motion[x / 8 + 3] = Self::decode_motion_vector(gb, p, tables)?;

        let pmv = [mv, motion[0], motion[x / 8 + 2], motion[x / 8 + 3]];
        let mut dst = cur_off;
        for i in 0..4usize {
            let mut mvx = pmv[i].x + (i as i32 & 1) * 16;
            let mut mvy = pmv[i].y + (i as i32 >> 1) * 16;

            mvx = mvx.clamp(-2 * x as i32, 2 * (width as i32 - x as i32 - 8));
            mvy = mvy.clamp(-2 * y as i32, 2 * (height as i32 - y as i32 - 8));

            let src = ((y as i32 + (mvy >> 1)) * prev_stride as i32 + x as i32 + (mvx >> 1)) as usize;
            let idx = (((mvy & 1) << 1) | (mvx & 1)) as usize;
            put_pixels(cur, dst, prev, src, pitch, prev_stride, 8, idx);

            if i & 1 != 0 {
                dst += 8 * (pitch - 1);
            } else {
                dst += 8;
            }
        }
        Ok(())
    }
}

// ------------------------------------------------------------ bit helpers

/// Zeroed allocation that reports ENOMEM instead of aborting.
fn alloc_zeroed(len: usize) -> Result<Vec<u8>, i32> {
    let mut v: Vec<u8> = Vec::new();
    v.try_reserve_exact(len).map_err(|_| -12)?;
    v.resize(len, 0);
    Ok(v)
}

fn sign_extend(x: i32, bits: u32) -> i32 {
    let shift = 32 - bits;
    (x << shift) >> shift
}

/// `skip_1stop_8data_bits`.
fn skip_1stop_8data_bits(gb: &mut GetBitContext) -> i32 {
    if gb.bits_left() <= 0 {
        return AVERROR_INVALIDDATA;
    }
    while gb.get_bits1() != 0 {
        gb.skip_bits(8);
        if gb.bits_left() <= 0 {
            return AVERROR_INVALIDDATA;
        }
    }
    0
}

#[inline]
fn read_u32(buf: &[u8], off: usize) -> u32 {
    match buf.get(off..off + 4) {
        Some(b) => u32::from_le_bytes(b.try_into().unwrap()),
        None => 0,
    }
}

#[inline]
fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    if let Some(b) = buf.get_mut(off..off + 4) {
        b.copy_from_slice(&v.to_le_bytes());
    }
}

#[inline]
fn fill_bytes(buf: &mut [u8], off: usize, n: usize, v: u8) {
    let end = off.saturating_add(n).min(buf.len());
    if off < end {
        buf[off..end].fill(v);
    }
}

/// `put_pixels_tab[w][idx]` for 8-bit depth (rnd_avg variants).
fn put_pixels(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    dst_stride: usize,
    src_stride: usize,
    size: usize,
    idx: usize,
) {
    let sx = |o: isize| -> u8 {
        if o < 0 {
            0
        } else {
            src.get(o as usize).copied().unwrap_or(0)
        }
    };
    for j in 0..size {
        for i in 0..size {
            let o = src_off as isize + (j * src_stride) as isize + i as isize;
            let v = match idx {
                0 => sx(o),
                1 => ((sx(o) as u32 + sx(o + 1) as u32 + 1) >> 1) as u8,
                2 => ((sx(o) as u32 + sx(o + src_stride as isize) as u32 + 1) >> 1) as u8,
                _ => {
                    ((sx(o) as u32
                        + sx(o + 1) as u32
                        + sx(o + src_stride as isize) as u32
                        + sx(o + src_stride as isize + 1) as u32
                        + 2)
                        >> 2) as u8
                }
            };
            let d = dst_off + j * dst_stride + i;
            if d < dst.len() {
                dst[d] = v;
            }
        }
    }
}

impl Decoder for Svq1Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = (par.width + 3) & !3;
        self.height = (par.height + 3) & !3;
        self.last_tempref = 0xFF;
        self.extradata_size = par.extradata.len();
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let frame = self.decode_packet(pkt.data())?;
                self.queue.push_back(frame);
                Ok(())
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
        self.prev = None;
        self.last_tempref = 0xFF;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SVQ1
    }

    fn name(&self) -> &'static str {
        "svq1"
    }
}
