//! NewTek SpeedHQ decoder — clean-room port of `libavcodec/speedhqdec.c`,
//! `libavcodec/speedhq.c` and `libavcodec/mpeg12.c` (`ff_init_2d_vlc_rl`)
//! from FFmpeg release/9.1.
//!
//! The bitstream is little-endian (`BITSTREAM_READER_LE`): DC/AC VLC codes
//! are the MPEG-2 tables read LSB-first, coefficients use the SpeedHQ RL
//! table, and the block is de-zigzagged before the 8x8 integer IDCT.
//!
//! Supported:
//! - SHQ0/SHQ2/SHQ4 (4:2:0 / 4:2:2 / 4:4:4, no alpha), progressive and
//!   two-field interlaced packets.
//! - SHQ1/SHQ3/SHQ5 (RLE alpha) and SHQ7/SHQ9 (DCT alpha) are implemented
//!   from the same source but have no oracle fixture (the FFmpeg encoder
//!   only emits SHQ0/SHQ2/SHQ4).
//! - The right-edge border macroblock path for widths that are 8 mod 16 is
//!   implemented; the reference encoder rejects such widths, so it is not
//!   oracle-tested.
//!
//! Limits: software IDCT only (no hardware acceleration), no frame/slice
//! threading (both fields and all four slices are decoded sequentially),
//! and the gray/alpha-less pixel formats above only. Invalid packets return
//! `AVERROR_INVALIDDATA`; the decoder never panics on malformed input.
//!
//! Note on the 9.1 reference build: for packets where one of the first
//! three slice lengths is zero (small frames whose last slices carry no
//! data), upstream speedhqdec.c returns `AVERROR_INVALIDDATA`, while the
//! Gyan 9.1 binary emits a blank frame and reports no decode error. We
//! follow the C source and reject the packet.

use crate::idct::idct_put;
use crate::jpeg_tables::ZIGZAG;
use rustmpeg_bitstream::{GetBitContext, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SPEEDHQ;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{pixfmt::*, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

/// `unscaled_quant_matrix` from speedhqdec.c (indexed in zigzag order).
const UNSCALED_QUANT: [i32; 64] = [
    16, 16, 19, 22, 26, 27, 29, 34,
    16, 16, 22, 24, 27, 29, 34, 37,
    19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40,
    22, 26, 27, 29, 32, 35, 40, 48,
    26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69,
    27, 29, 35, 38, 46, 56, 69, 83,
];

// SpeedHQ AC VLC: ff_speedhq_vlc_table[121 + 2] (the last two entries are
// escape and EOB) with ff_speedhq_level/ff_speedhq_run for the 121 symbols.
const RL_CODE: [u16; 123] = [
    0x0001, 0x0003, 0x000E, 0x0007, 0x0017, 0x0028, 0x0008, 0x006F,
    0x001F, 0x00C4, 0x0044, 0x005F, 0x00DF, 0x007F, 0x00FF, 0x3E00,
    0x1E00, 0x2E00, 0x0E00, 0x3600, 0x1600, 0x2600, 0x0600, 0x3A00,
    0x1A00, 0x2A00, 0x0A00, 0x3200, 0x1200, 0x2200, 0x0200, 0x0C00,
    0x7400, 0x3400, 0x5400, 0x1400, 0x6400, 0x2400, 0x4400, 0x0400,
    0x0002, 0x000C, 0x004F, 0x00E4, 0x0004, 0x0D00, 0x1500, 0x7C00,
    0x3C00, 0x5C00, 0x1C00, 0x6C00, 0x2C00, 0x4C00, 0xC800, 0x4800,
    0x8800, 0x0800, 0x0300, 0x1D00, 0x0014, 0x0070, 0x003F, 0x00C0,
    0x0500, 0x0180, 0x0280, 0x0C80, 0x0080, 0x0B00, 0x1300, 0x001C,
    0x0064, 0x0380, 0x1900, 0x0D80, 0x0018, 0x00BF, 0x0480, 0x0B80,
    0x0038, 0x0040, 0x0900, 0x0030, 0x0780, 0x2800, 0x0010, 0x0A80,
    0x0050, 0x0880, 0x000F, 0x1100, 0x002F, 0x0100, 0x0084, 0x5800,
    0x00A4, 0x9800, 0x0024, 0x1800, 0x0140, 0xE800, 0x01C0, 0x6800,
    0x02C0, 0xA800, 0x0F80, 0x0580, 0x0980, 0x0E80, 0x0680, 0x1F00,
    0x0F00, 0x1700, 0x0700, 0x1B00, 0xF800, 0x7800, 0xB800, 0x3800,
    0xD800, 0x0020, 0x0006,
];
const RL_BITS: [u8; 123] = [
    2, 3, 4, 5, 5, 6, 6, 7,
    7, 8, 8, 8, 8, 8, 8, 14,
    14, 14, 14, 14, 14, 14, 14, 14,
    14, 14, 14, 14, 14, 14, 14, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    3, 5, 7, 8, 8, 13, 13, 15,
    15, 15, 15, 15, 15, 15, 16, 16,
    16, 16, 13, 13, 5, 7, 8, 10,
    13, 12, 12, 12, 12, 13, 13, 5,
    8, 12, 13, 12, 6, 8, 12, 12,
    6, 9, 13, 7, 12, 16, 7, 12,
    7, 12, 7, 13, 7, 13, 8, 16,
    8, 16, 8, 16, 9, 16, 9, 16,
    10, 16, 12, 12, 12, 12, 12, 13,
    13, 13, 13, 13, 16, 16, 16, 16,
    16, 6, 4,
];
const RL_LEVEL: [i32; 121] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 1, 2, 3, 4, 5, 6, 7, 8,
    9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 1, 2, 3, 4,
    5, 6, 7, 8, 9, 10, 11, 1, 2, 3, 4, 5, 1, 2, 3, 4,
    1, 2, 3, 1, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2,
    1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1,
];
const RL_RUN: [i32; 121] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4,
    5, 5, 5, 6, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
    12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 18, 19, 20, 21, 22,
    23, 24, 25, 26, 27, 28, 29, 30, 31,
];

/// Escape symbol (index 121): 6-bit run-1 then 12-bit biased level.
const RL_ESCAPE: i32 = 121;
/// End-of-block symbol (index 122).
const RL_EOB: i32 = 122;

struct Tables {
    dc_lum: VlcTable,
    dc_chr: VlcTable,
    rl: VlcTable,
    alpha_run: VlcTable,
    alpha_level: VlcTable,
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        // VLC table construction for the LE reader. The bitstream crate's
        // `init_sparse_le` models upstream VLC_INIT_LE (INPUT_LE|OUTPUT_LE),
        // where the net root index of a codeword is the codeword value
        // itself. Tables initialized with OUTPUT_LE only (the MPEG-2 DC
        // tables) therefore need their codes bit-reversed first.
        fn rev(code: u32, len: u8) -> u32 {
            code.reverse_bits() >> (32 - len as u32)
        }
        let dc_lum = VlcTable::init_sparse_le(
            9,
            &crate::mpeg12_tables::MPEG12_DC_LUM_BITS,
            &crate::mpeg12_tables::MPEG12_DC_LUM_CODE
                .iter()
                .zip(crate::mpeg12_tables::MPEG12_DC_LUM_BITS.iter())
                .map(|(&c, &l)| rev(c as u32, l))
                .collect::<Vec<_>>(),
            None,
        )
        .unwrap();
        let dc_chr = VlcTable::init_sparse_le(
            10,
            &crate::mpeg12_tables::MPEG12_DC_CHR_BITS,
            &crate::mpeg12_tables::MPEG12_DC_CHR_CODE
                .iter()
                .zip(crate::mpeg12_tables::MPEG12_DC_CHR_BITS.iter())
                .map(|(&c, &l)| rev(c as u32, l))
                .collect::<Vec<_>>(),
            None,
        )
        .unwrap();
        // ff_init_2d_vlc_rl(..., VLC_INIT_LE): raw codes, symbols are the
        // 123 table indices (121 = escape, 122 = EOB).
        let rl = VlcTable::init_sparse_le(
            16,
            &RL_BITS,
            &RL_CODE.iter().map(|&c| c as u32).collect::<Vec<_>>(),
            None,
        )
        .unwrap();
        // compute_alpha_vlcs(): same VLC_INIT_LE construction.
        let mut run_code: Vec<u32> = Vec::new();
        let mut run_bits: Vec<u8> = Vec::new();
        let mut run_syms: Vec<i32> = Vec::new();
        run_code.push(0);
        run_bits.push(1);
        run_syms.push(0);
        for i in 0..4u32 {
            run_code.push((i << 2) | 1);
            run_bits.push(4);
            run_syms.push(i as i32 + 1);
        }
        for i in 0..128u32 {
            run_code.push((i << 3) | 7);
            run_bits.push(10);
            run_syms.push(i as i32);
        }
        run_code.push(3);
        run_bits.push(3);
        run_syms.push(-1);
        let alpha_run =
            VlcTable::init_sparse_le(10, &run_bits, &run_code, Some(&run_syms)).unwrap();
        let mut lvl_code: Vec<u32> = Vec::new();
        let mut lvl_bits: Vec<u8> = Vec::new();
        let mut lvl_syms: Vec<i32> = Vec::new();
        for sign in 0..2u32 {
            lvl_code.push((sign << 1) | 1);
            lvl_bits.push(2);
            lvl_syms.push(if sign != 0 { -1 } else { 1 });
            for i in 0..4u32 {
                lvl_code.push((i << 3) | (sign << 2) | 2);
                lvl_bits.push(5);
                lvl_syms.push(if sign != 0 { -(i as i32 + 2) } else { i as i32 + 2 });
            }
        }
        for i in 0..256u32 {
            lvl_code.push(i << 2);
            lvl_bits.push(10);
            lvl_syms.push(i as i32);
        }
        let alpha_level =
            VlcTable::init_sparse_le(10, &lvl_bits, &lvl_code, Some(&lvl_syms)).unwrap();
        Tables { dc_lum, dc_chr, rl, alpha_run, alpha_level }
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Subsampling {
    Q420,
    Q422,
    Q444,
}

#[derive(Clone, Copy, PartialEq)]
enum AlphaType {
    None,
    Rle,
    Dct,
}

pub struct SpeedHqDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
    subsampling: Subsampling,
    alpha_type: AlphaType,
    pix_fmt: i32,
    width: i32,
    height: i32,
}

impl Default for SpeedHqDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeedHqDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            par: None,
            subsampling: Subsampling::Q420,
            alpha_type: AlphaType::None,
            pix_fmt: AV_PIX_FMT_YUV420P,
            width: 0,
            height: 0,
        }
    }

    /// Luma/alpha plane stride: upstream allocates the frame at
    /// `coded_width = FFALIGN(width, 16)`; the border macroblock path writes
    /// up to `width + 8` luma columns, which fits exactly in that stride.
    fn y_stride(&self) -> usize {
        (self.width as usize + 15) & !15
    }

    /// Chroma plane stride (`coded_width / 2` for 4:2:0/4:2:2, the luma
    /// stride for 4:4:4).
    fn c_stride(&self) -> usize {
        match self.subsampling {
            Subsampling::Q444 => self.y_stride(),
            _ => self.y_stride() / 2,
        }
    }

    fn decode_dc(&self, gb: &mut GetBitContext, component: usize) -> i32 {
        let t = tables();
        let code = if component == 0 || component == 3 {
            t.dc_lum.get_vlc2_le(gb)
        } else {
            t.dc_chr.get_vlc2_le(gb)
        };
        // Upstream: `if (!code) diff = 0; else diff = get_xbits_le(gb, code);`
        // An invalid code (never in a valid stream) is treated as 0 here
        // instead of the C UB path.
        if code <= 0 {
            0
        } else {
            gb.get_xbits_le(code)
        }
    }

    fn decode_dct_block(
        &self,
        gb: &mut GetBitContext,
        quant: &[i32; 64],
        last_dc: &mut [i32; 4],
        component: usize,
        plane: &mut [u8],
        dst_off: usize,
        stride: usize,
    ) -> Result<(), i32> {
        let mut block = [0i16; 64];
        let dc_offset = self.decode_dc(gb, component);
        // Note: opposite of most codecs.
        last_dc[component] -= dc_offset;
        block[0] = last_dc[component] as i16;

        let mut i = 0usize;
        loop {
            let sym = tables().rl.get_vlc2_le(gb);
            let mut level;
            let run;
            if sym == RL_EOB {
                break;
            } else if sym == RL_ESCAPE {
                // Escape: run-1 in 6 bits, level in 12 bits (biased).
                run = gb.get_bits_le(6) as usize + 1;
                level = gb.get_bits_le(12) as i32 - 2048;
            } else if sym < 0 {
                // Invalid VLC entry: upstream yields level=MAX_LEVEL,
                // run=65 which fails the index check below.
                return Err(AVERROR_INVALIDDATA);
            } else {
                level = RL_LEVEL[sym as usize];
                run = RL_RUN[sym as usize] as usize + 1; // upstream table_run + 1
            }

            i += run;
            if i > 63 {
                return Err(AVERROR_INVALIDDATA);
            }
            if sym != RL_ESCAPE {
                // If next bit is 1, level = -level.
                let sign = gb.get_bits_le(1) as i32;
                level = (level ^ (-sign)) - (-sign);
            }
            block[ZIGZAG[i]] = ((level * quant[i]) >> 4) as i16;
        }

        let dst = &mut plane[dst_off..];
        idct_put(dst, stride, &block);
        Ok(())
    }

    fn decode_alpha_block(
        &self,
        gb: &mut GetBitContext,
        last_alpha: &mut [u8; 16],
        plane: &mut [u8],
        dst_off: usize,
        stride: usize,
    ) -> Result<(), i32> {
        let mut block = [0u8; 128];
        let mut i = 0usize;
        loop {
            let run = tables().alpha_run.get_vlc2_le(gb);
            if run < 0 {
                break; // 110 -> EOB
            }
            i += run as usize;
            if i >= 128 {
                return Err(AVERROR_INVALIDDATA);
            }
            let level = tables().alpha_level.get_vlc2_le(gb);
            block[i] = level as u8;
            i += 1;
        }
        for y in 0..8 {
            for x in 0..16 {
                last_alpha[x] = last_alpha[x].wrapping_sub(block[y * 16 + x]);
            }
            let row = dst_off + y * stride;
            plane[row..row + 16].copy_from_slice(last_alpha);
        }
        Ok(())
    }

    /// `decode_speedhq_border`: the right-edge macroblock column for widths
    /// that are not a multiple of 16. Decodes a full 16-wide macroblock; the
    /// right half lands in the coded-width padding of the planes.
    fn decode_border(
        &mut self,
        gb: &mut GetBitContext,
        field_number: usize,
        line_stride: usize,
        planes: &mut [Vec<u8>; 4],
        quant: &[i32; 64],
    ) -> Result<(), i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let ys = self.y_stride();
        let cs = self.c_stride();
        let y_linesize = ys * line_stride;
        let c_linesize = cs * line_stride;
        let a_linesize = y_linesize;

        let mut y = 0usize;
        while y < h {
            let mut last_dc = [1024i32; 4];
            let mut last_alpha = [255u8; 16];
            let x = w - 8;
            let dest_y = (y + field_number) * ys + x;
            let (dest_cb, dest_cr) = match self.subsampling {
                Subsampling::Q420 => (
                    (y / 2 + field_number) * cs + x / 2,
                    (y / 2 + field_number) * cs + x / 2,
                ),
                _ => (
                    (y + field_number) * cs + x / 2,
                    (y + field_number) * cs + x / 2,
                ),
            };
            let dest_a = (y + field_number) * ys + x;

            self.decode_dct_block(gb, quant, &mut last_dc, 0, &mut planes[0], dest_y, y_linesize)?;
            self.decode_dct_block(gb, quant, &mut last_dc, 0, &mut planes[0], dest_y + 8, y_linesize)?;
            self.decode_dct_block(gb, quant, &mut last_dc, 0, &mut planes[0], dest_y + 8 * y_linesize, y_linesize)?;
            self.decode_dct_block(gb, quant, &mut last_dc, 0, &mut planes[0], dest_y + 8 * y_linesize + 8, y_linesize)?;
            self.decode_dct_block(gb, quant, &mut last_dc, 1, &mut planes[1], dest_cb, c_linesize)?;
            self.decode_dct_block(gb, quant, &mut last_dc, 2, &mut planes[2], dest_cr, c_linesize)?;
            if self.subsampling != Subsampling::Q420 {
                self.decode_dct_block(gb, quant, &mut last_dc, 1, &mut planes[1], dest_cb + 8 * c_linesize, c_linesize)?;
                self.decode_dct_block(gb, quant, &mut last_dc, 2, &mut planes[2], dest_cr + 8 * c_linesize, c_linesize)?;
            }

            match self.alpha_type {
                AlphaType::Rle => {
                    self.decode_alpha_block(gb, &mut last_alpha, &mut planes[3], dest_a, a_linesize)?;
                    self.decode_alpha_block(gb, &mut last_alpha, &mut planes[3], dest_a + 8 * a_linesize, a_linesize)?;
                }
                AlphaType::Dct => {
                    self.decode_dct_block(gb, quant, &mut last_dc, 3, &mut planes[3], dest_a, a_linesize)?;
                    self.decode_dct_block(gb, quant, &mut last_dc, 3, &mut planes[3], dest_a + 8, a_linesize)?;
                    self.decode_dct_block(gb, quant, &mut last_dc, 3, &mut planes[3], dest_a + 8 * a_linesize, a_linesize)?;
                    self.decode_dct_block(gb, quant, &mut last_dc, 3, &mut planes[3], dest_a + 8 * a_linesize + 8, a_linesize)?;
                }
                AlphaType::None => {}
            }
            y += 16 * line_stride;
        }
        Ok(())
    }

    /// `decode_speedhq_field`: one slice of one field.
    fn decode_field(
        &mut self,
        data: &[u8],
        start: usize,
        end: usize,
        field_number: usize,
        line_stride: usize,
        slice_number: usize,
        planes: &mut [Vec<u8>; 4],
        quant: &[i32; 64],
    ) -> Result<(), i32> {
        if end < start || end - start < 3 || end > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let ys = self.y_stride();
        let cs = self.c_stride();
        let y_linesize = ys * line_stride;
        let c_linesize = cs * line_stride;
        let a_linesize = y_linesize;

        // Slice offsets: three 24-bit little-endian lengths chain the four
        // slices. The encoder leaves a zero-length placeholder after the
        // last slice, which upstream never reads (it only reads the lengths
        // at offsets 0..2). A zero length among those is rejected, exactly
        // as in speedhqdec.c.
        let mut slice_offsets = [0usize; 5];
        slice_offsets[0] = start;
        slice_offsets[4] = end;
        for x in 1..4 {
            let last_offset = slice_offsets[x - 1];
            let slice_len = (data[last_offset] as usize)
                | ((data[last_offset + 1] as usize) << 8)
                | ((data[last_offset + 2] as usize) << 16);
            slice_offsets[x] = last_offset + slice_len;
            if slice_len < 3 || slice_offsets[x] > end - 3 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        let slice_begin = slice_offsets[slice_number];
        let slice_end = slice_offsets[slice_number + 1];
        let mut gb = GetBitContext::init_get_bits(&data[slice_begin + 3..slice_end]);

        let mut y = slice_number * 16 * line_stride;
        while y < h {
            let mut last_dc = [1024i32; 4];
            let mut last_alpha = [255u8; 16];
            let mut dest_y = (y + field_number) * ys;
            let mut dest_cb = match self.subsampling {
                Subsampling::Q420 => (y / 2 + field_number) * cs,
                _ => (y + field_number) * cs,
            };
            let mut dest_cr = dest_cb;
            let mut dest_a = (y + field_number) * ys;
            let x_limit = w - if self.subsampling != Subsampling::Q444 { 8 } else { 0 };
            let mut x = 0usize;
            while x < x_limit {
                self.decode_dct_block(&mut gb, quant, &mut last_dc, 0, &mut planes[0], dest_y, y_linesize)?;
                self.decode_dct_block(&mut gb, quant, &mut last_dc, 0, &mut planes[0], dest_y + 8, y_linesize)?;
                self.decode_dct_block(&mut gb, quant, &mut last_dc, 0, &mut planes[0], dest_y + 8 * y_linesize, y_linesize)?;
                self.decode_dct_block(&mut gb, quant, &mut last_dc, 0, &mut planes[0], dest_y + 8 * y_linesize + 8, y_linesize)?;
                self.decode_dct_block(&mut gb, quant, &mut last_dc, 1, &mut planes[1], dest_cb, c_linesize)?;
                self.decode_dct_block(&mut gb, quant, &mut last_dc, 2, &mut planes[2], dest_cr, c_linesize)?;
                if self.subsampling != Subsampling::Q420 {
                    self.decode_dct_block(&mut gb, quant, &mut last_dc, 1, &mut planes[1], dest_cb + 8 * c_linesize, c_linesize)?;
                    self.decode_dct_block(&mut gb, quant, &mut last_dc, 2, &mut planes[2], dest_cr + 8 * c_linesize, c_linesize)?;
                    if self.subsampling == Subsampling::Q444 {
                        self.decode_dct_block(&mut gb, quant, &mut last_dc, 1, &mut planes[1], dest_cb + 8, c_linesize)?;
                        self.decode_dct_block(&mut gb, quant, &mut last_dc, 2, &mut planes[2], dest_cr + 8, c_linesize)?;
                        self.decode_dct_block(&mut gb, quant, &mut last_dc, 1, &mut planes[1], dest_cb + 8 * c_linesize + 8, c_linesize)?;
                        self.decode_dct_block(&mut gb, quant, &mut last_dc, 2, &mut planes[2], dest_cr + 8 * c_linesize + 8, c_linesize)?;
                        dest_cb += 8;
                        dest_cr += 8;
                    }
                }
                dest_y += 16;
                dest_cb += 8;
                dest_cr += 8;

                match self.alpha_type {
                    // Alpha coded using 16x8 RLE blocks.
                    AlphaType::Rle => {
                        self.decode_alpha_block(&mut gb, &mut last_alpha, &mut planes[3], dest_a, a_linesize)?;
                        self.decode_alpha_block(&mut gb, &mut last_alpha, &mut planes[3], dest_a + 8 * a_linesize, a_linesize)?;
                        dest_a += 16;
                    }
                    // Alpha encoded exactly like luma.
                    AlphaType::Dct => {
                        self.decode_dct_block(&mut gb, quant, &mut last_dc, 3, &mut planes[3], dest_a, a_linesize)?;
                        self.decode_dct_block(&mut gb, quant, &mut last_dc, 3, &mut planes[3], dest_a + 8, a_linesize)?;
                        self.decode_dct_block(&mut gb, quant, &mut last_dc, 3, &mut planes[3], dest_a + 8 * a_linesize, a_linesize)?;
                        self.decode_dct_block(&mut gb, quant, &mut last_dc, 3, &mut planes[3], dest_a + 8 * a_linesize + 8, a_linesize)?;
                        dest_a += 16;
                    }
                    AlphaType::None => {}
                }
                x += 16;
            }
            y += line_stride * 64;
        }

        if self.subsampling != Subsampling::Q444 && (self.width & 15) != 0 && slice_number == 3 {
            self.decode_border(&mut gb, field_number, line_stride, planes, quant)?;
        }
        Ok(())
    }

    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let buf_size = data.len();
        if buf_size < 4 || self.width < 8 || self.width % 8 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if buf_size < (self.width as usize) * (self.height as usize) / 64 / 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let quality = data[0] as i32;
        if quality >= 100 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut quant = [0i32; 64];
        for i in 0..64 {
            quant[i] = UNSCALED_QUANT[ZIGZAG[i]] * (100 - quality);
        }
        let second_field_offset =
            (data[1] as usize) | ((data[2] as usize) << 8) | ((data[3] as usize) << 16);
        if second_field_offset >= buf_size - 3 {
            return Err(AVERROR_INVALIDDATA);
        }

        let h = self.height as usize;
        let ys = self.y_stride();
        let cs = self.c_stride();
        let chroma_h = match self.subsampling {
            Subsampling::Q420 => (h + 1) / 2,
            _ => h,
        };
        // Rows beyond the visible height are written by the interlaced
        // second field and by block padding; upstream relies on the frame's
        // coded-height allocation. Pad generously so no write is OOB.
        const ROW_PAD: usize = 40;
        let mut planes: [Vec<u8>; 4] = [
            vec![0u8; ys * (h + ROW_PAD) + 64],
            vec![0u8; cs * (chroma_h + ROW_PAD) + 64],
            vec![0u8; cs * (chroma_h + ROW_PAD) + 64],
            if self.alpha_type != AlphaType::None {
                vec![0u8; ys * (h + ROW_PAD) + 64]
            } else {
                Vec::new()
            },
        ];

        if second_field_offset == 4 || second_field_offset == buf_size - 4 {
            // Overlapping fields signal a single-field (progressive) frame.
            for sn in 0..4 {
                self.decode_field(data, 4, buf_size, 0, 1, sn, &mut planes, &quant)?;
            }
        } else {
            for sn in 0..4 {
                self.decode_field(data, 4, second_field_offset, 0, 2, sn, &mut planes, &quant)?;
            }
            for sn in 0..4 {
                self.decode_field(data, second_field_offset, buf_size, 1, 2, sn, &mut planes, &quant)?;
            }
        }

        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = self.pix_fmt;
        frame.buf[0] = Some(AVBuffer::from_bytes(&planes[0]));
        frame.linesize[0] = ys as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&planes[1]));
        frame.linesize[1] = cs as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&planes[2]));
        frame.linesize[2] = cs as i32;
        if self.alpha_type != AlphaType::None {
            frame.buf[3] = Some(AVBuffer::from_bytes(&planes[3]));
            frame.linesize[3] = ys as i32;
        }
        Ok(frame)
    }
}

impl Decoder for SpeedHqDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        self.width = par.width;
        self.height = par.height;
        match par.codec_tag {
            0x3051_4853 => {
                self.subsampling = Subsampling::Q420;
                self.alpha_type = AlphaType::None;
                self.pix_fmt = AV_PIX_FMT_YUV420P;
            }
            0x3151_4853 => {
                self.subsampling = Subsampling::Q420;
                self.alpha_type = AlphaType::Rle;
                self.pix_fmt = AV_PIX_FMT_YUVA420P;
            }
            0x3251_4853 => {
                self.subsampling = Subsampling::Q422;
                self.alpha_type = AlphaType::None;
                self.pix_fmt = AV_PIX_FMT_YUV422P;
            }
            0x3351_4853 => {
                self.subsampling = Subsampling::Q422;
                self.alpha_type = AlphaType::Rle;
                self.pix_fmt = AV_PIX_FMT_YUVA422P;
            }
            0x3451_4853 => {
                self.subsampling = Subsampling::Q444;
                self.alpha_type = AlphaType::None;
                self.pix_fmt = AV_PIX_FMT_YUV444P;
            }
            0x3551_4853 => {
                self.subsampling = Subsampling::Q444;
                self.alpha_type = AlphaType::Rle;
                self.pix_fmt = AV_PIX_FMT_YUVA444P;
            }
            0x3751_4853 => {
                self.subsampling = Subsampling::Q422;
                self.alpha_type = AlphaType::Dct;
                self.pix_fmt = AV_PIX_FMT_YUVA422P;
            }
            0x3951_4853 => {
                self.subsampling = Subsampling::Q444;
                self.alpha_type = AlphaType::Dct;
                self.pix_fmt = AV_PIX_FMT_YUVA444P;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let f = self.decode_frame(pkt.data())?;
                self.queue.push_back(f);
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SPEEDHQ
    }

    fn name(&self) -> &'static str {
        "speedhq"
    }
}
