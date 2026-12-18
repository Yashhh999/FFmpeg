//! MidiVid MV30 decoder - literal port of `libavcodec/mv30.c`.
//!
//! Intra/inter YUV420P frames coded as 16x16 macroblocks with a
//! per-macroblock 2-bit block mode, a coefficient VLC and a custom
//! integer IDCT. Inter blocks additionally use a motion-vector mask and
//! a per-block motion-vector list.
//!
//! # Documented limits
//! * Width and height must be multiples of 16 (upstream indexes whole
//!   macroblocks past the plane edge otherwise - undefined behavior).
//! * The AAN scale table from `aandcttab.c` is embedded below (the file is a
//!   table-only helper of this decoder).
//! * Like upstream, an inter frame without a reference frame is invalid.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MV30;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const CBP_VLC_BITS: i32 = 9;

/// `luma_tab[]`.
const LUMA_TAB: [u8; 64] = [
    12, 12, 15, 19, 25, 34, 40, 48, 12, 12, 18, 22, 27, 44, 47, 46, 17, 18, 21, 26, 35, 46, 52, 47,
    18, 20, 24, 28, 40, 61, 59, 51, 20, 24, 32, 43, 50, 72, 72, 63, 25, 31, 42, 48, 58, 72, 81, 75,
    38, 46, 54, 61, 71, 84, 88, 85, 50, 61, 65, 68, 79, 78, 86, 91,
];

/// `chroma_tab[]`.
const CHROMA_TAB: [u8; 64] = [
    12, 16, 24, 47, 99, 99, 99, 99, 16, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// `zigzag[]`.
const ZIGZAG: [u8; 64] = [
    0, 1, 8, 9, 16, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// `ff_aanscales[64]` from `libavcodec/aandcttab.c`.
const AANSCALES: [u16; 64] = [
    16384, 22725, 21407, 19266, 16384, 12873, 8867, 4520, 22725, 31521, 29692, 26722, 22725, 17855,
    12299, 6270, 21407, 29692, 27969, 25172, 21407, 16819, 11585, 5906, 19266, 26722, 25172, 22654,
    19266, 15137, 10426, 5315, 16384, 22725, 21407, 19266, 16384, 12873, 8867, 4520, 12873, 17855,
    16819, 15137, 12873, 10114, 6967, 3552, 8867, 12299, 11585, 10426, 8867, 6967, 4799, 2446,
    4520, 6270, 5906, 5315, 4520, 3552, 2446, 1247,
];

/// `cbp_bits[]` (code lengths for the coefficient VLC).
const CBP_BITS: [i8; 12] = [2, 2, 3, 3, 3, 4, 5, 6, 7, 8, 9, 9];

/// `get_qtable()`.
fn get_qtable(table: &mut [i16; 64], quant: i32, quant_tab: &[u8; 64]) {
    let factor = if quant < 50 {
        5000 / quant.max(1)
    } else {
        200 - quant.min(100) * 2
    };

    for i in 0..64 {
        let v = ((i32::from(quant_tab[i]) * factor + 0x32) / 100).clamp(1, 0x7fff);
        let scaled = (i32::from(AANSCALES[i]) * v + 0x800) >> 12;
        table[i] = scaled as i16;
    }
}

/// `av_clip_uint8`.
#[inline]
fn clip_u8(a: i32) -> u8 {
    a.clamp(0, 255) as u8
}

/// `sign_extend(x, 16)` for a 16-bit value.
#[inline]
fn sign_extend16(x: u16) -> i32 {
    i32::from(x as i16)
}

/// `idct_1d()` - unsigned 32-bit arithmetic exactly like the C `unsigned`
/// intermediates.
fn idct_1d(blk: &mut [i32], step: usize) {
    let b0 = blk[0 * step] as u32;
    let b1 = blk[1 * step] as u32;
    let b2 = blk[2 * step] as u32;
    let b3 = blk[3 * step] as u32;
    let b4 = blk[4 * step] as u32;
    let b5 = blk[5 * step] as u32;
    let b6 = blk[6 * step] as u32;
    let b7 = blk[7 * step] as u32;

    let t0 = b0.wrapping_add(b4);
    let t1 = b0.wrapping_sub(b4);
    let t2 = b2.wrapping_add(b6);
    let t3 = ((((b2.wrapping_sub(b6)).wrapping_mul(362)) as i32) >> 8) as u32;
    let t3 = t3.wrapping_sub(t2);
    let t4 = t0.wrapping_add(t2);
    let t5 = t0.wrapping_sub(t2);
    let t6 = t1.wrapping_add(t3);
    let t7 = t1.wrapping_sub(t3);
    let t8 = b5.wrapping_add(b3);
    let t9 = b5.wrapping_sub(b3);
    let ta = b1.wrapping_add(b7);
    let tb = b1.wrapping_sub(b7);
    let tc = t8.wrapping_add(ta);
    let td = (((tb.wrapping_add(t9)).wrapping_mul(473)) as i32 >> 8) as u32;
    let te = ((((t9.wrapping_mul((-669i32) as u32)) as i32) >> 8) as u32)
        .wrapping_sub(tc)
        .wrapping_add(td);
    let tf = ((((ta.wrapping_sub(t8)).wrapping_mul(362)) as i32 >> 8) as u32).wrapping_sub(te);
    let t10 = ((((tb.wrapping_mul(277)) as i32 >> 8) as u32).wrapping_sub(td)).wrapping_add(tf);

    blk[0 * step] = t4.wrapping_add(tc) as i32;
    blk[1 * step] = t6.wrapping_add(te) as i32;
    blk[2 * step] = t7.wrapping_add(tf) as i32;
    blk[3 * step] = t5.wrapping_sub(t10) as i32;
    blk[4 * step] = t5.wrapping_add(t10) as i32;
    blk[5 * step] = t7.wrapping_sub(tf) as i32;
    blk[6 * step] = t6.wrapping_sub(te) as i32;
    blk[7 * step] = t4.wrapping_sub(tc) as i32;
}

/// `idct_put()`.
fn idct_put(dst: &mut [u8], stride: usize, block: &mut [i32; 64]) {
    for i in 0..8 {
        if (block[0x08 + i]
            | block[0x10 + i]
            | block[0x18 + i]
            | block[0x20 + i]
            | block[0x28 + i]
            | block[0x30 + i]
            | block[0x38 + i])
            == 0
        {
            block[0x08 + i] = block[i];
            block[0x10 + i] = block[i];
            block[0x18 + i] = block[i];
            block[0x20 + i] = block[i];
            block[0x28 + i] = block[i];
            block[0x30 + i] = block[i];
            block[0x38 + i] = block[i];
        } else {
            idct_1d(&mut block[i..], 8);
        }
    }

    for row in 0..8 {
        let off = row * 8;
        idct_1d(&mut block[off..off + 8], 1);
        for j in 0..8 {
            dst[row * stride + j] = clip_u8((block[off + j] >> 5) + 128);
        }
    }
}

/// `idct_add()`.
fn idct_add(dst: &mut [u8], stride: usize, src: &[u8], in_linesize: usize, block: &mut [i32; 64]) {
    for i in 0..8 {
        if (block[0x08 + i]
            | block[0x10 + i]
            | block[0x18 + i]
            | block[0x20 + i]
            | block[0x28 + i]
            | block[0x30 + i]
            | block[0x38 + i])
            == 0
        {
            block[0x08 + i] = block[i];
            block[0x10 + i] = block[i];
            block[0x18 + i] = block[i];
            block[0x20 + i] = block[i];
            block[0x28 + i] = block[i];
            block[0x30 + i] = block[i];
            block[0x38 + i] = block[i];
        } else {
            idct_1d(&mut block[i..], 8);
        }
    }

    for row in 0..8 {
        let off = row * 8;
        idct_1d(&mut block[off..off + 8], 1);
        for j in 0..8 {
            dst[row * stride + j] =
                clip_u8((block[off + j] >> 5) + i32::from(src[row * in_linesize + j]));
        }
    }
}

/// `idct2_1d()`.
fn idct2_1d(blk: &mut [i32], step: usize) {
    let t0 = blk[0 * step] as u32;
    let t1 = blk[1 * step] as u32;
    let t2 = ((t1.wrapping_mul(473)) as i32 >> 8) as u32;
    let t3 = t2.wrapping_sub(t1);
    let t4 = (((t1.wrapping_mul(362)) as i32 >> 8) as u32).wrapping_sub(t3);
    let t5 = ((((t1.wrapping_mul(277)) as i32 >> 8) as u32).wrapping_sub(t2)).wrapping_add(t4);

    blk[0 * step] = t1.wrapping_add(t0) as i32;
    blk[1 * step] = t0.wrapping_add(t3) as i32;
    blk[2 * step] = t4.wrapping_add(t0) as i32;
    blk[3 * step] = t0.wrapping_sub(t5) as i32;
    blk[4 * step] = t5.wrapping_add(t0) as i32;
    blk[5 * step] = t0.wrapping_sub(t4) as i32;
    blk[6 * step] = t0.wrapping_sub(t3) as i32;
    blk[7 * step] = t0.wrapping_sub(t1) as i32;
}

/// `idct2_put()`.
fn idct2_put(dst: &mut [u8], stride: usize, block: &mut [i32; 64]) {
    for i in 0..2 {
        if block[0x08 + i] == 0 {
            block[0x08 + i] = block[i];
            block[0x10 + i] = block[i];
            block[0x18 + i] = block[i];
            block[0x20 + i] = block[i];
            block[0x28 + i] = block[i];
            block[0x30 + i] = block[i];
            block[0x38 + i] = block[i];
        } else {
            idct2_1d(&mut block[i..], 8);
        }
    }

    for row in 0..8 {
        let off = row * 8;
        if block[off + 1] == 0 {
            for j in 0..8 {
                dst[row * stride + j] = clip_u8((block[off] >> 5) + 128);
            }
        } else {
            idct2_1d(&mut block[off..off + 8], 1);
            for j in 0..8 {
                dst[row * stride + j] = clip_u8((block[off + j] >> 5) + 128);
            }
        }
    }
}

/// `idct2_add()`.
fn idct2_add(dst: &mut [u8], stride: usize, src: &[u8], in_linesize: usize, block: &mut [i32; 64]) {
    for i in 0..2 {
        if block[0x08 + i] == 0 {
            block[0x08 + i] = block[i];
            block[0x10 + i] = block[i];
            block[0x18 + i] = block[i];
            block[0x20 + i] = block[i];
            block[0x28 + i] = block[i];
            block[0x30 + i] = block[i];
            block[0x38 + i] = block[i];
        } else {
            idct2_1d(&mut block[i..], 8);
        }
    }

    for row in 0..8 {
        let off = row * 8;
        if block[off + 1] == 0 {
            for j in 0..8 {
                dst[row * stride + j] =
                    clip_u8((block[off] >> 5) + i32::from(src[row * in_linesize + j]));
            }
        } else {
            idct2_1d(&mut block[off..off + 8], 1);
            for j in 0..8 {
                dst[row * stride + j] =
                    clip_u8((block[off + j] >> 5) + i32::from(src[row * in_linesize + j]));
            }
        }
    }
}

/// `update_inter_block()`.
fn update_inter_block(dst: &mut [u8], stride: usize, src: &[u8], in_linesize: usize, block: i32) {
    for i in 0..8 {
        for j in 0..8 {
            dst[i * stride + j] = clip_u8(block + i32::from(src[i * in_linesize + j]));
        }
    }
}

/// `fill_block8_c()`.
fn fill_block8(dst: &mut [u8], value: u8, stride: usize, h: usize) {
    for i in 0..h {
        dst[i * stride..i * stride + 8].fill(value);
    }
}

/// `copy_block8()`.
fn copy_block8(dst: &mut [u8], dst_stride: usize, src: &[u8], src_stride: usize, h: usize) {
    for i in 0..h {
        dst[i * dst_stride..i * dst_stride + 8]
            .copy_from_slice(&src[i * src_stride..i * src_stride + 8]);
    }
}

/// `bytestream2_get_ne16` over an `int16_t` coefficient array (native LE).
struct CoeffReader<'a> {
    coeffs: &'a [i16],
    pos: usize,
}

impl<'a> CoeffReader<'a> {
    fn new(coeffs: &'a [i16]) -> Self {
        Self { coeffs, pos: 0 }
    }

    fn get_ne16(&mut self) -> u16 {
        if self.pos >= self.coeffs.len() {
            self.pos = self.coeffs.len();
            return 0;
        }
        let v = self.coeffs[self.pos] as u16;
        self.pos += 1;
        v
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_intra_block(
    mode: i32,
    gbyte: &mut CoeffReader,
    qtab: &[i16; 64],
    block: &mut [i32; 64],
    pfill: &mut i32,
    dst: &mut [u8],
    linesize: usize,
) {
    match mode {
        0 => fill_block8(dst, 128, linesize, 8),
        1 => {
            let fill = sign_extend16(gbyte.get_ne16());
            *pfill = pfill.wrapping_add(fill);
            let prod = (*pfill as u32).wrapping_mul(qtab[0] as i32 as u32);
            block[0] = ((prod as i32) >> 5) + 128;
            fill_block8(dst, block[0] as u8, linesize, 8);
        }
        2 => {
            block.fill(0);
            let fill = sign_extend16(gbyte.get_ne16());
            *pfill = pfill.wrapping_add(fill);
            block[0] = (*pfill as u32).wrapping_mul(qtab[0] as i32 as u32) as i32;
            block[1] = sign_extend16(gbyte.get_ne16()).wrapping_mul(i32::from(qtab[1]));
            block[8] = sign_extend16(gbyte.get_ne16()).wrapping_mul(i32::from(qtab[8]));
            block[9] = sign_extend16(gbyte.get_ne16()).wrapping_mul(i32::from(qtab[9]));
            idct2_put(dst, linesize, block);
        }
        _ => {
            let fill = sign_extend16(gbyte.get_ne16());
            *pfill = pfill.wrapping_add(fill);
            block[0] = (*pfill as u32).wrapping_mul(qtab[0] as i32 as u32) as i32;
            for i in 1..64 {
                let j = ZIGZAG[i] as usize;
                block[j] = sign_extend16(gbyte.get_ne16()).wrapping_mul(i32::from(qtab[j]));
            }
            idct_put(dst, linesize, block);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_inter_block(
    mode: i32,
    gbyte: &mut CoeffReader,
    qtab: &[i16; 64],
    block: &mut [i32; 64],
    pfill: &mut i32,
    dst: &mut [u8],
    linesize: usize,
    src: &[u8],
    in_linesize: usize,
) {
    match mode {
        0 => copy_block8(dst, linesize, src, in_linesize, 8),
        1 => {
            let fill = sign_extend16(gbyte.get_ne16());
            *pfill = pfill.wrapping_add(fill);
            let prod = (*pfill as u32).wrapping_mul(qtab[0] as i32 as u32);
            block[0] = (prod as i32) >> 5;
            update_inter_block(dst, linesize, src, in_linesize, block[0]);
        }
        2 => {
            block.fill(0);
            let fill = sign_extend16(gbyte.get_ne16());
            *pfill = pfill.wrapping_add(fill);
            block[0] = (*pfill as u32).wrapping_mul(qtab[0] as i32 as u32) as i32;
            block[1] = sign_extend16(gbyte.get_ne16()).wrapping_mul(i32::from(qtab[1]));
            block[8] = sign_extend16(gbyte.get_ne16()).wrapping_mul(i32::from(qtab[8]));
            block[9] = sign_extend16(gbyte.get_ne16()).wrapping_mul(i32::from(qtab[9]));
            idct2_add(dst, linesize, src, in_linesize, block);
        }
        _ => {
            let fill = sign_extend16(gbyte.get_ne16());
            *pfill = pfill.wrapping_add(fill);
            block[0] = (*pfill as u32).wrapping_mul(qtab[0] as i32 as u32) as i32;
            for i in 1..64 {
                let j = ZIGZAG[i] as usize;
                block[j] = sign_extend16(gbyte.get_ne16()).wrapping_mul(i32::from(qtab[j]));
            }
            idct_add(dst, linesize, src, in_linesize, block);
        }
    }
}

/// MV30 decoder (`ff_mv30_decoder`).
pub struct Mv30Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    intra_quant: i32,
    inter_quant: i32,
    is_inter: i32,
    mode_size: i32,
    nb_mvectors: i32,
    intraq_tab: [[i16; 64]; 2],
    interq_tab: [[i16; 64]; 2],
    cbp_tab: VlcTable,
    prev_frame: Option<AVFrame>,
}

impl std::fmt::Debug for Mv30Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mv30Decoder")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

impl Default for Mv30Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            intra_quant: 0,
            inter_quant: 0,
            is_inter: 0,
            mode_size: 0,
            nb_mvectors: 0,
            intraq_tab: [[0; 64]; 2],
            interq_tab: [[0; 64]; 2],
            cbp_tab: VlcTable::init_from_lengths(CBP_VLC_BITS, &CBP_BITS, None, 0)
                .expect("static cbp VLC"),
            prev_frame: None,
        }
    }
}

impl Mv30Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_coeffs(&self, gb: &mut GetBitContext, coeffs: &mut [i16]) {
        let nb_codes = coeffs.len();
        coeffs.fill(0);

        let mut i = 0usize;
        while i < nb_codes {
            let value = self.cbp_tab.get_vlc2(gb, 1);

            if value > 0 {
                let x = gb.get_bits(value) as i32;

                let x = if x < (1 << value) / 2 {
                    (1 << (value - 1)) + (x & (((1 << value) - 1) >> 1))
                } else {
                    -(1 << (value - 1)) - (x & (((1 << value) - 1) >> 1))
                };
                coeffs[i] = x as i16;
                i += 1;
            } else {
                let flag = gb.get_bits1() as i32;
                i += (gb.get_bits(3 + flag * 3) as usize) + 1 + (flag as usize) * 8;
            }
        }
    }

    /// `decode_intra()`.
    fn decode_intra(
        &mut self,
        gb: &mut GetBitContext,
        y_plane: &mut [u8],
        u_plane: &mut [u8],
        v_plane: &mut [u8],
    ) -> Result<(), i32> {
        let mut mgb = gb.clone_ctx();
        if gb.bits_left() < self.mode_size.wrapping_mul(8) {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip_bits_long(self.mode_size.wrapping_mul(8));

        let width = self.width as usize;
        let height = self.height as usize;
        let cw = width / 2;

        let mut y = 0usize;
        while y < height {
            let mut pfill = [0i32; 3];
            let nb_codes = gb.get_bits(16) as usize;
            let mut coeffs = vec![0i16; nb_codes];
            self.decode_coeffs(gb, &mut coeffs);
            let mut gbyte = CoeffReader::new(&coeffs);

            let mut x = 0usize;
            while x < width {
                for b in 0..6usize {
                    let mode = mgb.get_bits_le(2) as i32;
                    let mut block = [0i32; 64];
                    let pi = ((b >= 4) as usize) + ((b >= 5) as usize);
                    let qtab = &self.intraq_tab[usize::from(b >= 4)];
                    match b {
                        0 => decode_intra_block(
                            mode,
                            &mut gbyte,
                            qtab,
                            &mut block,
                            &mut pfill[pi],
                            &mut y_plane[y * width + x..],
                            width,
                        ),
                        1 => decode_intra_block(
                            mode,
                            &mut gbyte,
                            qtab,
                            &mut block,
                            &mut pfill[pi],
                            &mut y_plane[y * width + x + 8..],
                            width,
                        ),
                        2 => decode_intra_block(
                            mode,
                            &mut gbyte,
                            qtab,
                            &mut block,
                            &mut pfill[pi],
                            &mut y_plane[(y + 8) * width + x..],
                            width,
                        ),
                        3 => decode_intra_block(
                            mode,
                            &mut gbyte,
                            qtab,
                            &mut block,
                            &mut pfill[pi],
                            &mut y_plane[(y + 8) * width + x + 8..],
                            width,
                        ),
                        4 => decode_intra_block(
                            mode,
                            &mut gbyte,
                            qtab,
                            &mut block,
                            &mut pfill[pi],
                            &mut u_plane[(y / 2) * cw + x / 2..],
                            cw,
                        ),
                        _ => decode_intra_block(
                            mode,
                            &mut gbyte,
                            qtab,
                            &mut block,
                            &mut pfill[pi],
                            &mut v_plane[(y / 2) * cw + x / 2..],
                            cw,
                        ),
                    }
                }
                x += 16;
            }
            y += 16;
        }
        Ok(())
    }

    /// `decode_inter()`.
    fn decode_inter(
        &mut self,
        gb: &mut GetBitContext,
        y_plane: &mut [u8],
        u_plane: &mut [u8],
        v_plane: &mut [u8],
        py_plane: &[u8],
        pu_plane: &[u8],
        pv_plane: &[u8],
    ) -> Result<(), i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        let cw = width / 2;
        let mask_size = ((height >> 4) * (width >> 4) * 2 + 7) / 8;

        let mut mask = gb.clone_ctx();
        gb.skip_bits_long((mask_size as i32).wrapping_mul(8));
        let mut mgb = gb.clone_ctx();
        gb.skip_bits_long(self.mode_size.wrapping_mul(8));

        let mut mvectors = vec![0i16; 2 * self.nb_mvectors.max(0) as usize];
        self.decode_coeffs(gb, &mut mvectors);
        let mut mv = CoeffReader::new(&mvectors);

        let mut cnt = 0i32;
        let mut flags = 0i32;

        let mut y = 0usize;
        while y < height {
            let mut pfill = [0i32; 3];
            let nb_codes = gb.get_bits(16) as usize;
            gb.skip_bits(8);
            if gb.bits_left() < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut coeffs = vec![0i16; nb_codes];
            self.decode_coeffs(gb, &mut coeffs);
            let mut gbyte = CoeffReader::new(&coeffs);

            let mut x = 0usize;
            while x < width {
                if cnt >= 4 {
                    cnt = 0;
                }
                if cnt == 0 {
                    if mask.bits_left() < 8 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    flags = mask.get_bits(8) as i32;
                }

                let mut src_off = [0usize; 6];

                if (flags >> cnt) & 1 != 0 {
                    let mv_x = sign_extend16(mv.get_ne16());
                    let mv_y = sign_extend16(mv.get_ne16());
                    let px = x as i32 + mv_x;
                    let py = y as i32 + mv_y;
                    if px < 0
                        || px > ((width + 15) & !15) as i32 - 16
                        || py < 0
                        || py > ((height + 15) & !15) as i32 - 16
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let px = px as usize;
                    let py = py as usize;
                    src_off[0] = py * width + px;
                    src_off[1] = py * width + px + 8;
                    src_off[2] = (py + 8) * width + px;
                    src_off[3] = (py + 8) * width + px + 8;
                    src_off[4] = (py / 2) * cw + px / 2;
                    src_off[5] = (py / 2) * cw + px / 2;

                    if (flags >> (cnt + 4)) & 1 != 0 {
                        for b in 0..6 {
                            match b {
                                0 => copy_block8(
                                    &mut y_plane[y * width + x..],
                                    width,
                                    &py_plane[src_off[0]..],
                                    width,
                                    8,
                                ),
                                1 => copy_block8(
                                    &mut y_plane[y * width + x + 8..],
                                    width,
                                    &py_plane[src_off[1]..],
                                    width,
                                    8,
                                ),
                                2 => copy_block8(
                                    &mut y_plane[(y + 8) * width + x..],
                                    width,
                                    &py_plane[src_off[2]..],
                                    width,
                                    8,
                                ),
                                3 => copy_block8(
                                    &mut y_plane[(y + 8) * width + x + 8..],
                                    width,
                                    &py_plane[src_off[3]..],
                                    width,
                                    8,
                                ),
                                4 => copy_block8(
                                    &mut u_plane[(y / 2) * cw + x / 2..],
                                    cw,
                                    &pu_plane[src_off[4]..],
                                    cw,
                                    8,
                                ),
                                _ => copy_block8(
                                    &mut v_plane[(y / 2) * cw + x / 2..],
                                    cw,
                                    &pv_plane[src_off[5]..],
                                    cw,
                                    8,
                                ),
                            }
                        }
                    } else {
                        for b in 0..6usize {
                            let mode = mgb.get_bits_le(2) as i32;
                            let mut block = [0i32; 64];
                            let pi = ((b >= 4) as usize) + ((b >= 5) as usize);
                            let qtab = &self.interq_tab[usize::from(b >= 4)];
                            match b {
                                0 => decode_inter_block(
                                    mode,
                                    &mut gbyte,
                                    qtab,
                                    &mut block,
                                    &mut pfill[pi],
                                    &mut y_plane[y * width + x..],
                                    width,
                                    &py_plane[src_off[0]..],
                                    width,
                                ),
                                1 => decode_inter_block(
                                    mode,
                                    &mut gbyte,
                                    qtab,
                                    &mut block,
                                    &mut pfill[pi],
                                    &mut y_plane[y * width + x + 8..],
                                    width,
                                    &py_plane[src_off[1]..],
                                    width,
                                ),
                                2 => decode_inter_block(
                                    mode,
                                    &mut gbyte,
                                    qtab,
                                    &mut block,
                                    &mut pfill[pi],
                                    &mut y_plane[(y + 8) * width + x..],
                                    width,
                                    &py_plane[src_off[2]..],
                                    width,
                                ),
                                3 => decode_inter_block(
                                    mode,
                                    &mut gbyte,
                                    qtab,
                                    &mut block,
                                    &mut pfill[pi],
                                    &mut y_plane[(y + 8) * width + x + 8..],
                                    width,
                                    &py_plane[src_off[3]..],
                                    width,
                                ),
                                4 => decode_inter_block(
                                    mode,
                                    &mut gbyte,
                                    qtab,
                                    &mut block,
                                    &mut pfill[pi],
                                    &mut u_plane[(y / 2) * cw + x / 2..],
                                    cw,
                                    &pu_plane[src_off[4]..],
                                    cw,
                                ),
                                _ => decode_inter_block(
                                    mode,
                                    &mut gbyte,
                                    qtab,
                                    &mut block,
                                    &mut pfill[pi],
                                    &mut v_plane[(y / 2) * cw + x / 2..],
                                    cw,
                                    &pv_plane[src_off[5]..],
                                    cw,
                                ),
                            }
                        }
                    }
                } else {
                    for b in 0..6usize {
                        let mode = mgb.get_bits_le(2) as i32;
                        let mut block = [0i32; 64];
                        let pi = ((b >= 4) as usize) + ((b >= 5) as usize);
                        let qtab = &self.intraq_tab[usize::from(b >= 4)];
                        match b {
                            0 => decode_intra_block(
                                mode,
                                &mut gbyte,
                                qtab,
                                &mut block,
                                &mut pfill[pi],
                                &mut y_plane[y * width + x..],
                                width,
                            ),
                            1 => decode_intra_block(
                                mode,
                                &mut gbyte,
                                qtab,
                                &mut block,
                                &mut pfill[pi],
                                &mut y_plane[y * width + x + 8..],
                                width,
                            ),
                            2 => decode_intra_block(
                                mode,
                                &mut gbyte,
                                qtab,
                                &mut block,
                                &mut pfill[pi],
                                &mut y_plane[(y + 8) * width + x..],
                                width,
                            ),
                            3 => decode_intra_block(
                                mode,
                                &mut gbyte,
                                qtab,
                                &mut block,
                                &mut pfill[pi],
                                &mut y_plane[(y + 8) * width + x + 8..],
                                width,
                            ),
                            4 => decode_intra_block(
                                mode,
                                &mut gbyte,
                                qtab,
                                &mut block,
                                &mut pfill[pi],
                                &mut u_plane[(y / 2) * cw + x / 2..],
                                cw,
                            ),
                            _ => decode_intra_block(
                                mode,
                                &mut gbyte,
                                qtab,
                                &mut block,
                                &mut pfill[pi],
                                &mut v_plane[(y / 2) * cw + x / 2..],
                                cw,
                            ),
                        }
                    }
                }

                cnt += 1;
                x += 16;
            }
            y += 16;
        }
        Ok(())
    }

    fn decode_frame(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let mut gb = GetBitContext::init_get_bits(pkt.data());

        self.intra_quant = gb.get_bits(8) as i32;
        self.inter_quant = self.intra_quant.wrapping_add(gb.get_sbits(8));
        self.is_inter = gb.get_bits_le(16) as i32;
        self.mode_size = gb.get_bits_le(16) as i32;
        if self.is_inter != 0 {
            self.nb_mvectors = gb.get_bits_le(16) as i32;
        }

        get_qtable(&mut self.intraq_tab[0], self.intra_quant, &LUMA_TAB);
        get_qtable(&mut self.intraq_tab[1], self.intra_quant, &CHROMA_TAB);

        let width = self.width as usize;
        let height = self.height as usize;
        let cw = width / 2;
        let ch = height / 2;

        let mut y_plane = vec![0u8; width * height];
        let mut u_plane = vec![0u8; cw * ch];
        let mut v_plane = vec![0u8; cw * ch];

        let key = if self.is_inter == 0 {
            self.decode_intra(&mut gb, &mut y_plane, &mut u_plane, &mut v_plane)?;
            true
        } else {
            get_qtable(&mut self.interq_tab[0], self.inter_quant, &LUMA_TAB);
            get_qtable(&mut self.interq_tab[1], self.inter_quant, &CHROMA_TAB);

            let prev = self.prev_frame.clone().ok_or(AVERROR_INVALIDDATA)?;
            let py = prev.plane(0).to_vec();
            let pu = prev.plane(1).to_vec();
            let pv = prev.plane(2).to_vec();
            self.decode_inter(
                &mut gb,
                &mut y_plane,
                &mut u_plane,
                &mut v_plane,
                &py,
                &pu,
                &pv,
            )?;
            false
        };

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV420P;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = width as i32;
        frame.linesize[1] = cw as i32;
        frame.linesize[2] = cw as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y_plane));
        frame.buf[1] = Some(AVBuffer::from_bytes(&u_plane));
        frame.buf[2] = Some(AVBuffer::from_bytes(&v_plane));
        if key {
            frame.flags |= rustmpeg_util::frame_flag::KEY;
        }
        self.prev_frame = Some(frame.clone_ref());
        Ok(frame)
    }
}

impl Decoder for Mv30Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 || par.width % 16 != 0 || par.height % 16 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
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
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let frame = self.decode_frame(pkt)?;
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
        self.prev_frame = None;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MV30
    }

    fn name(&self) -> &'static str {
        "mv30"
    }
}
