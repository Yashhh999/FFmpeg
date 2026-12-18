//! Canopus HQX decoder - literal port of `libavcodec/hqx.c`, with
//! `libavcodec/hq_common.c` (CBP VLC), `libavcodec/hqxdsp.c` (IDCT),
//! `libavcodec/canopus.c` (INFO tag) and the tables of `hqxvlc.h`
//! (release/9.1).
//!
//! HQX is a 12-bit intra codec in four flavours: 4:2:2 / 4:4:4, each with or
//! without alpha (`YUV422P16`, `YUV444P16`, `YUVA422P16`, `YUVA444P16`).
//! A frame is split into 16 slices; each slice is a bitstream covering a
//! shuffled set of macroblocks. Blocks are DC-predicted and AC-coded with
//! run/level VLCs, then inverse-transformed with the custom HQX IDCT.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{get_vlc2, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HQX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

use crate::hqx_tables::*;

/// `AV_PIX_FMT_YUV422P16` (native, LE on x86).
const AV_PIX_FMT_YUV422P16: i32 = 47;
/// `AV_PIX_FMT_YUV444P16`.
const AV_PIX_FMT_YUV444P16: i32 = 49;
/// `AV_PIX_FMT_YUVA422P16`.
const AV_PIX_FMT_YUVA422P16: i32 = 95;
/// `AV_PIX_FMT_YUVA444P16`.
const AV_PIX_FMT_YUVA444P16: i32 = 97;

const HQX_HEADER_SIZE: usize = 59;
const HQX_DC_VLC_BITS: i32 = 9;

const HQX_422: u32 = 0;
const HQX_444: u32 = 1;
const HQX_422A: u32 = 2;
const HQX_444A: u32 = 3;

const ZIGZAG_DIRECT: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// `AC_IDX`.
fn ac_idx(q: u32) -> u32 {
    if q >= 128 {
        5
    } else if q >= 64 {
        4
    } else if q >= 32 {
        3
    } else if q >= 16 {
        2
    } else if q >= 8 {
        1
    } else {
        0
    }
}

/// `hqx_quants[16][4]` with the AC index packed into bits 29-31.
fn hqx_quants() -> [[u32; 4]; 16] {
    let raw: [[u32; 4]; 16] = [
        [0x1, 0x2, 0x4, 0x8],
        [0x1, 0x3, 0x6, 0xC],
        [0x2, 0x4, 0x8, 0x10],
        [0x3, 0x6, 0xC, 0x18],
        [0x4, 0x8, 0x10, 0x20],
        [0x6, 0xC, 0x18, 0x30],
        [0x8, 0x10, 0x20, 0x40],
        [0xA, 0x14, 0x28, 0x50],
        [0xC, 0x18, 0x30, 0x60],
        [0x10, 0x20, 0x40, 0x80],
        [0x18, 0x30, 0x60, 0xC0],
        [0x20, 0x40, 0x80, 0x100],
        [0x30, 0x60, 0xC0, 0x180],
        [0x40, 0x80, 0x100, 0x200],
        [0x60, 0xC0, 0x180, 0x300],
        [0x80, 0x100, 0x200, 0x400],
    ];
    let mut out = [[0u32; 4]; 16];
    for i in 0..16 {
        for j in 0..4 {
            out[i][j] = (ac_idx(raw[i][j]) << 29) | raw[i][j];
        }
    }
    out
}

const HQX_QUANT_LUMA: [u8; 64] = [
    16, 16, 16, 19, 19, 19, 42, 44, 16, 16, 19, 19, 19, 38, 43, 45, 16, 19, 19, 19, 40, 41, 45,
    48, 19, 19, 19, 40, 41, 42, 46, 49, 19, 19, 40, 41, 42, 43, 48, 101, 19, 38, 41, 42, 43, 44,
    98, 104, 42, 43, 45, 46, 48, 98, 109, 116, 44, 45, 48, 49, 101, 104, 116, 123,
];

const HQX_QUANT_CHROMA: [u8; 64] = [
    16, 16, 19, 25, 26, 26, 42, 44, 16, 19, 25, 25, 26, 38, 43, 91, 19, 25, 26, 27, 40, 41, 91,
    96, 25, 25, 27, 40, 41, 84, 93, 197, 26, 26, 40, 41, 84, 86, 191, 203, 26, 38, 41, 84, 86,
    177, 197, 209, 42, 43, 91, 93, 191, 197, 219, 232, 44, 91, 96, 197, 203, 209, 232, 246,
];

const SHUFFLE_16: [usize; 16] = [0, 5, 11, 14, 2, 7, 9, 13, 1, 4, 10, 15, 3, 6, 8, 12];

/// Zeroed allocation that reports `ENOMEM` instead of aborting.
fn alloc_zeroed_u16(len: usize) -> Result<Vec<u16>, i32> {
    let mut v: Vec<u16> = Vec::new();
    v.try_reserve_exact(len).map_err(|_| -12)?;
    v.resize(len, 0);
    Ok(v)
}

/// `av_clip_uintp2`.
fn clip_uintp2(a: i32, p: u32) -> u16 {
    let mask = ((1i64 << p) - 1) as i32;
    if a & !mask != 0 {
        if a < 0 {
            0
        } else {
            mask as u16
        }
    } else {
        a as u16
    }
}

/// `sign_extend`.
fn sign_extend(x: i32, bits: u32) -> i32 {
    let shift = 32 - bits;
    (x << shift) >> shift
}

// ------------------------------------------------------------------ IDCT

/// `idct_col` for column `i`.
fn idct_col(blk: &mut [i16; 64], quant: &[u8; 64], i: usize) {
    let s0 = i32::from(blk[i]).wrapping_mul(i32::from(quant[i]));
    let s1 = i32::from(blk[8 + i]).wrapping_mul(i32::from(quant[8 + i]));
    let s2 = i32::from(blk[16 + i]).wrapping_mul(i32::from(quant[16 + i]));
    let s3 = i32::from(blk[24 + i]).wrapping_mul(i32::from(quant[24 + i]));
    let s4 = i32::from(blk[32 + i]).wrapping_mul(i32::from(quant[32 + i]));
    let s5 = i32::from(blk[40 + i]).wrapping_mul(i32::from(quant[40 + i]));
    let s6 = i32::from(blk[48 + i]).wrapping_mul(i32::from(quant[48 + i]));
    let s7 = i32::from(blk[56 + i]).wrapping_mul(i32::from(quant[56 + i]));

    let t0 = ((s3.wrapping_mul(19266) as u32).wrapping_add(s5.wrapping_mul(12873) as u32)
        as i32)
        >> 15;
    let t1 = ((s5.wrapping_mul(19266) as u32).wrapping_sub(s3.wrapping_mul(12873) as u32)
        as i32)
        >> 15;
    let t2 = (((s7.wrapping_mul(4520) as u32).wrapping_add(s1.wrapping_mul(22725) as u32)
        as i32)
        >> 15)
        .wrapping_sub(t0);
    let t3 = (((s1.wrapping_mul(4520) as u32).wrapping_sub(s7.wrapping_mul(22725) as u32)
        as i32)
        >> 15)
        .wrapping_sub(t1);
    let t4 = t0.wrapping_mul(2).wrapping_add(t2);
    let t5 = t1.wrapping_mul(2).wrapping_add(t3);
    let t6 = t2.wrapping_sub(t3);
    let t7 = t3.wrapping_mul(2).wrapping_add(t6);
    let t8 = (t6.wrapping_mul(11585) as u32 >> 14) as i32;
    let t9 = (t7.wrapping_mul(11585) as u32 >> 14) as i32;
    let ta = (((s2.wrapping_mul(8867) as u32).wrapping_sub(s6.wrapping_mul(21407) as u32))
        as i32)
        >> 14;
    let tb = (((s6.wrapping_mul(8867) as u32).wrapping_add(s2.wrapping_mul(21407) as u32))
        as i32)
        >> 14;
    let tc = (s0 >> 1).wrapping_sub(s4 >> 1);
    let td = (s4 >> 1).wrapping_mul(2).wrapping_add(tc);
    let te = tc.wrapping_sub(ta >> 1);
    let tf = td.wrapping_sub(tb >> 1);
    let t10 = tf.wrapping_sub(t5);
    let t11 = te.wrapping_sub(t8);
    let t12 = te.wrapping_add((ta >> 1).wrapping_mul(2)).wrapping_sub(t9);
    let t13 = tf.wrapping_add((tb >> 1).wrapping_mul(2)).wrapping_sub(t4);

    blk[i] = t13.wrapping_add(t4.wrapping_mul(2)) as i16;
    blk[8 + i] = t12.wrapping_add(t9.wrapping_mul(2)) as i16;
    blk[16 + i] = t11.wrapping_add(t8.wrapping_mul(2)) as i16;
    blk[24 + i] = t10.wrapping_add(t5.wrapping_mul(2)) as i16;
    blk[32 + i] = t10 as i16;
    blk[40 + i] = t11 as i16;
    blk[48 + i] = t12 as i16;
    blk[56 + i] = t13 as i16;
}

/// `idct_row` for row `i`.
fn idct_row(blk: &mut [i16; 64], i: usize) {
    let r = |k: usize| i32::from(blk[i * 8 + k]);
    let t0 = r(3).wrapping_mul(19266).wrapping_add(r(5).wrapping_mul(12873)) >> 14;
    let t1 = r(5).wrapping_mul(19266).wrapping_sub(r(3).wrapping_mul(12873)) >> 14;
    let t2 = (r(7).wrapping_mul(4520).wrapping_add(r(1).wrapping_mul(22725)) >> 14).wrapping_sub(t0);
    let t3 = (r(1).wrapping_mul(4520).wrapping_sub(r(7).wrapping_mul(22725)) >> 14).wrapping_sub(t1);
    let t4 = t0.wrapping_mul(2).wrapping_add(t2);
    let t5 = t1.wrapping_mul(2).wrapping_add(t3);
    let t6 = t2.wrapping_sub(t3);
    let t7 = t3.wrapping_mul(2).wrapping_add(t6);
    let t8 = t6.wrapping_mul(11585) >> 14;
    let t9 = t7.wrapping_mul(11585) >> 14;
    let ta = (r(2).wrapping_mul(8867).wrapping_sub(r(6).wrapping_mul(21407))) >> 14;
    let tb = (r(6).wrapping_mul(8867).wrapping_add(r(2).wrapping_mul(21407))) >> 14;
    let tc = r(0).wrapping_sub(r(4));
    let td = r(4).wrapping_mul(2).wrapping_add(tc);
    let te = tc.wrapping_sub(ta);
    let tf = td.wrapping_sub(tb);
    let t10 = tf.wrapping_sub(t5);
    let t11 = te.wrapping_sub(t8);
    let t12 = te.wrapping_add(ta.wrapping_mul(2)).wrapping_sub(t9);
    let t13 = tf.wrapping_add(tb.wrapping_mul(2)).wrapping_sub(t4);

    blk[i * 8] = (t13.wrapping_add(t4.wrapping_mul(2)).wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 1] = (t12.wrapping_add(t9.wrapping_mul(2)).wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 2] = (t11.wrapping_add(t8.wrapping_mul(2)).wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 3] = (t10.wrapping_add(t5.wrapping_mul(2)).wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 4] = (t10.wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 5] = (t11.wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 6] = (t12.wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 7] = (t13.wrapping_add(4) >> 3) as i16;
}

/// `hqx_idct_put` - writes an 8x8 block of 12-bit samples.
fn hqx_idct_put(dst: &mut [u16], dst_off: usize, stride: usize, block: &mut [i16; 64], quant: &[u8; 64]) {
    for i in 0..8 {
        idct_col(block, quant, i);
    }
    for i in 0..8 {
        idct_row(block, i);
    }
    for i in 0..8 {
        for j in 0..8 {
            let v = clip_uintp2(i32::from(block[j + i * 8]).wrapping_add(0x800), 12) as u32;
            let out = ((v << 4) | (v >> 8)) as u16;
            let o = dst_off + i * stride + j;
            if o < dst.len() {
                dst[o] = out;
            }
        }
    }
}

// ---------------------------------------------------------------- tables

struct HqxTables {
    quants: [[u32; 4]; 16],
    dc: [VlcTable; 3],
    ac: [VlcTable; 6],
}

impl std::fmt::Debug for HqxTables {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HqxTables")
    }
}

fn build_tables() -> Result<HqxTables, i32> {
    let dc9 = VlcTable::init_sparse(HQX_DC_VLC_BITS, &DC9_VLC_LENS, &DC9_VLC_BITS.map(u32::from), None)?;
    let dc10 = VlcTable::init_sparse(HQX_DC_VLC_BITS, &DC10_VLC_LENS, &DC10_VLC_BITS.map(u32::from), None)?;
    let dc11 = VlcTable::init_sparse(HQX_DC_VLC_BITS, &DC11_VLC_LENS, &DC11_VLC_BITS.map(u32::from), None)?;

    let mut ac = Vec::new();
    let mut pos = 0usize;
    for i in 0..6 {
        let n = HQX_AC_NB_ELEMS[i] as usize;
        let lens: Vec<i8> = HQX_AC_LENS[pos..pos + n].iter().map(|&l| l as i8).collect();
        let syms: Vec<i32> = HQX_AC_RUN_LEVEL[pos..pos + n].iter().map(|&v| i32::from(v)).collect();
        ac.push(VlcTable::init_from_lengths(HQX_AC_BITS[i] as i32, &lens, Some(&syms), 0)?);
        pos += n;
    }

    Ok(HqxTables {
        quants: hqx_quants(),
        dc: [dc9, dc10, dc11],
        ac: ac.try_into().unwrap_or_else(|_| unreachable!()),
    })
}

/// `get_vlc2(gb, ff_hq_cbp_vlc, HQ_CBP_VLC_BITS, 1)`.
fn get_cbp(gb: &mut GetBitContext) -> i32 {
    let idx = gb.show_bits(5) as usize;
    gb.skip_bits(i32::from(HQ_CBP_LENS[idx]));
    i32::from(HQ_CBP_SYMS[idx])
}

// ---------------------------------------------------------------- decoder

/// Frame planes as 16-bit samples.
struct HqxPlanes {
    data: [Vec<u16>; 4],
    stride: [usize; 4],
    nplanes: usize,
}

impl HqxPlanes {
    fn put_blocks(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        ilace: usize,
        block0: &[i16; 64],
        block1: &[i16; 64],
        quant: &[u8; 64],
    ) {
        if plane >= self.nplanes {
            return;
        }
        let fields = if ilace != 0 { 2 } else { 1 };
        let stride = self.stride[plane];
        let off = y * stride + x;
        let mut b0 = *block0;
        let mut b1 = *block1;
        hqx_idct_put(&mut self.data[plane], off, stride * fields, &mut b0, quant);
        let off2 = (y + if ilace != 0 { 1 } else { 8 }) * stride + x;
        hqx_idct_put(&mut self.data[plane], off2, stride * fields, &mut b1, quant);
    }
}

/// HQX decoder.
#[derive(Debug)]
pub struct HqxDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,

    width: i32,
    height: i32,
    format: u32,
    dcb: i32,
    interlaced: bool,

    tables: Option<HqxTables>,
    sample_aspect_ratio: rustmpeg_util::AVRational,
    field_order: i32,
}

impl Default for HqxDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            format: 0,
            dcb: 0,
            interlaced: false,
            tables: None,
            sample_aspect_ratio: rustmpeg_util::AVRational::new(0, 1),
            field_order: 0,
        }
    }
}

impl HqxDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn planes_for_format(format: u32) -> (i32, usize) {
        match format {
            HQX_422 => (AV_PIX_FMT_YUV422P16, 3),
            HQX_444 => (AV_PIX_FMT_YUV444P16, 3),
            HQX_422A => (AV_PIX_FMT_YUVA422P16, 4),
            HQX_444A => (AV_PIX_FMT_YUVA444P16, 4),
            _ => (AV_PIX_FMT_YUV422P16, 3),
        }
    }

    fn decode_block(
        gb: &mut GetBitContext,
        dc_vlc: &VlcTable,
        ac: &[VlcTable],
        quants: &[u32; 4],
        dcb: i32,
        block: &mut [i16; 64],
        last_dc: &mut i32,
    ) {
        let dc = get_vlc2(dc_vlc, gb, 2);
        *last_dc = last_dc.wrapping_add(dc);

        block[0] = sign_extend(last_dc.wrapping_shl((12 - dcb) as u32), 12) as i16;

        let q = quants[gb.get_bits(2) as usize];
        let ai = (q >> 29) as usize;
        let mut pos = 0i32;
        loop {
            let sym = get_vlc2(&ac[ai], gb, 2);
            let run = sym & 0x7F;
            let lev = sym >> 7;
            pos += run;
            if pos > 63 {
                break;
            }
            block[ZIGZAG_DIRECT[pos as usize]] = lev.wrapping_mul(q as i32) as i16;
            if pos >= 63 {
                break;
            }
        }
    }
}

impl Decoder for HqxDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.tables = Some(build_tables()?);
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_HQX
    }

    fn name(&self) -> &'static str {
        "hqx"
    }
}

impl HqxDecoder {
    fn decode_packet(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut start = 0usize;
        let info_tag = u32::from_le_bytes(data[0..4].try_into().unwrap());
        if info_tag == u32::from_le_bytes(*b"INFO") {
            let mut info_offset = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
            if info_offset > i32::MAX as usize || info_offset + 8 > data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            self.parse_info_tag(&data[8..8 + info_offset]);
            info_offset += 8;
            start += info_offset;
        }

        let data_size = data.len() - start;
        let src = &data[start..];
        if data_size < HQX_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        if src[0] != b'H' || src[1] != b'Q' {
            return Err(AVERROR_INVALIDDATA);
        }
        self.interlaced = (src[2] & 0x80) == 0;
        self.format = u32::from(src[2] & 7);
        let dcb_code = i32::from(src[3] & 3);
        self.width = i32::from(u16::from_be_bytes([src[4], src[5]]));
        self.height = i32::from(u16::from_be_bytes([src[6], src[7]]));
        let mut slice_off = [0u32; 17];
        for (i, off) in slice_off.iter_mut().enumerate() {
            let o = 8 + i * 3;
            *off = (u32::from(src[o]) << 16) | (u32::from(src[o + 1]) << 8) | u32::from(src[o + 2]);
        }
        if dcb_code == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.dcb = dcb_code + 8;
        if self.width <= 0 || self.height <= 0 || self.width > 16384 || self.height > 16384 {
            return Err(AVERROR_INVALIDDATA);
        }

        let coded_w = (self.width as usize + 15) & !15;
        let coded_h = (self.height as usize + 15) & !15;

        // Minimum size check: at least 2 bits per macroblock.
        if (coded_w / 16 * (coded_h / 16)) as i64 > 4 * data.len() as i64 {
            return Err(AVERROR_INVALIDDATA);
        }

        let tables = self.tables.take().ok_or(AVERROR_INVALIDDATA)?;
        let (pix_fmt, nplanes) = Self::planes_for_format(self.format);
        let stride_y = coded_w;
        let stride_c = coded_w;
        let mut planes = HqxPlanes {
            data: [
                alloc_zeroed_u16(stride_y * coded_h)?,
                alloc_zeroed_u16(stride_c * coded_h)?,
                alloc_zeroed_u16(stride_c * coded_h)?,
                alloc_zeroed_u16(stride_y * coded_h)?,
            ],
            stride: [stride_y, stride_c, stride_c, stride_y],
            nplanes,
        };

        for slice_no in 0..16usize {
            let s0 = slice_off[slice_no] as usize;
            let s1 = slice_off[slice_no + 1] as usize;
            if s0 < HQX_HEADER_SIZE || s0 >= s1 || s1 > data_size {
                self.tables = Some(tables);
                return Err(AVERROR_INVALIDDATA);
            }
            let mut gb = GetBitContext::init_get_bits(&src[s0..s1]);
            let mut block = [[0i16; 64]; 16];
            self.decode_slice(slice_no, &mut gb, &mut block, &tables, &mut planes);
        }
        self.tables = Some(tables);

        let h = self.height as usize;
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = pix_fmt;
        for i in 0..nplanes {
            let stride = planes.stride[i];
            let mut bytes = Vec::with_capacity(stride * h * 2);
            for r in 0..h {
                for c in 0..stride {
                    bytes.extend_from_slice(&planes.data[i][r * stride + c].to_le_bytes());
                }
            }
            frame.linesize[i] = (stride * 2) as i32;
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
        }
        Ok(frame)
    }

    fn parse_info_tag(&mut self, src: &[u8]) {
        let mut gbc = GetByte::new(src);
        gbc.skip(8);
        let par_x = gbc.get_le32();
        let par_y = gbc.get_le32();
        if par_x != 0 && par_y != 0 {
            self.sample_aspect_ratio = rustmpeg_util::AVRational::new(par_x as i32, par_y as i32);
        }
        if src.len() == 0x18 {
            return;
        }
        gbc.skip(16);
        gbc.skip(8);
        let field_order = gbc.get_le32();
        self.field_order = match field_order {
            0 => 2, // TT
            1 => 3, // BB
            2 => 1, // PROGRESSIVE
            _ => self.field_order,
        };
    }

    fn decode_slice(
        &self,
        slice_no: usize,
        gb: &mut GetBitContext,
        block: &mut [[i16; 64]; 16],
        tables: &HqxTables,
        planes: &mut HqxPlanes,
    ) {
        let mb_w = (self.width as usize + 15) >> 4;
        let mb_h = (self.height as usize + 15) >> 4;
        let grp_w = (mb_w + 4) / 5;
        let grp_h = (mb_h + 4) / 5;
        let grp_h_edge = grp_w * (mb_w / grp_w);
        let grp_v_edge = grp_h * (mb_h / grp_h);
        let grp_v_rest = mb_w - grp_h_edge;
        let grp_h_rest = mb_h - grp_v_edge;
        let num_mbs = mb_w * mb_h;
        let num_tiles = (num_mbs + 479) / 480;
        let std_tile_blocks = num_mbs / (16 * num_tiles);
        let mut g_tile = slice_no * num_tiles;

        for tile_no in 0..num_tiles {
            let mut tile_blocks = std_tile_blocks;
            let mut tile_limit: i64 = -1;
            if g_tile < num_mbs - std_tile_blocks * 16 * num_tiles {
                tile_limit = (num_mbs / (16 * num_tiles)) as i64;
                tile_blocks += 1;
            }
            for i in 0..tile_blocks {
                let blk_addr = if i as i64 == tile_limit {
                    g_tile + 16 * num_tiles * i
                } else {
                    tile_no + 16 * num_tiles * i + num_tiles * SHUFFLE_16[(i + slice_no) & 0xF]
                };
                let loc_row = grp_h * (blk_addr / (grp_h * mb_w));
                let loc_addr = blk_addr % (grp_h * mb_w);
                let (mb_x, mb_y);
                if loc_row >= grp_v_edge {
                    let mut x = grp_w * (loc_addr / (grp_h_rest * grp_w));
                    let pos = loc_addr % (grp_h_rest * grp_w);
                    if x >= grp_h_edge {
                        x += pos % grp_v_rest;
                        mb_y = loc_row + (pos / grp_v_rest);
                    } else {
                        x += pos % grp_w;
                        mb_y = loc_row + (pos / grp_w);
                    }
                    mb_x = x;
                } else {
                    let mut x = grp_w * (loc_addr / (grp_h * grp_w));
                    let pos = loc_addr % (grp_h * grp_w);
                    if x >= grp_h_edge {
                        x += pos % grp_v_rest;
                        mb_y = loc_row + (pos / grp_v_rest);
                    } else {
                        x += pos % grp_w;
                        mb_y = loc_row + (pos / grp_w);
                    }
                    mb_x = x;
                }
                self.decode_mb(slice_no, gb, block, tables, planes, mb_x * 16, mb_y * 16);
            }
            g_tile += 1;
        }
    }

    fn decode_mb(
        &self,
        _slice_no: usize,
        gb: &mut GetBitContext,
        blocks: &mut [[i16; 64]; 16],
        tables: &HqxTables,
        planes: &mut HqxPlanes,
        x: usize,
        y: usize,
    ) {
        let dcb = self.dcb;
        let interlaced = self.interlaced;
        let format = self.format;
        let dc = &tables.dc[(dcb - 9) as usize];

        let nb = match format {
            HQX_422 => 8,
            HQX_444 => 12,
            HQX_422A => 12,
            _ => 16,
        };
        for b in blocks.iter_mut().take(nb) {
            *b = [0i16; 64];
        }
        if format == HQX_422A || format == HQX_444A {
            for b in blocks.iter_mut().take(nb) {
                b[0] = -0x800;
            }
        }

        let mut flag = 0usize;
        if format == HQX_422 || format == HQX_444 {
            if interlaced {
                flag = gb.get_bits1() as usize;
            }
            let quants = tables.quants[gb.get_bits(4) as usize];
            let mut last_dc = 0i32;
            for i in 0..nb {
                if format == HQX_422 {
                    if i == 0 || i == 4 || i == 6 {
                        last_dc = 0;
                    }
                } else if i % 4 == 0 {
                    last_dc = 0;
                }
                Self::decode_block(gb, dc, &tables.ac, &quants, dcb, &mut blocks[i], &mut last_dc);
            }
        } else {
            let cbp = get_cbp(gb);
            if cbp != 0 {
                if interlaced {
                    flag = gb.get_bits1() as usize;
                }
                let quants = tables.quants[gb.get_bits(4) as usize];
                let cbp = if format == HQX_422A {
                    let mut c = cbp as u32;
                    if c & 0x3 != 0 {
                        c |= 0x500;
                    }
                    if c & 0xC != 0 {
                        c |= 0xA00;
                    }
                    c
                } else {
                    let c = cbp as u32;
                    c | (c << 8)
                };
                let mut last_dc = 0i32;
                for i in 0..nb {
                    if format == HQX_422A {
                        if i == 0 || i == 4 || i == 8 || i == 10 {
                            last_dc = 0;
                        }
                    } else if i % 4 == 0 {
                        last_dc = 0;
                    }
                    if cbp & (1 << i) != 0 {
                        Self::decode_block(gb, dc, &tables.ac, &quants, dcb, &mut blocks[i], &mut last_dc);
                    }
                }
            }
        }

        match format {
            HQX_422 => {
                planes.put_blocks(0, x, y, flag, &blocks[0], &blocks[2], &HQX_QUANT_LUMA);
                planes.put_blocks(0, x + 8, y, flag, &blocks[1], &blocks[3], &HQX_QUANT_LUMA);
                planes.put_blocks(2, x >> 1, y, flag, &blocks[4], &blocks[5], &HQX_QUANT_CHROMA);
                planes.put_blocks(1, x >> 1, y, flag, &blocks[6], &blocks[7], &HQX_QUANT_CHROMA);
            }
            HQX_444 => {
                planes.put_blocks(0, x, y, flag, &blocks[0], &blocks[2], &HQX_QUANT_LUMA);
                planes.put_blocks(0, x + 8, y, flag, &blocks[1], &blocks[3], &HQX_QUANT_LUMA);
                planes.put_blocks(2, x, y, flag, &blocks[4], &blocks[6], &HQX_QUANT_CHROMA);
                planes.put_blocks(2, x + 8, y, flag, &blocks[5], &blocks[7], &HQX_QUANT_CHROMA);
                planes.put_blocks(1, x, y, flag, &blocks[8], &blocks[10], &HQX_QUANT_CHROMA);
                planes.put_blocks(1, x + 8, y, flag, &blocks[9], &blocks[11], &HQX_QUANT_CHROMA);
            }
            HQX_422A => {
                planes.put_blocks(3, x, y, flag, &blocks[0], &blocks[2], &HQX_QUANT_LUMA);
                planes.put_blocks(3, x + 8, y, flag, &blocks[1], &blocks[3], &HQX_QUANT_LUMA);
                planes.put_blocks(0, x, y, flag, &blocks[4], &blocks[6], &HQX_QUANT_LUMA);
                planes.put_blocks(0, x + 8, y, flag, &blocks[5], &blocks[7], &HQX_QUANT_LUMA);
                planes.put_blocks(2, x >> 1, y, flag, &blocks[8], &blocks[9], &HQX_QUANT_CHROMA);
                planes.put_blocks(1, x >> 1, y, flag, &blocks[10], &blocks[11], &HQX_QUANT_CHROMA);
            }
            _ => {
                planes.put_blocks(3, x, y, flag, &blocks[0], &blocks[2], &HQX_QUANT_LUMA);
                planes.put_blocks(3, x + 8, y, flag, &blocks[1], &blocks[3], &HQX_QUANT_LUMA);
                planes.put_blocks(0, x, y, flag, &blocks[4], &blocks[6], &HQX_QUANT_LUMA);
                planes.put_blocks(0, x + 8, y, flag, &blocks[5], &blocks[7], &HQX_QUANT_LUMA);
                planes.put_blocks(2, x, y, flag, &blocks[8], &blocks[10], &HQX_QUANT_CHROMA);
                planes.put_blocks(2, x + 8, y, flag, &blocks[9], &blocks[11], &HQX_QUANT_CHROMA);
                planes.put_blocks(1, x, y, flag, &blocks[12], &blocks[14], &HQX_QUANT_CHROMA);
                planes.put_blocks(1, x + 8, y, flag, &blocks[13], &blocks[15], &HQX_QUANT_CHROMA);
            }
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_bits(code: u32, len: i32) -> Vec<u8> {
        let mut out = Vec::new();
        let mut acc = 0u32;
        let mut n = 0;
        for k in (0..len).rev() {
            acc = (acc << 1) | ((code >> k) & 1);
            n += 1;
            if n == 8 {
                out.push(acc as u8);
                acc = 0;
                n = 0;
            }
        }
        if n > 0 {
            out.push((acc << (8 - n)) as u8);
        }
        out
    }

    #[test]
    fn dc_vlc_roundtrip() {
        let t = build_tables().unwrap();
        let specs: [(&VlcTable, &[u16], &[u8]); 3] = [
            (&t.dc[0], &DC9_VLC_BITS, &DC9_VLC_LENS),
            (&t.dc[1], &DC10_VLC_BITS, &DC10_VLC_LENS),
            (&t.dc[2], &DC11_VLC_BITS, &DC11_VLC_LENS),
        ];
        for (table, bits, lens) in specs {
            for i in 0..lens.len() {
                if lens[i] == 0 {
                    continue;
                }
                let bytes = pack_bits(u32::from(bits[i]), i32::from(lens[i]));
                let mut gb = GetBitContext::init_get_bits(&bytes);
                let sym = get_vlc2(table, &mut gb, 2);
                assert_eq!(sym, i as i32, "dc symbol {i} len {}", lens[i]);
            }
        }
    }

    #[test]
    fn ac_vlc_roundtrip() {
        let t = build_tables().unwrap();
        let mut pos = 0usize;
        for (k, table) in t.ac.iter().enumerate() {
            let n = HQX_AC_NB_ELEMS[k] as usize;
            for e in table.entries() {
                let bytes = pack_bits(e.code, e.len);
                let mut gb = GetBitContext::init_get_bits(&bytes);
                let sym = get_vlc2(table, &mut gb, 2);
                assert_eq!(sym, e.sym, "ac{k} symbol at {pos}");
            }
            pos += n;
        }
    }

    #[test]
    fn cbp_table_full() {
        // Every 5-bit prefix must select a valid symbol; lengths must be <= 5.
        for i in 0..32 {
            assert!(HQ_CBP_LENS[i] >= 1 && HQ_CBP_LENS[i] <= 5);
            let bytes = pack_bits(i as u32, 5);
            let mut gb = GetBitContext::init_get_bits(&bytes);
            let cbp = get_cbp(&mut gb);
            assert_eq!(cbp as u16, HQ_CBP_SYMS[i]);
        }
    }
}

// ------------------------------------------------------- bytestream helper

#[derive(Clone, Copy)]
struct GetByte<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> GetByte<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.data.len());
    }
    fn get_le32(&mut self) -> u32 {
        if self.data.len() - self.pos < 4 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
}
