//! ProRes RAW decoder - port of `libavcodec/prores_raw.c` (release/9.1)
//! plus the 32-bit-input / 16-bit-output iDCT from `proresdsp.c` /
//! `simple_idct_template.c` and the linearization curve.
//!
//! The decoder outputs `AV_PIX_FMT_BAYER_RGGB16LE`-shaped 16-bit samples.
//!
//! Deliberate limits (documented like the neighbouring modules):
//! - Software decode only: the Vulkan / VideoToolbox hwaccel paths,
//!   frame threading and slice threading are not ported.
//! - The raw-colour-parameters frame side data has no local representation;
//!   the parsed values are kept on the decoder ([`ProResRawDecoder::color_params`])
//!   and the crop rectangle is stored on the output frame.
//! - Tile storage is bounds-checked before allocation, so absurd picture
//!   sizes from a corrupt header fail with `AVERROR_INVALIDDATA` instead of
//!   attempting a huge allocation like C's `av_fast_mallocz` would.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PRORES_RAW;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::rational::av_d2q;
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use rustmpeg_util::AVERROR_PATCHWELCOME;
use rustmpeg_util::AVRational;
use std::collections::VecDeque;

/// `AV_PIX_FMT_BAYER_RGGB16` on a little-endian host
/// (`AV_PIX_FMT_NE(BAYER_RGGB16BE, BAYER_RGGB16LE)`).
pub const AV_PIX_FMT_BAYER_RGGB16LE: i32 = 145;

/// `AVERROR(ENOMEM)` (libavutil error.h: POSIX errno negated).
const AVERROR_ENOMEM: i32 = -12;

// ---------------------------------------------------------------- codebooks

const DC_CB_MAX: usize = 12;
pub const FF_PRORES_RAW_DC_CB: [u8; DC_CB_MAX + 1] = [
    0x010, 0x021, 0x032, 0x033, 0x033, 0x033, 0x044, 0x044, 0x044, 0x044, 0x044, 0x044, 0x076,
];

const AC_CB_MAX: usize = 94;
pub const FF_PRORES_RAW_AC_CB: [i16; AC_CB_MAX + 1] = [
    0x000, 0x211, 0x111, 0x111, 0x222, 0x222, 0x222, 0x122, 0x122, 0x122, 0x233, 0x233,
    0x233, 0x233, 0x233, 0x233, 0x233, 0x233, 0x133, 0x133, 0x244, 0x244, 0x244, 0x244,
    0x244, 0x244, 0x244, 0x244, 0x244, 0x244, 0x244, 0x244, 0x244, 0x244, 0x244, 0x244,
    0x244, 0x244, 0x244, 0x244, 0x244, 0x244, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355,
    0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355,
    0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355,
    0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355,
    0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x355, 0x166,
];

const RN_CB_MAX: usize = 27;
pub const FF_PRORES_RAW_RN_CB: [i16; RN_CB_MAX + 1] = [
    0x200, 0x100, 0x000, 0x000, 0x211, 0x211, 0x111, 0x111, 0x011, 0x011, 0x021, 0x021, 0x222, 0x022,
    0x022, 0x022, 0x022, 0x022, 0x022, 0x022, 0x022, 0x022, 0x022, 0x022, 0x022, 0x032, 0x032, 0x044,
];

const LN_CB_MAX: usize = 14;
pub const FF_PRORES_RAW_LN_CB: [i16; LN_CB_MAX + 1] = [
    0x100, 0x111, 0x222, 0x222, 0x122, 0x122, 0x433, 0x433, 0x233, 0x233, 0x233, 0x233, 0x233, 0x233,
    0x033,
];

/// `ff_prores_interlaced_scan` (`proresdata.h`), also used by the regular
/// ProRes decoder (`crate::prores::INTL_SCAN`).
use crate::prores::INTL_SCAN as FF_PRORES_INTERLACED_SCAN;

// ------------------------------------------------------------- colour params

/// Parsed ProRes RAW colour metadata (the fields upstream attaches to the
/// frame as `AVRawColorParams` side data).
#[derive(Clone, Debug, PartialEq)]
pub struct ProResRawColorParams {
    pub black_level: AVRational,
    pub white_level: AVRational,
    pub wb_cct: u16,
    pub wb_red: AVRational,
    pub wb_blue: AVRational,
    pub gain: AVRational,
    pub color_matrix: [[AVRational; 3]; 3],
    pub crop_left: u8,
    pub crop_right: u8,
    pub crop_top: u8,
    pub crop_bottom: u8,
}

impl Default for ProResRawColorParams {
    fn default() -> Self {
        Self {
            black_level: AVRational::new(0, 1),
            white_level: AVRational::new(0, 1),
            wb_cct: 0,
            wb_red: AVRational::new(0, 1),
            wb_blue: AVRational::new(0, 1),
            gain: AVRational::new(0, 1),
            color_matrix: [[AVRational::new(0, 1); 3]; 3],
            crop_left: 0,
            crop_right: 0,
            crop_top: 0,
            crop_bottom: 0,
        }
    }
}

// -------------------------------------------------------------- bytestream2

/// `GetByteContext` (libavcodec/bytestream.h) over one tile: reads past the
/// end return 0 without advancing, exactly like `bytestream2_get_*`.
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn get_byteu(&mut self) -> u8 {
        match self.data.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                b
            }
            None => 0,
        }
    }

    fn get_be16(&mut self) -> u16 {
        if self.data.len() - self.pos >= 2 {
            let v = u16::from_be_bytes([self.data[self.pos], self.data[self.pos + 1]]);
            self.pos += 2;
            v
        } else {
            0
        }
    }

    fn get_be32(&mut self) -> u32 {
        if self.data.len() - self.pos >= 4 {
            let v = u32::from_be_bytes([
                self.data[self.pos],
                self.data[self.pos + 1],
                self.data[self.pos + 2],
                self.data[self.pos + 3],
            ]);
            self.pos += 4;
            v
        } else {
            0
        }
    }

    /// `bytestream2_size()`: bytes left from the current position.
    fn size(&self) -> usize {
        self.data.len() - self.pos
    }
}

// ------------------------------------------------------------------- iDCT

const W1: i32 = 22725;
const W2: i32 = 21407;
const W3: i32 = 19265;
const W4: i32 = 16384;
const W5: i32 = 12873;
const W6: i32 = 8867;
const W7: i32 = 4520;
const ROW_SHIFT: u32 = 13;
const COL_SHIFT: u32 = 15;

fn clip_int16(a: i32) -> i32 {
    a.clamp(i16::MIN as i32, i16::MAX as i32)
}

fn clip_uint16(a: i32) -> u32 {
    a.clamp(0, u16::MAX as i32) as u32
}

/// `idctRowCondDC_int32_16bit()`: 16-bit output from 32-bit coefficients.
/// The DC-only fast path is compiled out upstream for `IN_IDCT_DEPTH == 32`.
fn idct_row_cond_dc_int32_16(row: &mut [i32; 8]) {
    let mut a0 = (W4 as u32)
        .wrapping_mul(row[0] as u32)
        .wrapping_add(1 << (ROW_SHIFT - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add((W2 as u32).wrapping_mul(row[2] as u32));
    a1 = a1.wrapping_add((W6 as u32).wrapping_mul(row[2] as u32));
    a2 = a2.wrapping_sub((W6 as u32).wrapping_mul(row[2] as u32));
    a3 = a3.wrapping_sub((W2 as u32).wrapping_mul(row[2] as u32));

    let mut b0 = (W1 as u32).wrapping_mul(row[1] as u32);
    let mut b1 = (W3 as u32).wrapping_mul(row[1] as u32);
    let mut b2 = (W5 as u32).wrapping_mul(row[1] as u32);
    let mut b3 = (W7 as u32).wrapping_mul(row[1] as u32);
    b0 = b0.wrapping_add((W3 as u32).wrapping_mul(row[3] as u32));
    b1 = b1.wrapping_sub((W7 as u32).wrapping_mul(row[3] as u32));
    b2 = b2.wrapping_sub((W1 as u32).wrapping_mul(row[3] as u32));
    b3 = b3.wrapping_sub((W5 as u32).wrapping_mul(row[3] as u32));

    if (row[4] | row[5] | row[6] | row[7]) != 0 {
        a0 = a0
            .wrapping_add((W4 as u32).wrapping_mul(row[4] as u32))
            .wrapping_add((W6 as u32).wrapping_mul(row[6] as u32));
        a1 = a1
            .wrapping_sub((W4 as u32).wrapping_mul(row[4] as u32))
            .wrapping_sub((W2 as u32).wrapping_mul(row[6] as u32));
        a2 = a2
            .wrapping_sub((W4 as u32).wrapping_mul(row[4] as u32))
            .wrapping_add((W2 as u32).wrapping_mul(row[6] as u32));
        a3 = a3
            .wrapping_add((W4 as u32).wrapping_mul(row[4] as u32))
            .wrapping_sub((W6 as u32).wrapping_mul(row[6] as u32));

        b0 = b0
            .wrapping_add((W5 as u32).wrapping_mul(row[5] as u32))
            .wrapping_add((W7 as u32).wrapping_mul(row[7] as u32));
        b1 = b1
            .wrapping_sub((W1 as u32).wrapping_mul(row[5] as u32))
            .wrapping_sub((W5 as u32).wrapping_mul(row[7] as u32));
        b2 = b2
            .wrapping_add((W7 as u32).wrapping_mul(row[5] as u32))
            .wrapping_add((W3 as u32).wrapping_mul(row[7] as u32));
        b3 = b3
            .wrapping_add((W3 as u32).wrapping_mul(row[5] as u32))
            .wrapping_sub((W1 as u32).wrapping_mul(row[7] as u32));
    }

    row[0] = (a0.wrapping_add(b0) as i32) >> ROW_SHIFT;
    row[7] = (a0.wrapping_sub(b0) as i32) >> ROW_SHIFT;
    row[1] = (a1.wrapping_add(b1) as i32) >> ROW_SHIFT;
    row[6] = (a1.wrapping_sub(b1) as i32) >> ROW_SHIFT;
    row[2] = (a2.wrapping_add(b2) as i32) >> ROW_SHIFT;
    row[5] = (a2.wrapping_sub(b2) as i32) >> ROW_SHIFT;
    row[3] = (a3.wrapping_add(b3) as i32) >> ROW_SHIFT;
    row[4] = (a3.wrapping_sub(b3) as i32) >> ROW_SHIFT;
}

/// `idctSparseCol_int32_16bit()` for column `c` of a row-major 8x8 block.
fn idct_sparse_col_int32_16(block: &mut [i32; 64], c: usize) {
    let col = |r: usize| block[r * 8 + c];

    let mut a0 = (W4 as u32).wrapping_mul(col(0).wrapping_add((1 << (COL_SHIFT - 1)) / W4) as u32);
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add((W2 as u32).wrapping_mul(col(2) as u32));
    a1 = a1.wrapping_add((W6 as u32).wrapping_mul(col(2) as u32));
    a2 = a2.wrapping_sub((W6 as u32).wrapping_mul(col(2) as u32));
    a3 = a3.wrapping_sub((W2 as u32).wrapping_mul(col(2) as u32));

    let mut b0 = (W1 as u32).wrapping_mul(col(1) as u32);
    let mut b1 = (W3 as u32).wrapping_mul(col(1) as u32);
    let mut b2 = (W5 as u32).wrapping_mul(col(1) as u32);
    let mut b3 = (W7 as u32).wrapping_mul(col(1) as u32);

    b0 = b0.wrapping_add((W3 as u32).wrapping_mul(col(3) as u32));
    b1 = b1.wrapping_sub((W7 as u32).wrapping_mul(col(3) as u32));
    b2 = b2.wrapping_sub((W1 as u32).wrapping_mul(col(3) as u32));
    b3 = b3.wrapping_sub((W5 as u32).wrapping_mul(col(3) as u32));

    if col(4) != 0 {
        a0 = a0.wrapping_add((W4 as u32).wrapping_mul(col(4) as u32));
        a1 = a1.wrapping_sub((W4 as u32).wrapping_mul(col(4) as u32));
        a2 = a2.wrapping_sub((W4 as u32).wrapping_mul(col(4) as u32));
        a3 = a3.wrapping_add((W4 as u32).wrapping_mul(col(4) as u32));
    }

    if col(5) != 0 {
        b0 = b0.wrapping_add((W5 as u32).wrapping_mul(col(5) as u32));
        b1 = b1.wrapping_sub((W1 as u32).wrapping_mul(col(5) as u32));
        b2 = b2.wrapping_add((W7 as u32).wrapping_mul(col(5) as u32));
        b3 = b3.wrapping_add((W3 as u32).wrapping_mul(col(5) as u32));
    }

    if col(6) != 0 {
        a0 = a0.wrapping_add((W6 as u32).wrapping_mul(col(6) as u32));
        a1 = a1.wrapping_sub((W2 as u32).wrapping_mul(col(6) as u32));
        a2 = a2.wrapping_add((W2 as u32).wrapping_mul(col(6) as u32));
        a3 = a3.wrapping_sub((W6 as u32).wrapping_mul(col(6) as u32));
    }

    if col(7) != 0 {
        b0 = b0.wrapping_add((W7 as u32).wrapping_mul(col(7) as u32));
        b1 = b1.wrapping_sub((W5 as u32).wrapping_mul(col(7) as u32));
        b2 = b2.wrapping_add((W3 as u32).wrapping_mul(col(7) as u32));
        b3 = b3.wrapping_sub((W1 as u32).wrapping_mul(col(7) as u32));
    }

    block[c] = (a0.wrapping_add(b0) as i32) >> COL_SHIFT;
    block[8 + c] = (a1.wrapping_add(b1) as i32) >> COL_SHIFT;
    block[16 + c] = (a2.wrapping_add(b2) as i32) >> COL_SHIFT;
    block[24 + c] = (a3.wrapping_add(b3) as i32) >> COL_SHIFT;
    block[32 + c] = (a3.wrapping_sub(b3) as i32) >> COL_SHIFT;
    block[40 + c] = (a2.wrapping_sub(b2) as i32) >> COL_SHIFT;
    block[48 + c] = (a1.wrapping_sub(b1) as i32) >> COL_SHIFT;
    block[56 + c] = (a0.wrapping_sub(b0) as i32) >> COL_SHIFT;
}

/// `put_pixel_bayer_lin_curve_12()`: apply the 8-point linearization curve.
fn put_pixel_bayer_lin_curve_12(
    dst: &mut [u16],
    stride: usize,
    input: &[i32; 64],
    lin_curve: &[u16; 8],
) {
    for y in 0..8 {
        for x in 0..8 {
            let u = clip_uint16(input[(y << 3) + x].wrapping_add(32768));
            let seg = (u >> 13) as usize;
            let frac = u & 0x1FFF;
            let cp0 = u32::from(lin_curve[seg]);
            let cp1 = if seg < 7 { u32::from(lin_curve[seg + 1]) } else { 0 };
            let o = cp0
                .wrapping_mul(8192)
                .wrapping_add((cp1.wrapping_sub(cp0) & 0xFFFF).wrapping_mul(frac))
                .wrapping_add(4096)
                >> 13;
            dst[y * stride * 2 + x * 2] = o.min(0xFFFF) as u16;
        }
    }
}

/// `prores_idct_put_bayer_12_c()`: dequantize, iDCT, then the linear curve.
fn idct_put_bayer_12(
    dst: &mut [u16],
    stride: usize,
    block: &mut [i32; 64],
    qmat: &[i16; 64],
    lin_curve: &[u16; 8],
) {
    // prores_idct_bayer_16()
    for i in 0..64 {
        let prod = (block[i] as u32).wrapping_mul(qmat[i] as i32 as u32);
        block[i] = clip_int16(prod as i32);
    }
    for r in 0..8 {
        let mut row = [0i32; 8];
        row.copy_from_slice(&block[r * 8..r * 8 + 8]);
        idct_row_cond_dc_int32_16(&mut row);
        block[r * 8..r * 8 + 8].copy_from_slice(&row);
    }
    for c in 0..8 {
        idct_sparse_col_int32_16(block, c);
    }
    put_pixel_bayer_lin_curve_12(dst, stride, block, lin_curve);
}

// ---------------------------------------------------------------- decoder

struct Tile {
    data: Vec<u8>,
    x: usize,
    y: usize,
    log2_nb_blocks: i32,
}

/// `ProResRAWContext` + the decode entry points of `prores_raw.c`.
pub struct ProResRawDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    codec_tag: u32,

    pub width: i32,
    pub height: i32,
    pub version: i32,
    /// `s->qmat` (64 bytes, default all 1).
    pub qmat: [u8; 64],
    /// 8-point combined linearization curve.
    pub lin_curve: [u16; 8],
    /// Last parsed colour metadata.
    pub color_params: ProResRawColorParams,
    tiles: Vec<Tile>,
}

impl Default for ProResRawDecoder {
    fn default() -> Self {
        Self::new()
    }
}

const DEFAULT_LIN_CURVE: [u16; 8] = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768];

impl ProResRawDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            codec_tag: 0,
            width: 0,
            height: 0,
            version: 0,
            qmat: [1; 64],
            lin_curve: DEFAULT_LIN_CURVE,
            color_params: ProResRawColorParams::default(),
            tiles: Vec::new(),
        }
    }

    /// Decodes one `prrf` packet (the payload `decode_frame` receives).
    pub fn decode_packet(&mut self, pkt: &[u8]) -> Result<AVFrame, i32> {
        match self.codec_tag {
            0 => {}
            t if t == mktag(b'a', b'p', b'r', b'n') as u32 => {}
            t if t == mktag(b'a', b'p', b'r', b'h') as u32 => {}
            _ => return Err(AVERROR_PATCHWELCOME),
        }

        let pkt_size = pkt.len();
        let mut rd = ByteReader::new(pkt);

        if rd.get_be32() != pkt_size as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if rd.get_be32() != u32::from_be_bytes(*b"prrf") {
            return Err(AVERROR_INVALIDDATA);
        }
        let header_len = rd.get_be16() as usize;
        if header_len < 62 || rd.size() < header_len - 2 {
            return Err(AVERROR_INVALIDDATA);
        }

        let hdr_start = rd.pos;
        let mut hdr = ByteReader::new(&pkt[hdr_start..hdr_start + (header_len - 2)]);
        rd.pos += header_len - 2;

        let _reserved = hdr.get_byteu();
        self.version = i32::from(hdr.get_byteu());
        if self.version > 1 {
            return Err(AVERROR_PATCHWELCOME);
        }
        // vendor fourcc
        let _vendor = [hdr.get_byteu(), hdr.get_byteu(), hdr.get_byteu(), hdr.get_byteu()];

        // Width and height must always be even.
        let w = i32::from(hdr.get_be16());
        let h = i32::from(hdr.get_be16());
        if (w & 1) != 0 || (h & 1) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = w;
        self.height = h;

        let crop_l = hdr.get_byteu();
        let crop_r = hdr.get_byteu();
        let crop_t = hdr.get_byteu();
        let crop_b = hdr.get_byteu();

        let bayer_pattern = hdr.get_be16() & 0x3;
        if bayer_pattern != 0 {
            return Err(AVERROR_PATCHWELCOME);
        }

        // senselValueRange: black_level is hardcoded to 0x100.
        let black_level: u16 = 0x100;
        let white_level: u16 = hdr.get_be16().wrapping_add(0x100);

        let wb_red = f32::from_bits(u32::from_be_bytes([
            hdr.get_byteu(),
            hdr.get_byteu(),
            hdr.get_byteu(),
            hdr.get_byteu(),
        ]));
        let wb_blue = f32::from_bits(u32::from_be_bytes([
            hdr.get_byteu(),
            hdr.get_byteu(),
            hdr.get_byteu(),
            hdr.get_byteu(),
        ]));
        let mut color_matrix = [[0f32; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                color_matrix[r][c] = f32::from_bits(u32::from_be_bytes([
                    hdr.get_byteu(),
                    hdr.get_byteu(),
                    hdr.get_byteu(),
                    hdr.get_byteu(),
                ]));
            }
        }
        let gain = f32::from_bits(u32::from_be_bytes([
            hdr.get_byteu(),
            hdr.get_byteu(),
            hdr.get_byteu(),
            hdr.get_byteu(),
        ]));
        let wb_cct = hdr.get_be16();

        let flags = hdr.get_be16();
        let align = i32::from((flags >> 1) & 0x7);
        if align > 4 {
            return Err(AVERROR_INVALIDDATA);
        }

        // Quantization matrix.
        let mut qmat = [1u8; 64];
        if (flags & 1) != 0 {
            let n = hdr.size().min(64);
            qmat[..n].copy_from_slice(&hdr.data[hdr.pos..hdr.pos + n]);
            hdr.pos += n;
        }

        if ((flags >> 4) & 1) != 0 {
            for i in 0..8 {
                self.lin_curve[i] = hdr.get_be16();
            }
        } else {
            self.lin_curve = DEFAULT_LIN_CURVE;
        }
        self.qmat = qmat;

        self.color_params = ProResRawColorParams {
            black_level: AVRational::new(i32::from(black_level), 65535),
            white_level: AVRational::new(i32::from(white_level), 65535),
            wb_cct,
            wb_red: av_d2q(f64::from(wb_red), i32::MAX),
            wb_blue: av_d2q(f64::from(wb_blue), i32::MAX),
            gain: av_d2q(f64::from(gain), i32::MAX),
            color_matrix: color_matrix.map(|row| row.map(|v| av_d2q(f64::from(v), i32::MAX))),
            crop_left: crop_l,
            crop_right: crop_r,
            crop_top: crop_t,
            crop_bottom: crop_b,
        };

        let tw16 = (w as usize + 15) >> 4;
        let nb_tw = (tw16 >> align) + (tw16 & ((1usize << align) - 1)).count_ones() as usize;
        let nb_th = (h as usize + 15) >> 4;
        let nb_tiles = nb_tw.checked_mul(nb_th).ok_or(AVERROR_INVALIDDATA)?;

        // Bounds check before allocating (see module docs).
        if rd.size() < nb_tiles.checked_mul(2).ok_or(AVERROR_INVALIDDATA)? {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut offset = rd.pos + nb_tiles * 2;
        self.tiles.clear();
        if self.tiles.try_reserve_exact(nb_tiles).is_err() {
            return Err(AVERROR_ENOMEM);
        }

        let th = 16usize;
        let mut n = 0usize;
        for ty in 0..nb_th {
            let mut tx = 0usize;
            let mut rem = tw16;
            let mut e = align;
            while rem > 0 {
                let unit = 1usize << e;
                while unit <= rem {
                    let size = rd.get_be16() as usize;

                    if offset >= pkt_size {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if size >= pkt_size {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if offset > pkt_size - size {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    self.tiles.push(Tile {
                        data: pkt[offset..offset + size].to_vec(),
                        x: tx * 16,
                        y: ty * th,
                        log2_nb_blocks: e,
                    });
                    offset += size;
                    n += 1;

                    tx += unit;
                    rem -= unit;
                }
                if e == 0 {
                    // `e` is decremented once per pass in C; the loop stops
                    // when rem is 0, so a negative `e` is never used.
                    break;
                }
                e -= 1;
            }
        }
        debug_assert_eq!(n, nb_tiles);

        // Frame buffer: coded size is FFALIGN(w, 16) x FFALIGN(h, 16).
        let w16 = (w as usize + 15) & !15;
        let h16 = (h as usize + 15) & !15;
        let stride = w16;
        let mut buf: Vec<u16> = Vec::new();
        if buf.try_reserve_exact(stride * h16).is_err() {
            return Err(AVERROR_ENOMEM);
        }
        buf.resize(stride * h16, 0);

        let lin_curve = self.lin_curve;
        for tile in &self.tiles {
            self.decode_tile(tile, &mut buf, stride, &lin_curve)?;
        }

        let mut frame = AVFrame::new();
        frame.width = w;
        frame.height = h;
        frame.format = AV_PIX_FMT_BAYER_RGGB16LE;
        frame.linesize[0] = (stride * 2) as i32;
        frame.crop_left = crop_l as usize;
        frame.crop_right = crop_r as usize;
        frame.crop_top = crop_t as usize;
        frame.crop_bottom = crop_b as usize;
        frame.color_trc = rustmpeg_codec_core::codec_par::color::TRC_LINEAR;
        frame.color_primaries = rustmpeg_codec_core::codec_par::color::PRIM_UNSPECIFIED;
        frame.colorspace = rustmpeg_codec_core::codec_par::color::SPC_UNSPECIFIED;
        let mut bytes = Vec::with_capacity(buf.len() * 2);
        for v in &buf {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        Ok(frame)
    }

    fn decode_tile(
        &self,
        tile: &Tile,
        buf: &mut [u16],
        stride: usize,
        lin_curve: &[u16; 8],
    ) -> Result<(), i32> {
        if tile.x >= self.width as usize {
            return Ok(());
        }
        let mut gb = ByteReader::new(&tile.data);

        // Tile header.
        let header_len = usize::from(gb.get_byteu() >> 3);
        let scale = i16::from(gb.get_byteu());

        let size0 = gb.get_be16() as usize;
        let size1 = gb.get_be16() as usize;
        let size2 = gb.get_be16() as usize;
        let rest = gb.size() as i64;
        let size3 = rest - size0 as i64 - size1 as i64 - size2 as i64 - header_len as i64;
        if size3 < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let size3 = size3 as usize;

        let mut qmat = [0i16; 64];
        for i in 0..64 {
            qmat[i] = (i32::from(self.qmat[i]) * i32::from(scale)) as i16;
        }

        if header_len > tile.data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let comp_start = &tile.data[header_len..];
        let mut off = 0usize;
        for (component, size) in [(2u8, size0), (1u8, size1), (3u8, size2), (0u8, size3)] {
            if off + size > comp_start.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let data = &comp_start[off..off + size];
            self.decode_comp(tile, buf, stride, data, component, &qmat, lin_curve)?;
            off += size;
        }
        Ok(())
    }

    fn decode_comp(
        &self,
        tile: &Tile,
        buf: &mut [u16],
        stride: usize,
        data: &[u8],
        component: u8,
        qmat: &[i16; 64],
        lin_curve: &[u16; 8],
    ) -> Result<(), i32> {
        let log2_nb_blocks = tile.log2_nb_blocks;
        let nb_blocks = 1usize << log2_nb_blocks;
        let block_mask = nb_blocks - 1;
        let nb_codes = 64 * nb_blocks;

        let mut block = [0i32; 64 * 16];

        let mut sign: i32 = 0;
        let mut dc_add: i32;
        let mut dc_codebook: i16;

        let mut ac_codebook: i16 = 49;
        let mut rn_codebook: i16 = 0;
        let mut ln_codebook: i16 = 66;

        let scan = &FF_PRORES_INTERLACED_SCAN;
        let mut gb = GetBitContext::init_get_bits(data);

        let base = tile.y * stride
            + tile.x
            + if component > 1 { stride } else { 0 }
            + (component & 1) as usize;

        // Special handling for the first block.
        let mut dc = get_value(&mut gb, 700);
        if dc < 0 {
            self.idct_blocks(buf, stride, base, &mut block, nb_blocks, qmat, lin_curve);
            return Ok(());
        }
        let mut prev_dc = (dc >> 1) ^ -(dc & 1);
        block[0] = prev_dc;

        for n in 1..nb_blocks {
            if (n & 15) == 1 {
                dc_codebook = 100;
            } else {
                dc_codebook = i16::from(FF_PRORES_RAW_DC_CB[(todc_codebook(dc) as usize).min(DC_CB_MAX)]);
            }
            dc = get_value(&mut gb, dc_codebook);
            if dc < 0 {
                self.idct_blocks(buf, stride, base, &mut block, nb_blocks, qmat, lin_curve);
                return Ok(());
            }
            sign ^= dc & 1;
            dc_add = (-sign ^ todc_codebook(dc)) + sign;
            sign = i32::from(dc_add < 0);
            prev_dc = prev_dc.wrapping_add(dc_add);
            block[n * 64] = prev_dc;
        }

        let mut n = nb_blocks;
        while n < nb_codes {
            let ln = get_value(&mut gb, ln_codebook);
            if ln < 0 {
                break;
            }
            for _ in 0..ln {
                let ac = get_value(&mut gb, ac_codebook);
                if ac < 0 {
                    n = nb_codes;
                    break;
                }
                ac_codebook = FF_PRORES_RAW_AC_CB[(ac as usize).min(AC_CB_MAX)];
                sign = -(gb.get_bits1() as i32);
                let idx = scan[n >> log2_nb_blocks] as usize + ((n & block_mask) << 6);
                block[idx] = ((ac + 1) ^ sign) - sign;
                n += 1;
                if n == nb_codes {
                    break;
                }
            }
            if n >= nb_codes {
                break;
            }
            let rn = get_value(&mut gb, rn_codebook);
            if rn < 0 {
                break;
            }
            rn_codebook = FF_PRORES_RAW_RN_CB[(rn as usize).min(RN_CB_MAX)];
            n += rn as usize + 1;
            if n >= nb_codes {
                break;
            }
            let ac = get_value(&mut gb, ac_codebook);
            if ac < 0 {
                break;
            }
            ac_codebook = FF_PRORES_RAW_AC_CB[(ac as usize).min(AC_CB_MAX)];
            ln_codebook = FF_PRORES_RAW_LN_CB[(ac as usize).min(LN_CB_MAX)];
            sign = -(gb.get_bits1() as i32);
            let idx = scan[n >> log2_nb_blocks] as usize + ((n & block_mask) << 6);
            block[idx] = ((ac + 1) ^ sign) - sign;
            n += 1;
        }

        self.idct_blocks(buf, stride, base, &mut block, nb_blocks, qmat, lin_curve);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn idct_blocks(
        &self,
        buf: &mut [u16],
        stride: usize,
        base: usize,
        block: &mut [i32; 64 * 16],
        nb_blocks: usize,
        qmat: &[i16; 64],
        lin_curve: &[u16; 8],
    ) {
        for n in 0..nb_blocks {
            let mut blk = [0i32; 64];
            blk.copy_from_slice(&block[n * 64..n * 64 + 64]);
            let off = base + n * 16;
            idct_put_bayer_12(&mut buf[off..], stride, &mut blk, qmat, lin_curve);
        }
    }
}

fn todc_codebook(x: i32) -> i32 {
    (x + 1) >> 1
}

/// `get_value()`: decode one code word from the next 32 bits
/// (zero-filled past the end). A negative return means "all zero window",
/// which is where the reference decoder stops decoding a component.
fn get_value(gb: &mut GetBitContext, codebook: i16) -> i32 {
    let switch_bits = i32::from(codebook >> 8);
    let rice_order = i32::from(codebook & 0xf);
    let exp_order = i32::from((codebook >> 4) & 0xf);
    let left = gb.bits_left();
    let mut b = gb.show_bits_long(32);
    if left < 32 {
        // The reader has read past the end of the data; mask that off.
        if left <= 0 {
            return -1;
        }
        b &= 0xFFFF_FFFFu32 << (32 - left);
    }
    if b == 0 {
        return -1;
    }
    let q = b.leading_zeros() as i32;

    if (b & 0x8000_0000) != 0 {
        gb.skip_bits_long(1 + rice_order);
        return ((b & 0x7FFF_FFFF) >> (31 - rice_order)) as i32;
    }

    if q <= switch_bits {
        gb.skip_bits_long(1 + rice_order + q);
        return (q << rice_order).wrapping_add((((b << (q + 1)) >> 1) >> (31 - rice_order)) as i32);
    }

    // No valid code is longer than the window.
    let bits = exp_order + (q << 1) - switch_bits;
    if bits > 32 {
        return -1;
    }
    gb.skip_bits_long(bits);
    ((b >> (32 - bits)) as i32)
        .wrapping_add((switch_bits + 1) << rice_order)
        .wrapping_sub(1 << exp_order)
}

impl Decoder for ProResRawDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.codec_tag = par.codec_tag;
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
                let f = self.decode_packet(pkt.data())?;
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
        AV_CODEC_ID_PRORES_RAW
    }

    fn name(&self) -> &'static str {
        "prores_raw"
    }
}
