//! Electronic Arts TQI video decoder - literal port of
//! `libavcodec/eatqi.c` (release/9.1), including the EA IDCT from
//! `libavcodec/eaidct.c` and the MPEG-1 intra block decoder it shares with
//! `libavcodec/mpeg12.c`.
//!
//! YUV420P output. Every packet carries its own `w`/`h` and quantiser; the
//! payload is a byte-swapped bitstream of 8x8 DCT blocks (4 luma, 2 chroma
//! per macroblock), dequantised with the MPEG-1 default intra matrix scaled
//! by `ff_inv_aanscales` and reconstructed with the EA IDCT.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TQI;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

use crate::mpeg12_tables::{
    MPEG1_INTRA_MATRIX, MPEG1_RL_CODEBITS, MPEG1_RL_EOB, MPEG1_RL_ESC, MPEG12_DC_CHR_BITS,
    MPEG12_DC_CHR_CODE, MPEG12_DC_LUM_BITS, MPEG12_DC_LUM_CODE, MPEG12_LEVEL, MPEG12_RUN,
    ZIGZAG_DIRECT,
};

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `ff_inv_aanscales` (libavcodec/aandcttab.c).
const INV_AANSCALES: [u16; 64] = [
    4096, 2953, 3135, 3483, 4096, 5213, 7568, 14846, 2953, 2129, 2260, 2511, 2953, 3759, 5457,
    10703, 3135, 2260, 2399, 2666, 3135, 3990, 5793, 11363, 3483, 2511, 2666, 2962, 3483, 4433,
    6436, 12625, 4096, 2953, 3135, 3483, 4096, 5213, 7568, 14846, 5213, 3759, 3990, 4433, 5213,
    6635, 9633, 18895, 7568, 5457, 5793, 6436, 7568, 9633, 13985, 27432, 14846, 10703, 11363,
    12625, 14846, 18895, 27432, 53809,
];

/// `av_clip_uint8`.
#[inline]
fn clip_uint8(a: i32) -> u8 {
    if (a as u32) < 256 {
        a as u8
    } else if a < 0 {
        0
    } else {
        255
    }
}

/// `IDCT_TRANSFORM` for one 8-point vector (EA constants:
/// `ASQRT=181`, `A4=669`, `A2=277`, `A5=196`).
fn idct_8(src: &[i16; 8]) -> [i32; 8] {
    let s = |i: usize| src[i] as i32;
    let a1 = s(1) + s(7);
    let a7 = s(1) - s(7);
    let a5 = s(5) + s(3);
    let a3 = s(5) - s(3);
    let a2 = s(2) + s(6);
    let a6 = (181i32.wrapping_mul(s(2) - s(6))) >> 8;
    let a0 = s(0) + s(4);
    let a4 = s(0) - s(4);
    let t = (473i32
        .wrapping_mul(a7)
        .wrapping_sub(196i32.wrapping_mul(a3)))
        >> 9;
    let b0 = t + a1 + a5;
    let b1 = t + ((181i32.wrapping_mul(a1 - a5)) >> 8);
    let b2 = ((473i32
        .wrapping_mul(a3)
        .wrapping_add(196i32.wrapping_mul(a7)))
        >> 9)
        + ((181i32.wrapping_mul(a1 - a5)) >> 8);
    let b3 = (473i32
        .wrapping_mul(a3)
        .wrapping_add(196i32.wrapping_mul(a7)))
        >> 9;
    [
        a0 + a2 + a6 + b0,
        a4 + a6 + b1,
        a4 - a6 + b2,
        a0 - a2 - a6 + b3,
        a0 - a2 - a6 - b3,
        a4 - a6 - b2,
        a4 + a6 - b1,
        a0 + a2 + a6 - b0,
    ]
}

/// `ea_idct_col`: one column of the 8x8 block (stride 8).
fn ea_idct_col(temp: &mut [i16; 64], i: usize, block: &[i16; 64]) {
    let mut col = [0i16; 8];
    for k in 0..8 {
        col[k] = block[i + k * 8];
    }
    if col[1] | col[2] | col[3] | col[4] | col[5] | col[6] | col[7] == 0 {
        for k in 0..8 {
            temp[i + k * 8] = col[0];
        }
    } else {
        let out = idct_8(&col);
        for k in 0..8 {
            temp[i + k * 8] = out[k] as i16;
        }
    }
}

/// `ff_ea_idct_put_c`.
fn ea_idct_put(dst: &mut [u8], stride: usize, block: &mut [i16; 64]) {
    block[0] = block[0].wrapping_add(4);
    let mut temp = [0i16; 64];
    for i in 0..8 {
        ea_idct_col(&mut temp, i, block);
    }
    for i in 0..8 {
        let mut row = [0i16; 8];
        row.copy_from_slice(&temp[8 * i..8 * i + 8]);
        let out = idct_8(&row);
        for j in 0..8 {
            if let Some(p) = dst.get_mut(i * stride + j) {
                *p = clip_uint8(out[j] >> 4);
            }
        }
    }
}

// ============================================================================
// MPEG-1 VLC tables (the subset of mpeg12data used by intra blocks).
// Decoded by prefix match, exactly what get_vlc2 returns for a prefix code.
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct VlcEntry {
    code: u16,
    len: u8,
    sym: i16,
}

fn build_vlc(codes: &[u16], lens: &[u8], syms: &[i16]) -> Vec<VlcEntry> {
    codes
        .iter()
        .zip(lens)
        .zip(syms)
        .map(|((&code, &len), &sym)| VlcEntry { code, len, sym })
        .collect()
}

fn get_vlc(gb: &mut GetBitContext, tab: &[VlcEntry]) -> i32 {
    let maxlen = tab.iter().map(|e| e.len).max().unwrap_or(0) as u32;
    if maxlen == 0 {
        return -1;
    }
    let bits = gb.show_bits(maxlen as i32);
    for len in 1..=maxlen {
        let prefix = bits >> (maxlen - len);
        for e in tab {
            if e.len as u32 == len && e.code as u32 == prefix {
                gb.skip_bits(len as i32);
                return e.sym as i32;
            }
        }
    }
    -1
}

#[derive(Debug)]
struct Tables {
    dc_lum: Vec<VlcEntry>,
    dc_chroma: Vec<VlcEntry>,
    rl_mpeg1: Vec<VlcEntry>,
}

impl Tables {
    fn new() -> Self {
        let mut rl_codes = [0u16; 113];
        let mut rl_lens = [0u8; 113];
        for i in 0..111 {
            rl_codes[i] = MPEG1_RL_CODEBITS[2 * i];
            rl_lens[i] = MPEG1_RL_CODEBITS[2 * i + 1] as u8;
        }
        rl_codes[111] = MPEG1_RL_ESC.0;
        rl_lens[111] = MPEG1_RL_ESC.1;
        rl_codes[112] = MPEG1_RL_EOB.0;
        rl_lens[112] = MPEG1_RL_EOB.1;
        let mut rl_syms = [0i16; 113];
        for (i, s) in rl_syms.iter_mut().enumerate() {
            *s = i as i16;
        }
        let dc_syms = [0i16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        Self {
            dc_lum: build_vlc(&MPEG12_DC_LUM_CODE, &MPEG12_DC_LUM_BITS, &dc_syms),
            dc_chroma: build_vlc(&MPEG12_DC_CHR_CODE, &MPEG12_DC_CHR_BITS, &dc_syms),
            rl_mpeg1: build_vlc(&rl_codes, &rl_lens, &rl_syms),
        }
    }
}

/// `GET_RL_VLC` result: (level, run) where the invalid code is
/// (MAX_LEVEL, 65), escape is (0, 65) and EOB is (127, 0).
fn get_rl(gb: &mut GetBitContext, tab: &[VlcEntry]) -> (i32, i32) {
    let sym = get_vlc(gb, tab);
    match sym {
        0..=110 => (
            MPEG12_LEVEL[sym as usize] as i32,
            MPEG12_RUN[sym as usize] as i32 + 1,
        ),
        111 => (0, 65),
        112 => (127, 0),
        _ => (64, 65), // MAX_LEVEL
    }
}

fn decode_dc(gb: &mut GetBitContext, t: &Tables, component: usize) -> i32 {
    let code = if component == 0 {
        get_vlc(gb, &t.dc_lum)
    } else {
        get_vlc(gb, &t.dc_chroma)
    };
    if code == 0 {
        0
    } else if code > 0 {
        gb.get_xbits(code)
    } else {
        0
    }
}

/// `mpeg1_decode_block_intra` from mpeg12.c.
fn mpeg1_decode_block_intra(
    gb: &mut GetBitContext,
    t: &Tables,
    quant_matrix: &[u16; 64],
    scantable: &[u8; 64],
    last_dc: &mut [i32; 3],
    block: &mut [i16; 64],
    index: usize,
    qscale: i32,
) -> i32 {
    let component = if index <= 3 { 0 } else { index - 4 + 1 };
    let diff = decode_dc(gb, t, component);
    let dc = last_dc[component].wrapping_add(diff);
    last_dc[component] = dc;
    block[0] = dc.wrapping_mul(i32::from(quant_matrix[0])) as i16;

    let mut i = 0usize;
    if gb.show_bits(2) != 0b10 {
        loop {
            let (level, run) = get_rl(gb, &t.rl_mpeg1);
            let mut level = level;
            let j;
            if level != 0 {
                i += run as usize;
                if i > 63 {
                    break;
                }
                j = scantable[i] as usize;
                level = level
                    .wrapping_mul(qscale)
                    .wrapping_mul(i32::from(quant_matrix[j]))
                    >> 4;
                level = level.wrapping_sub(1) | 1;
                let s = show_sbits(gb, 1);
                level = (level ^ s).wrapping_sub(s);
                gb.skip_bits(1);
            } else {
                // escape
                let run = gb.get_bits(6) as usize + 1;
                level = gb.get_sbits(8);
                if level == -128 {
                    level = gb.get_bits(8) as i32 - 256;
                } else if level == 0 {
                    level = gb.get_bits(8) as i32;
                }
                i += run;
                if i > 63 {
                    break;
                }
                j = scantable[i] as usize;
                if level < 0 {
                    level = level.wrapping_neg();
                    level = level
                        .wrapping_mul(qscale)
                        .wrapping_mul(i32::from(quant_matrix[j]))
                        >> 4;
                    level = level.wrapping_sub(1) | 1;
                    level = level.wrapping_neg();
                } else {
                    level = level
                        .wrapping_mul(qscale)
                        .wrapping_mul(i32::from(quant_matrix[j]))
                        >> 4;
                    level = level.wrapping_sub(1) | 1;
                }
            }
            block[j] = level as i16;
            if gb.show_bits(2) == 0b10 {
                break;
            }
        }
    }
    gb.skip_bits(2); // LAST_SKIP_BITS
    if i > 63 {
        return AVERROR_INVALIDDATA;
    }
    0
}

/// `SHOW_SBITS`.
fn show_sbits(gb: &GetBitContext, n: i32) -> i32 {
    if n == 0 {
        return 0;
    }
    let v = gb.show_bits(n) as i32;
    let shift = 32 - n;
    (v << shift) >> shift
}

/// `tqi_calculate_qtable`.
fn calculate_qtable(quant: i32) -> [u16; 64] {
    let mut intra_matrix = [0u16; 64];
    let qscale = i64::from(215 - 2 * quant) * 5;
    intra_matrix[0] =
        ((i64::from(INV_AANSCALES[0]) * i64::from(MPEG1_INTRA_MATRIX[0])) >> 11) as u16;
    for i in 1..64 {
        intra_matrix[i] =
            ((i64::from(INV_AANSCALES[i]) * i64::from(MPEG1_INTRA_MATRIX[i]) * qscale + 32) >> 14)
                as u16;
    }
    intra_matrix
}

/// Align a plane width like `av_frame_get_buffer` (32-byte alignment).
fn align32(v: usize) -> usize {
    (v + 31) & !31
}

/// Electronic Arts TQI decoder.
#[derive(Debug)]
pub struct EatqiDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    tables: Tables,
}

impl Default for EatqiDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            tables: Tables::new(),
        }
    }
}

impl EatqiDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() < 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = i32::from(u16::from_le_bytes([data[0], data[1]]));
        let h = i32::from(u16::from_le_bytes([data[2], data[3]]));
        let intra_matrix = calculate_qtable(i32::from(data[4]));
        // ff_set_dimensions + av_image_check_size.
        if w <= 0
            || h <= 0
            || (8 * i64::from(w) + 1024) >= i64::from(i32::MAX)
            || (8 * i64::from(w) + 1024) * (i64::from(h) + 128) >= i64::from(i32::MAX)
        {
            return Err(AVERROR_EINVAL);
        }
        let src = &data[8..];
        // bswap_buf: reverse every full 32-bit word; the padded tail is zero.
        let mut swapped = vec![0u8; src.len()];
        let n = src.len() / 4;
        for i in 0..n {
            swapped[4 * i] = src[4 * i + 3];
            swapped[4 * i + 1] = src[4 * i + 2];
            swapped[4 * i + 2] = src[4 * i + 1];
            swapped[4 * i + 3] = src[4 * i];
        }
        let mut gb = GetBitContext::init_get_bits(&swapped);

        let wu = w as usize;
        let hu = h as usize;
        let cw = (wu + 1) / 2;
        let ch = (hu + 1) / 2;
        let y_stride = align32(wu);
        let c_stride = align32(cw);
        let mut y = vec![0u8; y_stride * hu];
        let mut u = vec![0u8; c_stride * ch];
        let mut v = vec![0u8; c_stride * ch];
        let mut block = [[0i16; 64]; 6];
        let mut last_dc = [0i32; 3];

        'mb: for mb_y in 0..(hu + 15) / 16 {
            for mb_x in 0..(wu + 15) / 16 {
                for b in block.iter_mut() {
                    *b = [0i16; 64];
                }
                for n in 0..6 {
                    if mpeg1_decode_block_intra(
                        &mut gb,
                        &self.tables,
                        &intra_matrix,
                        &ZIGZAG_DIRECT,
                        &mut last_dc,
                        &mut block[n],
                        n,
                        1,
                    ) < 0
                    {
                        break 'mb;
                    }
                }
                let ox = mb_x * 16;
                let oy = mb_y * 16;
                let puts: [(usize, usize, usize, usize); 6] = [
                    (0, ox, oy, 0),
                    (0, ox + 8, oy, 1),
                    (0, ox, oy + 8, 2),
                    (0, ox + 8, oy + 8, 3),
                    (1, ox / 2, oy / 2, 4),
                    (2, ox / 2, oy / 2, 5),
                ];
                for (plane, px, py, bi) in puts {
                    let (dst, stride) = match plane {
                        0 => (&mut y, y_stride),
                        1 => (&mut u, c_stride),
                        _ => (&mut v, c_stride),
                    };
                    let off = py * stride + px;
                    if off >= dst.len() {
                        continue;
                    }
                    ea_idct_put(&mut dst[off..], stride, &mut block[bi]);
                }
            }
        }

        let mut frame = AVFrame::new();
        frame.width = w;
        frame.height = h;
        frame.format = AV_PIX_FMT_YUV420P;
        frame.linesize[0] = y_stride as i32;
        frame.linesize[1] = c_stride as i32;
        frame.linesize[2] = c_stride as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y));
        frame.buf[1] = Some(AVBuffer::from_bytes(&u));
        frame.buf[2] = Some(AVBuffer::from_bytes(&v));
        Ok(frame)
    }
}

impl Decoder for EatqiDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let _ = par;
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
                let frame = self.decode(pkt.data())?;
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
        AV_CODEC_ID_TQI
    }

    fn name(&self) -> &'static str {
        "eatqi"
    }
}
