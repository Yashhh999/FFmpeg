//! TAK (Tom's lossless Audio Kompressor) decoder — port of
//! libavcodec/takdec.c + tak.c (frame header) + takdsp.c.
//! Bitstream is little-endian (BITSTREAM_READER_LE).

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TAK;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `TAK_MAX_FRAME_HEADER_BYTES` (`tak.h`): (TAK_MAX_FRAME_HEADER_BITS + 7) / 8
/// with TAK_MAX_FRAME_HEADER_BITS = 80 + 182 + 31 = 293.
pub(crate) const TAK_MAX_FRAME_HEADER_BYTES: usize = 37;

const MAX_SUBFRAMES: usize = 8;
const MAX_PREDICTORS: usize = 256;
const MAX_CHANNELS: usize = 16;

fn gb_get(gb: &mut GetBitContext, n: i32) -> u32 {
    gb.get_bits_le(n)
}
fn gb_get1(gb: &mut GetBitContext) -> u32 {
    gb.get_bits_le(1)
}
fn gb_get_sbits(gb: &mut GetBitContext, n: i32) -> i32 {
    gb.get_sbits_le(n)
}
fn gb_get_long(gb: &mut GetBitContext, n: i32) -> u32 {
    // get_bits_long == get_bits for n<=32 in LE reader
    gb.get_bits_le(n)
}
fn gb_skip(gb: &mut GetBitContext, n: i32) {
    gb.skip_bits(n);
}
fn gb_unary(gb: &mut GetBitContext, max: i32) -> i32 {
    // get_unary(gb, 0, max): count one-bits until first zero
    let mut i = 0i32;
    while i < max && gb.get_bits_le(1) != 0 {
        i += 1;
    }
    i
}

const MC_DMODES: [i8; 4] = [1, 3, 4, 6];
const PREDICTOR_SIZES: [usize; 16] = [4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 0];

struct CParam {
    init: i32,
    escape: i32,
    scale: i32,
    aescape: i32,
    bias: i32,
}

const XCODE_DATA: [(i32, i32, i32, i32, i32); 50] = [
    (0x01, 0x0000001, 0x0000001, 0x0000003, 0x0000008),
    (0x02, 0x0000003, 0x0000001, 0x0000007, 0x0000006),
    (0x03, 0x0000005, 0x0000002, 0x000000E, 0x000000D),
    (0x03, 0x0000003, 0x0000003, 0x000000D, 0x0000018),
    (0x04, 0x000000B, 0x0000004, 0x000001C, 0x0000019),
    (0x04, 0x0000006, 0x0000006, 0x000001A, 0x0000030),
    (0x05, 0x0000016, 0x0000008, 0x0000038, 0x0000032),
    (0x05, 0x000000C, 0x000000C, 0x0000034, 0x0000060),
    (0x06, 0x000002C, 0x0000010, 0x0000070, 0x0000064),
    (0x06, 0x0000018, 0x0000018, 0x0000068, 0x00000C0),
    (0x07, 0x0000058, 0x0000020, 0x00000E0, 0x00000C8),
    (0x07, 0x0000030, 0x0000030, 0x00000D0, 0x0000180),
    (0x08, 0x00000B0, 0x0000040, 0x00001C0, 0x0000190),
    (0x08, 0x0000060, 0x0000060, 0x00001A0, 0x0000300),
    (0x09, 0x0000160, 0x0000080, 0x0000380, 0x0000320),
    (0x09, 0x00000C0, 0x00000C0, 0x0000340, 0x0000600),
    (0x0A, 0x00002C0, 0x0000100, 0x0000700, 0x0000640),
    (0x0A, 0x0000180, 0x0000180, 0x0000680, 0x0000C00),
    (0x0B, 0x0000580, 0x0000200, 0x0000E00, 0x0000C80),
    (0x0B, 0x0000300, 0x0000300, 0x0000D00, 0x0001800),
    (0x0C, 0x0000B00, 0x0000400, 0x0001C00, 0x0001900),
    (0x0C, 0x0000600, 0x0000600, 0x0001A00, 0x0003000),
    (0x0D, 0x0001600, 0x0000800, 0x0003800, 0x0003200),
    (0x0D, 0x0000C00, 0x0000C00, 0x0003400, 0x0006000),
    (0x0E, 0x0002C00, 0x0001000, 0x0007000, 0x0006400),
    (0x0E, 0x0001800, 0x0001800, 0x0006800, 0x000C000),
    (0x0F, 0x0005800, 0x0002000, 0x000E000, 0x000C800),
    (0x0F, 0x0003000, 0x0003000, 0x000D000, 0x0018000),
    (0x10, 0x000B000, 0x0004000, 0x001C000, 0x0019000),
    (0x10, 0x0006000, 0x0006000, 0x001A000, 0x0030000),
    (0x11, 0x0016000, 0x0008000, 0x0038000, 0x0032000),
    (0x11, 0x000C000, 0x000C000, 0x0034000, 0x0060000),
    (0x12, 0x002C000, 0x0010000, 0x0070000, 0x0064000),
    (0x12, 0x0018000, 0x0018000, 0x0068000, 0x00C0000),
    (0x13, 0x0058000, 0x0020000, 0x00E0000, 0x00C8000),
    (0x13, 0x0030000, 0x0030000, 0x00D0000, 0x0180000),
    (0x14, 0x00B0000, 0x0040000, 0x01C0000, 0x0190000),
    (0x14, 0x0060000, 0x0060000, 0x01A0000, 0x0300000),
    (0x15, 0x0160000, 0x0080000, 0x0380000, 0x0320000),
    (0x15, 0x00C0000, 0x00C0000, 0x0340000, 0x0600000),
    (0x16, 0x02C0000, 0x0100000, 0x0700000, 0x0640000),
    (0x16, 0x0180000, 0x0180000, 0x0680000, 0x0C00000),
    (0x17, 0x0580000, 0x0200000, 0x0E00000, 0x0C80000),
    (0x17, 0x0300000, 0x0300000, 0x0D00000, 0x1800000),
    (0x18, 0x0B00000, 0x0400000, 0x1C00000, 0x1900000),
    (0x18, 0x0600000, 0x0600000, 0x1A00000, 0x3000000),
    (0x19, 0x1600000, 0x0800000, 0x3800000, 0x3200000),
    (0x19, 0x0C00000, 0x0C00000, 0x3400000, 0x6000000),
    (0x1A, 0x2C00000, 0x1000000, 0x7000000, 0x6400000),
    (0x1A, 0x1800000, 0x1800000, 0x6800000, 0xC000000),
];

fn xcode(mode: i32) -> CParam {
    let t = XCODE_DATA[(mode - 1) as usize];
    CParam { init: t.0, escape: t.1, scale: t.2, aescape: t.3, bias: t.4 }
}

#[derive(Clone, Default, Debug)]
pub(crate) struct StreamInfo {
    pub(crate) flags: i32,
    pub(crate) codec: i32,
    pub(crate) data_type: i32,
    pub(crate) sample_rate: i32,
    pub(crate) channels: i32,
    pub(crate) bps: i32,
    pub(crate) frame_num: i32,
    pub(crate) frame_samples: i32,
    pub(crate) last_frame_samples: i32,
    pub(crate) ch_layout: u64,
    pub(crate) samples: i64,
}

fn tak_get_nb_samples(sample_rate: i32, frame_type: i32) -> Result<i32, i32> {
    const QUANTS: [i32; 10] = [3, 4, 6, 8, 4096, 8192, 16384, 512, 1024, 2048];
    let (nb_samples, max_nb_samples) = if frame_type <= 3 {
        (sample_rate * QUANTS[frame_type as usize] >> 5, 16384)
    } else if frame_type < 10 {
        (QUANTS[frame_type as usize], sample_rate * QUANTS[3] >> 5)
    } else {
        return Err(AVERROR_INVALIDDATA);
    };
    if nb_samples <= 0 || nb_samples > max_nb_samples {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(nb_samples)
}

fn parse_streaminfo64(s: &mut StreamInfo, gb: &mut GetBitContext) -> Result<(), i32> {
    parse_streaminfo_inner(s, gb)
}

// The 35-bit samples field: read in parse_streaminfo via split reads.
fn parse_streaminfo_inner(s: &mut StreamInfo, gb: &mut GetBitContext) -> Result<(), i32> {
    s.codec = gb_get(gb, 6) as i32;
    gb_skip(gb, 4);
    let frame_type = gb_get(gb, 4) as i32;
    let lo = gb_get(gb, 32) as u64;
    let hi = gb_get(gb, 3) as u64;
    s.samples = (lo | (hi << 32)) as i64;
    s.data_type = gb_get(gb, 3) as i32;
    s.sample_rate = gb_get(gb, 18) as i32 + 6000;
    s.bps = gb_get(gb, 5) as i32 + 8;
    s.channels = gb_get(gb, 4) as i32 + 1;
    let mut channel_mask: u64 = 0;
    if gb_get1(gb) != 0 {
        gb_skip(gb, 5);
        if gb_get1(gb) != 0 {
            const LAYOUTS: [u64; 18] = [
                0,
                0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0x100, 0x200, 0x400, 0x800, 0x1000, 0x2000, 0x4000, 0x8000, 0x10000,
            ];
            for _ in 0..s.channels {
                let v = gb_get(gb, 6) as usize;
                if v < LAYOUTS.len() {
                    channel_mask |= LAYOUTS[v];
                }
            }
        }
    }
    s.ch_layout = channel_mask;
    s.frame_samples = tak_get_nb_samples(s.sample_rate, frame_type)?;
    Ok(())
}

pub(crate) fn decode_frame_header(ti: &mut StreamInfo, gb: &mut GetBitContext) -> Result<(), i32> {
    if gb_get(gb, 16) != 0xA0FF {
        return Err(AVERROR_INVALIDDATA);
    }
    ti.flags = gb_get(gb, 3) as i32;
    ti.frame_num = gb_get(gb, 21) as i32;
    if ti.flags & 0x1 != 0 {
        ti.last_frame_samples = gb_get(gb, 14) as i32 + 1;
        gb_skip(gb, 2);
    } else {
        ti.last_frame_samples = 0;
    }
    if ti.flags & 0x2 != 0 {
        parse_streaminfo64(ti, gb)?;
        if gb_get(gb, 6) != 0 {
            gb_skip(gb, 25);
        }
        gb.align_get_bits();
    }
    if ti.flags & 0x4 != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.bits_left() < 24 {
        return Err(AVERROR_INVALIDDATA);
    }
    gb_skip(gb, 24);
    Ok(())
}

pub(crate) fn check_crc(buf: &[u8]) -> bool {
    if buf.len() < 4 {
        return false;
    }
    let n = buf.len() - 3;
    let crc_stored = ((buf[n] as u32) << 16) | ((buf[n + 1] as u32) << 8) | buf[n + 2] as u32;
    let table = rustmpeg_util::av_crc_get_table(rustmpeg_util::AvCrcId::Crc24Ieee).unwrap();
    rustmpeg_util::av_crc(table, 0xCE04B7, &buf[..n]) == crc_stored
}

fn decode_lpc(coeffs: &mut [i32], mode: i32, length: usize) {
    if length < 2 {
        return;
    }
    if mode == 1 {
        let mut a1 = coeffs[0] as u32;
        let mut idx = 1usize;
        let mut i = 0;
        while i < (length - 1) >> 1 {
            coeffs[idx] = coeffs[idx].wrapping_add(a1 as i32);
            let v = coeffs[idx] as u32;
            coeffs[idx + 1] = coeffs[idx + 1].wrapping_add(v as i32);
            a1 = coeffs[idx + 1] as u32;
            idx += 2;
            i += 1;
        }
        if (length - 1) & 1 == 1 {
            coeffs[idx] = coeffs[idx].wrapping_add(a1 as i32);
        }
    } else if mode == 2 {
        let mut a1 = coeffs[1] as u32;
        let mut a2 = a1.wrapping_add(coeffs[0] as u32);
        coeffs[1] = a2 as i32;
        if length > 2 {
            let mut idx = 2usize;
            let mut i = 0;
            while i < (length - 2) >> 1 {
                let a3 = (coeffs[idx] as u32).wrapping_add(a1);
                let a4 = a3.wrapping_add(a2);
                coeffs[idx] = a4 as i32;
                a1 = (coeffs[idx + 1] as u32).wrapping_add(a3);
                a2 = a1.wrapping_add(a4);
                coeffs[idx + 1] = a2 as i32;
                idx += 2;
                i += 1;
            }
            if length & 1 == 1 {
                coeffs[idx] = coeffs[idx].wrapping_add(a1.wrapping_add(a2) as i32);
            }
        }
    } else if mode == 3 {
        let mut a1 = coeffs[1] as u32;
        let mut a2 = a1.wrapping_add(coeffs[0] as u32);
        coeffs[1] = a2 as i32;
        if length > 2 {
            let mut a3 = coeffs[2] as u32;
            let mut a4 = a3.wrapping_add(a1);
            let mut a5 = a4.wrapping_add(a2);
            coeffs[2] = a5 as i32;
            let mut idx = 3usize;
            for _ in 3..length {
                a3 = a3.wrapping_add(coeffs[idx] as u32);
                a4 = a4.wrapping_add(a3);
                a5 = a5.wrapping_add(a4);
                coeffs[idx] = a5 as i32;
                idx += 1;
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct McdParam {
    present: bool,
    index: i32,
    chan1: i32,
    chan2: i32,
}

pub struct TakDecoder {
    ti: StreamInfo,
    sample_rate: i32,
    uval: i32,
    subframe_scale: i32,
    nb_samples: i32,
    lpc_mode: [i32; MAX_CHANNELS],
    sample_shift: [i32; MAX_CHANNELS],
    predictors: [i16; MAX_PREDICTORS],
    filter: [i16; MAX_PREDICTORS],
    residues: [i16; 544],
    nb_subframes: i32,
    subframe_len: [i32; MAX_SUBFRAMES],
    dmode: i32,
    mcdparams: [McdParam; MAX_CHANNELS],
    coding_mode: [i32; 128],
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl TakDecoder {
    pub fn new() -> Self {
        TakDecoder {
            ti: StreamInfo::default(),
            sample_rate: 0,
            uval: 0,
            subframe_scale: 0,
            nb_samples: 0,
            lpc_mode: [0; MAX_CHANNELS],
            sample_shift: [0; MAX_CHANNELS],
            predictors: [0; MAX_PREDICTORS],
            filter: [0; MAX_PREDICTORS],
            residues: [0; 544],
            nb_subframes: 0,
            subframe_len: [0; MAX_SUBFRAMES],
            dmode: 0,
            mcdparams: [McdParam::default(); MAX_CHANNELS],
            coding_mode: [0; 128],
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    fn set_sample_rate_params(&mut self, sample_rate: i32) {
        let shift = if sample_rate < 11025 {
            3
        } else if sample_rate < 22050 {
            2
        } else if sample_rate < 44100 {
            1
        } else {
            0
        };
        let base = ((sample_rate + 511) >> 9) & !3;
        self.uval = base << shift;
        self.subframe_scale = base << 1;
    }

    fn decode_segment(&self, gb: &mut GetBitContext, mode: i32, decoded: &mut [i32]) -> Result<(), i32> {
        if mode == 0 {
            for v in decoded.iter_mut() {
                *v = 0;
            }
            return Ok(());
        }
        if mode > 50 {
            return Err(AVERROR_INVALIDDATA);
        }
        let code = xcode(mode);
        for d in decoded.iter_mut() {
            let mut x = gb_get_long(gb, code.init) as i32;
            if x >= code.escape && gb_get1(gb) != 0 {
                x |= 1 << code.init;
                if x >= code.aescape {
                    let mut scale = gb_unary(gb, 9);
                    if scale == 9 {
                        let mut scale_bits = gb_get(gb, 3) as i32;
                        if scale_bits > 0 {
                            if scale_bits == 7 {
                                scale_bits += gb_get(gb, 5) as i32;
                                if scale_bits > 29 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                            }
                            scale = gb_get_long(gb, scale_bits) as i32 + 1;
                            x += code.scale * scale;
                        }
                        x += code.bias;
                    } else {
                        x += code.scale * scale - code.escape;
                    }
                } else {
                    x -= code.escape;
                }
            }
            *d = (x >> 1) ^ -(x & 1);
        }
        Ok(())
    }

    fn decode_residues(&mut self, gb: &mut GetBitContext, decoded: &mut [i32], length: i32) -> Result<(), i32> {
        if length > self.nb_samples {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb_get1(gb) != 0 {
            let mut wlength = length / self.uval;
            let mut rval = length - wlength * self.uval;
            if rval < self.uval / 2 {
                rval += self.uval;
            } else {
                wlength += 1;
            }
            if wlength <= 1 || wlength > 128 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut mode = gb_get(gb, 6) as i32;
            self.coding_mode[0] = mode;
            for i in 1..wlength as usize {
                let c = gb_unary(gb, 6);
                match c {
                    6 => mode = gb_get(gb, 6) as i32,
                    5 | 4 | 3 => {
                        let sign = gb_get1(gb) as i32;
                        mode += (-sign ^ (c - 1)) + sign;
                    }
                    2 => mode += 1,
                    1 => mode -= 1,
                    _ => {}
                }
                self.coding_mode[i] = mode;
            }
            let mut i = 0usize;
            let mut off = 0usize;
            while i < wlength as usize {
                let mut len = 0i32;
                let mode = self.coding_mode[i];
                loop {
                    if i >= wlength as usize - 1 {
                        len += rval;
                    } else {
                        len += self.uval;
                    }
                    i += 1;
                    if i == wlength as usize {
                        break;
                    }
                    if self.coding_mode[i] != mode {
                        break;
                    }
                }
                self.decode_segment(gb, mode, &mut decoded[off..off + len as usize])?;
                off += len as usize;
            }
        } else {
            let mode = gb_get(gb, 6) as i32;
            self.decode_segment(gb, mode, &mut decoded[..length as usize])?;
        }
        Ok(())
    }

    fn get_bits_esc4(gb: &mut GetBitContext) -> i32 {
        if gb_get1(gb) != 0 {
            gb_get(gb, 4) as i32 + 1
        } else {
            0
        }
    }

    fn decode_subframe(&mut self, gb: &mut GetBitContext, decoded: &mut [i32], pos: usize,
                       subframe_size: i32, prev_subframe_size: i32) -> Result<(), i32> {
        if gb_get1(gb) == 0 {
            return self.decode_residues(gb, &mut decoded[pos..pos + subframe_size as usize], subframe_size);
        }
        let filter_order = PREDICTOR_SIZES[gb_get(gb, 4) as usize] as i32;
        let window_start;
        if prev_subframe_size > 0 && gb_get1(gb) != 0 {
            if filter_order > prev_subframe_size {
                return Err(AVERROR_INVALIDDATA);
            }
            window_start = pos - filter_order as usize;
            if filter_order > subframe_size + filter_order {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            let lpc_mode = gb_get(gb, 2) as i32;
            if lpc_mode > 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            if filter_order > subframe_size {
                return Err(AVERROR_INVALIDDATA);
            }
            self.decode_residues(gb, &mut decoded[pos..pos + filter_order as usize], filter_order)?;
            if lpc_mode != 0 {
                let mut tmp: Vec<i32> = decoded[pos..pos + filter_order as usize].to_vec();
                decode_lpc(&mut tmp, lpc_mode, filter_order as usize);
                decoded[pos..pos + filter_order as usize].copy_from_slice(&tmp);
            }
            window_start = pos;
        }
        self.decode_subframe_lpc(gb, decoded, window_start, pos, filter_order, subframe_size)
    }

    fn decode_subframe_lpc(&mut self, gb: &mut GetBitContext, decoded: &mut [i32],
                           window_start: usize, pos: usize, filter_order: i32,
                           subframe_size: i32) -> Result<(), i32> {
        let dshift = Self::get_bits_esc4(gb);
        let size = gb_get1(gb) as i32 + 6;
        let mut filter_quant = 10;
        if gb_get1(gb) != 0 {
            filter_quant -= gb_get(gb, 3) as i32 + 1;
            if filter_quant < 3 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if gb.bits_left() < 2 * 10 + 2 * size {
            return Err(AVERROR_INVALIDDATA);
        }
        self.predictors[0] = gb_get_sbits(gb, 10) as i16;
        self.predictors[1] = gb_get_sbits(gb, 10) as i16;
        self.predictors[2] = (gb_get_sbits(gb, size) * (1 << (10 - size))) as i16;
        self.predictors[3] = (gb_get_sbits(gb, size) * (1 << (10 - size))) as i16;
        if filter_order > 4 {
            let tmp = size - gb_get1(gb) as i32;
            let mut x = tmp;
            for i in 4..filter_order as usize {
                if i & 3 == 0 {
                    x = tmp - gb_get(gb, 2) as i32;
                }
                self.predictors[i] = (gb_get_sbits(gb, x) * (1 << (10 - size))) as i16;
            }
        }
        // Levinson recursion -> tfilter (C in-place semantics)
        let mut tfilter = [0i32; MAX_PREDICTORS];
        tfilter[0] = self.predictors[0] as i32 * 64;
        for i in 1..filter_order as usize {
            for j in 0..(i + 1) / 2 {
                let p1_idx = j;
                let p2_idx = i - 1 - j;
                let x = tfilter[p1_idx]
                    + ((self.predictors[i] as i32 * tfilter[p2_idx] + 256) >> 9);
                tfilter[p2_idx] = tfilter[p2_idx]
                    + ((self.predictors[i] as i32 * tfilter[p1_idx] + 256) >> 9);
                tfilter[p1_idx] = x;
            }
            tfilter[i] = self.predictors[i] as i32 * 64;
        }
        let xq = 1i32 << (32 - (15 - filter_quant));
        let yq = 1i32 << ((15 - filter_quant) - 1);
        for i in 0..(filter_order / 2) as usize {
            let j = (filter_order - 1) as usize - i;
            self.filter[j] = (xq - ((tfilter[i] + yq) >> (15 - filter_quant))) as i16;
            self.filter[i] = (xq - ((tfilter[j] + yq) >> (15 - filter_quant))) as i16;
        }
        self.decode_residues(gb, &mut decoded[pos + filter_order as usize..pos + subframe_size as usize],
                             subframe_size - filter_order)?;
        for i in 0..filter_order as usize {
            self.residues[i] = (decoded[window_start + i] >> dshift) as i16;
        }
        let mut remain = subframe_size - filter_order;
        let mut wpos = pos + filter_order as usize;
        while remain > 0 {
            let y = 544 - filter_order as usize;
            let tmp = (remain as usize).min(y);
            for i in 0..tmp {
                let mut v: i32 = 1 << (filter_quant - 1);
                let fo16 = (filter_order & -16) as usize;
                if fo16 > 0 {
                    let mut s: i32 = 0;
                    for j in 0..fo16 {
                        s = s.wrapping_add(self.residues[i + j] as i32 * self.filter[j] as i32);
                    }
                    v = v.wrapping_add(s);
                }
                let mut j = fo16;
                while j < filter_order as usize {
                    v = v.wrapping_add(self.residues[i + j + 3] as i32 * self.filter[j + 3] as u32 as i32);
                    v = v.wrapping_add(self.residues[i + j + 2] as i32 * self.filter[j + 2] as u32 as i32);
                    v = v.wrapping_add(self.residues[i + j + 1] as i32 * self.filter[j + 1] as u32 as i32);
                    v = v.wrapping_add(self.residues[i + j] as i32 * self.filter[j] as u32 as i32);
                    j += 4;
                }
                let clipped = ((v >> filter_quant).clamp(-4096, 4095) as u32).wrapping_shl(dshift as u32);
                let outv = clipped.wrapping_sub(decoded[wpos] as u32) as i32;
                decoded[wpos] = outv;
                self.residues[filter_order as usize + i] = (outv >> dshift) as i16;
                wpos += 1;
            }
            remain -= tmp as i32;
            if remain > 0 {
                // C memcpy(residues, residues+y, 2*fo) reads past the 544
                // array end; the over-read half is overwritten before use.
                let ncopy = (2 * filter_order as usize).min(544 - y);
                self.residues.copy_within(y..y + ncopy, 0);
                for v in self.residues[ncopy..2 * filter_order as usize].iter_mut() {
                    *v = 0;
                }
            }
        }
        Ok(())
    }
}

impl TakDecoder {
    fn decode_channel(&mut self, gb: &mut GetBitContext, decoded: &mut [i32], chan: usize,
                      bps: i32) -> Result<(), i32> {
        self.sample_shift[chan] = Self::get_bits_esc4(gb);
        if self.sample_shift[chan] >= bps {
            return Err(AVERROR_INVALIDDATA);
        }
        decoded[0] = gb_get_sbits(gb, bps - self.sample_shift[chan]);
        self.lpc_mode[chan] = gb_get(gb, 2) as i32;
        self.nb_subframes = gb_get(gb, 3) as i32 + 1;
        let mut left = self.nb_samples - 1;
        let mut i = 0i32;
        let mut prev = 0i32;
        if self.nb_subframes > 1 {
            if gb.bits_left() < (self.nb_subframes - 1) * 6 {
                return Err(AVERROR_INVALIDDATA);
            }
            while i < self.nb_subframes - 1 {
                let v = gb_get(gb, 6) as i32;
                self.subframe_len[i as usize] = (v - prev) * self.subframe_scale;
                if self.subframe_len[i as usize] <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                left -= self.subframe_len[i as usize];
                prev = v;
                i += 1;
            }
            if left <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        self.subframe_len[i as usize] = left;
        let mut pos = 1usize;
        let mut prev_size = 0i32;
        for si in 0..self.nb_subframes as usize {
            let sz = self.subframe_len[si];
            // prev_subframe_size semantics: C passes prev = previous subframe
            // length (0 for first, where decoded buffer starts at sample 1).
            // Our pos starts at 1 (first sample already read).
            self.decode_subframe(gb, decoded, pos, sz, prev_size)?;
            pos += sz as usize;
            prev_size = sz;
        }
        Ok(())
    }
}

fn decorrelate_planes(s: &mut TakDecoder, gb: &mut GetBitContext,
                      p1: &mut [i32], p2: &mut [i32], length_in: i32) -> Result<(), i32> {
    let dmode = s.dmode;
    let off = if dmode > 5 { 1usize } else { 0usize };
    let bp1 = p1[off];
    let bp2 = p2[off];
    let mut length = length_in + if dmode < 6 { 1 } else { 0 };
    match dmode {
        1 => {
            for i in 0..length as usize {
                p2[off + i] = p1[off + i].wrapping_add(p2[off + i]);
            }
        }
        2 => {
            for i in 0..length as usize {
                p1[off + i] = p2[off + i].wrapping_sub(p1[off + i]);
            }
        }
        3 => {
            for i in 0..length as usize {
                let b = p2[off + i];
                let a = p1[off + i].wrapping_sub(b >> 1);
                p1[off + i] = a;
                p2[off + i] = a.wrapping_add(b);
            }
        }
        4 => {
            // swap p1/p2 roles then fallthrough to 5 with swapped planes
            return decorrelate_sf(s, gb, p2, p1, length, bp2, bp1, true);
        }
        5 => {
            return decorrelate_sf(s, gb, p1, p2, length, bp1, bp2, false);
        }
        6 | 7 => {
            if dmode == 6 {
                // swap planes then fallthrough to 7
                return decorrelate_case7(s, gb, p2, p1, length, bp2, bp1);
            }
            return decorrelate_case7(s, gb, p1, p2, length, bp1, bp2);
        }
        _ => {}
    }
    if dmode > 0 && dmode < 6 {
        p1[off] = bp1;
        p2[off] = bp2;
    }
    Ok(())
}

fn decorrelate_sf(s: &mut TakDecoder, gb: &mut GetBitContext, p1: &mut [i32], p2: &mut [i32],
                  length: i32, bp1: i32, bp2: i32, swapped: bool) -> Result<(), i32> {
    let dshift = TakDecoder::get_bits_esc4(gb);
    let dfactor = gb_get_sbits(gb, 10);
    let off = if s.dmode > 5 { 1usize } else { 0usize };
    for i in 0..length as usize {
        let a = p1[off + i];
        let b = p2[off + i];
        let bb = ((dfactor.wrapping_mul((b >> dshift) as u32 as i32).wrapping_add(128)) >> 8) << dshift;
        p1[off + i] = bb.wrapping_sub(a);
    }
    if s.dmode > 0 && s.dmode < 6 {
        // bp restore with swap semantics handled by caller planes order:
        // C swaps pointers before, so bp1/bp2 already swapped values.
        let _ = swapped;
        p1[off] = bp1;
        p2[off] = bp2;
    }
    Ok(())
}

fn decorrelate_case7(s: &mut TakDecoder, gb: &mut GetBitContext, p1: &mut [i32], p2: &mut [i32],
                     length: i32, _bp1: i32, _bp2: i32) -> Result<(), i32> {
    if length < 256 {
        return Err(AVERROR_INVALIDDATA);
    }
    let dshift = TakDecoder::get_bits_esc4(gb);
    let filter_order = 8i32 << gb_get1(gb);
    let dval1 = gb_get1(gb) != 0;
    let dval2 = gb_get1(gb) != 0;
    let mut code_size = 0i32;
    for i in 0..filter_order as usize {
        if i & 3 == 0 {
            code_size = 14 - gb_get(gb, 3) as i32;
        }
        s.filter[i] = gb_get_sbits(gb, code_size) as i16;
    }
    let order_half = filter_order / 2;
    let length2 = length - (filter_order - 1);
    if dval1 {
        for i in 0..order_half as usize {
            p1[1 + i] = p1[1 + i].wrapping_add(p2[1 + i]);
        }
    }
    if dval2 {
        for i in (length2 + order_half) as usize..length as usize {
            p1[1 + i] = p1[1 + i].wrapping_add(p2[1 + i]);
        }
    }
    for i in 0..filter_order as usize {
        s.residues[i] = (p2[1 + i] >> dshift) as i16;
    }
    let mut p1i = 1 + order_half as usize;
    let mut p2i = 1 + filter_order as usize;
    let x = 544 - filter_order as usize;
    let mut len2 = length2;
    while len2 > 0 {
        let tmp = (len2 as usize).min(x);
        let nfill = tmp - if tmp as i32 == len2 { 1 } else { 0 };
        for i in 0..nfill {
            s.residues[filter_order as usize + i] = (p2[p2i] >> dshift) as i16;
            p2i += 1;
        }
        for i in 0..tmp {
            let mut v: i32 = 1 << 9;
            if filter_order == 16 {
                let mut sum: i32 = 0;
                for j in 0..16 {
                    sum = sum.wrapping_add(s.residues[i + j] as i32 * s.filter[j] as i32);
                }
                v = v.wrapping_add(sum);
            } else {
                for j in (0..8).rev() {
                    v = v.wrapping_add(s.residues[i + j] as i32 * s.filter[j] as i32);
                }
            }
            let clipped = ((v >> 10).clamp(-4096, 4095) as u32).wrapping_shl(dshift as u32);
            let outv = clipped.wrapping_sub(p1[p1i] as u32) as i32;
            p1[p1i] = outv;
            p1i += 1;
        }
        let ncopy = (2 * filter_order as usize).min(544 - tmp);
        s.residues.copy_within(tmp..tmp + ncopy, 0);
        for v in s.residues[ncopy..2 * filter_order as usize].iter_mut() {
            *v = 0;
        }
        len2 -= tmp as i32;
    }
    Ok(())
}

impl TakDecoder {
    fn decode_packet_frame(&mut self, data: &[u8]) -> Result<(), i32> {
        if data.len() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = GetBitContext::init_get_bits(data);
        decode_frame_header(&mut self.ti, &mut gb)?;
        if self.ti.codec != 2 && self.ti.codec != 4 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if self.ti.data_type != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.ti.codec == 2 && self.ti.channels > 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.ti.channels > 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.ti.frame_samples <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let bps = self.ti.bps;
        if bps != 8 && bps != 16 && bps != 24 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.ti.sample_rate != self.sample_rate {
            self.sample_rate = self.ti.sample_rate;
            self.set_sample_rate_params(self.sample_rate);
        }
        let channels = self.ti.channels as usize;
        self.nb_samples = if self.ti.last_frame_samples != 0 {
            self.ti.last_frame_samples
        } else {
            self.ti.frame_samples
        };
        let nb = self.nb_samples as usize;
        let mut decoded: Vec<Vec<i32>> = vec![vec![0i32; nb.max(1)]; channels];

        if self.nb_samples < 16 {
            for ch in 0..channels {
                for i in 0..nb {
                    decoded[ch][i] = gb_get_sbits(&mut gb, bps);
                }
            }
        } else if self.ti.codec == 2 {
            for ch in 0..channels {
                self.decode_channel(&mut gb, &mut decoded[ch], ch, bps)?;
            }
            if channels == 2 {
                self.nb_subframes = gb_get1(&mut gb) as i32 + 1;
                if self.nb_subframes > 1 {
                    self.subframe_len[1] = gb_get(&mut gb, 6) as i32;
                }
                self.dmode = gb_get(&mut gb, 3) as i32;
                let mut p2 = std::mem::take(&mut decoded[1]);
                let mut p1 = std::mem::take(&mut decoded[0]);
                decorrelate_planes(self, &mut gb, &mut p1, &mut p2, self.nb_samples - 1)?;
                decoded[0] = p1;
                decoded[1] = p2;
            }
        } else {
            // multichannel
            let mut chan_count: usize;
            if gb_get1(&mut gb) != 0 {
                let mut ch_mask: u32 = 0;
                chan_count = gb_get(&mut gb, 4) as usize + 1;
                if chan_count > channels {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..chan_count {
                    let nbit = gb_get(&mut gb, 4) as i32;
                    if nbit as usize >= channels {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if ch_mask & (1 << nbit) != 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let present = gb_get1(&mut gb) != 0;
                    self.mcdparams[i].present = present;
                    if present {
                        self.mcdparams[i].index = gb_get(&mut gb, 2) as i32;
                        self.mcdparams[i].chan2 = gb_get(&mut gb, 4) as i32;
                        if self.mcdparams[i].chan2 as usize >= channels {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if self.mcdparams[i].index == 1 {
                            if nbit == self.mcdparams[i].chan2 || ch_mask & (1 << self.mcdparams[i].chan2) != 0 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            ch_mask |= 1 << self.mcdparams[i].chan2;
                        } else if ch_mask & (1 << self.mcdparams[i].chan2) == 0 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                    }
                    self.mcdparams[i].chan1 = nbit;
                    ch_mask |= 1 << nbit;
                }
                if ch_mask != (1 << channels) - 1 {
                    return Err(AVERROR_PATCHWELCOME);
                }
            } else {
                chan_count = channels;
                for i in 0..chan_count {
                    self.mcdparams[i].present = false;
                    self.mcdparams[i].chan1 = i as i32;
                }
            }
            for i in 0..chan_count {
                let mp = self.mcdparams[i];
                if mp.present && mp.index == 1 {
                    let c2 = mp.chan2 as usize;
                    self.decode_channel(&mut gb, &mut decoded[c2], c2, bps)?;
                }
                let c1 = mp.chan1 as usize;
                self.decode_channel(&mut gb, &mut decoded[c1], c1, bps)?;
                if mp.present {
                    self.dmode = MC_DMODES[mp.index as usize] as i32;
                    let c2 = mp.chan2 as usize;
                    let mut p2 = std::mem::take(&mut decoded[c2]);
                    let mut p1 = std::mem::take(&mut decoded[c1]);
                    decorrelate_planes(self, &mut gb, &mut p1, &mut p2, self.nb_samples - 1)?;
                    decoded[c2] = p2;
                    decoded[c1] = p1;
                }
            }
        }

        if self.nb_samples >= 16 {
            for ch in 0..channels {
                if self.lpc_mode[ch] != 0 {
                    let mode = self.lpc_mode[ch];
                    let mut tmp = decoded[ch].clone();
                    decode_lpc(&mut tmp, mode, nb);
                    decoded[ch] = tmp;
                }
                if self.sample_shift[ch] > 0 {
                    let sh = self.sample_shift[ch] as u32;
                    for v in decoded[ch].iter_mut() {
                        *v = (*v as u32).wrapping_shl(sh) as i32;
                    }
                }
            }
        }

        // output conversion (C writes into frame planes)
        let mut frame = AVFrame::new();
        frame.nb_samples = self.nb_samples;
        frame.channels = channels as i32;
        frame.sample_rate = self.sample_rate;
        match bps {
            8 => {
                frame.format = rustmpeg_util::av_get_sample_fmt("u8p");
                for ch in 0..channels {
                    let bytes: Vec<u8> = decoded[ch].iter().map(|v| (*v as u32).wrapping_add(0x80) as u8).collect();
                    frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
                    frame.linesize[ch] = bytes.len() as i32;
                }
            }
            16 => {
                frame.format = rustmpeg_util::av_get_sample_fmt("s16p");
                for ch in 0..channels {
                    let bytes: Vec<u8> = decoded[ch].iter().flat_map(|v| (*v as i16).to_le_bytes()).collect();
                    frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
                    frame.linesize[ch] = bytes.len() as i32;
                }
            }
            _ => {
                frame.format = rustmpeg_util::av_get_sample_fmt("s32p");
                for ch in 0..channels {
                    let bytes: Vec<u8> = decoded[ch].iter().flat_map(|v| (v.wrapping_shl(8)).to_le_bytes()).collect();
                    frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
                    frame.linesize[ch] = bytes.len() as i32;
                }
            }
        }
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Default for TakDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for TakDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.sample_rate = par.sample_rate;
        if self.sample_rate != 0 {
            self.set_sample_rate_params(self.sample_rate);
        }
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
                self.decode_packet_frame(pkt.data())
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
        AV_CODEC_ID_TAK
    }

    fn name(&self) -> &'static str {
        "tak"
    }
}
