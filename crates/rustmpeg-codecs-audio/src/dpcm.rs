//! Assorted DPCM audio codecs - literal port of `libavcodec/dpcm.c`.
//!
//! One decoder body dispatches on the codec id: RoQ, Interplay, Xan, Sierra
//! SOL (old/new/16-bit variants), WADY, DERF, Gremlin, CBD2 and SDX2 DPCM.
//! Output is `u8` for the SOL 4-bit variants and `s16` otherwise.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_U8, AVBuffer, AVChannelLayout, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `derf_steps[96]`.
const DERF_STEPS: [i32; 96] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41,
    45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
    337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707,
    1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845,
    8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
    32767,
];

/// `interplay_delta_table[256]`.
const INTERPLAY_DELTA_TABLE: [i16; 256] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 47, 51, 56, 61, 66, 72,
    79, 86, 94, 102, 112, 122, 133, 145, 158, 173, 189, 206, 225, 245, 267, 292, 318, 348, 379,
    414, 452, 493, 538, 587, 640, 699, 763, 832, 908, 991, 1081, 1180, 1288, 1405, 1534, 1673,
    1826, 1993, 2175, 2373, 2590, 2826, 3084, 3365, 3672, 4008, 4373, 4772, 5208, 5683, 6202,
    6767, 7385, 8059, 8794, 9597, 10472, 11428, 12471, 13609, 14851, 16206, 17685, 19298, 21060,
    22981, 25078, 27367, 29864, 32589, -29973, -26728, -23186, -19322, -15105, -10503, -5481, -1,
    1, 1, 5481, 10503, 15105, 19322, 23186, 26728, 29973, -32589, -29864, -27367, -25078, -22981,
    -21060, -19298, -17685, -16206, -14851, -13609, -12471, -11428, -10472, -9597, -8794, -8059,
    -7385, -6767, -6202, -5683, -5208, -4772, -4373, -4008, -3672, -3365, -3084, -2826, -2590,
    -2373, -2175, -1993, -1826, -1673, -1534, -1405, -1288, -1180, -1081, -991, -908, -832, -763,
    -699, -640, -587, -538, -493, -452, -414, -379, -348, -318, -292, -267, -245, -225, -206, -189,
    -173, -158, -145, -133, -122, -112, -102, -94, -86, -79, -72, -66, -61, -56, -51, -47, -43,
    -42, -41, -40, -39, -38, -37, -36, -35, -34, -33, -32, -31, -30, -29, -28, -27, -26, -25, -24,
    -23, -22, -21, -20, -19, -18, -17, -16, -15, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4,
    -3, -2, -1,
];

const SOL_TABLE_OLD: [i8; 16] = [
    0x0, 0x1, 0x2, 0x3, 0x6, 0xA, 0xF, 0x15, -0x15, -0xF, -0xA, -0x6, -0x3, -0x2, -0x1, 0x0,
];

const SOL_TABLE_NEW: [i8; 16] = [
    0x0, 0x1, 0x2, 0x3, 0x6, 0xA, 0xF, 0x15, 0x0, -0x1, -0x2, -0x3, -0x6, -0xA, -0xF, -0x15,
];

const SOL_TABLE_16: [i16; 128] = [
    0x000, 0x008, 0x010, 0x020, 0x030, 0x040, 0x050, 0x060, 0x070, 0x080, 0x090, 0x0A0, 0x0B0,
    0x0C0, 0x0D0, 0x0E0, 0x0F0, 0x100, 0x110, 0x120, 0x130, 0x140, 0x150, 0x160, 0x170, 0x180,
    0x190, 0x1A0, 0x1B0, 0x1C0, 0x1D0, 0x1E0, 0x1F0, 0x200, 0x208, 0x210, 0x218, 0x220, 0x228,
    0x230, 0x238, 0x240, 0x248, 0x250, 0x258, 0x260, 0x268, 0x270, 0x278, 0x280, 0x288, 0x290,
    0x298, 0x2A0, 0x2A8, 0x2B0, 0x2B8, 0x2C0, 0x2C8, 0x2D0, 0x2D8, 0x2E0, 0x2E8, 0x2F0, 0x2F8,
    0x300, 0x308, 0x310, 0x318, 0x320, 0x328, 0x330, 0x338, 0x340, 0x348, 0x350, 0x358, 0x360,
    0x368, 0x370, 0x378, 0x380, 0x388, 0x390, 0x398, 0x3A0, 0x3A8, 0x3B0, 0x3B8, 0x3C0, 0x3C8,
    0x3D0, 0x3D8, 0x3E0, 0x3E8, 0x3F0, 0x3F8, 0x400, 0x440, 0x480, 0x4C0, 0x500, 0x540, 0x580,
    0x5C0, 0x600, 0x640, 0x680, 0x6C0, 0x700, 0x740, 0x780, 0x7C0, 0x800, 0x900, 0xA00, 0xB00,
    0xC00, 0xD00, 0xE00, 0xF00, 0x1000, 0x1400, 0x1800, 0x1C00, 0x2000, 0x3000, 0x4000,
];

const WADY_TABLE: [i16; 128] = [
    0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 24, 28, 32, 36, 40, 44, 49, 54, 59, 64, 70, 76, 82, 88, 95,
    102, 109, 116, 124, 132, 140, 148, 160, 170, 180, 190, 200, 210, 220, 230, 240, 255, 270, 285,
    300, 320, 340, 360, 380, 400, 425, 450, 475, 500, 525, 550, 580, 610, 650, 700, 750, 800, 900,
    1000, -0, -2, -4, -6, -8, -10, -12, -15, -18, -21, -24, -28, -32, -36, -40, -44, -49, -54, -59,
    -64, -70, -76, -82, -88, -95, -102, -109, -116, -124, -132, -140, -148, -160, -170, -180, -190,
    -200, -210, -220, -230, -240, -255, -270, -285, -300, -320, -340, -360, -380, -400, -425, -450,
    -475, -500, -525, -550, -580, -610, -650, -700, -750, -800, -900, -1000,
];

/// `sign_extend(v, bits)` from `libavcodec/common.h` (wrapping shifts).
#[inline]
fn sign_extend(v: i32, bits: i32) -> i32 {
    let shift = 32 - bits;
    v.wrapping_shl(shift as u32) >> shift
}

/// `av_clip_int16`.
#[inline]
fn clip_int16(a: i32) -> i32 {
    a.clamp(i32::from(i16::MIN), i32::from(i16::MAX))
}

/// `av_clip_uint8`.
#[inline]
fn clip_uint8(a: i32) -> i32 {
    a.clamp(0, 255)
}

/// `av_clip_uintp2(a, p)` for p in 1..=31.
#[inline]
fn clip_uintp2(a: i32, p: u32) -> i32 {
    let max = (1i32 << p) - 1;
    if a & !max != 0 {
        if a < 0 { 0 } else { max }
    } else {
        a
    }
}

/// Which SOL delta table is active (`DPCMContext.sol_table`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SolTable {
    None,
    Old,
    New,
    Sixteen,
}

/// Byte reader mirroring the unchecked `bytestream2_get_*u` calls: reads past
/// the end yield 0 instead of faulting (upstream never overreads).
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn byte(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }

    fn le16(&mut self) -> u16 {
        let lo = self.byte();
        let hi = self.byte();
        u16::from_le_bytes([lo, hi])
    }

    fn skip(&mut self, n: usize) {
        self.pos += n;
    }
}

/// Assorted DPCM decoder (`ff_*_dpcm_decoder`).
#[derive(Debug)]
pub struct DpcmDecoder {
    codec_id: i32,
    array: [i16; 256],
    sample: [i32; 2],
    scale: i32,
    sol_table: SolTable,
    channels: i32,
    sample_fmt: i32,
    ch_layout: AVChannelLayout,
    sample_rate: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl DpcmDecoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        Self {
            codec_id,
            array: [0i16; 256],
            sample: [0i32; 2],
            scale: 1,
            sol_table: SolTable::None,
            channels: 1,
            sample_fmt: AV_SAMPLE_FMT_S16,
            ch_layout: AVChannelLayout::default(),
            sample_rate: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let channels = self.channels;
        let stereo = channels - 1;
        let mut buf_size = data.len();
        if stereo != 0 && buf_size & 1 != 0 {
            buf_size -= 1;
        }
        let mut br = ByteReader::new(&data[..buf_size]);

        let out: i32 = match self.codec_id {
            AV_CODEC_ID_ROQ_DPCM => buf_size as i32 - 8,
            AV_CODEC_ID_INTERPLAY_DPCM => buf_size as i32 - 6 - channels,
            AV_CODEC_ID_XAN_DPCM => buf_size as i32 - 2 * channels,
            AV_CODEC_ID_SOL_DPCM => {
                if self.sol_table != SolTable::Sixteen {
                    buf_size as i32 * 2
                } else {
                    buf_size as i32
                }
            }
            AV_CODEC_ID_WADY_DPCM
            | AV_CODEC_ID_DERF_DPCM
            | AV_CODEC_ID_GREMLIN_DPCM
            | AV_CODEC_ID_CBD2_DPCM
            | AV_CODEC_ID_SDX2_DPCM => buf_size as i32,
            _ => 0,
        };
        if out <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let out = out as usize;
        let nb_samples = (out + channels as usize - 1) / channels as usize;

        let mut predictor = [0i32; 2];
        let mut ch = 0usize;
        let stereo_us = stereo != 0;

        // Interleaved s16 output (or u8 for the SOL 4-bit variants).
        let mut out16: Vec<i16> = vec![0; out];
        let mut out8: Vec<u8> = Vec::new();
        let mut pos = 0usize;

        match self.codec_id {
            AV_CODEC_ID_ROQ_DPCM => {
                br.skip(6);
                if stereo_us {
                    predictor[1] = sign_extend(i32::from(br.byte()) << 8, 16);
                    predictor[0] = sign_extend(i32::from(br.byte()) << 8, 16);
                } else {
                    predictor[0] = sign_extend(i32::from(br.le16()), 16);
                }
                while pos < out {
                    predictor[ch] += i32::from(self.array[br.byte() as usize]);
                    predictor[ch] = clip_int16(predictor[ch]);
                    out16[pos] = predictor[ch] as i16;
                    pos += 1;
                    ch ^= stereo as usize;
                }
            }
            AV_CODEC_ID_INTERPLAY_DPCM => {
                br.skip(6);
                for p in predictor.iter_mut().take(channels as usize) {
                    *p = sign_extend(i32::from(br.le16()), 16);
                    out16[pos] = *p as i16;
                    pos += 1;
                }
                ch = 0;
                while pos < out {
                    predictor[ch] += i32::from(INTERPLAY_DELTA_TABLE[br.byte() as usize]);
                    predictor[ch] = clip_int16(predictor[ch]);
                    out16[pos] = predictor[ch] as i16;
                    pos += 1;
                    ch ^= stereo as usize;
                }
            }
            AV_CODEC_ID_XAN_DPCM => {
                let mut shift = [4i32; 2];
                for p in predictor.iter_mut().take(channels as usize) {
                    *p = sign_extend(i32::from(br.le16()), 16);
                }
                ch = 0;
                while pos < out {
                    let mut diff = i32::from(br.byte());
                    let n = diff & 3;
                    if n == 3 {
                        shift[ch] += 1;
                    } else {
                        shift[ch] -= 2 * n;
                    }
                    diff = sign_extend((diff & !3) << 8, 16);
                    shift[ch] = clip_uintp2(shift[ch], 5);
                    diff >>= shift[ch];
                    predictor[ch] += diff;
                    predictor[ch] = clip_int16(predictor[ch]);
                    out16[pos] = predictor[ch] as i16;
                    pos += 1;
                    ch ^= stereo as usize;
                }
            }
            AV_CODEC_ID_SOL_DPCM => {
                if self.sol_table != SolTable::Sixteen {
                    let table: &[i8] = match self.sol_table {
                        SolTable::Old => &SOL_TABLE_OLD,
                        SolTable::New => &SOL_TABLE_NEW,
                        _ => &SOL_TABLE_OLD,
                    };
                    out8 = vec![0u8; out];
                    let mut p = 0usize;
                    while p < out {
                        let n = br.byte();
                        self.sample[0] = clip_uint8(self.sample[0] + i32::from(table[(n >> 4) as usize]));
                        out8[p] = self.sample[0] as u8;
                        p += 1;
                        self.sample[stereo as usize] = clip_uint8(
                            self.sample[stereo as usize] + i32::from(table[(n & 0x0F) as usize]),
                        );
                        out8[p] = self.sample[stereo as usize] as u8;
                        p += 1;
                    }
                } else {
                    while pos < out {
                        let n = br.byte();
                        if n & 0x80 != 0 {
                            self.sample[ch] -= i32::from(SOL_TABLE_16[(n & 0x7F) as usize]);
                        } else {
                            self.sample[ch] += i32::from(SOL_TABLE_16[(n & 0x7F) as usize]);
                        }
                        self.sample[ch] = clip_int16(self.sample[ch]);
                        out16[pos] = self.sample[ch] as i16;
                        pos += 1;
                        ch ^= stereo as usize;
                    }
                }
            }
            AV_CODEC_ID_CBD2_DPCM | AV_CODEC_ID_SDX2_DPCM => {
                while pos < out {
                    let n = br.byte() as i8;
                    if n & 1 == 0 {
                        self.sample[ch] = 0;
                    }
                    self.sample[ch] += i32::from(self.array[(i32::from(n) + 128) as usize]);
                    self.sample[ch] = clip_int16(self.sample[ch]);
                    out16[pos] = self.sample[ch] as i16;
                    pos += 1;
                    ch ^= stereo as usize;
                }
            }
            AV_CODEC_ID_GREMLIN_DPCM => {
                let mut idx = 0usize;
                while pos < out {
                    let n = br.byte() as usize;
                    self.sample[idx] = self.sample[idx].wrapping_add(i32::from(self.array[n]));
                    out16[pos] = self.sample[idx] as i16;
                    pos += 1;
                    idx ^= 1;
                }
            }
            AV_CODEC_ID_DERF_DPCM => {
                let mut idx = 0usize;
                while pos < out {
                    let n = br.byte();
                    let index = usize::from(n & 0x7f).min(95);
                    let delta = if n & 0x80 != 0 { -1 } else { 1 } * DERF_STEPS[index];
                    self.sample[idx] += delta;
                    self.sample[idx] = clip_int16(self.sample[idx]);
                    out16[pos] = self.sample[idx] as i16;
                    pos += 1;
                    idx ^= stereo as usize;
                }
            }
            AV_CODEC_ID_WADY_DPCM => {
                let mut idx = 0usize;
                while pos < out {
                    let n = br.byte();
                    if n & 0x80 != 0 {
                        self.sample[idx] = sign_extend(i32::from(n & 0x7f) << 9, 16);
                    } else {
                        self.sample[idx] = self.sample[idx].wrapping_add(
                            self.scale
                                .wrapping_mul(i32::from(WADY_TABLE[(n & 0x7f) as usize])),
                        );
                    }
                    out16[pos] = clip_int16(self.sample[idx]) as i16;
                    pos += 1;
                    idx ^= stereo as usize;
                }
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        let bytes: Vec<u8> = if self.sample_fmt == AV_SAMPLE_FMT_U8 {
            out8
        } else {
            out16.iter().flat_map(|v| v.to_le_bytes()).collect()
        };

        let mut frame = AVFrame::new();
        frame.format = self.sample_fmt;
        frame.nb_samples = nb_samples as i32;
        frame.sample_rate = self.sample_rate;
        frame.ch_layout = self.ch_layout.clone();
        frame.linesize[0] = bytes.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        Ok(Some(frame))
    }
}

impl Decoder for DpcmDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // C: if (ch_layout.nb_channels < 1 || > 2) return AVERROR(EINVAL);
        if !(1..=2).contains(&par.ch_layout.nb_channels) {
            return Err(rustmpeg_util::error::averror(22));
        }
        self.channels = par.ch_layout.nb_channels;
        self.sample_rate = par.sample_rate;
        self.ch_layout = AVChannelLayout {
            order: 1, // AV_CHANNEL_ORDER_NATIVE
            nb_channels: self.channels,
            mask: if self.channels == 2 { 0x3 } else { 0x4 },
            map: Vec::new(),
        };
        self.sample = [0; 2];

        match self.codec_id {
            AV_CODEC_ID_ROQ_DPCM => {
                for i in 0..128usize {
                    let square = (i * i) as i16;
                    self.array[i] = square;
                    self.array[i + 128] = -square;
                }
            }
            AV_CODEC_ID_SOL_DPCM => match par.codec_tag {
                1 => {
                    self.sol_table = SolTable::Old;
                    self.sample = [0x80, 0x80];
                }
                2 => {
                    self.sol_table = SolTable::New;
                    self.sample = [0x80, 0x80];
                }
                3 => {
                    self.sol_table = SolTable::Sixteen;
                }
                _ => return Err(-1),
            },
            AV_CODEC_ID_SDX2_DPCM => {
                for i in -128i32..128 {
                    let square = (i * i * 2) as i16;
                    self.array[(i + 128) as usize] = if i < 0 {
                        (-i32::from(square)) as i16
                    } else {
                        square
                    };
                }
            }
            AV_CODEC_ID_CBD2_DPCM => {
                for i in -128i32..128 {
                    let cube = (i * i * i / 64) as i16;
                    self.array[(i + 128) as usize] = cube;
                }
            }
            AV_CODEC_ID_GREMLIN_DPCM => {
                let mut delta = 0i32;
                let mut code = 64i32;
                let mut step = 45i32;
                self.array[0] = 0;
                for i in 0..127usize {
                    delta += code >> 5;
                    code += step;
                    step += 2;
                    self.array[i * 2 + 1] = delta as i16;
                    self.array[i * 2 + 2] = (-delta) as i16;
                }
                self.array[255] = (delta + (code >> 5)) as i16;
            }
            AV_CODEC_ID_WADY_DPCM => {
                self.scale = if !par.extradata.is_empty() {
                    i32::from(par.extradata[0])
                } else {
                    1
                };
            }
            _ => {}
        }

        self.sample_fmt = if self.codec_id == AV_CODEC_ID_SOL_DPCM && par.codec_tag != 3 {
            AV_SAMPLE_FMT_U8
        } else {
            AV_SAMPLE_FMT_S16
        };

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
                if let Some(f) = self.decode(pkt.data())? {
                    self.queue.push_back(f);
                }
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
        // C `dpcm_flush`: reset the previous samples, keep the tables.
        self.sample = [0; 2];
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        match self.codec_id {
            AV_CODEC_ID_ROQ_DPCM => "roq_dpcm",
            AV_CODEC_ID_INTERPLAY_DPCM => "interplay_dpcm",
            AV_CODEC_ID_XAN_DPCM => "xan_dpcm",
            AV_CODEC_ID_SOL_DPCM => "sol_dpcm",
            AV_CODEC_ID_SDX2_DPCM => "sdx2_dpcm",
            AV_CODEC_ID_GREMLIN_DPCM => "gremlin_dpcm",
            AV_CODEC_ID_DERF_DPCM => "derf_dpcm",
            AV_CODEC_ID_WADY_DPCM => "wady_dpcm",
            AV_CODEC_ID_CBD2_DPCM => "cbd2_dpcm",
            _ => "dpcm",
        }
    }
}
