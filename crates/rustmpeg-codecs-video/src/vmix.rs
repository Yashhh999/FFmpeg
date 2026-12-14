//! vMix Video decoder - port of vmixdec.c.

use crate::idct::idct_put;
use rustmpeg_bitstream::golomb::get_ue_golomb_long;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VMIX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const QUALITY: [u8; 104] = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    64, 63, 62, 61, 60, 59, 58, 57, 56, 55,
    54, 53, 52, 51, 50, 49, 48, 47, 46, 45,
    44, 43, 42, 41, 40, 39, 38, 37, 36, 35,
    34, 33, 32, 31, 30, 29, 28, 27, 26, 25,
    24, 23, 22, 21, 20, 19, 18, 17, 16, 15,
    14, 13, 12, 11, 10, 9, 8, 7, 6, 5,
    4, 3, 2, 1,
];
const QUANT: [u8; 64] = [
    16, 16, 19, 22, 22, 26, 26, 27,
    16, 16, 22, 22, 26, 27, 27, 29,
    19, 22, 26, 26, 27, 29, 29, 35,
    22, 24, 27, 27, 29, 32, 34, 38,
    26, 27, 29, 29, 32, 35, 38, 46,
    27, 29, 34, 34, 35, 40, 46, 56,
    29, 34, 34, 37, 40, 48, 56, 69,
    34, 37, 38, 40, 48, 58, 69, 83,
];
const ZIGZAG: [usize; 64] = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63];

fn get_se_golomb(gb: &mut GetBitContext) -> i32 {
    let buf = get_ue_golomb_long(gb) as u32;
    let sign = (buf & 1) as i32 - 1;
    (((buf >> 1) as i32) ^ !sign)
}

#[derive(Debug, Default)]
pub struct VmixDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl VmixDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_dcac(
        dc_gb: &mut GetBitContext,
        ac_gb: &mut GetBitContext,
        dc_run: &mut u32,
        ac_run: &mut u32,
        planes: &mut [Vec<u8>; 3],
        strides: [usize; 3],
        width: i32,
        by: usize,
        plane: usize,
        factors: &[i16; 64],
        lshift: i32,
    ) -> Result<(), i32> {
        let add: i32 = if plane == 0 { 1024 } else { 0 };
        let mut dc: u32 = 0;
        let mut dc_v: i32 = 0;
        for yy in 0..2 {
            for xx in (0..width as usize).step_by(8) {
                let mut block = [0i32; 64];
                if *dc_run > 0 {
                    *dc_run -= 1;
                } else {
                    if dc_gb.bits_left() < 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    dc_v = get_se_golomb(dc_gb);
                    dc = dc.wrapping_add(dc_v as u32);
                    if dc_v == 0 {
                        *dc_run = get_ue_golomb_long(dc_gb);
                    }
                }
                let _ = dc_v;
                for n in 0..64 {
                    if *ac_run > 0 {
                        *ac_run -= 1;
                        continue;
                    }
                    if ac_gb.bits_left() < 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let ac_v = get_se_golomb(ac_gb);
                    let i = ZIGZAG[n];
                    block[i] = (((ac_v as u32).wrapping_mul(factors[i] as u32)) >> 4) as i32;
                    if ac_v == 0 {
                        *ac_run = get_ue_golomb_long(ac_gb);
                    }
                }
                block[0] = (((dc << lshift).wrapping_add(add as u32)) as i32);
                let dst_off = (by + yy * 8) * strides[plane] + xx;
                let block16: Vec<i16> = block.iter().map(|&v| v.clamp(i16::MIN as i32, i16::MAX as i32) as i16).collect();
                idct_put(&mut planes[plane][dst_off..], strides[plane], &block16);
            }
        }
        Ok(())
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() <= 7 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut lshift = 0u32;
        let offset0 = 2 + data[0] as usize;
        if offset0 == 5 {
            lshift = data[1] as u32;
        } else if offset0 != 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        if lshift > 31 {
            return Err(AVERROR_INVALIDDATA);
        }
        let q = QUALITY[(data[offset0 - 2] as usize).min(QUALITY.len() - 1)] as i32;
        let mut factors = [0i16; 64];
        for n in 0..64 {
            factors[n] = QUANT[n] as i16 * q as i16;
        }
        let nb_slices = ((self.height + 15) / 16) as usize;
        let mut offset = offset0;
        let mut dc_parts: Vec<(usize, usize)> = Vec::new();
        for _ in 0..nb_slices {
            if offset + 4 > data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let slice_size = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()) as usize;
            if slice_size > data.len() || data.len() - slice_size - 4 < offset {
                return Err(AVERROR_INVALIDDATA);
            }
            dc_parts.push((offset + 4, slice_size));
            offset += slice_size + 4;
        }
        let mut ac_parts: Vec<(usize, usize)> = Vec::new();
        for _ in 0..nb_slices {
            if offset + 4 > data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let slice_size = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()) as usize;
            if slice_size > data.len() || data.len() - slice_size - 4 < offset {
                return Err(AVERROR_INVALIDDATA);
            }
            ac_parts.push((offset + 4, slice_size));
            offset += slice_size + 4;
        }
        let coded_w = ((self.width + 15) / 16 * 16) as usize;
        let coded_h = ((self.height + 15) / 16 * 16) as usize;
        let cw = (coded_w / 2) as usize;
        let ch = coded_h as usize; // YUV422P chroma height == luma height
        let mut planes: [Vec<u8>; 3] = [vec![0u8; coded_w * coded_h], vec![0u8; cw * ch], vec![0u8; cw * ch]];
        let strides = [coded_w, cw, cw];
        for (n, &(dc_off, dc_size)) in dc_parts.iter().enumerate() {
            let (ac_off, ac_size) = ac_parts[n];
            let mut dc_gb = GetBitContext::init_get_bits(&data[dc_off..dc_off + dc_size]);
            let mut ac_gb = GetBitContext::init_get_bits(&data[ac_off..ac_off + ac_size]);
            let mut dc_run = 0u32;
            let mut ac_run = 0u32;
            for p in 0..3 {
                let w = if p == 0 { coded_w as i32 } else { (coded_w / 2) as i32 };
                Self::decode_dcac(&mut dc_gb, &mut ac_gb, &mut dc_run, &mut ac_run, &mut planes, strides, w, n * 16, p, &factors, lshift as i32)?;
                if dc_gb.bits_left() < 0 || ac_gb.bits_left() < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                dc_gb.align_get_bits();
                ac_gb.align_get_bits();
            }
            if dc_gb.bits_left() > 0 || ac_gb.bits_left() > 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = 5;
        frame.buf[0] = Some(AVBuffer::from_bytes(&planes[0]));
        frame.buf[1] = Some(AVBuffer::from_bytes(&planes[1]));
        frame.buf[2] = Some(AVBuffer::from_bytes(&planes[2]));
        frame.linesize[0] = coded_w as i32;
        frame.linesize[1] = cw as i32;
        frame.linesize[2] = cw as i32;
        Ok(frame)
    }
}

impl Decoder for VmixDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        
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
                let f = self.decode(pkt.data())?;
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VMIX
    }
    fn name(&self) -> &'static str {
        "vmix"
    }
}
