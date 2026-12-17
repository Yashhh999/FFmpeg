//! SBC decoder - port of sbcdec.c + sbc.c (release/9.1).

use crate::sbc_tables::*;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SBC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::crc::{av_crc, av_crc_get_table, AvCrcId};
use rustmpeg_util::AVERROR_INVALIDDATA;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF};
use std::collections::VecDeque;

pub(crate) fn sbc_crc8(data: &[u8], bit_len: usize) -> u8 {
    let byte_length = bit_len >> 3;
    let bit_length = bit_len & 7;
    let table = av_crc_get_table(AvCrcId::Crc8Ebu).unwrap();
    let mut crc = av_crc(table, 0x0F, &data[..byte_length]) as u8;
    if bit_length > 0 {
        let mut bits = data[byte_length];
        let mut bl = bit_length as i32;
        while bl > 0 {
            bl -= 1;
            let mask = (bits ^ crc) as i8;
            crc = (crc << 1) ^ (((mask >> 7) & 1) as u8 * 0x1D);
            bits <<= 1;
        }
    }
    crc
}

#[derive(Clone, Copy)]
struct Frame {
    frequency: i32,
    blocks: i32,
    mode: i32, // 0 mono 1 dual 2 stereo 3 joint
    channels: i32,
    allocation: i32, // 0 loudness 1 snr
    subbands: i32,
    bitpool: i32,
    joint: u8,
    scale_factor: [[u32; 8]; 2],
    sb_sample: [[[i32; 8]; 2]; 16],
}

impl Default for Frame {
    fn default() -> Self {
        Self {
            frequency: 0,
            blocks: 0,
            mode: 0,
            channels: 0,
            allocation: 0,
            subbands: 0,
            bitpool: 0,
            joint: 0,
            scale_factor: [[0; 8]; 2],
            sb_sample: [[[0; 8]; 2]; 16],
        }
    }
}

fn bitneed_calc(frame: &Frame, ch: usize, sb: usize) -> i32 {
    if frame.allocation == 1 {
        frame.scale_factor[ch][sb] as i32
    } else {
        let sf = frame.scale_factor[ch][sb] as i32;
        if sf == 0 {
            -5
        } else {
            let off = if frame.subbands == 4 {
                SBC_OFFSET4[frame.frequency as usize][sb]
            } else {
                SBC_OFFSET8[frame.frequency as usize][sb]
            };
            let loudness = sf - off;
            if loudness > 0 {
                loudness / 2
            } else {
                loudness
            }
        }
    }
}

fn calculate_bits(frame: &Frame) -> [[i32; 8]; 2] {
    let subbands = frame.subbands as usize;
    let mut bits = [[0i32; 8]; 2];
    if frame.mode == 0 || frame.mode == 1 {
        for ch in 0..frame.channels as usize {
            let mut bitneed = [0i32; 8];
            let mut max_bitneed = 0i32;
            for sb in 0..subbands {
                bitneed[sb] = bitneed_calc(frame, ch, sb);
                if bitneed[sb] > max_bitneed {
                    max_bitneed = bitneed[sb];
                }
            }
            let mut bitcount = 0i32;
            let mut slicecount = 0i32;
            let mut bitslice = max_bitneed + 1;
            loop {
                bitslice -= 1;
                bitcount += slicecount;
                slicecount = 0;
                for sb in 0..subbands {
                    if bitneed[sb] > bitslice + 1 && bitneed[sb] < bitslice + 16 {
                        slicecount += 1;
                    } else if bitneed[sb] == bitslice + 1 {
                        slicecount += 2;
                    }
                }
                if bitcount + slicecount >= frame.bitpool {
                    break;
                }
            }
            if bitcount + slicecount == frame.bitpool {
                bitcount += slicecount;
                bitslice -= 1;
            }
            for sb in 0..subbands {
                if bitneed[sb] < bitslice + 2 {
                    bits[ch][sb] = 0;
                } else {
                    bits[ch][sb] = (bitneed[sb] - bitslice).min(16);
                }
            }
            for sb in 0..subbands {
                if bitcount >= frame.bitpool {
                    break;
                }
                if bits[ch][sb] >= 2 && bits[ch][sb] < 16 {
                    bits[ch][sb] += 1;
                    bitcount += 1;
                } else if bitneed[sb] == bitslice + 1 && frame.bitpool > bitcount + 1 {
                    bits[ch][sb] = 2;
                    bitcount += 2;
                }
            }
            for sb in 0..subbands {
                if bitcount >= frame.bitpool {
                    break;
                }
                if bits[ch][sb] < 16 {
                    bits[ch][sb] += 1;
                    bitcount += 1;
                }
            }
        }
    } else {
        // stereo / joint: bitneed over both channels, shared bitcount
        let mut bitneed = [[0i32; 8]; 2];
        let mut max_bitneed = 0i32;
        for ch in 0..2 {
            for sb in 0..subbands {
                bitneed[ch][sb] = bitneed_calc(frame, ch, sb);
                if bitneed[ch][sb] > max_bitneed {
                    max_bitneed = bitneed[ch][sb];
                }
            }
        }
        let mut bitcount = 0i32;
        let mut slicecount = 0i32;
        let mut bitslice = max_bitneed + 1;
        loop {
            bitslice -= 1;
            bitcount += slicecount;
            slicecount = 0;
            for ch in 0..2 {
                for sb in 0..subbands {
                    if bitneed[ch][sb] > bitslice + 1 && bitneed[ch][sb] < bitslice + 16 {
                        slicecount += 1;
                    } else if bitneed[ch][sb] == bitslice + 1 {
                        slicecount += 2;
                    }
                }
            }
            if bitcount + slicecount >= frame.bitpool {
                break;
            }
        }
        if bitcount + slicecount == frame.bitpool {
            bitcount += slicecount;
            bitslice -= 1;
        }
        for ch in 0..2 {
            for sb in 0..subbands {
                if bitneed[ch][sb] < bitslice + 2 {
                    bits[ch][sb] = 0;
                } else {
                    bits[ch][sb] = (bitneed[ch][sb] - bitslice).min(16);
                }
            }
        }
        for sb in 0..subbands {
            if bitcount >= frame.bitpool {
                break;
            }
            for ch in 0..2 {
                if bitcount >= frame.bitpool {
                    break;
                }
                if bits[ch][sb] >= 2 && bits[ch][sb] < 16 {
                    bits[ch][sb] += 1;
                    bitcount += 1;
                } else if bitneed[ch][sb] == bitslice + 1 && frame.bitpool > bitcount + 1 {
                    bits[ch][sb] = 2;
                    bitcount += 2;
                }
            }
        }
        for sb in 0..subbands {
            if bitcount >= frame.bitpool {
                break;
            }
            for ch in 0..2 {
                if bitcount >= frame.bitpool {
                    break;
                }
                if bits[ch][sb] < 16 {
                    bits[ch][sb] += 1;
                    bitcount += 1;
                }
            }
        }
    }
    bits
}

pub struct SbcDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    v: [[i32; 170]; 2],
    offset: [[i32; 16]; 2],
    frame: Frame,
}

impl Default for SbcDecoder {
    fn default() -> Self {
        let mut offset = [[0i32; 16]; 2];
        for ch in 0..2 {
            for i in 0..16 {
                offset[ch][i] = (10 * i + 10) as i32;
            }
        }
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            v: [[0; 170]; 2],
            offset,
            frame: Frame::default(),
        }
    }
}

impl SbcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn unpack(&mut self, data: &[u8]) -> Result<usize, i32> {
        let mut fr = Frame::default();
        if data.len() < 4 {
            return Err(-1);
        }
        if data[0] == 0xAD {
            if data[1] != 0 || data[2] != 0 {
                return Err(-2);
            }
            fr.frequency = 0;
            fr.blocks = 15;
            fr.allocation = 0;
            fr.mode = 0;
            fr.channels = 1;
            fr.subbands = 8;
            fr.bitpool = 26;
        } else if data[0] == 0x9C {
            fr.frequency = ((data[1] >> 6) & 0x03) as i32;
            fr.blocks = 4 * (((data[1] >> 4) & 0x03) as i32) + 4;
            fr.mode = ((data[1] >> 2) & 0x03) as i32;
            fr.channels = if fr.mode == 0 { 1 } else { 2 };
            fr.allocation = ((data[1] >> 1) & 0x01) as i32;
            fr.subbands = if data[1] & 0x01 != 0 { 8 } else { 4 };
            fr.bitpool = data[2] as i32;
            if (fr.mode == 0 || fr.mode == 1) && fr.bitpool > 16 * fr.subbands {
                return Err(-4);
            }
            if (fr.mode == 2 || fr.mode == 3) && fr.bitpool > 32 * fr.subbands {
                return Err(-4);
            }
        } else {
            return Err(-2);
        }
        let mut consumed: usize = 32;
        let mut crc_header = [0u8; 11];
        crc_header[0] = data[1];
        crc_header[1] = data[2];
        let mut crc_pos: usize = 16;
        if fr.mode == 3 {
            if data.len() * 8 < consumed + fr.subbands as usize {
                return Err(-1);
            }
            fr.joint = 0;
            for sb in 0..(fr.subbands - 1) {
                fr.joint |= (((data[4] >> (7 - sb)) & 0x01) << sb) as u8;
            }
            if fr.subbands == 4 {
                crc_header[crc_pos / 8] = data[4] & 0xF0;
            } else {
                crc_header[crc_pos / 8] = data[4];
            }
            consumed += fr.subbands as usize;
            crc_pos += fr.subbands as usize;
        }
        if data.len() * 8 < consumed + (4 * fr.subbands * fr.channels) as usize {
            return Err(-1);
        }
        for ch in 0..fr.channels as usize {
            for sb in 0..fr.subbands as usize {
                let v = (data[consumed >> 3] >> (4 - (consumed & 0x7))) & 0x0F;
                fr.scale_factor[ch][sb] = v as u32;
                crc_header[crc_pos >> 3] |= v << (4 - (crc_pos & 0x7));
                consumed += 4;
                crc_pos += 4;
            }
        }
        if data[3] != sbc_crc8(&crc_header, crc_pos) {
            return Err(-3);
        }
        let bits = calculate_bits(&fr);
        let mut levels = [[0u32; 8]; 2];
        for ch in 0..fr.channels as usize {
            for sb in 0..fr.subbands as usize {
                levels[ch][sb] = (1u32 << bits[ch][sb]) - 1;
            }
        }
        for blk in 0..fr.blocks as usize {
            for ch in 0..fr.channels as usize {
                for sb in 0..fr.subbands as usize {
                    if levels[ch][sb] == 0 {
                        fr.sb_sample[blk][ch][sb] = 0;
                        continue;
                    }
                    let shift = fr.scale_factor[ch][sb] + 1 + 2;
                    let mut audio_sample: u32 = 0;
                    for bit in 0..bits[ch][sb] {
                        if consumed > data.len() * 8 {
                            return Err(-1);
                        }
                        if (data[consumed >> 3] >> (7 - (consumed & 0x7))) & 0x01 != 0 {
                            audio_sample |= 1 << (bits[ch][sb] - bit - 1);
                        }
                        consumed += 1;
                    }
                    fr.sb_sample[blk][ch][sb] = ((((audio_sample as u64) << 1 | 1) << shift) / levels[ch][sb] as u64) as i32
                        - (1i32 << shift);
                }
            }
        }
        if fr.mode == 3 {
            for blk in 0..fr.blocks as usize {
                for sb in 0..fr.subbands as usize {
                    if fr.joint & (0x01 << sb) != 0 {
                        let temp = fr.sb_sample[blk][0][sb] + fr.sb_sample[blk][1][sb];
                        fr.sb_sample[blk][1][sb] = fr.sb_sample[blk][0][sb] - fr.sb_sample[blk][1][sb];
                        fr.sb_sample[blk][0][sb] = temp;
                    }
                }
            }
        }
        if consumed & 0x7 != 0 {
            consumed += 8 - (consumed & 0x7);
        }
        self.frame = fr;
        Ok(consumed >> 3)
    }

    fn synthesize_four(&mut self, ch: usize, blk: usize, out: &mut [i16]) {
        let stride_samples = 8;
        for i in 0..8 {
            self.offset[ch][i] -= 1;
            if self.offset[ch][i] < 0 {
                self.offset[ch][i] = 79;
                let src: Vec<i32> = self.v[ch][0..9].to_vec();
                self.v[ch][80..89].copy_from_slice(&src);
            }
            let s0 = self.frame.sb_sample[blk][ch][0];
            let s1 = self.frame.sb_sample[blk][ch][1];
            let s2 = self.frame.sb_sample[blk][ch][2];
            let s3 = self.frame.sb_sample[blk][ch][3];
            let row = SYNMATRIX4[i];
            let val = ((row[0] as i64 * s0 as i64 + row[1] as i64 * s1 as i64 + row[2] as i64 * s2 as i64 + row[3] as i64 * s3 as i64) >> 15) as i32;
            self.v[ch][self.offset[ch][i] as usize] = val;
        }
        for i in 0..4 {
            let k = (i + 4) & 0xF;
            let idx = i * 5;
            let oi = self.offset[ch][i] as usize;
            let ok = self.offset[ch][k] as usize;
            let sum = (self.v[ch][oi] as i64 * SBC_PROTO_4_40M0[idx] as i64
                + self.v[ch][ok + 1] as i64 * SBC_PROTO_4_40M1[idx] as i64
                + self.v[ch][oi + 2] as i64 * SBC_PROTO_4_40M0[idx + 1] as i64
                + self.v[ch][ok + 3] as i64 * SBC_PROTO_4_40M1[idx + 1] as i64
                + self.v[ch][oi + 4] as i64 * SBC_PROTO_4_40M0[idx + 2] as i64
                + self.v[ch][ok + 5] as i64 * SBC_PROTO_4_40M1[idx + 2] as i64
                + self.v[ch][oi + 6] as i64 * SBC_PROTO_4_40M0[idx + 3] as i64
                + self.v[ch][ok + 7] as i64 * SBC_PROTO_4_40M1[idx + 3] as i64
                + self.v[ch][oi + 8] as i64 * SBC_PROTO_4_40M0[idx + 4] as i64
                + self.v[ch][ok + 9] as i64 * SBC_PROTO_4_40M1[idx + 4] as i64)
                >> 15;
            out[blk * 4 + i] = sum.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        }
    }

    fn synthesize_eight(&mut self, ch: usize, blk: usize, out: &mut [i16]) {
        for i in 0..16 {
            self.offset[ch][i] -= 1;
            if self.offset[ch][i] < 0 {
                self.offset[ch][i] = 159;
                let src: Vec<i32> = self.v[ch][0..9].to_vec();
                self.v[ch][160..169].copy_from_slice(&src);
            }
            let row = SYNMATRIX8[i];
            let mut acc: i64 = 0;
            for sb in 0..8 {
                acc += row[sb] as i64 * self.frame.sb_sample[blk][ch][sb] as i64;
            }
            self.v[ch][self.offset[ch][i] as usize] = (acc >> 15) as i32;
        }
        for i in 0..8 {
            let k = (i + 8) & 0xF;
            let idx = i * 5;
            let oi = self.offset[ch][i] as usize;
            let ok = self.offset[ch][k] as usize;
            let sum = (self.v[ch][oi] as i64 * SBC_PROTO_8_80M0[idx] as i64
                + self.v[ch][ok + 1] as i64 * SBC_PROTO_8_80M1[idx] as i64
                + self.v[ch][oi + 2] as i64 * SBC_PROTO_8_80M0[idx + 1] as i64
                + self.v[ch][ok + 3] as i64 * SBC_PROTO_8_80M1[idx + 1] as i64
                + self.v[ch][oi + 4] as i64 * SBC_PROTO_8_80M0[idx + 2] as i64
                + self.v[ch][ok + 5] as i64 * SBC_PROTO_8_80M1[idx + 2] as i64
                + self.v[ch][oi + 6] as i64 * SBC_PROTO_8_80M0[idx + 3] as i64
                + self.v[ch][ok + 7] as i64 * SBC_PROTO_8_80M1[idx + 3] as i64
                + self.v[ch][oi + 8] as i64 * SBC_PROTO_8_80M0[idx + 4] as i64
                + self.v[ch][ok + 9] as i64 * SBC_PROTO_8_80M1[idx + 4] as i64)
                >> 15;
            out[blk * 8 + i] = sum.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        }
    }
}

impl Decoder for SbcDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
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
                let flen = self.unpack(pkt.data())?;
                let _ = flen;
                let fr = self.frame;
                let nb = (fr.blocks * fr.subbands) as usize;
                let nch = fr.channels as usize;
                let mut planes: [Vec<i16>; 2] = [vec![0i16; nb], vec![0i16; nb]];
                for ch in 0..nch {
                    for blk in 0..fr.blocks as usize {
                        if fr.subbands == 4 {
                            self.synthesize_four(ch, blk, &mut planes[ch]);
                        } else {
                            self.synthesize_eight(ch, blk, &mut planes[ch]);
                        }
                    }
                }
                let mut frame = AVFrame::new();
                frame.format = 1; // S16P? verified below (S16P enum value)
                frame.format = rustmpeg_util::av_get_sample_fmt("s16p");
                frame.nb_samples = nb as i32;
                for c in 0..nch {
                    let bytes: Vec<u8> = planes[c].iter().flat_map(|v| v.to_le_bytes()).collect();
                    frame.buf[c] = Some(AVBuffer::from_bytes(&bytes));
                    frame.linesize[c] = bytes.len() as i32;
                }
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_SBC
    }
    fn name(&self) -> &'static str {
        "sbc"
    }
}
