//! Intel Indeo 2 decoder - port of libavcodec/indeo2.c (release/9.1).

use crate::indeo2_tables::{IR2_DELTA_TABLE, IR2_TAB};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_INDEO2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

fn ir2_vlc() -> &'static VlcTable {
    static T: OnceLock<VlcTable> = OnceLock::new();
    T.get_or_init(|| {
        // VLC_INIT_STATIC_TABLE_FROM_LENGTHS(..., OUTPUT_LE): canonical
        // assignment aligning the running code to each entry's depth
        // (ff_vlc_init_from_lengths), stored bit-reversed for LE lookup.
        let mut bits: Vec<u8> = Vec::new();
        let mut codes: Vec<u32> = Vec::new();
        let mut syms: Vec<i32> = Vec::new();
        let mut code: u64 = 0;
        let mut prev_len: i32 = 0;
        for &(sym, len) in IR2_TAB.iter() {
            let d = len as i32;
            if d > prev_len {
                code <<= (d - prev_len) as u32;
            } else if d < prev_len {
                code >>= (prev_len - d) as u32;
            }
            let rev = (code as u32).reverse_bits() >> (32 - d as u32);
            bits.push(len);
            codes.push(rev);
            syms.push(sym as i32);
            code += 1;
            prev_len = d;
        }
        VlcTable::init_sparse_le(14, &bits, &codes, Some(&syms)).unwrap()
    })
}

#[derive(Debug, Default)]
pub struct Indeo2Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    prev_y: Vec<u8>,
    prev_u: Vec<u8>,
    prev_v: Vec<u8>,
    prev_w: i32,
    prev_h: i32,
}

impl Indeo2Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_plane(
        gb: &mut GetBitContext,
        width: i32,
        height: i32,
        dst: &mut [u8],
        pitch: i32,
        table: &[u8; 256],
        inter: bool,
    ) -> Result<(), i32> {
        if width & 1 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let tab = ir2_vlc();
        let w = width as usize;
        let pitch_u = pitch as usize;
        if !inter {
            if (width * height) / (2 * (143 - 0x7F)) > gb.bits_left() {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut out = 0usize;
            while out < w {
                let c = tab.get_vlc2_le(gb);
                if c >= 0x80 {
                    let c = (c - 0x7F) as usize;
                    if out + c * 2 > w {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for _ in 0..c * 2 {
                        dst[out] = 0x80;
                        out += 1;
                    }
                } else {
                    if c <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    dst[out] = table[(c as usize) * 2];
                    dst[out + 1] = table[(c as usize) * 2 + 1];
                    out += 2;
                }
            }
            for j in 1..height as usize {
                let base = j * pitch_u;
                let prev_base = (j - 1) * pitch_u;
                let mut out = 0usize;
                while out < w {
                    if gb.bits_left() <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let c = tab.get_vlc2_le(gb);
                    if c >= 0x80 {
                        let c = (c - 0x7F) as usize;
                        if out + c * 2 > w {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        for _ in 0..c * 2 {
                            dst[base + out] = dst[prev_base + out];
                            out += 1;
                        }
                    } else {
                        if c <= 0 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let t = dst[prev_base + out] as i32 + (table[(c as usize) * 2] as i32 - 128);
                        dst[base + out] = t.clamp(0, 255) as u8;
                        out += 1;
                        let t = dst[prev_base + out] as i32 + (table[(c as usize) * 2 + 1] as i32 - 128);
                        dst[base + out] = t.clamp(0, 255) as u8;
                        out += 1;
                    }
                }
            }
        } else {
            for j in 0..height as usize {
                let base = j * pitch_u;
                let mut out = 0usize;
                while out < w {
                    if gb.bits_left() <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let c = tab.get_vlc2_le(gb);
                    if c >= 0x80 {
                        out += ((c - 0x7F) as usize) * 2;
                        if out > w {
                            return Err(AVERROR_INVALIDDATA);
                        }
                    } else {
                        if c <= 0 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let t = dst[base + out] as i32 + (((table[(c as usize) * 2] as i32 - 128) * 3) >> 2);
                        dst[base + out] = t.clamp(0, 255) as u8;
                        out += 1;
                        let t = dst[base + out] as i32 + (((table[(c as usize) * 2 + 1] as i32 - 128) * 3) >> 2);
                        dst[base + out] = t.clamp(0, 255) as u8;
                        out += 1;
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8], width: i32, height: i32) -> Result<AVFrame, i32> {
        let start = 48usize;
        if start >= data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let decode_delta = data[18];
        let ltab = (data[0x22] & 3) as usize;
        let ctab = (data[0x22] >> 2) as usize;
        if ctab > 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        let cw = (width >> 2).max(0) as usize;
        let ch = (height >> 2).max(0) as usize;
        let w = width.max(0) as usize;
        let h = height.max(0) as usize;
        if self.prev_w != width || self.prev_h != height {
            self.prev_y = vec![0u8; w * h];
            self.prev_u = vec![0u8; cw * ch];
            self.prev_v = vec![0u8; cw * ch];
            self.prev_w = width;
            self.prev_h = height;
        }
        let mut y = self.prev_y.clone();
        let mut u = self.prev_u.clone();
        let mut v = self.prev_v.clone();
        let mut gb = GetBitContext::init_get_bits(&data[start..]);
        let inter = decode_delta == 0;
        Self::decode_plane(&mut gb, width, height, &mut y, width, &IR2_DELTA_TABLE[ltab], inter)?;
        Self::decode_plane(&mut gb, width >> 2, height >> 2, &mut v, (width >> 2).max(1), &IR2_DELTA_TABLE[ctab], inter)?;
        Self::decode_plane(&mut gb, width >> 2, height >> 2, &mut u, (width >> 2).max(1), &IR2_DELTA_TABLE[ctab], inter)?;
        self.prev_y = y.clone();
        self.prev_u = u.clone();
        self.prev_v = v.clone();
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = 6; // YUV410P
        frame.buf[0] = Some(AVBuffer::from_bytes(&y));
        frame.buf[1] = Some(AVBuffer::from_bytes(&u));
        frame.buf[2] = Some(AVBuffer::from_bytes(&v));
        frame.linesize[0] = width;
        frame.linesize[1] = width >> 2;
        frame.linesize[2] = width >> 2;
        Ok(frame)
    }
}

impl Decoder for Indeo2Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.prev_w = par.width;
        self.prev_h = par.height;
        let w = par.width.max(0) as usize;
        let h = par.height.max(0) as usize;
        let cw = (par.width >> 2).max(0) as usize;
        let ch = (par.height >> 2).max(0) as usize;
        self.prev_y = vec![0u8; w * h];
        self.prev_u = vec![0u8; cw * ch];
        self.prev_v = vec![0u8; cw * ch];
        let _ = ir2_vlc();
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
                let w = self.prev_w;
                let h = self.prev_h;
                let f = self.decode_frame_inner(pkt.data(), w, h)?;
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
        AV_CODEC_ID_INDEO2
    }
    fn name(&self) -> &'static str {
        "indeo2"
    }
}
