//! Uncompressed 4:2:2 10-bit (012v) decoder - port of
//! libavcodec/012v.c (release/9.1). Output YUV422P16.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_012V;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

#[derive(Debug)]
pub struct Zero12vDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    codec_tag: u32,
}

impl Default for Zero12vDecoder {
    fn default() -> Self {
        Self { queue: VecDeque::new(), flushed: false, opened: false, width: 0, height: 0, codec_tag: 0 }
    }
}

impl Zero12vDecoder {
    #[must_use]
    pub fn new() -> Self { Self::default() }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        if width <= 1 || height == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut stride = width * 8 / 3;
        if self.codec_tag == mktag(b'0', b'1', b'2', b'v') as u32
            && height > 0
            && data.len() % height == 0
            && data.len() / height * 3 >= width * 8
        {
            stride = data.len() / height;
        }
        if data.len() < height * stride {
            return Err(AVERROR_INVALIDDATA);
        }
        let cw = (width + 1) / 2;
        let mut py = vec![0u16; width * height];
        let mut pu = vec![0u16; cw * height];
        let mut pv = vec![0u16; cw * height];
        for line in 0..height {
            let y_temp = [0x8000u16; 6];
            let u_temp = [0x8000u16; 3];
            let v_temp = [0x8000u16; 3];
            let line_start = line * stride;
            let line_end = line_start + stride;
            let mut src = line_start;
            let (mut yi, mut ui, mut vi) = (line * width, line * cw, line * cw);
            let mut x = 0usize;
            while x < width {
                // C: if remainder <6 or <16 bytes left in line, redirect writes to temp arrays
                let use_temp = width - x < 6 || line_end.saturating_sub(src) < 16;
                if line_end.saturating_sub(src) < 4 {
                    break;
                }
                if width - x < 6 || line_end.saturating_sub(src) < 16 {
                    // temp path: decode 4 words into temp slot order, then tail-copy handles remainder.
                    // To keep semantics: run the same unpack into temp buffers.
                    let mut yt = y_temp;
                    let mut ut = u_temp;
                    let mut vt = v_temp;
                    let mut t = le32(data, src);
                    src += 4;
                    ut[0] = ((t << 6) & 0xFFC0) as u16;
                    yt[0] = ((t >> 4) & 0xFFC0) as u16;
                    vt[0] = ((t >> 14) & 0xFFC0) as u16;
                    if line_end.saturating_sub(src) >= 4 {
                        t = le32(data, src);
                        src += 4;
                        yt[1] = ((t << 6) & 0xFFC0) as u16;
                        ut[1] = ((t >> 4) & 0xFFC0) as u16;
                        yt[2] = ((t >> 14) & 0xFFC0) as u16;
                    }
                    if line_end.saturating_sub(src) >= 4 {
                        t = le32(data, src);
                        src += 4;
                        vt[1] = ((t << 6) & 0xFFC0) as u16;
                        yt[3] = ((t >> 4) & 0xFFC0) as u16;
                        ut[2] = ((t >> 14) & 0xFFC0) as u16;
                    }
                    if line_end.saturating_sub(src) >= 4 {
                        t = le32(data, src);
                        src += 4;
                        yt[4] = ((t << 6) & 0xFFC0) as u16;
                        vt[2] = ((t >> 4) & 0xFFC0) as u16;
                        yt[5] = ((t >> 14) & 0xFFC0) as u16;
                    }
                    // tail copy below will copy temps for remaining width
                    let rem = width - x;
                    for i in 0..rem.min(6) {
                        py[yi + i] = yt[i];
                    }
                    let crem = (rem + 1) / 2;
                    for i in 0..crem.min(3) {
                        pu[ui + i] = ut[i];
                        pv[vi + i] = vt[i];
                    }
                    x = width;
                    break;
                }
                // full group of 6
                let mut t = le32(data, src);
                src += 4;
                pu[ui] = ((t << 6) & 0xFFC0) as u16;
                ui += 1;
                py[yi] = ((t >> 4) & 0xFFC0) as u16;
                yi += 1;
                pv[vi] = ((t >> 14) & 0xFFC0) as u16;
                vi += 1;
                if line_end.saturating_sub(src) < 4 { break; }
                t = le32(data, src);
                src += 4;
                py[yi] = ((t << 6) & 0xFFC0) as u16;
                yi += 1;
                pu[ui] = ((t >> 4) & 0xFFC0) as u16;
                ui += 1;
                py[yi] = ((t >> 14) & 0xFFC0) as u16;
                yi += 1;
                if line_end.saturating_sub(src) < 4 { break; }
                t = le32(data, src);
                src += 4;
                pv[vi] = ((t << 6) & 0xFFC0) as u16;
                vi += 1;
                py[yi] = ((t >> 4) & 0xFFC0) as u16;
                yi += 1;
                pu[ui] = ((t >> 14) & 0xFFC0) as u16;
                ui += 1;
                if line_end.saturating_sub(src) < 4 { break; }
                t = le32(data, src);
                src += 4;
                py[yi] = ((t << 6) & 0xFFC0) as u16;
                yi += 1;
                pv[vi] = ((t >> 4) & 0xFFC0) as u16;
                vi += 1;
                py[yi] = ((t >> 14) & 0xFFC0) as u16;
                yi += 1;
                x += 6;
            }
            if x < width {
                // tail: C copies y_temp/u_temp/v_temp (0x8000 defaults, or last temp group)
                let rem = width - x;
                for i in 0..rem {
                    py[line * width + x + i] = 0x8000;
                }
                let crem = (rem + 1) / 2;
                for i in 0..crem {
                    pu[line * cw + x / 2 + i] = 0x8000;
                    pv[line * cw + x / 2 + i] = 0x8000;
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = 47; // YUV422P16LE
        let to_bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        frame.buf[0] = Some(AVBuffer::from_bytes(&to_bytes(&py)));
        frame.linesize[0] = (width * 2) as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&to_bytes(&pu)));
        frame.linesize[1] = (cw * 2) as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&to_bytes(&pv)));
        frame.linesize[2] = (cw * 2) as i32;
        Ok(frame)
    }
}

impl Decoder for Zero12vDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.codec_tag = par.codec_tag;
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
                let f = self.decode_frame_inner(pkt.data())?;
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
        AV_CODEC_ID_012V
    }
    fn name(&self) -> &'static str {
        "012v"
    }
}
