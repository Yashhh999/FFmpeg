//! CD Graphics decoder — port of `libavcodec/cdgraphics.c`
//! (300x216 PAL8 persistent frame, packet instructions).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CDGRAPHICS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const FW: usize = 300;
const FH: usize = 216;
const BORDER_W: usize = 6;
const BORDER_H: usize = 12;

/// CDG decoder.
#[derive(Debug)]
pub struct CdgDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    plane: Vec<u8>,
    pal: Vec<u8>,
    hscroll: i32,
    vscroll: i32,
    alpha: [u8; 16],
    cleared: bool,
}

impl Default for CdgDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            plane: Vec::new(),
            pal: Vec::new(),
            hscroll: 0,
            vscroll: 0,
            alpha: [0xFF; 16],
            cleared: false,
        }
    }
}

impl CdgDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn border_preset(&mut self, data: &[u8; 16]) {
        let color = data[0] & 0x0F;
        if data[1] & 0x0F == 0 {
            for y in 0..BORDER_H {
                self.plane[y * FW..y * FW + FW].fill(color);
            }
            for y in (FH - BORDER_H)..FH {
                self.plane[y * FW..y * FW + FW].fill(color);
            }
            for y in BORDER_H..(FH - BORDER_H) {
                self.plane[y * FW..y * FW + BORDER_W].fill(color);
                self.plane[y * FW + FW - BORDER_W..y * FW + FW].fill(color);
            }
        }
    }

    fn load_palette(&mut self, data: &[u8; 16], low: bool) {
        let off = if low { 0 } else { 8 };
        for i in 0..8 {
            let color = ((data[2 * i] as u32) << 6) + ((data[2 * i + 1] as u32) & 0x3F);
            let r = ((color >> 8) & 0xF) * 17;
            let g = ((color >> 4) & 0xF) * 17;
            let b = (color & 0xF) * 17;
            let v = ((self.alpha[i + off] as u32) << 24) | (r << 16) | (g << 8) | b;
            self.pal[(i + off) * 4..(i + off) * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    fn tile_block(&mut self, data: &[u8; 16], xor: bool) -> Result<(), i32> {
        let ri = ((data[2] & 0x1F) as usize) * 12 + self.vscroll as usize;
        let ci = ((data[3] & 0x3F) as usize) * 6 + self.hscroll as usize;
        if ri > FH - 12 || ci > FW - 6 {
            return Err(-22);
        }
        for y in 0..12 {
            for x in 0..6 {
                let mut color = if (data[4 + y] >> (5 - x)) & 1 == 0 {
                    data[0] & 0x0F
                } else {
                    data[1] & 0x0F
                } as usize;
                let ai = ci + x + FW * (ri + y);
                if xor {
                    color ^= self.plane[ai] as usize;
                }
                self.plane[ai] = color as u8;
            }
        }
        Ok(())
    }

    fn copy_rect(&mut self, out: &mut [u8], otx: i32, oty: i32, inp: &[u8], itx: i32, ity: i32, w: i32, h: i32) {
        for y in 0..h {
            let o = ((oty + y) as usize) * FW + otx as usize;
            let s = ((ity + y) as usize) * FW + itx as usize;
            out[o..o + w as usize].copy_from_slice(&inp[s..s + w as usize]);
        }
    }

    fn fill_wrapper(&mut self, out: &mut [u8], otx: i32, oty: i32, itx: i32, ity: i32, inp: &[u8], color: u8, w: i32, h: i32, roll: bool) {
        if roll {
            self.copy_rect(out, otx, oty, inp, itx, ity, w, h);
        } else {
            for y in 0..h {
                let o = ((oty + y) as usize) * FW + otx as usize;
                out[o..o + w as usize].fill(color);
            }
        }
    }

    fn scroll(&mut self, data: &[u8; 16], roll_over: bool) {
        let color = (data[0] & 0x0F) as u8;
        let hscmd = (data[1] & 0x30) >> 4;
        let vscmd = (data[2] & 0x30) >> 4;
        let h_off = std::cmp::min(data[1] & 0x07, (BORDER_W - 1) as u8) as i32;
        let v_off = std::cmp::min(data[2] & 0x0F, (BORDER_H - 1) as u8) as i32;
        let mut hinc = h_off - self.hscroll;
        let mut vinc = self.vscroll - v_off;
        self.hscroll = h_off;
        self.vscroll = v_off;
        if vscmd == 2 {
            vinc -= 12;
        }
        if vscmd == 1 {
            vinc += 12;
        }
        if hscmd == 2 {
            hinc -= 6;
        }
        if hscmd == 1 {
            hinc += 6;
        }
        if hinc == 0 && vinc == 0 {
            return;
        }
        let inp = self.plane.clone();
        let mut outbuf = self.plane.clone();
        let out = &mut outbuf;
        // palette copy is identity (same buffer)
        let y_start = std::cmp::max(0, vinc);
        let y_end = std::cmp::min(FH as i32 + vinc, FH as i32);
        for y in y_start..y_end {
            let dst_x = std::cmp::max(0, hinc) as usize;
            let src_x = (std::cmp::max(0, hinc) - hinc) as usize;
            let n = FW - hinc.unsigned_abs() as usize;
            let d = y as usize * FW + dst_x;
            let s = (y - vinc) as usize * FW + src_x;
            out[d..d + n].copy_from_slice(&inp[s..s + n]);
        }
        // NOTE: upstream writes into the NEW frame (same content as old
        // shifted); our in-place on a clone snapshot matches since fills
        // below use inp snapshot for roll_over copies.
        if vinc > 0 {
            self.fill_wrapper(out, 0, 0, 0, FH as i32 - vinc, &inp.clone(), color, FW as i32, vinc, roll_over);
        } else if vinc < 0 {
            self.fill_wrapper(out, 0, FH as i32 + vinc, 0, 0, &inp.clone(), color, FW as i32, -vinc, roll_over);
        }
        if hinc > 0 {
            self.fill_wrapper(out, 0, 0, FW as i32 - hinc, 0, &inp.clone(), color, hinc, FH as i32, roll_over);
        } else if hinc < 0 {
            self.fill_wrapper(out, FW as i32 + hinc, 0, 0, 0, &inp.clone(), color, -hinc, FH as i32, roll_over);
        }
        self.plane = outbuf;
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 6 || data.len() > 24 {
            return Err(-22);
        }
        if self.plane.len() != FW * FH {
            self.plane = vec![0u8; FW * FH];
            self.pal = vec![0u8; 1024];
        }
        if !self.cleared {
            self.plane.fill(0);
            self.pal.fill(0);
            self.cleared = true;
        }
        let command = data[0];
        let inst = data[1] & 0x3F;
        let mut cdg = [0u8; 16];
        let avail = (data.len().saturating_sub(4)).min(16);
        cdg[..avail].copy_from_slice(&data[4..4 + avail]);
        if command & 0x3F != 0x09 {
            return Ok(None);
        }
        match inst {
            1 => {
                if cdg[1] & 0x0F == 0 {
                    self.plane.fill(cdg[0] & 0x0F);
                }
            }
            2 => self.border_preset(&cdg),
            6 | 38 => {
                if data.len() - 8 < 16 {
                    return Err(-22);
                }
                self.tile_block(&cdg, inst == 38)?;
            }
            20 | 24 => {
                if data.len() - 8 < 3 {
                    return Err(-22);
                }
                self.scroll(&cdg, inst == 24);
            }
            28 => {
                for i in 0..16 {
                    self.alpha[i] = 255 - ((cdg[i] & 0x3F) << 2);
                }
            }
            30 | 31 => {
                if data.len() - 8 < 16 {
                    return Err(-22);
                }
                self.load_palette(&cdg, inst == 30);
            }
            _ => {}
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = FW as i32;
        frame.height = FH as i32;
        frame.linesize[0] = FW as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        frame.buf[1] = Some(AVBuffer::from_bytes(&self.pal));
        Ok(Some(frame))
    }
}

impl Decoder for CdgDecoder {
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
                if let Some(f) = self.decode_frame_inner(pkt.data())? {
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
        self.queue.clear();
        self.flushed = false;
        self.plane.fill(0);
        self.cleared = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_CDGRAPHICS
    }

    fn name(&self) -> &'static str {
        "cdgraphics"
    }
}
