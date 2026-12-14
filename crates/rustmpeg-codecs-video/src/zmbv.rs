//! Zip Motion Blocks Video decoder — port of `libavcodec/zmbv.c`
//! (8/15/16/32bpp, zlib or raw, XOR P-frames with motion vectors).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ZMBV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug)]
struct ZmbvState {
    bpp: usize,
    pal: [u8; 768],
    fmt: i32,
    comp: i32,
    bw: usize,
    bh: usize,
    bx: usize,
    by: usize,
    stride: usize,
    got_keyframe: bool,
    palette_dirty: bool,
    prev: Vec<u8>,
    have_prev: bool,
    zdata: Vec<u8>,
    zout_done: usize,
}

impl Default for ZmbvState {
    fn default() -> Self {
        Self {
            bpp: 0,
            pal: [0; 768],
            fmt: 0,
            comp: 0,
            bw: 0,
            bh: 0,
            bx: 0,
            by: 0,
            stride: 0,
            got_keyframe: false,
            palette_dirty: false,
            prev: Vec::new(),
            have_prev: false,
            zdata: Vec::new(),
            zout_done: 0,
        }
    }
}

/// ZMBV decoder.
#[derive(Debug)]
pub struct ZmbvDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    st: ZmbvState,
}

impl Default for ZmbvDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            st: ZmbvState::default(),
        }
    }
}

impl ZmbvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_xor(&mut self, decomp: &[u8], prev: &[u8], bpp_bytes: usize, out: &mut [u8]) -> Result<(), i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        let st = &mut self.st;
        let mut src = 0usize;
        if st.fmt == 4 && st.palette_dirty {
            // palette delta handled by caller flag; here apply if present
        }
        let mvec_off = src;
        src += (st.bx * st.by * 2 + 3) & !3;
        let mut block = 0usize;
        let mut ybase = 0usize;
        let mut y = 0usize;
        while y < h {
            let bh2 = (h - y).min(st.bh);
            let mut x = 0usize;
            while x < w {
                let mv0 = decomp[mvec_off + block] as i8 as i32;
                let mv1 = decomp[mvec_off + block + 1] as i8 as i32;
                let d = mv0 & 1;
                let dx = mv0 >> 1;
                let dy = mv1 >> 1;
                block += 2;
                let bw2 = (w - x).min(st.bw);
                let mx = x as i32 + dx;
                let my = y as i32 + dy;
                for j in 0..bh2 {
                    let oy = y + j;
                    let drow = oy * w * bpp_bytes + x * bpp_bytes;
                    let sy = my + j as i32;
                    if sy < 0 || sy >= h as i32 {
                        for i in 0..bw2 * bpp_bytes {
                            out[drow + i] = 0;
                        }
                    } else if mx >= 0 && mx + bw2 as i32 <= w as i32 {
                        let soff = sy as usize * w * bpp_bytes + mx as usize * bpp_bytes;
                        out[drow..drow + bw2 * bpp_bytes]
                            .copy_from_slice(&prev[soff..soff + bw2 * bpp_bytes]);
                    } else {
                        for i in 0..bw2 {
                            let sx = mx + i as i32;
                            if sx < 0 || sx >= w as i32 {
                                for k in 0..bpp_bytes {
                                    out[drow + i * bpp_bytes + k] = 0;
                                }
                            } else {
                                let soff = sy as usize * w * bpp_bytes + sx as usize * bpp_bytes;
                                for k in 0..bpp_bytes {
                                    out[drow + i * bpp_bytes + k] = prev[soff + k];
                                }
                            }
                        }
                    }
                }
                if d != 0 {
                    if decomp.len() - src < bw2 * bh2 * bpp_bytes {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for j in 0..bh2 {
                        let drow = (y + j) * w * bpp_bytes + x * bpp_bytes;
                        for i in 0..bw2 * bpp_bytes {
                            out[drow + i] ^= decomp[src + i];
                        }
                        src += bw2 * bpp_bytes;
                    }
                }
                x += st.bw;
            }
            y += st.bh;
            ybase += st.bh;
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let flags = data[0] as i32;
        let keyframe = flags & 1 != 0;
        let deltapal = flags & 2 != 0;
        let mut pos = 1usize;
        if keyframe {
            self.st.got_keyframe = false;
            if data.len() - pos < 6 {
                return Err(AVERROR_INVALIDDATA);
            }
            let hi_ver = data[pos];
            let lo_ver = data[pos + 1];
            self.st.comp = data[pos + 2] as i32;
            self.st.fmt = data[pos + 3] as i32;
            self.st.bw = data[pos + 4] as usize;
            self.st.bh = data[pos + 5] as usize;
            pos += 6;
            if hi_ver != 0 || lo_ver != 1 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
            if self.st.bw == 0 || self.st.bh == 0 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
            if self.st.comp != 0 && self.st.comp != 1 {
                return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
            }
            let (bpp, pix) = match self.st.fmt {
                4 => (8, AV_PIX_FMT_PAL8),
                5 => (16, AV_PIX_FMT_RGB555LE),
                6 => (16, AV_PIX_FMT_RGB565LE),
                8 => (32, 120), // BGR0
                _ => return Err(rustmpeg_util::AVERROR_PATCHWELCOME),
            };
            let _ = pix;
            self.st.bpp = bpp;
            self.st.stride = self.width as usize * (bpp / 8);
            self.st.bx = (self.width as usize + self.st.bw - 1) / self.st.bw;
            self.st.by = (self.height as usize + self.st.bh - 1) / self.st.bh;
            self.st.have_prev = false;
            self.st.prev.clear();
            self.st.zdata.clear();
            self.st.zout_done = 0;
            self.st.got_keyframe = true;
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let mut expected = if keyframe {
            w * h * (self.st.bpp / 8)
        } else {
            (self.st.bx * self.st.by * 2 + 3) & !3
        };
        if self.st.fmt == 4 && (deltapal || keyframe) {
            expected += 768;
        }
        if !self.st.got_keyframe {
            return Err(AVERROR_INVALIDDATA);
        }
        if !keyframe && !self.st.have_prev {
            return Err(AVERROR_INVALIDDATA);
        }
        let decomp: Vec<u8> = if self.st.comp == 0 {
            data[pos..].to_vec()
        } else {
            // Continuous zlib stream across packets (sync-flushed per
            // frame, dictionary persists): append this packet's bytes
            // and inflate the whole stream since the keyframe, taking
            // only the newly produced tail as this frame's data.
            self.st.zdata.extend_from_slice(&data[pos..]);
            let full = if self.st.zdata.len() >= 2 && (self.st.zdata[0] & 0x0F) == 8 {
                match rustmpeg_bitstream::inflate::inflate_zlib(&self.st.zdata) {
                    Ok(v) => v,
                    Err(_) => rustmpeg_bitstream::inflate::inflate_raw_partial(&self.st.zdata[2..]),
                }
            } else {
                rustmpeg_bitstream::inflate::inflate_raw_partial(&self.st.zdata[2..])
            };
            let tail = if full.len() >= self.st.zout_done {
                full[self.st.zout_done..].to_vec()
            } else {
                Vec::new()
            };
            self.st.zout_done = full.len();
            tail
        };
        if expected > decomp.len() || (keyframe && expected < decomp.len()) {
            return Err(AVERROR_INVALIDDATA);
        }
        let bpp_bytes = self.st.bpp / 8;
        let mut out = vec![0u8; w * h * bpp_bytes];
        let mut decomp_off = 0usize;
        if keyframe {
            if self.st.fmt == 4 {
                self.st.pal.copy_from_slice(&decomp[..768]);
                decomp_off = 768;
            }
            for row in 0..h {
                let s = decomp_off + row * self.st.stride;
                out[row * w * bpp_bytes..row * w * bpp_bytes + self.st.stride]
                    .copy_from_slice(&decomp[s..s + self.st.stride]);
            }
        } else {
            if deltapal && self.st.fmt == 4 {
                for i in 0..768 {
                    self.st.pal[i] ^= decomp[decomp_off + i];
                }
                self.st.palette_dirty = true;
                decomp_off += 768;
            }
            // zero-mvec fast path: emit prev copy
            let mvec_n = self.st.bx * self.st.by * 2;
            let decomp2 = &decomp[decomp_off..];
            if !deltapal && !self.st.palette_dirty && decomp2.len() == expected - if self.st.fmt == 4 && deltapal { 768 } else { 0 } {
                if decomp2[..mvec_n.min(decomp2.len())].iter().all(|&v| v == 0) {
                    let prev_copy = self.st.prev.clone();
                    let n = out.len().min(prev_copy.len());
                    out[..n].copy_from_slice(&prev_copy[..n]);
                    return self.finish_frame(out, keyframe);
                }
            }
            let prev = self.st.prev.clone();
            self.decode_xor(&decomp[decomp_off..], &prev, bpp_bytes, &mut out)?;
        }
        self.finish_frame(out, keyframe)
    }

    fn finish_frame(&mut self, out: Vec<u8>, _keyframe: bool) -> Result<AVFrame, i32> {
        self.st.prev = out.clone();
        self.st.have_prev = true;
        self.st.palette_dirty = false;
        let pix_fmt = match self.st.fmt {
            4 => AV_PIX_FMT_PAL8,
            5 => AV_PIX_FMT_RGB555LE,
            6 => AV_PIX_FMT_RGB565LE,
            _ => 120,
        };
        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = (self.width as usize * (self.st.bpp / 8)) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        if self.st.fmt == 4 {
            let mut pal = vec![0u8; 1024];
            for i in 0..256 {
                let v = 0xFF00_0000u32
                    | ((self.st.pal[i * 3] as u32) << 16)
                    | ((self.st.pal[i * 3 + 1] as u32) << 8)
                    | self.st.pal[i * 3 + 2] as u32;
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        }
        Ok(frame)
    }
}

impl Decoder for ZmbvDecoder {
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
                let frame = self.decode_frame_inner(pkt.data())?;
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
        self.st = ZmbvState::default();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ZMBV
    }

    fn name(&self) -> &'static str {
        "zmbv"
    }
}
