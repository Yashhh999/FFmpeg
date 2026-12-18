//! CamStudio decoder - port of `libavcodec/cscd.c`.
//!
//! Each packet is LZO- (or zlib-) compressed screen data, stored bottom-up.
//! Odd first bytes are key frames (plain copy); even ones are delta frames
//! added onto the persistent picture. The pixel format comes from
//! `bits_per_coded_sample` (16/24/32).
//!
//! The LZO1X decoder is the same literal port of `libavutil/lzo.c` that
//! `nuv.rs` carries; it is duplicated here to keep one module per codec.
//!
//! Limits: malformed LZO input that would scribble past the C output
//! padding is bounded by the buffer instead (no panic); valid streams are
//! bit-exact. The zlib branch is exercised by synthetic oracle AVIs.

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CSCD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_BGR24, AV_PIX_FMT_RGB555LE};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AV_PIX_FMT_BGR0` (not re-exported by `rustmpeg_util::pixfmt`).
pub const AV_PIX_FMT_BGR0: i32 = 121;

/// `AV_LZO_OUTPUT_PADDING` (libavutil/lzo.h).
const AV_LZO_OUTPUT_PADDING: usize = 12;

// ---- LZO1X (port of libavutil/lzo.c av_lzo1x_decode, as in nuv.rs) ----

struct LzoCtx<'a> {
    inp: &'a [u8],
    pos: usize,
    out: &'a mut [u8],
    opos: usize,
    error: bool,
}

impl<'a> LzoCtx<'a> {
    fn getb(&mut self) -> i32 {
        if self.pos < self.inp.len() {
            let v = self.inp[self.pos] as i32;
            self.pos += 1;
            v
        } else {
            self.error = true;
            1
        }
    }
    fn get_len(&mut self, x: i32, mask: i32) -> i32 {
        let mut cnt = x & mask;
        if cnt == 0 {
            let mut xx;
            loop {
                xx = self.getb();
                if xx != 0 {
                    break;
                }
                cnt += 255;
                if cnt >= i32::MAX - 1000 {
                    self.error = true;
                    break;
                }
            }
            cnt += mask + xx;
        }
        cnt
    }
    fn copy(&mut self, cnt_in: i32) {
        let mut cnt = cnt_in;
        if cnt > (self.inp.len() - self.pos.min(self.inp.len())) as i32 {
            cnt = (self.inp.len() - self.pos.min(self.inp.len())) as i32;
            self.error = true;
        }
        if cnt > (self.out.len() - self.opos.min(self.out.len())) as i32 {
            cnt = (self.out.len() - self.opos.min(self.out.len())) as i32;
            self.error = true;
        }
        if cnt < 0 {
            cnt = 0;
        }
        let s = self.pos;
        let d = self.opos;
        self.out[d..d + cnt as usize].copy_from_slice(&self.inp[s..s + cnt as usize]);
        self.pos += cnt as usize;
        self.opos += cnt as usize;
    }
    fn copy_backptr(&mut self, back: i32, cnt_in: i32) {
        let mut cnt = cnt_in;
        if (self.opos as i32) < back {
            self.error = true;
            return;
        }
        if cnt > (self.out.len() - self.opos) as i32 {
            cnt = (self.out.len() - self.opos) as i32;
            self.error = true;
        }
        for _ in 0..cnt {
            let v = self.out[self.opos - back as usize];
            self.out[self.opos] = v;
            self.opos += 1;
        }
    }
}

fn lzo_decode(out: &mut [u8], inp: &[u8]) -> Result<usize, i32> {
    if out.is_empty() || inp.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut c = LzoCtx { inp, pos: 0, out, opos: 0, error: false };
    let mut state = 0i32;
    let mut x = c.getb();
    if x > 17 {
        c.copy(x - 17);
        x = c.getb();
        if x < 16 {
            c.error = true;
        }
    }
    while !c.error {
        let (cnt, back): (i32, i32);
        if x > 15 {
            if x > 63 {
                cnt = (x >> 5) - 1;
                let b1 = c.getb();
                back = (b1 << 3) + ((x >> 2) & 7) + 1;
            } else if x > 31 {
                cnt = c.get_len(x, 31);
                x = c.getb();
                let b1 = c.getb();
                back = (b1 << 6) + (x >> 2) + 1;
            } else {
                cnt = c.get_len(x, 7);
                let mut back = (1 << 14) + ((x & 8) << 11);
                x = c.getb();
                let b1 = c.getb();
                back += (b1 << 6) + (x >> 2);
                if back == (1 << 14) {
                    if cnt != 1 {
                        c.error = true;
                    }
                    break;
                }
                c.copy_backptr(back, cnt + 2);
                state = x & 3;
                c.copy(state);
                x = c.getb();
                continue;
            }
        } else if state == 0 {
            let cnt0 = c.get_len(x, 15);
            c.copy(cnt0 + 3);
            x = c.getb();
            if x > 15 {
                continue;
            }
            let b1 = c.getb();
            let back = (1 << 11) + (b1 << 2) + (x >> 2) + 1;
            c.copy_backptr(back, 3);
            state = x & 3;
            let cc = state;
            c.copy(cc);
            x = c.getb();
            continue;
        } else {
            cnt = 0;
            let b1 = c.getb();
            back = (b1 << 2) + (x >> 2) + 1;
        }
        c.copy_backptr(back, cnt + 2);
        state = x & 3;
        let cc = state;
        c.copy(cc);
        x = c.getb();
    }
    if c.error {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(c.opos)
}

/// `CamStudioContext`.
#[derive(Debug)]
pub struct CscdDecoder {
    width: usize,
    height: usize,
    bpp: usize,
    linelen: usize,
    decomp_size: usize,
    decomp_buf: Vec<u8>,
    pic: Vec<u8>,
    pix_fmt: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for CscdDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl CscdDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            bpp: 0,
            linelen: 0,
            decomp_size: 0,
            decomp_buf: Vec::new(),
            pic: Vec::new(),
            pix_fmt: -1,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `copy_frame_default`: store bottom-up.
    fn copy_frame_default(pic: &mut [u8], src: &[u8], linelen: usize, height: usize) {
        let src_stride = (linelen + 3) & !3;
        for i in 0..height {
            let dst_row = height - 1 - i;
            pic[dst_row * linelen..dst_row * linelen + linelen]
                .copy_from_slice(&src[i * src_stride..i * src_stride + linelen]);
        }
    }

    /// `add_frame_default`: delta frame, bottom-up, wrapping u8 addition.
    fn add_frame_default(pic: &mut [u8], src: &[u8], linelen: usize, height: usize) {
        let src_stride = (linelen + 3) & !3;
        for i in 0..height {
            let dst_row = height - 1 - i;
            for j in 0..linelen {
                pic[dst_row * linelen + j] =
                    pic[dst_row * linelen + j].wrapping_add(src[i * src_stride + j]);
            }
        }
    }

    fn decode_frame(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let buf = pkt.data();
        if buf.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let bugdelta = ((self.width * self.bpp + 3) & !3) * self.height
            - (self.width & !3) * self.bpp * self.height;

        match (buf[0] >> 1) & 7 {
            0 => {
                let out = lzo_decode(&mut self.decomp_buf, &buf[2..])?;
                let outlen = self.decomp_size - out;
                if outlen != 0 && outlen != bugdelta {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            1 => {
                let out = inflate_zlib(&buf[2..]).map_err(|_| AVERROR_INVALIDDATA)?;
                if out.len() > self.decomp_size {
                    return Err(AVERROR_INVALIDDATA);
                }
                let dlen = out.len();
                if dlen != self.decomp_size && dlen != self.decomp_size - bugdelta {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.decomp_buf[..dlen].copy_from_slice(&out);
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        if buf[0] & 1 != 0 {
            Self::copy_frame_default(&mut self.pic, &self.decomp_buf, self.linelen, self.height);
        } else {
            Self::add_frame_default(&mut self.pic, &self.decomp_buf, self.linelen, self.height);
        }

        let mut frame = AVFrame::new();
        frame.width = self.width as i32;
        frame.height = self.height as i32;
        frame.format = self.pix_fmt;
        frame.linesize[0] = self.linelen as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.pic));
        Ok(frame)
    }
}

impl Decoder for CscdDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.pix_fmt = match par.bits_per_coded_sample {
            16 => AV_PIX_FMT_RGB555LE,
            24 => AV_PIX_FMT_BGR24,
            32 => AV_PIX_FMT_BGR0,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width as usize;
        self.height = par.height as usize;
        self.bpp = (par.bits_per_coded_sample / 8) as usize;
        self.linelen = self.width * par.bits_per_coded_sample as usize / 8;
        let stride = (self.linelen + 3) & !3;
        self.decomp_size = self.height * stride;
        self.decomp_buf = vec![0; self.decomp_size + AV_LZO_OUTPUT_PADDING];
        self.pic = vec![0; self.linelen * self.height];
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
                let f = self.decode_frame(pkt)?;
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
        AV_CODEC_ID_CSCD
    }

    fn name(&self) -> &'static str {
        "camstudio"
    }
}
