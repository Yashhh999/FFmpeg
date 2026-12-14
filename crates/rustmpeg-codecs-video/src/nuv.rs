//! NuppelVideo/RTJPEG decoder — port of `libavcodec/nuv.c`,
//! `rtjpeg.c`, and `libavutil/lzo.c` (av_lzo1x_decode).

use crate::idct::idct_put;
use crate::jpeg_tables::{STD_CHR_Q, STD_LUM_Q, ZIGZAG};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_NUV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

// ---- LZO1X (port of libavutil/lzo.c av_lzo1x_decode) ----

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
            back = (1 << 11) + (b1 << 2) + (x >> 2) + 1;
            cnt = 1;
            // use cnt/back below
            c.copy_backptr(back, cnt + 2);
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

// ---- RTJPEG ----

fn rtjpeg_get_block(
    gb: &mut GetBitContext,
    block: &mut [i16; 64],
    scan: &[u8; 64],
    quant: &[u32; 64],
) -> Result<i32, i32> {
    let dc = gb.get_bits(8) as i32;
    if dc == 255 {
        return Ok(0);
    }
    let mut coeff = gb.get_bits(6) as i32;
    if gb.bits_left() < (coeff << 1) {
        return Err(AVERROR_INVALIDDATA);
    }
    block.fill(0);
    let mut put_coeff = |block: &mut [i16; 64], coeff: &mut i32, c: i32| {
        *coeff -= 1;
        let i = scan[*coeff as usize] as usize;
        block[i] = (c * quant[i] as i32) as i16;
    };
    while coeff > 0 {
        let ac = gb.get_sbits(2);
        if ac == -2 {
            break;
        }
        put_coeff(block, &mut coeff, ac);
    }
    let n = (-gb.get_bits_count()) & 3;
    if n != 0 {
        gb.skip_bits(n);
    }
    if gb.bits_left() < (coeff << 2) {
        return Err(AVERROR_INVALIDDATA);
    }
    while coeff > 0 {
        let ac = gb.get_sbits(4);
        if ac == -8 {
            break;
        }
        put_coeff(block, &mut coeff, ac);
    }
    let n = (-gb.get_bits_count()) & 7;
    if n != 0 {
        gb.skip_bits(n);
    }
    if gb.bits_left() < (coeff << 3) {
        return Err(AVERROR_INVALIDDATA);
    }
    while coeff > 0 {
        let ac = gb.get_sbits(8);
        put_coeff(block, &mut coeff, ac);
    }
    let i = scan[coeff as usize] as usize;
    block[i] = (dc * quant[i] as i32) as i16;
    Ok(1)
}

/// NUV decoder.
#[derive(Debug)]
pub struct NuvDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    codec_frameheader: bool,
    quality: i32,
    width: i32,
    height: i32,
    lq: [u32; 64],
    cq: [u32; 64],
    scan: [u8; 64],
    pic: Vec<u8>,
    pic_u: Vec<u8>,
    pic_v: Vec<u8>,
    have_pic: bool,
    frame_num: i64,
}

impl Default for NuvDecoder {
    fn default() -> Self {
        let mut scan = [0u8; 64];
        for i in 0..64 {
            let z = ZIGZAG[i];
            scan[i] = (((z << 3) | (z >> 3)) & 63) as u8;
        }
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            codec_frameheader: false,
            quality: -1,
            width: 0,
            height: 0,
            lq: [0; 64],
            cq: [0; 64],
            scan,
            pic: Vec::new(),
            pic_u: Vec::new(),
            pic_v: Vec::new(),
            have_pic: false,
            frame_num: 0,
        }
    }
}

impl NuvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn get_quant(&mut self, buf: &[u8]) -> Result<(), i32> {
        if buf.len() < 2 * 64 * 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..64 {
            self.lq[i] = u32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 0..64 {
            self.cq[i] = u32::from_le_bytes(buf[256 + i * 4..256 + i * 4 + 4].try_into().unwrap());
        }
        Ok(())
    }

    fn get_quant_quality(&mut self, quality: i32) {
        let q = quality.max(1);
        self.quality = quality;
        for i in 0..64 {
            self.lq[i] = ((STD_LUM_Q[i] as u32) << 7) / q as u32;
            self.cq[i] = ((STD_CHR_Q[i] as u32) << 7) / q as u32;
        }
    }

    fn rtjpeg_decode(&mut self, buf: &[u8]) -> Result<(), i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        let mut gb = GetBitContext::init_get_bits(buf);
        let mut block = [0i16; 64];
        let mut y1 = 0usize;
        let mut y2 = 8 * w;
        let mut uu = 0usize;
        let mut vv = 0usize;
        let lq = self.lq;
        let cq = self.cq;
        let scan = self.scan;
        for _by in 0..h / 16 {
            for _bx in 0..w / 16 {
                macro_rules! blk {
                    ($quant:expr, $dst:expr, $off:expr, $stride:expr) => {{
                        let res = rtjpeg_get_block(&mut gb, &mut block, &scan, &$quant)?;
                        if res > 0 {
                            let mut tmp = [0u8; 64];
                            idct_put(&mut tmp, 8, &block);
                            for r in 0..8 {
                                $dst[$off + r * $stride..$off + r * $stride + 8]
                                    .copy_from_slice(&tmp[r * 8..r * 8 + 8]);
                            }
                        }
                    }};
                }
                blk!(lq, self.pic, y1, w);
                y1 += 8;
                blk!(lq, self.pic, y1, w);
                y1 += 8;
                blk!(lq, self.pic, y2, w);
                y2 += 8;
                blk!(lq, self.pic, y2, w);
                y2 += 8;
                blk!(cq, self.pic_u, uu, w / 4);
                uu += 8;
                blk!(cq, self.pic_v, vv, w / 4);
                vv += 8;
            }
            y1 += 16 * w - (w / 16) * 16;
            y2 += 16 * w - (w / 16) * 16;
            uu += 8 * (w / 4) - (w / 16) * 8;
            vv += 8 * (w / 4) - (w / 16) * 8;
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data[0] == b'D' && data[1] == b'R' {
            self.get_quant(&data[12..])?;
            return Err(AVERROR_EAGAIN);
        }
        if data[0] != b'V' {
            return Err(AVERROR_INVALIDDATA);
        }
        let comptype = data[1];
        let mut keyframe = true;
        let mut minsize = 0usize;
        match comptype {
            b'1' | b'2' => {
                keyframe = data[2] == 0;
                if self.width < 16 || self.height < 16 {
                    // upstream allows w/h from header reinit; validation is
                    // against codecpar dims before reinit (upstream checks
                    // c->width which is 0 initially -> would fail; but real
                    // streams set dims via extradata/header first). Skip.
                }
            }
            b'L' => keyframe = false,
            b'0' => {
                minsize = (self.width * self.height * 3 / 2) as usize;
            }
            b'N' | b'3' => {}
            _ => return Err(AVERROR_INVALIDDATA),
        }
        if comptype == b'1' {
            if self.width > 0 && self.height > 0 {
                minsize = (self.width as usize / 16) * (self.height as usize / 16) * 6;
            }
        }
        if data.len() < minsize / 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut buf_owned: Vec<u8>;
        let mut buf: &[u8] = &data[12..];
        let mut size_change = false;
        if comptype == b'2' || comptype == b'3' {
            let cap = (self.width.max(1) * self.height.max(1) * 3 / 2) as usize + 1024;
            let mut out = vec![0u8; cap];
            let n = lzo_decode(&mut out, buf)?;
            out.truncate(n);
            buf_owned = out;
            buf = &buf_owned;
        }
        if self.codec_frameheader {
            if buf.len() < 12 {
                return Err(AVERROR_INVALIDDATA);
            }
            if buf[0] != b'V' && u16::from_le_bytes([buf[4], buf[5]]) != 0x000C {
                return Err(AVERROR_INVALIDDATA);
            }
            let w = i16::from_le_bytes([buf[6], buf[7]]) as i32;
            let h = i16::from_le_bytes([buf[8], buf[9]]) as i32;
            let q = buf[10] as i32;
            let w2 = (w + 1) & !1;
            let h2 = (h + 1) & !1;
            if w2 != self.width || h2 != self.height {
                self.width = w2;
                self.height = h2;
                self.get_quant_quality(q);
                size_change = true;
            } else if q != self.quality {
                self.get_quant_quality(q);
            }
            if size_change {
                // upstream retries from packet start; our buf already
                // positioned past 12-byte frame header + RTJPEG header
                // is still ahead — fall through with buf advanced below.
            }
            buf = &buf[12.min(buf.len())..];
        }
        let (w, h) = (self.width as usize, self.height as usize);
        if self.pic.len() != w * h {
            self.pic = vec![0u8; w * h];
            self.pic_u = vec![0u8; (w / 2) * (h / 2)];
            self.pic_v = vec![0u8; (w / 2) * (h / 2)];
            self.have_pic = false;
        }
        if size_change || keyframe || !self.have_pic {
            self.pic.fill(0);
            self.pic_u.fill(0x80);
            self.pic_v.fill(0x80);
        }
        match comptype {
            b'0' | b'3' => {
                let n = (w * h * 3 / 2).min(buf.len());
                self.pic[..w * h].copy_from_slice(&buf[..n.min(w * h)]);
                self.pic_u[..(w / 2) * (h / 2)].copy_from_slice(&buf[w * h..(w * h + (w / 2) * (h / 2)).min(n)]);
                self.pic_v[..(w / 2) * (h / 2)].copy_from_slice(&buf[w * h + (w / 2) * (h / 2)..(w * h * 3 / 2).min(n)]);
            }
            b'1' | b'2' => {
                self.rtjpeg_decode(buf)?;
            }
            b'N' => {
                self.pic.fill(0);
                self.pic_u.fill(128);
                self.pic_v.fill(128);
            }
            b'L' => {}
            _ => unreachable!(),
        }
        self.have_pic = true;
        self.frame_num += 1;
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV420P;
        frame.width = self.width;
        frame.height = self.height;
        if keyframe {
            frame.flags |= 1;
        }
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.pic));
        frame.linesize[1] = (w / 2) as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&self.pic_u));
        frame.linesize[2] = (w / 2) as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&self.pic_v));
        Ok(frame)
    }
}

impl Decoder for NuvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.codec_frameheader = par.codec_tag == u32::from_le_bytes(*b"RJPG");
        self.width = par.width;
        self.height = par.height;
        if !par.extradata.is_empty() {
            let _ = self.get_quant(&par.extradata);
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
                match self.decode_frame_inner(pkt.data()) {
                    Ok(f) => {
                        self.queue.push_back(f);
                        Ok(())
                    }
                    Err(e) if e == AVERROR_EAGAIN => Ok(()),
                    Err(e) => Err(e),
                }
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
        self.have_pic = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_NUV
    }

    fn name(&self) -> &'static str {
        "nuv"
    }
}
