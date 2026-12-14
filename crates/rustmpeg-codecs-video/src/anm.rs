//! Deluxe Paint Animation decoder — port of `libavcodec/anm.c`
//! (PAL8, persistent frame, record opcodes).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ANM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// ANM decoder.
#[derive(Debug)]
pub struct AnmDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    plane: Vec<u8>,
    palette: [u32; 256],
}

impl Default for AnmDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            plane: Vec::new(),
            palette: [0; 256],
        }
    }
}

impl AnmDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(clippy::too_many_arguments)]
    fn do_op(
        &self,
        plane: &mut [u8],
        src: &[u8],
        src_pos: &mut usize,
        copy: bool,
        pixel: i32,
        count_in: usize,
        dst_off: &mut usize,
        x: &mut usize,
        width: usize,
        linesize: usize,
    ) -> bool {
        let mut remaining = width - *x;
        let mut count = count_in as i64;
        while count > 0 {
            let striplen = (count as usize).min(remaining);
            if copy {
                if src.len() - *src_pos < striplen {
                    *x = width - remaining;
                    return true;
                }
                plane[*dst_off..*dst_off + striplen].copy_from_slice(&src[*src_pos..*src_pos + striplen]);
                *src_pos += striplen;
            } else if pixel >= 0 {
                for i in 0..striplen {
                    plane[*dst_off + i] = pixel as u8;
                }
            }
            *dst_off += striplen;
            remaining -= striplen;
            count -= striplen as i64;
            if remaining <= 0 {
                *dst_off += linesize - width;
                remaining = width;
            }
            if *dst_off >= plane.len() {
                *x = width - remaining;
                return true;
            }
        }
        *x = width - remaining;
        false
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 7 {
            return Err(AVERROR_INVALIDDATA);
        }
        let (w, h) = (self.width as usize, self.height as usize);
        if self.plane.len() != w * h {
            self.plane = vec![0u8; w * h];
        }
        if data[0] != 0x42 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data[1] != 0 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let mut pos = 4usize;
        let mut dst_off = 0usize;
        let mut x = 0usize;
        let mut plane = std::mem::take(&mut self.plane);
        'outer: loop {
            if pos >= data.len() {
                break;
            }
            let mut typ = data[pos] as i32;
            pos += 1;
            let mut count = (typ & 0x7F) as usize;
            typ >>= 7;
            if count != 0 {
                if self.do_op(&mut plane, data, &mut pos, typ == 0, -1, count, &mut dst_off, &mut x, w, w) {
                    break;
                }
            } else if typ == 0 {
                if pos + 2 > data.len() {
                    break;
                }
                count = data[pos] as usize;
                let pixel = data[pos + 1] as i32;
                pos += 2;
                if self.do_op(&mut plane, data, &mut pos, false, pixel, count, &mut dst_off, &mut x, w, w) {
                    break 'outer;
                }
            } else {
                if pos + 2 > data.len() {
                    break;
                }
                let mut t2 = i16::from_le_bytes([data[pos], data[pos + 1]]) as i32;
                pos += 2;
                count = (t2 & 0x3FFF) as usize;
                t2 >>= 14;
                if count == 0 {
                    if t2 == 0 {
                        break;
                    }
                    if t2 == 2 {
                        return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
                    }
                    continue;
                }
                let pixel = if t2 == 3 {
                    let p = data[pos] as i32;
                    pos += 1;
                    p
                } else {
                    -1
                };
                if t2 == 1 {
                    count += 0x4000;
                }
                if self.do_op(&mut plane, data, &mut pos, t2 == 2, pixel, count, &mut dst_off, &mut x, w, w) {
                    break;
                }
            }
            if pos >= data.len() {
                break;
            }
        }
        let mut pal = vec![0u8; 1024];
        for (i, v) in self.palette.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = self.width;
        frame.height = self.height;
        self.plane = plane;
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        Ok(frame)
    }
}

impl Decoder for AnmDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        if ed.len() < 16 * 8 + 4 * 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        for i in 0..256 {
            let o = 16 * 8 + i * 4;
            self.palette[i] = 0xFF00_0000 | u32::from_le_bytes(ed[o..o + 4].try_into().unwrap());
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
        self.plane.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ANM
    }

    fn name(&self) -> &'static str {
        "anm"
    }
}
