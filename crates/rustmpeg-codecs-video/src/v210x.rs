//! V210X decoder - literal port of `libavcodec/v210x.c` (FFmpeg release/9.1).
//!
//! The packet is a sequence of big-endian 32-bit words packing 6 pixels per
//! four words (10-bit YUV 4:2:2 in the high bits of 16-bit samples). Output is
//! `AV_PIX_FMT_YUV422P16LE` with `bits_per_raw_sample = 10`.
//!
//! Documented deviations: C reads whole words past the end of a packet when
//! `width * height * 8 / 3` is not word aligned (an upstream overread); this
//! port reads missing bytes as zero. `max_pixels` is not modelled.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_V210X;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `AV_PIX_FMT_YUV422P16LE` (not re-exported by `rustmpeg_util::pixfmt`).
const AV_PIX_FMT_YUV422P16LE: i32 = 47;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// V210X decoder (`ff_v210x_decoder`).
#[derive(Debug, Default)]
pub struct V210xDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl V210xDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `av_be2ne32(*src++)`: big-endian word, zero-filled past the end.
    fn be_word(data: &[u8], pos: usize) -> u32 {
        let b = |i: usize| data.get(pos + i).copied().unwrap_or(0);
        u32::from_be_bytes([b(0), b(1), b(2), b(3)])
    }

    fn put16(plane: &mut [u8], index: usize, value: u16) {
        if index * 2 + 1 < plane.len() {
            plane[index * 2..index * 2 + 2].copy_from_slice(&value.to_le_bytes());
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let width = self.width;
        let height = self.height;
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = width as usize;
        let h = height as usize;
        let needed = (width as i64) * (height as i64) * 8 / 3;
        if (data.len() as i64) < needed {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut y_plane = vec![0u8; w * h * 2];
        let mut u_plane = vec![0u8; (w / 2) * h * 2];
        let mut v_plane = vec![0u8; (w / 2) * h * 2];
        let linesize_y = w * 2;
        let linesize_u = (w / 2) * 2;
        let linesize_v = (w / 2) * 2;

        let mut src = 0usize;
        let mut y = 0usize;
        let mut ydst = 0usize;
        let mut udst = 0usize;
        let mut vdst = 0usize;
        let mut yend = w;
        loop {
            let mut v = Self::be_word(data, src * 4);
            src += 1;
            Self::put16(&mut u_plane, udst, ((v >> 16) & 0xFFC0) as u16);
            udst += 1;
            Self::put16(&mut y_plane, ydst, ((v >> 6) & 0xFFC0) as u16);
            ydst += 1;
            Self::put16(&mut v_plane, vdst, ((v << 4) & 0xFFC0) as u16);
            vdst += 1;

            v = Self::be_word(data, src * 4);
            src += 1;
            Self::put16(&mut y_plane, ydst, ((v >> 16) & 0xFFC0) as u16);
            ydst += 1;

            if ydst >= yend {
                ydst += linesize_y / 2 - w;
                udst += linesize_u / 2 - w / 2;
                vdst += linesize_v / 2 - w / 2;
                yend = ydst + w;
                y += 1;
                if y >= h {
                    break;
                }
            }

            Self::put16(&mut u_plane, udst, ((v >> 6) & 0xFFC0) as u16);
            udst += 1;
            Self::put16(&mut y_plane, ydst, ((v << 4) & 0xFFC0) as u16);
            ydst += 1;

            v = Self::be_word(data, src * 4);
            src += 1;
            Self::put16(&mut v_plane, vdst, ((v >> 16) & 0xFFC0) as u16);
            vdst += 1;
            Self::put16(&mut y_plane, ydst, ((v >> 6) & 0xFFC0) as u16);
            ydst += 1;

            if ydst >= yend {
                ydst += linesize_y / 2 - w;
                udst += linesize_u / 2 - w / 2;
                vdst += linesize_v / 2 - w / 2;
                yend = ydst + w;
                y += 1;
                if y >= h {
                    break;
                }
            }

            Self::put16(&mut u_plane, udst, ((v << 4) & 0xFFC0) as u16);
            udst += 1;

            v = Self::be_word(data, src * 4);
            src += 1;
            Self::put16(&mut y_plane, ydst, ((v >> 16) & 0xFFC0) as u16);
            ydst += 1;
            Self::put16(&mut v_plane, vdst, ((v >> 6) & 0xFFC0) as u16);
            vdst += 1;
            Self::put16(&mut y_plane, ydst, ((v << 4) & 0xFFC0) as u16);
            ydst += 1;
            if ydst >= yend {
                ydst += linesize_y / 2 - w;
                udst += linesize_u / 2 - w / 2;
                vdst += linesize_v / 2 - w / 2;
                yend = ydst + w;
                y += 1;
                if y >= h {
                    break;
                }
            }
        }

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV422P16LE;
        frame.width = width;
        frame.height = height;
        frame.linesize[0] = linesize_y as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y_plane));
        frame.linesize[1] = linesize_u as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&u_plane));
        frame.linesize[2] = linesize_v as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&v_plane));
        Ok(frame)
    }
}

impl Decoder for V210xDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width & 1 != 0 {
            // "v210x needs even width"
            return Err(AVERROR_EINVAL);
        }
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
                let frame = self.decode(pkt.data())?;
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
        AV_CODEC_ID_V210X
    }

    fn name(&self) -> &'static str {
        "v210x"
    }
}
