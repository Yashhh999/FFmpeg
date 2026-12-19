//! PDV video encoder - literal port of `libavcodec/pdvenc.c`
//! (FFmpeg release/9.1). Input is `AV_PIX_FMT_MONOBLACK`; every packet is a
//! complete zlib stream of the packed rows, XORed with the previous frame
//! unless it is a keyframe.
//!
//! Documented substitution: upstream uses zlib's `deflate`; this port uses
//! `rustmpeg_bitstream::deflate_zlib_fixed`. The decoder accepts both, but
//! the compressed bytes are not zlib-identical.

use rustmpeg_bitstream::inflate::deflate_zlib_fixed;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PDV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_MONOBLACK;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// PDV encoder (`ff_pdv_encoder`).
#[derive(Debug)]
pub struct PdvEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    row_size: usize,
    frame_size: usize,
    previous_frame: Vec<u8>,
    work_frame: Vec<u8>,
    frame_number: i32,
    last_keyframe: i32,
    /// `avctx->gop_size` (option, default 12 as in libavcodec).
    pub gop_size: i32,
}

impl Default for PdvEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            row_size: 0,
            frame_size: 0,
            previous_frame: Vec::new(),
            work_frame: Vec::new(),
            frame_number: 0,
            last_keyframe: 0,
            gop_size: 12,
        }
    }
}

impl PdvEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn encode_frame(&mut self, frame: &AVFrame) -> Result<AVPacket, i32> {
        if self.frame_number == i32::MAX {
            return Err(AVERROR_INVALIDDATA);
        }
        let keyframe = self.frame_number == 0
            || self.gop_size <= 1
            || self.frame_number - self.last_keyframe >= self.gop_size;

        let plane = frame.plane(0);
        let linesize = frame.linesize[0].max(0) as usize;
        let w = self.width as usize;
        let h = self.height as usize;
        for y in 0..h {
            let s = y * linesize;
            let d = y * self.row_size;
            let n = self.row_size.min(w.div_ceil(8));
            if s + n <= plane.len() && d + n <= self.work_frame.len() {
                self.work_frame[d..d + n].copy_from_slice(&plane[s..s + n]);
            }
        }

        let payload: &[u8] = if keyframe {
            &self.work_frame
        } else {
            for i in 0..self.frame_size {
                if i < self.previous_frame.len() && i < self.work_frame.len() {
                    self.previous_frame[i] ^= self.work_frame[i];
                }
            }
            &self.previous_frame
        };
        let comp = deflate_zlib_fixed(payload);
        let mut pkt = AVPacket::new(&comp);
        if keyframe {
            pkt.flags |= rustmpeg_util::pkt_flag::KEY;
            self.last_keyframe = self.frame_number;
        }
        std::mem::swap(&mut self.previous_frame, &mut self.work_frame);
        self.frame_number += 1;
        Ok(pkt)
    }
}

impl Encoder for PdvEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.format != AV_PIX_FMT_MONOBLACK {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.row_size = ((par.width + 7) >> 3) as usize;
        self.frame_size = self.row_size * par.height as usize;
        self.previous_frame = vec![0u8; self.frame_size];
        self.work_frame = vec![0u8; self.frame_size];
        self.frame_number = 0;
        self.last_keyframe = 0;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let pkt = self.encode_frame(f)?;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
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
        AV_CODEC_ID_PDV
    }

    fn name(&self) -> &'static str {
        "pdv"
    }
}
