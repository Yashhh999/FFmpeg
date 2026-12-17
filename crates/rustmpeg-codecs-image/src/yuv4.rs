//! YUV4 (uncompressed packed 4:2:0) encoder — literal port of
//! `libavcodec/yuv4enc.c`.
//!
//! Each 2x2 luma block is written as `U V Y00 Y01 Y10 Y11` with the chroma
//! bytes biased by +128 (`^ 0x80`). An odd last row duplicates the row above.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_YUV4;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

/// YUV4 encoder.
#[derive(Debug)]
pub struct Yuv4Encoder {
    queue: std::collections::VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl Default for Yuv4Encoder {
    fn default() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
        }
    }
}

impl Yuv4Encoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Safe plane read: upstream indexes past the end of a row (and, for the
    /// last row, past the plane) when the width is odd; with the reference's
    /// contiguous frame allocation that lands in the next row/plane. We read
    /// the same slice when present and 0 when the frame has separate planes.
    fn px(plane: &[u8], idx: usize) -> u8 {
        plane.get(idx).copied().unwrap_or(0)
    }

    fn encode(&self, pic: &AVFrame) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = (w + 1) / 2;
        let mut dst = Vec::with_capacity(6 * cw * ((h + 1) / 2));

        let ls0 = pic.linesize[0].max(0) as usize;
        let ls1 = pic.linesize[1].max(0) as usize;
        let ls2 = pic.linesize[2].max(0) as usize;
        let y = pic.plane(0);
        let u = pic.plane(1);
        let v = pic.plane(2);
        let mut yo = 0usize;
        let mut uo = 0usize;
        let mut vo = 0usize;

        for _i in 0..h / 2 {
            for j in 0..cw {
                dst.push(Self::px(u, uo + j) ^ 0x80);
                dst.push(Self::px(v, vo + j) ^ 0x80);
                dst.push(Self::px(y, yo + 2 * j));
                dst.push(Self::px(y, yo + 2 * j + 1));
                dst.push(Self::px(y, yo + ls0 + 2 * j));
                dst.push(Self::px(y, yo + ls0 + 2 * j + 1));
            }
            yo += 2 * ls0;
            uo += ls1;
            vo += ls2;
        }

        if h & 1 != 0 {
            for j in 0..cw {
                dst.push(Self::px(u, uo + j) ^ 0x80);
                dst.push(Self::px(v, vo + j) ^ 0x80);
                dst.push(Self::px(y, yo + 2 * j));
                dst.push(Self::px(y, yo + 2 * j + 1));
                dst.push(Self::px(y, yo + 2 * j));
                dst.push(Self::px(y, yo + 2 * j + 1));
            }
        }
        dst
    }
}

impl Encoder for Yuv4Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.format != AV_PIX_FMT_YUV420P || par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.queue.clear();
        self.flushed = false;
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
                let data = self.encode(f);
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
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
        AV_CODEC_ID_YUV4
    }

    fn name(&self) -> &'static str {
        "yuv4"
    }
}
