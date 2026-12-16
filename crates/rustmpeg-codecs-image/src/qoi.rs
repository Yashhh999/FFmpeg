//! QOI encoder — port of `libavcodec/qoienc.c` (plus the `qoi.h` opcodes).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QOI;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF};

const QOI_OP_INDEX: u8 = 0x00;
const QOI_OP_DIFF: u8 = 0x40;
const QOI_OP_LUMA: u8 = 0x80;
const QOI_OP_RUN: u8 = 0xc0;
const QOI_OP_RGB: u8 = 0xfe;
const QOI_OP_RGBA: u8 = 0xff;

#[inline]
fn color_hash(px: &[u8; 4]) -> u8 {
    (px[0].wrapping_mul(3))
        .wrapping_add(px[1].wrapping_mul(5))
        .wrapping_add(px[2].wrapping_mul(7))
        .wrapping_add(px[3].wrapping_mul(11))
}

/// QOI encoder (`libavcodec/qoienc.c`, `AV_CODEC_ID_QOI`).
#[derive(Debug)]
pub struct QoiEncoder {
    width: i32,
    height: i32,
    pix_fmt: i32,
    color_trc: i32,
    queue: std::collections::VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for QoiEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl QoiEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            pix_fmt: -1,
            color_trc: 2, // AVCOL_TRC_UNSPECIFIED
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `qoi_encode_frame`.
    fn encode_frame(&mut self, pict: &AVFrame) -> Result<Vec<u8>, i32> {
        let channels = 3 + usize::from(self.pix_fmt == AV_PIX_FMT_RGBA);
        let mut px_prev = [0u8, 0, 0, 255];
        let mut px = [0u8, 0, 0, 255];
        let mut index = [[0u8; 4]; 64];
        let mut run: i32 = 0;

        let mut buf: Vec<u8> = Vec::with_capacity(
            (self.width as usize)
                .saturating_mul(self.height as usize)
                .saturating_mul(channels + 1)
                + 22,
        );
        buf.extend_from_slice(b"qoif");
        buf.extend_from_slice(&(self.width as u32).to_be_bytes());
        buf.extend_from_slice(&(self.height as u32).to_be_bytes());
        buf.push(channels as u8);
        buf.push(u8::from(self.color_trc == 8 /* AVCOL_TRC_LINEAR */));

        let ls = pict.linesize[0];
        if ls < 0 {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        let plane = pict.plane(0);
        for y in 0..self.height as usize {
            let row_start = y
                .checked_mul(ls as usize)
                .ok_or(rustmpeg_util::AVERROR_INVALIDDATA)?;
            let row_end = row_start
                .checked_add((self.width as usize).saturating_mul(channels))
                .ok_or(rustmpeg_util::AVERROR_INVALIDDATA)?;
            let src = plane
                .get(row_start..row_end)
                .ok_or(rustmpeg_util::AVERROR_INVALIDDATA)?;
            for x in 0..self.width as usize {
                px[..channels].copy_from_slice(&src[x * channels..x * channels + channels]);

                if px == px_prev {
                    run += 1;
                    if run == 62 {
                        buf.push(QOI_OP_RUN | (run - 1) as u8);
                        run = 0;
                    }
                } else {
                    if run > 0 {
                        buf.push(QOI_OP_RUN | (run - 1) as u8);
                        run = 0;
                    }

                    let index_pos = (color_hash(&px) & 63) as usize;

                    if index[index_pos] == px {
                        buf.push(QOI_OP_INDEX | index_pos as u8);
                    } else {
                        index[index_pos] = px;

                        if px[3] == px_prev[3] {
                            // int8_t arithmetic wraps in C.
                            let vr = px[0].wrapping_sub(px_prev[0]) as i8;
                            let vg = px[1].wrapping_sub(px_prev[1]) as i8;
                            let vb = px[2].wrapping_sub(px_prev[2]) as i8;

                            let vg_r = vr.wrapping_sub(vg);
                            let vg_b = vb.wrapping_sub(vg);

                            if vr > -3 && vr < 2 && vg > -3 && vg < 2 && vb > -3 && vb < 2 {
                                buf.push(
                                    QOI_OP_DIFF
                                        | ((vr + 2) as u8) << 4
                                        | ((vg + 2) as u8) << 2
                                        | (vb + 2) as u8,
                                );
                            } else if vg_r > -9
                                && vg_r < 8
                                && vg > -33
                                && vg < 32
                                && vg_b > -9
                                && vg_b < 8
                            {
                                buf.push(QOI_OP_LUMA | (vg + 32) as u8);
                                buf.push(((vg_r + 8) as u8) << 4 | (vg_b + 8) as u8);
                            } else {
                                buf.push(QOI_OP_RGB);
                                buf.push(px[0]);
                                buf.push(px[1]);
                                buf.push(px[2]);
                            }
                        } else {
                            buf.push(QOI_OP_RGBA);
                            buf.extend_from_slice(&px);
                        }
                    }
                }

                px_prev = px;
            }
        }

        if run > 0 {
            buf.push(QOI_OP_RUN | (run - 1) as u8);
        }
        buf.extend_from_slice(&0x01u64.to_be_bytes());
        Ok(buf)
    }
}

impl Encoder for QoiEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0
            || par.height <= 0
            || (par.format != AV_PIX_FMT_RGBA && par.format != AV_PIX_FMT_RGB24)
        {
            return Err(-22);
        }
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
        self.color_trc = par.color_trc;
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
                    return Err(rustmpeg_util::AVERROR_INVALIDDATA);
                }
                if f.format != self.pix_fmt || f.width != self.width || f.height != self.height {
                    return Err(-22);
                }
                let data = self.encode_frame(f)?;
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
        AV_CODEC_ID_QOI
    }

    fn name(&self) -> &'static str {
        "qoi"
    }
}
