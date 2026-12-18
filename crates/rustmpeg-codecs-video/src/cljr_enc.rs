//! Cirrus Logic AccuPak (CLJR) encoder - literal port of
//! `libavcodec/cljrenc.c` (FFmpeg release/9.1).
//!
//! Input is `AV_PIX_FMT_YUV411P`; each 4-pixel group is written MSB-first as
//! four 5-bit luma samples (x+3, x+2, x+1, x+0) followed by 6-bit Cb and Cr.
//! The default `dither_type` is 1 (LCG, seeded with `frame_num`); 0 is a
//! constant and 2 an ordered 2x2 pattern. Widths not a multiple of 4 are
//! rejected with `AVERROR_EXPERIMENTAL` unless `strict_std_compliance` is
//! `<= FF_COMPLIANCE_UNOFFICIAL` (-1).
//!
//! Documented deviation: when the width is not a multiple of 4, C reads one
//! chroma sample past the row (into the next row); this port reads zero once
//! past the plane.

use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CLJR;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::error::AVERROR_EXPERIMENTAL;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV411P;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `FF_COMPLIANCE_UNOFFICIAL`.
pub const FF_COMPLIANCE_UNOFFICIAL: i32 = -1;

/// CLJR encoder (`ff_cljr_encoder`).
#[derive(Debug)]
pub struct CljrEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    /// `avctx->frame_num` (u32 truncation happens at use).
    frame_num: u32,
    /// `CLJRContext.dither_type` (option, default 1).
    pub dither_type: i32,
    /// `avctx->strict_std_compliance` (`FF_COMPLIANCE_NORMAL` = 0).
    pub strict_std_compliance: i32,
}

impl Default for CljrEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            frame_num: 0,
            dither_type: 1,
            strict_std_compliance: 0,
        }
    }
}

/// `CODEC_PIXFMTS(AV_PIX_FMT_YUV411P)`.
const PIXFMTS: [i32; 1] = [AV_PIX_FMT_YUV411P];

fn row(frame: &AVFrame, plane: usize, y: usize, width: usize) -> Result<&[u8], i32> {
    let ls = frame.linesize[plane];
    if ls <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let start = y * ls as usize;
    let data = frame.plane(plane);
    if start + width > data.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(&data[start..start + width])
}

impl CljrEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Encoder with explicit option values.
    #[must_use]
    pub fn with_options(dither_type: i32, strict_std_compliance: i32) -> Self {
        Self {
            dither_type,
            strict_std_compliance,
            ..Self::default()
        }
    }

    fn encode(&self, p: &AVFrame) -> Result<Vec<u8>, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        if w == 0 || h == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if w % 4 != 0 && self.strict_std_compliance > FF_COMPLIANCE_UNOFFICIAL {
            return Err(AVERROR_EXPERIMENTAL);
        }
        let mut pb = PutBitContext::with_capacity(4 * h * w.div_ceil(4));
        let mut dither: u32 = self.frame_num;
        const ORDERED: [[u32; 2]; 2] = [[0x1040_0000, 0x104F_0000], [0xCB2A_0000, 0xCB25_0000]];
        for y in 0..h {
            let luma = row(p, 0, y, w)?;
            let cb_plane = p.plane(1);
            let cr_plane = p.plane(2);
            let cb_ls = p.linesize[1].max(0) as usize;
            let cr_ls = p.linesize[2].max(0) as usize;
            let mut ci = 0usize;
            for x in (0..w).step_by(4) {
                match self.dither_type {
                    0 => dither = 0x492A_0000,
                    1 => dither = dither.wrapping_mul(1_664_525).wrapping_add(1_013_904_223),
                    2 => dither = ORDERED[y & 1][(x >> 2) & 1],
                    _ => {}
                }
                let mut luma_tmp = [0u8; 4];
                let lp: &[u8] = if x + 3 >= w {
                    luma_tmp[..w - x].copy_from_slice(&luma[x..]);
                    &luma_tmp
                } else {
                    &luma[x..x + 4]
                };
                pb.put_bits(
                    5,
                    u64::from((249 * (u32::from(lp[3]) + (dither >> 29))) >> 11),
                );
                pb.put_bits(
                    5,
                    u64::from((249 * (u32::from(lp[2]) + ((dither >> 26) & 7))) >> 11),
                );
                pb.put_bits(
                    5,
                    u64::from((249 * (u32::from(lp[1]) + ((dither >> 23) & 7))) >> 11),
                );
                pb.put_bits(
                    5,
                    u64::from((249 * (u32::from(lp[0]) + ((dither >> 20) & 7))) >> 11),
                );
                let cb = cb_plane.get(y * cb_ls + ci).copied().unwrap_or(0);
                let cr = cr_plane.get(y * cr_ls + ci).copied().unwrap_or(0);
                pb.put_bits(
                    6,
                    u64::from((253 * (u32::from(cb) + ((dither >> 18) & 3))) >> 10),
                );
                pb.put_bits(
                    6,
                    u64::from((253 * (u32::from(cr) + ((dither >> 16) & 3))) >> 10),
                );
                ci += 1;
            }
        }
        pb.flush_put_bits();
        Ok(pb.finish())
    }
}

impl Encoder for CljrEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if !PIXFMTS.contains(&par.format) {
            // ff_encode_preinit / avcodec_open2: unsupported pix fmt
            return Err(-22);
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(-22);
        }
        self.width = par.width;
        self.height = par.height;
        self.frame_num = 0;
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
                let data = self.encode(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                self.queue.push_back(pkt);
                self.frame_num = self.frame_num.wrapping_add(1);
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
        AV_CODEC_ID_CLJR
    }

    fn name(&self) -> &'static str {
        "cljr"
    }
}
