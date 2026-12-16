//! Bitpacked encoder — port of `libavcodec/bitpacked_enc.c`.
//!
//! `CODEC_PIXFMTS(AV_PIX_FMT_YUV422P10)` (native endianness: on this
//! little-endian host that is `AV_PIX_FMT_YUV422P10LE`). The encoder is
//! registered once as `AV_CODEC_ID_BITPACKED`; the v210/r10k/... codec
//! family lives on the *decoder* side (`bitpacked_dec.c` picks the
//! packing from `codec_tag`), the 9.1 encoder has a single packing:
//! 10-bit YUV422 planar, MSB-first `u, y0, v, y1` groups via
//! `PutBitContext`.
//!
//! `encode_init` rejects odd width (`AVERROR(EINVAL)`) and sets
//! `bits_per_coded_sample = av_get_bits_per_pixel(desc)` (20 for
//! YUV422P10); the packet size is `height * width * 20 / 8`.
//! `encode_init` also sets `avctx->bit_rate = ff_guess_coded_bitrate(avctx)`,
//! which our `AVCodecParameters` API does not carry (not part of the packet).

use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_BITPACKED;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::av_pix_fmt_desc_get;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P10LE;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `av_clip_uintp2_c(a, p)` (libavutil/common.h).
#[inline]
fn clip_uintp2(a: i32, p: i32) -> i32 {
    if a & !((1 << p) - 1) != 0 {
        (!a >> 31) & ((1 << p) - 1)
    } else {
        a
    }
}

/// `av_get_bits_per_pixel(desc)` (libavutil/pixdesc.c).
fn av_get_bits_per_pixel(fmt: i32) -> i32 {
    let Some(desc) = av_pix_fmt_desc_get(fmt) else {
        return 0;
    };
    let log2_pixels = desc.log2_chroma_w + desc.log2_chroma_h;
    let mut bits = 0i32;
    for c in 0..desc.nb_components as usize {
        let s = if c == 1 || c == 2 { 0 } else { log2_pixels };
        bits += desc.comp[c].depth << s;
    }
    bits >> log2_pixels
}

/// One row of a 16-bit plane starting at `y * linesize` (signed stride, as
/// in C's pointer arithmetic).
fn row16(frame: &AVFrame, plane: usize, y: usize) -> Result<&[u8], i32> {
    let ls = frame.linesize[plane];
    let start = y as i64 * i64::from(ls);
    let data = frame.plane(plane);
    if start < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let start = start as usize;
    if start > data.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(&data[start..])
}

#[inline]
fn u16le(row: &[u8], idx: usize) -> Result<u16, i32> {
    let o = idx * 2;
    if o + 2 > row.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(u16::from_le_bytes([row[o], row[o + 1]]))
}

/// Bitpacked encoder (`ff_bitpacked_encoder`).
#[derive(Debug)]
pub struct BitpackedEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pix_fmt: i32,
    /// `avctx->bits_per_coded_sample` set by `encode_init`.
    pub bits_per_coded_sample: i32,
}

impl Default for BitpackedEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            pix_fmt: -1,
            bits_per_coded_sample: 0,
        }
    }
}

impl BitpackedEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `encode_yuv422p10`: returns the packet payload.
    fn encode_yuv422p10(&self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        let buf_size = height * width * self.bits_per_coded_sample as usize / 8;
        let mut pb = PutBitContext::with_capacity(buf_size);
        for i in 0..height {
            let yrow = row16(frame, 0, i)?;
            let urow = row16(frame, 1, i)?;
            let vrow = row16(frame, 2, i)?;
            let mut y = 0usize;
            let mut u = 0usize;
            let mut v = 0usize;
            let mut j = 0usize;
            while j < width {
                /* u, y0, v, y1 */
                pb.put_bits(10, clip_uintp2(i32::from(u16le(urow, u)?), 10) as u64);
                u += 1;
                pb.put_bits(10, clip_uintp2(i32::from(u16le(yrow, y)?), 10) as u64);
                y += 1;
                pb.put_bits(10, clip_uintp2(i32::from(u16le(vrow, v)?), 10) as u64);
                v += 1;
                pb.put_bits(10, clip_uintp2(i32::from(u16le(yrow, y)?), 10) as u64);
                y += 1;
                j += 2;
            }
        }
        pb.flush_put_bits();
        let out = pb.finish();
        debug_assert_eq!(out.len(), buf_size);
        Ok(out)
    }
}

impl Encoder for BitpackedEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // encode_init: if (avctx->width & 1) -> AVERROR(EINVAL)
        if par.width & 1 != 0 {
            return Err(AVERROR_EINVAL);
        }
        // CODEC_PIXFMTS(AV_PIX_FMT_YUV422P10): the generic open check
        // rejects everything else with AVERROR(EINVAL); encode_init also
        // returns EINVAL for any other pix_fmt.
        if par.format != AV_PIX_FMT_YUV422P10LE {
            return Err(AVERROR_EINVAL);
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_EINVAL);
        }
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
        self.bits_per_coded_sample = av_get_bits_per_pixel(par.format);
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
                let data = self.encode_yuv422p10(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                // codec descriptor BITPACKED is AV_CODEC_PROP_INTRA_ONLY:
                // encode.c sets AV_PKT_FLAG_KEY on every packet.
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
        AV_CODEC_ID_BITPACKED
    }

    fn name(&self) -> &'static str {
        "bitpacked"
    }
}
