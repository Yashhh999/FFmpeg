//! Avid Meridien Uncompressed (AVUI) encoder — port of
//! `libavcodec/avuienc.c`.
//!
//! `CODEC_PIXFMTS(AV_PIX_FMT_UYVY422)`; only 720x486 and 720x576 are
//! accepted (`avui_encode_init` returns `AVERROR(EINVAL)` otherwise).
//! `field_order > AV_FIELD_PROGRESSIVE` switches to the interlaced
//! layout (two fields, `8 * interlaced` extra bytes) and flips the
//! `APRGAPRG0001` atom byte in the 144-byte extradata.
//!
//! Packet layout (size `2*w*(h+skip) + 8*interlaced`, skip = 10 for 486,
//! 16 for 576): zero-filled skip rows, then per field `w*skip + 4*i`
//! zero bytes followed by the UYVY rows copied verbatim. In the
//! interlaced case the C code writes 4 bytes less than the packet size
//! (`2*w*skip + 4 + h*2*w`); the trailing 4 bytes are left untouched by
//! upstream and are observed as zero (fresh `av_new_packet` buffer), so
//! this port zero-fills them.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AVUI;
use rustmpeg_codec_core::codec_par::{field_order, AVCodecParameters};
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_UYVY422;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// AVUI encoder (`ff_avui_encoder`), default state.
#[derive(Debug)]
pub struct AvuiEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    field_order: i32,
    extradata: Vec<u8>,
    /// `avctx->color_range` forced to `AVCOL_RANGE_MPEG` by the `FFCodec`
    /// table (`color_ranges = AVCOL_RANGE_MPEG`).
    pub color_range: i32,
}

impl Default for AvuiEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            field_order: field_order::UNKNOWN,
            extradata: Vec::new(),
            color_range: 0,
        }
    }
}

impl AvuiEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The 144-byte extradata `avui_encode_init` installs on the context
    /// (`avctx->extradata`, written by the container, not in the packet).
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }

    /// `avui_encode_init` extradata construction.
    fn make_extradata(width: i32, height: i32, field_order: i32) -> Vec<u8> {
        let mut ed = vec![0u8; 144];
        ed[0..16].copy_from_slice(b"\0\0\0\x18APRGAPRG0001");
        if field_order > field_order::PROGRESSIVE {
            ed[19] = 2;
        } else {
            ed[19] = 1;
        }
        ed[24..44].copy_from_slice(b"\0\0\0\x78ARESARES0001\0\0\0\x98");
        ed[44..48].copy_from_slice(&(width as u32).to_be_bytes());
        ed[48..52].copy_from_slice(&(height as u32).to_be_bytes());
        ed[52..64].copy_from_slice(&[0, 0, 0, 1, 0, 0, 0, 0x20, 0, 0, 0, 2]);
        ed
    }

    /// `avui_encode_frame`: returns the packet payload.
    fn encode_frame(&self, pic: &AVFrame) -> Result<Vec<u8>, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let interlaced: usize = usize::from(self.field_order > field_order::PROGRESSIVE);
        let skip: usize = if self.height == 486 { 10 } else { 16 };
        let size = 2 * w * (h + skip) + 8 * interlaced;
        let mut dst = vec![0u8; size];
        let mut d = 0usize;
        if interlaced == 0 {
            // memset(dst, 0, width * skip); dst += width * skip;
            d += w * skip;
        }
        let linesize = pic.linesize[0];
        let plane = pic.plane(0);
        for i in 0..=interlaced {
            // src row base: (1-i) when interlaced && height == 486, else i
            let mut row: i64 = if interlaced == 1 && self.height == 486 {
                // (1 - i) * linesize: bottom field first
                1 - i as i64
            } else {
                i as i64
            };
            // memset(dst, 0, width * skip + 4 * i) is covered by the
            // zero-initialized destination.
            d += w * skip + 4 * i;
            let mut j = 0usize;
            while j < h {
                // memcpy(dst, src, width * 2)
                let start = row * i64::from(linesize);
                if start < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let start = start as usize;
                let end = start.checked_add(w * 2).ok_or(AVERROR_INVALIDDATA)?;
                if end > plane.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                dst[d..d + w * 2].copy_from_slice(&plane[start..end]);
                row += (interlaced + 1) as i64;
                d += w * 2;
                j += interlaced + 1;
            }
        }
        Ok(dst)
    }
}

impl Encoder for AvuiEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // if (avctx->width != 720 || avctx->height != 486 && avctx->height != 576)
        if par.width != 720 || par.height != 486 && par.height != 576 {
            return Err(AVERROR_EINVAL);
        }
        // CODEC_PIXFMTS(AV_PIX_FMT_UYVY422): the generic open check rejects
        // everything else with AVERROR(EINVAL).
        if par.format != AV_PIX_FMT_UYVY422 {
            return Err(AVERROR_EINVAL);
        }
        self.width = par.width;
        self.height = par.height;
        self.field_order = par.field_order;
        self.extradata = Self::make_extradata(par.width, par.height, par.field_order);
        self.color_range = rustmpeg_codec_core::codec_par::color::RANGE_MPEG;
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
                let data = self.encode_frame(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                // codec descriptor AVUI is AV_CODEC_PROP_INTRA_ONLY:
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
        AV_CODEC_ID_AVUI
    }

    fn name(&self) -> &'static str {
        "avui"
    }
}
