//! LCL (LossLess Codec Library) ZLIB encoder.
//!
//! Literal port of `libavcodec/lclenc.c` (`ff_zlib_encoder`): the experimental
//! encoder for ZLIB RGB24 (fourcc ZLIB). The C version pipes bottom-up rows
//! through zlib's `deflate`; this port keeps the exact header/extradata and
//! row order but emits a stored-block zlib stream (the deflate implementation
//! available in `rustmpeg-bitstream` has no match finder). The output is a
//! valid zlib stream and decodes pixel-exactly with FFmpeg's `zlib` decoder;
//! it is not byte-identical to zlib's compressed output.

// The C code stores int fields as bytes in extradata (two's complement) and
// keeps fixed-width types throughout; preserve those literal conversions.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::doc_markdown
)]

use rustmpeg_bitstream::inflate::deflate_zlib_stored;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ZLIB;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF};
use std::collections::VecDeque;

/// `FF_COMPRESSION_DEFAULT`.
pub const FF_COMPRESSION_DEFAULT: i32 = -1;
/// `IMGTYPE_RGB24` (`lcl.h`).
pub const IMGTYPE_RGB24: i32 = 2;
/// `COMP_ZLIB_NORMAL` (`lcl.h`).
pub const COMP_ZLIB_NORMAL: i32 = -1;
/// `CODEC_ZLIB` (`lcl.h`).
pub const CODEC_ZLIB: i32 = 3;

/// LCL zlib encoder (`ff_zlib_encoder`, `AV_CODEC_ID_ZLIB`).
#[derive(Debug)]
pub struct LclEncoder {
    width: i32,
    height: i32,
    compression_level: i32,
    imgtype: i32,
    compression: i32,
    flags: i32,
    extradata: Vec<u8>,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for LclEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl LclEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            compression_level: FF_COMPRESSION_DEFAULT,
            imgtype: IMGTYPE_RGB24,
            compression: COMP_ZLIB_NORMAL,
            flags: 0,
            extradata: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `avctx->compression_level` (default `FF_COMPRESSION_DEFAULT`).
    pub fn set_compression_level(&mut self, level: i32) {
        self.compression_level = level;
    }

    /// Encoder extradata written by `encode_init` (8 bytes).
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }

    /// `bits_per_coded_sample` set by `encode_init`.
    #[must_use]
    pub fn bits_per_coded_sample(&self) -> i32 {
        24
    }

    /// `encode_frame`: deflate bottom-up BGR24 rows.
    fn encode_frame(&mut self, pict: &AVFrame) -> Result<Vec<u8>, i32> {
        if pict.format != AV_PIX_FMT_BGR24 {
            // C: av_log(...); return -1;
            return Err(-1);
        }

        let width = usize::try_from(self.width).map_err(|_| -1)?;
        let height = usize::try_from(self.height).map_err(|_| -1)?;
        let row_bytes = width.checked_mul(3).ok_or(-1)?;
        let linesize = pict.linesize[0];
        let plane = pict.plane(0);

        let mut raw = Vec::with_capacity(row_bytes.saturating_mul(height));
        for i in (0..height).rev() {
            let i = i64::try_from(i).map_err(|_| -1)?;
            let off = i.checked_mul(i64::from(linesize)).ok_or(-1)?;
            if off < 0 {
                return Err(-1);
            }
            let off = usize::try_from(off).map_err(|_| -1)?;
            let end = off.checked_add(row_bytes).ok_or(-1)?;
            let row = plane.get(off..end).ok_or(-1)?;
            raw.extend_from_slice(row);
        }

        Ok(deflate_zlib_stored(&raw))
    }
}

impl Encoder for LclEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // C asserts width && height.
        if par.width <= 0 || par.height <= 0 {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;

        self.compression = if self.compression_level == FF_COMPRESSION_DEFAULT {
            COMP_ZLIB_NORMAL
        } else {
            self.compression_level.clamp(0, 9)
        };
        self.flags = 0;
        self.imgtype = IMGTYPE_RGB24;

        let mut extra = [0u8; 8];
        extra[0..4].copy_from_slice(&4u32.to_le_bytes());
        extra[4] = self.imgtype as u8;
        extra[5] = self.compression as u8;
        extra[6] = self.flags as u8;
        extra[7] = CODEC_ZLIB as u8;
        self.extradata = extra.to_vec();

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
        AV_CODEC_ID_ZLIB
    }

    fn name(&self) -> &'static str {
        "zlib"
    }
}
