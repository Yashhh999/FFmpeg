//! Alias/Wavefront PIX encoder — literal port of `libavcodec/aliaspixenc.c`
//! (`FFmpeg` release/9.1).
//!
//! The bitstream is a 10-byte big-endian header followed by per-row RLE:
//!
//! ```text
//! be16 width, be16 height, be32 0 (X/Y offset), be16 bits_pixel
//! for each row:
//!     while not at end of row:
//!         u8 count (1..=255), pixel (1 byte gray8 / 3 bytes big-endian bgr24)
//! ```
//!
//! There is no magic number, no literal-run escape and no palette trailer in
//! this format: the first header field is the width, a count byte is always a
//! repeat count (0x80 included), and the only accepted pixel formats are
//! `bgr24` and `gray8` (`CODEC_PIXFMTS(AV_PIX_FMT_BGR24, AV_PIX_FMT_GRAY8)`).
//!
//! The Alias PIX decoder lives in `rustmpeg-codecs-video` and is untouched.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ALIAS_PIX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_BGR24, AV_PIX_FMT_GRAY8};
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)` (POSIX errno 22).
const AVERROR_EINVAL: i32 = -22;

/// `ALIAS_HEADER_SIZE` in `aliaspixenc.c`.
const ALIAS_HEADER_SIZE: usize = 10;

/// Alias/Wavefront PIX encoder (`libavcodec/aliaspixenc.c`).
#[derive(Debug)]
pub struct AliasPixEncoder {
    width: i32,
    height: i32,
    pix_fmt: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for AliasPixEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AliasPixEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            pix_fmt: -1,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `encode_frame` from `aliaspixenc.c` (minus the `ff_alloc_packet` /
    /// `av_shrink_packet` dance: a `Vec` is grown and returned exact-length).
    fn encode_frame(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let width = self.width;
        let height = self.height;

        // C `int` arithmetic: width * height is evaluated as a 32-bit signed
        // int (wrapping on overflow), exactly like the upstream expression.
        if width > 65535
            || height > 65535
            || width.wrapping_mul(height) >= i32::MAX / 4 - ALIAS_HEADER_SIZE as i32
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let bits_pixel = match self.pix_fmt {
            AV_PIX_FMT_GRAY8 => 8,
            AV_PIX_FMT_BGR24 => 24,
            _ => return Err(AVERROR_EINVAL),
        };

        let mut buf: Vec<u8> = Vec::new();

        // Encode header: width, height, X/Y offset (0), bits per pixel.
        buf.extend_from_slice(&(width as u16).to_be_bytes());
        buf.extend_from_slice(&(height as u16).to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&(bits_pixel as u16).to_be_bytes());

        let bytes_pixel: usize = match bits_pixel {
            8 => 1,
            _ => 3,
        };
        let linesize = frame.linesize[0];
        if linesize <= 0 && height > 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let plane = frame.plane(0);
        // Upstream reads `frame->data[0] + frame->linesize[0] * j` and trusts
        // the frame to be large enough; we bounds-check instead of reading out
        // of bounds.
        let row_len = bytes_pixel
            .checked_mul(width as usize)
            .ok_or(AVERROR_INVALIDDATA)?;
        let ls = i64::from(linesize);

        for j in 0..height {
            let start = i64::from(j)
                .checked_mul(ls)
                .and_then(|o| usize::try_from(o).ok())
                .ok_or(AVERROR_INVALIDDATA)?;
            let end = start.checked_add(row_len).ok_or(AVERROR_INVALIDDATA)?;
            let in_row = plane.get(start..end).ok_or(AVERROR_INVALIDDATA)?;

            let mut pos = 0usize;
            while pos < in_row.len() {
                let mut count = 0usize;
                if self.pix_fmt == AV_PIX_FMT_GRAY8 {
                    let pixel = in_row[pos];
                    while count < 255 && pos < in_row.len() && pixel == in_row[pos] {
                        count += 1;
                        pos += 1;
                    }
                    buf.push(count as u8);
                    buf.push(pixel);
                } else {
                    // AV_RB24
                    let pixel = [in_row[pos], in_row[pos + 1], in_row[pos + 2]];
                    while count < 255
                        && pos < in_row.len()
                        && pixel == [in_row[pos], in_row[pos + 1], in_row[pos + 2]]
                    {
                        count += 1;
                        pos += 3;
                    }
                    buf.push(count as u8);
                    buf.extend_from_slice(&pixel);
                }
            }
        }

        Ok(buf)
    }
}

impl Encoder for AliasPixEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // `encode_preinit_video` (avcodec_open2) rejects pixel formats outside
        // the codec's CODEC_PIXFMTS list and non-positive dimensions with
        // AVERROR(EINVAL); aliaspixenc.c itself repeats the format switch.
        match par.format {
            AV_PIX_FMT_GRAY8 | AV_PIX_FMT_BGR24 => {}
            _ => return Err(AVERROR_EINVAL),
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_EINVAL);
        }
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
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
                // `encode_send_frame_internal`: frame must match the encoder.
                if f.format != self.pix_fmt || f.width != self.width || f.height != self.height {
                    return Err(AVERROR_EINVAL);
                }
                let data = self.encode_frame(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                // AV_CODEC_PROP_INTRA_ONLY -> generic AV_PKT_FLAG_KEY.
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
        AV_CODEC_ID_ALIAS_PIX
    }

    fn name(&self) -> &'static str {
        "alias_pix"
    }
}
