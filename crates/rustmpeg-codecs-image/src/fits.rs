//! FITS image encoder — literal port of `libavcodec/fitsenc.c`.
//!
//! The encoder emits the pixel-data section only (the FITS muxer writes the
//! 2880-byte header): rows bottom-up, plane k taken from `data[map[k]]` with
//! the GBRA→RGBA plane mapping, 16-bit samples big-endian with the sign bit
//! flipped (`^ 0x8000`), zero padding to a 2880-byte multiple.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FITS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GBRAP, AV_PIX_FMT_GBRP, AV_PIX_FMT_GRAY16BE, AV_PIX_FMT_GRAY8,
};
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

// AVPixelFormat values not (yet) exported by rustmpeg-util's pixfmt module.
const AV_PIX_FMT_GBRP16BE: i32 = 76;
const AV_PIX_FMT_GBRAP16BE: i32 = 112;

/// FITS encoder.
#[derive(Debug)]
pub struct FitsEncoder {
    queue: std::collections::VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pix_fmt: i32,
}

impl Default for FitsEncoder {
    fn default() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            pix_fmt: -1,
        }
    }
}

impl FitsEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn encode(&self, p: &AVFrame) -> Result<Vec<u8>, i32> {
        let mut map: [usize; 4] = [2, 0, 1, 3]; // GBRA -> RGBA
        let (bitpix, naxis3): (u32, usize) = match self.pix_fmt {
            AV_PIX_FMT_GRAY8 | AV_PIX_FMT_GRAY16BE => {
                map[0] = 0;
                (if self.pix_fmt == AV_PIX_FMT_GRAY8 { 8 } else { 16 }, 1)
            }
            AV_PIX_FMT_GBRP => (8, 3),
            AV_PIX_FMT_GBRAP => (8, 4),
            AV_PIX_FMT_GBRP16BE => (16, 3),
            AV_PIX_FMT_GBRAP16BE => (16, 4),
            _ => return Err(AVERROR_INVALIDDATA),
        };

        let w = self.width as usize;
        let h = self.height as usize;
        let data_size = (bitpix as u64 >> 3)
            .checked_mul(h as u64)
            .and_then(|v| v.checked_mul(w as u64))
            .and_then(|v| v.checked_mul(naxis3 as u64))
            .ok_or(AVERROR_INVALIDDATA)?;
        let padded_data_size = data_size
            .checked_add(2879)
            .ok_or(AVERROR_INVALIDDATA)?
            / 2880
            * 2880;
        // ff_get_encode_buffer takes an int size.
        if padded_data_size > i32::MAX as u64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut out = vec![0u8; padded_data_size as usize];
        let mut pos = 0usize;

        for k in 0..naxis3 {
            let plane = p.plane(map[k]);
            let ls = p.linesize[map[k]];
            if ls <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let ls = ls as usize;
            for i in 0..h {
                let row = (h - i - 1)
                    .checked_mul(ls)
                    .ok_or(AVERROR_INVALIDDATA)?;
                if bitpix == 16 {
                    for j in 0..w {
                        let idx = row + 2 * j;
                        let hi = *plane.get(idx).ok_or(AVERROR_INVALIDDATA)?;
                        let lo = *plane.get(idx + 1).ok_or(AVERROR_INVALIDDATA)?;
                        let v = u16::from_be_bytes([hi, lo]) ^ 0x8000;
                        out[pos..pos + 2].copy_from_slice(&v.to_be_bytes());
                        pos += 2;
                    }
                } else {
                    let end = row.checked_add(w).ok_or(AVERROR_INVALIDDATA)?;
                    let src = plane.get(row..end).ok_or(AVERROR_INVALIDDATA)?;
                    out[pos..pos + w].copy_from_slice(src);
                    pos += w;
                }
            }
        }
        // bytes_left = padded_data_size - data_size stays zero-filled
        Ok(out)
    }
}

impl Encoder for FitsEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        match par.format {
            AV_PIX_FMT_GRAY8
            | AV_PIX_FMT_GRAY16BE
            | AV_PIX_FMT_GBRP
            | AV_PIX_FMT_GBRAP
            | AV_PIX_FMT_GBRP16BE
            | AV_PIX_FMT_GBRAP16BE => {}
            _ => return Err(AVERROR_INVALIDDATA),
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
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
                let data = self.encode(f)?;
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
        AV_CODEC_ID_FITS
    }

    fn name(&self) -> &'static str {
        "fits"
    }
}
