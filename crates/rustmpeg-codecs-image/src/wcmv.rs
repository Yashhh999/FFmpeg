//! WCMV codec — port of `libavcodec/wcmv.c` (WinCAM Motion Video decoder).
//!
//! The packet starts with a little-endian block count. Up to five blocks
//! keep their descriptors inline; more blocks carry a zlib-compressed
//! descriptor table (length-prefixed by 1/2/3 bytes depending on the
//! descriptor byte count) followed by one zlib stream of row data (again
//! length-prefixed, this time by the summed pixel count). Each descriptor
//! names a rectangle that is inflated row by row into the persistent
//! previous frame, bottom-up. The first decoded frame is filled black
//! (upstream `av_image_fill_black`), later frames build on the previous
//! output. `wcmv.c` calls `inflateReset()` per packet, so every packet is a
//! self-contained zlib stream.

use crate::inflate_safe::{inflate_raw_partial_bounded, inflate_zlib_bounded};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WCMV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_BGRA, AV_PIX_FMT_BGR24, AV_PIX_FMT_RGB565LE};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const SEEK_SET: i32 = 0;
const BLOCK_DATA_SIZE: usize = 65536 * 8;
/// Upper bound on replayed row bytes for one packet. Rows beyond it keep the
/// previous frame content instead of growing memory without limit.
const MAX_PIXEL_OUT: usize = 256 * 1024 * 1024;

/// `GetByteContext` (`bytestream.h`).
struct GetByteStream<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> GetByteStream<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn tell(&self) -> i32 {
        self.pos as i32
    }

    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.buf.len());
    }

    fn seek(&mut self, offset: i32, whence: i32) {
        let len = self.buf.len() as i32;
        let cur = self.pos as i32;
        let new = match whence {
            SEEK_SET => offset.clamp(0, len),
            1 => cur + offset.clamp(-cur, len - cur),
            _ => cur,
        };
        self.pos = new as usize;
    }

    fn get_byte(&mut self) -> u8 {
        match self.buf.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                b
            }
            None => {
                self.pos = self.buf.len();
                0
            }
        }
    }

    fn get_le16(&mut self) -> u16 {
        u16::from(self.get_byte()) | (u16::from(self.get_byte()) << 8)
    }

    fn get_le24(&mut self) -> u32 {
        u32::from(self.get_byte())
            | (u32::from(self.get_byte()) << 8)
            | (u32::from(self.get_byte()) << 16)
    }
}

/// zlib header validation matching upstream's `inflate_zlib`.
fn zlib_header_ok(data: &[u8]) -> bool {
    if data.len() < 2 {
        return false;
    }
    let (cmf, flg) = (data[0], data[1]);
    (u16::from(cmf) * 256 + u16::from(flg)) % 31 == 0 && cmf & 0x0F == 8 && (cmf >> 4) <= 7
}

/// Previous frame kept between packets (`prev_frame` in C).
#[derive(Debug)]
struct PrevFrame {
    data: Vec<u8>,
    linesize: usize,
    pict_type: i32,
}

/// WCMV decoder.
#[derive(Debug)]
pub struct WcmvDecoder {
    width: i32,
    height: i32,
    bpp: usize,
    pix_fmt: i32,
    prev: Option<PrevFrame>,
    frame_num: i64,
    opened: bool,
    flushed: bool,
    queue: VecDeque<AVFrame>,
}

impl Default for WcmvDecoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            bpp: 0,
            pix_fmt: 0,
            prev: None,
            frame_num: 0,
            opened: false,
            flushed: false,
            queue: VecDeque::new(),
        }
    }
}

/// `av_frame_get_buffer` alignment (32 bytes).
fn align32(v: usize) -> usize {
    (v + 31) & !31
}

impl WcmvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn make_frame(&mut self) -> AVFrame {
        let linesize = align32(self.width.max(0) as usize * self.bpp);
        let height = self.height.max(0) as usize;
        let prev = self.prev.get_or_insert_with(|| PrevFrame {
            data: vec![0u8; linesize * height],
            linesize,
            pict_type: 1,
        });
        let mut frame = AVFrame::new();
        frame.format = self.pix_fmt;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = prev.linesize as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&prev.data));
        frame.pict_type = prev.pict_type;
        frame
    }

    /// Inflate the row stream of one packet. `wcmv.c` calls `inflateReset()`
    /// at the start of every frame, so each packet carries a complete zlib
    /// stream; rows are consumed in order by the block loop. `max_out` is the
    /// total row bytes the descriptors will consume.
    fn inflate_pixel_data(&self, data: &[u8], max_out: usize) -> Result<Vec<u8>, i32> {
        if !zlib_header_ok(data) {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(inflate_raw_partial_bounded(&data[2..], max_out))
    }

    fn decode_packet(&mut self, pkt: &[u8]) -> Result<AVFrame, i32> {
        let width = self.width;
        let height = self.height;
        let bpp = self.bpp;
        let linesize = align32(width.max(0) as usize * bpp);
        let height_usize = height.max(0) as usize;

        // First packet of a stream: allocate the persistent frame. The
        // first packet's blocks == 0 path is filled black below.
        if self.prev.is_none() {
            self.prev = Some(PrevFrame {
                data: vec![0u8; linesize * height_usize],
                linesize,
                pict_type: 1,
            });
        }

        let mut gb = GetByteStream::new(pkt);
        let blocks = i32::from(gb.get_le16());

        if blocks == 0 {
            // ff_reget_buffer(READONLY): nothing is written; output is the
            // previous frame (black on the first packet). `intra` stays 0.
            if let Some(prev) = self.prev.as_mut() {
                prev.pict_type = 2;
            }
            self.frame_num += 1;
            return Ok(self.make_frame());
        }
        let mut intra = false;

        let block_data: Vec<u8>;
        let pixel_data_start: usize;
        let pixel_bytes: usize;

        if blocks > 5 {
            let size = if blocks * 8 >= 0xFFFF {
                gb.get_le24() as usize
            } else if blocks * 8 >= 0xFF {
                gb.get_le16() as usize
            } else {
                gb.get_byte() as usize
            };

            let skip = gb.tell().max(0) as usize;
            if size > pkt.len().saturating_sub(skip) {
                return Err(AVERROR_INVALIDDATA);
            }

            let desc = inflate_zlib_bounded(&pkt[skip..skip + size], BLOCK_DATA_SIZE)
                .map_err(|_| AVERROR_INVALIDDATA)?;
            if desc.len() > BLOCK_DATA_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            block_data = desc;
            gb.skip(size);

            let mut bgb = GetByteStream::new(&block_data);
            let mut x: i64 = 0;
            for _ in 0..blocks {
                bgb.skip(4);
                let w = i32::from(bgb.get_le16());
                let h = i32::from(bgb.get_le16());
                if x + bpp as i64 * w as i64 * h as i64 > i32::MAX as i64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                x += bpp as i64 * w as i64 * h as i64;
            }

            if x >= 0xFFFF {
                gb.skip(3);
            } else if x >= 0xFF {
                gb.skip(2);
            } else {
                gb.skip(1);
            }
            pixel_data_start = gb.tell().max(0) as usize;
            pixel_bytes = x.max(0) as usize;

            gb = GetByteStream::new(&block_data);
        } else {
            gb.seek(2, SEEK_SET);
            let mut x: i64 = 0;
            for _ in 0..blocks {
                gb.skip(4);
                let w = i32::from(gb.get_le16());
                let h = i32::from(gb.get_le16());
                if x + bpp as i64 * w as i64 * h as i64 > i32::MAX as i64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                x += bpp as i64 * w as i64 * h as i64;
            }
            if x >= 0xFFFF {
                gb.skip(3);
            } else if x >= 0xFF {
                gb.skip(2);
            } else {
                gb.skip(1);
            }
            pixel_data_start = gb.tell().max(0) as usize;
            pixel_bytes = x.max(0) as usize;
            gb.seek(2, SEEK_SET);
        }

        if gb.bytes_left() < 8 * blocks as usize {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.frame_num == 0 {
            if let Some(prev) = self.prev.as_mut() {
                prev.data.fill(0);
            }
        }

        let pixel_start = pixel_data_start.min(pkt.len());
        let pixel_out =
            self.inflate_pixel_data(&pkt[pixel_start..], pixel_bytes.min(MAX_PIXEL_OUT))?;
        let mut out_pos = 0usize;

        for _ in 0..blocks {
            let x = i32::from(gb.get_le16());
            let y = i32::from(gb.get_le16());
            let w = i32::from(gb.get_le16());
            let h = i32::from(gb.get_le16());

            if blocks == 1 && x == 0 && y == 0 && w == width && h == height {
                intra = true;
            }

            if x + w > width || y + h > height {
                return Err(AVERROR_INVALIDDATA);
            }
            if w > width || h > height {
                return Err(AVERROR_INVALIDDATA);
            }

            let prev = self.prev.as_mut().ok_or(AVERROR_INVALIDDATA)?;
            let ls = prev.linesize;
            let mut dst = (height_usize.wrapping_sub(y.max(0) as usize).wrapping_sub(1))
                .wrapping_mul(ls)
                .wrapping_add(x.max(0) as usize * bpp);
            let row = (w.max(0) as usize) * bpp;
            for _ in 0..h.max(0) {
                let avail = pixel_out.len().saturating_sub(out_pos).min(row);
                if avail > 0 && dst < prev.data.len() {
                    let end = (dst + avail).min(prev.data.len());
                    prev.data[dst..end]
                        .copy_from_slice(&pixel_out[out_pos..out_pos + (end - dst)]);
                }
                out_pos = out_pos.saturating_add(row);
                dst = dst.saturating_sub(ls);
            }
        }

        if let Some(prev) = self.prev.as_mut() {
            prev.pict_type = if intra { 1 } else { 2 };
        }
        self.frame_num += 1;
        Ok(self.make_frame())
    }
}

impl Decoder for WcmvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        match par.bits_per_coded_sample {
            16 => {
                self.pix_fmt = AV_PIX_FMT_RGB565LE;
                self.bpp = 2;
            }
            24 => {
                self.pix_fmt = AV_PIX_FMT_BGR24;
                self.bpp = 3;
            }
            32 => {
                self.pix_fmt = AV_PIX_FMT_BGRA;
                self.bpp = 4;
            }
            _ => return Err(rustmpeg_util::error::AVERROR_PATCHWELCOME),
        }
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
                let frame = self.decode_packet(pkt.data())?;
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.prev = None;
        self.frame_num = 0;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_WCMV
    }

    fn name(&self) -> &'static str {
        "wcmv"
    }
}
