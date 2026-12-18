//! Electronic Arts CMV video decoder - literal port of `libavcodec/eacmv.c`.
//!
//! PAL8 output with a delta-coded 4x4 block inter mode: block codes in the
//! packet select either raw 4x4 blocks, motion compensation from the previous
//! frame (`last_frame`) or from the frame before that (`last2_frame`), or a
//! per-block motion vector. The `MVIh` chunk carries the dimensions, frame
//! rate and a partial palette.
//!
//! C buffer arithmetic is preserved: reads past the packet end behave like
//! the zero-padded `AVPacket` buffer upstream relies on (Rust slices return 0
//! instead of reading padding) and every destination write is bounds-checked
//! against the allocated frame, so malformed input can never panic.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CMV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)` (av_image_check_size failure).
const AVERROR_EINVAL: i32 = -22;

/// `EA_PREAMBLE_SIZE`.
const EA_PREAMBLE_SIZE: usize = 8;
/// `MKTAG('M', 'V', 'I', 'h')`.
const MVIH_TAG: u32 = u32::from_le_bytes(*b"MVIh");
/// `AVPALETTE_COUNT`.
const AVPALETTE_COUNT: usize = 256;
/// `AVPALETTE_SIZE` (256 * 4).
const AVPALETTE_SIZE: usize = 1024;

#[inline]
fn rl16(buf: &[u8], pos: usize) -> u16 {
    u16::from_le_bytes([
        buf.get(pos).copied().unwrap_or(0),
        buf.get(pos + 1).copied().unwrap_or(0),
    ])
}

#[inline]
fn rl32(buf: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes([
        buf.get(pos).copied().unwrap_or(0),
        buf.get(pos + 1).copied().unwrap_or(0),
        buf.get(pos + 2).copied().unwrap_or(0),
        buf.get(pos + 3).copied().unwrap_or(0),
    ])
}

#[inline]
fn rb32(buf: &[u8], pos: usize) -> u32 {
    u32::from_be_bytes([
        buf.get(pos).copied().unwrap_or(0),
        buf.get(pos + 1).copied().unwrap_or(0),
        buf.get(pos + 2).copied().unwrap_or(0),
        buf.get(pos + 3).copied().unwrap_or(0),
    ])
}

/// `av_image_check_size()` for the dimensions this decoder accepts: both
/// positive and the row/picture arithmetic inside `int`.
fn image_check_size(w: i32, h: i32) -> Result<(), i32> {
    let w = i64::from(w);
    let h = i64::from(h);
    let stride = 8 * w + 128 * 8;
    if w <= 0
        || h <= 0
        || w > i64::from(i32::MAX)
        || h > i64::from(i32::MAX)
        || stride >= i64::from(i32::MAX)
        || stride * (h + 128) >= i64::from(i32::MAX)
    {
        return Err(AVERROR_EINVAL);
    }
    Ok(())
}

/// Electronic Arts CMV decoder.
#[derive(Debug)]
pub struct CmvDecoder {
    // `CmvContext`
    av_width: i32,
    av_height: i32,
    palette: [u32; AVPALETTE_COUNT],
    last_frame: Option<AVFrame>,
    last2_frame: Option<AVFrame>,
    // decoder plumbing
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for CmvDecoder {
    fn default() -> Self {
        Self {
            av_width: 0,
            av_height: 0,
            palette: [0; AVPALETTE_COUNT],
            last_frame: None,
            last2_frame: None,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl CmvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `cmv_process_header`: dimensions, frame rate and palette chunk.
    fn process_header(&mut self, buf: &[u8]) -> Result<(), i32> {
        if buf.len() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = rl16(buf, 4) as i32;
        let height = rl16(buf, 6) as i32;

        if width != self.av_width || height != self.av_height {
            self.last_frame = None;
            self.last2_frame = None;
        }

        // `ff_set_dimensions` (the frame rate is metadata only).
        image_check_size(width, height)?;
        self.av_width = width;
        self.av_height = height;

        let pal_start = rl16(buf, 12) as usize;
        let pal_count = rl16(buf, 14) as usize;

        let mut pos = 16usize;
        let mut i = pal_start;
        while i < pal_start + pal_count && i < AVPALETTE_COUNT && buf.len() - pos >= 3 {
            let rgb = ((buf[pos] as u32) << 16) | ((buf[pos + 1] as u32) << 8) | buf[pos + 2] as u32;
            self.palette[i] = 0xFF00_0000 | rgb;
            pos += 3;
            i += 1;
        }
        Ok(())
    }

    /// `cmv_decode_intra`: plain rows of `width` palette indices.
    fn decode_intra(&self, frame: &mut AVFrame, buf: &[u8]) {
        let w = self.av_width.max(0) as usize;
        let h = self.av_height.max(0) as usize;
        let stride = frame.linesize[0].max(0) as usize;
        let dst = frame.plane_mut(0);
        let mut pos = 0usize;
        for i in 0..h {
            if buf.len().saturating_sub(pos) < w {
                break;
            }
            if (i + 1) * stride > dst.len() || pos + w > buf.len() {
                break;
            }
            dst[i * stride..i * stride + w].copy_from_slice(&buf[pos..pos + w]);
            pos += w;
        }
    }

    /// `cmv_motcomp`: 4x4 block copy with zero fill outside the picture.
    #[allow(clippy::too_many_arguments)]
    fn motcomp(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        x: usize,
        y: usize,
        xoffset: i32,
        yoffset: i32,
        width: usize,
        height: usize,
    ) {
        for j in y..y + 4 {
            for i in x..x + 4 {
                let sx = i as i32 + xoffset;
                let sy = j as i32 + yoffset;
                let v = if sx >= 0 && sx < width as i32 && sy >= 0 && sy < height as i32 {
                    let si = sy as usize * src_stride + sx as usize;
                    src.get(si).copied().unwrap_or(0)
                } else {
                    0
                };
                let di = j * dst_stride + i;
                if let Some(slot) = dst.get_mut(di) {
                    *slot = v;
                }
            }
        }
    }

    /// `cmv_decode_inter`: per-4x4-block codes.
    fn decode_inter(&self, frame: &mut AVFrame, buf: &[u8]) {
        let w = self.av_width.max(0) as usize;
        let h = self.av_height.max(0) as usize;
        let mut raw = w * h / 16;
        let dst_stride = frame.linesize[0].max(0) as usize;
        let dst = frame.plane_mut(0);
        let last = self.last_frame.as_ref();
        let last2 = self.last2_frame.as_ref();

        let mut i = 0usize;
        for y in 0..h / 4 {
            for x in 0..w / 4 {
                if buf.len() <= i {
                    break;
                }
                if buf[i] == 0xFF {
                    let (dy, dx) = (y * 4, x * 4);
                    if raw + 16 < buf.len() && buf[raw] == 0xFF {
                        /* intra */
                        raw += 1;
                        for r in 0..4 {
                            let so = raw + r * 4;
                            let do_ = (dy + r) * dst_stride + dx;
                            if so + 4 <= buf.len() && do_ + 4 <= dst.len() {
                                dst[do_..do_ + 4].copy_from_slice(&buf[so..so + 4]);
                            }
                        }
                        raw += 16;
                    } else if raw < buf.len() {
                        /* inter using second-last frame as reference */
                        let b = buf[raw];
                        let xoffset = (b & 0xF) as i32 - 7;
                        let yoffset = (b >> 4) as i32 - 7;
                        if let Some(l2) = last2 {
                            if l2.plane_exists(0) {
                                let src = l2.plane(0);
                                let src_stride = l2.linesize[0].max(0) as usize;
                                Self::motcomp(
                                    dst, dst_stride, src, src_stride, dx, dy, xoffset, yoffset, w,
                                    h,
                                );
                            }
                        }
                        raw += 1;
                    }
                } else {
                    /* inter using last frame as reference */
                    let b = buf[i];
                    let xoffset = (b & 0xF) as i32 - 7;
                    let yoffset = (b >> 4) as i32 - 7;
                    if let Some(l) = last {
                        if l.plane_exists(0) {
                            let src = l.plane(0);
                            let src_stride = l.linesize[0].max(0) as usize;
                            Self::motcomp(
                                dst, dst_stride, src, src_stride, x * 4, y * 4, xoffset, yoffset,
                                w, h,
                            );
                        }
                    }
                }
                i += 1;
            }
        }
    }

    fn get_buffer(&self) -> Result<AVFrame, i32> {
        let w = self.av_width.max(0) as usize;
        let h = self.av_height.max(0) as usize;
        if w == 0 || h == 0 || w.checked_mul(h).is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = self.av_width;
        frame.height = self.av_height;
        frame.linesize[0] = self.av_width;
        frame.buf[0] = Some(AVBuffer::new(w * h));
        frame.buf[1] = Some(AVBuffer::new(AVPALETTE_SIZE));
        Ok(frame)
    }

    fn decode_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < EA_PREAMBLE_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pos = 0usize;
        if rl32(data, 0) == MVIH_TAG || rb32(data, 0) == MVIH_TAG {
            let size = rl32(data, 4) as usize;
            self.process_header(&data[EA_PREAMBLE_SIZE..])?;
            if size > data.len() - EA_PREAMBLE_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            pos += size;
        }

        image_check_size(self.av_width, self.av_height)?;

        pos += EA_PREAMBLE_SIZE;
        let rest = if pos <= data.len() { &data[pos..] } else { &[] };
        let first = rest.first().copied().unwrap_or(0);
        // `discard_damaged_percentage` defaults to 0 in the CLI.
        if first & 1 == 0
            && (rest.len() as i64) < i64::from(self.av_width) * i64::from(self.av_height)
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut frame = self.get_buffer()?;

        let mut pal = [0u8; AVPALETTE_SIZE];
        for (i, v) in self.palette.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));

        let payload = if rest.len() >= 2 { &rest[2..] } else { &[] };
        if first & 1 == 1 {
            self.decode_inter(&mut frame, payload);
            frame.pict_type = rustmpeg_util::frame::picture_type::P;
        } else {
            self.decode_intra(&mut frame, payload);
            frame.pict_type = rustmpeg_util::frame::picture_type::I;
        }

        self.last2_frame = self.last_frame.take();
        self.last_frame = Some(frame.clone_ref());
        Ok(frame)
    }
}

impl Decoder for CmvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.av_width = par.width;
        self.av_height = par.height;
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
                let frame = self.decode_inner(pkt.data())?;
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
        self.last_frame = None;
        self.last2_frame = None;
        self.palette = [0; AVPALETTE_COUNT];
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_CMV
    }

    fn name(&self) -> &'static str {
        "eacmv"
    }
}
