//! Gryphon's Anim Compressor decoder - port of `libavcodec/arbc.c`
//! (release/9.1). RGB24 frame with a persistent previous frame; segments
//! fill 4x4 / 16x16 / 64x64 / 256x256 / 1024x1024 tiles from a bitmask.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ARBC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// `AV_FRAME_FLAG_KEY` (libavutil/frame.h).
const AV_FRAME_FLAG_KEY: i32 = 1 << 1;

/// `GetByteContext` (libavcodec/bytestream.h), checked variant.
///
/// Reads past the end return 0 and leave the position at the end, exactly
/// like `bytestream2_get_*`.
struct GetByte<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> GetByte<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    #[inline]
    fn get_byte(&mut self) -> u8 {
        if self.pos < self.buf.len() {
            let v = self.buf[self.pos];
            self.pos += 1;
            v
        } else {
            0
        }
    }

    #[inline]
    fn get_le16(&mut self) -> u16 {
        let lo = self.get_byte();
        let hi = self.get_byte();
        u16::from(lo) | (u16::from(hi) << 8)
    }

    /// `bytestream2_skip`: clamp to the end of the buffer.
    #[inline]
    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.buf.len());
    }
}

/// ARBC decoder.
#[derive(Debug)]
pub struct ArbcDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    /// `prev_frame` plane (persistent reference frame).
    prev_plane: Option<Vec<u8>>,
}

impl Default for ArbcDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            prev_plane: None,
        }
    }
}

impl ArbcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `fill_tile4`: 4x4 tiles, one mask bit per pixel.
    fn fill_tile4(
        gb: &mut GetByte<'_>,
        plane: &mut [u8],
        stride: usize,
        width: i32,
        height: i32,
        color: i32,
    ) -> i32 {
        let nb_tiles = i32::from(gb.get_le16());
        let h = height - 1;
        let mut pixels_overwritten = 0i32;

        // i64 comparison: C `int` would overflow for absurd dimensions.
        if (i64::from(width) / 4 + 1) * (i64::from(height) / 4 + 1) < i64::from(nb_tiles) {
            return 0;
        }

        for _ in 0..nb_tiles {
            let y = i32::from(gb.get_byte());
            let x = i32::from(gb.get_byte());
            let mut mask = gb.get_le16();
            let start_y = y * 4;
            let start_x = x * 4;
            let end_y = start_y + 4;
            let end_x = start_x + 4;

            for j in start_y..end_y {
                for k in start_x..end_x {
                    if mask & 0x8000 != 0 {
                        if j >= height || k >= width {
                            mask <<= 1;
                            continue;
                        }
                        let off = stride * (h - j) as usize + 3 * k as usize;
                        plane[off] = (color >> 16) as u8;
                        plane[off + 1] = (color >> 8) as u8;
                        plane[off + 2] = color as u8;
                        pixels_overwritten = pixels_overwritten.wrapping_add(1);
                    }
                    mask <<= 1;
                }
            }
        }
        pixels_overwritten
    }

    /// `fill_tileX`: `tile_width` x `tile_height` tiles, one mask bit per
    /// 4x4 sub-block.
    #[allow(clippy::too_many_arguments)]
    fn fill_tilex(
        gb: &mut GetByte<'_>,
        plane: &mut [u8],
        stride: usize,
        width: i32,
        height: i32,
        tile_width: i32,
        tile_height: i32,
        color: i32,
    ) -> i32 {
        let step_h = tile_height / 4;
        let step_w = tile_width / 4;
        let nb_tiles = i32::from(gb.get_le16());
        let h = height - 1;
        let mut pixels_overwritten = 0i32;

        // i64 comparison: C `int` would overflow for absurd dimensions.
        if (i64::from(width) / i64::from(tile_width) + 1)
            * (i64::from(height) / i64::from(tile_height) + 1)
            < i64::from(nb_tiles)
        {
            return 0;
        }

        for _ in 0..nb_tiles {
            let y = i32::from(gb.get_byte());
            let x = i32::from(gb.get_byte());
            let mut mask = gb.get_le16();
            let start_y = y * tile_height;
            let start_x = x * tile_width;
            let end_y = start_y + tile_height;
            let end_x = start_x + tile_width;

            if start_x >= width || start_y >= height {
                continue;
            }

            let mut j = start_y;
            while j < end_y {
                let mut k = start_x;
                while k < end_x {
                    if mask & 0x8000 != 0 {
                        for m in 0..step_h {
                            for n in 0..step_w {
                                if j + m >= height || k + n >= width {
                                    continue;
                                }
                                let off = stride * (h - (j + m)) as usize + 3 * (k + n) as usize;
                                plane[off] = (color >> 16) as u8;
                                plane[off + 1] = (color >> 8) as u8;
                                plane[off + 2] = color as u8;
                            }
                        }
                        // C `int` arithmetic: may go negative for tiles that
                        // extend past the frame (FFMIN of a negative delta).
                        pixels_overwritten = pixels_overwritten.wrapping_add(
                            std::cmp::min(step_h, height - j) * std::cmp::min(step_w, width - k),
                        );
                    }
                    mask <<= 1;
                    k += step_w;
                }
                j += step_h;
            }
        }
        pixels_overwritten
    }

    /// `decode_frame` body. Returns `Ok(None)` when the packet produces no
    /// frame (`nb_segments == 0`).
    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let width = self.width;
        let height = self.height;
        let stride = width as usize * 3;

        if data.len() < 10 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb = GetByte::new(data);
        gb.skip(8);
        let nb_segments = i32::from(gb.get_le16());
        if nb_segments == 0 {
            return Ok(None);
        }
        if 7 * nb_segments > gb.bytes_left() as i32 {
            return Err(AVERROR_INVALIDDATA);
        }

        // C allocates a fresh, uninitialized buffer for the first frame;
        // the safe port zeroes it. Frames are only compared where the C
        // stream writes every pixel (or after a full previous frame).
        let mut plane = match &self.prev_plane {
            Some(p) => p.clone(),
            None => vec![0u8; stride * height as usize],
        };
        let mut prev_pixels = width * height;

        for _ in 0..nb_segments {
            if gb.bytes_left() == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut fill = i32::from(gb.get_byte()) << 16;
            gb.skip(1);
            fill |= i32::from(gb.get_byte()) << 8;
            gb.skip(1);
            fill |= i32::from(gb.get_byte());
            gb.skip(1);
            let resolution_flag = gb.get_byte();

            if resolution_flag & 0x10 != 0 {
                let n =
                    Self::fill_tilex(&mut gb, &mut plane, stride, width, height, 1024, 1024, fill);
                prev_pixels = prev_pixels.wrapping_sub(n);
            }
            if resolution_flag & 0x08 != 0 {
                let n =
                    Self::fill_tilex(&mut gb, &mut plane, stride, width, height, 256, 256, fill);
                prev_pixels = prev_pixels.wrapping_sub(n);
            }
            if resolution_flag & 0x04 != 0 {
                let n = Self::fill_tilex(&mut gb, &mut plane, stride, width, height, 64, 64, fill);
                prev_pixels = prev_pixels.wrapping_sub(n);
            }
            if resolution_flag & 0x02 != 0 {
                let n = Self::fill_tilex(&mut gb, &mut plane, stride, width, height, 16, 16, fill);
                prev_pixels = prev_pixels.wrapping_sub(n);
            }
            if resolution_flag & 0x01 != 0 {
                let n = Self::fill_tile4(&mut gb, &mut plane, stride, width, height, fill);
                prev_pixels = prev_pixels.wrapping_sub(n);
            }
        }

        self.prev_plane = Some(plane.clone());

        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = AV_PIX_FMT_RGB24;
        frame.linesize[0] = stride as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        frame.flags = if prev_pixels <= 0 {
            AV_FRAME_FLAG_KEY
        } else {
            0
        };
        Ok(Some(frame))
    }
}

impl Decoder for ArbcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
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
                if let Some(frame) = self.decode(pkt.data())? {
                    self.queue.push_back(frame);
                }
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
        // decode_flush: av_frame_unref(s->prev_frame)
        self.prev_plane = None;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ARBC
    }

    fn name(&self) -> &'static str {
        "arbc"
    }
}
