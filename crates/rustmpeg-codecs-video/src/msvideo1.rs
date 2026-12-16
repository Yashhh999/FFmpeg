//! Microsoft Video-1 decoder — literal port of `libavcodec/msvideo1.c`
//! (FFmpeg release/9.1).
//!
//! Two modes, selected at init by `bits_per_coded_sample`:
//!
//! * `== 8`  → 8-bit mode, output `AV_PIX_FMT_PAL8`. The 256-entry palette
//!   comes from `extradata` (if at least `AVPALETTE_SIZE` bytes) and is
//!   refreshed per packet from `AV_PKT_DATA_PALETTE` side data
//!   (`ff_copy_palette`). Blocks are skip / 1-colour / 2-colour / 8-colour.
//! * else    → 16-bit mode, output `AV_PIX_FMT_RGB555`. Blocks are skip /
//!   1-colour / 2-colour / 8-colour (the 8-colour variant is signalled by
//!   the high bit of the first colour word).
//!
//! Frames are decoded bottom-up in 4x4 blocks into a frame that is reused
//! across packets (`ff_reget_buffer`), so skipped blocks and rows that are
//! not covered by whole blocks keep the previous frame's pixels. The
//! palette plane of a PAL8 frame is likewise persistent: it is only
//! refreshed when `msvideo1_decode_8bit` runs to completion (a truncated
//! stream returns early from `CHECK_STREAM_PTR` *before* the palette copy).
//!
//! Every stream read is bounds-checked (`CHECK_STREAM_PTR` stops decoding
//! on truncation); malformed input can never panic.
//!
//! Documented limits: a freshly opened decoder starts with a zeroed
//! persistent plane and palette. Upstream's freshly allocated buffer contents
//! are unspecified (usually the first frame overwrites every whole block and
//! refreshes the palette, so this only differs for a truncated first packet).
//! `AVCodecContext.max_pixels` is not part of `AVCodecParameters`; only
//! `av_image_check_size`'s INT_MAX bound is enforced. Allocation failure
//! aborts in Rust where C returns `AVERROR(ENOMEM)`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSVIDEO1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB555};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AVPALETTE_SIZE` (libavutil/pixfmt.h).
pub const AVPALETTE_SIZE: usize = 1024;

/// `AV_PKT_DATA_PALETTE` (first entry of `enum AVPacketSideDataType`).
pub const AV_PKT_DATA_PALETTE: i32 = 0;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// Microsoft Video-1 decoder (`ff_msvideo1_decoder`).
#[derive(Debug)]
pub struct Msvideo1Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    /// `Msvideo1Context.mode_8bit`.
    mode_8bit: bool,
    /// `Msvideo1Context.pal` (native-endian `uint32_t[256]`).
    pal: [u32; 256],
    /// Contents of the persistent PAL8 palette plane (`frame->data[1]`).
    frame_pal: [u8; AVPALETTE_SIZE],
    /// Persistent pixel plane (`s->frame->data[0]`, reused across packets).
    plane: Vec<u8>,
    /// Bytes per row of `plane` (tightly packed: width or width*2).
    stride: usize,
}

impl Default for Msvideo1Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            mode_8bit: false,
            pal: [0; 256],
            frame_pal: [0; AVPALETTE_SIZE],
            plane: Vec::new(),
            stride: 0,
        }
    }
}

impl Msvideo1Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `AVPixelFormat` produced by this decoder.
    #[must_use]
    pub fn pix_fmt(&self) -> i32 {
        if self.mode_8bit {
            AV_PIX_FMT_PAL8
        } else {
            AV_PIX_FMT_RGB555
        }
    }

    /// `memcpy(frame->data[1], pal, AVPALETTE_SIZE)` (native endianness).
    fn pal_bytes(pal: &[u32; 256]) -> [u8; AVPALETTE_SIZE] {
        let mut out = [0u8; AVPALETTE_SIZE];
        for (i, v) in pal.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
        out
    }

    /// 8-bit block decoder (`msvideo1_decode_8bit`). Returns whether the
    /// palette copy at the end of the C function was reached.
    fn decode_8bit(&mut self, data: &[u8]) -> bool {
        let width = self.width as usize;
        let height = self.height as usize;
        let stride = self.stride;
        let blocks_wide = width / 4;
        let blocks_high = height / 4;
        let mut total_blocks = blocks_wide * blocks_high;
        let mut stream_ptr: usize = 0;
        let size = data.len();
        let mut skip_blocks: i32 = 0;
        let mut colors = [0u8; 8];
        let pixels = &mut self.plane;

        for block_y in (0..blocks_high).rev() {
            let mut block_ptr: i64 = ((block_y * 4 + 3) * stride) as i64;
            for _ in 0..blocks_wide {
                if skip_blocks != 0 {
                    block_ptr += 4;
                    skip_blocks -= 1;
                    total_blocks -= 1;
                    continue;
                }
                let mut pixel_ptr = block_ptr;

                // CHECK_STREAM_PTR(2)
                if stream_ptr + 2 > size {
                    return false;
                }
                let byte_a = data[stream_ptr];
                stream_ptr += 1;
                let byte_b = data[stream_ptr];
                stream_ptr += 1;

                if byte_a == 0 && byte_b == 0 && total_blocks == 0 {
                    // Dead upstream (every loop iteration decrements
                    // total_blocks exactly once, so it is >= 1 here), kept
                    // literal: the C `return` skips the palette copy.
                    return false;
                } else if byte_b & 0xFC == 0x84 {
                    // skip code, but don't count the current block
                    skip_blocks = (i32::from(byte_b - 0x84) << 8) + i32::from(byte_a) - 1;
                } else if byte_b < 0x80 {
                    // 2-color encoding
                    let mut flags = (u16::from(byte_b) << 8) | u16::from(byte_a);

                    // CHECK_STREAM_PTR(2)
                    if stream_ptr + 2 > size {
                        return false;
                    }
                    colors[0] = data[stream_ptr];
                    colors[1] = data[stream_ptr + 1];
                    stream_ptr += 2;

                    for _ in 0..4 {
                        for _ in 0..4 {
                            let px = (flags & 0x1) ^ 1;
                            flags >>= 1;
                            put_u8(pixels, pixel_ptr, colors[px as usize]);
                            pixel_ptr += 1;
                        }
                        pixel_ptr -= (stride + 4) as i64;
                    }
                } else if byte_b >= 0x90 {
                    // 8-color encoding
                    let mut flags = (u16::from(byte_b) << 8) | u16::from(byte_a);

                    // CHECK_STREAM_PTR(8)
                    if stream_ptr + 8 > size {
                        return false;
                    }
                    colors.copy_from_slice(&data[stream_ptr..stream_ptr + 8]);
                    stream_ptr += 8;

                    for pixel_y in 0..4usize {
                        for pixel_x in 0..4usize {
                            let idx = ((pixel_y & 0x2) << 1)
                                + (pixel_x & 0x2)
                                + usize::from((flags & 0x1) ^ 1);
                            flags >>= 1;
                            put_u8(pixels, pixel_ptr, colors[idx]);
                            pixel_ptr += 1;
                        }
                        pixel_ptr -= (stride + 4) as i64;
                    }
                } else {
                    // 1-color encoding
                    colors[0] = byte_a;
                    for _ in 0..4 {
                        for _ in 0..4 {
                            put_u8(pixels, pixel_ptr, colors[0]);
                            pixel_ptr += 1;
                        }
                        pixel_ptr -= (stride + 4) as i64;
                    }
                }

                block_ptr += 4;
                total_blocks -= 1;
            }
        }
        true
    }

    /// 16-bit block decoder (`msvideo1_decode_16bit`).
    fn decode_16bit(&mut self, data: &[u8]) {
        let width = self.width as usize;
        let height = self.height as usize;
        let stride = self.stride / 2; // in uint16_t units (linesize[0] / 2)
        let blocks_wide = width / 4;
        let blocks_high = height / 4;
        let mut total_blocks = blocks_wide * blocks_high;
        let mut stream_ptr: usize = 0;
        let size = data.len();
        let mut skip_blocks: i32 = 0;
        let mut colors = [0u16; 8];
        let pixels = &mut self.plane;

        for block_y in (0..blocks_high).rev() {
            let mut block_ptr: i64 = ((block_y * 4 + 3) * stride) as i64;
            for _ in 0..blocks_wide {
                if skip_blocks != 0 {
                    block_ptr += 4;
                    skip_blocks -= 1;
                    total_blocks -= 1;
                    continue;
                }
                let mut pixel_ptr = block_ptr;

                // CHECK_STREAM_PTR(2)
                if stream_ptr + 2 > size {
                    return;
                }
                let byte_a = data[stream_ptr];
                stream_ptr += 1;
                let byte_b = data[stream_ptr];
                stream_ptr += 1;

                if byte_a == 0 && byte_b == 0 && total_blocks == 0 {
                    return;
                } else if byte_b & 0xFC == 0x84 {
                    skip_blocks = (i32::from(byte_b - 0x84) << 8) + i32::from(byte_a) - 1;
                } else if byte_b < 0x80 {
                    // 2- or 8-color encoding modes
                    let mut flags = (u16::from(byte_b) << 8) | u16::from(byte_a);

                    // CHECK_STREAM_PTR(4)
                    if stream_ptr + 4 > size {
                        return;
                    }
                    colors[0] = read_le16(data, stream_ptr);
                    stream_ptr += 2;
                    colors[1] = read_le16(data, stream_ptr);
                    stream_ptr += 2;

                    if colors[0] & 0x8000 != 0 {
                        // 8-color encoding
                        if stream_ptr + 12 > size {
                            return;
                        }
                        for c in 2..8 {
                            colors[c] = read_le16(data, stream_ptr);
                            stream_ptr += 2;
                        }
                        for pixel_y in 0..4usize {
                            for pixel_x in 0..4usize {
                                let idx = ((pixel_y & 0x2) << 1)
                                    + (pixel_x & 0x2)
                                    + usize::from((flags & 0x1) ^ 1);
                                flags >>= 1;
                                put_u16(pixels, pixel_ptr, colors[idx]);
                                pixel_ptr += 1;
                            }
                            pixel_ptr -= (stride + 4) as i64;
                        }
                    } else {
                        // 2-color encoding
                        for _ in 0..4 {
                            for _ in 0..4 {
                                let px = (flags & 0x1) ^ 1;
                                flags >>= 1;
                                put_u16(pixels, pixel_ptr, colors[px as usize]);
                                pixel_ptr += 1;
                            }
                            pixel_ptr -= (stride + 4) as i64;
                        }
                    }
                } else {
                    // otherwise, it's a 1-color block
                    colors[0] = (u16::from(byte_b) << 8) | u16::from(byte_a);
                    for _ in 0..4 {
                        for _ in 0..4 {
                            put_u16(pixels, pixel_ptr, colors[0]);
                            pixel_ptr += 1;
                        }
                        pixel_ptr -= (stride + 4) as i64;
                    }
                }

                block_ptr += 4;
                total_blocks -= 1;
            }
        }
    }

    /// `msvideo1_decode_frame` body.
    fn decode_frame_inner(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let data = pkt.data();
        let buf_size = data.len();

        // Discard frame if it is smaller than the minimum frame size.
        // C: if (buf_size < (avctx->width/4) * (avctx->height/4) / 512)
        let min_size = (self.width / 4).wrapping_mul(self.height / 4) / 512;
        if (buf_size as i64) < i64::from(min_size) {
            return Err(AVERROR_INVALIDDATA);
        }

        // ff_reget_buffer -> ff_get_buffer: av_image_check_size2() rejects
        // absurd dimensions with AVERROR(EINVAL) before any allocation.
        // (AVCodecContext.max_pixels is not part of AVCodecParameters.)
        let w = self.width as u64;
        let h = self.height as u64;
        if (w + 128).wrapping_mul(h + 128) > i32::MAX as u64 {
            return Err(AVERROR_EINVAL);
        }

        // ff_reget_buffer: reuse the persistent plane.
        let need = self.stride * self.height as usize;
        if self.plane.len() != need {
            self.plane = vec![0u8; need];
        }

        if self.mode_8bit {
            // ff_copy_palette(s->pal, avpkt, avctx): first matching side data
            // entry; only an exactly AVPALETTE_SIZE-byte payload is copied.
            for (ty, bytes) in &pkt.side_data {
                if *ty == AV_PKT_DATA_PALETTE {
                    if bytes.len() == AVPALETTE_SIZE {
                        for i in 0..256 {
                            self.pal[i] = u32::from_ne_bytes(
                                bytes[i * 4..i * 4 + 4].try_into().unwrap(),
                            );
                        }
                    }
                    break;
                }
            }
            if self.decode_8bit(data) {
                // make the palette available on the way out
                self.frame_pal = Self::pal_bytes(&self.pal);
            }
        } else {
            self.decode_16bit(data);
        }

        let mut frame = AVFrame::new();
        frame.format = self.pix_fmt();
        frame.width = self.width;
        frame.height = self.height;
        frame.pts = pkt.pts;
        frame.pkt_duration = pkt.duration;
        frame.time_base = pkt.time_base;
        frame.linesize[0] = self.stride as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        if self.mode_8bit {
            frame.linesize[1] = AVPALETTE_SIZE as i32;
            frame.buf[1] = Some(AVBuffer::from_bytes(&self.frame_pal));
        }
        Ok(frame)
    }
}

/// Bounded 8-bit write (the C code indexes a valid frame, but malformed input
/// must never panic here).
#[inline]
fn put_u8(plane: &mut [u8], idx: i64, val: u8) {
    if idx >= 0 {
        if let Some(p) = plane.get_mut(idx as usize) {
            *p = val;
        }
    }
}

/// Bounded native-endian 16-bit write.
#[inline]
fn put_u16(plane: &mut [u8], idx: i64, val: u16) {
    if idx >= 0 {
        let o = (idx as usize).saturating_mul(2);
        if let Some(p) = plane.get_mut(o..o.saturating_add(2)) {
            p.copy_from_slice(&val.to_ne_bytes());
        }
    }
}

#[inline]
fn read_le16(data: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([data[off], data[off + 1]])
}

impl Decoder for Msvideo1Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // msvideo1_decode_init: if (avctx->width < 4 || avctx->height < 4)
        if par.width < 4 || par.height < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        // figure out the colorspace based on the presence of a palette
        if par.bits_per_coded_sample == 8 {
            self.mode_8bit = true;
            if par.extradata.len() >= AVPALETTE_SIZE {
                for i in 0..256 {
                    self.pal[i] = u32::from_ne_bytes(
                        par.extradata[i * 4..i * 4 + 4].try_into().unwrap(),
                    );
                }
            }
            self.stride = par.width as usize;
        } else {
            self.mode_8bit = false;
            self.stride = par.width as usize * 2;
        }
        self.plane.clear();
        self.frame_pal = [0; AVPALETTE_SIZE];
        self.queue.clear();
        self.flushed = false;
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
                let frame = self.decode_frame_inner(pkt)?;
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
        // avcodec_flush_buffers: pending output is dropped; the private frame
        // buffer (and its contents) survives.
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MSVIDEO1
    }

    fn name(&self) -> &'static str {
        "msvideo1"
    }
}
