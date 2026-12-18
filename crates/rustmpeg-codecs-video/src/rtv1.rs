//! RTV1 (RivaTuner Video) decoder - port of `libavcodec/rtv1.c`
//! with the DXT1 texture block decompressor from `libavcodec/texturedsp.c`.
//!
//! The bitstream is a 16-byte header (`DXT1` tag, flags, width, height)
//! followed by 4x4 block commands: raw DXT1 color blocks, zero-color
//! blocks, run-length repeats of the previous block, or uncompressed
//! 24-bit BGR blocks. Frames are written bottom-up into the output.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RTV1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AV_PIX_FMT_BGR0` (the util crate only exposes it through the name table).
const AV_PIX_FMT_BGR0: i32 = 121;

/// Clamped little-endian byte reader mirroring `GetByteContext`.
struct Gbc<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Gbc<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// `bytestream2_get_le16u`: reads zero bytes past the end.
    fn get_le16(&mut self) -> u16 {
        let mut v = 0u16;
        for i in 0..2 {
            if let Some(&b) = self.data.get(self.pos + i) {
                v |= u16::from(b) << (8 * i);
            }
        }
        self.pos = self.pos.saturating_add(2);
        v
    }

    /// `bytestream2_get_le24u`.
    fn get_le24(&mut self) -> u32 {
        let mut v = 0u32;
        for i in 0..3 {
            if let Some(&b) = self.data.get(self.pos + i) {
                v |= u32::from(b) << (8 * i);
            }
        }
        self.pos = self.pos.saturating_add(3);
        v
    }

    /// `bytestream2_get_le32u`.
    fn get_le32(&mut self) -> u32 {
        let mut v = 0u32;
        for i in 0..4 {
            if let Some(&b) = self.data.get(self.pos + i) {
                v |= u32::from(b) << (8 * i);
            }
        }
        self.pos = self.pos.saturating_add(4);
        v
    }
}

/// `extract_color`: RGB565 pair to four RGBA pixels (alpha always 255
/// for the plain DXT1 variant).
fn extract_color(colors: &mut [u32; 4], color0: u16, color1: u16) {
    let c = |color: u16| -> (u8, u8, u8) {
        let mut tmp = i32::from(color >> 11) * 255 + 16;
        let r = ((tmp / 32 + tmp) / 32) as u8;
        tmp = i32::from((color & 0x07E0) >> 5) * 255 + 32;
        let g = ((tmp / 64 + tmp) / 64) as u8;
        tmp = i32::from(color & 0x001F) * 255 + 16;
        let b = ((tmp / 32 + tmp) / 32) as u8;
        (r, g, b)
    };
    let (r0, g0, b0) = c(color0);
    let (r1, g1, b1) = c(color1);
    let rgba = |r: u8, g: u8, b: u8| {
        u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16) | (255 << 24)
    };
    if color0 > color1 {
        colors[0] = rgba(r0, g0, b0);
        colors[1] = rgba(r1, g1, b1);
        colors[2] = rgba(
            ((2 * i32::from(r0) + i32::from(r1)) / 3) as u8,
            ((2 * i32::from(g0) + i32::from(g1)) / 3) as u8,
            ((2 * i32::from(b0) + i32::from(b1)) / 3) as u8,
        );
        colors[3] = rgba(
            ((2 * i32::from(r1) + i32::from(r0)) / 3) as u8,
            ((2 * i32::from(g1) + i32::from(g0)) / 3) as u8,
            ((2 * i32::from(b1) + i32::from(b0)) / 3) as u8,
        );
    } else {
        colors[0] = rgba(r0, g0, b0);
        colors[1] = rgba(r1, g1, b1);
        colors[2] = rgba(
            ((i32::from(r0) + i32::from(r1)) / 2) as u8,
            ((i32::from(g0) + i32::from(g1)) / 2) as u8,
            ((i32::from(b0) + i32::from(b1)) / 2) as u8,
        );
        colors[3] = 255 << 24;
    }
}

/// `dxt1_block`: expands one 8-byte DXT1 block into 4x4 RGBA pixels.
fn dxt1_block(dst: &mut [u8], stride: isize, block: &[u8; 8]) {
    let color0 = u16::from_le_bytes([block[0], block[1]]);
    let color1 = u16::from_le_bytes([block[2], block[3]]);
    let mut code = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let mut colors = [0u32; 4];
    extract_color(&mut colors, color0, color1);
    let mut row = 0isize;
    for _y in 0..4 {
        for x in 0..4 {
            let pixel = colors[(code & 3) as usize];
            code >>= 2;
            let off = row * stride + (x * 4) as isize;
            if off >= 0 {
                let o = off as usize;
                if o + 4 <= dst.len() {
                    dst[o..o + 4].copy_from_slice(&pixel.to_le_bytes());
                }
            }
        }
        row += 1;
    }
}

/// RTV1 decoder.
#[derive(Debug)]
pub struct Rtv1Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for Rtv1Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl Rtv1Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame(&mut self, pkt: &[u8]) -> Result<AVFrame, i32> {
        if pkt.len() < 22 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = Gbc::new(pkt);
        if gb.get_le32() != u32::from_le_bytes(*b"DXT1") {
            return Err(AVERROR_INVALIDDATA);
        }
        let flags = gb.get_le32();
        let width = gb.get_le32();
        let height = gb.get_le32();
        // Upstream compares against INT_MAX-4U in unsigned arithmetic and
        // then relies on ff_set_dimensions; we additionally bound the
        // allocation so garbage can never abort the process on OOM.
        if width == 0 || height == 0 || width > 65535 || height > 65535 {
            return Err(AVERROR_INVALIDDATA);
        }
        if width
            .checked_mul(height)
            .is_none_or(|n| n > (1 << 26))
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = width as usize;
        let height = height as usize;
        let cw = width.wrapping_add(3) & !3;
        let ch = height.wrapping_add(3) & !3;
        let stride = cw
            .checked_mul(4)
            .ok_or(AVERROR_INVALIDDATA)?;
        let total = stride
            .checked_mul(ch)
            .ok_or(AVERROR_INVALIDDATA)?;
        let mut buf = vec![0u8; total];

        let mut block = [0u8; 8];
        let mut run = 0i32;
        // `dst` walks bottom-up: start at the last coded row.
        let mut dst_row = ch as isize - 1;
        let mut y = 0usize;
        while y < height {
            let mut x = 0usize;
            while x < width * 4 {
                let mut mode = 0;
                if run != 0 {
                    run -= 1;
                    if run > 0 {
                        write_block(&mut buf, dst_row, x, stride, &block);
                        x += 16;
                        continue;
                    }
                }
                if gb.bytes_left() < 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let a = gb.get_le16();
                let b = gb.get_le16();
                if a == b && flags != 0 {
                    block[4..8].copy_from_slice(&[0; 4]);
                } else if a == 1 && b == 0xffff {
                    mode = 1;
                } else if b != 0 && a == 0 {
                    run = i32::from(b);
                } else {
                    block[0..2].copy_from_slice(&a.to_le_bytes());
                    block[2..4].copy_from_slice(&b.to_le_bytes());
                    block[4..8].copy_from_slice(&gb.get_le32().to_le_bytes());
                }
                if run != 0 && mode == 0 {
                    write_block(&mut buf, dst_row, x, stride, &block);
                } else if mode == 0 {
                    block[0..2].copy_from_slice(&a.to_le_bytes());
                    block[2..4].copy_from_slice(&b.to_le_bytes());
                    write_block(&mut buf, dst_row, x, stride, &block);
                } else {
                    if gb.bytes_left() < 12 * 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for by in 0..4usize {
                        let row = dst_row - by as isize;
                        if row < 0 {
                            continue;
                        }
                        for bx in 0..4usize {
                            let v = gb.get_le24();
                            let off = (row as usize) * stride + x + bx * 4;
                            if off + 4 <= buf.len() {
                                buf[off..off + 3].copy_from_slice(&v.to_le_bytes()[..3]);
                                buf[off + 3] = 0;
                            }
                        }
                    }
                }
                x += 16;
            }
            dst_row -= 4;
            y += 4;
        }

        // Crop the visible top-left region out of the bottom-up buffer.
        let mut out = Vec::with_capacity(width * height * 4);
        for row in 0..height {
            let o = row * stride;
            out.extend_from_slice(&buf[o..o + width * 4]);
        }

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_BGR0;
        frame.width = width as i32;
        frame.height = height as i32;
        frame.linesize[0] = (width * 4) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        Ok(frame)
    }
}

/// Writes one DXT1 block at `(row, x)` of the bottom-up framebuffer.
fn write_block(buf: &mut [u8], row: isize, x: usize, stride: usize, block: &[u8; 8]) {
    if row < 0 {
        return;
    }
    let base = row as usize * stride + x;
    if base >= buf.len() {
        return;
    }
    // The block occupies 4 rows going *up* (negative stride in the C code).
    let mut tmp = [0u8; 4 * 16];
    dxt1_block(&mut tmp, 16, block);
    for by in 0..4usize {
        let r = row - by as isize;
        if r < 0 {
            continue;
        }
        let off = r as usize * stride + x;
        if off + 16 <= buf.len() {
            buf[off..off + 16].copy_from_slice(&tmp[by * 16..by * 16 + 16]);
        }
    }
}

impl Decoder for Rtv1Decoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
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
                let frame = self.decode_frame(pkt.data())?;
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RTV1
    }

    fn name(&self) -> &'static str {
        "rtv1"
    }
}
