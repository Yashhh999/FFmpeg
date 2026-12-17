//! Discworld II BMV video decoder.
//!
//! Literal port of FFmpeg release/9.1 `libavcodec/bmvvideo.c`.
//!
//! The codec is a paletted (8-bit) full-screen RLE variant: every frame is a
//! 640x429 PAL8 image. The packet starts with a flag byte selecting optional
//! audio blobs, command data, a 256-entry palette and a screen offset, followed
//! by a nibble-oriented run-length stream that fills a 640x430 scratch frame.
//! Runs are either copies from an earlier part of the frame (screen scroll),
//! literal bytes from the packet, or runs of a single colour.
//!
//! Deliberate differences from upstream:
//! - Out-of-range reads/writes that would be undefined behaviour in C are
//!   reported as `AVERROR_INVALIDDATA` instead of panicking. Valid streams
//!   never take those paths; the explicit boundary checks are ported
//!   one-for-one from the C code.
//! - `av_assert0(len > 0)` (a hard abort in C) maps to
//!   `AVERROR_INVALIDDATA`; malformed input must never abort the process.
//! - The BMV container is not part of this crate: callers feed the video
//!   packets produced by `libavformat/bmv.c` (`[type byte][payload]`; that
//!   demuxer also delivers an audio chunk once as a video packet).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_BMV_VIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{pixfmt::*, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const SCREEN_WIDE: usize = 640;
const SCREEN_HIGH: usize = 429;

// enum BMVFlags (BMV_NOP/END/DELTA/INTRA are 0..3)
const BMV_SCROLL: u8 = 0x04;
const BMV_PALETTE: u8 = 0x08;
const BMV_COMMAND: u8 = 0x10;
const BMV_AUDIO: u8 = 0x20;
const BMV_PRINT: u8 = 0x80;
/// `BMV_INTRA` (3); `(type & BMV_INTRA) == BMV_INTRA` selects intra frames.
const BMV_INTRA: u8 = 0x03;

/// `BMVDecContext` minus `avctx` and the stream pointer (function arguments
/// here).
pub struct BmvDecoder {
    /// `frame_base`, `SCREEN_WIDE * (SCREEN_HIGH + 1)` bytes. The C `frame`
    /// pointer is `frame_base + SCREEN_WIDE`, see [`FRAME_OFF`].
    frame_base: Vec<u8>,
    /// `uint32_t pal[256]` (native-endian `0xAARRGGBB`).
    pal: [u32; 256],
    width: i32,
    height: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

/// `c->frame = c->frame_base + 640`.
const FRAME_OFF: isize = SCREEN_WIDE as isize;
/// `frame_end = frame + SCREEN_WIDE * SCREEN_HIGH`, as `frame_base` index.
const FRAME_END: isize = FRAME_OFF + (SCREEN_WIDE * SCREEN_HIGH) as isize;

impl Default for BmvDecoder {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn frame_get(base: &[u8], i: isize) -> Result<u8, i32> {
    usize::try_from(i)
        .ok()
        .and_then(|i| base.get(i))
        .copied()
        .ok_or(AVERROR_INVALIDDATA)
}

#[inline]
fn frame_set(base: &mut [u8], i: isize, v: u8) -> Result<(), i32> {
    let slot = usize::try_from(i)
        .ok()
        .and_then(|i| base.get_mut(i))
        .ok_or(AVERROR_INVALIDDATA)?;
    *slot = v;
    Ok(())
}

fn frame_fill(base: &mut [u8], start: isize, len: usize, v: u8) -> Result<(), i32> {
    let s = usize::try_from(start).map_err(|_| AVERROR_INVALIDDATA)?;
    let e = s.checked_add(len).ok_or(AVERROR_INVALIDDATA)?;
    let dst = base.get_mut(s..e).ok_or(AVERROR_INVALIDDATA)?;
    dst.fill(v);
    Ok(())
}

fn get_byte(pkt: &[u8], pos: &mut usize) -> Result<u8, i32> {
    let b = *pkt.get(*pos).ok_or(AVERROR_INVALIDDATA)?;
    *pos += 1;
    Ok(b)
}

fn get_be24(pkt: &[u8], pos: &mut usize) -> Result<u32, i32> {
    let b = pkt.get(*pos..*pos + 3).ok_or(AVERROR_INVALIDDATA)?;
    *pos += 3;
    Ok(u32::from(b[0]) << 16 | u32::from(b[1]) << 8 | u32::from(b[2]))
}

fn get_le16(pkt: &[u8], pos: &mut usize) -> Result<u16, i32> {
    let b = pkt.get(*pos..*pos + 2).ok_or(AVERROR_INVALIDDATA)?;
    *pos += 2;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

impl BmvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            frame_base: vec![0u8; SCREEN_WIDE * (SCREEN_HIGH + 1)],
            pal: [0u32; 256],
            width: 0,
            height: 0,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    /// `decode_bmv_frame`.
    fn decode_bmv_frame(&mut self, source: &[u8], frame_off: i32) -> Result<(), i32> {
        let src_len = source.len() as isize;
        if src_len <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let frame_off = frame_off as isize;

        let mut saved_val: u32 = 0;
        let mut tmplen = src_len as i32;
        let forward = frame_off <= -(SCREEN_WIDE as isize) || frame_off >= 0;
        let (mut src, mut dst, dst_end): (isize, isize, isize);
        if forward {
            src = 0;
            dst = FRAME_OFF;
            dst_end = FRAME_END;
        } else {
            src = src_len - 1;
            dst = FRAME_END - 1;
            dst_end = FRAME_OFF - 1;
        }
        let mut mode: i32 = 0;

        loop {
            let mut shift: i32 = 0;
            let mut flag: i32 = 0;
            let mut val: u32;
            let mut read_two_nibbles: bool;

            // The mode/len decoding is a bit strange:
            // values are coded as variable-length codes with nibble units,
            // code end is signalled by two top bits in the nibble being nonzero.
            // And since data is bytepacked and we read two nibbles at a time,
            // we may get a nibble belonging to the next code.
            if mode == 0 || tmplen == 4 {
                if src < 0 || src >= src_len {
                    return Err(AVERROR_INVALIDDATA);
                }
                val = source[src as usize] as u32;
                read_two_nibbles = true;
            } else {
                val = saved_val;
                read_two_nibbles = false;
            }
            if val & 0xC == 0 {
                loop {
                    if shift > 22 {
                        return Err(-1);
                    }
                    if !read_two_nibbles {
                        if src < 0 || src >= src_len {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        shift += 2;
                        val |= (source[src as usize] as u32) << shift;
                        if source[src as usize] & 0xC != 0 {
                            break;
                        }
                    }
                    // two upper bits of the nibble are zero,
                    // so shift top nibble value down into their place
                    read_two_nibbles = false;
                    shift += 2;
                    let mask: u32 = (1u32 << shift) - 1;
                    val = ((val >> 2) & !mask) | (val & mask);
                    src += if forward { 1 } else { -1 };
                    if val & (0xC << shift) != 0 {
                        flag = 1;
                        break;
                    }
                }
            } else if mode != 0 {
                flag = i32::from(tmplen != 4);
            }
            if flag != 0 {
                tmplen = 4;
            } else {
                saved_val = val >> (4 + shift);
                tmplen = 0;
                val &= (1u32 << (shift + 4)) - 1;
                src += if forward { 1 } else { -1 };
            }
            let advance_mode = val & 1;
            let len = ((val >> 1) as i32) - 1;
            // av_assert0(len > 0): a hard abort in C.
            if len <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            mode += 1 + advance_mode as i32;
            if mode >= 4 {
                mode -= 3;
            }
            if len <= 0 || (dst_end - dst).abs() < len as isize {
                return Err(AVERROR_INVALIDDATA);
            }
            let base = &mut self.frame_base;
            match mode {
                1 => {
                    if forward {
                        if dst < frame_off
                            || dst + frame_off < 0
                            || FRAME_END - dst < frame_off + len as isize
                            || FRAME_END - dst < len as isize
                        {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        for i in 0..len as isize {
                            let v = frame_get(base, dst + frame_off + i)?;
                            frame_set(base, dst + i, v)?;
                        }
                        dst += len as isize;
                    } else {
                        dst -= len as isize;
                        if dst < frame_off
                            || dst + frame_off < 0
                            || FRAME_END - dst < frame_off + len as isize
                            || FRAME_END - dst < len as isize
                        {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        for i in (0..len as isize).rev() {
                            let v = frame_get(base, dst + frame_off + i)?;
                            frame_set(base, dst + i, v)?;
                        }
                    }
                }
                2 => {
                    if forward {
                        if src_len - src < len as isize {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let d = usize::try_from(dst).map_err(|_| AVERROR_INVALIDDATA)?;
                        let s = usize::try_from(src).map_err(|_| AVERROR_INVALIDDATA)?;
                        let n = len as usize;
                        let src_slice = source.get(s..s + n).ok_or(AVERROR_INVALIDDATA)?;
                        let dst_slice = base.get_mut(d..d + n).ok_or(AVERROR_INVALIDDATA)?;
                        dst_slice.copy_from_slice(src_slice);
                        dst += len as isize;
                        src += len as isize;
                    } else {
                        if src < len as isize {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        dst -= len as isize;
                        src -= len as isize;
                        let d = usize::try_from(dst).map_err(|_| AVERROR_INVALIDDATA)?;
                        let s = usize::try_from(src).map_err(|_| AVERROR_INVALIDDATA)?;
                        let n = len as usize;
                        let src_slice = source.get(s..s + n).ok_or(AVERROR_INVALIDDATA)?;
                        let dst_slice = base.get_mut(d..d + n).ok_or(AVERROR_INVALIDDATA)?;
                        dst_slice.copy_from_slice(src_slice);
                    }
                }
                3 => {
                    let v = if forward {
                        frame_get(base, dst - 1)?
                    } else {
                        frame_get(base, dst + 1)?
                    };
                    if forward {
                        frame_fill(base, dst, len as usize, v)?;
                        dst += len as isize;
                    } else {
                        dst -= len as isize;
                        frame_fill(base, dst, len as usize, v)?;
                    }
                }
                _ => return Err(AVERROR_INVALIDDATA),
            }
            if dst == dst_end {
                return Ok(());
            }
        }
    }

    /// `decode_frame`.
    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut pos = 0usize;
        let type_ = get_byte(data, &mut pos)?;
        if type_ & BMV_AUDIO != 0 {
            let blobs = get_byte(data, &mut pos)? as i64;
            if (data.len() as i64) < blobs * 65 + 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            pos += (blobs * 65) as usize;
        }
        if type_ & BMV_COMMAND != 0 {
            let command_size: i64 = if type_ & BMV_PRINT != 0 { 8 } else { 10 };
            if pos as i64 + command_size > data.len() as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            pos += command_size as usize;
        }
        if type_ & BMV_PALETTE != 0 {
            if pos as i64 > data.len() as i64 - 768 {
                return Err(AVERROR_INVALIDDATA);
            }
            for i in 0..256 {
                let v = get_be24(data, &mut pos)?;
                self.pal[i] = 0xFF00_0000 | v;
            }
        }
        let scr_off: i32;
        if type_ & BMV_SCROLL != 0 {
            if pos as i64 > data.len() as i64 - 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            scr_off = i32::from(get_le16(data, &mut pos)? as i16);
        } else if type_ & BMV_INTRA == BMV_INTRA {
            scr_off = -640;
        } else {
            scr_off = 0;
        }

        let src_len = data.len() as i64 - pos as i64;
        if src_len <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.decode_bmv_frame(&data[pos..], scr_off)?;

        let w = self.width as usize;
        let h = self.height as usize;
        let mut out = vec![0u8; w * h];
        for i in 0..h {
            let s = FRAME_OFF as usize + i * SCREEN_WIDE;
            out[i * w..i * w + w].copy_from_slice(&self.frame_base[s..s + w]);
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = AV_PIX_FMT_PAL8;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.linesize[0] = w as i32;
        let mut pb = [0u8; 1024];
        for (i, v) in self.pal.iter().enumerate() {
            pb[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        frame.buf[1] = Some(AVBuffer::from_bytes(&pb));
        Ok(frame)
    }
}

impl Decoder for BmvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        if self.width != SCREEN_WIDE as i32 || self.height != SCREEN_HIGH as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if pkt.data().is_empty() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let f = self.decode_frame(pkt.data())?;
                self.queue.push_back(f);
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
        AV_CODEC_ID_BMV_VIDEO
    }

    fn name(&self) -> &'static str {
        "bmv_video"
    }
}
