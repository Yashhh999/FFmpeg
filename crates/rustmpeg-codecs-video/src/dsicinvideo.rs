//! Delphine Software International CIN video decoder - port of
//! `libavcodec/dsicinvideo.c` (release/9.1).
//!
//! The decoder keeps three 8-bit bitmap planes (`current`, `previous`,
//! `intermediate`) plus a 256-entry ARGB palette across packets.  A packet
//! selects one of several RLE / LZSS / Huffman delta modes; the output frame
//! is the current bitmap, vertically flipped, with the palette attached as
//! plane 1 (`AV_PIX_FMT_PAL8`).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DSICINVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

// Bitmap indices (C `CinVideoBitmapIndex`).
const CIN_CUR_BMP: usize = 0;
const CIN_PRE_BMP: usize = 1;
const CIN_INT_BMP: usize = 2;

/// Bounds-checked byte fetch: C reads the zero-padded packet buffer, so a
/// read past the end yields 0 here too.
#[inline]
fn byte_at(src: &[u8], pos: usize) -> u8 {
    src.get(pos).copied().unwrap_or(0)
}

/// `AV_RL16` over a possibly-short buffer.
#[inline]
fn rl16(src: &[u8], pos: usize) -> u16 {
    u16::from(byte_at(src, pos)) | (u16::from(byte_at(src, pos + 1)) << 8)
}

/// `AV_RL24` over a possibly-short buffer.
#[inline]
fn rl24(src: &[u8], pos: usize) -> u32 {
    u32::from(byte_at(src, pos))
        | (u32::from(byte_at(src, pos + 1)) << 8)
        | (u32::from(byte_at(src, pos + 2)) << 16)
}

/// `cin_apply_delta_data`: in-place wrapping add.
fn apply_delta_data(src: &[u8], dst: &mut [u8]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = d.wrapping_add(*s);
    }
}

/// `cin_decode_huffman`.  Returns the number of bytes written.
fn decode_huffman(src: &[u8], dst: &mut [u8]) -> usize {
    let mut huff_code_table = [0u8; 15];
    for (i, t) in huff_code_table.iter_mut().enumerate() {
        *t = byte_at(src, i);
    }
    let mut sp = 15usize;
    let mut dp = 0usize;
    while sp < src.len() {
        let mut huff_code = src[sp];
        sp += 1;
        if (huff_code >> 4) == 15 {
            let b = huff_code << 4;
            huff_code = byte_at(src, sp);
            sp += 1;
            if dp < dst.len() {
                dst[dp] = b | (huff_code >> 4);
            }
            dp += 1;
        } else {
            if dp < dst.len() {
                dst[dp] = huff_code_table[(huff_code >> 4) as usize];
            }
            dp += 1;
        }
        if dp >= dst.len() {
            break;
        }
        huff_code &= 15;
        if huff_code == 15 {
            if dp < dst.len() {
                dst[dp] = byte_at(src, sp);
            }
            sp += 1;
            dp += 1;
        } else {
            if dp < dst.len() {
                dst[dp] = huff_code_table[huff_code as usize];
            }
            dp += 1;
        }
        if dp >= dst.len() {
            break;
        }
    }
    dp
}

/// `cin_decode_lzss`.  Returns 0 or `AVERROR_INVALIDDATA`.
fn decode_lzss(src: &[u8], dst: &mut [u8]) -> Result<(), i32> {
    let dst_size = dst.len();
    let mut sp = 0usize;
    let mut dp = 0usize;
    while sp < src.len() && dp < dst_size {
        let code = src[sp];
        sp += 1;
        let mut i = 0;
        while i < 8 && sp < src.len() && dp < dst_size {
            if code & (1 << i) != 0 {
                dst[dp] = src[sp];
                sp += 1;
                dp += 1;
            } else {
                let cmd = rl16(src, sp);
                sp += 2;
                let offset = (cmd >> 4) as usize;
                if dp < offset + 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut sz = (cmd & 0xF) as usize + 2;
                sz = sz.min(dst_size - dp);
                while sz > 0 {
                    dst[dp] = dst[dp - offset - 1];
                    dp += 1;
                    sz -= 1;
                }
            }
            i += 1;
        }
    }
    // C keeps `dst` as a pointer that may have run past the end; the
    // difference is negative then and the check passes.  Track it as isize.
    let remaining = dst_size as isize - dp as isize;
    if remaining > dst_size as isize - (dst_size / 10) as isize {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `cin_decode_rle`.  Returns 0 or `AVERROR_INVALIDDATA`.
fn decode_rle(src: &[u8], dst: &mut [u8]) -> Result<(), i32> {
    let dst_size = dst.len();
    let mut sp = 0usize;
    let mut dp = 0isize;
    while sp + 1 < src.len() && dp < dst_size as isize {
        let code = src[sp];
        sp += 1;
        let len: isize;
        if code & 0x80 != 0 {
            len = isize::from(code) - 0x7F;
            let val = byte_at(src, sp);
            sp += 1;
            let n = (len as usize).min(dst_size - dp as usize);
            for k in 0..n {
                dst[dp as usize + k] = val;
            }
        } else {
            len = isize::from(code) + 1;
            let avail = src.len() as isize - sp as isize;
            if len > avail {
                return Err(AVERROR_INVALIDDATA);
            }
            let n = len.min(dst_size as isize - dp).min(avail).max(0) as usize;
            dst[dp as usize..dp as usize + n].copy_from_slice(&src[sp..sp + n]);
            sp += len as usize;
        }
        dp += len;
    }
    let remaining = dst_size as isize - dp;
    if remaining > dst_size as isize - (dst_size / 10) as isize {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// Delphine CIN video decoder.
#[derive(Debug)]
pub struct DsicinVideoDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    bitmap_size: usize,
    palette: [u8; 1024],
    bitmaps: [Vec<u8>; 3],
}

impl Default for DsicinVideoDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            bitmap_size: 0,
            palette: [0; 1024],
            bitmaps: [Vec::new(), Vec::new(), Vec::new()],
        }
    }
}

impl DsicinVideoDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        let palette_type = byte_at(data, 0);
        let palette_colors_count = i32::from(rl16(data, 1));
        let bitmap_frame_type = byte_at(data, 3);
        let mut buf_pos = 4usize;
        let mut bitmap_frame_size = data.len() as i64 - 4;

        // handle palette
        if bitmap_frame_size
            < i64::from(palette_colors_count) * i64::from(3 + i32::from(palette_type != 0))
        {
            return Err(AVERROR_INVALIDDATA);
        }
        if palette_type == 0 {
            if palette_colors_count > 256 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut i = 0;
            while i < palette_colors_count {
                let c = rl24(data, buf_pos);
                buf_pos += 3;
                self.palette[i as usize * 4] = (c & 0xFF) as u8;
                self.palette[i as usize * 4 + 1] = ((c >> 8) & 0xFF) as u8;
                self.palette[i as usize * 4 + 2] = ((c >> 16) & 0xFF) as u8;
                self.palette[i as usize * 4 + 3] = 0xFF;
                bitmap_frame_size -= 3;
                i += 1;
            }
        } else {
            let mut i = 0;
            while i < palette_colors_count {
                let idx = byte_at(data, buf_pos) as usize;
                let c = rl24(data, buf_pos + 1);
                buf_pos += 4;
                self.palette[idx * 4] = (c & 0xFF) as u8;
                self.palette[idx * 4 + 1] = ((c >> 8) & 0xFF) as u8;
                self.palette[idx * 4 + 2] = ((c >> 16) & 0xFF) as u8;
                self.palette[idx * 4 + 3] = 0xFF;
                bitmap_frame_size -= 4;
                i += 1;
            }
        }
        // C passes the (possibly negative) int size to the helpers, which
        // treat it as an upper bound; clamp to 0 here.
        let src_size = bitmap_frame_size.max(0) as usize;
        let src = &data[buf_pos.min(data.len())..(buf_pos + src_size).min(data.len())];

        match bitmap_frame_type {
            9 | 34 => {
                decode_rle(src, &mut self.bitmaps[CIN_CUR_BMP])?;
                if bitmap_frame_type == 34 {
                    // cin_apply_delta_data(PRE, CUR, size): CUR += PRE.
                    let pre = self.bitmaps[CIN_PRE_BMP].clone();
                    apply_delta_data(&pre, &mut self.bitmaps[CIN_CUR_BMP]);
                }
            }
            35 | 36 => {
                let n = decode_huffman(src, &mut self.bitmaps[CIN_INT_BMP]);
                let int_copy = self.bitmaps[CIN_INT_BMP][..n.min(self.bitmap_size)].to_vec();
                decode_rle(&int_copy, &mut self.bitmaps[CIN_CUR_BMP])?;
                if bitmap_frame_type == 36 {
                    let pre = self.bitmaps[CIN_PRE_BMP].clone();
                    apply_delta_data(&pre, &mut self.bitmaps[CIN_CUR_BMP]);
                }
            }
            37 => {
                let res = decode_huffman(src, &mut self.bitmaps[CIN_CUR_BMP]);
                if self.bitmap_size > res {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            38 | 39 => {
                decode_lzss(src, &mut self.bitmaps[CIN_CUR_BMP])?;
                if bitmap_frame_type == 39 {
                    let pre = self.bitmaps[CIN_PRE_BMP].clone();
                    apply_delta_data(&pre, &mut self.bitmaps[CIN_CUR_BMP]);
                }
            }
            _ => {}
        }

        let w = self.width as usize;
        let h = self.height as usize;
        let mut pixels = vec![0u8; w * h];
        for y in 0..h {
            let src_row = &self.bitmaps[CIN_CUR_BMP][y * w..y * w + w];
            let dst_row = (h - 1 - y) * w;
            pixels[dst_row..dst_row + w].copy_from_slice(src_row);
        }
        self.bitmaps.swap(CIN_CUR_BMP, CIN_PRE_BMP);

        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = AV_PIX_FMT_PAL8;
        frame.linesize[0] = self.width;
        frame.linesize[1] = 1024;
        frame.buf[0] = Some(AVBuffer::from_bytes(&pixels));
        frame.buf[1] = Some(AVBuffer::from_bytes(&self.palette));
        Ok(frame)
    }
}

impl Decoder for DsicinVideoDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.bitmap_size = (par.width as usize) * (par.height as usize);
        for b in &mut self.bitmaps {
            *b = vec![0u8; self.bitmap_size];
        }
        self.palette = [0; 1024];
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
                let frame = self.decode(pkt.data())?;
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
        AV_CODEC_ID_DSICINVIDEO
    }

    fn name(&self) -> &'static str {
        "dsicinvideo"
    }
}
