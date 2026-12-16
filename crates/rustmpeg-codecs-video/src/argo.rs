//! Argonaut Games Video decoder - port of `libavcodec/argo.c`
//! (release/9.1). PAL8 or BGR0 persistent frame; chunked MAD1/AVCF/ALCD/
//! RLEF/RLED/PAL8 packets.
//!
//! Safe-port notes: C hands out fresh frame buffers uninitialized and can
//! index slightly past the visible plane in MAD1 type 12; the port zeroes
//! new planes and turns out-of-plane accesses into no-ops. Oracle samples
//! only compare pixels the C stream writes deterministically.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ARGO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{
    AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket, av_clip,
};
use std::collections::VecDeque;

/// `AV_PIX_FMT_BGR0` (libavutil/pixfmt.h; no named constant in rustmpeg-util).
const AV_PIX_FMT_BGR0: i32 = 121;
/// `AV_FRAME_FLAG_KEY` (libavutil/frame.h).
const AV_FRAME_FLAG_KEY: i32 = 1 << 1;

/// `GetByteContext` (libavcodec/bytestream.h), checked variant.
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

    #[inline]
    fn get_be16(&mut self) -> u16 {
        let hi = self.get_byte();
        let lo = self.get_byte();
        (u16::from(hi) << 8) | u16::from(lo)
    }

    #[inline]
    fn get_be24(&mut self) -> u32 {
        let a = u32::from(self.get_byte());
        let b = u32::from(self.get_byte());
        let c = u32::from(self.get_byte());
        (a << 16) | (b << 8) | c
    }

    #[inline]
    fn get_be32(&mut self) -> u32 {
        let a = u32::from(self.get_byte());
        let b = u32::from(self.get_byte());
        let c = u32::from(self.get_byte());
        let d = u32::from(self.get_byte());
        (a << 24) | (b << 16) | (c << 8) | d
    }

    /// `bytestream2_skip`: clamp to the end of the buffer.
    #[inline]
    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.buf.len());
    }

    /// `bytestream2_get_bufferu` (unchecked in C; the caller guarantees
    /// enough bytes). Short input is zero-filled instead of overread.
    #[inline]
    fn get_bufferu(&mut self, dst: &mut [u8]) {
        let n = dst.len().min(self.bytes_left());
        dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        dst[n..].fill(0);
        self.pos += n;
    }
}

/// Argo decoder.
#[derive(Debug)]
pub struct ArgoDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pix_fmt: i32,
    bpp: i32,
    key: bool,
    mv0: [[i32; 2]; 128],
    mv1: [[i32; 2]; 16],
    pal: [u32; 256],
    /// Persistent frame plane (`s->frame->data[0]`).
    plane: Vec<u8>,
}

impl Default for ArgoDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            pix_fmt: -1,
            bpp: 0,
            key: false,
            mv0: [[0; 2]; 128],
            mv1: [[0; 2]; 16],
            pal: [0; 256],
            plane: Vec::new(),
        }
    }
}

impl ArgoDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn pal8(&self) -> bool {
        self.pix_fmt == AV_PIX_FMT_PAL8
    }

    #[inline]
    fn stride(&self) -> usize {
        if self.pal8() {
            self.width as usize
        } else {
            self.width as usize * 4
        }
    }

    fn ensure_plane(&mut self) {
        if self.plane.is_empty() {
            self.plane = vec![0u8; self.stride() * self.height as usize];
        }
    }

    /// `decode_pal8`: update the persistent palette; no frame output.
    fn decode_pal8(&mut self, gb: &mut GetByte<'_>) -> Result<Option<AVFrame>, i32> {
        let start = i32::from(gb.get_le16());
        let count = i32::from(gb.get_le16());

        if start + count > 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.bytes_left() < 3 * count as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..count {
            self.pal[(start + i) as usize] = 0xFF00_0000 | gb.get_be24();
        }
        Ok(None)
    }

    /// `decode_avcf`: 2x2 blocks from a 256-entry map.
    fn decode_avcf(&mut self, gb: &mut GetByte<'_>) -> i32 {
        let l = self.stride();
        let w = self.width as usize;
        let h = self.height as usize;

        if gb.bytes_left() < 1024 + (w / 2) * (h / 2) {
            return AVERROR_INVALIDDATA;
        }
        let map_off = gb.pos;
        gb.skip(1024);
        let mut dst_row = 0usize;
        for _y in (0..h).step_by(2) {
            let mut x = 0usize;
            while x < w {
                let index = gb.get_byte() as usize;
                let block = map_off + index * 4;
                let b0 = gb.buf[block];
                let b1 = gb.buf[block + 1];
                let b2 = gb.buf[block + 2];
                let b3 = gb.buf[block + 3];
                self.plane[dst_row * l + x] = b0;
                self.plane[dst_row * l + x + 1] = b1;
                self.plane[(dst_row + 1) * l + x] = b2;
                self.plane[(dst_row + 1) * l + x + 1] = b3;
                x += 2;
            }
            dst_row += 2;
        }
        0
    }

    /// `decode_alcd`: 2x2 blocks from a map, gated by a bitmask.
    fn decode_alcd(&mut self, gb: &mut GetByte<'_>) -> i32 {
        let l = self.stride();
        let w = self.width as usize;
        let h = self.height as usize;
        let blocks = (w / 2) * (h / 2);

        if gb.bytes_left() < 1024 + ((blocks + 7) >> 3) {
            return AVERROR_INVALIDDATA;
        }
        let map_off = gb.pos;
        gb.skip(1024);
        let mut sb_pos = gb.pos;
        gb.skip((blocks + 7) >> 3);

        let mut codes = 0u8;
        let mut count = 0i32;
        let mut dst_row = 0usize;
        for _y in (0..h).step_by(2) {
            let mut x = 0usize;
            while x < w {
                if count == 0 {
                    codes = if sb_pos < gb.buf.len() {
                        gb.buf[sb_pos]
                    } else {
                        0
                    };
                    sb_pos += 1;
                    count = 8;
                }
                if codes & 0x80 != 0 {
                    let index = gb.get_byte() as usize;
                    let block = map_off + index * 4;
                    let b0 = gb.buf[block];
                    let b1 = gb.buf[block + 1];
                    let b2 = gb.buf[block + 2];
                    let b3 = gb.buf[block + 3];
                    self.plane[dst_row * l + x] = b0;
                    self.plane[dst_row * l + x + 1] = b1;
                    self.plane[(dst_row + 1) * l + x] = b2;
                    self.plane[(dst_row + 1) * l + x + 1] = b3;
                }
                codes <<= 1;
                count -= 1;
                x += 2;
            }
            dst_row += 2;
        }
        0
    }

    /// `decode_mad1` (PAL8 path).
    fn decode_mad1(&mut self, gb: &mut GetByte<'_>) -> i32 {
        let w = self.width as i32;
        let h = self.height as i32;
        let l = self.stride();

        while gb.bytes_left() > 0 {
            let typ = gb.get_byte();
            if typ == 0xFF {
                break;
            }

            match typ {
                8 => {
                    let mut dst_row = 0usize;
                    let mut y = 0i32;
                    while y < h {
                        let mut x = 0i32;
                        while x < w {
                            let fill = gb.get_byte();
                            for by in 0..8usize {
                                let row = dst_row + by;
                                if row >= h as usize || x >= w {
                                    continue;
                                }
                                let end = (x as usize + 8).min(w as usize);
                                self.plane[row * l + x as usize..row * l + end].fill(fill);
                            }
                            x += 8;
                        }
                        dst_row += 8;
                        y += 8;
                    }
                }
                7 => {
                    while gb.bytes_left() > 0 {
                        let bsize = i32::from(gb.get_byte());
                        if bsize == 0 {
                            break;
                        }
                        let mut count = i32::from(gb.get_be16());
                        while count > 0 {
                            if gb.bytes_left() < 4 {
                                return AVERROR_INVALIDDATA;
                            }
                            let mvx = i32::from(gb.get_byte()) * bsize;
                            let mvy = i32::from(gb.get_byte()) * bsize;
                            let a = i32::from(gb.get_byte());
                            let b = i32::from(gb.get_byte());
                            let c = ((a & 0x3F) << 8) + b;
                            let mx = mvx + (c & 0x7F) - 64;
                            let my = mvy + (c >> 7) - 64;

                            if mvy < 0 || mvy >= h {
                                return AVERROR_INVALIDDATA;
                            }
                            if mvx < 0 || mvx >= w {
                                return AVERROR_INVALIDDATA;
                            }
                            if my < 0 || my >= h {
                                return AVERROR_INVALIDDATA;
                            }
                            if mx < 0 || mx >= w {
                                return AVERROR_INVALIDDATA;
                            }

                            let bsize_w = bsize.min(w - mvx).min(w - mx) as usize;
                            let bsize_h = bsize.min(h - mvy).min(h - my) as usize;
                            let mut dst = mvx as usize + l * mvy as usize;
                            let mut src = mx as usize + l * my as usize;

                            if mvy >= my && (mvy != my || mvx >= mx) {
                                // C walks bottom-to-top with pointer decrements;
                                // index the same rows without underflowing.
                                for k in 0..bsize_h {
                                    let r = bsize_h - 1 - k;
                                    self.plane.copy_within(
                                        src + r * l..src + r * l + bsize_w,
                                        dst + r * l,
                                    );
                                }
                            } else {
                                for k in 0..bsize_h {
                                    self.plane.copy_within(
                                        src + k * l..src + k * l + bsize_w,
                                        dst + k * l,
                                    );
                                }
                            }
                            count -= 1;
                        }
                    }
                }
                6 => {
                    if gb.bytes_left() < (w * h) as usize {
                        return AVERROR_INVALIDDATA;
                    }
                    for y in 0..h as usize {
                        gb.get_bufferu(&mut self.plane[y * l..y * l + w as usize]);
                    }
                }
                5 => {
                    let mut dst_row = 0usize;
                    let mut y = 0i32;
                    while y < h {
                        let mut x = 0i32;
                        while x < w {
                            let fill = gb.get_byte();
                            let fill16 = u16::from(fill) << 8 | u16::from(fill);
                            let b = fill16.to_ne_bytes();
                            self.plane[dst_row * l + x as usize] = b[0];
                            self.plane[dst_row * l + x as usize + 1] = b[1];
                            self.plane[(dst_row + 1) * l + x as usize] = b[0];
                            self.plane[(dst_row + 1) * l + x as usize + 1] = b[1];
                            x += 2;
                        }
                        dst_row += 2;
                        y += 2;
                    }
                }
                3 => {
                    let size = gb.get_le16();
                    if size > 0 {
                        let _x = i32::from(gb.get_byte()) * 4;
                        let _y = i32::from(gb.get_byte()) * 4;
                        let _count = gb.get_byte();
                        let _fill = gb.get_byte();
                        return AVERROR_PATCHWELCOME;
                    }
                }
                2 => {
                    let mut pos = 0usize;
                    let mut dy = 0usize;
                    while gb.bytes_left() > 0 {
                        let count_byte = gb.get_byte();
                        let skip = usize::from(count_byte & 0x3F);
                        let mut count = i32::from(count_byte >> 6);
                        if skip == 0x3F {
                            pos += 0x3E;
                            while pos >= w as usize {
                                pos -= w as usize;
                                dy += 1;
                                if dy >= h as usize {
                                    return 0;
                                }
                            }
                        } else {
                            pos += skip;
                            while pos >= w as usize {
                                pos -= w as usize;
                                dy += 1;
                                if dy >= h as usize {
                                    return 0;
                                }
                            }
                            while count >= 0 {
                                let mut bits = gb.get_byte();
                                for _ in 0..4 {
                                    match bits & 3 {
                                        0 => {}
                                        1 => {
                                            if dy < 1 && pos == 0 {
                                                return AVERROR_INVALIDDATA;
                                            }
                                            self.plane[dy * l + pos] = if pos > 0 {
                                                self.plane[dy * l + pos - 1]
                                            } else {
                                                self.plane[(dy - 1) * l + w as usize - 1]
                                            };
                                        }
                                        2 => {
                                            if dy < 1 {
                                                return AVERROR_INVALIDDATA;
                                            }
                                            self.plane[dy * l + pos] =
                                                self.plane[(dy - 1) * l + pos];
                                        }
                                        3 => {
                                            self.plane[dy * l + pos] = gb.get_byte();
                                        }
                                        _ => {}
                                    }
                                    pos += 1;
                                    if pos >= w as usize {
                                        pos -= w as usize;
                                        dy += 1;
                                        if dy >= h as usize {
                                            return 0;
                                        }
                                    }
                                    bits >>= 2;
                                }
                                count -= 1;
                            }
                        }
                    }
                }
                _ => return AVERROR_INVALIDDATA,
            }
        }

        0
    }

    // C indexes the frame buffer directly; for dimensions the decoder can
    // address past the visible plane that is a heap access. The safe port
    // treats out-of-plane accesses as no-ops (writes) / zero (reads).
    #[inline]
    fn get_u32(plane: &[u8], idx: usize) -> u32 {
        let o = idx.wrapping_mul(4);
        if o + 4 <= plane.len() {
            u32::from_le_bytes([plane[o], plane[o + 1], plane[o + 2], plane[o + 3]])
        } else {
            0
        }
    }

    #[inline]
    fn set_u32(plane: &mut [u8], idx: usize, v: u32) {
        let o = idx.wrapping_mul(4);
        if o + 4 <= plane.len() {
            plane[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    /// `decode_mad1_24` (BGR0 path). Returns `AVERROR_INVALIDDATA` when the
    /// packet ends without a 0xFF terminator, exactly like the C function.
    fn decode_mad1_24(&mut self, gb: &mut GetByte<'_>) -> i32 {
        let w = self.width as i32;
        let h = self.height as i32;
        let l = self.stride() / 4; // pixels per row

        while gb.bytes_left() > 0 {
            let typ = gb.get_byte();
            if typ == 0xFF {
                return 0;
            }

            match typ {
                8 => {
                    let mut dst_row = 0usize;
                    let mut y = 0i32;
                    while y + 12 <= h {
                        let mut x = 0i32;
                        while x + 12 <= w {
                            let fill = gb.get_be24();
                            for by in 0..12usize {
                                for bx in 0..12usize {
                                    Self::set_u32(
                                        &mut self.plane,
                                        (dst_row + by) * l + x as usize + bx,
                                        fill,
                                    );
                                }
                            }
                            x += 12;
                        }
                        dst_row += 12;
                        y += 12;
                    }
                }
                7 => {
                    while gb.bytes_left() > 0 {
                        let bsize = i32::from(gb.get_byte());
                        if bsize == 0 {
                            break;
                        }
                        let mut count = i32::from(gb.get_be16());
                        while count > 0 {
                            if gb.bytes_left() < 4 {
                                return AVERROR_INVALIDDATA;
                            }
                            let mvx = i32::from(gb.get_byte()) * bsize;
                            let mvy = i32::from(gb.get_byte()) * bsize;
                            let a = i32::from(gb.get_byte());
                            let b = i32::from(gb.get_byte());
                            let c = ((a & 0x3F) << 8) + b;
                            let mx = mvx + (c & 0x7F) - 64;
                            let my = mvy + (c >> 7) - 64;

                            if mvy < 0 || mvy >= h {
                                return AVERROR_INVALIDDATA;
                            }
                            if mvx < 0 || mvx >= w {
                                return AVERROR_INVALIDDATA;
                            }
                            if my < 0 || my >= h {
                                return AVERROR_INVALIDDATA;
                            }
                            if mx < 0 || mx >= w {
                                return AVERROR_INVALIDDATA;
                            }

                            let bsize_w = bsize.min(w - mvx).min(w - mx) as usize;
                            let bsize_h = bsize.min(h - mvy).min(h - my) as usize;
                            let dst = mvx as usize + l * mvy as usize;
                            let src = mx as usize + l * my as usize;

                            if mvy >= my && (mvy != my || mvx >= mx) {
                                // C walks bottom-to-top with pointer decrements.
                                for k in 0..bsize_h {
                                    let r = bsize_h - 1 - k;
                                    self.plane.copy_within(
                                        (src + r * l) * 4..(src + r * l) * 4 + bsize_w * 4,
                                        (dst + r * l) * 4,
                                    );
                                }
                            } else {
                                for k in 0..bsize_h {
                                    self.plane.copy_within(
                                        (src + k * l) * 4..(src + k * l) * 4 + bsize_w * 4,
                                        (dst + k * l) * 4,
                                    );
                                }
                            }
                            count -= 1;
                        }
                    }
                }
                12 => {
                    let osize = ((h + 3) / 4) * ((w + 3) / 4) + 7;
                    let bits_off = gb.pos;
                    let mut di = 0usize;
                    let mut bcode = 0u8;
                    let mut v14 = 0u8;
                    let mut value = 0u8;
                    if gb.bytes_left() < (osize >> 3) as usize {
                        return AVERROR_INVALIDDATA;
                    }
                    gb.skip((osize >> 3) as usize);
                    let mut x = 0i32;
                    while x < w {
                        let mut y = 0i32;
                        while y < h {
                            let mut astate = 0u8;
                            let bit = if bits_off + (di >> 3) < gb.buf.len() {
                                gb.buf[bits_off + (di >> 3)] & (1 << (di & 7))
                            } else {
                                0
                            };
                            if bit != 0 {
                                let mut codes = gb.get_byte();
                                for _count in 0..4 {
                                    let code = codes & 3;
                                    let mut pos = x;
                                    let dy = y + _count;
                                    let mut dst_idx = pos as usize + dy as usize * l;
                                    if code & 1 != 0 {
                                        bcode = gb.get_byte();
                                    }
                                    if code == 3 {
                                        for _ in 0..4 {
                                            match bcode & 3 {
                                                0 => {}
                                                1 => {
                                                    if dy < 1 && pos == 0 {
                                                        return AVERROR_INVALIDDATA;
                                                    }
                                                    if dst_idx > 0 {
                                                        let v =
                                                            Self::get_u32(&self.plane, dst_idx - 1);
                                                        Self::set_u32(&mut self.plane, dst_idx, v);
                                                    }
                                                }
                                                2 => {
                                                    if dy < 1 {
                                                        return AVERROR_INVALIDDATA;
                                                    }
                                                    let v = Self::get_u32(
                                                        &self.plane,
                                                        dst_idx - l as usize,
                                                    );
                                                    Self::set_u32(&mut self.plane, dst_idx, v);
                                                }
                                                3 => {
                                                    let nv = if astate != 0 {
                                                        value >> 4
                                                    } else {
                                                        value = gb.get_byte();
                                                        value & 0xF
                                                    };
                                                    astate ^= 1;
                                                    let idx = av_clip(
                                                        l as i32 * (dy + self.mv1[nv as usize][1])
                                                            + pos
                                                            + self.mv1[nv as usize][0],
                                                        0,
                                                        l as i32 * (h - 1) + (w - 1),
                                                    );
                                                    let v =
                                                        Self::get_u32(&self.plane, idx as usize);
                                                    Self::set_u32(&mut self.plane, dst_idx, v);
                                                }
                                                _ => {}
                                            }
                                            bcode >>= 2;
                                            dst_idx += 1;
                                            pos += 1;
                                        }
                                    } else if code != 0 {
                                        if code == 1 {
                                            v14 = bcode;
                                        } else {
                                            bcode = v14;
                                        }
                                        for _ in 0..4 {
                                            match bcode & 3 {
                                                0 => {}
                                                1 => {
                                                    if dy < 1 && pos == 0 {
                                                        return AVERROR_INVALIDDATA;
                                                    }
                                                    if dst_idx > 0 {
                                                        let v =
                                                            Self::get_u32(&self.plane, dst_idx - 1);
                                                        Self::set_u32(&mut self.plane, dst_idx, v);
                                                    }
                                                }
                                                2 => {
                                                    if dy < 1 {
                                                        return AVERROR_INVALIDDATA;
                                                    }
                                                    let v = Self::get_u32(
                                                        &self.plane,
                                                        dst_idx - l as usize,
                                                    );
                                                    Self::set_u32(&mut self.plane, dst_idx, v);
                                                }
                                                3 => {
                                                    let v = gb.get_byte();
                                                    if v < 128 {
                                                        let idx = av_clip(
                                                            l as i32
                                                                * (dy + self.mv0[v as usize][1])
                                                                + pos
                                                                + self.mv0[v as usize][0],
                                                            0,
                                                            l as i32 * (h - 1) + (w - 1),
                                                        );
                                                        let pv = Self::get_u32(
                                                            &self.plane,
                                                            idx as usize,
                                                        );
                                                        Self::set_u32(&mut self.plane, dst_idx, pv);
                                                    } else {
                                                        let v2 = ((u32::from(v) & 0x7F) << 17)
                                                            | gb.get_be16() as u32;
                                                        Self::set_u32(&mut self.plane, dst_idx, v2);
                                                    }
                                                }
                                                _ => {}
                                            }
                                            bcode >>= 2;
                                            dst_idx += 1;
                                            pos += 1;
                                        }
                                    }
                                    codes >>= 2;
                                }
                            }
                            di += 1;
                            y += 4;
                        }
                        x += 4;
                    }
                }
                _ => return AVERROR_INVALIDDATA,
            }
        }

        AVERROR_INVALIDDATA
    }

    /// `decode_rle`: byte pairs (count, pixel); count 0 = skip.
    fn decode_rle(&mut self, gb: &mut GetByte<'_>) -> i32 {
        let w = self.width as usize;
        let h = self.height as usize;
        let l = self.stride();
        let mut pos = 0usize;
        let mut y = 0usize;

        while gb.bytes_left() > 0 {
            let count = gb.get_byte();
            let pixel = gb.get_byte();

            if count == 0 {
                pos += usize::from(pixel);
                while pos >= w {
                    pos -= w;
                    y += 1;
                    if y >= h {
                        return 0;
                    }
                }
            } else {
                let mut count = count;
                while count > 0 {
                    self.plane[pos + y * l] = pixel;
                    count -= 1;
                    pos += 1;
                    if pos >= w {
                        pos = 0;
                        y += 1;
                        if y >= h {
                            return 0;
                        }
                    }
                }
            }
        }
        0
    }

    /// `decode_frame` body.
    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.ensure_plane();

        let mut gb = GetByte::new(data);
        let chunk = gb.get_be32();
        let mut ret = 0i32;

        match chunk {
            x if x == u32::from_be_bytes(*b"PAL8") => {
                for y in 0..self.height as usize {
                    let l = self.stride();
                    self.plane[y * l..y * l + self.width as usize * self.bpp as usize].fill(0);
                }
                return self.decode_pal8(&mut gb);
            }
            x if x == u32::from_be_bytes(*b"MAD1") => {
                ret = if self.pal8() {
                    self.decode_mad1(&mut gb)
                } else {
                    self.decode_mad1_24(&mut gb)
                };
            }
            x if x == u32::from_be_bytes(*b"AVCF") && self.pal8() => {
                self.key = true;
                ret = self.decode_avcf(&mut gb);
            }
            x if x == u32::from_be_bytes(*b"ALCD") && self.pal8() => {
                self.key = false;
                ret = self.decode_alcd(&mut gb);
            }
            x if x == u32::from_be_bytes(*b"RLEF") && self.pal8() => {
                self.key = true;
                ret = self.decode_rle(&mut gb);
            }
            x if x == u32::from_be_bytes(*b"RLED") && self.pal8() => {
                self.key = false;
                ret = self.decode_rle(&mut gb);
            }
            _ => {
                // unknown chunk: av_log(DEBUG), keep the frame untouched
            }
        }

        if ret < 0 {
            return Err(ret);
        }

        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = self.pix_fmt;
        frame.linesize[0] = self.stride() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        if self.pal8() {
            let mut pal = [0u8; 1024];
            for (i, v) in self.pal.iter().enumerate() {
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
            frame.linesize[1] = 1024;
        }
        frame.flags = if self.key { AV_FRAME_FLAG_KEY } else { 0 };
        Ok(Some(frame))
    }
}

impl Decoder for ArgoDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        match par.bits_per_coded_sample {
            8 => {
                self.bpp = 1;
                self.pix_fmt = AV_PIX_FMT_PAL8;
            }
            24 => {
                self.bpp = 4;
                self.pix_fmt = AV_PIX_FMT_BGR0;
            }
            depth => {
                // avpriv_request_sample: depth == %u
                let _ = depth;
                return Err(AVERROR_PATCHWELCOME);
            }
        }
        self.width = par.width;
        self.height = par.height;
        if self.width % 2 != 0 || self.height % 2 != 0 {
            // avpriv_request_sample: Odd dimensions
            return Err(AVERROR_PATCHWELCOME);
        }

        let mut n = 0usize;
        let mut i = -4i32;
        while i < 4 {
            let mut j = -14i32;
            while j < 2 {
                self.mv0[n] = [j, i];
                n += 1;
                j += 1;
            }
            i += 1;
        }
        let mut n = 0usize;
        let mut i = -5i32;
        while i <= 1 {
            let mut j = -5i32;
            while j <= 1 {
                self.mv1[n] = [j, i];
                n += 1;
                j += 2;
            }
            i += 2;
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
        // decode_flush: av_frame_unref(s->frame)
        self.plane.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ARGO
    }

    fn name(&self) -> &'static str {
        "argo"
    }
}
