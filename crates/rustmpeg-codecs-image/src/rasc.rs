//! RASC codec — port of `libavcodec/rasc.c` (RemotelyAnywhere Screen
//! Capture decoder).
//!
//! The bitstream is a sequence of chunk-tagged sections (`FINT`/`INIT`,
//! `KFRM`, `DLTA`, `MOVE`, `MOUS`, `MPOS`) wrapped in optional `KBND`/`BNDL`
//! bundles. Two persistent reference frames plus a zlib-inflated scratch
//! buffer carry state from packet to packet, exactly like the C context.
//!
//! The zlib buffer mirrors upstream's `av_fast_padded_malloc` growth so stale
//! bytes left by a short inflate stay visible to later delta chunks. Fresh
//! allocations are zero-filled here (C leaves them uninitialized), and a
//! 256 MiB cap on a single plane replaces C's `av_malloc` failure path so a
//! corrupt header cannot abort the process on OOM.

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RASC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB555LE};
use rustmpeg_util::{
    AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `AV_PIX_FMT_BGR0` (packed BGR with an unused alpha byte) has no named
/// constant in `rustmpeg_util::pixfmt`.
const AV_PIX_FMT_BGR0: i32 = 121;

/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -12;

/// `MKTAG` on a little-endian host: first char in the low byte.
const fn tag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

const KBND: u32 = tag(b'K', b'B', b'N', b'D');
const FINT: u32 = tag(b'F', b'I', b'N', b'T');
const INIT: u32 = tag(b'I', b'N', b'I', b'T');
const BNDL: u32 = tag(b'B', b'N', b'D', b'L');
const KFRM: u32 = tag(b'K', b'F', b'R', b'M');
const DLTA: u32 = tag(b'D', b'L', b'T', b'A');
const MOUS: u32 = tag(b'M', b'O', b'U', b'S');
const MPOS: u32 = tag(b'M', b'P', b'O', b'S');
const MOVE: u32 = tag(b'M', b'O', b'V', b'E');
const EMPT: u32 = tag(b'E', b'M', b'P', b'T');

/// `GetByteContext` with upstream's clamping semantics: reads past the end
/// return 0 and pin the cursor to the end; skips clamp.
#[derive(Clone)]
struct ByteStream<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteStream<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn tell(&self) -> usize {
        self.pos
    }

    fn skip(&mut self, size: usize) {
        self.pos = self.pos.saturating_add(size).min(self.buf.len());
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
        if self.bytes_left() < 2 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        v
    }

    fn get_le32(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }

    fn peek_le32(&self) -> u32 {
        if self.bytes_left() < 4 {
            return 0;
        }
        u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap())
    }
}

/// One reference plane: a single data plane plus the 1024-byte pal8 palette.
#[derive(Clone, Debug)]
struct RascPlane {
    data: Vec<u8>,
    linesize: usize,
    pal: [u8; 1024],
}

impl RascPlane {
    fn new(height: usize, linesize: usize) -> Self {
        Self {
            data: vec![0u8; linesize.saturating_mul(height)],
            linesize,
            pal: [0u8; 1024],
        }
    }

    #[inline]
    fn get(&self, i: usize) -> u8 {
        self.data.get(i).copied().unwrap_or(0)
    }

    #[inline]
    fn set(&mut self, i: usize, v: u8) {
        if let Some(s) = self.data.get_mut(i) {
            *s = v;
        }
    }

    fn get_u32(&self, i: usize) -> u32 {
        u32::from_le_bytes([
            self.get(i),
            self.get(i + 1),
            self.get(i + 2),
            self.get(i + 3),
        ])
    }

    fn set_u32(&mut self, i: usize, v: u32) {
        for (k, b) in v.to_le_bytes().iter().enumerate() {
            self.set(i + k, *b);
        }
    }
}

/// RASC decoder, carrying the two persistent reference frames of the C
/// context between packets.
#[derive(Debug)]
pub struct RascDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    skip_cursor: bool,
    frame1: Option<RascPlane>,
    frame2: Option<RascPlane>,
    delta: Vec<u8>,
    delta_size: usize,
    mv_scratch: Vec<u8>,
    mv_scratch_size: usize,
    cursor: Vec<u8>,
    cursor_size: usize,
    cursor_w: usize,
    cursor_h: usize,
    cursor_x: usize,
    cursor_y: usize,
    stride: usize,
    bpp: usize,
    pix_fmt: i32,
}

impl Default for RascDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            skip_cursor: false,
            frame1: None,
            frame2: None,
            delta: Vec::new(),
            delta_size: 0,
            mv_scratch: Vec::new(),
            mv_scratch_size: 0,
            cursor: Vec::new(),
            cursor_size: 0,
            cursor_w: 0,
            cursor_h: 0,
            cursor_x: 0,
            cursor_y: 0,
            stride: 0,
            bpp: 0,
            pix_fmt: 0,
        }
    }
}

/// Hard cap on a single plane allocation so a corrupt header cannot make the
/// process abort on OOM (C would fail `av_malloc` and return AVERROR(ENOMEM)).
const MAX_PLANE_BYTES: usize = 256 * 1024 * 1024;

/// zlib inflate with the adler32 trailer check that upstream's zlib performs.
///
/// The shared `rustmpeg_bitstream::inflate` deliberately tolerates a wrong
/// adler32, but RASC's C decoder relies on zlib rejecting such streams (a
/// corrupted trailer aborts the packet). The trailer's position is only
/// known to zlib itself, so this locates it by value: the computed adler32 of
/// the output must occur verbatim in the input. A mismatch is rejected with
/// `AVERROR_INVALIDDATA`, exactly like zlib's `Z_DATA_ERROR` path.
fn strict_inflate_zlib(input: &[u8]) -> Result<Vec<u8>, i32> {
    let out = inflate_zlib(input)?;
    let adler = rustmpeg_util::hashes::av_adler32_update(1, &out);
    let needle = adler.to_be_bytes();
    if input.windows(4).any(|w| w == needle) {
        Ok(out)
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

impl RascDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Upstream `skip_cursor` option.
    pub fn set_skip_cursor(&mut self, skip: bool) {
        self.skip_cursor = skip;
    }

    /// `av_fast_padded_malloc`: keep the buffer/size pair, grow geometrically
    /// (`min + min/16 + 32`) preserving the old prefix. New bytes are zeroed
    /// here instead of uninitialized as in C.
    fn fast_padded_malloc(buf: &mut Vec<u8>, size: &mut usize, min_size: usize) -> bool {
        if min_size <= *size {
            // C asserts val != NULL || min_size == 0 and the caller then
            // checks for NULL; an empty Vec is our NULL.
            return !buf.is_empty();
        }
        let new_size = min_size + min_size / 16 + 32;
        buf.resize(new_size, 0);
        *size = new_size;
        true
    }

    fn clear_plane(&mut self, which: u8) {
        let width = self.width.max(0) as usize;
        let height = self.height.max(0) as usize;
        let bpp = self.bpp;
        let plane = if which == 1 {
            self.frame1.as_mut()
        } else {
            self.frame2.as_mut()
        };
        if let Some(p) = plane {
            for y in 0..height {
                let row = y * p.linesize;
                for x in 0..width * bpp {
                    p.set(row + x, 0);
                }
            }
        }
    }

    fn init_frames(&mut self) -> Result<(), i32> {
        let height = self.height.max(0) as usize;
        let linesize = self.stride;
        if linesize.saturating_mul(height) > MAX_PLANE_BYTES {
            return Err(AVERROR_ENOMEM);
        }
        self.frame1 = Some(RascPlane::new(height, linesize));
        self.frame2 = Some(RascPlane::new(height, linesize));
        self.clear_plane(1);
        self.clear_plane(2);
        Ok(())
    }

    /// `decode_fint()`.
    fn decode_fint(&mut self, gb: &mut ByteStream) -> Result<(), i32> {
        if gb.peek_le32() != 0x65 {
            if self.frame2.is_none() || self.frame1.is_none() {
                return Err(AVERROR_INVALIDDATA);
            }
            self.clear_plane(1);
            self.clear_plane(2);
            return Ok(());
        }
        if gb.bytes_left() < 72 {
            return Err(AVERROR_INVALIDDATA);
        }

        gb.skip(8);
        let w = gb.get_le32();
        let h = gb.get_le32();
        gb.skip(30);
        let mut fmt = gb.get_le16();
        gb.skip(24);

        match fmt {
            8 => {
                self.stride = (w.wrapping_add(3) & !3) as usize;
                self.bpp = 1;
                fmt = AV_PIX_FMT_PAL8 as u16;
            }
            16 => {
                self.stride = (w as usize) * 2;
                self.bpp = 2;
                fmt = AV_PIX_FMT_RGB555LE as u16;
            }
            32 => {
                self.stride = (w as usize) * 4;
                self.bpp = 4;
                fmt = AV_PIX_FMT_BGR0 as u16;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        if w == 0 || h == 0 || w > i32::MAX as u32 || h > i32::MAX as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.stride.saturating_mul(h as usize) > MAX_PLANE_BYTES {
            return Err(AVERROR_ENOMEM);
        }
        self.width = w as i32;
        self.height = h as i32;
        self.pix_fmt = fmt as i32;

        self.init_frames()?;

        if self.pix_fmt == AV_PIX_FMT_PAL8 {
            if let Some(f2) = self.frame2.as_mut() {
                for i in 0..256 {
                    let v = gb.get_le32() | 0xFF00_0000;
                    f2.pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }

        Ok(())
    }

    /// `decode_zlib()`: inflate into the persistent `delta` buffer.
    fn decode_zlib(
        &mut self,
        pkt: &[u8],
        gb: &ByteStream,
        size: usize,
        uncompressed_size: usize,
    ) -> Result<(), i32> {
        if !Self::fast_padded_malloc(&mut self.delta, &mut self.delta_size, uncompressed_size) {
            return Err(AVERROR_ENOMEM);
        }
        let start = gb.tell();
        let avail = size.min(pkt.len().saturating_sub(start));
        let out = strict_inflate_zlib(&pkt[start..start + avail])?;
        if out.len() > self.delta_size {
            // zlib would hit avail_out and return Z_BUF_ERROR, not Z_STREAM_END.
            return Err(AVERROR_INVALIDDATA);
        }
        self.delta[..out.len()].copy_from_slice(&out);
        Ok(())
    }

    /// `decode_move()`.
    fn decode_move(&mut self, pkt: &[u8], gb: &mut ByteStream, size: usize) -> Result<(), i32> {
        let pos = gb.tell();
        gb.skip(8);
        let nb_moves = gb.get_le32();
        gb.skip(8);
        let compression = gb.get_le32();

        let width = self.width.max(0) as u32;
        let height = self.height.max(0) as u32;
        if nb_moves > i32::MAX as u32 / 16 || nb_moves > width.saturating_mul(height) {
            return Err(AVERROR_INVALIDDATA);
        }

        let uncompressed_size = 16usize * nb_moves as usize;

        let mc: Vec<u8> = if compression == 1 {
            self.decode_zlib(
                pkt,
                gb,
                size.saturating_sub(gb.tell() - pos),
                uncompressed_size,
            )?;
            self.delta[..uncompressed_size].to_vec()
        } else if compression == 0 {
            let start = gb.tell();
            pkt[start.min(pkt.len())..].to_vec()
        } else if compression == 2 {
            return Err(AVERROR_PATCHWELCOME);
        } else {
            return Err(AVERROR_INVALIDDATA);
        };

        if mc.len() < uncompressed_size {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut mc = ByteStream::new(&mc);

        let width = self.width.max(0) as usize;
        let height = self.height.max(0) as usize;
        for _ in 0..nb_moves {
            let ty = mc.get_le16();
            let start_x = mc.get_le16() as usize;
            let start_y = mc.get_le16() as usize;
            let end_x = mc.get_le16() as usize;
            let end_y = mc.get_le16() as usize;
            let mov_x = mc.get_le16() as usize;
            let mov_y = mc.get_le16() as usize;
            mc.skip(2);

            if start_x >= width
                || start_y >= height
                || end_x >= width
                || end_y >= height
                || mov_x >= width
                || mov_y >= height
            {
                continue;
            }
            if start_x >= end_x || start_y >= end_y {
                continue;
            }
            let w = end_x - start_x;
            let h = end_y - start_y;
            if mov_x + w > width || mov_y + h > height {
                continue;
            }

            let (Some(f1), Some(f2)) = (self.frame1.as_mut(), self.frame2.as_mut()) else {
                return Err(AVERROR_INVALIDDATA);
            };
            let f1ls = f1.linesize;
            let f2ls = f2.linesize;

            let mut b1 = (start_y + h - 1) * f1ls + start_x * self.bpp;
            let mut b2 = (start_y + h - 1) * f2ls + start_x * self.bpp;
            let mut e2 = (mov_y + h - 1) * f2ls + mov_x * self.bpp;

            if ty == 2 {
                for _ in 0..h {
                    for j in 0..w * self.bpp {
                        let v = f2.get(b2 + j);
                        f1.set(b1 + j, v);
                    }
                    b1 = b1.saturating_sub(f1ls);
                    b2 = b2.saturating_sub(f2ls);
                }
            } else if ty == 1 {
                for _ in 0..h {
                    for j in 0..w * self.bpp {
                        f2.set(b2 + j, 0);
                    }
                    b2 = b2.saturating_sub(f2ls);
                }
            } else if ty == 0 {
                let need = w * h * self.bpp;
                if !Self::fast_padded_malloc(&mut self.mv_scratch, &mut self.mv_scratch_size, need)
                {
                    return Err(AVERROR_ENOMEM);
                }
                for j in 0..h {
                    for k in 0..w * self.bpp {
                        self.mv_scratch[j * w * self.bpp + k] = f2.get(e2 + k);
                    }
                    e2 = e2.saturating_sub(f2ls);
                }
                for j in 0..h {
                    for k in 0..w * self.bpp {
                        f2.set(b2 + k, self.mv_scratch[j * w * self.bpp + k]);
                    }
                    b2 = b2.saturating_sub(f2ls);
                }
            } else {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        let consumed = gb.tell() - pos;
        gb.skip(size.wrapping_sub(consumed));

        Ok(())
    }

    /// `decode_dlta()`.
    fn decode_dlta(&mut self, pkt: &[u8], gb: &mut ByteStream, size: usize) -> Result<(), i32> {
        let pos = gb.tell();
        gb.skip(12);
        let uncompressed_size = gb.get_le32() as usize;
        let x = gb.get_le32() as usize;
        let y = gb.get_le32() as usize;
        let w = gb.get_le32() as usize;
        let h = gb.get_le32() as usize;

        let width = self.width.max(0) as usize;
        let height = self.height.max(0) as usize;
        if x >= width || y >= height || w > width || h > height {
            return Err(AVERROR_INVALIDDATA);
        }
        if x + w > width || y + h > height {
            return Err(AVERROR_INVALIDDATA);
        }

        gb.skip(4);
        let compression = gb.get_le32();

        let dc: Vec<u8> = if compression == 1 {
            if w.saturating_mul(h)
                .saturating_mul(self.bpp)
                .saturating_mul(3)
                < uncompressed_size
            {
                return Err(AVERROR_INVALIDDATA);
            }
            self.decode_zlib(pkt, gb, size, uncompressed_size)?;
            self.delta[..uncompressed_size].to_vec()
        } else if compression == 0 {
            if gb.bytes_left() < uncompressed_size {
                return Err(AVERROR_INVALIDDATA);
            }
            let start = gb.tell();
            pkt[start..start + uncompressed_size].to_vec()
        } else if compression == 2 {
            return Err(AVERROR_PATCHWELCOME);
        } else {
            return Err(AVERROR_INVALIDDATA);
        };
        let mut dc = ByteStream::new(&dc);

        let (Some(f1), Some(f2)) = (self.frame1.as_mut(), self.frame2.as_mut()) else {
            return Err(AVERROR_INVALIDDATA);
        };
        let f1ls = f1.linesize;
        let f2ls = f2.linesize;
        let bpp = self.bpp;

        let mut b1 = (y + h - 1) * f1ls + x * bpp;
        let mut b2 = (y + h - 1) * f2ls + x * bpp;
        let mut cx: usize = 0;
        let mut cy: usize = h;

        while dc.bytes_left() > 0 {
            let ty = dc.get_byte();
            let mut len = dc.get_byte() as i32;

            match ty {
                1 => {
                    while len > 0 && cy > 0 {
                        cx += 1;
                        if cx >= w * bpp {
                            cx = 0;
                            cy -= 1;
                            b1 = b1.saturating_sub(f1ls);
                            b2 = b2.saturating_sub(f2ls);
                        }
                        len -= 1;
                    }
                }
                2 => {
                    while len > 0 && cy > 0 {
                        let v0 = f1.get(b1 + cx);
                        let v1 = f2.get(b2 + cx);
                        f2.set(b2 + cx, v0);
                        f1.set(b1 + cx, v1);
                        cx += 1;
                        if cx >= w * bpp {
                            cx = 0;
                            cy -= 1;
                            b1 = b1.saturating_sub(f1ls);
                            b2 = b2.saturating_sub(f2ls);
                        }
                        len -= 1;
                    }
                }
                3 => {
                    while len > 0 && cy > 0 {
                        let fill = dc.get_byte();
                        let v = f2.get(b2 + cx);
                        f1.set(b1 + cx, v);
                        f2.set(b2 + cx, fill);
                        cx += 1;
                        if cx >= w * bpp {
                            cx = 0;
                            cy -= 1;
                            b1 = b1.saturating_sub(f1ls);
                            b2 = b2.saturating_sub(f2ls);
                        }
                        len -= 1;
                    }
                }
                4 => {
                    let fill = dc.get_byte();
                    while len > 0 && cy > 0 {
                        if cx + 4 > w * bpp {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let v = f2.get_u32(b2 + cx);
                        f1.set_u32(b1 + cx, v);
                        f2.set_u32(b2 + cx, fill as u32);
                        cx += 1;
                        if cx >= w * bpp {
                            cx = 0;
                            cy -= 1;
                            b1 = b1.saturating_sub(f1ls);
                            b2 = b2.saturating_sub(f2ls);
                        }
                        len -= 1;
                    }
                }
                7 => {
                    let fill = dc.get_le32();
                    while len > 0 && cy > 0 {
                        if cx + 4 > w * bpp {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let v = f2.get_u32(b2 + cx);
                        f1.set_u32(b1 + cx, v);
                        f2.set_u32(b2 + cx, fill);
                        cx += 4;
                        if cx >= w * bpp {
                            cx = 0;
                            cy -= 1;
                            b1 = b1.saturating_sub(f1ls);
                            b2 = b2.saturating_sub(f2ls);
                        }
                        len -= 1;
                    }
                }
                10 => {
                    while len > 0 && cy > 0 {
                        cx += 4;
                        if cx >= w * bpp {
                            cx = 0;
                            cy -= 1;
                            b1 = b1.saturating_sub(f1ls);
                            b2 = b2.saturating_sub(f2ls);
                        }
                        len -= 1;
                    }
                }
                12 => {
                    while len > 0 && cy > 0 {
                        if cx + 4 > w * bpp {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let v0 = f2.get_u32(b2 + cx);
                        let v1 = f1.get_u32(b1 + cx);
                        f2.set_u32(b2 + cx, v1);
                        f1.set_u32(b1 + cx, v0);
                        cx += 4;
                        if cx >= w * bpp {
                            cx = 0;
                            cy -= 1;
                            b1 = b1.saturating_sub(f1ls);
                            b2 = b2.saturating_sub(f2ls);
                        }
                        len -= 1;
                    }
                }
                13 => {
                    while len > 0 && cy > 0 {
                        let fill = dc.get_le32();
                        if cx + 4 > w * bpp {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let v = f2.get_u32(b2 + cx);
                        f1.set_u32(b1 + cx, v);
                        f2.set_u32(b2 + cx, fill);
                        cx += 4;
                        if cx >= w * bpp {
                            cx = 0;
                            cy -= 1;
                            b1 = b1.saturating_sub(f1ls);
                            b2 = b2.saturating_sub(f2ls);
                        }
                        len -= 1;
                    }
                }
                _ => {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }

        let consumed = gb.tell() - pos;
        gb.skip(size.wrapping_sub(consumed));

        Ok(())
    }

    /// `decode_kfrm()`: inflate a full key frame into both reference planes
    /// (bottom-up rows).
    fn decode_kfrm(&mut self, pkt: &[u8], gb: &mut ByteStream, size: usize) -> Result<(), i32> {
        let pos = gb.tell();
        if gb.peek_le32() == 0x65 {
            self.decode_fint(gb)?;
        }

        if self.frame2.is_none() {
            return Err(AVERROR_INVALIDDATA);
        }

        let start = gb.tell();
        let out = strict_inflate_zlib(&pkt[start.min(pkt.len())..])?;

        let height = self.height.max(0) as usize;
        let stride = self.stride;
        let need = height.saturating_mul(stride).saturating_mul(2);
        if out.len() < need {
            return Err(AVERROR_INVALIDDATA);
        }

        if let Some(f2) = self.frame2.as_mut() {
            let ls = f2.linesize;
            for i in 0..height {
                let dst_row = (height - 1 - i) * ls;
                for j in 0..stride {
                    f2.set(dst_row + j, out[i * stride + j]);
                }
            }
        }
        if let Some(f1) = self.frame1.as_mut() {
            let ls = f1.linesize;
            for i in 0..height {
                let dst_row = (height - 1 - i) * ls;
                let src = (height + i) * stride;
                for j in 0..stride {
                    f1.set(dst_row + j, out[src + j]);
                }
            }
        }

        let consumed = gb.tell() - pos;
        gb.skip(size.wrapping_sub(consumed));

        Ok(())
    }

    /// `decode_mous()`: inflate the cursor bitmap.
    fn decode_mous(&mut self, pkt: &[u8], gb: &mut ByteStream, size: usize) -> Result<(), i32> {
        let pos = gb.tell();
        gb.skip(8);
        let w = gb.get_le32();
        let h = gb.get_le32();
        gb.skip(12);
        let uncompressed_size = gb.get_le32() as usize;

        let width = self.width.max(0) as u32;
        let height = self.height.max(0) as u32;
        if w > width || h > height {
            return Err(AVERROR_INVALIDDATA);
        }
        if uncompressed_size != (3u32).wrapping_mul(w).wrapping_mul(h) as usize {
            return Err(AVERROR_INVALIDDATA);
        }

        if !Self::fast_padded_malloc(&mut self.cursor, &mut self.cursor_size, uncompressed_size) {
            return Err(AVERROR_ENOMEM);
        }
        self.decode_zlib(
            pkt,
            gb,
            size.saturating_sub(gb.tell() - pos),
            uncompressed_size,
        )?;
        self.cursor[..uncompressed_size].copy_from_slice(&self.delta[..uncompressed_size]);

        let consumed = gb.tell() - pos;
        gb.skip(size.wrapping_sub(consumed));

        self.cursor_w = w as usize;
        self.cursor_h = h as usize;

        Ok(())
    }

    /// `decode_mpos()`: cursor position.
    fn decode_mpos(&mut self, gb: &mut ByteStream, size: usize) -> Result<(), i32> {
        let pos = gb.tell();
        gb.skip(8);
        self.cursor_x = gb.get_le32() as usize;
        self.cursor_y = gb.get_le32() as usize;

        let consumed = gb.tell() - pos;
        gb.skip(size.wrapping_sub(consumed));
        Ok(())
    }

    /// `draw_cursor()`, writing into the output plane/palette.
    #[allow(clippy::too_many_arguments)]
    fn draw_cursor(
        &self,
        data: &mut [u8],
        linesize: usize,
        pal_out: &mut [u8; 1024],
        pix_fmt: i32,
        width: usize,
        height: usize,
    ) {
        if self.cursor.is_empty() {
            return;
        }
        if self.cursor_x >= width || self.cursor_y >= height {
            return;
        }
        if self.cursor_x + self.cursor_w > width || self.cursor_y + self.cursor_h > height {
            return;
        }

        let cw = self.cursor_w;
        let ch = self.cursor_h;
        let cur = &self.cursor;
        let cget = |i: usize| cur.get(i).copied().unwrap_or(0);

        if pix_fmt == AV_PIX_FMT_PAL8 {
            for i in 0..ch {
                for j in 0..cw {
                    let base = 3 * cw * (ch - i - 1) + 3 * j;
                    let cr = cget(base) as i32;
                    let cg = cget(base + 1) as i32;
                    let cb = cget(base + 2) as i32;
                    if cr == cget(0) as i32 && cg == cget(1) as i32 && cb == cget(2) as i32 {
                        continue;
                    }
                    let dst = linesize * (self.cursor_y + i) + (self.cursor_x + j);
                    let mut best = i32::MAX;
                    let mut index = 0u8;
                    for k in 0..256 {
                        let pr = pal_out[k * 4] as i32;
                        let pg = pal_out[k * 4 + 1] as i32;
                        let pb = pal_out[k * 4 + 2] as i32;
                        let dist = (cr - pr).abs() + (cg - pg).abs() + (cb - pb).abs();
                        if dist < best {
                            best = dist;
                            index = k as u8;
                        }
                    }
                    if let Some(s) = data.get_mut(dst) {
                        *s = index;
                    }
                }
            }
        } else if pix_fmt == AV_PIX_FMT_RGB555LE {
            for i in 0..ch {
                for j in 0..cw {
                    let base = 3 * cw * (ch - i - 1) + 3 * j;
                    let mut cr = cget(base) as i32;
                    let mut cg = cget(base + 1) as i32;
                    let mut cb = cget(base + 2) as i32;
                    if cr == cget(0) as i32 && cg == cget(1) as i32 && cb == cget(2) as i32 {
                        continue;
                    }
                    cr >>= 3;
                    cg >>= 3;
                    cb >>= 3;
                    let dst = linesize * (self.cursor_y + i) + 2 * (self.cursor_x + j);
                    let v = (cr | cg << 5 | cb << 10) as u16;
                    for (k, b) in v.to_le_bytes().iter().enumerate() {
                        if let Some(s) = data.get_mut(dst + k) {
                            *s = *b;
                        }
                    }
                }
            }
        } else if pix_fmt == AV_PIX_FMT_BGR0 {
            for i in 0..ch {
                for j in 0..cw {
                    let base = 3 * cw * (ch - i - 1) + 3 * j;
                    let cr = cget(base);
                    let cg = cget(base + 1);
                    let cb = cget(base + 2);
                    if cr == cget(0) && cg == cget(1) && cb == cget(2) {
                        continue;
                    }
                    let dst = linesize * (self.cursor_y + i) + 4 * (self.cursor_x + j);
                    for (k, v) in [cb, cg, cr].iter().enumerate() {
                        if let Some(s) = data.get_mut(dst + k) {
                            *s = *v;
                        }
                    }
                }
            }
        }
    }

    /// `decode_frame()`: parse all chunks of one packet and produce the
    /// composited frame (or none for an `EMPT` packet).
    fn decode_packet(&mut self, pkt: &[u8]) -> Result<Option<AVFrame>, i32> {
        let mut gb = ByteStream::new(pkt);

        if gb.peek_le32() == EMPT {
            return Ok(None);
        }

        let mut intra = false;
        while gb.bytes_left() > 0 {
            if gb.bytes_left() < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut ty = gb.get_le32();
            if ty == KBND || ty == BNDL {
                intra = ty == KBND;
                ty = gb.get_le32();
            }
            let size = gb.get_le32() as usize;
            if gb.bytes_left() < size {
                return Err(AVERROR_INVALIDDATA);
            }

            match ty {
                FINT | INIT => self.decode_fint(&mut gb)?,
                KFRM => self.decode_kfrm(pkt, &mut gb, size)?,
                DLTA => self.decode_dlta(pkt, &mut gb, size)?,
                MOVE => self.decode_move(pkt, &mut gb, size)?,
                MOUS => self.decode_mous(pkt, &mut gb, size)?,
                MPOS => self.decode_mpos(&mut gb, size)?,
                _ => gb.skip(size),
            }
        }

        if self.frame2.is_none() || self.frame1.is_none() {
            return Err(AVERROR_INVALIDDATA);
        }

        let width = self.width.max(0) as usize;
        let height = self.height.max(0) as usize;
        let linesize = self.stride;
        let mut out_data = vec![0u8; linesize.saturating_mul(height)];
        let mut out_pal = [0u8; 1024];

        if let Some(f2) = self.frame2.as_ref() {
            for y in 0..height {
                let so = y * f2.linesize;
                let dof = y * linesize;
                for x in 0..self.stride {
                    if let Some(s) = out_data.get_mut(dof + x) {
                        *s = f2.get(so + x);
                    }
                }
            }
            if self.pix_fmt == AV_PIX_FMT_PAL8 {
                out_pal.copy_from_slice(&f2.pal);
            }
        }

        if !self.skip_cursor {
            self.draw_cursor(
                &mut out_data,
                linesize,
                &mut out_pal,
                self.pix_fmt,
                width,
                height,
            );
        }

        let mut frame = AVFrame::new();
        frame.format = self.pix_fmt;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = linesize as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out_data));
        if self.pix_fmt == AV_PIX_FMT_PAL8 {
            frame.linesize[1] = 1024;
            frame.buf[1] = Some(AVBuffer::from_bytes(&out_pal));
        }
        frame.pict_type = if intra { 1 } else { 2 };
        Ok(Some(frame))
    }
}

impl Decoder for RascDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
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
                if let Some(frame) = self.decode_packet(pkt.data())? {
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
        self.clear_plane(1);
        self.clear_plane(2);
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RASC
    }

    fn name(&self) -> &'static str {
        "rasc"
    }
}
