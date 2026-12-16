//! KMVC (Karl Morton's Video Codec) decoder — port of `libavcodec/kmvc.c`
//! (release/9.1).
//!
//! The C decoder outputs `AV_PIX_FMT_PAL8`: an 8-bit index plane plus a
//! 256-entry `uint32_t` palette plane. Decoding happens on a fixed 320x200
//! canvas (`frm0`/`frm1` in the C context) with 8x8 blocks that may descend
//! to 4x4 and 2x2 sub-blocks; a block is either filled with one value,
//! copied from an already-decoded place (intra) / the previous frame
//! (inter, with a signed motion vector), or read as literal values.
//!
//! `BLK()` in the C clamps the *linear* canvas offset to
//! `[0, 320*200-1]`, so out-of-canvas coordinates wrap/clamp instead of
//! being rejected; every write goes through the same clamped index here.
//! Errors returned by the block decoders are deliberately discarded by
//! `decode_frame` (the C ignores them), so a frame is still emitted after
//! e.g. an invalid MV or a data overrun.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_KMVC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const KMVC_KEYFRAME: u8 = 0x80;
const KMVC_PALETTE: u8 = 0x40;
const KMVC_METHOD: u8 = 0x0F;
const MAX_PALSIZE: usize = 256;

/// Internal canvas width (`BLK` stride).
const W: usize = 320;
/// Internal canvas height.
const H: usize = 200;
const FRAME_SIZE: usize = W * H;

/// `AVERROR(EINVAL)` = -22 (returned by the C init for frames > 320x200).
const AVERROR_EINVAL: i32 = -22;

/// `AV_PKT_DATA_PALETTE` (first entry of `AVPacketSideDataType`).
const AV_PKT_DATA_PALETTE: i32 = 0;

/// `AV_FRAME_FLAG_KEY` (libavutil/frame.h).
const AV_FRAME_FLAG_KEY: i32 = 1 << 0;

/// `GetByteContext` analogue: reads past the end return 0 and do not
/// advance (bytestream2 semantics).
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn bytes_left(&self) -> usize {
        self.data.len() - self.pos
    }

    #[inline]
    fn get_byte(&mut self) -> u8 {
        match self.data.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                b
            }
            None => 0,
        }
    }

    #[inline]
    fn peek_byte(&self) -> u8 {
        self.data.get(self.pos).copied().unwrap_or(0)
    }

    /// `bytestream2_skip`: clamped to the buffer end.
    #[inline]
    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.data.len());
    }

    /// `bytestream2_get_be24`.
    #[inline]
    fn get_be24(&mut self) -> u32 {
        (u32::from(self.get_byte()) << 16)
            | (u32::from(self.get_byte()) << 8)
            | u32::from(self.get_byte())
    }

    /// `bytestream2_seek(g, offset, SEEK_CUR)`: clamped to `[start, end]`.
    fn seek_cur(&mut self, offset: i64) {
        let min = -(self.pos as i64);
        let max = (self.data.len() - self.pos) as i64;
        let off = offset.clamp(min, max);
        self.pos = (self.pos as i64 + off) as usize;
    }
}

/// `BitBuf` from the C: MSB-first bits from one byte, refilled from `g`.
struct BitBuf {
    bits: i32,
    bitbuf: u8,
}

impl BitBuf {
    /// `kmvc_init_getbits`: bits = 7; bitbuf = bytestream2_get_byte(g).
    fn init(g: &mut ByteReader) -> Self {
        Self {
            bits: 7,
            bitbuf: g.get_byte(),
        }
    }

    /// `kmvc_getbit`: returns 0/1, refilling when the bit counter hits -1.
    #[inline]
    fn get_bit(&mut self, g: &mut ByteReader) -> u32 {
        let res = u32::from((self.bitbuf >> self.bits) & 1);
        self.bits -= 1;
        if self.bits == -1 {
            self.bitbuf = g.get_byte();
            self.bits = 7;
        }
        res
    }
}

/// `BLK(data, x, y)`: `data[av_clip(x + y*320, 0, 320*200 - 1)]`.
#[inline]
fn blk_index(x: i32, y: i32) -> usize {
    (x + y * W as i32).clamp(0, FRAME_SIZE as i32 - 1) as usize
}

#[inline]
fn blk_set(data: &mut [u8], x: i32, y: i32, val: u8) {
    let i = blk_index(x, y);
    data[i] = val;
}

/// Intra 8x8 block decoder (`kmvc_decode_intra_8x8`).
fn decode_intra_8x8(cur: &mut [u8], g: &mut ByteReader, w: i32, h: i32) -> Result<(), i32> {
    let mut bb = BitBuf::init(g);

    let mut by = 0i32;
    while by < h {
        let mut bx = 0i32;
        while bx < w {
            if g.bytes_left() == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if bb.get_bit(g) == 0 {
                // fill whole 8x8 block
                let val = g.get_byte();
                for i in 0..64i32 {
                    blk_set(cur, bx + (i & 0x7), by + (i >> 3), val);
                }
            } else {
                // handle four 4x4 subblocks
                for i in 0..4i32 {
                    let l0x = bx + (i & 1) * 4;
                    let l0y = by + (i & 2) * 2;
                    if bb.get_bit(g) == 0 {
                        if bb.get_bit(g) == 0 {
                            // fill whole 4x4 block
                            let val = g.get_byte();
                            for j in 0..16i32 {
                                blk_set(cur, l0x + (j & 3), l0y + (j >> 2), val);
                            }
                        } else {
                            // copy block from already decoded place
                            let val = g.get_byte();
                            let mx = i32::from(val & 0xF);
                            let my = i32::from(val >> 4);
                            if (l0x - mx) + W as i32 * (l0y - my) < 0
                                || (l0x - mx) + W as i32 * (l0y - my) > (W * 197 - 4) as i32
                            {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            for j in 0..16i32 {
                                let dx = l0x + (j & 3);
                                let dy = l0y + (j >> 2);
                                let v = cur[blk_index(dx - mx, dy - my)];
                                cur[blk_index(dx, dy)] = v;
                            }
                        }
                    } else {
                        // descend to 2x2 sub-sub-blocks
                        for j in 0..4i32 {
                            let l1x = l0x + (j & 1) * 2;
                            let l1y = l0y + (j & 2);
                            if bb.get_bit(g) == 0 {
                                if bb.get_bit(g) == 0 {
                                    // fill whole 2x2 block
                                    let val = g.get_byte();
                                    blk_set(cur, l1x, l1y, val);
                                    blk_set(cur, l1x + 1, l1y, val);
                                    blk_set(cur, l1x, l1y + 1, val);
                                    blk_set(cur, l1x + 1, l1y + 1, val);
                                } else {
                                    // copy block from already decoded place
                                    let val = g.get_byte();
                                    let mx = i32::from(val & 0xF);
                                    let my = i32::from(val >> 4);
                                    if (l1x - mx) + W as i32 * (l1y - my) < 0
                                        || (l1x - mx) + W as i32 * (l1y - my) > (W * 199 - 2) as i32
                                    {
                                        return Err(AVERROR_INVALIDDATA);
                                    }
                                    let v = cur[blk_index(l1x - mx, l1y - my)];
                                    cur[blk_index(l1x, l1y)] = v;
                                    let v = cur[blk_index(l1x + 1 - mx, l1y - my)];
                                    cur[blk_index(l1x + 1, l1y)] = v;
                                    let v = cur[blk_index(l1x - mx, l1y + 1 - my)];
                                    cur[blk_index(l1x, l1y + 1)] = v;
                                    let v = cur[blk_index(l1x + 1 - mx, l1y + 1 - my)];
                                    cur[blk_index(l1x + 1, l1y + 1)] = v;
                                }
                            } else {
                                // read values for block
                                blk_set(cur, l1x, l1y, g.get_byte());
                                blk_set(cur, l1x + 1, l1y, g.get_byte());
                                blk_set(cur, l1x, l1y + 1, g.get_byte());
                                blk_set(cur, l1x + 1, l1y + 1, g.get_byte());
                            }
                        }
                    }
                }
            }
            bx += 8;
        }
        by += 8;
    }

    Ok(())
}

/// Inter 8x8 block decoder (`kmvc_decode_inter_8x8`).
fn decode_inter_8x8(
    cur: &mut [u8],
    prev: &[u8],
    g: &mut ByteReader,
    w: i32,
    h: i32,
) -> Result<(), i32> {
    let mut bb = BitBuf::init(g);

    let mut by = 0i32;
    while by < h {
        let mut bx = 0i32;
        while bx < w {
            if bb.get_bit(g) == 0 {
                if bb.get_bit(g) == 0 {
                    // fill whole 8x8 block
                    if g.bytes_left() == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let val = g.get_byte();
                    for i in 0..64i32 {
                        blk_set(cur, bx + (i & 0x7), by + (i >> 3), val);
                    }
                } else {
                    // copy block from previous frame
                    for i in 0..64i32 {
                        let x = bx + (i & 0x7);
                        let y = by + (i >> 3);
                        let v = prev[blk_index(x, y)];
                        cur[blk_index(x, y)] = v;
                    }
                }
            } else {
                // handle four 4x4 subblocks
                if g.bytes_left() == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..4i32 {
                    let l0x = bx + (i & 1) * 4;
                    let l0y = by + (i & 2) * 2;
                    if bb.get_bit(g) == 0 {
                        if bb.get_bit(g) == 0 {
                            // fill whole 4x4 block
                            let val = g.get_byte();
                            for j in 0..16i32 {
                                blk_set(cur, l0x + (j & 3), l0y + (j >> 2), val);
                            }
                        } else {
                            // copy block
                            let val = g.get_byte();
                            let mx = i32::from(val & 0xF) - 8;
                            let my = i32::from(val >> 4) - 8;
                            if (l0x + mx) + W as i32 * (l0y + my) < 0
                                || (l0x + mx) + W as i32 * (l0y + my) > (W * 197 - 4) as i32
                            {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            for j in 0..16i32 {
                                let v = prev[blk_index(l0x + (j & 3) + mx, l0y + (j >> 2) + my)];
                                blk_set(cur, l0x + (j & 3), l0y + (j >> 2), v);
                            }
                        }
                    } else {
                        // descend to 2x2 sub-sub-blocks
                        for j in 0..4i32 {
                            let l1x = l0x + (j & 1) * 2;
                            let l1y = l0y + (j & 2);
                            if bb.get_bit(g) == 0 {
                                if bb.get_bit(g) == 0 {
                                    // fill whole 2x2 block
                                    let val = g.get_byte();
                                    blk_set(cur, l1x, l1y, val);
                                    blk_set(cur, l1x + 1, l1y, val);
                                    blk_set(cur, l1x, l1y + 1, val);
                                    blk_set(cur, l1x + 1, l1y + 1, val);
                                } else {
                                    // copy block
                                    let val = g.get_byte();
                                    let mx = i32::from(val & 0xF) - 8;
                                    let my = i32::from(val >> 4) - 8;
                                    if (l1x + mx) + W as i32 * (l1y + my) < 0
                                        || (l1x + mx) + W as i32 * (l1y + my) > (W * 199 - 2) as i32
                                    {
                                        return Err(AVERROR_INVALIDDATA);
                                    }
                                    let v = prev[blk_index(l1x + mx, l1y + my)];
                                    cur[blk_index(l1x, l1y)] = v;
                                    let v = prev[blk_index(l1x + 1 + mx, l1y + my)];
                                    cur[blk_index(l1x + 1, l1y)] = v;
                                    let v = prev[blk_index(l1x + mx, l1y + 1 + my)];
                                    cur[blk_index(l1x, l1y + 1)] = v;
                                    let v = prev[blk_index(l1x + 1 + mx, l1y + 1 + my)];
                                    cur[blk_index(l1x + 1, l1y + 1)] = v;
                                }
                            } else {
                                // read values for block
                                blk_set(cur, l1x, l1y, g.get_byte());
                                blk_set(cur, l1x + 1, l1y, g.get_byte());
                                blk_set(cur, l1x, l1y + 1, g.get_byte());
                                blk_set(cur, l1x + 1, l1y + 1, g.get_byte());
                            }
                        }
                    }
                }
            }
            bx += 8;
        }
        by += 8;
    }

    Ok(())
}

/// KMVC decoder.
#[derive(Debug)]
pub struct KmvcDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    /// `ctx->cur` (320x200 canvas).
    cur: Vec<u8>,
    /// `ctx->prev` (320x200 canvas).
    prev: Vec<u8>,
    /// `ctx->setpal` (cleared on first frame when extradata had a palette).
    setpal: bool,
    /// `ctx->palsize` (from extradata or 127).
    palsize: usize,
    /// `ctx->pal` (0xAARRGGBB entries, native-endian like the C array).
    pal: [u32; MAX_PALSIZE],
}

impl Default for KmvcDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            cur: Vec::new(),
            prev: Vec::new(),
            setpal: false,
            palsize: 0,
            pal: [0; MAX_PALSIZE],
        }
    }
}

impl KmvcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `decode_frame()` body (error returns included; block-decoder errors
    /// are intentionally ignored like the C).
    fn decode_frame_inner(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        // ff_get_buffer for a PAL8 frame requires positive dimensions.
        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_EINVAL);
        }

        let mut g = ByteReader::new(pkt.data());

        // ff_copy_palette(ctx->pal, avpkt, avctx) — packet side data.
        // The C return value is ignored; a wrong-sized palette leaves the
        // palette unchanged after logging an error.
        for (ty, bytes) in &pkt.side_data {
            if *ty == AV_PKT_DATA_PALETTE {
                if bytes.len() == 1024 {
                    for i in 0..MAX_PALSIZE {
                        // memcpy into a uint32_t array: native endianness.
                        self.pal[i] =
                            u32::from_ne_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                    }
                }
                break;
            }
        }

        let header = g.get_byte();

        // blocksize 127 is really a palette change event
        if g.peek_byte() == 127 {
            g.skip(3);
            for i in 0..127usize {
                let idx = i + (header as usize & 0x81);
                self.pal[idx] = 0xFF00_0000 | g.get_be24();
                g.skip(1);
            }
            g.seek_cur(-(127 * 4 + 3));
        }

        let keyframe = header & KMVC_KEYFRAME != 0;

        if header & KMVC_PALETTE != 0 {
            // palette starts from index 1 and has 127 entries
            for i in 1..=self.palsize {
                self.pal[i] = 0xFF00_0000 | g.get_be24();
            }
        }

        self.setpal = false;

        let blocksize = g.get_byte();
        if blocksize != 8 && blocksize != 127 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.cur.fill(0);
        match header & KMVC_METHOD {
            // used in palette changed event
            0 | 1 => {
                self.cur.copy_from_slice(&self.prev);
            }
            3 => {
                // C ignores the return value.
                let _ = decode_intra_8x8(&mut self.cur, &mut g, self.width, self.height);
            }
            4 => {
                let _ =
                    decode_inter_8x8(&mut self.cur, &self.prev, &mut g, self.width, self.height);
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }

        let w = self.width as usize;
        let h = self.height as usize;
        let mut out = vec![0u8; w * h];
        for i in 0..h {
            out[i * w..(i + 1) * w].copy_from_slice(&self.cur[i * W..i * W + w]);
        }

        // memcpy(frame->data[1], ctx->pal, 1024): native-endian u32 array.
        let mut pal = vec![0u8; 1024];
        for i in 0..MAX_PALSIZE {
            pal[i * 4..i * 4 + 4].copy_from_slice(&self.pal[i].to_ne_bytes());
        }

        // flip buffers
        std::mem::swap(&mut self.cur, &mut self.prev);

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = self.width;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        if keyframe {
            frame.flags |= AV_FRAME_FLAG_KEY;
        }
        Ok(frame)
    }
}

impl Decoder for KmvcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width > 320 || par.height > 200 {
            return Err(AVERROR_EINVAL);
        }
        self.width = par.width;
        self.height = par.height;
        self.cur = vec![0u8; FRAME_SIZE];
        self.prev = vec![0u8; FRAME_SIZE];
        for i in 0..MAX_PALSIZE {
            self.pal[i] = 0xFF00_0000 | (i as u32) * 0x010101;
        }
        if par.extradata.len() < 12 {
            self.palsize = 127;
        } else {
            self.palsize = u16::from_le_bytes([par.extradata[10], par.extradata[11]]) as usize;
            if self.palsize >= MAX_PALSIZE {
                self.palsize = 127;
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if par.extradata.len() == 1036 {
            // palette in extradata
            for i in 0..MAX_PALSIZE {
                let o = 12 + i * 4;
                self.pal[i] = u32::from_le_bytes(par.extradata[o..o + 4].try_into().unwrap());
            }
            self.setpal = true;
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
        // avcodec_flush_buffers: KMVC has no flush callback, so the frame
        // buffers and palette persist; only the queued output is dropped.
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_KMVC
    }

    fn name(&self) -> &'static str {
        "kmvc"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(w: i32, h: i32, extradata: Vec<u8>) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(0, AV_CODEC_ID_KMVC);
        p.width = w;
        p.height = h;
        p.extradata = extradata;
        p
    }

    fn ext12(palsize: u16) -> Vec<u8> {
        let mut e = vec![0x08, 0, 0, 0, 0, 0x01, 0x0E, 0, 0, 0, 0, 0];
        e[10..12].copy_from_slice(&palsize.to_le_bytes());
        e
    }

    fn open_dec(w: i32, h: i32, extra: Vec<u8>) -> KmvcDecoder {
        let mut d = KmvcDecoder::new();
        d.open(&params(w, h, extra)).unwrap();
        d
    }

    fn palette(frame: &AVFrame) -> Vec<u32> {
        frame
            .plane(1)
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn init_palette_and_palsize() {
        let d = open_dec(320, 200, Vec::new());
        assert_eq!(d.palsize, 127);
        assert_eq!(d.pal[0], 0xFF00_0000);
        assert_eq!(d.pal[255], 0xFF00_0000 | 255 * 0x010101);
        assert!(!d.setpal);

        let d = open_dec(320, 200, ext12(255));
        assert_eq!(d.palsize, 255);
    }

    #[test]
    fn init_rejects_big_palette_and_big_frames() {
        let mut d = KmvcDecoder::new();
        assert_eq!(
            d.open(&params(320, 200, ext12(256))).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        assert_eq!(d.palsize, 127);
        let mut d = KmvcDecoder::new();
        assert_eq!(
            d.open(&params(321, 200, Vec::new())).unwrap_err(),
            AVERROR_EINVAL
        );
        let mut d = KmvcDecoder::new();
        assert_eq!(
            d.open(&params(320, 201, Vec::new())).unwrap_err(),
            AVERROR_EINVAL
        );
    }

    #[test]
    fn init_extradata_palette() {
        let mut e = vec![0u8; 1036];
        e[10..12].copy_from_slice(&127u16.to_le_bytes());
        for i in 0..256 {
            let v = 0xAB00_0000u32 | i as u32;
            e[12 + i * 4..16 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        let d = open_dec(320, 200, e);
        assert!(d.setpal);
        assert_eq!(d.pal[0], 0xAB00_0000);
        assert_eq!(d.pal[255], 0xAB00_00FF);
    }

    /// Method 0/1: the previous canvas is copied verbatim (no block data).
    #[test]
    fn method0_copies_prev() {
        let mut d = open_dec(320, 200, Vec::new());
        d.prev[0] = 0x11;
        d.prev[W * 5 + 7] = 0x22;
        let pkt = AVPacket::new(&[0x00, 8]);
        let f = d.decode_frame_inner(&pkt).unwrap();
        assert_eq!(f.plane(0)[0], 0x11);
        assert_eq!(f.plane(0)[5 * W + 7], 0x22);
        // buffers flipped: prev now holds the frame just output
        assert_eq!(d.prev[0], 0x11);
        assert_eq!(d.prev[W * 5 + 7], 0x22);
        // ... and cur is the old prev buffer, also overwritten by the copy
        assert_eq!(d.cur[0], 0x11);
    }

    #[test]
    fn invalid_blocksize_and_method() {
        let mut d = open_dec(320, 200, Vec::new());
        assert_eq!(
            d.decode_frame_inner(&AVPacket::new(&[0x03, 9]))
                .unwrap_err(),
            AVERROR_INVALIDDATA
        );
        assert_eq!(
            d.decode_frame_inner(&AVPacket::new(&[0x07, 8]))
                .unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    /// Byte-stream writer that mirrors the C reader's BitBuf lookahead:
    /// literal bytes are interleaved with MSB-first bit groups exactly as
    /// `kmvc_getbit` + `bytestream2_get_byte` consume them.
    struct KmvWriter {
        bytes: Vec<u8>,
        cur: usize,
        bits: i32,
    }

    impl KmvWriter {
        fn new() -> Self {
            // kmvc_init_getbits consumes the first stream byte.
            Self {
                bytes: vec![0],
                cur: 0,
                bits: 7,
            }
        }

        fn bit(&mut self, b: u32) {
            if b != 0 {
                self.bytes[self.cur] |= 1 << self.bits;
            }
            self.bits -= 1;
            if self.bits == -1 {
                self.cur = self.bytes.len();
                self.bytes.push(0);
                self.bits = 7;
            }
        }

        fn bits(&mut self, bs: &[u32]) {
            for &b in bs {
                self.bit(b);
            }
        }

        fn byte(&mut self, v: u8) {
            self.bytes.push(v);
        }

        fn bytes(&mut self, vs: &[u8]) {
            for &v in vs {
                self.byte(v);
            }
        }

        fn finish(self) -> Vec<u8> {
            self.bytes
        }
    }

    /// One intra 8x8 block per branch: fill 8x8, 4x4 fill, 4x4 self-copy,
    /// 2x2 fill, 2x2 self-copy, 2x2 literals.
    #[test]
    fn intra_block_types() {
        let mut d = open_dec(8, 8, Vec::new());
        let mut w = KmvWriter::new();
        w.bit(1); // 8x8 descend
                  // i=0: 4x4 fill
        w.bits(&[0, 0]);
        w.byte(0xA1);
        // i=1: 4x4 copy mx=4,my=0
        w.bits(&[0, 1]);
        w.byte(0x04);
        // i=2: 2x2 descend
        w.bit(1);
        // j=0: 2x2 fill
        w.bits(&[0, 0]);
        w.byte(0xB2);
        // j=1: 2x2 copy mx=2,my=0
        w.bits(&[0, 1]);
        w.byte(0x02);
        // j=2: literals (order: (x,y), (x+1,y), (x,y+1), (x+1,y+1))
        w.bit(1);
        w.bytes(&[0x10, 0x20, 0x30, 0x40]);
        // j=3: 2x2 fill
        w.bits(&[0, 0]);
        w.byte(0xC3);
        // i=3: 4x4 fill
        w.bits(&[0, 0]);
        w.byte(0xD4);
        let mut pkt = vec![0x03u8, 8];
        pkt.extend(w.finish());
        let f = d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        let p = f.plane(0);
        // i=0 covers x0..3,y0..3 = 0xA1
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(p[y * 8 + x], 0xA1, "({x},{y})");
            }
        }
        // i=1 (x4..7,y0..3) copies from x0..3,y0..3 -> 0xA1
        for y in 0..4 {
            for x in 4..8 {
                assert_eq!(p[y * 8 + x], 0xA1, "({x},{y})");
            }
        }
        // i=2: l0x=0,l0y=4; j=0 l1=(0,4) fill 0xB2
        assert_eq!(&p[4 * 8..4 * 8 + 2], &[0xB2, 0xB2]);
        assert_eq!(&p[5 * 8..5 * 8 + 2], &[0xB2, 0xB2]);
        // j=1 l1=(2,4) copy mx=2 -> from (0,4) (already 0xB2)
        assert_eq!(&p[4 * 8 + 2..4 * 8 + 4], &[0xB2, 0xB2]);
        assert_eq!(&p[5 * 8 + 2..5 * 8 + 4], &[0xB2, 0xB2]);
        // j=2 l1=(0,6) literals
        assert_eq!(p[6 * 8], 0x10);
        assert_eq!(p[6 * 8 + 1], 0x20);
        assert_eq!(p[7 * 8], 0x30);
        assert_eq!(p[7 * 8 + 1], 0x40);
        // j=3 l1=(2,6) fill 0xC3
        assert_eq!(&p[6 * 8 + 2..6 * 8 + 4], &[0xC3, 0xC3]);
        assert_eq!(&p[7 * 8 + 2..7 * 8 + 4], &[0xC3, 0xC3]);
        // i=3 (x4..7,y4..7) fill 0xD4
        for y in 4..8 {
            for x in 4..8 {
                assert_eq!(p[y * 8 + x], 0xD4, "({x},{y})");
            }
        }
    }

    /// Inter block types: fill 8x8, copy 8x8 from prev, then a block with
    /// 4x4 fill, 4x4 motion from prev, 2x2 fill, 2x2 motion, 2x2 literals,
    /// 2x2 fill, 4x4 fill.
    #[test]
    fn inter_block_types() {
        let mut d = open_dec(8, 8, Vec::new());
        // frame 1: fill 8x8 with 0x55
        let mut w = KmvWriter::new();
        w.bits(&[0, 0]);
        w.byte(0x55);
        let mut pkt = vec![0x04u8, 8];
        pkt.extend(w.finish());
        let f = d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        assert!(f.plane(0).iter().all(|&v| v == 0x55));

        // frame 2: copy 8x8 from prev
        let mut w = KmvWriter::new();
        w.bits(&[0, 1]);
        let mut pkt = vec![0x04u8, 8];
        pkt.extend(w.finish());
        let f = d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        assert!(f.plane(0).iter().all(|&v| v == 0x55));

        // frame 3: mixed sub-blocks
        let mut w = KmvWriter::new();
        w.bit(1); // 8x8 descend
                  // i=0: 4x4 fill
        w.bits(&[0, 0]);
        w.byte(0x66);
        // i=1: 4x4 motion mx=0,my=0 (val 0x88)
        w.bits(&[0, 1]);
        w.byte(0x88);
        // i=2: 2x2 descend
        w.bit(1);
        // j=0: 2x2 fill
        w.bits(&[0, 0]);
        w.byte(0x77);
        // j=1: 2x2 motion (0,0)
        w.bits(&[0, 1]);
        w.byte(0x88);
        // j=2: literals
        w.bit(1);
        w.bytes(&[1, 2, 3, 4]);
        // j=3: 2x2 fill
        w.bits(&[0, 0]);
        w.byte(0xAA);
        // i=3: 4x4 fill
        w.bits(&[0, 0]);
        w.byte(0x99);
        let mut pkt = vec![0x04u8, 8];
        pkt.extend(w.finish());
        let f = d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        let p = f.plane(0);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(p[y * 8 + x], 0x66, "({x},{y})");
            }
        }
        // i=1 4x4 at (4,0) motion (0,0) from prev (all 0x55)
        for y in 0..4 {
            for x in 4..8 {
                assert_eq!(p[y * 8 + x], 0x55, "({x},{y})");
            }
        }
        assert_eq!(&p[4 * 8..4 * 8 + 2], &[0x77, 0x77]);
        assert_eq!(&p[5 * 8..5 * 8 + 2], &[0x77, 0x77]);
        // j=1 at (2,4) motion (0,0) from prev
        assert_eq!(&p[4 * 8 + 2..4 * 8 + 4], &[0x55, 0x55]);
        // j=2 at (0,6) literals
        assert_eq!(p[6 * 8], 1);
        assert_eq!(p[6 * 8 + 1], 2);
        assert_eq!(p[7 * 8], 3);
        assert_eq!(p[7 * 8 + 1], 4);
        // j=3 at (2,6) fill
        assert_eq!(&p[6 * 8 + 2..6 * 8 + 4], &[0xAA, 0xAA]);
        assert_eq!(&p[7 * 8 + 2..7 * 8 + 4], &[0xAA, 0xAA]);
        // i=3 at (4,4) fill
        for y in 4..8 {
            for x in 4..8 {
                assert_eq!(p[y * 8 + x], 0x99, "({x},{y})");
            }
        }
    }

    /// The 127 blocksize palette-change event rewinds the stream and then
    /// the normal palette update re-reads the same bytes (3-byte groups).
    #[test]
    fn palette_change_event() {
        let entry = |i: u32| {
            let v = i * 0x010203;
            [(v >> 16) as u8, (v >> 8) as u8, v as u8, 0x11]
        };
        let be24 = |p: &[u8], o: usize| {
            (u32::from(p[o]) << 16) | (u32::from(p[o + 1]) << 8) | u32::from(p[o + 2])
        };

        // Event only (no KMVC_PALETTE): after the rewind the 127 marker is
        // read as the blocksize, which is accepted.
        let mut d = open_dec(320, 200, ext12(255));
        let mut pkt = vec![0x00u8, 127, 0xAA, 0xBB];
        for i in 0..127u32 {
            pkt.extend_from_slice(&entry(i));
        }
        let f = d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        let pal = palette(&f);
        for i in 0..127usize {
            assert_eq!(
                pal[i],
                0xFF00_0000 | be24(&pkt, 4 + 4 * i),
                "event entry {i}"
            );
        }
        // entries past the event block are untouched
        assert_eq!(pal[127], 0xFF00_0000 | 127 * 0x010101);

        // Event followed by the normal palette update: the rewind lands at
        // offset 1, the update consumes 255 * 3 bytes, so the blocksize
        // byte sits at 1 + 765.
        let mut d = open_dec(320, 200, ext12(255));
        let mut pkt = vec![0x40u8, 127, 0xAA, 0xBB];
        for i in 0..127u32 {
            pkt.extend_from_slice(&entry(i));
        }
        pkt.resize(766, 0x5A);
        pkt.push(8);
        let f = d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        let pal = palette(&f);
        // pal[0] keeps the event write (the update starts at index 1)
        assert_eq!(pal[0], 0xFF00_0000 | be24(&pkt, 4));
        // pal[1 + i] = be24 at 1 + 3i
        for i in 0..255usize {
            assert_eq!(
                pal[1 + i],
                0xFF00_0000 | be24(&pkt, 1 + 3 * i),
                "palette entry {}",
                1 + i
            );
        }
    }

    #[test]
    fn truncated_packets_never_panic() {
        let mut d = open_dec(320, 200, ext12(255));
        for n in 0..40usize {
            let pkt = vec![0xFFu8; n];
            let _ = d.decode_frame_inner(&AVPacket::new(&pkt));
        }
        // pseudo-random garbage
        let mut s = 0x1234_5678u32;
        for _ in 0..200 {
            let len = (s % 400) as usize;
            let mut pkt = Vec::with_capacity(len);
            for _ in 0..len {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                pkt.push((s >> 24) as u8);
            }
            let _ = d.decode_frame_inner(&AVPacket::new(&pkt));
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        }
    }

    #[test]
    fn odd_and_tiny_dimensions_never_panic() {
        for (w, h) in [
            (1, 1),
            (3, 2),
            (17, 9),
            (33, 31),
            (320, 1),
            (1, 200),
            (319, 199),
        ] {
            let mut d = open_dec(w, h, ext12(127));
            let mut s = (w * 31 + h * 17) as u32 | 1;
            for _ in 0..20 {
                let len = (s % 300) as usize;
                let mut pkt = Vec::with_capacity(len);
                for _ in 0..len {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    pkt.push((s >> 24) as u8);
                }
                if let Ok(f) = d.decode_frame_inner(&AVPacket::new(&pkt)) {
                    assert_eq!(f.plane(0).len(), (w * h) as usize);
                }
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            }
        }
    }

    /// An invalid MV aborts the block decoder but the C still emits the
    /// frame (error ignored) with whatever was already decoded.
    #[test]
    fn invalid_mv_still_emits_frame() {
        let mut d = open_dec(8, 8, Vec::new());
        // inter: 8x8 descend, i=0 4x4 copy with mx=-8,my=-8 -> invalid
        let mut w = KmvWriter::new();
        w.bit(1);
        w.bits(&[0, 1]);
        w.byte(0x00); // mx=-8, my=-8
        let mut pkt = vec![0x04u8, 8];
        pkt.extend(w.finish());
        let f = d.decode_frame_inner(&AVPacket::new(&pkt)).unwrap();
        assert_eq!(f.width, 8);
    }

    #[test]
    fn palette_side_data() {
        let mut d = open_dec(320, 200, Vec::new());
        let mut sd = vec![0u8; 1024];
        for i in 0..256 {
            sd[i * 4..i * 4 + 4].copy_from_slice(&(0xDD00_0000u32 | i as u32).to_ne_bytes());
        }
        let mut pkt = AVPacket::new(&[0x00, 8]);
        pkt.side_data.push((AV_PKT_DATA_PALETTE, sd));
        let f = d.decode_frame_inner(&pkt).unwrap();
        let pal = palette(&f);
        assert_eq!(pal[0], 0xDD00_0000);
        assert_eq!(pal[255], 0xDD00_00FF);
    }

    #[test]
    fn send_receive_and_flush() {
        let mut d = open_dec(320, 200, Vec::new());
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
        d.send_packet(Some(&AVPacket::new(&[0x00, 8]))).unwrap();
        assert!(d.receive_frame().is_ok());
        d.send_packet(None).unwrap();
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EOF);
        d.flush();
        assert_eq!(d.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    }
}
