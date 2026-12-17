//! Beam Software VB video decoder - literal port of `libavcodec/vb.c`.
//!
//! PAL8 output with a persistent previous frame: every packet is a mix of
//! skipped/copied blocks, raw blocks, motion-compensated blocks, solid fills
//! and 4x4 pattern fills, in raster order of 4x4 blocks. The frame buffer is
//! swapped with the previous frame after each packet, exactly like the C
//! decoder, so truncated packets keep the previous contents for the blocks
//! they did not reach.
//!
//! Upstream `decode_init` uses no extradata at all (only width/height), so
//! `open` does the same; the packet header (`flags` / chunk sizes) is parsed
//! per packet.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VB;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const VB_HAS_GMC: u32 = 0x01;
#[allow(dead_code)]
const VB_HAS_AUDIO: u32 = 0x04;
const VB_HAS_VIDEO: u32 = 0x08;
const VB_HAS_PALETTE: u32 = 0x10;
#[allow(dead_code)]
const VB_HAS_LENGTH: u32 = 0x20;

/// `vb_patterns[64]` from vb.c (4x4 bit patterns, LSB = top-left pixel).
const VB_PATTERNS: [u16; 64] = [
    0x0660, 0xFF00, 0xCCCC, 0xF000, 0x8888, 0x000F, 0x1111, 0xFEC8, 0x8CEF, 0x137F, 0xF731, 0xC800,
    0x008C, 0x0013, 0x3100, 0xCC00, 0x00CC, 0x0033, 0x3300, 0x0FF0, 0x6666, 0x00F0, 0x0F00, 0x2222,
    0x4444, 0xF600, 0x8CC8, 0x006F, 0x1331, 0x318C, 0xC813, 0x33CC, 0x6600, 0x0CC0, 0x0066, 0x0330,
    0xF900, 0xC88C, 0x009F, 0x3113, 0x6000, 0x0880, 0x0006, 0x0110, 0xCC88, 0xFC00, 0x00CF, 0x88CC,
    0x003F, 0x1133, 0x3311, 0xF300, 0x6FF6, 0x0603, 0x08C6, 0x8C63, 0xC631, 0x6310, 0xC060, 0x0136,
    0x136C, 0x36C8, 0x6C80, 0x324C,
];

/// `GetByteContext` (libavcodec/bytestream.h): checked reads that clamp the
/// position to the end and yield 0 on overread (never panic).
#[derive(Clone, Copy)]
struct ByteStream<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteStream<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// `bytestream2_get_bytes_left`.
    fn bytes_left(&self) -> usize {
        self.data.len() - self.pos
    }

    /// `bytestream2_get_byte`: overread consumes the rest and returns 0.
    fn get_byte(&mut self) -> u32 {
        if self.pos >= self.data.len() {
            self.pos = self.data.len();
            0
        } else {
            let v = self.data[self.pos];
            self.pos += 1;
            u32::from(v)
        }
    }

    /// `bytestream2_get_le16`: fewer than 2 bytes left => consume all, 0.
    fn get_le16(&mut self) -> u32 {
        if self.bytes_left() < 2 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        u32::from(v)
    }

    /// `bytestream2_get_le32`: fewer than 4 bytes left => consume all, 0.
    fn get_le32(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u32::from_le_bytes(
            self.data[self.pos..self.pos + 4]
                .try_into()
                .expect("4 bytes checked above"),
        );
        self.pos += 4;
        v
    }

    /// `bytestream2_get_be24`: fewer than 3 bytes left => consume all, 0.
    fn get_be24(&mut self) -> u32 {
        if self.bytes_left() < 3 {
            self.pos = self.data.len();
            return 0;
        }
        let v = (u32::from(self.data[self.pos]) << 16)
            | (u32::from(self.data[self.pos + 1]) << 8)
            | u32::from(self.data[self.pos + 2]);
        self.pos += 3;
        v
    }

    /// `bytestream2_skip`: clamps to the bytes left.
    fn skip(&mut self, size: usize) {
        self.pos += size.min(self.bytes_left());
    }

    /// `bytestream2_get_buffer`: copies what is available, returns the count.
    fn get_buffer(&mut self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(self.bytes_left());
        dst[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        n
    }
}

/// VB decoder state (`VBDecContext`).
#[derive(Debug)]
pub struct VbDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    /// `c->frame`: current frame being composed.
    frame: Vec<u8>,
    /// `c->prev_frame`: the frame produced by the previous packet.
    prev_frame: Vec<u8>,
    /// `c->pal`: persistent palette, native-endian 0xFFRRGGBB-ish words
    /// (`0xFF << 24 | be24`).
    pal: [u32; 256],
}

impl Default for VbDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            frame: Vec::new(),
            prev_frame: Vec::new(),
            pal: [0; 256],
        }
    }
}

impl VbDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `vb_decode_palette`.
    fn decode_palette(&mut self, stream: &mut ByteStream, data_size: u32) {
        let start = stream.get_byte();
        let size = stream.get_byte().wrapping_sub(1) & 0xFF;
        if start + size > 255 {
            return;
        }
        // C takes `int data_size`; the u32 argument wraps on conversion.
        let data_size = data_size as i32;
        if (size as i32) * 3 + 2 > data_size {
            return;
        }
        for i in start..=start + size {
            self.pal[i as usize] = 0xFF00_0000 | stream.get_be24();
        }
    }

    /// `vb_decode_framedata`: decodes 4x4 blocks into `self.frame` using
    /// `self.prev_frame` as reference. Returns the C return code (ignored by
    /// `decode_frame`, exactly like upstream).
    fn decode_framedata(&mut self, stream: &ByteStream, offset: i64) -> i32 {
        let mut g = *stream;
        let width = i64::from(self.width);
        let total = self.prev_frame.len() as i64;
        let frame_len = self.frame.len() as i64;
        let blocks = i64::from(self.width >> 2) * i64::from(self.height >> 2);
        let mut blk2: i64 = 0;
        let mut blocktypes: u32 = 0;
        // `prev = c->prev_frame + offset; cur = c->frame;`
        let mut prev = offset;
        let mut cur: i64 = 0;

        let frame = &mut self.frame;
        let prev_frame = &self.prev_frame;

        for blk in 0..blocks {
            if blk & 3 == 0 {
                if g.bytes_left() < 1 {
                    return AVERROR_INVALIDDATA;
                }
                blocktypes = g.get_byte();
            }
            match blocktypes & 0xC0 {
                0x00 => {
                    // skip: copy the matching block from the previous frame
                    for y in 0..4 {
                        let p = prev + y * width;
                        let d = cur + y * width;
                        if p >= 0 && p + 4 <= total {
                            let (p, d) = (p as usize, d as usize);
                            if d + 4 <= frame.len() {
                                frame[d..d + 4].copy_from_slice(&prev_frame[p..p + 4]);
                            }
                        } else if d >= 0 && d + 4 <= frame_len {
                            frame[d as usize..d as usize + 4].fill(0);
                        }
                    }
                }
                0x40 => {
                    let t = g.get_byte();
                    if t == 0 {
                        // raw block
                        if g.bytes_left() < 16 {
                            return AVERROR_INVALIDDATA;
                        }
                        for y in 0..4 {
                            let d = cur + y * width;
                            if d >= 0 && d + 4 <= frame_len {
                                let d = d as usize;
                                g.get_buffer(&mut frame[d..d + 4]);
                            } else {
                                let mut sink = [0u8; 4];
                                g.get_buffer(&mut sink);
                            }
                        }
                    } else {
                        // motion compensation
                        let x = i32::try_from((t & 0xF) ^ 8).expect("4 bits") - 8;
                        let y = i32::try_from((t >> 4) ^ 8).expect("4 bits") - 8;
                        let t = i64::from(x.wrapping_add(y.wrapping_mul(self.width)));
                        for y in 0..4 {
                            let p = prev + t + y * width;
                            let d = cur + y * width;
                            if p >= 0 && p + 4 <= total {
                                let (p, d) = (p as usize, d as usize);
                                if d + 4 <= frame.len() {
                                    frame[d..d + 4].copy_from_slice(&prev_frame[p..p + 4]);
                                }
                            } else if d >= 0 && d + 4 <= frame_len {
                                frame[d as usize..d as usize + 4].fill(0);
                            }
                        }
                    }
                }
                0x80 => {
                    // fill
                    let t = g.get_byte() as u8;
                    for y in 0..4 {
                        let d = cur + y * width;
                        if d >= 0 && d + 4 <= frame_len {
                            frame[d as usize..d as usize + 4].fill(t);
                        }
                    }
                }
                _ => {
                    // pattern fill (0xC0)
                    let t = g.get_byte();
                    let pattype = t >> 6;
                    let mut pattern = u32::from(VB_PATTERNS[(t & 0x3F) as usize]);
                    match pattype {
                        0 => {
                            let a = g.get_byte() as u8;
                            let b = g.get_byte() as u8;
                            for y in 0..4 {
                                for x in 0..4 {
                                    let d = cur + x + y * width;
                                    if d >= 0 && d < frame_len {
                                        frame[d as usize] = if pattern & 1 != 0 { b } else { a };
                                    }
                                    pattern >>= 1;
                                }
                            }
                        }
                        1 | 2 => {
                            if pattype == 1 {
                                // `pattern = ~pattern;` then fall through to 2.
                                // Only the low 16 bits are ever inspected.
                                pattern = !pattern;
                            }
                            let a = g.get_byte() as u8;
                            for y in 0..4 {
                                for x in 0..4 {
                                    let p = prev + x + y * width;
                                    let d = cur + x + y * width;
                                    let val = if pattern & 1 != 0 && p >= 0 && p < total {
                                        prev_frame[p as usize]
                                    } else {
                                        a
                                    };
                                    if d >= 0 && d < frame_len {
                                        frame[d as usize] = val;
                                    }
                                    pattern >>= 1;
                                }
                            }
                        }
                        _ => {
                            // pattype 3: invalid opcode
                            return AVERROR_INVALIDDATA;
                        }
                    }
                }
            }
            blocktypes <<= 2;
            cur += 4;
            prev += 4;
            blk2 += 1;
            if blk2 == i64::from(self.width >> 2) {
                blk2 = 0;
                cur += width * 3;
                prev += width * 3;
            }
        }
        0
    }

    /// `decode_frame`.
    fn decode_frame(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut stream = ByteStream::new(data);
        let flags = stream.get_le16();
        let mut offset: i32 = 0;
        if flags & VB_HAS_GMC != 0 {
            let i = i32::from(stream.get_le16() as u16 as i16);
            let j = i32::from(stream.get_le16() as u16 as i16);
            if j.abs() > self.height {
                return Err(AVERROR_INVALIDDATA);
            }
            offset = i.wrapping_add(j.wrapping_mul(self.width));
        }
        if flags & VB_HAS_VIDEO != 0 {
            let size = stream.get_le32();
            if u64::from(size) > stream.bytes_left() as u64 + 4 || size < 4 {
                return Err(-1);
            }
            // Upstream ignores the return value of vb_decode_framedata.
            let _ = self.decode_framedata(&stream, i64::from(offset));
            stream.skip((size - 4) as usize);
        }
        if flags & VB_HAS_PALETTE != 0 {
            let size = stream.get_le32();
            self.decode_palette(&mut stream, size);
        }

        let mut out = vec![0u8; self.frame.len()];
        let stride = self.width.max(0) as usize;
        for i in 0..self.height.max(0) as usize {
            let start = i * stride;
            if start + stride <= self.frame.len() {
                out[start..start + stride].copy_from_slice(&self.frame[start..start + stride]);
            }
        }

        let mut palette = [0u8; 1024];
        for (i, v) in self.pal.iter().enumerate() {
            palette[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = self.width;
        frame.height = self.height;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.buf[1] = Some(AVBuffer::from_bytes(&palette));
        frame.linesize[0] = self.width;
        frame.linesize[1] = 1024;

        std::mem::swap(&mut self.frame, &mut self.prev_frame);
        Ok(frame)
    }
}

impl Decoder for VbDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // vb.c decode_init: no extradata is used, only dimensions.
        if par.width < 0 || par.height < 0 {
            // C: av_mallocz(negative) fails with ENOMEM; the safe layer
            // reports invalid data instead of attempting a huge allocation.
            return Err(AVERROR_INVALIDDATA);
        }
        let size = (par.width as usize)
            .checked_mul(par.height as usize)
            .ok_or(AVERROR_INVALIDDATA)?;
        self.width = par.width;
        self.height = par.height;
        self.frame = vec![0u8; size];
        self.prev_frame = vec![0u8; size];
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
        // avcodec_flush_buffers does not free the VB context's frame buffers
        // or palette; only queued output is dropped.
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VB
    }

    fn name(&self) -> &'static str {
        "vb"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_par::AVCodecParameters;

    fn decoder(w: i32, h: i32) -> VbDecoder {
        let mut d = VbDecoder::new();
        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_VB);
        par.width = w;
        par.height = h;
        d.open(&par).unwrap();
        d
    }

    fn decode(d: &mut VbDecoder, pkt: &[u8]) -> Result<AVFrame, i32> {
        d.send_packet(Some(&AVPacket::new(pkt)))?;
        d.receive_frame()
    }

    #[test]
    fn short_packet_is_invalid() {
        let mut d = decoder(4, 4);
        assert_eq!(decode(&mut d, &[0x08]).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn frame_size_too_small_returns_minus_one() {
        let mut d = decoder(4, 4);
        // flags = VB_HAS_VIDEO, size = 3 (< 4)
        let pkt = [0x08, 0x00, 0x03, 0x00, 0x00, 0x00];
        assert_eq!(decode(&mut d, &pkt).unwrap_err(), -1);
    }

    #[test]
    fn frame_size_beyond_packet_returns_minus_one() {
        let mut d = decoder(4, 4);
        // flags = VB_HAS_VIDEO, size = 100 but only 2 payload bytes follow
        let pkt = [0x08, 0x00, 0x64, 0x00, 0x00, 0x00, 0x80, 0x11];
        assert_eq!(decode(&mut d, &pkt).unwrap_err(), -1);
    }

    #[test]
    fn gmc_out_of_range_is_invalid() {
        let mut d = decoder(4, 4);
        // flags = VB_HAS_GMC, i = 0, j = 5 > height
        let pkt = [0x01, 0x00, 0x00, 0x00, 0x05, 0x00];
        assert_eq!(decode(&mut d, &pkt).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn fill_block() {
        let mut d = decoder(4, 4);
        // flags = VB_HAS_VIDEO, size = 6, blocktype 0x80 (fill), value 0x42
        let pkt = [0x08, 0x00, 0x06, 0x00, 0x00, 0x00, 0x80, 0x42];
        let f = decode(&mut d, &pkt).unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8);
        assert_eq!(f.plane(0), &[0x42u8; 16]);
        assert_eq!(f.plane(1), &[0u8; 1024]);
    }

    #[test]
    fn raw_block_and_skip_and_persistence() {
        let mut d = decoder(4, 4);
        // frame 0: raw block (0x40, t=0) with 16 bytes 1..=16
        let mut pkt = vec![0x08, 0x00, 0x14, 0x00, 0x00, 0x00, 0x40, 0x00];
        pkt.extend(1..=16u8);
        let f0 = decode(&mut d, &pkt).unwrap();
        assert_eq!(f0.plane(0), &(1..=16u8).collect::<Vec<_>>());

        // frame 1: skip block (0x00) copies the previous frame
        let pkt = [0x08, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00];
        let f1 = decode(&mut d, &pkt).unwrap();
        assert_eq!(f1.plane(0), &(1..=16u8).collect::<Vec<_>>());

        // frame 2: truncated framedata is ignored (upstream drops the error);
        // the frame stays a copy of the previous one.
        let pkt = [0x08, 0x00, 0x04, 0x00, 0x00, 0x00];
        let f2 = decode(&mut d, &pkt).unwrap();
        assert_eq!(f2.plane(0), &(1..=16u8).collect::<Vec<_>>());
    }

    #[test]
    fn motion_block_copies_shifted_previous_frame() {
        let mut d = decoder(8, 8);
        // frame 0: four fill blocks (2x2 blocks) with values 1..=4
        // (blocktypes byte 0xAA = fill, fill, fill, fill).
        let pkt = [
            0x08, 0x00, 0x09, 0x00, 0x00, 0x00, 0xAA, 0x01, 0x02, 0x03, 0x04,
        ];
        let f0 = decode(&mut d, &pkt).unwrap();
        let mut expect0 = [0u8; 64];
        for (i, e) in expect0.iter_mut().enumerate() {
            let block = (i / 4 % 2) + 2 * (i / 32);
            *e = (block + 1) as u8;
        }
        assert_eq!(f0.plane(0), &expect0);

        // frame 1: block 0 is motion-compensated with t = 0x11
        // (x = 1, y = 1); blocks 1..3 are skipped (copied as-is).
        let pkt = [0x08, 0x00, 0x06, 0x00, 0x00, 0x00, 0x40, 0x11];
        let f1 = decode(&mut d, &pkt).unwrap();
        let mut expect1 = expect0;
        for y in 0..4 {
            let src = 9 + y * 8;
            expect1[y * 8..y * 8 + 4].copy_from_slice(&expect0[src..src + 4]);
        }
        // Hard-coded cross-check of the first rows: prev[9..13] = 1,1,1,2.
        assert_eq!(&expect1[0..8], &[1, 1, 1, 2, 2, 2, 2, 2]);
        assert_eq!(&expect1[32..40], &[3, 3, 3, 3, 4, 4, 4, 4]);
        assert_eq!(f1.plane(0), &expect1);
    }

    #[test]
    fn pattern_fill_modes() {
        // pattern type 0: a/b by pattern 0x0660 (first VB pattern).
        let mut d = decoder(4, 4);
        let pkt = [0x08, 0x00, 0x07, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x11, 0x22];
        let f = decode(&mut d, &pkt).unwrap();
        let mut expect = [0u8; 16];
        let mut pat = 0x0660u32;
        for e in &mut expect {
            *e = if pat & 1 != 0 { 0x22 } else { 0x11 };
            pat >>= 1;
        }
        assert_eq!(f.plane(0), &expect);

        // pattern type 1 on a previous frame: set bits copy prev, others = a.
        let mut pkt = vec![0x08, 0x00, 0x14, 0x00, 0x00, 0x00, 0x40, 0x00];
        pkt.extend(0x77u8..0x77 + 16);
        let p0 = decode(&mut d, &pkt).unwrap();
        let prev = p0.plane(0).to_vec();
        // t = 0x40 -> pattype 1, pattern index 0 (0x0660 -> inverted).
        let pkt = [0x08, 0x00, 0x06, 0x00, 0x00, 0x00, 0xC0, 0x40, 0x33];
        let f = decode(&mut d, &pkt).unwrap();
        let mut pat = !0x0660u32;
        for i in 0..16 {
            let want = if pat & 1 != 0 { prev[i] } else { 0x33 };
            assert_eq!(f.plane(0)[i], want, "index {i}");
            pat >>= 1;
        }
    }

    #[test]
    fn pattern_type_3_errors_but_is_swallowed_by_decode_frame() {
        let mut d = decoder(4, 4);
        // vb_decode_framedata reports AVERROR_INVALIDDATA for pattype 3 ...
        let body = [0xC0u8, 0xC0];
        assert_eq!(
            d.decode_framedata(&ByteStream::new(&body), 0),
            AVERROR_INVALIDDATA
        );
        // ... but decode_frame ignores the return value and still outputs.
        let pkt = [0x08, 0x00, 0x06, 0x00, 0x00, 0x00, 0xC0, 0xC0];
        let f = decode(&mut d, &pkt).unwrap();
        assert_eq!(f.plane(0), &[0u8; 16]);
    }

    #[test]
    fn palette_update_and_persistence() {
        let mut d = decoder(4, 4);
        // flags = VB_HAS_PALETTE, size = 8: start = 1, count byte 3 (=2 entries),
        // then two BE24 colors.
        let pkt = [
            0x10, 0x00, 0x08, 0x00, 0x00, 0x00, 0x01, 0x03, 0x12, 0x34, 0x56, 0xAB, 0xCD, 0xEF,
        ];
        let f = decode(&mut d, &pkt).unwrap();
        let pal = f.plane(1);
        assert_eq!(&pal[4..8], &[0x56, 0x34, 0x12, 0xFF]);
        assert_eq!(&pal[8..12], &[0xEF, 0xCD, 0xAB, 0xFF]);
        assert_eq!(&pal[0..4], &[0, 0, 0, 0]);

        // A second packet without palette keeps the old palette.
        let pkt = [0x08, 0x00, 0x05, 0x00, 0x00, 0x00, 0x80, 0x00];
        let f = decode(&mut d, &pkt).unwrap();
        assert_eq!(&f.plane(1)[4..8], &[0x56, 0x34, 0x12, 0xFF]);
    }

    #[test]
    fn palette_beyond_entry_256_is_ignored() {
        let mut d = decoder(4, 4);
        // start = 255, size = (2 - 1) = 1 -> 255 + 1 = 256 > 255: ignored.
        let pkt = [0x10, 0x00, 0x06, 0x00, 0x00, 0x00, 0xFF, 0x02, 0x01, 0x02];
        let f = decode(&mut d, &pkt).unwrap();
        assert_eq!(f.plane(1), &[0u8; 1024]);
    }

    #[test]
    fn truncation_never_panics() {
        let mut d = decoder(8, 8);
        let mut full = vec![0x08, 0x00, 0x00, 0x00, 0x00, 0x00];
        // A mix of every block type.
        let body: [u8; 20] = [
            0x00, 0x40, 0x00, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 0xC0,
        ];
        full[2] = (4 + body.len()) as u8;
        full.extend_from_slice(&body);
        for cut in 0..full.len() {
            let mut d2 = decoder(8, 8);
            let _ = d2.send_packet(Some(&AVPacket::new(&full[..cut])));
        }
        // random-ish byte soup
        let mut d3 = decoder(16, 16);
        for seed in 0..100u32 {
            let data: Vec<u8> = (0..64u32)
                .map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed) >> 13) as u8)
                .collect();
            let _ = d3.send_packet(Some(&AVPacket::new(&data)));
        }
    }
}
