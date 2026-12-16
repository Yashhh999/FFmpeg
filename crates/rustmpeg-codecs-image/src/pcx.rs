//! PCX decoder and encoder — ports of `libavcodec/pcx.c` and
//! `libavcodec/pcxenc.c`.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCX;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder, Encoder};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket, AVRational, av_reduce,
};
use std::collections::VecDeque;

fn rle_decode(data: &[u8], pos: &mut usize, dst: &mut [u8], compressed: bool) -> Result<(), i32> {
    let bps = dst.len();
    if compressed {
        let mut i = 0usize;
        while i < bps && *pos < data.len() {
            let mut run = 1usize;
            let mut value = data[*pos];
            *pos += 1;
            if value >= 0xC0 && *pos < data.len() {
                run = (value & 0x3F) as usize;
                value = data[*pos];
                *pos += 1;
            }
            while i < bps && run > 0 {
                dst[i] = value;
                i += 1;
                run -= 1;
            }
        }
        for b in &mut dst[i..] {
            *b = 0;
        }
    } else {
        let n = bps.min(data.len() - *pos);
        dst[..n].copy_from_slice(&data[*pos..*pos + n]);
        *pos += n;
        for b in &mut dst[n..] {
            *b = 0;
        }
    }
    Ok(())
}

/// PCX decoder.
#[derive(Debug)]
pub struct PcxDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for PcxDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl PcxDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 128 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data[0] != 0x0A || data[1] > 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        let compressed = data[2] != 0;
        let bpp = data[3] as usize;
        let le16 = |o: usize| u16::from_le_bytes([data[o], data[o + 1]]) as i32;
        let (xmin, ymin, xmax, ymax) = (le16(4), le16(6), le16(8), le16(10));
        if xmax < xmin || ymax < ymin {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = (xmax - xmin + 1) as usize;
        let h = (ymax - ymin + 1) as usize;
        let nplanes = data[65] as usize;
        let bytes_per_line = u16::from_le_bytes([data[66], data[67]]) as usize;
        let bytes_per_scanline = nplanes * bytes_per_line;
        if bytes_per_scanline < (w * bpp * nplanes + 7) / 8
            || (!compressed && bytes_per_scanline > (data.len() - 128) / h.max(1))
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let pix_fmt = match (nplanes << 8) + bpp {
            0x0308 => AV_PIX_FMT_RGB24,
            0x0108 | 0x0104 | 0x0102 | 0x0101 | 0x0401 | 0x0301 | 0x0201 => AV_PIX_FMT_PAL8,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let mut pos = 128usize;
        let bpp_bytes = if pix_fmt == AV_PIX_FMT_RGB24 { 3 } else { 1 };
        let mut plane = vec![0u8; w * h * bpp_bytes];
        let mut scanline = vec![0u8; bytes_per_scanline];
        if nplanes == 3 && bpp == 8 {
            for y in 0..h {
                rle_decode(data, &mut pos, &mut scanline, compressed)?;
                for x in 0..w {
                    plane[y * w * 3 + x * 3] = scanline[x];
                    plane[y * w * 3 + x * 3 + 1] = scanline[x + bytes_per_line];
                    plane[y * w * 3 + x * 3 + 2] = scanline[x + bytes_per_line * 2];
                }
            }
        } else if nplanes == 1 && bpp == 8 {
            if data.len() < 769 {
                return Err(AVERROR_INVALIDDATA);
            }
            let palstart = data.len() - 769;
            for y in 0..h {
                rle_decode(data, &mut pos, &mut scanline, compressed)?;
                plane[y * w..y * w + w].copy_from_slice(&scanline[..w]);
            }
            if pos != palstart {
                pos = palstart;
            }
            if data[pos] != 12 {
                return Err(AVERROR_INVALIDDATA);
            }
            pos += 1;
        } else if nplanes == 1 {
            for y in 0..h {
                rle_decode(data, &mut pos, &mut scanline, compressed)?;
                // unpack bpp-bit pixels MSB-first
                let mut bitpos = 0usize;
                for x in 0..w {
                    let mut v = 0u8;
                    for _ in 0..bpp {
                        let byte = scanline[bitpos / 8];
                        let bit = (byte >> (7 - (bitpos % 8))) & 1;
                        v = (v << 1) | bit;
                        bitpos += 1;
                    }
                    plane[y * w + x] = v;
                }
            }
        } else {
            for y in 0..h {
                rle_decode(data, &mut pos, &mut scanline, compressed)?;
                for x in 0..w {
                    let m = 0x80u8 >> (x & 7);
                    let mut v = 0u8;
                    for i in (0..nplanes).rev() {
                        v <<= 1;
                        v += (scanline[i * bytes_per_line + (x >> 3)] & m != 0) as u8;
                    }
                    plane[y * w + x] = v;
                }
            }
        }
        let mut pal = vec![0u8; 1024];
        if nplanes == 1 && bpp == 8 {
            for i in 0..256 {
                if pos + i * 3 + 2 < data.len() {
                    let v = 0xFF00_0000u32
                        | ((data[pos + i * 3] as u32) << 16)
                        | ((data[pos + i * 3 + 1] as u32) << 8)
                        | data[pos + i * 3 + 2] as u32;
                    pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        } else if bpp * nplanes == 1 {
            pal[0..4].copy_from_slice(&0xFF00_0000u32.to_le_bytes());
            pal[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        } else if bpp < 8 {
            for i in 0..16 {
                let o = 16 + i * 3;
                if o + 2 < data.len() {
                    let v = 0xFF00_0000u32
                        | ((data[o] as u32) << 16)
                        | ((data[o + 1] as u32) << 8)
                        | data[o + 2] as u32;
                    pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = w as i32;
        frame.height = h as i32;
        frame.linesize[0] = (w * bpp_bytes) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        if pix_fmt == AV_PIX_FMT_PAL8 {
            frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        }
        Ok(frame)
    }
}

impl Decoder for PcxDecoder {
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
                let frame = self.decode_frame_inner(pkt.data())?;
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
        AV_CODEC_ID_PCX
    }

    fn name(&self) -> &'static str {
        "pcx"
    }
}

// ---------------------------------------------------------------------------
// Encoder (libavcodec/pcxenc.c)
//
// Accepted pixel formats (upstream CODEC_PIXFMTS): RGB24 (bpp 8, 3 planes),
// RGB8/BGR8/RGB4_BYTE/BGR4_BYTE/GRAY8 (bpp 8, 1 plane, systematic palette),
// PAL8 (bpp 8, 1 plane, frame palette) and MONOBLACK (bpp 1, 1 plane).
//
// The header is the fixed 128-byte PCX header: manufacturer 10, version 5,
// encoding 1, bits per pixel per plane, xmin/ymin 0, xmax/ymax w-1/h-1,
// horizontal/vertical resolution from the sample aspect ratio, the 16-entry
// palette (3 bytes per entry, RGB), reserved byte, plane count and
// bytes-per-line = (src_plane_size + 1) & ~1. Rows are run-length encoded with
// the exact 0xC0 rule (a run is `0xC0 | count` + value, and a literal value
// >= 0xC0 is escaped as a run of one) over each plane of the row. 8-bit
// single-plane output ends with the 0x0C marker and the 256-entry palette.
// ---------------------------------------------------------------------------

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(BUG)`.
const AVERROR_BUG: i32 = rustmpeg_util::AVERROR_BUG;

// pixfmt.h values not mirrored in rustmpeg-util::pixfmt.
const AV_PIX_FMT_BGR8: i32 = 17;
const AV_PIX_FMT_BGR4_BYTE: i32 = 19;
const AV_PIX_FMT_RGB8: i32 = 20;
const AV_PIX_FMT_RGB4_BYTE: i32 = 22;

/// `monoblack_pal[16]` (the remaining entries are zero).
const MONOBLACK_PAL: [u32; 16] = [
    0x00_0000, 0xFF_FFFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// `avpriv_set_systematic_pal2` for the formats pcxenc accepts. The RGBA word
/// is `0xAARRGGBB` in native (little-endian) storage order.
fn set_systematic_pal2(pal: &mut [u32; 256], pix_fmt: i32) -> Result<(), i32> {
    for (i, entry) in pal.iter_mut().enumerate() {
        let i = i as u32;
        let (r, g, b);
        match pix_fmt {
            x if x == AV_PIX_FMT_RGB8 => {
                r = (i >> 5) * 36;
                g = ((i >> 2) & 7) * 36;
                b = (i & 3) * 85;
            }
            x if x == AV_PIX_FMT_BGR8 => {
                b = (i >> 6) * 85;
                g = ((i >> 3) & 7) * 36;
                r = (i & 7) * 36;
            }
            x if x == AV_PIX_FMT_RGB4_BYTE => {
                r = (i >> 3) * 255;
                g = ((i >> 1) & 3) * 85;
                b = (i & 1) * 255;
            }
            x if x == AV_PIX_FMT_BGR4_BYTE => {
                b = (i >> 3) * 255;
                g = ((i >> 1) & 3) * 85;
                r = (i & 1) * 255;
            }
            x if x == AV_PIX_FMT_GRAY8 => {
                r = i;
                g = i;
                b = i;
            }
            _ => return Err(AVERROR_EINVAL),
        }
        // C computes this in 32-bit int (wrapping for the 4-bit palettes).
        *entry = b
            .wrapping_add(g << 8)
            .wrapping_add(r << 16)
            .wrapping_add(0xFF << 24);
    }
    Ok(())
}

/// `put_run`.
fn pcx_put_run(dst: &mut Vec<u8>, value: u8, count: u8) {
    if count != 1 || value >= 0xC0 {
        dst.push(0xC0 | count);
    }
    dst.push(value);
}

/// `pcx_rle_encode`: RLE over each plane of one row (`src` holds
/// `src_plane_size * nplanes` interleaved bytes).
fn pcx_rle_encode(
    dst: &mut Vec<u8>,
    dst_size: usize,
    src: &[u8],
    src_plane_size: usize,
    nplanes: usize,
) -> Result<usize, i32> {
    let start = dst.len();
    let pad = src_plane_size & 1;
    // worst-case upper bound
    if dst_size < 2 * (src_plane_size + pad) * nplanes || src_plane_size == 0 {
        return Err(AVERROR_EINVAL);
    }
    for p in 0..nplanes {
        let mut count = 1usize;
        let mut zero_pad = pad;
        let mut prev = src[p];
        for i in 1..src_plane_size {
            let cur = src[i * nplanes + p];
            if cur == prev && count < 0x3F {
                count += 1;
                continue;
            }
            pcx_put_run(dst, prev, count as u8);
            count = 1;
            prev = cur;
        }
        if zero_pad != 0 && prev == 0 && count < 0x3F {
            count += 1;
            zero_pad = 0;
        }
        pcx_put_run(dst, prev, count as u8);
        if zero_pad != 0 {
            dst.push(0);
        }
    }
    Ok(dst.len() - start)
}

/// PCX encoder (`libavcodec/pcxenc.c`).
pub struct PcxEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    sar: AVRational,
}

impl Default for PcxEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl PcxEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            sar: AVRational::new(0, 1),
        }
    }

    /// `pcx_encode_frame`.
    fn encode_frame(&mut self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        if self.width <= 0 || self.height <= 0 || self.width > 65535 || self.height > 65535 {
            return Err(AVERROR_EINVAL);
        }
        let (bpp, nplanes): (usize, usize);
        let mut pal_buf = [0u32; 256];
        let mut has_pal = false;
        match frame.format {
            x if x == AV_PIX_FMT_RGB24 => {
                bpp = 8;
                nplanes = 3;
            }
            x if x == AV_PIX_FMT_RGB8
                || x == AV_PIX_FMT_BGR8
                || x == AV_PIX_FMT_RGB4_BYTE
                || x == AV_PIX_FMT_BGR4_BYTE
                || x == AV_PIX_FMT_GRAY8 =>
            {
                bpp = 8;
                nplanes = 1;
                set_systematic_pal2(&mut pal_buf, x)?;
                has_pal = true;
            }
            x if x == AV_PIX_FMT_PAL8 => {
                bpp = 8;
                nplanes = 1;
                let p = frame.plane(1);
                if p.len() < 1024 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..256 {
                    pal_buf[i] = u32::from_le_bytes(p[i * 4..i * 4 + 4].try_into().unwrap());
                }
                has_pal = true;
            }
            x if x == AV_PIX_FMT_MONOBLACK => {
                bpp = 1;
                nplanes = 1;
                pal_buf[..16].copy_from_slice(&MONOBLACK_PAL);
                has_pal = true;
            }
            _ => return Err(AVERROR_EINVAL),
        }

        let width = self.width as usize;
        let height = self.height as usize;
        let src_plane_size = (width * bpp + 7) >> 3;
        let line_bytes = (src_plane_size + 1) & !1;
        let max_pkt_size =
            128 + height * 2 * line_bytes * nplanes + if has_pal { 256 * 3 + 1 } else { 0 };

        let mut packet: Vec<u8> = Vec::new();
        packet.push(10); // manufacturer
        packet.push(5); // version
        packet.push(1); // encoding
        packet.push(bpp as u8); // bits per pixel per plane
        packet.extend_from_slice(&0u16.to_le_bytes()); // x min
        packet.extend_from_slice(&0u16.to_le_bytes()); // y min
        packet.extend_from_slice(&((self.width - 1) as u16).to_le_bytes()); // x max
        packet.extend_from_slice(&((self.height - 1) as u16).to_le_bytes()); // y max

        let mut sw = self.sar.num;
        let mut sh = self.sar.den;
        if sw as u32 > 0xFFFF || sh as u32 > 0xFFFF {
            let (n, d, _exact) = av_reduce(sw as i64, sh as i64, 0xFFFF);
            sw = n;
            sh = d;
        }
        packet.extend_from_slice(&(sw as u16).to_le_bytes()); // horizontal DPI
        packet.extend_from_slice(&(sh as u16).to_le_bytes()); // vertical DPI
        for i in 0..16 {
            let v = if has_pal { pal_buf[i] } else { 0 };
            packet.push((v >> 16) as u8);
            packet.push((v >> 8) as u8);
            packet.push(v as u8);
        }
        packet.push(0); // reserved
        packet.push(nplanes as u8);
        packet.extend_from_slice(&(line_bytes as u16).to_le_bytes());
        while packet.len() < 128 {
            packet.push(0);
        }

        let ls = frame.linesize[0];
        if ls <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let plane = frame.plane(0);
        for y in 0..height {
            let start = y.checked_mul(ls as usize).ok_or(AVERROR_INVALIDDATA)?;
            let end = start
                .checked_add(src_plane_size * nplanes)
                .ok_or(AVERROR_INVALIDDATA)?;
            if end > plane.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let dst_size = max_pkt_size.saturating_sub(packet.len());
            pcx_rle_encode(
                &mut packet,
                dst_size,
                &plane[start..end],
                src_plane_size,
                nplanes,
            )?;
        }

        if nplanes == 1 && bpp == 8 {
            if max_pkt_size - packet.len() < 257 {
                return Err(AVERROR_BUG);
            }
            packet.push(12);
            for i in 0..256 {
                let v = pal_buf[i];
                packet.push((v >> 16) as u8);
                packet.push((v >> 8) as u8);
                packet.push(v as u8);
            }
        }
        Ok(packet)
    }
}

impl Encoder for PcxEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.sar = par.sample_aspect_ratio;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = self.encode_frame(f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_PCX
    }

    fn name(&self) -> &'static str {
        "pcx"
    }
}
