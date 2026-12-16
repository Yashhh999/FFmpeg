//! SGI image decoder and encoder — ports of `libavcodec/sgidec.c`
//! (raw + RLE) and `libavcodec/sgienc.c` (RGB, header + optional
//! verbatim/span row tables, 8/16-bit and RGBA paths).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SGI;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const SGI_MAGIC: u16 = 474;
const SGI_HEADER_SIZE: usize = 512;
const SGI_GRAYSCALE: u16 = 1;
const SGI_RGB: u16 = 3;
const SGI_RGBA: u16 = 4;

fn be16(d: &[u8], o: usize) -> u16 {
    u16::from_be_bytes([d[o], d[o + 1]])
}
fn be32(d: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(d[o..o + 4].try_into().unwrap())
}

fn expand_rle_row8(out: &mut [u8], data: &[u8], pos: &mut usize, width: usize) -> Result<usize, i32> {
    let mut written = 0usize;
    while written < width {
        if *pos >= data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let pixel = data[*pos];
        *pos += 1;
        let count = (pixel & 0x7F) as usize;
        if count == 0 {
            break;
        }
        if width - written < count {
            return Err(AVERROR_INVALIDDATA);
        }
        if pixel & 0x80 != 0 {
            for _ in 0..count {
                if *pos >= data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                out[written] = data[*pos];
                *pos += 1;
                written += 1;
            }
        } else {
            if *pos >= data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let v = data[*pos];
            *pos += 1;
            for _ in 0..count {
                out[written] = v;
                written += 1;
            }
        }
    }
    Ok(written)
}

fn expand_rle_row16(out: &mut [u8], data: &[u8], pos: &mut usize, width: usize) -> Result<usize, i32> {
    // out holds BE byte pairs (GBRP16BE layout); stream value bytes are
    // copied verbatim (upstream get_ne16/write-ne16 round-trips on any host).
    let mut written = 0usize;
    while written < width {
        if *pos + 2 > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let hdr = be16(data, *pos);
        *pos += 2;
        let count = (hdr & 0x7F) as usize;
        if count == 0 {
            break;
        }
        if width - written < count {
            return Err(AVERROR_INVALIDDATA);
        }
        if hdr & 0x80 != 0 {
            for _ in 0..count {
                if *pos + 2 > data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                out[written * 2] = data[*pos];
                out[written * 2 + 1] = data[*pos + 1];
                *pos += 2;
                written += 1;
            }
        } else {
            if *pos + 2 > data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let b0 = data[*pos];
            let b1 = data[*pos + 1];
            *pos += 2;
            for _ in 0..count {
                out[written * 2] = b0;
                out[written * 2 + 1] = b1;
                written += 1;
            }
        }
    }
    Ok(written)
}

/// SGI decoder.
#[derive(Debug)]
pub struct SgiDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for SgiDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl SgiDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < SGI_HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        if be16(data, 0) != SGI_MAGIC {
            return Err(AVERROR_INVALIDDATA);
        }
        let rle = data[2] as usize;
        let bpc = data[3] as usize;
        let dimension = be16(data, 4);
        let width = be16(data, 6) as usize;
        let height = be16(data, 8) as usize;
        let ncomp = be16(data, 10);
        if bpc != 1 && bpc != 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if dimension != 2 && dimension != 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        let pix_fmt = match (ncomp, bpc) {
            (SGI_GRAYSCALE, 1) => AV_PIX_FMT_GRAY8,
            (SGI_GRAYSCALE, 2) => 29, // GRAY16BE
            (SGI_RGB, 1) => AV_PIX_FMT_GBRP,
            (SGI_RGB, 2) => 76, // GBRP16BE
            (SGI_RGBA, 1) => AV_PIX_FMT_GBRAP,
            (SGI_RGBA, 2) => 112, // GBRAP16BE
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let nplanes = match ncomp {
            SGI_GRAYSCALE => 1,
            _ => ncomp as usize,
        };
        let mut planes: Vec<Vec<u8>> = vec![vec![0u8; width * height * bpc]; nplanes];
        // stream channel z -> output plane index (GBRA map)
        let chan_map: [usize; 4] = match ncomp {
            SGI_GRAYSCALE => [0, 0, 0, 0],
            SGI_RGB => [2, 0, 1, 0],
            _ => [2, 0, 1, 3],
        };

        if rle != 0 {
            let table_entries = height * nplanes;
            if table_entries * 8 > data.len() - SGI_HEADER_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            for z in 0..nplanes {
                let dst_plane = chan_map[z];
                let mut row = height;
                while row > 0 {
                    row -= 1;
                    // upstream consumes table entries sequentially
                    // (bottom row first): entry k -> output row height-1-k
                    let off_idx = z * height + (height - 1 - row);
                    let start = be32(data, SGI_HEADER_SIZE + off_idx * 4) as usize;
                    let mut pos = start;
                    let row_off = row * width * bpc;
                    let written = if bpc == 1 {
                        expand_rle_row8(&mut planes[dst_plane][row_off..row_off + width], data, &mut pos, width)?
                    } else {
                        expand_rle_row16(&mut planes[dst_plane][row_off..row_off + width * 2], data, &mut pos, width)?
                    };
                    if written != width {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
        } else {
            let rowsize = width * bpc;
            if rowsize * height * nplanes > data.len() - SGI_HEADER_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut pos = SGI_HEADER_SIZE;
            for z in 0..nplanes {
                let dst_plane = chan_map[z];
                for row in (0..height).rev() {
                    let o = row * rowsize;
                    planes[dst_plane][o..o + rowsize].copy_from_slice(&data[pos..pos + rowsize]);
                    pos += rowsize;
                }
            }
        }

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = width as i32;
        frame.height = height as i32;
        for p in 0..nplanes {
            frame.linesize[p] = (width * bpc) as i32;
            frame.buf[p] = Some(AVBuffer::from_bytes(&planes[p]));
        }
        Ok(frame)
    }
}

impl Decoder for SgiDecoder {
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
        AV_CODEC_ID_SGI
    }

    fn name(&self) -> &'static str {
        "sgi"
    }
}

// ===========================================================================
// Encoder — port of libavcodec/sgienc.c
//
// The encoder consumes packed RGB-family frames (RGB24/RGBA/GRAY8 and the
// 16-bit LE/BE variants) and writes planar channel data bottom-up, with
// optional RLE row tables. 16-bit samples are always emitted big-endian
// (upstream byte-swaps on little-endian hosts for the LE input formats).
// ===========================================================================

const SGI_SINGLE_CHAN: u16 = 2;
const SGI_MULTI_CHAN: u16 = 3;

// pixfmt.h values not (yet) mirrored in rustmpeg-util::pixfmt.
const AV_PIX_FMT_RGBA64LE: i32 = 105;

/// `ff_rle_count_pixels` (libavcodec/rle.c).
fn ff_rle_count_pixels(start: &[u8], len: usize, bpp: usize, same: bool) -> usize {
    let mut count = 1usize;
    let max = 127.min(len);
    let mut pos = bpp;
    while count < max {
        // C: if (same != !memcmp(pos - bpp, pos, bpp)) -- !memcmp is
        // 1 when the pixels are equal.
        let eq = start[pos - bpp..pos] == start[pos..pos + bpp];
        if same != eq {
            if !same {
                // bpp == 1: 0 1 1 0 is more efficiently encoded as one raw block
                if bpp == 1 && count + 1 < max && start[pos] != start[pos + 1] {
                    pos += bpp;
                    count += 1;
                    continue;
                }
                // let RLE take all identical pixels
                count -= 1;
            }
            break;
        }
        pos += bpp;
        count += 1;
    }
    count
}

/// `sgi_rle_encode`: emit verbatim (`count | 0x80`) / span (`count`, value)
/// rows and return the number of bytes written.
fn sgi_rle_encode(out: &mut Vec<u8>, src: &[u8], w: usize, bpp: usize) -> usize {
    // bytestream2_put is put_byte or put_be16 depending on bpp, and it is
    // used for both the count and the value fields.
    let put_count = |out: &mut Vec<u8>, v: usize| {
        if bpp == 1 {
            out.push(v as u8);
        } else {
            put_be16(out, v as u16);
        }
    };
    let start = out.len();
    let mut x = 0usize;
    while x < w {
        let mut count = ff_rle_count_pixels(&src[x * bpp..], w - x, bpp, true);
        if count > 1 {
            put_count(out, count);
            out.extend_from_slice(&src[x * bpp..x * bpp + bpp]);
        } else {
            count = ff_rle_count_pixels(&src[x * bpp..], w - x, bpp, false);
            put_count(out, count + 0x80);
            out.extend_from_slice(&src[x * bpp..(x + count) * bpp]);
        }
        x += count;
    }
    out.len() - start
}

fn put_be16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_be_bytes());
}
fn put_be32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_be_bytes());
}

/// SGI encoder (`libavcodec/sgienc.c`), `rle` option defaults to 1.
#[derive(Debug)]
pub struct SgiEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    format: i32,
    /// `rle` AVOption: 1 = RLE rows (default), 0 = verbatim.
    pub rle: bool,
}

impl Default for SgiEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            format: -1,
            rle: true,
        }
    }
}

impl SgiEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Encoder with the `rle` AVOption set explicitly (`-rle 0|1`; the
    /// generic `-compression` CLI option does not reach it).
    #[must_use]
    pub fn with_rle(rle: bool) -> Self {
        Self {
            rle,
            ..Self::default()
        }
    }

    fn row<'a>(frame: &'a AVFrame, y: usize, need: usize) -> Result<&'a [u8], i32> {
        let ls = frame.linesize[0];
        if ls <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let start = y.checked_mul(ls as usize).ok_or(AVERROR_INVALIDDATA)?;
        let plane = frame.plane(0);
        if start.checked_add(need).map_or(true, |end| end > plane.len()) {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(&plane[start..start + need])
    }

    /// One sample of a packed row (`index` is a byte index for 8 bpc and a
    /// 16-bit sample index for 16 bpc).
    fn sample(row: &[u8], index: usize, bpc: usize, le: bool) -> u16 {
        if bpc == 1 {
            u16::from(row[index])
        } else {
            let b = [row[2 * index], row[2 * index + 1]];
            if le {
                u16::from_le_bytes(b)
            } else {
                u16::from_be_bytes(b)
            }
        }
    }

    /// `encode_frame`: the packet payload.
    fn encode_frame(&self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        let (depth, dimension, bpc): (usize, u16, usize) = match self.format {
            x if x == AV_PIX_FMT_GRAY8 => (1, SGI_SINGLE_CHAN, 1),
            x if x == AV_PIX_FMT_RGB24 => (3, SGI_MULTI_CHAN, 1),
            x if x == AV_PIX_FMT_RGBA => (4, SGI_MULTI_CHAN, 1),
            x if x == AV_PIX_FMT_GRAY16LE || x == AV_PIX_FMT_GRAY16BE => (1, SGI_SINGLE_CHAN, 2),
            x if x == AV_PIX_FMT_RGB48LE || x == AV_PIX_FMT_RGB48BE => (3, SGI_MULTI_CHAN, 2),
            x if x == AV_PIX_FMT_RGBA64LE || x == AV_PIX_FMT_RGBA64BE => (4, SGI_MULTI_CHAN, 2),
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let le = matches!(
            self.format,
            x if x == AV_PIX_FMT_GRAY16LE || x == AV_PIX_FMT_RGB48LE || x == AV_PIX_FMT_RGBA64LE
        );
        let pixmax: u32 = if bpc == 2 { 0xFFFF } else { 0xFF };
        let row_bytes = width * depth * bpc;

        let mut out: Vec<u8> = Vec::new();
        // header
        put_be16(&mut out, SGI_MAGIC);
        out.push(self.rle as u8); // RLE 1 - VERBATIM 0
        out.push(bpc as u8);
        put_be16(&mut out, dimension);
        put_be16(&mut out, width as u16);
        put_be16(&mut out, height as u16);
        put_be16(&mut out, depth as u16);
        put_be32(&mut out, 0); // pixmin
        put_be32(&mut out, pixmax);
        put_be32(&mut out, 0); // dummy
        out.extend_from_slice(&[0u8; 80]); // name
        put_be32(&mut out, 0); // colormap
        out.extend_from_slice(&[0u8; 404]); // rest of the 512 byte header

        if self.rle {
            let tablesize = depth * height * 4;
            let mut off_tab = vec![0u8; tablesize];
            let mut len_tab = vec![0u8; tablesize];
            let mut data: Vec<u8> = Vec::new();
            let mut encode_buf = vec![0u8; width * bpc];

            for z in 0..depth {
                for y in 0..height {
                    let r = Self::row(frame, height - 1 - y, row_bytes)?;
                    for k in 0..width {
                        let idx = depth * k + z;
                        let v = Self::sample(r, idx, bpc, le);
                        if bpc == 1 {
                            encode_buf[k] = v as u8;
                        } else {
                            encode_buf[2 * k..2 * k + 2].copy_from_slice(&v.to_be_bytes());
                        }
                    }
                    // taboff_pcb writes at the packet start (absolute offset)
                    let off = SGI_HEADER_SIZE + 2 * tablesize + data.len();
                    off_tab[(z * height + y) * 4..(z * height + y) * 4 + 4]
                        .copy_from_slice(&(off as u32).to_be_bytes());
                    let len = sgi_rle_encode(&mut data, &encode_buf, width, bpc);
                    len_tab[(z * height + y) * 4..(z * height + y) * 4 + 4]
                        .copy_from_slice(&(len as u32).to_be_bytes());
                }
            }
            out.extend_from_slice(&off_tab);
            out.extend_from_slice(&len_tab);
            out.extend_from_slice(&data);
        } else {
            for z in 0..depth {
                for y in 0..height {
                    let r = Self::row(frame, height - 1 - y, row_bytes)?;
                    for k in 0..width {
                        let idx = depth * k + z;
                        let v = Self::sample(r, idx, bpc, le);
                        if bpc == 1 {
                            out.push(v as u8);
                        } else {
                            put_be16(&mut out, v);
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

impl Encoder for SgiEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 || par.width > 65535 || par.height > 65535 {
            return Err(AVERROR_INVALIDDATA);
        }
        let supported = [
            AV_PIX_FMT_GRAY8,
            AV_PIX_FMT_RGB24,
            AV_PIX_FMT_RGBA,
            AV_PIX_FMT_GRAY16LE,
            AV_PIX_FMT_GRAY16BE,
            AV_PIX_FMT_RGB48LE,
            AV_PIX_FMT_RGB48BE,
            AV_PIX_FMT_RGBA64BE,
            AV_PIX_FMT_RGBA64LE,
        ];
        if !supported.contains(&par.format) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.format = par.format;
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
                // encode.c: the codec descriptor is AV_CODEC_PROP_INTRA_ONLY,
                // so the generic encode layer marks every packet as a keyframe.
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
        AV_CODEC_ID_SGI
    }

    fn name(&self) -> &'static str {
        "sgi"
    }
}
