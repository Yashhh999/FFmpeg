//! MidiVid VQ decoder - literal port of `libavcodec/midivid.c` (release/9.1).
//!
//! Packet layout: 8 ignored bytes, LE32 `uncompressed` flag. A zero flag
//! means the rest is an LZSS stream (16-bit little-endian op word, 16
//! operations per word: literal byte or match `offset`/`length`), inflated
//! into a buffer of `16 * (packet_size - 12)` bytes. The result is a
//! MidiVid-VQ frame: LE16 vector count, LE16 intra flag, a table of 12-byte
//! vectors, an optional 9th index bit plane when there are more than 256
//! vectors, and one index per 2x2 block written bottom-up into a persistent
//! YUV444P frame (`ff_reget_buffer` semantics: inter frames build on the
//! previous output).
//!
//! Inter frames carry an LSB-first skip mask of `(align32(width)/4) *
//! (height/4) / 8` bytes; skipped blocks keep the previous pixels.
//!
//! Documented divergence: an LZSS match with `offset == 0` advances the
//! output without copying, leaving C's uninitialised heap bytes; this port
//! (which zero-initialises the buffer) leaves zeros. The output cap is the
//! size requested by this packet (C reuses a possibly larger buffer from
//! `av_fast_padded_malloc`); valid streams never reach either bound.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MVDV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

fn align32(v: usize) -> usize {
    (v + 31) & !31
}

/// Persistent YUV444P frame (`s->frame` in C).
struct Frame444 {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    ls: usize,
}

impl Frame444 {
    fn new(width: usize, height: usize) -> Self {
        let ls = align32(width);
        Self {
            y: vec![0u8; ls * height],
            u: vec![0u8; ls * height],
            v: vec![0u8; ls * height],
            ls,
        }
    }

    fn to_avframe(&self, width: i32, height: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.width = width;
        f.height = height;
        f.format = AV_PIX_FMT_YUV444P;
        f.linesize[0] = self.ls as i32;
        f.linesize[1] = self.ls as i32;
        f.linesize[2] = self.ls as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&self.y));
        f.buf[1] = Some(AVBuffer::from_bytes(&self.u));
        f.buf[2] = Some(AVBuffer::from_bytes(&self.v));
        f
    }
}

fn le16(b: &[u8], o: usize) -> u32 {
    u32::from(b.get(o).copied().unwrap_or(0)) | (u32::from(b.get(o + 1).copied().unwrap_or(0)) << 8)
}

fn le32(b: &[u8], o: usize) -> u32 {
    le16(b, o) | (le16(b, o + 2) << 16)
}

/// `lzss_uncompress`: bounded output of `size` bytes.
fn lzss_uncompress(src: &[u8], size: usize) -> Result<Vec<u8>, i32> {
    let mut dst = vec![0u8; size];
    let mut pos = 0usize;
    let mut i = 0usize;
    while src.len().saturating_sub(i) >= 3 {
        let mut op = le16(src, i);
        i += 2;
        for _ in 0..16 {
            if op & 1 != 0 {
                let s0 = u32::from(src.get(i).copied().unwrap_or(0));
                let s1 = u32::from(src.get(i + 1).copied().unwrap_or(0));
                i = i.saturating_add(2);
                let offset = ((s0 & 0xF0) << 4) | s1;
                let length = ((s0 & 0x0F) + 3) as usize;
                let offset = offset as usize;
                if pos + length > size || pos < offset {
                    return Err(AVERROR_INVALIDDATA);
                }
                if offset > 0 {
                    for j in 0..length {
                        dst[pos + j] = dst[pos + j - offset];
                    }
                }
                pos += length;
            } else {
                if pos >= size {
                    return Err(AVERROR_INVALIDDATA);
                }
                dst[pos] = src.get(i).copied().unwrap_or(0);
                i = i.saturating_add(1);
                pos += 1;
            }
            op >>= 1;
        }
    }
    dst.truncate(pos);
    Ok(dst)
}

/// MidiVid VQ decoder (`ff_mvdv_decoder`).
pub struct MidiVidDecoder {
    width: i32,
    height: i32,
    skip: Vec<u8>,
    frame: Option<Frame444>,
    opened: bool,
    flushed: bool,
    queue: VecDeque<AVFrame>,
}

impl Default for MidiVidDecoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            skip: Vec::new(),
            frame: None,
            opened: false,
            flushed: false,
            queue: VecDeque::new(),
        }
    }
}

impl MidiVidDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `decode_mvdv`: returns the intra flag.
    fn decode_mvdv(&mut self, data: &[u8]) -> Result<bool, i32> {
        let width = self.width.max(0) as usize;
        let height = self.height.max(0) as usize;
        let mut pos = 0usize;

        let nb_vectors = le16(data, pos) as usize;
        pos += 2;
        let intra = le16(data, pos) != 0;
        pos += 2;

        let nb_blocks: usize;
        if intra {
            nb_blocks = (width / 2) * (height / 2);
        } else {
            nb_blocks = le32(data, pos) as usize;
            pos += 4;
            let skip_linesize = width >> 1;
            let mask_size = ((width + 31) / 32 * 32 >> 2) * (height >> 2) >> 3;
            if data.len().saturating_sub(pos) < mask_size {
                return Err(AVERROR_INVALIDDATA);
            }
            let mask_start = pos;
            let mut mask = GetBitContext::init_get_bits(&data[mask_start..mask_start + mask_size]);
            pos += mask_size;
            for y in 0..height >> 2 {
                for x in 0..width >> 2 {
                    let flag = u8::from(self.skip_get_bits1_le(&mut mask) == 0);
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let o = (y * 2 + dy) * skip_linesize + x * 2 + dx;
                            if let Some(s) = self.skip.get_mut(o) {
                                *s = flag;
                            }
                        }
                    }
                }
                mask.skip_bits_long(((width + 31) / 32 * 32 - width) as i32 >> 2);
            }
        }

        let vec_start = pos;
        if data.len().saturating_sub(pos) < nb_vectors * 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        pos += nb_vectors * 12;

        let mut idx9: &[u8] = &[];
        let mut idx9_pos = 0usize;
        if nb_vectors > 256 {
            let sz = (nb_blocks + 7 * usize::from(!intra)) / 8;
            if data.len().saturating_sub(pos) < sz {
                return Err(AVERROR_INVALIDDATA);
            }
            idx9 = &data[pos..pos + sz];
            pos += sz;
        }

        let frame = self.frame.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        let ls = frame.ls;
        let vecs = &data[vec_start..vec_start + nb_vectors * 12];
        let mut data_pos = pos;
        let mut skip_pos = 0usize;
        let mut idx9bits = 0i32;
        let mut idx9val = 0u8;

        let mut y = height as i32 - 2;
        while y >= 0 {
            let mut x = 0usize;
            while x < width {
                if !intra {
                    let s = self.skip.get(skip_pos).copied().unwrap_or(0);
                    skip_pos += 1;
                    if s != 0 {
                        x += 2;
                        continue;
                    }
                }
                if data_pos >= data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let idx: usize = if nb_vectors <= 256 {
                    let b = data[data_pos];
                    data_pos += 1;
                    usize::from(b)
                } else {
                    if idx9bits == 0 {
                        idx9val = idx9.get(idx9_pos).copied().unwrap_or(0);
                        idx9_pos += 1;
                        idx9bits = 8;
                    }
                    idx9bits -= 1;
                    let b = data.get(data_pos).copied().unwrap_or(0);
                    data_pos += 1;
                    usize::from(b) | (usize::from((idx9val >> (7 - idx9bits)) & 1) << 8)
                };
                if idx >= nb_vectors {
                    return Err(AVERROR_INVALIDDATA);
                }
                let v = &vecs[idx * 12..idx * 12 + 12];
                let yu = (y as usize) * ls;
                let yd = (y as usize + 1) * ls;
                let xw = x;
                if let Some(p) = frame.y.get_mut(yd + xw) {
                    *p = v[0];
                }
                if let Some(p) = frame.y.get_mut(yd + xw + 1) {
                    *p = v[3];
                }
                if let Some(p) = frame.y.get_mut(yu + xw) {
                    *p = v[6];
                }
                if let Some(p) = frame.y.get_mut(yu + xw + 1) {
                    *p = v[9];
                }
                if let Some(p) = frame.u.get_mut(yd + xw) {
                    *p = v[1];
                }
                if let Some(p) = frame.u.get_mut(yd + xw + 1) {
                    *p = v[4];
                }
                if let Some(p) = frame.u.get_mut(yu + xw) {
                    *p = v[7];
                }
                if let Some(p) = frame.u.get_mut(yu + xw + 1) {
                    *p = v[10];
                }
                if let Some(p) = frame.v.get_mut(yd + xw) {
                    *p = v[2];
                }
                if let Some(p) = frame.v.get_mut(yd + xw + 1) {
                    *p = v[5];
                }
                if let Some(p) = frame.v.get_mut(yu + xw) {
                    *p = v[8];
                }
                if let Some(p) = frame.v.get_mut(yu + xw + 1) {
                    *p = v[11];
                }
                x += 2;
            }
            y -= 2;
        }

        Ok(intra)
    }

    /// `get_bits1` on a `BITSTREAM_READER_LE` GetBitContext.
    fn skip_get_bits1_le(&self, gb: &mut GetBitContext) -> u32 {
        gb.get_bits_le(1)
    }

    fn decode_packet(&mut self, pkt: &[u8]) -> Result<AVFrame, i32> {
        if pkt.len() <= 13 {
            return Err(AVERROR_INVALIDDATA);
        }
        let uncompressed = le32(pkt, 8);
        let data: Vec<u8> = if uncompressed == 0 {
            let cap = 16usize.saturating_mul(pkt.len() - 12);
            lzss_uncompress(&pkt[12..], cap)?
        } else {
            pkt[12..].to_vec()
        };

        let width = self.width;
        let height = self.height;
        if self.frame.is_none() {
            self.frame = Some(Frame444::new(width.max(0) as usize, height.max(0) as usize));
        }
        self.decode_mvdv(&data)?;
        let frame = self.frame.as_ref().ok_or(AVERROR_INVALIDDATA)?;
        Ok(frame.to_avframe(width, height))
    }
}

/// `av_image_check_size`: positive dimensions and
/// `(w + 128) * (h + 128) < INT_MAX / 8`.
fn image_check_size(w: i32, h: i32) -> bool {
    let (w, h) = (i64::from(w), i64::from(h));
    w > 0 && h > 0 && (w + 128) * (h + 128) < i64::from(i32::MAX / 8)
}

impl Decoder for MidiVidDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // av_image_check_size + width/height multiple-of-4 check.
        if !image_check_size(par.width, par.height) || (par.width & 3) != 0 || (par.height & 3) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.skip = vec![0u8; (par.width as usize >> 1) * (par.height as usize >> 1)];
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
                let f = self.decode_packet(pkt.data())?;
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
        self.frame = None;
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MVDV
    }

    fn name(&self) -> &'static str {
        "mvdv"
    }
}
