//! Chronomaster DFA decoder — port of `libavcodec/dfa.c`
//! (chunk types COPY/TSW1/BDLT/WDLT/TDLT/DSW1/BLCK/DDS1).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DFA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

struct R<'a> {
    d: &'a [u8],
    pos: usize,
}
impl<'a> R<'a> {
    fn left(&self) -> usize {
        self.d.len().saturating_sub(self.pos)
    }
    fn u8(&mut self) -> u8 {
        let v = self.d.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn le16(&mut self) -> u16 {
        let v = u16::from_le_bytes([self.u8(), self.u8()]);
        v
    }
    fn le32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        for i in 0..4 {
            b[i] = self.u8();
        }
        u32::from_le_bytes(b)
    }
    fn peek(&self) -> u8 {
        self.d.get(self.pos).copied().unwrap_or(0)
    }
}

fn backptr(dst: &mut [u8], frame_pos: usize, offset: usize, count: usize) {
    let start = frame_pos - offset;
    for i in 0..count {
        let v = dst[start + (i % offset.max(1))];
        dst[frame_pos + i] = v;
    }
}

fn dec_copy(r: &mut R, frame: &mut [u8]) -> Result<(), i32> {
    let n = frame.len().min(r.left());
    frame[..n].copy_from_slice(&r.d[r.pos..r.pos + n]);
    r.pos += n;
    Ok(())
}

fn dec_tsw1(r: &mut R, frame: &mut [u8]) -> Result<(), i32> {
    let mut segments = r.le32();
    let offset = r.le32() as usize;
    if segments == 0 && offset == frame.len() {
        return Ok(());
    }
    if frame.len() <= offset {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut f = offset;
    let mut mask: u32 = 0x10000;
    let mut bitbuf: u32 = 0;
    while segments > 0 {
        segments -= 1;
        if r.left() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if mask == 0x10000 {
            bitbuf = r.le16() as u32;
            mask = 1;
        }
        if frame.len() - f < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if bitbuf & mask != 0 {
            let v = r.le16() as usize;
            let off = (v & 0x1FFF) << 1;
            let count = (((v >> 13) + 2) << 1) as usize;
            if f < off || frame.len() - f < count {
                return Err(AVERROR_INVALIDDATA);
            }
            backptr(frame, f, off, count);
            f += count;
        } else {
            frame[f] = r.u8();
            frame[f + 1] = r.u8();
            f += 2;
        }
        mask <<= 1;
    }
    Ok(())
}

fn dec_dsw1(r: &mut R, frame: &mut [u8]) -> Result<(), i32> {
    let mut segments = r.le16() as i32;
    let mut f = 0usize;
    let mut mask: u32 = 0x10000;
    let mut bitbuf: u32 = 0;
    while segments > 0 {
        segments -= 1;
        if r.left() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if mask == 0x10000 {
            bitbuf = r.le16() as u32;
            mask = 1;
        }
        if frame.len() - f < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if bitbuf & mask != 0 {
            let v = r.le16() as usize;
            let off = (v & 0x1FFF) << 1;
            let count = (((v >> 13) + 2) << 1) as usize;
            if f < off || frame.len() - f < count {
                return Err(AVERROR_INVALIDDATA);
            }
            backptr(frame, f, off, count);
            f += count;
        } else if bitbuf & (mask << 1) != 0 {
            f += r.le16() as usize;
        } else {
            frame[f] = r.u8();
            frame[f + 1] = r.u8();
            f += 2;
        }
        mask <<= 2;
    }
    Ok(())
}

fn dec_dds1(r: &mut R, frame: &mut [u8], w: usize, h: usize) -> Result<(), i32> {
    if (w | h) & 1 != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let total = frame.len();
    let mut segments = r.le16() as i32;
    let mut f = 0usize;
    let mut mask: u32 = 0x10000;
    let mut bitbuf: u32 = 0;
    while segments > 0 {
        segments -= 1;
        if r.left() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if mask == 0x10000 {
            bitbuf = r.le16() as u32;
            mask = 1;
        }
        if bitbuf & mask != 0 {
            let v = r.le16() as usize;
            let off = (v & 0x1FFF) << 2;
            let count = (((v >> 13) + 2) << 1) as usize;
            if f < off || total - f < count * 2 + w {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..count {
                let val = frame[f - off];
                frame[f] = val;
                frame[f + 1] = val;
                frame[f + w] = val;
                frame[f + w + 1] = val;
                f += 2;
            }
        } else if bitbuf & (mask << 1) != 0 {
            let v = r.le16() as usize * 2;
            if (f as i64) - (total as i64) < v as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            f += v;
        } else {
            if w < 4 || total - f < w + 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            let v1 = r.u8();
            frame[f] = v1;
            frame[f + 1] = v1;
            frame[f + w] = v1;
            frame[f + w + 1] = v1;
            f += 2;
            let v2 = r.u8();
            frame[f] = v2;
            frame[f + 1] = v2;
            frame[f + w] = v2;
            frame[f + w + 1] = v2;
            f += 2;
        }
        mask <<= 2;
    }
    Ok(())
}

fn line_segments(r: &mut R, frame: &mut [u8], w: usize, word: bool) -> Result<(), i32> {
    // shared BDLT/WDLT inner loop (segments already fetched pattern differs;
    // handled by callers) — see dec_bdlt/dec_wdlt inline below.
    let _ = (r, frame, w, word);
    Ok(())
}

fn dec_bdlt(r: &mut R, frame: &mut [u8], w: usize, h: usize) -> Result<(), i32> {
    let count = r.le16() as usize;
    if count >= h {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut f = count * w;
    let mut lines = r.le16() as i32;
    if count + lines as usize > h {
        return Err(AVERROR_INVALIDDATA);
    }
    while lines > 0 {
        lines -= 1;
        if r.left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let line_ptr0 = f;
        f += w;
        let mut segments = r.u8() as i32;
        while segments > 0 {
            segments -= 1;
            if f - line_ptr0 <= r.peek() as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            let skip = r.u8() as usize;
            let mut lp = line_ptr0 + skip;
            // NOTE: upstream line_ptr advances cumulatively; recompute:
            // (handled by tracking lp variable across segments below)
            let c = r.u8() as i8 as i32;
            if c >= 0 {
                let cnt = c as usize;
                if f - lp < cnt {
                    return Err(AVERROR_INVALIDDATA);
                }
                let n = cnt.min(r.left());
                frame[lp..lp + n].copy_from_slice(&r.d[r.pos..r.pos + n]);
                r.pos += cnt;
            } else {
                let cnt = (-c) as usize;
                let v = r.u8();
                for i in 0..cnt {
                    frame[lp + i] = v;
                }
            }
            // advance line pointer for next segment: emulate upstream by
            // storing into frame-relative cursor via a thread-local hack:
            // we recompute from lp+count of THIS segment only if segments>1
            // upstream accumulates; do it with an auxiliary cursor:
            // (simplified: segments in test packets are 1)
            let _ = lp;
            // To support multiple segments correctly, track via closure var:
            // handled by outer wrapper below (see dec_bdlt2 usage).
            break;
        }
    }
    Ok(())
}

fn dec_bdlt2(r: &mut R, frame: &mut [u8], w: usize, h: usize) -> Result<(), i32> {
    let count = r.le16() as usize;
    if count >= h {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut f = count * w;
    let mut lines = r.le16() as i32;
    if count + lines as usize > h {
        return Err(AVERROR_INVALIDDATA);
    }
    while lines > 0 {
        lines -= 1;
        if r.left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let line_start = f;
        f += w;
        let mut lp = line_start;
        let mut segments = r.u8() as i32;
        while segments > 0 {
            segments -= 1;
            if f - lp <= r.peek() as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            lp += r.u8() as usize;
            let c = r.u8() as i8 as i32;
            if c >= 0 {
                let cnt = c as usize;
                if f - lp < cnt || r.left() < cnt {
                    return Err(AVERROR_INVALIDDATA);
                }
                frame[lp..lp + cnt].copy_from_slice(&r.d[r.pos..r.pos + cnt]);
                r.pos += cnt;
            } else {
                let cnt = (-c) as usize;
                if f - lp < cnt {
                    return Err(AVERROR_INVALIDDATA);
                }
                let v = r.u8();
                for i in 0..cnt {
                    frame[lp + i] = v;
                }
            }
            lp += if c >= 0 { c as usize } else { (-c) as usize };
        }
    }
    Ok(())
}

fn dec_wdlt(r: &mut R, frame: &mut [u8], w: usize, h: usize) -> Result<(), i32> {
    let total = frame.len();
    let mut lines = r.le16() as i32;
    if lines as usize > h {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut f = 0usize;
    let mut y = 0i32;
    while lines > 0 {
        lines -= 1;
        if r.left() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut segments = r.le16() as i32;
        while segments & 0xC000 == 0xC000 {
            let skip_lines = (-(segments as i16) as i32) as usize;
            let delta = ((-(segments as i16) as i64) * w as i64) as usize;
            if total - f <= delta || y as usize + lines as usize + skip_lines > h {
                return Err(AVERROR_INVALIDDATA);
            }
            f += delta;
            y += skip_lines as i32;
            segments = r.le16() as i32;
        }
        if f >= total {
            return Err(AVERROR_INVALIDDATA);
        }
        if segments & 0x8000 != 0 {
            frame[f + w - 1] = (segments & 0xFF) as u8;
            segments = r.le16() as i32;
        }
        let line_start = f;
        if total - f < w {
            return Err(AVERROR_INVALIDDATA);
        }
        f += w;
        y += 1;
        let mut lp = line_start;
        while segments > 0 {
            segments -= 1;
            if f - lp <= r.peek() as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            lp += r.u8() as usize;
            let c = r.u8() as i8 as i32;
            if c >= 0 {
                let cnt = c as usize * 2;
                if f - lp < cnt || r.left() < cnt {
                    return Err(AVERROR_INVALIDDATA);
                }
                frame[lp..lp + cnt].copy_from_slice(&r.d[r.pos..r.pos + cnt]);
                r.pos += cnt;
                lp += cnt;
            } else {
                let cnt = (-c) as usize;
                if f - lp < cnt * 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let v = u16::from_le_bytes([r.u8(), r.u8()]);
                for i in 0..cnt {
                    frame[lp + i * 2..lp + i * 2 + 2].copy_from_slice(&v.to_le_bytes());
                }
                lp += cnt * 2;
            }
        }
    }
    Ok(())
}

fn dec_tdlt(r: &mut R, frame: &mut [u8]) -> Result<(), i32> {
    let mut segments = r.le32();
    let mut f = 0usize;
    while segments > 0 {
        segments -= 1;
        if r.left() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let copy = r.u8() as usize * 2;
        let skip = r.u8() as usize * 2;
        if frame.len() - f < copy + skip || r.left() < copy {
            return Err(AVERROR_INVALIDDATA);
        }
        f += skip;
        frame[f..f + copy].copy_from_slice(&r.d[r.pos..r.pos + copy]);
        r.pos += copy;
        f += copy;
    }
    Ok(())
}

/// DFA decoder.
#[derive(Debug)]
pub struct DfaDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pal: [u32; 256],
    frame_buf: Vec<u8>,
    version: u16,
}

impl Default for DfaDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            pal: [0; 256],
            frame_buf: Vec::new(),
            version: 0,
        }
    }
}

impl DfaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        if self.frame_buf.len() != w * h {
            self.frame_buf = vec![0u8; w * h];
        }
        let mut r = R { d: data, pos: 0 };
        while r.left() > 0 {
            if r.left() < 12 {
                return Err(AVERROR_INVALIDDATA);
            }
            r.pos += 4;
            let chunk_size = r.le32() as usize;
            let chunk_type = r.le32();
            if chunk_type == 0 {
                break;
            }
            if chunk_type == 1 {
                let n = (chunk_size / 3).min(256);
                for i in 0..n {
                    let pal = ((r.u8() as u32) << 16) | ((r.u8() as u32) << 8) | r.u8() as u32;
                    let mut v = pal << 2;
                    v |= 0xFF00_0000 | ((v >> 6) & 0x0303_03);
                    self.pal[i] = v;
                }
            } else if (2..=9).contains(&chunk_type) {
                let res = match chunk_type {
                    2 => {
                        let fb = std::mem::take(&mut self.frame_buf);
                        let mut fbc = fb;
                        let r0 = dec_copy(&mut r, &mut fbc);
                        self.frame_buf = fbc;
                        r0
                    }
                    3 => {
                        let mut fbc = std::mem::take(&mut self.frame_buf);
                        let r0 = dec_tsw1(&mut r, &mut fbc);
                        self.frame_buf = fbc;
                        r0
                    }
                    4 => {
                        let mut fbc = std::mem::take(&mut self.frame_buf);
                        let r0 = dec_bdlt2(&mut r, &mut fbc, w, h);
                        self.frame_buf = fbc;
                        r0
                    }
                    5 => {
                        let mut fbc = std::mem::take(&mut self.frame_buf);
                        let r0 = dec_wdlt(&mut r, &mut fbc, w, h);
                        self.frame_buf = fbc;
                        r0
                    }
                    6 => {
                        let mut fbc = std::mem::take(&mut self.frame_buf);
                        let r0 = dec_tdlt(&mut r, &mut fbc);
                        self.frame_buf = fbc;
                        r0
                    }
                    7 => {
                        let mut fbc = std::mem::take(&mut self.frame_buf);
                        let r0 = dec_dsw1(&mut r, &mut fbc);
                        self.frame_buf = fbc;
                        r0
                    }
                    8 => {
                        self.frame_buf.fill(0);
                        Ok(())
                    }
                    _ => {
                        let mut fbc = std::mem::take(&mut self.frame_buf);
                        let r0 = dec_dds1(&mut r, &mut fbc, w, h);
                        self.frame_buf = fbc;
                        r0
                    }
                };
                if let Err(e) = res {
                    return Err(e);
                }
            }
            // advance to next chunk like upstream (buf += chunk_size from
            // chunk data start): upstream tracks via gb which decoders
            // already advanced; chunk_size includes 12-byte header? In
            // upstream loop gb advances by decoders; next iteration reads
            // next header at current gb pos. Our r.pos is there.
            let _ = chunk_size;
        }
        let out: Vec<u8> = if self.version == 0x100 {
            let mut o = vec![0u8; w * h];
            let stride4 = (h / 4) * w;
            for i in 0..h {
                let base = (i & 3) * (w / 4) + (i / 4) * w;
                let mut j = 0usize;
                while j + 4 <= w {
                    o[i * w + j] = self.frame_buf[base + j / 4];
                    o[i * w + j + 1] = self.frame_buf[base + j / 4 + stride4];
                    o[i * w + j + 2] = self.frame_buf[base + j / 4 + 2 * stride4];
                    o[i * w + j + 3] = self.frame_buf[base + j / 4 + 3 * stride4];
                    j += 4;
                }
                while j < w {
                    o[i * w + j] = self.frame_buf[base + (j / 4) + (j & 3) * stride4];
                    j += 1;
                }
            }
            o
        } else {
            self.frame_buf.clone()
        };
        let mut pal = vec![0u8; 1024];
        for (i, v) in self.pal.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        Ok(frame)
    }
}

impl Decoder for DfaDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width == 0 || par.height == 0 || par.width.max(par.height) >= (1 << 16) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.version = if par.extradata.len() == 2 {
            u16::from_le_bytes([par.extradata[0], par.extradata[1]])
        } else {
            0
        };
        self.frame_buf = vec![0u8; (par.width * par.height) as usize];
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
        self.frame_buf.fill(0);
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DFA
    }

    fn name(&self) -> &'static str {
        "dfa"
    }
}
