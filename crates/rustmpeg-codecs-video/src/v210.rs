//! V210 codec — port of `libavcodec/v210dec.c` scalar paths
//! (YUV422P10LE output, stride detection incl. 'bxy2' strideless) and
//! `libavcodec/v210enc.c` (YUV422P10 / YUV422P packing).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_V210;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn v210_stride(width: usize, align: usize) -> usize {
    let aligned = (width + align - 1) / align * align;
    aligned * 8 / 3
}

struct RowReader<'a> {
    src: &'a [u8],
    pos: usize,
}
impl<'a> RowReader<'a> {
    fn u32le(&mut self) -> u32 {
        let v = u32::from_le_bytes([
            self.src.get(self.pos).copied().unwrap_or(0),
            self.src.get(self.pos + 1).copied().unwrap_or(0),
            self.src.get(self.pos + 2).copied().unwrap_or(0),
            self.src.get(self.pos + 3).copied().unwrap_or(0),
        ]);
        self.pos += 4;
        v
    }
}

fn decode_row(src: &[u8], start: usize, width: usize, y: &mut [u8], u: &mut [u8], v: &mut [u8]) {
    // Literal port of upstream decode_row scalar tail (the C bulk
    // unpacker is value-identical): READ_PIXELS(a,b,c) loads a fresh
    // word, writes lo->a, mid->b, hi->c.
    let mut r = RowReader { src, pos: start };
    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    let put = |dst: &mut [u8], idx: usize, val: u32| {
        dst[idx * 2..idx * 2 + 2].copy_from_slice(&(val as u16).to_le_bytes());
    };
    macro_rules! read_pixels {
        ($a:ident, $ai:ident, $b:ident, $bi:ident, $c:ident, $ci:ident) => {{
            let val = r.u32le();
            put($a, $ai, val & 0x3FF);
            $ai += 1;
            put($b, $bi, (val >> 10) & 0x3FF);
            $bi += 1;
            put($c, $ci, (val >> 20) & 0x3FF);
            $ci += 1;
        }};
    }
    let mut w = 0usize;
    while w + 5 < width {
        // upstream: while (w < width - 5) with w += 6
        if w >= width.saturating_sub(5) {
            break;
        }
        read_pixels!(u, ui, y, yi, v, vi);
        read_pixels!(y, yi, u, ui, y, yi);
        read_pixels!(v, vi, y, yi, u, ui);
        read_pixels!(y, yi, v, vi, y, yi);
        w += 6;
    }
    if w < width {
        read_pixels!(u, ui, y, yi, v, vi);
        w += 1;
        if w < width {
            let val = r.u32le();
            put(y, yi, val & 0x3FF);
            yi += 1;
            w += 1;
            if w < width {
                put(u, ui, (val >> 10) & 0x3FF);
                ui += 1;
                put(y, yi, (val >> 20) & 0x3FF);
                yi += 1;
                let val = r.u32le();
                put(v, vi, val & 0x3FF);
                vi += 1;
                w += 1;
                if w < width {
                    put(y, yi, (val >> 10) & 0x3FF);
                    yi += 1;
                    w += 1;
                    if w < width {
                        put(u, ui, (val >> 20) & 0x3FF);
                        ui += 1;
                        let val = r.u32le();
                        put(y, yi, val & 0x3FF);
                        yi += 1;
                        put(v, vi, (val >> 10) & 0x3FF);
                        vi += 1;
                        w += 1;
                        if w < width {
                            put(y, yi, (val >> 20) & 0x3FF);
                            yi += 1;
                        }
                    }
                }
            }
        }
    }
}

/// V210 decoder.
#[derive(Debug)]
pub struct V210Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    codec_tag: u32,
}

impl Default for V210Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            codec_tag: 0,
        }
    }
}

impl V210Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        let mut stride = v210_stride(w, 48);
        if data.len() < stride * h {
            let mut align = 24usize;
            let mut found = false;
            while align >= 6 {
                let ss = v210_stride(w, align);
                if data.len() == ss * h {
                    stride = ss;
                    found = true;
                    break;
                }
                if align == 6 {
                    break;
                }
                align >>= 1;
            }
            if !found && self.codec_tag == u32::from_le_bytes(*b"bxy2") {
                stride = 0;
            }
        }
        if stride > 0 && data.len() < stride * h {
            return Err(AVERROR_INVALIDDATA);
        }
        if stride == 0 && data.len() < v210_stride(w * h, 6) {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut src_off = 0usize;
        if self.codec_tag == u32::from_le_bytes(*b"C210")
            && data.len() > 64
            && &data[0..4] == b"INFO"
            && data.len() - 64 >= stride * h
        {
            src_off = 64;
        }
        let mut y_plane = vec![0u8; w * h * 2];
        let mut u_plane = vec![0u8; (w / 2) * h * 2];
        let mut v_plane = vec![0u8; (w / 2) * h * 2];
        if stride > 0 {
            for row in 0..h {
                let s = src_off + row * stride;
                decode_row(data, s, w, &mut y_plane[row * w * 2..(row + 1) * w * 2], &mut u_plane[row * (w / 2) * 2..(row + 1) * (w / 2) * 2], &mut v_plane[row * (w / 2) * 2..(row + 1) * (w / 2) * 2]);
            }
        } else {
            // strideless: one continuous packed stream = single wide row
            decode_row(data, src_off, w * h, &mut y_plane, &mut u_plane, &mut v_plane);
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV422P10LE;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = (w * 2) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y_plane));
        frame.linesize[1] = (w * 2) as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&u_plane));
        frame.linesize[2] = (w * 2) as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&v_plane));
        Ok(frame)
    }
}

impl Decoder for V210Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.codec_tag = par.codec_tag;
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
        AV_CODEC_ID_V210
    }

    fn name(&self) -> &'static str {
        "v210"
    }
}

// ---------------------------------------------------------------------------
// Encoder (libavcodec/v210enc.c + v210_template.c + v210enc_init.h)
// ---------------------------------------------------------------------------

/// `CLIP(v, depth)` from v210enc_init.h: clamp to the valid code range of a
/// 10-bit V210 word for the source depth (8-bit: 1..254, 10-bit: 4..1019).
fn v210_clip(v: i32, depth: i32) -> u32 {
    let lo = 1i32 << (depth - 8);
    let hi = (1i32 << depth) - (1i32 << (depth - 8)) - 1;
    v.clamp(lo, hi) as u32
}

/// Sample reader for one row: 8-bit planes are bytes, 10-bit planes are
/// little-endian u16.
trait SampleRead {
    fn get(src: &[u8], i: usize) -> u32;
}

struct Read8;
struct Read10;

impl SampleRead for Read8 {
    #[inline]
    fn get(src: &[u8], i: usize) -> u32 {
        u32::from(src[i])
    }
}

impl SampleRead for Read10 {
    #[inline]
    fn get(src: &[u8], i: usize) -> u32 {
        u32::from(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]))
    }
}

/// One `WRITE_PIXELS(a,b,c,DEPTH)` word, little-endian.
#[allow(clippy::too_many_arguments)]
fn v210_put_pixels<R: SampleRead>(
    dst: &mut [u8],
    d: &mut usize,
    a: &[u8],
    ai: usize,
    b: &[u8],
    bi: usize,
    c: &[u8],
    ci: usize,
    depth: i32,
) -> u32 {
    let val = (v210_clip(R::get(a, ai) as i32, depth) << (10 - depth))
        | (v210_clip(R::get(b, bi) as i32, depth) << (20 - depth))
        | (v210_clip(R::get(c, ci) as i32, depth) << (30 - depth));
    dst[*d..*d + 4].copy_from_slice(&val.to_le_bytes());
    *d += 4;
    val
}

fn v210_put_word(dst: &mut [u8], d: &mut usize, val: u32) {
    dst[*d..*d + 4].copy_from_slice(&val.to_le_bytes());
    *d += 4;
}

/// `v210_enc_8` / `v210_enc_10` per-row body (the template instantiated with
/// `DEPTH` 8 / 10 and `sample_factor` 2 / 1).
fn v210_row<R: SampleRead>(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    dst: &mut [u8],
    width: usize,
    depth: i32,
) -> usize {
    let factor = if depth == 8 { 2 } else { 1 };
    let mut yi = 0usize;
    let mut ui = 0usize;
    let mut vi = 0usize;
    let mut d = 0usize;
    let mut w = (width / (6 * factor)) * 6 * factor;

    // pack_line: the C DSP function (sample_factor groups of 6 pixels).
    let mut i = 0usize;
    while i + (6 * factor - 1) < w {
        for _ in 0..factor {
            v210_put_pixels::<R>(dst, &mut d, u, ui, y, yi, v, vi, depth);
            ui += 1;
            yi += 1;
            vi += 1;
            v210_put_pixels::<R>(dst, &mut d, y, yi, u, ui, y, yi + 1, depth);
            yi += 2;
            ui += 1;
            v210_put_pixels::<R>(dst, &mut d, v, vi, y, yi, u, ui, depth);
            vi += 1;
            yi += 1;
            ui += 1;
            v210_put_pixels::<R>(dst, &mut d, y, yi, v, vi, y, yi + 1, depth);
            yi += 2;
            vi += 1;
        }
        i += 6 * factor;
    }
    // y += w; u += w >> 1; v += w >> 1;
    yi = w;
    ui = w >> 1;
    vi = w >> 1;

    while w + 5 < width {
        v210_put_pixels::<R>(dst, &mut d, u, ui, y, yi, v, vi, depth);
        ui += 1;
        yi += 1;
        vi += 1;
        v210_put_pixels::<R>(dst, &mut d, y, yi, u, ui, y, yi + 1, depth);
        yi += 2;
        ui += 1;
        v210_put_pixels::<R>(dst, &mut d, v, vi, y, yi, u, ui, depth);
        vi += 1;
        yi += 1;
        ui += 1;
        v210_put_pixels::<R>(dst, &mut d, y, yi, v, vi, y, yi + 1, depth);
        yi += 2;
        vi += 1;
        w += 6;
    }
    if w + 1 < width {
        v210_put_pixels::<R>(dst, &mut d, u, ui, y, yi, v, vi, depth);
        ui += 1;
        yi += 1;
        vi += 1;
        let mut val = v210_clip(R::get(y, yi) as i32, depth) << (10 - depth);
        yi += 1;
        if w == width - 2 {
            v210_put_word(dst, &mut d, val);
        }
        if w + 3 < width {
            val |= (v210_clip(R::get(u, ui) as i32, depth) << (20 - depth))
                | (v210_clip(R::get(y, yi) as i32, depth) << (30 - depth));
            ui += 1;
            yi += 1;
            v210_put_word(dst, &mut d, val);
            val = (v210_clip(R::get(v, vi) as i32, depth) << (10 - depth))
                | (v210_clip(R::get(y, yi) as i32, depth) << (20 - depth));
            vi += 1;
            yi += 1;
            v210_put_word(dst, &mut d, val);
        }
    }
    d
}

/// V210 encoder (`libavcodec/v210enc.c`).
#[derive(Debug, Default)]
pub struct V210Encoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pix_fmt: i32,
}

impl V210Encoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `encode_frame` per row (`stride = FFALIGN(width,48) * 8/3`).
    fn encode(&self, f: &AVFrame) -> Result<Vec<u8>, i32> {
        let width = self.width as usize;
        let height = self.height as usize;
        let aligned_width = ((width + 47) / 48) * 48;
        let stride = aligned_width * 8 / 3;
        let line_padding = stride - ((width * 8 + 11) / 12) * 4;
        let size = height.checked_mul(stride).ok_or(AVERROR_INVALIDDATA)?;
        let mut out = vec![0u8; size];
        let ten = self.pix_fmt == AV_PIX_FMT_YUV422P10LE;
        let bytes = if ten { 2 } else { 1 };
        for h in 0..height {
            let y = row(f, 0, h, width * bytes)?;
            let u = row(f, 1, h, (width / 2) * bytes)?;
            let v = row(f, 2, h, (width / 2) * bytes)?;
            let dst = &mut out[h * stride..(h + 1) * stride];
            let used = if ten {
                v210_row::<Read10>(y, u, v, dst, width, 10)
            } else {
                v210_row::<Read8>(y, u, v, dst, width, 8)
            };
            debug_assert_eq!(used + line_padding, stride);
            // memset(dst, 0, line_padding)
            dst[used..].fill(0);
        }
        Ok(out)
    }
}

/// Row slice of a plane (positive linesize required).
fn row<'a>(frame: &'a AVFrame, plane: usize, y: usize, need: usize) -> Result<&'a [u8], i32> {
    let ls = frame.linesize[plane];
    if ls <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let start = y.checked_mul(ls as usize).ok_or(AVERROR_INVALIDDATA)?;
    let data = frame.plane(plane);
    if start.checked_add(need).map_or(true, |e| e > data.len()) {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(&data[start..start + need])
}

impl Encoder for V210Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width & 1 != 0 {
            return Err(-22); // AVERROR(EINVAL): "v210 needs even width"
        }
        if par.format != AV_PIX_FMT_YUV422P10LE && par.format != AV_PIX_FMT_YUV422P {
            return Err(-22);
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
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
                let data = self.encode(f)?;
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
        AV_CODEC_ID_V210
    }

    fn name(&self) -> &'static str {
        "v210"
    }
}
