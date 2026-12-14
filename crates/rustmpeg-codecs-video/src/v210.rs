//! V210 decoder — port of `libavcodec/v210dec.c` scalar paths
//! (YUV422P10LE output, stride detection incl. 'bxy2' strideless).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_V210;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P10LE;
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
