//! XBM codec — port of `libavcodec/xbmdec.c` (MONOWHITE output) and
//! `libavcodec/xbmenc.c` (C-array text output).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XBM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_MONOWHITE;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn get_nibble(x: u8) -> i32 {
    match x {
        b'a'..=b'f' => (x - b'a' + 10) as i32,
        b'A'..=b'F' => (x - b'A' + 10) as i32,
        b'0'..=b'9' => (x - b'0') as i32,
        _ => 255,
    }
}

const REVERSE: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let mut v = i as u32;
        let mut r = 0u32;
        let mut k = 0;
        while k < 8 {
            r = (r << 1) | (v & 1);
            v >>= 1;
            k += 1;
        }
        t[i] = r as u8;
        i += 1;
    }
    t
};

fn parse_str_int(p: &[u8], key: &[u8]) -> i32 {
    let keylen = key.len();
    if p.len() < keylen {
        return i32::MIN;
    }
    let mut start = None;
    let mut i = 0usize;
    while i + keylen <= p.len() {
        if &p[i..i + keylen] == key {
            start = Some(i + keylen);
            break;
        }
        i += 1;
    }
    let mut pos = match start {
        Some(v) => v,
        None => return i32::MIN,
    };
    while pos < p.len() {
        // strtol(p, &eptr, 10)
        let mut j = pos;
        let mut txt = String::new();
        while j < p.len() && (p[j] == b' ' || p[j] == b'\t' || p[j] == b'\n' || p[j] == b'\r') {
            j += 1;
        }
        let after_space = j;
        if j < p.len() && (p[j] == b'-' || p[j] == b'+') {
            txt.push(p[j] as char);
            j += 1;
        }
        let digits_start = j;
        while j < p.len() && p[j].is_ascii_digit() {
            txt.push(p[j] as char);
            j += 1;
        }
        if j > digits_start {
            let _ = after_space;
            return txt.parse::<i32>().unwrap_or(i32::MIN);
        }
        pos += 1;
    }
    i32::MIN
}

/// XBM decoder.
#[derive(Debug)]
pub struct XbmDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for XbmDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl XbmDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let width = parse_str_int(data, b"_width");
        let height = parse_str_int(data, b"_height");
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = width as usize;
        let h = height as usize;
        let linesize = (w + 7) / 8;
        let mut plane = vec![0u8; linesize * h];
        // find data start: first '{' else '('
        let mut ptr: Option<usize> = data.iter().position(|&c| c == b'{');
        if ptr.is_none() {
            ptr = data.iter().position(|&c| c == b'(');
        }
        let mut pos = ptr.ok_or(AVERROR_INVALIDDATA)? + 1;
        for i in 0..h {
            let mut dst = i * linesize;
            let mut j = 0usize;
            while j < linesize {
                while pos < data.len() && data[pos] != b'x' && data[pos] != b'$' {
                    pos += 1;
                }
                pos += 1;
                if pos >= data.len() {
                    break;
                }
                let mut val = get_nibble(data[pos]);
                if val > 15 {
                    return Err(AVERROR_INVALIDDATA);
                }
                pos += 1;
                if pos < data.len() {
                    let nib = get_nibble(data[pos]);
                    if nib <= 15 {
                        val = (val << 4) + nib;
                        pos += 1;
                    }
                }
                plane[dst] = REVERSE[val as usize];
                dst += 1;
                j += 1;
                if pos < data.len() {
                    let mut v2 = get_nibble(data[pos]);
                    if v2 <= 15 && j < linesize {
                        j += 1;
                        pos += 1;
                        if pos < data.len() {
                            let nib = get_nibble(data[pos]);
                            if nib <= 15 {
                                v2 = (v2 << 4) + nib;
                                pos += 1;
                            }
                        }
                        plane[dst] = REVERSE[v2 as usize];
                        dst += 1;
                    }
                }
            }
        }
        let mut frame = AVFrame::new();
        frame.format = 9; // AV_PIX_FMT_MONOWHITE
        frame.width = width;
        frame.height = height;
        frame.linesize[0] = linesize as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for XbmDecoder {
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
        AV_CODEC_ID_XBM
    }

    fn name(&self) -> &'static str {
        "xbm"
    }
}

// ---------------------------------------------------------------------------
// Encoder (libavcodec/xbmenc.c)
// ---------------------------------------------------------------------------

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

/// XBM encoder (`libavcodec/xbmenc.c`): MONOWHITE -> C array text.
#[derive(Debug, Default)]
pub struct XbmEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
}

impl XbmEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `xbm_encode_frame`.
    fn encode(&self, f: &AVFrame) -> Result<Vec<u8>, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let linesize = (w + 7) / 8;
        let mut lineout = linesize;
        let mut commas = (h * linesize) as i64;
        // ANSI worst case minimum readline is 509 chars.
        let mut rowsout = h;
        if lineout > 509 / 6 {
            lineout = 509 / 6;
            rowsout = (commas as usize + lineout - 1) / lineout;
        }
        let mut out: Vec<u8> = Vec::with_capacity(rowsout * (lineout * 6 + 1) + 106);

        out.extend_from_slice(format!("#define image_width {}\n", self.width).as_bytes());
        out.extend_from_slice(format!("#define image_height {}\n", self.height).as_bytes());
        out.extend_from_slice(b"static unsigned char image_bits[] = {\n");

        const LUT: [u8; 16] = [
            b'0', b'8', b'4', b'C', b'2', b'A', b'6', b'E', b'1', b'9', b'5', b'D', b'3', b'B', b'7',
            b'F',
        ];
        let mut l = lineout as i64;
        for i in 0..h {
            let r = row(f, 0, i, linesize)?;
            for &byte in r {
                out.push(b' ');
                out.push(b'0');
                out.push(b'x');
                out.push(LUT[(byte & 0xF) as usize]);
                out.push(LUT[(byte >> 4) as usize]);
                commas -= 1;
                if commas <= 0 {
                    out.push(b'\n');
                    break;
                }
                out.push(b',');
                l -= 1;
                if l <= 0 {
                    out.push(b'\n');
                    l = lineout as i64;
                }
            }
        }
        out.extend_from_slice(b" };\n");
        Ok(out)
    }
}

impl Encoder for XbmEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.format != AV_PIX_FMT_MONOWHITE {
            return Err(-22);
        }
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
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
        AV_CODEC_ID_XBM
    }

    fn name(&self) -> &'static str {
        "xbm"
    }
}
