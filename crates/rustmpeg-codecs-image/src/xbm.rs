//! XBM decoder — port of `libavcodec/xbmdec.c` (MONOWHITE output).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XBM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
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
