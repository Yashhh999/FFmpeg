//! XPM image decoder - port of xpmdec.c (release/9.1).

use crate::xpm_tables::XPM_COLOR_TABLE;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XPM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn mod_strcspn(s: &[u8], reject: &[u8]) -> usize {
    let mut i = 0usize;
    while i < s.len() {
        if s[i] == b'/' && i + 1 < s.len() && s[i + 1] == b'*' {
            i += 2;
            while i + 1 < s.len() && !(s[i] == b'*' && s[i + 1] == b'/') {
                i += 1;
            }
            i += 1;
        } else if s[i] == b'/' && i + 1 < s.len() && s[i + 1] == b'/' {
            i += 2;
            while i < s.len() && s[i] != b'\n' {
                i += 1;
            }
        } else if reject.contains(&s[i]) {
            break;
        }
        i += 1;
    }
    i
}

fn hexval(c: u8) -> u32 {
    match c {
        b'a'..=b'f' => (c - b'a' + 10) as u32,
        b'A'..=b'F' => (c - b'A' + 10) as u32,
        b'0'..=b'9' => (c - b'0') as u32,
        _ => 0,
    }
}

fn color_to_rgba(p: &[u8]) -> u32 {
    let mut ret: u32 = 0xFF00_0000;
    if !p.is_empty() && p[0] == b'#' {
        let h = &p[1..];
        match h.len() {
            3 => {
                ret |= (hexval(h[2]) << 4) | (hexval(h[1]) << 12) | (hexval(h[0]) << 20);
            }
            4 => {
                ret = (hexval(h[3]) << 4) | (hexval(h[2]) << 12) | (hexval(h[1]) << 20) | (hexval(h[0]) << 28);
            }
            6 => {
                ret |= hexval(h[5]) | (hexval(h[4]) << 4) | (hexval(h[3]) << 8) | (hexval(h[2]) << 12) | (hexval(h[1]) << 16) | (hexval(h[0]) << 20);
            }
            8 => {
                ret = hexval(h[7]) | (hexval(h[6]) << 4) | (hexval(h[5]) << 8) | (hexval(h[4]) << 12) | (hexval(h[3]) << 16) | (hexval(h[2]) << 20) | (hexval(h[1]) << 24) | (hexval(h[0]) << 28);
            }
            _ => {}
        }
    } else {
        let name = String::from_utf8_lossy(&p[..p.len().min(99)]).into_owned();
        for &(n, v) in XPM_COLOR_TABLE {
            if n.eq_ignore_ascii_case(&name) {
                return v;
            }
        }
    }
    ret
}

fn ascii2index(p: &[u8], cpp: usize) -> Result<usize, i32> {
    let mut n = 0usize;
    let mut m = 1i64;
    for &c in &p[..cpp] {
        if c < b' ' || c > 0xFE {
            return Err(AVERROR_INVALIDDATA);
        }
        n += ((c - b' ') as i64 * m) as usize;
        m *= 223;
    }
    Ok(n)
}

#[derive(Debug, Default)]
pub struct XpmDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl XpmDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        // find signature
        let mut ptr = 0usize;
        while data.len() - ptr > 9 && &data[ptr..ptr + 9] != b"/* XPM */" {
            ptr += 1;
        }
        if data.len() - ptr <= 9 {
            return Err(AVERROR_INVALIDDATA);
        }
        ptr += mod_strcspn(&data[ptr..], b"\"");
        // parse "\"%u %u %u %u\","
        let rest = &data[ptr..];
        if rest.is_empty() || rest[0] != b'"' {
            return Err(AVERROR_INVALIDDATA);
        }
        let line_end = rest[1..].iter().position(|&c| c == b'"').map(|k| k + 1).unwrap_or(rest.len());
        let line = String::from_utf8_lossy(&rest[1..line_end]).into_owned();
        let nums: Vec<i64> = line.split_whitespace().filter_map(|t| t.parse().ok()).collect();
        if nums.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let (width, height, ncolors, cpp) = (nums[0] as i32, nums[1] as i32, nums[2] as i32, nums[3] as i32);
        if width <= 0 || height <= 0 || cpp <= 0 || cpp >= 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut table_size: usize = 1;
        for _ in 0..cpp {
            table_size *= 223;
        }
        if ncolors <= 0 || ncolors as usize > table_size {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pixels = vec![0u32; table_size];
        ptr += mod_strcspn(&data[ptr..], b",") + 1;
        if ptr >= data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let cpp_u = cpp as usize;
        for _ in 0..ncolors {
            ptr += mod_strcspn(&data[ptr..], b"\"") + 1;
            if data.len() - ptr < cpp_u {
                return Err(AVERROR_INVALIDDATA);
            }
            let index = &data[ptr..ptr + cpp_u];
            ptr += cpp_u;
            // find "c "
            let mut found = None;
            let mut i = ptr;
            while i + 1 < data.len() {
                if data[i] == b'c' && data[i + 1] == b' ' {
                    found = Some(i + 2);
                    break;
                }
                i += 1;
            }
            let Some(mut cpos) = found else {
                return Err(AVERROR_INVALIDDATA);
            };
            ptr = cpos;
            let len = data[ptr..].iter().position(|&c| c == b'"' || c == b' ').unwrap_or(data.len() - ptr);
            let idx = ascii2index(index, cpp_u)?;
            pixels[idx] = color_to_rgba(&data[ptr..ptr + len]);
            ptr += mod_strcspn(&data[ptr..], b",") + 1;
            if ptr > data.len() { ptr = data.len(); }
            cpos = ptr;
            let _ = cpos;
            if ptr >= data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let mut out = vec![0u8; (width * height * 4) as usize];
        for i in 0..height as usize {
            if data.len() - ptr < 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            ptr += mod_strcspn(&data[ptr..], b"\"") + 1;
            if data.len() - ptr < 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            for j in 0..width as usize {
                if data.len() - ptr < cpp_u {
                    return Err(AVERROR_INVALIDDATA);
                }
                let idx = ascii2index(&data[ptr..ptr + cpp_u], cpp_u)?;
                out[(i * width as usize + j) * 4..(i * width as usize + j) * 4 + 4]
                    .copy_from_slice(&pixels[idx].to_le_bytes());
                ptr += cpp_u;
            }
            ptr += mod_strcspn(&data[ptr..], b",") + 1;
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = rustmpeg_util::av_pix_fmt_from_name("bgra").unwrap_or(-1);
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.linesize[0] = width * 4;
        Ok(frame)
    }
}

impl Decoder for XpmDecoder {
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
                let f = self.decode(pkt.data())?;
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_XPM
    }
    fn name(&self) -> &'static str {
        "xpm"
    }
}
