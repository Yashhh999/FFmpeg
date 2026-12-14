//! FITS decoder — port of `libavcodec/fitsdec.c` + `fits.c` header
//! state machine.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FITS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq)]
enum State {
    Simple,
    Bitpix,
    NAxIs,
    NAxIsN,
    Rest,
}

struct Header {
    state: State,
    naxis_index: usize,
    bitpix: i32,
    blank: i64,
    blank_found: bool,
    naxis: i32,
    naxisn: [i64; 4],
    rgb: bool,
    bscale: f64,
    bzero: f64,
    data_min_found: bool,
    data_min: f64,
    data_max_found: bool,
    data_max: f64,
}

impl Header {
    fn new() -> Self {
        Self {
            state: State::Bitpix,
            naxis_index: 0,
            bitpix: 0,
            blank: 0,
            blank_found: false,
            naxis: 0,
            naxisn: [0; 4],
            rgb: false,
            bscale: 1.0,
            bzero: 0.0,
            data_min_found: false,
            data_min: 0.0,
            data_max_found: false,
            data_max: 0.0,
        }
    }
}

fn read_keyword_value(line: &[u8], keyword: &mut [u8; 10], value: &mut [u8; 72]) -> (usize, usize) {
    let mut i = 0usize;
    while i < 8 && line[i] != b' ' {
        keyword[i] = line[i];
        i += 1;
    }
    let klen = i;
    keyword[klen] = 0;
    let mut vlen = 0usize;
    if line[8] == b'=' {
        let mut j = 10usize;
        while j < 80 && line[j] == b' ' {
            j += 1;
        }
        if j < 80 {
            value[vlen] = line[j];
            vlen += 1;
            j += 1;
            let first = value[0];
            if first == b'\'' {
                while j < 80 && line[j] != b'\'' {
                    value[vlen] = line[j];
                    vlen += 1;
                    j += 1;
                }
                value[vlen] = b'\'';
                vlen += 1;
            } else if first == b'(' {
                while j < 80 && line[j] != b')' {
                    value[vlen] = line[j];
                    vlen += 1;
                    j += 1;
                }
                value[vlen] = b')';
                vlen += 1;
            } else {
                while j < 80 && line[j] != b' ' && line[j] != b'/' {
                    value[vlen] = line[j];
                    vlen += 1;
                    j += 1;
                }
            }
        }
    }
    value[vlen] = 0;
    (klen, vlen)
}

fn parse_int(s: &[u8]) -> Option<i64> {
    let txt = std::str::from_utf8(s).ok()?;
    let txt = txt.trim();
    // sscanf("%d") parses a leading integer prefix
    let mut end = 0usize;
    let bytes = txt.as_bytes();
    if !bytes.is_empty() && (bytes[0] == b'-' || bytes[0] == b'+') {
        end = 1;
    }
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == 0 || (end == 1 && (bytes[0] == b'-' || bytes[0] == b'+')) {
        return None;
    }
    txt[..end].parse::<i64>().ok()
}

fn parse_f64(s: &[u8]) -> Option<f64> {
    let txt = std::str::from_utf8(s).ok()?;
    // sscanf("%lf") parses leading float prefix
    let bytes = txt.as_bytes();
    let mut end = 0usize;
    while end < bytes.len() {
        let b = bytes[end];
        if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
            end += 1;
        } else {
            break;
        }
    }
    if end == 0 {
        return None;
    }
    txt[..end].trim().parse::<f64>().ok()
}

/// Returns true when END card reached.
fn parse_line(hdr: &mut Header, line: &[u8]) -> Result<bool, i32> {
    let mut keyword = [0u8; 10];
    let mut value = [0u8; 72];
    let (klen, vlen) = read_keyword_value(line, &mut keyword, &mut value);
    let kw = &keyword[..klen];
    let val = &value[..vlen];
    let val_str = std::str::from_utf8(val).unwrap_or("");
    match hdr.state {
        State::Simple => {
            // demuxer normally strips SIMPLE; accept and skip it here
            if kw == b"SIMPLE" || kw == b"XTENSION" {
                hdr.state = State::Bitpix;
                return Ok(false);
            }
            Err(AVERROR_INVALIDDATA)
        }
        State::Bitpix => {
            if kw != b"BITPIX" {
                return Err(AVERROR_INVALIDDATA);
            }
            hdr.bitpix = parse_int(val).ok_or(AVERROR_INVALIDDATA)? as i32;
            match hdr.bitpix {
                8 | 16 | 32 | -32 | 64 | -64 => {}
                _ => return Err(AVERROR_INVALIDDATA),
            }
            hdr.state = State::NAxIs;
            Ok(false)
        }
        State::NAxIs => {
            if kw != b"NAXIS" {
                return Err(AVERROR_INVALIDDATA);
            }
            hdr.naxis = parse_int(val).ok_or(AVERROR_INVALIDDATA)? as i32;
            hdr.state = if hdr.naxis != 0 { State::NAxIsN } else { State::Rest };
            Ok(false)
        }
        State::NAxIsN => {
            let expect = format!("NAXIS{}", hdr.naxis_index + 1);
            if kw != expect.as_bytes() {
                return Err(AVERROR_INVALIDDATA);
            }
            hdr.naxisn[hdr.naxis_index] = parse_int(val).ok_or(AVERROR_INVALIDDATA)?;
            hdr.naxis_index += 1;
            if hdr.naxis_index as i32 == hdr.naxis {
                hdr.state = State::Rest;
            }
            Ok(false)
        }
        State::Rest => {
            let _ = val_str;
            if kw == b"BLANK" {
                if let Some(t) = parse_int(val) {
                    hdr.blank = t;
                    hdr.blank_found = true;
                }
            } else if kw == b"BSCALE" {
                if let Some(d) = parse_f64(val) {
                    if d <= 0.0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    hdr.bscale = d;
                }
            } else if kw == b"BZERO" {
                if let Some(d) = parse_f64(val) {
                    hdr.bzero = d;
                }
            } else if kw == b"CTYPE3" && val.starts_with(b"'RGB") {
                hdr.rgb = true;
            } else if kw == b"DATAMAX" {
                if let Some(d) = parse_f64(val) {
                    hdr.data_max_found = true;
                    hdr.data_max = d;
                }
            } else if kw == b"DATAMIN" {
                if let Some(d) = parse_f64(val) {
                    hdr.data_min_found = true;
                    hdr.data_min = d;
                }
            } else if kw == b"END" {
                return Ok(true);
            }
            Ok(false)
        }
    }
}

fn sample_f64(data: &[u8], off: usize, bitpix: i32) -> Option<f64> {
    let be = |o: usize, n: usize| -> u64 {
        let mut v = 0u64;
        for i in 0..n {
            v = (v << 8) | data[o + i] as u64;
        }
        v
    };
    match bitpix {
        -64 => Some(f64::from_bits(be(off, 8))),
        -32 => Some(f32::from_bits(be(off, 4) as u32) as f64),
        8 => Some(data[off] as f64),
        16 => Some(be(off, 2) as i16 as i64 as f64),
        32 => Some(be(off, 4) as i32 as i64 as f64),
        64 => Some(be(off, 8) as i64 as f64),
        _ => None,
    }
}

/// FITS decoder.
#[derive(Debug)]
pub struct FitsDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    blank_val: i64,
}

impl Default for FitsDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            blank_val: 0,
        }
    }
}

impl FitsDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn read_header(&self, data: &[u8]) -> Result<(Header, usize), i32> {
        let mut hdr = Header::new();
        let mut ptr = 0usize;
        let mut lines_read: i64 = 1; // SIMPLE accounted upstream
        // If the packet still contains SIMPLE/XTENSION, treat it as the
        // accounted first line (upstream demuxer strips it).
        if data.len() >= 80 {
            let first = &data[0..8];
            if first.starts_with(b"SIMPLE") || first.starts_with(b"XTENSION") {
                hdr.state = State::Simple;
            }
        }
        loop {
            if data.len() - ptr < 80 {
                return Err(AVERROR_INVALIDDATA);
            }
            let done = parse_line(&mut hdr, &data[ptr..ptr + 80])?;
            ptr += 80;
            lines_read += 1;
            if done {
                break;
            }
        }
        let bytes_left = (((lines_read + 35) / 36) * 36 - lines_read) * 80;
        if data.len() - ptr < bytes_left as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        ptr += bytes_left as usize;

        if hdr.rgb && (hdr.naxis != 3 || (hdr.naxisn[2] != 3 && hdr.naxisn[2] != 4)) {
            return Err(AVERROR_INVALIDDATA);
        }
        if !hdr.rgb && hdr.naxis != 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if hdr.blank_found && (hdr.bitpix == -32 || hdr.bitpix == -64) {
            hdr.blank_found = false;
        }
        let mut size: i64 = (hdr.bitpix.abs() >> 3) as i64;
        for i in 0..hdr.naxis as usize {
            if size == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            size = size.checked_mul(hdr.naxisn[i]).ok_or(AVERROR_INVALIDDATA)?;
        }
        if ((data.len() - ptr) as i64) < size {
            return Err(AVERROR_INVALIDDATA);
        }
        if !hdr.rgb && (!hdr.data_min_found || !hdr.data_max_found) {
            // compute min/max over raw samples in data area (first naxisn[1] rows)
            let w = hdr.naxisn[0] as usize;
            let h = hdr.naxisn[1] as usize;
            let step = (hdr.bitpix.abs() >> 3) as usize;
            hdr.data_min = f64::MAX;
            hdr.data_max = f64::MIN;
            for i in 0..h {
                for j in 0..w {
                    let raw = sample_f64(data, ptr + (i * w + j) * step, hdr.bitpix)
                        .ok_or(AVERROR_INVALIDDATA)?;
                    let is_blank = hdr.blank_found && raw == hdr.blank as f64;
                    if !is_blank {
                        if raw > hdr.data_max {
                            hdr.data_max = raw;
                        }
                        if raw < hdr.data_min {
                            hdr.data_min = raw;
                        }
                    }
                }
            }
        } else {
            hdr.data_min = (hdr.data_min - hdr.bzero) / hdr.bscale;
            hdr.data_max = (hdr.data_max - hdr.bzero) / hdr.bscale;
        }
        if !hdr.rgb && hdr.data_min >= hdr.data_max {
            if hdr.data_min > hdr.data_max {
                return Err(AVERROR_INVALIDDATA);
            }
            hdr.data_max += 1.0;
        }
        Ok((hdr, ptr))
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let (hdr, mut ptr) = self.read_header(data)?;
        let w = hdr.naxisn[0] as usize;
        let h = hdr.naxisn[1] as usize;
        let step = (hdr.bitpix.abs() >> 3) as usize;

        if hdr.rgb {
            if hdr.bitpix != 8 && hdr.bitpix != 16 {
                return Err(AVERROR_INVALIDDATA);
            }
            let nchan = hdr.naxisn[2] as usize;
            let pix_fmt = match (hdr.bitpix, nchan) {
                (8, 3) => AV_PIX_FMT_GBRP,
                (8, 4) => AV_PIX_FMT_GBRAP,
                (16, 3) => AV_PIX_FMT_GBRP16LE,
                (16, 4) => AV_PIX_FMT_GBRAP16LE,
                _ => return Err(AVERROR_INVALIDDATA),
            };
            let map = [2usize, 0, 1, 3];
            let bpp = if hdr.bitpix == 8 { 1 } else { 2 };
            let mut planes: Vec<Vec<u8>> = vec![vec![0u8; w * h * bpp]; nchan];
            for k in 0..nchan {
                let dst_plane = map[k];
                for row in 0..h {
                    let out_row = h - 1 - row;
                    for col in 0..w {
                        let t32: i64 = if hdr.bitpix == 8 {
                            data[ptr] as i64
                        } else {
                            i16::from_be_bytes([data[ptr], data[ptr + 1]]) as i64
                        };
                        let t: u64 = if !hdr.blank_found || t32 != hdr.blank {
                            (t32 as f64 * hdr.bscale + hdr.bzero) as u64
                        } else {
                            self.blank_val as u64
                        };
                        let o = (out_row * w + col) * bpp;
                        if bpp == 1 {
                            planes[dst_plane][o] = t as u8;
                        } else {
                            planes[dst_plane][o..o + 2].copy_from_slice(&(t as u16).to_le_bytes());
                        }
                        ptr += step;
                    }
                }
            }
            let mut frame = AVFrame::new();
            frame.format = pix_fmt;
            frame.width = w as i32;
            frame.height = h as i32;
            for p in 0..nchan {
                frame.linesize[p] = (w * bpp) as i32;
                frame.buf[p] = Some(AVBuffer::from_bytes(&planes[p]));
            }
            return Ok(frame);
        }

        // gray
        let mut scale = hdr.data_max - hdr.data_min;
        if scale <= 0.0 || !scale.is_finite() {
            scale = 1.0;
        }
        scale = 1.0 / scale;
        let pix_fmt = if hdr.bitpix == 8 { AV_PIX_FMT_GRAY8 } else { AV_PIX_FMT_GRAY16LE };
        let bpp = if hdr.bitpix == 8 { 1usize } else { 2usize };
        let maxv = ((1u64 << (bpp * 8)) - 1) as f64;
        let mut plane = vec![0u8; w * h * bpp];
        for row in 0..h {
            let out_row = h - 1 - row;
            for col in 0..w {
                let raw = sample_f64(data, ptr, hdr.bitpix).ok_or(AVERROR_INVALIDDATA)?;
                let o = (out_row * w + col) * bpp;
                let is_blank = hdr.blank_found && raw == hdr.blank as f64;
                let v: i64 = if !is_blank {
                    // C lrint(): round-to-nearest-even (current FP mode)
                    let x = ((raw - hdr.data_min) * maxv) * scale;
                    let r = x.round_ties_even();
                    if r > 9.0e18 {
                        i64::MAX
                    } else if r < -9.0e18 {
                        i64::MIN
                    } else {
                        r as i64
                    }
                } else {
                    self.blank_val
                };
                if bpp == 1 {
                    plane[o] = v as u8;
                } else {
                    plane[o..o + 2].copy_from_slice(&(v as u16).to_le_bytes());
                }
                ptr += step;
            }
        }
        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = w as i32;
        frame.height = h as i32;
        frame.linesize[0] = (w * bpp) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for FitsDecoder {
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
        AV_CODEC_ID_FITS
    }

    fn name(&self) -> &'static str {
        "fits"
    }
}
