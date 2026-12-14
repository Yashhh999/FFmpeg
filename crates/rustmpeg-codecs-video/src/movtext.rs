//! 3GPP Timed Text (mov_text) decoder - port of movtextdec.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MOV_TEXT;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Clone, Debug, Default)]
struct StyleBox {
    start: i32,
    end: i32,
    bold: bool,
    italic: bool,
    underline: bool,
    color: u32,
    alpha: u8,
    fontsize: u8,
    font_id: u16,
}

#[derive(Debug, Default)]
pub struct MovTextDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    default_style: StyleBox,
    ftab: Vec<(u16, String)>,
    default_font: String,
}

fn be16(d: &[u8], p: &mut usize) -> i32 {
    let v = ((d.get(*p).copied().unwrap_or(0) as i32) << 8) | d.get(*p + 1).copied().unwrap_or(0) as i32;
    *p += 2;
    v
}
fn be24(d: &[u8], p: &mut usize) -> u32 {
    let v = ((d.get(*p).copied().unwrap_or(0) as u32) << 16)
        | ((d.get(*p + 1).copied().unwrap_or(0) as u32) << 8)
        | d.get(*p + 2).copied().unwrap_or(0) as u32;
    *p += 3;
    v
}
fn be32(d: &[u8], p: &mut usize) -> u32 {
    let mut v: u32 = 0;
    for i in 0..4 {
        v = (v << 8) | d.get(*p + i).copied().unwrap_or(0) as u32;
    }
    *p += 4;
    v
}
fn rgb_to_bgr(c: u32) -> u32 {
    ((c & 0xFF) << 16) | (c & 0xFF00) | ((c >> 16) & 0xFF)
}

impl MovTextDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn parse_style_record(d: &[u8], p: &mut usize) -> StyleBox {
        let font_id = be16(d, p) as u16;
        let flags = d.get(*p).copied().unwrap_or(0);
        *p += 1;
        let fontsize = d.get(*p).copied().unwrap_or(0);
        *p += 1;
        let color = rgb_to_bgr(be24(d, p));
        let alpha = d.get(*p).copied().unwrap_or(0);
        *p += 1;
        StyleBox {
            font_id,
            bold: flags & 1 != 0,
            italic: flags & 2 != 0,
            underline: flags & 4 != 0,
            fontsize,
            color,
            alpha,
            ..Default::default()
        }
    }

    fn styles_equivalent(a: &StyleBox, b: &StyleBox) -> bool {
        a.bold == b.bold && a.italic == b.italic && a.underline == b.underline
            && a.color == b.color && a.alpha == b.alpha && a.fontsize == b.fontsize && a.font_id == b.font_id
    }

    fn parse_tx3g(&mut self, ed: &[u8]) -> Result<(), i32> {
        let mut remaining = ed.len() as i64 - 40;
        if remaining < 0 {
            return Err(-1);
        }
        let mut p = 4usize;
        let _halign = d_get_i8(ed, &mut p);
        let _valign = d_get_i8(ed, &mut p);
        p += 4; // back color RGBA
        p += 8; // box record
        p += 4; // style record size
        self.default_style = Self::parse_style_record(ed, &mut p);
        self.default_font = "Sans".to_string();
        p += 4; // font record size
        p += 4; // ftab
        let entries = be16(ed, &mut p);
        if entries == 0 {
            return Ok(());
        }
        remaining -= 3 * entries as i64;
        if remaining < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut j = -1i32;
        let mut ftab = Vec::new();
        for i in 0..entries {
            let fid = be16(ed, &mut p) as u16;
            if fid == self.default_style.font_id {
                j = i as i32;
            }
            let flen = ed.get(p).copied().unwrap_or(0) as usize;
            p += 1;
            remaining -= flen as i64;
            if remaining < 0 {
                return Err(-1);
            }
            let name = String::from_utf8_lossy(&ed[p..(p + flen).min(ed.len())]).into_owned();
            p += flen;
            ftab.push((fid, name));
        }
        if j >= 0 {
            self.default_font = ftab[j as usize].1.clone();
        }
        self.ftab = ftab;
        Ok(())
    }

    fn text_to_ass(&self, text: &[u8], styles: &[StyleBox], has_styl: bool, hlit: Option<(i32, i32)>, hclr: Option<[u8; 4]>, wrap_flag: Option<u8>) -> String {
        let mut out = String::new();
        if !text.is_empty() {
            if let Some(wf) = wrap_flag {
                out.push_str(if wf == 1 { "{\\q1}" } else { "{\\q2}" });
            }
        }
        let default_style = &self.default_style;
        let mut color = default_style.color;
        let mut entry = 0usize;
        let mut text_pos = 0i32;
        let s = String::from_utf8_lossy(text).into_owned();
        let chars: Vec<char> = s.chars().collect();
        for &ch in &chars {
            if has_styl && entry < styles.len() {
                let style = &styles[entry];
                if text_pos == style.end {
                    out.push_str("{\\r}");
                    color = default_style.color;
                    entry += 1;
                }
                if entry < styles.len() {
                    let style = &styles[entry];
                    if text_pos == style.start {
                        if style.bold != default_style.bold {
                            out.push_str(&format!("{{\\b{}}}", style.bold as u8));
                        }
                        if style.italic != default_style.italic {
                            out.push_str(&format!("{{\\i{}}}", style.italic as u8));
                        }
                        if style.underline != default_style.underline {
                            out.push_str(&format!("{{\\u{}}}", style.underline as u8));
                        }
                        if style.fontsize != default_style.fontsize {
                            out.push_str(&format!("{{\\fs{}}}", style.fontsize));
                        }
                        if style.font_id != default_style.font_id {
                            for (fid, fname) in &self.ftab {
                                if *fid == style.font_id {
                                    out.push_str(&format!("{{\\fn{}}}", fname));
                                }
                            }
                        }
                        if default_style.color != style.color {
                            color = style.color;
                            out.push_str(&format!("{{\\1c&H{:X}&}}", color));
                        }
                        if default_style.alpha != style.alpha {
                            out.push_str(&format!("{{\\1a&H{:02X}&}}", 255 - style.alpha));
                        }
                    }
                }
            }
            if let Some((hs, he)) = hlit {
                if text_pos == hs {
                    if let Some(c) = hclr {
                        out.push_str(&format!("{{\\2c&H{:02x}{:02x}{:02x}&}}", c[2], c[1], c[0]));
                    } else {
                        out.push_str("{\\1c&H000000&}{\\2c&HFFFFFF&}");
                    }
                }
                if text_pos == he {
                    if hclr.is_some() {
                        out.push_str(&format!("{{\\2c&H{:X}&}}", default_style.color));
                    } else {
                        out.push_str(&format!("{{\\1c&H{:X}&}}{{\\2c&H{:X}&}}", color, default_style.color));
                    }
                }
            }
            match ch {
                '\r' => {}
                '\n' => out.push_str("\\N"),
                _ => out.push(ch),
            }
            text_pos += 1;
        }
        out
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() == 2 {
            if u16::from_be_bytes([data[0], data[1]]) == 0 {
                return Ok(None);
            }
            return Err(AVERROR_INVALIDDATA);
        }
        let text_length = u16::from_be_bytes([data[0], data[1]]) as usize;
        let text_end = (2 + text_length).min(data.len());
        let text = &data[2..text_end];
        let mut styles: Vec<StyleBox> = Vec::new();
        let mut has_styl = false;
        let mut hlit: Option<(i32, i32)> = None;
        let mut hclr: Option<[u8; 4]> = None;
        let mut wrap_flag: Option<u8> = None;
        if text_length + 2 < data.len() {
            let mut p = text_end;
            while data.len() - p >= 8 {
                let mut size = be32(data, &mut p);
                let typ = be32(data, &mut p);
                let size_var = if size == 1 {
                    if data.len() - p < 8 {
                        break;
                    }
                    let hi = be32(data, &mut p) as u64;
                    let lo = be32(data, &mut p) as u64;
                    size = ((hi << 32) | lo) as u32;
                    16
                } else {
                    8
                };
                if size < size_var {
                    return Err(AVERROR_INVALIDDATA);
                }
                size -= size_var;
                if data.len() - p < size as usize {
                    break;
                }
                let body = &data[p..p + size as usize];
                match typ {
                    0x7374796C => {
                        // 'styl'
                        has_styl = true;
                        let mut q = 0usize;
                        let entries = be16(body, &mut q);
                        if 2 + entries * 12 <= body.len() as i32 {
                            let mut i = 0i32;
                            while i < entries {
                                let start = be16(body, &mut q);
                                let end = be16(body, &mut q);
                                if end < start || (i > 0 && start < styles.last().map(|s| s.end).unwrap_or(0)) {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                if start == end {
                                    q += 8;
                                    i += 1;
                                    continue;
                                }
                                let mut style = Self::parse_style_record(body, &mut q);
                                style.start = start;
                                style.end = end;
                                if Self::styles_equivalent(&style, &self.default_style.clone()) {
                                    i += 1;
                                    continue;
                                }
                                if let Some(last) = styles.last_mut() {
                                    if style.start == last.end && Self::styles_equivalent(&style, &last.clone()) {
                                        last.end = style.end;
                                        i += 1;
                                        continue;
                                    }
                                }
                                styles.push(style);
                                i += 1;
                            }
                        }
                    }
                    0x686C6974 => {
                        // 'hlit'
                        let mut q = 0usize;
                        let a = be16(body, &mut q);
                        let b = be16(body, &mut q);
                        hlit = Some((a, b));
                    }
                    0x68636C72 => {
                        // 'hclr'
                        let mut c = [0u8; 4];
                        c.copy_from_slice(&body[..4.min(body.len())]);
                        hclr = Some(c);
                    }
                    0x74777270 => {
                        // 'twrp'
                        wrap_flag = Some(body.first().copied().unwrap_or(0));
                    }
                    _ => {}
                }
                p += size as usize;
            }
        }
        let out_text = self.text_to_ass(text, &styles, has_styl, hlit, hclr, wrap_flag);
        let mut frame = AVFrame::new();
        frame.format = -1;
        frame.buf[0] = Some(AVBuffer::from_bytes(out_text.as_bytes()));
        frame.linesize[0] = out_text.len() as i32;
        Ok(Some(frame))
    }
}

fn d_get_i8(d: &[u8], p: &mut usize) -> i32 {
    let v = d.get(*p).copied().unwrap_or(0) as i8 as i32;
    *p += 1;
    v
}

impl Decoder for MovTextDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let _ = self.parse_tx3g(&par.extradata);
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
                if let Some(f) = self.decode(pkt.data())? {
                    self.queue.push_back(f);
                }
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
        AV_CODEC_ID_MOV_TEXT
    }
    fn name(&self) -> &'static str {
        "mov_text"
    }
}
