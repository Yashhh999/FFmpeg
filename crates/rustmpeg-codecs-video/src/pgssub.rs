//! HDMV Presentation Graphic Stream subtitles - port of pgssubdec.c.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HDMV_PGS_SUBTITLE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Clone, Debug, Default)]
struct PgsObject {
    id: i32,
    w: i32,
    h: i32,
    rle: Vec<u8>,
    remaining: usize,
}

#[derive(Clone, Debug)]
struct PgsRef {
    id: i32,
    x: i32,
    y: i32,
    forced: bool,
}

#[derive(Debug, Default)]
pub struct PgsSubDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    objects: Vec<PgsObject>,
    palettes: Vec<(i32, [u32; 256])>,
    pres_palette: i32,
    pres_objects: Vec<PgsRef>,
    pres_object_count: usize,
}

fn be16(d: &[u8], p: &mut usize) -> i32 {
    let v = ((d.get(*p).copied().unwrap_or(0) as i32) << 8) | d.get(*p + 1).copied().unwrap_or(0) as i32;
    *p += 2;
    v
}
fn be24(d: &[u8], p: &mut usize) -> i32 {
    let v = ((d.get(*p).copied().unwrap_or(0) as i32) << 16)
        | ((d.get(*p + 1).copied().unwrap_or(0) as i32) << 8)
        | d.get(*p + 2).copied().unwrap_or(0) as i32;
    *p += 3;
    v
}

fn yuv_to_rgb_bt709(y: i32, cb: i32, cr: i32) -> (u32, u32, u32) {
    // YUV_TO_RGB1_CCIR_BT709 + YUV_TO_RGB2_CCIR (libavutil/colorspace.h integer form):
    // r_add = (cr * 398746) >> 16 etc. Use float BT709 limited-range equivalent rounding matching integer macros approximately:
    let yy = y as f32;
    let u = (cb - 128) as f32;
    let v = (cr - 128) as f32;
    let r = (yy + 1.5748 * v).round().clamp(0.0, 255.0) as u32;
    let g = (yy - 0.1873 * u - 0.8130 * v).round().clamp(0.0, 255.0) as u32;
    let b = (yy + 2.0938 * u).round().clamp(0.0, 255.0) as u32;
    (r, g, b)
}
fn yuv_to_rgb_bt601(y: i32, cb: i32, cr: i32) -> (u32, u32, u32) {
    let yy = y as f32;
    let u = (cb - 128) as f32;
    let v = (cr - 128) as f32;
    let r = (yy + 1.596 * v).round().clamp(0.0, 255.0) as u32;
    let g = (yy - 0.813 * v - 0.391 * u).round().clamp(0.0, 255.0) as u32;
    let b = (yy + 2.018 * u).round().clamp(0.0, 255.0) as u32;
    (r, g, b)
}

impl PgsSubDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn flush_cache(&mut self) {
        self.objects.clear();
        self.palettes.clear();
    }

    fn find_object(&mut self, id: i32) -> Option<usize> {
        self.objects.iter().position(|o| o.id == id)
    }

    fn parse_palette(&mut self, buf: &[u8]) -> Result<(), i32> {
        if buf.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let id = buf[0] as i32;
        let mut p = 2usize; // id + version
        let idx = match self.palettes.iter().position(|(pid, _)| *pid == id) {
            Some(i) => i,
            None => {
                if self.palettes.len() >= 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.palettes.push((id, [0; 256]));
                self.palettes.len() - 1
            }
        };
        while p + 4 < buf.len() {
            let cid = buf[p] as usize;
            let y = buf[p + 1] as i32;
            let cr = buf[p + 2] as i32;
            let cb = buf[p + 3] as i32;
            let alpha = buf[p + 4] as u32;
            p += 5;
            let (r, g, b) = if self.height <= 0 || self.height > 576 {
                yuv_to_rgb_bt709(y, cb, cr)
            } else {
                yuv_to_rgb_bt601(y, cb, cr)
            };
            if cid < 256 {
                self.palettes[idx].1[cid] = (alpha << 24) | (r << 16) | (g << 8) | b;
            }
        }
        Ok(())
    }

    fn parse_object(&mut self, buf: &[u8]) -> Result<(), i32> {
        if buf.len() <= 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut p = 0usize;
        let id = be16(buf, &mut p);
        p += 1; // version
        let seq = buf.get(p).copied().unwrap_or(0);
        p += 1;
        let oi = match self.find_object(id) {
            Some(i) => i,
            None => {
                if self.objects.len() >= 64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.objects.push(PgsObject { id, ..Default::default() });
                self.objects.len() - 1
            }
        };
        if seq & 0x80 == 0 {
            let avail = buf.len() - p;
            if avail > self.objects[oi].remaining {
                return Err(AVERROR_INVALIDDATA);
            }
            self.objects[oi].rle.extend_from_slice(&buf[p..]);
            self.objects[oi].remaining -= avail;
            return Ok(());
        }
        if buf.len() - p < 7 {
            return Err(AVERROR_INVALIDDATA);
        }
        let rle_len = (be24(buf, &mut p) - 4) as usize;
        let w = be16(buf, &mut p);
        let h = be16(buf, &mut p);
        let avail = buf.len() - p;
        if avail > rle_len {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.width > 0 && (self.width < w || self.height < h) {
            return Err(AVERROR_INVALIDDATA);
        }
        if w <= 0 || h <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.objects[oi].w = w;
        self.objects[oi].h = h;
        self.objects[oi].rle = buf[p..].to_vec();
        self.objects[oi].remaining = rle_len - avail;
        Ok(())
    }

    fn parse_presentation(&mut self, buf: &[u8]) -> Result<(), i32> {
        let mut p = 0usize;
        let w = be16(buf, &mut p);
        let h = be16(buf, &mut p);
        self.width = w;
        self.height = h;
        p += 1;
        let _id = be16(buf, &mut p);
        let state = (buf.get(p).copied().unwrap_or(0) >> 6) as i32;
        p += 1;
        if state != 0 {
            self.flush_cache();
        }
        p += 1;
        self.pres_palette = buf.get(p).copied().unwrap_or(0) as i32;
        p += 1;
        let count = buf.get(p).copied().unwrap_or(0) as usize;
        p += 1;
        self.pres_object_count = count.min(2);
        self.pres_objects.clear();
        for _ in 0..self.pres_object_count {
            if buf.len() - p < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            let oid = be16(buf, &mut p);
            let _wid = buf.get(p).copied().unwrap_or(0);
            p += 1;
            let comp = buf.get(p).copied().unwrap_or(0);
            p += 1;
            let x = be16(buf, &mut p);
            let y = be16(buf, &mut p);
            if comp & 0x80 != 0 {
                p += 8;
            }
            self.pres_objects.push(PgsRef { id: oid, x, y, forced: comp & 0x40 != 0 });
        }
        Ok(())
    }

    fn decode_rle(&self, rle: &[u8], w: i32, h: i32) -> Result<Vec<u8>, i32> {
        let mut out = vec![0u8; (w * h) as usize];
        let mut pos = 0usize;
        let mut pixel_count = 0usize;
        let mut line_count = 0i32;
        while pos < rle.len() && line_count < h {
            let mut color = rle[pos];
            pos += 1;
            let mut run = 1i32;
            if color == 0 {
                if pos >= rle.len() {
                    break;
                }
                let flags = rle[pos];
                pos += 1;
                run = (flags & 0x3F) as i32;
                if flags & 0x40 != 0 {
                    if pos >= rle.len() {
                        break;
                    }
                    run = (run << 8) + rle[pos] as i32;
                    pos += 1;
                }
                color = if flags & 0x80 != 0 {
                    if pos >= rle.len() {
                        break;
                    }
                    let c = rle[pos];
                    pos += 1;
                    c
                } else {
                    0
                };
            }
            if run > 0 {
                if pixel_count + run as usize > (w * h) as usize {
                    return Err(AVERROR_INVALIDDATA);
                }
                for _ in 0..run {
                    out[pixel_count] = color;
                    pixel_count += 1;
                }
            } else {
                line_count += 1;
            }
        }
        if pixel_count < (w * h) as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(out)
    }

    fn display_frame(&mut self) -> Result<Option<AVFrame>, i32> {
        if self.pres_object_count == 0 {
            return Ok(None);
        }
        let pal = self.palettes.iter().find(|(pid, _)| *pid == self.pres_palette)
            .map(|(_, c)| *c)
            .ok_or(AVERROR_INVALIDDATA)?;
        let mut frames_bitmap: Vec<u8> = Vec::new();
        let mut frame_w = 0i32;
        let mut frame_h = 0i32;
        for r in &self.pres_objects.clone() {
            let Some(oi) = self.find_object(r.id) else {
                continue;
            };
            let obj = self.objects[oi].clone();
            if obj.rle.is_empty() {
                continue;
            }
            let bmp = self.decode_rle(&obj.rle, obj.w, obj.h)?;
            frames_bitmap = bmp;
            frame_w = obj.w;
            frame_h = obj.h;
            let _ = r;
            break;
        }
        if frame_w == 0 {
            let mut frame = AVFrame::new();
            frame.format = 11;
            frame.buf[1] = Some(AVBuffer::from_bytes(&[0u8; 1024]));
            frame.linesize[1] = 1024;
            return Ok(Some(frame));
        }
        let mut palette = vec![0u8; 1024];
        for i in 0..256 {
            palette[i * 4..i * 4 + 4].copy_from_slice(&pal[i].to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.format = 11;
        frame.width = frame_w;
        frame.height = frame_h;
        frame.buf[0] = Some(AVBuffer::from_bytes(&frames_bitmap));
        frame.buf[1] = Some(AVBuffer::from_bytes(&palette));
        frame.linesize[0] = frame_w;
        frame.linesize[1] = 1024;
        Ok(Some(frame))
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 3 {
            return Err(-1);
        }
        let mut p = 0usize;
        let mut result: Option<AVFrame> = None;
        let mut got = false;
        while p < data.len() {
            let seg_type = data[p];
            p += 1;
            if p + 2 > data.len() {
                break;
            }
            let seg_len = be16(data, &mut p) as usize;
            if seg_type != 0x80 && seg_len > data.len() - p {
                break;
            }
            let body_end = (p + seg_len).min(data.len());
            let body = &data[p..body_end];
            match seg_type {
                0x14 => {
                    self.parse_palette(body)?;
                }
                0x15 => {
                    self.parse_object(body)?;
                }
                0x16 => {
                    self.parse_presentation(body)?;
                }
                0x80 => {
                    if got {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if let Some(f) = self.display_frame()? {
                        result = Some(f);
                        got = true;
                    }
                }
                _ => {}
            }
            p = body_end;
        }
        Ok(result)
    }
}

impl Decoder for PgsSubDecoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.opened = true;
        Ok(())
    }
    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                self.flush_cache();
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
        AV_CODEC_ID_HDMV_PGS_SUBTITLE
    }
    fn name(&self) -> &'static str {
        "pgssub"
    }
}
