//! QPEG codec - port of `libavcodec/qpeg.c` (release/9.1).
//!
//! PAL8 output with an intra decoder (bottom-up runs/copies) and a
//! delta-frame decoder with optional motion compensation.  The previous
//! frame is kept as reference across packets.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_QPEG;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::frame::frame_flag;
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// Bounds-checked byte reader (past-the-end = 0, like the packet padding).
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn get_u8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    /// `bytestream2_get_buffer`: copies what is available; returns the count.
    fn get_buffer(&mut self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(self.left());
        dst[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        n
    }
}

const QPEG_TABLE_H: [u8; 16] = [
    0x00, 0x20, 0x20, 0x20, 0x18, 0x10, 0x10, 0x20, 0x10, 0x08, 0x18, 0x08, 0x08, 0x18, 0x10, 0x04,
];
const QPEG_TABLE_W: [u8; 16] = [
    0x00, 0x20, 0x18, 0x08, 0x18, 0x10, 0x20, 0x10, 0x08, 0x10, 0x20, 0x20, 0x08, 0x10, 0x18, 0x04,
];

#[derive(Debug)]
pub struct QpegDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: usize,
    height: usize,
    pal: [u32; 256],
    /// Previous decoded frame (upstream `QpegContext.ref`).
    ref_plane: Option<Vec<u8>>,
}

impl Default for QpegDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            pal: [0; 256],
            ref_plane: None,
        }
    }
}

impl QpegDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_intra(&mut self, gb: &mut ByteReader, plane: &mut [u8], stride: usize) {
        let width = self.width as i64;
        let mut filled: i64 = 0;
        let mut rows_to_go: i64 = self.height as i64;
        let mut row: i64 = self.height as i64 - 1;
        let mut scratch = vec![0u8; self.width];

        while gb.left() > 0 && rows_to_go > 0 {
            let code = gb.get_u8() as i32;
            let mut run: i64 = 0;
            let mut copy: i64 = 0;
            if code == 0xFC {
                break;
            }
            if code >= 0xF8 {
                let c0 = gb.get_u8() as i64;
                let c1 = gb.get_u8() as i64;
                run = (((code & 0x7) as i64) << 16) + (c0 << 8) + c1 + 2;
            } else if code >= 0xF0 {
                let c0 = gb.get_u8() as i64;
                run = (((code & 0xF) as i64) << 8) + c0 + 2;
            } else if code >= 0xE0 {
                run = ((code & 0x1F) as i64) + 2;
            } else if code >= 0xC0 {
                let c0 = gb.get_u8() as i64;
                let c1 = gb.get_u8() as i64;
                copy = (((code & 0x3F) as i64) << 16) + (c0 << 8) + c1 + 1;
            } else if code >= 0x80 {
                let c0 = gb.get_u8() as i64;
                copy = (((code & 0x7F) as i64) << 8) + c0 + 1;
            } else {
                copy = code as i64 + 1;
            }

            if run != 0 {
                let p = gb.get_u8();
                let mut i: i64 = 0;
                while i < run {
                    let step = (run - i).min(width - filled);
                    if step > 0 && row >= 0 && row < self.height as i64 {
                        let base = row as usize * stride + filled as usize;
                        let end = (base + step as usize).min(plane.len());
                        if base < end {
                            plane[base..end].fill(p);
                        }
                    }
                    filled += step;
                    i += step - 1;
                    if filled >= width {
                        filled = 0;
                        row -= 1;
                        rows_to_go -= 1;
                        while run - i > width && rows_to_go > 0 {
                            if row >= 0 && row < self.height as i64 {
                                let base = row as usize * stride;
                                let end = (base + width as usize).min(plane.len());
                                if base < end {
                                    plane[base..end].fill(p);
                                }
                            }
                            row -= 1;
                            rows_to_go -= 1;
                            i += width;
                        }
                        if rows_to_go <= 0 {
                            break;
                        }
                    }
                    i += 1;
                }
            } else {
                if (gb.left() as i64) < copy {
                    copy = gb.left() as i64;
                }
                while copy > 0 {
                    let step = copy.min(width - filled);
                    if row >= 0 && row < self.height as i64 {
                        let base = row as usize * stride + filled as usize;
                        let n = gb.get_buffer(&mut scratch[..step as usize]);
                        let end = (base + n).min(plane.len());
                        if base < end {
                            plane[base..end].copy_from_slice(&scratch[..end - base]);
                        }
                    } else {
                        gb.get_buffer(&mut scratch[..step as usize]);
                    }
                    filled += step;
                    copy -= step;
                    if filled >= width {
                        filled = 0;
                        row -= 1;
                        rows_to_go -= 1;
                        if rows_to_go <= 0 {
                            break;
                        }
                    }
                }
            }
        }
    }

    fn get_plane<'a>(plane: &'a [u8], ref_plane: Option<&'a [u8]>, own: bool, idx: isize) -> u8 {
        if idx < 0 {
            return 0;
        }
        let src = if own { plane } else { ref_plane.unwrap_or(&[]) };
        src.get(idx as usize).copied().unwrap_or(0)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_inter(
        &mut self,
        gb: &mut ByteReader,
        plane: &mut [u8],
        stride: usize,
        delta: i32,
        ctable: &[u8; 128],
        ref_plane: Option<&[u8]>,
    ) {
        let width = self.width as i64;
        let height_total = self.height as i64;
        let stride_i = stride as i64;
        let own_ref = ref_plane.is_none();
        if let Some(r) = ref_plane {
            // copy previous frame, row by row (width bytes)
            for i in 0..self.height {
                let d = i * stride;
                let n = self.width.min(r.len().saturating_sub(d)).min(plane.len().saturating_sub(d));
                plane[d..d + n].copy_from_slice(&r[d..d + n]);
            }
        }

        let mut filled: i64 = 0;
        let orig_height = height_total;
        let mut height = height_total - 1;

        while gb.left() > 0 && height >= 0 {
            let mut code = gb.get_u8() as i32;

            if delta != 0 {
                while gb.left() > 0 && (code & 0xF0) == 0xF0 {
                    if delta == 1 {
                        let me_idx = (code & 0xF) as usize;
                        let me_w = QPEG_TABLE_W[me_idx] as i64;
                        let me_h = QPEG_TABLE_H[me_idx] as i64;
                        let corr = gb.get_u8();
                        let mut val = (corr >> 4) as i32;
                        if val > 7 {
                            val -= 16;
                        }
                        let me_x = val as i64;
                        let mut val = (corr & 0xF) as i32;
                        if val > 7 {
                            val -= 16;
                        }
                        let me_y = val as i64;

                        if me_x + filled < 0
                            || me_x + me_w + filled > width
                            || height - me_y - me_h < 0
                            || height - me_y >= orig_height
                            || filled + me_w > width
                            || height - me_h < 0
                        {
                            // bogus motion vector: upstream logs and skips
                        } else {
                            for j in 0..me_h {
                                for i in 0..me_w {
                                    let dst_idx = (height - j) * stride_i + filled + i;
                                    let src_idx = (height - me_y - j) * stride_i + filled + me_x + i;
                                    let v = Self::get_plane(plane, ref_plane, own_ref, src_idx as isize);
                                    if dst_idx >= 0 {
                                        if let Some(p) = plane.get_mut(dst_idx as usize) {
                                            *p = v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    code = gb.get_u8() as i32;
                }
            }

            if code == 0xE0 {
                break;
            }
            if code > 0xE0 {
                let p = gb.get_u8();
                let n = code & 0x1F;
                for _ in 0..=n {
                    if height >= 0 && filled < width {
                        let idx = height * stride_i + filled;
                        if let Some(q) = plane.get_mut(idx as usize) {
                            *q = p;
                        }
                    }
                    filled += 1;
                    if filled >= width {
                        filled = 0;
                        height -= 1;
                        if height < 0 {
                            break;
                        }
                    }
                }
            } else if code >= 0xC0 {
                let n = code & 0x1F;
                if n + 1 > gb.left() as i32 {
                    break;
                }
                for _ in 0..=n {
                    let b = gb.get_u8();
                    if height >= 0 && filled < width {
                        let idx = height * stride_i + filled;
                        if let Some(q) = plane.get_mut(idx as usize) {
                            *q = b;
                        }
                    }
                    filled += 1;
                    if filled >= width {
                        filled = 0;
                        height -= 1;
                        if height < 0 {
                            break;
                        }
                    }
                }
            } else if code >= 0x80 {
                let code = code & 0x3F;
                let skip = if code == 0 {
                    gb.get_u8() as i64 + 64
                } else if code == 1 {
                    gb.get_u8() as i64 + 320
                } else {
                    code as i64
                };
                filled += skip;
                while filled >= width {
                    filled -= width;
                    height -= 1;
                    if height < 0 {
                        break;
                    }
                }
            } else {
                if code != 0 {
                    let v = ctable[(code & 0x7F) as usize];
                    if height >= 0 && filled < width {
                        let idx = height * stride_i + filled;
                        if let Some(q) = plane.get_mut(idx as usize) {
                            *q = v;
                        }
                    }
                }
                filled += 1;
                if filled >= width {
                    filled = 0;
                    height -= 1;
                }
            }
        }
    }

    fn decode_frame_inner(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let data = pkt.data();
        if data.len() < 0x86 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = ByteReader::new(data);
        let mut ctable = [0u8; 128];
        let _ = gb.get_u8();
        let _ = gb.get_u8();
        let _ = gb.get_u8();
        let _ = gb.get_u8();
        for c in &mut ctable {
            *c = gb.get_u8();
        }
        let _ = gb.get_u8();
        let delta = gb.get_u8() as i32;
        let intra = delta == 0x10;

        let stride = self.width;
        let mut plane = vec![0u8; stride * self.height];
        let ref_plane = self.ref_plane.clone();
        if intra {
            self.decode_intra(&mut gb, &mut plane, stride);
        } else {
            self.decode_inter(&mut gb, &mut plane, stride, delta, &ctable, ref_plane.as_deref());
        }

        // ff_copy_palette then memcpy to the frame palette plane.
        for (ty, bytes) in &pkt.side_data {
            if *ty == 5 && bytes.len() == 1024 {
                for i in 0..256 {
                    self.pal[i] = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                }
            }
        }

        let mut frame = AVFrame::new();
        frame.width = self.width as i32;
        frame.height = self.height as i32;
        frame.format = AV_PIX_FMT_PAL8;
        frame.linesize[0] = stride as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        let mut pal = Vec::with_capacity(1024);
        for v in self.pal {
            pal.extend_from_slice(&v.to_le_bytes());
        }
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        if intra {
            frame.flags |= frame_flag::KEY;
        }
        self.ref_plane = Some(plane);
        Ok(frame)
    }
}

impl Decoder for QpegDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width as usize;
        self.height = par.height as usize;
        // decode_flush: palette is the tail of extradata, alpha forced to FF.
        let pal_size = par.extradata.len().min(1024);
        if pal_size >= 4 {
            let pal_src = &par.extradata[par.extradata.len() - pal_size..];
            for i in 0..pal_size / 4 {
                let v = u32::from_le_bytes(pal_src[i * 4..i * 4 + 4].try_into().unwrap());
                self.pal[i] = 0xFF00_0000 | v;
            }
        }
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
                let f = self.decode_frame_inner(pkt)?;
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
        AV_CODEC_ID_QPEG
    }

    fn name(&self) -> &'static str {
        "qpeg"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn par(extra: Vec<u8>) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(0, AV_CODEC_ID_QPEG);
        p.width = 8;
        p.height = 8;
        p.extradata = extra;
        p
    }

    #[test]
    fn rejects_short_packet() {
        let mut d = QpegDecoder::new();
        d.open(&par(Vec::new())).unwrap();
        let p = AVPacket::new(&[0u8; 0x85]);
        assert_eq!(d.send_packet(Some(&p)).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn palette_comes_from_extradata_tail_with_forced_alpha() {
        let mut extra = vec![0u8; 1024];
        extra[0..4].copy_from_slice(&[1, 2, 3, 4]);
        let mut d = QpegDecoder::new();
        d.open(&par(extra)).unwrap();
        assert_eq!(d.pal[0], 0xFF03_0201);
    }

    #[test]
    fn intra_end_of_picture_yields_blank_frame() {
        let mut extra = vec![0u8; 1024];
        extra[0..4].copy_from_slice(&[9, 8, 7, 6]);
        let mut d = QpegDecoder::new();
        d.open(&par(extra)).unwrap();
        let mut pkt = vec![0u8; 4 + 128 + 1];
        pkt.push(0x10); // intra
        pkt.push(0xFC); // end of picture
        let p = AVPacket::new(&pkt);
        d.send_packet(Some(&p)).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.format, AV_PIX_FMT_PAL8);
        assert!(f.plane(0).iter().all(|&v| v == 0));
        assert_eq!(&f.plane(1)[..4], &[9, 8, 7, 0xFF]);
    }

    #[test]
    fn every_prefix_never_panics() {
        let mut pkt = vec![0u8; 4 + 128 + 1];
        pkt.push(0x10);
        pkt.extend_from_slice(&[0xE1, 0x55, 0xFC, 0xFF, 0x00, 0x00, 0x00, 0xC3, 0x04, 0x11]);
        let mut d = QpegDecoder::new();
        d.open(&par(vec![0u8; 1024])).unwrap();
        for cut in 0..=pkt.len() {
            let p = AVPacket::new(&pkt[..cut]);
            let _ = d.send_packet(Some(&p));
            let _ = d.receive_frame();
        }
    }
}
