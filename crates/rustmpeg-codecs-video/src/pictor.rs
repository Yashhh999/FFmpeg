//! Pictor/PC Paint decoder — port of `libavcodec/pictordec.c`
//! (PAL8 output, planar bit-plane RLE with bottom-up rows).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PICTOR;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const CGA_PALETTE: [u32; 16] = [
    0xFF000000, 0xFF0000AA, 0xFF00AA00, 0xFF00AAAA, 0xFFAA0000, 0xFFAA00AA, 0xFFAA5500, 0xFFAAAAAA,
    0xFF555555, 0xFF5555FF, 0xFF55FF55, 0xFF55FFFF, 0xFFFF5555, 0xFFFF55FF, 0xFFFFFF55, 0xFFFFFFFF,
];

const EGA_PALETTE: [u32; 64] = [
    0xFF000000, 0xFF0000AA, 0xFF00AA00, 0xFF00AAAA, 0xFFAA0000, 0xFFAA00AA, 0xFFAAAA00, 0xFFAAAAAA,
    0xFF000055, 0xFF0000FF, 0xFF00AA55, 0xFF00AAFF, 0xFFAA0055, 0xFFAA00FF, 0xFFAAAA55, 0xFFAAAAFF,
    0xFF005500, 0xFF0055AA, 0xFF00FF00, 0xFF00FFAA, 0xFFAA5500, 0xFFAA55AA, 0xFFAAFF00, 0xFFAAFFAA,
    0xFF005555, 0xFF0055FF, 0xFF00FF55, 0xFF00FFFF, 0xFFAA5555, 0xFFAA55FF, 0xFFAAFF55, 0xFFAAFFFF,
    0xFF550000, 0xFF5500AA, 0xFF55AA00, 0xFF55AAAA, 0xFFFF0000, 0xFFFF00AA, 0xFFFFAA00, 0xFFFFAAAA,
    0xFF550055, 0xFF5500FF, 0xFF55AA55, 0xFF55AAFF, 0xFFFF0055, 0xFFFF00FF, 0xFFFFAA55, 0xFFFFAAFF,
    0xFF555500, 0xFF5555AA, 0xFF55FF00, 0xFF55FFAA, 0xFFFF5500, 0xFFFF55AA, 0xFFFFFF00, 0xFFFFFFAA,
    0xFF555555, 0xFF5555FF, 0xFF55FF55, 0xFF55FFFF, 0xFFFF5555, 0xFFFF55FF, 0xFFFFFF55, 0xFFFFFFFF,
];

const CGA_MODE45: [[usize; 4]; 6] = [
    [0, 3, 5, 7],
    [0, 2, 4, 6],
    [0, 3, 4, 7],
    [0, 11, 13, 15],
    [0, 10, 12, 14],
    [0, 11, 12, 15],
];

fn le16(d: &[u8], o: usize) -> i32 {
    i16::from_le_bytes([d[o], d[o + 1]]) as i32
}

/// Pictor decoder.
#[derive(Debug)]
pub struct PictorDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for PictorDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl PictorDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn picmemset_8bpp(&self, plane: &mut [u8], w: usize, h: usize, value: u8, run_in: usize, x: &mut i32, y: &mut i32) {
        let mut run = run_in as i64;
        while run > 0 {
            let yy = *y;
            if yy < 0 {
                break;
            }
            let base = yy as usize * w;
            if *x as usize + run as usize >= w {
                let n = w - *x as usize;
                for i in 0..n {
                    plane[base + *x as usize + i] = value;
                }
                run -= n as i64;
                *x = 0;
                *y -= 1;
                if *y < 0 {
                    break;
                }
            } else {
                for i in 0..run as usize {
                    plane[base + *x as usize + i] = value;
                }
                *x += run as i32;
                break;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn picmemset(
        &self,
        plane: &mut [u8],
        w: usize,
        h: usize,
        nb_planes: usize,
        value_in: u32,
        run_in: usize,
        x: &mut i32,
        y: &mut i32,
        plane_no: &mut usize,
        bits_per_plane: usize,
    ) {
        let shift = *plane_no * bits_per_plane;
        let mut mask: u32 = (((1u32 << bits_per_plane) - 1) << shift) as u32;
        let mut xl = *x;
        let mut yl = *y;
        let mut planel = *plane_no;
        let pixels_per_value = 8 / bits_per_plane;
        let mut value = value_in << shift;
        let mut run = run_in as i64;
        'outer: while run > 0 {
            let mut j = 8i32 - bits_per_plane as i32;
            while j >= 0 {
                let d = yl as usize * w + xl as usize;
                plane[d] |= ((value >> j) & mask) as u8;
                xl += 1;
                while xl as usize == w {
                    yl -= 1;
                    xl = 0;
                    if yl < 0 {
                        yl = h as i32 - 1;
                        planel += 1;
                        if planel >= nb_planes {
                            break 'outer;
                        }
                        value <<= bits_per_plane;
                        mask <<= bits_per_plane;
                    }
                }
                j -= bits_per_plane as i32;
            }
            run -= 1;
        }
        *x = xl;
        *y = yl;
        *plane_no = planel;
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 11 {
            return Err(AVERROR_INVALIDDATA);
        }
        if le16(data, 0) != 0x1234 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = le16(data, 2) as usize;
        let h = le16(data, 4) as usize;
        let tmp = data[10];
        let bits_per_plane = (tmp & 0xF) as usize;
        let nb_planes = ((tmp >> 4) + 1) as usize;
        let bpp = bits_per_plane * nb_planes;
        if bits_per_plane > 8 || bpp < 1 || bpp > 32 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let mut pos = 11usize;
        let (etype, esize): (i32, usize) = if data.get(pos).copied() == Some(0xFF) || bpp == 1 || bpp == 4 || bpp == 8 {
            pos += 2;
            if pos + 4 > data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let et = le16(data, pos);
            let es = le16(data, pos + 2) as usize;
            pos += 4;
            if data.len() - pos < es {
                return Err(AVERROR_INVALIDDATA);
            }
            (et, es)
        } else {
            (-1, 0)
        };
        if w == 0 || h == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() - pos < w * h / 65535 * 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut plane = vec![0u8; w * h];
        let mut palette = [0u32; 256];
        let pos_after_pal = pos + esize;
        let npal: usize;
        if etype == 1 && esize > 1 && data[pos] < 6 {
            let idx = data[pos] as usize;
            pos += 1;
            npal = 4;
            for i in 0..npal {
                palette[i] = CGA_PALETTE[CGA_MODE45[idx][i]];
            }
        } else if etype == 2 {
            npal = esize.min(16);
            for i in 0..npal {
                palette[i] = CGA_PALETTE[(data[pos] as usize).min(15)];
                pos += 1;
            }
        } else if etype == 3 {
            npal = esize.min(16);
            for i in 0..npal {
                palette[i] = EGA_PALETTE[(data[pos] as usize).min(63)];
                pos += 1;
            }
        } else if etype == 4 || etype == 5 {
            npal = (esize / 3).min(256);
            for i in 0..npal {
                let pal = ((data[pos] as u32) << 16) | ((data[pos + 1] as u32) << 8) | data[pos + 2] as u32;
                pos += 3;
                palette[i] = (pal << 2) | 0xFF00_0000 | ((pal << 2) >> 6 & 0x0303_03);
            }
        } else if bpp == 1 {
            npal = 2;
            palette[0] = 0xFF00_0000;
            palette[1] = 0xFFFF_FFFF;
        } else if bpp == 2 {
            npal = 4;
            for i in 0..npal {
                palette[i] = CGA_PALETTE[CGA_MODE45[0][i]];
            }
        } else {
            npal = 16;
            palette[..16].copy_from_slice(&CGA_PALETTE);
        }
        let _ = npal;
        pos = pos_after_pal;

        let mut y: i32 = h as i32 - 1;
        if pos + 2 <= data.len() && le16(data, pos) != 0 {
            let mut x: i32 = 0;
            let mut plane_no = 0usize;
            let mut val: u8 = 0;
            while data.len() - pos >= 6 {
                let t1 = data.len() - pos;
                let t2 = le16(data, pos) as usize;
                let stop_size = t1 - t1.min(t2);
                pos += 4; // uncompressed size (2) + marker setup below
                // upstream: skip uncompressed-size field (already in the 4
                // above? No: get_le16 t2, skip 2, marker=byte) -> total 5.
                // Recompute: we consumed 4; marker is next byte.
                let marker = data[pos];
                pos += 1;
                while plane_no < nb_planes && data.len() - pos > stop_size {
                    let mut run: usize = 1;
                    val = data[pos];
                    pos += 1;
                    if val == marker {
                        run = data[pos] as usize;
                        pos += 1;
                        if run == 0 {
                            run = le16(data, pos) as usize;
                            pos += 2;
                        }
                        val = data[pos];
                        pos += 1;
                    }
                    if bits_per_plane == 8 {
                        self.picmemset_8bpp(&mut plane, w, h, val, run, &mut x, &mut y);
                        if y < 0 {
                            break;
                        }
                    } else {
                        self.picmemset(&mut plane, w, h, nb_planes, val as u32, run, &mut x, &mut y, &mut plane_no, bits_per_plane);
                    }
                }
                if y < 0 {
                    break;
                }
            }
            if nb_planes - plane_no > 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            if plane_no < nb_planes && x < w as i32 {
                let run = ((y + 1) as usize) * w - x as usize;
                if bits_per_plane == 8 {
                    self.picmemset_8bpp(&mut plane, w, h, val, run, &mut x, &mut y);
                } else {
                    let r = run / (8 / bits_per_plane);
                    self.picmemset(&mut plane, w, h, nb_planes, val as u32, r, &mut x, &mut y, &mut plane_no, bits_per_plane);
                }
            }
        } else {
            // raw mode: copy rows bottom-up (le16 flag consumed upstream
            // by the get_le16 check itself)
            pos += 2;
            while y >= 0 && pos < data.len() {
                let n = w.min(data.len() - pos);
                plane[y as usize * w..y as usize * w + n].copy_from_slice(&data[pos..pos + n]);
                pos += w;
                y -= 1;
            }
        }

        let mut pal_bytes = vec![0u8; 1024];
        for (i, v) in palette.iter().enumerate() {
            pal_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = w as i32;
        frame.height = h as i32;
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal_bytes));
        Ok(frame)
    }
}

impl Decoder for PictorDecoder {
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
        AV_CODEC_ID_PICTOR
    }

    fn name(&self) -> &'static str {
        "pictor"
    }
}
