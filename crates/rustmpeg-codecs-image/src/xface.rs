//! X-face decoder — port of `libavcodec/xfacedec.c` + `xface.c`
//! big-int arithmetic and guess tables (48x48 MONOWHITE).

use crate::xface_tables::*;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XFACE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const XW: usize = 48;
const XH: usize = 48;
const WORDMASK: u16 = 0xFF;
const MAX_WORDS: usize = 546;

#[derive(Clone)]
struct BigInt {
    nb: usize,
    words: [u8; MAX_WORDS],
}

impl BigInt {
    fn new() -> Self {
        Self { nb: 0, words: [0; MAX_WORDS] }
    }
    fn add(&mut self, a_in: u8) {
        let mut a = (a_in & 0xFF) as u16;
        if a == 0 {
            return;
        }
        let mut i = 0;
        while i < self.nb && a != 0 {
            a += self.words[i] as u16;
            self.words[i] = (a & WORDMASK) as u8;
            i += 1;
            a >>= 8;
        }
        if i == self.nb && a != 0 {
            self.words[i] = (a & WORDMASK) as u8;
            self.nb += 1;
        }
    }
    fn div(&mut self, a_in: u8) -> u8 {
        let a = (a_in & 0xFF) as u16;
        if a == 1 || self.nb == 0 {
            return 0;
        }
        if a == 0 {
            // shift right one word
            let r = self.words[0];
            self.nb -= 1;
            for i in 0..self.nb {
                self.words[i] = self.words[i + 1];
            }
            self.words[self.nb] = 0;
            return r;
        }
        let mut c: u16 = 0;
        let mut i = self.nb;
        while i > 0 {
            i -= 1;
            c = (c << 8) + self.words[i] as u16;
            let d = c / a;
            c %= a;
            self.words[i] = (d & WORDMASK) as u8;
        }
        if self.nb > 0 && self.words[self.nb - 1] == 0 {
            self.nb -= 1;
        }
        c as u8
    }
    fn mul(&mut self, a_in: u8) {
        let a = (a_in & 0xFF) as u16;
        if a == 1 || self.nb == 0 {
            return;
        }
        if a == 0 {
            // shift left one word
            let mut i = self.nb;
            self.nb += 1;
            while i > 0 {
                i -= 1;
                self.words[i + 1] = self.words[i];
            }
            self.words[0] = 0;
            return;
        }
        let mut c: u16 = 0;
        let mut i = 0;
        while i < self.nb {
            c += (self.words[i] as u16) * a;
            self.words[i] = (c & WORDMASK) as u8;
            i += 1;
            c >>= 8;
        }
        if c != 0 {
            self.words[self.nb] = (c & WORDMASK) as u8;
            self.nb += 1;
        }
    }
}

// (range, offset) per upstream ProbRange {range, offset}
const PROB_PER_LEVEL: [[(u8, u8); 3]; 4] = [
    [(1, 255), (251, 0), (4, 251)],
    [(1, 255), (200, 0), (55, 200)],
    [(33, 223), (159, 0), (64, 159)],
    [(131, 0), (0, 0), (125, 131)],
];
const PROB_2X2: [(u8, u8); 16] = [
    (0, 0), (38, 0), (38, 38), (13, 152),
    (38, 76), (13, 165), (13, 178), (6, 230),
    (38, 114), (13, 191), (13, 204), (6, 236),
    (13, 217), (6, 242), (5, 248), (3, 253),
];

fn pop_integer(b: &mut BigInt, pranges: &[(u8, u8)]) -> usize {
    let r = b.div(0) as i32;
    let mut i = 0usize;
    while (r as i32) < pranges[i].1 as i32
        || r >= pranges[i].0 as i32 + pranges[i].1 as i32
    {
        i += 1;
    }
    b.mul(pranges[i].0);
    b.add((r - pranges[i].1 as i32) as u8);
    i
}

fn pop_greys(b: &mut BigInt, bitmap: &mut [u8], off: usize, w: usize, h: usize) {
    if w > 3 {
        let (w, h) = (w / 2, h / 2);
        pop_greys(b, bitmap, off, w, h);
        pop_greys(b, bitmap, off + w, w, h);
        pop_greys(b, bitmap, off + XW * h, w, h);
        pop_greys(b, bitmap, off + XW * h + w, w, h);
    } else {
        let wv = pop_integer(b, &PROB_2X2);
        if wv & 1 != 0 {
            bitmap[off] = 1;
        }
        if wv & 2 != 0 {
            bitmap[off + 1] = 1;
        }
        if wv & 4 != 0 {
            bitmap[off + XW] = 1;
        }
        if wv & 8 != 0 {
            bitmap[off + XW + 1] = 1;
        }
    }
}

fn decode_block(b: &mut BigInt, bitmap: &mut [u8], off: usize, w: usize, h: usize, level: usize) {
    match pop_integer(b, &PROB_PER_LEVEL[level]) {
        2 => {}
        0 => pop_greys(b, bitmap, off, w, h),
        _ => {
            let (w, h) = (w / 2, h / 2);
            decode_block(b, bitmap, off, w, h, level + 1);
            decode_block(b, bitmap, off + w, w, h, level + 1);
            decode_block(b, bitmap, off + h * XW, w, h, level + 1);
            decode_block(b, bitmap, off + w + h * XW, w, h, level + 1);
        }
    }
}

fn generate_face(bitmap: &mut [u8]) {
    // upstream passes dst == src: guesses read the mutating buffer
    // (already-guessed pixels above/left feed later guesses).
    let src = bitmap.to_vec();
    let _ = &src;
    for j in 0..XH {
        for i in 0..XW {
            let h = i + j * XW;
            let mut k: usize = 0;
            for l in (i as i32 - 2)..=(i as i32 + 2) {
                for m in (j as i32 - 2)..=(j as i32) {
                    if l <= 0 || (l >= i as i32 && m == j as i32) {
                        continue;
                    }
                    if l <= XW as i32 && m > 0 {
                        k = 2 * k + bitmap[l as usize + m as usize * XW] as usize;
                    }
                }
            }
            let bit = |table: &[u8]| -> u8 { (table[k >> 3] >> (7 - (k & 7))) & 1 };
            let g: u8 = match (i, j) {
                (1, 1) => bit(&G_22),
                (1, 2) => bit(&G_21),
                (1, _) => bit(&G_20),
                (2, 1) => bit(&G_12),
                (2, 2) => bit(&G_11),
                (2, _) => bit(&G_10),
                (47, 1) => bit(&G_42),
                (47, 2) => bit(&G_41),
                (47, _) => bit(&G_40),
                (48, 1) => bit(&G_32),
                (48, 2) => bit(&G_31),
                (48, _) => bit(&G_30),
                (_, 1) => bit(&G_02),
                (_, 2) => bit(&G_01),
                _ => bit(&G_00),
            };
            bitmap[h] ^= g;
        }
    }
}

/// XFACE decoder.
#[derive(Debug)]
pub struct XfaceDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for XfaceDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl XfaceDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut b = BigInt::new();
        let mut k = 0usize;
        for &ch in data.iter() {
            if ch == 0 {
                break;
            }
            if !(33..=126).contains(&ch) {
                continue;
            }
            k += 1;
            if k > 666 {
                break;
            }
            b.mul(94);
            b.add(ch - 33);
        }
        let mut bitmap = vec![0u8; XW * XH];
        for (ox, oy) in [(0, 0), (16, 0), (32, 0), (0, 16), (16, 16), (32, 16), (0, 32), (16, 32), (32, 32)] {
            decode_block(&mut b, &mut bitmap, oy * XW + ox, 16, 16, 0);
        }
        generate_face(&mut bitmap);
        // pack bits MSB-first per byte (upstream conversion loop)
        let mut plane = vec![0u8; (XW / 8) * XH];
        for i in 0..XW * XH {
            let byte_idx = (i / 8) ;
            let row = i / XW;
            let colbyte = (i % XW) / 8;
            let o = row * (XW / 8) + colbyte;
            let _ = byte_idx;
            plane[o] |= bitmap[i] << (7 - (i % 8));
        }
        let mut frame = AVFrame::new();
        frame.format = 9; // MONOWHITE
        frame.width = XW as i32;
        frame.height = XH as i32;
        frame.linesize[0] = (XW / 8) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for XfaceDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if (par.width != 0 || par.height != 0) && (par.width != XW as i32 || par.height != XH as i32) {
            return Err(-22);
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
        AV_CODEC_ID_XFACE
    }

    fn name(&self) -> &'static str {
        "xface"
    }
}
