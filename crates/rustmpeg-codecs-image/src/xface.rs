//! X-face decoder — port of `libavcodec/xfacedec.c` + `xface.c`
//! big-int arithmetic and guess tables (48x48 MONOWHITE).

use crate::xface_tables::*;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XFACE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_MONOWHITE;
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

// ---------------------------------------------------------------------------
// Encoder (libavcodec/xfaceenc.c + shared xface.c helpers)
// ---------------------------------------------------------------------------

fn all_same(bitmap: &[u8], w: usize, h: usize) -> bool {
    let val = bitmap[0];
    for row in 0..h {
        for x in 0..w {
            if bitmap[row * XW + x] != val {
                return false;
            }
        }
    }
    true
}

fn all_black(bitmap: &[u8], w: usize, h: usize) -> bool {
    if w > 3 {
        let w = w / 2;
        let h = h / 2;
        all_black(bitmap, w, h)
            && all_black(&bitmap[w..], w, h)
            && all_black(&bitmap[XW * h..], w, h)
            && all_black(&bitmap[XW * h + w..], w, h)
    } else {
        // at least one pixel in the 2x2 grid is non-zero
        let px = |i: usize| bitmap.get(i).copied().unwrap_or(0);
        px(0) != 0 || px(1) != 0 || px(XW) != 0 || px(XW + 1) != 0
    }
}

fn all_white(bitmap: &[u8], w: usize, h: usize) -> bool {
    bitmap[0] == 0 && all_same(bitmap, w, h)
}

fn push_greys(pq: &mut Vec<(u8, u8)>, bitmap: &[u8], w: usize, h: usize) {
    if w > 3 {
        let w = w / 2;
        let h = h / 2;
        push_greys(pq, bitmap, w, h);
        push_greys(pq, &bitmap[w..], w, h);
        push_greys(pq, &bitmap[XW * h..], w, h);
        push_greys(pq, &bitmap[XW * h + w..], w, h);
    } else {
        let idx = bitmap[0] as usize
            + 2 * bitmap[1] as usize
            + 4 * bitmap[XW] as usize
            + 8 * bitmap[XW + 1] as usize;
        pq.push(PROB_2X2[idx]);
    }
}

fn encode_block(bitmap: &[u8], w: usize, h: usize, level: usize, pq: &mut Vec<(u8, u8)>) {
    if all_white(bitmap, w, h) {
        pq.push(PROB_PER_LEVEL[level][2]); // XFACE_COLOR_WHITE
    } else if all_black(bitmap, w, h) {
        pq.push(PROB_PER_LEVEL[level][0]); // XFACE_COLOR_BLACK
        push_greys(pq, bitmap, w, h);
    } else {
        pq.push(PROB_PER_LEVEL[level][1]); // XFACE_COLOR_GREY
        let w = w / 2;
        let h = h / 2;
        encode_block(bitmap, w, h, level + 1, pq);
        encode_block(&bitmap[w..], w, h, level + 1, pq);
        encode_block(&bitmap[h * XW..], w, h, level + 1, pq);
        encode_block(&bitmap[w + h * XW..], w, h, level + 1, pq);
    }
}

/// `ff_xface_generate_face(dst, src)` for the encoder: dst is the mutable
/// bitmap, src its pristine copy (the decoder variant reads dst in place).
fn generate_face_enc(dst: &mut [u8], src: &[u8]) {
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
                        k = 2 * k + src[l as usize + m as usize * XW] as usize;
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
            dst[h] ^= g;
        }
    }
}

fn push_integer(b: &mut BigInt, prange: (u8, u8)) {
    let r = b.div(prange.0);
    b.mul(0);
    b.add(r.wrapping_add(prange.1));
}

/// X-face encoder (`libavcodec/xfaceenc.c`): 48x48 MONOWHITE -> printable
/// big-integer string terminated by `\n\0`.
#[derive(Debug, Default)]
pub struct XfaceEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl XfaceEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `xface_encode_frame`.
    fn encode(&self, frame: &AVFrame) -> Result<Vec<u8>, i32> {
        let ls = frame.linesize[0];
        if ls <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ls = ls as usize;
        let plane = frame.plane(0);
        let rowbytes = XW / 8;
        if (XH - 1)
            .checked_mul(ls)
            .and_then(|v| v.checked_add(rowbytes))
            .map_or(true, |e| e > plane.len())
        {
            return Err(AVERROR_INVALIDDATA);
        }

        // convert image from MONOWHITE to a 1=black 0=white bitmap
        let mut bitmap = vec![0u8; XW * XH];
        let mut i = 0usize;
        let mut j = 0usize;
        let mut bufrow = 0usize;
        loop {
            for k in 0..8 {
                bitmap[i] = (plane[bufrow * ls + j] >> (7 - k)) & 1;
                i += 1;
            }
            j += 1;
            if j == rowbytes {
                bufrow += 1;
                j = 0;
            }
            if i >= XW * XH {
                break;
            }
        }

        let bitmap_copy = bitmap.clone();
        generate_face_enc(&mut bitmap, &bitmap_copy);

        let mut pq: Vec<(u8, u8)> = Vec::new();
        for oy in [0usize, 16, 32] {
            for ox in [0usize, 16, 32] {
                encode_block(&bitmap[oy * XW + ox..], 16, 16, 0, &mut pq);
            }
        }

        let mut b = BigInt::new();
        while let Some(p) = pq.pop() {
            push_integer(&mut b, p);
        }

        // write the inverted big integer as printable digits
        let mut intbuf: Vec<u8> = Vec::new();
        while b.nb > 0 {
            let r = b.div(XFACE_PRINTS);
            intbuf.push(r + XFACE_FIRST_PRINT);
        }
        let mut out: Vec<u8> = intbuf.iter().rev().copied().collect();
        out.push(b'\n');
        out.push(0);
        Ok(out)
    }
}

/// `XFACE_PRINTS` = '~' - '!' + 1 = 94 and `XFACE_FIRST_PRINT` = '!'.
const XFACE_PRINTS: u8 = 94;
const XFACE_FIRST_PRINT: u8 = b'!';

impl Encoder for XfaceEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if (par.width != 0 || par.height != 0)
            && (par.width != XW as i32 || par.height != XH as i32)
        {
            return Err(-22);
        }
        if par.format != AV_PIX_FMT_MONOWHITE {
            return Err(-22);
        }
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
        AV_CODEC_ID_XFACE
    }

    fn name(&self) -> &'static str {
        "xface"
    }
}
