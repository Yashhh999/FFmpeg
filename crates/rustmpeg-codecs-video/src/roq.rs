//! id RoQ video decoder — port of `libavcodec/roqvideodec.c` +
//! `roqvideo.c` apply_vector/motion helpers (YUVJ444P output).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ROQ;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUVJ444P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const ROQ_QUAD_CODEBOOK: u16 = 0x1002;
const ROQ_QUAD_VQ: u16 = 0x1011;

#[derive(Debug, Clone, Copy, Default)]
struct Cell {
    y: [u8; 4],
    u: u8,
    v: u8,
}

/// RoQ decoder.
#[derive(Debug)]
pub struct RoqDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    cb2x2: [Cell; 256],
    cb4x4: [[u8; 4]; 256],
    cur: Vec<Vec<u8>>,
    last: Vec<Vec<u8>>,
    have_last: bool,
}

impl Default for RoqDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            cb2x2: [Cell::default(); 256],
            cb4x4: [[0; 4]; 256],
            cur: Vec::new(),
            last: Vec::new(),
            have_last: false,
        }
    }
}

impl RoqDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn apply_vector_2x2(&mut self, x: usize, y: usize, cell: &Cell) {
        let w = self.width as usize;
        let (cy, cu, cv) = (cell.y, cell.u, cell.v);
        for r in 0..2 {
            for c in 0..2 {
                self.cur[0][(y + r) * w + x + c] = cy[r * 2 + c];
                self.cur[1][(y + r) * w + x + c] = cu;
                self.cur[2][(y + r) * w + x + c] = cv;
            }
        }
    }

    fn apply_vector_4x4(&mut self, x: usize, y: usize, cell: &Cell) {
        let w = self.width as usize;
        let (cy, cu, cv) = (cell.y, cell.u, cell.v);
        for r in 0..4 {
            for c in 0..4 {
                self.cur[0][(y + r) * w + x + c] = cy[(r / 2) * 2 + c / 2];
                self.cur[1][(y + r) * w + x + c] = cu;
                self.cur[2][(y + r) * w + x + c] = cv;
            }
        }
    }

    fn apply_motion(&mut self, x: usize, y: usize, dx: i32, dy: i32, sz: usize) {
        let (w, h) = (self.width as i32, self.height as i32);
        let mx = x as i32 + dx;
        let my = y as i32 + dy;
        if mx < 0 || mx > w - sz as i32 || my < 0 || my > h - sz as i32 {
            return;
        }
        if !self.have_last {
            return;
        }
        let (wu, hu) = (w as usize, h as usize);
        for cp in 0..3 {
            for r in 0..sz {
                let src = (my as usize + r) * wu + mx as usize;
                let dst = (y + r) * wu + x;
                self.cur[cp][dst..dst + sz].copy_from_slice(&self.last[cp][src..src + sz]);
            }
        }
        let _ = hu;
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        if self.cur.is_empty() {
            self.cur = vec![vec![0u8; w * h]; 3];
            self.last = vec![vec![0u8; w * h]; 3];
            self.have_last = false;
        }
        if self.have_last && self.cur.iter().all(|p| p.iter().all(|&b| b == 0)) {
            // frame-copy path not needed: cur holds previous frame after swap
        }
        let mut pos = 0usize;
        let mut chunk_size = 0usize;
        let mut chunk_arg = 0u16;
        // header chunks until QUAD_VQ
        loop {
            if data.len() - pos < 8 {
                break;
            }
            let chunk_id = u16::from_le_bytes([data[pos], data[pos + 1]]);
            chunk_size = u32::from_le_bytes(data[pos + 2..pos + 6].try_into().unwrap()) as usize;
            chunk_arg = u16::from_le_bytes([data[pos + 6], data[pos + 7]]);
            pos += 8;
            if chunk_id == ROQ_QUAD_VQ {
                break;
            }
            if chunk_id == ROQ_QUAD_CODEBOOK {
                let mut nv1 = (chunk_arg >> 8) as usize;
                if nv1 == 0 {
                    nv1 = 256;
                }
                let mut nv2 = (chunk_arg & 0xFF) as usize;
                if nv2 == 0 && nv1 * 6 < chunk_size {
                    nv2 = 256;
                }
                for i in 0..nv1 {
                    if pos + 6 > data.len() {
                        break;
                    }
                    self.cb2x2[i] = Cell {
                        y: [data[pos], data[pos + 1], data[pos + 2], data[pos + 3]],
                        u: data[pos + 4],
                        v: data[pos + 5],
                    };
                    pos += 6;
                }
                for i in 0..nv2 {
                    if pos + 4 > data.len() {
                        break;
                    }
                    self.cb4x4[i] = [data[pos], data[pos + 1], data[pos + 2], data[pos + 3]];
                    pos += 4;
                }
            }
        }
        let chunk_start = pos;
        let chunk_end = (chunk_start + chunk_size).min(data.len());
        let arg_hi = (chunk_arg >> 8) as i8 as i32;
        let arg_lo = (chunk_arg & 0xFF) as u8 as i8 as i32;

        let mut xpos = 0usize;
        let mut ypos = 0usize;
        let mut vqflg = 0u16;
        let mut vqflg_pos: i32 = -1;
        'outer: while pos < chunk_end {
            let mut yp = ypos;
            while yp < ypos + 16 {
                let mut xp = xpos;
                while xp < xpos + 16 {
                    if pos >= chunk_end {
                        break 'outer;
                    }
                    if vqflg_pos < 0 {
                        if pos + 2 > data.len() {
                            break 'outer;
                        }
                        vqflg = u16::from_le_bytes([data[pos], data[pos + 1]]);
                        pos += 2;
                        vqflg_pos = 7;
                    }
                    let vqid = (vqflg >> (vqflg_pos * 2)) & 0x3;
                    vqflg_pos -= 1;
                    match vqid {
                        0x00 => { /* MOT: keep */ }
                        0x01 => {
                            if pos >= data.len() {
                                break 'outer;
                            }
                            let byte = data[pos] as i32;
                            pos += 1;
                            let mx = 8 - (byte >> 4) - arg_hi;
                            let my = 8 - (byte & 0xF) - arg_lo;
                            self.apply_motion(xp, yp, mx, my, 8);
                        }
                        0x02 => {
                            if pos >= data.len() {
                                break 'outer;
                            }
                            let qcell = self.cb4x4[data[pos] as usize];
                            pos += 1;
                            let cells = [
                                self.cb2x2[qcell[0] as usize],
                                self.cb2x2[qcell[1] as usize],
                                self.cb2x2[qcell[2] as usize],
                                self.cb2x2[qcell[3] as usize],
                            ];
                            self.apply_vector_4x4(xp, yp, &cells[0]);
                            self.apply_vector_4x4(xp + 4, yp, &cells[1]);
                            self.apply_vector_4x4(xp, yp + 4, &cells[2]);
                            self.apply_vector_4x4(xp + 4, yp + 4, &cells[3]);
                        }
                        0x03 => {
                            for k in 0..4 {
                                let x = xp + if k & 1 != 0 { 4 } else { 0 };
                                let y = yp + if k & 2 != 0 { 4 } else { 0 };
                                if pos >= chunk_end {
                                    break 'outer;
                                }
                                if vqflg_pos < 0 {
                                    if pos + 2 > data.len() {
                                        break 'outer;
                                    }
                                    vqflg = u16::from_le_bytes([data[pos], data[pos + 1]]);
                                    pos += 2;
                                    vqflg_pos = 7;
                                }
                                let vqid2 = (vqflg >> (vqflg_pos * 2)) & 0x3;
                                vqflg_pos -= 1;
                                match vqid2 {
                                    0x00 => {}
                                    0x01 => {
                                        if pos >= data.len() {
                                            break 'outer;
                                        }
                                        let byte = data[pos] as i32;
                                        pos += 1;
                                        let mx = 8 - (byte >> 4) - arg_hi;
                                        let my = 8 - (byte & 0xF) - arg_lo;
                                        self.apply_motion(x, y, mx, my, 4);
                                    }
                                    0x02 => {
                                        if pos >= data.len() {
                                            break 'outer;
                                        }
                                        let qcell = self.cb4x4[data[pos] as usize];
                                        pos += 1;
                                        let cells = [
                                            self.cb2x2[qcell[0] as usize],
                                            self.cb2x2[qcell[1] as usize],
                                            self.cb2x2[qcell[2] as usize],
                                            self.cb2x2[qcell[3] as usize],
                                        ];
                                        self.apply_vector_2x2(x, y, &cells[0]);
                                        self.apply_vector_2x2(x + 2, y, &cells[1]);
                                        self.apply_vector_2x2(x, y + 2, &cells[2]);
                                        self.apply_vector_2x2(x + 2, y + 2, &cells[3]);
                                    }
                                    _ => {
                                        if pos + 4 > data.len() {
                                            break 'outer;
                                        }
                                        for (dx, dy) in [(0, 0), (2, 0), (0, 2), (2, 2)] {
                                            let cell = self.cb2x2[data[pos] as usize];
                                            pos += 1;
                                            self.apply_vector_2x2(x + dx, y + dy, &cell);
                                        }
                                    }
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                    xp += 8;
                }
                yp += 8;
            }
            xpos += 16;
            if xpos >= w {
                xpos -= w;
                ypos += 16;
            }
            if ypos >= h {
                break;
            }
        }

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUVJ444P;
        frame.width = self.width;
        frame.height = self.height;
        for p in 0..3 {
            frame.linesize[p] = w as i32;
            frame.buf[p] = Some(AVBuffer::from_bytes(&self.cur[p]));
        }
        std::mem::swap(&mut self.cur, &mut self.last);
        self.have_last = true;
        Ok(frame)
    }
}

impl Decoder for RoqDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width % 16 != 0 || par.height % 16 != 0 {
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        self.width = par.width;
        self.height = par.height;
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
        self.cur.clear();
        self.last.clear();
        self.have_last = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ROQ
    }

    fn name(&self) -> &'static str {
        "roqvideo"
    }
}
