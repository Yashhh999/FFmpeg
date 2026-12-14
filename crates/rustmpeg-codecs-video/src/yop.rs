//! Psygnosis YOP decoder — port of `libavcodec/yop.c`
//! (PAL8, 2x2 macroblock paint/copy).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_YOP;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const PAINT_LUT: [[usize; 4]; 15] = [
    [1, 2, 3, 4], [1, 2, 0, 3],
    [1, 2, 1, 3], [1, 2, 2, 3],
    [1, 0, 2, 3], [1, 0, 0, 2],
    [1, 0, 1, 2], [1, 1, 2, 3],
    [0, 1, 2, 3], [0, 1, 0, 2],
    [1, 1, 0, 2], [0, 1, 1, 2],
    [0, 0, 1, 2], [0, 0, 0, 1],
    [1, 1, 1, 2],
];

const MOTION: [[i32; 2]; 16] = [
    [-4, -4], [-2, -4],
    [0, -4], [2, -4],
    [-4, -2], [-4, 0],
    [-3, -3], [-1, -3],
    [1, -3], [3, -3],
    [-3, -1], [-2, -2],
    [0, -2], [2, -2],
    [4, -2], [-2, 0],
];

/// YOP decoder.
#[derive(Debug)]
pub struct YopDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    num_pal_colors: usize,
    first_color: [usize; 2],
    plane: Vec<u8>,
    pal: Vec<u8>,
    frame_num: i64,
}

impl Default for YopDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            num_pal_colors: 0,
            first_color: [0, 0],
            plane: Vec::new(),
            pal: vec![0u8; 1024],
            frame_num: 0,
        }
    }
}

impl YopDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let (w, h) = (self.width as usize, self.height as usize);
        if data.len() < 4 + 3 * self.num_pal_colors {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.frame_num == 0 {
            self.pal = vec![0u8; 1024];
        }
        if self.plane.len() != w * h {
            self.plane = vec![0u8; w * h];
        }
        let is_odd = data[0] as usize;
        if is_odd > 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let firstcolor = self.first_color[is_odd];
        let mut src = 4usize;
        for i in 0..self.num_pal_colors {
            let mut v: u32 = ((data[src] as u32) << 18)
                | ((data[src + 1] as u32) << 10)
                | ((data[src + 2] as u32) << 2);
            src += 3;
            v |= 0xFF00_0000 | ((v >> 6) & 0x0303_03);
            let o = (i + firstcolor) * 4;
            self.pal[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
        let plane = &mut self.plane;
        let mut low_nibble: Option<usize> = None;
        let mut get_nibble = |src: &mut usize, low: &mut Option<usize>, data: &[u8]| -> u8 {
            if let Some(p) = *low {
                *low = None;
                data[p] & 0xF
            } else {
                *low = Some(*src);
                let v = data[*src] >> 4;
                *src += 1;
                v
            }
        };
        let mut dstptr = 0usize;
        for _y in (0..h).step_by(2) {
            for _x in (0..w).step_by(2) {
                if src >= data.len() {
                    // upstream still tries paint with bounds check errors
                    // when srcptr passes end; treat as invalid
                    if src >= data.len() && low_nibble.is_none() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                let tag = get_nibble(&mut src, &mut low_nibble, data) as usize;
                if tag != 0xF {
                    let lut = PAINT_LUT[tag];
                    if data.len() - src.min(data.len()) < lut[3] {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    plane[dstptr] = data[src];
                    plane[dstptr + 1] = data[src + lut[0]];
                    plane[dstptr + w] = data[src + lut[1]];
                    plane[dstptr + w + 1] = data[src + lut[2]];
                    src += lut[3];
                } else {
                    let ctag = get_nibble(&mut src, &mut low_nibble, data) as usize;
                    let mv = MOTION[ctag];
                    let srcpos = dstptr as i64 + mv[0] as i64 + w as i64 * mv[1] as i64;
                    if srcpos < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let sp = srcpos as usize;
                    plane[dstptr] = plane[sp];
                    plane[dstptr + 1] = plane[sp + 1];
                    plane[dstptr + w] = plane[sp + w];
                    plane[dstptr + w + 1] = plane[sp + w + 1];
                }
                dstptr += 2;
            }
            dstptr += 2 * w - w;
        }
        self.frame_num += 1;
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = w as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        frame.buf[1] = Some(AVBuffer::from_bytes(&self.pal));
        Ok(frame)
    }
}

impl Decoder for YopDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width & 1 != 0 || par.height & 1 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ed = &par.extradata;
        if ed.len() < 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.num_pal_colors = ed[0] as usize;
        self.first_color = [ed[1] as usize, ed[2] as usize];
        if self.num_pal_colors + self.first_color[0] > 256
            || self.num_pal_colors + self.first_color[1] > 256
        {
            return Err(AVERROR_INVALIDDATA);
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
        self.plane.clear();
        self.frame_num = 0;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_YOP
    }

    fn name(&self) -> &'static str {
        "yop"
    }
}
