//! Argonaut Creature Shock (AVS) decoder — port of
//! `libavcodec/avs.c` (318x198 PAL8, vector-table blocks).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AVS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const W: usize = 318;
const H: usize = 198;

/// AVS decoder.
#[derive(Debug)]
pub struct AvsDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    plane: Vec<u8>,
    pal: Vec<u8>,
}

impl Default for AvsDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            plane: Vec::new(),
            pal: vec![0u8; 1024],
        }
    }
}

impl AvsDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if self.plane.len() != W * H {
            self.plane = vec![0u8; W * H];
        }
        if data.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let plane = &mut self.plane;
        let pal = &mut self.pal;
        let mut sub_type = data[0] as i32;
        let mut block_type = data[1] as i32;
        let mut pos = 4usize;
        if block_type == 3 {
            if data.len() - pos < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            let first = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            let last = first + u16::from_le_bytes([data[pos + 2], data[pos + 3]]) as usize;
            if first >= 256 || last > 256 || data.len() - pos < 4 + 3 * (last - first) {
                return Err(AVERROR_INVALIDDATA);
            }
            pos += 4;
            for i in first..last {
                let v: u32 = ((data[pos] as u32) << 18)
                    | ((data[pos + 1] as u32) << 10)
                    | ((data[pos + 2] as u32) << 2);
                let v = v | 0xFF00_0000 | ((v >> 6) & 0x0303_03);
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                pos += 3;
            }
            if data.len() - pos < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            sub_type = data[pos] as i32;
            block_type = data[pos + 1] as i32;
            pos += 4;
        }
        if block_type != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let (vect_w, vect_h) = match sub_type {
            0 | 1 => (3usize, 3usize),
            2 => (2, 2),
            3 => (2, 3),
            _ => return Err(AVERROR_INVALIDDATA),
        };
        let is_i = sub_type == 0;
        if data.len() - pos < 256 * vect_w * vect_h {
            return Err(AVERROR_INVALIDDATA);
        }
        let table_base = pos;
        let mut table = pos + 256 * vect_w * vect_h;
        let mut change_map: Option<GetBitContext> = None;
        if !is_i {
            let map_size = ((318 / vect_w + 7) / 8) * (198 / vect_h);
            if data.len() - table < map_size {
                return Err(AVERROR_INVALIDDATA);
            }
            change_map = Some(GetBitContext::init_get_bits(&data[table..table + map_size]));
            table += map_size;
        }
        let mut y = 0usize;
        while y < H {
            let mut x = 0usize;
            while x < W {
                let draw = if is_i {
                    true
                } else {
                    change_map.as_mut().unwrap().get_bits1() != 0
                };
                if draw {
                    if table >= data.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let idx = data[table] as usize;
                    table += 1;
                    let voff = table_base + idx * vect_w * vect_h;
                    for j in 0..vect_w {
                        plane[y * W + x + j] = data[voff + j];
                        plane[(y + 1) * W + x + j] = data[voff + vect_w + j];
                        if vect_h == 3 {
                            plane[(y + 2) * W + x + j] = data[voff + 2 * vect_w + j];
                        }
                    }
                }
                x += vect_w;
            }
            if !is_i {
                let gb = change_map.as_mut().unwrap();
                let n = (-gb.get_bits_count()) & 7;
                if n != 0 {
                    gb.skip_bits(n);
                }
            }
            y += vect_h;
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = W as i32;
        frame.height = H as i32;
        if is_i {
            frame.flags |= 1;
        }
        frame.linesize[0] = W as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.plane));
        frame.buf[1] = Some(AVBuffer::from_bytes(&self.pal));
        Ok(frame)
    }
}

impl Decoder for AvsDecoder {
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
        self.plane.clear();
        self.pal = vec![0u8; 1024];
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AVS
    }

    fn name(&self) -> &'static str {
        "avs"
    }
}
