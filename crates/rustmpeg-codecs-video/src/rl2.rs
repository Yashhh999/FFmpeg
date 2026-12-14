//! RL2 video decoder — port of `libavcodec/rl2.c`
//! (320x200 PAL8, background-frame RLE from extradata).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RL2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const W: usize = 320;
const H: usize = 200;

fn rle_decode(back: Option<&[u8]>, inp: &[u8], out: &mut [u8], video_base: usize) {
    let base_x = video_base % W;
    let base_y = video_base / W;
    let mut out_pos = 0usize;
    let mut back_pos = 0usize;
    if let Some(back) = back {
        for _i in 0..=base_y {
            out[out_pos..out_pos + W].copy_from_slice(&back[back_pos..back_pos + W]);
            out_pos += W;
            back_pos += W;
        }
        back_pos = back_pos + base_x - W;
    } else {
        out_pos = (base_y + 1) * W;
    }
    let mut line_end = out_pos;
    if back.is_none() {
        out_pos = base_y * W + base_x;
    } else {
        out_pos += base_x;
    }
    let out_end = W * H;
    let mut i = 0usize;
    while i < inp.len() {
        let mut val = inp[i];
        i += 1;
        let mut len = 1usize;
        if val >= 0x80 {
            if i >= inp.len() {
                break;
            }
            len = inp[i] as usize;
            i += 1;
            if len == 0 {
                break;
            }
            val &= 0x7F;
        }
        if back.is_some() {
            if val == 0 {
                let mut remaining = len;
                while remaining > 0 {
                    let copy = remaining.min(line_end - out_pos);
                    let b = back.unwrap();
                    out[out_pos..out_pos + copy].copy_from_slice(&b[back_pos..back_pos + copy]);
                    out_pos += copy;
                    back_pos += copy;
                    remaining -= copy;
                    if out_pos == line_end {
                        if out_pos == out_end {
                            return;
                        }
                        line_end += W;
                    }
                }
                continue;
            }
            back_pos += len;
            val |= 0x80;
        }
        while len > 0 {
            len -= 1;
            if out_pos < out.len() {
                out[out_pos] = val;
            }
            out_pos += 1;
            if out_pos == line_end {
                if out_pos == out_end {
                    return;
                }
                line_end += W;
            }
        }
    }
    if let Some(back) = back {
        loop {
            let n = line_end - out_pos;
            out[out_pos..line_end].copy_from_slice(&back[back_pos..back_pos + n]);
            if line_end == out_end {
                break;
            }
            back_pos += n;
            out_pos = line_end;
            line_end += W;
        }
    }
}

/// RL2 decoder.
#[derive(Debug)]
pub struct Rl2Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    video_base: usize,
    pal: [u32; 256],
    back: Option<Vec<u8>>,
}

impl Default for Rl2Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            video_base: 0,
            pal: [0; 256],
            back: None,
        }
    }
}

impl Rl2Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut out = vec![0u8; W * H];
        rle_decode(self.back.as_deref(), data, &mut out, self.video_base);
        let mut pal = vec![0u8; 1024];
        for (i, v) in self.pal.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = W as i32;
        frame.height = H as i32;
        frame.linesize[0] = W as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out));
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
        Ok(frame)
    }
}

impl Decoder for Rl2Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        if ed.len() < 6 + 256 * 3 {
            return Err(-22);
        }
        self.video_base = u16::from_le_bytes([ed[0], ed[1]]) as usize;
        if self.video_base >= W * H {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..256 {
            let o = 6 + i * 3;
            let rgb = ((ed[o] as u32) << 16) | ((ed[o + 1] as u32) << 8) | ed[o + 2] as u32;
            self.pal[i] = 0xFF00_0000 | rgb;
        }
        let back_size = ed.len() - (6 + 256 * 3);
        if back_size > 0 {
            let mut back = vec![0u8; W * H];
            rle_decode(None, &ed[6 + 256 * 3..], &mut back, 0);
            self.back = Some(back);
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
        AV_CODEC_ID_RL2
    }

    fn name(&self) -> &'static str {
        "rl2"
    }
}
