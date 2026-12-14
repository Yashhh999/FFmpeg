//! Kega Game Video (KGV1) decoder — port of
//! `libavcodec/kgv1dec.c`, RGB555 packed output (native-endian u16).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_KGV1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGB555;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// KGV1 decoder.
#[derive(Debug)]
pub struct Kgv1Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    frame_buffer: Vec<u8>,
    last_frame_buffer: Vec<u8>,
}

impl Default for Kgv1Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            frame_buffer: Vec::new(),
            last_frame_buffer: Vec::new(),
        }
    }
}

impl Kgv1Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = (data[0] as usize + 1) * 8;
        let h = (data[1] as usize + 1) * 8;
        let mut buf = 2usize;
        if data.len() < 2 + w * h / 513 {
            return Err(AVERROR_INVALIDDATA);
        }
        if w as i32 != self.width || h as i32 != self.height {
            self.frame_buffer.clear();
            self.last_frame_buffer.clear();
        }
        self.width = w as i32;
        self.height = h as i32;
        if self.frame_buffer.len() != w * h * 2 {
            self.frame_buffer = vec![0u8; w * h * 2];
            self.last_frame_buffer = vec![0u8; w * h * 2];
        }
        let maxcnt = w * h;
        let mut outcnt = 0usize;
        let mut offsets = [-1i64; 8];
        let out = &mut self.frame_buffer;
        let prev = &self.last_frame_buffer;
        while outcnt < maxcnt && data.len() - buf >= 2 {
            let code = u16::from_le_bytes([data[buf], data[buf + 1]]);
            buf += 2;
            if code & 0x8000 == 0 {
                out[2 * outcnt..2 * outcnt + 2].copy_from_slice(&code.to_le_bytes());
                outcnt += 1;
            } else {
                let count: usize;
                if code & 0x6000 == 0x6000 {
                    let oidx = ((code >> 10) & 7) as usize;
                    count = (code & 0x3FF) as usize + 3;
                    if offsets[oidx] < 0 {
                        if data.len() - buf < 3 {
                            break;
                        }
                        offsets[oidx] = (data[buf] as i64)
                            | ((data[buf + 1] as i64) << 8)
                            | ((data[buf + 2] as i64) << 16);
                        buf += 3;
                    }
                    let start = ((outcnt as i64 + offsets[oidx]) % maxcnt as i64) as usize;
                    if maxcnt - start < count || maxcnt - outcnt < count {
                        break;
                    }
                    out[2 * outcnt..2 * outcnt + 2 * count]
                        .copy_from_slice(&prev[2 * start..2 * start + 2 * count]);
                } else {
                    let offset = (code & 0x1FFF) as usize + 1;
                    if code & 0x6000 == 0 {
                        count = 2;
                    } else if code & 0x6000 == 0x2000 {
                        count = 3;
                    } else {
                        if buf >= data.len() {
                            break;
                        }
                        count = 4 + data[buf] as usize;
                        buf += 1;
                    }
                    if outcnt < offset || maxcnt - outcnt < count {
                        break;
                    }
                    // av_memcpy_backptr(out, 2*offset, 2*count): overlapping
                    // copy from 2*offset bytes back, byte-wise forward.
                    let base = 2 * outcnt - 2 * offset;
                    for i in 0..2 * count {
                        let v = out[base + i];
                        out[2 * outcnt + i] = v;
                    }
                }
                outcnt += count;
            }
        }
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_RGB555;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = (w * 2) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&self.frame_buffer));
        std::mem::swap(&mut self.frame_buffer, &mut self.last_frame_buffer);
        Ok(frame)
    }
}

impl Decoder for Kgv1Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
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
        self.frame_buffer.clear();
        self.last_frame_buffer.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_KGV1
    }

    fn name(&self) -> &'static str {
        "kgv1"
    }
}
