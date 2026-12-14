//! WBMP decoder — port of `libavcodec/wbmpdec.c` (MONOBLACK).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WBMP;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

fn getv(data: &[u8], pos: &mut usize) -> u32 {
    let mut v: u32 = 0;
    loop {
        let i = data.get(*pos).copied().unwrap_or(0);
        *pos += 1;
        v = (v << 7) | (i as u32 & 0x7F);
        if i & 0x80 == 0 {
            break;
        }
    }
    v
}

/// WBMP decoder.
#[derive(Debug)]
pub struct WbmpDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for WbmpDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl WbmpDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut pos = 0usize;
        if getv(data, &mut pos) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        pos += 1;
        let width = getv(data, &mut pos) as usize;
        let height = getv(data, &mut pos) as usize;
        if width == 0 || height == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let rowbytes = (width + 7) / 8;
        let mut plane = vec![0u8; rowbytes * height];
        let n = rowbytes * height;
        let avail = data.len().saturating_sub(pos);
        let take = n.min(avail);
        plane[..take].copy_from_slice(&data[pos..pos + take]);
        let mut frame = AVFrame::new();
        frame.format = 10; // AV_PIX_FMT_MONOBLACK
        frame.width = width as i32;
        frame.height = height as i32;
        frame.linesize[0] = rowbytes as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for WbmpDecoder {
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
        AV_CODEC_ID_WBMP
    }

    fn name(&self) -> &'static str {
        "wbmp"
    }
}
