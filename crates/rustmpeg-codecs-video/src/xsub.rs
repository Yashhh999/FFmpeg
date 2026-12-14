//! XSUB subtitle decoder - port of xsubdec.c.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_XSUB;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const TC_OFFSETS: [usize; 9] = [0, 1, 3, 4, 6, 7, 9, 10, 11];
const TC_MULS: [i64; 9] = [10, 6, 10, 6, 10, 10, 10, 10, 1];

fn parse_timecode(buf: &[u8], packet_time: i64) -> i64 {
    if buf.len() < 12 || buf[2] != b':' || buf[5] != b':' || buf[8] != b'.' {
        return i64::MIN / 2;
    }
    let mut ms: i64 = 0;
    for i in 0..9 {
        let c = buf[TC_OFFSETS[i]].wrapping_sub(b'0');
        if c > 9 {
            return i64::MIN / 2;
        }
        ms = (ms + c as i64) * TC_MULS[i];
    }
    ms - packet_time
}

fn log2_tab(v: u32) -> i32 {
    // ff_log2_tab: floor(log2(v)) for v>0, with log2(0)=0 handling via table[0]=0
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros() as i32
    }
}

#[derive(Debug, Default)]
pub struct XsubDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    has_alpha: bool,
}

impl XsubDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let ha = if self.has_alpha { 1 } else { 0 };
        if data.len() < 27 + 14 + 4 * (3 + ha) {
            return Err(-1);
        }
        if data[0] != b'[' || data[13] != b'-' || data[26] != b']' {
            return Err(-1);
        }
        let _start = parse_timecode(&data[1..13], 0);
        let _end = parse_timecode(&data[14..26], 0);
        let le16 = |o: usize| u16::from_le_bytes([data[o], data[o + 1]]) as i32;
        let mut pos = 27usize;
        let w = le16(pos);
        let h = le16(pos + 2);
        let x = le16(pos + 4);
        let y = le16(pos + 6);
        pos += 14;
        if w <= 0 || h <= 0 {
            return Err(-1);
        }
        if data.len() - pos < h as usize + 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut palette = vec![0u8; 1024];
        for i in 0..4 {
            let be24 = ((data[pos] as u32) << 16) | ((data[pos + 1] as u32) << 8) | data[pos + 2] as u32;
            pos += 3;
            let mut v = be24;
            palette[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            let _ = &mut v;
        }
        if !self.has_alpha {
            for i in 1..4 {
                let mut v = u32::from_le_bytes(palette[i * 4..i * 4 + 4].try_into().unwrap()) | 0xFF00_0000;
                palette[i * 4..i * 4 + 4].copy_from_slice(&mut v.to_le_bytes());
            }
        } else {
            for i in 0..4 {
                let a = data[pos] as u32;
                pos += 1;
                let mut v = u32::from_le_bytes(palette[i * 4..i * 4 + 4].try_into().unwrap()) | (a << 24);
                palette[i * 4..i * 4 + 4].copy_from_slice(&mut v.to_le_bytes());
            }
        }
        let mut bitmap = vec![0u8; (w * h) as usize];
        let mut gb = GetBitContext::init_get_bits(&data[pos..]);
        let wu = w as usize;
        let mut boff = 0usize;
        for yy in 0..h {
            if yy == (h + 1) / 2 {
                boff = wu;
            }
            let mut xx = 0i32;
            while xx < w {
                let log2 = log2_tab(gb.show_bits(8));
                let mut run = gb.get_bits(14 - 4 * (log2 >> 1)) as i32;
                let color = gb.get_bits(2) as u8;
                run = run.min(w - xx);
                if run == 0 {
                    run = w - xx;
                }
                for _ in 0..run {
                    if boff < bitmap.len() {
                        bitmap[boff] = color;
                    }
                    boff += 1;
                }
                xx += run;
            }
            boff += wu;
            gb.align_get_bits();
        }
        let _ = (x, y);
        let mut frame = AVFrame::new();
        frame.format = 11;
        frame.width = w;
        frame.height = h;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bitmap));
        frame.buf[1] = Some(AVBuffer::from_bytes(&palette));
        frame.linesize[0] = w;
        frame.linesize[1] = 1024;
        Ok(frame)
    }
}

impl Decoder for XsubDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.has_alpha = par.codec_tag == mktag(b'D', b'X', b'S', b'A') as u32;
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
                let f = self.decode(pkt.data())?;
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
        AV_CODEC_ID_XSUB
    }
    fn name(&self) -> &'static str {
        "xsub"
    }
}
