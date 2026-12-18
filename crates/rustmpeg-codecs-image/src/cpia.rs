//! CPiA video decoder — port of `libavcodec/cpia.c`.
//!
//! The 64-byte header selects 4:2:0 or 4:2:2 subsampling, YUYV/UYVY byte
//! order, compressed or raw lines and optional decimation. Only 4:2:0,
//! YUYV, no-decimation is implemented (4:2:2 and UYVY and decimation return
//! `AVERROR_PATCHWELCOME`, exactly like upstream). Every line carries a
//! little-endian length followed by the line payload terminated by the
//! `0xFD` end-of-line marker; even lines carry `Y U Y V` quads, odd lines
//! carry one luma byte per pixel. The frame buffer persists between packets
//! (upstream `ff_reget_buffer`), so skipped runs in compressed lines keep
//! the previous frame's pixels.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CPIA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{
    AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket,
};
use std::collections::VecDeque;

const FRAME_HEADER_SIZE: usize = 64;
const MAGIC_0: u8 = 0x19;
const MAGIC_1: u8 = 0x68;
const SUBSAMPLE_420: u8 = 0;
const SUBSAMPLE_422: u8 = 1;
const YUVORDER_YUYV: u8 = 0;
const YUVORDER_UYVY: u8 = 1;
const NOT_COMPRESSED: u8 = 0;
const COMPRESSED: u8 = 1;
const NO_DECIMATION: u8 = 0;
const DECIMATION_ENAB: u8 = 1;
const EOL: u8 = 0xfd;

/// `av_frame_get_buffer` alignment (32 bytes).
fn align32(v: usize) -> usize {
    (v + 31) & !31
}

/// Persistent YUV420P frame (`cpia->frame`, kept across packets).
#[derive(Debug)]
struct Frame420 {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    ls_y: usize,
    ls_u: usize,
    ls_v: usize,
}

impl Frame420 {
    fn new(width: usize, height: usize) -> Self {
        let ls_y = align32(width);
        let cw = (width + 1) / 2;
        let ch = (height + 1) / 2;
        let ls_u = align32(cw);
        Self {
            y: vec![0u8; ls_y * height],
            u: vec![0u8; ls_u * ch],
            v: vec![0u8; ls_u * ch],
            ls_y,
            ls_u,
            ls_v: ls_u,
        }
    }
}

/// CPiA decoder.
#[derive(Debug)]
pub struct CpiaDecoder {
    width: i32,
    height: i32,
    frame: Option<Frame420>,
    opened: bool,
    flushed: bool,
    queue: VecDeque<AVFrame>,
}

impl Default for CpiaDecoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            frame: None,
            opened: false,
            flushed: false,
            queue: VecDeque::new(),
        }
    }
}

impl CpiaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_packet(&mut self, pkt: &[u8]) -> Result<AVFrame, i32> {
        let height = self.height.max(0) as usize;
        if pkt.len() < FRAME_HEADER_SIZE + height * 3
            || pkt[0] != MAGIC_0
            || pkt[1] != MAGIC_1
            || (pkt[17] != SUBSAMPLE_420 && pkt[17] != SUBSAMPLE_422)
            || (pkt[18] != YUVORDER_YUYV && pkt[18] != YUVORDER_UYVY)
            || (pkt[28] != NOT_COMPRESSED && pkt[28] != COMPRESSED)
            || (pkt[29] != NO_DECIMATION && pkt[29] != DECIMATION_ENAB)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let subsample = pkt[17];
        let yuvorder = pkt[18];
        let compressed = pkt[28] == COMPRESSED;
        if subsample == SUBSAMPLE_422 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if yuvorder == YUVORDER_UYVY {
            return Err(AVERROR_PATCHWELCOME);
        }
        if pkt[29] == DECIMATION_ENAB {
            return Err(AVERROR_PATCHWELCOME);
        }

        let frame = self.frame.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        let ls_y = frame.ls_y;
        let ls_u = frame.ls_u;
        let ls_v = frame.ls_v;

        let get = |i: usize| pkt.get(i).copied().unwrap_or(0);

        let mut src = FRAME_HEADER_SIZE;
        let mut src_size = pkt.len() as i64 - FRAME_HEADER_SIZE as i64;
        for i in 0..height {
            if src_size < 2 {
                // Upstream reads the padded buffer here; the length is
                // whatever follows (0 past the end).
                break;
            }
            let linelength = usize::from(get(src)) | (usize::from(get(src + 1)) << 8);
            src += 2;
            src_size -= 2;

            if src_size < linelength as i64 {
                break;
            }
            // src[linelength - 1] with linelength == 0 reads src[-1].
            let last = if linelength == 0 {
                get(src.saturating_sub(1))
            } else {
                get(src + linelength - 1)
            };
            if last != EOL {
                break;
            }

            let y_base = i * ls_y;
            let uv_base = (i >> 1) * ls_u;
            let y_end = y_base + ls_y - 1;
            let u_end = uv_base + ls_u - 1;
            let v_end = uv_base + ls_v - 1;
            let mut y = y_base;
            let mut u = uv_base;
            let mut v = uv_base;

            if (i & 1) != 0 && subsample == SUBSAMPLE_420 {
                // `for (j = 0; j < linelength - 1; j++)`
                let mut j = 0usize;
                while j < linelength.saturating_sub(1) {
                    if y > y_end {
                        break;
                    }
                    let b = get(src + j);
                    if (b & 1) != 0 && compressed {
                        y += usize::from(b >> 1);
                    } else {
                        if let Some(s) = frame.y.get_mut(y) {
                            *s = b;
                        }
                        y += 1;
                    }
                    j += 1;
                }
            } else if subsample == SUBSAMPLE_420 {
                let mut j = 0usize;
                while j < linelength.saturating_sub(4) {
                    if y + 1 > y_end || u > u_end || v > v_end {
                        break;
                    }
                    let b = get(src + j);
                    if (b & 1) != 0 && compressed {
                        let skip = usize::from(b >> 1);
                        y += skip;
                        u += skip >> 1;
                        v += skip >> 1;
                        j += 1;
                    } else {
                        if let Some(s) = frame.y.get_mut(y) {
                            *s = b;
                        }
                        y += 1;
                        if let Some(s) = frame.u.get_mut(u) {
                            *s = get(src + j + 1);
                        }
                        u += 1;
                        if let Some(s) = frame.y.get_mut(y) {
                            *s = get(src + j + 2);
                        }
                        y += 1;
                        if let Some(s) = frame.v.get_mut(v) {
                            *s = get(src + j + 3);
                        }
                        v += 1;
                        j += 4;
                    }
                }
            }

            src += linelength;
            src_size -= linelength as i64;
        }

        let mut out = AVFrame::new();
        out.format = AV_PIX_FMT_YUV420P;
        out.width = self.width;
        out.height = self.height;
        out.linesize[0] = frame.ls_y as i32;
        out.linesize[1] = frame.ls_u as i32;
        out.linesize[2] = frame.ls_v as i32;
        out.buf[0] = Some(AVBuffer::from_bytes(&frame.y));
        out.buf[1] = Some(AVBuffer::from_bytes(&frame.u));
        out.buf[2] = Some(AVBuffer::from_bytes(&frame.v));
        out.pict_type = 1;
        Ok(out)
    }
}

impl Decoder for CpiaDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.frame = Some(Frame420::new(par.width as usize, par.height as usize));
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
                let frame = self.decode_packet(pkt.data())?;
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
        if let Some(f) = self.frame.as_mut() {
            f.y.fill(0);
            f.u.fill(0);
            f.v.fill(0);
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_CPIA
    }

    fn name(&self) -> &'static str {
        "cpia"
    }
}
