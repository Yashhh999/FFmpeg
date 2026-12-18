//! MWSC codec — port of `libavcodec/mwsc.c` (MatchWare Screen Capture
//! decoder).
//!
//! Each packet is one complete zlib stream inflating to a byte-oriented
//! run-length description of a BGR24 frame. Runs are written bottom-up
//! through a `PutByteContext`: a run of `255` copies pixels from the
//! previous frame (making it a P frame), every other run fills the frame
//! with one 24-bit colour.
//!
//! The port keeps upstream's `GetByteContext`/`PutByteContext` clamping
//! semantics (`bytestream.h`): reads past the end return 0 and pin the
//! cursor, writes past the end set the sticky `eof` flag (cleared again by
//! `seek`). One deviation is documented at [`MAX_RUN_ITERS`]: a run length
//! that would make upstream loop for billions of iterations is rejected.

use crate::inflate_safe::inflate_zlib_bounded;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MWSC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::error::AVERROR_EXTERNAL;
use rustmpeg_util::pixfmt::AV_PIX_FMT_BGR24;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

/// Hard bound on the pixels a single RLE run may write. Upstream loops
/// `run` times, and `run` is only bounded by the (unsigned-wrapping) frame
/// check, so a corrupt packet could spin for ~2^31 iterations. A valid
/// stream writes each frame pixel at most a few times, so this generous
/// multiple keeps valid streams intact while keeping fuzzed input fast.
const MAX_RUN_FACTOR: u64 = 8;
const MAX_RUN_ITERS: u64 = 1 << 22;

/// `GetByteContext` (`bytestream.h`): short reads clamp to the end and
/// return 0; seeks clamp to the buffer.
#[derive(Clone)]
struct GetByteStream<'a> {
    buf: &'a [u8],
    pos: usize,
}

const SEEK_SET: i32 = 0;
const SEEK_CUR: i32 = 1;

impl<'a> GetByteStream<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn get_byte(&mut self) -> u8 {
        match self.buf.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                b
            }
            None => {
                self.pos = self.buf.len();
                0
            }
        }
    }

    fn get_le24(&mut self) -> u32 {
        if self.bytes_left() < 3 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u32::from(self.buf[self.pos])
            | (u32::from(self.buf[self.pos + 1]) << 8)
            | (u32::from(self.buf[self.pos + 2]) << 16);
        self.pos += 3;
        v
    }

    fn get_le32(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }

    /// `bytestream2_seek(g, offset, whence)`.
    fn seek(&mut self, offset: i32, whence: i32) {
        let len = self.buf.len() as i32;
        let cur = self.pos as i32;
        let new = match whence {
            SEEK_CUR => cur + offset.clamp(-cur, len - cur),
            SEEK_SET => offset.clamp(0, len),
            _ => cur,
        };
        self.pos = new as usize;
    }
}

/// `PutByteContext` (`bytestream.h`): writes stop at the end and set the
/// sticky `eof` flag; `seek` clears it.
struct PutByteStream {
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
}

impl PutByteStream {
    fn new(size: usize) -> Self {
        Self {
            buf: vec![0u8; size],
            pos: 0,
            eof: false,
        }
    }

    fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn tell(&self) -> i32 {
        self.pos as i32
    }

    fn put_le24(&mut self, v: u32) {
        if !self.eof && self.bytes_left() >= 3 {
            self.buf[self.pos] = v as u8;
            self.buf[self.pos + 1] = (v >> 8) as u8;
            self.buf[self.pos + 2] = (v >> 16) as u8;
            self.pos += 3;
        } else {
            self.eof = true;
        }
    }

    /// `bytestream2_seek_p(p, offset, whence)`.
    fn seek(&mut self, offset: i32, whence: i32) {
        self.eof = false;
        let len = self.buf.len() as i32;
        let cur = self.pos as i32;
        let new = match whence {
            SEEK_CUR => {
                if len - cur < offset {
                    self.eof = true;
                }
                cur + offset.clamp(-cur, len - cur)
            }
            SEEK_SET => {
                if len < offset {
                    self.eof = true;
                }
                offset.clamp(0, len)
            }
            _ => cur,
        };
        self.pos = new as usize;
    }
}

/// Port of `rle_uncompress()`: returns the `intra` flag.
fn rle_uncompress(
    gb: &mut GetByteStream,
    pb: &mut PutByteStream,
    mut gbp: Option<&mut GetByteStream>,
    width: i32,
    height: i32,
    stride: i32,
    pb_linesize: i32,
    gbp_linesize: i32,
) -> Result<bool, i32> {
    let mut intra = true;
    let mut w: i32 = 0;
    let mut budget: u64 = 0;
    let max_iters = (MAX_RUN_FACTOR * width.max(0) as u64 * height.max(0) as u64 + 4096)
        .min(MAX_RUN_ITERS);

    pb.seek((height - 1).wrapping_mul(pb_linesize), SEEK_SET);

    while gb.bytes_left() > 0 {
        let fill = gb.get_le24();
        let mut run = u32::from(gb.get_byte());

        if run == 0 {
            run = gb.get_le32();
            // C compares `int` against `unsigned run`: the left side wraps.
            let lhs = (pb.tell() as u32)
                .wrapping_add(width as u32)
                .wrapping_sub(w as u32);
            if lhs < run {
                return Err(AVERROR_INVALIDDATA);
            }
            budget = budget.saturating_add(u64::from(run));
            if budget > max_iters {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..run {
                if w == width {
                    w = 0;
                    pb.seek(-(pb_linesize + stride), SEEK_CUR);
                }
                pb.put_le24(fill);
                w += 1;
            }
        } else if run == 255 {
            let pos = pb.tell();
            let Some(gbp) = gbp.as_mut() else {
                return Err(AVERROR_INVALIDDATA);
            };
            gbp.seek(pos, SEEK_SET);
            let lhs = (pos as u32)
                .wrapping_add(width as u32)
                .wrapping_sub(w as u32);
            if lhs < fill {
                return Err(AVERROR_INVALIDDATA);
            }
            budget = budget.saturating_add(u64::from(fill));
            if budget > max_iters {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..fill {
                if w == width {
                    w = 0;
                    pb.seek(-(pb_linesize + stride), SEEK_CUR);
                    gbp.seek(-(gbp_linesize + stride), SEEK_CUR);
                }
                let v = gbp.get_le24();
                pb.put_le24(v);
                w += 1;
            }
            intra = false;
        } else {
            let lhs = (pb.tell() as u32)
                .wrapping_add(width as u32)
                .wrapping_sub(w as u32);
            if lhs < run {
                return Err(AVERROR_INVALIDDATA);
            }
            budget = budget.saturating_add(u64::from(run));
            if budget > max_iters {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..run {
                if w == width {
                    w = 0;
                    pb.seek(-(pb_linesize + stride), SEEK_CUR);
                }
                pb.put_le24(fill);
                w += 1;
            }
        }
    }

    Ok(intra)
}

/// Previous frame contents kept between packets (`prev_frame` in C).
#[derive(Debug)]
struct PrevFrame {
    data: Vec<u8>,
    linesize: usize,
}

/// MWSC decoder.
#[derive(Debug)]
pub struct MwscDecoder {
    width: i32,
    height: i32,
    decomp_size: usize,
    prev: Option<PrevFrame>,
    opened: bool,
    flushed: bool,
    queue: VecDeque<AVFrame>,
}

impl Default for MwscDecoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            decomp_size: 0,
            prev: None,
            opened: false,
            flushed: false,
            queue: VecDeque::new(),
        }
    }
}

/// `av_frame_get_buffer` alignment: 32 bytes on this port (matches the
/// x86_64 libavutil allocator; only the visible pixels are compared).
fn align32(v: usize) -> usize {
    (v + 31) & !31
}

impl MwscDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_packet(&mut self, pkt: &[u8]) -> Result<AVFrame, i32> {
        // One-shot inflate with Z_FINISH: upstream requires Z_STREAM_END.
        // The output buffer in C is exactly `decomp_size` bytes.
        let decomp = inflate_zlib_bounded(pkt, self.decomp_size).map_err(|_| AVERROR_EXTERNAL)?;

        let linesize = align32(self.width.max(0) as usize * 3);
        let height = self.height.max(0) as usize;
        let mut pb = PutByteStream::new(linesize.saturating_mul(height));

        let mut gb = GetByteStream::new(&decomp);
        let intra = match self.prev.as_ref() {
            Some(prev) => {
                let mut gbp = GetByteStream::new(&prev.data);
                rle_uncompress(
                    &mut gb,
                    &mut pb,
                    Some(&mut gbp),
                    self.width,
                    self.height,
                    self.width.wrapping_mul(3),
                    linesize as i32,
                    prev.linesize as i32,
                )?
            }
            None => rle_uncompress(
                &mut gb,
                &mut pb,
                None,
                self.width,
                self.height,
                self.width.wrapping_mul(3),
                linesize as i32,
                0,
            )?,
        };

        let data = pb.buf;
        self.prev = Some(PrevFrame {
            data: data.clone(),
            linesize,
        });

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_BGR24;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = linesize as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&data));
        frame.pict_type = if intra { 1 } else { 2 };
        Ok(frame)
    }
}

impl Decoder for MwscDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let size = 32i64 * i64::from(self.height) * i64::from(self.width);
        if size >= i64::from(i32::MAX) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.decomp_size = size as usize;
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
        self.prev = None;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MWSC
    }

    fn name(&self) -> &'static str {
        "mwsc"
    }
}
