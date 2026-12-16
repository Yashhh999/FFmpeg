//! Microsoft RLE encoder — port of `libavcodec/msrleenc.c`.
//!
//! `CODEC_PIXFMTS(AV_PIX_FMT_PAL8)`. The encoder is stateful: the first
//! frame (and every frame after `gop_size` frames, default 12, or when a
//! delta-only encoding turns out to be a complete keyframe) is coded as
//! a keyframe; other frames are coded as deltas against the previous
//! frame. The packet carries the frame palette as
//! `AV_PKT_DATA_PALETTE` side data when the frame has a palette plane,
//! and `AV_PKT_FLAG_KEY` when the frame was coded as a keyframe.
//!
//! Wire format (byte pairs, bottom-up lines):
//! `00 00` end of line, `00 01` end of bitmap, `00 02 dx dy` delta,
//! `00 ll dd..` absolute (ll >= 3), `rr dd` run.
//!
//! Upstream quirks preserved: `write_yskip` rewinds the already-written
//! end-of-line pairs (`*data -= 2*yskip`), absolute runs of 254 bytes have
//! no padding, and single/double pixels in absolute mode are emitted as
//! runs.
//!
//! `msrle_encode_init` sets `avctx->bits_per_coded_sample = 8` (a stream
//! parameter written by the container, not part of the packet).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSRLE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{pkt_flag, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `AV_PKT_DATA_PALETTE` (first entry of `enum AVPacketSideDataType`).
pub const AV_PKT_DATA_PALETTE: i32 = 0;

/// `AVPALETTE_SIZE`.
pub const AVPALETTE_SIZE: usize = 1024;

/// `write_run` (the `avctx` argument is unused upstream).
fn write_run(data: &mut Vec<u8>, mut len: i32, value: u8) {
    // we're allowed to write odd runs
    while len >= 255 {
        data.extend_from_slice(&[255, value]);
        len -= 255;
    }
    if len >= 1 {
        // this is wasteful when len == 1 and sometimes when len == 2
        // but sometimes we have no choice. also write_absolute()
        // relies on this
        data.extend_from_slice(&[len as u8, value]);
    }
}

/// `write_absolute`.
fn write_absolute(data: &mut Vec<u8>, mut line: &[u8], mut len: usize) {
    // writing 255 would be wasteful here due to the padding requirement
    while len >= 254 {
        data.extend_from_slice(&[0, 254]);
        data.extend_from_slice(&line[..254]);
        line = &line[254..];
        len -= 254;
    }
    if len == 1 {
        // it's less wasteful to write single pixels as runs
        // not to mention that absolute mode requires >= 3 pixels
        write_run(data, 1, line[0]);
    } else if len == 2 {
        write_run(data, 1, line[0]);
        write_run(data, 1, line[1]);
    } else if len > 0 {
        data.extend_from_slice(&[0, len as u8]);
        data.extend_from_slice(&line[..len]);
        if len & 1 == 1 {
            data.push(0);
        }
    }
}

/// `write_delta`.
fn write_delta(data: &mut Vec<u8>, mut delta: i32) {
    // we let the yskip logic handle the case where we want to delta
    // to following lines. it's not perfect but it's easier than finding
    // the optimal combination of end-of-lines and deltas to reach any
    // following position including places where dx < 0
    while delta >= 255 {
        data.extend_from_slice(&[0, 2, 255, 0]);
        delta -= 255;
    }
    if delta > 0 {
        data.extend_from_slice(&[0, 2, delta as u8, 0]);
    }
}

/// `write_yskip`: rewinds the `yskip` end-of-line pairs already written and
/// replaces them by vertical deltas plus one end-of-line.
fn write_yskip(data: &mut Vec<u8>, yskip: &mut i32) {
    if *yskip < 4 {
        return;
    }
    // we have yskip*2 nul bytes
    debug_assert!(data.len() >= 2 * *yskip as usize);
    let new_len = data.len() - 2 * *yskip as usize;
    data.truncate(new_len);
    // the end-of-line counts as one skip
    *yskip -= 1;
    while *yskip >= 255 {
        data.extend_from_slice(&[0, 2, 0, 255]);
        *yskip -= 255;
    }
    if *yskip > 0 {
        data.extend_from_slice(&[0, 2, 0, *yskip as u8]);
    }
    data.extend_from_slice(&[0, 0]);
}

/// `encode_line`: used both to encode lines in keyframes and to encode lines
/// between deltas.
fn encode_line(data: &mut Vec<u8>, line: &[u8], length: usize) {
    let mut run: i32 = 0;
    let mut last: i32 = -1;
    let mut absstart: usize = 0;
    if length == 0 {
        return;
    }
    for x in 0..length {
        if last == i32::from(line[x]) {
            run += 1;
            if run == 3 {
                // absstart <= x - 2 whenever run reaches 3
                debug_assert!(absstart + 2 <= x);
                write_absolute(data, &line[absstart..], x.saturating_sub(absstart + 2));
            }
        } else {
            if run >= 3 {
                write_run(data, run, last as u8);
                absstart = x;
            }
            run = 1;
        }
        last = i32::from(line[x]);
    }
    if run >= 3 {
        write_run(data, run, last as u8);
    } else {
        write_absolute(data, &line[absstart..], length - absstart);
    }
}

/// MSRLE encoder (`ff_msrle_encoder`).
#[derive(Debug)]
pub struct MsrleEncoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    /// `MSRLEContext.curframe`.
    curframe: i32,
    /// `avctx->gop_size` (`AVCodecContext` default 12).
    pub gop_size: i32,
    /// `MSRLEContext.last_frame` (`av_frame_replace` keeps a reference).
    last_frame: Option<AVFrame>,
}

impl Default for MsrleEncoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            curframe: 0,
            gop_size: 12,
            last_frame: None,
        }
    }
}

impl MsrleEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Encoder with an explicit `gop_size`.
    #[must_use]
    pub fn with_gop_size(gop_size: i32) -> Self {
        Self {
            gop_size,
            ..Self::default()
        }
    }

    /// One row `y` of a plane with the given (positive) linesize.
    fn row(plane: &[u8], linesize: usize, y: usize, width: usize) -> &[u8] {
        let start = y * linesize;
        &plane[start..start + width]
    }

    /// `encode`: returns the packet.
    fn encode_frame(&mut self, pict: &AVFrame) -> Result<AVPacket, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let ls = pict.linesize[0];
        if ls <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ls = ls as usize;
        let plane = pict.plane(0);
        let need = if h == 0 { w } else { (h - 1) * ls + w };
        if plane.len() < need {
            return Err(AVERROR_INVALIDDATA);
        }

        let keyframe = self.curframe == 0;
        let mut got_keyframe = true;
        let mut data: Vec<u8> = Vec::new();

        if keyframe {
            for y in (0..h).rev() {
                encode_line(&mut data, Self::row(plane, ls, y, w), w);
                data.extend_from_slice(&[0, 0]); // end of line
            }
        } else {
            // compare to previous frame
            let last = self.last_frame.as_ref().ok_or(AVERROR_INVALIDDATA)?;
            let pls = last.linesize[0];
            let prev_plane = last.plane(0);
            if pls <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let pls = pls as usize;
            let pneed = if h == 0 { w } else { (h - 1) * pls + w };
            if prev_plane.len() < pneed {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut yskip = 0i32; // we can encode large skips using deltas
            for y in (0..h).rev() {
                let line = Self::row(plane, ls, y, w);
                let prev = Self::row(prev_plane, pls, y, w);
                // we need at least 5 pixels in a row for a delta to be worthwhile
                let mut delta = 0i32;
                let mut linestart = 0i32;
                let mut encoded = false;
                for x in 0..w {
                    if line[x] == prev[x] {
                        delta += 1;
                        if delta == 5 {
                            let len = x as i32 - linestart - 4;
                            if len > 0 {
                                write_yskip(&mut data, &mut yskip);
                                yskip = 0;
                                debug_assert!(linestart >= 0);
                                let start = linestart.max(0) as usize;
                                encode_line(&mut data, &line[start..], len as usize);
                                encoded = true;
                            }
                            linestart = -1;
                        }
                    } else {
                        if delta >= 5 {
                            write_yskip(&mut data, &mut yskip);
                            yskip = 0;
                            write_delta(&mut data, delta);
                            got_keyframe = false;
                            encoded = true;
                        }
                        delta = 0;
                        if linestart == -1 {
                            linestart = x as i32;
                        }
                    }
                }
                if delta < 5 {
                    write_yskip(&mut data, &mut yskip);
                    yskip = 0;
                    // C: encode_line(avctx, data, &line[linestart], width - linestart)
                    // linestart is provably >= 0 here: a delta==5 sighting sets
                    // it to -1, and it is only left at -1 when delta >= 5 at the
                    // end of the line (the delta >= 5 branch above).
                    debug_assert!(linestart >= 0);
                    let start = linestart.max(0) as usize;
                    encode_line(&mut data, &line[start..], w - start);
                    encoded = true;
                } else {
                    got_keyframe = false;
                }
                data.extend_from_slice(&[0, 0]); // end of line
                if encoded {
                    yskip = 0;
                } else {
                    yskip += 1;
                }
            }
            write_yskip(&mut data, &mut yskip);
        }
        data.extend_from_slice(&[0, 1]); // end of bitmap

        let mut pkt = AVPacket::new(&data);
        if let Some(pal) = pict.buf[1].as_ref() {
            let pal = pal.as_slice();
            let palette_off = pict.data_offset[1];
            if pal.len() < palette_off + AVPALETTE_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }
            pkt.side_data.push((
                AV_PKT_DATA_PALETTE,
                pal[palette_off..palette_off + AVPALETTE_SIZE].to_vec(),
            ));
        }

        if got_keyframe {
            pkt.flags |= pkt_flag::KEY;
            self.curframe = 0;
        }
        self.curframe += 1;
        if self.curframe >= self.gop_size {
            self.curframe = 0;
        }
        // av_frame_replace(s->last_frame, pict): reference replacement.
        self.last_frame = Some(pict.clone());
        Ok(pkt)
    }
}

impl Encoder for MsrleEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // CODEC_PIXFMTS(AV_PIX_FMT_PAL8): the generic open check rejects
        // everything else with AVERROR(EINVAL).
        if par.format != AV_PIX_FMT_PAL8 {
            return Err(AVERROR_EINVAL);
        }
        // ff_encode_preinit: "dimensions not set" -> AVERROR(EINVAL)
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_EINVAL);
        }
        self.width = par.width;
        self.height = par.height;
        self.curframe = 0;
        self.last_frame = None;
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
                let mut pkt = self.encode_frame(f)?;
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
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
        AV_CODEC_ID_MSRLE
    }

    fn name(&self) -> &'static str {
        "msrle"
    }
}
