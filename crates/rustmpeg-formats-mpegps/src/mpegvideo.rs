//! Raw MPEG-1/2 video demuxer — port of `libavformat/mpegvideodec.c`
//! (release/9.1) with the `FF_DEF_RAWVIDEO_DEMUXER` plumbing from
//! `libavformat/rawdec.c`.
//!
//! Ported:
//! - `mpegvideo_probe` (sequence/picture/slice/pack/PES start-code scoring)
//! - `ff_raw_video_read_header` for the mpegvideo demuxer: one video stream
//!   with `codec_id = AV_CODEC_ID_MPEG1VIDEO`, `avg_frame_rate` from the
//!   `framerate` option (default 25), `time_base = 1/1200000`
//!   (`avpriv_set_pts_info(st, 64, 1, 1200000)`), `AVSTREAM_PARSE_FULL_RAW`
//! - `ff_raw_read_partial_packet`: one packet per `raw_packet_size`
//!   (default 1024) byte read, `pos = avio_tell()` before the read
//!
//! `AVSTREAM_PARSE_FULL_RAW` is modelled by the crate's
//! [`ElementarySplitter`] (the mpegvideo parser port): the demuxer emits raw
//! 1024-byte chunks and the splitter repacks them into frames and generates
//! their timestamps exactly like `libavformat/demux.c` does for parser-based
//! streams.
//!
//! Documented limits:
//! * `AVFMT_GENERIC_INDEX` (index building) is the generic demuxer seek
//!   helper and has no packet-level effect; the `InputFormat` trait here has
//!   no index hook.
//! * `framerate` and `raw_packet_size` are plain fields/setters instead of
//!   AVOptions.

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational};

use crate::parsers::{ElementarySplitter, SplitOutput};

// mpegvideodec.c
pub const SEQ_START_CODE: u32 = 0x0000_01b3;
pub const GOP_START_CODE: u32 = 0x0000_01b8;
pub const PICTURE_START_CODE: u32 = 0x0000_0100;
pub const SLICE_START_CODE: u32 = 0x0000_0101;
pub const PACK_START_CODE: u32 = 0x0000_01ba;
pub const VIDEO_ID: u32 = 0x0000_01e0;
pub const AUDIO_ID: u32 = 0x0000_01c0;

/// `RAW_PACKET_SIZE` (rawdec.c).
pub const RAW_PACKET_SIZE: i32 = 1024;

#[inline]
fn byte_at(buf: &[u8], i: usize) -> u8 {
    buf.get(i).copied().unwrap_or(0)
}

/// `AV_RB24`.
#[inline]
fn rb24(buf: &[u8], i: i64) -> u32 {
    let b = |k: i64| -> u32 {
        if k < 0 {
            0
        } else {
            u32::from(buf.get(k as usize).copied().unwrap_or(0))
        }
    };
    (b(i) << 16) | (b(i + 1) << 8) | b(i + 2)
}

/// `avpriv_find_start_code` (libavcodec/utils.c): scan for a 00 00 01 start
/// code from `p`, keeping the rolling 32-bit `state`. Returns the index just
/// past the start code.
fn avpriv_find_start_code(buf: &[u8], p_in: usize, end: usize, state: &mut u32) -> usize {
    let mut p = p_in;
    if p >= end {
        return end;
    }
    for _ in 0..3 {
        let tmp = state.wrapping_shl(8);
        *state = tmp.wrapping_add(u32::from(byte_at(buf, p)));
        p += 1;
        if tmp == 0x100 || p == end {
            return p;
        }
    }
    while p < end {
        if byte_at(buf, p - 1) > 1 {
            p += 3;
        } else if byte_at(buf, p - 2) != 0 {
            p += 2;
        } else if byte_at(buf, p - 3) != 0 || byte_at(buf, p - 1).wrapping_sub(1) != 0 {
            p += 1;
        } else {
            p += 1;
            break;
        }
    }
    let q = p.min(end);
    let base = q.saturating_sub(4);
    *state = ((u32::from(byte_at(buf, base))) << 24)
        | ((u32::from(byte_at(buf, base + 1))) << 16)
        | ((u32::from(byte_at(buf, base + 2))) << 8)
        | u32::from(byte_at(buf, base + 3));
    base + 4
}

/// Port of `mpegvideo_probe`.
#[must_use]
pub fn mpegvideo_probe(data: &[u8]) -> i32 {
    let mut code: u32 = u32::MAX;
    let mut pic = 0i32;
    let mut seq = 0i32;
    let mut slice = 0i32;
    let mut pspack = 0i32;
    let mut vpes = 0i32;
    let mut apes = 0i32;
    let mut res = 0i32;
    let mut sicle = 0i32;
    let end = data.len();
    let mut ptr = 0usize;
    let mut last: u32 = 0;

    while ptr < end {
        ptr = avpriv_find_start_code(data, ptr, end, &mut code);
        if (code & 0xffff_ff00) == 0x100 {
            match code {
                SEQ_START_CODE => {
                    if byte_at(data, ptr + 3 + 1 + 2) & 0x20 == 0 {
                        // break of the C switch
                    } else {
                        let mut j: i64 = -1;
                        if byte_at(data, (ptr as i64 + j + 8) as usize) & 2 != 0 {
                            j += 64;
                        }
                        if j >= end as i64 - ptr as i64 {
                            last = code;
                            continue;
                        }
                        if byte_at(data, (ptr as i64 + j + 8) as usize) & 1 != 0 {
                            j += 64;
                        }
                        if j >= end as i64 - ptr as i64 {
                            last = code;
                            continue;
                        }
                        if rb24(data, ptr as i64 + j + 9) & 0x00ff_fffe != 0 {
                            last = code;
                            continue;
                        }
                        seq += 1;
                    }
                }
                PICTURE_START_CODE => pic += 1,
                PACK_START_CODE => pspack += 1,
                0x1b6 => res += 1,
                _ => {}
            }
            if (SLICE_START_CODE..=0x1af).contains(&code) {
                if (SLICE_START_CODE..=0x1af).contains(&last) {
                    if code >= last {
                        slice += 1;
                    } else {
                        sicle += 1;
                    }
                } else if code == SLICE_START_CODE {
                    slice += 1;
                } else {
                    sicle += 1;
                }
            }
            if (code & 0x1f0) == VIDEO_ID {
                vpes += 1;
            } else if (code & 0x1e0) == AUDIO_ID {
                apes += 1;
            }
            last = code;
        }
    }
    if seq != 0
        && seq * 9 <= pic * 10
        && pic * 9 <= slice * 10
        && pspack == 0
        && apes == 0
        && res == 0
        && slice > sicle
    {
        if vpes != 0 {
            return AVPROBE_SCORE_EXTENSION / 4;
        } else if pic > 1 {
            return AVPROBE_SCORE_EXTENSION + 1;
        } else {
            return AVPROBE_SCORE_EXTENSION / 2;
        }
    }
    0
}

/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// Raw MPEG-1/2 video demuxer (`ff_mpegvideo_demuxer`).
pub struct MpegVideoDemuxer {
    /// `raw_packet_size` option (default 1024).
    pub raw_packet_size: i32,
    /// `framerate` option (default 25/1).
    pub framerate: AVRational,
    splitter: Option<ElementarySplitter>,
    queue: VecDeque<AVPacket>,
    eof: bool,
}

impl Default for MpegVideoDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MpegVideoDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            raw_packet_size: RAW_PACKET_SIZE,
            framerate: AVRational::new(25, 1),
            splitter: None,
            queue: VecDeque::new(),
            eof: false,
        }
    }

    /// `raw_packet_size` option.
    pub fn set_raw_packet_size(&mut self, size: i32) {
        self.raw_packet_size = size;
    }

    /// `framerate` option.
    pub fn set_framerate(&mut self, framerate: AVRational) {
        self.framerate = framerate;
    }
}

impl InputFormat for MpegVideoDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        mpegvideo_probe(data)
    }

    fn name(&self) -> &'static str {
        "mpegvideo"
    }

    fn long_name(&self) -> &'static str {
        "raw MPEG video"
    }

    /// `ff_raw_video_read_header`.
    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        ctx.format_name = "mpegvideo".to_string();
        ctx.format_long_name = "raw MPEG video".to_string();
        let framerate = self.framerate;
        let st = ctx.new_stream();
        st.codecpar.codec_type = rustmpeg_format_core::format::media_type::VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_MPEG1VIDEO;
        // sti->need_parsing = AVSTREAM_PARSE_FULL_RAW
        st.avg_frame_rate = framerate;
        // avpriv_set_pts_info(st, 64, 1, 1200000)
        st.time_base = AVRational::new(1, 1_200_000);
        self.splitter = ElementarySplitter::for_codec(
            AV_CODEC_ID_MPEG1VIDEO,
            rustmpeg_format_core::format::media_type::VIDEO,
        );
        self.queue.clear();
        self.eof = false;
        Ok(())
    }

    /// `ff_raw_read_partial_packet` + the `AVSTREAM_PARSE_FULL_RAW` stage.
    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        loop {
            if let Some(mut pkt) = self.queue.pop_front() {
                // av_read_frame() normalizes relative timestamps before
                // returning them (demux.c: `if (is_relative(pkt->dts))
                // pkt->dts -= RELATIVE_TS_BASE;`).
                if crate::parsers::is_relative(pkt.dts) {
                    pkt.dts -= crate::parsers::RELATIVE_TS_BASE;
                }
                if crate::parsers::is_relative(pkt.pts) {
                    pkt.pts -= crate::parsers::RELATIVE_TS_BASE;
                }
                return Ok(pkt);
            }
            if self.eof {
                if let Some(mut splitter) = self.splitter.take() {
                    self.queue.extend(splitter.flush());
                    continue;
                }
                return Err(AVERROR_EOF);
            }

            let pos = io.avio_tell();
            let size = self.raw_packet_size.max(1) as usize;
            let mut buf = vec![0u8; size];
            let n = io.avio_read(&mut buf)?;
            if n == 0 {
                self.eof = true;
                continue;
            }
            buf.truncate(n);

            let mut pkt = AVPacket::new(&buf);
            pkt.pos = pos;
            pkt.stream_index = 0;
            pkt.time_base = AVRational::new(1, 1_200_000);

            match self.splitter.as_mut() {
                Some(splitter) => match splitter.push(&pkt) {
                    SplitOutput::Passthrough => self.queue.push_back(pkt),
                    SplitOutput::Packets(pkts) => self.queue.extend(pkts),
                },
                None => self.queue.push_back(pkt),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_raw_mpeg2() {
        let data = std::fs::read("tests/fixtures/oracle_raw_mpeg2.m2v").unwrap();
        let score = mpegvideo_probe(&data);
        assert!(score > 0, "probe score {score}");
        assert_eq!(mpegvideo_probe(&[0u8; 64]), 0);
    }
}
