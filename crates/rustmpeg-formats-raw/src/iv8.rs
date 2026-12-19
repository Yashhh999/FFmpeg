//! IndigoVision 8000 video demuxer - port of `libavformat/iv8.c`
//! (`ff_iv8_demuxer`), FFmpeg release/9.1.
//!
//! The stream is a sequence of 16-byte big-endian records:
//!
//! ```text
//! [0..2)   type (257 = payload, 258 = skip)
//! [2..4)   size (record header included)
//! [4..6)   flags (0x80 = end of frame)
//! [6..8)   packet number
//! [8..12)  pts
//! [12..16) magic (6A 13 E3 88)
//! ```
//!
//! Records of one frame are concatenated into a single packet; the packet
//! `pts` comes from the first record and `pos` is rewound by 16 bytes to the
//! record start. Type 258 records are skipped (and clear the end-of-frame
//! bit). A record with `size < 13` aborts the packet loop with `-1`; a short
//! read keeps the bytes read and sets `AV_PKT_FLAG_CORRUPT`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVPacket, AVRational, pkt_flag};

use crate::pcm::{av_append_packet, av_get_packet};

/// `AVPROBE_SCORE_MAX - 2`.
const IV8_PROBE_SCORE: i32 = 98;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = u32::from(avio_r8(io));
    let lo = u32::from(avio_r8(io));
    (hi << 8) | lo
}

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
}

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// `probe` (iv8.c): the six leading signature bytes.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if b(0) == 1 && b(1) == 1 && b(2) == 3 && b(3) == 0xB8 && b(4) == 0x80 && b(5) == 0x60 {
        IV8_PROBE_SCORE
    } else {
        0
    }
}

/// IndigoVision 8000 video demuxer (`ff_iv8_demuxer`).
#[derive(Debug, Default)]
pub struct Iv8Demuxer;

impl Iv8Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for Iv8Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "iv8"
    }

    fn long_name(&self) -> &'static str {
        "IndigoVision 8000 video"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_MPEG4;
        // ffstream(st)->need_parsing = AVSTREAM_PARSE_FULL is a demux.c
        // consumer concern; the demuxer emits the raw concatenated records.
        st.time_base = AVRational::new(1, 90000);
        ctx.format_name = "iv8".to_string();
        ctx.format_long_name = "IndigoVision 8000 video".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut first_pkt = false;
        let mut frame_complete = false;
        let mut pkt = AVPacket::default();

        while !frame_complete {
            let type_ = avio_rb16(io);
            let mut size = avio_rb16(io) as i32;
            let flags = avio_rb16(io);
            avio_skip(io, 2); // packet number
            let pts = avio_rb32(io) as i32 as i64;
            avio_skip(io, 4); // 6A 13 E3 88

            frame_complete = flags & 0x80 != 0;

            size -= 12;
            if size < 1 {
                return Err(-1);
            }

            if type_ == 258 {
                avio_skip(io, i64::from(size));
                frame_complete = false;
                continue;
            }

            let ret;
            if !first_pkt {
                pkt = av_get_packet(io, size)?;
                ret = pkt.size() as i32;
                first_pkt = true;
                pkt.pts = pts;
                pkt.pos -= 16;
            } else {
                ret = av_append_packet(io, &mut pkt, size)?;
            }
            if ret < size {
                pkt.flags |= pkt_flag::CORRUPT;
                break;
            }
        }
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
