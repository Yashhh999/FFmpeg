//! SDR2 demuxer - port of `libavformat/sdr2.c` (`ff_sdr2_demuxer`),
//! FFmpeg release/9.1.
//!
//! Header (little-endian):
//!
//! ```text
//! [0..4)   "SRA\x01" (probe magic; read_header does not check it)
//! [0..20)  skipped
//! [20..24) video frame rate
//! [24..28) video width
//! [28..32) video height
//! [32..0xA8) skipped
//! ```
//!
//! `read_header` creates two streams - audio first (index 0, PCM s16le mono
//! 8 kHz), video second (index 1, H.264) - and seeks to `FIRST` (0xA8).
//! Every packet starts with a 52-byte record header: flags, 4 skipped bytes,
//! `next`, 6 skipped bytes, `is_video`, 30 skipped bytes. The payload length
//! is `next - 52`; at the first packet position 24 bytes of SPS/PPS are
//! prepended to the payload. There is no EOF check: at end of file the record
//! header reads as zeros, `next` is 0 and `AVERROR_INVALIDDATA` is returned.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, pkt_flag};

use crate::pcm::av_get_packet;

/// `FIRST` (first packet offset).
pub const FIRST: usize = 0xA8;
/// `AVPROBE_SCORE_EXTENSION`.
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// Fixed 24-byte SPS/PPS header prepended to the first video packet.
pub const H264_HEADER: [u8; 24] = [
    0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1e, 0xa6, 0x80, 0xb0, 0x7e, 0x40, 0x00, 0x00, 0x00,
    0x01, 0x68, 0xce, 0x38, 0x80, 0x00, 0x00, 0x00,
];

/// `avpriv_set_pts_info(st, bits, num, den)`: reduce bounded by `INT_MAX`;
/// an invalid result leaves the stream time base unchanged (new input
/// streams start at 1/90000 upstream).
fn set_pts_info(current: AVRational, num: u32, den: u32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        current
    }
}

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = u32::from(avio_r8(io));
    let hi = u32::from(avio_r8(io));
    lo | (hi << 8)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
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

/// Little-endian u32 from a slice at `off` (0 past the end).
fn rl32(buf: &[u8], off: usize) -> u32 {
    let mut v = 0u32;
    for i in 0..4 {
        v |= u32::from(buf.get(off + i).copied().unwrap_or(0)) << (8 * i);
    }
    v
}

/// `sdr2_probe`: `AV_RL32(buf) == MKTAG('S','R','A',1)`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if rl32(data, 0) == u32::from_le_bytes(*b"SRA\x01") {
        AVPROBE_SCORE_EXTENSION
    } else {
        0
    }
}

/// SDR2 demuxer (`ff_sdr2_demuxer`).
#[derive(Debug, Default)]
pub struct Sdr2Demuxer;

impl Sdr2Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for Sdr2Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "sdr2"
    }

    fn long_name(&self) -> &'static str {
        "SDR2"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 20);
        let fps = avio_rl32(io);
        let width = avio_rl32(io);
        let height = avio_rl32(io);

        // ast = avformat_new_stream(s, 0) first, then st.
        {
            let ast = ctx.new_stream();
            ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            ast.codecpar.ch_layout.nb_channels = 1;
            ast.codecpar.sample_rate = 8000;
            ast.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
            ast.time_base = set_pts_info(AVRational::new(1, 90000), 1, 8000);
        }
        {
            let st = ctx.new_stream();
            st.time_base = set_pts_info(AVRational::new(1, 90000), 1, fps);
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.width = width as i32;
            st.codecpar.height = height as i32;
            st.codecpar.codec_id = AV_CODEC_ID_H264;
            // ffstream(st)->need_parsing = AVSTREAM_PARSE_FULL is a demux.c
            // consumer concern; the demuxer emits raw packets.
        }

        let _ = io.avio_seek(FIRST as i64, 0);
        ctx.format_name = "sdr2".to_string();
        ctx.format_long_name = "SDR2".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();

        let flags = avio_rl32(io);
        avio_skip(io, 4);

        let next = avio_rl32(io);
        if next <= 52 {
            return Err(AVERROR_INVALIDDATA);
        }

        avio_skip(io, 6);
        let is_video = avio_rl32(io);
        avio_skip(io, 30);

        let payload = next - 52;
        let mut pkt = if pos == FIRST as i64 {
            // av_new_packet(pkt, next - 52 + 24)
            let alloc = payload.wrapping_add(24) as i32;
            if alloc < 0 {
                return Err(-22); // AVERROR(EINVAL)
            }
            let want = payload as usize;
            // Upstream memcpy()s 24 bytes into the allocation even when
            // `next - 52 + 24` wrapped to a value < 24 (buffer overflow, UB).
            // The safe port rejects that path instead of overflowing.
            if (alloc as usize) < 24 || want > alloc as usize - 24 {
                return Err(-22); // AVERROR(EINVAL)
            }
            let mut data: Vec<u8> = Vec::new();
            if data.try_reserve_exact(alloc as usize).is_err() {
                return Err(-12); // AVERROR(ENOMEM)
            }
            data.resize(alloc as usize, 0);
            data[..24].copy_from_slice(&H264_HEADER);
            let ret = io.avio_read(&mut data[24..24 + want])?;
            data.truncate(24 + ret);
            AVPacket::new(&data)
        } else {
            av_get_packet(io, payload as i32)?
        };

        pkt.stream_index = i32::from(is_video != 0);
        pkt.pos = pos;
        if flags & (1 << 12) != 0 {
            pkt.flags |= pkt_flag::KEY;
        }
        // Local harness convention: packets carry their stream time base.
        pkt.time_base = ctx
            .streams
            .get(pkt.stream_index as usize)
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
