//! Microsoft Paint (MSP) demuxer - port of `libavformat/mspdec.c`
//! (`ff_msp_demuxer`), FFmpeg release/9.1.
//!
//! Header (little-endian, 32 bytes):
//!
//! ```text
//! [0..4)   "DanM" (uncompressed) or "LinS" (MSP2)
//! [4..6)   width
//! [6..8)   height
//! [8..10)  sample aspect ratio numerator
//! [10..12) sample aspect ratio denominator
//! [12..32) skipped
//! ```
//!
//! The probe XORs the 12 little-endian 16-bit words at [0..24) and requires
//! the result to equal the word at [24..26). For "DanM" the stream is raw
//! `monob` video and each packet is `av_image_get_buffer_size(monob, w, h, 1)`
//! bytes; for "LinS" every packet starts with `height` 16-bit row sizes and is
//! grown by the sum of those sizes (MSP2 compressed rows).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::pixfmt::AV_PIX_FMT_MONOBLACK;
use rustmpeg_util::{AVPacket, AVRational, av_image_get_buffer_size, pkt_flag};

use crate::pcm::{av_append_packet, av_get_packet};

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AVERROR_INVALIDDATA`.
const AVERROR_INVALIDDATA: i32 = rustmpeg_util::AVERROR_INVALIDDATA;
/// Default time base of `avformat_new_stream` on the input side.
const DEFAULT_TIME_BASE: AVRational = AVRational { num: 1, den: 90000 };

/// `MKTAG`.
const fn mktag(a: u8, b: u8, c: u8, d: u8) -> u32 {
    a as u32 | (b as u32) << 8 | (c as u32) << 16 | (d as u32) << 24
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

/// Little-endian u16 from a slice at `off` (0 past the end, like the
/// zero-padded AVProbeData buffer).
fn rl16(buf: &[u8], off: usize) -> u16 {
    u16::from(buf.get(off).copied().unwrap_or(0))
        | (u16::from(buf.get(off + 1).copied().unwrap_or(0)) << 8)
}

/// `msp_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() <= 32
        || (&data[..4] != b"DanM" && &data[..4] != b"LinS")
    {
        return 0;
    }
    let mut sum: u32 = 0;
    let mut i = 0;
    while i < 24 {
        sum ^= u32::from(rl16(data, i));
        i += 2;
    }
    if u32::from(rl16(data, 24)) == sum {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// Microsoft Paint (MSP) demuxer (`ff_msp_demuxer`).
#[derive(Debug, Default)]
pub struct MspDemuxer {
    packet_size: i32,
}

impl MspDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for MspDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "msp"
    }

    fn long_name(&self) -> &'static str {
        "Microsoft Paint (MSP))"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.time_base = DEFAULT_TIME_BASE;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = if avio_rl32(io) == mktag(b'D', b'a', b'n', b'M') {
            AV_CODEC_ID_RAWVIDEO
        } else {
            AV_CODEC_ID_MSP2
        };
        st.codecpar.width = avio_rl16(io) as i32;
        st.codecpar.height = avio_rl16(io) as i32;
        st.codecpar.format = AV_PIX_FMT_MONOBLACK;
        st.sample_aspect_ratio.num = avio_rl16(io) as i32;
        st.sample_aspect_ratio.den = avio_rl16(io) as i32;
        avio_skip(io, 20);

        self.packet_size = if st.codecpar.codec_id == AV_CODEC_ID_RAWVIDEO {
            // av_image_get_buffer_size() starts with av_image_check_size(),
            // which rejects zero dimensions with AVERROR(EINVAL); the
            // rustmpeg-util port omits that pre-check.
            if st.codecpar.width == 0 || st.codecpar.height == 0 {
                return Err(-22);
            }
            match av_image_get_buffer_size(
                st.codecpar.format,
                st.codecpar.width,
                st.codecpar.height,
                1,
            ) {
                Ok(v) => v as i32,
                Err(e) => e.code(),
            }
        } else {
            st.codecpar.height.wrapping_mul(2)
        };
        if self.packet_size <= 0 {
            return Err(if self.packet_size < 0 {
                self.packet_size
            } else {
                AVERROR_INVALIDDATA
            });
        }
        ctx.format_name = "msp".to_string();
        ctx.format_long_name = "Microsoft Paint (MSP))".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let mut pkt = av_get_packet(io, self.packet_size)?;

        if st.codecpar.codec_id == AV_CODEC_ID_MSP2 {
            if pkt.size() != 2 * st.codecpar.height as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut size: u32 = 0;
            for i in 0..st.codecpar.height as usize {
                size = size.wrapping_add(u32::from(rl16(pkt.data(), i * 2)));
            }
            let ret = av_append_packet(io, &mut pkt, size as i32)?;
            let _ = ret;
        }

        pkt.stream_index = 0;
        pkt.flags |= pkt_flag::KEY;
        pkt.time_base = st.time_base;
        Ok(pkt)
    }
}
