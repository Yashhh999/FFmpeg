//! Electronic Arts cdata demuxer - port of `libavformat/eacdata.c`
//! (`ff_ea_cdata_demuxer`), `FFmpeg` release/9.1.
//!
//! Header:
//!
//! ```text
//! [0..2)   channels tag: 0x0400 mono, 0x0404 stereo, 0x040C quad,
//!          0x0414 5.1 (back); anything else is AVERROR(EPERM) (-1)
//! [2..4)   sample rate
//! [4]      flags; bit 0x20 selects a 15-byte skip, else 11
//! ```
//!
//! Packets are `av_get_packet(76 * channels)` reads and get an incrementing
//! `pts` (audio packet counter, stream time base `1/sample_rate`). There is no
//! cdata muxer in `FFmpeg` 9.1: fixtures are crafted from the header logic and
//! checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ADPCM_EA_XAS, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVPacket, AVRational, av_reduce};

use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX / 8`.
const AVPROBE_SCORE_CDATA: i32 = 100 / 8;

/// `AV_CH_LAYOUT_QUAD` = FL | FR | BL | BR (`libavutil/channel_layout.h`).
const AV_CH_LAYOUT_QUAD: u64 = 0x33;
/// `AV_CH_LAYOUT_5POINT1_BACK` = FL | FR | FC | LFE | BL | BR.
const AV_CH_LAYOUT_5POINT1_BACK: u64 = 0x3F;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_r8(io);
    let lo = avio_r8(io);
    (hi << 8) | lo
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

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `cdata_probe`: first byte 0x04 and a known channel tag in the second.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0 (a lone
/// 0x04 byte therefore probes as the mono tag 0x0400).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if b(0) == 0x04 && matches!(b(1), 0x00 | 0x04 | 0x0C | 0x14) {
        return AVPROBE_SCORE_CDATA;
    }
    0
}

/// EA cdata demuxer (`ff_ea_cdata_demuxer`).
#[derive(Debug, Default)]
pub struct EacdataDemuxer {
    channels: i32,
    audio_pts: i64,
}

impl EacdataDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for EacdataDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ea_cdata"
    }

    fn long_name(&self) -> &'static str {
        "Electronic Arts cdata"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let header = avio_rb16(io);
        let (channels, mask) = match header {
            0x0400 => (1, 0),
            0x0404 => (2, 0),
            0x040C => (4, AV_CH_LAYOUT_QUAD),
            0x0414 => (6, AV_CH_LAYOUT_5POINT1_BACK),
            _ => {
                // av_log(s, AV_LOG_INFO, "unknown header 0x%04x\n", header);
                return Err(-1);
            }
        };
        self.channels = channels;

        let sample_rate = avio_rb16(io) as i32;
        let skip = if avio_r8(io) & 0x20 != 0 { 15 } else { 11 };
        avio_skip(io, skip);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_tag = 0;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_EA_XAS;
        st.codecpar.ch_layout.mask = mask;
        st.codecpar.ch_layout.nb_channels = channels;
        st.codecpar.sample_rate = sample_rate;
        st.time_base = set_pts_info(1, sample_rate);

        self.audio_pts = 0;

        ctx.format_name = "ea_cdata".to_string();
        ctx.format_long_name = "Electronic Arts cdata".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let packet_size = 76i32.wrapping_mul(self.channels);
        let mut pkt = av_get_packet(io, packet_size)?;
        pkt.pts = self.audio_pts;
        self.audio_pts += 1;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_heuristics() {
        assert_eq!(probe_bytes(&[0x04, 0x04]), 12);
        assert_eq!(probe_bytes(&[0x04, 0x14]), 12);
        assert_eq!(probe_bytes(&[0x04]), 12); // padded second byte is 0
        assert_eq!(probe_bytes(&[0x04, 0x05]), 0);
        assert_eq!(probe_bytes(&[0x05, 0x04]), 0);
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn header_tags_and_layouts() {
        let run = |tag: u16| {
            let mut hdr = tag.to_be_bytes().to_vec();
            hdr.extend_from_slice(&8000u16.to_be_bytes());
            hdr.push(0);
            hdr.extend_from_slice(&[0u8; 11]);
            hdr.extend_from_slice(&[0xEE; 76 * 6]);
            let mut demux = EacdataDemuxer::new();
            let mut ctx = AVFormatContext::new("cdata");
            let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&hdr);
            let res = demux.read_header(&mut ctx, &mut io);
            (res, ctx, demux)
        };
        let (res, ctx, _) = run(0x0404);
        res.unwrap();
        assert_eq!(ctx.streams[0].codecpar.ch_layout.nb_channels, 2);
        assert_eq!(ctx.streams[0].codecpar.ch_layout.mask, 0);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 8000));
        let (res, ctx, _) = run(0x040C);
        res.unwrap();
        assert_eq!(ctx.streams[0].codecpar.ch_layout.mask, AV_CH_LAYOUT_QUAD);
        assert_eq!(ctx.streams[0].codecpar.ch_layout.nb_channels, 4);
        let (res, ctx, _) = run(0x0414);
        res.unwrap();
        assert_eq!(
            ctx.streams[0].codecpar.ch_layout.mask,
            AV_CH_LAYOUT_5POINT1_BACK
        );
        let (res, _, _) = run(0x0401);
        assert_eq!(res.unwrap_err(), -1);
    }

    #[test]
    fn packets_are_76_times_channels_with_counter_pts() {
        let mut hdr = 0x0404u16.to_be_bytes().to_vec();
        hdr.extend_from_slice(&22050u16.to_be_bytes());
        hdr.push(0x20);
        hdr.extend_from_slice(&[0u8; 15]);
        hdr.extend_from_slice(&[0x11; 152 * 2 + 5]);
        let mut demux = EacdataDemuxer::new();
        let mut ctx = AVFormatContext::new("cdata");
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&hdr);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p0.size(), p0.pts, p0.pos), (152, 0, 20));
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p1.size(), p1.pts), (152, 1));
        let p2 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p2.size(), p2.pts), (5, 2));
        assert_eq!(p2.flags & rustmpeg_util::pkt_flag::CORRUPT, 0x2);
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            rustmpeg_util::AVERROR_EOF
        );
    }
}
