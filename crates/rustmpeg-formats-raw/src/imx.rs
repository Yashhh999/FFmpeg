//! Simbiosis game IMX demuxer - port of `libavformat/imx.c`
//! (`ff_simbiosis_imx_demuxer`, FFmpeg release/9.1).
//!
//! Header (22 bytes consumed by read_header):
//!
//! ```text
//! [0..4)    "IMAX"
//! [4..8)    frame count (LE32)
//! [8..10)   rate (LE16)
//! [10..22)  reserved (probe expects 0x102 at [10..12))
//! ```
//!
//! Then chunks of `u32 size` + `u32 type`: 0xAA97 video, 0xAA99 audio,
//! 0xAA98 palette (r,g,b triples), 0xAAFF end. Palette chunks are folded into
//! the next video packet as `AV_PKT_DATA_PALETTE` side data. There is no IMX
//! muxer in FFmpeg 9.1.

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PCM_U8, AV_CODEC_ID_SIMBIOSIS_IMX,
};
use rustmpeg_codec_core::utils::pix::AV_PIX_FMT_PAL8;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, av_reduce, AVRational, pkt_flag};

use crate::avio_ext::{avio_r8, avio_rl16, avio_rl32, avio_skip, EofTracked};
use crate::xmd::channel_layout_default;

/// `AVPALETTE_SIZE`.
const AVPALETTE_SIZE: usize = 1024;
/// `AV_PKT_DATA_PALETTE` (first member of the AVPacketSideDataType enum).
const AV_PKT_DATA_PALETTE: i32 = 0;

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

/// `simbiosis_imx_probe`: magic, non-zero frames/rate and the 0x102 marker.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let tag = u32::from_le_bytes([b(0), b(1), b(2), b(3)]);
    if tag != u32::from_le_bytes(*b"IMAX") {
        return 0;
    }
    // AV_RN32 is a native-endian read; the port targets little-endian hosts.
    let frames = u32::from_le_bytes([b(4), b(5), b(6), b(7)]);
    if frames == 0 {
        return 0;
    }
    let rate = u16::from_le_bytes([b(8), b(9)]);
    if rate == 0 {
        return 0;
    }
    if u16::from_le_bytes([b(10), b(11)]) != 0x102 {
        return 0;
    }
    50 + 10 // AVPROBE_SCORE_EXTENSION + 10
}

/// Simbiosis IMX demuxer (`ff_simbiosis_imx_demuxer`).
#[derive(Debug)]
pub struct ImxDemuxer {
    pal: [u8; AVPALETTE_SIZE],
    pal_changed: bool,
    first_video_packet_pos: i64,
    eof: bool,
}

impl Default for ImxDemuxer {
    fn default() -> Self {
        Self {
            pal: [0; AVPALETTE_SIZE],
            pal_changed: false,
            first_video_packet_pos: 0,
            eof: false,
        }
    }
}

impl ImxDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for ImxDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "simbiosis_imx"
    }

    fn long_name(&self) -> &'static str {
        "Simbiosis Interactive IMX"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // avio_skip(pb, 4) - the magic was checked by the probe.
        avio_skip(io, 4);
        let frames = avio_rl32(io);
        let rate = avio_rl16(io) as i32;
        avio_skip(io, 12);

        let vst = ctx.new_stream();
        vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        vst.codecpar.codec_tag = 0;
        vst.codecpar.format = AV_PIX_FMT_PAL8;
        vst.codecpar.codec_id = AV_CODEC_ID_SIMBIOSIS_IMX;
        vst.start_time = 0;
        vst.duration = i64::from(frames);
        vst.nb_frames = i64::from(frames);
        vst.time_base = set_pts_info(1, rate);

        let ast = ctx.new_stream();
        ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        ast.codecpar.codec_tag = 0;
        ast.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
        ast.codecpar.ch_layout = channel_layout_default(1);
        ast.codecpar.sample_rate = 22_050;
        ast.start_time = 0;
        ast.time_base = set_pts_info(1, 22_050);

        ctx.format_name = "simbiosis_imx".to_string();
        ctx.format_long_name = "Simbiosis Interactive IMX".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let _ = ctx;
        let mut pb = EofTracked::new(io, &mut self.eof);
        // C snapshots the position once per read_packet call, before retry.
        let pos = pb.avio_tell();

        let (idx, chunk_size) = loop {
            if pb.avio_eof() {
                return Err(AVERROR_EOF);
            }
            let chunk_size = avio_rl32(&mut pb);
            let chunk_type = avio_rl32(&mut pb);

            let idx = match chunk_type {
                0xAAFF => return Err(AVERROR_EOF),
                0xAA99 => 1,
                0xAA97 => {
                    if self.first_video_packet_pos == 0 {
                        self.first_video_packet_pos = pos;
                    }
                    0
                }
                0xAA98 => {
                    if chunk_size > 256 * 3 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for i in 0..chunk_size / 3 {
                        let r = avio_r8(&mut pb) << 18;
                        let g = avio_r8(&mut pb) << 10;
                        let b = avio_r8(&mut pb) << 2;
                        let entry = 0xFF00_0000u32 | r | g | b;
                        let off = i as usize * 4;
                        self.pal[off..off + 4].copy_from_slice(&entry.to_le_bytes());
                    }
                    self.pal_changed = true;
                    // C sets idx = -1 and retries the chunk loop.
                    continue;
                }
                _ => return Err(AVERROR_INVALIDDATA),
            };
            break (idx, chunk_size);
        };

        let mut pkt = crate::pcm::av_get_packet(&mut pb, chunk_size as i32)?;

        if self.pal_changed && idx == 0 {
            pkt.side_data.push((AV_PKT_DATA_PALETTE, self.pal.to_vec()));
            self.pal_changed = false;
            if pos <= self.first_video_packet_pos {
                pkt.flags |= pkt_flag::KEY;
            }
        } else if idx == 1 {
            pkt.flags |= pkt_flag::KEY;
        }

        pkt.pos = pos;
        pkt.stream_index = idx;
        pkt.duration = if idx != 0 { i64::from(chunk_size) } else { 1 };
        Ok(pkt)
    }
}
