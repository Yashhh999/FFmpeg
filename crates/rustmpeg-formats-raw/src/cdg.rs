//! CD Graphics demuxer - port of `libavformat/cdg.c` (`ff_cdg_demuxer`),
//! FFmpeg release/9.1.
//!
//! A CD+G stream is a sequence of fixed 24-byte packets (`CDG_PACKET_SIZE`),
//! each starting with a command byte masked by `CDG_MASK` (0x3F). There is no
//! file header: `read_header` creates one `CDGRAPHICS` video stream with time
//! base 1/300 (75 sectors/s * 4 packets/sector) and derives the stream
//! duration from the file size. Every packet is emitted verbatim; its
//! pts/dts is the packet index (`pos / 24`).
//!
//! `read_probe` scores one point per leading command packet and rejects the
//! file as soon as a packet starts with anything other than a command or 0.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVPacket, AVRational, av_reduce, pkt_flag};

use crate::pcm::av_get_packet;

/// `CDG_PACKET_SIZE`.
pub const CDG_PACKET_SIZE: usize = 24;
/// `CDG_COMMAND`.
pub const CDG_COMMAND: u8 = 0x09;
/// `CDG_MASK`.
pub const CDG_MASK: u8 = 0x3F;
/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `avpriv_set_pts_info(st, 32, num, den)`: reduce bounded by `INT_MAX`; when
/// the result is not a valid rational the stream keeps its current time base
/// (upstream new input streams start at 1/90000).
fn set_pts_info(current: AVRational, num: u32, den: u32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        current
    }
}

/// `read_probe` (cdg.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let cnt = data.len() / CDG_PACKET_SIZE;
    let mut score: i32 = 0;

    for i in 0..cnt {
        let x = data[i * CDG_PACKET_SIZE] & CDG_MASK;

        score += i32::from(x == CDG_COMMAND);
        if x != CDG_COMMAND && x != 0 {
            return 0;
        }
    }

    score.min(AVPROBE_SCORE_MAX)
}

/// CD Graphics demuxer (`ff_cdg_demuxer`).
#[derive(Debug, Default)]
pub struct CdgDemuxer;

impl CdgDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for CdgDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "cdg"
    }

    fn long_name(&self) -> &'static str {
        "CD Graphics"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let tb = set_pts_info(AVRational::new(1, 90000), 1, 300);
        {
            let vst = ctx.new_stream();
            vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            vst.codecpar.codec_id = AV_CODEC_ID_CDGRAPHICS;
            vst.time_base = tb;

            // 75 sectors/sec * 4 packets/sector = 300 packets/sec
            let ret = io.avio_size();
            if ret >= 0 {
                // vst->duration = (ret * time_base.den) / (24 * 300)
                vst.duration =
                    ret.wrapping_mul(i64::from(vst.time_base.den)) / (CDG_PACKET_SIZE as i64 * 300);
            }
        }
        ctx.format_name = "cdg".to_string();
        ctx.format_long_name = "CD Graphics".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = av_get_packet(io, CDG_PACKET_SIZE as i32)?;
        pkt.stream_index = 0;
        pkt.pts = pkt.pos / CDG_PACKET_SIZE as i64;
        pkt.dts = pkt.pts;

        // if (!pkt->pos || (ret > 5 && data[0] is a command, data[1] == 1
        //                   and data[5] has no low nibble)) -> key frame
        if pkt.pos == 0
            || (pkt.size() > 5
                && pkt.data()[0] & CDG_MASK == CDG_COMMAND
                && pkt.data()[1] & CDG_MASK == 1
                && pkt.data()[2 + 2 + 1] & 0x0F == 0)
        {
            pkt.flags = pkt_flag::KEY;
        }
        // Local harness convention: packets carry the stream time base.
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
