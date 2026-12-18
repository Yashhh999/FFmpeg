//! G.723.1 demuxer - port of `libavformat/g723_1.c` (`ff_g723_1_demuxer`,
//! FFmpeg release/9.1).
//!
//! The container is a bare sequence of G.723.1 frames: the low two bits of
//! the first byte select the frame size (24/20/4/1 bytes including that
//! byte), every frame is a packet with `duration = 240` samples (30 ms at
//! 8 kHz) and the packet payload is the frame verbatim.
//!
//! No probe function exists upstream (`-f g723_1` is always required), and
//! there is no G.723.1 muxer in FFmpeg 9.1 (only the encoder), so fixtures
//! are crafted from the frame table and checked against ffprobe 9.1.
//!
//! The packet position is deliberately left at -1: upstream sets
//! `pkt->pos = avio_tell()` *before* `av_new_packet()`, and `av_new_packet`
//! starts with `av_packet_unref()`, which resets `pos` to -1 again. ffprobe
//! therefore prints `pos=N/A` for every G.723.1 packet.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, av_reduce};

/// `frame_size[4]` (bytes per frame, including the leading byte).
const FRAME_SIZE: [usize; 4] = [24, 20, 4, 1];

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 1/90000 (`avformat_new_stream`) when the reduction is not a
/// valid rational.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, num: i32, den: i32) {
    st.time_base = AVRational::new(1, 90000);
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// G.723.1 demuxer.
#[derive(Debug, Default)]
pub struct G7231Demuxer;

impl G7231Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for G7231Demuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        0 // upstream has no read_probe
    }

    fn name(&self) -> &'static str {
        "g723_1"
    }

    fn long_name(&self) -> &'static str {
        "G.723.1"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_G723_1;
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4); // mono
        st.codecpar.sample_rate = 8000;
        set_pts_info(st, 1, 8000);
        st.start_time = 0;

        ctx.format_name = "g723_1".to_string();
        ctx.format_long_name = "G.723.1".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // pkt->pos = avio_tell(s->pb); is undone by av_new_packet()'s unref.
        let byte = avio_r8(io);
        let size = FRAME_SIZE[(byte & 3) as usize];

        let mut data = vec![0u8; size];
        data[0] = byte as u8;
        if size > 1 {
            let ret = match io.avio_read(&mut data[1..]) {
                Ok(n) => n as i32,
                Err(e) => e,
            };
            if ret < size as i32 - 1 {
                return Err(if ret < 0 { ret } else { AVERROR_EOF });
            }
        }

        let mut pkt = AVPacket::new(&data);
        pkt.duration = 240;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}
