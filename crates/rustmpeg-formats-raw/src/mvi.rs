//! Motion Pixels MVI demuxer - port of `libavformat/mvi.c` (`ff_mvi_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! 30-byte little-endian header:
//!
//! ```text
//! [0]      version (must be 7)
//! [1..3)   video extradata (2 bytes)
//! [3..7)   frame count
//! [7..11)  milliseconds per frame (video time base numerator)
//! [11..13) width
//! [13..15) height
//! [15]     skipped
//! [16..18) audio sample rate
//! [18..22) total audio data size
//! [22]     skipped
//! [23..27) player version (must be <= 213)
//! [27..29) skipped
//! [29]     skipped
//! ```
//!
//! The stream is a sequence of frames, each `[video size prefix][audio
//! bytes][video bytes]`. The size prefix is 16-bit when
//! `width * height < 65536` and 24-bit otherwise. Audio bytes are doled out
//! from the header's total size using a 10-bit fixed point accumulator; the
//! video stream is the only one with a time base.
//!
//! There is no MVI muxer in `FFmpeg` 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::pcm::av_get_packet;

/// `MVI_FRAC_BITS`.
const MVI_FRAC_BITS: u32 = 10;
/// `MVI_AUDIO_STREAM_INDEX`.
const MVI_AUDIO_STREAM_INDEX: i32 = 0;
/// `MVI_VIDEO_STREAM_INDEX`.
const MVI_VIDEO_STREAM_INDEX: i32 = 1;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
}

/// `avio_rl24`.
fn avio_rl24(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_r8(io);
    lo | (hi << 16)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
}

/// `avpriv_set_pts_info(st, wrap, num, den)`: assigns the reduced time base
/// when the reduction is valid, otherwise leaves the stream time base alone.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// Motion Pixels MVI demuxer.
#[derive(Debug, Default)]
pub struct MviDemuxer {
    /// `MviDemuxContext.get_int`: 24-bit size prefix when the frame area is
    /// at least 65536 pixels.
    get_int_24: bool,
    audio_size_counter: u64,
    audio_frame_size: u64,
    audio_size_left: i32,
    video_frame_size: i32,
}

impl MviDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn get_int(&mut self, io: &mut dyn AvioRead) -> u32 {
        if self.get_int_24 {
            avio_rl24(io)
        } else {
            avio_rl16(io)
        }
    }
}

impl InputFormat for MviDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        // mvi.c has no read_probe: the format is selected by extension.
        0
    }

    fn name(&self) -> &'static str {
        "mvi"
    }

    fn long_name(&self) -> &'static str {
        "Motion Pixels MVI"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // ast = avformat_new_stream(); vst = avformat_new_stream();
        ctx.new_stream();
        ctx.new_stream();
        // ff_alloc_extradata(vst->codecpar, 2)
        ctx.streams[MVI_VIDEO_STREAM_INDEX as usize]
            .codecpar
            .extradata = vec![0u8; 2];

        let version = avio_r8(io);
        let ed0 = avio_r8(io);
        let ed1 = avio_r8(io);
        {
            let vst = &mut ctx.streams[MVI_VIDEO_STREAM_INDEX as usize];
            vst.codecpar.extradata[0] = ed0 as u8;
            vst.codecpar.extradata[1] = ed1 as u8;
        }
        let frames_count = avio_rl32(io);
        let msecs_per_frame = avio_rl32(io);
        let width = avio_rl16(io);
        let height = avio_rl16(io);
        avio_r8(io);
        let sample_rate = avio_rl16(io);
        let audio_data_size = avio_rl32(io) as i32;
        avio_r8(io);
        let player_version = avio_rl32(io);
        avio_rl16(io);
        avio_r8(io);

        {
            let vst = &mut ctx.streams[MVI_VIDEO_STREAM_INDEX as usize];
            vst.codecpar.width = width as i32;
            vst.codecpar.height = height as i32;
        }
        ctx.streams[MVI_AUDIO_STREAM_INDEX as usize]
            .codecpar
            .sample_rate = sample_rate as i32;

        if frames_count == 0 || audio_data_size <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if version != 7 || player_version > 213 {
            // av_log(s, AV_LOG_ERROR, "unhandled version (%d,%d)\n", ...);
            return Err(AVERROR_INVALIDDATA);
        }

        // avpriv_set_pts_info(ast, 64, 1, ast->codecpar->sample_rate)
        set_pts_info(
            &mut ctx.streams[MVI_AUDIO_STREAM_INDEX as usize],
            1,
            sample_rate,
        );
        {
            let ast = &mut ctx.streams[MVI_AUDIO_STREAM_INDEX as usize];
            ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            ast.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
            ast.codecpar.ch_layout = ChannelLayout {
                mask: 0x4, // AV_CH_LAYOUT_MONO
                nb_channels: 1,
            };
            ast.codecpar.bits_per_coded_sample = 8;
            ast.codecpar.bit_rate = i64::from(ast.codecpar.sample_rate) * 8;
        }

        // avpriv_set_pts_info(vst, 64, msecs_per_frame, 1000000)
        set_pts_info(
            &mut ctx.streams[MVI_VIDEO_STREAM_INDEX as usize],
            msecs_per_frame,
            1_000_000,
        );
        {
            let vst = &mut ctx.streams[MVI_VIDEO_STREAM_INDEX as usize];
            vst.avg_frame_rate = vst.time_base.inv_q();
            vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            vst.codecpar.codec_id = AV_CODEC_ID_MOTIONPIXELS;
        }

        // (vst->codecpar->width * (int64_t)vst->codecpar->height < (1 << 16))
        let area = i64::from(width as i32) * i64::from(height as i32);
        self.get_int_24 = area >= (1 << 16);

        self.audio_frame_size =
            (u64::from(audio_data_size as u32) << MVI_FRAC_BITS) / u64::from(frames_count);
        // `1 << MVI_FRAC_BITS - 1` in C is `1 << (MVI_FRAC_BITS - 1)`.
        if self.audio_frame_size <= (1u64 << (MVI_FRAC_BITS - 1)) {
            // av_log(s, AV_LOG_ERROR, "Invalid audio_data_size (%d) or frames_count (%u)\n", ...);
            return Err(AVERROR_INVALIDDATA);
        }

        // audio_size_counter = (sample_rate * 830 / audio_frame_size - 1) * audio_frame_size
        let sr = u64::from(sample_rate);
        self.audio_size_counter = sr
            .wrapping_mul(830)
            .wrapping_div(self.audio_frame_size)
            .wrapping_sub(1)
            .wrapping_mul(self.audio_frame_size);
        self.audio_size_left = audio_data_size;
        ctx.format_name = "mvi".to_string();
        ctx.format_long_name = "Motion Pixels MVI".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.video_frame_size == 0 {
            self.video_frame_size = self.get_int(io) as i32;
            if self.audio_size_left == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.audio_size_counter.wrapping_add(512)
                > u64::MAX.wrapping_sub(self.audio_frame_size)
                || self
                    .audio_size_counter
                    .wrapping_add(512)
                    .wrapping_add(self.audio_frame_size)
                    >= (u64::from(i32::MAX as u32)) << MVI_FRAC_BITS
            {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut count = (self
                .audio_size_counter
                .wrapping_add(self.audio_frame_size)
                .wrapping_add(512))
                >> MVI_FRAC_BITS;
            if count > self.audio_size_left as u64 {
                count = self.audio_size_left as u64;
            }
            if (count as i64) << MVI_FRAC_BITS > i64::from(i32::MAX) {
                return Err(AVERROR_INVALIDDATA);
            }
            let count = count as i32;
            let mut pkt = av_get_packet(io, count)?;
            pkt.stream_index = MVI_AUDIO_STREAM_INDEX;
            pkt.time_base = ctx
                .streams
                .get(MVI_AUDIO_STREAM_INDEX as usize)
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            self.audio_size_left -= count;
            // audio_size_counter += audio_frame_size - (count << MVI_FRAC_BITS)
            // (the C int shift is guarded above against overflowing INT_MAX)
            self.audio_size_counter = self
                .audio_size_counter
                .wrapping_add(self.audio_frame_size)
                .wrapping_sub((count as u64) << MVI_FRAC_BITS);
            Ok(pkt)
        } else {
            let mut pkt = av_get_packet(io, self.video_frame_size)?;
            pkt.stream_index = MVI_VIDEO_STREAM_INDEX;
            pkt.time_base = ctx
                .streams
                .get(MVI_VIDEO_STREAM_INDEX as usize)
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            self.video_frame_size = 0;
            Ok(pkt)
        }
    }
}
