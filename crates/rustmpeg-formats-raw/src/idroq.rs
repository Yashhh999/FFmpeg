//! id RoQ demuxer/muxer - port of `libavformat/idroqdec.c` (`ff_roq_demuxer`)
//! and `libavformat/idroqenc.c` (`ff_roq_muxer`), FFmpeg release/9.1.
//!
//! RoQ file layout: an 8-byte header (`0x1084`, `0xFFFFFFFF`, u16 frame rate)
//! followed by chunks, each `u16 type, u32 size, u16 argument` + payload:
//!
//! * `0x1001` INFO - first video stream, next 8 bytes are width/height u16.
//! * `0x1002` QUAD_CODEBOOK - combined with the following chunk into one
//!   video packet.
//! * `0x1011` QUAD_VQ - video packet.
//! * `0x1020`/`0x1021` SOUND_MONO/STEREO - audio packet (RoQ DPCM, 22050 Hz).
//!
//! The muxer writes the 8-byte header (frame rate from the first video
//! stream's `avg_frame_rate`) and then every packet verbatim
//! (`ff_raw_write_packet`), so its output is byte-compared against
//! `ffmpeg -i in.roq -c copy -copyinkf -r 30 -f roq out.roq`.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ROQ, AV_CODEC_ID_ROQ_DPCM, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat, OutputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::avio_ext::{EofTracked, avio_skip};
use crate::pcm::{av_get_packet, ffio_limit};

const ROQ_MAGIC_NUMBER: u16 = 0x1084;
const ROQ_CHUNK_PREAMBLE_SIZE: usize = 8;
const ROQ_AUDIO_SAMPLE_RATE: i32 = 22050;

const ROQ_INFO: u16 = 0x1001;
const ROQ_QUAD_CODEBOOK: u16 = 0x1002;
const ROQ_QUAD_VQ: u16 = 0x1011;
const ROQ_SOUND_MONO: u16 = 0x1020;
const ROQ_SOUND_STEREO: u16 = 0x1021;

/// `avpriv_set_pts_info(st, bits, num, den)`: the reduced rational replaces
/// the stream's time base only when it is valid (otherwise the 1/90000 input
/// default stays).
fn set_pts_info(st: &mut AVStream, num: i64, den: i64) {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// `ffio_read_size` (aviobuf.c): exactly `size` bytes or an error.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => return Err(AVERROR_INVALIDDATA),
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `roq_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl16 = u16::from_le_bytes([b(0), b(1)]);
    let rl32 = u32::from_le_bytes([b(2), b(3), b(4), b(5)]);
    if rl16 != ROQ_MAGIC_NUMBER || rl32 != 0xFFFF_FFFF {
        return 0;
    }
    100 // AVPROBE_SCORE_MAX
}

/// id RoQ demuxer (`ff_roq_demuxer`).
#[derive(Debug, Default)]
pub struct RoqDemuxer {
    /// `RoqDemuxContext.frame_rate`.
    frame_rate: i32,
    /// `RoqDemuxContext.width`.
    width: i32,
    /// `RoqDemuxContext.height`.
    height: i32,
    /// `RoqDemuxContext.audio_channels`.
    audio_channels: i32,
    /// `RoqDemuxContext.video_stream_index`.
    video_stream_index: i32,
    /// `RoqDemuxContext.audio_stream_index`.
    audio_stream_index: i32,
    /// `RoqDemuxContext.video_pts`.
    video_pts: i64,
    /// `RoqDemuxContext.audio_frame_count`.
    audio_frame_count: u32,
    /// Sticky `AVIOContext.eof_reached`.
    eof: bool,
}

impl RoqDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            video_stream_index: -1,
            audio_stream_index: -1,
            ..Self::default()
        }
    }
}

impl InputFormat for RoqDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "roq"
    }

    fn long_name(&self) -> &'static str {
        "id RoQ"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.frame_rate = 0;
        self.width = 0;
        self.height = 0;
        self.audio_channels = 0;
        self.video_pts = 0;
        self.audio_frame_count = 0;
        self.audio_stream_index = -1;
        self.video_stream_index = -1;
        self.eof = false;
        let mut tr = EofTracked::new(io, &mut self.eof);

        let mut preamble = [0u8; ROQ_CHUNK_PREAMBLE_SIZE];
        ffio_read_size(&mut tr, &mut preamble)?;
        self.frame_rate = i32::from(u16::from_le_bytes([preamble[6], preamble[7]]));

        // s->ctx_flags |= AVFMTCTX_NOHEADER: streams are created lazily.
        ctx.format_name = "roq".to_string();
        ctx.format_long_name = "id RoQ".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut tr = EofTracked::new(io, &mut self.eof);

        loop {
            if tr.avio_eof() {
                return Err(AVERROR_EOF);
            }

            let mut preamble = [0u8; ROQ_CHUNK_PREAMBLE_SIZE];
            ffio_read_size(&mut tr, &mut preamble)?;

            let chunk_type = u16::from_le_bytes([preamble[0], preamble[1]]);
            let mut chunk_size = i64::from(u32::from_le_bytes([
                preamble[2],
                preamble[3],
                preamble[4],
                preamble[5],
            ]));
            if chunk_size > i64::from(i32::MAX) {
                return Err(AVERROR_INVALIDDATA);
            }

            let limited = ffio_limit(&mut tr, chunk_size as i32);
            chunk_size = i64::from(limited);

            match chunk_type {
                ROQ_INFO => {
                    if self.video_stream_index == -1 {
                        let st = ctx.new_stream();
                        st.time_base = AVRational::new(1, 90000);
                        set_pts_info(st, 1, i64::from(self.frame_rate));
                        self.video_stream_index = st.index;
                        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
                        st.codecpar.codec_id = AV_CODEC_ID_ROQ;
                        st.codecpar.codec_tag = 0;

                        ffio_read_size(&mut tr, &mut preamble)?;
                        self.width = i32::from(u16::from_le_bytes([preamble[0], preamble[1]]));
                        self.height = i32::from(u16::from_le_bytes([preamble[2], preamble[3]]));
                        let st = &mut ctx.streams[self.video_stream_index as usize];
                        st.codecpar.width = self.width;
                        st.codecpar.height = self.height;
                        chunk_size -= ROQ_CHUNK_PREAMBLE_SIZE as i64;
                    }
                    // don't care about this chunk anymore
                    avio_skip(&mut tr, chunk_size);
                }

                ROQ_QUAD_CODEBOOK => {
                    if self.video_stream_index < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    // packet needs to contain both this codebook and next VQ chunk
                    let codebook_offset = tr.avio_tell() - ROQ_CHUNK_PREAMBLE_SIZE as i64;
                    let codebook_size = chunk_size;
                    avio_skip(&mut tr, codebook_size);
                    ffio_read_size(&mut tr, &mut preamble)?;
                    chunk_size = i64::from(u32::from_le_bytes([
                        preamble[2],
                        preamble[3],
                        preamble[4],
                        preamble[5],
                    ])) + (ROQ_CHUNK_PREAMBLE_SIZE * 2) as i64
                        + codebook_size;

                    if chunk_size > i64::from(i32::MAX) {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    // rewind
                    let _ = tr.avio_seek(codebook_offset, 0);

                    // load up the packet
                    let mut pkt = av_get_packet(&mut tr, chunk_size as i32)?;
                    if pkt.size() as i64 != chunk_size {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    pkt.stream_index = self.video_stream_index;
                    pkt.pts = self.video_pts;
                    self.video_pts += 1;
                    pkt.time_base = ctx.streams[self.video_stream_index as usize].time_base;
                    return Ok(pkt);
                }

                ROQ_SOUND_MONO | ROQ_SOUND_STEREO | ROQ_QUAD_VQ => {
                    if chunk_type == ROQ_SOUND_MONO || chunk_type == ROQ_SOUND_STEREO {
                        if self.audio_stream_index == -1 {
                            let st = ctx.new_stream();
                            st.time_base = AVRational::new(1, 90000);
                            set_pts_info(st, 1, i64::from(ROQ_AUDIO_SAMPLE_RATE));
                            self.audio_stream_index = st.index;
                            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                            st.codecpar.codec_id = AV_CODEC_ID_ROQ_DPCM;
                            st.codecpar.codec_tag = 0;
                            if chunk_type == ROQ_SOUND_STEREO {
                                st.codecpar.ch_layout = ChannelLayout::from_mask(0x3);
                            } else {
                                st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
                            }
                            self.audio_channels = st.codecpar.ch_layout.nb_channels;
                            st.codecpar.sample_rate = ROQ_AUDIO_SAMPLE_RATE;
                            st.codecpar.bits_per_coded_sample = 16;
                            st.codecpar.bit_rate = i64::from(self.audio_channels)
                                * i64::from(st.codecpar.sample_rate)
                                * i64::from(st.codecpar.bits_per_coded_sample);
                            st.codecpar.block_align =
                                self.audio_channels * st.codecpar.bits_per_coded_sample;
                        }
                    } else if self.video_stream_index < 0 {
                        // RoQ_QUAD_VQ without a preceding INFO chunk.
                        return Err(AVERROR_INVALIDDATA);
                    }

                    // load up the packet: av_new_packet(chunk_size + 8),
                    // preamble copied, then the payload.
                    if chunk_size < 0 {
                        return Err(-22); // av_new_packet: AVERROR(EINVAL)
                    }
                    let mut data = vec![0u8; chunk_size as usize + ROQ_CHUNK_PREAMBLE_SIZE];
                    data[..ROQ_CHUNK_PREAMBLE_SIZE].copy_from_slice(&preamble);

                    let stream_index;
                    let pts;
                    if chunk_type == ROQ_QUAD_VQ {
                        stream_index = self.video_stream_index;
                        pts = self.video_pts;
                        self.video_pts += 1;
                    } else {
                        stream_index = self.audio_stream_index;
                        pts = i64::from(self.audio_frame_count);
                        self.audio_frame_count = self
                            .audio_frame_count
                            .wrapping_add((chunk_size / i64::from(self.audio_channels)) as u32);
                    }

                    let pos = tr.avio_tell();
                    ffio_read_size(&mut tr, &mut data[ROQ_CHUNK_PREAMBLE_SIZE..])?;

                    let mut pkt = AVPacket::new(&data);
                    pkt.stream_index = stream_index;
                    pkt.pts = pts;
                    pkt.pos = pos;
                    pkt.time_base = ctx.streams[stream_index as usize].time_base;
                    return Ok(pkt);
                }

                _ => {
                    // unknown RoQ chunk
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
    }
}

/// id RoQ muxer (`ff_roq_muxer`).
#[derive(Debug, Default)]
pub struct RoqMuxer;

impl RoqMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for RoqMuxer {
    fn name(&self) -> &'static str {
        "roq"
    }

    fn long_name(&self) -> &'static str {
        "raw id RoQ"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let mut header = [0x84u8, 0x10, 0xFF, 0xFF, 0xFF, 0xFF, 0x1E, 0x00];
        for st in &ctx.streams {
            if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                if st.avg_frame_rate.den != 1 {
                    return Err(-22); // AVERROR(EINVAL)
                }
                let fps = st.avg_frame_rate.num;
                if fps > 255 {
                    return Err(-22);
                }
                header[6] = fps as u8;
                break;
            }
        }
        io.avio_write(&header)?;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // ff_raw_write_packet (rawenc.c)
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        io.avio_flush()
    }
}
