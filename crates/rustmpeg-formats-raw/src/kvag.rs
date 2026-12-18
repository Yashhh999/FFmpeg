//! Simon & Schuster Interactive VAG (KVAG) demuxer - port of the
//! `CONFIG_KVAG_DEMUXER` half of `libavformat/kvag.c`
//! (`ff_kvag_demuxer`, FFmpeg release/9.1).
//!
//! Header layout (14 bytes, little-endian):
//!
//! ```text
//! [0..4)   "KVAG" (magic, read but not re-validated)
//! [4..8)   data size
//! [8..12)  sample rate
//! [12..14) stereo flag (any nonzero value means two channels)
//! ```
//!
//! The stream is `ADPCM_IMA_SSI`, `AV_SAMPLE_FMT_S16`, block align 1 and
//! packets are 4096-byte `av_get_packet` reads. Unlike the other VAG
//! demuxers, `kvag_read_packet` sets the packet duration
//! (`size * 8 / bits_per_coded_sample / channels`) and clears the CORRUPT
//! flag that a short final read would otherwise leave set. There are no
//! timestamps; `read_seek` only accepts pts 0 and rewinds to the payload.
//!
//! The KVAG muxer in the same C file is not ported here (documented limit).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, pkt_flag};

use crate::pcm::av_get_packet;

/// `KVAG_HEADER_SIZE`.
pub const KVAG_HEADER_SIZE: i64 = 14;
/// `KVAG_MAX_READ_SIZE` (packet read size).
pub const KVAG_MAX_READ_SIZE: i32 = 4096;
/// `AVPROBE_SCORE_EXTENSION` + 1.
const KVAG_PROBE_SCORE: i32 = 51;

/// `ffio_read_size`: fill `buf` completely or fail. A short read (including
/// EOF) becomes `AVERROR_INVALIDDATA`; real IO errors are propagated.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e != AVERROR_EOF => return Err(e),
            Err(_) => break,
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `kvag_probe`: `AV_RL32(buf) == MKTAG('K','V','A','G')`.
///
/// The probe buffer is zero-padded upstream, so short inputs read as 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let tag = u32::from(b(0))
        | (u32::from(b(1)) << 8)
        | (u32::from(b(2)) << 16)
        | (u32::from(b(3)) << 24);
    if tag == u32::from_le_bytes(*b"KVAG") {
        KVAG_PROBE_SCORE
    } else {
        0
    }
}

/// `av_channel_layout_default()` for the only counts KVAG can produce.
fn channel_layout_default(nb_channels: i32) -> ChannelLayout {
    match nb_channels {
        1 => ChannelLayout {
            mask: 0x4,
            nb_channels: 1,
        }, // AV_CH_LAYOUT_MONO
        2 => ChannelLayout {
            mask: 0x3,
            nb_channels: 2,
        }, // AV_CH_LAYOUT_STEREO
        n => ChannelLayout {
            mask: 0,
            nb_channels: n,
        },
    }
}

/// Simon & Schuster Interactive VAG demuxer (`ff_kvag_demuxer`).
#[derive(Debug, Default)]
pub struct KvagDemuxer {}

impl KvagDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }
}

impl InputFormat for KvagDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "kvag"
    }

    fn long_name(&self) -> &'static str {
        "Simon & Schuster Interactive VAG"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // Upstream creates the stream before parsing anything.
        let st = ctx.new_stream();

        let mut buf = [0u8; KVAG_HEADER_SIZE as usize];
        ffio_read_size(io, &mut buf)?;

        let _magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let data_size = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let sample_rate = i32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let stereo = u16::from_le_bytes([buf[12], buf[13]]);

        if sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let par = &mut st.codecpar;
        par.codec_type = AVMEDIA_TYPE_AUDIO;
        par.codec_id = AV_CODEC_ID_ADPCM_IMA_SSI;
        par.format = rustmpeg_util::AV_SAMPLE_FMT_S16;

        // av_channel_layout_default(&par->ch_layout, !!hdr.stereo + 1)
        par.ch_layout = channel_layout_default(i32::from(stereo != 0) + 1);
        par.sample_rate = sample_rate;
        par.bits_per_coded_sample = 4;
        par.block_align = 1;
        par.bit_rate = (par.ch_layout.nb_channels as u64
            * sample_rate as u64
            * par.bits_per_coded_sample as u64) as i64;

        // avpriv_set_pts_info(st, 64, 1, par->sample_rate)
        let (num, den, _exact) = av_reduce(1, i64::from(par.sample_rate), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }
        st.start_time = 0;
        // uint32_t data_size * (8 / 4) / channels, wrapping, then widened.
        st.duration = i64::from(
            data_size.wrapping_mul((8 / par.bits_per_coded_sample) as u32)
                / par.ch_layout.nb_channels as u32,
        );

        ctx.format_name = "kvag".to_string();
        ctx.format_long_name = "Simon & Schuster Interactive VAG".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = av_get_packet(io, KVAG_MAX_READ_SIZE)?;
        pkt.flags &= !pkt_flag::CORRUPT;
        pkt.stream_index = 0;
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        // ret * (8 / bits_per_coded_sample) / channels
        pkt.duration = (pkt.size() as i32 * (8 / st.codecpar.bits_per_coded_sample)
            / st.codecpar.ch_layout.nb_channels) as i64;
        pkt.time_base = st.time_base;
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        if ts != 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        match io.avio_seek(KVAG_HEADER_SIZE, 0) {
            Ok(_) => Ok(()),
            Err(e) => Err(e),
        }
    }
}
