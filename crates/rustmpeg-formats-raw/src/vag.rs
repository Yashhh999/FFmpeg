//! Sony VAG (PS2/PSP ADPCM) demuxer - port of `libavformat/vag.c`
//! (`ff_vag_demuxer`, FFmpeg release/9.1).
//!
//! Header layout (big-endian words, classic 0x30-byte header):
//!
//! ```text
//! [0..4)   "VAGp"
//! [4..8)   version         4 selects the stereo channel count
//! [8..12)  reserved
//! [12..16) data size       (mono: duration = size / 16 * 28)
//! [16..20) sample rate
//! [20..)   reserved up to the first packet
//! ```
//!
//! `vag_read_header` also probes offset 0x1000 for a little-endian
//! `MKTAG('V','A','G','p')` marker: when present the file is treated as the
//! 0x1000-byte-block variant (packets start at offset 0 and `duration` is
//! rescaled once more), otherwise packets are 16-byte blocks per channel and
//! start at 0x30 (mono) / 0x80 (stereo).
//!
//! Packets are plain `av_get_packet` reads of `block_align` bytes; no
//! timestamps or durations are set by the demuxer. `st->duration` stays in
//! samples (the stream time base is 1/sample_rate).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag};

use crate::pcm::av_get_packet;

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

/// `avio_rb32`.
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    let hi = avio_rb16(io);
    let lo = avio_rb16(io);
    (hi << 16) | lo
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    let lo2 = avio_r8(io);
    let hi2 = avio_r8(io);
    lo | (hi << 8) | (lo2 << 16) | (hi2 << 24)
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

/// `vag_probe`: the first seven bytes are `"VAGp\0\0\0"`.
///
/// The probe buffer is zero-padded upstream, so short inputs read as 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if b(0) == b'V'
        && b(1) == b'A'
        && b(2) == b'G'
        && b(3) == b'p'
        && b(4) == 0
        && b(5) == 0
        && b(6) == 0
    {
        100 // AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// Sony VAG demuxer (`ff_vag_demuxer`).
#[derive(Debug, Default)]
pub struct VagDemuxer {
    /// `AVCodecParameters.block_align` of stream 0, cached for packets.
    block_align: i32,
}

impl VagDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for VagDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "vag"
    }

    fn long_name(&self) -> &'static str {
        "Sony PS2 VAG"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // Upstream creates the stream before parsing anything.
        let st = ctx.new_stream();

        avio_skip(io, 4);
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
        st.codecpar.ch_layout.nb_channels = 1 + i32::from(avio_rb32(io) == 0x0000_0004);
        avio_skip(io, 4);
        let mut duration = i64::from(avio_rb32(io));
        if st.codecpar.ch_layout.nb_channels <= 1 {
            duration = duration / 16 * 28;
        }
        st.duration = duration;
        st.codecpar.sample_rate = avio_rb32(io) as i32;
        if st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let _ = io.avio_seek(0x1000, 0);
        if avio_rl32(io) == mktag(b'V', b'A', b'G', b'p') as u32 {
            st.codecpar.block_align = 0x1000 * st.codecpar.ch_layout.nb_channels;
            let _ = io.avio_seek(0, 0);
            st.duration = st.duration / 16 * 28;
        } else {
            st.codecpar.block_align = 16 * st.codecpar.ch_layout.nb_channels;
            let _ = io.avio_seek(
                if st.codecpar.ch_layout.nb_channels > 1 {
                    0x80
                } else {
                    0x30
                },
                0,
            );
        }
        // avpriv_set_pts_info(st, 64, 1, sample_rate)
        let (num, den, _exact) =
            av_reduce(1, i64::from(st.codecpar.sample_rate), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }

        self.block_align = st.codecpar.block_align;

        ctx.format_name = "vag".to_string();
        ctx.format_long_name = "Sony PS2 VAG".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = av_get_packet(io, self.block_align)?;
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
