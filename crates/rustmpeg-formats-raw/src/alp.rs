//! LEGO Racers ALP (.tun / .pcm) demuxer and muxer - port of
//! `libavformat/alp.c` (`ff_alp_demuxer`, `ff_alp_muxer`), FFmpeg release/9.1.
//!
//! Header (little-endian):
//!
//! ```text
//! [0..4)   "ALP "
//! [4..8)   header size after this field: 8 (.tun) or 12 (.pcm)
//! [8..14)  "ADPCM" + NUL (compared with strncmp(..., 6))
//! [14]     unknown (always 0)
//! [15]     channel count (1 or 2)
//! [16..20) sample rate, only when header size is 12
//! ```
//!
//! Packet payload is raw ADPCM IMA ALP. The demuxer reads at most
//! `ALP_MAX_READ_SIZE` (4096) bytes per packet, clears the corrupt flag that
//! `av_get_packet()` sets on a short read and sets the packet duration to
//! `size * 2 / channels`.
//!
//! The muxer writes the same header and then the raw packets. Its `type`
//! option (auto / tun / pcm) is modelled by [`AlpType`]; `auto` looks at the
//! URL extension (`.pcm` -> pcm, anything else -> tun), like
//! `av_match_ext(s->url, "pcm")`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, pkt_flag,
};

use crate::muxio::wl32;
use crate::pcm::av_get_packet;

/// `ALP_TAG`.
pub const ALP_TAG: u32 = u32::from_le_bytes(*b"ALP ");
/// `ALP_MAX_READ_SIZE`.
pub const ALP_MAX_READ_SIZE: i32 = 4096;
/// `AVPROBE_SCORE_MAX - 1`.
const AVPROBE_SCORE_MAX_MINUS_1: i32 = 99;

/// `av_channel_layout_default()` mask view. The demuxer only accepts 1 or 2
/// channels; other counts keep the upstream UNSPEC fallback (mask 0).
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

/// `avpriv_set_pts_info(st, 64, 1, sample_rate)`.
fn set_pts_info(sample_rate: i32) -> AVRational {
    let (num, den, _exact) =
        rustmpeg_util::av_reduce(1, i64::from(sample_rate), i64::from(i32::MAX));
    if num > 0 && den > 0 {
        AVRational::new(num, den)
    } else {
        AVRational::new(0, 1)
    }
}

fn padded(data: &[u8], off: usize) -> u8 {
    data.get(off).copied().unwrap_or(0)
}

fn rl32(data: &[u8], off: usize) -> u32 {
    u32::from(padded(data, off))
        | (u32::from(padded(data, off + 1)) << 8)
        | (u32::from(padded(data, off + 2)) << 16)
        | (u32::from(padded(data, off + 3)) << 24)
}

/// `strncmp("ADPCM", buf, 6)`: the sixth byte is the terminating NUL.
fn is_adpcm_tag(buf: &[u8]) -> bool {
    buf.len() >= 6 && buf[..6] == *b"ADPCM\0"
}

/// `strncmp("ADPCM", p->buf + 8, 6)` with AVProbeData's zero padding past the
/// end of the buffer.
fn probe_adpcm_tag(data: &[u8]) -> bool {
    (0..6).all(|i| padded(data, 8 + i) == b"ADPCM\0"[i])
}

/// `alp_probe`: tag, allowed header size and the NUL-terminated "ADPCM".
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if rl32(data, 0) != ALP_TAG {
        return 0;
    }
    let hsize = rl32(data, 4);
    if hsize != 8 && hsize != 12 {
        return 0;
    }
    if !probe_adpcm_tag(data) {
        return 0;
    }
    AVPROBE_SCORE_MAX_MINUS_1
}

/// `ffio_read_size()`: exactly `buf.len()` bytes or `AVERROR_INVALIDDATA`.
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

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let b0 = u32::from(avio_r8(io));
    let b1 = u32::from(avio_r8(io));
    let b2 = u32::from(avio_r8(io));
    let b3 = u32::from(avio_r8(io));
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

/// LEGO Racers ALP demuxer (`ff_alp_demuxer`).
#[derive(Debug, Default)]
pub struct AlpDemuxer {
    /// `ALPHeader.header_size`: 8 (.tun) or 12 (.pcm), used by `alp_seek`.
    header_size: u32,
}

impl AlpDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for AlpDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "alp"
    }

    fn long_name(&self) -> &'static str {
        "LEGO Racers ALP"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        if avio_rl32(io) != ALP_TAG {
            return Err(AVERROR_INVALIDDATA);
        }
        let header_size = avio_rl32(io);
        if header_size != 8 && header_size != 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.header_size = header_size;
        let mut adpcm = [0u8; 6];
        ffio_read_size(io, &mut adpcm)?;
        if !is_adpcm_tag(&adpcm) {
            return Err(AVERROR_INVALIDDATA);
        }
        let _unk1 = avio_r8(io);
        let num_channels = i32::from(avio_r8(io));

        let sample_rate_u32 = if header_size == 8 {
            22050
        } else {
            avio_rl32(io)
        };

        // hdr->sample_rate is uint32_t: the bound check is unsigned.
        if sample_rate_u32 > 44100 {
            // avpriv_request_sample(s, "Sample Rate > 44100")
            return Err(AVERROR_PATCHWELCOME);
        }
        let sample_rate = sample_rate_u32 as i32;

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_ALP;
        st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
        st.codecpar.sample_rate = sample_rate;

        if num_channels > 2 || num_channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.ch_layout = channel_layout_default(num_channels);
        st.codecpar.bits_per_coded_sample = 4;
        st.codecpar.block_align = 1;
        st.codecpar.bit_rate = i64::from(st.codecpar.ch_layout.nb_channels)
            * i64::from(sample_rate)
            * i64::from(st.codecpar.bits_per_coded_sample);
        st.time_base = set_pts_info(sample_rate);

        ctx.format_name = "alp".to_string();
        ctx.format_long_name = "LEGO Racers ALP".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let Some(st) = ctx.streams.first() else {
            // Upstream dereferences s->streams[0].
            return Err(AVERROR_INVALIDDATA);
        };
        let channels = st.codecpar.ch_layout.nb_channels;
        let mut pkt = av_get_packet(io, ALP_MAX_READ_SIZE)?;
        pkt.flags &= !pkt_flag::CORRUPT;
        pkt.stream_index = 0;
        // int arithmetic in C; sizes here are far below overflow.
        pkt.duration = i64::from(pkt.size() as i32 * 2 / channels);
        Ok(pkt)
    }

    /// `alp_seek`: only timestamp 0 is supported; it rewinds to the start of
    /// the payload (the header is `header_size + 8` bytes).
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
        io.avio_seek(i64::from(self.header_size) + 8, 0).map(|_| ())
    }
}

/// ALP muxer file type (`type` option).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlpType {
    /// Autodetect from the URL extension.
    #[default]
    Auto,
    /// Force a .TUN file (8-byte header, 22050 Hz implied).
    Tun,
    /// Force a .PCM file (12-byte header, explicit sample rate).
    Pcm,
}

/// `av_match_ext(filename, "pcm")` for the muxer's single extension token:
/// case-insensitive compare of the text after the last dot.
fn url_has_pcm_extension(url: &str) -> bool {
    match url.rfind('.') {
        Some(pos) => url[pos + 1..].eq_ignore_ascii_case("pcm"),
        None => false,
    }
}

/// LEGO Racers ALP muxer (`ff_alp_muxer`).
#[derive(Debug, Default)]
pub struct AlpMuxer {
    kind: AlpType,
}

impl AlpMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Muxer with an explicit `type` option value.
    #[must_use]
    pub fn with_type(kind: AlpType) -> Self {
        Self { kind }
    }

    /// Current `type` option value (after `auto` resolution, once
    /// `write_header` ran).
    #[must_use]
    pub fn kind(&self) -> AlpType {
        self.kind
    }

    /// `alp_write_init()`: resolve `auto`, then validate the stream.
    fn write_init(&mut self, ctx: &AVFormatContext) -> Result<(), i32> {
        if self.kind == AlpType::Auto {
            self.kind = if url_has_pcm_extension(&ctx.url) {
                AlpType::Pcm
            } else {
                AlpType::Tun
            };
        }
        let Some(st) = ctx.streams.first() else {
            // Upstream dereferences s->streams[0].
            return Err(AVERROR_INVALIDDATA);
        };
        let par = &st.codecpar;
        if par.ch_layout.nb_channels > 2 {
            return Err(-22); // AVERROR(EINVAL)
        }
        if par.sample_rate > 44100 {
            return Err(-22);
        }
        if self.kind == AlpType::Tun && par.sample_rate != 22050 {
            return Err(-22);
        }
        Ok(())
    }
}

fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    let n = io.avio_write(data)?;
    if n == data.len() {
        Ok(())
    } else {
        Err(-5) // AVERROR(EIO): short write
    }
}

impl OutputFormat for AlpMuxer {
    fn name(&self) -> &'static str {
        "alp"
    }

    fn long_name(&self) -> &'static str {
        "LEGO Racers ALP"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.write_init(ctx)?;
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        wl32(io, ALP_TAG)?;
        wl32(io, if self.kind == AlpType::Pcm { 12 } else { 8 })?;
        write_all(io, b"ADPCM\0")?;
        write_all(io, &[0])?;
        write_all(io, &[st.codecpar.ch_layout.nb_channels as u8])?;
        if self.kind == AlpType::Pcm {
            wl32(io, st.codecpar.sample_rate as u32)?;
        }
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // ff_raw_write_packet(): avio_write()'s return value is ignored and
        // the muxer returns 0.
        let _ = io.avio_write(pkt.data());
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
