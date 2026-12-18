//! Westwood Studios AUD demuxer and muxer - port of
//! `libavformat/westwood_aud.c` (`ff_wsaud_demuxer`) and
//! `libavformat/westwood_audenc.c` (`ff_wsaud_muxer`), `FFmpeg` release/9.1.
//!
//! Header (little-endian, 12 bytes):
//!
//! ```text
//! [0..2)   sample rate
//! [2..6)   data size     (patched by the muxer trailer)
//! [6..10)  uncompressed size (patched by the muxer trailer)
//! [10]     flags: bit 0 = stereo, bit 1 = 16 bit samples
//! [11]     codec: 1 = Westwood SND1, 99 = IMA ADPCM
//! ```
//!
//! Chunks: `u16 size, u16 out_size, u32 0xDEAF` + `size` payload bytes.
//! For SND1 the packet is prefixed with `out_size` and `size` (both LE u16);
//! for IMA ADPCM the packet duration is `size * 2 / channels`.
//!
//! The muxer only writes codec 99 (IMA ADPCM). `AvioWrite` is write-only, so
//! the trailer's seek-back is exposed as
//! [`WsaudMuxer::write_trailer_seekable`], like the RSO muxer.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational,
};

use crate::muxio::AvioWriteSeek;
use crate::pcm::av_get_packet;

/// `AUD_HEADER_SIZE`.
pub const AUD_HEADER_SIZE: usize = 12;
/// `AUD_CHUNK_PREAMBLE_SIZE`.
pub const AUD_CHUNK_PREAMBLE_SIZE: usize = 8;
/// `AUD_CHUNK_SIGNATURE`.
pub const AUD_CHUNK_SIGNATURE: u32 = 0x0000_DEAF;

/// `av_channel_layout_default()` mask view for the 1/2 channel layouts this
/// demuxer can produce.
fn channel_layout_default(nb_channels: i32) -> ChannelLayout {
    match nb_channels {
        1 => ChannelLayout { mask: 0x4, nb_channels: 1 }, // AV_CH_LAYOUT_MONO
        2 => ChannelLayout { mask: 0x3, nb_channels: 2 }, // AV_CH_LAYOUT_STEREO
        n => ChannelLayout {
            mask: 0,
            nb_channels: n,
        },
    }
}

/// `wsaud_probe`: probabilistic header sanity checks (no magic), including
/// the first chunk signature at offset 16. Score `AVPROBE_SCORE_EXTENSION`
/// (50) on success.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < AUD_HEADER_SIZE + AUD_CHUNK_PREAMBLE_SIZE {
        return 0;
    }
    let rl16 = |off: usize| u32::from(data[off]) | (u32::from(data[off + 1]) << 8);
    let rl32 = |off: usize| {
        u32::from(data[off])
            | (u32::from(data[off + 1]) << 8)
            | (u32::from(data[off + 2]) << 16)
            | (u32::from(data[off + 3]) << 24)
    };
    let field = rl16(0);
    if !(8000..=48000).contains(&field) {
        return 0;
    }
    // Top 6 bits of the flags field are reserved.
    if data[10] & 0xFC != 0 {
        return 0;
    }
    if data[11] != 99 && data[11] != 1 {
        return 0;
    }
    if rl32(16) != AUD_CHUNK_SIGNATURE {
        return 0;
    }
    50 // AVPROBE_SCORE_EXTENSION
}

/// `ffio_read_size`: exactly `buf.len()` bytes or an error; EOF and short
/// reads become `AVERROR_INVALIDDATA` (aviobuf.c).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) | Err(rustmpeg_util::AVERROR_EOF) => return Err(AVERROR_INVALIDDATA),
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Westwood Studios AUD demuxer.
#[derive(Debug, Default)]
pub struct WsaudDemuxer;

impl WsaudDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for WsaudDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "wsaud"
    }

    fn long_name(&self) -> &'static str {
        "Westwood Studios audio"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut header = [0u8; AUD_HEADER_SIZE];
        ffio_read_size(io, &mut header)?;

        let sample_rate = i32::from(u16::from_le_bytes([header[0], header[1]]));
        let channels = i32::from(header[10] & 1) + 1;
        let codec = header[11];

        let st = ctx.new_stream();
        match codec {
            1 => {
                if channels != 1 {
                    // avpriv_request_sample(s, "Stereo WS-SND1")
                    return Err(AVERROR_PATCHWELCOME);
                }
                st.codecpar.codec_id = AV_CODEC_ID_WESTWOOD_SND1;
            }
            99 => {
                st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_WS;
                st.codecpar.bits_per_coded_sample = 4;
                st.codecpar.bit_rate = i64::from(channels) * i64::from(sample_rate) * 4;
            }
            _ => {
                // avpriv_request_sample(s, "Unknown codec")
                return Err(AVERROR_PATCHWELCOME);
            }
        }
        st.time_base = {
            let (num, den, _exact) = rustmpeg_util::av_reduce(
                1,
                i64::from(sample_rate),
                i64::from(i32::MAX),
            );
            if num > 0 && den > 0 {
                AVRational::new(num, den)
            } else {
                AVRational::new(0, 1)
            }
        };
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.ch_layout = channel_layout_default(channels);
        st.codecpar.sample_rate = sample_rate;

        ctx.format_name = "wsaud".to_string();
        ctx.format_long_name = "Westwood Studios audio".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut preamble = [0u8; AUD_CHUNK_PREAMBLE_SIZE];
        ffio_read_size(io, &mut preamble)?;

        if u32::from_le_bytes([preamble[4], preamble[5], preamble[6], preamble[7]])
            != AUD_CHUNK_SIGNATURE
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let chunk_size = i32::from(u16::from_le_bytes([preamble[0], preamble[1]]));
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let time_base = st.time_base;

        if st.codecpar.codec_id == AV_CODEC_ID_WESTWOOD_SND1 {
            let out_size = i32::from(u16::from_le_bytes([preamble[2], preamble[3]]));
            let mut pkt = AVPacket::with_capacity((chunk_size + 4) as usize);
            {
                let data = pkt.make_writable();
                ffio_read_size(io, &mut data[4..])?;
                data[0..2].copy_from_slice(&(out_size as u16).to_le_bytes());
                data[2..4].copy_from_slice(&(chunk_size as u16).to_le_bytes());
            }
            pkt.duration = i64::from(out_size);
            pkt.stream_index = 0;
            pkt.time_base = time_base;
            Ok(pkt)
        } else {
            let Ok(mut pkt) = av_get_packet(io, chunk_size) else {
                // av_get_packet() != chunk_size, errors included.
                return Err(AVERROR_INVALIDDATA);
            };
            if pkt.size() != chunk_size as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            if st.codecpar.ch_layout.nb_channels <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            // 2 samples/byte, 1 or 2 samples per frame depending on stereo.
            pkt.duration = i64::from(
                (chunk_size * 2) / st.codecpar.ch_layout.nb_channels,
            );
            // av_get_packet() unrefs an empty packet: pos resets to -1.
            if pkt.size() == 0 {
                pkt.pos = -1;
            }
            pkt.stream_index = 0;
            pkt.time_base = time_base;
            Ok(pkt)
        }
    }
}

/// `av_get_bits_per_sample` subset relevant to the muxer: ADPCM IMA WS is a
/// 4-bit codec (`av_get_exact_bits_per_sample`), everything else falls back
/// to the shared table.
fn bits_per_sample(codec_id: i32) -> i32 {
    if codec_id == AV_CODEC_ID_ADPCM_IMA_WS {
        return 4;
    }
    crate::pcm::bits_per_sample(codec_id)
}

fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    let n = io.avio_write(data)?;
    if n == data.len() {
        Ok(())
    } else {
        Err(-5) // AVERROR(EIO): short write
    }
}

fn wl16(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    write_all(io, &(v as u16).to_le_bytes())
}

fn wl32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    write_all(io, &v.to_le_bytes())
}

fn w8(io: &mut dyn AvioWrite, v: u8) -> Result<(), i32> {
    write_all(io, &[v])
}

/// Westwood Studios AUD muxer (`ff_wsaud_muxer`).
#[derive(Debug, Default)]
pub struct WsaudMuxer {
    uncomp_size: i32,
    size: i32,
}

impl WsaudMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `wsaud_write_trailer`: patch data/uncompressed sizes at offset 2.
    ///
    /// # Errors
    /// Propagates seek/write errors from the sink.
    pub fn write_trailer_seekable<S: AvioWriteSeek>(&mut self, io: &mut S) -> Result<(), i32> {
        io.avio_seek(2, 0)?;
        wl32(io, self.size as u32)?;
        wl32(io, self.uncomp_size as u32)?;
        io.avio_flush()
    }
}

impl OutputFormat for WsaudMuxer {
    fn name(&self) -> &'static str {
        "wsaud"
    }

    fn long_name(&self) -> &'static str {
        "Westwood Studios audio"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            // Upstream dereferences streams[0].
            return Err(AVERROR_INVALIDDATA);
        };
        self.uncomp_size = 0;
        self.size = 0;

        let mut flags = 0u8;
        if st.codecpar.ch_layout.nb_channels == 2 {
            flags |= 1;
        }
        // The encoder only produces 16-bit samples: 4-bit ADPCM sets bit 1.
        if bits_per_sample(st.codecpar.codec_id) == 4 {
            flags |= 2;
        }

        // Seekability is a property of the sink; the local AvioWrite trait
        // does not expose it. Upstream rejects non-seekable output in init;
        // callers that cannot seek must not use the trailer.
        wl16(io, st.codecpar.sample_rate as u32)?;
        write_all(io, &[0u8; 8])?;
        w8(io, flags)?;
        w8(io, 99)
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if pkt.size() > u16::MAX as usize / 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        wl16(io, pkt.size() as u32)?;
        wl16(io, pkt.size() as u32 * 4)?;
        wl32(io, AUD_CHUNK_SIGNATURE)?;
        write_all(io, pkt.data())?;
        // int counters, wrapping like the C build in practice.
        self.size = self.size.wrapping_add(pkt.size() as i32 + 8);
        self.uncomp_size = self.uncomp_size.wrapping_add(pkt.size() as i32 * 4);
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Non-seekable AvioWrite: upstream seeks back here. Use
        // write_trailer_seekable with a seekable sink.
        io.avio_flush()
    }
}
