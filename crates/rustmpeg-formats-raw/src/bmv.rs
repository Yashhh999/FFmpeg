//! Discworld II BMV demuxer - port of `libavformat/bmv.c` (`ff_bmv_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! No probe: the format is selected by extension or forced with `-f bmv`.
//! The header is implicit - two streams are always created:
//!
//! * video: `BMV_VIDEO`, 640x429, PAL8, time base 1/12;
//! * audio: `BMV_AUDIO`, stereo, 22050 Hz, time base 1/22050.
//!
//! Packets are chunks: one type byte, then a 24-bit little-endian payload
//! size and the payload. Type 0 is a no-op, type 1 ends the file. Chunk types
//! with bit 0x20 set carry an audio packet first: its size is
//! `payload[0] * 65 + 1` (which must be smaller than the chunk payload) and
//! its duration is `payload[0] * 32`; the remaining chunk is emitted as a
//! video packet on the following call.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational};

/// `BMV_AUDIO` (chunk type flag).
const BMV_AUDIO: u32 = 0x20;

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl24`.
fn avio_rl24(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let mid = avio_r8(io);
    let hi = avio_r8(io);
    lo | (mid << 8) | (hi << 16)
}

/// `ffio_read_size` (aviobuf.c): read exactly `size` bytes, else the error
/// (a short read or EOF becomes `AVERROR_INVALIDDATA`).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => return Err(AVERROR_INVALIDDATA),
            Ok(n) => filled += n,
            Err(AVERROR_EOF) => return Err(AVERROR_INVALIDDATA),
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Discworld II BMV demuxer.
#[derive(Debug)]
pub struct BmvDemuxer {
    /// `BMVContext.packet`: last chunk (type byte + payload).
    packet: Vec<u8>,
    /// `BMVContext.size`: payload size of the last chunk.
    size: i32,
    /// `BMVContext.get_next`: whether the next call reads a new chunk.
    get_next: bool,
    /// `BMVContext.audio_pos`: running audio pts.
    audio_pos: i64,
}

impl BmvDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            packet: Vec::new(),
            size: 0,
            get_next: true,
            audio_pos: 0,
        }
    }
}

impl Default for BmvDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for BmvDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        // bmv.c has no read_probe.
        0
    }

    fn name(&self) -> &'static str {
        "bmv"
    }

    fn long_name(&self) -> &'static str {
        "Discworld II BMV"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        let video = ctx.new_stream();
        video.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        video.codecpar.codec_id = AV_CODEC_ID_BMV_VIDEO;
        video.codecpar.width = 640;
        video.codecpar.height = 429;
        video.codecpar.format = AV_PIX_FMT_PAL8;
        video.time_base = AVRational::new(1, 12);

        let audio = ctx.new_stream();
        audio.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        audio.codecpar.codec_id = AV_CODEC_ID_BMV_AUDIO;
        audio.codecpar.ch_layout = ChannelLayout {
            mask: 0x3, // AV_CHANNEL_LAYOUT_STEREO
            nb_channels: 2,
        };
        audio.codecpar.sample_rate = 22050;
        audio.time_base = AVRational::new(1, 22050);

        self.get_next = true;
        self.audio_pos = 0;

        ctx.format_name = "bmv".to_string();
        ctx.format_long_name = "Discworld II BMV".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        while self.get_next {
            if io.avio_eof() {
                return Err(AVERROR_EOF);
            }
            let typ = avio_r8(io);
            if typ == 0 {
                // BMV_NOP
                continue;
            }
            if typ == 1 {
                // BMV_END
                return Err(AVERROR_EOF);
            }
            let size = avio_rl24(io) as i32;
            self.size = size;
            if size == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.packet = vec![0u8; size as usize + 1];
            self.packet[0] = typ as u8;
            ffio_read_size(io, &mut self.packet[1..])?;
            if typ & BMV_AUDIO != 0 {
                let audio_size = i32::from(self.packet[1]) * 65 + 1;
                if audio_size >= size {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut pkt = AVPacket::new(&self.packet[1..1 + audio_size as usize]);
                pkt.stream_index = 1;
                pkt.pts = self.audio_pos;
                pkt.duration = i64::from(self.packet[1]) * 32;
                self.audio_pos = self.audio_pos.wrapping_add(pkt.duration);
                self.get_next = false;
                pkt.time_base = ctx
                    .streams
                    .get(1)
                    .map_or(AVRational::new(0, 1), |st| st.time_base);
                return Ok(pkt);
            }
            break;
        }

        let mut pkt = AVPacket::new(&self.packet);
        pkt.stream_index = 0;
        self.get_next = true;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
