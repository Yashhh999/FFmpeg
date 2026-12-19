//! Funcom ISS audio demuxer - port of `libavformat/iss.c` (`ff_iss_demuxer`),
//! FFmpeg release/9.1.
//!
//! The file starts with a space-separated text header:
//!
//! ```text
//! IMA_ADPCM_Sound <packet_size> <file_id> <out_size> <stereo>
//!     <unknown1> <rate_divisor> <unknown2> <version> <size>
//! ```
//!
//! followed by raw IMA ADPCM packets of `packet_size` bytes. The stream is
//! mono/stereo per the `stereo` token, `sample_rate = 44100 / rate_divisor`
//! (when `rate_divisor > 0`) and each packet's pts is its byte offset divided
//! by `channels * 2` (4-bit samples).
//!
//! `read_packet` returns `AVERROR_INVALIDDATA` for any packet that is not
//! exactly `packet_size` bytes - including a clean EOF, which is what the
//! upstream demuxer does.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::pcm::av_get_packet;

/// `ISS_SIG`.
pub const ISS_SIG: &[u8; 15] = b"IMA_ADPCM_Sound";
/// `MAX_TOKEN_SIZE`.
const MAX_TOKEN_SIZE: usize = 20;

/// `avio_r8` (aviobuf.c): one byte, 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `get_token` (iss.c): read up to a space/NUL; a NUL terminator consumes one
/// extra byte. The token is truncated to `MAX_TOKEN_SIZE - 1` characters.
fn get_token(io: &mut dyn AvioRead) -> String {
    let mut out = Vec::new();
    loop {
        let c = avio_r8(io);
        if c == 0 {
            avio_r8(io);
            break;
        }
        if c == b' ' {
            break;
        }
        if out.len() < MAX_TOKEN_SIZE - 1 {
            out.push(c);
        }
    }
    // C keeps raw bytes in a char[]; from_utf8_lossy only affects the rare
    // non-ASCII token, which can never parse as an integer anyway.
    String::from_utf8_lossy(&out).into_owned()
}

/// `sscanf(token, "%d", &v)`: leading whitespace, optional sign, digits.
fn parse_int(token: &str) -> Option<i32> {
    let t = token.trim_start();
    let b = t.as_bytes();
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let digits = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == digits {
        return None;
    }
    t[..i].parse::<i32>().ok()
}

/// `iss_probe` (iss.c): `strncmp(buf, ISS_SIG, 15) == 0` -> `AVPROBE_SCORE_MAX`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < ISS_SIG.len() || &data[..ISS_SIG.len()] != ISS_SIG {
        return 0;
    }
    100 // AVPROBE_SCORE_MAX
}

/// Funcom ISS demuxer.
#[derive(Debug, Default)]
pub struct IssDemuxer {
    packet_size: i32,
    sample_start_pos: i64,
}

impl IssDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The parsed packet size (the `packet_size` token).
    #[must_use]
    pub fn packet_size(&self) -> i32 {
        self.packet_size
    }
}

impl InputFormat for IssDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "iss"
    }

    fn long_name(&self) -> &'static str {
        "Funcom ISS"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let _ = get_token(io); // "IMA_ADPCM_Sound"
        let token = get_token(io); // packet size
        let Some(packet_size) = parse_int(&token) else {
            return Err(AVERROR_INVALIDDATA);
        };
        self.packet_size = packet_size;
        let _ = get_token(io); // File ID
        let _ = get_token(io); // out size
        let token = get_token(io); // stereo
        let Some(stereo) = parse_int(&token) else {
            return Err(AVERROR_INVALIDDATA);
        };
        let _ = get_token(io); // Unknown1
        let token = get_token(io); // RateDivisor
        let Some(rate_divisor) = parse_int(&token) else {
            return Err(AVERROR_INVALIDDATA);
        };
        let _ = get_token(io); // Unknown2
        let _ = get_token(io); // Version ID
        let _ = get_token(io); // Size

        if self.packet_size <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.sample_start_pos = io.avio_tell();

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_ISS;
        st.codecpar.ch_layout = if stereo != 0 {
            ChannelLayout {
                mask: 0x3,
                nb_channels: 2,
            } // AV_CHANNEL_LAYOUT_STEREO
        } else {
            ChannelLayout {
                mask: 0x4,
                nb_channels: 1,
            } // AV_CHANNEL_LAYOUT_MONO
        };
        st.codecpar.sample_rate = 44100;
        if rate_divisor > 0 {
            st.codecpar.sample_rate /= rate_divisor;
        }
        st.codecpar.bits_per_coded_sample = 4;
        st.codecpar.bit_rate = i64::from(st.codecpar.ch_layout.nb_channels)
            * i64::from(st.codecpar.sample_rate)
            * i64::from(st.codecpar.bits_per_coded_sample);
        st.codecpar.block_align = self.packet_size;
        // avpriv_set_pts_info(st, 32, 1, sample_rate): invalid rates leave
        // the time base untouched.
        let (num, den, _exact) =
            av_reduce(1, i64::from(st.codecpar.sample_rate), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }

        ctx.format_name = "iss".to_string();
        ctx.format_long_name = "Funcom ISS".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // int ret = av_get_packet(pb, pkt, packet_size);
        // if (ret != packet_size) return AVERROR_INVALIDDATA;
        let Ok(mut pkt) = av_get_packet(io, self.packet_size) else {
            return Err(AVERROR_INVALIDDATA);
        };
        if pkt.size() != self.packet_size as usize {
            return Err(AVERROR_INVALIDDATA);
        }

        pkt.stream_index = 0;
        pkt.pts = io.avio_tell() - self.sample_start_pos;
        if let Some(st) = ctx.streams.first() {
            if st.codecpar.ch_layout.nb_channels > 0 {
                pkt.pts /= i64::from(st.codecpar.ch_layout.nb_channels * 2);
            }
            // Local harness convention: packets carry the stream time base.
            pkt.time_base = st.time_base;
        }
        Ok(pkt)
    }
}
