//! Sony PS3 MSF demuxer - port of `libavformat/msf.c` (`ff_msf_demuxer`,
//! FFmpeg release/9.1).
//!
//! Header layout (big-endian, 64 bytes total):
//!
//! ```text
//! [0..4)   "MSF\0" (only 'M','S','F' are checked by the probe)
//! [4..8)   codec id
//! [8..12)  channel count
//! [12..16) data size (only used for the stream duration estimate)
//! [16..20) sample rate
//! [20..64) zero padding (the demuxer seeks to offset 0x40)
//! ```
//!
//! Packets are plain reads of `packet_size` bytes (`av_get_packet`), where
//! `packet_size` is `block_align` for the block codecs and
//! `1024 * channels` otherwise. No timestamps are set by the demuxer.
//!
//! There is no MSF muxer in FFmpeg 9.1 (no encoder writes this container),
//! so the fixtures are crafted from the header logic and checked against
//! ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, av_reduce};

use crate::pcm::{av_get_packet, exact_bits_per_sample};

/// `MSFDemuxContext.packet_size`.
#[derive(Debug, Default)]
pub struct MsfDemuxer {
    packet_size: i32,
}

impl MsfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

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

/// `msf_probe`: "MSF", non-zero words at 8 and 16, full score for known
/// codecs (<= 16) and one fifth for unsupported ones.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if b(0) != b'M' || b(1) != b'S' || b(2) != b'F' {
        return 0;
    }
    let rb32 = |off: usize| u32::from_be_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)]);
    if rb32(8) == 0 {
        return 0;
    }
    if rb32(16) == 0 {
        return 0;
    }
    if rb32(4) > 16 {
        return 100 / 5; // unsupported / unknown codec
    }
    100 / 3 * 2
}

/// `av_get_audio_frame_duration2` (libavcodec/utils.c) restricted to the
/// codecs `msf_read_header` can create. `frame_bytes` is the header `size`
/// converted from unsigned to int like the C call.
fn audio_frame_duration2(par: &AVCodecParameters, frame_bytes: i32) -> i32 {
    let ch = par.ch_layout.nb_channels;
    let ba = par.block_align;
    let framecount = if ba > 0 && frame_bytes / ba > 0 {
        frame_bytes / ba
    } else {
        1
    };
    let mut bps = exact_bits_per_sample(par.codec_id);
    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return ((i64::from(frame_bytes) * 8) / (i64::from(bps) * i64::from(ch))) as i32;
    }
    bps = par.bits_per_coded_sample;
    let _ = bps;

    match par.codec_id {
        AV_CODEC_ID_ATRAC3 => {
            if framecount > i32::MAX / 1024 {
                return 0;
            }
            return 1024 * framecount;
        }
        _ => {}
    }

    if par.sample_rate > 0 && par.codec_id == AV_CODEC_ID_MP3 {
        return if par.sample_rate <= 24000 { 576 } else { 1152 };
    }

    if frame_bytes > 0 && ch > 0 && ch < i32::MAX / 16 {
        if par.codec_id == AV_CODEC_ID_ADPCM_PSX {
            let fb = frame_bytes / (16 * ch);
            if fb > i32::MAX / 28 {
                return 0;
            }
            return fb.wrapping_mul(28);
        }
    }

    // Fall back on using frame_size (unreachable for MSF codecs, kept for
    // completeness of the port).
    if par.frame_size > 1 && frame_bytes != 0 {
        return par.frame_size;
    }
    0
}

impl InputFormat for MsfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "msf"
    }

    fn long_name(&self) -> &'static str {
        "Sony PS3 MSF"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 4);

        // Upstream registers the stream before validating anything below.
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;

        let codec = avio_rb32(io);
        st.codecpar.ch_layout.nb_channels = avio_rb32(io) as i32;
        if st.codecpar.ch_layout.nb_channels <= 0
            || st.codecpar.ch_layout.nb_channels >= i32::MAX / 1024
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let size = avio_rb32(io);
        st.codecpar.sample_rate = avio_rb32(io) as i32;
        if st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // avio_rb32(s->pb); /* byte flags with encoder info */ -- not read upstream.

        let channels = st.codecpar.ch_layout.nb_channels;
        match codec {
            0 => st.codecpar.codec_id = AV_CODEC_ID_PCM_S16BE,
            1 => st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE,
            3 => {
                st.codecpar.block_align = 16 * channels;
                st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
            }
            4 | 5 | 6 => {
                st.codecpar.block_align = (if codec == 4 {
                    96
                } else if codec == 5 {
                    152
                } else {
                    192
                }) * channels;
                if channels > i32::from(u16::MAX) / 2048 {
                    return Err(AVERROR_INVALIDDATA);
                }
                // ff_alloc_extradata(st->codecpar, 14)
                let mut extradata = vec![0u8; 14];
                let wl16 = |buf: &mut [u8], off: usize, v: u16| {
                    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
                };
                wl16(&mut extradata, 0, 1); // version
                wl16(&mut extradata, 2, (2048 * channels) as u16); // unknown size
                wl16(&mut extradata, 6, u16::from(codec == 4)); // joint stereo
                wl16(&mut extradata, 8, u16::from(codec == 4)); // joint stereo (repeat?)
                wl16(&mut extradata, 10, 1);
                st.codecpar.extradata = extradata;
                st.codecpar.codec_id = AV_CODEC_ID_ATRAC3;
            }
            7 => {
                // ffstream(st)->need_parsing = AVSTREAM_PARSE_FULL_RAW (no
                // local field: parsing is a demux-core concern).
                st.codecpar.codec_id = AV_CODEC_ID_MP3;
            }
            _ => {
                // avpriv_request_sample(s, "Codec %d", codec);
                return Err(AVERROR_PATCHWELCOME);
            }
        }

        self.packet_size = if st.codecpar.block_align != 0 {
            st.codecpar.block_align
        } else {
            1024 * st.codecpar.ch_layout.nb_channels
        };
        st.duration = i64::from(audio_frame_duration2(&st.codecpar, size as i32));

        let pos = io.avio_tell();
        avio_skip(io, 0x40 - pos);

        // avpriv_set_pts_info(st, 64, 1, sample_rate)
        let (num, den, _exact) =
            av_reduce(1, i64::from(st.codecpar.sample_rate), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }

        ctx.format_name = "msf".to_string();
        ctx.format_long_name = "Sony PS3 MSF".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = av_get_packet(io, self.packet_size)?;
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
