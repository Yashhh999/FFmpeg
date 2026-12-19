//! GENH demuxer - port of `libavformat/genh.c` (`ff_genh_demuxer`, FFmpeg
//! release/9.1).
//!
//! "GENeric Header" audio container. All header fields are little-endian
//! 32-bit words after the `GENH` magic:
//!
//! ```text
//! channels, interleave size, sample rate, (skipped),
//! duration, codec, start offset, header size,
//! coef[0], coef[1], dsp_int_type, coef_type, coef_split[0], coef_split[1]
//! ```
//!
//! The codec word selects the codec id (and sometimes overrides
//! `block_align`); `start offset` is where payload packets begin. There is no
//! GENH muxer in FFmpeg 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, av_reduce, AVRational,
};

use crate::avio_ext::{avio_r8, avio_rl32, avio_skip, EofTracked};
use crate::pcm::av_get_packet;
use crate::xmd::channel_layout_default;

/// `ffio_read_size` (aviobuf.c): full read or error (short read -> EIO).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    match io.avio_read(buf) {
        Ok(n) if n == buf.len() => Ok(()),
        Ok(_) => Err(-5), // AVERROR(EIO)
        Err(e) => Err(e),
    }
}

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `genh_probe`: magic plus a sane channel count.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let tag = u32::from_le_bytes([b(0), b(1), b(2), b(3)]);
    if tag != u32::from_le_bytes(*b"GENH") {
        return 0;
    }
    let channels = u32::from_le_bytes([b(4), b(5), b(6), b(7)]);
    if channels == 0 || channels > 0xFFFF {
        return 0;
    }
    100 / 3 * 2 // AVPROBE_SCORE_MAX / 3 * 2
}

/// GENH demuxer (`ff_genh_demuxer`).
#[derive(Debug, Default)]
pub struct GenhDemuxer {
    dsp_int_type: u32,
    interleave_size: u32,
    eof: bool,
}

impl GenhDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for GenhDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "genh"
    }

    fn long_name(&self) -> &'static str {
        "GENeric Header"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 4);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        let channels = avio_rl32(io) as i32;
        st.codecpar.ch_layout.nb_channels = channels;
        if channels <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if channels == 1 {
            st.codecpar.ch_layout = channel_layout_default(1);
        } else if channels == 2 {
            st.codecpar.ch_layout = channel_layout_default(2);
        }
        let align = avio_rl32(io) as i32;
        self.interleave_size = align as u32;
        if align < 0 || align > i32::MAX / st.codecpar.ch_layout.nb_channels {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.block_align = align.wrapping_mul(st.codecpar.ch_layout.nb_channels);
        st.codecpar.sample_rate = avio_rl32(io) as i32;
        if st.codecpar.sample_rate < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 4);
        st.duration = i64::from(avio_rl32(io));

        let codec = avio_rl32(io);
        match codec {
            0 => st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX,
            1 | 11 => {
                st.codecpar.bits_per_coded_sample = 4;
                if st.codecpar.ch_layout.nb_channels > i32::MAX / 36 {
                    return Err(AVERROR_INVALIDDATA);
                }
                st.codecpar.block_align = 36 * st.codecpar.ch_layout.nb_channels;
                st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_WAV;
            }
            2 => st.codecpar.codec_id = AV_CODEC_ID_ADPCM_DTK,
            3 => {
                st.codecpar.codec_id = if st.codecpar.block_align > 0 {
                    AV_CODEC_ID_PCM_S16BE_PLANAR
                } else {
                    AV_CODEC_ID_PCM_S16BE
                };
            }
            4 => {
                st.codecpar.codec_id = if st.codecpar.block_align > 0 {
                    AV_CODEC_ID_PCM_S16LE_PLANAR
                } else {
                    AV_CODEC_ID_PCM_S16LE
                };
            }
            5 => {
                st.codecpar.codec_id = if st.codecpar.block_align > 0 {
                    AV_CODEC_ID_PCM_S8_PLANAR
                } else {
                    AV_CODEC_ID_PCM_S8
                };
            }
            6 => {
                if st.codecpar.block_align > i32::MAX / 1024 {
                    return Err(AVERROR_INVALIDDATA);
                }
                st.codecpar.codec_id = AV_CODEC_ID_SDX2_DPCM;
            }
            7 => {
                st.codecpar.extradata.extend_from_slice(&3u16.to_le_bytes());
                st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_WS;
            }
            10 => st.codecpar.codec_id = AV_CODEC_ID_ADPCM_AICA,
            12 => st.codecpar.codec_id = AV_CODEC_ID_ADPCM_THP,
            13 => st.codecpar.codec_id = AV_CODEC_ID_PCM_U8,
            17 => st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_QT,
            _ => return Err(AVERROR_PATCHWELCOME),
        }

        let mut start_offset = avio_rl32(io);
        let header_size = avio_rl32(io);
        if header_size > start_offset {
            return Err(AVERROR_INVALIDDATA);
        }
        if header_size == 0 {
            start_offset = 0x800;
        }

        let coef = [avio_rl32(io), avio_rl32(io)];
        self.dsp_int_type = avio_rl32(io);
        let coef_type = avio_rl32(io);
        let _coef_splitted = [avio_rl32(io), avio_rl32(io)];

        if st.codecpar.codec_id == AV_CODEC_ID_ADPCM_THP {
            if st.codecpar.ch_layout.nb_channels > 2 {
                return Err(AVERROR_PATCHWELCOME);
            }
            let nb = st.codecpar.ch_layout.nb_channels as usize;
            st.codecpar.extradata.resize(32 * nb, 0);
            for ch in 0..nb {
                if coef_type & 1 != 0 {
                    return Err(AVERROR_PATCHWELCOME);
                }
                // C ignores the avio_seek return value; a failed seek leaves
                // the position unchanged and ffio_read_size reports EOF.
                let _ = io.avio_seek(i64::from(coef[ch]), 0);
                ffio_read_size(io, &mut st.codecpar.extradata[32 * ch..32 * ch + 32])?;
            }
            if self.dsp_int_type == 1 {
                st.codecpar.block_align = 8 * st.codecpar.ch_layout.nb_channels;
                if self.interleave_size != 1
                    && self.interleave_size != 2
                    && self.interleave_size != 4
                {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }

        if st.codecpar.block_align <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let tell = io.avio_tell();
        avio_skip(io, i64::from(start_offset) - tell);
        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        ctx.format_name = "genh".to_string();
        ctx.format_long_name = "GENeric Header".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let par = &ctx.streams[0];
        let nb = par.codecpar.ch_layout.nb_channels as usize;
        let codec_id = par.codecpar.codec_id;
        let block_align = par.codecpar.block_align;

        let pkt = if self.dsp_int_type == 1 && codec_id == AV_CODEC_ID_ADPCM_THP && nb > 1 {
            let mut pb = EofTracked::new(io, &mut self.eof);
            if self.interleave_size != 2 {
                return Err(AVERROR_PATCHWELCOME);
            }
            if pb.avio_eof() {
                return Err(AVERROR_EOF);
            }
            let mut data = vec![0u8; 8 * nb];
            let interleave = self.interleave_size as usize;
            for i in 0..8 / interleave {
                for ch in 0..nb {
                    data[ch * 8 + i * interleave] = avio_r8(&mut pb) as u8;
                    data[ch * 8 + i * interleave + 1] = avio_r8(&mut pb) as u8;
                }
            }
            let mut pkt = AVPacket::new(&data);
            pkt.stream_index = 0;
            pkt
        } else if codec_id == AV_CODEC_ID_SDX2_DPCM {
            let mut pkt = av_get_packet(io, block_align * 1024)?;
            pkt.stream_index = 0;
            pkt
        } else {
            let size = if block_align != 0 {
                block_align
            } else {
                1024 * nb as i32
            };
            let mut pkt = av_get_packet(io, size)?;
            pkt.stream_index = 0;
            pkt
        };
        Ok(pkt)
    }
}
