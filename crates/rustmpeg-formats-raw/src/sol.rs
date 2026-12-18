//! Sierra SOL demuxer — port of `libavformat/sol.c` (`ff_sol_demuxer`).
//!
//! Header layout (all little-endian, from the documents referenced by the
//! original code):
//!
//! ```text
//! u16 magic   0x0B8D (old SOL), 0x0C0D or 0x0C8D (newer SOL)
//! u32 tag     MKTAG('S','O','L',0)
//! u16 rate    sample rate
//! u8  type    bitmask: 1 = DPCM, 4 = 16-bit, 16 = stereo
//! u8  size[4] data size (skipped, not used)
//! [u8 pad]    only when magic != 0x0B8D
//! ```
//!
//! Packets are plain 4096-byte reads (`av_get_packet`, `MAX_SIZE`) with the
//! byte position recorded. The demuxer itself sets no timestamps: the pts /
//! duration seen in ffprobe output are interpolated later by
//! `compute_pkt_fields()` in demux.c from the codec's audio frame duration.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, av_reduce, mktag, pkt_flag};

/// `MAX_SIZE` in sol.c (packet read size).
const MAX_SIZE: usize = 4096;

/// `SOL_DPCM` type bit.
const SOL_DPCM: u32 = 1;
/// `SOL_16BIT` type bit.
const SOL_16BIT: u32 = 4;
/// `SOL_STEREO` type bit.
const SOL_STEREO: u32 = 16;

/// `sol_probe`: magic (low 16 bits of `AV_RL32`) plus the "SOL\0" tag.
///
/// The probe buffer in C is zero-padded, so bytes past the end of `data`
/// read as 0 here as well.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    // uint16_t magic = AV_RL32(p->buf); -> truncated to the low 16 bits.
    let magic = u16::from(b(0)) | (u16::from(b(1)) << 8);
    if (magic == 0x0B8D || magic == 0x0C0D || magic == 0x0C8D)
        && b(2) == b'S'
        && b(3) == b'O'
        && b(4) == b'L'
        && b(5) == 0
    {
        100 // AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// `sol_codec_id`.
fn sol_codec_id(magic: u32, type_: u32) -> i32 {
    if type_ & SOL_DPCM != 0 {
        return AV_CODEC_ID_SOL_DPCM;
    }
    if magic == 0x0B8D {
        return AV_CODEC_ID_PCM_U8;
    }
    if type_ & SOL_16BIT != 0 {
        return AV_CODEC_ID_PCM_S16LE;
    }
    AV_CODEC_ID_PCM_U8
}

/// `sol_codec_type` -> `codecpar->codec_tag`.
fn sol_codec_type(magic: u32, type_: u32) -> i32 {
    if magic == 0x0B8D {
        return 1; // SOL_DPCM_OLD
    }
    if type_ & SOL_DPCM != 0 {
        if type_ & SOL_16BIT != 0 {
            return 3; // SOL_DPCM_NEW16
        } else if magic == 0x0C8D {
            return 1; // SOL_DPCM_OLD
        } else {
            return 2; // SOL_DPCM_NEW8
        }
    }
    -1
}

/// `sol_channels`: old SOLs are always mono.
fn sol_channels(magic: u32, type_: u32) -> i32 {
    if magic == 0x0B8D || type_ & SOL_STEREO == 0 {
        return 1;
    }
    2
}

/// `av_channel_layout_default()` for the only counts SOL can produce.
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

/// `avio_r8` read helper: returns 0 at EOF/error.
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

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
}

/// `avio_skip`: seek forward when possible, else read and discard.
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

/// Sierra SOL demuxer.
#[derive(Debug, Default)]
pub struct SolDemuxer {}

impl SolDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }
}

impl InputFormat for SolDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "sol"
    }

    fn long_name(&self) -> &'static str {
        "Sierra SOL"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let magic = avio_rl16(io);
        let tag = avio_rl32(io);
        if tag as i32 != mktag(b'S', b'O', b'L', 0) {
            // sol.c returns -1 (AVERROR(EPERM)) here.
            return Err(-1);
        }
        let rate = avio_rl16(io);
        let type_ = avio_r8(io);
        avio_skip(io, 4); // size
        if magic != 0x0B8D {
            avio_r8(io); // newer SOLs contain a padding byte
        }

        let codec = sol_codec_id(magic, type_);
        let channels = sol_channels(magic, type_);
        let id = if codec == AV_CODEC_ID_SOL_DPCM {
            sol_codec_type(magic, type_)
        } else {
            0
        };

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_tag = id as u32;
        st.codecpar.codec_id = codec;
        st.codecpar.ch_layout = channel_layout_default(channels);
        st.codecpar.sample_rate = rate as i32;
        // avpriv_set_pts_info(st, 64, 1, rate): the reduced rational is
        // ignored (with an error log) when rate == 0, leaving time_base 0/1.
        let (num, den, _exact) = av_reduce(1, i64::from(rate), i64::from(i32::MAX));
        if num > 0 && den > 0 {
            st.time_base = AVRational::new(num, den);
        }

        ctx.format_name = "sol".to_string();
        ctx.format_long_name = "Sierra SOL".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        // av_get_packet(): pos is the position before the read.
        let pos = io.avio_tell();
        let mut data = vec![0u8; MAX_SIZE];
        let mut size = 0usize;
        while size < MAX_SIZE {
            match io.avio_read(&mut data[size..]) {
                Ok(0) => break,
                Ok(n) => size += n,
                Err(e) => return Err(e),
            }
        }
        if size == 0 {
            // append_packet_chunked(): nothing read at EOF -> AVERROR_EOF.
            return Err(AVERROR_EOF);
        }
        data.truncate(size);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.flags &= !pkt_flag::CORRUPT;
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
