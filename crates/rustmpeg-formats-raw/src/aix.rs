//! CRI AIX demuxer - port of `libavformat/aixdec.c` (`ff_aix_demuxer`,
//! FFmpeg release/9.1).
//!
//! `"AIXF"` file: big-endian first-data offset at 4 (the demuxer adds 8),
//! segment count at 24, a segment list of 0x10-byte entries from 0x20, then a
//! stream list (`u8 count`, 7 skipped, per stream BE32 sample rate + u8
//! channels + 3 skipped). At the first data offset each stream has an
//! `"AIXP"` chunk (`BE32 size`, 8 skipped, extradata of `size - 8`). Packets
//! are `"AIXP"` chunks: `u8 stream index`, `u8 stream count`, `BE16 duration`,
//! `BE32 sequence`, payload of `size - 8`; an `"AIXE"` chunk first skips one
//! chunk per stream. A negative sequence returns an empty packet. There is no
//! AIX muxer in FFmpeg 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag,
};

use crate::avio_ext::{
    EofTracked, avio_r8, avio_rb16, avio_rb32, avio_rl32, avio_skip,
};
use crate::pcm::av_get_packet;

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// Little-endian 32-bit read from a byte slice.
fn rl32(data: &[u8], off: usize) -> u32 {
    let b = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
    b(off) | (b(off + 1) << 8) | (b(off + 2) << 16) | (b(off + 3) << 24)
}

/// Big-endian 32-bit read from a byte slice.
fn rb32(data: &[u8], off: usize) -> u32 {
    let b = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
    (b(off) << 24) | (b(off + 1) << 16) | (b(off + 2) << 8) | b(off + 3)
}

/// `aix_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if rl32(data, 0) != mktag(b'A', b'I', b'X', b'F') as u32
        || rb32(data, 8) != 0x0100_0014
        || rb32(data, 12) != 0x0000_0800
    {
        return 0;
    }
    100 // AVPROBE_SCORE_MAX
}

/// AIX demuxer (`ff_aix_demuxer`).
#[derive(Debug, Default)]
pub struct AixDemuxer {
    eof: bool,
}

impl AixDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for AixDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "aix"
    }

    fn long_name(&self) -> &'static str {
        "CRI AIX"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 4);
        let first_offset = avio_rb32(io).wrapping_add(8);
        avio_skip(io, 16);
        let nb_segments = avio_rb16(io);
        if nb_segments == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let stream_list_offset = 0x20u32
            .wrapping_add(0x10u32.wrapping_mul(nb_segments))
            .wrapping_add(0x10);
        if stream_list_offset >= first_offset {
            return Err(AVERROR_INVALIDDATA);
        }
        // Seek result ignored upstream.
        let _ = io.avio_seek(i64::from(stream_list_offset), 0);
        let nb_streams = avio_r8(io);
        if nb_streams == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 7);
        for _ in 0..nb_streams {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_ADPCM_ADX;
            st.codecpar.sample_rate = avio_rb32(io) as i32;
            st.codecpar.ch_layout.nb_channels = avio_r8(io) as i32;
            st.time_base = set_pts_info(1, i64::from(st.codecpar.sample_rate));
            avio_skip(io, 3);
        }

        // Seek result ignored upstream.
        let _ = io.avio_seek(i64::from(first_offset), 0);
        for i in 0..nb_streams as usize {
            if avio_rl32(io) != mktag(b'A', b'I', b'X', b'P') as u32 {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = avio_rb32(io);
            if size <= 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_skip(io, 8);
            // ff_get_extradata: the return value is ignored by the demuxer, a
            // failed allocation or read frees the extradata again.
            let n = (size - 8) as usize;
            let mut ed = Vec::new();
            if n > i32::MAX as usize - 64 || ed.try_reserve_exact(n).is_err() {
                ctx.streams[i].codecpar.extradata.clear();
                continue;
            }
            ed.resize(n, 0);
            match io.avio_read(&mut ed) {
                Ok(read) if read == n => ctx.streams[i].codecpar.extradata = ed,
                _ => ctx.streams[i].codecpar.extradata.clear(),
            }
        }

        ctx.format_name = "aix".to_string();
        ctx.format_long_name = "CRI AIX".to_string();
        Ok(())
    }

    // The final loop iteration's chunk/size values are dead stores, exactly
    // like the C code (they are re-read after the loop).
    #[allow(unused_assignments)]
    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pb = EofTracked::new(io, &mut self.eof);
        let nb_streams = ctx.streams.len() as u32;
        let mut pos = pb.avio_tell();

        if pb.avio_eof() {
            return Err(AVERROR_EOF);
        }
        let mut chunk = avio_rl32(&mut pb);
        let mut size = avio_rb32(&mut pb);
        if chunk == mktag(b'A', b'I', b'X', b'E') as u32 {
            avio_skip(&mut pb, i64::from(size));
            for _ in 0..nb_streams {
                if pb.avio_eof() {
                    return Err(AVERROR_EOF);
                }
                chunk = avio_rl32(&mut pb);
                size = avio_rb32(&mut pb);
                avio_skip(&mut pb, i64::from(size));
            }
            pos = pb.avio_tell();
            chunk = avio_rl32(&mut pb);
            size = avio_rb32(&mut pb);
        }

        if chunk != mktag(b'A', b'I', b'X', b'P') as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if size <= 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let index = avio_r8(&mut pb);
        if avio_r8(&mut pb) != nb_streams || index >= nb_streams {
            return Err(AVERROR_INVALIDDATA);
        }
        let duration = avio_rb16(&mut pb);
        let sequence = avio_rb32(&mut pb) as i32;
        if sequence < 0 {
            avio_skip(&mut pb, i64::from(size) - 8);
            return Ok(AVPacket::new(&[]));
        }

        let mut pkt = av_get_packet(&mut pb, (size - 8) as i32)?;
        pkt.stream_index = index as i32;
        pkt.duration = i64::from(duration);
        pkt.pos = pos;
        pkt.time_base = ctx
            .streams
            .get(index as usize)
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}
