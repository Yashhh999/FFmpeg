//! CRI HCA demuxer - port of `libavformat/hca.c` (`ff_hca_demuxer`,
//! FFmpeg release/9.1).
//!
//! Header: `"HCA\0"` (compared through `0x7f7f7f7f`), big-endian version and
//! data offset, then a `"fmt\0"` chunk with the channel count, 24-bit sample
//! rate, block count, and a `"comp"`/`"dec\0"` chunk holding the block size.
//! The demuxer synthesizes the 16-byte `.astc`-style HCA extradata the
//! decoder expects: `"HCA\0"`, version, data offset, the raw header tail and
//! the three key words (`hca_lowkey` / `hca_highkey` / `hca_subkey` options,
//! all 0 here - the local demuxer trait carries no options).
//!
//! `st->duration` is `1024 * block_count` in the stream time base; each
//! packet is one `block_align` block with duration 1024. There is no HCA
//! muxer in FFmpeg 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, mktag};

use crate::avio_ext::{avio_rb16, avio_skip};
use crate::pcm::av_get_packet;

/// `HCA_MASK`.
const HCA_MASK: u32 = 0x7f7f_7f7f;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `avpriv_set_pts_info(st, wrap, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// Little-endian 32-bit read from a byte slice (C reads its padded buffer).
fn rl32(data: &[u8], off: usize) -> u32 {
    let b = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
    b(off) | (b(off + 1) << 8) | (b(off + 2) << 16) | (b(off + 3) << 24)
}

/// `hca_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if rl32(data, 0) & HCA_MASK != mktag(b'H', b'C', b'A', 0) as u32 {
        return 0;
    }
    if rl32(data, 8) & HCA_MASK != mktag(b'f', b'm', b't', 0) as u32 {
        return 0;
    }
    AVPROBE_SCORE_MAX / 3
}

/// `bytestream2_get_*` cursor over the extradata: past-the-end reads return 0
/// and still advance (the C bytestream has no bound checks here).
struct ByteStream<'a> {
    data: &'a [u8],
    pos: usize,
}

impl ByteStream<'_> {
    fn byte(&mut self) -> u32 {
        let v = u32::from(self.data.get(self.pos).copied().unwrap_or(0));
        self.pos += 1;
        v
    }

    fn le32(&mut self) -> u32 {
        let lo = u32::from(self.byte() as u16) | (u32::from(self.byte() as u16) << 8);
        let hi = u32::from(self.byte() as u16) | (u32::from(self.byte() as u16) << 8);
        lo | (hi << 16)
    }

    fn be16(&mut self) -> u32 {
        let hi = self.byte();
        let lo = self.byte();
        (hi << 8) | lo
    }

    fn be24(&mut self) -> u32 {
        let a = self.byte();
        let b = self.byte();
        let c = self.byte();
        (a << 16) | (b << 8) | c
    }

    fn be32(&mut self) -> u32 {
        let hi = self.be16();
        let lo = self.be16();
        (hi << 16) | lo
    }

    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n);
    }
}

/// HCA demuxer (`ff_hca_demuxer`).
#[derive(Debug, Default)]
pub struct HcaDemuxer;

impl HcaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for HcaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "hca"
    }

    fn long_name(&self) -> &'static str {
        "CRI HCA"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 4);
        let version = avio_rb16(io);
        let data_offset = avio_rb16(io);
        if data_offset <= 8 {
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();
        let par = &mut st.codecpar;
        let extra_size = data_offset as usize + 10;
        par.extradata = vec![0u8; extra_size];

        // ffio_read_size(pb, extradata + 8, extradata_size - 8 - 10).
        let fill = data_offset as usize - 8;
        match io.avio_read(&mut par.extradata[8..8 + fill]) {
            Ok(n) if n == fill => {}
            _ => return Err(AVERROR_INVALIDDATA),
        }

        // AV_WL32 / AV_WB16 / key words at the tail.
        par.extradata[0..4].copy_from_slice(&(mktag(b'H', b'C', b'A', 0) as u32).to_le_bytes());
        par.extradata[4..6].copy_from_slice(&(version as u16).to_be_bytes());
        par.extradata[6..8].copy_from_slice(&(data_offset as u16).to_be_bytes());
        // hca_highkey, hca_lowkey, hca_subkey (AVOptions, defaults 0).
        par.extradata[extra_size - 10..extra_size - 6].copy_from_slice(&0u32.to_be_bytes());
        par.extradata[extra_size - 6..extra_size - 2].copy_from_slice(&0u32.to_be_bytes());
        par.extradata[extra_size - 2..extra_size].copy_from_slice(&0u16.to_be_bytes());

        let (channels, sample_rate, block_count, block_size) = {
            let mut gb = ByteStream {
                data: &par.extradata[8..],
                pos: 0,
            };
            if gb.le32() & HCA_MASK != mktag(b'f', b'm', b't', 0) as u32 {
                return Err(AVERROR_INVALIDDATA);
            }

            let channels = gb.byte() as i32;
            let sample_rate = gb.be24() as i32;
            let block_count = gb.be32();
            gb.skip(4);
            let chunk = gb.le32() & HCA_MASK;
            let block_size = if chunk == mktag(b'c', b'o', b'm', b'p') as u32
                || chunk == mktag(b'd', b'e', b'c', 0) as u32
            {
                gb.be16()
            } else {
                return Err(AVERROR_INVALIDDATA);
            };
            (channels, sample_rate, block_count, block_size)
        };

        par.codec_type = AVMEDIA_TYPE_AUDIO;
        par.codec_id = AV_CODEC_ID_HCA;
        par.codec_tag = 0;
        par.ch_layout.nb_channels = channels;
        par.sample_rate = sample_rate;
        if block_size < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        par.block_align = block_size as i32;
        // `st->duration = 1024 * block_count` is unsigned 32-bit arithmetic.
        st.duration = i64::from(1024u32.wrapping_mul(block_count));

        // Seek result ignored upstream.
        let _ = io.avio_seek(i64::from(data_offset), 0);
        st.time_base = set_pts_info(1, i64::from(par.sample_rate));

        ctx.format_name = "hca".to_string();
        ctx.format_long_name = "CRI HCA".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let block_align = ctx.streams.first().map_or(0, |st| st.codecpar.block_align);
        let mut pkt = av_get_packet(io, block_align)?;
        pkt.duration = 1024;
        pkt.stream_index = 0;
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}


