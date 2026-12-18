//! Berkeley/IRCAM/CARL Sound Format demuxer and muxer - port of
//! `libavformat/ircamdec.c` (`ff_ircam_demuxer`), `libavformat/ircamenc.c`
//! (`ff_ircam_muxer`) and the codec tag tables in `libavformat/ircam.c`,
//! FFmpeg release/9.1.
//!
//! Header (1024 bytes):
//!
//! ```text
//! [0..4)    magic word, read little endian; selects endianness of the rest
//! [4..8)    sample rate as the bit pattern of an IEEE-754 float
//! [8..12)   channels
//! [12..16)  codec tag (from ff_codec_ircam_{le,be}_tags)
//! [16..1024) zero padding (skipped)
//! ```
//!
//! The magic table is matched against the little-endian read value:
//! `0x64A30200`/`0x64A30400`/`0x0001A364`/`0x0003A364` select little endian,
//! `0x64A30100`/`0x64A30300`/`0x0002A364` big endian. The muxer always writes
//! `0x0001A364` and the little-endian tag table.
//!
//! Packet payload is raw PCM read by `ff_pcm_read_packet`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_q2intfloat, av_reduce, averror};

use crate::muxio::{fill_zero, wl32};
use crate::pcm::{PcmState, bits_per_sample, pcm_read_packet, pcm_read_seek};

/// `AVPROBE_SCORE_MAX / 4 * 3`.
const AVPROBE_SCORE_IRCAM: i32 = 100 / 4 * 3;

/// `FF_SANE_NB_CHANNELS` (libavcodec/internal.h).
pub const FF_SANE_NB_CHANNELS: u32 = 512;

/// `AVERROR(ENOSYS)`.
fn enosys() -> i32 {
    averror(38)
}

/// `ff_codec_ircam_le_tags` (ircam.c).
pub const IRCAM_LE_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_ALAW, 0x10001),
    (AV_CODEC_ID_PCM_F32LE, 0x00004),
    (AV_CODEC_ID_PCM_F64LE, 0x00008),
    (AV_CODEC_ID_PCM_MULAW, 0x20001),
    (AV_CODEC_ID_PCM_S16LE, 0x00002),
    (AV_CODEC_ID_PCM_S24LE, 0x00003),
    (AV_CODEC_ID_PCM_S32LE, 0x40004),
    (AV_CODEC_ID_PCM_S8, 0x00001),
];

/// `ff_codec_ircam_be_tags` (ircam.c).
pub const IRCAM_BE_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_ALAW, 0x10001),
    (AV_CODEC_ID_PCM_F32BE, 0x00004),
    (AV_CODEC_ID_PCM_F64BE, 0x00008),
    (AV_CODEC_ID_PCM_MULAW, 0x20001),
    (AV_CODEC_ID_PCM_S16BE, 0x00002),
    (AV_CODEC_ID_PCM_S24BE, 0x00003),
    (AV_CODEC_ID_PCM_S32BE, 0x40004),
    (AV_CODEC_ID_PCM_S8, 0x00001),
];

/// `ff_codec_get_id(tags, tag)`.
#[must_use]
pub fn codec_get_id(tags: &[(i32, u32)], tag: u32) -> i32 {
    tags.iter()
        .find(|&&(_, t)| t == tag)
        .map_or(AV_CODEC_ID_NONE, |&(id, _)| id)
}

/// `ff_codec_get_tag(tags, codec_id)`.
#[must_use]
pub fn codec_get_tag(tags: &[(i32, u32)], codec_id: i32) -> u32 {
    tags.iter()
        .find(|&&(id, _)| id == codec_id)
        .map_or(0, |&(_, tag)| tag)
}

/// `avio_r8`: returns 0 at EOF/error.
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

/// `av_int2float` (intfloat.h).
fn int2float(v: u32) -> f32 {
    f32::from_bits(v)
}

/// `lrintf` (round to nearest, ties to even, the default FP rounding mode).
///
/// The C return type is `long`, which is 32-bit on the Windows oracle: a
/// value outside i32 range (and NaN/±inf) converts to `LONG_MIN` there
/// (x86 `cvtss2si`), so that is what we model.
fn lrintf(v: f32) -> u32 {
    let r = v.round_ties_even();
    if !(r >= -2_147_483_648.0 && r < 2_147_483_648.0) {
        return i32::MIN as u32;
    }
    (r as i32) as u32
}

/// `avpriv_set_pts_info(st, 64, num, den)`: reduced time base, kept at the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: u32, den: u32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `ircam_probe`: the magic byte patterns, with the upstream precedence
/// quirk - the non-zero words at offset 4 and 8 are only required for the
/// second alternative (`A || (B && C && D)`), because `&&` binds tighter
/// than `||`.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rn32 = |off: usize| u32::from_ne_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)]);
    let first = b(0) == 0x64 && b(1) == 0xA3 && b(3) == 0x00 && (1..=4).contains(&b(2));
    let second = b(3) == 0x64
        && b(2) == 0xA3
        && b(0) == 0x00
        && (1..=3).contains(&b(1))
        && rn32(4) != 0
        && rn32(8) != 0;
    if first || second {
        AVPROBE_SCORE_IRCAM
    } else {
        0
    }
}

/// IRCAM demuxer (`ff_ircam_demuxer`).
#[derive(Debug, Default)]
pub struct IrcamDemuxer {
    state: PcmState,
}

impl IrcamDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for IrcamDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ircam"
    }

    fn long_name(&self) -> &'static str {
        "Berkeley/IRCAM/CARL Sound Format"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let magic = avio_rl32(io);
        // { magic, is_le } from ircamdec.c; None = no table match.
        let le = match magic {
            0x64A3_0100 | 0x64A3_0300 | 0x0002_A364 => Some(false),
            0x64A3_0200 | 0x64A3_0400 | 0x0001_A364 | 0x0003_A364 => Some(true),
            _ => None,
        };

        let sample_rate: u32;
        let channels: u32;
        let tag: u32;
        let tags: &[(i32, u32)];
        match le {
            Some(true) => {
                sample_rate = lrintf(int2float(avio_rl32(io)));
                channels = avio_rl32(io);
                tag = avio_rl32(io);
                tags = IRCAM_LE_TAGS;
            }
            Some(false) => {
                sample_rate = lrintf(int2float(avio_rb32(io)));
                channels = avio_rb32(io);
                tag = avio_rb32(io);
                tags = IRCAM_BE_TAGS;
            }
            None => return Err(AVERROR_INVALIDDATA),
        }

        if channels == 0 || sample_rate == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.ch_layout.nb_channels = channels as i32;
        if st.codecpar.ch_layout.nb_channels as u32 > FF_SANE_NB_CHANNELS {
            return Err(enosys());
        }
        st.codecpar.sample_rate = sample_rate as i32;

        st.codecpar.codec_id = codec_get_id(tags, tag);
        if st.codecpar.codec_id == AV_CODEC_ID_NONE {
            // "unknown tag %x"
            return Err(AVERROR_INVALIDDATA);
        }

        st.codecpar.bits_per_coded_sample = bits_per_sample(st.codecpar.codec_id);
        st.codecpar.block_align =
            st.codecpar.bits_per_coded_sample * st.codecpar.ch_layout.nb_channels / 8;
        st.time_base = set_pts_info(1, sample_rate);

        avio_skip(io, 1008);

        // demux.c: data_offset = avio_tell() after read_header (used by
        // ff_pcm_read_seek).
        self.state.data_offset = io.avio_tell();
        self.state.pts = 0;

        ctx.format_name = "ircam".to_string();
        ctx.format_long_name = "Berkeley/IRCAM/CARL Sound Format".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        pcm_read_packet(ctx, io)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        // ff_pcm_read_seek (the demuxer's read_seek).
        pcm_read_seek(&mut self.state, ctx, io, ts, by_bytes)
    }
}

/// IRCAM muxer (`ff_ircam_muxer`).
#[derive(Debug, Default)]
pub struct IrcamMuxer;

impl IrcamMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for IrcamMuxer {
    fn name(&self) -> &'static str {
        "ircam"
    }

    fn long_name(&self) -> &'static str {
        "Berkeley/IRCAM/CARL Sound Format"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        let par = &st.codecpar;
        let tag = codec_get_tag(IRCAM_LE_TAGS, par.codec_id);
        if tag == 0 {
            // "unsupported codec"
            return Err(-22); // AVERROR(EINVAL)
        }

        wl32(io, 0x0001_A364)?;
        wl32(io, av_q2intfloat(AVRational::new(par.sample_rate, 1)))?;
        wl32(io, par.ch_layout.nb_channels as u32)?;
        wl32(io, tag)?;
        fill_zero(io, 1008)?;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // ff_raw_write_packet: avio_write(pb, pkt->data, pkt->size).
        let n = io.avio_write(pkt.data())?;
        if n == pkt.data().len() {
            Ok(())
        } else {
            Err(-5) // AVERROR(EIO)
        }
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lrintf_matches_c_long_conversion() {
        // 44100.0f bits, round ties to even
        assert_eq!(lrintf(int2float(0x472C_4400)), 44100);
        assert_eq!(lrintf(44100.5), 44100);
        assert_eq!(lrintf(44101.5), 44102);
        // out of 32-bit long range / non-finite -> LONG_MIN on the oracle
        assert_eq!(lrintf(3e9), i32::MIN as u32);
        assert_eq!(lrintf(f32::INFINITY), i32::MIN as u32);
        assert_eq!(lrintf(f32::NEG_INFINITY), i32::MIN as u32);
        assert_eq!(lrintf(f32::NAN), i32::MIN as u32);
        // exactly -2^31 is representable
        assert_eq!(lrintf(-2_147_483_648.0), 0x8000_0000);
    }

    #[test]
    fn codec_tag_tables_roundtrip() {
        for &(id, tag) in IRCAM_LE_TAGS {
            assert_eq!(codec_get_id(IRCAM_LE_TAGS, tag), id);
            assert_eq!(codec_get_tag(IRCAM_LE_TAGS, id), tag);
        }
        for &(id, tag) in IRCAM_BE_TAGS {
            assert_eq!(codec_get_id(IRCAM_BE_TAGS, tag), id);
            assert_eq!(codec_get_tag(IRCAM_BE_TAGS, id), tag);
        }
        assert_eq!(codec_get_id(IRCAM_LE_TAGS, 0x9999), AV_CODEC_ID_NONE);
        assert_eq!(codec_get_tag(IRCAM_LE_TAGS, AV_CODEC_ID_PCM_S16BE), 0);
    }
}
