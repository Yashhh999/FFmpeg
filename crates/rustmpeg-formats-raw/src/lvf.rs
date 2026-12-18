//! LVF demuxer - port of `libavformat/lvfdec.c` (`ff_lvf_demuxer`,
//! FFmpeg release/9.1).
//!
//! LVF is a chunked container used by the LSD: Dream Emulator PS1 game. The
//! file starts with a 1032-byte header (magic `LVFF`, stream count at
//! offset 16), followed by stream-definition chunks. A zero chunk id ends
//! the header and the payload starts at offset 2056:
//!
//! ```text
//! [0..4)    "LVFF"                          (probed)
//! [16..20)  stream count (LE32, 1..=2)
//! [20..1032) ignored
//! [1032..)  chunks: id (LE32), size (LE32), payload
//!             "00fm" video: skip 4, width LE32, height LE32, skip 4,
//!                          codec tag LE32 (ff_codec_bmp_tags)
//!             "01fm" audio: tag LE16, channels LE16, rate LE16, skip 8,
//!                          bits per coded sample u8 (ff_codec_wav_tags)
//!             0      end of header
//! [2056..)  packets: id (LE32), size (LE32), payload
//!             "00dc" video packet: timestamp LE32, flags LE32, data
//!             "01wb" audio packet: timestamp LE32, flags LE32, data
//!             other ids are skipped
//!             size == 0xFFFFFFFF signals EOF
//! ```
//!
//! Both streams get time base 1/1000. There is no LVF muxer in FFmpeg 9.1.
//!
//! The codec tag tables below are the subset of `ff_codec_bmp_tags` /
//! `ff_codec_wav_tags` (riff.c) needed by the formats this port covers;
//! tags outside the subset map to `AV_CODEC_ID_NONE` exactly like
//! `ff_codec_get_id` does for an unknown tag.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, av_reduce, mktag,
};

use crate::pcm::av_get_packet;

/// `AV_PKT_FLAG_KEY`-raising flag bit in the LVF chunk header.
const LVF_KEY_FLAG: u32 = 1 << 12;

/// `MKTAG('L','V','F','F')`.
const LVF_TAG: u32 = mktag(b'L', b'V', b'F', b'F') as u32;
/// `MKTAG('0','0','f','m')`.
const TAG_00FM: u32 = mktag(b'0', b'0', b'f', b'm') as u32;
/// `MKTAG('0','1','f','m')`.
const TAG_01FM: u32 = mktag(b'0', b'1', b'f', b'm') as u32;
/// `MKTAG('0','0','d','c')`.
const TAG_00DC: u32 = mktag(b'0', b'0', b'd', b'c') as u32;
/// `MKTAG('0','1','w','b')`.
const TAG_01WB: u32 = mktag(b'0', b'1', b'w', b'b') as u32;

/// First payload offset in an LVF file (`2048 + 8` after the header chunk).
const FIRST_PACKET_OFFSET: i64 = 2048 + 8;

/// `ff_codec_bmp_tags` subset (riff.c), in table order.
pub const BMP_TAGS: [(i32, u32); 11] = [
    (AV_CODEC_ID_H264, mktag(b'H', b'2', b'6', b'4') as u32),
    (AV_CODEC_ID_DVVIDEO, mktag(b'd', b'v', b's', b'd') as u32),
    (AV_CODEC_ID_MPEG2VIDEO, mktag(b'm', b'p', b'g', b'2') as u32),
    (AV_CODEC_ID_MJPEG, mktag(b'M', b'J', b'P', b'G') as u32),
    (AV_CODEC_ID_RAWVIDEO, 0),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'I', b'4', b'2', b'0') as u32),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'U', b'Y', b'2') as u32),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'Y', b'V', b'1', b'2') as u32),
    (AV_CODEC_ID_RAWVIDEO, mktag(b'U', b'Y', b'V', b'Y') as u32),
    (AV_CODEC_ID_MSVIDEO1, mktag(b'M', b'S', b'V', b'C') as u32),
    (AV_CODEC_ID_CINEPAK, mktag(b'c', b'v', b'i', b'd') as u32),
];

/// `ff_codec_wav_tags` subset (riff.c), in table order.
pub const WAV_TAGS: [(i32, u32); 7] = [
    (AV_CODEC_ID_PCM_S16LE, 0x0001),
    (AV_CODEC_ID_PCM_ALAW, 0x0006),
    (AV_CODEC_ID_PCM_MULAW, 0x0007),
    (AV_CODEC_ID_ADPCM_IMA_WAV, 0x0011),
    (AV_CODEC_ID_MP2, 0x0050),
    (AV_CODEC_ID_MP3, 0x0055),
    (AV_CODEC_ID_WMAV2, 0x0161),
];

/// `ff_toupper4` (riff.c): ASCII uppercase of the four tag bytes.
fn toupper4(tag: u32) -> u32 {
    let up = |b: u32| {
        if (b'a' as u32..=b'z' as u32).contains(&b) {
            b - 32
        } else {
            b
        }
    };
    up(tag & 0xff)
        | (up((tag >> 8) & 0xff) << 8)
        | (up((tag >> 16) & 0xff) << 16)
        | (up(tag >> 24) << 24)
}

/// `ff_codec_get_id` (riff.c): exact match first, then case-insensitive.
#[must_use]
pub fn codec_get_id(tags: &[(i32, u32)], tag: u32) -> i32 {
    for &(id, t) in tags {
        if tag == t {
            return id;
        }
    }
    let upper = toupper4(tag);
    for &(id, t) in tags {
        if upper == toupper4(t) {
            return id;
        }
    }
    AV_CODEC_ID_NONE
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

/// `avio_skip` (avio_seek CUR); falls back to read-and-discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) -> Result<i64, i32> {
    match io.avio_seek(offset, 1) {
        Ok(pos) => Ok(pos),
        Err(_) => {
            let mut left = offset;
            let mut buf = [0u8; 64];
            while left > 0 {
                let n = buf.len().min(left as usize);
                match io.avio_read(&mut buf[..n]) {
                    Ok(0) | Err(_) => break,
                    Ok(read) => left -= read as i64,
                }
            }
            Ok(io.avio_tell())
        }
    }
}

/// Byte at `off`, zero when past the end (the C probe buffer is padded).
fn b(data: &[u8], off: usize) -> u8 {
    data.get(off).copied().unwrap_or(0)
}

/// `AV_RL32` over the (zero-padded) probe buffer.
fn rl32(data: &[u8], off: usize) -> u32 {
    let lo = u16::from(b(data, off)) | (u16::from(b(data, off + 1)) << 8);
    let hi = u16::from(b(data, off + 2)) | (u16::from(b(data, off + 3)) << 8);
    u32::from(lo) | (u32::from(hi) << 16)
}

/// `avpriv_set_pts_info(st, pts_wrap_bits, num, den)`.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `lvf_probe`: the magic is required; the stream count at offset 16 only
/// changes the score (12 when out of range, 50 otherwise).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if rl32(data, 0) != LVF_TAG {
        return 0;
    }
    let nb_streams = rl32(data, 16);
    if nb_streams == 0 || nb_streams > 256 {
        100 / 8 // AVPROBE_SCORE_MAX / 8
    } else {
        50 // AVPROBE_SCORE_EXTENSION
    }
}

/// LVF demuxer (`ff_lvf_demuxer`).
#[derive(Debug, Default)]
pub struct LvfDemuxer;

impl LvfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl InputFormat for LvfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "lvf"
    }

    fn long_name(&self) -> &'static str {
        "LVF"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 16)?;
        let nb_streams = avio_rl32(io);
        if nb_streams == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if nb_streams > 2 {
            // avpriv_request_sample(s, "%d streams", nb_streams)
            return Err(AVERROR_PATCHWELCOME);
        }

        avio_skip(io, 1012)?;

        // Upstream loops `while (!avio_feof(pb))`. EOF is only observable
        // after a read hit it, and a read at EOF yields a zero chunk id which
        // the switch treats exactly like the header terminator - so for a
        // seekable input the loop always ends in `case 0` (success), even when
        // the terminator chunk is missing. Reading until the zero id mirrors
        // that behaviour.
        loop {
            let id = avio_rl32(io);
            let size = avio_rl32(io);
            let next_offset = io.avio_tell() + i64::from(size);

            match id {
                TAG_00FM => {
                    let st = ctx.new_stream();
                    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
                    avio_skip(io, 4)?;
                    st.codecpar.width = avio_rl32(io) as i32;
                    st.codecpar.height = avio_rl32(io) as i32;
                    avio_skip(io, 4)?;
                    st.codecpar.codec_tag = avio_rl32(io);
                    st.codecpar.codec_id = codec_get_id(&BMP_TAGS, st.codecpar.codec_tag);
                    st.time_base = set_pts_info(1, 1000);
                }
                TAG_01FM => {
                    let st = ctx.new_stream();
                    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                    st.codecpar.codec_tag = avio_rl16(io);
                    st.codecpar.ch_layout.nb_channels = avio_rl16(io) as i32;
                    st.codecpar.sample_rate = avio_rl16(io) as i32;
                    avio_skip(io, 8)?;
                    st.codecpar.bits_per_coded_sample = avio_r8(io) as i32;
                    st.codecpar.codec_id = codec_get_id(&WAV_TAGS, st.codecpar.codec_tag);
                    st.time_base = set_pts_info(1, 1000);
                }
                0 => {
                    let _ = io.avio_seek(FIRST_PACKET_OFFSET, 0);
                    ctx.format_name = "lvf".to_string();
                    ctx.format_long_name = "LVF".to_string();
                    return Ok(());
                }
                _ => {
                    // avpriv_request_sample(s, "id %d", id)
                    return Err(AVERROR_PATCHWELCOME);
                }
            }

            let _ = io.avio_seek(next_offset, 0);
        }
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();
        while !io.avio_eof() {
            let id = avio_rl32(io);
            let size = avio_rl32(io);

            if size == 0xFFFF_FFFF {
                return Err(AVERROR_EOF);
            }

            if id == TAG_00DC || id == TAG_01WB {
                let is_video = id == TAG_00DC;
                if size < 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let stream_index = if is_video { 0 } else { 1 };
                if stream_index >= ctx.streams.len() as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let timestamp = avio_rl32(io);
                let flags = avio_rl32(io);
                let mut pkt = av_get_packet(io, (size - 8) as i32)?;
                if flags & LVF_KEY_FLAG != 0 {
                    pkt.flags |= rustmpeg_util::pkt_flag::KEY;
                }
                pkt.stream_index = stream_index;
                pkt.pts = i64::from(timestamp);
                pkt.pos = pos;
                return Ok(pkt);
            }

            avio_skip(io, i64::from(size))?;
        }

        Err(AVERROR_EOF)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_scores() {
        let mut d = vec![0u8; 32];
        d[0..4].copy_from_slice(b"LVFF");
        // nb_streams 0 -> AVPROBE_SCORE_MAX / 8
        assert_eq!(probe_bytes(&d), 12);
        d[16..20].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(probe_bytes(&d), 50);
        d[16..20].copy_from_slice(&256u32.to_le_bytes());
        assert_eq!(probe_bytes(&d), 50);
        d[16..20].copy_from_slice(&257u32.to_le_bytes());
        assert_eq!(probe_bytes(&d), 12);
        d[0] = b'X';
        assert_eq!(probe_bytes(&d), 0);
    }

    #[test]
    fn codec_tag_lookup() {
        assert_eq!(
            codec_get_id(&BMP_TAGS, mktag(b'Y', b'U', b'Y', b'2') as u32),
            AV_CODEC_ID_RAWVIDEO
        );
        // ff_codec_get_id falls back to a case-insensitive compare.
        assert_eq!(
            codec_get_id(&BMP_TAGS, mktag(b'y', b'u', b'y', b'2') as u32),
            AV_CODEC_ID_RAWVIDEO
        );
        assert_eq!(codec_get_id(&BMP_TAGS, 0x5a5a_5a5a), AV_CODEC_ID_NONE);
        assert_eq!(codec_get_id(&WAV_TAGS, 1), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(codec_get_id(&WAV_TAGS, 6), AV_CODEC_ID_PCM_ALAW);
        assert_eq!(codec_get_id(&WAV_TAGS, 0xffff), AV_CODEC_ID_NONE);
    }
}
