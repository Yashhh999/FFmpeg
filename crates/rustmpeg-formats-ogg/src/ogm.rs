//! OGM-in-Ogg mappings (`libavformat/oggparseogm.c`).
//!
//! Four codecs share the OGM packet parser:
//! - `\001video` (6-byte magic), `\001audio` (6), `\001text` (5):
//!   `ogm_header` parses the identification packet (byte 0 must be odd,
//!   i.e. a header), the stream kind marker at byte 1 (`v` video, `t`
//!   subtitle text, anything else audio), the codec tag, timing
//!   (`time_unit`/`samples_per_unit`), dimensions or audio parameters and
//!   the audio extradata; packet 2 with marker 3 carries a Vorbis comment.
//!   `nb_header = 2`.
//! - `\001Direct Show Samples embedded in Ogg` (35-byte magic,
//!   `ff_ogm_old_codec`): `ogm_dshow_header` reads the legacy DirectShow
//!   `WAVEFORMATEX`-style structures (`0x05589f80` video / `0x05589f81`
//!   audio), `nb_header = 1`.
//!
//! All four use `ogm_packet`: the first byte of each data packet carries a
//! key-frame flag (bit 3) and the number of little-endian duration bytes
//! (`((b & 2) << 1) | ((b >> 6) & 3)`), which are stripped from the packet
//! and accumulated into `pduration`. They are `granule_is_start` codecs: the
//! page granule is the timestamp of the packet start, so PTS comes straight
//! from the granule with no deferral.
//!
//! Documented limits: `need_parsing` (`AVSTREAM_PARSE_HEADERS`/`FULL`) has no
//! counterpart in this port (it only affects the generic stream-info
//! parser). The codec-tag tables are subsets of upstream `riff.c` (OGM is an
//! AVI-derived container); obscure vendor fourccs map to
//! `AV_CODEC_ID_NONE` exactly like an unknown tag upstream.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AAC, AV_CODEC_ID_TEXT, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_SUBTITLE,
    AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_NONE,
};
use rustmpeg_format_core::context::{AVFormatContext, AVStream};
use rustmpeg_util::{av_reduce, pkt_flag, AVRational, AVERROR_INVALIDDATA};

use crate::demux::OggDemuxer;
use crate::vorbis;

/// `ff_ogm_old_codec.magic`, the C string literal
/// `"\001Direct Show Samples embedded in Ogg"` (36 bytes including the
/// leading 0x01), of which upstream compares only `.magicsize = 35` bytes:
/// the trailing 'g' is not part of the match. The truncated constant keeps
/// that exact behavior (a 36th byte of any value still matches).
pub const OGM_OLD_MAGIC: &[u8] = b"\x01Direct Show Samples embedded in Og";

/// `MKTAG(a, b, c, d)`.
const fn tg(a: u8, b: u8, c: u8, d: u8) -> u32 {
    a as u32 | (b as u32) << 8 | (c as u32) << 16 | (d as u32) << 24
}

/// Video fourcc subset of `ff_codec_bmp_tags` (riff.c), in upstream order
/// (first match wins). The full AVI tag table lives in the AVI crate's port.
const BMP_TAGS: &[(i32, u32)] = &[
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264, tg(b'H', b'2', b'6', b'4')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264, tg(b'X', b'2', b'6', b'4')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264, tg(b'a', b'v', b'c', b'1')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_H263, tg(b'H', b'2', b'6', b'3')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_H263P, tg(b'H', b'2', b'6', b'3')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_H261, tg(b'H', b'2', b'6', b'1')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'F', b'M', b'P', b'4')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'D', b'I', b'V', b'X')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'D', b'X', b'5', b'0')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'X', b'V', b'I', b'D')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'M', b'P', b'4', b'S')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'M', b'4', b'S', b'2')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'm', b'p', b'4', b'v')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'3', b'I', b'V', b'2')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'W', b'A', b'W', b'V')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'F', b'F', b'D', b'S')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'F', b'V', b'F', b'W')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'D', b'C', b'C', b'D')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'M', b'P', b'4', b'V')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4, tg(b'S', b'M', b'P', b'4')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSMPEG4V3, tg(b'M', b'P', b'4', b'3')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSMPEG4V3, tg(b'D', b'I', b'V', b'3')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSMPEG4V2, tg(b'M', b'P', b'4', b'2')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSMPEG4V2, tg(b'D', b'I', b'V', b'2')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSMPEG4V1, tg(b'M', b'P', b'G', b'4')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSMPEG4V1, tg(b'M', b'P', b'4', b'1')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_WMV1, tg(b'W', b'M', b'V', b'1')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_WMV2, tg(b'W', b'M', b'V', b'2')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_WMV2, tg(b'G', b'X', b'V', b'E')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_VC1, tg(b'W', b'M', b'V', b'3')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG1VIDEO, tg(b'm', b'p', b'g', b'1')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG2VIDEO, tg(b'm', b'p', b'g', b'2')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG2VIDEO, tg(b'M', b'P', b'E', b'G')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEG, tg(b'M', b'J', b'P', b'G')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEG, tg(b'j', b'p', b'e', b'g')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_RAWVIDEO, tg(0, 0, 0, 0)),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'U', b'Y', b'2')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_RAWVIDEO, tg(b'Y', b'V', b'1', b'2')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP6, tg(b'V', b'P', b'6', b'0')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP6F, tg(b'V', b'P', b'6', b'F')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP8, tg(b'V', b'P', b'8', b'0')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP9, tg(b'V', b'P', b'9', b'0')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_THEORA, tg(b't', b'h', b'e', b'o')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_AV1, tg(b'A', b'V', b'0', b'1')),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_HEVC, tg(b'H', b'E', b'V', b'C')),
];

/// Audio tag subset of `ff_codec_wav_tags` (riff.c), in upstream order. The
/// PCM tag 0x0001 appears several times and refines by bits-per-sample in
/// AVI; OGM only calls `ff_codec_get_id`, so the first entry wins.
const WAV_TAGS: &[(i32, u32)] = &[
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_S16LE, 0x0001),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_U8, 0x0001),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_S24LE, 0x0001),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_S32LE, 0x0001),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_S64LE, 0x0001),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_ADPCM_MS, 0x0002),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_F32LE, 0x0003),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_F64LE, 0x0003),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_ALAW, 0x0006),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_MULAW, 0x0007),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_ADPCM_IMA_OKI, 0x0010),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_ADPCM_IMA_WAV, 0x0011),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_ADPCM_YAMAHA, 0x0020),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MP2, 0x0050),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_MP3, 0x0055),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_ADPCM_IMA_DK4, 0x0061),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_ADPCM_IMA_DK3, 0x0062),
    (AV_CODEC_ID_AAC, 0x00FF),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_WMAV1, 0x0160),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_WMAV2, 0x0161),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_WMAPRO, 0x0162),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_WMALOSSLESS, 0x0163),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_XMA1, 0x0165),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_XMA2, 0x0166),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVAUDIO, 0x0215),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_ATRAC3, 0x0270),
    (AV_CODEC_ID_AAC, 0x1600),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_AAC_LATM, 0x1602),
    (AV_CODEC_ID_AAC, 0x1610),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_AC3, 0x2000),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_DTS, 0x2001),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_FLAC, 0xF1AC),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_OPUS, 0x704F),
    (rustmpeg_codec_core::codec_id::AV_CODEC_ID_DFPWM, 0xFFFE),
];

/// `ff_codec_get_id(tags, tag)`.
fn codec_get_id(tags: &[(i32, u32)], tag: u32) -> i32 {
    tags.iter()
        .find(|&&(_, t)| t == tag)
        .map_or(AV_CODEC_ID_NONE, |&(id, _)| id)
}

/// `bytestream2` view over the packet: reads past the end return 0 and clamp
/// the position to the end.
struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn left(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn peek_byte(&self) -> u8 {
        self.buf.get(self.pos).copied().unwrap_or(0)
    }

    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.buf.len());
    }

    fn get_le16(&mut self) -> u16 {
        if self.left() < 2 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        v
    }

    fn get_le32(&mut self) -> u32 {
        if self.left() < 4 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u32::from_le_bytes([
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
        ]);
        self.pos += 4;
        v
    }

    fn get_le64(&mut self) -> u64 {
        if self.left() < 8 {
            self.pos = self.buf.len();
            return 0;
        }
        let mut v = 0u64;
        for i in 0..8 {
            v |= u64::from(self.buf[self.pos + i]) << (8 * i);
        }
        self.pos += 8;
        v
    }

    /// `bytestream2_get_buffer`: copies at most `dst.len()` bytes, returns
    /// the number copied.
    fn get_buffer(&mut self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(self.left());
        dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        n
    }

    fn remaining(&self) -> &'a [u8] {
        &self.buf[self.pos..]
    }
}

/// `avpriv_set_pts_info(st, 64, pts_num, pts_den)`.
fn set_pts_info(st: &mut AVStream, pts_num: u32, pts_den: u32) {
    let (num, den, _exact) = av_reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    if num <= 0 || den <= 0 {
        return;
    }
    st.time_base = AVRational { num, den };
}

/// `strtol(acid, NULL, 16)`: leading whitespace, optional sign, hex digits,
/// saturating at the 32-bit `long` of the Windows oracle.
fn strtol_hex(s: &[u8]) -> i32 {
    let mut i = 0usize;
    while i < s.len() && matches!(s[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    let mut any = false;
    while i < s.len() {
        let d = match s[i] {
            c @ b'0'..=b'9' => i64::from(c - b'0'),
            c @ b'a'..=b'f' => i64::from(c - b'a' + 10),
            c @ b'A'..=b'F' => i64::from(c - b'A' + 10),
            _ => break,
        };
        any = true;
        // strtol saturates at LONG_MAX/LONG_MIN on overflow.
        v = v.saturating_mul(16).saturating_add(d);
        i += 1;
    }
    if !any {
        return 0;
    }
    if neg {
        (-v).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    } else {
        v.clamp(0, i64::from(i32::MAX)) as i32
    }
}

/// `ogm_header` (`ogg_codec.header` for the three modern OGM codecs).
pub fn ogm_header(d: &mut OggDemuxer, ctx: &mut AVFormatContext, idx: usize) -> Result<i32, i32> {
    let pkt = {
        let os = &d.streams[idx];
        &os.buf[os.pstart..os.pstart + os.psize]
    };
    let psize = pkt.len();
    let mut p = ByteCursor::new(pkt);

    if p.peek_byte() & 1 == 0 {
        return Ok(0);
    }

    if p.peek_byte() == 1 {
        p.skip(1);

        if p.peek_byte() == b'v' {
            ctx.streams[idx].codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            p.skip(8);
            let tag = p.get_le32();
            ctx.streams[idx].codecpar.codec_id = codec_get_id(BMP_TAGS, tag);
            ctx.streams[idx].codecpar.codec_tag = tag;
            // AV_CODEC_ID_MPEG4 sets need_parsing = AVSTREAM_PARSE_HEADERS,
            // which has no counterpart in this port.
        } else if p.peek_byte() == b't' {
            ctx.streams[idx].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
            ctx.streams[idx].codecpar.codec_id = AV_CODEC_ID_TEXT;
            p.skip(12);
        } else {
            let mut acid = [0u8; 5];
            ctx.streams[idx].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            p.skip(8);
            p.get_buffer(&mut acid[..4]);
            // acid[4] = 0 by initialization.
            let cid = strtol_hex(&acid[..4]);
            ctx.streams[idx].codecpar.codec_id = codec_get_id(WAV_TAGS, cid as u32);
            // Non-AAC audio sets need_parsing = AVSTREAM_PARSE_FULL; not
            // modelled.
        }

        let mut size = p.get_le32();
        size = size.min(psize as u32);
        let time_unit = p.get_le64();
        let spu = p.get_le64();
        if time_unit == 0 || spu == 0 {
            // "Invalid timing values."
            return Err(AVERROR_INVALIDDATA);
        }

        p.skip(4); // default_len
        p.skip(8); // buffersize + bits_per_sample

        if ctx.streams[idx].codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
            ctx.streams[idx].codecpar.width = p.get_le32() as i32;
            ctx.streams[idx].codecpar.height = p.get_le32() as i32;
            // avpriv_set_pts_info(st, 64, time_unit, spu * 10000000):
            // the uint64 product wraps and is truncated to unsigned.
            set_pts_info(
                &mut ctx.streams[idx],
                time_unit as u32,
                spu.wrapping_mul(10_000_000) as u32,
            );
        } else {
            let st = &mut ctx.streams[idx];
            st.codecpar.ch_layout.nb_channels = i32::from(p.get_le16());
            p.skip(2); // block_align
            // bit_rate = le32 * 8 in unsigned 32-bit then widened to int64.
            st.codecpar.bit_rate = i64::from(p.get_le32().wrapping_mul(8));
            // sample_rate = spu * 10000000 / time_unit (uint64 math).
            st.codecpar.sample_rate = (spu.wrapping_mul(10_000_000) / time_unit) as i32;
            let sample_rate = st.codecpar.sample_rate;
            set_pts_info(st, 1, sample_rate as u32);
            if size >= 56 && st.codecpar.codec_id == AV_CODEC_ID_AAC {
                p.skip(4);
                size -= 4;
            }
            if size > 52 {
                size -= 52;
                if (p.left() as u32) < size {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut extra = vec![0u8; size as usize];
                p.get_buffer(&mut extra);
                st.codecpar.extradata = extra;
            }
        }
    } else if p.peek_byte() == 3 {
        p.skip(7);
        if p.left() > 1 {
            let len = p.left() - 1;
            let data = &p.remaining()[..len];
            vorbis::stream_comment(&mut ctx.streams[idx], data);
        }
    }

    Ok(1)
}

fn byte_at(buf: &[u8], pos: usize) -> u8 {
    buf.get(pos).copied().unwrap_or(0)
}

fn read_le16(buf: &[u8], pos: usize) -> u16 {
    u16::from_le_bytes([byte_at(buf, pos), byte_at(buf, pos + 1)])
}

fn read_le32(buf: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes([
        byte_at(buf, pos),
        byte_at(buf, pos + 1),
        byte_at(buf, pos + 2),
        byte_at(buf, pos + 3),
    ])
}

fn read_le64(buf: &[u8], pos: usize) -> u64 {
    let mut v = 0u64;
    for i in 0..8 {
        v |= u64::from(byte_at(buf, pos + i)) << (8 * i);
    }
    v
}

/// `ogm_dshow_header` (`ogg_codec.header` for the old DirectShow codec).
pub fn ogm_dshow_header(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    let os = &d.streams[idx];
    let buf = &os.buf;
    let base = os.pstart;
    let psize = os.psize;

    if byte_at(buf, base) & 1 == 0 {
        return Ok(0);
    }
    if byte_at(buf, base) != 1 {
        return Ok(1);
    }
    if psize < 100 {
        return Err(AVERROR_INVALIDDATA);
    }
    let t = read_le32(buf, base + 96);

    if t == 0x0558_9f80 {
        if psize < 184 {
            return Err(AVERROR_INVALIDDATA);
        }
        ctx.streams[idx].codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        ctx.streams[idx].codecpar.codec_id = codec_get_id(BMP_TAGS, read_le32(buf, base + 68));
        set_pts_info(
            &mut ctx.streams[idx],
            read_le64(buf, base + 164) as u32,
            10_000_000,
        );
        ctx.streams[idx].codecpar.width = read_le32(buf, base + 176) as i32;
        ctx.streams[idx].codecpar.height = read_le32(buf, base + 180) as i32;
    } else if t == 0x0558_9f81 {
        if psize < 136 {
            return Err(AVERROR_INVALIDDATA);
        }
        ctx.streams[idx].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        ctx.streams[idx].codecpar.codec_id =
            codec_get_id(WAV_TAGS, u32::from(read_le16(buf, base + 124)));
        ctx.streams[idx].codecpar.ch_layout.nb_channels = i32::from(read_le16(buf, base + 126));
        ctx.streams[idx].codecpar.sample_rate = read_le32(buf, base + 128) as i32;
        ctx.streams[idx].codecpar.bit_rate = i64::from(read_le32(buf, base + 132).wrapping_mul(8));
    }

    Ok(1)
}

/// `ogm_packet` (`ogg_codec.packet` for all four OGM codecs).
///
/// The packet header byte holds the key-frame flag (bit 3) and the duration
/// byte count `lb = ((b & 2) << 1) | ((b >> 6) & 3)`; `lb` little-endian
/// duration bytes follow and are stripped from the payload. The C code adds
/// the uint64 duration into the int `pduration` (wrapping).
pub fn ogm_packet(
    d: &mut OggDemuxer,
    _ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    let os = &mut d.streams[idx];
    let pstart = os.pstart;
    // C reads the packet's first byte; past the end the buffer padding is 0.
    let first = os.buf.get(pstart).copied().unwrap_or(0);

    if first & 8 != 0 {
        os.pflags |= pkt_flag::KEY;
    }

    let lb = i32::from((first & 2) << 1) | i32::from((first >> 6) & 3);
    if os.psize < (lb as usize) + 1 {
        return Err(AVERROR_INVALIDDATA);
    }

    os.pstart += lb as usize + 1;
    os.psize -= lb as usize + 1;

    // C: while (lb--) { pduration += (uint64_t)p[lb+1] << (lb*8); }
    // `lb` is decremented before the body reads p[lb + 1].
    let mut lb = lb;
    while lb > 0 {
        lb -= 1;
        let byte = u64::from(os.buf[pstart + lb as usize + 1]);
        let add = (byte << (lb * 8)) as u32;
        os.pduration = os.pduration.wrapping_add(add as i32);
    }

    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::OggStream;
    use rustmpeg_codec_core::codec_id::*;

    fn demux_with_packet(pkt: &[u8]) -> (OggDemuxer, AVFormatContext) {
        let mut d = OggDemuxer::new();
        let mut os = OggStream::new(0);
        os.buf = pkt.to_vec();
        os.buf.resize(pkt.len() + 64, 0);
        os.pstart = 0;
        os.psize = pkt.len();
        d.streams.push(os);
        let mut ctx = AVFormatContext::new("t.ogg");
        ctx.new_stream();
        (d, ctx)
    }

    /// OGM video identification packet.
    fn video_header(tag: u32, width: u32, height: u32, time_unit: u64, spu: u64) -> Vec<u8> {
        let mut p = Vec::new();
        p.push(1);
        p.extend_from_slice(b"video");
        p.extend_from_slice(&[0; 3]); // pad to the 8-byte skip after byte 1
        p.extend_from_slice(&tag.to_le_bytes());
        p.extend_from_slice(&52u32.to_le_bytes()); // size
        p.extend_from_slice(&time_unit.to_le_bytes());
        p.extend_from_slice(&spu.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes()); // default_len
        p.extend_from_slice(&[0; 8]); // buffersize + bits_per_sample
        p.extend_from_slice(&width.to_le_bytes());
        p.extend_from_slice(&height.to_le_bytes());
        p
    }

    #[test]
    fn video_header_sets_codec_and_timing() {
        let pkt = video_header(tg(b'X', b'V', b'I', b'D'), 320, 240, 10_000_000, 25);
        let (mut d, mut ctx) = demux_with_packet(&pkt);
        assert_eq!(ogm_header(&mut d, &mut ctx, 0).unwrap(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_MPEG4);
        assert_eq!(st.codecpar.codec_tag, tg(b'X', b'V', b'I', b'D'));
        assert_eq!(st.codecpar.width, 320);
        assert_eq!(st.codecpar.height, 240);
        // tb = time_unit / (spu * 10^7) = 10^7 / (25 * 10^7) = 1/25.
        assert_eq!(st.time_base, AVRational { num: 1, den: 25 });
    }

    #[test]
    fn text_header_sets_subtitle_text() {
        let mut p = Vec::new();
        p.push(1);
        p.extend_from_slice(b"text");
        p.extend_from_slice(&[0; 8]); // pad to the 12-byte skip after byte 1
        p.extend_from_slice(&52u32.to_le_bytes());
        p.extend_from_slice(&10_000_000u64.to_le_bytes());
        p.extend_from_slice(&1000u64.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&[0; 8]);
        p.extend_from_slice(&1u16.to_le_bytes()); // channels
        p.extend_from_slice(&0u16.to_le_bytes()); // block_align
        p.extend_from_slice(&0u32.to_le_bytes()); // bit rate
        let (mut d, mut ctx) = demux_with_packet(&p);
        assert_eq!(ogm_header(&mut d, &mut ctx, 0).unwrap(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_TEXT);
        assert_eq!(st.codecpar.sample_rate, 1000);
        assert_eq!(st.time_base, AVRational { num: 1, den: 1000 });
    }

    #[test]
    fn audio_header_parses_acid_and_extradata() {
        let mut p = Vec::new();
        p.push(1);
        p.extend_from_slice(b"audio");
        p.extend_from_slice(&[0; 3]); // pad to the 8-byte skip after byte 1
        p.extend_from_slice(b"0055"); // MP3
        // size 60 (> 52): 8 bytes of extradata follow the fixed fields.
        p.extend_from_slice(&60u32.to_le_bytes());
        p.extend_from_slice(&10_000_000u64.to_le_bytes());
        p.extend_from_slice(&44100u64.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&[0; 8]);
        p.extend_from_slice(&2u16.to_le_bytes()); // channels
        p.extend_from_slice(&0u16.to_le_bytes()); // block align
        p.extend_from_slice(&128_000u32.to_le_bytes()); // bitrate
        p.extend_from_slice(&[0xAA; 8]); // extradata
        let (mut d, mut ctx) = demux_with_packet(&p);
        assert_eq!(ogm_header(&mut d, &mut ctx, 0).unwrap(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_MP3);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2);
        assert_eq!(st.codecpar.sample_rate, 44100);
        assert_eq!(st.codecpar.bit_rate, 128_000 * 8);
        assert_eq!(st.codecpar.extradata, vec![0xAA; 8]);
        assert_eq!(st.time_base, AVRational { num: 1, den: 44100 });
    }

    #[test]
    fn audio_header_aac_drops_four_bytes() {
        let mut p = Vec::new();
        p.push(1);
        p.extend_from_slice(b"audio");
        p.extend_from_slice(&[0; 3]); // pad to the 8-byte skip after byte 1
        p.extend_from_slice(b"00ff"); // AAC
        p.extend_from_slice(&60u32.to_le_bytes());
        p.extend_from_slice(&10_000_000u64.to_le_bytes());
        p.extend_from_slice(&48000u64.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&[0; 8]);
        p.extend_from_slice(&2u16.to_le_bytes());
        p.extend_from_slice(&0u16.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&[0x11; 8]);
        let (mut d, mut ctx) = demux_with_packet(&p);
        assert_eq!(ogm_header(&mut d, &mut ctx, 0).unwrap(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_AAC);
        // size 60 -> 56 (AAC) -> 4 bytes of extradata.
        assert_eq!(st.codecpar.extradata, vec![0x11; 4]);
    }

    #[test]
    fn header_rejects_zero_timing_and_short_extradata() {
        let pkt = video_header(tg(b'X', b'V', b'I', b'D'), 32, 32, 0, 25);
        let (mut d, mut ctx) = demux_with_packet(&pkt);
        assert_eq!(ogm_header(&mut d, &mut ctx, 0), Err(AVERROR_INVALIDDATA));

        // Declared size claims 60 bytes but the packet has no extradata.
        let mut p = Vec::new();
        p.push(1);
        p.extend_from_slice(b"audio");
        p.extend_from_slice(&[0; 3]); // pad to the 8-byte skip after byte 1
        p.extend_from_slice(b"0055");
        p.extend_from_slice(&60u32.to_le_bytes());
        p.extend_from_slice(&10_000_000u64.to_le_bytes());
        p.extend_from_slice(&44100u64.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&[0; 8]);
        p.extend_from_slice(&2u16.to_le_bytes());
        p.extend_from_slice(&0u16.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        let (mut d, mut ctx) = demux_with_packet(&p);
        assert_eq!(ogm_header(&mut d, &mut ctx, 0), Err(AVERROR_INVALIDDATA));
    }

    #[test]
    fn data_packet_is_not_a_header() {
        let (mut d, mut ctx) = demux_with_packet(&[0x00, b'h', b'i']);
        assert_eq!(ogm_header(&mut d, &mut ctx, 0).unwrap(), 0);
    }

    #[test]
    fn comment_header_parses_metadata() {
        let mut p = vec![3];
        p.extend_from_slice(b"vorbis");
        let mut comment = Vec::new();
        crate::vorbiscomment::write_comment(
            &mut comment,
            &[("title".to_string(), "ogm".to_string())],
            "vendor",
        );
        p.extend_from_slice(&comment);
        p.push(1); // framing
        let (mut d, mut ctx) = demux_with_packet(&p);
        assert_eq!(ogm_header(&mut d, &mut ctx, 0).unwrap(), 1);
        assert_eq!(
            ctx.streams[0].metadata,
            vec![("title".to_string(), "ogm".to_string())]
        );
    }

    #[test]
    fn packet_strips_header_byte_and_accumulates_duration() {
        // lb = 2: first byte 0x80 (no key bit); duration bytes 0x34, 0x12
        // => 0x1234.
        let (mut d, mut ctx) = demux_with_packet(&[0x80, 0x34, 0x12, 0xAB, 0xCD]);
        assert_eq!(ogm_packet(&mut d, &mut ctx, 0).unwrap(), 0);
        assert_eq!(d.streams[0].pstart, 3);
        assert_eq!(d.streams[0].psize, 2);
        assert_eq!(d.streams[0].pduration, 0x1234);
        assert_eq!(d.streams[0].pflags & pkt_flag::KEY, 0);
    }

    #[test]
    fn packet_key_flag_and_short_error() {
        // 0x08 = key bit set, lb = 0.
        let (mut d, mut ctx) = demux_with_packet(&[0x08, 0x01]);
        assert_eq!(ogm_packet(&mut d, &mut ctx, 0).unwrap(), 0);
        assert_ne!(d.streams[0].pflags & pkt_flag::KEY, 0);
        assert_eq!(d.streams[0].pstart, 1);
        assert_eq!(d.streams[0].psize, 1);

        // lb = 2 but only one byte follows the header byte.
        let (mut d, mut ctx) = demux_with_packet(&[0x80, 0x00]);
        assert_eq!(ogm_packet(&mut d, &mut ctx, 0), Err(AVERROR_INVALIDDATA));
    }

    #[test]
    fn strtol_matches_c_semantics() {
        assert_eq!(strtol_hex(b"0055"), 0x55);
        assert_eq!(strtol_hex(b"2000"), 0x2000);
        assert_eq!(strtol_hex(b"ffff"), 0xffff);
        assert_eq!(strtol_hex(b"   1"), 1);
        assert_eq!(strtol_hex(b"-1"), -1);
        assert_eq!(strtol_hex(b"zz"), 0);
        assert_eq!(strtol_hex(b"7fff"), 0x7fff);
    }
}
