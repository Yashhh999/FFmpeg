//! Sony OpenMG (OMA/AA3) demuxer - port of `libavformat/omadec.c`
//! (`ff_oma_demuxer`) and its common data `libavformat/oma.c`/`oma.h`
//! (`ff_oma_srate_tab`, `ff_oma_codec_tags`, codec id enum), FFmpeg
//! release/9.1.
//!
//! Container layout:
//!
//! ```text
//! [ID3v2 tag]          optional; magic is "ea3" instead of "ID3"
//! EA3 header, 96 bytes:
//!   [0..3)   "EA3"
//!   [3]      version (unchecked, carried in the ID3-style header)
//!   [4]      must be 0
//!   [5]      must be EA3_HEADER_SIZE (96)
//!   [6..8)   encryption id, big endian (0xffff / 0xff80 = not encrypted)
//!   [32]     codec id (OMA_CODECID_*)
//!   [33..36) codec parameters, big endian 24 bit
//! [payload]            block_align-sized packets ("BLK" chunks for AAL)
//! ```
//!
//! The demuxer picks the codec from `buf[32]` and derives sample rate,
//! channel layout, bit rate, block align and (except for AAC/MP3) the stream
//! time base from `codec_params`; see `read_header` for each branch. Normal
//! packets get `pts = dts` from the byte position when the bit rate is
//! known; AAL (`OMA_CODECID_ATRAC3AL`/`ATRAC3PAL`) packets are
//! self-describing `BLK` chunks carrying their own pts/duration.
//!
//! Documented port limits (the local core has no matching representation):
//! * Encrypted files (`eid` not -1 / -128) are rejected with -1 (the value
//!   upstream returns when the key cannot be validated): `libavutil/des.c`
//!   is not part of this workspace, so `decrypt_init` cannot run.
//! * ID3v2 metadata and CHAP chapters parsed by `ff_id3v2_read` /
//!   `ff_id3v2_parse_chapters` are skipped, not exposed (`AVFormatContext`
//!   has no metadata dictionary or chapter list here).
//! * `need_parsing` for AAC/MP3 has no local field; parsing is a demux-core
//!   concern.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, av_rescale, pkt_flag,
};

use crate::pcm::{PcmState, av_get_packet, bits_per_sample, pcm_read_seek};

/// `EA3_HEADER_SIZE` (oma.h).
pub const EA3_HEADER_SIZE: usize = 96;
/// `OMA_ENC_HEADER_SIZE` (oma.h).
pub const OMA_ENC_HEADER_SIZE: usize = 16;
/// `ID3v2_HEADER_SIZE` (id3v2.h).
pub const ID3V2_HEADER_SIZE: usize = 10;

/// `ff_oma_srate_tab` (oma.c): units of 100 Hz; the last two entries are 0.
pub const OMA_SRATE_TAB: [u16; 8] = [320, 441, 480, 882, 960, 0, 0, 0];

/// `OMA_CODECID_*` (oma.h).
pub mod codecid {
    pub const ATRAC3: u8 = 0;
    pub const ATRAC3P: u8 = 1;
    pub const AAC: u8 = 2;
    pub const MP3: u8 = 3;
    pub const LPCM: u8 = 4;
    pub const WMA: u8 = 5;
    pub const ATRAC3PAL: u8 = 33;
    pub const ATRAC3AL: u8 = 34;
}

/// `ff_oma_codec_tags` (oma.c).
pub const OMA_CODEC_TAGS: [(i32, u32); 7] = [
    (AV_CODEC_ID_ATRAC3, codecid::ATRAC3 as u32),
    (AV_CODEC_ID_ATRAC3P, codecid::ATRAC3P as u32),
    (AV_CODEC_ID_AAC, codecid::AAC as u32),
    (AV_CODEC_ID_MP3, codecid::MP3 as u32),
    (AV_CODEC_ID_PCM_S16BE, codecid::LPCM as u32),
    (AV_CODEC_ID_ATRAC3PAL, codecid::ATRAC3PAL as u32),
    (AV_CODEC_ID_ATRAC3AL, codecid::ATRAC3AL as u32),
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

/// `ff_codec_get_id` for the OMA tag table (exact match, then the
/// case-insensitive pass).
#[must_use]
pub fn codec_get_id(tag: u32) -> i32 {
    for (id, t) in OMA_CODEC_TAGS {
        if tag == t {
            return id;
        }
    }
    for (id, t) in OMA_CODEC_TAGS {
        if toupper4(tag) == toupper4(t) {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `oma_chid_to_native_layout` (omadec.c) as channel masks: mono, stereo,
/// surround, 4.0, 5.1(back), 6.1(back), 7.1.
pub const OMA_CHID_TO_NATIVE_LAYOUT: [u64; 7] = [
    0x4,   // AV_CH_LAYOUT_MONO
    0x3,   // AV_CH_LAYOUT_STEREO
    0x7,   // AV_CH_LAYOUT_SURROUND
    0x107, // AV_CH_LAYOUT_4POINT0
    0x3F,  // AV_CH_LAYOUT_5POINT1_BACK
    0x13F, // AV_CH_LAYOUT_6POINT1_BACK
    0x63F, // AV_CH_LAYOUT_7POINT1
];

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

/// `avio_rb24`.
fn avio_rb24(io: &mut dyn AvioRead) -> u32 {
    let b0 = avio_r8(io);
    let b1 = avio_r8(io);
    let b2 = avio_r8(io);
    (b0 << 16) | (b1 << 8) | b2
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

/// `avio_read` filling as much of `buf` as possible; returns the byte count
/// (short only at EOF, like C).
fn avio_read_full(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// `ff_id3v2_match` (id3v2.c): magic prefix plus a sanity check on the
/// version/revision/size bytes. `magic` is the three-byte magic ("ea3").
///
/// The probe buffer is zero-padded upstream; `buf` must be at least ten
/// bytes here (callers check), extra bytes past the end read as 0.
#[must_use]
pub fn id3v2_match(buf: &[u8], magic: &[u8; 3]) -> bool {
    let b = |i: usize| buf.get(i).copied().unwrap_or(0);
    b(0) == magic[0]
        && b(1) == magic[1]
        && b(2) == magic[2]
        && b(3) != 0xff
        && b(4) != 0xff
        && (b(6) & 0x80) == 0
        && (b(7) & 0x80) == 0
        && (b(8) & 0x80) == 0
        && (b(9) & 0x80) == 0
}

/// `ff_id3v2_tag_len` (id3v2.c): 10-byte header + syncsafe size (+ footer).
#[must_use]
pub fn id3v2_tag_len(buf: &[u8]) -> i32 {
    let b = |i: usize| buf.get(i).copied().unwrap_or(0);
    let mut len = i32::from(b(6) & 0x7f) << 21
        | i32::from(b(7) & 0x7f) << 14
        | i32::from(b(8) & 0x7f) << 7
        | i32::from(b(9) & 0x7f);
    len += ID3V2_HEADER_SIZE as i32;
    if b(5) & 0x10 != 0 {
        len += ID3V2_HEADER_SIZE as i32;
    }
    len
}

/// `ff_id3v2_read` (id3v2.c) for the OMA magic: skip every leading ID3v2 tag
/// (the metadata/extra-meta payloads are dropped by this port).
pub fn id3v2_read(io: &mut dyn AvioRead) {
    loop {
        let off = io.avio_tell();
        let mut buf = [0u8; ID3V2_HEADER_SIZE];
        let n = match avio_read_full(io, &mut buf) {
            Ok(n) => n,
            Err(_) => {
                let _ = io.avio_seek(off, 0);
                break;
            }
        };
        if n != ID3V2_HEADER_SIZE {
            let _ = io.avio_seek(off, 0);
            break;
        }
        if id3v2_match(&buf, b"ea3") {
            // id3v2_parse() seeks to the end of the tag (plus footer).
            avio_skip(
                io,
                i64::from(id3v2_tag_len(&buf)) - ID3V2_HEADER_SIZE as i64,
            );
        } else {
            let _ = io.avio_seek(off, 0);
            break;
        }
    }
}

/// `oma_read_probe` (omadec.c), optionally restricted to one OMA codec id
/// (used by the AA3 specialization, which upstream does not have as a
/// separate demuxer).
///
/// `p->buf` is zero-padded upstream, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes_with_codec(data: &[u8], codec: Option<u8>) -> i32 {
    let mut tag_len: u32 = 0;
    if data.len() >= ID3V2_HEADER_SIZE && id3v2_match(data, b"ea3") {
        tag_len = id3v2_tag_len(data) as u32;
    }
    // This check cannot overflow as tag_len has at most 28 bits.
    if (data.len() as u64) < u64::from(tag_len) + 5 {
        // EA3 header comes late, might be outside of the probe buffer.
        return if tag_len != 0 { 25 } else { 0 }; // AVPROBE_SCORE_EXTENSION / 2
    }
    let b = |i: usize| data.get(tag_len as usize + i).copied().unwrap_or(0);
    if b(0) == b'E' && b(1) == b'A' && b(2) == b'3' && b(4) == 0 && b(5) == EA3_HEADER_SIZE as u8 {
        if let Some(codec) = codec {
            if b(32) != codec {
                return 0;
            }
        }
        100 // AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// `oma_read_probe` for the plain OMA demuxer.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    probe_bytes_with_codec(data, None)
}

/// Which packet reader `oma_read_header` installed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum ReadPacket {
    #[default]
    Normal,
    Aal,
}

/// Sony OpenMG audio demuxer (`ff_oma_demuxer`).
#[derive(Debug, Default)]
pub struct OmaDemuxer {
    /// `OMAContext.content_start`.
    content_start: i64,
    read_packet: ReadPacket,
    state: PcmState,
}

impl OmaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `OMAContext.content_start`: first payload byte (after the optional
    /// ID3v2 tag and the EA3 header).
    #[must_use]
    pub fn content_start(&self) -> i64 {
        self.content_start
    }

    /// `read_packet` (omadec.c): fixed-size reads with position-derived
    /// timestamps.
    fn read_packet_normal(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let packet_size = st.codecpar.block_align;
        let byte_rate = (st.codecpar.bit_rate >> 3) as i32;
        let pos = io.avio_tell();
        let mut pkt = av_get_packet(io, packet_size)?;
        if (pkt.size() as i32) < packet_size {
            pkt.flags |= pkt_flag::CORRUPT;
        }
        if pkt.size() == 0 {
            return Err(AVERROR_EOF);
        }
        pkt.stream_index = 0;
        let tb = st.time_base;
        pkt.time_base = tb;
        if pos >= self.content_start && byte_rate > 0 {
            let pts = av_rescale(
                pos - self.content_start,
                i64::from(tb.den),
                i64::from(byte_rate) * i64::from(tb.num),
            );
            pkt.pts = pts;
            pkt.dts = pts;
        }
        Ok(pkt)
    }

    /// `aal_read_packet` (omadec.c): "BLK" chunks with a 24-byte header.
    fn aal_read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
        let pos = io.avio_tell();
        let tag = avio_rb24(io);
        if tag == 0 {
            return Err(AVERROR_EOF);
        } else if tag != 0x42_4C_4B {
            // MKBETAG(0,'B','L','K') == 0x424C4B: rb24 sees 'B','L','K'.
            return Err(AVERROR_INVALIDDATA);
        }
        avio_skip(io, 1);
        let packet_size = avio_rb16(io) as i32;
        avio_skip(io, 2);
        let pts = avio_rb32(io) as i32;
        avio_skip(io, 12);
        let mut pkt = av_get_packet(io, packet_size)?;
        if (pkt.size() as i32) < packet_size {
            pkt.flags |= pkt_flag::CORRUPT;
        }
        if pkt.size() == 0 {
            return Err(AVERROR_EOF);
        }
        pkt.stream_index = 0;
        pkt.pos = pos;
        let codec_id = ctx
            .streams
            .first()
            .map_or(AV_CODEC_ID_NONE, |st| st.codecpar.codec_id);
        if codec_id == AV_CODEC_ID_ATRAC3AL {
            pkt.duration = 1024;
            pkt.pts = i64::from(pts) * 1024;
        } else {
            pkt.duration = 2048;
            pkt.pts = i64::from(pts) * 2048;
        }
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}

impl InputFormat for OmaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "oma"
    }

    fn long_name(&self) -> &'static str {
        "Sony OpenMG audio"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        id3v2_read(io);
        // ff_id3v2_parse_chapters(): chapters are not represented locally.

        let mut buf = [0u8; EA3_HEADER_SIZE];
        // avio_read() short read (or error) -> `return -1` upstream.
        match avio_read_full(io, &mut buf) {
            Ok(n) if n >= EA3_HEADER_SIZE => {}
            _ => return Err(-1), // AVERROR(EPERM) like upstream's `return -1`
        }
        if &buf[0..3] != b"EA3" || buf[4] != 0 || buf[5] != EA3_HEADER_SIZE as u8 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.content_start = io.avio_tell();

        // Encrypted file: decrypt_init() needs libavutil/des.c, which this
        // workspace does not have. Upstream returns -1 when the key check
        // fails, so encrypted input is rejected with the same code.
        let eid = i16::from_be_bytes([buf[6], buf[7]]);
        if eid != -1 && eid != -128 {
            return Err(-1);
        }

        let codec_params = u32::from(buf[33]) << 16 | u32::from(buf[34]) << 8 | u32::from(buf[35]);

        let st = ctx.new_stream();
        st.start_time = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_tag = u32::from(buf[32]);
        st.codecpar.codec_id = codec_get_id(st.codecpar.codec_tag);

        self.read_packet = ReadPacket::Normal;

        let framesize: i32;
        match buf[32] {
            codecid::ATRAC3 => {
                let samplerate =
                    i32::from(OMA_SRATE_TAB[((codec_params >> 13) & 7) as usize]) * 100;
                if samplerate == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                // avpriv_request_sample for non-44.1 kHz: log only.
                framesize = ((codec_params & 0x3FF) * 8) as i32;
                let jsflag = ((codec_params >> 17) & 1) as i32;
                st.codecpar.ch_layout = ChannelLayout::from_mask(0x3); // stereo
                st.codecpar.sample_rate = samplerate;
                st.codecpar.bit_rate = i64::from(samplerate) * i64::from(framesize) / (1024 / 8);

                // Fake ATRAC3 extradata (WAV format).
                let mut edata = vec![0u8; 14];
                edata[0..2].copy_from_slice(&1u16.to_le_bytes()); // always 1
                edata[2..6].copy_from_slice(&(samplerate as u32).to_le_bytes());
                edata[6..8].copy_from_slice(&(jsflag as u16).to_le_bytes()); // coding mode
                edata[8..10].copy_from_slice(&(jsflag as u16).to_le_bytes()); // coding mode
                edata[10..12].copy_from_slice(&1u16.to_le_bytes()); // always 1
                edata[12..14].copy_from_slice(&0u16.to_le_bytes()); // always 0
                st.codecpar.extradata = edata;

                set_pts_info(st, samplerate);
            }
            codecid::ATRAC3P => {
                let channel_id = (codec_params >> 10) & 7;
                if channel_id == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                st.codecpar.ch_layout =
                    ChannelLayout::from_mask(OMA_CHID_TO_NATIVE_LAYOUT[(channel_id - 1) as usize]);
                framesize = ((codec_params & 0x3FF) * 8 + 8) as i32;
                let samplerate =
                    i32::from(OMA_SRATE_TAB[((codec_params >> 13) & 7) as usize]) * 100;
                if samplerate == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                st.codecpar.sample_rate = samplerate;
                st.codecpar.bit_rate = i64::from(samplerate) * i64::from(framesize) / (2048 / 8);
                set_pts_info(st, samplerate);
            }
            codecid::AAC | codecid::MP3 => {
                // need_parsing = AVSTREAM_PARSE_FULL_RAW (demux-core concern).
                framesize = 1024;
            }
            codecid::LPCM => {
                // PCM 44.1 kHz 16 bit stereo big-endian.
                st.codecpar.ch_layout = ChannelLayout::from_mask(0x3);
                st.codecpar.sample_rate = 44100;
                framesize = 1024;
                st.codecpar.bit_rate = i64::from(st.codecpar.sample_rate) * 32;
                st.codecpar.bits_per_coded_sample = bits_per_sample(st.codecpar.codec_id);
                set_pts_info(st, st.codecpar.sample_rate);
            }
            codecid::ATRAC3AL => {
                st.codecpar.ch_layout = ChannelLayout::from_mask(0x3);
                st.codecpar.sample_rate = 44100;
                set_pts_info(st, 44100);
                self.read_packet = ReadPacket::Aal;
                framesize = 4096;
            }
            codecid::ATRAC3PAL => {
                st.codecpar.ch_layout = ChannelLayout::from_mask(0x3);
                st.codecpar.sample_rate = 44100;
                set_pts_info(st, 44100);
                self.read_packet = ReadPacket::Aal;
                framesize = 4096;
            }
            _ => {
                // av_log(s, AV_LOG_ERROR, "Unsupported codec %d!\n", buf[32]);
                return Err(-38); // AVERROR(ENOSYS)
            }
        }

        st.codecpar.block_align = framesize;

        self.state.data_offset = io.avio_tell();
        self.state.pts = 0;

        ctx.format_name = "oma".to_string();
        ctx.format_long_name = "Sony OpenMG audio".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        match self.read_packet {
            ReadPacket::Normal => self.read_packet_normal(ctx, io),
            ReadPacket::Aal => self.aal_read_packet(ctx, io),
        }
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let codec_id = ctx
            .streams
            .first()
            .map_or(AV_CODEC_ID_NONE, |st| st.codecpar.codec_id);
        if codec_id == AV_CODEC_ID_ATRAC3PAL || codec_id == AV_CODEC_ID_ATRAC3AL {
            return Err(-1);
        }
        // oma_read_seek(): ff_pcm_read_seek(); the CBC IV readjustment only
        // applies to encrypted files (rejected in read_header).
        pcm_read_seek(&mut self.state, ctx, io, ts, by_bytes)
    }
}

/// `avpriv_set_pts_info(st, 64, 1, rate)`.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, rate: i32) {
    let (num, den, _exact) = av_reduce(1, i64::from(rate), i64::from(i32::MAX));
    if num > 0 && den > 0 {
        st.time_base = AVRational::new(num, den);
    }
}
