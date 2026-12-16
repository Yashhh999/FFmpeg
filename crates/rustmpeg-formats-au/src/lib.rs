//! Sun AU demuxer & muxer — port of `libavformat/au.c`
//! (`au_probe`, `au_read_annotation`, `au_read_header`, `au_get_annotations`,
//! `au_g726le_tag`, `au_write_header`, `au_write_trailer`) plus
//! `ff_pcm_read_packet` / `ff_pcm_read_seek` from `libavformat/pcm.c`.
//!
//! Scope notes:
//! - Annotations (`title=`, `artist=`, `album=`, `track=`, `genre=`):
//!   demuxer exposes them (lowercase keys, like upstream's format-level
//!   dictionary) on stream 0's metadata list because this port's
//!   `AVFormatContext` has no format dictionary; muxer reads them from the
//!   same place (case-insensitively, mirroring `av_dict_get` without
//!   `AV_DICT_MATCH_CASE`) and writes the capitalized keys (`Title`,
//!   `Artist`, ...) exactly like upstream.
//! - SoX `comment` metadata is likewise exposed on stream 0.
//! - `data_size == 0xFFFFFFFF` (AU_UNKNOWN_SIZE) leaves duration unknown.
//! - Muxer data-size patch at offset 8 is applied through `patch_sizes`
//!   on the finished buffer because `AvioWrite` is write-only.
//! - `ff_pcm_read_seek` ignores `AVSEEK_FLAG_BYTE` upstream, so
//!   `read_seek`'s `by_bytes` flag does not change the result.

#![forbid(unsafe_code)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_util::intreadwrite::{av_rb32, av_rb64, av_rl32, av_rl64};
use rustmpeg_util::{
    av_rescale, av_rescale_rnd_raw, AvRounding, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA,
    AVERROR_PATCHWELCOME, AVPacket,
};
use rustmpeg_util::intreadwrite::{av_wb32, av_wl32};

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// `AU_UNKNOWN_SIZE`.
const AU_UNKNOWN_SIZE: u32 = u32::MAX;

/// `codec_au_tags` (upstream order).
pub const AU_CODEC_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_MULAW, 1),
    (AV_CODEC_ID_PCM_S8, 2),
    (AV_CODEC_ID_PCM_S16BE, 3),
    (AV_CODEC_ID_PCM_S24BE, 4),
    (AV_CODEC_ID_PCM_S32BE, 5),
    (AV_CODEC_ID_PCM_F32BE, 6),
    (AV_CODEC_ID_PCM_F64BE, 7),
    (AV_CODEC_ID_ADPCM_G726LE, 23),
    (AV_CODEC_ID_ADPCM_G722, 24),
    (AV_CODEC_ID_ADPCM_G726LE, 25),
    (AV_CODEC_ID_ADPCM_G726LE, 26),
    (AV_CODEC_ID_PCM_ALAW, 27),
    (AV_CODEC_ID_ADPCM_G726LE, 0x3732_3632), // MKBETAG('7','2','6','2')
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_codec_get_id(codec_au_tags, id)`.
#[must_use]
pub fn au_codec_get_id(id: u32) -> i32 {
    for &(cid, tag) in AU_CODEC_TAGS {
        if cid == AV_CODEC_ID_NONE {
            break;
        }
        if tag == id {
            return cid;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_codec_get_tag(codec_au_tags, codec_id)`.
#[must_use]
pub fn au_codec_get_tag(codec_id: i32) -> u32 {
    for &(cid, tag) in AU_CODEC_TAGS {
        if cid == AV_CODEC_ID_NONE {
            break;
        }
        if cid == codec_id {
            return tag;
        }
    }
    0
}

/// `av_get_bits_per_sample` subset used by AU (exact-bits table plus the
/// ADPCM special cases). `ADPCM_G726LE` returns 0: au_read_header derives its
/// bits from the Sun tag itself.
fn bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_S8 | AV_CODEC_ID_PCM_U8 | AV_CODEC_ID_PCM_ALAW | AV_CODEC_ID_PCM_MULAW => 8,
        AV_CODEC_ID_ADPCM_G722 => 4,
        AV_CODEC_ID_PCM_S16BE => 16,
        AV_CODEC_ID_PCM_S24BE => 24,
        AV_CODEC_ID_PCM_S32BE | AV_CODEC_ID_PCM_S32LE => 32,
        AV_CODEC_ID_PCM_F32BE => 32,
        AV_CODEC_ID_PCM_F64BE => 64,
        _ => 0,
    }
}

fn read_exact(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut off = 0usize;
    while off < buf.len() {
        let n = io.avio_read(&mut buf[off..])?;
        if n == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        off += n;
    }
    Ok(())
}

fn read_u8(io: &mut dyn AvioRead) -> Result<u8, i32> {
    let mut b = [0u8; 1];
    read_exact(io, &mut b)?;
    Ok(b[0])
}

fn read_rb32(io: &mut dyn AvioRead) -> Result<u32, i32> {
    let mut b = [0u8; 4];
    read_exact(io, &mut b)?;
    Ok(av_rb32(&b))
}

fn read_rl32(io: &mut dyn AvioRead) -> Result<u32, i32> {
    let mut b = [0u8; 4];
    read_exact(io, &mut b)?;
    Ok(av_rl32(&b))
}

fn skip(io: &mut dyn AvioRead, n: i64) -> Result<(), i32> {
    if n <= 0 {
        return Ok(());
    }
    let pos = io.avio_tell();
    io.avio_seek(pos.saturating_add(n), 0)?;
    Ok(())
}

/// `ff_pcm_default_packet_size` (libavformat/pcm.c).
#[must_use]
pub fn pcm_default_packet_size(
    block_align: i32,
    bits_per_sample: i32,
    sample_rate: i32,
    channels: i32,
    bit_rate: i64,
) -> i64 {
    if block_align <= 0 {
        return -22;
    }
    let ba = i64::from(block_align);
    let max_samples = i64::from(i32::MAX) / ba;
    let mut bitrate = bit_rate;
    if bits_per_sample > 0 && sample_rate > 0 && channels > 0 {
        if i64::from(sample_rate) * i64::from(channels) < i64::MAX / i64::from(bits_per_sample) {
            bitrate = i64::from(bits_per_sample) * i64::from(sample_rate) * i64::from(channels);
        }
    }
    let nb_samples = if bitrate > 0 {
        let v = bitrate / 8 / 10 / ba;
        let v = v.clamp(1, max_samples);
        1i64 << (63 - v.leading_zeros())
    } else {
        (4096 / ba).clamp(1, max_samples)
    };
    ba * nb_samples
}

/// `av_get_audio_frame_duration2` (libavcodec/utils.c)
/// `get_audio_frame_duration` for the codecs AU can produce: exact-bits
/// codecs use `frame_bytes*8/(bps*ch)`, G.726 variants use
/// `frame_bytes*8/bits_per_coded_sample`.
fn audio_frame_duration(par: &rustmpeg_codec_core::codec_par::AVCodecParameters, frame_bytes: usize) -> i64 {
    let ch = par.ch_layout.nb_channels;
    let bps = bits_per_sample(par.codec_id);
    if bps > 0 && ch > 0 && frame_bytes > 0 {
        return frame_bytes as i64 * 8 / (i64::from(bps) * i64::from(ch));
    }
    let bps = par.bits_per_coded_sample;
    if bps > 0
        && (par.codec_id == AV_CODEC_ID_ADPCM_G726LE || par.codec_id == AV_CODEC_ID_ADPCM_G726)
        && frame_bytes > 0
    {
        return frame_bytes as i64 * 8 / i64::from(bps);
    }
    0
}

/// Prompt-free variant of `ff_read_packet` used by AU/SoX: reads one
/// packet from the PCM stream using the default packet size.
fn pcm_read_packet(state: &mut PcmState, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
    let par = &ctx.streams[0].codecpar;
    let bps = bits_per_sample(par.codec_id);
    let size = pcm_default_packet_size(
        par.block_align,
        bps,
        par.sample_rate,
        par.ch_layout.nb_channels,
        par.bit_rate,
    );
    if size < 0 {
        return Err(size as i32);
    }
    let mut buf = vec![0u8; size as usize];
    let n = io.avio_read(&mut buf)?;
    if n == 0 {
        return Err(AVERROR_EOF);
    }
    buf.truncate(n);
    let mut pkt = AVPacket::new(&buf);
    // compute_pkt_fields fills the audio duration from the codecpar.
    pkt.duration = audio_frame_duration(&ctx.streams[0].codecpar, n);
    pkt.stream_index = 0;
    pkt.pos = io.avio_tell() - n as i64;
    pkt.pts = state.pts;
    pkt.dts = state.pts;
    pkt.time_base = ctx.streams[0].time_base;
    pkt.flags = rustmpeg_util::pkt_flag::KEY;
    state.pts += pkt.duration;
    Ok(pkt)
}

/// `ff_pcm_read_seek` (libavformat/pcm.c), literal port.
///
/// Upstream ignores `AVSEEK_FLAG_BYTE` here: the timestamp is always in the
/// stream time base, and only `AVSEEK_FLAG_BACKWARD` changes the rounding
/// mode. This port has no flags parameter, so `_by_bytes` is informational
/// and the default (forward, `AV_ROUND_UP`) rounding is used.
fn pcm_read_seek(
    state: &mut PcmState,
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    timestamp: i64,
    _by_bytes: bool,
) -> Result<(), i32> {
    let st = &ctx.streams[0];
    let np = &st.codecpar;
    let block_align = if np.block_align != 0 {
        np.block_align
    } else {
        (bits_per_sample(np.codec_id) * np.ch_layout.nb_channels) >> 3
    };
    let byte_rate = if np.bit_rate != 0 {
        np.bit_rate >> 3
    } else {
        i64::from(block_align) * i64::from(np.sample_rate)
    };
    let tb_num = i64::from(st.time_base.num);
    let tb_den = i64::from(st.time_base.den);

    if block_align <= 0 || byte_rate <= 0 || timestamp.max(tb_num) > i64::MAX / byte_rate {
        return Err(-1);
    }
    let timestamp = timestamp.max(0);

    // pos is in block_align units: av_rescale_rnd(timestamp * byte_rate,
    // time_base.num, time_base.den * block_align, AV_ROUND_UP).
    let scaled = av_rescale_rnd_raw(
        timestamp.wrapping_mul(byte_rate),
        tb_num,
        tb_den.saturating_mul(i64::from(block_align)),
        AvRounding::Up.as_i32(),
    );
    if scaled < 0 {
        return Err(-1);
    }
    if scaled > (i64::MAX - state.data_offset.max(0)) / i64::from(block_align) {
        return Err(-1);
    }
    let pos = scaled * i64::from(block_align);

    // ffstream(st)->cur_dts = av_rescale(pos, tb.den, byte_rate * tb.num).
    state.pts = av_rescale(pos, tb_den, byte_rate * tb_num);
    io.avio_seek(pos + state.data_offset, 0)?;
    Ok(())
}

/// Shared PCM cursor state.
#[derive(Debug, Default)]
pub struct PcmState {
    pub data_offset: i64,
    pub pts: i64,
}

/// AU demuxer state.
#[derive(Debug, Default)]
pub struct AuDemuxer {
    state: PcmState,
}

impl AuDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `au_probe`: `.snd` + no zero word among the 5 header words.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() < 24 {
            return 0;
        }
        if &data[0..4] != b".snd" {
            return 0;
        }
        for i in 0..5 {
            let off = 4 + i * 4;
            let w = &data[off..off + 4];
            if w[0] == 0 && w[1] == 0 && w[2] == 0 && w[3] == 0 {
                return 0;
            }
        }
        AVPROBE_SCORE_MAX
    }

    /// `au_read_annotation`: parses `key=value` pairs, keeping only the five
    /// known keys (case-insensitively matched, stored lowercase like upstream
    /// `av_dict_set(&s->metadata, keys[i], ...)`).
    fn read_annotation(io: &mut dyn AvioRead, mut size: i32) -> Result<Vec<(String, String)>, i32> {
        const KEYS: [&str; 5] = ["title", "artist", "album", "track", "genre"];
        #[derive(PartialEq)]
        enum St {
            Key,
            Value,
            Finished,
        }
        let mut state = St::Key;
        let mut buf: Vec<u8> = Vec::new();
        let mut key: Option<String> = None;
        let mut meta: Vec<(String, String)> = Vec::new();
        while size > 0 {
            size -= 1;
            if io.avio_eof() {
                return Err(AVERROR_EOF);
            }
            let c = read_u8(io)?;
            match state {
                St::Key => {
                    if c == 0 {
                        state = St::Finished;
                    } else if c == b'=' {
                        key = Some(String::from_utf8_lossy(&buf).into_owned());
                        buf.clear();
                        state = St::Value;
                    } else {
                        buf.push(c);
                    }
                }
                St::Value => {
                    if c == 0 || c == b'\n' {
                        if let Some(k) = key.take() {
                            let val = String::from_utf8_lossy(&buf).into_owned();
                            buf.clear();
                            for &name in &KEYS {
                                if name.eq_ignore_ascii_case(&k) {
                                    if let Some(e) = meta.iter_mut().find(|(mk, _)| mk == name) {
                                        e.1 = val.clone();
                                    } else {
                                        meta.push((name.to_string(), val.clone()));
                                    }
                                    break;
                                }
                            }
                        }
                        state = if c == 0 { St::Finished } else { St::Key };
                    } else {
                        buf.push(c);
                    }
                }
                St::Finished => {}
            }
        }
        Ok(meta)
    }
}

impl InputFormat for AuDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "au"
    }

    fn long_name(&self) -> &'static str {
        "Sun AU"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let tag = read_rl32(io)?;
        if tag != u32::from_le_bytes(*b".snd") {
            return Err(AVERROR_INVALIDDATA);
        }
        let size = read_rb32(io)? as i32; // header size
        let data_size = read_rb32(io)? as i32;
        if data_size < 0 && data_size as u32 != AU_UNKNOWN_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let id = read_rb32(io)?;
        let rate = read_rb32(io)?;
        let channels = read_rb32(io)?;
        let mut annotations = Vec::new();
        if size > 24 {
            annotations = Self::read_annotation(io, size - 24)?;
        }
        let codec = au_codec_get_id(id);
        if codec == AV_CODEC_ID_NONE {
            return Err(AVERROR_PATCHWELCOME);
        }
        let mut bps = bits_per_sample(codec);
        let mut ba = 0i32;
        if codec == AV_CODEC_ID_ADPCM_G726LE {
            if id == 0x3732_3632 {
                bps = 2;
            } else {
                let bpcss = [4i32, 0, 3, 5];
                if !(23..27).contains(&id) {
                    return Err(AVERROR_INVALIDDATA);
                }
                ba = bpcss[(id - 23) as usize];
                bps = bpcss[(id - 23) as usize];
            }
        } else if bps == 0 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if channels == 0 || channels as i64 >= i64::from(i32::MAX) / i64::from((1024 * bps) >> 3) {
            return Err(AVERROR_INVALIDDATA);
        }
        if rate == 0 || rate > i32::MAX as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        ctx.new_stream();
        let st = &mut ctx.streams[0];
        st.metadata = annotations;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_tag = id;
        st.codecpar.codec_id = codec;
        st.codecpar.ch_layout.nb_channels = channels as i32;
        st.codecpar.sample_rate = rate as i32;
        st.codecpar.bits_per_coded_sample = bps;
        st.codecpar.bit_rate = i64::from(channels) * i64::from(rate) * i64::from(bps);
        st.codecpar.block_align = if ba != 0 { ba } else { ((bps * channels as i32) / 8).max(1) };
        if data_size as u32 != AU_UNKNOWN_SIZE {
            st.duration = (i64::from(data_size) << 3) / (i64::from(channels) * i64::from(bps));
        }
        st.start_time = 0;
        st.time_base = AVRational::new(1, rate as i32);
        // demux.c: si->data_offset = avio_tell(s->pb) after read_header.
        self.state.data_offset = io.avio_tell();
        self.state.pts = 0;
        ctx.format_name = "au".to_string();
        ctx.format_long_name = "Sun AU".to_string();
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        pcm_read_packet(&mut self.state, ctx, io)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        pcm_read_seek(&mut self.state, ctx, io, ts, by_bytes)
    }
}

/// AU muxer state.
#[derive(Debug, Default)]
pub struct AuMuxer {
    pub header_size: u32,
}

impl AuMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `au_get_annotations`: `Title=...\nArtist=...` + 8 zero bytes; the
    /// returned length is `len & ~7`.
    fn get_annotations(metadata: &[(String, String)]) -> Vec<u8> {
        const KEYS: [&str; 5] = ["Title", "Artist", "Album", "Track", "Genre"];
        let mut out: Vec<u8> = Vec::new();
        let mut cnt = 0;
        for key in KEYS {
            // av_dict_get(..., 0) matches case-insensitively.
            if let Some((_, v)) = metadata.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)) {
                if cnt > 0 {
                    out.push(b'\n');
                }
                cnt += 1;
                out.extend_from_slice(key.as_bytes());
                out.push(b'=');
                out.extend_from_slice(v.as_bytes());
            }
        }
        let total = out.len() + 8;
        let rounded = total & !7;
        out.resize(rounded, 0);
        out
    }

    /// `au_g726le_tag`: chooses the Sun tag from bits_per_coded_sample or
    /// bit_rate; returns the tag.
    pub fn g726le_tag(par: &rustmpeg_codec_core::codec_par::AVCodecParameters) -> Result<u32, i32> {
        let mut bps = i64::from(par.bits_per_coded_sample);
        if bps <= 0 {
            if par.bit_rate <= 0 || par.sample_rate <= 0 || par.ch_layout.nb_channels <= 0 {
                return Err(-22);
            }
            bps = av_rescale(
                par.bit_rate,
                1,
                i64::from(par.sample_rate) * i64::from(par.ch_layout.nb_channels),
            );
        }
        match bps {
            2 => Ok(0x3732_3632),
            3 => Ok(25),
            4 => Ok(23),
            5 => Ok(26),
            _ => Err(-22),
        }
    }

    /// `au_write_trailer` seek-back patch at offset 8.
    pub fn patch_sizes(&self, buf: &mut [u8]) {
        if buf.len() >= 12 && buf.len() < i32::MAX as usize {
            let v = (buf.len() as u32).wrapping_sub(self.header_size);
            let mut b = [0u8; 4];
            av_wb32(&mut b, v);
            buf[8..12].copy_from_slice(&b);
        }
    }
}

impl OutputFormat for AuMuxer {
    fn name(&self) -> &'static str {
        "au"
    }

    fn long_name(&self) -> &'static str {
        "Sun AU"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        let codec_id = ctx.streams[0].codecpar.codec_id;
        let codec_tag = if codec_id == AV_CODEC_ID_ADPCM_G726LE {
            Self::g726le_tag(&ctx.streams[0].codecpar)?
        } else {
            let t = au_codec_get_tag(codec_id);
            if t == 0 {
                return Err(-22);
            }
            t
        };
        ctx.streams[0].codecpar.codec_tag = codec_tag;
        let metadata = ctx.streams[0].metadata.clone();
        let annotations = Self::get_annotations(&metadata);
        self.header_size = 24 + annotations.len() as u32;
        let wb32 = |io: &mut dyn AvioWrite, v: u32| -> Result<(), i32> {
            let mut b = [0u8; 4];
            av_wb32(&mut b, v);
            io.avio_write(&b).map(|_| ())
        };
        io.avio_write(b".snd")?;
        wb32(io, self.header_size)?;
        wb32(io, AU_UNKNOWN_SIZE)?;
        wb32(io, codec_tag)?;
        wb32(io, ctx.streams[0].codecpar.sample_rate as u32)?;
        wb32(io, ctx.streams[0].codecpar.ch_layout.nb_channels as u32)?;
        io.avio_write(&annotations)?;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        io.avio_flush()?;
        Ok(())
    }
}

/// SoX header constants: `SOX_FIXED_HDR` = 4 + 8 + 8 + 4 + 4 = 28.
pub const SOX_FIXED_HDR: u32 = 28;
/// `SOX_TAG` = MKTAG('.','S','o','X').
pub const SOX_TAG: u32 = u32::from_le_bytes(*b".SoX");

/// SoX demuxer state.
#[derive(Debug, Default)]
pub struct SoxDemuxer {
    state: PcmState,
}

impl SoxDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `sox_probe`: `.SoX` (either endian) with non-zero words at +4/+24.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() < 28 {
            return 0;
        }
        if &data[0..4] != b".SoX" && &data[0..4] != b"XoS." {
            return 0;
        }
        let w1 = &data[4..8];
        let w2 = &data[24..28];
        if (w1[0] | w1[1] | w1[2] | w1[3]) == 0 {
            return 0;
        }
        if (w2[0] | w2[1] | w2[2] | w2[3]) == 0 {
            return 0;
        }
        AVPROBE_SCORE_MAX
    }
}

impl InputFormat for SoxDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "sox"
    }

    fn long_name(&self) -> &'static str {
        "SoX (Sound eXchange) native"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        let mut b4 = [0u8; 4];
        read_exact(io, &mut b4)?;
        let tag_le = u32::from_le_bytes(b4) == SOX_TAG;
        let (header_size, sample_rate, channels, comment_size) = if tag_le {
            ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_PCM_S32LE;
            let hs = read_rl32(io)?;
            let mut count = [0u8; 8];
            read_exact(io, &mut count)?; // sample count
            let mut sr_b = [0u8; 8];
            read_exact(io, &mut sr_b)?;
            let sr = f64::from_bits(av_rl64(&sr_b));
            let ch = read_rl32(io)?;
            let cs = read_rl32(io)?;
            (hs, sr, ch, cs)
        } else {
            ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_PCM_S32BE;
            let hs = read_rb32(io)?;
            let mut count = [0u8; 8];
            read_exact(io, &mut count)?;
            let mut sr_b = [0u8; 8];
            read_exact(io, &mut sr_b)?;
            let sr = f64::from_bits(av_rb64(&sr_b));
            let ch = read_rb32(io)?;
            let cs = read_rb32(io)?;
            (hs, sr, ch, cs)
        };
        ctx.streams[0].codecpar.ch_layout.nb_channels = channels as i32;
        if u64::from(comment_size) > u64::from(u32::MAX - SOX_FIXED_HDR - 4) {
            return Err(AVERROR_INVALIDDATA);
        }
        if !(sample_rate > 0.0 && sample_rate <= i32::MAX as f64) {
            return Err(AVERROR_INVALIDDATA);
        }
        if ((header_size.wrapping_add(4)) & 7) != 0
            || header_size < SOX_FIXED_HDR + comment_size
            || channels > 65535
            || channels == 0
        {
            return Err(AVERROR_INVALIDDATA);
        }
        if comment_size > 0 {
            let mut comment = vec![0u8; comment_size as usize];
            read_exact(io, &mut comment)?;
            let end = comment.iter().position(|&b| b == 0).unwrap_or(comment.len());
            let s = String::from_utf8_lossy(&comment[..end]).into_owned();
            ctx.streams[0].metadata.push(("comment".to_string(), s));
        }
        skip(io, i64::from(header_size) - i64::from(SOX_FIXED_HDR) - i64::from(comment_size))?;
        let sr = sample_rate as i32;
        let st = &mut ctx.streams[0];
        st.codecpar.sample_rate = sr;
        st.codecpar.bits_per_coded_sample = 32;
        st.codecpar.bit_rate = i64::from(sr) * 32 * i64::from(channels);
        st.codecpar.block_align = 32 * channels as i32 / 8;
        st.time_base = AVRational::new(1, sr);
        // AVFormatContext.data_offset is set to avio_tell() after read_header,
        // i.e. the real start of sample data (fixed header incl. magic + comment).
        self.state.data_offset = io.avio_tell();
        self.state.pts = 0;
        ctx.format_name = "sox".to_string();
        ctx.format_long_name = "SoX (Sound eXchange) native".to_string();
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        pcm_read_packet(&mut self.state, ctx, io)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        pcm_read_seek(&mut self.state, ctx, io, ts, by_bytes)
    }
}

/// SoX muxer.
#[derive(Debug, Default)]
pub struct SoxMuxer {
    pub header_size: i64,
}

impl SoxMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `sox_write_trailer` seek-back: number of samples at offset 8
    /// computed from the finished file size.
    pub fn patch_samples(&self, buf: &mut [u8], codec_id: i32) {
        let file_size = buf.len() as i64;
        let num_samples = (file_size - self.header_size - 4) >> 2;
        if buf.len() >= 16 {
            if codec_id == AV_CODEC_ID_PCM_S32LE {
                buf[8..16].copy_from_slice(&num_samples.to_le_bytes());
            } else {
                buf[8..16].copy_from_slice(&num_samples.to_be_bytes());
            }
        }
    }
}

impl OutputFormat for SoxMuxer {
    fn name(&self) -> &'static str {
        "sox"
    }

    fn long_name(&self) -> &'static str {
        "SoX (Sound eXchange) native"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        let codec_id = ctx.streams[0].codecpar.codec_id;
        if codec_id != AV_CODEC_ID_PCM_S32LE && codec_id != AV_CODEC_ID_PCM_S32BE {
            return Err(-22);
        }
        let comment = ctx.streams[0]
            .metadata
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("comment"))
            .map(|(_, v)| v.as_bytes().to_vec())
            .unwrap_or_default();
        let comment_len = comment.len();
        let comment_size = (comment_len + 7) & !7;
        self.header_size = i64::from(SOX_FIXED_HDR) + comment_size as i64;
        let sr = f64::from(ctx.streams[0].codecpar.sample_rate);
        let channels = ctx.streams[0].codecpar.ch_layout.nb_channels;
        if codec_id == AV_CODEC_ID_PCM_S32LE {
            io.avio_write(b".SoX")?;
            let mut b = [0u8; 4];
            av_wl32(&mut b, self.header_size as u32);
            io.avio_write(&b)?;
            io.avio_write(&0u64.to_le_bytes())?;
            io.avio_write(&sr.to_bits().to_le_bytes())?;
            io.avio_write(&(channels as u32).to_le_bytes())?;
            io.avio_write(&(comment_size as u32).to_le_bytes())?;
        } else {
            io.avio_write(b"XoS.")?;
            let mut b = [0u8; 4];
            av_wb32(&mut b, self.header_size as u32);
            io.avio_write(&b)?;
            io.avio_write(&0u64.to_be_bytes())?;
            io.avio_write(&sr.to_bits().to_be_bytes())?;
            io.avio_write(&(channels as u32).to_be_bytes())?;
            io.avio_write(&(comment_size as u32).to_be_bytes())?;
        }
        if comment_len > 0 {
            io.avio_write(&comment)?;
        }
        if comment_size > comment_len {
            let pad = vec![0u8; comment_size - comment_len];
            io.avio_write(&pad)?;
        }
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        io.avio_flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    #[test]
    fn au_probe_scores() {
        let mut f = Vec::new();
        f.extend_from_slice(b".snd");
        f.extend_from_slice(&32u32.to_be_bytes());
        f.extend_from_slice(&8u32.to_be_bytes());
        f.extend_from_slice(&3u32.to_be_bytes());
        f.extend_from_slice(&8000u32.to_be_bytes());
        f.extend_from_slice(&1u32.to_be_bytes());
        assert_eq!(AuDemuxer::probe_bytes(&f), 100);
        // Any zero header word scores 0 (au_probe checks all five words).
        // Oracle: ffprobe refuses these files, while `-f au` still reads them.
        for word in 0..5 {
            let mut zero = f.clone();
            zero[4 + word * 4..8 + word * 4].copy_from_slice(&0u32.to_be_bytes());
            assert_eq!(AuDemuxer::probe_bytes(&zero), 0, "word {word}");
        }
        assert_eq!(AuDemuxer::probe_bytes(b".snd"), 0);
    }

    #[test]
    fn au_header_and_packet() {
        let mut f = Vec::new();
        f.extend_from_slice(b".snd");
        f.extend_from_slice(&32u32.to_be_bytes());
        f.extend_from_slice(&8u32.to_be_bytes());
        f.extend_from_slice(&3u32.to_be_bytes()); // pcm_s16be
        f.extend_from_slice(&8000u32.to_be_bytes());
        f.extend_from_slice(&1u32.to_be_bytes());
        f.extend_from_slice(&0u32.to_be_bytes());
        f.extend_from_slice(&0u32.to_be_bytes());
        f.extend_from_slice(&[0x01, 0x02, 0xff, 0xfe, 0x00, 0x10, 0xff, 0xf0]);
        let mut d = AuDemuxer::new();
        let mut ctx = AVFormatContext::new("t.au");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_S16BE);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.codecpar.bits_per_coded_sample, 16);
        assert_eq!(st.codecpar.block_align, 2);
        assert_eq!(st.codecpar.bit_rate, 128000);
        assert_eq!(st.duration, 4);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data().len(), 8);
        assert_eq!(p.duration, 4);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn au_unknown_data_size_leaves_duration_unset() {
        let mut f = Vec::new();
        f.extend_from_slice(b".snd");
        f.extend_from_slice(&24u32.to_be_bytes());
        f.extend_from_slice(&u32::MAX.to_be_bytes()); // AU_UNKNOWN_SIZE
        f.extend_from_slice(&3u32.to_be_bytes()); // pcm_s16be
        f.extend_from_slice(&8000u32.to_be_bytes());
        f.extend_from_slice(&1u32.to_be_bytes());
        f.extend_from_slice(&[0x01, 0x02, 0xff, 0xfe]);
        let mut d = AuDemuxer::new();
        let mut ctx = AVFormatContext::new("t.au");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].duration, rustmpeg_util::AV_NOPTS_VALUE);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 0);
        assert_eq!(p.duration, 2);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn au_annotations() {
        let mut f = Vec::new();
        f.extend_from_slice(b".snd");
        f.extend_from_slice(&48u32.to_be_bytes());
        f.extend_from_slice(&4u32.to_be_bytes());
        f.extend_from_slice(&3u32.to_be_bytes());
        f.extend_from_slice(&8000u32.to_be_bytes());
        f.extend_from_slice(&1u32.to_be_bytes());
        f.extend_from_slice(b"Title=Hi\nArtist=Me\0\0\0\0\0\0\0\0");
        f.extend_from_slice(&[0, 1, 0, 2]);
        let mut d = AuDemuxer::new();
        let mut ctx = AVFormatContext::new("t.au");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            ctx.streams[0].metadata,
            vec![
                ("title".to_string(), "Hi".to_string()),
                ("artist".to_string(), "Me".to_string())
            ]
        );
    }

    #[test]
    fn sox_probe_and_header() {
        let mut f = Vec::new();
        f.extend_from_slice(b".SoX");
        f.extend_from_slice(&28u32.to_le_bytes());
        f.extend_from_slice(&8u64.to_le_bytes());
        f.extend_from_slice(&(8000u32 as f64).to_bits().to_le_bytes());
        f.extend_from_slice(&1u32.to_le_bytes());
        f.extend_from_slice(&0u32.to_le_bytes());
        f.extend_from_slice(&[0, 0, 0, 1, 0, 0, 0, 2]);
        assert_eq!(SoxDemuxer::probe_bytes(&f), 100);
        let mut d = SoxDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sox");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_S32LE);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.block_align, 4);
        assert_eq!(st.codecpar.bit_rate, 256000);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.duration, 2);
    }

    #[test]
    fn sox_mux_layout() {
        let mut io = MemoryIo::new_writable();
        let mut mux = SoxMuxer::new();
        let mut ctx = AVFormatContext::new("o.sox");
        {
            let st = ctx.new_stream();
            st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(
                AVMEDIA_TYPE_AUDIO,
                AV_CODEC_ID_PCM_S32LE,
            );
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout.nb_channels = 2;
            st.metadata.push(("comment".into(), "hi".into()));
        }
        mux.write_header(&mut ctx, &mut io).unwrap();
        // 8 samples interleaved stereo = 8 dwords = 32 bytes; comment "hi" padded to 8
        let data = vec![0u8; 32];
        let pkt = AVPacket::new(&data);
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        mux.patch_samples(&mut bytes, AV_CODEC_ID_PCM_S32LE);
        assert_eq!(&bytes[0..4], b".SoX");
        // header_size counts SOX_FIXED_HDR (28, magic excluded) + comment_size.
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 28 + 8);
        assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 8);
        // The fixed header written is 32 bytes (incl. magic), comment follows.
        assert_eq!(&bytes[32..34], b"hi");
        assert_eq!(&bytes[34..40], &[0u8; 6]);
        assert_eq!(bytes.len(), 40 + 32);
    }

    #[test]
    fn au_mux_annotations_and_patch() {
        let mut io = MemoryIo::new_writable();
        let mut mux = AuMuxer::new();
        let mut ctx = AVFormatContext::new("o.au");
        {
            let st = ctx.new_stream();
            st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(
                AVMEDIA_TYPE_AUDIO,
                AV_CODEC_ID_PCM_S16BE,
            );
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout.nb_channels = 1;
            st.metadata.push(("Title".into(), "Hello".into()));
        }
        mux.write_header(&mut ctx, &mut io).unwrap();
        let pkt = AVPacket::new(&[0u8; 8]);
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        mux.patch_sizes(&mut bytes);
        assert_eq!(&bytes[0..4], b".snd");
        assert_eq!(u32::from_be_bytes(bytes[4..8].try_into().unwrap()), 40);
        assert_eq!(u32::from_be_bytes(bytes[8..12].try_into().unwrap()), 8);
        assert_eq!(&bytes[24..40], b"Title=Hello\0\0\0\0\0");
    }
}
