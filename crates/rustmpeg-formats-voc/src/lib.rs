//! Creative Voice (VOC) demuxer & muxer - port of `libavformat/voc.c`,
//! `voc_packet.c` (`ff_voc_get_packet`), `vocdec.c` (`voc_probe`,
//! `voc_read_header`, `voc_read_packet`, `voc_read_seek`) and `vocenc.c`
//! (`voc_write_header`, `voc_write_packet`, `voc_write_trailer`).
//!
//! Scope notes (all upstream behaviour, faithfully preserved):
//! - The demuxer header only validates `header_size - 22 == 4` (else
//!   `AVERROR(ENOSYS)`); the 20-byte magic is skipped without re-checking
//!   (probing already matched it).
//! - Streams are created lazily: `voc_read_header` produces no `AVStream`,
//!   the first `read_packet` call does (upstream `AVFMTCTX_NOHEADER`).
//! - Packetization is capped at 2048 bytes (`max_size` is always 0 here and
//!   only ever decreases), splitting both at block boundaries and inside
//!   large sound-data blocks.
//! - Block types 3 (silence), 4 (marker), 5 (ASCII), 6/7 (repetition) are
//!   skipped. Upstream exposes no metadata for text blocks, so neither do we.
//! - Block 8 (extended) only records the sample rate and channel count; its
//!   codec byte is ignored (the following block 1's codec byte wins).
//! - A block length field of 0 means "rest of the file" (seekable input
//!   assumed; this port's `AvioRead` has no seekable flag).
//! - Sample timestamps use `time_base = 1/sample_rate`. When the packet
//!   duration cannot be derived (`av_get_audio_frame_duration2` returns 0,
//!   e.g. ADPCM SBPRO), upstream sets `pts` to `AV_NOPTS_VALUE` after the
//!   first packet - kept as-is.
//! - `st.duration` / `ctx.duration` are left at `AV_NOPTS_VALUE`: upstream's
//!   VOC demuxer never sets them. ffprobe's numeric stream duration comes
//!   from `avformat_find_stream_info`'s bitrate estimate, which is outside
//!   this crate.
//! - Seeks use the `AVIndexEntry` analogue built by `ff_voc_get_packet`
//!   (one entry per packet read, keyed by the pts at read time). This port
//!   has no generic `seek_frame_generic` fallback, so `read_seek` mirrors
//!   `voc_read_seek` exactly and returns -1 where upstream defers to it.
//! - `st.start_time` is set to 0 when the lazily-created stream appears
//!   (`avformat_find_stream_info` would derive the same from packet 0).
//! - The muxer writes no patch/sample-count fields: upstream `vocenc.c`
//!   writes every block length inline and only terminates with a 0 byte in
//!   `voc_write_trailer`. Codec tags are resolved from the codec id exactly
//!   like `init_muxer()` in `libavformat/mux.c` (the tag is always
//!   overwritten from the VOC tag list).
//! - Defensive deviation: the upstream muxer would divide by zero for a
//!   zero sample rate; this port returns `AVERROR(EINVAL)` instead.

#![forbid(unsafe_code)]

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_CT, AV_CODEC_ID_ADPCM_SBPRO_2, AV_CODEC_ID_ADPCM_SBPRO_3,
    AV_CODEC_ID_ADPCM_SBPRO_4, AV_CODEC_ID_NONE, AV_CODEC_ID_PCM_ALAW, AV_CODEC_ID_PCM_MULAW,
    AV_CODEC_ID_PCM_S8, AV_CODEC_ID_PCM_S16BE, AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_PCM_U8,
    AVMEDIA_TYPE_AUDIO,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat, OutputFormat};
use rustmpeg_util::intreadwrite::{av_rl16, av_rl24, av_rl32, av_wl16, av_wl24, av_wl32};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational,
    pkt_flag,
};

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// `ff_voc_magic` without the trailing NUL (`sizeof(ff_voc_magic) - 1`).
pub const VOC_MAGIC: &[u8] = b"Creative Voice File\x1a";

/// Header size the demuxer expects (`voc_read_header`: `header_size - 22 == 4`).
pub const VOC_HEADER_SIZE: u16 = 26;

/// Version written by the muxer (`vocenc.c`: `version = 0x0114`).
pub const VOC_VERSION: u16 = 0x0114;

/// `voc.h` `VocType` block ids.
pub mod voc_type {
    pub const EOF: u8 = 0x00;
    pub const VOICE_DATA: u8 = 0x01;
    pub const VOICE_DATA_CONT: u8 = 0x02;
    pub const SILENCE: u8 = 0x03;
    pub const MARKER: u8 = 0x04;
    pub const ASCII: u8 = 0x05;
    pub const REPETITION_START: u8 = 0x06;
    pub const REPETITION_END: u8 = 0x07;
    pub const EXTENDED: u8 = 0x08;
    pub const NEW_VOICE_DATA: u8 = 0x09;
}

/// `ff_voc_codec_tags` (upstream order; terminated by `AV_CODEC_ID_NONE`).
pub const VOC_CODEC_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_U8, 0x00),
    (AV_CODEC_ID_ADPCM_SBPRO_4, 0x01),
    (AV_CODEC_ID_ADPCM_SBPRO_3, 0x02),
    (AV_CODEC_ID_ADPCM_SBPRO_2, 0x03),
    (AV_CODEC_ID_PCM_S16LE, 0x04),
    (AV_CODEC_ID_PCM_ALAW, 0x06),
    (AV_CODEC_ID_PCM_MULAW, 0x07),
    (AV_CODEC_ID_ADPCM_CT, 0x0200),
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_codec_get_id(ff_voc_codec_tags, tag)`.
#[must_use]
pub fn voc_codec_get_id(tag: u32) -> i32 {
    for &(codec_id, t) in VOC_CODEC_TAGS {
        if codec_id == AV_CODEC_ID_NONE {
            break;
        }
        if t == tag {
            return codec_id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_codec_get_tag(ff_voc_codec_tags, codec_id)`.
#[must_use]
pub fn voc_codec_get_tag(codec_id: i32) -> u32 {
    for &(id, tag) in VOC_CODEC_TAGS {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if id == codec_id {
            return tag;
        }
    }
    0
}

/// `av_get_exact_bits_per_sample` subset for the codecs VOC can carry
/// (libavcodec/utils.c table).
fn exact_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_ADPCM_CT => 4,
        AV_CODEC_ID_PCM_U8 | AV_CODEC_ID_PCM_S8 | AV_CODEC_ID_PCM_ALAW | AV_CODEC_ID_PCM_MULAW => 8,
        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => 16,
        _ => 0,
    }
}

/// `av_get_bits_per_sample` subset (libavcodec/utils.c), used by
/// `ff_voc_get_packet` for block 1. In practice it is called with
/// `par->codec_id == AV_CODEC_ID_NONE` (the codec byte is processed after
/// this assignment), which returns 0 - exactly like upstream.
#[must_use]
pub fn av_get_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_ADPCM_SBPRO_2 => 2,
        AV_CODEC_ID_ADPCM_SBPRO_3 => 3,
        AV_CODEC_ID_ADPCM_SBPRO_4 => 4,
        _ => exact_bits_per_sample(codec_id),
    }
}

/// `av_get_audio_frame_duration2` restricted to the codecs VOC can carry:
/// exact-bits codecs (PCM u8/s16le/a-law/mu-law, `ADPCM_CT`) divide by
/// `bits*channels`; ADPCM SBPRO has no matching upstream case and returns 0.
#[must_use]
pub fn audio_frame_duration(par: &AVCodecParameters, frame_bytes: usize) -> i64 {
    let ch = par.ch_layout.nb_channels;
    let bps = exact_bits_per_sample(par.codec_id);
    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return frame_bytes as i64 * 8 / (i64::from(bps) * i64::from(ch));
    }
    0
}

// ---------------------------------------------------------------- AVIO glue

/// `avio_r8`: EOF (or a read error) yields 0, like upstream's byte reader.
fn avio_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u16 {
    let b = [avio_r8(io), avio_r8(io)];
    av_rl16(&b)
}

/// `avio_rl24`.
fn avio_rl24(io: &mut dyn AvioRead) -> u32 {
    let b = [avio_r8(io), avio_r8(io), avio_r8(io)];
    av_rl24(&b)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let b = [avio_r8(io), avio_r8(io), avio_r8(io), avio_r8(io)];
    av_rl32(&b)
}

/// `avio_skip`: best effort, mirroring upstream callers that ignore errors.
fn avio_skip(io: &mut dyn AvioRead, n: i64) {
    if n <= 0 {
        return;
    }
    let pos = io.avio_tell();
    if io.avio_seek(pos.saturating_add(n), 0).is_err() {
        // Non-seekable fallback: read and discard.
        let mut left = n;
        let mut buf = [0u8; 4096];
        while left > 0 {
            let want = left.min(buf.len() as i64) as usize;
            match io.avio_read(&mut buf[..want]) {
                Ok(0) | Err(_) => break,
                Ok(k) => left -= k as i64,
            }
        }
    }
}

/// `av_get_packet` / `append_packet_chunked` (libavformat/utils.c).
///
/// Returns `(payload, pos, corrupt)`. A short read keeps the partial payload
/// and flags it corrupt; a zero-byte read yields an empty payload (upstream
/// returns 0 with an unref'd packet). Negative sizes are `AVERROR(EINVAL)`
/// (`av_grow_packet`).
fn av_get_packet(io: &mut dyn AvioRead, size: i64) -> Result<(Vec<u8>, i64, bool), i32> {
    let pos = io.avio_tell();
    if size < 0 {
        return Err(-22); // AVERROR(EINVAL)
    }
    if size == 0 {
        return Ok((Vec::new(), pos, false));
    }
    let mut buf = vec![0u8; size as usize];
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = io.avio_read(&mut buf[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    let corrupt = filled < buf.len();
    buf.truncate(filled);
    Ok((buf, pos, corrupt))
}

// ---------------------------------------------------------------- demuxer

/// One `AVIndexEntry` analogue (all VOC entries are keyframes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocIndexEntry {
    pub pos: i64,
    pub timestamp: i64,
    pub size: i64,
}

/// VOC demuxer state (`VocDecContext` + the stream's index entries).
#[derive(Debug, Default)]
pub struct VocDemuxer {
    remaining_size: i64,
    pts: i64,
    index: Vec<VocIndexEntry>,
}

impl VocDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `voc_probe`: magic + version/check word consistency. Upstream reads
    /// the probe buffer as if it were zero-padded, reproduced here.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut buf = [0u8; 26];
        let n = data.len().min(buf.len());
        buf[..n].copy_from_slice(&data[..n]);
        if &buf[..VOC_MAGIC.len()] != VOC_MAGIC {
            return 0;
        }
        let version = av_rl16(&buf[22..]);
        let check = av_rl16(&buf[24..]);
        let expected = (!i32::from(version)).wrapping_add(0x1234) & 0xFFFF;
        if expected != i32::from(check) {
            return 10;
        }
        AVPROBE_SCORE_MAX
    }

    /// `ff_voc_get_packet` (`libavformat/voc_packet.c`).
    fn get_packet(&mut self, st: &mut AVStream, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        let par = &mut st.codecpar;
        let _ = self.add_index_entry(io.avio_tell(), self.pts, self.remaining_size);

        let mut tmp_codec: i32 = -1;
        let mut sample_rate: i32 = 0;
        let mut channels: i32 = 1;
        let mut max_size: i64 = 0;

        while self.remaining_size == 0 {
            if max_size < 4 {
                max_size = 0;
            }
            let block_type = avio_r8(io);
            if block_type == voc_type::EOF {
                return Err(AVERROR_EOF);
            }
            self.remaining_size = i64::from(avio_rl24(io));
            if self.remaining_size == 0 {
                // Length 0 means "up to the end of the file".
                let filesize = io.avio_size();
                if filesize - io.avio_tell() > i64::from(i32::MAX) {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.remaining_size = filesize - io.avio_tell();
            }
            max_size -= 4;

            match block_type {
                voc_type::VOICE_DATA => {
                    if self.remaining_size < 2 {
                        self.remaining_size = 0;
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if par.sample_rate == 0 {
                        let rate_byte = avio_r8(io);
                        par.sample_rate = 1_000_000 / (256 - i32::from(rate_byte));
                        if sample_rate != 0 {
                            par.sample_rate = sample_rate;
                        }
                        if par.sample_rate > 0 {
                            st.time_base = AVRational::new(1, par.sample_rate);
                        }
                        par.ch_layout.nb_channels = channels;
                        par.bits_per_coded_sample = av_get_bits_per_sample(par.codec_id);
                    } else {
                        avio_r8(io);
                    }
                    tmp_codec = i32::from(avio_r8(io));
                    self.remaining_size -= 2;
                    max_size -= 2;
                    channels = 1;
                }
                voc_type::VOICE_DATA_CONT => {}
                voc_type::EXTENDED => {
                    sample_rate = i32::from(avio_rl16(io));
                    avio_r8(io); // codec, ignored by upstream
                    channels = i32::from(avio_r8(io)) + 1;
                    let den = i64::from(channels) * i64::from(65536 - sample_rate);
                    sample_rate = if den != 0 {
                        i32::try_from(256_000_000 / den).unwrap_or(0)
                    } else {
                        0
                    };
                    self.remaining_size = 0;
                    max_size -= 4;
                }
                voc_type::NEW_VOICE_DATA => {
                    if self.remaining_size < 12 {
                        self.remaining_size = 0;
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if par.sample_rate == 0 {
                        par.sample_rate = avio_rl32(io) as i32;
                        if par.sample_rate > 0 {
                            st.time_base = AVRational::new(1, par.sample_rate);
                        }
                        par.bits_per_coded_sample = i32::from(avio_r8(io));
                        channels = i32::from(avio_r8(io));
                        par.ch_layout.nb_channels = channels;
                    } else {
                        avio_skip(io, 6);
                    }
                    tmp_codec = i32::from(avio_rl16(io));
                    avio_skip(io, 4);
                    self.remaining_size -= 12;
                    max_size -= 12;
                }
                _ => {
                    // Silence / marker / text / repetition: skipped.
                    avio_skip(io, self.remaining_size);
                    max_size -= self.remaining_size;
                    self.remaining_size = 0;
                }
            }
        }

        if par.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if tmp_codec >= 0 {
            let codec = voc_codec_get_id(tmp_codec as u32);
            if par.codec_id == AV_CODEC_ID_NONE {
                par.codec_id = codec;
            } else if par.codec_id != codec {
                // Upstream logs "Ignoring mid-stream change in audio codec".
            }
            if par.codec_id == AV_CODEC_ID_NONE {
                // No audio codec configured in this port -> upstream EINVAL.
                return Err(-22);
            }
        }

        par.bit_rate = i64::from(par.sample_rate)
            * i64::from(par.ch_layout.nb_channels)
            * i64::from(par.bits_per_coded_sample);

        if max_size <= 0 {
            max_size = 2048;
        }
        let size = self.remaining_size.min(max_size);
        self.remaining_size -= size;

        let (data, pos, corrupt) = av_get_packet(io, size)?;
        let mut pkt = AVPacket::new(&data);
        pkt.dts = self.pts;
        pkt.pts = self.pts;
        pkt.pos = pos;
        pkt.stream_index = st.index;
        pkt.time_base = st.time_base;
        pkt.flags = pkt_flag::KEY;
        if corrupt {
            pkt.flags |= pkt_flag::CORRUPT;
        }
        // compute_pkt_fields fills the packet duration from the codecpar.
        pkt.duration = audio_frame_duration(par, data.len());

        let duration = audio_frame_duration(par, size.max(0) as usize);
        if duration > 0 && self.pts != AV_NOPTS_VALUE {
            self.pts += duration;
        } else {
            self.pts = AV_NOPTS_VALUE;
        }
        Ok(pkt)
    }

    /// `av_add_index_entry` analogue: entries stay sorted by timestamp;
    /// duplicate timestamps update the existing entry.
    fn add_index_entry(&mut self, pos: i64, timestamp: i64, size: i64) -> i32 {
        if timestamp == AV_NOPTS_VALUE {
            return -22; // AVERROR(EINVAL)
        }
        // C truncates `size` to int before the range check.
        let size32 = size as i32;
        if size32 < 0 || size32 > 0x3FFF_FFFF {
            return -22;
        }
        let size = i64::from(size32);
        match self.index.binary_search_by_key(&timestamp, |e| e.timestamp) {
            Ok(i) => {
                self.index[i].pos = pos;
                self.index[i].size = size;
                i as i32
            }
            Err(i) => {
                self.index.insert(
                    i,
                    VocIndexEntry {
                        pos,
                        timestamp,
                        size,
                    },
                );
                i as i32
            }
        }
    }

    /// `ff_index_search_timestamp` (all entries are keyframes, so the
    /// keyframe filter is a no-op).
    #[must_use]
    pub fn index_search_timestamp(&self, wanted: i64, backward: bool) -> i32 {
        let n = self.index.len() as i64;
        let mut a: i64 = -1;
        let mut b: i64 = n;
        if n > 0 && self.index[(n - 1) as usize].timestamp < wanted {
            a = n - 1;
        }
        while b - a > 1 {
            let m = (a + b) >> 1;
            let ts = self.index[m as usize].timestamp;
            if ts >= wanted {
                b = m;
            }
            if ts <= wanted {
                a = m;
            }
        }
        let m = if backward { a } else { b };
        if m == n { -1 } else { m as i32 }
    }

    /// Index entries accumulated so far (dev/test introspection).
    #[must_use]
    pub fn index_entries(&self) -> &[VocIndexEntry] {
        &self.index
    }
}

impl InputFormat for VocDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "voc"
    }

    fn long_name(&self) -> &'static str {
        "Creative Voice"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 20);
        let header_size = i32::from(avio_rl16(io)) - 22;
        if header_size != 4 {
            return Err(-38); // AVERROR(ENOSYS)
        }
        avio_skip(io, i64::from(header_size));
        self.remaining_size = 0;
        ctx.format_name = self.name().to_string();
        ctx.format_long_name = self.long_name().to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if ctx.streams.is_empty() {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            // avformat_find_stream_info sets start_time from the first
            // packet; the first VOC packet always has pts 0.
            st.start_time = 0;
        }
        let st = &mut ctx.streams[0];
        self.get_packet(st, io)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // `voc_read_seek`: AVSEEK_FLAG_BYTE is handled before read_seek
        // upstream, so it never reaches here (same precedent as the AU
        // port's ff_pcm_read_seek).
        if ctx.streams.is_empty() {
            return Err(-22); // AVERROR(EINVAL)
        }
        let index = self.index_search_timestamp(ts, false);
        let n = self.index.len();
        if index >= 0 && (index as usize) < n.saturating_sub(1) {
            let e = self.index[index as usize];
            io.avio_seek(e.pos, 0)?;
            self.pts = e.timestamp;
            self.remaining_size = e.size;
            Ok(())
        } else {
            if n > 0 && self.index[0].timestamp <= ts {
                // Upstream prepares the context for seek_frame_generic().
                let e = self.index[n - 1];
                self.pts = e.timestamp;
                self.remaining_size = e.size;
            }
            Err(-1)
        }
    }
}

// ---------------------------------------------------------------- muxer

/// VOC muxer state (`VocEncContext`).
#[derive(Debug, Default)]
pub struct VocMuxer {
    param_written: bool,
}

impl VocMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn w8(io: &mut dyn AvioWrite, v: u8) -> Result<(), i32> {
        io.avio_write(&[v]).map(|_| ())
    }

    fn wl16(io: &mut dyn AvioWrite, v: u16) -> Result<(), i32> {
        let mut b = [0u8; 2];
        av_wl16(&mut b, v);
        io.avio_write(&b).map(|_| ())
    }

    fn wl24(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
        let mut b = [0u8; 3];
        av_wl24(&mut b, v);
        io.avio_write(&b).map(|_| ())
    }

    fn wl32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
        let mut b = [0u8; 4];
        av_wl32(&mut b, v);
        io.avio_write(&b).map(|_| ())
    }
}

impl OutputFormat for VocMuxer {
    fn name(&self) -> &'static str {
        "voc"
    }

    fn long_name(&self) -> &'static str {
        "Creative Voice"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if ctx.streams.len() != 1 || ctx.streams[0].codecpar.codec_type != AVMEDIA_TYPE_AUDIO {
            return Err(AVERROR_PATCHWELCOME);
        }
        // init_muxer(): the tag is always taken from the muxer's tag list.
        let par = &mut ctx.streams[0].codecpar;
        par.codec_tag = voc_codec_get_tag(par.codec_id);
        if par.codec_tag == 0 && par.codec_id != AV_CODEC_ID_PCM_U8 {
            return Err(-22); // AVERROR(EINVAL)
        }
        io.avio_write(VOC_MAGIC)?;
        Self::wl16(io, VOC_HEADER_SIZE)?;
        Self::wl16(io, VOC_VERSION)?;
        let check = (!i32::from(VOC_VERSION)).wrapping_add(0x1234) as u16;
        Self::wl16(io, check)?;
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        let par = &ctx.streams[0].codecpar;
        let rate = par.sample_rate;
        let channels = par.ch_layout.nb_channels;
        let tag = par.codec_tag;
        let size = pkt.size() as u32;

        if self.param_written {
            Self::w8(io, voc_type::VOICE_DATA_CONT)?;
            Self::wl24(io, size)?;
        } else {
            if tag > 3 {
                Self::w8(io, voc_type::NEW_VOICE_DATA)?;
                Self::wl24(io, size.wrapping_add(12))?;
                Self::wl32(io, rate as u32)?;
                Self::w8(io, par.bits_per_coded_sample as u8)?;
                Self::w8(io, channels as u8)?;
                Self::wl16(io, tag as u16)?;
                Self::wl32(io, 0)?;
            } else {
                if channels > 1 {
                    if rate <= 0 || channels <= 0 {
                        return Err(-22); // upstream would divide by zero
                    }
                    let rate_ch = i64::from(rate) * i64::from(channels);
                    let divisor = (256_000_000 + rate_ch / 2) / rate_ch;
                    Self::w8(io, voc_type::EXTENDED)?;
                    Self::wl24(io, 4)?;
                    Self::wl16(io, (65536i64 - divisor) as u16)?;
                    Self::w8(io, tag as u8)?;
                    Self::w8(io, (channels - 1) as u8)?;
                }
                if rate <= 0 {
                    return Err(-22); // upstream would divide by zero
                }
                let divisor = (1_000_000 + i64::from(rate) / 2) / i64::from(rate);
                Self::w8(io, voc_type::VOICE_DATA)?;
                Self::wl24(io, size.wrapping_add(2))?;
                Self::w8(io, (256i64 - divisor) as u8)?;
                Self::w8(io, tag as u8)?;
            }
            self.param_written = true;
        }
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        io.avio_write(&[voc_type::EOF])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF};

    fn header_bytes() -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(VOC_MAGIC);
        v.extend_from_slice(&VOC_HEADER_SIZE.to_le_bytes());
        v.extend_from_slice(&VOC_VERSION.to_le_bytes());
        v.extend_from_slice(&0x111Fu16.to_le_bytes());
        v
    }

    #[test]
    fn probe_scores() {
        let h = header_bytes();
        assert_eq!(VocDemuxer::probe_bytes(&h), AVPROBE_SCORE_MAX);
        // Wrong check word -> 10 (still positive, like upstream).
        let mut bad = h.clone();
        bad[24] ^= 0xFF;
        assert_eq!(VocDemuxer::probe_bytes(&bad), 10);
        // Wrong magic -> 0.
        let mut nomagic = h.clone();
        nomagic[0] = b'X';
        assert_eq!(VocDemuxer::probe_bytes(&nomagic), 0);
        // Zero padding for short probe buffers, like AVProbeData.
        assert_eq!(VocDemuxer::probe_bytes(&h[..20]), 10);
        assert_eq!(VocDemuxer::probe_bytes(b""), 0);
    }

    #[test]
    fn codec_tags_roundtrip() {
        assert_eq!(voc_codec_get_id(0x00), AV_CODEC_ID_PCM_U8);
        assert_eq!(voc_codec_get_id(0x04), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(voc_codec_get_id(0x0200), AV_CODEC_ID_ADPCM_CT);
        assert_eq!(voc_codec_get_id(0x05), AV_CODEC_ID_NONE);
        assert_eq!(voc_codec_get_tag(AV_CODEC_ID_PCM_ALAW), 0x06);
        assert_eq!(voc_codec_get_tag(AV_CODEC_ID_ADPCM_SBPRO_2), 0x03);
        assert_eq!(voc_codec_get_tag(AV_CODEC_ID_PCM_S8), 0);
    }

    #[test]
    fn header_size_check() {
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&header_bytes());
        d.read_header(&mut ctx, &mut io).unwrap();
        assert!(ctx.streams.is_empty());
        assert_eq!(AvioRead::avio_tell(&mut io), 26);

        let mut bad = header_bytes();
        bad[20..22].copy_from_slice(&24u16.to_le_bytes());
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&bad);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), -38);
    }

    #[test]
    fn block1_packet_and_eof() {
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA, 6, 0, 0, 131, 0]);
        f.extend_from_slice(&[1, 2, 3, 4]);
        f.push(voc_type::EOF);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[1, 2, 3, 4]);
        assert_eq!(p.pts, 0);
        assert_eq!(p.duration, 4);
        assert_eq!(p.pos, 32);
        assert_eq!(p.flags & pkt_flag::KEY, pkt_flag::KEY);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_U8);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        // Block-1 path calls av_get_bits_per_sample(AV_CODEC_ID_NONE) -> 0.
        assert_eq!(st.codecpar.bits_per_coded_sample, 0);
        assert_eq!(st.codecpar.bit_rate, 0);
        assert_eq!(st.time_base, AVRational::new(1, 8000));
        assert_eq!(st.start_time, 0);
        assert_eq!(st.duration, AV_NOPTS_VALUE);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
        // The EOF attempt still added an index entry (upstream does).
        assert_eq!(d.index_entries().len(), 2);
        assert_eq!(d.index_entries()[1].timestamp, 4);
    }

    #[test]
    fn adpcm_sets_nopts_after_first_packet() {
        let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_SBPRO_4);
        assert_eq!(audio_frame_duration(&par, 2048), 0);
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA, 6, 0, 0, 131, 1]);
        f.extend_from_slice(&[0u8; 9]);
        f.push(voc_type::EOF);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 0);
        assert_eq!(p.duration, 0);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_ADPCM_SBPRO_4);
        // pts becomes AV_NOPTS_VALUE; the next index insertion is rejected,
        // but the packet itself has pts NOPTS.
        // (9 bytes fit in one block; force a second packet via a continuation.)
        let mut f2 = header_bytes();
        f2.extend_from_slice(&[voc_type::VOICE_DATA, 2, 8, 0, 131, 1]);
        f2.extend_from_slice(&[0u8; 2048]);
        f2.extend_from_slice(&[voc_type::VOICE_DATA_CONT, 4, 0, 0]);
        f2.extend_from_slice(&[0u8; 4]);
        f2.push(voc_type::EOF);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f2);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p1 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.pts, 0);
        assert_eq!(p1.data().len(), 2048);
        let p2 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p2.pts, AV_NOPTS_VALUE);
        assert_eq!(p2.data().len(), 4);
    }

    #[test]
    fn invalid_block_lengths() {
        // Block 1 declaring less than its 2-byte rate/codec header.
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA, 1, 0, 0, 131]);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // Block 9 declaring less than its 12-byte header.
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::NEW_VOICE_DATA, 4, 0, 0, 1, 2, 3, 4]);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // A continuation block before any sound data leaves sample_rate 0.
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA_CONT, 4, 0, 0, 1, 2, 3, 4]);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // Unknown codec tag -> AVERROR(EINVAL) (no codec configured).
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA, 6, 0, 0, 131, 5]);
        f.extend_from_slice(&[0u8; 4]);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), -22);
    }

    #[test]
    fn mid_stream_codec_change_is_ignored() {
        let mut f = header_bytes();
        f.extend_from_slice(&[voc_type::VOICE_DATA, 6, 0, 0, 131, 4]); // pcm_s16le
        f.extend_from_slice(&[0u8; 4]);
        f.extend_from_slice(&[voc_type::VOICE_DATA, 6, 0, 0, 131, 0]); // pcm_u8
        f.extend_from_slice(&[0u8; 4]);
        f.push(voc_type::EOF);
        let mut d = VocDemuxer::new();
        let mut ctx = AVFormatContext::new("t.voc");
        let mut io = MemoryIo::from_slice(&f);
        d.read_header(&mut ctx, &mut io).unwrap();
        d.read_packet(&mut ctx, &mut io).unwrap();
        d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
    }

    #[test]
    fn mux_header_and_blocks() {
        let mut mux = VocMuxer::new();
        let mut ctx = AVFormatContext::new("o.voc");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout.nb_channels = 1;
            st.codecpar.bits_per_coded_sample = 16;
        }
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&[0u8; 4]))
            .unwrap();
        mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&[1u8; 2]))
            .unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let b = io.into_bytes();
        assert_eq!(&b[..20], VOC_MAGIC);
        assert_eq!(u16::from_le_bytes([b[20], b[21]]), 26);
        assert_eq!(&b[26..30], &[voc_type::NEW_VOICE_DATA, 16, 0, 0]);
        assert_eq!(u32::from_le_bytes([b[30], b[31], b[32], b[33]]), 8000);
        assert_eq!(b[34], 16); // bits
        assert_eq!(b[35], 1); // channels
        assert_eq!(u16::from_le_bytes([b[36], b[37]]), 4); // tag s16le
        assert_eq!(&b[38..42], &[0, 0, 0, 0]);
        assert_eq!(&b[42..46], &[0u8; 4]);
        assert_eq!(&b[46..50], &[voc_type::VOICE_DATA_CONT, 2, 0, 0]);
        assert_eq!(&b[50..52], &[1, 1]);
        assert_eq!(b[52], voc_type::EOF);
    }

    #[test]
    fn mux_rejects_unlisted_codec() {
        let mut mux = VocMuxer::new();
        let mut ctx = AVFormatContext::new("o.voc");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S8);
        }
        let mut io = MemoryIo::new_writable();
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
    }

    #[test]
    fn mux_u8_stereo_extended_block() {
        let mut mux = VocMuxer::new();
        let mut ctx = AVFormatContext::new("o.voc");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_U8);
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout.nb_channels = 2;
        }
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        mux.write_packet(&mut ctx, &mut io, &AVPacket::new(&[0u8; 8]))
            .unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let b = io.into_bytes();
        // Block 8: rate word 0xC180 for 8000 Hz stereo.
        assert_eq!(&b[26..30], &[voc_type::EXTENDED, 4, 0, 0]);
        assert_eq!(u16::from_le_bytes([b[30], b[31]]), 0xC180);
        assert_eq!(&b[32..36], &[0, 1, voc_type::VOICE_DATA, 10]);
        assert_eq!(&b[38..40], &[131, 0]);
    }
}
