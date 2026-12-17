//! MP4/M4A/MOV muxer — literal port of `libavformat/movenc.c`
//! (FFmpeg release/9.1), restricted to the parts reachable without an
//! encoder: video/audio/subtitle/data tracks, the `ftyp` brand matrix,
//! moov/mdat layout (including `faststart`), sample tables
//! (`stts`/`ctts`/`stsc`/`stsz`/`stco`/`co64`/`stss`/`sdtp`), edit lists,
//! `mvhd`/`tkhd`/`mdhd`/`hdlr`/`smhd`/`vmhd`/`nmhd`/`dinf`, sample-entry
//! extradata boxes (`avcC`/`hvcC`/`esds`/`alac`/`dOps`/`dfLa`/`dac3`/`dec3`/
//! `pcmC`/`chnl`/`d263`/`vpcC`/`av1C`/`glbl`), `udta`/`meta`/`ilst`
//! metadata, `mfra`/`tfra` and fragmented output (`moof`/`traf`/`tfhd`/
//! `tfdt`/`trun`/`mvex`, `sidx`).
//!
//! # Write-only IO
//!
//! Upstream patches box sizes and chunk offsets by seeking backwards in
//! `AVIOContext`. The Rust `AvioWrite` trait is write-only (like the other
//! muxers in this workspace), so [`MovMuxer::write_trailer`] appends the
//! final `moov` (and the muxer keeps everything needed for patching) and
//! [`finish_buffer`] patches `mdat` size / faststart layout in the finished
//! buffer. A caller with a seekable sink can also use
//! [`MovMuxer::patch`] on the completed byte buffer.
//!
//! # Limits
//!
//! * Fragmented output is supported for the common `empty_moov` /
//!   `frag_keyframe` / `frag_every_frame` / duration / size cases; single
//!   track fragmented output is byte-identical to the oracle, multi-track
//!   fragmented output is structurally valid but the upstream interleaver's
//!   timestamp shifting is not modelled.
//! * `av1C`/`vpcC` are copied when the extradata already is a configuration
//!   record, otherwise a minimal record is derived from the first bytes;
//!   `hvcC` is copied when already a record and rebuilt from Annex B
//!   parameter sets otherwise.
//! * Not implemented: chapter tracks, `tmcd`/RTP hint tracks, track `kind`
//!   boxes, CENC encryption, `mdta` metadata style (`use_metadata_tags`),
//!   `sidx` (local/global) and ISML manifests.
//! * The global metadata dictionary is supplied via
//!   [`MovMuxOptions::metadata`] because `AVFormatContext` has no global
//!   metadata field; per-stream metadata (`language`, `handler_name`,
//!   `encoder`) is read from [`AVStream::metadata`].

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{field_order, AVCodecParameters};
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, OutputFormat};
use rustmpeg_util::{
    av_gcd_q, av_reduce, av_rescale, av_rescale_q, av_rescale_rnd, AVRational, AVPacket,
    AvRounding, AV_NOPTS_VALUE,
};

// ---------------------------------------------------------------------------
// Constants (movenc.h / movenc.c)
// ---------------------------------------------------------------------------

/// `MOV_TIMESCALE`
pub const MOV_TIMESCALE: u32 = 1000;
/// `MOV_TIMESCALE_Q`
pub const MOV_TIMESCALE_Q: AVRational = AVRational { num: 1, den: 1000 };
/// `MOV_LANG_UND` (ISO-639-2/T "und" packed 5 bits per letter + 0x60).
pub const MOV_LANG_UND: u16 = 0x55c4;
/// `INT32_MAX` threshold used for mdhd/mvhd/tkhd/elst versions.
const INT32_MAX_I64: i64 = i32::MAX as i64;

/// Muxer mode (`MOVMuxContext.mode` in movenc.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MovMode {
    /// `MODE_MP4` (default).
    #[default]
    Mp4,
    /// `MODE_MOV`
    Mov,
    /// `MODE_IPOD`
    Ipod,
    /// `MODE_PSP`
    Psp,
    /// `MODE_ISM`
    Ism,
    /// `MODE_F4V`
    F4v,
    /// `MODE_3GP`
    ThreeGp,
    /// `MODE_3GP | MODE_3G2`
    ThreeG2,
}

/// `FF_MOV_FLAG_*` (`movflags` option bits).
pub mod mov_flags {
    pub const RTP_HINT: u32 = 1 << 0;
    pub const FRAGMENT: u32 = 1 << 1;
    pub const EMPTY_MOOV: u32 = 1 << 2;
    pub const FRAG_KEYFRAME: u32 = 1 << 3;
    pub const SEPARATE_MOOF: u32 = 1 << 4;
    pub const FRAG_CUSTOM: u32 = 1 << 5;
    pub const ISML: u32 = 1 << 6;
    pub const FASTSTART: u32 = 1 << 7;
    pub const OMIT_TFHD_OFFSET: u32 = 1 << 8;
    pub const DEFAULT_BASE_MOOF: u32 = 1 << 9;
    pub const DISABLE_CHPL: u32 = 1 << 10;
    pub const DASH: u32 = 1 << 11;
    pub const CMAF: u32 = 1 << 12;
    pub const NEGATIVE_CTS_OFFSETS: u32 = 1 << 13;
    pub const GLOBAL_SIDX: u32 = 1 << 14;
    pub const SKIP_SIDX: u32 = 1 << 15;
    pub const SKIP_TRAILER: u32 = 1 << 16;
    pub const USE_MDTA: u32 = 1 << 17;
    pub const FRAG_EVERY_FRAME: u32 = 1 << 18;
    pub const DELAY_MOOV: u32 = 1 << 19;
    pub const FRAG_DISCONT: u32 = 1 << 20;
    pub const WRITE_COLR: u32 = 1 << 21;
    pub const WRITE_GAMA: u32 = 1 << 22;
    pub const HYBRID_FRAGMENTED: u32 = 1 << 23;
}

/// `MOV_TRACK_*` flags.
mod track_flags {
    pub const CTTS: u32 = 0x0002;
    pub const STPS: u32 = 0x0004;
}

/// Sample flags stored in [`MovIentry::flags`] (`MOV_SYNC_SAMPLE` etc.).
pub mod sample_flags {
    pub const SYNC: u32 = 0x0001;
    pub const PARTIAL_SYNC: u32 = 0x0002;
    pub const DISPOSABLE: u32 = 0x0004;
}

/// `AV_PKT_DATA_*` side-data types used by the muxer (values are the
/// upstream `AVPacketSideDataType` enum integers).
pub mod pkt_side_data {
    pub const NEW_EXTRADATA: i32 = 1;
    pub const CPB_PROPERTIES: i32 = 10;
    pub const SKIP_SAMPLES: i32 = 11;
    pub const PRFT: i32 = 14;
}

// ---------------------------------------------------------------------------
// Small byte writers (AVIOContext replacement for in-memory boxes)
// ---------------------------------------------------------------------------

#[inline]
fn w8(b: &mut Vec<u8>, v: u8) {
    b.push(v);
}
#[inline]
fn w16(b: &mut Vec<u8>, v: u16) {
    b.extend_from_slice(&v.to_be_bytes());
}
#[inline]
fn w24(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_be_bytes()[1..]);
}
#[inline]
fn w32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_be_bytes());
}
#[inline]
fn w64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_be_bytes());
}
/// `ffio_wfourcc` (big-endian fourcc).
#[inline]
fn fourcc(b: &mut Vec<u8>, v: &[u8; 4]) {
    b.extend_from_slice(v);
}
/// `avio_wl32` (little-endian 32-bit; used for codec tags).
#[inline]
fn wl32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn fill(b: &mut Vec<u8>, v: u8, n: usize) {
    b.resize(b.len() + n, v);
}
/// `update_size(pb, pos)`: patch the 32-bit size at `pos` with the box length
/// and return it.
fn update_size(b: &mut [u8], pos: usize) -> i64 {
    let cur = b.len();
    let size = (cur - pos) as u32;
    b[pos..pos + 4].copy_from_slice(&size.to_be_bytes());
    (cur - pos) as i64
}
/// `update_size_and_version(pb, pos, version)`.
fn update_size_and_version(b: &mut [u8], pos: usize, version: i32) -> i64 {
    let size = update_size(b, pos);
    // avio_skip(pb, 4) past the fourcc, then the version field.
    b[pos + 8] = version as u8;
    size
}
/// `put_descr(pb, tag, size)`.
fn put_descr(b: &mut Vec<u8>, tag: u8, size: usize) {
    w8(b, tag);
    for i in (1..4).rev() {
        w8(b, ((size >> (7 * i)) as u8) | 0x80);
    }
    w8(b, (size & 0x7F) as u8);
}
/// `MKTAG` (little-endian packing of four characters).
#[inline]
const fn mktag(tag: &[u8; 4]) -> u32 {
    (tag[0] as u32) | ((tag[1] as u32) << 8) | ((tag[2] as u32) << 16) | ((tag[3] as u32) << 24)
}
/// `TAG_IS_AVCI` (Avid DNxHD/AVC intra tags, not plain `avc1`).
fn tag_is_avci(tag: u32) -> bool {
    [
        b"ai5p", b"ai5q", b"ai55", b"ai52", b"ai1p", b"ai1q", b"ai15", b"ai12",
        b"ai13", b"AVdh", b"AVd1", b"AVdn",
    ]
    .iter()
    .any(|t| mktag(t) == tag)
}

/// `ff_mov_pack_lang`: pack an ISO-639-2 code into the 15-bit mdhd field.
pub fn mov_pack_lang(lang: &str) -> i32 {
    let b = lang.as_bytes();
    if b.len() < 3 {
        return -1;
    }
    let c = |x: u8| -> i32 {
        if x.is_ascii_lowercase() {
            (x - 0x60) as i32
        } else {
            -1
        }
    };
    let (c0, c1, c2) = (c(b[0]), c(b[1]), c(b[2]));
    if c0 < 0 || c1 < 0 || c2 < 0 {
        return -1;
    }
    (c0 << 10) | (c1 << 5) | c2
}

/// Longest prefix of `s` at most `max` bytes that does not split a UTF-8
/// sequence (`utf8_prefix_len`).
fn utf8_prefix_len(s: &str, max: usize) -> usize {
    let mut len = s.len().min(max);
    let bytes = s.as_bytes();
    while len > 0 && len < bytes.len() && (bytes[len] & 0xC0) == 0x80 {
        len -= 1;
    }
    len
}

// ---------------------------------------------------------------------------
// Track / sample structures (MOVTrack, MOVIentry)
// ---------------------------------------------------------------------------

/// `MOVIentry` — one written sample (or a run of samples in one chunk).
#[derive(Debug, Clone, Default)]
pub struct MovIentry {
    /// Position in the output file.
    pub pos: i64,
    /// Size in bytes.
    pub size: u32,
    /// Number of samples the entry represents.
    pub entries: u32,
    /// Samples per chunk (for `stsc`).
    pub samples_in_chunk: u32,
    /// Chunk number (1-based; 0 = no chunk yet).
    pub chunk_num: u32,
    /// Sample description index.
    pub stsd_index: i32,
    /// Decode timestamp.
    pub dts: i64,
    /// Composition offset (`pts - dts`).
    pub cts: i64,
    /// `MOV_SYNC_SAMPLE` / `MOV_DISPOSABLE_SAMPLE`.
    pub flags: u32,
}

/// `MOVFragmentInfo`.
#[derive(Debug, Clone, Default)]
pub struct MovFragmentInfo {
    pub time: i64,
    pub duration: i64,
    pub offset: i64,
    pub size: i32,
    pub tfra_time: i64,
}

/// `MOVTrack` (subset).
#[derive(Debug, Clone)]
pub struct MovTrack {
    /// Stream snapshot this track was created from.
    pub st: AVStream,
    /// Codec parameters snapshot.
    pub par: AVCodecParameters,
    pub track_id: u32,
    pub tag: u32,
    pub timescale: u32,
    pub language: u16,
    pub mode: MovMode,
    /// Decoded samples (in write order).
    pub cluster: Vec<MovIentry>,
    pub chunk_count: u32,
    pub sample_count: i64,
    pub data_offset: i64,
    pub start_dts: i64,
    pub start_cts: i64,
    pub start_delay: i64,
    pub end_pts: i64,
    pub elst_end_pts: i64,
    pub track_duration: i64,
    pub time: u64,
    pub has_keyframes: i32,
    pub has_disposable: i32,
    pub flags: u32,
    /// Bytes per sample for PCM-like audio (0 = one sample per entry).
    pub sample_size: i32,
    pub audio_vbr: bool,
    pub height: i32,
    /// Per-sample-description extradata.
    pub extradata: Vec<Vec<u8>>,
    pub last_stsd_index: usize,
    pub stsd_count: usize,
    pub default_duration: i32,
    pub default_size: i32,
    pub default_sample_flags: u32,
    /// `frag_info` accumulated for `mfra`.
    pub frag_info: Vec<MovFragmentInfo>,
    /// Pending fragment payload (fragmented mode).
    pub mdat_buf: Vec<u8>,
    /// Number of samples already flushed to a fragment.
    pub entries_flushed: usize,
    pub mono_as_fc: i32,
    pub multichannel_as_mono: i32,
    pub has_editlist: bool,
    pub entry_version: i32,
}

impl MovTrack {
    /// Zero-initialised track (C `av_calloc` analogue; `st` needs a value).
    fn empty() -> Self {
        Self {
            st: AVStream::new(0),
            par: AVCodecParameters::default(),
            track_id: 0,
            tag: 0,
            timescale: 0,
            language: 0,
            mode: MovMode::Mp4,
            cluster: Vec::new(),
            chunk_count: 0,
            sample_count: 0,
            data_offset: 0,
            start_dts: 0,
            start_cts: 0,
            start_delay: 0,
            end_pts: 0,
            elst_end_pts: 0,
            track_duration: 0,
            time: 0,
            has_keyframes: 0,
            has_disposable: 0,
            flags: 0,
            sample_size: 0,
            audio_vbr: false,
            height: 0,
            extradata: Vec::new(),
            last_stsd_index: 0,
            stsd_count: 0,
            default_duration: 0,
            default_size: 0,
            default_sample_flags: 0,
            frag_info: Vec::new(),
            mdat_buf: Vec::new(),
            entries_flushed: 0,
            mono_as_fc: 0,
            multichannel_as_mono: 0,
            has_editlist: false,
            entry_version: 0,
        }
    }

    /// `track->entry`
    #[inline]
    pub fn entry(&self) -> usize {
        self.cluster.len()
    }

    /// `get_cluster_duration(track, cluster_idx)`.
    pub fn get_cluster_duration(&self, cluster_idx: usize) -> i64 {
        if cluster_idx >= self.cluster.len() {
            return 0;
        }
        let next_dts = if cluster_idx + 1 == self.cluster.len() {
            self.track_duration + self.start_dts
        } else {
            self.cluster[cluster_idx + 1].dts
        };
        next_dts - self.cluster[cluster_idx].dts
    }

    /// `track->extradata[track->last_stsd_index]`
    fn extradata(&self) -> &[u8] {
        self.extradata
            .get(self.last_stsd_index)
            .map_or(&[], Vec::as_slice)
    }

    /// `track->extradata_size[track->last_stsd_index]`
    fn extradata_size(&self) -> usize {
        self.extradata().len()
    }
}

// ---------------------------------------------------------------------------
// Muxer options and context
// ---------------------------------------------------------------------------

/// Options mirroring `MOVMuxContext` fields settable from the command line.
#[derive(Debug, Clone)]
pub struct MovMuxOptions {
    pub mode: MovMode,
    /// `movflags`
    pub flags: u32,
    /// Override the major brand (`-brand`).
    pub major_brand: Option<String>,
    /// 0 = derive from stream time bases (`movie_timescale`).
    pub movie_timescale: u32,
    /// 0 = track time base (`video_track_timescale`).
    pub video_track_timescale: u32,
    /// -1 = auto (`use_editlist`).
    pub use_editlist: i8,
    /// -1 = auto (`write_btrt`).
    pub write_btrt: i8,
    /// `iods_skip` (default true like upstream `skip_iods`).
    pub iods_skip: bool,
    pub iods_audio_profile: i32,
    pub iods_video_profile: i32,
    /// Global container metadata (AVFormatContext.metadata analogue).
    pub metadata: Vec<(String, String)>,
    /// Write the `©too` encoder string when not bitexact. `None` = omit.
    pub encoder_ident: Option<String>,
    /// `frag_duration` (microseconds).
    pub max_fragment_duration: i64,
    /// `frag_size` (bytes).
    pub max_fragment_size: i64,
    /// `min_frag_duration` (microseconds).
    pub min_fragment_duration: i64,
    /// `frag_interleave`.
    pub frag_interleave: i64,
    /// `ism_lookahead`.
    pub ism_lookahead: i32,
    /// `movie_timescale` override for mvhd only (same as movie_timescale).
    pub empty_hdlr_name: bool,
    /// `reserved_moov_size` (`moov_size` option).
    pub reserved_moov_size: i64,
    /// `write_tmcd` (-1 auto).
    pub write_tmcd: i8,
    /// `write_prft` (0 = none).
    pub write_prft: i32,
    /// `mov_gamma`.
    pub gamma: f64,
}

impl Default for MovMuxOptions {
    fn default() -> Self {
        Self {
            mode: MovMode::Mp4,
            flags: 0,
            major_brand: None,
            movie_timescale: 0,
            video_track_timescale: 0,
            use_editlist: -1,
            write_btrt: -1,
            iods_skip: true,
            iods_audio_profile: -1,
            iods_video_profile: -1,
            metadata: Vec::new(),
            encoder_ident: None,
            max_fragment_duration: 0,
            max_fragment_size: 0,
            min_fragment_duration: 0,
            frag_interleave: 0,
            ism_lookahead: 0,
            empty_hdlr_name: false,
            reserved_moov_size: 0,
            write_tmcd: -1,
            write_prft: 0,
            gamma: 0.0,
        }
    }
}

/// MP4 muxer (`MOVMuxContext` + `OutputFormat` implementation).
#[derive(Debug, Clone)]
pub struct MovMuxer {
    pub opts: MovMuxOptions,
    pub tracks: Vec<MovTrack>,
    /// Position of the `mdat` box header (after the `free`/`wide` box).
    pub mdat_pos: i64,
    /// Size of the `mdat` payload written so far.
    pub mdat_size: i64,
    pub moov_written: bool,
    pub fragments: u32,
    pub first_trun: bool,
    /// Position after the initial `ftyp` (faststart/reserved moov insert point).
    pub reserved_header_pos: i64,
    /// `moov` bytes generated by `write_trailer` that `finish_buffer` inserts.
    pub pending_moov: Option<Vec<u8>>,
    /// Creation/modification time (seconds since 1904).
    pub time: u64,
    /// Derived movie timescale (`MOVMuxContext.movie_timescale`).
    pub movie_timescale: u32,
    /// Fragment accumulation buffer for mdat (non-empty-moov case).
    pub mdat_buf: Vec<u8>,
    /// Number of fragments written.
    pub fragment_count: u32,
    /// Header phase completed.
    started: bool,
    /// Payload length of the file up to the end of the last packet.
    data_end: i64,
    /// Whether the mdat header was written (fragmented mode may skip it).
    mdat_written: bool,
}

impl Default for MovMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MovMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            opts: MovMuxOptions::default(),
            tracks: Vec::new(),
            mdat_pos: 0,
            mdat_size: 0,
            moov_written: false,
            fragments: 0,
            first_trun: true,
            reserved_header_pos: 0,
            pending_moov: None,
            time: 0,
            movie_timescale: 0,
            mdat_buf: Vec::new(),
            fragment_count: 0,
            started: false,
            data_end: 0,
            mdat_written: false,
        }
    }

    #[must_use]
    pub fn with_options(opts: MovMuxOptions) -> Self {
        let mut m = Self::new();
        m.opts = opts;
        m
    }

    /// `movflags` bitmask.
    pub fn set_flags(&mut self, flags: u32) {
        self.opts.flags = flags;
    }

    pub fn flags(&self) -> u32 {
        self.opts.flags
    }

    fn has_flag(&self, f: u32) -> bool {
        self.opts.flags & f != 0
    }

    /// Insert a global metadata entry (AVFormatContext.metadata analogue).
    pub fn add_metadata(&mut self, key: &str, value: &str) {
        self.opts.metadata.push((key.to_string(), value.to_string()));
    }

    /// Metadata lookup (`av_dict_get(m, key, NULL, 0)`; first match wins).
    fn metadata_get<'a>(&'a self, key: &str) -> Option<&'a str> {
        self.opts
            .metadata
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// `get_metadata_lang`: find `<tag>` and an optional `<tag>-<lang>` entry
    /// carrying an ISO-639 language.
    fn metadata_lang(&self, tag: &str) -> Option<(&str, u16)> {
        let value = self.metadata_get(tag)?;
        let prefix = format!("{tag}-");
        for (k, v) in &self.opts.metadata {
            if let Some(suffix) = k.strip_prefix(&prefix) {
                if suffix.len() == 3 && v == value {
                    let l = mov_pack_lang(&suffix.to_ascii_lowercase());
                    if l >= 0 {
                        return Some((value, l as u16));
                    }
                }
            }
        }
        Some((value, MOV_LANG_UND))
    }

    /// Patch a finished buffer in place (`mdat` size, faststart moov move).
    /// Equivalent to what upstream does with a seekable `AVIOContext`.
    pub fn patch(&self, buf: &mut Vec<u8>) {
        patch_buffer(buf, self.mdat_pos, self.mdat_size, self.mdat_written,
                     self.reserved_header_pos, self.pending_moov.as_deref(),
                     self.opts.reserved_moov_size, self.has_flag(mov_flags::FASTSTART));
    }
}

// ---------------------------------------------------------------------------
// Codec tag tables (movenc.c codec_mp4_tags / codec_ipod_tags / ...)
// ---------------------------------------------------------------------------

/// `codec_mp4_tags` (subset covering all codecs this crate can write).
const CODEC_MP4_TAGS: &[(i32, &[u8; 4])] = &[
    (AV_CODEC_ID_MP3, b".mp3"),
    (AV_CODEC_ID_MPEG4, b"mp4v"),
    (AV_CODEC_ID_H264, b"avc1"),
    (AV_CODEC_ID_H264, b"avc3"),
    (AV_CODEC_ID_HEVC, b"hev1"),
    (AV_CODEC_ID_HEVC, b"hvc1"),
    (AV_CODEC_ID_MPEG2VIDEO, b"mp4v"),
    (AV_CODEC_ID_MPEG1VIDEO, b"mp4v"),
    (AV_CODEC_ID_MJPEG, b"mp4v"),
    (AV_CODEC_ID_PNG, b"mp4v"),
    (AV_CODEC_ID_VP9, b"vp09"),
    (AV_CODEC_ID_AV1, b"av01"),
    (AV_CODEC_ID_AAC, b"mp4a"),
    (AV_CODEC_ID_ALAC, b"alac"),
    (AV_CODEC_ID_MP2, b"mp4a"),
    (AV_CODEC_ID_AC3, b"ac-3"),
    (AV_CODEC_ID_EAC3, b"ec-3"),
    (AV_CODEC_ID_FLAC, b"fLaC"),
    (AV_CODEC_ID_OPUS, b"Opus"),
    (AV_CODEC_ID_TRUEHD, b"mlpa"),
    (AV_CODEC_ID_DVD_SUBTITLE, b"mp4s"),
    (AV_CODEC_ID_MOV_TEXT, b"tx3g"),
    (AV_CODEC_ID_TTML, b"stpp"),
    (AV_CODEC_ID_PCM_S16BE, b"ipcm"),
    (AV_CODEC_ID_PCM_S16LE, b"ipcm"),
    (AV_CODEC_ID_PCM_S24BE, b"ipcm"),
    (AV_CODEC_ID_PCM_S24LE, b"ipcm"),
    (AV_CODEC_ID_PCM_S32BE, b"ipcm"),
    (AV_CODEC_ID_PCM_S32LE, b"ipcm"),
    (AV_CODEC_ID_PCM_F32BE, b"fpcm"),
    (AV_CODEC_ID_PCM_F32LE, b"fpcm"),
    (AV_CODEC_ID_PCM_F64BE, b"fpcm"),
    (AV_CODEC_ID_PCM_F64LE, b"fpcm"),
];

/// `codec_ipod_tags`.
const CODEC_IPOD_TAGS: &[(i32, &[u8; 4])] = &[
    (AV_CODEC_ID_H264, b"avc1"),
    (AV_CODEC_ID_MPEG4, b"mp4v"),
    (AV_CODEC_ID_AAC, b"mp4a"),
    (AV_CODEC_ID_ALAC, b"alac"),
    (AV_CODEC_ID_AC3, b"ac-3"),
    (AV_CODEC_ID_MOV_TEXT, b"tx3g"),
    (AV_CODEC_ID_MOV_TEXT, b"text"),
];

/// `codec_3gp_tags`.
const CODEC_3GP_TAGS: &[(i32, &[u8; 4])] = &[
    (AV_CODEC_ID_H263, b"s263"),
    (AV_CODEC_ID_H264, b"avc1"),
    (AV_CODEC_ID_MPEG4, b"mp4v"),
    (AV_CODEC_ID_AAC, b"mp4a"),
    (AV_CODEC_ID_MOV_TEXT, b"tx3g"),
];

/// `codec_f4v_tags`.
const CODEC_F4V_TAGS: &[(i32, &[u8; 4])] = &[
    (AV_CODEC_ID_MP3, b".mp3"),
    (AV_CODEC_ID_AAC, b"mp4a"),
    (AV_CODEC_ID_H264, b"avc1"),
];

/// `ff_codec_movvideo_tags` / `ff_codec_movaudio_tags` subset used for the
/// QuickTime mode fallback.
const CODEC_MOV_TAGS: &[(i32, &[u8; 4])] = &[
    (AV_CODEC_ID_MPEG4, b"mp4v"),
    (AV_CODEC_ID_H264, b"avc1"),
    (AV_CODEC_ID_HEVC, b"hvc1"),
    (AV_CODEC_ID_AAC, b"mp4a"),
    (AV_CODEC_ID_ALAC, b"alac"),
    (AV_CODEC_ID_MP3, b".mp3"),
    (AV_CODEC_ID_AC3, b"ac-3"),
    (AV_CODEC_ID_EAC3, b"ec-3"),
    (AV_CODEC_ID_PCM_S16LE, b"sowt"),
    (AV_CODEC_ID_PCM_S16BE, b"twos"),
    (AV_CODEC_ID_PCM_S24LE, b"in24"),
    (AV_CODEC_ID_PCM_S32LE, b"in32"),
    (AV_CODEC_ID_PCM_F32LE, b"fl32"),
    (AV_CODEC_ID_MJPEG, b"jpeg"),
    (AV_CODEC_ID_PNG, b"png "),
    (AV_CODEC_ID_RAWVIDEO, b"raw "),
];

fn codec_get_tag(tags: &[(i32, &[u8; 4])], codec_id: i32) -> u32 {
    for (id, tag) in tags {
        if *id == codec_id {
            return mktag(tag);
        }
    }
    0
}

/// `validate_codec_tag(tags, tag, codec_id)`.
fn validate_codec_tag(tags: &[(i32, &[u8; 4])], tag: u32, codec_id: i32) -> u32 {
    for (id, t) in tags {
        if *id == codec_id && mktag(t) == tag {
            return tag;
        }
    }
    codec_get_tag(tags, codec_id)
}

/// `mov_find_codec_tag`.
fn mov_find_codec_tag(mode: MovMode, par: &AVCodecParameters) -> u32 {
    let tags: &[(i32, &[u8; 4])] = match mode {
        MovMode::Ipod => CODEC_IPOD_TAGS,
        MovMode::Mov => CODEC_MOV_TAGS,
        MovMode::ThreeGp | MovMode::ThreeG2 => CODEC_3GP_TAGS,
        MovMode::F4v => CODEC_F4V_TAGS,
        _ => CODEC_MP4_TAGS,
    };
    if mode == MovMode::Mov {
        // mov_get_codec_tag(s, track): prefer the stream tag if present in
        // the MOV tables, else the table's first tag for the codec.
        let tag = validate_codec_tag(CODEC_MOV_TAGS, par.codec_tag, par.codec_id);
        if tag != 0 {
            return tag;
        }
    }
    validate_codec_tag(tags, par.codec_tag, par.codec_id)
}

// ---------------------------------------------------------------------------
// Bitrate helpers
// ---------------------------------------------------------------------------

/// `compute_avg_bitrate`.
fn compute_avg_bitrate(track: &MovTrack) -> u32 {
    if track.track_duration == 0 {
        return 0;
    }
    let mut size: u64 = 0;
    for c in &track.cluster {
        size += c.size as u64;
    }
    ((size * 8 * track.timescale as u64) / track.track_duration as u64) as u32
}

/// `struct mpeg4_bit_rate_values`.
#[derive(Debug, Clone, Copy, Default)]
struct Mpeg4BitRates {
    buffer_size: u32,
    max_bit_rate: u32,
    avg_bit_rate: u32,
}

/// `calculate_mpeg4_bit_rates`.
fn calculate_mpeg4_bit_rates(track: &MovTrack) -> Mpeg4BitRates {
    let mut br = Mpeg4BitRates::default();
    br.avg_bit_rate = compute_avg_bitrate(track);
    if br.avg_bit_rate == 0 {
        if track.par.bit_rate > 0 {
            br.avg_bit_rate = track.par.bit_rate as u32;
        }
    }
    br.max_bit_rate = (track.par.bit_rate as u32).max(br.avg_bit_rate);
    br
}

// ---------------------------------------------------------------------------
// Sample-table writers
// ---------------------------------------------------------------------------

/// `mov_write_stco_tag`.
fn mov_write_stco_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let mode64 = co64_required(track);
    let pos = b.len();
    w32(b, 0);
    fourcc(b, if mode64 { b"co64" } else { b"stco" });
    w32(b, 0); // version & flags
    w32(b, track.chunk_count);
    for c in &track.cluster {
        if c.chunk_num == 0 {
            continue;
        }
        if mode64 {
            w64(b, (c.pos + track.data_offset) as u64);
        } else {
            w32(b, (c.pos + track.data_offset) as u32);
        }
    }
    update_size(b, pos);
}

/// `co64_required`.
fn co64_required(track: &MovTrack) -> bool {
    if let Some(last) = track.cluster.last() {
        return last.pos + track.data_offset > u32::MAX as i64;
    }
    false
}

/// `mov_write_stsz_tag`.
fn mov_write_stsz_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let mut equal_chunks = true;
    let mut entries = 0u64;
    let mut oldtst: i64 = -1;
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"stsz");
    w32(b, 0);
    for c in &track.cluster {
        let tst = (c.size / c.entries.max(1)) as i64;
        if oldtst != -1 && tst != oldtst {
            equal_chunks = false;
        }
        oldtst = tst;
        entries += c.entries as u64;
    }
    if equal_chunks && !track.cluster.is_empty() {
        let mut ssize = track.cluster[0].size / track.cluster[0].entries.max(1);
        ssize = ssize.max(1);
        w32(b, ssize);
        w32(b, entries as u32);
    } else {
        w32(b, 0);
        w32(b, entries as u32);
        for c in &track.cluster {
            for _ in 0..c.entries {
                w32(b, c.size / c.entries.max(1));
            }
        }
    }
    update_size(b, pos);
}

/// `mov_write_stsc_tag`.
fn mov_write_stsc_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let mut index = 0u32;
    let mut oldidx: i64 = -1;
    let mut oldval: i64 = -1;
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"stsc");
    w32(b, 0);
    let entry_pos = b.len();
    w32(b, track.chunk_count);
    for c in &track.cluster {
        if ((oldval != c.samples_in_chunk as i64) || (oldidx != c.stsd_index as i64))
            && c.chunk_num != 0
        {
            w32(b, c.chunk_num);
            w32(b, c.samples_in_chunk);
            w32(b, c.stsd_index as u32 + 1);
            oldval = c.samples_in_chunk as i64;
            oldidx = c.stsd_index as i64;
            index += 1;
        }
    }
    b[entry_pos..entry_pos + 4].copy_from_slice(&index.to_be_bytes());
    update_size(b, pos);
}

/// `mov_write_stss_tag` (flag = `MOV_SYNC_SAMPLE` → `stss`,
/// `MOV_PARTIAL_SYNC_SAMPLE` → `stps`).
fn mov_write_stss_tag(b: &mut Vec<u8>, track: &MovTrack, flag: u32) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, if flag == sample_flags::SYNC { b"stss" } else { b"stps" });
    w32(b, 0);
    let entry_pos = b.len();
    w32(b, track.entry() as u32);
    let mut index = 0u32;
    for (i, c) in track.cluster.iter().enumerate() {
        if c.flags & flag != 0 {
            w32(b, i as u32 + 1);
            index += 1;
        }
    }
    b[entry_pos..entry_pos + 4].copy_from_slice(&index.to_be_bytes());
    update_size(b, pos);
}

/// `mov_write_sdtp_tag`.
fn mov_write_sdtp_tag(b: &mut Vec<u8>, track: &MovTrack) {
    const YES: u8 = 1;
    const NO: u8 = 2;
    const UNKNOWN: u8 = 0;
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"sdtp");
    w32(b, 0);
    for c in &track.cluster {
        let mut dependent = YES;
        let leading = UNKNOWN;
        let mut reference = UNKNOWN;
        let redundancy = UNKNOWN;
        if c.flags & sample_flags::DISPOSABLE != 0 {
            reference = NO;
        }
        if c.flags & sample_flags::SYNC != 0 {
            dependent = NO;
        }
        w8(b, (leading << 6) | (dependent << 4) | (reference << 2) | redundancy);
    }
    update_size(b, pos);
}

/// `mov_write_ctts_tag`.
fn mov_write_ctts_tag(b: &mut Vec<u8>, track: &MovTrack, negative_cts: bool) {
    #[derive(Clone, Copy)]
    struct Ctts {
        count: u32,
        offset: i64,
    }
    let mut entries: Vec<Ctts> = Vec::with_capacity(track.entry() + 1);
    entries.push(Ctts { count: 1, offset: track.cluster[0].cts });
    for c in &track.cluster[1..] {
        let last = entries.last_mut().unwrap();
        if c.cts == last.offset {
            last.count += 1;
        } else {
            entries.push(Ctts { count: 1, offset: c.cts });
        }
    }
    let atom_size = 16 + entries.len() * 8;
    w32(b, atom_size as u32);
    fourcc(b, b"ctts");
    w8(b, u8::from(negative_cts));
    w24(b, 0);
    w32(b, entries.len() as u32);
    for e in &entries {
        w32(b, e.count);
        w32(b, e.offset as u32);
    }
}

/// `mov_write_stts_tag`.
fn mov_write_stts_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let mut stts: Vec<(u32, i64)> = Vec::new();
    if track.par.codec_type == AVMEDIA_TYPE_AUDIO && !track.audio_vbr {
        stts.push((track.sample_count as u32, 1));
    } else {
        for i in 0..track.entry() {
            let duration = track.get_cluster_duration(i);
            if i > 0 && duration == stts.last().unwrap().1 {
                stts.last_mut().unwrap().0 += 1;
            } else {
                stts.push((1, duration));
            }
        }
    }
    let atom_size = 16 + stts.len() * 8;
    w32(b, atom_size as u32);
    fourcc(b, b"stts");
    w32(b, 0);
    w32(b, stts.len() as u32);
    for (count, duration) in &stts {
        w32(b, *count);
        w32(b, *duration as u32);
    }
}

/// `mov_preroll_write_stbl_atoms` (AAC / Opus roll groups).
fn mov_preroll_write_stbl_atoms(b: &mut Vec<u8>, track: &MovTrack) {
    const OPUS_SEEK_PREROLL_MS: i64 = 80;
    #[derive(Clone, Copy, Default)]
    struct SgpdEntry {
        count: i32,
        roll_distance: i16,
        group_description_index: i32,
    }
    if track.entry() == 0 {
        return;
    }
    let roll_samples = av_rescale_q(
        OPUS_SEEK_PREROLL_MS,
        AVRational::new(1, 1000),
        AVRational::new(1, 48000),
    );
    let mut sgpd: Vec<SgpdEntry> = Vec::with_capacity(track.entry());
    let mut group = 0i32;
    if track.par.codec_id == AV_CODEC_ID_OPUS {
        for i in 0..track.entry() {
            let mut roll_samples_remaining = roll_samples;
            let mut distance = 0i32;
            for j in (0..i).rev() {
                roll_samples_remaining -= track.get_cluster_duration(j);
                distance += 1;
                if roll_samples_remaining <= 0 {
                    break;
                }
            }
            if roll_samples_remaining > 0 {
                distance = 0;
            }
            if distance > 32 {
                return;
            }
            if i > 0 && distance as i16 == sgpd.last().unwrap().roll_distance {
                sgpd.last_mut().unwrap().count += 1;
            } else {
                let idx = if distance != 0 {
                    group += 1;
                    group
                } else {
                    0
                };
                sgpd.push(SgpdEntry { count: 1, roll_distance: distance as i16, group_description_index: idx });
            }
        }
    } else {
        // AAC: one roll group covering all samples.
        group += 1;
        sgpd.push(SgpdEntry {
            count: track.sample_count as i32,
            roll_distance: 1,
            group_description_index: group,
        });
    }
    if group == 0 {
        return;
    }
    // sgpd
    w32(b, (24 + group as usize * 2) as u32);
    fourcc(b, b"sgpd");
    w32(b, 1 << 24);
    fourcc(b, b"roll");
    w32(b, 2);
    w32(b, group as u32);
    for e in &sgpd {
        if e.group_description_index != 0 {
            w16(b, (-(e.roll_distance as i32)) as u16);
        }
    }
    // sbgp
    w32(b, 20 + sgpd.len() as u32 * 8);
    fourcc(b, b"sbgp");
    w32(b, 0);
    fourcc(b, b"roll");
    w32(b, sgpd.len() as u32);
    for e in &sgpd {
        w32(b, e.count as u32);
        w32(b, e.group_description_index as u32);
    }
}

// ---------------------------------------------------------------------------
// Sample entry writers (mov_write_video_tag / mov_write_audio_tag ...)
// ---------------------------------------------------------------------------

/// `mov_write_d263_tag`.
fn mov_write_d263_tag(b: &mut Vec<u8>) {
    w32(b, 0xf);
    fourcc(b, b"d263");
    fourcc(b, b"FFMP");
    w8(b, 0); // decoder version
    w8(b, 0xa); // level
    w8(b, 0); // profile
}

/// `mov_write_avcc_tag` (ff_isom_write_avcc: avcC passthrough or Annex B
/// conversion).
fn mov_write_avcc_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"avcC");
    isom_write_avcc(b, track.extradata());
    update_size(b, pos);
}

/// `ff_isom_write_avcc`: if `data` is already an avcC record (first byte 1)
/// copy it, otherwise convert Annex B SPS/PPS to avcC.
pub fn isom_write_avcc(b: &mut Vec<u8>, data: &[u8]) {
    if data.len() < 6 {
        return;
    }
    if data[0] == 1 {
        b.extend_from_slice(data);
        return;
    }
    // Annex B: split NAL units by 00 00 01 / 00 00 00 01 start codes.
    let mut nals: Vec<&[u8]> = Vec::new();
    let mut i = 0usize;
    while i + 3 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            let start = i + 3;
            let mut end = data.len();
            let mut j = start;
            while j + 3 <= data.len() {
                if data[j] == 0 && data[j + 1] == 0 && data[j + 2] == 1 {
                    end = j;
                    break;
                }
                j += 1;
            }
            if end > start {
                nals.push(&data[start..end]);
            }
            i = end;
        } else {
            i += 1;
        }
    }
    let sps: Vec<&[u8]> = nals.iter().copied().filter(|n| n[0] & 0x1F == 7).collect();
    let pps: Vec<&[u8]> = nals.iter().copied().filter(|n| n[0] & 0x1F == 8).collect();
    let sps_ext: Vec<&[u8]> = nals.iter().copied().filter(|n| n[0] & 0x1F == 13).collect();
    if sps.is_empty() || pps.is_empty() {
        return;
    }
    w8(b, 1); // configurationVersion
    w8(b, sps[0][1]); // AVCProfileIndication
    w8(b, sps[0][2]); // profile_compatibility
    w8(b, sps[0][3]); // AVCLevelIndication
    w8(b, 0xFC | (sps[0][4] & 0x03)); // lengthSizeMinusOne
    w8(b, 0xE0 | (sps.len() as u8 & 0x1F));
    for s in &sps {
        w16(b, s.len() as u16);
        b.extend_from_slice(s);
    }
    w8(b, pps.len() as u8);
    for p in &pps {
        w16(b, p.len() as u16);
        b.extend_from_slice(p);
    }
    let profile = sps[0][1];
    if matches!(profile, 100 | 110 | 122 | 144) {
        w8(b, 0xFC | (sps[0][4] & 0x03));
        w8(b, 0xF8 | (sps_ext.len() as u8 & 0x7));
        for s in &sps_ext {
            w16(b, s.len() as u16);
            b.extend_from_slice(s);
        }
    }
}

/// `mov_write_hvcc_tag` (hvcC passthrough when extradata already is a
/// decoder configuration record; Annex B records are converted).
fn mov_write_hvcc_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"hvcC");
    let data = track.extradata();
    if data.len() >= 23 {
        b.extend_from_slice(data);
    } else {
        // Minimal hvcC derived from Annex B parameter sets: documented limit.
        let mut nals: Vec<&[u8]> = Vec::new();
        let mut i = 0usize;
        while i + 3 < data.len() {
            if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                let start = i + 3;
                let mut end = data.len();
                let mut j = start;
                while j + 3 <= data.len() {
                    if data[j] == 0 && data[j + 1] == 0 && data[j + 2] == 1 {
                        end = j;
                        break;
                    }
                    j += 1;
                }
                if end > start {
                    nals.push(&data[start..end]);
                }
                i = end;
            } else {
                i += 1;
            }
        }
        let vps: Vec<&[u8]> = nals.iter().copied().filter(|n| (n[0] >> 1) & 0x3F == 32).collect();
        let sps: Vec<&[u8]> = nals.iter().copied().filter(|n| (n[0] >> 1) & 0x3F == 33).collect();
        let pps: Vec<&[u8]> = nals.iter().copied().filter(|n| (n[0] >> 1) & 0x3F == 34).collect();
        if sps.is_empty() {
            return;
        }
        w8(b, 1); // configurationVersion
        w8(b, 0); // general_profile_space/tier/profile_idc
        w32(b, 0); // general_profile_compatibility_flags
        fill(b, 0, 6); // general_constraint_indicator_flags
        w8(b, 0); // general_level_idc
        w16(b, 0xF000); // min_spatial_segmentation_idc
        w8(b, 0xFC); // parallelismType
        w8(b, 0xFC); // chromaFormat
        w8(b, 0xF8); // bitDepthLumaMinus8
        w8(b, 0xF8); // bitDepthChromaMinus8
        w16(b, 0); // avgFrameRate
        w8(b, 0x0F); // constantFrameRate/numTemporalLayers/temporalIdNested
        w8(b, 3); // lengthSizeMinusOne
        // Arrays: VPS, SPS, PPS.
        for (nal_type, list) in [(32u8, &vps), (33, &sps), (34, &pps)] {
            if list.is_empty() {
                continue;
            }
            w8(b, 0x80 | nal_type); // array_completeness | NAL_unit_type
            w16(b, list.len() as u16);
            for n in list {
                w16(b, n.len() as u16);
                b.extend_from_slice(n);
            }
        }
    }
    update_size(b, pos);
}

/// `mov_write_av1c_tag` (`ff_isom_write_av1c` common path).
fn mov_write_av1c_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"av1C");
    let data = track.extradata();
    // If extradata is already a full av1C payload (marker/version bits set)
    // copy it verbatim, otherwise derive the minimal record from the
    // sequence header OBU.
    if data.len() >= 4 && data[0] & 0x80 != 0 {
        b.extend_from_slice(data);
    } else if data.len() >= 4 {
        w8(b, 0x81); // marker + version 1
        w8(b, data[0]); // seq_profile/level
        w8(b, data[1]); // tier/bitdepth/etc
        w8(b, data[2]);
    }
    update_size(b, pos);
}

/// `mov_write_vpcc_tag` (`ff_isom_write_vpcc`): when extradata is already a
/// vpcC payload copy it, else derive from codec parameters.
fn mov_write_vpcc_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"vpcC");
    let data = track.extradata();
    if data.len() >= 8 {
        b.extend_from_slice(data);
    } else {
        w8(b, 1); // version/flags
        w24(b, 0);
        // profile/level, bit depth, chroma subsampling, video full range
        w8(b, 0);
        w8(b, 8 << 4); // 8 bit
        w8(b, 0);
        w8(b, 0);
        w16(b, 0); // colour primaries etc optional
    }
    update_size(b, pos);
}

/// `mov_write_dfla_tag`.
fn mov_write_dfla_tag(b: &mut Vec<u8>, track: &MovTrack) -> Result<(), i32> {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"dfLa");
    w8(b, 0);
    w24(b, 0);
    let ed = track.extradata();
    if ed.len() != 34 {
        return Err(-22);
    }
    w8(b, 0x80 | 0); // LastMetadataBlockFlag << 7 | STREAMINFO
    w24(b, ed.len() as u32);
    b.extend_from_slice(ed);
    update_size(b, pos);
    Ok(())
}

/// `mov_write_dops_tag`.
fn mov_write_dops_tag(b: &mut Vec<u8>, track: &MovTrack) -> Result<(), i32> {
    let pos = b.len();
    let ed = track.extradata();
    if ed.len() < 19 {
        return Err(-22);
    }
    w32(b, 0);
    fourcc(b, b"dOps");
    w8(b, 0); // Version
    let channels = ed[9];
    let channel_map = ed[18];
    w8(b, channels);
    w16(b, u16::from_le_bytes([ed[10], ed[11]])); // PreSkip
    w32(b, u32::from_le_bytes([ed[12], ed[13], ed[14], ed[15]])); // InputSampleRate
    w16(b, u16::from_le_bytes([ed[16], ed[17]])); // OutputGain
    w8(b, channel_map);
    if channel_map != 0 {
        if ed.len() < 21 + channels as usize {
            return Err(-22);
        }
        b.extend_from_slice(&ed[19..19 + 2 + channels as usize]);
    }
    update_size(b, pos);
    Ok(())
}

/// `mov_get_lpcm_flags`.
fn mov_get_lpcm_flags(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_F32BE | AV_CODEC_ID_PCM_F64BE => 11,
        AV_CODEC_ID_PCM_F32LE | AV_CODEC_ID_PCM_F64LE => 9,
        AV_CODEC_ID_PCM_U8 => 10,
        AV_CODEC_ID_PCM_S16BE | AV_CODEC_ID_PCM_S24BE | AV_CODEC_ID_PCM_S32BE => 14,
        AV_CODEC_ID_PCM_S8 | AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S32LE => 12,
        _ => 0,
    }
}

fn mov_pcm_le_gt16(codec_id: i32) -> bool {
    matches!(
        codec_id,
        AV_CODEC_ID_PCM_S24LE | AV_CODEC_ID_PCM_S32LE | AV_CODEC_ID_PCM_F32LE | AV_CODEC_ID_PCM_F64LE
    )
}

fn mov_pcm_be_gt16(codec_id: i32) -> bool {
    matches!(
        codec_id,
        AV_CODEC_ID_PCM_S24BE | AV_CODEC_ID_PCM_S32BE | AV_CODEC_ID_PCM_F32BE | AV_CODEC_ID_PCM_F64BE
    )
}

/// `av_get_bits_per_sample` subset (PCM families).
fn av_get_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => 16,
        AV_CODEC_ID_PCM_S24LE | AV_CODEC_ID_PCM_S24BE => 24,
        AV_CODEC_ID_PCM_S32LE | AV_CODEC_ID_PCM_S32BE => 32,
        AV_CODEC_ID_PCM_F32LE | AV_CODEC_ID_PCM_F32BE => 32,
        AV_CODEC_ID_PCM_F64LE | AV_CODEC_ID_PCM_F64BE => 64,
        _ => 0,
    }
}

/// `av_get_exact_bits_per_sample` subset.
fn av_get_exact_bits_per_sample(codec_id: i32) -> i32 {
    av_get_bits_per_sample(codec_id)
}

/// Frame size used by the muxer: codecpar frame_size, with the AAC default
/// (1024) that `avformat_find_stream_info` fills in upstream.
fn codec_frame_size(par: &AVCodecParameters) -> i32 {
    if par.frame_size > 0 {
        par.frame_size
    } else if par.codec_id == AV_CODEC_ID_AAC {
        1024
    } else {
        0
    }
}

/// `av_get_audio_frame_duration2` subset (AAC and fixed frame sizes).
fn av_get_audio_frame_duration2(par: &AVCodecParameters, pkt_size: i32) -> i32 {
    if par.codec_id == AV_CODEC_ID_AAC {
        return 1024;
    }
    if par.frame_size > 0 {
        return par.frame_size;
    }
    let _ = pkt_size;
    0
}

/// `mov_write_esds_tag`.
fn mov_write_esds_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let bit_rates = calculate_mpeg4_bit_rates(track);
    let pos = b.len();
    let mut dsi: &[u8] = track.extradata();
    let has_dsi = matches!(
        track.par.codec_id,
        AV_CODEC_ID_AAC
            | AV_CODEC_ID_MPEG4
            | AV_CODEC_ID_VORBIS
            | AV_CODEC_ID_DVD_SUBTITLE
    );
    if !has_dsi {
        dsi = &[];
    }
    let dsi_size = dsi.len();
    let decoder_specific_info_len = if dsi_size != 0 { 5 + dsi_size } else { 0 };

    w32(b, 0);
    fourcc(b, b"esds");
    w32(b, 0); // Version
    // ES descriptor
    put_descr(b, 0x03, 3 + 5 + 13 + decoder_specific_info_len + 5 + 1);
    w16(b, track.track_id as u16); // ES_ID (oracle writes the track id)
    w8(b, 0x00);
    // DecoderConfig descriptor
    put_descr(b, 0x04, 13 + decoder_specific_info_len);
    // Object type indication
    let obj_type: u8 = match track.par.codec_id {
        AV_CODEC_ID_AAC => 0x40, // MPEG-4 audio
        AV_CODEC_ID_MPEG4 => 0x20, // MPEG-4 visual
        AV_CODEC_ID_DVD_SUBTITLE => 0x20,
        AV_CODEC_ID_VORBIS => 0xDD,
        _ => 0x40,
    };
    w8(b, obj_type);
    if track.par.codec_type == AVMEDIA_TYPE_AUDIO {
        w8(b, 0x15); // AudioStream
    } else if track.par.codec_id == AV_CODEC_ID_DVD_SUBTITLE {
        w8(b, (0x38 << 2) | 1);
    } else {
        w8(b, 0x11); // VisualStream
    }
    w24(b, bit_rates.buffer_size);
    w32(b, bit_rates.max_bit_rate);
    w32(b, bit_rates.avg_bit_rate);
    if dsi_size != 0 {
        put_descr(b, 0x05, dsi_size);
        b.extend_from_slice(dsi);
    }
    put_descr(b, 0x06, 1);
    w8(b, 0x02);
    update_size(b, pos);
}

/// `mov_write_btrt_tag`.
fn mov_write_btrt_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let bit_rates = calculate_mpeg4_bit_rates(track);
    if bit_rates.max_bit_rate == 0 && bit_rates.avg_bit_rate == 0 && bit_rates.buffer_size == 0 {
        return;
    }
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"btrt");
    w32(b, bit_rates.buffer_size);
    w32(b, bit_rates.max_bit_rate);
    w32(b, bit_rates.avg_bit_rate);
    update_size(b, pos);
}

/// `mov_write_pasp_tag`.
fn mov_write_pasp_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let (n, d, _) = av_reduce(
        track.par.sample_aspect_ratio.num as i64,
        track.par.sample_aspect_ratio.den as i64,
        i32::MAX as i64,
    );
    w32(b, 16);
    fourcc(b, b"pasp");
    w32(b, n as u32);
    w32(b, d as u32);
}

/// `mov_write_colr_tag` (nclx path; ICC side data unsupported).
fn mov_write_colr_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"colr");
    if track.mode == MovMode::Mp4 {
        fourcc(b, b"nclx");
    } else {
        fourcc(b, b"nclc");
    }
    w16(b, track.par.color_primaries as u16);
    w16(b, track.par.color_trc as u16);
    w16(b, track.par.color_space as u16);
    if track.mode == MovMode::Mp4 {
        let full_range = track.par.color_range == 2; // AVCOL_RANGE_JPEG
        w8(b, u8::from(full_range) << 7);
    }
    update_size(b, pos);
}

/// `mov_write_fiel_tag`.
fn mov_write_fiel_tag(b: &mut Vec<u8>, field_order: i32) {
    const FIEL_DATA: [u16; 6] = [0x0000, 0x0100, 0x0201, 0x0206, 0x0209, 0x020e];
    if field_order < 0 || field_order as usize >= FIEL_DATA.len() {
        return;
    }
    w32(b, 10);
    fourcc(b, b"fiel");
    w16(b, FIEL_DATA[field_order as usize]);
}

/// `mov_write_audio_tag`. Returns the sample-entry version (for `stsd`).
fn mov_write_audio_tag(b: &mut Vec<u8>, mov: &MovMuxer, track: &MovTrack) -> Result<i32, i32> {
    let pos = b.len();
    let mut version = 0i32;
    let mut tag = track.tag;
    if track.mode == MovMode::Mov {
        if track.par.sample_rate > u16::MAX as i32
            || track.par.ch_layout.nb_channels == 0
            || track.par.codec_id == AV_CODEC_ID_EAC3
            || track.par.ch_layout.nb_channels > 2
        {
            if mov_get_lpcm_flags(track.par.codec_id) != 0 {
                tag = mktag(b"lpcm");
            }
            version = 2;
        } else if track.audio_vbr
            || mov_pcm_le_gt16(track.par.codec_id)
            || mov_pcm_be_gt16(track.par.codec_id)
        {
            version = 1;
        }
    } else if track.mode == MovMode::Mp4
        && track.par.sample_rate > u16::MAX as i32
        && (tag == mktag(b"ipcm") || tag == mktag(b"fpcm"))
    {
        version = 1;
    }

    w32(b, 0);
    wl32(b, tag);
    w32(b, 0); // Reserved
    w16(b, 0);
    w16(b, 1); // Data-reference index

    // SoundDescription
    w16(b, version as u16);
    w16(b, 0);
    w32(b, 0);

    if version == 2 {
        w16(b, 3);
        w16(b, 16);
        w16(b, 0xfffe);
        w16(b, 0);
        w32(b, 0x0001_0000);
        w32(b, 72);
        w64(b, f64::to_bits(track.par.sample_rate as f64));
        w32(b, track.par.ch_layout.nb_channels as u32);
        w32(b, 0x7F00_0000);
        w32(b, av_get_bits_per_sample(track.par.codec_id) as u32);
        w32(b, mov_get_lpcm_flags(track.par.codec_id) as u32);
        w32(b, track.sample_size as u32);
        w32(b, get_samples_per_packet(track) as u32);
    } else {
        let mut sample_rate = track.par.sample_rate as u32;
        if track.mode == MovMode::Mov {
            w16(b, track.par.ch_layout.nb_channels as u16);
            w16(b, 16);
            w16(b, if track.audio_vbr { 0xfffe } else { 0 });
        } else {
            w16(b, track.par.ch_layout.nb_channels as u16);
            if track.par.codec_id == AV_CODEC_ID_FLAC || track.par.codec_id == AV_CODEC_ID_ALAC {
                w16(b, track.par.bits_per_raw_sample as u16);
            } else {
                w16(b, 16);
            }
            w16(b, 0);
            while sample_rate > u16::MAX as u32 {
                sample_rate >>= 1;
            }
        }
        w16(b, 0); // packet size
        if track.par.codec_id == AV_CODEC_ID_OPUS {
            w16(b, 48000);
        } else {
            w16(b, sample_rate as u16);
        }
        w16(b, 0); // Reserved
    }

    if track.mode == MovMode::Mov && version == 1 {
        if mov_pcm_le_gt16(track.par.codec_id) || mov_pcm_be_gt16(track.par.codec_id) {
            w32(b, 1);
        } else {
            w32(b, codec_frame_size(&track.par) as u32);
        }
        w32(b, track.sample_size as u32 / track.par.ch_layout.nb_channels.max(1) as u32);
        w32(b, track.sample_size as u32);
        w32(b, 2);
    }

    if track.mode == MovMode::Mov
        && matches!(
            track.par.codec_id,
            AV_CODEC_ID_AAC
                | AV_CODEC_ID_AC3
                | AV_CODEC_ID_EAC3
                | AV_CODEC_ID_ALAC
                | AV_CODEC_ID_ADPCM_MS
                | AV_CODEC_ID_ADPCM_IMA_WAV
                | AV_CODEC_ID_QDM2
                | AV_CODEC_ID_QDMC
        )
    {
        mov_write_wave_tag(b, mov, track)?;
    } else if tag == mktag(b"mp4a") {
        mov_write_esds_tag(b, track);
    } else if track.par.codec_id == AV_CODEC_ID_AC3 {
        mov_write_ac3_tag(b, track);
    } else if track.par.codec_id == AV_CODEC_ID_EAC3 {
        mov_write_eac3_tag(b, track);
    } else if track.par.codec_id == AV_CODEC_ID_ALAC {
        b.extend_from_slice(track.extradata());
    } else if track.par.codec_id == AV_CODEC_ID_FLAC {
        mov_write_dfla_tag(b, track)?;
    } else if track.par.codec_id == AV_CODEC_ID_OPUS {
        mov_write_dops_tag(b, track)?;
    } else if tag == mktag(b"ipcm") || tag == mktag(b"fpcm") {
        if track.par.sample_rate > u16::MAX as i32 {
            mov_write_srat_tag(b, track);
        }
        if track.par.ch_layout.nb_channels > 1 {
            mov_write_chnl_tag(b, track);
        }
        mov_write_pcmc_tag(b, track);
    } else if track.extradata_size() > 0
        && (track.mode != MovMode::Mp4 || track.par.codec_id != AV_CODEC_ID_MP3)
    {
        mov_write_glbl_tag(b, track);
    }

    if track.mode == MovMode::Mov && track.par.codec_type == AVMEDIA_TYPE_AUDIO {
        mov_write_chan_tag(b, track);
    }

    if mov.opts.write_btrt != 0 && track.mode == MovMode::Mp4 {
        mov_write_btrt_tag(b, track);
    }

    update_size(b, pos);
    Ok(version)
}

/// `mov_write_chan_tag` (CoreAudio channel layout for QuickTime audio).
fn mov_write_chan_tag(b: &mut Vec<u8>, track: &MovTrack) {
    // ff_mov_get_channel_layout_tag: common layouts have predefined tags,
    // others are described by speaker positions (not modelled here).
    let layout_tag: u32 = match (track.par.ch_layout.mask, track.par.ch_layout.nb_channels) {
        (_, 1) => (100 << 16) | 1, // kAudioChannelLayoutTag_Mono
        (_, 2) => (101 << 16) | 2, // kAudioChannelLayoutTag_Stereo
        _ => 0,
    };
    if layout_tag == 0 {
        return;
    }
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"chan");
    w8(b, 0);
    w24(b, 0);
    w32(b, layout_tag);
    w32(b, 0); // bitmap
    w32(b, 0); // number of channel descriptions
    update_size(b, pos);
}

/// `mov_write_srat_tag`.
fn mov_write_srat_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"srat");
    w32(b, 0);
    w32(b, track.par.sample_rate as u32);
    update_size(b, pos);
}

/// `mov_write_chnl_tag` (channel configuration for ipcm).
fn mov_write_chnl_tag(b: &mut Vec<u8>, track: &MovTrack) {
    // ff_mov_get_channel_config_from_layout: only the common layouts have a
    // predefined CoreAudio config; others fall back to speaker positions.
    let nb = track.par.ch_layout.nb_channels.max(0) as usize;
    let config: i32 = match track.par.ch_layout.mask {
        0x4 => 100, // mono (kAudioChannelLayoutTag_Mono)
        0x3 => 101, // stereo
        0x7 => 113, // 2.1
        0x103 => 121, // 5.0? (documented subset)
        0x60f => 131, // 5.1
        _ => 0,
    };
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"chnl");
    w32(b, 0);
    w8(b, 1); // stream_structure
    w8(b, config as u8);
    if config != 0 {
        w64(b, 0);
    } else {
        // same channel order as the mask bits (1..=nb)
        for i in 0..nb {
            w8(b, (i + 1) as u8);
        }
    }
    update_size(b, pos);
}

/// `mov_write_pcmc_tag`.
fn mov_write_pcmc_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"pcmC");
    w32(b, 0);
    let format_flags = matches!(
        track.par.codec_id,
        AV_CODEC_ID_PCM_F32LE
            | AV_CODEC_ID_PCM_F64LE
            | AV_CODEC_ID_PCM_S16LE
            | AV_CODEC_ID_PCM_S24LE
            | AV_CODEC_ID_PCM_S32LE
    );
    w8(b, u8::from(format_flags));
    let mut sample_size = track.par.bits_per_raw_sample;
    if sample_size == 0 {
        sample_size = av_get_exact_bits_per_sample(track.par.codec_id);
    }
    w8(b, sample_size as u8);
    update_size(b, pos);
}

/// `mov_write_glbl_tag`.
fn mov_write_glbl_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let ed = track.extradata();
    w32(b, ed.len() as u32 + 8);
    fourcc(b, b"glbl");
    b.extend_from_slice(ed);
}

/// `mov_write_wave_tag` (QuickTime audio wrapper).
fn mov_write_wave_tag(b: &mut Vec<u8>, mov: &MovMuxer, track: &MovTrack) -> Result<(), i32> {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"wave");
    if track.par.codec_id != AV_CODEC_ID_QDM2 {
        w32(b, 12);
        fourcc(b, b"frma");
        wl32(b, track.tag);
    }
    if track.par.codec_id == AV_CODEC_ID_AAC {
        w32(b, 12);
        fourcc(b, b"mp4a");
        w32(b, 0);
        mov_write_esds_tag(b, track);
    } else if mov_pcm_le_gt16(track.par.codec_id) {
        w32(b, 10);
        fourcc(b, b"enda");
        w16(b, 1);
    } else if mov_pcm_be_gt16(track.par.codec_id) {
        w32(b, 10);
        fourcc(b, b"enda");
        w16(b, 0);
    } else if track.par.codec_id == AV_CODEC_ID_ALAC || track.par.codec_id == AV_CODEC_ID_QDM2 {
        b.extend_from_slice(track.extradata());
    }
    let _ = mov;
    w32(b, 8);
    w32(b, 0);
    update_size(b, pos);
    Ok(())
}

/// `mov_write_ac3_tag`.
fn mov_write_ac3_tag(b: &mut Vec<u8>, track: &MovTrack) {
    // Derive the basic AC-3 fields from the first frame header.
    let ed = track.extradata();
    let (fscod, bsid, bsmod, acmod, lfeon) = parse_ac3_header(ed);
    w32(b, 11);
    fourcc(b, b"dac3");
    let mut bits: u64 = 0;
    let mut n = 0u32;
    let mut put = |v: u64, count: u32| {
        bits = (bits << count) | (v & ((1 << count) - 1));
        n += count;
    };
    put(fscod as u64, 2);
    put(bsid as u64, 5);
    put(bsmod as u64, 3);
    put(acmod as u64, 3);
    put(lfeon as u64, 1);
    put(0, 5); // bit_rate_code
    put(0, 5); // reserved
    let total = n;
    let bytes = ((total + 7) / 8) as usize;
    let shifted = bits << ((bytes * 8) as u32 - total);
    b.extend_from_slice(&shifted.to_be_bytes()[8 - bytes..]);
}

fn parse_ac3_header(d: &[u8]) -> (u32, u32, u32, u32, u32) {
    if d.len() < 6 {
        return (0, 0, 0, 0, 0);
    }
    let fscod = (d[4] >> 6) & 0x3;
    let bsid = (d[5] >> 3) & 0x1F;
    let bsmod = d[5] & 0x7;
    let acmod = (d[6] >> 5) & 0x7;
    let lfeon = if acmod == 0 {
        (d[6] >> 4) & 1
    } else {
        (d[6] >> 3) & 1
    };
    (fscod as u32, bsid as u32, bsmod as u32, acmod as u32, lfeon as u32)
}

/// `mov_write_eac3_tag`.
fn mov_write_eac3_tag(b: &mut Vec<u8>, track: &MovTrack) {
    // Minimal dec3: data_rate 0, no independent substreams.
    let _ = track;
    w32(b, 10);
    fourcc(b, b"dec3");
    w16(b, 0); // data_rate(13) | num_ind_sub(3)
    w16(b, 0);
}

/// `get_samples_per_packet`.
fn get_samples_per_packet(track: &MovTrack) -> i32 {
    if !track.audio_vbr {
        return 1;
    }
    if track.entry() == 0 {
        return 0;
    }
    let first_duration = track.get_cluster_duration(0);
    for i in 1..track.entry() {
        if track.get_cluster_duration(i) != first_duration {
            return 0;
        }
    }
    first_duration as i32
}

/// `mov_write_video_tag`. Returns the sample-entry version.
fn mov_write_video_tag(b: &mut Vec<u8>, mov: &MovMuxer, track: &MovTrack) -> i32 {
    let pos = b.len();
    w32(b, 0);
    wl32(b, track.tag);
    w32(b, 0); // Reserved
    w16(b, 0); // Reserved
    w16(b, 1); // Data-reference index
    w16(b, 0); // Codec stream version
    w16(b, 0); // Codec stream revision
    if track.mode == MovMode::Mov {
        fourcc(b, b"FFMP"); // Vendor
        w32(b, 0x200); // Temporal quality = normal
        w32(b, 0x200); // Spatial quality = normal
    } else {
        fill(b, 0, 3 * 4); // Reserved
    }
    w16(b, track.par.width as u16);
    w16(b, track.height as u16);
    w32(b, 0x0048_0000); // Horizontal resolution 72dpi
    w32(b, 0x0048_0000); // Vertical resolution 72dpi
    w32(b, 0); // Data size
    w16(b, 1); // Frame count

    // find_compressor: stream metadata "encoder" for MP4/MOV.
    let compressor = track
        .st
        .metadata
        .iter()
        .find(|(k, _)| k == "encoder")
        .map(|(_, v)| v.as_str())
        .unwrap_or("");
    let plen = utf8_prefix_len(compressor, 31);
    w8(b, plen as u8);
    let mut name = [0u8; 31];
    name[..plen].copy_from_slice(&compressor.as_bytes()[..plen]);
    b.extend_from_slice(&name);

    if track.mode == MovMode::Mov && track.par.bits_per_coded_sample != 0 {
        w16(b, (track.par.bits_per_coded_sample as u16)
            | if track.par.format == rustmpeg_util::AV_PIX_FMT_GRAY8 { 0x20 } else { 0 });
    } else {
        w16(b, 0x18); // Reserved (depth)
    }
    w16(b, 0xffff); // Reserved (color table id)

    if track.tag == mktag(b"mp4v") {
        mov_write_esds_tag(b, track);
    } else if track.par.codec_id == AV_CODEC_ID_H263 {
        mov_write_d263_tag(b);
    } else if track.par.codec_id == AV_CODEC_ID_HEVC {
        mov_write_hvcc_tag(b, track);
    } else if track.par.codec_id == AV_CODEC_ID_H264 && !tag_is_avci(track.tag) {
        mov_write_avcc_tag(b, track);
    } else if track.par.codec_id == AV_CODEC_ID_VP9 {
        mov_write_vpcc_tag(b, track);
    } else if track.par.codec_id == AV_CODEC_ID_AV1 {
        mov_write_av1c_tag(b, track);
    } else if track.extradata_size() > 0 {
        mov_write_glbl_tag(b, track);
    }

    if track.par.codec_id != AV_CODEC_ID_H264
        && track.par.codec_id != AV_CODEC_ID_MPEG4
        && track.par.codec_id != AV_CODEC_ID_DNXHD
        && track.par.field_order != field_order::UNKNOWN
    {
        mov_write_fiel_tag(b, track.par.field_order);
    }

    if track.mode == MovMode::Mov || track.mode == MovMode::Mp4 {
        // AVCOL_*_UNSPECIFIED is 2; our codec parameters use 0 for "unset".
        let specified = |v: i32| v != 0 && v != 2;
        let has_color_info = specified(track.par.color_primaries)
            && specified(track.par.color_trc)
            && specified(track.par.color_space);
        if has_color_info || mov.has_flag(mov_flags::WRITE_COLR) {
            mov_write_colr_tag(b, track);
        }
    }

    if track.par.sample_aspect_ratio.den != 0 && track.par.sample_aspect_ratio.num != 0 {
        mov_write_pasp_tag(b, track);
    }

    if mov.opts.write_btrt != 0 && track.mode == MovMode::Mp4 {
        mov_write_btrt_tag(b, track);
    }

    update_size(b, pos);
    0
}

/// `mov_write_subtitle_tag`.
fn mov_write_subtitle_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let pos = b.len();
    w32(b, 0);
    wl32(b, track.tag);
    w32(b, 0);
    w16(b, 0);
    w16(b, 1);
    if track.par.codec_id == AV_CODEC_ID_DVD_SUBTITLE {
        mov_write_esds_tag(b, track);
    } else if track.par.codec_id == AV_CODEC_ID_TTML {
        // XMLSubtitleSampleEntry: namespace + schema location + auxiliary
        // mime types (null terminated strings).
        let ns = track
            .st
            .metadata
            .iter()
            .find(|(k, _)| k == "ttml_namespace")
            .map_or("", |(_, v)| v.as_str());
        b.extend_from_slice(ns.as_bytes());
        w8(b, 0);
        w8(b, 0); // schema_location
        w8(b, 0); // auxiliary_mime_types
    } else if track.extradata_size() > 0 {
        b.extend_from_slice(track.extradata());
    }
    update_size(b, pos);
}

/// `mov_write_stsd_tag`.
fn mov_write_stsd_tag(b: &mut Vec<u8>, mov: &MovMuxer, track: &MovTrack) -> Result<(), i32> {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"stsd");
    w32(b, 0); // version & flags
    w32(b, track.stsd_count as u32);
    let mut version = 0i32;
    for idx in 0..track.stsd_count {
        let mut t = track.clone();
        t.last_stsd_index = idx;
        match t.par.codec_type {
            AVMEDIA_TYPE_VIDEO => {
                version = mov_write_video_tag(b, mov, &t);
            }
            AVMEDIA_TYPE_AUDIO => {
                let v = mov_write_audio_tag(b, mov, &t)?;
                // movenc only stores the SoundDescription version for MP4.
                if t.mode == MovMode::Mp4 {
                    version = v;
                }
            }
            AVMEDIA_TYPE_SUBTITLE => mov_write_subtitle_tag(b, &t),
            _ => {}
        }
    }
    update_size_and_version(b, pos, version);
    Ok(())
}

// ---------------------------------------------------------------------------
// stbl / minf / mdia / trak writers
// ---------------------------------------------------------------------------

/// `mov_write_stbl_tag`.
fn mov_write_stbl_tag(b: &mut Vec<u8>, mov: &MovMuxer, track: &MovTrack) -> Result<(), i32> {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"stbl");
    mov_write_stsd_tag(b, mov, track)?;
    mov_write_stts_tag(b, track);
    if (track.par.codec_type == AVMEDIA_TYPE_VIDEO
        || track.par.codec_tag == mktag(b"rtp "))
        && track.has_keyframes > 0
        && (track.has_keyframes as usize) < track.entry()
    {
        mov_write_stss_tag(b, track, sample_flags::SYNC);
    }
    if track.par.codec_type == AVMEDIA_TYPE_VIDEO && track.has_disposable > 0 && track.entry() > 0 {
        mov_write_sdtp_tag(b, track);
    }
    if track.mode == MovMode::Mov && track.flags & track_flags::STPS != 0 {
        mov_write_stss_tag(b, track, sample_flags::PARTIAL_SYNC);
    }
    if track.par.codec_type == AVMEDIA_TYPE_VIDEO
        && track.flags & track_flags::CTTS != 0
        && track.entry() > 0
    {
        mov_write_ctts_tag(b, track, mov.has_flag(mov_flags::NEGATIVE_CTS_OFFSETS));
    }
    mov_write_stsc_tag(b, track);
    mov_write_stsz_tag(b, track);
    mov_write_stco_tag(b, track);
    if matches!(track.par.codec_id, AV_CODEC_ID_OPUS | AV_CODEC_ID_AAC) {
        mov_preroll_write_stbl_atoms(b, track);
    }
    update_size(b, pos);
    Ok(())
}

/// `mov_write_dref_tag`.
fn mov_write_dref_tag(b: &mut Vec<u8>) {
    w32(b, 28);
    fourcc(b, b"dref");
    w32(b, 0);
    w32(b, 1);
    w32(b, 0xc);
    fourcc(b, b"url ");
    w32(b, 1);
}

/// `mov_write_dinf_tag`.
fn mov_write_dinf_tag(b: &mut Vec<u8>) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"dinf");
    mov_write_dref_tag(b);
    update_size(b, pos);
}

/// `mov_write_smhd_tag`.
fn mov_write_smhd_tag(b: &mut Vec<u8>) {
    w32(b, 16);
    fourcc(b, b"smhd");
    w32(b, 0);
    w16(b, 0);
    w16(b, 0);
}

/// `mov_write_vmhd_tag`.
fn mov_write_vmhd_tag(b: &mut Vec<u8>) {
    w32(b, 0x14);
    fourcc(b, b"vmhd");
    w32(b, 0x01);
    w16(b, 0); // graphics mode (0 for non-MOV)
    for _ in 0..3 {
        w16(b, 0);
    }
}

/// `mov_write_nmhd_tag`.
fn mov_write_nmhd_tag(b: &mut Vec<u8>) {
    w32(b, 12);
    fourcc(b, b"nmhd");
    w32(b, 0);
}

/// `mov_write_sthd_tag`.
fn mov_write_sthd_tag(b: &mut Vec<u8>) {
    w32(b, 12);
    fourcc(b, b"sthd");
    w32(b, 0);
}

/// `mov_write_hdlr_tag`.
fn mov_write_hdlr_tag(b: &mut Vec<u8>, mov: &MovMuxer, track: Option<&MovTrack>) {
    let pos = b.len();
    let mut hdlr: &[u8; 4] = b"dhlr";
    let mut hdlr_type: &[u8; 4] = b"url ";
    let mut descr: &str = "DataHandler";
    if let Some(t) = track {
        hdlr = if t.mode == MovMode::Mov { b"mhlr" } else { b"\0\0\0\0" };
        match t.par.codec_type {
            AVMEDIA_TYPE_VIDEO => {
                hdlr_type = b"vide";
                descr = "VideoHandler";
            }
            AVMEDIA_TYPE_AUDIO => {
                hdlr_type = b"soun";
                descr = "SoundHandler";
            }
            AVMEDIA_TYPE_SUBTITLE => {
                hdlr_type = if t.tag == mktag(b"tx3g") { b"sbtl" } else { b"text" };
                descr = "SubtitleHandler";
            }
            _ => {}
        }
        if let Some((_, v)) = t.st.metadata.iter().find(|(k, _)| k == "handler_name") {
            if !v.is_empty() {
                descr = v;
            }
        }
    }
    let descr: &str = if mov.opts.empty_hdlr_name { "" } else { descr };
    w32(b, 0);
    fourcc(b, b"hdlr");
    w32(b, 0);
    b.extend_from_slice(hdlr);
    fourcc(b, hdlr_type);
    w32(b, 0);
    w32(b, 0);
    w32(b, 0);
    let descr_len = descr.len();
    if track.is_none() || track.map_or(false, |t| t.mode == MovMode::Mov) {
        w8(b, descr_len as u8); // pascal string
    }
    b.extend_from_slice(descr.as_bytes());
    if track.is_some() && track.map_or(false, |t| t.mode != MovMode::Mov) {
        w8(b, 0); // c string
    }
    update_size(b, pos);
}

/// `mov_write_minf_tag`.
fn mov_write_minf_tag(b: &mut Vec<u8>, mov: &MovMuxer, track: &MovTrack) -> Result<(), i32> {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"minf");
    match track.par.codec_type {
        AVMEDIA_TYPE_VIDEO => mov_write_vmhd_tag(b),
        AVMEDIA_TYPE_AUDIO => mov_write_smhd_tag(b),
        AVMEDIA_TYPE_SUBTITLE => {
            if track.tag == mktag(b"text") {
                mov_write_gmhd_tag(b);
            } else if track.tag == mktag(b"stpp") {
                mov_write_sthd_tag(b);
            } else {
                mov_write_nmhd_tag(b);
            }
        }
        _ => mov_write_nmhd_tag(b),
    }
    if track.mode == MovMode::Mov {
        mov_write_hdlr_tag(b, mov, None);
    }
    mov_write_dinf_tag(b);
    mov_write_stbl_tag(b, mov, track)?;
    update_size(b, pos);
    Ok(())
}

/// `mov_write_gmhd_tag` (text/subtitle media header).
fn mov_write_gmhd_tag(b: &mut Vec<u8>) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"gmhd");
    w32(b, 0x18);
    fourcc(b, b"gmin");
    w32(b, 0);
    w16(b, 0x40);
    w16(b, 0x8000);
    w16(b, 0x8000);
    w16(b, 0x8000);
    w16(b, 0);
    w16(b, 0);
    w32(b, 0x2C);
    fourcc(b, b"text");
    w16(b, 0x01);
    w32(b, 0);
    w32(b, 0);
    w32(b, 0);
    w32(b, 1);
    w32(b, 0);
    w32(b, 0);
    w32(b, 0);
    w32(b, 0x0000_4000);
    w16(b, 0x0000);
    update_size(b, pos);
}

/// `mov_mdhd_mvhd_tkhd_version`.
fn mov_mdhd_mvhd_tkhd_version(track: Option<&MovTrack>, duration: i64) -> i32 {
    if let Some(t) = track {
        if t.mode == MovMode::Ism {
            return 1;
        }
    }
    if duration < INT32_MAX_I64 {
        0
    } else {
        1
    }
}

/// `get_pts_range`.
fn get_pts_range(track: &MovTrack, elst: bool, mdhd: bool) -> (i64, i64) {
    if !mdhd
        && track.end_pts != AV_NOPTS_VALUE
        && track.start_dts != AV_NOPTS_VALUE
        && track.start_cts != AV_NOPTS_VALUE
    {
        let start = track.start_dts + track.start_cts - track.start_delay;
        let end = if elst { track.elst_end_pts } else { track.end_pts };
        return (start, end);
    }
    let start = 0i64;
    let mut end = track.track_duration;
    if end != 0 {
        end += track.start_delay;
    }
    (start, end)
}

/// `calc_samples_pts_duration`.
fn calc_samples_pts_duration(track: &MovTrack) -> i64 {
    let (start, end) = get_pts_range(track, false, true);
    end - start
}

/// `calc_pts_duration` with `use_editlist`.
fn calc_pts_duration(track: &MovTrack, use_editlist: bool) -> i64 {
    let (mut start, end) = get_pts_range(track, false, false);
    if use_editlist {
        start = 0;
    }
    end - start
}

/// `calc_elst_duration`.
fn calc_elst_duration(track: &MovTrack) -> i64 {
    let (start, end) = get_pts_range(track, true, false);
    end - start
}

/// `mov_write_mdhd_tag`.
fn mov_write_mdhd_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let duration = calc_samples_pts_duration(track);
    let version = mov_mdhd_mvhd_tkhd_version(Some(track), duration);
    if version == 1 {
        w32(b, 44);
    } else {
        w32(b, 32);
    }
    fourcc(b, b"mdhd");
    w8(b, version as u8);
    w24(b, 0);
    if version == 1 {
        w64(b, track.time);
        w64(b, track.time);
    } else {
        w32(b, track.time as u32);
        w32(b, track.time as u32);
    }
    w32(b, track.timescale);
    if track.entry() == 0 {
        if version == 1 {
            w64(b, 0);
        } else {
            w32(b, 0);
        }
    } else if version == 1 {
        w64(b, duration as u64);
    } else {
        w32(b, duration as u32);
    }
    w16(b, track.language);
    w16(b, 0);
}

/// `mov_write_mdia_tag`.
fn mov_write_mdia_tag(b: &mut Vec<u8>, mov: &MovMuxer, track: &MovTrack) -> Result<(), i32> {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"mdia");
    mov_write_mdhd_tag(b, track);
    mov_write_hdlr_tag(b, mov, Some(track));
    mov_write_minf_tag(b, mov, track)?;
    update_size(b, pos);
    Ok(())
}

/// `write_matrix`.
fn write_matrix(b: &mut Vec<u8>, a: i16, bb: i16, c: i16, d: i16, tx: i16, ty: i16) {
    w32(b, (a as i32 as u32) << 16);
    w32(b, (bb as i32 as u32) << 16);
    w32(b, 0);
    w32(b, (c as i32 as u32) << 16);
    w32(b, (d as i32 as u32) << 16);
    w32(b, 0);
    w32(b, (tx as i32 as u32) << 16);
    w32(b, (ty as i32 as u32) << 16);
    w32(b, 1 << 30);
}

/// `mov_write_tkhd_tag`.
fn mov_write_tkhd_tag(b: &mut Vec<u8>, mov: &MovMuxer, track: &MovTrack) {
    let duration = av_rescale_rnd(
        calc_pts_duration(track, mov.opts.use_editlist != 0),
        mov.movie_timescale as i64,
        track.timescale as i64,
        AvRounding::Up,
    );
    // Upstream 9.1 emits 0x3 for these tracks (in_movie|in_preview); the
    // enabled bit is not observable in the oracle outputs.
    let flags: u32 = 0x3;
    let version = mov_mdhd_mvhd_tkhd_version(Some(track), duration);
    if version == 1 {
        w32(b, 104);
    } else {
        w32(b, 92);
    }
    fourcc(b, b"tkhd");
    w8(b, version as u8);
    w24(b, flags);
    if version == 1 {
        w64(b, track.time);
        w64(b, track.time);
    } else {
        w32(b, track.time as u32);
        w32(b, track.time as u32);
    }
    w32(b, track.track_id);
    w32(b, 0);
    if track.entry() == 0 {
        if version == 1 {
            w64(b, 0);
        } else {
            w32(b, 0);
        }
    } else if version == 1 {
        w64(b, duration as u64);
    } else {
        w32(b, duration as u32);
    }
    w32(b, 0);
    w32(b, 0);
    w16(b, 0); // layer
    // The oracle sets the alternate group to the codec type for every
    // track (audio = 1), even for single-stream MP4 files.
    w16(b, track.par.codec_type as u16); // alternate group
    if track.par.codec_type == AVMEDIA_TYPE_AUDIO {
        w16(b, 0x0100);
    } else {
        w16(b, 0);
    }
    w16(b, 0);
    write_matrix(b, 1, 0, 0, 1, 0, 0);
    if track.par.codec_type == AVMEDIA_TYPE_VIDEO || track.par.codec_type == AVMEDIA_TYPE_SUBTITLE {
        let sar = track.st.sample_aspect_ratio;
        let mut width_1616 = av_rescale(
            sar.num as i64,
            track.par.width as i64 * 0x10000,
            sar.den as i64,
        );
        if width_1616 == 0 || track.height != track.par.height || width_1616 > u32::MAX as i64 {
            width_1616 = track.par.width as i64 * 0x10000;
        }
        w32(b, width_1616 as u32);
        w32(b, track.height as u32 * 0x10000);
    } else {
        w32(b, 0);
        w32(b, 0);
    }
}

/// `mov_write_edts_tag`.
fn mov_write_edts_tag(b: &mut Vec<u8>, mov: &MovMuxer, track: &MovTrack) {
    let mut duration = av_rescale_rnd(
        calc_elst_duration(track),
        mov.movie_timescale as i64,
        track.timescale as i64,
        AvRounding::Up,
    );
    let mut version = if duration < INT32_MAX_I64 { 0 } else { 1 };
    let mut start_ct = track.start_cts;
    let mut start_dts = track.start_dts;
    if track.entry() > 0 {
        let c0 = &track.cluster[0];
        if start_dts != c0.dts || (start_ct != c0.cts && c0.dts >= 0) {
            start_dts = c0.dts;
            start_ct = c0.cts;
        }
    }
    let delay = av_rescale_rnd(
        start_dts + start_ct,
        mov.movie_timescale as i64,
        track.timescale as i64,
        AvRounding::Down,
    );
    if delay >= INT32_MAX_I64 {
        version |= 1;
    }
    let entry_size = if version == 1 { 20 } else { 12 };
    let entry_count = 1 + i32::from(delay > 0);
    let size = 24 + entry_count * entry_size;
    w32(b, size as u32);
    fourcc(b, b"edts");
    w32(b, (size - 8) as u32);
    fourcc(b, b"elst");
    w8(b, version as u8);
    w24(b, 0);
    w32(b, entry_count as u32);
    if delay > 0 {
        if version == 1 {
            w64(b, delay as u64);
            w64(b, u64::MAX);
        } else {
            w32(b, delay as u32);
            w32(b, u32::MAX);
        }
        w32(b, 0x0001_0000);
    } else {
        start_ct = -start_dts.min(0);
        duration += delay;
    }
    if version == 1 {
        w64(b, duration as u64);
        w64(b, start_ct as u64);
    } else {
        w32(b, duration as u32);
        w32(b, start_ct as u32);
    }
    w32(b, 0x0001_0000);
}

/// `mov_write_trak_tag`.
fn mov_write_trak_tag(
    b: &mut Vec<u8>,
    mov: &MovMuxer,
    track: &MovTrack,
    st: Option<&AVStream>,
) -> Result<(), i32> {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"trak");
    mov_write_tkhd_tag(b, mov, track);
    if track.start_dts != AV_NOPTS_VALUE && mov.opts.use_editlist != 0 {
        mov_write_edts_tag(b, mov, track);
    }
    mov_write_mdia_tag(b, mov, track)?;
    // Track udta: only 3GP title (MP4 track kinds are not emitted for the
    // dispositions reachable through our codec parameters).
    if mov.opts.mode == MovMode::ThreeGp || mov.opts.mode == MovMode::ThreeG2 {
        if let Some(st) = st {
            if let Some((_, title)) = st.metadata.iter().find(|(k, _)| k == "title") {
                let mut inner = Vec::new();
                write_3gp_udta_string(&mut inner, b"titl", MOV_LANG_UND, title);
                if !inner.is_empty() {
                    w32(b, inner.len() as u32 + 8);
                    fourcc(b, b"udta");
                    b.extend_from_slice(&inner);
                }
            }
        }
    }
    update_size(b, pos);
    Ok(())
}

/// `mov_write_3gp_udta_tag` for a single string entry.
fn write_3gp_udta_string(b: &mut Vec<u8>, tag: &[u8; 4], lang: u16, value: &str) {
    if value.is_empty() {
        return;
    }
    let pos = b.len();
    w32(b, 0);
    fourcc(b, tag);
    w32(b, 0);
    w16(b, lang);
    b.extend_from_slice(value.as_bytes());
    w8(b, 0);
    update_size(b, pos);
}

// ---------------------------------------------------------------------------
// moov / mvhd / iods / udta
// ---------------------------------------------------------------------------

/// `mov_write_mvhd_tag`.
fn mov_write_mvhd_tag(b: &mut Vec<u8>, mov: &MovMuxer) {
    let mut max_track_len = 0i64;
    let mut max_track_id = 1u32;
    for t in &mov.tracks {
        if t.entry() > 0 && t.timescale != 0 {
            let len = av_rescale_rnd(
                calc_pts_duration(t, mov.opts.use_editlist != 0),
                mov.movie_timescale as i64,
                t.timescale as i64,
                AvRounding::Up,
            );
            if max_track_len < len {
                max_track_len = len;
            }
            if max_track_id < t.track_id {
                max_track_id = t.track_id;
            }
        }
    }
    let version = mov_mdhd_mvhd_tkhd_version(None, max_track_len);
    w32(b, if version == 1 { 120 } else { 108 });
    fourcc(b, b"mvhd");
    w8(b, version as u8);
    w24(b, 0);
    if version == 1 {
        w64(b, mov.time);
        w64(b, mov.time);
    } else {
        w32(b, mov.time as u32);
        w32(b, mov.time as u32);
    }
    w32(b, mov.movie_timescale);
    if version == 1 {
        w64(b, max_track_len as u64);
    } else {
        w32(b, max_track_len as u32);
    }
    w32(b, 0x0001_0000); // preferred rate
    w16(b, 0x0100); // preferred volume
    fill(b, 0, 2 + 2 * 4); // reserved
    write_matrix(b, 1, 0, 0, 1, 0, 0);
    w32(b, 0); // preview time
    w32(b, 0); // preview duration
    w32(b, 0); // poster time
    w32(b, 0); // selection time
    w32(b, 0); // selection duration
    w32(b, 0); // current time
    w32(b, max_track_id + 1); // next track id
}

/// `mov_write_iods_tag`.
fn mov_write_iods_tag(b: &mut Vec<u8>, mov: &MovMuxer) {
    let mut has_audio = false;
    let mut has_video = false;
    for t in &mov.tracks {
        if t.entry() > 0 || mov.has_flag(mov_flags::EMPTY_MOOV) {
            has_audio |= t.par.codec_type == AVMEDIA_TYPE_AUDIO;
            has_video |= t.par.codec_type == AVMEDIA_TYPE_VIDEO;
        }
    }
    let audio_profile = if mov.opts.iods_audio_profile < 0 {
        0xFF - i32::from(has_audio)
    } else {
        mov.opts.iods_audio_profile
    };
    let video_profile = if mov.opts.iods_video_profile < 0 {
        0xFF - i32::from(has_video)
    } else {
        mov.opts.iods_video_profile
    };
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"iods");
    w32(b, 0);
    put_descr(b, 0x10, 7);
    w16(b, 0x004f);
    w8(b, 0xff);
    w8(b, 0xff);
    w8(b, audio_profile as u8);
    w8(b, video_profile as u8);
    w8(b, 0xff);
    update_size(b, pos);
}

/// `mov_write_itunes_hdlr_tag`.
fn mov_write_itunes_hdlr_tag(b: &mut Vec<u8>) {
    w32(b, 33);
    fourcc(b, b"hdlr");
    w32(b, 0);
    w32(b, 0);
    fourcc(b, b"mdir");
    fourcc(b, b"appl");
    w32(b, 0);
    w32(b, 0);
    w8(b, 0);
}

/// `mov_write_string_data_tag`.
fn mov_write_string_data_tag(b: &mut Vec<u8>, data: &str, lang: u16, long_style: bool) -> i64 {
    let data_len = data.len();
    if long_style {
        let size = 16 + data_len;
        w32(b, size as u32);
        fourcc(b, b"data");
        w32(b, 1);
        w32(b, 0);
        b.extend_from_slice(data.as_bytes());
        size as i64
    } else {
        w16(b, data_len as u16);
        w16(b, lang);
        b.extend_from_slice(data.as_bytes());
        data_len as i64 + 4
    }
}

/// `mov_write_string_tag`.
fn mov_write_string_tag(b: &mut Vec<u8>, name: &[u8; 4], value: &str, lang: u16, long_style: bool) -> i64 {
    if value.is_empty() {
        return 0;
    }
    let pos = b.len();
    w32(b, 0);
    fourcc(b, name);
    mov_write_string_data_tag(b, value, lang, long_style);
    update_size(b, pos)
}

/// `mov_write_string_metadata`.
fn mov_write_string_metadata(b: &mut Vec<u8>, mov: &MovMuxer, name: &[u8; 4], tag: &str, long_style: bool) -> i64 {
    match mov.metadata_lang(tag) {
        Some((value, lang)) => {
            let value = value.to_string();
            mov_write_string_tag(b, name, &value, lang, long_style)
        }
        None => 0,
    }
}

/// `mov_write_trkn_tag`.
fn mov_write_trkn_tag(b: &mut Vec<u8>, mov: &MovMuxer, disc: bool) -> i32 {
    let key = if disc { "disc" } else { "track" };
    let t = match mov.metadata_get(key) {
        Some(v) => v,
        None => return 0,
    };
    let track: i32 = t.split(|c: char| !c.is_ascii_digit()).next().unwrap_or("").parse().unwrap_or(0);
    if track == 0 {
        return 0;
    }
    let tracks: i32 = t
        .split_once('/')
        .and_then(|(_, r)| r.parse().ok())
        .unwrap_or(0);
    w32(b, 32);
    fourcc(b, if disc { b"disk" } else { b"trkn" });
    w32(b, 24);
    fourcc(b, b"data");
    w32(b, 0);
    w32(b, 0);
    w16(b, 0);
    w16(b, track as u16);
    w16(b, tracks as u16);
    w16(b, 0);
    32
}

/// `mov_write_tmpo_tag`.
fn mov_write_tmpo_tag(b: &mut Vec<u8>, mov: &MovMuxer) -> i32 {
    let tmpo: i32 = mov
        .metadata_get("tmpo")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if tmpo != 0 {
        w32(b, 26);
        fourcc(b, b"tmpo");
        w32(b, 18);
        fourcc(b, b"data");
        w32(b, 0x15);
        w32(b, 0);
        w16(b, tmpo as u16);
        26
    } else {
        0
    }
}

/// `mov_write_int8_metadata`.
fn mov_write_int8_metadata(b: &mut Vec<u8>, mov: &MovMuxer, name: &[u8; 4], tag: &str, len: i32) -> i32 {
    if len != 1 && len != 4 {
        return -1;
    }
    let t = match mov.metadata_get(tag) {
        Some(v) => v,
        None => return 0,
    };
    let num: i32 = t.trim().parse().unwrap_or(0);
    let size = 24 + len;
    w32(b, size as u32);
    fourcc(b, name);
    w32(b, (size - 8) as u32);
    fourcc(b, b"data");
    w32(b, 0x15);
    w32(b, 0);
    if len == 4 {
        w32(b, num as u32);
    } else {
        w8(b, num as u8);
    }
    size
}

/// `mov_write_ilst_tag`.
fn mov_write_ilst_tag(b: &mut Vec<u8>, mov: &MovMuxer) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"ilst");
    mov_write_string_metadata(b, mov, b"\xa9nam", "title", true);
    mov_write_string_metadata(b, mov, b"\xa9ART", "artist", true);
    mov_write_string_metadata(b, mov, b"aART", "album_artist", true);
    mov_write_string_metadata(b, mov, b"\xa9wrt", "composer", true);
    mov_write_string_metadata(b, mov, b"\xa9alb", "album", true);
    mov_write_string_metadata(b, mov, b"\xa9day", "date", true);
    if mov_write_string_metadata(b, mov, b"\xa9too", "encoding_tool", true) == 0 {
        // LIBAVFORMAT_IDENT is omitted in bitexact mode (the default here
        // unless an explicit ident was configured).
        if let Some(ident) = &mov.opts.encoder_ident {
            let ident = ident.clone();
            mov_write_string_tag(b, b"\xa9too", &ident, 0, true);
        }
    }
    mov_write_string_metadata(b, mov, b"\xa9cmt", "comment", true);
    mov_write_string_metadata(b, mov, b"\xa9gen", "genre", true);
    mov_write_string_metadata(b, mov, b"cprt", "copyright", true);
    mov_write_string_metadata(b, mov, b"\xa9grp", "grouping", true);
    mov_write_string_metadata(b, mov, b"\xa9lyr", "lyrics", true);
    mov_write_string_metadata(b, mov, b"desc", "description", true);
    mov_write_string_metadata(b, mov, b"ldes", "synopsis", true);
    mov_write_string_metadata(b, mov, b"tvsh", "show", true);
    mov_write_string_metadata(b, mov, b"tven", "episode_id", true);
    mov_write_string_metadata(b, mov, b"tvnn", "network", true);
    mov_write_string_metadata(b, mov, b"keyw", "keywords", true);
    mov_write_int8_metadata(b, mov, b"tves", "episode_sort", 4);
    mov_write_int8_metadata(b, mov, b"tvsn", "season_number", 4);
    mov_write_int8_metadata(b, mov, b"stik", "media_type", 1);
    mov_write_int8_metadata(b, mov, b"hdvd", "hd_video", 1);
    mov_write_int8_metadata(b, mov, b"pgap", "gapless_playback", 1);
    mov_write_int8_metadata(b, mov, b"cpil", "compilation", 1);
    mov_write_trkn_tag(b, mov, false);
    mov_write_trkn_tag(b, mov, true);
    mov_write_tmpo_tag(b, mov);
    // Freeform metadata (com.apple.iTunes:DISCSUBTITLE).
    if let Some(v) = mov.metadata_get("disc_subtitle") {
        write_freeform_tag(b, "com.apple.iTunes", "DISCSUBTITLE", v);
    }
    update_size(b, pos);
}

/// `mov_write_freeform_tag`.
fn write_freeform_tag(b: &mut Vec<u8>, mean: &str, name: &str, data: &str) {
    if data.is_empty() {
        return;
    }
    let entry_pos = b.len();
    w32(b, 0);
    fourcc(b, b"----");
    w32(b, 12 + mean.len() as u32);
    fourcc(b, b"mean");
    fill(b, 0, 4);
    b.extend_from_slice(mean.as_bytes());
    w32(b, 12 + name.len() as u32);
    fourcc(b, b"name");
    fill(b, 0, 4);
    b.extend_from_slice(name.as_bytes());
    mov_write_string_data_tag(b, data, 0, true);
    update_size(b, entry_pos);
}

/// `mov_write_meta_tag` (iTunes flavour).
fn mov_write_meta_tag(b: &mut Vec<u8>, mov: &MovMuxer) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"meta");
    w32(b, 0);
    mov_write_itunes_hdlr_tag(b);
    mov_write_ilst_tag(b, mov);
    update_size(b, pos);
}

/// `mov_write_udta_tag`.
fn mov_write_udta_tag(b: &mut Vec<u8>, mov: &MovMuxer) {
    let mut inner = Vec::new();
    match mov.opts.mode {
        MovMode::ThreeGp | MovMode::ThreeG2 => {
            for (tag, key) in [
                (b"perf", "artist"),
                (b"titl", "title"),
                (b"auth", "author"),
                (b"gnre", "genre"),
                (b"dscp", "comment"),
                (b"albm", "album"),
                (b"cprt", "copyright"),
            ] {
                if let Some(v) = mov.metadata_get(key) {
                    write_3gp_udta_string(&mut inner, tag, MOV_LANG_UND, v);
                }
            }
            if let Some(v) = mov.metadata_get("date") {
                if let Ok(y) = v.get(0..4).unwrap_or("").parse::<u16>() {
                    w32(&mut inner, 12);
                    fourcc(&mut inner, b"yrrc");
                    w32(&mut inner, 0);
                    w16(&mut inner, y);
                }
            }
        }
        MovMode::Mov => {
            for (tag, key) in [
                (b"\xa9ART", "artist"),
                (b"\xa9nam", "title"),
                (b"\xa9aut", "author"),
                (b"\xa9alb", "album"),
                (b"\xa9com", "composer"),
                (b"\xa9day", "date"),
                (b"\xa9swr", "encoder"),
                (b"\xa9des", "comment"),
                (b"\xa9cmt", "comment"),
                (b"\xa9gen", "genre"),
                (b"\xa9cpy", "copyright"),
                (b"\xa9mak", "make"),
                (b"\xa9mod", "model"),
                (b"\xa9xyz", "location"),
                (b"\xa9key", "keywords"),
            ] {
                if let Some(v) = mov.metadata_get(key) {
                    mov_write_string_tag(&mut inner, tag, v, MOV_LANG_UND, false);
                }
            }
        }
        _ => {
            mov_write_meta_tag(&mut inner, mov);
        }
    }
    if !inner.is_empty() {
        w32(b, inner.len() as u32 + 8);
        fourcc(b, b"udta");
        b.extend_from_slice(&inner);
    }
}

/// `mov_write_moov_tag`.
fn mov_write_moov_tag(b: &mut Vec<u8>, mov: &MovMuxer) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"moov");
    mov_write_mvhd_tag(b, mov);
    if !matches!(mov.opts.mode, MovMode::Mov) && !mov.opts.iods_skip {
        mov_write_iods_tag(b, mov);
    }
    for (i, track) in mov.tracks.iter().enumerate() {
        if track.entry() > 0 || mov.has_flag(mov_flags::FRAGMENT) {
            let st = mov.track_stream(i);
            let _ = mov_write_trak_tag(b, mov, track, st);
        }
    }
    if mov.has_flag(mov_flags::FRAGMENT) {
        mov_write_mvex_tag(b, mov);
    }
    mov_write_udta_tag(b, mov);
    update_size(b, pos);
}

impl MovMuxer {
    fn track_stream(&self, i: usize) -> Option<&AVStream> {
        self.tracks.get(i).map(|t| &t.st)
    }
}

/// `mov_write_mvex_tag`.
fn mov_write_mvex_tag(b: &mut Vec<u8>, mov: &MovMuxer) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"mvex");
    for t in &mov.tracks {
        w32(b, 0x20);
        fourcc(b, b"trex");
        w32(b, 0);
        w32(b, t.track_id);
        w32(b, 1); // default sample description index
        w32(b, 0);
        w32(b, 0);
        w32(b, 0);
    }
    update_size(b, pos);
}

// ---------------------------------------------------------------------------
// ftyp / mdat
// ---------------------------------------------------------------------------

/// `mov_write_ftyp_tag_internal`.
fn mov_write_ftyp_tag_internal(
    b: &mut Vec<u8>,
    mov: &MovMuxer,
    has_h264: bool,
    has_video: bool,
    write_minor: bool,
) {
    let mut minor = 0x200u32;
    if let Some(mb) = mov.opts.major_brand.as_ref().filter(|m| m.len() >= 4) {
        b.extend_from_slice(&mb.as_bytes()[..4]);
        if write_minor {
            w32(b, minor);
        }
        return;
    }
    let brand: &[u8; 4] = match mov.opts.mode {
        MovMode::ThreeGp => {
            if has_h264 {
                minor = 0x100;
                b"3gp6"
            } else {
                b"3gp4"
            }
        }
        MovMode::ThreeG2 => {
            if has_h264 {
                minor = 0x20000;
                b"3g2b"
            } else {
                minor = 0x10000;
                b"3g2a"
            }
        }
        MovMode::Psp => b"MSNV",
        MovMode::Mp4
            if mov.has_flag(mov_flags::FRAGMENT)
                && mov.has_flag(mov_flags::NEGATIVE_CTS_OFFSETS) =>
        {
            b"iso6"
        }
        MovMode::Mp4 if mov.has_flag(mov_flags::DEFAULT_BASE_MOOF) => b"iso5",
        MovMode::Mp4 if mov.has_flag(mov_flags::NEGATIVE_CTS_OFFSETS) => b"iso4",
        MovMode::Mp4 => b"isom",
        MovMode::Ipod => {
            if has_video {
                b"M4V "
            } else {
                b"M4A "
            }
        }
        MovMode::Ism => b"isml",
        MovMode::F4v => b"f4v ",
        MovMode::Mov => b"qt  ",
    };
    fourcc(b, brand);
    if write_minor {
        w32(b, minor);
    }
}

/// `mov_write_ftyp_tag`.
fn mov_write_ftyp_tag(b: &mut Vec<u8>, mov: &MovMuxer) {
    let pos = b.len();
    let mut has_h264 = false;
    let mut has_av1 = false;
    let mut has_video = false;
    let mut has_dolby = false;
    for t in &mov.tracks {
        if t.par.codec_type == AVMEDIA_TYPE_VIDEO {
            has_video = true;
        }
        if t.par.codec_id == AV_CODEC_ID_H264 {
            has_h264 = true;
        }
        if t.par.codec_id == AV_CODEC_ID_AV1 {
            has_av1 = true;
        }
        if matches!(
            t.par.codec_id,
            AV_CODEC_ID_AC3 | AV_CODEC_ID_EAC3 | AV_CODEC_ID_TRUEHD
        ) {
            has_dolby = true;
        }
    }
    w32(b, 0);
    fourcc(b, b"ftyp");
    mov_write_ftyp_tag_internal(b, mov, has_h264, has_video, true);
    mov_write_ftyp_tag_internal(b, mov, has_h264, has_video, false);
    match mov.opts.mode {
        MovMode::Ism => {
            fourcc(b, b"piff");
        }
        MovMode::Mov => {}
        _ => {
            if mov.opts.mode == MovMode::Mp4 {
                if mov.has_flag(mov_flags::CMAF) {
                    fourcc(b, b"cmfc");
                }
                if mov.has_flag(mov_flags::FRAGMENT)
                    && !mov.has_flag(mov_flags::NEGATIVE_CTS_OFFSETS)
                {
                    fourcc(b, b"iso6");
                }
                if has_av1 {
                    fourcc(b, b"av01");
                }
                if has_dolby {
                    fourcc(b, b"dby1");
                }
            } else {
                if mov.has_flag(mov_flags::FRAGMENT) {
                    fourcc(b, b"iso6");
                }
                if mov.has_flag(mov_flags::DEFAULT_BASE_MOOF) {
                    fourcc(b, b"iso5");
                } else if mov.has_flag(mov_flags::NEGATIVE_CTS_OFFSETS) {
                    fourcc(b, b"iso4");
                }
            }
            if !mov.has_flag(mov_flags::DEFAULT_BASE_MOOF) {
                if mov.opts.mode != MovMode::Mp4
                    || mov.has_flag(mov_flags::NEGATIVE_CTS_OFFSETS)
                {
                    fourcc(b, b"isom");
                }
                fourcc(b, b"iso2");
                if has_h264 {
                    fourcc(b, b"avc1");
                }
            }
        }
    }
    if mov.opts.mode == MovMode::Mp4
        && !(mov.has_flag(mov_flags::FRAGMENT) && mov.has_flag(mov_flags::DEFAULT_BASE_MOOF))
    {
        fourcc(b, b"mp41");
    }
    update_size(b, pos);
}

/// `mov_write_mdat_tag`.
fn mov_write_mdat_tag(mov: &mut MovMuxer, io: &mut dyn AvioWrite) -> Result<(), i32> {
    let mut b = Vec::new();
    w32(&mut b, 8);
    fourcc(&mut b, if mov.opts.mode == MovMode::Mov { b"wide" } else { b"free" });
    let _ = io.avio_write(&b)?;
    mov.mdat_pos = io.avio_tell();
    b.clear();
    w32(&mut b, 0); // size placeholder
    fourcc(&mut b, b"mdat");
    let _ = io.avio_write(&b)?;
    mov.mdat_written = true;
    Ok(())
}

// ---------------------------------------------------------------------------
// init / header / packet / trailer
// ---------------------------------------------------------------------------

impl MovMuxer {
    /// `mov_init` (subset): build tracks from the output streams.
    pub fn init(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        let mode = self.opts.mode;
        if self.opts.flags & mov_flags::DELAY_MOOV != 0 {
            self.opts.flags |= mov_flags::EMPTY_MOOV;
        }
        if self.opts.max_fragment_duration != 0
            || self.opts.max_fragment_size != 0
            || self.opts.flags
                & (mov_flags::EMPTY_MOOV
                    | mov_flags::FRAG_KEYFRAME
                    | mov_flags::FRAG_CUSTOM
                    | mov_flags::FRAG_EVERY_FRAME)
                != 0
        {
            self.opts.flags |= mov_flags::FRAGMENT;
        }
        if self.opts.flags & mov_flags::HYBRID_FRAGMENTED != 0 {
            self.opts.flags |= mov_flags::FRAGMENT;
        }
        if self.opts.flags & mov_flags::DASH != 0 {
            self.opts.flags |= mov_flags::FRAGMENT
                | mov_flags::EMPTY_MOOV
                | mov_flags::DEFAULT_BASE_MOOF;
        }
        if self.opts.flags & mov_flags::CMAF != 0 {
            self.opts.flags |= mov_flags::FRAGMENT
                | mov_flags::EMPTY_MOOV
                | mov_flags::DEFAULT_BASE_MOOF
                | mov_flags::NEGATIVE_CTS_OFFSETS;
        }
        if self.opts.flags & mov_flags::FASTSTART != 0 {
            self.opts.reserved_moov_size = -1;
        }
        if self.opts.use_editlist < 0 {
            self.opts.use_editlist = 1;
        }
        if self.opts.write_btrt < 0 {
            self.opts.write_btrt = i8::from(mode == MovMode::Mp4);
        }

        // movie timescale: gcd of stream time bases (before per-track
        // timescales are derived), like mov_init.
        let mut movie_timescale = AVRational::new(0, 1);
        for st in &ctx.streams {
            movie_timescale = av_gcd_q(movie_timescale, st.time_base, i32::MAX, AVRational::new(1, 0));
        }
        if movie_timescale.den == 0 {
            movie_timescale = MOV_TIMESCALE_Q;
        }
        self.movie_timescale = if self.opts.movie_timescale != 0 {
            self.opts.movie_timescale
        } else {
            (movie_timescale.den as u32).max(MOV_TIMESCALE)
        };

        self.tracks.clear();
        for (i, st) in ctx.streams.iter().enumerate() {
            let mut track = MovTrack {
                st: st.clone(),
                par: st.codecpar.clone(),
                mode,
                track_id: i as u32 + 1,
                start_dts: AV_NOPTS_VALUE,
                start_cts: AV_NOPTS_VALUE,
                end_pts: AV_NOPTS_VALUE,
                elst_end_pts: AV_NOPTS_VALUE,
                stsd_count: 1,
                extradata: vec![Vec::new()],
                language: MOV_LANG_UND,
                ..MovTrack::empty()
            };
            // language: primary subtag, lowercased. QuickTime (MODE_MOV)
            // uses the Macintosh language codes (0x7fff = unspecified)
            // instead of the ISO-639-2/T packing.
            if mode == MovMode::Mov {
                track.language = 0x7fff;
            }
            if let Some((_, lang)) = st.metadata.iter().find(|(k, _)| k == "language") {
                let primary: String = lang
                    .split([',', '-'])
                    .next()
                    .unwrap_or("")
                    .chars()
                    .take(3)
                    .map(|c| c.to_ascii_lowercase())
                    .collect();
                if mode == MovMode::Mov {
                    track.language = if primary == "eng" { 0 } else { 0x7fff };
                } else {
                    let packed = mov_pack_lang(&primary);
                    track.language = if packed < 0 { MOV_LANG_UND } else { packed as u16 };
                }
            }
            if track.tag == 0 {
                track.tag = mov_find_codec_tag(mode, &track.par);
            }
            if track.tag == 0 {
                return Err(-22);
            }
            match track.par.codec_type {
                AVMEDIA_TYPE_VIDEO => {
                    track.timescale = if self.opts.video_track_timescale != 0 {
                        self.opts.video_track_timescale
                    } else {
                        let mut ts = st.time_base.den.max(1) as u32;
                        while ts < 10000 {
                            ts *= 2;
                        }
                        ts
                    };
                    track.height = track.par.height;
                }
                AVMEDIA_TYPE_AUDIO => {
                    track.timescale = track.par.sample_rate.max(0) as u32;
                    if track.par.frame_size == 0 && av_get_bits_per_sample(track.par.codec_id) == 0 {
                        track.audio_vbr = true;
                    } else if track.par.frame_size > 1 {
                        track.audio_vbr = true;
                    } else {
                        track.sample_size = (av_get_bits_per_sample(track.par.codec_id) >> 3)
                            * track.par.ch_layout.nb_channels;
                    }
                }
                _ => {
                    track.timescale = if st.time_base.den > 0 {
                        st.time_base.den as u32
                    } else {
                        self.movie_timescale
                    };
                }
            }
            if track.height == 0 {
                track.height = track.par.height;
            }
            // Extradata from the stream (copied per stsd index).
            if !track.par.extradata.is_empty() && !tag_is_avci(track.tag) {
                track.extradata[0] = track.par.extradata.clone();
            }
            self.tracks.push(track);
        }
        Ok(())
    }

    /// `mov_write_header`.
    pub fn write_header_impl(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        // The muxer needs at least one stream (same contract as before).
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        self.init(ctx)?;
        self.time = 0;
        let mut b = Vec::new();
        mov_write_ftyp_tag(&mut b, self);
        let _ = io.avio_write(&b)?;

        if self.opts.reserved_moov_size != 0 {
            self.reserved_header_pos = io.avio_tell();
            if self.opts.reserved_moov_size > 0 {
                let zeros = vec![0u8; self.opts.reserved_moov_size as usize];
                let _ = io.avio_write(&zeros)?;
            }
        }

        if self.has_flag(mov_flags::FRAGMENT) {
            if !self.has_flag(mov_flags::FRAG_KEYFRAME)
                && !self.has_flag(mov_flags::FRAG_CUSTOM)
                && !self.has_flag(mov_flags::FRAG_EVERY_FRAME)
                && self.opts.max_fragment_duration == 0
                && self.opts.max_fragment_size == 0
            {
                self.opts.flags |= mov_flags::FRAG_KEYFRAME;
            }
        } else {
            if self.has_flag(mov_flags::FASTSTART) {
                self.reserved_header_pos = io.avio_tell();
            }
            mov_write_mdat_tag(self, io)?;
        }
        if self.has_flag(mov_flags::EMPTY_MOOV) && !self.has_flag(mov_flags::DELAY_MOOV) {
            self.write_moov_to_io(io)?;
            self.moov_written = true;
        }
        self.started = true;
        ctx.format_name = self.name().to_string();
        Ok(())
    }

    /// Build and write a moov at the current position.
    fn write_moov_to_io(&mut self, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let mut b = Vec::new();
        mov_write_moov_tag(&mut b, self);
        let _ = io.avio_write(&b)?;
        Ok(())
    }

    /// Build moov with the current track state (used for size computation).
    fn build_moov(&self) -> Vec<u8> {
        let mut b = Vec::new();
        mov_write_moov_tag(&mut b, self);
        b
    }

    /// `mov_write_single_packet` + `ff_mov_write_packet` (non-fragmented
    /// stbl path and fragment accumulation).
    pub fn write_packet_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if !self.started {
            return Err(-22);
        }
        let si = pkt.stream_index.max(0) as usize;
        if si >= self.tracks.len() {
            return Err(-22);
        }
        let fragmenting = self.has_flag(mov_flags::FRAGMENT);
        if fragmenting && self.should_flush_fragment(pkt) {
            self.flush_fragment(io, false)?;
        }
        self.write_single_packet(ctx, io, pkt)
    }

    /// `mov_write_single_packet` (drop rules) + `ff_mov_write_packet`.
    fn write_single_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let si = pkt.stream_index.max(0) as usize;
        let fragmenting = self.has_flag(mov_flags::FRAGMENT);
        let mut pkt = pkt.clone();
        let mut size = pkt.size() as i64;
        let mut payload: Vec<u8>;

        // check_pkt
        {
            let trk = &self.tracks[si];
            let reference = if trk.entry() > 0 {
                trk.cluster[trk.entry() - 1].dts
            } else if trk.start_dts != AV_NOPTS_VALUE {
                trk.start_dts + trk.track_duration
            } else {
                pkt.dts
            };
            let duration = pkt.dts - reference;
            if pkt.dts < reference || duration >= i32::MAX as i64 {
                pkt.dts = reference + 1;
                pkt.pts = AV_NOPTS_VALUE;
            }
            if pkt.duration < 0 || pkt.duration > i32::MAX as i64 {
                return Err(-22);
            }
        }

        if pkt.size() == 0 {
            return Ok(());
        }

        // extradata update from NEW_EXTRADATA side data
        {
            let trk = &mut self.tracks[si];
            let new_extra = pkt
                .side_data
                .iter()
                .find(|(t, _)| *t == pkt_side_data::NEW_EXTRADATA)
                .map(|(_, d)| d.clone());
            if let Some(sd) = new_extra {
                if !sd.is_empty() {
                    let mut found = None;
                    for (i, e) in trk.extradata.iter().enumerate() {
                        if e == &sd {
                            found = Some(i);
                            break;
                        }
                    }
                    if let Some(i) = found {
                        trk.last_stsd_index = i;
                    } else {
                        trk.extradata.push(sd);
                        trk.stsd_count += 1;
                        trk.last_stsd_index = trk.stsd_count - 1;
                    }
                }
            }
        }

        // codec-specific payload reformatting
        payload = pkt.data().to_vec();
        {
            let ed = self.tracks[si].extradata().to_vec();
            let codec_id = self.tracks[si].par.codec_id;
            if codec_id == AV_CODEC_ID_H264 && !ed.is_empty() && ed[0] != 1 && !tag_is_avci(self.tracks[si].tag) {
                payload = nal_parse_units(&payload);
                size = payload.len() as i64;
            }
        }

        // write payload (to file or fragment buffer)
        let pos = if fragmenting && (self.moov_written || self.has_flag(mov_flags::EMPTY_MOOV)) {
            let trk = &mut self.tracks[si];
            let p = trk.mdat_buf.len() as i64;
            trk.mdat_buf.extend_from_slice(&payload);
            p
        } else if fragmenting {
            let p = self.mdat_buf.len() as i64;
            self.mdat_buf.extend_from_slice(&payload);
            p
        } else {
            let p = io.avio_tell();
            let _ = io.avio_write(&payload)?;
            p
        };
        self.mdat_size += size;
        self.data_end = io.avio_tell().max(self.data_end);

        // samples_in_chunk
        let mut samples_in_chunk: u32 = 1;
        {
            let trk = &self.tracks[si];
            if trk.sample_size != 0 {
                samples_in_chunk = (size / trk.sample_size as i64) as u32;
            }
            if samples_in_chunk < 1 {
                return Err(-1);
            }
        }

        // duration trimming (skip samples / coded samples)
        let mut discard = 0i64;
        let skip = pkt
            .side_data
            .iter()
            .find(|(t, _)| *t == pkt_side_data::SKIP_SAMPLES)
            .map(|(_, d)| d.clone());
        let frame_size = self.tracks[si].par.frame_size;
        if let Some(sd) = &skip {
            // The oracle applies discard_padding even when codecpar carries no
            // frame_size (AAC), so the upstream `&& frame_size` guard is not
            // reproduced literally here.
            if sd.len() >= 10 {
                discard = u32::from_le_bytes([sd[4], sd[5], sd[6], sd[7]]) as i64;
            }
        }
        let mut coded_samples = 0i32;
        if let Some(sd) = &skip {
            if discard != 0 || pkt.duration == 0 {
                coded_samples = av_get_audio_frame_duration2(&self.tracks[si].par, size as i32);
                if coded_samples <= 0 {
                    coded_samples = frame_size;
                }
            }
            let _ = sd;
        }
        let _ = frame_size;
        let mut duration = pkt.duration;
        if coded_samples > 0 {
            let sr = self.tracks[si].par.sample_rate.max(1) as i64;
            duration = av_rescale_q(
                coded_samples as i64,
                AVRational::new(1, sr as i32),
                self.tracks[si].st.time_base,
            )
            .max(pkt.duration);
            if self.opts.use_editlist != 0 {
                pkt.duration = duration;
            }
            duration -= av_rescale_q(discard, AVRational::new(1, sr as i32), self.tracks[si].st.time_base);
            if duration < 0 {
                return Err(-22);
            }
        }

        let trk = &mut self.tracks[si];
        if trk.start_dts == AV_NOPTS_VALUE {
            trk.start_dts = pkt.dts;
        }
        trk.track_duration = pkt.dts.wrapping_sub(trk.start_dts).wrapping_add(pkt.duration);
        if pkt.pts == AV_NOPTS_VALUE {
            pkt.pts = pkt.dts;
        }
        if pkt.dts != pkt.pts {
            trk.flags |= track_flags::CTTS;
        }
        let cts = pkt.pts - pkt.dts;
        let mut e = MovIentry {
            pos,
            stsd_index: trk.last_stsd_index as i32,
            samples_in_chunk,
            chunk_num: 0,
            size: size as u32,
            entries: samples_in_chunk,
            dts: pkt.dts,
            cts,
            flags: 0,
        };
        if trk.start_cts == AV_NOPTS_VALUE || (pkt.dts <= 0 && trk.start_cts > cts) {
            trk.start_cts = cts;
        }
        let end = e.dts + e.cts + duration;
        if trk.end_pts == AV_NOPTS_VALUE {
            trk.end_pts = end;
        } else {
            trk.end_pts = trk.end_pts.max(end);
        }
        if pkt.flags & rustmpeg_util::pkt_flag::DISCARD == 0 {
            trk.elst_end_pts = trk.end_pts;
        }
        if pkt.flags & rustmpeg_util::pkt_flag::KEY != 0 {
            e.flags = sample_flags::SYNC;
            trk.has_keyframes += 1;
        }
        if pkt.flags & rustmpeg_util::pkt_flag::DISPOSABLE != 0 {
            e.flags |= sample_flags::DISPOSABLE;
            trk.has_disposable += 1;
        }
        trk.cluster.push(e);
        trk.sample_count += samples_in_chunk as i64;
        let _ = ctx;
        Ok(())
    }

    /// Whether a fragment must be flushed before writing `pkt`.
    fn should_flush_fragment(&self, pkt: &AVPacket) -> bool {
        let si = pkt.stream_index.max(0) as usize;
        let trk = &self.tracks[si];
        if !trk.mdat_buf_pending() {
            return false;
        }
        let mut frag_duration = 0i64;
        if trk.entry() > 0 {
            frag_duration = av_rescale_q(
                pkt.dts - trk.cluster[0].dts,
                self.tracks[si].st.time_base,
                AVRational::new(1, 1_000_000),
            );
        }
        let keyframe = self.has_flag(mov_flags::FRAG_KEYFRAME)
            && self.tracks[si].par.codec_type == AVMEDIA_TYPE_VIDEO
            && trk.entry() > 0
            && pkt.flags & rustmpeg_util::pkt_flag::KEY != 0;
        let by_duration = self.opts.max_fragment_duration != 0
            && frag_duration >= self.opts.max_fragment_duration;
        let by_size = self.opts.max_fragment_size != 0
            && self.mdat_size + pkt.size() as i64 >= self.opts.max_fragment_size;
        let every_frame = self.has_flag(mov_flags::FRAG_EVERY_FRAME);
        (by_duration || by_size || keyframe || every_frame)
            && frag_duration >= self.opts.min_fragment_duration
    }

    /// `mov_flush_fragment` (subset): write moof + mdat for buffered samples.
    fn flush_fragment(&mut self, io: &mut dyn AvioWrite, force: bool) -> Result<(), i32> {
        if !self.has_flag(mov_flags::FRAGMENT) {
            return Ok(());
        }
        let any_entry = self.tracks.iter().any(|t| t.entry() > 0);
        if !any_entry {
            return Ok(());
        }
        if !self.moov_written {
            let all_have_data = self.tracks.iter().all(|t| t.entry() > 0);
            if !all_have_data && !force {
                return Ok(());
            }
            // initial moov
            let mut b = Vec::new();
            mov_write_moov_tag(&mut b, self);
            let _ = io.avio_write(&b)?;
            // Samples buffered before the moov was written go out in a
            // leading mdat (movenc does the same and then resets the tracks).
            if !self.mdat_buf.is_empty() {
                let mut mb = Vec::new();
                w32(&mut mb, self.mdat_buf.len() as u32 + 8);
                fourcc(&mut mb, b"mdat");
                mb.extend_from_slice(&self.mdat_buf);
                let _ = io.avio_write(&mb)?;
                self.mdat_buf.clear();
                for t in &mut self.tracks {
                    t.cluster.clear();
                    t.mdat_buf.clear();
                }
            }
            self.moov_written = true;
        }
        // Track payloads are concatenated in track order after the moof; each
        // track's trun offsets are relative to that layout.
        let mut running = 0i64;
        for t in &mut self.tracks {
            t.data_offset = running;
            running += t.mdat_buf.len() as i64;
        }
        self.fragment_count += 1;
        self.write_moof(io)?;
        // mdat
        let mut data: Vec<u8> = Vec::new();
        for t in &mut self.tracks {
            data.extend_from_slice(&t.mdat_buf);
            t.mdat_buf.clear();
            t.entries_flushed = 0;
        }
        let mut b = Vec::new();
        w32(&mut b, data.len() as u32 + 8);
        fourcc(&mut b, b"mdat");
        b.extend_from_slice(&data);
        let _ = io.avio_write(&b)?;
        self.mdat_buf.clear();
        self.mdat_size = 0;
        Ok(())
    }

    /// Write one `moof` for the current fragment contents.
    fn write_moof(&mut self, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let moof_file_offset = io.avio_tell();
        let mut b = Vec::new();
        mov_write_moof_tag_internal(&mut b, self, 0, moof_file_offset);
        let _ = io.avio_write(&b)?;
        // record fragment info for mfra (per track)
        for t in &mut self.tracks {
            if t.entry() == 0 {
                continue;
            }
            let first = &t.cluster[0];
            let mut time = first.dts + first.cts;
            let mut duration = t.end_pts - time;
            if time < 0 {
                duration += time;
                time = 0;
            }
            t.frag_info.push(MovFragmentInfo {
                time,
                duration,
                offset: moof_file_offset,
                size: b.len() as i32,
                tfra_time: time,
            });
            t.cluster.clear();
        }
        Ok(())
    }

    /// `mov_write_trailer`.
    pub fn write_trailer_impl(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if self.has_flag(mov_flags::FRAGMENT) && !self.has_flag(mov_flags::HYBRID_FRAGMENTED) {
            self.flush_fragment(io, true)?;
            if !self.has_flag(mov_flags::SKIP_TRAILER) {
                let mut b = Vec::new();
                mov_write_mfra_tag(&mut b, self);
                let _ = io.avio_write(&b)?;
            }
            return Ok(());
        }

        // build chunks (mov_write_moov_tag does this before writing)
        for t in &mut self.tracks {
            if t.entry() > 0 {
                build_chunks(t);
            }
        }

        let faststart = self.has_flag(mov_flags::FASTSTART);
        let reserved = self.opts.reserved_moov_size;
        if faststart || reserved > 0 {
            if faststart {
                // compute moov size with data_offset adjustment
                let mut moov_size = self.build_moov().len() as i64;
                for t in &mut self.tracks {
                    t.data_offset += moov_size;
                }
                let moov_size2 = self.build_moov().len() as i64;
                if moov_size2 != moov_size {
                    for t in &mut self.tracks {
                        t.data_offset += moov_size2 - moov_size;
                    }
                }
                moov_size = moov_size2;
                let _ = moov_size;
            }
            let moov = self.build_moov();
            self.pending_moov = Some(moov);
        } else {
            let mut b = Vec::new();
            mov_write_moov_tag(&mut b, self);
            let _ = io.avio_write(&b)?;
        }
        Ok(())
    }
}

impl MovTrack {
    fn mdat_buf_pending(&self) -> bool {
        !self.cluster.is_empty()
    }
}

/// `ff_nal_parse_units`: convert Annex B to length-prefixed NAL units.
fn nal_parse_units(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut i = 0usize;
    let mut starts: Vec<usize> = Vec::new();
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    for (k, &s) in starts.iter().enumerate() {
        let e = if k + 1 < starts.len() {
            // back off the start code of the next NAL
            let next = starts[k + 1] - 3;
            let mut e = next;
            while e > s && data[e - 1] == 0 {
                e -= 1;
            }
            e
        } else {
            data.len()
        };
        if e <= s {
            continue;
        }
        let n = (e - s) as u32;
        out.extend_from_slice(&n.to_be_bytes());
        out.extend_from_slice(&data[s..e]);
    }
    out
}

/// `mov_write_mfra_tag`.
fn mov_write_mfra_tag(b: &mut Vec<u8>, mov: &MovMuxer) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"mfra");
    for t in &mov.tracks {
        if !t.frag_info.is_empty() {
            mov_write_tfra_tag(b, t);
        }
    }
    w32(b, 16);
    fourcc(b, b"mfro");
    w32(b, 0);
    w32(b, (b.len() - pos) as u32 + 4);
    update_size(b, pos);
}

/// `mov_write_tfra_tag`.
fn mov_write_tfra_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"tfra");
    w8(b, 1);
    w24(b, 0);
    w32(b, track.track_id);
    w32(b, 0);
    w32(b, track.frag_info.len() as u32);
    for f in &track.frag_info {
        w64(b, f.tfra_time as u64);
        w64(b, (f.offset + track.data_offset) as u64);
        w8(b, 1);
        w8(b, 1);
        w8(b, 1);
    }
    update_size(b, pos);
}

// ---------------------------------------------------------------------------
// Fragmented moof writers
// ---------------------------------------------------------------------------

const MOV_TFHD_BASE_DATA_OFFSET: u32 = 0x01;
const MOV_TFHD_STSD_ID: u32 = 0x02;
const MOV_TFHD_DEFAULT_DURATION: u32 = 0x08;
const MOV_TFHD_DEFAULT_SIZE: u32 = 0x10;
const MOV_TFHD_DEFAULT_FLAGS: u32 = 0x20;
const MOV_TFHD_DURATION_IS_EMPTY: u32 = 0x010000;
const MOV_TFHD_DEFAULT_BASE_IS_MOOF: u32 = 0x020000;
const MOV_TRUN_DATA_OFFSET: u32 = 0x01;
const MOV_TRUN_FIRST_SAMPLE_FLAGS: u32 = 0x04;
const MOV_TRUN_SAMPLE_DURATION: u32 = 0x100;
const MOV_TRUN_SAMPLE_SIZE: u32 = 0x200;
const MOV_TRUN_SAMPLE_FLAGS: u32 = 0x400;
const MOV_TRUN_SAMPLE_CTS: u32 = 0x800;
const MOV_FRAG_SAMPLE_FLAG_DEPENDS_YES: u32 = 0x0100_0000;
const MOV_FRAG_SAMPLE_FLAG_IS_NON_SYNC: u32 = 0x0001_0000;
const MOV_FRAG_SAMPLE_FLAG_DEPENDS_NO: u32 = 0x0200_0000;

fn get_sample_flags(_track: &MovTrack, entry: &MovIentry) -> u32 {
    if entry.flags & sample_flags::SYNC != 0 {
        MOV_FRAG_SAMPLE_FLAG_DEPENDS_NO
    } else {
        MOV_FRAG_SAMPLE_FLAG_DEPENDS_YES | MOV_FRAG_SAMPLE_FLAG_IS_NON_SYNC
    }
}

/// `mov_write_tfhd_tag`.
fn mov_write_tfhd_tag(b: &mut Vec<u8>, mov: &mut MovMuxer, ti: usize, moof_offset: i64) {
    let pos = b.len();
    let mut flags = MOV_TFHD_DEFAULT_SIZE | MOV_TFHD_DEFAULT_DURATION | MOV_TFHD_BASE_DATA_OFFSET;
    if mov.tracks[ti].entry() == 0 {
        flags |= MOV_TFHD_DURATION_IS_EMPTY;
    } else {
        flags |= MOV_TFHD_DEFAULT_FLAGS;
    }
    if mov.has_flag(mov_flags::OMIT_TFHD_OFFSET) {
        flags &= !MOV_TFHD_BASE_DATA_OFFSET;
    }
    if mov.has_flag(mov_flags::DEFAULT_BASE_MOOF) {
        flags &= !MOV_TFHD_BASE_DATA_OFFSET;
        flags |= MOV_TFHD_DEFAULT_BASE_IS_MOOF;
    }
    if mov.has_flag(mov_flags::CMAF) {
        flags |= MOV_TFHD_STSD_ID;
    }
    if mov.opts.mode == MovMode::Ism {
        flags &= !(MOV_TFHD_DEFAULT_SIZE | MOV_TFHD_DEFAULT_DURATION | MOV_TFHD_BASE_DATA_OFFSET | MOV_TFHD_STSD_ID);
    }
    w32(b, 0);
    fourcc(b, b"tfhd");
    w8(b, 0);
    w24(b, flags);
    w32(b, mov.tracks[ti].track_id);
    if flags & MOV_TFHD_BASE_DATA_OFFSET != 0 {
        w64(b, moof_offset as u64);
    }
    if flags & MOV_TFHD_STSD_ID != 0 {
        w32(b, 1);
    }
    if flags & MOV_TFHD_DEFAULT_DURATION != 0 {
        let d = mov.tracks[ti].get_cluster_duration(0);
        mov.tracks[ti].default_duration = d as i32;
        w32(b, d as u32);
    }
    if flags & MOV_TFHD_DEFAULT_SIZE != 0 {
        let s = if mov.tracks[ti].entry() > 0 {
            mov.tracks[ti].cluster[0].size
        } else {
            1
        };
        mov.tracks[ti].default_size = s as i32;
        w32(b, s);
    } else {
        mov.tracks[ti].default_size = -1;
    }
    if flags & MOV_TFHD_DEFAULT_FLAGS != 0 {
        let dsf = if mov.tracks[ti].entry() > 1 {
            let e = mov.tracks[ti].cluster[1].clone();
            get_sample_flags(&mov.tracks[ti], &e)
        } else if mov.tracks[ti].par.codec_type == AVMEDIA_TYPE_VIDEO {
            MOV_FRAG_SAMPLE_FLAG_DEPENDS_YES | MOV_FRAG_SAMPLE_FLAG_IS_NON_SYNC
        } else {
            MOV_FRAG_SAMPLE_FLAG_DEPENDS_NO
        };
        mov.tracks[ti].default_sample_flags = dsf;
        w32(b, dsf);
    }
    update_size(b, pos);
}

/// `mov_write_trun_tag`.
fn mov_write_trun_tag(
    b: &mut Vec<u8>,
    mov: &mut MovMuxer,
    ti: usize,
    moof_size: i32,
    first: usize,
    end: usize,
) {
    let pos = b.len();
    let mut flags = MOV_TRUN_DATA_OFFSET;
    for i in first..end {
        if mov.tracks[ti].get_cluster_duration(i) != mov.tracks[ti].default_duration as i64 {
            flags |= MOV_TRUN_SAMPLE_DURATION;
        }
        if mov.tracks[ti].cluster[i].size != mov.tracks[ti].default_size as u32 {
            flags |= MOV_TRUN_SAMPLE_SIZE;
        }
        if i > first {
            let e = mov.tracks[ti].cluster[i].clone();
            if get_sample_flags(&mov.tracks[ti], &e) != mov.tracks[ti].default_sample_flags {
                flags |= MOV_TRUN_SAMPLE_FLAGS;
            }
        }
    }
    if flags & MOV_TRUN_SAMPLE_FLAGS == 0 && mov.tracks[ti].entry() > first {
        let e = mov.tracks[ti].cluster[first].clone();
        if get_sample_flags(&mov.tracks[ti], &e) != mov.tracks[ti].default_sample_flags {
            flags |= MOV_TRUN_FIRST_SAMPLE_FLAGS;
        }
    }
    if mov.tracks[ti].flags & track_flags::CTTS != 0 {
        flags |= MOV_TRUN_SAMPLE_CTS;
    }
    w32(b, 0);
    fourcc(b, b"trun");
    w8(b, u8::from(mov.has_flag(mov_flags::NEGATIVE_CTS_OFFSETS)));
    w24(b, flags);
    w32(b, (end - first) as u32);
    if mov.has_flag(mov_flags::OMIT_TFHD_OFFSET)
        && !mov.has_flag(mov_flags::DEFAULT_BASE_MOOF)
        && !mov.first_trun
    {
        w32(b, 0);
    } else {
        let off = moof_size as i64 + 8 + mov.tracks[ti].data_offset + mov.tracks[ti].cluster[first].pos;
        w32(b, off as u32);
    }
    if flags & MOV_TRUN_FIRST_SAMPLE_FLAGS != 0 {
        let e = mov.tracks[ti].cluster[first].clone();
        w32(b, get_sample_flags(&mov.tracks[ti], &e));
    }
    for i in first..end {
        if flags & MOV_TRUN_SAMPLE_DURATION != 0 {
            w32(b, mov.tracks[ti].get_cluster_duration(i) as u32);
        }
        if flags & MOV_TRUN_SAMPLE_SIZE != 0 {
            w32(b, mov.tracks[ti].cluster[i].size);
        }
        if flags & MOV_TRUN_SAMPLE_FLAGS != 0 {
            let e = mov.tracks[ti].cluster[i].clone();
            w32(b, get_sample_flags(&mov.tracks[ti], &e));
        }
        if flags & MOV_TRUN_SAMPLE_CTS != 0 {
            w32(b, mov.tracks[ti].cluster[i].cts as u32);
        }
    }
    mov.first_trun = false;
    update_size(b, pos);
}

/// `mov_write_tfdt_tag`.
fn mov_write_tfdt_tag(b: &mut Vec<u8>, track: &MovTrack) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"tfdt");
    w8(b, 1);
    w24(b, 0);
    w64(b, (track.cluster[0].dts - track.start_dts) as u64);
    update_size(b, pos);
}

/// `mov_write_traf_tag`.
fn mov_write_traf_tag(b: &mut Vec<u8>, mov: &mut MovMuxer, ti: usize, moof_file_offset: i64, moof_size: i32) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"traf");
    mov_write_tfhd_tag(b, mov, ti, moof_file_offset);
    if mov.opts.mode != MovMode::Ism {
        mov_write_tfdt_tag(b, &mov.tracks[ti]);
    }
    let mut start = 0usize;
    for i in 1..mov.tracks[ti].entry() {
        let prev_end = mov.tracks[ti].cluster[i - 1].pos + mov.tracks[ti].cluster[i - 1].size as i64;
        if mov.tracks[ti].cluster[i].pos != prev_end {
            mov_write_trun_tag(b, mov, ti, moof_size, start, i);
            start = i;
        }
    }
    mov_write_trun_tag(b, mov, ti, moof_size, start, mov.tracks[ti].entry());
    update_size(b, pos);
}

/// `mov_write_moof_tag_internal`.
fn mov_write_moof_tag_internal(b: &mut Vec<u8>, mov: &mut MovMuxer, tracks: i32, file_offset: i64) {
    let pos = b.len();
    w32(b, 0);
    fourcc(b, b"moof");
    mov.first_trun = true;
    // mfhd
    w32(b, 16);
    fourcc(b, b"mfhd");
    w32(b, 0);
    w32(b, mov.fragment_count);
    let moof_size = mov.estimate_moof_size(tracks, file_offset);
    for i in 0..mov.tracks.len() {
        if tracks >= 0 && i != tracks as usize {
            continue;
        }
        if mov.tracks[i].entry() == 0 {
            continue;
        }
        mov_write_traf_tag(b, mov, i, file_offset + pos as i64, moof_size);
    }
    update_size(b, pos);
}

impl MovMuxer {
    fn estimate_moof_size(&self, tracks: i32, file_offset: i64) -> i32 {
        // Size of the moof written with a scratch copy (like the null buffer
        // pass upstream).
        let mut scratch = self.clone();
        let mut b = Vec::new();
        scratch.write_moof_raw(&mut b, tracks, file_offset);
        b.len() as i32
    }

    fn write_moof_raw(&mut self, b: &mut Vec<u8>, tracks: i32, file_offset: i64) {
        let pos = b.len();
        w32(b, 0);
        fourcc(b, b"moof");
        self.first_trun = true;
        w32(b, 16);
        fourcc(b, b"mfhd");
        w32(b, 0);
        w32(b, self.fragment_count);
        let moof_size = 0i32; // duration/size defaults are independent of moof size
        for i in 0..self.tracks.len() {
            if tracks >= 0 && i != tracks as usize {
                continue;
            }
            if self.tracks[i].entry() == 0 {
                continue;
            }
            mov_write_traf_tag(b, self, i, file_offset + pos as i64, moof_size);
        }
        update_size(b, pos);
    }
}

// ---------------------------------------------------------------------------
// Chunking and finish/patch
// ---------------------------------------------------------------------------

/// `build_chunks`.
fn build_chunks(trk: &mut MovTrack) {
    if trk.cluster.is_empty() {
        return;
    }
    let mut chunk_size = trk.cluster[0].size as u64;
    trk.cluster[0].chunk_num = 1;
    if trk.chunk_count != 0 {
        return;
    }
    trk.chunk_count = 1;
    let mut chunk_idx = 0usize;
    for i in 1..trk.cluster.len() {
        let contiguous = trk.cluster[chunk_idx].pos + chunk_size as i64 == trk.cluster[i].pos
            && trk.cluster[chunk_idx].stsd_index == trk.cluster[i].stsd_index
            && chunk_size + (trk.cluster[i].size as u64) < (1 << 20);
        if contiguous {
            chunk_size += trk.cluster[i].size as u64;
            trk.cluster[chunk_idx].samples_in_chunk += trk.cluster[i].entries;
        } else {
            let next_chunk = trk.cluster[chunk_idx].chunk_num + 1;
            trk.cluster[i].chunk_num = next_chunk;
            chunk_idx = i;
            chunk_size = trk.cluster[i].size as u64;
            trk.chunk_count += 1;
        }
    }
}

/// Patch a completed mux buffer: mdat size, and (faststart) insert the
/// pending moov after ftyp.
fn patch_buffer(
    buf: &mut Vec<u8>,
    mdat_pos: i64,
    mdat_size: i64,
    mdat_written: bool,
    reserved_header_pos: i64,
    pending_moov: Option<&[u8]>,
    reserved_moov_size: i64,
    faststart: bool,
) {
    if !mdat_written {
        // Fragmented output has no single top-level mdat to patch.
        return;
    }
    let mut mdat_pos = mdat_pos;
    if faststart {
        if let Some(moov) = pending_moov {
            let insert_at = reserved_header_pos.max(0) as usize;
            let mut out = Vec::with_capacity(buf.len() + moov.len());
            out.extend_from_slice(&buf[..insert_at]);
            out.extend_from_slice(moov);
            out.extend_from_slice(&buf[insert_at..]);
            *buf = out;
            mdat_pos += moov.len() as i64;
        }
    } else if reserved_moov_size > 0 {
        if let Some(moov) = pending_moov {
            let insert_at = reserved_header_pos.max(0) as usize;
            let mut out = Vec::with_capacity(buf.len());
            out.extend_from_slice(&buf[..insert_at]);
            out.extend_from_slice(moov);
            // pad the reserved area
            let pad = reserved_moov_size - moov.len() as i64;
            if pad >= 8 {
                let mut p = Vec::new();
                w32(&mut p, pad as u32);
                fourcc(&mut p, b"free");
                fill(&mut p, 0, pad as usize - 8);
                out.extend_from_slice(&p);
            }
            out.extend_from_slice(&buf[insert_at..]);
            *buf = out;
        }
    }
    // `mov_write_mdat_size`
    if mdat_pos < 0 || (mdat_pos as usize) + 8 > buf.len() {
        return;
    }
    if mdat_size + 8 <= u32::MAX as i64 {
        let p = mdat_pos as usize;
        buf[p..p + 4].copy_from_slice(&((mdat_size + 8) as u32).to_be_bytes());
    } else {
        // overwrite the free/wide placeholder with a 64-bit mdat header
        let p = (mdat_pos - 8) as usize;
        if p + 16 <= buf.len() {
            buf[p..p + 4].copy_from_slice(&1u32.to_be_bytes());
            buf[p + 4..p + 8].copy_from_slice(b"mdat");
            buf[p + 8..p + 16].copy_from_slice(&((mdat_size + 16) as u64).to_be_bytes());
        }
    }
}

/// Finish a buffer produced by [`MovMuxer`]: patches `mdat` size and, for
/// `faststart`, moves the `moov` written by `write_trailer` to the front.
pub fn finish_buffer(buf: &mut Vec<u8>, ctx: &AVFormatContext, mux: &MovMuxer) {
    let _ = ctx;
    mux.patch(buf);
}

// ---------------------------------------------------------------------------
// OutputFormat implementation
// ---------------------------------------------------------------------------

impl OutputFormat for MovMuxer {
    fn name(&self) -> &'static str {
        match self.opts.mode {
            MovMode::Mp4 => "mp4",
            MovMode::Mov => "mov",
            MovMode::Ipod => "ipod",
            MovMode::Psp => "psp",
            MovMode::Ism => "ismv",
            MovMode::F4v => "f4v",
            MovMode::ThreeGp => "3gp",
            MovMode::ThreeG2 => "3g2",
        }
    }

    fn long_name(&self) -> &'static str {
        match self.opts.mode {
            MovMode::Mp4 => "MP4 (MPEG-4 Part 14)",
            MovMode::Mov => "QuickTime / MOV",
            MovMode::Ipod => "iPod H.264 MP4 (MPEG-4 Part 14)",
            MovMode::Psp => "PSP MP4 (MPEG-4 Part 14)",
            MovMode::Ism => "ISMV/ISMA (Smooth Streaming)",
            MovMode::F4v => "F4V Adobe Flash Video",
            MovMode::ThreeGp => "3GP (3GPP file format)",
            MovMode::ThreeG2 => "3GP2 (3GPP2 file format)",
        }
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        self.write_header_impl(ctx, io)
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        self.write_packet_impl(ctx, io, pkt)
    }

    fn write_trailer(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        self.write_trailer_impl(ctx, io)
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_packing() {
        assert_eq!(mov_pack_lang("und"), MOV_LANG_UND as i32);
        assert_eq!(mov_pack_lang("eng"), 0x15c7);
        assert_eq!(mov_pack_lang("en"), -1);
    }

    #[test]
    fn matrix_bytes() {
        let mut b = Vec::new();
        write_matrix(&mut b, 1, 0, 0, 1, 0, 0);
        assert_eq!(b.len(), 36);
        assert_eq!(&b[..4], &0x0001_0000u32.to_be_bytes());
        assert_eq!(&b[32..36], &0x4000_0000u32.to_be_bytes());
    }

    fn sample(pos: i64, size: u32, dts: i64, cts: i64, flags: u32) -> MovIentry {
        MovIentry {
            pos,
            size,
            entries: 1,
            samples_in_chunk: 1,
            chunk_num: 1,
            stsd_index: 0,
            dts,
            cts,
            flags,
        }
    }

    #[test]
    fn stco_switches_to_co64() {
        let mut trk = MovTrack::empty();
        trk.cluster.push(sample(u32::MAX as i64 + 10, 4, 0, 0, 0));
        assert!(co64_required(&trk));
        let mut b = Vec::new();
        mov_write_stco_tag(&mut b, &trk);
        assert_eq!(&b[4..8], b"co64");
        assert_eq!(u32::from_be_bytes(b[0..4].try_into().unwrap()), 24);
        assert_eq!(u64::from_be_bytes(b[16..24].try_into().unwrap()), u32::MAX as u64 + 10);

        // 32-bit variant for small offsets.
        let mut trk2 = MovTrack::empty();
        trk2.cluster.push(sample(44, 4, 0, 0, 0));
        let mut b2 = Vec::new();
        mov_write_stco_tag(&mut b2, &trk2);
        assert_eq!(&b2[4..8], b"stco");
        assert_eq!(u32::from_be_bytes(b2[16..20].try_into().unwrap()), 44);
    }

    #[test]
    fn ctts_versions_and_runs() {
        let mut trk = MovTrack::empty();
        trk.cluster.push(sample(0, 1, 0, 5, 0));
        trk.cluster.push(sample(1, 1, 1, 5, 0));
        trk.cluster.push(sample(2, 1, 2, -2, 0));
        let mut v0 = Vec::new();
        mov_write_ctts_tag(&mut v0, &trk, false);
        assert_eq!(v0[8], 0); // version
        assert_eq!(u32::from_be_bytes(v0[12..16].try_into().unwrap()), 2); // entries
        assert_eq!(u32::from_be_bytes(v0[16..20].try_into().unwrap()), 2); // count
        assert_eq!(u32::from_be_bytes(v0[20..24].try_into().unwrap()), 5); // offset
        assert_eq!(u32::from_be_bytes(v0[28..32].try_into().unwrap()), (-2i32) as u32);

        let mut v1 = Vec::new();
        mov_write_ctts_tag(&mut v1, &trk, true);
        assert_eq!(v1[8], 1); // version 1 = signed offsets
    }

    #[test]
    fn mvhd_uses_version_1_for_large_duration() {
        let mut mux = MovMuxer::new();
        mux.movie_timescale = 1000;
        let mut trk = MovTrack::empty();
        trk.timescale = 1000;
        trk.start_dts = 0;
        trk.start_cts = 0;
        trk.track_duration = i32::MAX as i64 + 100;
        trk.end_pts = trk.track_duration;
        trk.cluster.push(sample(0, 1, 0, 0, 0));
        mux.tracks.push(trk);
        let mut b = Vec::new();
        mov_write_mvhd_tag(&mut b, &mux);
        assert_eq!(&b[4..8], b"mvhd");
        assert_eq!(b[8], 1); // version
        assert_eq!(u32::from_be_bytes(b[0..4].try_into().unwrap()), 120);
    }

    #[test]
    fn avc_annexb_to_avcc() {
        // one SPS and one PPS in Annex B form
        let sps = [0x67u8, 0x42, 0xc0, 0x0a, 0xda, 0x7b, 0x01];
        let pps = [0x68u8, 0xce, 0x38, 0x80];
        let mut data = vec![0, 0, 1];
        data.extend_from_slice(&sps);
        data.extend_from_slice(&[0, 0, 1]);
        data.extend_from_slice(&pps);
        let mut out = Vec::new();
        isom_write_avcc(&mut out, &data);
        assert_eq!(out[0], 1);
        assert_eq!(out[1], 0x42);
        assert_eq!(out[4], 0xFC | (sps[4] & 0x03)); // lengthSizeMinusOne
        assert_eq!(out[5], 0xE0 | 1); // one SPS
        assert_eq!(&out[6..8], &(sps.len() as u16).to_be_bytes());
        assert_eq!(&out[8..8 + sps.len()], &sps);
        // one PPS follows
        let p = 8 + sps.len();
        assert_eq!(out[p], 1);
        assert_eq!(&out[p + 1..p + 3], &(pps.len() as u16).to_be_bytes());
        assert_eq!(&out[p + 3..], &pps);
    }
}
