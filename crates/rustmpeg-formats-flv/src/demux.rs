//! FLV demuxer — port of `libavformat/flvdec.c` (release/9.1).
//!
//! Scope:
//! - `flv_probe` (FLV signature + data offset + live-stream heuristic)
//! - `flv_read_header`: FLV header flags, data offset, PreviousTagSize0
//! - tag stream: 11-byte tag header (type / 24-bit data size / timestamp +
//!   extended byte / stream id) and trailing PreviousTagSize with optional
//!   resync on size mismatch
//! - AMF0 `onMetaData` parsing (duration / width / height / framerate /
//!   videocodecid / audiocodecid / audiosamplerate / audiosamplesize /
//!   stereo / datarate fields) plus `onTextData`/`onCaption` data packets
//! - audio tags: MP3, AAC (sequence header + raw), ADPCM, PCM variants,
//!   Nellymoser, Speex, mu-law/A-law
//! - video tags: FLV1, VP6F/VP6A (1-byte extradata), H.264/HEVC/VVC/AV1/VP9
//!   with AVC packet type (sequence header / NALU / end) and composition
//!   time, plus enhanced-FLV headers (codec fourcc / packet type)
//! - stream discovery on first tag of each media type, time_base 1/1000,
//!   keyframe flags, extradata into `codecpar`, DTS/PTS emission
//!
//! Not ported (documented): keyframe-index metadata (`keyframes` array into
//! `AVIndexEntry`s) and its validation, `AV_PKT_DATA_PARAM_CHANGE` side data,
//! `AVDISCARD_*` filtering (all streams keep the default discard), full
//! enhanced-FLV multitrack extradata and custom-channel-layout handling,
//! colour-info metadata application, and the `live_flv`/`kux` variants.
//! Seeking is delegated to the IO layer (`avio_seek`); the duration-from-end
//! heuristic assumes seekable input and ignores seek failures.

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AV_TIME_BASE, AVFormatContext, InputFormat};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_d2q, pkt_flag,
};

use crate::amf::{self, AmfReader, AmfValue, MAX_DEPTH};
use crate::tags::amf_data_type as amft;
use crate::tags::*;

/// `AV_PKT_DATA_NEW_EXTRADATA` (libavcodec/packet.h enum value).
pub const AV_PKT_DATA_NEW_EXTRADATA: i32 = 1;
/// `AV_PKT_DATA_PARAM_CHANGE` (not emitted, see module docs).
pub const AV_PKT_DATA_PARAM_CHANGE: i32 = 2;

const RESYNC_BUFFER_SIZE: usize = 1 << 20;

const TYPE_ONTEXTDATA: i32 = 1;
const TYPE_ONCAPTION: i32 = 2;
const TYPE_ONCAPTIONINFO: i32 = 3;
const TYPE_UNKNOWN: i32 = 9;

// ----- codec tag helpers -----

const A_PCM: u32 = FLV_CODECID_PCM as u32;
const A_ADPCM: u32 = FLV_CODECID_ADPCM as u32;
const A_MP3: u32 = FLV_CODECID_MP3 as u32;
const A_PCM_LE: u32 = FLV_CODECID_PCM_LE as u32;
const A_NELLY16: u32 = FLV_CODECID_NELLYMOSER_16KHZ_MONO as u32;
const A_NELLY8: u32 = FLV_CODECID_NELLYMOSER_8KHZ_MONO as u32;
const A_NELLY: u32 = FLV_CODECID_NELLYMOSER as u32;
const A_ALAW: u32 = FLV_CODECID_PCM_ALAW as u32;
const A_MULAW: u32 = FLV_CODECID_PCM_MULAW as u32;
const A_AAC: u32 = FLV_CODECID_AAC as u32;
const A_SPEEX: u32 = FLV_CODECID_SPEEX as u32;

const FOURCC_MP4A: u32 = mkbetag(b"mp4a");
const FOURCC_OPUS: u32 = mkbetag(b"Opus");
const FOURCC_MP3: u32 = mkbetag(b".mp3");
const FOURCC_FLAC: u32 = mkbetag(b"fLaC");
const FOURCC_AC3: u32 = mkbetag(b"ac-3");
const FOURCC_EAC3: u32 = mkbetag(b"ec-3");

const V_H263: u32 = FLV_CODECID_H263;
const V_SCREEN: u32 = FLV_CODECID_SCREEN;
const V_VP6: u32 = FLV_CODECID_VP6;
const V_VP6A: u32 = FLV_CODECID_VP6A;
const V_SCREEN2: u32 = FLV_CODECID_SCREEN2;
const V_H264: u32 = FLV_CODECID_H264;
const V_REALH263: u32 = FLV_CODECID_REALH263;
const V_MPEG4: u32 = FLV_CODECID_MPEG4;
const V_X_HEVC: u32 = FLV_CODECID_X_HEVC;
const V_HVC1: u32 = mkbetag(b"hvc1");
const V_VVC1: u32 = mkbetag(b"vvc1");
const V_AV01: u32 = mkbetag(b"av01");
const V_VP09: u32 = mkbetag(b"vp09");

/// `av_channel_layout_default` masks for the common channel counts.
#[must_use]
pub fn default_channel_layout(nb_channels: i32) -> ChannelLayout {
    let mask = match nb_channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0x7,
        4 => 0x33,
        5 => 0x37,
        6 => 0x3F,
        7 => 0x13F,
        8 => 0x63F,
        _ => 0,
    };
    ChannelLayout {
        mask,
        nb_channels: nb_channels.max(0),
    }
}

/// Fields pulled out of an `onMetaData` tag (flvdec.c `amf_parse_object`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FlvMetadata {
    pub duration: Option<f64>,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub framerate: Option<f64>,
    pub videocodecid: Option<f64>,
    pub audiocodecid: Option<f64>,
    pub audiosamplerate: Option<f64>,
    pub audiosamplesize: Option<f64>,
    pub stereo: Option<bool>,
    pub videodatarate: Option<f64>,
    pub audiodatarate: Option<f64>,
}

/// FLV demuxer state (`FLVContext`).
pub struct FlvDemuxer {
    // options
    trust_metadata: bool,
    trust_datasize: bool,
    dump_full_metadata: bool,

    // runtime state
    missing_streams: u8,
    new_extradata: [Option<Vec<u8>>; FLV_STREAM_TYPE_NB],
    last_sample_rate: i32,
    last_channels: i32,
    searched_for_end: bool,
    broken_sizes: bool,
    sum_flv_tag_size: i64,
    last_keyframe_stream_index: i32,
    video_bit_rate: i64,
    audio_bit_rate: i64,
    framerate: AVRational,
    last_ts: i64,
    time_offset: i64,
    time_pos: i64,
    wrong_dts: bool,
    metadata: FlvMetadata,
    pending: VecDeque<AVPacket>,
}

impl Default for FlvDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl FlvDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            trust_metadata: false,
            trust_datasize: false,
            dump_full_metadata: false,
            missing_streams: 0,
            new_extradata: [None, None, None, None],
            last_sample_rate: 0,
            last_channels: 0,
            searched_for_end: false,
            broken_sizes: false,
            sum_flv_tag_size: 0,
            last_keyframe_stream_index: -1,
            video_bit_rate: 0,
            audio_bit_rate: 0,
            framerate: AVRational::new(0, 1),
            last_ts: 0,
            time_offset: 0,
            time_pos: 0,
            wrong_dts: false,
            metadata: FlvMetadata::default(),
            pending: VecDeque::new(),
        }
    }

    /// `flv_metadata` option: allocate/configure streams from onMetaData.
    pub fn set_trust_metadata(&mut self, trust: bool) {
        self.trust_metadata = trust;
    }

    /// `flv_ignore_prevtag` option: ignore the trailing PreviousTagSize.
    pub fn set_trust_datasize(&mut self, trust: bool) {
        self.trust_datasize = trust;
    }

    /// `flv_full_metadata` option.
    pub fn set_dump_full_metadata(&mut self, dump: bool) {
        self.dump_full_metadata = dump;
    }

    /// Metadata parsed from the most recent `onMetaData` tag.
    #[must_use]
    pub fn metadata(&self) -> &FlvMetadata {
        &self.metadata
    }

    /// `flv_probe`: AVPROBE_SCORE_MAX when the FLV signature and a sane data
    /// offset are present (non-live variant).
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() < 9 {
            return 0;
        }
        let offset = u32::from_be_bytes([data[5], data[6], data[7], data[8]]) as usize;
        if data[0] == b'F'
            && data[1] == b'L'
            && data[2] == b'V'
            && data[3] < 5
            && data[5] == 0
            && offset.saturating_add(100) < data.len()
            && offset > 8
        {
            let is_live = data
                .get(offset + 40..offset + 50)
                .is_some_and(|s| s == b"NGINX RTMP");
            if !is_live {
                return 100;
            }
        }
        0
    }
}

// ----- IO helpers -----

fn read_u8(io: &mut dyn AvioRead) -> Result<u8, i32> {
    let mut b = [0u8; 1];
    if io.avio_read(&mut b)? == 0 {
        return Err(AVERROR_EOF);
    }
    Ok(b[0])
}

fn read_full(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut total = 0usize;
    while total < buf.len() {
        let n = io.avio_read(&mut buf[total..])?;
        if n == 0 {
            break;
        }
        total += n;
    }
    Ok(total)
}

fn read_bytes(io: &mut dyn AvioRead, n: usize) -> Result<Vec<u8>, i32> {
    let mut buf = vec![0u8; n];
    let got = read_full(io, &mut buf)?;
    buf.truncate(got);
    Ok(buf)
}

fn read_u24be(io: &mut dyn AvioRead) -> Result<u32, i32> {
    let b = read_bytes(io, 3)?;
    if b.len() < 3 {
        return Err(AVERROR_EOF);
    }
    Ok(u32::from_be_bytes([0, b[0], b[1], b[2]]))
}

fn read_u32be(io: &mut dyn AvioRead) -> Result<u32, i32> {
    let b = read_bytes(io, 4)?;
    if b.len() < 4 {
        return Err(AVERROR_EOF);
    }
    Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// C `avio_r8` at EOF returns 0; used where upstream ignores errors.
fn read_u8_lenient(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// C `avio_rb32` at EOF returns partial/zero; used for PreviousTagSize.
fn read_u32be_lenient(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 4];
    let mut got = 0usize;
    while got < 4 {
        match io.avio_read(&mut b[got..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => got += n,
        }
    }
    u32::from_be_bytes(b)
}

fn rb24(b: &[u8]) -> u32 {
    u32::from_be_bytes([0, b[0], b[1], b[2]])
}

fn rb32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

// ----- codec mapping (flvdec.c) -----

/// `flv_set_audio_codec`.
fn flv_set_audio_codec(par: &mut AVCodecParameters, flv_codecid: u32) {
    match flv_codecid {
        A_PCM => {
            par.codec_id = if par.bits_per_coded_sample == 8 {
                AV_CODEC_ID_PCM_U8
            } else {
                AV_CODEC_ID_PCM_S16LE
            };
        }
        A_PCM_LE => {
            par.codec_id = if par.bits_per_coded_sample == 8 {
                AV_CODEC_ID_PCM_U8
            } else {
                AV_CODEC_ID_PCM_S16LE
            };
        }
        A_AAC | FOURCC_MP4A => par.codec_id = AV_CODEC_ID_AAC,
        A_ADPCM => par.codec_id = AV_CODEC_ID_ADPCM_SWF,
        A_SPEEX => {
            par.codec_id = AV_CODEC_ID_SPEEX;
            par.sample_rate = 16000;
        }
        A_MP3 | FOURCC_MP3 => par.codec_id = AV_CODEC_ID_MP3,
        A_NELLY8 => {
            par.sample_rate = 8000;
            par.codec_id = AV_CODEC_ID_NELLYMOSER;
        }
        A_NELLY16 => {
            par.sample_rate = 16000;
            par.codec_id = AV_CODEC_ID_NELLYMOSER;
        }
        A_NELLY => par.codec_id = AV_CODEC_ID_NELLYMOSER,
        A_MULAW => {
            par.sample_rate = 8000;
            par.codec_id = AV_CODEC_ID_PCM_MULAW;
        }
        A_ALAW => {
            par.sample_rate = 8000;
            par.codec_id = AV_CODEC_ID_PCM_ALAW;
        }
        FOURCC_OPUS => {
            par.codec_id = AV_CODEC_ID_OPUS;
            par.sample_rate = 48000;
        }
        FOURCC_FLAC => par.codec_id = AV_CODEC_ID_FLAC,
        FOURCC_AC3 => par.codec_id = AV_CODEC_ID_AC3,
        FOURCC_EAC3 => par.codec_id = AV_CODEC_ID_EAC3,
        _ => {
            // avpriv_request_sample("Audio codec (%x)"); keep tag like upstream.
            par.codec_tag = flv_codecid >> FLV_AUDIO_CODECID_OFFSET;
        }
    }
}

/// `flv_same_audio_codec`.
fn flv_same_audio_codec(apar: &AVCodecParameters, flags: u8, codec_fourcc: u32) -> bool {
    let bits_per_coded_sample = if flags & FLV_AUDIO_SAMPLESIZE_MASK != 0 {
        16
    } else {
        8
    };
    let flv_codecid = u32::from(flags & FLV_AUDIO_CODECID_MASK);
    match codec_fourcc {
        FOURCC_MP4A => return apar.codec_id == AV_CODEC_ID_AAC,
        FOURCC_OPUS => return apar.codec_id == AV_CODEC_ID_OPUS,
        FOURCC_MP3 => return apar.codec_id == AV_CODEC_ID_MP3,
        FOURCC_FLAC => return apar.codec_id == AV_CODEC_ID_FLAC,
        FOURCC_AC3 => return apar.codec_id == AV_CODEC_ID_AC3,
        FOURCC_EAC3 => return apar.codec_id == AV_CODEC_ID_EAC3,
        0 => {}
        _ => return false,
    }
    if apar.codec_id == 0 && apar.codec_tag == 0 {
        return true;
    }
    if apar.bits_per_coded_sample != bits_per_coded_sample {
        return false;
    }
    match flv_codecid {
        A_PCM | A_PCM_LE => {
            let codec_id = if bits_per_coded_sample == 8 {
                AV_CODEC_ID_PCM_U8
            } else {
                AV_CODEC_ID_PCM_S16LE
            };
            codec_id == apar.codec_id
        }
        A_AAC => apar.codec_id == AV_CODEC_ID_AAC,
        A_ADPCM => apar.codec_id == AV_CODEC_ID_ADPCM_SWF,
        A_SPEEX => apar.codec_id == AV_CODEC_ID_SPEEX,
        A_MP3 => apar.codec_id == AV_CODEC_ID_MP3,
        A_NELLY | A_NELLY8 | A_NELLY16 => apar.codec_id == AV_CODEC_ID_NELLYMOSER,
        A_MULAW => apar.sample_rate == 8000 && apar.codec_id == AV_CODEC_ID_PCM_MULAW,
        A_ALAW => apar.sample_rate == 8000 && apar.codec_id == AV_CODEC_ID_PCM_ALAW,
        _ => apar.codec_tag == (flv_codecid >> FLV_AUDIO_CODECID_OFFSET),
    }
}

/// `flv_same_video_codec`.
fn flv_same_video_codec(vpar: &AVCodecParameters, flv_codecid: u32) -> bool {
    if vpar.codec_id == 0 && vpar.codec_tag == 0 {
        return true;
    }
    match flv_codecid {
        V_VVC1 => vpar.codec_id == AV_CODEC_ID_VVC,
        V_X_HEVC | V_HVC1 => vpar.codec_id == AV_CODEC_ID_HEVC,
        V_AV01 => vpar.codec_id == AV_CODEC_ID_AV1,
        V_VP09 => vpar.codec_id == AV_CODEC_ID_VP9,
        V_H263 => vpar.codec_id == AV_CODEC_ID_FLV1,
        V_SCREEN => vpar.codec_id == AV_CODEC_ID_FLASHSV,
        V_SCREEN2 => vpar.codec_id == AV_CODEC_ID_FLASHSV2,
        V_VP6 => vpar.codec_id == AV_CODEC_ID_VP6F,
        V_VP6A => vpar.codec_id == AV_CODEC_ID_VP6A,
        V_H264 => vpar.codec_id == AV_CODEC_ID_H264,
        _ => vpar.codec_tag == flv_codecid,
    }
}

/// `flv_set_video_codec` without the IO side effect of the VP6 extradata
/// byte. Returns 1 for VP6/VP6A (1-byte body size adjustment).
fn flv_set_video_codec(par: &mut AVCodecParameters, flv_codecid: u32) -> i32 {
    let mut ret = 0i32;
    match flv_codecid {
        V_VVC1 => par.codec_id = AV_CODEC_ID_VVC,
        V_X_HEVC | V_HVC1 => par.codec_id = AV_CODEC_ID_HEVC,
        V_AV01 => par.codec_id = AV_CODEC_ID_AV1,
        V_VP09 => par.codec_id = AV_CODEC_ID_VP9,
        V_H263 => par.codec_id = AV_CODEC_ID_FLV1,
        V_REALH263 => par.codec_id = AV_CODEC_ID_H263,
        V_SCREEN => par.codec_id = AV_CODEC_ID_FLASHSV,
        V_SCREEN2 => par.codec_id = AV_CODEC_ID_FLASHSV2,
        V_VP6 | V_VP6A => {
            par.codec_id = if flv_codecid == V_VP6A {
                AV_CODEC_ID_VP6A
            } else {
                AV_CODEC_ID_VP6F
            };
            ret = 1; // 1 byte body size adjustment for flv_read_packet()
        }
        V_H264 => par.codec_id = AV_CODEC_ID_H264,
        V_MPEG4 => par.codec_id = AV_CODEC_ID_MPEG4,
        _ => par.codec_tag = flv_codecid,
    }
    ret
}

// ----- tag-level demuxer -----

struct TagState {
    type_: u8,
    orig_size: i32,
    dts: i64,
    pos: i64,
    next: i64,
    flags: u8,
    codec_id: u32,
    enhanced_flv: bool,
    pkt_type: u8,
    track_idx: u8,
    multitrack: bool,
    multitrack_type: u8,
    stream_type: i32,
    pts: i64,
}

impl FlvDemuxer {
    fn read_tag(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<Option<AVPacket>, i32> {
        'retry: loop {
            let pos = io.avio_tell();
            let mut hdr = [0u8; 11];
            let n = read_full(io, &mut hdr)?;
            if n < 11 {
                return Err(AVERROR_EOF);
            }
            let mut st = TagState {
                type_: hdr[0] & 0x1f,
                orig_size: rb24(&hdr[1..4]) as i32,
                dts: i64::from(rb24(&hdr[4..7])) | (i64::from(hdr[7]) << 24),
                pos,
                next: pos + 11 + i64::from(rb24(&hdr[1..4])),
                flags: 0,
                codec_id: 0,
                enhanced_flv: false,
                pkt_type: 0,
                track_idx: 0,
                multitrack: false,
                multitrack_type: MULTITRACK_TYPE_ONE_TRACK,
                stream_type: -1,
                pts: AV_NOPTS_VALUE,
            };
            self.sum_flv_tag_size += i64::from(st.orig_size) + 11;

            let mut produced: Vec<AVPacket> = Vec::new();
            let mut redo = true;

            'tag: {
                let mut size = st.orig_size;

                if st.type_ == FLV_TAG_TYPE_AUDIO {
                    st.stream_type = FLV_STREAM_TYPE_AUDIO as i32;
                    st.flags = read_u8(io)?;
                    size -= 1;
                    if (st.flags & FLV_AUDIO_CODECID_MASK) == FLV_CODECID_EX_HEADER {
                        st.enhanced_flv = true;
                        st.pkt_type = st.flags & !FLV_AUDIO_CODECID_MASK;
                        while st.pkt_type == PACKET_TYPE_MOD_EX {
                            self.parse_mod_ex(io, &mut st, &mut size)?;
                        }
                        if st.pkt_type == AUDIO_PACKET_TYPE_MULTITRACK {
                            let types = read_u8(io)?;
                            st.multitrack_type = types & 0xf0;
                            st.pkt_type = types & 0x0f;
                            st.multitrack = true;
                            size -= 1;
                        }
                        st.codec_id = read_u32be(io)?;
                        size -= 4;
                        if st.multitrack {
                            st.track_idx = read_u8(io)?;
                            size -= 1;
                        }
                    }
                } else if st.type_ == FLV_TAG_TYPE_VIDEO {
                    st.stream_type = FLV_STREAM_TYPE_VIDEO as i32;
                    st.flags = read_u8(io)?;
                    st.codec_id = u32::from(st.flags & FLV_VIDEO_CODECID_MASK);
                    st.enhanced_flv = (st.flags >> 7) & 1 != 0;
                    st.pkt_type = if st.enhanced_flv {
                        u8::try_from(st.codec_id).unwrap_or(0)
                    } else {
                        0
                    };
                    size -= 1;

                    while st.pkt_type == PACKET_TYPE_MOD_EX {
                        self.parse_mod_ex(io, &mut st, &mut size)?;
                    }

                    if st.enhanced_flv
                        && st.pkt_type != PACKET_TYPE_METADATA
                        && (st.flags & FLV_VIDEO_FRAMETYPE_MASK) == FLV_FRAME_VIDEO_INFO_CMD
                    {
                        let _ = io.avio_seek(st.next, 0);
                        break 'tag;
                    }

                    if st.pkt_type == PACKET_TYPE_MULTITRACK {
                        let types = read_u8(io)?;
                        st.multitrack_type = types & 0xf0;
                        st.pkt_type = types & 0x0f;
                        st.multitrack = true;
                        size -= 1;
                    }

                    if st.enhanced_flv {
                        st.codec_id = read_u32be(io)?;
                        size -= 4;
                    }
                    if st.multitrack {
                        st.track_idx = read_u8(io)?;
                        size -= 1;
                    }

                    if st.enhanced_flv
                        && (st.flags & FLV_VIDEO_FRAMETYPE_MASK) == FLV_FRAME_VIDEO_INFO_CMD
                    {
                        // Color-info metadata tags are parsed and skipped.
                        if st.pkt_type == PACKET_TYPE_METADATA {
                            let len = (st.next - io.avio_tell()).max(0) as usize;
                            let payload = read_bytes(io, len)?;
                            self.parse_color_info(&payload);
                        }
                        let _ = io.avio_seek(st.next, 0);
                        break 'tag;
                    } else if (st.flags & FLV_VIDEO_FRAMETYPE_MASK) == FLV_FRAME_VIDEO_INFO_CMD {
                        let _ = io.avio_seek(st.next, 0);
                        break 'tag;
                    }
                } else if st.type_ == FLV_TAG_TYPE_META {
                    st.stream_type = FLV_STREAM_TYPE_SUBTITLE as i32;
                    if st.orig_size > 13 + 1 + 4 {
                        let len = (st.next - io.avio_tell()).max(0) as usize;
                        let payload = read_bytes(io, len)?;
                        let type_meta = self.read_metabody(ctx, &payload);
                        if (type_meta == 0 && st.dts == 0) || type_meta < 0 {
                            break 'tag;
                        } else if type_meta == TYPE_ONTEXTDATA {
                            match self.flv_data_packet(ctx, &payload, st.dts, st.pos) {
                                Some(pkt) => produced.push(pkt),
                                None => {}
                            }
                            break 'tag;
                        } else if type_meta == TYPE_ONCAPTION {
                            if let Some(pkt) = self.flv_data_packet(ctx, &payload, st.dts, st.pos) {
                                produced.push(pkt);
                            }
                            break 'tag;
                        } else if type_meta == TYPE_UNKNOWN {
                            st.stream_type = FLV_STREAM_TYPE_DATA as i32;
                        }
                        // Upstream seeks back to meta_pos and reads the whole body.
                        let _ = io.avio_seek(st.next - payload.len() as i64, 0);
                    }
                } else {
                    let _ = io.avio_seek(st.next, 0);
                    break 'tag;
                }

                if size == 0 {
                    let _ = io.avio_seek(st.next, 0);
                    break 'tag;
                }

                if self.time_pos <= st.pos {
                    st.dts += self.time_offset;
                }

                'tracks: loop {
                    let mut track_size = size;
                    if size < 0 {
                        let _ = io.avio_seek(st.next, 0);
                        break 'tag;
                    }
                    if st.multitrack_type != MULTITRACK_TYPE_ONE_TRACK {
                        track_size = rb24(&read_bytes(io, 3)?) as i32;
                        size -= 3;
                    }

                    'track_body: {
                        let idx = self.find_or_create_stream(ctx, &st);
                        let idx = match idx {
                            Ok(i) => i,
                            Err(e) => return Err(e),
                        };

                        // Keyframe index entries are not maintained (no AVIndexEntry).
                        // AVDISCARD filtering: all streams keep their default discard.

                        self.maybe_guess_duration(ctx, io);

                        if st.stream_type == FLV_STREAM_TYPE_AUDIO as i32 && !st.enhanced_flv {
                            self.setup_legacy_audio(ctx, idx, &st);
                        } else if st.stream_type == FLV_STREAM_TYPE_AUDIO as i32 {
                            self.setup_enhanced_audio(
                                ctx,
                                idx,
                                io,
                                &mut st,
                                &mut size,
                                &mut track_size,
                            )?;
                            if st.pkt_type == AUDIO_PACKET_TYPE_MULTICHANNEL_CONFIG {
                                // Channel config consumed above; nothing to emit.
                                if track_size > 0 {
                                    let target = io.avio_tell() + i64::from(track_size);
                                    let _ = io.avio_seek(target, 0);
                                }
                                break 'track_body;
                            }
                        } else if st.stream_type == FLV_STREAM_TYPE_VIDEO as i32 {
                            let sret = {
                                let par = &mut ctx.streams[idx].codecpar;
                                flv_set_video_codec(par, st.codec_id)
                            };
                            if sret < 0 {
                                return Err(sret);
                            }
                            if sret == 1 {
                                let b = read_u8(io).unwrap_or(0);
                                let par = &mut ctx.streams[idx].codecpar;
                                if par.extradata.len() != 1 {
                                    par.extradata = vec![0];
                                }
                                par.extradata[0] = b;
                            }
                            size -= sret;
                            track_size -= sret;
                        } else if st.stream_type == FLV_STREAM_TYPE_SUBTITLE as i32 {
                            ctx.streams[idx].codecpar.codec_id = AV_CODEC_ID_TEXT;
                        } else if st.stream_type == FLV_STREAM_TYPE_DATA as i32 {
                            ctx.streams[idx].codecpar.codec_id = AV_CODEC_ID_NONE;
                        }

                        let codec = ctx.streams[idx].codecpar.codec_id;
                        if matches!(
                            codec,
                            AV_CODEC_ID_AAC
                                | AV_CODEC_ID_OPUS
                                | AV_CODEC_ID_FLAC
                                | AV_CODEC_ID_H264
                                | AV_CODEC_ID_MPEG4
                                | AV_CODEC_ID_HEVC
                                | AV_CODEC_ID_VVC
                                | AV_CODEC_ID_AV1
                                | AV_CODEC_ID_VP9
                        ) {
                            let type_ = if st.enhanced_flv {
                                i32::from(st.pkt_type)
                            } else {
                                let t = i32::from(read_u8(io)?);
                                size -= 1;
                                track_size -= 1;
                                t
                            };
                            if size < 0 || track_size < 0 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            if matches!(
                                codec,
                                AV_CODEC_ID_MPEG4
                                    | AV_CODEC_ID_H264
                                    | AV_CODEC_ID_VVC
                                    | AV_CODEC_ID_HEVC
                            ) && (!st.enhanced_flv
                                || type_ == i32::from(PACKET_TYPE_CODED_FRAMES))
                            {
                                if size < 3 || track_size < 3 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                let raw = read_u24be(io)? as i32;
                                let cts = (raw + 0xff80_0000u32 as i32) ^ 0xff80_0000u32 as i32;
                                st.pts = st.dts.saturating_add(i64::from(cts));
                                if cts < 0 {
                                    self.wrong_dts = true;
                                } else if (st.dts - st.pts).abs() > 1000 * 60 * 15 {
                                    st.dts = AV_NOPTS_VALUE;
                                    st.pts = AV_NOPTS_VALUE;
                                }
                                size -= 3;
                                track_size -= 3;
                            }
                            let needs_extradata = type_ == 0
                                && (ctx.streams[idx].codecpar.extradata.is_empty()
                                    || matches!(
                                        codec,
                                        AV_CODEC_ID_AAC
                                            | AV_CODEC_ID_OPUS
                                            | AV_CODEC_ID_FLAC
                                            | AV_CODEC_ID_H264
                                            | AV_CODEC_ID_HEVC
                                            | AV_CODEC_ID_VVC
                                            | AV_CODEC_ID_AV1
                                            | AV_CODEC_ID_VP9
                                    ));
                            if needs_extradata {
                                if track_size > 0 {
                                    let data = read_bytes(io, track_size as usize)?;
                                    if data.len() < track_size as usize {
                                        return Err(AVERROR_EOF);
                                    }
                                    if ctx.streams[idx].codecpar.extradata.is_empty() {
                                        ctx.streams[idx].codecpar.extradata = data;
                                    } else {
                                        let slot = st.stream_type.clamp(0, 3) as usize;
                                        self.new_extradata[slot] = Some(data);
                                    }
                                }
                                let _ = io.avio_seek(st.next, 0);
                                break 'tag;
                            }
                        }

                        if size <= 0 || track_size < 0 {
                            let _ = io.avio_seek(st.next, 0);
                            break 'tag;
                        }
                        if track_size == 0 {
                            // empty data track
                        } else {
                            let data = read_bytes(io, track_size as usize)?;
                            let got = data.len();
                            track_size -= got as i32;
                            size -= got as i32;

                            let frametype = st.flags & FLV_VIDEO_FRAMETYPE_MASK;
                            let mut pkt = AVPacket::new(&data);
                            pkt.dts = st.dts;
                            pkt.pts = if st.pts == AV_NOPTS_VALUE {
                                st.dts
                            } else {
                                st.pts
                            };
                            pkt.stream_index = idx as i32;
                            pkt.pos = st.pos;
                            pkt.time_base = AVRational::new(1, 1000);
                            let slot = st.stream_type.clamp(0, 3) as usize;
                            if !st.multitrack {
                                if let Some(ext) = self.new_extradata[slot].take() {
                                    pkt.side_data.push((AV_PKT_DATA_NEW_EXTRADATA, ext));
                                }
                            }
                            if st.stream_type == FLV_STREAM_TYPE_AUDIO as i32
                                || frametype == FLV_FRAME_KEY
                                || st.stream_type == FLV_STREAM_TYPE_SUBTITLE as i32
                                || st.stream_type == FLV_STREAM_TYPE_DATA as i32
                            {
                                pkt.flags |= pkt_flag::KEY;
                            }
                            produced.push(pkt);
                        }
                    }

                    // next_track
                    if track_size != 0 {
                        if !io.avio_eof() {
                            if track_size > 0 {
                                let target = io.avio_tell() + i64::from(track_size);
                                let _ = io.avio_seek(target, 0);
                                size -= track_size;
                            } else {
                                let _ = io.avio_seek(st.next, 0);
                                break 'tag;
                            }
                        }
                    }

                    if size == 0 {
                        break 'tracks;
                    }
                    if st.multitrack_type == MULTITRACK_TYPE_ONE_TRACK {
                        let _ = io.avio_seek(st.next, 0);
                        break 'tag;
                    }
                    if st.multitrack_type == MULTITRACK_TYPE_MANY_TRACKS_MANY_CODECS {
                        st.codec_id = read_u32be(io)?;
                        size -= 4;
                    }
                    st.track_idx = read_u8(io)?;
                    size -= 1;
                    if io.avio_eof() {
                        break 'tag;
                    }
                }

                redo = false;
            }

            if redo {
                let _ = io.avio_seek(st.next, 0);
            }

            // leave:
            let last = read_u32be_lenient(io);
            if !self.trust_datasize
                && last != st.orig_size as u32 + 11
                && last != st.orig_size as u32 + 10
                && !io.avio_eof()
                && (last != st.orig_size as u32 || last == 0)
                && last != self.sum_flv_tag_size as u32
                && !self.broken_sizes
            {
                let _ = io.avio_seek(st.pos + 1, 0);
                let rr = self.resync(io)?;
                if rr >= 0 {
                    continue 'retry;
                }
                return Err(rr);
            }

            if !redo {
                if let Some(last_pkt) = produced.last() {
                    self.last_ts = last_pkt.dts;
                }
            }
            self.pending.extend(produced);
            return Ok(self.pending.pop_front());
        }
    }

    /// `flv_parse_mod_ex_data`.
    fn parse_mod_ex(
        &mut self,
        io: &mut dyn AvioRead,
        st: &mut TagState,
        size: &mut i32,
    ) -> Result<(), i32> {
        let mut ex_size = i32::from(read_u8(io)?) + 1;
        *size -= 1;
        if ex_size == 256 {
            ex_size = i32::from(read_u8(io)?) * 256 + i32::from(read_u8(io)?) + 1;
            *size -= 2;
        }
        if ex_size >= *size {
            return Err(-22);
        }
        let ex_data = read_bytes(io, ex_size as usize)?;
        *size -= ex_size;
        let ex_type_raw = read_u8(io)?;
        *size -= 1;
        st.pkt_type = ex_type_raw & 0x0f;
        let ex_type = ex_type_raw & 0xf0;
        if ex_type == PACKET_MOD_EX_TYPE_TIMESTAMP_OFFSET_NANO {
            let nano_offset = if ex_data.len() == 3 {
                (u32::from(ex_data[0]) << 16) | (u32::from(ex_data[1]) << 8) | u32::from(ex_data[2])
            } else {
                0
            };
            st.dts += i64::from(nano_offset / 1_000_000);
        }
        Ok(())
    }

    fn find_or_create_stream(
        &mut self,
        ctx: &mut AVFormatContext,
        st: &TagState,
    ) -> Result<usize, i32> {
        let mut found: Option<usize> = None;
        for (i, s) in ctx.streams.iter().enumerate() {
            if st.stream_type == FLV_STREAM_TYPE_AUDIO as i32 {
                if s.codecpar.codec_type == AVMEDIA_TYPE_AUDIO
                    && flv_same_audio_codec(&s.codecpar, st.flags, st.codec_id)
                    && s.id == i32::from(st.track_idx)
                {
                    found = Some(i);
                    break;
                }
            } else if st.stream_type == FLV_STREAM_TYPE_VIDEO as i32 {
                if s.codecpar.codec_type == AVMEDIA_TYPE_VIDEO
                    && flv_same_video_codec(&s.codecpar, st.codec_id)
                    && s.id == i32::from(st.track_idx)
                {
                    found = Some(i);
                    break;
                }
            } else if st.stream_type == FLV_STREAM_TYPE_SUBTITLE as i32 {
                if s.codecpar.codec_type == AVMEDIA_TYPE_SUBTITLE {
                    found = Some(i);
                    break;
                }
            } else if st.stream_type == FLV_STREAM_TYPE_DATA as i32 {
                if s.codecpar.codec_type == AVMEDIA_TYPE_DATA {
                    found = Some(i);
                    break;
                }
            }
        }
        if let Some(i) = found {
            return Ok(i);
        }
        Ok(self.create_stream(ctx, st.stream_type, st.track_idx))
    }

    /// `create_stream`.
    fn create_stream(
        &mut self,
        ctx: &mut AVFormatContext,
        stream_type: i32,
        track_idx: u8,
    ) -> usize {
        let codec_type = match stream_type as usize {
            FLV_STREAM_TYPE_VIDEO => AVMEDIA_TYPE_VIDEO,
            FLV_STREAM_TYPE_AUDIO => AVMEDIA_TYPE_AUDIO,
            FLV_STREAM_TYPE_SUBTITLE => AVMEDIA_TYPE_SUBTITLE,
            _ => AVMEDIA_TYPE_DATA,
        };
        let idx = ctx.streams.len();
        let st = ctx.new_stream();
        st.codecpar.codec_type = codec_type;
        st.id = i32::from(track_idx);
        st.time_base = AVRational::new(1, 1000);
        if track_idx != 0 {
            return idx;
        }
        if codec_type == AVMEDIA_TYPE_AUDIO {
            st.codecpar.bit_rate = self.audio_bit_rate;
            self.missing_streams &= !FLV_HEADER_FLAG_HASAUDIO;
        }
        if codec_type == AVMEDIA_TYPE_VIDEO {
            st.codecpar.bit_rate = self.video_bit_rate;
            self.missing_streams &= !FLV_HEADER_FLAG_HASVIDEO;
            st.avg_frame_rate = self.framerate;
        }
        self.last_keyframe_stream_index = idx as i32;
        idx
    }

    /// `flv_set_audio_codec` + FLV audio flag parsing (legacy tag header).
    fn setup_legacy_audio(&mut self, ctx: &mut AVFormatContext, idx: usize, st: &TagState) {
        let mut channels = if st.flags & FLV_AUDIO_CHANNEL_MASK == FLV_STEREO {
            2
        } else {
            1
        };
        let mut sample_rate = 44100i32
            << ((st.flags & FLV_AUDIO_SAMPLERATE_MASK) >> FLV_AUDIO_SAMPLERATE_OFFSET)
            >> 3;
        let bits_per_coded_sample = if st.flags & FLV_AUDIO_SAMPLESIZE_MASK != 0 {
            16
        } else {
            8
        };
        let par = &mut ctx.streams[idx].codecpar;
        if par.ch_layout.nb_channels == 0 || par.sample_rate == 0 || par.bits_per_coded_sample == 0
        {
            par.ch_layout = default_channel_layout(channels);
            par.sample_rate = sample_rate;
            par.bits_per_coded_sample = bits_per_coded_sample;
        }
        if par.codec_id == 0 {
            flv_set_audio_codec(par, u32::from(st.flags & FLV_AUDIO_CODECID_MASK));
            sample_rate = par.sample_rate;
            channels = par.ch_layout.nb_channels;
            self.last_sample_rate = sample_rate;
            self.last_channels = channels;
        } else {
            let mut tmp = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_NONE);
            tmp.sample_rate = sample_rate;
            tmp.bits_per_coded_sample = bits_per_coded_sample;
            flv_set_audio_codec(&mut tmp, u32::from(st.flags & FLV_AUDIO_CODECID_MASK));
            sample_rate = tmp.sample_rate;
        }
        let _ = sample_rate;
    }

    /// Enhanced-FLV audio: multichannel config payload parsing (basic).
    #[allow(clippy::too_many_arguments)]
    fn setup_enhanced_audio(
        &mut self,
        ctx: &mut AVFormatContext,
        idx: usize,
        io: &mut dyn AvioRead,
        st: &mut TagState,
        size: &mut i32,
        track_size: &mut i32,
    ) -> Result<(), i32> {
        if ctx.streams[idx].codecpar.codec_id == 0 {
            let id = if st.codec_id != 0 {
                st.codec_id
            } else {
                u32::from(st.flags & FLV_AUDIO_CODECID_MASK)
            };
            flv_set_audio_codec(&mut ctx.streams[idx].codecpar, id);
        }
        if st.pkt_type == AUDIO_PACKET_TYPE_MULTICHANNEL_CONFIG {
            let channel_order = read_u8(io)?;
            let channels = i32::from(read_u8(io)?);
            *size -= 2;
            *track_size -= 2;
            let layout = if channel_order == AUDIO_CHANNEL_ORDER_NATIVE {
                let mask = read_u32be(io)?;
                *size -= 4;
                *track_size -= 4;
                ChannelLayout {
                    mask: u64::from(mask),
                    nb_channels: channels,
                }
            } else if channel_order == AUDIO_CHANNEL_ORDER_CUSTOM {
                for _ in 0..channels {
                    let _id = read_u8(io)?;
                    *size -= 1;
                    *track_size -= 1;
                }
                default_channel_layout(channels)
            } else {
                default_channel_layout(channels)
            };
            ctx.streams[idx].codecpar.ch_layout = layout;
        }
        Ok(())
    }

    /// `flv_read_metabody` over an in-memory tag body.
    fn read_metabody(&mut self, ctx: &mut AVFormatContext, payload: &[u8]) -> i32 {
        let mut r = AmfReader::new(payload);
        let name = match amf::parse_value(&mut r, 0) {
            Some(AmfValue::String(s)) => s,
            _ => return TYPE_UNKNOWN,
        };
        if name == "onTextData" {
            return TYPE_ONTEXTDATA;
        }
        if name == "onCaption" {
            return TYPE_ONCAPTION;
        }
        if name == "onCaptionInfo" {
            return TYPE_ONCAPTIONINFO;
        }
        if name != "onMetaData" && name != "onCuePoint" && name != "|RtmpSampleAccess" {
            return TYPE_UNKNOWN;
        }
        let mut video_idx = None;
        let mut audio_idx = None;
        for (i, s) in ctx.streams.iter().enumerate() {
            match s.codecpar.codec_type {
                AVMEDIA_TYPE_VIDEO => {
                    video_idx = Some(i);
                    self.last_keyframe_stream_index = i as i32;
                }
                AVMEDIA_TYPE_AUDIO => {
                    audio_idx = Some(i);
                    if self.last_keyframe_stream_index == -1 {
                        self.last_keyframe_stream_index = i as i32;
                    }
                }
                AVMEDIA_TYPE_SUBTITLE => {}
                _ => {}
            }
        }
        let value = amf::parse_value(&mut r, 0);
        let entries = match value {
            Some(AmfValue::Object(e)) | Some(AmfValue::EcmaArray(e)) => e,
            _ => return 0,
        };
        self.apply_metadata(ctx, &entries, video_idx, audio_idx);
        0
    }

    /// `amf_parse_object` key semantics at depth 1.
    fn apply_metadata(
        &mut self,
        ctx: &mut AVFormatContext,
        entries: &[(String, AmfValue)],
        video_idx: Option<usize>,
        audio_idx: Option<usize>,
    ) {
        for (key, value) in entries {
            let num_val = match value {
                AmfValue::Number(n) => Some(*n),
                AmfValue::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
                _ => None,
            };
            if let Some(n) = num_val {
                match key.as_str() {
                    "duration" => {
                        self.metadata.duration = Some(n);
                        if n >= 0.0 && n < i64::MAX as f64 / AV_TIME_BASE as f64 {
                            ctx.duration = (n * AV_TIME_BASE as f64) as i64;
                        }
                    }
                    "videodatarate" => {
                        self.metadata.videodatarate = Some(n);
                        if (0.0..i32::MAX as f64 / 1024.0).contains(&n) {
                            self.video_bit_rate = (n * 1024.0) as i64;
                        }
                    }
                    "audiodatarate" => {
                        self.metadata.audiodatarate = Some(n);
                        if (0.0..i32::MAX as f64 / 1024.0).contains(&n) {
                            self.audio_bit_rate = (n * 1024.0) as i64;
                        }
                    }
                    "framerate" => {
                        self.metadata.framerate = Some(n);
                        self.framerate = av_d2q(n, 1000);
                        if let Some(vi) = video_idx {
                            ctx.streams[vi].avg_frame_rate = self.framerate;
                        }
                    }
                    "videocodecid" => {
                        self.metadata.videocodecid = Some(n);
                        if self.trust_metadata {
                            if let Some(vi) = video_idx {
                                let _ =
                                    flv_set_video_codec(&mut ctx.streams[vi].codecpar, n as u32);
                            }
                        }
                    }
                    "audiocodecid" => {
                        self.metadata.audiocodecid = Some(n);
                        if self.trust_metadata {
                            if let Some(ai) = audio_idx {
                                let id = ((n as i32) << FLV_AUDIO_CODECID_OFFSET) as u32;
                                flv_set_audio_codec(&mut ctx.streams[ai].codecpar, id);
                            }
                        }
                    }
                    "audiosamplerate" => {
                        self.metadata.audiosamplerate = Some(n);
                        if self.trust_metadata {
                            if let Some(ai) = audio_idx {
                                ctx.streams[ai].codecpar.sample_rate = n as i32;
                            }
                        }
                    }
                    "audiosamplesize" => {
                        self.metadata.audiosamplesize = Some(n);
                        if self.trust_metadata {
                            if let Some(ai) = audio_idx {
                                ctx.streams[ai].codecpar.bits_per_coded_sample = n as i32;
                            }
                        }
                    }
                    "stereo" => {
                        self.metadata.stereo = Some(n != 0.0);
                        if self.trust_metadata {
                            if let Some(ai) = audio_idx {
                                let ch = (n as i32).wrapping_add(1);
                                ctx.streams[ai].codecpar.ch_layout = default_channel_layout(ch);
                            }
                        }
                    }
                    "width" => {
                        self.metadata.width = Some(n);
                        if self.trust_metadata {
                            if let Some(vi) = video_idx {
                                ctx.streams[vi].codecpar.width = n as i32;
                            }
                        }
                    }
                    "height" => {
                        self.metadata.height = Some(n);
                        if self.trust_metadata {
                            if let Some(vi) = video_idx {
                                ctx.streams[vi].codecpar.height = n as i32;
                            }
                        }
                    }
                    "datastream" => {
                        if self.trust_metadata {
                            let idx = self.create_stream(ctx, FLV_STREAM_TYPE_SUBTITLE as i32, 0);
                            ctx.streams[idx].codecpar.codec_id = AV_CODEC_ID_TEXT;
                        }
                    }
                    _ => {}
                }
            } else if let AmfValue::String(s) = value {
                if key == "encoder" {
                    if let Some(rest) = s.strip_prefix("Open Broadcaster Software v0.") {
                        if let Some(ver) =
                            rest.split('.').next().and_then(|v| v.parse::<i32>().ok())
                        {
                            if ver > 0 && ver <= 655 {
                                self.broken_sizes = true;
                            }
                        }
                    }
                } else if key == "metadatacreator" {
                    self.broken_sizes = s == "MEGA" || s.starts_with("FlixEngine");
                }
            }
        }
    }

    /// `parse_keyframes_index` is not ported (no AVIndexEntry); the
    /// `keyframes` object is simply skipped by the AMF parser.

    /// `flv_data_packet` (subtitle text extraction).
    fn flv_data_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        payload: &[u8],
        dts: i64,
        pos: i64,
    ) -> Option<AVPacket> {
        let mut r = AmfReader::new(payload);
        let first = r.rb8()?;
        let mut array = false;
        match first {
            amft::ARRAY => {
                array = true;
                let _ = r.rb32()?;
            }
            amft::MIXEDARRAY => {
                let _ = r.rb32()?;
            }
            amft::OBJECT => {}
            _ => return None,
        }
        let mut text: Option<Vec<u8>> = None;
        loop {
            let name = if array {
                String::new()
            } else {
                let n = r.read_string()?;
                if n.is_empty() {
                    break;
                }
                n
            };
            let ty = r.rb8()?;
            if ty == amft::STRING && (array || name == "text") {
                let len = usize::from(r.rb16()?);
                text = r.read_bytes(len).map(<[u8]>::to_vec);
                break;
            }
            // Skip the value (type byte already consumed).
            if !skip_amf_value(&mut r, ty, 0) {
                return None;
            }
        }
        let data = text?;
        let mut st_idx = None;
        for (i, s) in ctx.streams.iter().enumerate() {
            if s.codecpar.codec_type == AVMEDIA_TYPE_SUBTITLE {
                st_idx = Some(i);
                break;
            }
        }
        let idx = st_idx.unwrap_or_else(|| {
            let idx = self.create_stream(ctx, FLV_STREAM_TYPE_SUBTITLE as i32, 0);
            ctx.streams[idx].codecpar.codec_id = AV_CODEC_ID_TEXT;
            idx
        });
        let mut pkt = AVPacket::new(&data);
        pkt.dts = dts;
        pkt.pts = dts;
        pkt.stream_index = idx as i32;
        pkt.pos = pos;
        pkt.flags |= pkt_flag::KEY;
        Some(pkt)
    }

    /// Basic `colorInfo` metadata parsing (color primaries/trc/space).
    fn parse_color_info(&mut self, payload: &[u8]) {
        // The demuxer stores these in coded side data upstream; our
        // AVCodecParameters has colour fields but the metadata tag is rare.
        // Parse for validation only.
        let mut r = AmfReader::new(payload);
        let _ = amf::parse_value(&mut r, 0);
    }

    /// Duration discovery from the last tag (flv_read_packet seekable path).
    fn maybe_guess_duration(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) {
        if self.searched_for_end || ctx.duration != AV_NOPTS_VALUE {
            return;
        }
        let fsize_total = io.avio_size();
        if fsize_total <= 0 {
            self.searched_for_end = true;
            return;
        }
        let pos = io.avio_tell();
        let mut fsize = fsize_total;
        loop {
            if fsize < 4 || io.avio_seek(fsize - 4, 0).is_err() {
                break;
            }
            let final_size = read_u32be_lenient(io);
            if final_size == 0 || i64::from(final_size) >= fsize {
                break;
            }
            if io.avio_seek(fsize - 3 - i64::from(final_size), 0).is_err() {
                break;
            }
            let body = read_u24be_lenient(io);
            if final_size == body + 11 {
                let ts = read_u24be_lenient(io) | (u32::from(read_u8_lenient(io)) << 24);
                if ts != 0 {
                    ctx.duration = i64::from(ts) * AV_TIME_BASE / 1000;
                    break;
                } else if fsize >= 8 && fsize - 8 >= i64::from(final_size) {
                    fsize -= i64::from(final_size) + 4;
                    continue;
                }
            }
            break;
        }
        let _ = io.avio_seek(pos, 0);
        self.searched_for_end = true;
    }

    /// `resync`: scan forward for two consecutive FLV tags whose sizes are
    /// self-consistent, then seek to the first tag.
    fn resync(&mut self, io: &mut dyn AvioRead) -> Result<i32, i32> {
        let pos = io.avio_tell();
        let mut window: Vec<u8> = Vec::new();
        let mut base: i64 = 0;
        let mut i_abs: i64 = -1;
        let mut chunk = [0u8; 8192];
        loop {
            let n = io.avio_read(&mut chunk)?;
            // Upstream's `for (i = 0; !avio_feof(pb); i++)` runs one extra
            // iteration past the last real byte (avio_r8 returns 0 and sets
            // eof_reached). Replicate that so a tag ending exactly at EOF is
            // still recognised.
            let fake = n == 0;
            let bytes: &[u8] = if fake { &[0u8] } else { &chunk[..n] };
            for &b in bytes {
                i_abs += 1;
                window.push(b);
                if i_abs >= 8 && pos != 0 {
                    let s = (i_abs - 8 - base) as usize;
                    let d = &window[s..s + 8];
                    if d[0] == b'F' && d[1] == b'L' && d[2] == b'V' && d[3] < 5 && d[5] == 0 {
                        self.time_offset = self.last_ts + 1;
                        self.time_pos = io.avio_tell();
                    }
                }
                if i_abs > 22 {
                    let i = i_abs;
                    let lim = i.min(RESYNC_BUFFER_SIZE as i64);
                    let idx = |a: i64| (a - base) as usize;
                    if i - 4 >= base {
                        let lsize2 = u64::from(rb32(&window[idx(i - 4)..idx(i - 4) + 4]));
                        if lsize2 >= 11 && lsize2 + 8 < lim as u64 {
                            let l2 = lsize2 as i64;
                            let size2 = u64::from(rb24(&window[idx(i - l2 - 3)..]));
                            let lsize1 = u64::from(rb32(&window[idx(i - l2 - 8)..]));
                            if lsize1 >= 11 && lsize1 + 8 + lsize2 < lim as u64 {
                                let l1 = lsize1 as i64;
                                let tag1 = i - l1 - l2 - 8;
                                let size1 = u64::from(rb24(&window[idx(tag1 + 1)..]));
                                if size1 == lsize1 - 11 && size2 == lsize2 - 11 {
                                    let _ = io.avio_seek(pos + tag1, 0);
                                    return Ok(1);
                                }
                            }
                        }
                    }
                }
            }
            if fake {
                break;
            }
            // Keep at most ~3 MiB; references never reach further back than
            // two RESYNC_BUFFER_SIZE windows.
            if window.len() > 3 * RESYNC_BUFFER_SIZE {
                let drop = window.len() - 2 * RESYNC_BUFFER_SIZE;
                window.drain(..drop);
                base += drop as i64;
            }
        }
        Ok(AVERROR_EOF)
    }
}

fn read_u24be_lenient(io: &mut dyn AvioRead) -> u32 {
    let a = read_u8_lenient(io);
    let b = read_u8_lenient(io);
    let c = read_u8_lenient(io);
    u32::from_be_bytes([0, a, b, c])
}

/// `amf_skip_tag` with the type byte already consumed.
fn skip_amf_value(r: &mut AmfReader<'_>, ty: u8, depth: usize) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match ty {
        amft::NUMBER => r.skip(8).is_some(),
        amft::BOOL => r.skip(1).is_some(),
        amft::STRING => match r.rb16() {
            Some(len) => r.skip(usize::from(len)).is_some(),
            None => false,
        },
        amft::ARRAY | amft::MIXEDARRAY | amft::OBJECT => {
            let is_array = ty == amft::ARRAY;
            let count = if is_array || ty == amft::MIXEDARRAY {
                match r.rb32() {
                    Some(v) => i64::from(v),
                    None => return false,
                }
            } else {
                -1
            };
            let mut remaining = count;
            loop {
                if !is_array {
                    let name = match r.read_string() {
                        Some(n) => n,
                        None => return false,
                    };
                    if name.is_empty() {
                        return r.rb8().is_some();
                    }
                } else if remaining <= 0 {
                    return true;
                } else {
                    remaining -= 1;
                }
                let ty2 = match r.rb8() {
                    Some(t) => t,
                    None => return false,
                };
                if !skip_amf_value(r, ty2, depth + 1) {
                    return false;
                }
            }
        }
        amft::NULL | amft::OBJECT_END => true,
        _ => false,
    }
}

impl InputFormat for FlvDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "flv"
    }

    fn long_name(&self) -> &'static str {
        "FLV (Flash Video)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.format_name = "flv".to_string();
        ctx.format_long_name = "FLV (Flash Video)".to_string();
        // avio_skip(4); flags = avio_r8(); offset = avio_rb32();
        let _sig = read_bytes(io, 4)?;
        let flags = read_u8_lenient(io);
        self.missing_streams = flags & (FLV_HEADER_FLAG_HASVIDEO | FLV_HEADER_FLAG_HASAUDIO);
        let offset = read_u32be_lenient(io);
        let _ = io.avio_seek(i64::from(offset), 0);
        // PreviousTagSize0, always 0 in a standard file.
        let _pre_tag_size = read_u32be_lenient(io);
        ctx.start_time = 0;
        self.sum_flv_tag_size = 0;
        self.last_keyframe_stream_index = -1;
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        loop {
            if let Some(p) = self.pending.pop_front() {
                return Ok(p);
            }
            if let Some(p) = self.read_tag(ctx, io)? {
                return Ok(p);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn tag(type_: u8, dts: u32, body: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.push(type_);
        v.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
        v.extend_from_slice(&dts.to_be_bytes()[1..]);
        v.push((dts >> 24) as u8);
        v.extend_from_slice(&[0, 0, 0]);
        v.extend_from_slice(body);
        v.extend_from_slice(&((body.len() + 11) as u32).to_be_bytes());
        v
    }

    fn flv_file(tags: &[Vec<u8>], has_audio: bool, has_video: bool) -> Vec<u8> {
        let mut f = b"FLV\x01".to_vec();
        f.push(u8::from(has_audio) * 4 | u8::from(has_video));
        f.extend_from_slice(&9u32.to_be_bytes());
        f.extend_from_slice(&0u32.to_be_bytes());
        for t in tags {
            f.extend_from_slice(t);
        }
        f
    }

    fn demux_all(data: &[u8]) -> (FlvDemuxer, AVFormatContext, Vec<AVPacket>) {
        let mut d = FlvDemuxer::new();
        let mut ctx = AVFormatContext::new("mem.flv");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io).unwrap();
        let mut pkts = Vec::new();
        loop {
            match d.read_packet(&mut ctx, &mut io) {
                Ok(p) => pkts.push(p),
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF);
                    break;
                }
            }
        }
        (d, ctx, pkts)
    }

    #[test]
    fn probe_accepts_flv_signature() {
        let mut data = flv_file(&[], false, false);
        data.resize(200, 0);
        assert_eq!(FlvDemuxer::probe_bytes(&data), 100);
        assert_eq!(FlvDemuxer::probe_bytes(b"not an flv"), 0);
        // Live RTMP streams carry "NGINX RTMP" 40 bytes after the data offset.
        let mut live = data.clone();
        live[9 + 40..9 + 50].copy_from_slice(b"NGINX RTMP");
        assert_eq!(FlvDemuxer::probe_bytes(&live), 0);
    }

    #[test]
    fn empty_stream_eof() {
        let mut d = FlvDemuxer::new();
        let mut ctx = AVFormatContext::new("empty.flv");
        let mut io = MemoryIo::from_slice(&[]);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn demux_mp3_audio_tag() {
        // flags 0x2e: MP3, 44.1kHz, 16-bit, mono; payload is one frame.
        let mut body = vec![0x2e];
        body.extend_from_slice(&[0xAA; 104]);
        let data = flv_file(&[tag(FLV_TAG_TYPE_AUDIO, 10, &body)], true, false);
        let (_d, ctx, pkts) = demux_all(&data);
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_MP3);
        assert_eq!(st.codecpar.sample_rate, 44100);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.time_base, AVRational::new(1, 1000));
        assert_eq!(pkts.len(), 1);
        assert_eq!(pkts[0].size(), 104);
        assert_eq!(pkts[0].dts, 10);
        assert_eq!(pkts[0].pts, 10);
        assert!(pkts[0].flags & pkt_flag::KEY != 0);
        assert_eq!(pkts[0].pos, 13);
    }

    #[test]
    fn demux_vp6f_extradata_and_keyframe_flags() {
        // Video flags: keyframe | VP6 codec (0x14), then 1 extradata byte.
        let mut body = vec![0x14, 0x77];
        body.extend_from_slice(&[0xBB; 32]);
        let data = flv_file(&[tag(FLV_TAG_TYPE_VIDEO, 0, &body)], false, true);
        let (_d, ctx, pkts) = demux_all(&data);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_VP6F);
        assert_eq!(st.codecpar.extradata, vec![0x77]);
        assert_eq!(pkts.len(), 1);
        assert_eq!(pkts[0].size(), 32);
        assert!(pkts[0].flags & pkt_flag::KEY != 0);
    }

    #[test]
    fn demux_h264_sequence_header_then_frame_with_cts() {
        let mut seq = vec![0x17, 0x00, 0x00, 0x00, 0x00];
        seq.extend_from_slice(&[0x01, 0x42, 0xC0, 0x0A]); // fake avcC
        let mut frame = vec![0x17, 0x01, 0x00, 0x00, 0x28]; // cts = +40
        frame.extend_from_slice(&[0u8; 64]);
        let data = flv_file(
            &[
                tag(FLV_TAG_TYPE_VIDEO, 0, &seq),
                tag(FLV_TAG_TYPE_VIDEO, 100, &frame),
            ],
            false,
            true,
        );
        let (_d, ctx, pkts) = demux_all(&data);
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_H264);
        assert_eq!(ctx.streams[0].codecpar.extradata.len(), 4);
        assert_eq!(pkts.len(), 1);
        assert_eq!(pkts[0].dts, 100);
        assert_eq!(pkts[0].pts, 140);
        assert_eq!(pkts[0].size(), 64);
    }

    #[test]
    fn demux_aac_sequence_header_and_raw() {
        let mut seq = vec![0xAF, 0x00];
        seq.extend_from_slice(&[0x12, 0x08]);
        let mut raw = vec![0xAF, 0x01];
        raw.extend_from_slice(&[0xCE; 20]);
        let data = flv_file(
            &[
                tag(FLV_TAG_TYPE_AUDIO, 0, &seq),
                tag(FLV_TAG_TYPE_AUDIO, 500, &raw),
            ],
            true,
            false,
        );
        let (_d, ctx, pkts) = demux_all(&data);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_AAC);
        assert_eq!(ctx.streams[0].codecpar.extradata, vec![0x12, 0x08]);
        assert_eq!(pkts.len(), 1);
        assert_eq!(pkts[0].size(), 20);
        assert_eq!(pkts[0].dts, 500);
    }

    #[test]
    fn trust_metadata_applies_stream_fields() {
        let mut vbody = vec![0x12];
        vbody.extend_from_slice(&[0xAA; 16]);
        let video = tag(FLV_TAG_TYPE_VIDEO, 0, &vbody);
        let mut meta = Vec::new();
        meta.push(amft::STRING);
        amf::put_string(&mut meta, "onMetaData");
        meta.push(amft::MIXEDARRAY);
        meta.extend_from_slice(&4u32.to_be_bytes());
        amf::put_string(&mut meta, "width");
        amf::put_double(&mut meta, 320.0);
        amf::put_string(&mut meta, "height");
        amf::put_double(&mut meta, 240.0);
        amf::put_string(&mut meta, "framerate");
        amf::put_double(&mut meta, 25.0);
        amf::put_string(&mut meta, "videocodecid");
        amf::put_double(&mut meta, 2.0);
        amf::put_string(&mut meta, "");
        meta.push(AMF_END_OF_OBJECT);
        let metadata = tag(FLV_TAG_TYPE_META, 0, &meta);
        let data = flv_file(&[video, metadata], false, true);

        // Default: metadata is recorded but not trusted for stream setup.
        let (d, ctx, _) = demux_all(&data);
        assert_eq!(ctx.streams[0].codecpar.width, 0);
        assert_eq!(d.metadata().width, Some(320.0));

        // flv_metadata=1 applies the fields to the existing video stream.
        let mut d = FlvDemuxer::new();
        d.set_trust_metadata(true);
        let mut ctx = AVFormatContext::new("trust.flv");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        while d.read_packet(&mut ctx, &mut io).is_ok() {}
        assert_eq!(ctx.streams[0].codecpar.width, 320);
        assert_eq!(ctx.streams[0].codecpar.height, 240);
        assert_eq!(ctx.streams[0].avg_frame_rate, AVRational::new(25, 1));
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_FLV1);
    }

    #[test]
    fn metadata_tag_sets_duration_and_fields() {
        let mut body = Vec::new();
        body.push(amft::STRING);
        amf::put_string(&mut body, "onMetaData");
        body.push(amft::MIXEDARRAY);
        body.extend_from_slice(&3u32.to_be_bytes());
        amf::put_string(&mut body, "duration");
        amf::put_double(&mut body, 0.5);
        amf::put_string(&mut body, "width");
        amf::put_double(&mut body, 64.0);
        amf::put_string(&mut body, "stereo");
        amf::put_bool(&mut body, true);
        amf::put_string(&mut body, "");
        body.push(AMF_END_OF_OBJECT);
        let data = flv_file(&[tag(FLV_TAG_TYPE_META, 0, &body)], false, false);
        let (d, ctx, pkts) = demux_all(&data);
        assert!(pkts.is_empty());
        assert_eq!(ctx.duration, 500_000);
        assert_eq!(d.metadata().duration, Some(0.5));
        assert_eq!(d.metadata().width, Some(64.0));
        assert_eq!(d.metadata().stereo, Some(true));
    }

    #[test]
    fn tag_with_extended_timestamp() {
        let mut body = vec![0x2e];
        body.extend_from_slice(&[0xAA; 10]);
        // dts = 0x01_0000_00 = 16 777 216 ms, beyond 24 bits.
        let data = flv_file(&[tag(FLV_TAG_TYPE_AUDIO, 0x0100_0000, &body)], true, false);
        let (_d, _ctx, pkts) = demux_all(&data);
        assert_eq!(pkts.len(), 1);
        assert_eq!(pkts[0].dts, 0x0100_0000);
    }

    #[test]
    fn resync_after_bad_previous_tag_size() {
        let mut body1 = vec![0x2e];
        body1.extend_from_slice(&[0x11; 10]);
        let mut t1 = tag(FLV_TAG_TYPE_AUDIO, 0, &body1);
        let n = t1.len();
        t1[n - 4..].copy_from_slice(&0xdead_beefu32.to_be_bytes());
        let t2 = tag(FLV_TAG_TYPE_AUDIO, 10, &[0x2e, 0x22, 0x22]);
        let t3 = tag(FLV_TAG_TYPE_AUDIO, 20, &[0x2e, 0x33, 0x33]);
        let data = flv_file(&[t1, t2, t3], true, false);
        let (_d, _ctx, pkts) = demux_all(&data);
        // The packet whose tag had a broken PreviousTagSize is discarded
        // (upstream av_packet_unref before the retry), then demux resumes.
        assert_eq!(
            pkts.len(),
            2,
            "dts: {:?}",
            pkts.iter().map(|p| p.dts).collect::<Vec<_>>()
        );
        assert_eq!(pkts[0].dts, 10);
        assert_eq!(pkts[1].dts, 20);
    }
}
