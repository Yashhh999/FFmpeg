//! MPEG-TS muxer — port of `libavformat/mpegtsenc.c` (release/9.1).
//!
//! Literal port of the upstream muxer for the single-service configuration
//! (`s->nb_programs == 0`), which is what this crate's `AVFormatContext`
//! models (it has no `AVProgram` list):
//!
//! - PAT / PMT / SDT / NIT sections with CRC-32/MPEG-2
//!   (`mpegts_write_section` / `mpegts_write_section1`)
//! - PMT stream-type mapping and registration/extension descriptors for
//!   every codec upstream writes one for (AC-3, EAC-3, Opus, S302M, DTS,
//!   TrueHD, H.264, HEVC, VVC, CAVS/AVS2/AVS3, VC-1, Dirac, KLV, SMPTE 2038,
//!   timed ID3, DVB subtitles, teletext, ARIB captions)
//! - PES packetisation with PTS/DTS, PCR insertion, adaptation-field
//!   stuffing, continuity counters, random-access indicator, DVB subtitle
//!   PES framing, teletext header stuffing, Dirac / Blu-ray AC-3 PES
//!   extensions
//! - VBR (`muxrate=1`) and CBR (`muxrate>1`) modes, including null-packet
//!   insertion and the `next_pcr` scheduling loop
//! - dedicated PCR PID (`mpegts_pcr_pid`) with adaptation-only PCR packets
//! - audio PES accumulation (`pes_payload_size`, max audio delay, Opus
//!   120 ms grouping) flushed in `write_trailer`
//! - AAC ADTS wrapping (port of the internal `adts` muxer), Annex-B AUD
//!   insertion for H.264 / HEVC / VVC
//! - M2TS mode (4-byte TP_extra_header + 192-byte packets)
//!
//! Known structural limits (documented in the crate docs / tests):
//! - no `AVProgram` support, so exactly one service is written; service
//!   name/provider come from `set_service_name` / `set_service_provider`
//!   (upstream reads them from `AVFormatContext.metadata`, which this core
//!   does not have);
//! - no stream groups, so the LCEVC linkage descriptors are not written;
//! - the `latm` flag is accepted but LATM packetisation (a separate muxer
//!   upstream) is not implemented; AAC is always written as ADTS.
//!
//! The interleaving queue (`av_interleaved_write_frame`) lives outside this
//! muxer upstream as well: packets are written in the order they are given.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, OutputFormat, disposition};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_INVALIDDATA, AVPacket, AVRational, AvRounding, av_rescale,
    av_rescale_q, av_rescale_rnd, pkt_flag,
};

use crate::crc::crc32_mpeg2_bytes;
use crate::demux::{
    STREAM_TYPE_ATSC_AUDIO_AC3, STREAM_TYPE_ATSC_AUDIO_EAC3, STREAM_TYPE_AUDIO_AAC,
    STREAM_TYPE_AUDIO_AAC_LATM, STREAM_TYPE_AUDIO_MPEG1, STREAM_TYPE_AUDIO_MPEG2,
    STREAM_TYPE_BLURAY_AUDIO_AC3, STREAM_TYPE_BLURAY_AUDIO_DTS, STREAM_TYPE_BLURAY_AUDIO_DTS_HD,
    STREAM_TYPE_BLURAY_AUDIO_EAC3, STREAM_TYPE_BLURAY_AUDIO_PCM_BLURAY,
    STREAM_TYPE_BLURAY_AUDIO_TRUEHD, STREAM_TYPE_BLURAY_SUBTITLE_PGS,
    STREAM_TYPE_BLURAY_SUBTITLE_TEXT, STREAM_TYPE_METADATA, STREAM_TYPE_PRIVATE_DATA,
    STREAM_TYPE_VIDEO_AVS2, STREAM_TYPE_VIDEO_AVS3, STREAM_TYPE_VIDEO_CAVS,
    STREAM_TYPE_VIDEO_DIRAC, STREAM_TYPE_VIDEO_H264, STREAM_TYPE_VIDEO_HEVC,
    STREAM_TYPE_VIDEO_LCEVC, STREAM_TYPE_VIDEO_MPEG2, STREAM_TYPE_VIDEO_MPEG4,
    STREAM_TYPE_VIDEO_VC1, STREAM_TYPE_VIDEO_VVC, SYNC_BYTE, TS_PACKET_SIZE,
};

/// 27 MHz clock of PCR / PTS arithmetic.
const PCR_TIME_BASE: i64 = 27_000_000;
/// `SYSTEM_CLOCK_FREQUENCY_DIVISOR`: 27 MHz -> 90 kHz.
const SYSTEM_CLOCK_FREQUENCY_DIVISOR: i64 = 300;
/// `AV_TIME_BASE`.
const AV_TIME_BASE: i64 = 1_000_000;

const DEFAULT_PES_HEADER_FREQ: i64 = 16;
const DEFAULT_PES_PAYLOAD_SIZE: i64 = (DEFAULT_PES_HEADER_FREQ - 1) * 184 + 170;
/// The section length is 12 bits; the first 2 are 0, remaining 10 must not
/// exceed 1021.
const SECTION_LENGTH: usize = 1020;

const PAT_TID: u8 = 0x00;
const PMT_TID: u8 = 0x02;
const NIT_TID: u8 = 0x40;
const SDT_TID: u8 = 0x42;

const PAT_PID: u16 = 0x0000;
const NIT_PID: u16 = 0x0010;
const SDT_PID: u16 = 0x0011;
const NULL_PID: u16 = 0x1FFF;
/// `FIRST_OTHER_PID` (mpegts.h).
const FIRST_OTHER_PID: i32 = 0x0020;
/// `LAST_OTHER_PID` (mpegts.h).
const LAST_OTHER_PID: i32 = 0x1FFA;

const DEFAULT_PROVIDER_NAME: &str = "FFmpeg";
const DEFAULT_SERVICE_NAME: &str = "Service";

const SDT_RETRANS_TIME_MS: i64 = 500;
const PAT_RETRANS_TIME_MS: i64 = 100;
const PCR_RETRANS_TIME_MS: i64 = 20;
const NIT_RETRANS_TIME_MS: i64 = 500;

const M2TS_PMT_PID: u16 = 0x0100;
const M2TS_VIDEO_PID: u16 = 0x1011;
const M2TS_AUDIO_START_PID: u16 = 0x1100;
const M2TS_PGSSUB_START_PID: u16 = 0x1200;
const M2TS_TEXTSUB_PID: u16 = 0x1800;

/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -12;
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// PES stream ids (ISO/IEC 13818-1 Table 2-22).
mod stream_id {
    pub const PROGRAM_STREAM_MAP: i32 = 0xbc;
    pub const PRIVATE_STREAM_1: i32 = 0xbd;
    pub const PADDING_STREAM: i32 = 0xbe;
    pub const PRIVATE_STREAM_2: i32 = 0xbf;
    pub const AUDIO_STREAM_0: i32 = 0xc0;
    pub const VIDEO_STREAM_0: i32 = 0xe0;
    pub const ECM_STREAM: i32 = 0xf0;
    pub const EMM_STREAM: i32 = 0xf1;
    pub const DSMCC_STREAM: i32 = 0xf2;
    pub const TYPE_E_STREAM: i32 = 0xf8;
    pub const METADATA_STREAM: i32 = 0xfc;
    pub const EXTENDED_STREAM_ID: i32 = 0xfd;
    pub const PROGRAM_STREAM_DIRECTORY: i32 = 0xff;
}

/// Descriptor tags used by the muxer.
mod desc_tag {
    pub const REGISTRATION: u8 = 0x05;
    pub const ISO_639_LANGUAGE: u8 = 0x0a;
    pub const METADATA: u8 = 0x26;
    pub const NETWORK_NAME: u8 = 0x40;
    pub const SERVICE_LIST: u8 = 0x41;
    pub const SERVICE: u8 = 0x48;
    pub const STREAM_IDENTIFIER: u8 = 0x52;
    pub const TELETEXT: u8 = 0x56;
    pub const SUBTITLING: u8 = 0x59;
    pub const AC3: u8 = 0x6a;
    pub const ENHANCED_AC3: u8 = 0x7a;
    pub const DVB_EXTENSION: u8 = 0x7f;
    pub const DATA_COMPONENT: u8 = 0xfd;
}

/// `mpegts_flags` option values.
pub mod flags {
    pub const REEMIT_PAT_PMT: i32 = 0x01;
    pub const AAC_LATM: i32 = 0x02;
    pub const PAT_PMT_AT_FRAMES: i32 = 0x04;
    pub const SYSTEM_B: i32 = 0x08;
    pub const DISCONT: i32 = 0x10;
    pub const NIT: i32 = 0x20;
    pub const OMIT_RAI: i32 = 0x40;
}

/// `service_type` option values (ETSI 300 468).
pub mod service_type {
    pub const DIGITAL_TV: i32 = 0x01;
    pub const DIGITAL_RADIO: i32 = 0x02;
    pub const TELETEXT: i32 = 0x03;
    pub const ADVANCED_CODEC_DIGITAL_RADIO: i32 = 0x0A;
    pub const MPEG2_DIGITAL_HDTV: i32 = 0x11;
    pub const ADVANCED_CODEC_DIGITAL_SDTV: i32 = 0x16;
    pub const ADVANCED_CODEC_DIGITAL_HDTV: i32 = 0x19;
    pub const HEVC_DIGITAL_HDTV: i32 = 0x1F;
}

/// `AV_PKT_DATA_SKIP_SAMPLES`.
const AV_PKT_DATA_SKIP_SAMPLES: i32 = 10;
/// `AV_PROFILE_ARIB_PROFILE_A` / `_C` (libavcodec/profiles.h).
const AV_PROFILE_ARIB_PROFILE_A: i32 = 0x30;
const AV_PROFILE_ARIB_PROFILE_C: i32 = 0x87;
/// `AV_PROFILE_KLVA_SYNC`.
const AV_PROFILE_KLVA_SYNC: i32 = 0;

/// One DVB SI section writer state (`MpegTSSection`).
#[derive(Debug, Clone, Copy)]
struct MpegTsSection {
    pid: u16,
    cc: u8,
    discontinuity: bool,
}

impl MpegTsSection {
    const fn new(pid: u16) -> Self {
        Self {
            pid,
            cc: 15,
            discontinuity: false,
        }
    }
}

/// `DVBAC3Descriptor`.
#[derive(Debug, Clone, Copy, Default)]
struct DvbAc3Descriptor {
    component_type_flag: u8,
    bsid_flag: u8,
    mainid_flag: u8,
    asvc_flag: u8,
    component_type: u8,
    bsid: u8,
    mainid: u8,
    asvc: u8,
}

/// `MpegTSService` (one DVB service / PMT).
struct MpegTsService {
    pmt: MpegTsSection,
    sid: u16,
    name: Vec<u8>,
    provider_name: Vec<u8>,
    pcr_pid: i32,
}

/// Per-stream muxer state (`MpegTSWriteStream`).
struct MpegTsStream {
    pid: u16,
    cc: u8,
    discontinuity: bool,
    payload: Vec<u8>,
    first_timestamp_checked: bool,
    prev_payload_key: bool,
    payload_pts: i64,
    payload_dts: i64,
    payload_flags: i32,
    pcr_period: i64,
    last_pcr: i64,
    opus_queued_samples: i32,
    opus_pending_trim_start: i32,
    dvb_ac3_desc: Option<DvbAc3Descriptor>,
    /// Parsed AudioSpecificConfig for the internal ADTS wrapper.
    adts: Option<AdtsConfig>,
}

impl MpegTsStream {
    fn new(pid: u16) -> Self {
        Self {
            pid,
            cc: 15,
            discontinuity: false,
            payload: Vec::new(),
            first_timestamp_checked: false,
            prev_payload_key: false,
            payload_pts: AV_NOPTS_VALUE,
            payload_dts: AV_NOPTS_VALUE,
            payload_flags: 0,
            pcr_period: 0,
            last_pcr: 0,
            opus_queued_samples: 0,
            opus_pending_trim_start: 0,
            dvb_ac3_desc: None,
            adts: None,
        }
    }
}

/// MPEG-TS muxer (`MpegTSWrite`).
pub struct MpegTsMuxer {
    // ---- options (AVOption defaults) ----
    transport_stream_id: i32,
    original_network_id: i32,
    service_id: i32,
    service_type: i32,
    pmt_start_pid: i32,
    start_pid: i32,
    m2ts_mode: i8,
    mux_rate: i32,
    pes_payload_size: i32,
    flags: i32,
    copyts: i8,
    tables_version: i32,
    pat_period_us: i64,
    sdt_period_us: i64,
    nit_period_us: i64,
    omit_video_pes_length: bool,
    pcr_period_ms: i32,
    pcr_pid: i32,
    /// `AVFormatContext.max_delay` (ffmpeg CLI default 700000).
    max_delay: i64,

    // ---- runtime state ----
    pat: MpegTsSection,
    sdt: MpegTsSection,
    nit: MpegTsSection,
    service: Option<MpegTsService>,
    streams: Vec<MpegTsStream>,
    sdt_period: i64,
    pat_period: i64,
    nit_period: i64,
    first_pcr: i64,
    first_dts_checked: bool,
    next_pcr: i64,
    total_size: i64,
    m2ts_video_pid: u16,
    m2ts_audio_pid: u16,
    m2ts_pgssub_pid: u16,
    m2ts_textsub_pid: u16,
    last_pat_ts: i64,
    last_sdt_ts: i64,
    last_nit_ts: i64,
    provider_name: Vec<u8>,
    pcr_stream_pcr_period: i64,
    pcr_stream_last_pcr: i64,
    configured: bool,
    service_name_override: Option<String>,
    service_provider_override: Option<String>,
}

impl Default for MpegTsMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MpegTsMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            transport_stream_id: 0x0001,
            original_network_id: 0xff01,
            service_id: 0x0001,
            service_type: service_type::DIGITAL_TV,
            pmt_start_pid: 0x1000,
            start_pid: 0x0100,
            m2ts_mode: -1,
            mux_rate: 1,
            pes_payload_size: DEFAULT_PES_PAYLOAD_SIZE as i32,
            flags: 0,
            copyts: -1,
            tables_version: 0,
            pat_period_us: PAT_RETRANS_TIME_MS * 1000,
            sdt_period_us: SDT_RETRANS_TIME_MS * 1000,
            nit_period_us: NIT_RETRANS_TIME_MS * 1000,
            omit_video_pes_length: true,
            pcr_period_ms: -1,
            pcr_pid: -1,
            max_delay: 700_000,
            pat: MpegTsSection::new(PAT_PID),
            sdt: MpegTsSection::new(SDT_PID),
            nit: MpegTsSection::new(NIT_PID),
            service: None,
            streams: Vec::new(),
            sdt_period: 0,
            pat_period: 0,
            nit_period: 0,
            first_pcr: 0,
            first_dts_checked: false,
            next_pcr: 0,
            total_size: 0,
            m2ts_video_pid: M2TS_VIDEO_PID,
            m2ts_audio_pid: M2TS_AUDIO_START_PID,
            m2ts_pgssub_pid: M2TS_PGSSUB_START_PID,
            m2ts_textsub_pid: M2TS_TEXTSUB_PID,
            last_pat_ts: AV_NOPTS_VALUE,
            last_sdt_ts: AV_NOPTS_VALUE,
            last_nit_ts: AV_NOPTS_VALUE,
            provider_name: Vec::new(),
            pcr_stream_pcr_period: 0,
            pcr_stream_last_pcr: 0,
            configured: false,
            service_name_override: None,
            service_provider_override: None,
        }
    }

    // ----- option setters (mirror the AVOptions in mpegtsenc.c) -----

    /// `mpegts_transport_stream_id`.
    pub fn set_transport_stream_id(&mut self, id: i32) {
        self.transport_stream_id = id;
    }

    /// `mpegts_original_network_id`.
    pub fn set_original_network_id(&mut self, id: i32) {
        self.original_network_id = id;
    }

    /// `mpegts_service_id`.
    pub fn set_service_id(&mut self, id: i32) {
        self.service_id = id;
    }

    /// `mpegts_service_type` (see [`service_type`]).
    pub fn set_service_type(&mut self, ty: i32) {
        self.service_type = ty;
    }

    /// `mpegts_pmt_start_pid`.
    pub fn set_pmt_start_pid(&mut self, pid: i32) {
        self.pmt_start_pid = pid;
    }

    /// `mpegts_start_pid`.
    pub fn set_start_pid(&mut self, pid: i32) {
        self.start_pid = pid;
    }

    /// `mpegts_m2ts_mode`. Upstream default is -1 (auto by file extension).
    pub fn set_m2ts_mode(&mut self, enable: bool) {
        self.m2ts_mode = i8::from(enable);
    }

    /// `muxrate`: 1 = VBR (default), >1 = constant bitrate in bits/s, with
    /// null-packet padding.
    pub fn set_mux_rate(&mut self, rate: i32) {
        self.mux_rate = rate;
    }

    /// `pes_payload_size`: minimum PES packet payload in bytes.
    pub fn set_pes_payload_size(&mut self, size: i32) {
        self.pes_payload_size = size;
    }

    /// `mpegts_flags` (see [`flags`]).
    pub fn set_flags(&mut self, flags: i32) {
        self.flags = flags;
    }

    /// `mpegts_copyts`: don't offset DTS/PTS.
    pub fn set_copyts(&mut self, copy: bool) {
        self.copyts = i8::from(copy);
    }

    /// `tables_version` (0..=31).
    pub fn set_tables_version(&mut self, version: i32) {
        self.tables_version = version;
    }

    /// `omit_video_pes_length`.
    pub fn set_omit_video_pes_length(&mut self, omit: bool) {
        self.omit_video_pes_length = omit;
    }

    /// `pcr_period` in milliseconds (-1 = automatic).
    pub fn set_pcr_period_ms(&mut self, ms: i32) {
        self.pcr_period_ms = ms;
    }

    /// `mpegts_pcr_pid`: dedicated PCR PID (-1 = PCR on video/first stream).
    pub fn set_pcr_pid(&mut self, pid: i32) {
        self.pcr_pid = pid;
    }

    /// `pat_period` in microseconds.
    pub fn set_pat_period_us(&mut self, us: i64) {
        self.pat_period_us = us;
    }

    /// `sdt_period` in microseconds.
    pub fn set_sdt_period_us(&mut self, us: i64) {
        self.sdt_period_us = us;
    }

    /// `nit_period` in microseconds.
    pub fn set_nit_period_us(&mut self, us: i64) {
        self.nit_period_us = us;
    }

    /// `AVFormatContext.max_delay` in microseconds (ffmpeg CLI default
    /// 700000). 0 disables timestamp shifting.
    pub fn set_max_delay(&mut self, delay_us: i64) {
        self.max_delay = delay_us;
    }

    /// Service name written to the SDT service descriptor (upstream takes it
    /// from `AVFormatContext.metadata` key `service_name` / `title`; this
    /// core's format context has no metadata dictionary).
    pub fn set_service_name(&mut self, name: &str) {
        self.service_name_override = Some(name.to_string());
    }

    /// Service provider name (upstream metadata key `service_provider`).
    pub fn set_service_provider(&mut self, provider: &str) {
        self.service_provider_override = Some(provider.to_string());
    }

    fn get_pcr(&self) -> i64 {
        av_rescale(
            self.total_size + 11,
            8 * PCR_TIME_BASE,
            i64::from(self.mux_rate),
        ) + self.first_pcr
    }

    fn emit_packet(&mut self, io: &mut dyn AvioWrite, packet: &[u8; TS_PACKET_SIZE]) {
        if self.m2ts_mode > 0 {
            let pcr = self.get_pcr();
            let tp_extra_header = (pcr % 0x3fff_ffff) as u32;
            let _ = io.avio_write(&tp_extra_header.to_be_bytes());
        }
        let _ = io.avio_write(packet);
        self.total_size += TS_PACKET_SIZE as i64;
    }

    /// Write a single null TS packet (`mpegts_insert_null_packet`).
    fn insert_null_packet(&mut self, io: &mut dyn AvioWrite) {
        let mut buf = [0xffu8; TS_PACKET_SIZE];
        buf[0] = SYNC_BYTE;
        buf[1] = (NULL_PID >> 8) as u8;
        buf[2] = (NULL_PID & 0xff) as u8;
        buf[3] = 0x10;
        self.emit_packet(io, &buf);
    }

    /// Write a single TS packet with a PCR and no payload
    /// (`mpegts_insert_pcr_only_pid`). The continuity counter does not
    /// increment for adaptation-only packets (13818-1 §2.4.3.3).
    fn insert_pcr_only_pid(
        &mut self,
        io: &mut dyn AvioWrite,
        pid: u16,
        cc: u8,
        discontinuity: bool,
    ) {
        let mut buf = [0xffu8; TS_PACKET_SIZE];
        buf[0] = SYNC_BYTE;
        buf[1] = ((pid >> 8) & 0x1f) as u8;
        buf[2] = (pid & 0xff) as u8;
        buf[3] = 0x20 | (cc & 0xf);
        buf[4] = (TS_PACKET_SIZE - 5) as u8;
        buf[5] = 0x10;
        if discontinuity {
            buf[5] |= 0x80;
        }
        let pcr = self.get_pcr();
        write_pcr_bits(&mut buf[6..], pcr);
        self.emit_packet(io, &buf);
    }

    /// `mpegts_insert_pcr_only`.
    fn insert_pcr_only(&mut self, io: &mut dyn AvioWrite, si: usize) {
        let pid = self.streams[si].pid;
        let cc = self.streams[si].cc;
        let disc = self.streams[si].discontinuity;
        self.insert_pcr_only_pid(io, pid, cc, disc);
        self.streams[si].discontinuity = false;
    }
}

/// Write 6 bytes of PCR (`write_pcr_bits`).
fn write_pcr_bits(buf: &mut [u8], pcr: i64) -> usize {
    let pcr_low = pcr % SYSTEM_CLOCK_FREQUENCY_DIVISOR;
    let pcr_high = pcr / SYSTEM_CLOCK_FREQUENCY_DIVISOR;
    buf[0] = (pcr_high >> 25) as u8;
    buf[1] = (pcr_high >> 17) as u8;
    buf[2] = (pcr_high >> 9) as u8;
    buf[3] = (pcr_high >> 1) as u8;
    buf[4] = ((pcr_high << 7) as u8) | (((pcr_low >> 8) & 1) as u8) | 0x7e;
    buf[5] = pcr_low as u8;
    6
}

/// Write a 5-byte PTS/DTS field (`write_pts`).
fn write_pts(q: &mut [u8], fourbits: u8, pts: i64) {
    q[0] = ((fourbits & 0x0f) << 4) | ((((pts >> 30) & 0x07) as u8) << 1) | 1;
    let v2 = ((((pts >> 15) & 0x7fff) as u16) << 1) | 1;
    q[1] = (v2 >> 8) as u8;
    q[2] = v2 as u8;
    let v3 = (((pts & 0x7fff) as u16) << 1) | 1;
    q[3] = (v3 >> 8) as u8;
    q[4] = v3 as u8;
}

/// Set an adaptation field flag (`set_af_flag`).
fn set_af_flag(pkt: &mut [u8; TS_PACKET_SIZE], flag: u8) {
    if pkt[3] & 0x20 == 0 {
        pkt[3] |= 0x20;
        pkt[4] = 1;
        pkt[5] = 0;
    }
    pkt[5] |= flag;
}

/// Extend the adaptation field by `size` bytes (`extend_af`).
fn extend_af(pkt: &mut [u8; TS_PACKET_SIZE], size: usize) {
    pkt[4] = pkt[4].wrapping_add(size as u8);
}

/// Pointer to the TS payload (`get_ts_payload_start`).
fn get_ts_payload_start(pkt: &[u8; TS_PACKET_SIZE]) -> usize {
    if pkt[3] & 0x20 != 0 {
        5 + usize::from(pkt[4])
    } else {
        4
    }
}

/// `put16` into a growing byte buffer.
fn put16(q: &mut Vec<u8>, val: i32) {
    q.push((val >> 8) as u8);
    q.push(val as u8);
}

/// `put_registration_descriptor`: tag 0x05, len 4, MKTAG little-endian.
fn put_registration_descriptor(q: &mut Vec<u8>, tag: &[u8; 4]) {
    q.push(desc_tag::REGISTRATION);
    q.push(4);
    q.extend_from_slice(tag);
}

/// `putbuf`.
fn putbuf(q: &mut Vec<u8>, buf: &[u8]) {
    q.extend_from_slice(buf);
}

/// Which SI table a section writer targets.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SecKind {
    Pat,
    Pmt,
    Sdt,
    Nit,
}

impl MpegTsMuxer {
    fn section_state(&mut self, kind: SecKind) -> &mut MpegTsSection {
        match kind {
            SecKind::Pat => &mut self.pat,
            SecKind::Pmt => &mut self.service.as_mut().expect("service").pmt,
            SecKind::Sdt => &mut self.sdt,
            SecKind::Nit => &mut self.nit,
        }
    }

    /// `mpegts_write_section`.
    fn write_section(&mut self, io: &mut dyn AvioWrite, kind: SecKind, buf: &[u8]) {
        let crc = crc32_mpeg2_bytes(buf);
        let mut section = buf.to_vec();
        section.extend_from_slice(&crc);
        let len = section.len();

        let sec = self.section_state(kind);
        let pid = sec.pid;
        let mut cc = sec.cc;
        let mut discontinuity = sec.discontinuity;

        let mut off = 0usize;
        while off < len {
            let first = off == 0;
            let mut packet = [0xffu8; TS_PACKET_SIZE];
            packet[0] = SYNC_BYTE;
            let mut b = (pid >> 8) as u8;
            if first {
                b |= 0x40;
            }
            packet[1] = b;
            packet[2] = (pid & 0xff) as u8;
            cc = (cc + 1) & 0x0f;
            packet[3] = 0x10 | cc;
            let mut q = 4usize;
            if discontinuity {
                packet[3] |= 0x20;
                packet[4] = 1;
                packet[5] = 0x80;
                discontinuity = false;
                q = 6;
            }
            if first {
                packet[q] = 0; // 0 offset
                q += 1;
            }
            let len1 = (TS_PACKET_SIZE - q).min(len - off);
            packet[q..q + len1].copy_from_slice(&section[off..off + len1]);
            self.emit_packet(io, &packet);
            off += len1;
        }
        let sec = self.section_state(kind);
        sec.cc = cc;
        sec.discontinuity = discontinuity;
    }

    /// `mpegts_write_section1`.
    #[allow(clippy::too_many_arguments)]
    fn write_section1(
        &mut self,
        io: &mut dyn AvioWrite,
        kind: SecKind,
        tid: u8,
        id: i32,
        version: i32,
        sec_num: u8,
        last_sec_num: u8,
        data: &[u8],
    ) -> Result<(), i32> {
        // reserved_future_use must be 1 for SDT and NIT.
        let flags: u16 = if tid == SDT_TID || tid == NIT_TID {
            0xf000
        } else {
            0xb000
        };
        let tot_len = 3 + 5 + data.len() + 4;
        if tot_len > 1024 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut section = Vec::with_capacity(tot_len);
        section.push(tid);
        put16(&mut section, i32::from(flags | (data.len() + 5 + 4) as u16));
        put16(&mut section, id);
        // current_next_indicator = 1; the C code truncates (version << 1) to
        // uint8_t, the option range is 0..=31.
        section.push(0xc1 | (((version as u32) << 1) as u8));
        section.push(sec_num);
        section.push(last_sec_num);
        section.extend_from_slice(data);
        self.write_section(io, kind, &section);
        Ok(())
    }

    /// `mpegts_write_pat`.
    fn write_pat(&mut self, io: &mut dyn AvioWrite) {
        let mut data = Vec::with_capacity(SECTION_LENGTH);
        if self.flags & flags::NIT != 0 {
            put16(&mut data, 0x0000);
            put16(&mut data, i32::from(NIT_PID));
        }
        if let Some(svc) = self.service.as_ref() {
            put16(&mut data, i32::from(svc.sid));
            put16(&mut data, i32::from(0xe000u16 | (svc.pmt.pid & 0x1fff)));
        }
        let _ = self.write_section1(
            io,
            SecKind::Pat,
            PAT_TID,
            self.transport_stream_id,
            self.tables_version,
            0,
            0,
            &data,
        );
    }

    /// `mpegts_write_sdt`.
    fn write_sdt(&mut self, io: &mut dyn AvioWrite) {
        let mut data = Vec::with_capacity(SECTION_LENGTH);
        put16(&mut data, self.original_network_id);
        data.push(0xff);
        if let Some(svc) = self.service.as_ref() {
            put16(&mut data, i32::from(svc.sid));
            data.push(0xfc); // currently no EIT info
            let desc_list_len_ptr = data.len();
            data.extend_from_slice(&[0, 0]);
            let running_status: i32 = 4; // running
            let free_ca_mode: i32 = 0;

            // write only one descriptor for the service name and provider
            data.push(desc_tag::SERVICE);
            let desc_len_ptr = data.len();
            data.push(0);
            data.push(self.service_type as u8);
            let provider = svc.provider_name.clone();
            putbuf(&mut data, &provider[..usize::from(provider[0]) + 1]);
            let name = svc.name.clone();
            putbuf(&mut data, &name[..usize::from(name[0]) + 1]);
            data[desc_len_ptr] = (data.len() - desc_len_ptr - 1) as u8;

            let val = (running_status << 13)
                | (free_ca_mode << 12)
                | (data.len() - desc_list_len_ptr - 2) as i32;
            data[desc_list_len_ptr] = (val >> 8) as u8;
            data[desc_list_len_ptr + 1] = val as u8;
        }
        let _ = self.write_section1(
            io,
            SecKind::Sdt,
            SDT_TID,
            self.transport_stream_id,
            self.tables_version,
            0,
            0,
            &data,
        );
    }

    /// `mpegts_write_nit`.
    fn write_nit(&mut self, io: &mut dyn AvioWrite) {
        let mut data = Vec::with_capacity(SECTION_LENGTH);
        // network_descriptors_length
        put16(&mut data, 0xf000 | (i32::from(self.provider_name[0]) + 2));
        // network_name_descriptor
        data.push(desc_tag::NETWORK_NAME);
        let provider = self.provider_name.clone();
        putbuf(&mut data, &provider[..usize::from(provider[0]) + 1]);

        // transport_stream_loop_length
        let loop_len_ptr = data.len();
        data.extend_from_slice(&[0, 0]);

        put16(&mut data, self.transport_stream_id);
        put16(&mut data, self.original_network_id);

        // transport_descriptors_length
        let desc_len_ptr = data.len();
        data.extend_from_slice(&[0, 0]);

        // service_list_descriptor
        let services: Vec<u16> = self.service.iter().map(|s| s.sid).collect();
        data.push(desc_tag::SERVICE_LIST);
        data.push((3 * services.len()) as u8);
        for sid in &services {
            put16(&mut data, i32::from(*sid));
            data.push(self.service_type as u8);
        }

        // calculate lengths
        let val = 0xf000 | (data.len() - (desc_len_ptr + 2)) as i32;
        data[desc_len_ptr] = (val >> 8) as u8;
        data[desc_len_ptr + 1] = val as u8;
        let val = 0xf000 | (data.len() - (loop_len_ptr + 2)) as i32;
        data[loop_len_ptr] = (val >> 8) as u8;
        data[loop_len_ptr + 1] = val as u8;

        let _ = self.write_section1(
            io,
            SecKind::Nit,
            NIT_TID,
            self.original_network_id,
            self.tables_version,
            0,
            0,
            &data,
        );
    }

    /// `get_dvb_stream_type`.
    fn dvb_stream_type(codec_id: i32, sample_rate: i32, profile: i32, system_b: bool) -> u8 {
        match codec_id {
            AV_CODEC_ID_MPEG1VIDEO | AV_CODEC_ID_MPEG2VIDEO => STREAM_TYPE_VIDEO_MPEG2,
            AV_CODEC_ID_MPEG4 => STREAM_TYPE_VIDEO_MPEG4,
            AV_CODEC_ID_H264 => STREAM_TYPE_VIDEO_H264,
            AV_CODEC_ID_HEVC => STREAM_TYPE_VIDEO_HEVC,
            AV_CODEC_ID_VVC => STREAM_TYPE_VIDEO_VVC,
            AV_CODEC_ID_LCEVC => STREAM_TYPE_VIDEO_LCEVC,
            AV_CODEC_ID_CAVS => STREAM_TYPE_VIDEO_CAVS,
            AV_CODEC_ID_AVS2 => STREAM_TYPE_VIDEO_AVS2,
            AV_CODEC_ID_AVS3 => STREAM_TYPE_VIDEO_AVS3,
            AV_CODEC_ID_DIRAC => STREAM_TYPE_VIDEO_DIRAC,
            AV_CODEC_ID_VC1 => STREAM_TYPE_VIDEO_VC1,
            AV_CODEC_ID_MP2 | AV_CODEC_ID_MP3 => {
                if sample_rate > 0 && sample_rate < 32000 {
                    STREAM_TYPE_AUDIO_MPEG2
                } else {
                    STREAM_TYPE_AUDIO_MPEG1
                }
            }
            AV_CODEC_ID_AAC => STREAM_TYPE_AUDIO_AAC,
            AV_CODEC_ID_AAC_LATM => STREAM_TYPE_AUDIO_AAC_LATM,
            AV_CODEC_ID_AC3 => {
                if system_b {
                    STREAM_TYPE_PRIVATE_DATA
                } else {
                    STREAM_TYPE_ATSC_AUDIO_AC3
                }
            }
            AV_CODEC_ID_EAC3 => {
                if system_b {
                    STREAM_TYPE_PRIVATE_DATA
                } else {
                    STREAM_TYPE_ATSC_AUDIO_EAC3
                }
            }
            // should be STREAM_TYPE_PRIVATE_DATA (ETSI TS 101 154), needs a
            // DTS_descriptor() (ETSI EN 300 468)
            AV_CODEC_ID_DTS => STREAM_TYPE_BLURAY_AUDIO_DTS,
            AV_CODEC_ID_TRUEHD => STREAM_TYPE_BLURAY_AUDIO_TRUEHD,
            AV_CODEC_ID_OPUS => STREAM_TYPE_PRIVATE_DATA,
            AV_CODEC_ID_TIMED_ID3 => STREAM_TYPE_METADATA,
            AV_CODEC_ID_SMPTE_2038 => STREAM_TYPE_PRIVATE_DATA,
            AV_CODEC_ID_DVB_SUBTITLE | AV_CODEC_ID_DVB_TELETEXT | AV_CODEC_ID_ARIB_CAPTION => {
                STREAM_TYPE_PRIVATE_DATA
            }
            AV_CODEC_ID_SMPTE_KLV => {
                if profile == AV_PROFILE_KLVA_SYNC {
                    STREAM_TYPE_METADATA
                } else {
                    STREAM_TYPE_PRIVATE_DATA
                }
            }
            _ => STREAM_TYPE_PRIVATE_DATA,
        }
    }

    /// `get_m2ts_stream_type`.
    fn m2ts_stream_type(codec_id: i32, channels: i32) -> u8 {
        match codec_id {
            AV_CODEC_ID_MPEG2VIDEO => STREAM_TYPE_VIDEO_MPEG2,
            AV_CODEC_ID_H264 => STREAM_TYPE_VIDEO_H264,
            AV_CODEC_ID_VC1 => STREAM_TYPE_VIDEO_VC1,
            AV_CODEC_ID_HEVC => STREAM_TYPE_VIDEO_HEVC,
            AV_CODEC_ID_LCEVC => STREAM_TYPE_VIDEO_LCEVC,
            AV_CODEC_ID_PCM_BLURAY => STREAM_TYPE_BLURAY_AUDIO_PCM_BLURAY,
            AV_CODEC_ID_AC3 => STREAM_TYPE_BLURAY_AUDIO_AC3,
            AV_CODEC_ID_DTS => {
                if channels > 6 {
                    STREAM_TYPE_BLURAY_AUDIO_DTS_HD
                } else {
                    STREAM_TYPE_BLURAY_AUDIO_DTS
                }
            }
            AV_CODEC_ID_TRUEHD => STREAM_TYPE_BLURAY_AUDIO_TRUEHD,
            AV_CODEC_ID_EAC3 => STREAM_TYPE_BLURAY_AUDIO_EAC3,
            AV_CODEC_ID_HDMV_PGS_SUBTITLE => STREAM_TYPE_BLURAY_SUBTITLE_PGS,
            AV_CODEC_ID_HDMV_TEXT_SUBTITLE => STREAM_TYPE_BLURAY_SUBTITLE_TEXT,
            _ => STREAM_TYPE_PRIVATE_DATA,
        }
    }

    /// `arib_caption` descriptor pair (`put_arib_caption_descriptor`).
    fn put_arib_caption_descriptor(q: &mut Vec<u8>, profile: i32) -> Result<(), i32> {
        let (stream_identifier, data_component_id): (u8, u16) = match profile {
            AV_PROFILE_ARIB_PROFILE_A => (0x30, 0x0008),
            AV_PROFILE_ARIB_PROFILE_C => (0x87, 0x0012),
            _ => return Err(AVERROR_INVALIDDATA),
        };
        // stream_identifier_descriptor
        q.push(desc_tag::STREAM_IDENTIFIER);
        q.push(1);
        q.push(stream_identifier);
        // data_component_descriptor (ARIB STD-B10 part 2, 6.2.20)
        q.push(desc_tag::DATA_COMPONENT);
        q.push(3);
        put16(q, i32::from(data_component_id));
        // additional_arib_caption_info (ARIB STD-B24 fascicle 1 part 3,
        // 9.6.1), using ARIB TR-B14 fascicle 2, 4.2.8.5 PMT values.
        q.push(0x3D);
        Ok(())
    }

    /// `mpegts_write_pmt`.
    fn write_pmt(&mut self, ctx: &AVFormatContext, io: &mut dyn AvioWrite) {
        let mut data: Vec<u8> = Vec::with_capacity(SECTION_LENGTH);
        let mut err = false;
        let pcr_pid = self.service.as_ref().map_or(0x1fff, |s| s.pcr_pid);
        let sid = self
            .service
            .as_ref()
            .map_or(self.service_id, |s| i32::from(s.sid));
        put16(&mut data, 0xe000 | (pcr_pid & 0x1fff));

        let program_info_length_ptr = data.len();
        data.extend_from_slice(&[0, 0]);

        // put program info here
        if self.m2ts_mode > 0 {
            put_registration_descriptor(&mut data, b"HDMV");
            data.push(0x88); // descriptor_tag - hdmv_copy_control_descriptor
            data.push(0x04); // descriptor_length
            put16(&mut data, 0x0fff); // CA_System_ID
            data.push(0xfc); // private_data_byte
            data.push(0xfc); // private_data_byte
        }

        let val = 0xf000 | (data.len() - program_info_length_ptr - 2) as i32;
        data[program_info_length_ptr] = (val >> 8) as u8;
        data[program_info_length_ptr + 1] = val as u8;

        for (i, st) in ctx.streams.iter().enumerate() {
            if i >= self.streams.len() {
                break;
            }
            let lang = st
                .metadata
                .iter()
                .find(|(k, _)| k == "language")
                .map(|(_, v)| v.as_str())
                .filter(|v| v.len() >= 3);
            let language: &str = lang.unwrap_or("und");
            let codec_id = st.codecpar.codec_id;

            if data.len() > SECTION_LENGTH - 32 {
                err = true;
                break;
            }

            let stream_type = if self.m2ts_mode > 0 {
                Self::m2ts_stream_type(codec_id, st.codecpar.ch_layout.nb_channels)
            } else {
                Self::dvb_stream_type(
                    codec_id,
                    st.codecpar.sample_rate,
                    st.codecpar.profile,
                    self.flags & flags::SYSTEM_B != 0,
                )
            };

            data.push(stream_type);
            put16(&mut data, i32::from(0xe000u16 | self.streams[i].pid));
            let desc_length_ptr = data.len();
            data.extend_from_slice(&[0, 0]);

            // write optional descriptors here
            'desc: {
                match st.codecpar.codec_type {
                    AVMEDIA_TYPE_AUDIO => {
                        if codec_id == AV_CODEC_ID_AC3 {
                            put_registration_descriptor(&mut data, b"AC-3");
                        }
                        if codec_id == AV_CODEC_ID_EAC3 {
                            put_registration_descriptor(&mut data, b"EAC3");
                        }
                        if self.flags & flags::SYSTEM_B != 0 {
                            if codec_id == AV_CODEC_ID_AC3 {
                                let dvb_ac3_desc = self.streams[i].dvb_ac3_desc;
                                data.push(desc_tag::AC3);
                                if let Some(d) = dvb_ac3_desc {
                                    let len = 1
                                        + i32::from(d.component_type_flag != 0)
                                        + i32::from(d.bsid_flag != 0)
                                        + i32::from(d.mainid_flag != 0)
                                        + i32::from(d.asvc_flag != 0);
                                    data.push(len as u8);
                                    data.push(
                                        (d.component_type_flag << 7)
                                            | (d.bsid_flag << 6)
                                            | (d.mainid_flag << 5)
                                            | (d.asvc_flag << 4),
                                    );
                                    if d.component_type_flag != 0 {
                                        data.push(d.component_type);
                                    }
                                    if d.bsid_flag != 0 {
                                        data.push(d.bsid);
                                    }
                                    if d.mainid_flag != 0 {
                                        data.push(d.mainid);
                                    }
                                    if d.asvc_flag != 0 {
                                        data.push(d.asvc);
                                    }
                                } else {
                                    data.push(1); // 1 byte, all flags set to 0
                                    data.push(0); // omit all fields...
                                }
                            } else if codec_id == AV_CODEC_ID_EAC3 {
                                data.push(desc_tag::ENHANCED_AC3);
                                data.push(1);
                                data.push(0);
                            }
                        }
                        if codec_id == AV_CODEC_ID_S302M {
                            put_registration_descriptor(&mut data, b"BSSD");
                        }
                        if codec_id == AV_CODEC_ID_OPUS {
                            let ch = st.codecpar.ch_layout.nb_channels;
                            let extra = &st.codecpar.extradata;

                            // 6 bytes registration descriptor, 4 bytes Opus audio descriptor
                            if data.len() > SECTION_LENGTH - 6 - 4 {
                                err = true;
                                break 'desc;
                            }

                            put_registration_descriptor(&mut data, b"Opus");

                            data.push(desc_tag::DVB_EXTENSION);
                            data.push(2);
                            data.push(0x80);

                            if extra.len() >= 19 {
                                if extra[18] == 0 && ch <= 2 {
                                    // RTP mapping family
                                    data.push(ch as u8);
                                } else if extra[18] == 1
                                    && ch <= 8
                                    && extra.len() >= 21 + ch as usize
                                {
                                    // Vorbis mapping family
                                    const COUPLED_STREAM_COUNTS: [u8; 9] =
                                        [1, 0, 1, 1, 2, 2, 2, 3, 3];
                                    const CHANNEL_MAP_A: [[u8; 8]; 8] = [
                                        [0, 0, 0, 0, 0, 0, 0, 0],
                                        [0, 1, 0, 0, 0, 0, 0, 0],
                                        [0, 2, 1, 0, 0, 0, 0, 0],
                                        [0, 1, 2, 3, 0, 0, 0, 0],
                                        [0, 4, 1, 2, 3, 0, 0, 0],
                                        [0, 4, 1, 2, 3, 5, 0, 0],
                                        [0, 4, 1, 2, 3, 5, 6, 0],
                                        [0, 6, 1, 2, 3, 4, 5, 7],
                                    ];
                                    const CHANNEL_MAP_B: [[u8; 8]; 8] = [
                                        [0, 0, 0, 0, 0, 0, 0, 0],
                                        [0, 1, 0, 0, 0, 0, 0, 0],
                                        [0, 1, 2, 0, 0, 0, 0, 0],
                                        [0, 1, 2, 3, 0, 0, 0, 0],
                                        [0, 1, 2, 3, 4, 0, 0, 0],
                                        [0, 1, 2, 3, 4, 5, 0, 0],
                                        [0, 1, 2, 3, 4, 5, 6, 0],
                                        [0, 1, 2, 3, 4, 5, 6, 7],
                                    ];
                                    let chs = ch as usize;
                                    let map_start = 21usize;
                                    if ch >= 1
                                        && i32::from(extra[19])
                                            == ch - i32::from(COUPLED_STREAM_COUNTS[chs])
                                        && extra[20] == COUPLED_STREAM_COUNTS[chs]
                                        && extra[map_start..map_start + chs]
                                            == CHANNEL_MAP_A[chs - 1][..chs]
                                    {
                                        data.push(ch as u8);
                                    } else if ch >= 2
                                        && extra[19] == ch as u8
                                        && extra[20] == 0
                                        && extra[map_start..map_start + chs]
                                            == CHANNEL_MAP_B[chs - 1][..chs]
                                    {
                                        data.push((ch as u8) | 0x80);
                                    } else {
                                        // Unsupported, could write an extended descriptor here.
                                        data.push(0xff);
                                    }
                                } else {
                                    // Unsupported
                                    data.push(0xff);
                                }
                            } else if ch <= 2 {
                                // Assume RTP mapping family
                                data.push(ch as u8);
                            } else {
                                // Unsupported
                                data.push(0xff);
                            }
                        }

                        if language != "und"
                            || st.disposition
                                & (disposition::CLEAN_EFFECTS
                                    | disposition::HEARING_IMPAIRED
                                    | disposition::VISUAL_IMPAIRED)
                                != 0
                        {
                            data.push(desc_tag::ISO_639_LANGUAGE);
                            let len_ptr = data.len();
                            data.push(0);
                            let mut count = 0u8;
                            for part in language.split(',') {
                                if count as usize >= 255 / 4 * 4 {
                                    break;
                                }
                                if data.len() > SECTION_LENGTH - 4 {
                                    err = true;
                                    break;
                                }
                                if part.len() != 3 {
                                    continue; // not a 3-letter code
                                }
                                data.extend_from_slice(part.as_bytes());
                                if st.disposition & disposition::CLEAN_EFFECTS != 0 {
                                    data.push(0x01);
                                } else if st.disposition & disposition::HEARING_IMPAIRED != 0 {
                                    data.push(0x02);
                                } else if st.disposition & disposition::VISUAL_IMPAIRED != 0 {
                                    data.push(0x03);
                                } else {
                                    data.push(0); // undefined type
                                }
                                count += 4;
                            }
                            data[len_ptr] = count;
                            if count == 0 {
                                data.truncate(len_ptr - 1); // no language codes written
                            }
                        }
                    }
                    AVMEDIA_TYPE_SUBTITLE => {
                        if codec_id == AV_CODEC_ID_DVB_SUBTITLE {
                            data.push(desc_tag::SUBTITLING);
                            let len_ptr = data.len();
                            data.push(0);
                            let mut extradata_copied = 0usize;
                            let extra = &st.codecpar.extradata;
                            let mut lang_off = 0usize;
                            while language.len() - lang_off >= 3 {
                                if SECTION_LENGTH - data.len() < 8 {
                                    err = true;
                                    break;
                                }
                                data.extend_from_slice(
                                    &language.as_bytes()[lang_off..lang_off + 3],
                                );
                                lang_off += 3;
                                // skip comma
                                if lang_off < language.len() {
                                    lang_off += 1;
                                }
                                if extra.len() - extradata_copied >= 5 {
                                    data.push(extra[extradata_copied + 4]); // subtitling_type
                                    data.extend_from_slice(
                                        &extra[extradata_copied..extradata_copied + 4],
                                    );
                                    extradata_copied += 5;
                                } else {
                                    // 0x10 normal / 0x20 hard of hearing, no
                                    // monitor aspect ratio criticality
                                    data.push(
                                        if st.disposition & disposition::HEARING_IMPAIRED != 0 {
                                            0x20
                                        } else {
                                            0x10
                                        },
                                    );
                                    if extra.len() == 4 && extradata_copied == 0 {
                                        // old 4-byte extradata format
                                        data.extend_from_slice(extra);
                                        extradata_copied += 4;
                                    } else {
                                        put16(&mut data, 1); // composition_page_id
                                        put16(&mut data, 1); // ancillary_page_id
                                    }
                                }
                            }
                            data[len_ptr] = (data.len() - len_ptr - 1) as u8;
                        } else if codec_id == AV_CODEC_ID_DVB_TELETEXT {
                            data.push(desc_tag::TELETEXT);
                            let len_ptr = data.len();
                            data.push(0);
                            let mut extradata_copied = 0usize;
                            let extra = &st.codecpar.extradata;
                            let mut lang_off = 0usize;
                            while language.len() - lang_off >= 3 && data.len() < SECTION_LENGTH - 6
                            {
                                data.extend_from_slice(
                                    &language.as_bytes()[lang_off..lang_off + 3],
                                );
                                lang_off += 3;
                                if lang_off < language.len() {
                                    lang_off += 1;
                                }
                                if extra.len() > 1 + extradata_copied {
                                    data.extend_from_slice(
                                        &extra[extradata_copied..extradata_copied + 2],
                                    );
                                    extradata_copied += 2;
                                } else {
                                    // teletext_type=0x01 (initial page),
                                    // magazine 0, page 0
                                    data.push(0x08);
                                    data.push(0x00);
                                }
                            }
                            data[len_ptr] = (data.len() - len_ptr - 1) as u8;
                        } else if codec_id == AV_CODEC_ID_ARIB_CAPTION {
                            if Self::put_arib_caption_descriptor(&mut data, st.codecpar.profile)
                                .is_err()
                            {
                                break 'desc;
                            }
                        }
                    }
                    AVMEDIA_TYPE_VIDEO => {
                        if stream_type == STREAM_TYPE_VIDEO_DIRAC {
                            put_registration_descriptor(&mut data, b"drac");
                        } else if stream_type == STREAM_TYPE_VIDEO_VC1 {
                            put_registration_descriptor(&mut data, b"VC-1");
                        } else if stream_type == STREAM_TYPE_VIDEO_HEVC {
                            // s->strict_std_compliance <= FF_COMPLIANCE_NORMAL
                            put_registration_descriptor(&mut data, b"HEVC");
                        } else if stream_type == STREAM_TYPE_VIDEO_CAVS
                            || stream_type == STREAM_TYPE_VIDEO_AVS2
                            || stream_type == STREAM_TYPE_VIDEO_AVS3
                        {
                            put_registration_descriptor(&mut data, b"AVSV");
                        }
                    }
                    AVMEDIA_TYPE_DATA => {
                        if codec_id == AV_CODEC_ID_SMPTE_KLV {
                            put_registration_descriptor(&mut data, b"KLVA");
                        } else if codec_id == AV_CODEC_ID_SMPTE_2038 {
                            put_registration_descriptor(&mut data, b"VANC");
                        } else if codec_id == AV_CODEC_ID_TIMED_ID3 {
                            data.push(desc_tag::METADATA);
                            data.push(13);
                            put16(&mut data, 0xffff); // metadata application format
                            data.extend_from_slice(b"ID3 ");
                            data.push(0xff); // metadata format
                            data.extend_from_slice(b"ID3 ");
                            data.push(0); // metadata service ID
                            data.push(0xF); // metadata_locator_record_flag|MPEG_carriage_flags|reserved
                        }
                    }
                    _ => {}
                }
            }

            let val = 0xf000 | (data.len() - desc_length_ptr - 2) as i32;
            data[desc_length_ptr] = (val >> 8) as u8;
            data[desc_length_ptr + 1] = val as u8;
        }

        let _ = err;
        let _ = self.write_section1(
            io,
            SecKind::Pmt,
            PMT_TID,
            sid,
            self.tables_version,
            0,
            0,
            &data,
        );
    }
}

impl MpegTsMuxer {
    /// `retransmit_si_info`.
    fn retransmit_si_info(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut dyn AvioWrite,
        force_pat: bool,
        force_sdt: bool,
        force_nit: bool,
        pcr: i64,
    ) {
        if (pcr != AV_NOPTS_VALUE && self.last_sdt_ts == AV_NOPTS_VALUE)
            || (pcr != AV_NOPTS_VALUE && pcr.wrapping_sub(self.last_sdt_ts) >= self.sdt_period)
            || force_sdt
        {
            if pcr != AV_NOPTS_VALUE {
                self.last_sdt_ts = pcr.max(self.last_sdt_ts);
            }
            self.write_sdt(io);
        }
        if (pcr != AV_NOPTS_VALUE && self.last_pat_ts == AV_NOPTS_VALUE)
            || (pcr != AV_NOPTS_VALUE && pcr.wrapping_sub(self.last_pat_ts) >= self.pat_period)
            || force_pat
        {
            if pcr != AV_NOPTS_VALUE {
                self.last_pat_ts = pcr.max(self.last_pat_ts);
            }
            self.write_pat(io);
            self.write_pmt(ctx, io);
        }
        if (pcr != AV_NOPTS_VALUE && self.last_nit_ts == AV_NOPTS_VALUE)
            || (pcr != AV_NOPTS_VALUE && pcr.wrapping_sub(self.last_nit_ts) >= self.nit_period)
            || force_nit
        {
            if pcr != AV_NOPTS_VALUE {
                self.last_nit_ts = pcr.max(self.last_nit_ts);
            }
            if self.flags & flags::NIT != 0 {
                self.write_nit(io);
            }
        }
    }

    /// `enable_pcr_generation_for_stream`.
    fn enable_pcr_generation_for_stream(&mut self, si: usize, st: &AVStream) {
        if self.mux_rate > 1 || self.pcr_period_ms >= 0 {
            let ms = if self.pcr_period_ms == -1 {
                PCR_RETRANS_TIME_MS
            } else {
                i64::from(self.pcr_period_ms)
            };
            self.streams[si].pcr_period = av_rescale(ms, PCR_TIME_BASE, 1000);
        } else {
            // By default, for VBR select the highest multiple of frame
            // duration which is less than 100 ms.
            let mut frame_period: i64 = 0;
            if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                let frame_size = audio_frame_duration2(&st.codecpar);
                if frame_size == 0 {
                    // frame size not set -> upstream warns and uses 512
                }
                let frame_size = if frame_size == 0 { 512 } else { frame_size };
                if st.codecpar.sample_rate > 0 {
                    frame_period = av_rescale_rnd(
                        i64::from(frame_size),
                        PCR_TIME_BASE,
                        i64::from(st.codecpar.sample_rate),
                        AvRounding::Up,
                    );
                }
            } else if st.avg_frame_rate.num != 0 {
                frame_period = av_rescale_rnd(
                    i64::from(st.avg_frame_rate.den),
                    PCR_TIME_BASE,
                    i64::from(st.avg_frame_rate.num),
                    AvRounding::Up,
                );
            }
            if frame_period > 0 && frame_period <= PCR_TIME_BASE / 10 {
                self.streams[si].pcr_period = frame_period * (PCR_TIME_BASE / 10 / frame_period);
            } else {
                self.streams[si].pcr_period = 1;
            }
        }
        // output a PCR as soon as possible
        self.streams[si].last_pcr = self.first_pcr - self.streams[si].pcr_period;
    }

    /// `select_pcr_streams` (single service).
    fn select_pcr_streams(&mut self, ctx: &AVFormatContext) {
        let mut pcr_st: Option<usize> = None;
        for j in 0..ctx.streams.len() {
            let st = &ctx.streams[j];
            let replace = match pcr_st {
                None => true,
                Some(p) => {
                    ctx.streams[p].codecpar.codec_type != AVMEDIA_TYPE_VIDEO
                        && st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO
                }
            };
            if replace {
                pcr_st = Some(j);
            }
        }

        if self.pcr_pid >= FIRST_OTHER_PID {
            let pcr_period_ms = if self.pcr_period_ms == -1 {
                PCR_RETRANS_TIME_MS
            } else {
                i64::from(self.pcr_period_ms)
            };
            if let Some(svc) = self.service.as_mut() {
                svc.pcr_pid = self.pcr_pid;
            }
            self.pcr_stream_pcr_period = av_rescale(pcr_period_ms, PCR_TIME_BASE, 1000);
            self.pcr_stream_last_pcr = self.first_pcr - self.pcr_stream_pcr_period;
        } else if let Some(idx) = pcr_st {
            let pid = self.streams[idx].pid;
            if let Some(svc) = self.service.as_mut() {
                svc.pcr_pid = i32::from(pid);
            }
            let st = ctx.streams[idx].clone();
            self.enable_pcr_generation_for_stream(idx, &st);
        }
    }

    /// `get_pes_stream_id`.
    fn get_pes_stream_id(
        codec_type: i32,
        codec_id: i32,
        m2ts_mode: bool,
        stream_id: i32,
        async_flag: &mut bool,
    ) -> i32 {
        *async_flag = false;
        if codec_type == AVMEDIA_TYPE_VIDEO {
            if codec_id == AV_CODEC_ID_DIRAC {
                stream_id::EXTENDED_STREAM_ID
            } else {
                stream_id::VIDEO_STREAM_0
            }
        } else if codec_type == AVMEDIA_TYPE_AUDIO
            && matches!(
                codec_id,
                AV_CODEC_ID_MP2 | AV_CODEC_ID_MP3 | AV_CODEC_ID_AAC
            )
        {
            stream_id::AUDIO_STREAM_0
        } else if codec_type == AVMEDIA_TYPE_AUDIO && codec_id == AV_CODEC_ID_AC3 && m2ts_mode {
            stream_id::EXTENDED_STREAM_ID
        } else if codec_type == AVMEDIA_TYPE_DATA && codec_id == AV_CODEC_ID_TIMED_ID3 {
            stream_id::PRIVATE_STREAM_1
        } else if codec_type == AVMEDIA_TYPE_DATA {
            if codec_id == AV_CODEC_ID_SMPTE_KLV && stream_id == stream_id::PRIVATE_STREAM_1 {
                // asynchronous KLV
                *async_flag = true;
            }
            if stream_id != -1 {
                stream_id
            } else {
                stream_id::METADATA_STREAM
            }
        } else {
            stream_id::PRIVATE_STREAM_1
        }
    }

    /// `mpegts_write_pes`: add a PES header and segment into TS packets.
    #[allow(clippy::too_many_arguments)]
    fn write_pes(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut dyn AvioWrite,
        si: usize,
        payload: &[u8],
        payload_size_in: i64,
        pts_in: i64,
        dts_in: i64,
        key: bool,
        stream_id_in: i32,
    ) {
        let codec_id = ctx.streams[si].codecpar.codec_id;
        let codec_type = ctx.streams[si].codecpar.codec_type;
        let is_dvb_subtitle = codec_id == AV_CODEC_ID_DVB_SUBTITLE;
        let is_dvb_teletext = codec_id == AV_CODEC_ID_DVB_TELETEXT;
        let delay = av_rescale(self.max_delay, 90000, AV_TIME_BASE);
        let mut force_pat =
            codec_type == AVMEDIA_TYPE_VIDEO && key && !self.streams[si].prev_payload_key;
        let mut force_sdt = false;
        let mut force_nit = false;
        if self.flags & flags::PAT_PMT_AT_FRAMES != 0 && codec_type == AVMEDIA_TYPE_VIDEO {
            force_pat = true;
        }
        if self.flags & flags::REEMIT_PAT_PMT != 0 {
            force_pat = true;
            force_sdt = true;
            force_nit = true;
            self.flags &= !flags::REEMIT_PAT_PMT;
        }

        let mut pts = pts_in;
        let mut dts = dts_in;
        let mut stream_id = stream_id_in;
        let mut is_start = true;
        let mut payload_off = 0usize;
        let mut payload_size = payload_size_in;

        while payload_size > 0 {
            let mut pcr;
            if self.mux_rate > 1 {
                pcr = self.get_pcr();
            } else if dts != AV_NOPTS_VALUE {
                pcr = (dts - delay) * SYSTEM_CLOCK_FREQUENCY_DIVISOR;
            } else {
                pcr = AV_NOPTS_VALUE;
            }
            self.retransmit_si_info(ctx, io, force_pat, force_sdt, force_nit, pcr);
            force_pat = false;
            force_sdt = false;
            force_nit = false;

            let mut write_pcr = false;
            if self.mux_rate > 1 {
                // Send PCR packets for all PCR streams if needed.
                pcr = self.get_pcr();
                if self.pcr_pid >= FIRST_OTHER_PID {
                    // Dedicated PCR PID: adaptation-only packets on that PID.
                    if pcr - self.pcr_stream_last_pcr >= self.pcr_stream_pcr_period {
                        self.pcr_stream_last_pcr = (pcr - self.pcr_stream_pcr_period)
                            .max(self.pcr_stream_last_pcr + self.pcr_stream_pcr_period);
                        self.insert_pcr_only_pid(io, self.pcr_pid as u16, 0, false);
                        pcr = self.get_pcr();
                    }
                    self.next_pcr = self.pcr_stream_last_pcr + self.pcr_stream_pcr_period;
                } else if pcr >= self.next_pcr {
                    let mut next_pcr = i64::MAX;
                    for i in 0..ctx.streams.len() {
                        // Make the current stream the last, because for that
                        // we can insert the PCR into the payload later.
                        let st2_index = if i < si {
                            i
                        } else if i + 1 == ctx.streams.len() {
                            si
                        } else {
                            i + 1
                        };
                        let period = self.streams[st2_index].pcr_period;
                        if period != 0 {
                            if pcr - self.streams[st2_index].last_pcr >= period {
                                self.streams[st2_index].last_pcr =
                                    (pcr - period).max(self.streams[st2_index].last_pcr + period);
                                if st2_index != si {
                                    self.insert_pcr_only(io, st2_index);
                                    pcr = self.get_pcr();
                                } else {
                                    write_pcr = true;
                                }
                            }
                            next_pcr = next_pcr.min(self.streams[st2_index].last_pcr + period);
                        }
                    }
                    self.next_pcr = next_pcr;
                }
                if dts != AV_NOPTS_VALUE && (dts - pcr / SYSTEM_CLOCK_FREQUENCY_DIVISOR) > delay {
                    // pcr insert gets priority over null packet insert
                    if self.pcr_pid >= FIRST_OTHER_PID {
                        let cur_pcr = self.get_pcr();
                        if cur_pcr - self.pcr_stream_last_pcr >= self.pcr_stream_pcr_period {
                            self.pcr_stream_last_pcr = (cur_pcr - self.pcr_stream_pcr_period)
                                .max(self.pcr_stream_last_pcr + self.pcr_stream_pcr_period);
                            self.insert_pcr_only_pid(io, self.pcr_pid as u16, 0, false);
                        } else {
                            self.insert_null_packet(io);
                        }
                    } else if write_pcr {
                        self.insert_pcr_only(io, si);
                    } else {
                        self.insert_null_packet(io);
                    }
                    // recalculate write_pcr and possibly retransmit si_info
                    continue;
                }
            } else if self.pcr_pid >= FIRST_OTHER_PID && pcr != AV_NOPTS_VALUE {
                // VBR mode with dedicated PCR PID.
                if pcr - self.pcr_stream_last_pcr >= self.pcr_stream_pcr_period && is_start {
                    self.pcr_stream_last_pcr = (pcr - self.pcr_stream_pcr_period)
                        .max(self.pcr_stream_last_pcr + self.pcr_stream_pcr_period);
                    self.insert_pcr_only_pid(io, self.pcr_pid as u16, 0, false);
                }
            } else if self.streams[si].pcr_period != 0 && pcr != AV_NOPTS_VALUE {
                if pcr - self.streams[si].last_pcr >= self.streams[si].pcr_period && is_start {
                    self.streams[si].last_pcr = (pcr - self.streams[si].pcr_period)
                        .max(self.streams[si].last_pcr + self.streams[si].pcr_period);
                    write_pcr = true;
                }
            }

            // prepare packet header
            let mut buf = [0xffu8; TS_PACKET_SIZE];
            buf[0] = SYNC_BYTE;
            let mut val = (self.streams[si].pid >> 8) as u8;
            if self.m2ts_mode > 0 && codec_id == AV_CODEC_ID_AC3 {
                val |= 0x20;
            }
            if is_start {
                val |= 0x40;
            }
            buf[1] = val;
            buf[2] = (self.streams[si].pid & 0xff) as u8;
            self.streams[si].cc = (self.streams[si].cc + 1) & 0xf;
            buf[3] = 0x10 | self.streams[si].cc; // payload indicator + CC
            let mut q = 4usize;
            if self.streams[si].discontinuity {
                set_af_flag(&mut buf, 0x80);
                q = get_ts_payload_start(&buf);
                self.streams[si].discontinuity = false;
            }
            if self.flags & flags::OMIT_RAI == 0
                && key
                && is_start
                && pts != AV_NOPTS_VALUE
                && !is_dvb_teletext
            {
                // set Random Access for key frames
                if self.streams[si].pcr_period != 0 && self.pcr_pid < FIRST_OTHER_PID {
                    write_pcr = true;
                }
                set_af_flag(&mut buf, 0x40);
                q = get_ts_payload_start(&buf);
            }
            if write_pcr {
                set_af_flag(&mut buf, 0x10);
                q = get_ts_payload_start(&buf);
                // add 11, pcr references the last byte of PCR base
                let n = write_pcr_bits(&mut buf[q..], pcr);
                extend_af(&mut buf, n);
                q = get_ts_payload_start(&buf);
            }
            if is_start {
                let mut pes_extension = false;
                let mut pes_header_stuffing_bytes: i32 = 0;
                buf[q] = 0x00;
                q += 1;
                buf[q] = 0x00;
                q += 1;
                buf[q] = 0x01;
                q += 1;
                let mut async_flag = false;
                stream_id = Self::get_pes_stream_id(
                    codec_type,
                    codec_id,
                    self.m2ts_mode > 0,
                    stream_id,
                    &mut async_flag,
                );
                buf[q] = stream_id as u8;
                q += 1;
                if async_flag {
                    pts = AV_NOPTS_VALUE;
                    dts = AV_NOPTS_VALUE;
                }

                let mut header_len = 0usize;

                if !matches!(
                    stream_id,
                    stream_id::PROGRAM_STREAM_MAP
                        | stream_id::PADDING_STREAM
                        | stream_id::PRIVATE_STREAM_2
                        | stream_id::ECM_STREAM
                        | stream_id::EMM_STREAM
                        | stream_id::PROGRAM_STREAM_DIRECTORY
                        | stream_id::DSMCC_STREAM
                        | stream_id::TYPE_E_STREAM
                ) {
                    let mut pes_flags = 0u8;
                    if pts != AV_NOPTS_VALUE {
                        header_len += 5;
                        pes_flags |= 0x80;
                    }
                    if dts != AV_NOPTS_VALUE && pts != AV_NOPTS_VALUE && dts != pts {
                        header_len += 5;
                        pes_flags |= 0x40;
                    }
                    if codec_type == AVMEDIA_TYPE_VIDEO && codec_id == AV_CODEC_ID_DIRAC {
                        // set PES_extension_flag
                        pes_extension = true;
                        pes_flags |= 0x01;
                        header_len += 3;
                    }
                    // For Blu-ray AC3 Audio the PES Extension flag should be
                    // as follows, otherwise it will not play sound.
                    if self.m2ts_mode > 0
                        && codec_type == AVMEDIA_TYPE_AUDIO
                        && codec_id == AV_CODEC_ID_AC3
                    {
                        pes_extension = true;
                        pes_flags |= 0x01;
                        header_len += 3;
                    }
                    if is_dvb_teletext {
                        pes_header_stuffing_bytes = 0x24 - header_len as i32;
                        header_len = 0x24;
                    }
                    let mut len = payload_size + header_len as i64 + 3;
                    // 3 extra bytes for DVB subtitle payload: 0x20 0x00 at the
                    // beginning and trailing 0xff
                    if is_dvb_subtitle {
                        len += 3;
                        payload_size += 1;
                    }
                    if len > 0xffff {
                        len = 0;
                    }
                    if self.omit_video_pes_length && codec_type == AVMEDIA_TYPE_VIDEO {
                        len = 0;
                    }
                    buf[q] = (len >> 8) as u8;
                    q += 1;
                    buf[q] = len as u8;
                    q += 1;
                    let mut val = 0x80u8;
                    // data alignment indicator required for subtitle/data
                    if codec_type == AVMEDIA_TYPE_SUBTITLE || codec_type == AVMEDIA_TYPE_DATA {
                        val |= 0x04;
                    }
                    buf[q] = val;
                    q += 1;
                    buf[q] = pes_flags;
                    q += 1;
                    buf[q] = header_len as u8;
                    q += 1;
                    if pts != AV_NOPTS_VALUE {
                        write_pts(&mut buf[q..], pes_flags >> 6, pts);
                        q += 5;
                    }
                    if dts != AV_NOPTS_VALUE && pts != AV_NOPTS_VALUE && dts != pts {
                        write_pts(&mut buf[q..], 1, dts);
                        q += 5;
                    }
                    if pes_extension && codec_id == AV_CODEC_ID_DIRAC {
                        buf[q] = 0x01; // PES_extension_flag_2
                        q += 1;
                        buf[q] = 0x80 | 0x01; // marker bit + extension length
                        q += 1;
                        buf[q] = 0x60; // stream ID extension flag 0 + extended stream ID
                        q += 1;
                    }
                    // Blu-ray AC3 extended flags
                    if self.m2ts_mode > 0 && pes_extension && codec_id == AV_CODEC_ID_AC3 {
                        buf[q] = 0x01; // PES_extension_flag_2
                        q += 1;
                        buf[q] = 0x80 | 0x01; // marker bit + extension length
                        q += 1;
                        buf[q] = 0x71;
                        q += 1;
                    }
                    if is_dvb_subtitle {
                        // data_identifier (0x20) + subtitle_stream_id (0x00)
                        buf[q] = 0x20;
                        q += 1;
                        buf[q] = 0x00;
                        q += 1;
                    }
                    if is_dvb_teletext {
                        for _ in 0..pes_header_stuffing_bytes.max(0) {
                            buf[q] = 0xff;
                            q += 1;
                        }
                    }
                } else {
                    let len = payload_size;
                    buf[q] = (len >> 8) as u8;
                    q += 1;
                    buf[q] = len as u8;
                    q += 1;
                }
                is_start = false;
            }
            // header size
            let header_len = q;
            // data len
            let mut len = TS_PACKET_SIZE - header_len;
            if len as i64 > payload_size {
                len = payload_size as usize;
            }
            let stuffing_len = TS_PACKET_SIZE - header_len - len;
            if stuffing_len > 0 {
                // add stuffing with AFC
                if buf[3] & 0x20 != 0 {
                    // stuffing already present: increase its size
                    let afc_len = usize::from(buf[4]) + 1;
                    buf.copy_within(4 + afc_len..header_len, 4 + afc_len + stuffing_len);
                    buf[4] = buf[4].wrapping_add(stuffing_len as u8);
                    for b in &mut buf[4 + afc_len..4 + afc_len + stuffing_len] {
                        *b = 0xff;
                    }
                } else {
                    // add stuffing
                    buf.copy_within(4..header_len, 4 + stuffing_len);
                    buf[3] |= 0x20;
                    buf[4] = (stuffing_len - 1) as u8;
                    if stuffing_len >= 2 {
                        buf[5] = 0x00;
                        for b in &mut buf[6..4 + stuffing_len] {
                            *b = 0xff;
                        }
                    }
                }
            }

            if is_dvb_subtitle && payload_size == len as i64 {
                buf[TS_PACKET_SIZE - len..TS_PACKET_SIZE - 1]
                    .copy_from_slice(&payload[payload_off..payload_off + len - 1]);
                // end_of_PES_data_field_marker
                buf[TS_PACKET_SIZE - 1] = 0xff;
            } else {
                buf[TS_PACKET_SIZE - len..]
                    .copy_from_slice(&payload[payload_off..payload_off + len]);
            }

            self.emit_packet(io, &buf);
            payload_off += len;
            payload_size -= len as i64;
        }
        self.streams[si].prev_payload_key = key;
    }
}

/// `av_get_audio_frame_duration2` subset: `frame_size` when set, else the
/// well-known durations of the common codecs the muxer supports.
fn audio_frame_duration2(par: &rustmpeg_codec_core::codec_par::AVCodecParameters) -> i32 {
    if par.frame_size > 0 {
        return par.frame_size;
    }
    match par.codec_id {
        AV_CODEC_ID_MP2 | AV_CODEC_ID_MP3 => 1152,
        AV_CODEC_ID_AAC | AV_CODEC_ID_AAC_LATM => 1024,
        AV_CODEC_ID_AC3 | AV_CODEC_ID_EAC3 => 1536,
        AV_CODEC_ID_DTS => 0,
        AV_CODEC_ID_OPUS => 960,
        _ => 0,
    }
}

impl MpegTsMuxer {
    /// `mpegts_write_packet_internal`.
    fn write_packet_internal(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let si = pkt.stream_index as usize;
        if !self.configured || si >= ctx.streams.len() || si >= self.streams.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let codec_id = ctx.streams[si].codecpar.codec_id;
        let codec_type = ctx.streams[si].codecpar.codec_type;
        let delay = av_rescale(self.max_delay, 90000, AV_TIME_BASE) * 2;
        let max_audio_delay = av_rescale(self.max_delay, 90000, AV_TIME_BASE) / 2;
        let mut pts = pkt.pts;
        let mut dts = pkt.dts;
        if pkt.time_base.num != 0
            && pkt.time_base.den != 0
            && (pkt.time_base.num != 1 || pkt.time_base.den != 90000)
        {
            // Mirrors the av_packet_rescale_ts() the ffmpeg CLI performs before
            // calling the muxer (the muxer itself expects st->time_base).
            if pts != AV_NOPTS_VALUE {
                pts = av_rescale_q(pts, pkt.time_base, AVRational::new(1, 90000));
            }
            if dts != AV_NOPTS_VALUE {
                dts = av_rescale_q(dts, pkt.time_base, AVRational::new(1, 90000));
            }
        }
        let mut opus_samples: i32 = 0;
        let mut stream_id: i32 = -1;
        if let Some((_, d)) = pkt
            .side_data
            .iter()
            .find(|(t, _)| *t == crate::demux::AV_PKT_DATA_MPEGTS_STREAM_ID)
        {
            if let Some(b) = d.first() {
                stream_id = i32::from(*b);
            }
        }

        if !self.first_dts_checked && dts != AV_NOPTS_VALUE {
            self.first_pcr += dts * SYSTEM_CLOCK_FREQUENCY_DIVISOR;
            self.first_dts_checked = true;
        }

        if self.copyts < 1 {
            if pts != AV_NOPTS_VALUE {
                pts += delay;
            }
            if dts != AV_NOPTS_VALUE {
                dts += delay;
            }
        }

        if !self.streams[si].first_timestamp_checked
            && (pts == AV_NOPTS_VALUE || dts == AV_NOPTS_VALUE)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        self.streams[si].first_timestamp_checked = true;

        let key = pkt.flags & pkt_flag::KEY != 0;
        let mut buf: Vec<u8> = pkt.data().to_vec();

        if codec_id == AV_CODEC_ID_H264 {
            let extradata = ctx.streams[si].codecpar.extradata.clone();
            let mut extradd: i64 = if key { extradata.len() as i64 } else { 0 };
            if buf.len() < 5 || (rb32(&buf, 0) != 0x0000_0001 && rb24(&buf, 0) != 1) {
                if ctx.streams[si].nb_frames == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            if extradd != 0 && rb24(&extradata, 0) > 1 {
                extradd = 0;
            }
            let mut p = 0usize;
            let end = buf.len();
            let mut state = u32::MAX;
            let mut found_aud: Option<(usize, usize)> = None;
            let mut nal_type: i32;
            loop {
                p = avpriv_find_start_code(&buf, p, end, &mut state);
                nal_type = (state & 0x1f) as i32;
                if nal_type == 7 {
                    extradd = 0;
                }
                if nal_type == 9 {
                    found_aud = Some((p.saturating_sub(4), (p + 1).min(end)));
                }
                if !(p < end
                    && nal_type != 5
                    && nal_type != 1
                    && (extradd > 0 || found_aud.is_none()))
                {
                    break;
                }
            }
            if nal_type != 5 {
                extradd = 0;
            }
            if found_aud.is_none() {
                // Prefix with the missing AUD and extradata if needed.
                let aud = [9u8, 0xf0]; // slice type (any) + rbsp stop bit
                buf = h26x_prefix_aud(&aud, &extradata[..extradd as usize], &buf);
            } else if extradd != 0 {
                // Move the AUD to the beginning of the frame; emit extradata
                // after it.
                let (aud_start, aud_end) = found_aud.unwrap();
                let mut new_pkt = Vec::with_capacity(buf.len() + 1 + extradd as usize);
                new_pkt.push(0x00);
                new_pkt.extend_from_slice(&buf[aud_start..aud_end]);
                new_pkt.extend_from_slice(&extradata[..extradd as usize]);
                new_pkt.extend_from_slice(&buf[..aud_start]);
                new_pkt.extend_from_slice(&buf[aud_end..]);
                buf = new_pkt;
            }
        } else if codec_id == AV_CODEC_ID_AAC {
            if buf.len() < 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            if (rb16(&buf, 0) & 0xfff0) != 0xfff0 {
                // Not ADTS: wrap using the internal adts muxer (created at
                // init only when the stream has extradata).
                match self.streams[si].adts {
                    Some(cfg) => {
                        let adts = adts_write_frame_header(&cfg, buf.len(), 0)?;
                        let mut wrapped = Vec::with_capacity(7 + buf.len());
                        wrapped.extend_from_slice(&adts);
                        wrapped.extend_from_slice(&buf);
                        buf = wrapped;
                    }
                    None => {
                        // AAC bitstream not in ADTS format and extradata missing
                    }
                }
            }
        } else if codec_id == AV_CODEC_ID_HEVC {
            let extradata = ctx.streams[si].codecpar.extradata.clone();
            let mut extradd: i64 = if key { extradata.len() as i64 } else { 0 };
            if buf.len() < 5 || (rb32(&buf, 0) != 0x0000_0001 && rb24(&buf, 0) != 1) {
                if ctx.streams[si].nb_frames == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            if extradd != 0 && rb24(&extradata, 0) > 1 {
                extradd = 0;
            }
            let mut p = 0usize;
            let end = buf.len();
            let mut state = u32::MAX;
            let mut nal_type: i32;
            loop {
                p = avpriv_find_start_code(&buf, p, end, &mut state);
                nal_type = ((state & 0x7e) >> 1) as i32;
                if nal_type == 32 {
                    // HEVC_NAL_VPS
                    extradd = 0;
                }
                if !(p < end && nal_type != 35 && nal_type >= 32) {
                    break;
                }
            }
            if !(16..24).contains(&nal_type) {
                extradd = 0;
            }
            if nal_type != 35 {
                // AUD NAL
                let aud = [(35u8 << 1), 0x01, 0x50];
                buf = h26x_prefix_aud(&aud, &extradata[..extradd as usize], &buf);
            }
        } else if codec_id == AV_CODEC_ID_VVC {
            let extradata = ctx.streams[si].codecpar.extradata.clone();
            let mut extradd: i64 = if key { extradata.len() as i64 } else { 0 };
            if buf.len() < 5 || (rb32(&buf, 0) != 0x0000_0001 && rb24(&buf, 0) != 1) {
                if ctx.streams[si].nb_frames == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            if extradd != 0 && rb24(&extradata, 0) > 1 {
                extradd = 0;
            }
            let mut p = 0usize;
            let end = buf.len();
            let mut state = u32::MAX;
            let mut nal_type: i32;
            loop {
                p = avpriv_find_start_code(&buf, p, end, &mut state);
                // state contains byte behind start code, p points 2 bytes
                // behind start code
                nal_type = ((state >> 11) & 0x1f) as i32;
                if nal_type == 14 {
                    // VVC_VPS_NUT
                    extradd = 0;
                }
                if !(p < end && nal_type != 20 && nal_type >= 12) {
                    break;
                }
            }
            if nal_type >= 12 {
                extradd = 0;
            }
            if nal_type != 20 {
                // AUD NUT
                let aud = [
                    0u8,                         // forbidden_zero_bit, reserved, layer id
                    (20u8 << 3) | 1,             // nal_unit_type, temporal_id_plus1(1)
                    (u8::from(key) << 7) | 0x28, // aud_irap_or_gdr_flag, aud_pic_type(2), rbsp stop
                ];
                buf = h26x_prefix_aud(&aud, &extradata[..extradd as usize], &buf);
            }
        } else if codec_id == AV_CODEC_ID_OPUS {
            if buf.len() < 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            // Add Opus control header
            if (rb16(&buf, 0) >> 5) != 0x3ff {
                let mut trim_start: i32 = 0;
                let mut trim_end: i32 = 0;
                opus_samples = opus_get_packet_samples(&buf);
                let sample_rate = ctx.streams[si].codecpar.sample_rate;
                if let Some((_, d)) = pkt
                    .side_data
                    .iter()
                    .find(|(t, _)| *t == AV_PKT_DATA_SKIP_SAMPLES)
                {
                    if d.len() >= 10 && sample_rate != 0 {
                        trim_end = ((i32_from_le(d, 4) as u32).wrapping_mul(48000)
                            / sample_rate as u32) as i32;
                    }
                }
                let mut data = Vec::with_capacity(buf.len() + 7 + buf.len() / 255);
                data.push(0x7f);
                data.push(0xe0);
                if self.streams[si].opus_pending_trim_start != 0 {
                    data[1] |= 0x10;
                }
                if trim_end != 0 {
                    data[1] |= 0x08;
                }
                let mut n: i32 = buf.len() as i32;
                loop {
                    data.push(n.clamp(0, 255) as u8);
                    n -= 255;
                    if n < 0 {
                        break;
                    }
                }
                if self.streams[si].opus_pending_trim_start != 0 {
                    let ts = self.streams[si].opus_pending_trim_start.min(opus_samples);
                    data.extend_from_slice(&(ts as u16).to_be_bytes());
                    self.streams[si].opus_pending_trim_start -= ts;
                    trim_start = ts;
                }
                if trim_end != 0 {
                    let te = trim_end.min(opus_samples - trim_start);
                    data.extend_from_slice(&(te as u16).to_be_bytes());
                }
                data.extend_from_slice(&buf);
                buf = data;
            }
        } else if codec_id == AV_CODEC_ID_AC3 && self.streams[si].dvb_ac3_desc.is_none() {
            if let Some(hdr) = ac3_header_info(&buf) {
                let mut full_service_flag = true;
                let number_of_channels_flag: u8 = match hdr.channel_mode {
                    0 => 1, // DUALMONO
                    1 => 0, // MONO
                    2 => {
                        // STEREO
                        if hdr.dolby_surround_mode == 2 { 3 } else { 2 }
                    }
                    3..=7 => 4,
                    _ => 7, // reserved
                };
                let service_type_flag = hdr.bitstream_mode;
                if service_type_flag == 1
                    || service_type_flag == 4
                    || (service_type_flag == 7 && number_of_channels_flag == 0)
                {
                    full_service_flag = false;
                }
                let d = DvbAc3Descriptor {
                    component_type_flag: 1,
                    bsid_flag: 1,
                    mainid_flag: 0,
                    asvc_flag: 0,
                    component_type: (u8::from(full_service_flag) << 6)
                        | ((service_type_flag & 0x7) << 3)
                        | (number_of_channels_flag & 0x7),
                    bsid: hdr.bitstream_id,
                    mainid: 0,
                    asvc: 0,
                };
                self.streams[si].dvb_ac3_desc = Some(d);
            }
        } else if codec_id == AV_CODEC_ID_PCM_BLURAY && self.m2ts_mode > 0 {
            self.write_pes(
                ctx,
                io,
                si,
                &buf,
                buf.len() as i64,
                pts,
                dts,
                key,
                stream_id,
            );
            return Ok(());
        }

        let payload_len = self.streams[si].payload.len();
        if payload_len > 0
            && (payload_len as i64 + buf.len() as i64 > i64::from(self.pes_payload_size)
                || (dts != AV_NOPTS_VALUE
                    && self.streams[si].payload_dts != AV_NOPTS_VALUE
                    && dts - self.streams[si].payload_dts >= max_audio_delay)
                || self.streams[si].opus_queued_samples + opus_samples >= 5760)
        {
            let payload = std::mem::take(&mut self.streams[si].payload);
            let ppts = self.streams[si].payload_pts;
            let pdts = self.streams[si].payload_dts;
            let pflags = self.streams[si].payload_flags;
            self.write_pes(
                ctx,
                io,
                si,
                &payload,
                payload.len() as i64,
                ppts,
                pdts,
                pflags & pkt_flag::KEY != 0,
                stream_id,
            );
            self.streams[si].payload.clear();
            self.streams[si].opus_queued_samples = 0;
        }

        if codec_type != AVMEDIA_TYPE_AUDIO || buf.len() as i64 > i64::from(self.pes_payload_size) {
            // for video and subtitle, write a single PES packet
            self.write_pes(
                ctx,
                io,
                si,
                &buf,
                buf.len() as i64,
                pts,
                dts,
                key,
                stream_id,
            );
            self.streams[si].opus_queued_samples = 0;
            return Ok(());
        }

        if self.streams[si].payload.is_empty() {
            self.streams[si].payload_pts = pts;
            self.streams[si].payload_dts = dts;
            self.streams[si].payload_flags = pkt.flags;
        }
        self.streams[si].payload.extend_from_slice(&buf);
        self.streams[si].opus_queued_samples += opus_samples;
        Ok(())
    }

    /// `mpegts_write_flush`.
    fn write_flush(&mut self, ctx: &AVFormatContext, io: &mut dyn AvioWrite) {
        for si in 0..ctx.streams.len().min(self.streams.len()) {
            if !self.streams[si].payload.is_empty() {
                let payload = std::mem::take(&mut self.streams[si].payload);
                let ppts = self.streams[si].payload_pts;
                let pdts = self.streams[si].payload_dts;
                let pflags = self.streams[si].payload_flags;
                self.write_pes(
                    ctx,
                    io,
                    si,
                    &payload,
                    payload.len() as i64,
                    ppts,
                    pdts,
                    pflags & pkt_flag::KEY != 0,
                    -1,
                );
                self.streams[si].payload.clear();
                self.streams[si].opus_queued_samples = 0;
            }
        }

        if self.m2ts_mode > 0 {
            let mut packets = ((io.avio_tell() / (TS_PACKET_SIZE as i64 + 4)) % 32) as i32;
            while packets < 32 {
                self.insert_null_packet(io);
                packets += 1;
            }
        }
    }
}

impl OutputFormat for MpegTsMuxer {
    fn name(&self) -> &'static str {
        "mpegts"
    }

    fn long_name(&self) -> &'static str {
        "MPEG-TS (MPEG-2 Transport Stream)"
    }

    /// `mpegts_init`.
    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if self.m2ts_mode == -1 {
            self.m2ts_mode = i8::from(matches_extension(&ctx.url, "m2ts"));
        }
        self.m2ts_video_pid = M2TS_VIDEO_PID;
        self.m2ts_audio_pid = M2TS_AUDIO_START_PID;
        self.m2ts_pgssub_pid = M2TS_PGSSUB_START_PID;
        self.m2ts_textsub_pid = M2TS_TEXTSUB_PID;

        if self.m2ts_mode > 0 {
            self.pmt_start_pid = i32::from(M2TS_PMT_PID);
        }

        if self.max_delay < 0 {
            self.max_delay = 0;
        }
        if self.pcr_pid != -1 && self.pcr_pid < FIRST_OTHER_PID {
            return Err(AVERROR_EINVAL);
        }

        // round up to a whole number of TS packets
        self.pes_payload_size = (self.pes_payload_size + 14 + 183) / 184 * 184 - 14;

        // allocate a single DVB service
        let provider_name = encode_str8(
            self.service_provider_override
                .as_deref()
                .unwrap_or(DEFAULT_PROVIDER_NAME),
        )?;
        let service_name = encode_str8(
            self.service_name_override
                .as_deref()
                .unwrap_or(&format!("{DEFAULT_SERVICE_NAME}01")),
        )?;
        self.service = Some(MpegTsService {
            pmt: MpegTsSection {
                pid: self.pmt_start_pid as u16,
                cc: 15,
                discontinuity: self.flags & flags::DISCONT != 0,
            },
            sid: self.service_id as u16,
            name: service_name,
            provider_name,
            pcr_pid: 0x1fff,
        });
        // ts->sdt.remaining = SECTION_LENGTH - 3
        let svc = self.service.as_ref().unwrap();
        let mut sdt_remaining = SECTION_LENGTH as i64 - 3;
        sdt_remaining -= 10 + i64::from(svc.provider_name[0]) + i64::from(svc.name[0]);
        if sdt_remaining < 0 {
            return Err(AVERROR_ENOMEM);
        }

        self.pat.pid = PAT_PID;
        // Initialize at 15 so that it wraps and is equal to 0 for the first
        // packet we write.
        self.pat.cc = 15;
        self.pat.discontinuity = self.flags & flags::DISCONT != 0;

        self.sdt.pid = SDT_PID;
        self.sdt.cc = 15;
        self.sdt.discontinuity = self.flags & flags::DISCONT != 0;

        self.nit.pid = NIT_PID;
        self.nit.cc = 15;
        self.nit.discontinuity = self.flags & flags::DISCONT != 0;

        // assign pids to each stream
        self.streams.clear();
        for (i, st) in ctx.streams.iter_mut().enumerate() {
            st.time_base = AVRational::new(1, 90000);
            let mut ts_stream = MpegTsStream::new(0);
            // MPEG pid values < 16 are reserved.
            let pid: u16 = if st.id < 16 {
                if self.m2ts_mode > 0 {
                    let pid = match st.codecpar.codec_type {
                        AVMEDIA_TYPE_VIDEO => {
                            let p = self.m2ts_video_pid;
                            self.m2ts_video_pid = self.m2ts_video_pid.wrapping_add(1);
                            p
                        }
                        AVMEDIA_TYPE_AUDIO => {
                            let p = self.m2ts_audio_pid;
                            self.m2ts_audio_pid = self.m2ts_audio_pid.wrapping_add(1);
                            p
                        }
                        AVMEDIA_TYPE_SUBTITLE => match st.codecpar.codec_id {
                            AV_CODEC_ID_HDMV_PGS_SUBTITLE => {
                                let p = self.m2ts_pgssub_pid;
                                self.m2ts_pgssub_pid = self.m2ts_pgssub_pid.wrapping_add(1);
                                p
                            }
                            AV_CODEC_ID_HDMV_TEXT_SUBTITLE => {
                                let p = self.m2ts_textsub_pid;
                                self.m2ts_textsub_pid = self.m2ts_textsub_pid.wrapping_add(1);
                                p
                            }
                            _ => 0,
                        },
                        _ => 0,
                    };
                    if self.m2ts_video_pid > M2TS_VIDEO_PID + 1
                        || self.m2ts_audio_pid > M2TS_AUDIO_START_PID + 32
                        || self.m2ts_pgssub_pid > M2TS_PGSSUB_START_PID + 32
                        || self.m2ts_textsub_pid > M2TS_TEXTSUB_PID + 1
                        || pid < 16
                    {
                        return Err(AVERROR_EINVAL);
                    }
                    pid
                } else {
                    (self.start_pid + i as i32) as u16
                }
            } else {
                st.id as u16
            };
            if i32::from(pid) >= 0x1fff {
                return Err(AVERROR_EINVAL);
            }
            if let Some(svc) = self.service.as_ref() {
                if i32::from(svc.pmt.pid) > LAST_OTHER_PID {
                    return Err(AVERROR_EINVAL);
                }
                if pid == svc.pmt.pid {
                    return Err(AVERROR_EINVAL);
                }
            }
            for j in 0..i {
                if self.streams[j].pid == pid {
                    return Err(AVERROR_EINVAL);
                }
            }
            ts_stream.pid = pid;
            ts_stream.payload_pts = AV_NOPTS_VALUE;
            ts_stream.payload_dts = AV_NOPTS_VALUE;
            ts_stream.cc = 15;
            ts_stream.discontinuity = self.flags & flags::DISCONT != 0;
            if st.codecpar.codec_id == AV_CODEC_ID_AAC && !st.codecpar.extradata.is_empty() {
                // The internal "adts" muxer parses the AudioSpecificConfig in
                // init; failure aborts the header write.
                ts_stream.adts = Some(adts_decode_extradata(&st.codecpar.extradata)?);
            }
            if st.codecpar.codec_id == AV_CODEC_ID_OPUS && st.codecpar.sample_rate != 0 {
                ts_stream.opus_pending_trim_start = (i64::from(st.codecpar.initial_padding) * 48000
                    / i64::from(st.codecpar.sample_rate))
                    as i32;
            }
            self.streams.push(ts_stream);
        }

        if self.copyts < 1 {
            self.first_pcr = av_rescale(self.max_delay, PCR_TIME_BASE, AV_TIME_BASE);
        }

        self.select_pcr_streams(ctx);

        self.last_pat_ts = AV_NOPTS_VALUE;
        self.last_sdt_ts = AV_NOPTS_VALUE;
        self.last_nit_ts = AV_NOPTS_VALUE;
        self.pat_period = av_rescale(self.pat_period_us, PCR_TIME_BASE, AV_TIME_BASE);
        self.sdt_period = av_rescale(self.sdt_period_us, PCR_TIME_BASE, AV_TIME_BASE);
        self.nit_period = av_rescale(self.nit_period_us, PCR_TIME_BASE, AV_TIME_BASE);

        // assign provider name
        self.provider_name = encode_str8(
            self.service_provider_override
                .as_deref()
                .unwrap_or(DEFAULT_PROVIDER_NAME),
        )
        .map_err(|_| AVERROR_EINVAL)?;

        self.total_size = 0;
        self.first_dts_checked = false;
        self.next_pcr = 0;
        self.configured = true;
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        self.write_packet_internal(ctx, io, pkt)
    }

    /// `mpegts_write_end`.
    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.write_flush(ctx, io);
        Ok(())
    }
}

/// `encode_str8`: store a string with a length prefix, flagging UTF-8 with a
/// leading 0x15 when it contains multibyte sequences. Returns `EINVAL` when
/// the string does not fit.
fn encode_str8(s: &str) -> Result<Vec<u8>, i32> {
    let bytes = s.as_bytes();
    if let Some(&first) = bytes.first() {
        // Make sure the string is not already encoded.
        if first >= 0x20 && std::str::from_utf8(bytes).is_ok() {
            let has_multibyte = bytes.iter().any(|&b| b > 127);
            if has_multibyte {
                if bytes.len() > 254 {
                    return Err(AVERROR_EINVAL);
                }
                let mut out = Vec::with_capacity(bytes.len() + 2);
                out.push(bytes.len() as u8 + 1);
                out.push(0x15);
                out.extend_from_slice(bytes);
                return Ok(out);
            }
        }
    }
    if bytes.len() > 255 {
        return Err(AVERROR_EINVAL);
    }
    let mut out = Vec::with_capacity(bytes.len() + 1);
    out.push(bytes.len() as u8);
    out.extend_from_slice(bytes);
    Ok(out)
}

/// `av_match_ext(url, ext)` for a single extension (case-insensitive).
fn matches_extension(url: &str, ext: &str) -> bool {
    match url.rsplit_once('.') {
        Some((_, e)) => e.eq_ignore_ascii_case(ext),
        None => false,
    }
}

/// Byte at `pos`, zero-padded past the end (`AV_INPUT_BUFFER_PADDING_SIZE`
/// convention of the C bitstream helpers).
fn byte_at(buf: &[u8], pos: usize) -> u8 {
    buf.get(pos).copied().unwrap_or(0)
}

fn rb16(buf: &[u8], pos: usize) -> u16 {
    u16::from_be_bytes([byte_at(buf, pos), byte_at(buf, pos + 1)])
}

fn rb24(buf: &[u8], pos: usize) -> u32 {
    u32::from_be_bytes([
        0,
        byte_at(buf, pos),
        byte_at(buf, pos + 1),
        byte_at(buf, pos + 2),
    ])
}

fn rb32(buf: &[u8], pos: usize) -> u32 {
    u32::from_be_bytes([
        byte_at(buf, pos),
        byte_at(buf, pos + 1),
        byte_at(buf, pos + 2),
        byte_at(buf, pos + 3),
    ])
}

/// `AV_RL32(buf + pos)`.
fn i32_from_le(buf: &[u8], pos: usize) -> i32 {
    i32::from_le_bytes([
        byte_at(buf, pos),
        byte_at(buf, pos + 1),
        byte_at(buf, pos + 2),
        byte_at(buf, pos + 3),
    ])
}

/// MSB-first bit reader (libavcodec get_bits analogue).
struct BitReader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }

    fn read(&mut self, n: u32) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = *self.data.get(self.bit / 8)?;
            v = (v << 1) | u32::from((byte >> (7 - (self.bit % 8))) & 1);
            self.bit += 1;
        }
        Some(v)
    }
}

/// Parsed AudioSpecificConfig fields used by the internal ADTS muxer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AdtsConfig {
    objecttype: i32,
    sample_rate_index: u8,
    channel_conf: u8,
}

/// `adts_decode_extAudioSpecificConfig` (adtsenc.c): returns the fields
/// needed by the ADTS header or the same error as upstream.
fn adts_decode_extradata(extra: &[u8]) -> Result<AdtsConfig, i32> {
    let mut br = BitReader::new(extra);
    let mut object_type = i32::try_from(br.read(5).ok_or(AVERROR_INVALIDDATA)?).unwrap();
    if object_type == 31 {
        object_type = 32 + i32::try_from(br.read(6).ok_or(AVERROR_INVALIDDATA)?).unwrap();
    }
    let sample_rate_index = br.read(4).ok_or(AVERROR_INVALIDDATA)? as u8;
    let channel_conf = br.read(4).ok_or(AVERROR_INVALIDDATA)? as u8;
    let objecttype = object_type - 1;
    // `objecttype > 3U` also catches the negative underflow in C.
    if !(0..=3).contains(&objecttype) {
        return Err(AVERROR_INVALIDDATA);
    }
    if sample_rate_index == 15 {
        return Err(AVERROR_INVALIDDATA);
    }
    if channel_conf > 7 {
        return Err(AVERROR_INVALIDDATA);
    }
    if br.read(1) != Some(0) {
        // 960/120 MDCT window
        return Err(AVERROR_INVALIDDATA);
    }
    if br.read(1) != Some(0) {
        // scalable configurations
        return Err(AVERROR_INVALIDDATA);
    }
    if br.read(1) != Some(0) {
        // extension flag
        return Err(AVERROR_INVALIDDATA);
    }
    if channel_conf == 0 {
        // Program Config Element copying is not implemented.
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(AdtsConfig {
        objecttype,
        sample_rate_index,
        channel_conf,
    })
}

/// `ADTS_MAX_FRAME_BYTES`.
const ADTS_MAX_FRAME_BYTES: usize = (1 << 13) - 1;

/// `adts_write_frame_header` (7-byte ADTS header, MPEG-4 id).
fn adts_write_frame_header(cfg: &AdtsConfig, size: usize, pce_size: usize) -> Result<[u8; 7], i32> {
    let full_frame_size = 7 + size + pce_size;
    if full_frame_size > ADTS_MAX_FRAME_BYTES {
        return Err(AVERROR_INVALIDDATA);
    }
    let ch = cfg.channel_conf;
    let mut h = [0u8; 7];
    h[0] = 0xFF;
    // ID=0 (MPEG-4), layer=0, protection_absent=1
    h[1] = 0xF1;
    h[2] = ((cfg.objecttype as u8 & 0x03) << 6)
        | ((cfg.sample_rate_index & 0x0f) << 2)
        | ((ch >> 2) & 0x01);
    h[3] = ((ch & 0x03) << 6) | (((full_frame_size >> 11) & 0x03) as u8);
    h[4] = ((full_frame_size >> 3) & 0xff) as u8;
    h[5] = (((full_frame_size & 0x07) << 5) | 0x1f) as u8;
    h[6] = 0xFC;
    Ok(h)
}

/// `opus_get_packet_samples` (from GStreamer's gstoggstream.c).
fn opus_get_packet_samples(pkt: &[u8]) -> i32 {
    const DURATIONS: [i32; 32] = [
        480, 960, 1920, 2880, // Silk NB
        480, 960, 1920, 2880, // Silk MB
        480, 960, 1920, 2880, // Silk WB
        480, 960, // Hybrid SWB
        480, 960, // Hybrid FB
        120, 240, 480, 960, // CELT NB
        120, 240, 480, 960, // CELT NB
        120, 240, 480, 960, // CELT NB
        120, 240, 480, 960, // CELT NB
    ];
    if pkt.is_empty() {
        return 0;
    }
    let toc = pkt[0];
    let frame_duration = DURATIONS[(toc >> 3) as usize];
    let nframes = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => {
            if pkt.len() < 2 {
                return 0;
            }
            i32::from(pkt[1] & 63)
        }
    };
    let duration = nframes * frame_duration;
    if duration > 5760 {
        return 0;
    }
    duration
}

/// `avpriv_find_start_code` (libavcodec/utils.c): scan for a 00 00 01 start
/// code starting at `p`, keeping the rolling 32-bit `state`. Returns the
/// index just past the start code (the NAL header byte).
fn avpriv_find_start_code(buf: &[u8], p_in: usize, end: usize, state: &mut u32) -> usize {
    let mut p = p_in;
    if p >= end {
        return end;
    }
    for _ in 0..3 {
        let tmp = state.wrapping_shl(8);
        *state = tmp.wrapping_add(u32::from(byte_at(buf, p)));
        p += 1;
        if tmp == 0x100 || p == end {
            return p;
        }
    }
    while p < end {
        if buf[p - 1] > 1 {
            p += 3;
        } else if buf[p - 2] != 0 {
            p += 2;
        } else if buf[p - 3] != 0 || buf[p - 1].wrapping_sub(1) != 0 {
            p += 1;
        } else {
            p += 1;
            break;
        }
    }
    let q = p.min(end);
    let base = q.saturating_sub(4);
    *state = rb32(buf, base);
    base + 4
}

/// `h26x_prefix_aud`: 4-byte start code + AUD + extradata + packet.
fn h26x_prefix_aud(aud: &[u8], extra: &[u8], pkt: &[u8]) -> Vec<u8> {
    let mut data = Vec::with_capacity(pkt.len() + 4 + aud.len() + extra.len());
    data.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
    data.extend_from_slice(aud);
    data.extend_from_slice(extra);
    data.extend_from_slice(pkt);
    data
}

/// The AC-3 header fields the DVB AC-3 descriptor needs.
#[derive(Debug, Clone, Copy, Default)]
struct Ac3HeaderInfo {
    bitstream_id: u8,
    bitstream_mode: u8,
    channel_mode: u8,
    dolby_surround_mode: u8,
}

/// Minimal `avpriv_ac3_parse_header` for the fields used by the muxer.
fn ac3_header_info(buf: &[u8]) -> Option<Ac3HeaderInfo> {
    if buf.len() < 8 || rb16(buf, 0) != 0x0b77 {
        return None;
    }
    let mut br = BitReader::new(&buf[4..]);
    let _fscod = br.read(2)?;
    let _frmsizecod = br.read(6)?;
    let bsid = br.read(5)?;
    // ac3_parser rejects > 10 for AC-3.
    if bsid > 10 {
        return None;
    }
    let bsmod = br.read(3)?;
    let acmod = br.read(3)?;
    if (acmod & 0x1) != 0 && acmod != 0x1 {
        let _cmixlev = br.read(2)?;
    }
    if (acmod & 0x4) != 0 {
        let _surmixlev = br.read(2)?;
    }
    let mut dsurmod = 0u32;
    if acmod == 0x2 {
        dsurmod = br.read(2)?;
    }
    let _lfeon = br.read(1)?;
    Some(Ac3HeaderInfo {
        bitstream_id: bsid as u8,
        bitstream_mode: bsmod as u8,
        channel_mode: acmod as u8,
        dolby_surround_mode: dsurmod as u8,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::MpegTsDemuxer;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::InputFormat;
    use rustmpeg_util::AVERROR_EOF;

    fn make_ctx_with_streams() -> AVFormatContext {
        let mut ctx = AVFormatContext::new("out.ts");
        let st0 = ctx.new_stream();
        st0.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st0.codecpar.codec_id = AV_CODEC_ID_MPEG2VIDEO;
        st0.avg_frame_rate = AVRational::new(25, 1);
        let st1 = ctx.new_stream();
        st1.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st1.codecpar.codec_id = AV_CODEC_ID_MP3;
        st1.codecpar.sample_rate = 48000;
        ctx
    }

    #[test]
    fn mux_sections_roundtrip_through_demux() {
        let mut ctx = make_ctx_with_streams();
        let mut mux = MpegTsMuxer::new();
        let mut io = MemoryIo::new_writable();
        OutputFormat::write_header(&mut mux, &mut ctx, &mut io).unwrap();
        // Feed two tiny video packets + two audio packets.
        for i in 0..2 {
            let mut v = AVPacket::new(&[0u8; 200]);
            v.stream_index = 0;
            v.pts = i * 3600;
            v.dts = i * 3600;
            v.flags = pkt_flag::KEY;
            v.time_base = AVRational::new(1, 90000);
            OutputFormat::write_packet(&mut mux, &mut ctx, &mut io, &v).unwrap();
            let mut a_frame = [0u8; 384];
            a_frame[..4].copy_from_slice(&[0xFF, 0xFD, 0x84, 0x00]);
            let mut a = AVPacket::new(&a_frame);
            a.stream_index = 1;
            a.pts = i * 2160;
            a.dts = i * 2160;
            a.time_base = AVRational::new(1, 90000);
            OutputFormat::write_packet(&mut mux, &mut ctx, &mut io, &a).unwrap();
        }
        OutputFormat::write_trailer(&mut mux, &mut ctx, &mut io).unwrap();
        let bytes = io.into_bytes();
        assert!(!bytes.is_empty());
        assert_eq!(bytes.len() % 188, 0, "TS stream must be 188-byte aligned");
        for (i, chunk) in bytes.chunks(188).enumerate() {
            assert_eq!(chunk[0], 0x47, "packet {i} sync");
        }
        // First packets: SDT (pid 0x11), PAT (pid 0), PMT (pid 0x1000).
        let pid_of = |o: usize| ((u16::from(bytes[o + 1]) & 0x1f) << 8) | u16::from(bytes[o + 2]);
        assert_eq!(pid_of(0), 0x11);
        assert_eq!(pid_of(188), 0x00);
        assert_eq!(pid_of(376), 0x1000);

        // Demux what we muxed: recovers both streams and all packets.
        let mut demux = MpegTsDemuxer::new();
        let mut dctx = AVFormatContext::new("mem.ts");
        let mut dio = MemoryIo::from_slice(&bytes);
        demux.read_header(&mut dctx, &mut dio).unwrap();
        assert_eq!(dctx.streams.len(), 2);
        assert_eq!(dctx.streams[0].codecpar.codec_id, AV_CODEC_ID_MPEG2VIDEO);
        assert_eq!(dctx.streams[0].id, 0x100);
        assert_eq!(dctx.streams[1].id, 0x101);
        let mut vcount = 0;
        let mut acount = 0;
        loop {
            match demux.read_packet(&mut dctx, &mut dio) {
                Ok(p) => {
                    if p.stream_index == 0 {
                        vcount += 1;
                        assert_eq!(p.data().len(), 200);
                    } else {
                        acount += 1;
                        assert_eq!(p.data().len(), 384);
                    }
                }
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF);
                    break;
                }
            }
        }
        assert_eq!(vcount, 2);
        assert_eq!(acount, 2);
    }

    #[test]
    fn write_pts_roundtrip_with_demux_parser() {
        let mut b = [0u8; 5];
        let pts: i64 = 0x1_abcd_ef01;
        write_pts(&mut b, 3, pts);
        assert_eq!(crate::demux::parse_pes_pts(&b), pts);
    }

    #[test]
    fn pcr_bits_roundtrip() {
        // parse_pcr_packet wants a whole TS packet; use an adaptation-only
        // packet with a PCR field written by write_pcr_bits.
        for pcr in [0i64, 1, 299, 300, 90_000, 18_900_000, 0x1_2345_6789] {
            let mut pkt = [0xffu8; TS_PACKET_SIZE];
            pkt[0] = SYNC_BYTE;
            pkt[1] = 0x01;
            pkt[2] = 0x00;
            pkt[3] = 0x20;
            pkt[4] = 183;
            pkt[5] = 0x10;
            write_pcr_bits(&mut pkt[6..], pcr);
            let (base, ext) = crate::demux::parse_pcr_packet(&pkt).unwrap();
            assert_eq!(base, pcr / 300);
            assert_eq!(ext, (pcr % 300) as i32);
        }
    }

    #[test]
    fn adts_header_from_asc() {
        // ASC: AAC-LC (2), 48kHz (3), stereo (2): 00010 0011 0010 000 -> 0x11 0x90.
        let cfg = adts_decode_extradata(&[0x11, 0x90]).unwrap();
        assert_eq!(cfg.objecttype, 1);
        assert_eq!(cfg.sample_rate_index, 3);
        assert_eq!(cfg.channel_conf, 2);
        let h = adts_write_frame_header(&cfg, 100, 0).unwrap();
        assert_eq!(&h[..2], &[0xFF, 0xF1]);
        let frame_len =
            ((usize::from(h[3] & 3)) << 11) | (usize::from(h[4]) << 3) | usize::from(h[5] >> 5);
        assert_eq!(frame_len, 107);
        let info = crate::audio_frames::parse_audio_frame(AV_CODEC_ID_AAC, &h).unwrap();
        assert_eq!(info.size, 107);
        assert_eq!(info.samples, 1024);
    }

    #[test]
    fn encode_str8_lengths() {
        assert_eq!(encode_str8("FFmpeg").unwrap(), b"\x06FFmpeg");
        assert_eq!(encode_str8("").unwrap(), b"\x00");
        // Multibyte UTF-8 gets the 0x15 encoding marker.
        assert_eq!(encode_str8("é").unwrap(), [3, 0x15, 0xc3, 0xa9]);
        assert!(encode_str8(&"a".repeat(256)).is_err());
    }

    #[test]
    fn start_code_finder_matches_c_semantics() {
        // 4-byte start code: returns index past the NAL header.
        let buf = [0u8, 0, 0, 1, 0x09, 0xf0];
        let mut state = u32::MAX;
        let p = avpriv_find_start_code(&buf, 0, buf.len(), &mut state);
        assert_eq!(p, 5);
        assert_eq!(state & 0x1f, 0x09);
        assert_eq!(p.saturating_sub(4), 1);
        // 3-byte start code at the beginning.
        let buf = [0u8, 0, 1, 0x09, 0xf0];
        let mut state = u32::MAX;
        let p = avpriv_find_start_code(&buf, 0, buf.len(), &mut state);
        assert_eq!(p, 4);
        assert_eq!(p.saturating_sub(4), 0);
        assert_eq!(state & 0x1f, 0x09);
    }

    #[test]
    fn opus_packet_samples() {
        // TOC config 0 (Silk NB 480), stereo flag 0 -> 480.
        assert_eq!(opus_get_packet_samples(&[0x00]), 480);
        // Config 16 (CELT NB 120), code 3, two frames.
        assert_eq!(opus_get_packet_samples(&[16 << 3 | 3, 2]), 240);
        assert_eq!(opus_get_packet_samples(&[]), 0);
    }

    /// Write the PMT for `ctx` and return the raw section (tid .. CRC).
    fn pmt_section(mux: &mut MpegTsMuxer, ctx: &AVFormatContext) -> Vec<u8> {
        let mut io = MemoryIo::new_writable();
        mux.write_pmt(ctx, &mut io);
        let bytes = io.into_bytes();
        // M2TS prepends a 4-byte TP_extra_header to every packet.
        let p = if bytes[0] == SYNC_BYTE { 0 } else { 4 };
        assert_eq!(bytes[p], SYNC_BYTE);
        let sec_len = ((usize::from(bytes[p + 6]) & 0x0f) << 8) | usize::from(bytes[p + 7]);
        bytes[p + 5..p + 8 + sec_len].to_vec()
    }

    fn contains(haystack: &[u8], needle: &[u8]) -> bool {
        haystack.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn pmt_dvb_subtitle_descriptor() {
        let mut ctx = AVFormatContext::new("out.ts");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        st.codecpar.codec_id = AV_CODEC_ID_DVB_SUBTITLE;
        st.metadata.push(("language".into(), "eng".into()));
        st.codecpar.extradata = vec![0x00, 0x01, 0x00, 0x01];
        let mut mux = MpegTsMuxer::new();
        let mut io = MemoryIo::new_writable();
        OutputFormat::write_header(&mut mux, &mut ctx, &mut io).unwrap();
        let pmt = pmt_section(&mut mux, &ctx);
        // subtitling_descriptor: tag 0x59, len 8, "eng", type 0x10, page ids.
        assert!(
            contains(
                &pmt,
                &[0x59, 0x08, b'e', b'n', b'g', 0x10, 0x00, 0x01, 0x00, 0x01]
            ),
            "PMT without subtitling descriptor: {pmt:02x?}"
        );
    }

    #[test]
    fn pmt_teletext_descriptor() {
        let mut ctx = AVFormatContext::new("out.ts");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
        st.codecpar.codec_id = AV_CODEC_ID_DVB_TELETEXT;
        st.metadata.push(("language".into(), "eng".into()));
        let mut mux = MpegTsMuxer::new();
        let mut io = MemoryIo::new_writable();
        OutputFormat::write_header(&mut mux, &mut ctx, &mut io).unwrap();
        let pmt = pmt_section(&mut mux, &ctx);
        // teletext_descriptor: tag 0x56, len 5, "eng", type 0x08, page 0.
        assert!(
            contains(&pmt, &[0x56, 0x05, b'e', b'n', b'g', 0x08, 0x00]),
            "PMT without teletext descriptor: {pmt:02x?}"
        );
    }

    #[test]
    fn pmt_arib_caption_descriptors() {
        for (profile, expected) in [
            (
                AV_PROFILE_ARIB_PROFILE_A,
                [0x52u8, 0x01, 0x30, 0xfd, 0x03, 0x00, 0x08, 0x3d],
            ),
            (
                AV_PROFILE_ARIB_PROFILE_C,
                [0x52u8, 0x01, 0x87, 0xfd, 0x03, 0x00, 0x12, 0x3d],
            ),
        ] {
            let mut ctx = AVFormatContext::new("out.ts");
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
            st.codecpar.codec_id = AV_CODEC_ID_ARIB_CAPTION;
            st.codecpar.profile = profile;
            let mut mux = MpegTsMuxer::new();
            let mut io = MemoryIo::new_writable();
            OutputFormat::write_header(&mut mux, &mut ctx, &mut io).unwrap();
            let pmt = pmt_section(&mut mux, &ctx);
            assert!(
                contains(&pmt, &expected),
                "PMT without ARIB descriptors for profile {profile:#x}: {pmt:02x?}"
            );
        }
    }

    #[test]
    fn pmt_m2ts_program_info() {
        let mut ctx = AVFormatContext::new("out.ts");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_H264;
        let mut mux = MpegTsMuxer::new();
        mux.set_m2ts_mode(true);
        let mut io = MemoryIo::new_writable();
        OutputFormat::write_header(&mut mux, &mut ctx, &mut io).unwrap();
        let pmt = pmt_section(&mut mux, &ctx);
        // HDMV registration + hdmv_copy_control_descriptor.
        assert!(
            contains(
                &pmt,
                &[
                    0x05, 0x04, b'H', b'D', b'M', b'V', 0x88, 0x04, 0x0f, 0xff, 0xfc, 0xfc
                ]
            ),
            "PMT without HDMV program info: {pmt:02x?}"
        );
    }

    /// Concatenated PES payloads (after the PES header) of one PID.
    fn pes_payloads(ts: &[u8], pid: u16) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let mut cur: Option<Vec<u8>> = None;
        for pkt in ts.chunks(TS_PACKET_SIZE) {
            if pkt[0] != SYNC_BYTE {
                continue;
            }
            let pid_here = ((u16::from(pkt[1]) & 0x1f) << 8) | u16::from(pkt[2]);
            if pid_here != pid {
                continue;
            }
            let pusi = pkt[1] & 0x40 != 0;
            let afc = (pkt[3] >> 4) & 3;
            let mut p = 4usize;
            if afc & 2 != 0 {
                p += 1 + usize::from(pkt[4]);
            }
            if afc & 1 == 0 || p >= TS_PACKET_SIZE {
                continue;
            }
            let payload = &pkt[p..];
            if pusi {
                if let Some(c) = cur.take() {
                    out.push(c);
                }
                let sid = payload[3];
                let hdr = if matches!(sid, 0xbc | 0xbe | 0xbf | 0xf0 | 0xf1 | 0xff | 0xf2 | 0xf8) {
                    6
                } else {
                    9 + usize::from(payload[8])
                };
                cur = Some(payload[hdr..].to_vec());
            } else if let Some(c) = cur.as_mut() {
                c.extend_from_slice(payload);
            }
        }
        if let Some(c) = cur.take() {
            out.push(c);
        }
        out
    }

    fn mux_one(
        par: rustmpeg_codec_core::codec_par::AVCodecParameters,
        data: &[u8],
        pts: i64,
    ) -> Vec<u8> {
        let mut ctx = AVFormatContext::new("out.ts");
        let st = ctx.new_stream();
        st.codecpar = par;
        st.avg_frame_rate = AVRational::new(25, 1);
        let mut mux = MpegTsMuxer::new();
        let mut io = MemoryIo::new_writable();
        OutputFormat::write_header(&mut mux, &mut ctx, &mut io).unwrap();
        let mut p = AVPacket::new(data);
        p.pts = pts;
        p.dts = pts;
        p.time_base = AVRational::new(1, 90000);
        OutputFormat::write_packet(&mut mux, &mut ctx, &mut io, &p).unwrap();
        OutputFormat::write_trailer(&mut mux, &mut ctx, &mut io).unwrap();
        io.into_bytes()
    }

    #[test]
    fn opus_control_header() {
        let mut par = rustmpeg_codec_core::codec_par::AVCodecParameters::new(
            AVMEDIA_TYPE_AUDIO,
            AV_CODEC_ID_OPUS,
        );
        par.sample_rate = 48000;
        par.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(0x4);
        // TOC config 0 -> 480 samples, two-byte packet.
        let out = mux_one(par, &[0x00, 0xAA], 1000);
        let pesis = pes_payloads(&out, 0x100);
        assert_eq!(pesis.len(), 1);
        // 0x7f 0xe0, then 255-chunks of the size (2), then the packet.
        assert_eq!(pesis[0], [0x7f, 0xe0, 0x02, 0x00, 0xAA]);
    }

    #[test]
    fn vvc_aud_insertion() {
        let par = rustmpeg_codec_core::codec_par::AVCodecParameters::new(
            AVMEDIA_TYPE_VIDEO,
            AV_CODEC_ID_VVC,
        );
        let pkt = [0x00u8, 0x00, 0x00, 0x01, 0x00, 0x11, 0x22];
        let out = mux_one(par, &pkt, 1000);
        let pesis = pes_payloads(&out, 0x100);
        assert_eq!(pesis.len(), 1);
        assert_eq!(
            pesis[0],
            [
                0x00, 0x00, 0x00, 0x01, 0x00, 0xa1, 0x28, 0x00, 0x00, 0x00, 0x01, 0x00, 0x11, 0x22
            ]
        );
    }

    #[test]
    fn dvb_subtitle_pes_framing() {
        let mut par = rustmpeg_codec_core::codec_par::AVCodecParameters::new(
            AVMEDIA_TYPE_SUBTITLE,
            AV_CODEC_ID_DVB_SUBTITLE,
        );
        par.extradata = vec![0x00, 0x01, 0x00, 0x01];
        let out = mux_one(par, &[0x12, 0x34, 0x56], 9000);
        let pesis = pes_payloads(&out, 0x100);
        assert_eq!(pesis.len(), 1);
        // data_identifier 0x20, subtitle_stream_id 0x00, payload, end marker.
        assert_eq!(pesis[0], [0x20, 0x00, 0x12, 0x34, 0x56, 0xff]);
    }

    #[test]
    fn teletext_pes_header_stuffing() {
        let par = rustmpeg_codec_core::codec_par::AVCodecParameters::new(
            AVMEDIA_TYPE_SUBTITLE,
            AV_CODEC_ID_DVB_TELETEXT,
        );
        let out = mux_one(par, &[0xAA, 0xBB], 9000);
        let pesis = pes_payloads(&out, 0x100);
        assert_eq!(pesis.len(), 1);
        assert_eq!(pesis[0], [0xAA, 0xBB]);
        // The PES header is padded to 0x24 bytes: locate 0x00 0x00 0x01 0xbd.
        let pkt = out
            .chunks(TS_PACKET_SIZE)
            .find(|pkt| ((u16::from(pkt[1]) & 0x1f) << 8 | u16::from(pkt[2])) == 0x100)
            .unwrap();
        let mut p = 4usize;
        if (pkt[3] >> 4) & 2 != 0 {
            p += 1 + usize::from(pkt[4]);
        }
        assert_eq!(&pkt[p..p + 4], &[0x00, 0x00, 0x01, 0xbd]);
        let header_len = usize::from(pkt[p + 8]);
        assert_eq!(header_len, 0x24);
        // pts (5 bytes) followed by 0x24 - 5 stuffing bytes.
        assert!(
            pkt[p + 9 + 5..p + 9 + header_len]
                .iter()
                .all(|&b| b == 0xff)
        );
    }
}
