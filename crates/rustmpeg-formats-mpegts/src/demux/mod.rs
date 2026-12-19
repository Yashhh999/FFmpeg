//! MPEG-TS demuxer - literal port of `libavformat/mpegts.c` + `mpegts.h`
//! (FFmpeg release/9.1).
//!
//! # Mapping of C constructs
//!
//! The C demuxer keeps its state in `MpegTSContext` and mutates `AVFormatContext`
//! / `AVStream` objects through pointers. This port keeps the `MpegTSContext`
//! state in [`MpegTsDemuxer`] and uses stream *indices* instead of `AVStream *`
//! handles (Rust aliasing rules). The `FFStream` bookkeeping that `mpegts.c`
//! touches (`request_probe`, `probe_packets`, `need_parsing`,
//! `stream_identifier`, `pts_wrap_bits`, `pts_wrap_reference`,
//! `pts_wrap_behavior`) lives in a parallel per-stream [`StreamState`] table.
//!
//! `AVProgram` does not exist in `rustmpeg-format-core`; the demuxer keeps the
//! equivalent program list itself ([`MpegTsProgram`], exposed through
//! [`MpegTsDemuxer::programs`]) alongside the C-internal `ts->prg` array.
//!
//! The elementary-stream parser stage (`AVSTREAM_PARSE_FULL`, applied by
//! `libavformat/demux.c` *after* `mpegts.c` returns a PES payload) is emulated
//! in `parser_stage` where it is observable: MPEG audio / AC-3 / E-AC-3 / AAC
//! frame splitting and video key flags.
//!
//! # Documented limits
//!
//! - `AVStreamGroup` handling (`create_stream_groups`, LCEVC/Dolby Vision
//!   grouping): format-core has no stream-group API. The descriptors are
//!   still parsed and their per-stream effects applied.
//! - Dolby Vision side data: `AVCodecParameters` has no `coded_side_data`;
//!   the parsed configuration record is kept per stream and exposed through
//!   [`MpegTsDemuxer::dovi_config`].
//! - `timed_id3_update_metadata` (ID3v2 parsing of timed-ID3 PES packets) is
//!   not applied - the packet payload is still emitted. It lives in
//!   `libavformat/id3v2.c`, not `mpegts.c`.
//! - DVB string conversion (`getstr8` with `CONFIG_ICONV`): the byte-copy
//!   fallback path is implemented (ASCII service names are identical).
//! - MPEG-4 SL/IOD descriptors: the descriptor structure and the SL
//!   configuration are parsed (as in `mpegts.c`); decoder-config extradata
//!   synthesis (`ff_mp4_read_dec_config_descr` from `isom.c` /
//!   `mpeg4audio.c`) is not ported.
//! - Timestamp wrap unwrapping and the generic seek driver live in
//!   `libavformat/demux.c` / `seek.c`; byte-position seek is implemented,
//!   timestamp seek is not available in this harness.

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVPacket, AVRational, AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA};

mod parser_stage;
mod pes;
mod sections;

#[cfg(test)]
mod port_tests;

pub use sections::{DoviConfig, MpegTsProgram};

// ---------------------------------------------------------------------------
// Constants (mpegts.h / mpegts.c)
// ---------------------------------------------------------------------------

pub const TS_FEC_PACKET_SIZE: usize = 204;
pub const TS_DVHS_PACKET_SIZE: usize = 192;
pub const TS_PACKET_SIZE: usize = 188;
pub const TS_MAX_PACKET_SIZE: usize = 204;

/// Payload of a TS packet which carries no adaptation field.
pub const TS_PAYLOAD_SIZE: usize = TS_PACKET_SIZE - 4;

pub const NB_PID_MAX: usize = 8192;
pub const USUAL_SECTION_SIZE: usize = 1024;
pub const MAX_SECTION_SIZE: usize = 4096;

pub const SYNC_BYTE: u8 = 0x47;
pub const STUFFING_BYTE: u8 = 0xFF;
/// Convert 27 MHz to 90 kHz.
pub const SYSTEM_CLOCK_FREQUENCY_DIVISOR: i64 = 300;

// pids
pub const PAT_PID: u16 = 0x0000;
pub const CAT_PID: u16 = 0x0001;
pub const TSDT_PID: u16 = 0x0002;
pub const IPMP_PID: u16 = 0x0003;
pub const NIT_PID: u16 = 0x0010;
pub const SDT_PID: u16 = 0x0011;
pub const BAT_PID: u16 = 0x0011;
pub const EIT_PID: u16 = 0x0012;
pub const RST_PID: u16 = 0x0013;
pub const TDT_PID: u16 = 0x0014;
pub const TOT_PID: u16 = 0x0014;
pub const NET_SYNC_PID: u16 = 0x0015;
pub const RNT_PID: u16 = 0x0016;
pub const LINK_LOCAL_PID: u16 = 0x001C;
pub const MEASUREMENT_PID: u16 = 0x001D;
pub const DIT_PID: u16 = 0x001E;
pub const SIT_PID: u16 = 0x001F;
pub const FIRST_OTHER_PID: u16 = 0x0020;
pub const LAST_OTHER_PID: u16 = 0x1FFA;
pub const NULL_PID: u16 = 0x1FFF;

// m2ts pids
pub const M2TS_PMT_PID: u16 = 0x0100;
pub const M2TS_PCR_PID: u16 = 0x1001;
pub const M2TS_VIDEO_PID: u16 = 0x1011;
pub const M2TS_VIDEO_EL_PID: u16 = 0x1015;
pub const M2TS_AUDIO_START_PID: u16 = 0x1100;
pub const M2TS_PGSSUB_START_PID: u16 = 0x1200;
pub const M2TS_TEXTSUB_PID: u16 = 0x1800;
pub const M2TS_SECONDARY_AUDIO_START_PID: u16 = 0x1A00;
pub const M2TS_SECONDARY_VIDEO_START_PID: u16 = 0x1B00;

// table ids
pub const PAT_TID: u8 = 0x00;
pub const CAT_TID: u8 = 0x01;
pub const PMT_TID: u8 = 0x02;
pub const TSDT_TID: u8 = 0x03;
pub const M4OD_TID: u8 = 0x05;
pub const NIT_TID: u8 = 0x40;
pub const ONIT_TID: u8 = 0x41;
pub const SDT_TID: u8 = 0x42;
pub const OSDT_TID: u8 = 0x46;
pub const BAT_TID: u8 = 0x4A;
pub const UNT_TID: u8 = 0x4B;
pub const DFI_TID: u8 = 0x4C;
pub const EIT_TID: u8 = 0x4E;
pub const OEIT_TID: u8 = 0x4F;
pub const EITS_START_TID: u8 = 0x50;
pub const EITS_END_TID: u8 = 0x5F;
pub const OEITS_START_TID: u8 = 0x60;
pub const OEITS_END_TID: u8 = 0x6F;
pub const TDT_TID: u8 = 0x70;
pub const RST_TID: u8 = 0x71;
pub const ST_TID: u8 = 0x72;
pub const TOT_TID: u8 = 0x73;
pub const AIT_TID: u8 = 0x74;
pub const CT_TID: u8 = 0x75;
pub const RCT_TID: u8 = 0x76;
pub const CIT_TID: u8 = 0x77;
pub const MPE_FEC_TID: u8 = 0x78;
pub const RPNT_TID: u8 = 0x79;
pub const MPE_IFEC_TID: u8 = 0x7A;
pub const PROTMT_TID: u8 = 0x7B;
pub const DIT_TID: u8 = 0x7E;
pub const SIT_TID: u8 = 0x7F;

// ISO/IEC 13818-1 Table 2-34 - stream type assignments
pub const STREAM_TYPE_VIDEO_MPEG1: u8 = 0x01;
pub const STREAM_TYPE_VIDEO_MPEG2: u8 = 0x02;
pub const STREAM_TYPE_AUDIO_MPEG1: u8 = 0x03;
pub const STREAM_TYPE_AUDIO_MPEG2: u8 = 0x04;
pub const STREAM_TYPE_PRIVATE_SECTION: u8 = 0x05;
pub const STREAM_TYPE_PRIVATE_DATA: u8 = 0x06;
pub const STREAM_TYPE_AUDIO_AAC: u8 = 0x0f;
pub const STREAM_TYPE_AUDIO_AAC_LATM: u8 = 0x11;
pub const STREAM_TYPE_VIDEO_MPEG4: u8 = 0x10;
pub const STREAM_TYPE_ISO_IEC_14496_PES: u8 = 0x12;
pub const STREAM_TYPE_ISO_IEC_14496_SECTION: u8 = 0x13;
pub const STREAM_TYPE_METADATA: u8 = 0x15;
pub const STREAM_TYPE_VIDEO_H264: u8 = 0x1b;
pub const STREAM_TYPE_AUDIO_MPEG4: u8 = 0x1c;
pub const STREAM_TYPE_VIDEO_MVC: u8 = 0x20;
pub const STREAM_TYPE_VIDEO_JPEG2000: u8 = 0x21;
pub const STREAM_TYPE_VIDEO_HEVC: u8 = 0x24;
pub const STREAM_TYPE_VIDEO_JPEGXS: u8 = 0x32;
pub const STREAM_TYPE_VIDEO_VVC: u8 = 0x33;
pub const STREAM_TYPE_VIDEO_LCEVC: u8 = 0x36;
pub const STREAM_TYPE_VIDEO_CAVS: u8 = 0x42;
pub const STREAM_TYPE_VIDEO_AVS2: u8 = 0xd2;
pub const STREAM_TYPE_VIDEO_AVS3: u8 = 0xd4;
pub const STREAM_TYPE_VIDEO_VC1: u8 = 0xea;
pub const STREAM_TYPE_VIDEO_DIRAC: u8 = 0xd1;

pub const STREAM_TYPE_BLURAY_AUDIO_PCM_BLURAY: u8 = 0x80;
pub const STREAM_TYPE_BLURAY_AUDIO_AC3: u8 = 0x81;
pub const STREAM_TYPE_BLURAY_AUDIO_DTS: u8 = 0x82;
pub const STREAM_TYPE_BLURAY_AUDIO_TRUEHD: u8 = 0x83;
pub const STREAM_TYPE_BLURAY_AUDIO_EAC3: u8 = 0x84;
pub const STREAM_TYPE_BLURAY_AUDIO_DTS_HD: u8 = 0x85;
pub const STREAM_TYPE_BLURAY_AUDIO_DTS_HD_MASTER: u8 = 0x86;
pub const STREAM_TYPE_BLURAY_AUDIO_EAC3_SECONDARY: u8 = 0xa1;
pub const STREAM_TYPE_BLURAY_AUDIO_DTS_EXPRESS_SECONDARY: u8 = 0xa2;
pub const STREAM_TYPE_BLURAY_SUBTITLE_PGS: u8 = 0x90;
pub const STREAM_TYPE_BLURAY_SUBTITLE_TEXT: u8 = 0x92;

pub const STREAM_TYPE_SCTE_DATA_SCTE_35: u8 = 0x86;
pub const STREAM_TYPE_ATSC_AUDIO_AC3: u8 = 0x81;
pub const STREAM_TYPE_ATSC_AUDIO_EAC3: u8 = 0x87;

pub const STREAM_TYPE_HLS_SE_VIDEO_H264: u8 = 0xdb;
pub const STREAM_TYPE_HLS_SE_AUDIO_AAC: u8 = 0xcf;
pub const STREAM_TYPE_HLS_SE_AUDIO_AC3: u8 = 0xc1;
pub const STREAM_TYPE_HLS_SE_AUDIO_EAC3: u8 = 0xc2;

// ISO/IEC 13818-1 Table 2-22 - stream ids
pub const STREAM_ID_PROGRAM_STREAM_MAP: u8 = 0xbc;
pub const STREAM_ID_PRIVATE_STREAM_1: u8 = 0xbd;
pub const STREAM_ID_PADDING_STREAM: u8 = 0xbe;
pub const STREAM_ID_PRIVATE_STREAM_2: u8 = 0xbf;
pub const STREAM_ID_AUDIO_STREAM_0: u8 = 0xc0;
pub const STREAM_ID_VIDEO_STREAM_0: u8 = 0xe0;
pub const STREAM_ID_ECM_STREAM: u8 = 0xf0;
pub const STREAM_ID_EMM_STREAM: u8 = 0xf1;
pub const STREAM_ID_DSMCC_STREAM: u8 = 0xf2;
pub const STREAM_ID_TYPE_E_STREAM: u8 = 0xf8;
pub const STREAM_ID_METADATA_STREAM: u8 = 0xfc;
pub const STREAM_ID_EXTENDED_STREAM_ID: u8 = 0xfd;
pub const STREAM_ID_PROGRAM_STREAM_DIRECTORY: u8 = 0xff;

// ISO/IEC 13818-1 Table 2-45 - descriptor tags
pub const VIDEO_STREAM_DESCRIPTOR: u8 = 0x02;
pub const REGISTRATION_DESCRIPTOR: u8 = 0x05;
pub const ISO_639_LANGUAGE_DESCRIPTOR: u8 = 0x0a;
pub const IOD_DESCRIPTOR: u8 = 0x1d;
pub const SL_DESCRIPTOR: u8 = 0x1e;
pub const FMC_DESCRIPTOR: u8 = 0x1f;
pub const METADATA_DESCRIPTOR: u8 = 0x26;
pub const METADATA_STD_DESCRIPTOR: u8 = 0x27;
pub const EXTENSION_DESCRIPTOR: u8 = 0x3f;

pub const JXS_VIDEO_DESCRIPTOR: u8 = 0x14;
pub const LCEVC_VIDEO_DESCRIPTOR: u8 = 0x17;
pub const LCEVC_LINKAGE_DESCRIPTOR: u8 = 0x18;

// DVB descriptor tags
pub const NETWORK_NAME_DESCRIPTOR: u8 = 0x40;
pub const SERVICE_LIST_DESCRIPTOR: u8 = 0x41;
pub const SERVICE_DESCRIPTOR: u8 = 0x48;
pub const STREAM_IDENTIFIER_DESCRIPTOR: u8 = 0x52;
pub const TELETEXT_DESCRIPTOR: u8 = 0x56;
pub const SUBTITLING_DESCRIPTOR: u8 = 0x59;
pub const AC3_DESCRIPTOR: u8 = 0x6a;
pub const ENHANCED_AC3_DESCRIPTOR: u8 = 0x7a;
pub const DTS_DESCRIPTOR: u8 = 0x7b;
pub const DVB_EXTENSION_DESCRIPTOR: u8 = 0x7f;

// DVB descriptor_tag_extension values
pub const SUPPLEMENTARY_AUDIO_DESCRIPTOR: u8 = 0x06;
pub const AC4_DESCRIPTOR: u8 = 0x15;

pub const DOVI_VIDEO_STREAM_DESCRIPTOR: u8 = 0xb0;
pub const DATA_COMPONENT_DESCRIPTOR: u8 = 0xfd;

// MP4 descriptor tags (isom.h) - upstream spelling kept.
#[allow(non_upper_case_globals)]
pub const MP4ODescrTag: u8 = 0x01;
#[allow(non_upper_case_globals)]
pub const MP4IODescrTag: u8 = 0x02;
#[allow(non_upper_case_globals)]
pub const MP4ESDescrTag: u8 = 0x03;
#[allow(non_upper_case_globals)]
pub const MP4DecConfigDescrTag: u8 = 0x04;
#[allow(non_upper_case_globals)]
pub const MP4DecSpecificDescrTag: u8 = 0x05;
#[allow(non_upper_case_globals)]
pub const MP4SLDescrTag: u8 = 0x06;

// PES parsing
pub const PES_START_SIZE: usize = 6;
pub const PES_HEADER_SIZE: usize = 9;
pub const MAX_PES_HEADER_SIZE: usize = 9 + 255;

const MAX_MP4_DESCR_COUNT: usize = 16;
const PROBE_PACKET_MAX_BUF: usize = 8192;
const PROBE_PACKET_MARGIN: i32 = 5;
const MAX_RESYNC_SIZE: usize = 65536;

const MAX_STREAMS_PER_PROGRAM: usize = 128;
const MAX_PIDS_PER_PROGRAM: usize = MAX_STREAMS_PER_PROGRAM + 2;

/// `AVPROBE_SCORE_STREAM_RETRY` = `AVPROBE_SCORE_MAX / 4 - 1`.
const AVPROBE_SCORE_STREAM_RETRY: i32 = 100 / 4 - 1;

// POSIX errno values as used by AVERROR() on the reference platforms
// (EAGAIN = 11, EINVAL = 22).
const AVERROR_EAGAIN: i32 = -11;
const AVERROR_EINVAL: i32 = -22;

// AVDiscard
const AVDISCARD_NONE: i32 = -16;
const AVDISCARD_DEFAULT: i32 = 0;
const AVDISCARD_ALL: i32 = 48;

// AVStream parser flags
const AVSTREAM_PARSE_NONE: i32 = 0;
const AVSTREAM_PARSE_FULL: i32 = 1;

// AV_PTS_WRAP_*
const AV_PTS_WRAP_IGNORE: i32 = 0;

/// `AV_PKT_DATA_MPEGTS_STREAM_ID` (libavcodec/packet.h enum value 19).
pub const AV_PKT_DATA_MPEGTS_STREAM_ID: i32 = 19;

/// `AV_INPUT_BUFFER_PADDING_SIZE`.
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

// ---------------------------------------------------------------------------
// Small helpers mirroring C idioms
// ---------------------------------------------------------------------------

const fn tag4(s: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*s)
}

/// `AV_RL32("HDMV")` etc.
const HDMV_WORD: u32 = tag4(b"HDMV");
const HDPR_WORD: u32 = tag4(b"HDPR");
const CUEI_WORD: u32 = tag4(b"CUEI");
const AC3_REG: u32 = tag4(b"AC-3");
const AC4_REG: u32 = tag4(b"AC-4");
const BSSD_REG: u32 = tag4(b"BSSD");
const DTS1_REG: u32 = tag4(b"DTS1");
const DTS2_REG: u32 = tag4(b"DTS2");
const DTS3_REG: u32 = tag4(b"DTS3");
const EAC3_REG: u32 = tag4(b"EAC3");
const HEVC_REG: u32 = tag4(b"HEVC");
const VVC_REG: u32 = tag4(b"VVC ");
const KLVA_REG: u32 = tag4(b"KLVA");
const VANC_REG: u32 = tag4(b"VANC");
const ID3_REG: u32 = tag4(b"ID3 ");
const VC1_REG: u32 = tag4(b"VC-1");
const OPUS_REG: u32 = tag4(b"Opus");
const DRAC_REG: u32 = tag4(b"drac");

/// `get8(&p, p_end)`: returns `AVERROR_INVALIDDATA` when out of bounds.
/// `pp` and `end` are signed byte offsets so that `p_end = section + len - 4`
/// (which can point before the buffer for `len < 4`, as in C) compares
/// identically.
fn get8(buf: &[u8], pp: &mut i64, end: i64) -> i32 {
    let p = *pp;
    if p >= end {
        return AVERROR_INVALIDDATA;
    }
    *pp = p + 1;
    i32::from(buf[p as usize])
}

/// `get16(&p, p_end)`.
fn get16(buf: &[u8], pp: &mut i64, end: i64) -> i32 {
    let p = *pp;
    if p + 1 >= end {
        return AVERROR_INVALIDDATA;
    }
    *pp = p + 2;
    (i32::from(buf[p as usize]) << 8) | i32::from(buf[(p + 1) as usize])
}

/// `bytestream_get_le32`.
fn get_le32(buf: &[u8], pp: &mut i64) -> u32 {
    let p = *pp as usize;
    *pp += 4;
    u32::from_le_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]])
}

// ---------------------------------------------------------------------------
// Section header / filters / PES context (C structs)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct SectionHeader {
    tid: u8,
    id: u16,
    version: u8,
    current_next: u8,
    sec_num: u8,
    last_sec_num: u8,
}

/// `parse_section_header`: `pp`/`p_end` are signed offsets into `buf`.
fn parse_section_header(h: &mut SectionHeader, buf: &[u8], pp: &mut i64, p_end: i64) -> i32 {
    let val = get8(buf, pp, p_end);
    if val < 0 {
        return val;
    }
    h.tid = val as u8;
    *pp += 2;
    let val = get16(buf, pp, p_end);
    if val < 0 {
        return val;
    }
    h.id = val as u16;
    let val = get8(buf, pp, p_end);
    if val < 0 {
        return val;
    }
    h.version = ((val >> 1) & 0x1f) as u8;
    h.current_next = (val & 0x01) as u8;
    let val = get8(buf, pp, p_end);
    if val < 0 {
        return val;
    }
    h.sec_num = val as u8;
    let val = get8(buf, pp, p_end);
    if val < 0 {
        return val;
    }
    h.last_sec_num = val as u8;
    0
}

/// `getstr8` (non-iconv fallback path): length-prefixed string.
fn getstr8(buf: &[u8], pp: &mut i64, p_end: i64) -> Option<String> {
    let mut p = *pp;
    let len = get8(buf, &mut p, p_end);
    if len < 0 {
        return None;
    }
    let len = len as usize;
    if (p_end - p) < len as i64 {
        return None;
    }
    let start = p as usize;
    p += len as i64;
    *pp = p;
    Some(String::from_utf8_lossy(&buf[start..start + len]).into_owned())
}

/// Section/table callback kind (C function pointer).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SectionCb {
    Pat,
    Pmt,
    Sdt,
    Eit,
    ScteData,
    M4sl,
}

/// `MpegTSSectionFilter`.
struct SectionFilter {
    section_index: usize,
    section_h_size: i32,
    last_ver: i32,
    crc: u32,
    last_crc: u32,
    section_buf: Vec<u8>,
    check_crc: bool,
    end_of_section_reached: bool,
    section_cb: SectionCb,
}

/// `enum MpegTSState`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MpegTSState {
    Header,
    PesHeader,
    PesHeaderFill,
    Payload,
    Skip,
}

/// `SLConfigDescr` (mpegts.h).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct SLConfigDescr {
    pub use_au_start: i32,
    pub use_au_end: i32,
    pub use_rand_acc_pt: i32,
    pub use_padding: i32,
    pub use_timestamps: i32,
    pub use_idle: i32,
    pub timestamp_res: i32,
    pub timestamp_len: i32,
    pub ocr_len: i32,
    pub au_len: i32,
    pub inst_bitrate_len: i32,
    pub degr_prior_len: i32,
    pub au_seq_num_len: i32,
    pub packet_seq_num_len: i32,
}

/// `PESContext`.
#[derive(Clone)]
struct PesContext {
    pid: i32,
    pcr_pid: i32,
    stream_type: i32,
    /// `pes->st->index` (-1 when `pes->st` is NULL).
    st: i32,
    /// `pes->sub_st->index` (-1 when NULL).
    sub_st: i32,
    state: MpegTSState,
    data_index: usize,
    flags: i32,
    pes_packet_length: i32,
    pes_header_size: i32,
    extended_stream_id: i32,
    stream_id: u8,
    pts: i64,
    dts: i64,
    ts_packet_pos: i64,
    header: [u8; MAX_PES_HEADER_SIZE],
    buffer: Vec<u8>,
    sl: SLConfigDescr,
    merged_st: i32,
}

impl PesContext {
    fn new(pid: i32) -> Self {
        Self {
            pid,
            pcr_pid: -1,
            stream_type: 0,
            st: -1,
            sub_st: -1,
            state: MpegTSState::Skip,
            data_index: 0,
            flags: 0,
            pes_packet_length: 0,
            pes_header_size: 0,
            extended_stream_id: -1,
            stream_id: 0,
            pts: AV_NOPTS_VALUE,
            dts: AV_NOPTS_VALUE,
            ts_packet_pos: -1,
            header: [0; MAX_PES_HEADER_SIZE],
            buffer: Vec::new(),
            sl: SLConfigDescr::default(),
            merged_st: -1,
        }
    }

    /// `reset_pes_packet_state`.
    fn reset_packet_state(&mut self) {
        self.pts = AV_NOPTS_VALUE;
        self.dts = AV_NOPTS_VALUE;
        self.data_index = 0;
        self.flags = 0;
        self.buffer.clear();
    }
}

/// Filter union (`u.section_filter` / `u.pes_filter`).
enum FilterKind {
    Pes(PesContext),
    Section(SectionFilter),
    Pcr,
}

/// `MpegTSFilter`.
struct MpegTSFilter {
    pid: i32,
    es_id: i32,
    last_cc: i32,
    last_pcr: i64,
    discard: i32,
    kind: FilterKind,
}

/// `struct Stream`.
#[derive(Clone, Copy, Default, Debug)]
struct StreamEntry {
    idx: i32,
    stream_identifier: i32,
}

/// `struct Program` (`ts->prg[]`).
#[derive(Clone, Default)]
struct Program {
    id: u32,
    pids: Vec<u32>,
    streams: Vec<StreamEntry>,
    nb_streams: usize,
    pmt_found: bool,
}

/// Per-`AVStream` `FFStream` fields that `mpegts.c` manipulates.
#[derive(Clone)]
struct StreamState {
    request_probe: i32,
    probe_packets: i32,
    need_parsing: i32,
    stream_identifier: i32,
    pts_wrap_bits: i32,
    pts_wrap_reference: i64,
    pts_wrap_behavior: i32,
    need_context_update: bool,
    dovi: Option<DoviConfig>,
    /// `AVStream.discard` (default `AVDISCARD_DEFAULT`).
    discard: i32,
}

impl StreamState {
    fn new() -> Self {
        Self {
            request_probe: 0,
            // avformat_new_stream(): FFStream.probe_packets = s->max_probe_packets
            // (max_probe_packets default 2500).
            probe_packets: 2500,
            need_parsing: AVSTREAM_PARSE_NONE,
            stream_identifier: 0,
            pts_wrap_bits: 0,
            pts_wrap_reference: AV_NOPTS_VALUE,
            pts_wrap_behavior: AV_PTS_WRAP_IGNORE,
            need_context_update: false,
            dovi: None,
            discard: AVDISCARD_DEFAULT,
        }
    }
}

/// `Mp4Descr` (mpegts.h).
#[derive(Clone, Default)]
struct Mp4Descr {
    es_id: i32,
    dec_config_descr_len: usize,
    dec_config_descr: Vec<u8>,
    sl: SLConfigDescr,
}

// ---------------------------------------------------------------------------
// Demuxer context (`MpegTSContext`)
// ---------------------------------------------------------------------------

/// MPEG-TS demuxer state (`MpegTSContext`).
pub struct MpegTsDemuxer {
    /// Raw packet size, including FEC if present.
    pub raw_packet_size: usize,

    pos47_full: i64,

    /// If true, all pids are analyzed to find streams.
    auto_guess: bool,

    /// Compute exact PCR for each transport stream packet (mpegtsraw).
    mpeg2ts_compute_pcr: bool,

    /// Fix DVB teletext PTS.
    fix_teletext_pts: bool,

    cur_pcr: i64,
    pcr_incr: i64,

    /// Stop parsing loop.
    stop_parse: i32,
    /// `ts->pkt != NULL`: a read_packet call is in progress.
    in_read_packet: bool,
    /// The `AVPacket` that C fills through `ts->pkt`.
    out_pkt: Option<AVPacket>,
    /// To detect seek.
    last_pos: i64,

    skip_changes: i32,
    skip_clear: i32,
    skip_unknown_pmt: i32,
    scan_all_pmts: i32,

    resync_size: i32,
    merge_pmt_versions: i32,
    max_packet_size: i32,

    id: i32,

    /// `ts->prg`.
    programs: Vec<Program>,
    nb_prg: usize,

    /// `ts->crc_validity[NB_PID_MAX]`.
    crc_validity: Vec<i8>,

    /// Filters for various streams specified by PMT + for the PAT and PMT.
    pids: Vec<Option<MpegTSFilter>>,
    current_pid: u16,

    /// `ts->epg_stream->index` (-1 when NULL).
    epg_stream: i32,

    /// `AVFormatContext.programs` analogue.
    av_programs: Vec<MpegTsProgram>,

    /// Per-stream `FFStream` state (indexed like `AVFormatContext::streams`).
    stream_states: Vec<StreamState>,

    /// `s->probesize` (default 5,000,000).
    probesize: i64,

    // ----- parser stage output -----
    /// PES payloads produced by `mpegts.c` (before the parser stage).
    raw_pending: VecDeque<AVPacket>,
    /// Packets produced by the parser stage.
    out_queue: VecDeque<AVPacket>,
    audio_split: Vec<parser_stage::AudioSplit>,
    audio_split_codec: Vec<i32>,
    eof: bool,
}

impl Default for MpegTsDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MpegTsDemuxer {
    #[must_use]
    pub fn new() -> Self {
        let mut pids = Vec::with_capacity(NB_PID_MAX);
        for _ in 0..NB_PID_MAX {
            pids.push(None);
        }
        Self {
            raw_packet_size: 0,
            pos47_full: 0,
            auto_guess: false,
            mpeg2ts_compute_pcr: false,
            fix_teletext_pts: true,
            cur_pcr: 0,
            pcr_incr: 0,
            stop_parse: 0,
            in_read_packet: false,
            out_pkt: None,
            last_pos: 0,
            skip_changes: 0,
            skip_clear: 0,
            skip_unknown_pmt: 0,
            scan_all_pmts: -1,
            resync_size: MAX_RESYNC_SIZE as i32,
            merge_pmt_versions: 0,
            max_packet_size: 204_800,
            id: 0,
            programs: Vec::new(),
            nb_prg: 0,
            crc_validity: vec![0i8; NB_PID_MAX],
            pids,
            current_pid: 0,
            epg_stream: -1,
            av_programs: Vec::new(),
            stream_states: Vec::new(),
            probesize: 5_000_000,
            raw_pending: VecDeque::new(),
            out_queue: VecDeque::new(),
            audio_split: Vec::new(),
            audio_split_codec: Vec::new(),
            eof: false,
        }
    }

    // ----- AVOptions -----

    /// `resync_size`.
    pub fn set_resync_size(&mut self, size: i32) {
        self.resync_size = size;
    }

    /// `scan_all_pmts`.
    pub fn set_scan_all_pmts(&mut self, v: i32) {
        self.scan_all_pmts = v;
    }

    /// `skip_unknown_pmt`.
    pub fn set_skip_unknown_pmt(&mut self, v: i32) {
        self.skip_unknown_pmt = v;
    }

    /// `merge_pmt_versions`.
    pub fn set_merge_pmt_versions(&mut self, v: i32) {
        self.merge_pmt_versions = v;
    }

    /// `skip_changes`.
    pub fn set_skip_changes(&mut self, v: i32) {
        self.skip_changes = v;
    }

    /// `skip_clear`.
    pub fn set_skip_clear(&mut self, v: i32) {
        self.skip_clear = v;
    }

    /// `fix_teletext_pts`.
    pub fn set_fix_teletext_pts(&mut self, v: bool) {
        self.fix_teletext_pts = v;
    }

    /// `max_packet_size`.
    pub fn set_max_packet_size(&mut self, size: i32) {
        self.max_packet_size = size;
    }

    /// `s->probesize`.
    pub fn set_probesize(&mut self, size: i64) {
        self.probesize = size;
    }

    /// `ts_id` option value: transport stream id parsed from the PAT.
    #[must_use]
    pub fn ts_id(&self) -> u32 {
        self.id as u32
    }

    /// `ts_packetsize` option value: raw packet size.
    #[must_use]
    pub fn ts_packet_size(&self) -> usize {
        self.raw_packet_size
    }

    /// `AVFormatContext.programs` analogue (id, PMT/PCR pids, metadata).
    #[must_use]
    pub fn programs(&self) -> &[MpegTsProgram] {
        &self.av_programs
    }

    /// Dolby Vision configuration record parsed for `stream_index`
    /// (C: `AV_PKT_DATA_DOVI_CONF` coded side data on the codec parameters).
    #[must_use]
    pub fn dovi_config(&self, stream_index: usize) -> Option<&DoviConfig> {
        self.stream_states.get(stream_index)?.dovi.as_ref()
    }

    /// `FFStream.stream_identifier` for `stream_index`.
    #[must_use]
    pub fn stream_identifier(&self, stream_index: usize) -> i32 {
        self.stream_states
            .get(stream_index)
            .map_or(0, |s| s.stream_identifier)
    }

    /// `FFStream.need_parsing` for `stream_index`.
    #[must_use]
    pub fn need_parsing(&self, stream_index: usize) -> i32 {
        self.stream_states
            .get(stream_index)
            .map_or(AVSTREAM_PARSE_NONE, |s| s.need_parsing)
    }

    /// Create an `AVStream` with the defaults `avformat_new_stream()` +
    /// `avcodec_parameters_alloc()` produce in C, and its parallel
    /// [`StreamState`].
    fn new_stream(&mut self, ctx: &mut AVFormatContext) -> i32 {
        let idx = ctx.streams.len() as i32;
        let st = ctx.new_stream();
        // avcodec_parameters_alloc(): codec_type UNKNOWN, codec_id NONE,
        // format -1, channel layout order UNSPEC.
        st.codecpar.codec_type = AVMEDIA_TYPE_UNKNOWN;
        st.codecpar.codec_id = AV_CODEC_ID_NONE;
        st.codecpar.format = -1;
        st.codecpar.ch_layout.mask = 0;
        st.codecpar.ch_layout.nb_channels = 0;
        st.codecpar.profile = 0;
        st.time_base = AVRational::new(0, 1);
        st.start_time = AV_NOPTS_VALUE;
        st.duration = AV_NOPTS_VALUE;
        self.stream_states.push(StreamState::new());
        idx
    }

    fn state(&mut self, idx: i32) -> &mut StreamState {
        let idx = idx as usize;
        while self.stream_states.len() <= idx {
            self.stream_states.push(StreamState::new());
        }
        &mut self.stream_states[idx]
    }

    // ----- filter management -----

    fn open_filter(&mut self, pid: u16, kind: FilterKind) -> bool {
        if pid as usize >= NB_PID_MAX || self.pids[pid as usize].is_some() {
            return false;
        }
        self.pids[pid as usize] = Some(MpegTSFilter {
            pid: i32::from(pid),
            es_id: -1,
            last_cc: -1,
            last_pcr: -1,
            discard: AVDISCARD_DEFAULT,
            kind,
        });
        true
    }

    /// `mpegts_open_section_filter`.
    fn open_section_filter(&mut self, pid: u16, section_cb: SectionCb, check_crc: bool) -> bool {
        self.open_filter(
            pid,
            FilterKind::Section(SectionFilter {
                section_index: 0,
                section_h_size: -1,
                last_ver: -1,
                crc: 0,
                last_crc: 0,
                section_buf: vec![0u8; MAX_SECTION_SIZE],
                check_crc,
                end_of_section_reached: false,
                section_cb,
            }),
        )
    }

    /// `mpegts_open_pcr_filter`.
    fn open_pcr_filter(&mut self, pid: u16) -> bool {
        self.open_filter(pid, FilterKind::Pcr)
    }

    /// Take the PES context out of the filter `pid` (if any).
    fn take_pes(&mut self, pid: u16) -> Option<PesContext> {
        match self.pids.get_mut(pid as usize).and_then(Option::as_mut) {
            Some(f) => match &mut f.kind {
                FilterKind::Pes(p) => Some(std::mem::replace(p, PesContext::new(i32::from(pid)))),
                _ => None,
            },
            None => None,
        }
    }

    /// Put a PES context back into the filter `pid`.
    fn put_pes(&mut self, pid: u16, pes: PesContext) {
        if let Some(Some(f)) = self.pids.get_mut(pid as usize) {
            if matches!(f.kind, FilterKind::Pes(_)) {
                f.kind = FilterKind::Pes(pes);
            }
        }
    }

    fn pes_ref(&self, pid: u16) -> Option<&PesContext> {
        match self.pids.get(pid as usize).and_then(Option::as_ref) {
            Some(f) => match &f.kind {
                FilterKind::Pes(p) => Some(p),
                _ => None,
            },
            None => None,
        }
    }

    fn pes_mut(&mut self, pid: u16) -> Option<&mut PesContext> {
        match self.pids.get_mut(pid as usize).and_then(Option::as_mut) {
            Some(f) => match &mut f.kind {
                FilterKind::Pes(p) => Some(p),
                _ => None,
            },
            None => None,
        }
    }

    // ----- probe / packet size -----

    /// `mpegts_probe` on a leading probe buffer.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        Self::probe_impl(data)
    }

    /// `mpegts_probe`.
    fn probe_impl(data: &[u8]) -> i32 {
        let size = data.len();
        let mut maxscore = 0i32;
        let mut sumscore = 0i32;
        let check_count = size / TS_FEC_PACKET_SIZE;
        const CHECK_COUNT: i32 = 10;
        const CHECK_BLOCK: usize = 100;
        if check_count == 0 {
            return 0;
        }
        let mut i = 0usize;
        while i < check_count {
            let left = (check_count - i).min(CHECK_BLOCK);
            let score = analyze(data, TS_PACKET_SIZE * i, TS_PACKET_SIZE * left, TS_PACKET_SIZE, true);
            let dvhs_score = analyze(data, TS_DVHS_PACKET_SIZE * i, TS_DVHS_PACKET_SIZE * left, TS_DVHS_PACKET_SIZE, true);
            let fec_score = analyze(data, TS_FEC_PACKET_SIZE * i, TS_FEC_PACKET_SIZE * left, TS_FEC_PACKET_SIZE, true);
            let score = score.max(dvhs_score).max(fec_score);
            sumscore += score;
            maxscore = maxscore.max(score);
            i += CHECK_BLOCK;
        }
        sumscore = sumscore * CHECK_COUNT / check_count as i32;
        maxscore = maxscore * CHECK_COUNT / CHECK_BLOCK as i32;
        if check_count as i32 > CHECK_COUNT && sumscore > 6 {
            100 + sumscore - CHECK_COUNT
        } else if check_count as i32 >= CHECK_COUNT && sumscore > 6 {
            50 + sumscore - CHECK_COUNT
        } else if check_count as i32 >= CHECK_COUNT && maxscore > 6 {
            50 + sumscore - CHECK_COUNT
        } else if sumscore > 6 {
            2
        } else {
            0
        }
    }

    /// `get_packet_size` (autodetect FEC/DVHS presence).
    fn get_packet_size(&mut self, io: &mut dyn AvioRead) -> i32 {
        let mut buf = vec![0u8; PROBE_PACKET_MAX_BUF];
        let mut buf_size = 0usize;
        let mut max_iterations = 16;
        while buf_size < PROBE_PACKET_MAX_BUF && max_iterations > 0 {
            max_iterations -= 1;
            let ret = match io.avio_read(&mut buf[buf_size..]) {
                Ok(n) => n,
                Err(_) => return AVERROR_INVALIDDATA,
            };
            buf_size += ret;

            let score = analyze(&buf, 0, buf_size, TS_PACKET_SIZE, false);
            let dvhs_score = analyze(&buf, 0, buf_size, TS_DVHS_PACKET_SIZE, false);
            let fec_score = analyze(&buf, 0, buf_size, TS_FEC_PACKET_SIZE, false);

            let mut margin = mid_pred(score, fec_score, dvhs_score);
            if buf_size < PROBE_PACKET_MAX_BUF {
                margin += PROBE_PACKET_MARGIN; // if buffer not filled
            }
            if score > margin {
                return TS_PACKET_SIZE as i32;
            } else if dvhs_score > margin {
                return TS_DVHS_PACKET_SIZE as i32;
            } else if fec_score > margin {
                return TS_FEC_PACKET_SIZE as i32;
            }
        }
        AVERROR_INVALIDDATA
    }

    // ----- raw packet reading -----

    /// `mpegts_resync`.
    fn mpegts_resync(&mut self, io: &mut dyn AvioRead, current_packet: &[u8]) -> Result<(), i32> {
        let pos = io.avio_tell();
        let back = (self.raw_packet_size as i64).min(pos);

        // Special case for files like 01c56b0dc1.ts
        if current_packet[0] == 0x80
            && current_packet[12] == SYNC_BYTE
            && pos >= TS_PACKET_SIZE as i64
        {
            let _ = io.avio_seek(12 - TS_PACKET_SIZE as i64, 1);
            return Ok(());
        }

        let _ = io.avio_seek(-back, 1);

        for _ in 0..self.resync_size {
            let mut c = [0u8; 1];
            let n = io.avio_read(&mut c)?;
            if n == 0 {
                return Err(AVERROR_EOF);
            }
            if c[0] == SYNC_BYTE {
                let _ = io.avio_seek(-1, 1);
                let pos = io.avio_tell();
                let new_packet_size = self.get_packet_size(io);
                if new_packet_size > 0 && new_packet_size as usize != self.raw_packet_size {
                    self.raw_packet_size = new_packet_size as usize;
                }
                let _ = io.avio_seek(pos, 0);
                return Ok(());
            }
        }
        Err(AVERROR_INVALIDDATA)
    }

    /// `read_packet` (mpegts.c): read one 188-byte TS packet, resyncing when
    /// the sync byte is lost. Returns the packet.
    fn read_ts_packet(&mut self, io: &mut dyn AvioRead) -> Result<[u8; TS_PACKET_SIZE], i32> {
        // 192 bytes source packet that starts with a 4-byte TP_extra_header:
        // skip it once per call (not per resync iteration).
        if self.raw_packet_size == TS_DVHS_PACKET_SIZE {
            let _ = io.avio_seek(4, 1);
        }
        loop {
            let mut pkt = [0u8; TS_PACKET_SIZE];
            let len = read_full(io, &mut pkt)?;
            if len != TS_PACKET_SIZE {
                return Err(AVERROR_EOF);
            }
            if pkt[0] != SYNC_BYTE {
                // find a new packet start
                if self.mpegts_resync(io, &pkt).is_err() {
                    return Err(AVERROR_EAGAIN);
                }
                continue;
            }
            return Ok(pkt);
        }
    }

    /// `finished_reading_packet`.
    fn finished_reading_packet(&mut self, io: &mut dyn AvioRead) {
        let skip = if self.raw_packet_size == TS_DVHS_PACKET_SIZE {
            self.raw_packet_size as i64 - TS_DVHS_PACKET_SIZE as i64
        } else {
            self.raw_packet_size as i64 - TS_PACKET_SIZE as i64
        };
        if skip > 0 {
            let _ = io.avio_seek(skip, 1);
        }
    }

    // ----- main packet loop -----

    /// `handle_packet`.
    fn handle_packet(&mut self, ctx: &mut AVFormatContext, packet: &[u8; TS_PACKET_SIZE], pos: i64) -> i32 {
        let pid = ((u16::from(packet[1]) & 0x1f) << 8 | u16::from(packet[2])) & 0x1fff;
        let is_start = packet[1] & 0x40 != 0;
        if self.auto_guess && self.pids[pid as usize].is_none() && is_start {
            self.add_pes_stream(pid, -1);
        }
        if self.pids[pid as usize].is_none() {
            return 0;
        }
        if is_start {
            let discard = self.discard_pid(u32::from(pid));
            if let Some(f) = self.pids[pid as usize].as_mut() {
                f.discard = discard;
            }
        }
        if self.pids[pid as usize].as_ref().map_or(false, |f| f.discard != 0) {
            return 0;
        }
        self.current_pid = pid;

        let afc = (packet[3] >> 4) & 3;
        if afc == 0 {
            // reserved value
            return 0;
        }
        let has_adaptation = afc & 2 != 0;
        let has_payload = afc & 1 != 0;
        let is_discontinuity = has_adaptation
            && packet[4] != 0 /* with length > 0 */
            && (packet[5] & 0x80) != 0; /* and discontinuity indicated */

        // continuity check
        let cc = i32::from(packet[3] & 0xf);
        let (last_cc, kind_is_pes) = {
            let f = self.pids[pid as usize].as_ref().unwrap();
            (f.last_cc, matches!(f.kind, FilterKind::Pes(_)))
        };
        let expected_cc = if has_payload { (last_cc + 1) & 0x0f } else { last_cc };
        let cc_ok = pid == NULL_PID || is_discontinuity || last_cc < 0 || expected_cc == cc;

        if let Some(f) = self.pids[pid as usize].as_mut() {
            f.last_cc = cc;
        }
        if !cc_ok {
            if kind_is_pes {
                if let Some(FilterKind::Pes(pc)) = self.pids[pid as usize].as_mut().map(|f| &mut f.kind) {
                    pc.flags |= rustmpeg_util::pkt_flag::CORRUPT;
                }
            }
        }
        if packet[1] & 0x80 != 0 {
            if kind_is_pes {
                if let Some(FilterKind::Pes(pc)) = self.pids[pid as usize].as_mut().map(|f| &mut f.kind) {
                    pc.flags |= rustmpeg_util::pkt_flag::CORRUPT;
                }
            }
        }

        let mut p = 4usize;
        if has_adaptation {
            if let Some((pcr_h, pcr_l)) = parse_pcr_packet(packet) {
                if let Some(f) = self.pids[pid as usize].as_mut() {
                    f.last_pcr = pcr_h * SYSTEM_CLOCK_FREQUENCY_DIVISOR + i64::from(pcr_l);
                }
            }
            // skip adaptation field
            p += usize::from(packet[4]) + 1;
        }
        // if past the end of packet, ignore
        let p_end = TS_PACKET_SIZE;
        if p >= p_end || !has_payload {
            return 0;
        }

        if pos >= 0 {
            self.pos47_full = pos - TS_PACKET_SIZE as i64;
        }

        let is_section = matches!(
            self.pids[pid as usize].as_ref().map(|f| &f.kind),
            Some(FilterKind::Section(_))
        );
        if is_section {
            let mut completed: Vec<(u16, SectionCb, Vec<u8>, usize)> = Vec::new();
            if is_start {
                // pointer field present
                let pointer = usize::from(packet[p]);
                p += 1;
                if pointer > p_end - p {
                    return 0;
                }
                if pointer > 0 && cc_ok {
                    // write remaining section bytes
                    self.write_section_data(pid, &packet[p..p + pointer], false, &mut completed);
                    // check whether filter has been closed
                    if self.pids[pid as usize].is_none() {
                        return 0;
                    }
                }
                p += pointer;
                if p < p_end {
                    self.write_section_data(pid, &packet[p..p_end], true, &mut completed);
                }
            } else if cc_ok {
                self.write_section_data(pid, &packet[p..p_end], false, &mut completed);
            }

            for (spid, cb, sec, sec_len) in completed {
                match cb {
                    SectionCb::Pat => self.pat_cb(ctx, &sec, sec_len),
                    SectionCb::Pmt => self.pmt_cb(ctx, spid, &sec, sec_len),
                    SectionCb::Sdt => self.sdt_cb(ctx, &sec, sec_len),
                    SectionCb::Eit => self.eit_cb(ctx, &sec, sec_len),
                    SectionCb::ScteData => self.scte_data_cb(ctx, spid, &sec, sec_len),
                    SectionCb::M4sl => self.m4sl_cb(ctx, spid, &sec, sec_len),
                }
            }
        } else if matches!(
            self.pids[pid as usize].as_ref().map(|f| &f.kind),
            Some(FilterKind::Pes(_))
        ) {
            // Note: the position here points actually behind the current packet.
            let payload: Vec<u8> = packet[p..p_end].to_vec();
            if let Some(mut pes) = self.take_pes(pid) {
                let ret = self.push_pes_data(
                    ctx,
                    &mut pes,
                    &payload,
                    is_start,
                    pos - self.raw_packet_size as i64,
                );
                self.put_pes(pid, pes);
                if ret < 0 {
                    return ret;
                }
            }
        }
        0
    }

    /// `handle_packets`.
    fn handle_packets(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        nb_packets: i64,
    ) -> i32 {
        if io.avio_tell() != self.last_pos {
            // seek detected, flush pes buffer
            for f in self.pids.iter_mut().flatten() {
                match &mut f.kind {
                    FilterKind::Pes(pes) => {
                        pes.buffer.clear();
                        pes.data_index = 0;
                        pes.state = MpegTSState::Skip; // skip until pes header
                    }
                    FilterKind::Section(sec) => {
                        sec.last_ver = -1;
                    }
                    FilterKind::Pcr => {}
                }
                f.last_cc = -1;
                f.last_pcr = -1;
            }
        }

        self.stop_parse = 0;
        let mut packet_num = 0i64;
        let mut ret = 0i32;
        loop {
            packet_num += 1;
            if (nb_packets != 0 && packet_num >= nb_packets) || self.stop_parse > 1 {
                ret = AVERROR_EAGAIN;
                break;
            }
            if self.stop_parse > 0 {
                break;
            }
            let packet = match self.read_ts_packet(io) {
                Ok(p) => p,
                Err(e) => {
                    ret = e;
                    break;
                }
            };
            ret = self.handle_packet(ctx, &packet, io.avio_tell());
            self.finished_reading_packet(io);
            if ret != 0 {
                break;
            }
        }
        self.last_pos = io.avio_tell();
        ret
    }

    /// `mpegts_read_packet`.
    fn read_packet_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        loop {
            if let Some(p) = self.out_queue.pop_front() {
                return Ok(p);
            }
            if let Some(raw) = self.raw_pending.pop_front() {
                self.process_raw_packet(ctx, raw);
                continue;
            }
            if self.eof {
                if let Some(p) = self.flush_one_audio_parser() {
                    return Ok(p);
                }
                return Err(AVERROR_EOF);
            }

            self.in_read_packet = true;
            self.out_pkt = None;
            let mut ret = self.handle_packets(ctx, io, 0);
            self.in_read_packet = false;

            if ret < 0 {
                // av_packet_unref(ts->pkt); flush pes data left
                self.out_pkt = None;
                self.flush_pes_on_eof(ctx);
                if self.out_pkt.is_some() {
                    ret = 0;
                }
            }
            if let Some(p) = self.out_pkt.take() {
                self.raw_pending.push_back(p);
            }
            if ret < 0 {
                if ret == AVERROR_EAGAIN {
                    // EAGAIN is not terminal (upstream retries the read).
                    return Err(ret);
                }
                self.eof = true;
                continue;
            }
            if self.raw_pending.is_empty() && self.out_queue.is_empty() {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }

    /// Flush any in-progress PES buffers at EOF (upstream
    /// `mpegts_read_packet` error path: emit data left in a PES filter).
    fn flush_pes_on_eof(&mut self, ctx: &mut AVFormatContext) {
        for pid in 0..NB_PID_MAX {
            let need = match self.pids[pid].as_ref().map(|f| &f.kind) {
                Some(FilterKind::Pes(pes)) => pes.state == MpegTSState::Payload && pes.data_index > 0,
                _ => false,
            };
            if need {
                if let Some(mut pes) = self.take_pes(pid as u16) {
                    let _ = self.new_pes_packet(ctx, &mut pes);
                    pes.state = MpegTSState::Skip;
                    self.put_pes(pid as u16, pes);
                }
                break;
            }
        }
    }
}

impl InputFormat for MpegTsDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_impl(data)
    }

    fn name(&self) -> &'static str {
        "mpegts"
    }

    fn long_name(&self) -> &'static str {
        "MPEG-TS (MPEG-2 Transport Stream)"
    }

    /// `mpegts_read_header` (normal demuxer).
    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.read_header_impl(ctx, io, false)
    }

    /// `mpegts_read_packet`.
    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.read_packet_impl(ctx, io)
    }

    /// Byte-position seek (`av_seek_frame(..., AVSEEK_FLAG_BYTE)`): seek the
    /// byte position and flush demuxer/parser state. Timestamp seek needs the
    /// generic binary-search driver from `libavformat/seek.c`, which this
    /// harness does not provide.
    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        self.seek_impl(io, ts, by_bytes)
    }
}

/// `mpegtsraw` demuxer (`ff_mpegtsraw_demuxer`): emits one packet per TS
/// packet, optionally with an interpolated PCR as PTS.
pub struct MpegTsRawDemuxer {
    inner: MpegTsDemuxer,
}

impl Default for MpegTsRawDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MpegTsRawDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: MpegTsDemuxer::new(),
        }
    }

    /// `compute_pcr` option.
    pub fn set_compute_pcr(&mut self, v: bool) {
        self.inner.mpeg2ts_compute_pcr = v;
    }

    /// Detected raw packet size (188/192/204).
    #[must_use]
    pub fn raw_packet_size(&self) -> usize {
        self.inner.raw_packet_size
    }
}

impl InputFormat for MpegTsRawDemuxer {
    /// `mpegtsraw` has no `read_probe` upstream.
    fn probe(&self, _data: &[u8]) -> i32 {
        0
    }

    fn name(&self) -> &'static str {
        "mpegtsraw"
    }

    fn long_name(&self) -> &'static str {
        "raw MPEG-TS (MPEG-2 Transport Stream)"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.inner.read_header_impl(ctx, io, true)
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.inner.read_packet_raw(io)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        self.inner.seek_impl(io, ts, by_bytes)
    }
}

impl MpegTsDemuxer {
    /// `mpegts_read_header`, shared by the `mpegts` and `mpegtsraw` demuxers.
    fn read_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        raw: bool,
    ) -> Result<(), i32> {
        ctx.format_name = if raw { "mpegtsraw" } else { "mpegts" }.to_string();
        ctx.format_long_name = if raw {
            "raw MPEG-TS (MPEG-2 Transport Stream)"
        } else {
            "MPEG-TS (MPEG-2 Transport Stream)"
        }
        .to_string();

        let pos = io.avio_tell();
        let detected = self.get_packet_size(io);
        if detected <= 0 {
            self.raw_packet_size = TS_PACKET_SIZE;
        } else {
            self.raw_packet_size = detected as usize;
        }
        self.auto_guess = false;

        if !raw {
            // first do a scan to get all the services
            let _ = io.avio_seek(pos, 0);

            self.open_section_filter(SDT_PID, SectionCb::Sdt, true);
            self.open_section_filter(PAT_PID, SectionCb::Pat, true);
            self.open_section_filter(EIT_PID, SectionCb::Eit, true);

            let probesize = self.probesize;
            let _ = self.handle_packets(ctx, io, probesize / self.raw_packet_size as i64);

            // if could not find service, enable auto_guess
            self.auto_guess = true;
        } else {
            // only read packets
            let st_idx = self.new_stream(ctx);
            // avpriv_set_pts_info(st, 60, 1, 27000000)
            ctx.streams[st_idx as usize].time_base = AVRational::new(1, 27_000_000);
            self.state(st_idx).pts_wrap_bits = 60;
            ctx.streams[st_idx as usize].codecpar.codec_type = AVMEDIA_TYPE_DATA;
            ctx.streams[st_idx as usize].codecpar.codec_id = AV_CODEC_ID_MPEG2TS;

            // we iterate until we find two PCRs to estimate the bitrate
            let mut pcr_pid = -1i32;
            let mut nb_pcrs = 0usize;
            let mut nb_packets = 0i64;
            let mut pcrs = [0i64; 2];
            loop {
                let packet = self.read_ts_packet(io)?;
                let pid =
                    ((u16::from(packet[1]) & 0x1f) << 8 | u16::from(packet[2])) & 0x1fff;
                let mut found = false;
                if pcr_pid == -1 || pcr_pid == i32::from(pid) {
                    if let Some((pcr_h, pcr_l)) = parse_pcr_packet(&packet) {
                        self.finished_reading_packet(io);
                        pcr_pid = i32::from(pid);
                        pcrs[nb_pcrs] = pcr_h * SYSTEM_CLOCK_FREQUENCY_DIVISOR + i64::from(pcr_l);
                        nb_pcrs += 1;
                        found = true;
                        if nb_pcrs >= 2 {
                            if pcrs[1] - pcrs[0] > 0 {
                                // the difference needs to be positive to make
                                // sense for bitrate computation
                                break;
                            }
                            pcrs[0] = pcrs[1];
                            nb_pcrs -= 1;
                        }
                    }
                }
                if !found {
                    self.finished_reading_packet(io);
                }
                nb_packets += 1;
            }

            // NOTE1: the bitrate is computed without the FEC
            // NOTE2: it is only the bitrate of the start of the stream
            self.pcr_incr = pcrs[1] - pcrs[0];
            self.cur_pcr = pcrs[0] - self.pcr_incr * (nb_packets - 1);
            ctx.bit_rate =
                TS_PACKET_SIZE as i64 * 8 * 27_000_000 / self.pcr_incr;
            ctx.streams[st_idx as usize].codecpar.bit_rate = ctx.bit_rate;
            ctx.streams[st_idx as usize].start_time = self.cur_pcr;
        }

        // seek_back(s, pb, pos)
        let _ = io.avio_seek(pos, 0);
        Ok(())
    }

    /// `mpegts_raw_read_packet`.
    fn read_packet_raw(&mut self, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        const MAX_PACKET_READAHEAD: usize = (128 * 1024) / TS_PACKET_SIZE;
        let packet = self.read_ts_packet(io)?;
        let pos = io.avio_tell();
        self.finished_reading_packet(io);
        let mut pkt = AVPacket::new(&packet);
        pkt.pos = pos;
        if self.mpeg2ts_compute_pcr {
            // compute exact PCR for each packet
            if let Some((pcr_h, pcr_l)) = parse_pcr_packet(&packet) {
                // we read the next PCR (XXX: optimize it by using a bigger buffer)
                let pos = io.avio_tell();
                let mut i = 0usize;
                while i < MAX_PACKET_READAHEAD {
                    if io
                        .avio_seek(pos + i as i64 * self.raw_packet_size as i64, 0)
                        .is_err()
                    {
                        break;
                    }
                    let mut pcr_buf = [0u8; 12];
                    if read_full(io, &mut pcr_buf)? != pcr_buf.len() {
                        break;
                    }
                    if let Some((next_pcr_h, next_pcr_l)) = parse_pcr_packet(&pcr_buf) {
                        // XXX: not precise enough
                        self.pcr_incr = ((next_pcr_h - pcr_h) * SYSTEM_CLOCK_FREQUENCY_DIVISOR
                            + i64::from(next_pcr_l - pcr_l))
                            / (i as i64 + 1);
                        break;
                    }
                    i += 1;
                }
                let _ = io.avio_seek(pos, 0);
                // no next PCR found: we use previous increment
                self.cur_pcr = pcr_h * SYSTEM_CLOCK_FREQUENCY_DIVISOR + i64::from(pcr_l);
            }
            pkt.pts = self.cur_pcr;
            pkt.duration = self.pcr_incr;
            self.cur_pcr += self.pcr_incr;
        }
        // demux.c compute_pkt_fields() for a stream without parser:
        // dts = pts and the key flag for DATA streams.
        if pkt.pts != AV_NOPTS_VALUE {
            pkt.dts = pkt.pts;
        }
        pkt.flags |= rustmpeg_util::pkt_flag::KEY;
        pkt.stream_index = 0;
        Ok(pkt)
    }

    /// Byte-position seek + demuxer/parser flush (see [`InputFormat::read_seek`]).
    fn seek_impl(
        &mut self,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        if !by_bytes {
            return Err(AVERROR_EINVAL);
        }
        io.avio_seek(ts, 0)?;
        // ff_read_frame_flush(): drop queued packets and parser state.
        self.raw_pending.clear();
        self.out_queue.clear();
        for st in &mut self.audio_split {
            *st = parser_stage::AudioSplit::new();
        }
        self.eof = false;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Free helpers
// ---------------------------------------------------------------------------

/// Fill `buf` from `io` (short reads looped), returning the byte count.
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

/// `analyze`: `offset` selects the start within `buf` (upstream passes
/// shifted pointers); `size` bytes starting at `offset` are scanned.
fn analyze(buf: &[u8], offset: usize, size: usize, packet_size: usize, probe: bool) -> i32 {
    let end = offset.saturating_add(size).min(buf.len());
    if offset >= end || packet_size == 0 {
        return 0;
    }
    let mut stat = [0i32; TS_MAX_PACKET_SIZE];
    let mut stat_all = 0i32;
    let mut best_score = 0i32;
    let mut i = offset;
    while i + 3 < end {
        if buf[i] == SYNC_BYTE {
            let pid = u16::from_be_bytes([buf[i + 1], buf[i + 2]]) & 0x1FFF;
            let asc = buf[i + 3] & 0x30;
            if !probe || pid == 0x1FFF || asc != 0 {
                let x = (i - offset) % packet_size;
                stat[x] += 1;
                stat_all += 1;
                if stat[x] > best_score {
                    best_score = stat[x];
                }
            }
        }
        i += 1;
    }
    best_score - (stat_all - 10 * best_score).max(0) / 10
}

/// `mid_pred`.
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    if b < c {
        if b < a {
            if a < c { b } else { c }
        } else {
            a
        }
    } else if a < c {
        c
    } else if a < b {
        a
    } else {
        b
    }
}

/// `parse_pes_pts`: extract a 33-bit PTS/DTS from a 5-byte PES timestamp.
#[must_use]
pub fn parse_pes_pts(buf: &[u8]) -> i64 {
    let b0 = i64::from(buf[0]);
    let b1 = i64::from(buf[1]);
    let b2 = i64::from(buf[2]);
    let b3 = i64::from(buf[3]);
    let b4 = i64::from(buf[4]);
    ((b0 & 0x0e) << 29) | (b1 << 22) | ((b2 & 0xfe) << 14) | (b3 << 7) | ((b4 & 0xfe) >> 1)
}

/// `parse_pcr` (mpegts.c): returns (PCR base at 90 kHz, 27 MHz extension).
/// Only the first 12 bytes are accessed, so this also works on the short
/// readahead buffer used by `mpegts_raw_read_packet`.
#[must_use]
pub fn parse_pcr_packet(packet: &[u8]) -> Option<(i64, i32)> {
    if packet.len() < 12 {
        return None;
    }
    let afc = (packet[3] >> 4) & 3;
    if afc <= 1 {
        return None;
    }
    let mut p = 4usize;
    let len = packet[p];
    p += 1;
    if len == 0 {
        return None;
    }
    let flags = packet[p];
    p += 1;
    if flags & 0x10 == 0 {
        return None;
    }
    if len < 7 {
        // C: len-- then "if (len < 6)"; len was >= 1 here.
        return None;
    }
    let v = u32::from_be_bytes([packet[p], packet[p + 1], packet[p + 2], packet[p + 3]]);
    let pcr_high = (i64::from(v) << 1) | i64::from(packet[p + 4] >> 7);
    let pcr_low = (i32::from(packet[p + 4] & 1) << 8) | i32::from(packet[p + 5]);
    Some((pcr_high, pcr_low))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn build_pat_packet(program: u16, pmt_pid: u16, cc: u8) -> Vec<u8> {
        let mut pkt = [0xFFu8; 188];
        pkt[0] = SYNC_BYTE;
        pkt[1] = 0x40;
        pkt[2] = 0x00;
        pkt[3] = 0x10 | cc;
        pkt[4] = 0x00; // pointer field
        let mut sec = Vec::new();
        sec.push(0x00); // tid
        sec.push(0xB0);
        sec.push(0x0D); // section_length = 13
        sec.extend_from_slice(&1u16.to_be_bytes()); // tsid
        sec.push(0xC1);
        sec.push(0);
        sec.push(0);
        sec.extend_from_slice(&program.to_be_bytes());
        sec.extend_from_slice(&(0xE000 | pmt_pid).to_be_bytes());
        let crc = crate::crc::crc32_mpeg2_bytes(&sec);
        sec.extend_from_slice(&crc);
        pkt[5..5 + sec.len()].copy_from_slice(&sec);
        pkt.to_vec()
    }

    #[test]
    fn parse_pcr_bits() {
        // Adaptation-field-only packet with PCR base=0x0000_0001, ext=0x10.
        let mut pkt = [0xFFu8; 188];
        pkt[0] = SYNC_BYTE;
        pkt[1] = 0x00;
        pkt[2] = 0x00;
        pkt[3] = 0x20; // adaptation only
        pkt[4] = 183;
        pkt[5] = 0x10;
        pkt[6] = 0x00;
        pkt[7] = 0x00;
        pkt[8] = 0x00;
        pkt[9] = 0x00;
        pkt[10] = 0x7E | 0x80; // base bit 0 = 1, extension bits 8..1 = 0, marker bits
        pkt[11] = 0x10;
        let (h, l) = parse_pcr_packet(&pkt).unwrap();
        assert_eq!(h, 1);
        assert_eq!(l, 0x10);
    }

    #[test]
    fn parse_pes_pts_bits() {
        let pts: i64 = 0x1_2345_6789;
        let mut b = [0u8; 5];
        b[0] = 0x21 | (((pts >> 30) & 7) as u8) << 1 | 1;
        b[1] = ((pts >> 22) & 0xff) as u8;
        b[2] = (((pts >> 15) & 0x7f) as u8) << 1 | 1;
        b[3] = ((pts >> 7) & 0xff) as u8;
        b[4] = ((pts & 0x7f) as u8) << 1 | 1;
        assert_eq!(parse_pes_pts(&b), pts);
    }

    #[test]
    fn pat_section_creates_pmt_filter_and_program() {
        let mut d = MpegTsDemuxer::new();
        let mut ctx = AVFormatContext::new("test.ts");
        let mut io = MemoryIo::from_slice(&build_pat_packet(1, 0x1000, 0));
        d.open_section_filter(PAT_PID, SectionCb::Pat, true);
        let r = d.handle_packets(&mut ctx, &mut io, 10);
        // No PMT -> reaches EOF-ish/EAGAIN; but PAT must have been parsed.
        let _ = r;
        assert_eq!(d.ts_id(), 1);
        assert_eq!(d.programs.len(), 1);
        assert_eq!(d.programs[0].id, 1);
        assert_eq!(d.av_programs.len(), 1);
        assert_eq!(d.av_programs[0].pmt_pid, 0x1000);
        assert!(matches!(
            d.pids[0x1000].as_ref().map(|f| &f.kind),
            Some(FilterKind::Section(s)) if s.section_cb == SectionCb::Pmt
        ));
    }

    #[test]
    fn probe_rejects_garbage() {
        let garbage = vec![0u8; 4096];
        assert_eq!(MpegTsDemuxer::probe_bytes(&garbage), 0);
        let mut good = vec![0u8; 2048];
        for i in 0..(2048 / 188) {
            good[i * 188] = SYNC_BYTE;
            good[i * 188 + 1] = 0x40;
            good[i * 188 + 2] = 0x00;
            good[i * 188 + 3] = 0x10; // adaptation+payload -> asc != 0
        }
        assert!(MpegTsDemuxer::probe_bytes(&good) > 0);
    }

    #[test]
    fn get_packet_size_detects_188_192_204() {
        // 188: sync every 188 bytes.
        let mut d = MpegTsDemuxer::new();
        let mut buf = vec![0u8; 188 * 40];
        for i in 0..40 {
            buf[i * 188] = SYNC_BYTE;
            buf[i * 188 + 1] = 0x00;
            buf[i * 188 + 2] = 0x00;
            buf[i * 188 + 3] = 0x10;
        }
        let mut io = MemoryIo::from_slice(&buf);
        assert_eq!(d.get_packet_size(&mut io), 188);
        // 192: sync every 192 bytes.
        let mut d = MpegTsDemuxer::new();
        let mut buf = vec![0u8; 192 * 40];
        for i in 0..40 {
            buf[i * 192 + 4] = SYNC_BYTE;
            buf[i * 192 + 5] = 0x00;
            buf[i * 192 + 6] = 0x00;
            buf[i * 192 + 7] = 0x10;
        }
        let mut io = MemoryIo::from_slice(&buf);
        assert_eq!(d.get_packet_size(&mut io), 192);
        // 204: sync every 204 bytes.
        let mut d = MpegTsDemuxer::new();
        let mut buf = vec![0u8; 204 * 40];
        for i in 0..40 {
            buf[i * 204] = SYNC_BYTE;
            buf[i * 204 + 1] = 0x00;
            buf[i * 204 + 2] = 0x00;
            buf[i * 204 + 3] = 0x10;
        }
        let mut io = MemoryIo::from_slice(&buf);
        assert_eq!(d.get_packet_size(&mut io), 204);
    }

    #[test]
    fn empty_stream_eof() {
        let mut d = MpegTsDemuxer::new();
        let mut ctx = AVFormatContext::new("empty.ts");
        let mut io = MemoryIo::from_slice(&[]);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn section_header_negative_end_matches_c() {
        // section_len < 4 => p_end points before the buffer; get8 fails.
        let buf = [0u8; 8];
        let mut h = SectionHeader::default();
        let mut p = 0i64;
        assert_eq!(parse_section_header(&mut h, &buf, &mut p, -1), AVERROR_INVALIDDATA);
    }
}
