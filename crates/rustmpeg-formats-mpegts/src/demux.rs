//! MPEG-TS demuxer — port of `libavformat/mpegts.c` (release/9.1).
//!
//! Scope:
//! - 188-byte TS packets plus 192-byte M2TS (4-byte TP_extra_header) and
//!   204-byte FEC packet size detection (`get_packet_size`, `analyze`)
//! - `mpegts_probe` heuristic (analyze at 188/192/204 offsets)
//! - adaptation field + PCR extraction, continuity counter tracking
//!   (discontinuities mark the in-progress PES packet `AV_PKT_FLAG_CORRUPT`)
//! - PAT / PMT / SDT / EIT section filters with pointer fields, multi-packet
//!   section reassembly, multiple sections per packet, CRC-32/MPEG-2 check
//!   and `skip_identical` de-duplication
//! - PMT program descriptors (registration descriptor, ISO-639 language),
//!   elementary stream descriptors (registration, ISO-639, AC-3/E-AC-3,
//!   DTS, teletext, subtitling, metadata, DVB extension, video stream)
//! - PES packet assembly (PES header flags, PTS/DTS, PES length 0 for video,
//!   length-mismatch corruption flag, extended stream id, padding stream skip)
//! - stream codec mapping per `ISO_types`/`HDMV_types`/`MISC_types`/
//!   `HLS_SAMPLE_ENC_types`/`REGD_types`/`DESC_types`
//! - elementary audio frame splitting (MPEG audio, AC-3/E-AC-3, ADTS AAC)
//!   mirroring FFmpeg's default `AVSTREAM_PARSE_FULL` parser behaviour

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::context::{disposition, InputFormat, AVFormatContext};
use rustmpeg_util::{pkt_flag, AVPacket, AVRational, AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA};

use crate::audio_frames;
use crate::crc::section_crc_valid;

pub const TS_PACKET_SIZE: usize = 188;
pub const TS_DVHS_PACKET_SIZE: usize = 192;
pub const TS_FEC_PACKET_SIZE: usize = 204;
pub const TS_MAX_PACKET_SIZE: usize = 204;
pub const SYNC_BYTE: u8 = 0x47;
pub const STUFFING_BYTE: u8 = 0xFF;
pub const NB_PID_MAX: usize = 8192;
pub const MAX_SECTION_SIZE: usize = 4096;
pub const SYSTEM_CLOCK_FREQUENCY_DIVISOR: i64 = 300;

pub const PAT_PID: u16 = 0x0000;
pub const SDT_PID: u16 = 0x0011;
pub const EIT_PID: u16 = 0x0012;
pub const NULL_PID: u16 = 0x1FFF;

const PES_START_SIZE: usize = 6;
const PES_HEADER_SIZE: usize = 9;
const MAX_PES_HEADER_SIZE: usize = 9 + 255;

const PROBE_PACKET_MAX_BUF: usize = 8192;
const PROBE_PACKET_MARGIN: i32 = 5;
const MAX_RESYNC_SIZE: usize = 65536;

/// `AV_PKT_DATA_MPEGTS_STREAM_ID` (libavcodec/packet.h enum value 19).
pub const AV_PKT_DATA_MPEGTS_STREAM_ID: i32 = 19;

// Stream type constants (mpegts.h).
pub const STREAM_TYPE_VIDEO_MPEG1: u8 = 0x01;
pub const STREAM_TYPE_VIDEO_MPEG2: u8 = 0x02;
pub const STREAM_TYPE_AUDIO_MPEG1: u8 = 0x03;
pub const STREAM_TYPE_AUDIO_MPEG2: u8 = 0x04;
pub const STREAM_TYPE_PRIVATE_SECTION: u8 = 0x05;
pub const STREAM_TYPE_PRIVATE_DATA: u8 = 0x06;
pub const STREAM_TYPE_AUDIO_AAC: u8 = 0x0f;
pub const STREAM_TYPE_VIDEO_MPEG4: u8 = 0x10;
pub const STREAM_TYPE_AUDIO_AAC_LATM: u8 = 0x11;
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
pub const STREAM_TYPE_VIDEO_DIRAC: u8 = 0xd1;
pub const STREAM_TYPE_VIDEO_AVS2: u8 = 0xd2;
pub const STREAM_TYPE_VIDEO_AVS3: u8 = 0xd4;
pub const STREAM_TYPE_VIDEO_VC1: u8 = 0xea;
pub const STREAM_TYPE_BLURAY_AUDIO_PCM_BLURAY: u8 = 0x80;
pub const STREAM_TYPE_BLURAY_AUDIO_AC3: u8 = 0x81;
pub const STREAM_TYPE_BLURAY_AUDIO_DTS: u8 = 0x82;
pub const STREAM_TYPE_BLURAY_AUDIO_TRUEHD: u8 = 0x83;
pub const STREAM_TYPE_BLURAY_AUDIO_EAC3: u8 = 0x84;
pub const STREAM_TYPE_BLURAY_AUDIO_DTS_HD: u8 = 0x85;
pub const STREAM_TYPE_BLURAY_AUDIO_DTS_HD_MASTER: u8 = 0x86;
pub const STREAM_TYPE_BLURAY_SUBTITLE_PGS: u8 = 0x90;
pub const STREAM_TYPE_BLURAY_SUBTITLE_TEXT: u8 = 0x92;
pub const STREAM_TYPE_BLURAY_AUDIO_EAC3_SECONDARY: u8 = 0xa1;
pub const STREAM_TYPE_BLURAY_AUDIO_DTS_EXPRESS_SECONDARY: u8 = 0xa2;
pub const STREAM_TYPE_SCTE_DATA_SCTE_35: u8 = 0x86;
pub const STREAM_TYPE_ATSC_AUDIO_AC3: u8 = 0x81;
pub const STREAM_TYPE_ATSC_AUDIO_EAC3: u8 = 0x87;
pub const STREAM_TYPE_HLS_SE_VIDEO_H264: u8 = 0xdb;
pub const STREAM_TYPE_HLS_SE_AUDIO_AAC: u8 = 0xcf;
pub const STREAM_TYPE_HLS_SE_AUDIO_AC3: u8 = 0xc1;
pub const STREAM_TYPE_HLS_SE_AUDIO_EAC3: u8 = 0xc2;

const PAT_TID: u8 = 0x00;
const PMT_TID: u8 = 0x02;

// Descriptor tags.
const VIDEO_STREAM_DESCRIPTOR: u8 = 0x02;
const REGISTRATION_DESCRIPTOR: u8 = 0x05;
const ISO_639_LANGUAGE_DESCRIPTOR: u8 = 0x0a;
const METADATA_DESCRIPTOR: u8 = 0x26;
const STREAM_IDENTIFIER_DESCRIPTOR: u8 = 0x52;
const TELETEXT_DESCRIPTOR: u8 = 0x56;
const SUBTITLING_DESCRIPTOR: u8 = 0x59;
const AC3_DESCRIPTOR: u8 = 0x6a;
const ENHANCED_AC3_DESCRIPTOR: u8 = 0x7a;
const DTS_DESCRIPTOR: u8 = 0x7b;
const DVB_EXTENSION_DESCRIPTOR: u8 = 0x7f;
const AC4_DESCRIPTOR_EXT: u8 = 0x15;

const fn tag4(s: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*s)
}

const REL_WORD: u32 = tag4(b"HDMV");
const REG_WORD: u32 = tag4(b"HDPR");
const CUEI_WORD: u32 = tag4(b"CUEI");
const AC3_REG: u32 = tag4(b"AC-3");
const DTS1_REG: u32 = tag4(b"DTS1");
const DTS2_REG: u32 = tag4(b"DTS2");
const DTS3_REG: u32 = tag4(b"DTS3");
const EAC3_REG: u32 = tag4(b"EAC3");
const HEVC_REG: u32 = tag4(b"HEVC");
const KLVA_REG: u32 = tag4(b"KLVA");
const ID3_REG: u32 = tag4(b"ID3 ");
const OPUS_REG: u32 = tag4(b"Opus");
const BSSD_REG: u32 = tag4(b"BSSD");
const DRAC_REG: u32 = tag4(b"drac");
const VVC_REG: u32 = tag4(b"VVC ");
const VC1_REG: u32 = tag4(b"VC-1");
const AC4_REG: u32 = tag4(b"AC-4");
const VANC_REG: u32 = tag4(b"VANC");

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SectionCb {
    Pat,
    Pmt,
    Sdt,
    Eit,
}

struct SectionFilterData {
    section_index: usize,
    section_h_size: i32,
    last_ver: i32,
    crc: u32,
    last_crc: u32,
    buf: Vec<u8>,
    check_crc: bool,
    end_of_section_reached: bool,
    crc_validity: i8,
    callback: SectionCb,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PesState {
    Skip,
    Header,
    PesHeader,
    PesHeaderFill,
    Payload,
}

struct PesCtx {
    stream_index: i32,
    stream_type: u8,
    state: PesState,
    header: [u8; MAX_PES_HEADER_SIZE],
    data_index: usize,
    pes_header_size: usize,
    pes_packet_length: u16,
    pts: i64,
    dts: i64,
    flags: i32,
    stream_id: u8,
    ts_packet_pos: i64,
    buffer: Vec<u8>,
    extended_stream_id: i32,
}

impl PesCtx {
    fn new(stream_index: i32) -> Self {
        Self {
            stream_index,
            stream_type: 0,
            state: PesState::Skip,
            header: [0u8; MAX_PES_HEADER_SIZE],
            data_index: 0,
            pes_header_size: 0,
            pes_packet_length: 0,
            pts: AV_NOPTS_VALUE,
            dts: AV_NOPTS_VALUE,
            flags: 0,
            stream_id: 0,
            ts_packet_pos: -1,
            buffer: Vec::new(),
            extended_stream_id: -1,
        }
    }

    fn reset_packet_state(&mut self) {
        self.pts = AV_NOPTS_VALUE;
        self.dts = AV_NOPTS_VALUE;
        self.data_index = 0;
        self.flags = 0;
        self.buffer.clear();
    }
}

enum FilterKind {
    Section(SectionFilterData),
    Pes(PesCtx),
    Pcr,
}

struct PidFilter {
    pid: u16,
    last_cc: i32,
    last_pcr: i64,
    kind: FilterKind,
}

struct Program {
    id: u16,
    pmt_pid: u16,
    pcr_pid: i32,
    pids: Vec<u16>,
    pmt_found: bool,
}

struct AudioSplit {
    pending: Vec<u8>,
    next_pts: i64,
    next_pos: i64,
    next_flags: i32,
}

impl AudioSplit {
    fn new() -> Self {
        Self {
            pending: Vec::new(),
            next_pts: AV_NOPTS_VALUE,
            next_pos: -1,
            next_flags: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct SectionHeader {
    tid: u8,
    id: u16,
    version: u8,
    current_next: bool,
}

/// MPEG-TS demuxer state.
pub struct MpegTsDemuxer {
    pub raw_packet_size: usize,
    pids: Vec<Option<PidFilter>>,
    programs: Vec<Program>,
    stop_parse: i32,
    in_read_packet: bool,
    auto_guess: bool,
    current_pid: u16,
    max_packet_size: usize,
    resync_size: usize,
    ts_id: u32,
    last_pos: i64,
    raw_pending: VecDeque<AVPacket>,
    out_queue: VecDeque<AVPacket>,
    audio_split: Vec<AudioSplit>,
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
            pids,
            programs: Vec::new(),
            stop_parse: 0,
            in_read_packet: false,
            auto_guess: false,
            current_pid: 0,
            max_packet_size: 204_800,
            resync_size: MAX_RESYNC_SIZE,
            ts_id: 0,
            last_pos: 0,
            raw_pending: VecDeque::new(),
            out_queue: VecDeque::new(),
            audio_split: Vec::new(),
            eof: false,
        }
    }

    /// Transport stream id parsed from the PAT (`ts_id` option value).
    #[must_use]
    pub fn ts_id(&self) -> u32 {
        self.ts_id
    }

    /// `mpegts_probe` on a leading probe buffer.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        Self::probe_impl(data)
    }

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

    // ----- section/filter management -----

    fn open_section_filter(&mut self, pid: u16, callback: SectionCb, check_crc: bool) -> bool {
        if pid as usize >= NB_PID_MAX || self.pids[pid as usize].is_some() {
            return false;
        }
        self.pids[pid as usize] = Some(PidFilter {
            pid,
            last_cc: -1,
            last_pcr: -1,
            kind: FilterKind::Section(SectionFilterData {
                section_index: 0,
                section_h_size: -1,
                last_ver: -1,
                crc: 0,
                last_crc: 0,
                buf: vec![0u8; MAX_SECTION_SIZE],
                check_crc,
                end_of_section_reached: false,
                crc_validity: 0,
                callback,
            }),
        });
        true
    }

    fn open_pcr_filter(&mut self, pid: u16) {
        if pid as usize >= NB_PID_MAX || self.pids[pid as usize].is_some() {
            return;
        }
        self.pids[pid as usize] = Some(PidFilter {
            pid,
            last_cc: -1,
            last_pcr: -1,
            kind: FilterKind::Pcr,
        });
    }

    fn add_pes_stream(&mut self, ctx: &mut AVFormatContext, pid: u16, pcr_pid: i32) -> bool {
        if pid as usize >= NB_PID_MAX || self.pids[pid as usize].is_some() {
            return false;
        }
        let stream_idx = ctx.streams.len() as i32;
        {
            let st = ctx.new_stream();
            st.id = i32::from(pid);
            st.time_base = AVRational::new(1, 90000);
        }
        self.pids[pid as usize] = Some(PidFilter {
            pid,
            last_cc: -1,
            last_pcr: -1,
            kind: FilterKind::Pes(PesCtx::new(stream_idx)),
        });
        let _ = pcr_pid;
        true
    }

    fn ensure_program(&mut self, sid: u16) -> usize {
        if let Some(idx) = self.programs.iter().position(|p| p.id == sid) {
            return idx;
        }
        self.programs.push(Program {
            id: sid,
            pmt_pid: 0,
            pcr_pid: -1,
            pids: Vec::new(),
            pmt_found: false,
        });
        self.programs.len() - 1
    }

    fn add_pid_to_program(&mut self, prg_idx: usize, pid: u16) {
        if !self.programs[prg_idx].pids.contains(&pid) {
            self.programs[prg_idx].pids.push(pid);
        }
    }

    fn skip_identical(&mut self, pid: u16, h: &SectionHeader, crc: u32) -> bool {
        let Some(filter) = self.pids.get_mut(pid as usize).and_then(Option::as_mut) else {
            return false;
        };
        let FilterKind::Section(sec) = &mut filter.kind else {
            return false;
        };
        if sec.last_ver == i32::from(h.version) && sec.last_crc == crc {
            return true;
        }
        sec.last_ver = i32::from(h.version);
        sec.last_crc = crc;
        false
    }

    /// Port of `write_section_data`: feed payload bytes into a section filter
    /// and return completed (CRC-checked) sections with their callback kind.
    fn write_section_data(&mut self, pid: u16, data: &[u8], is_start: bool) -> Vec<(u16, SectionCb, Vec<u8>)> {
        let mut completed = Vec::new();
        let Some(filter) = self.pids.get_mut(pid as usize).and_then(Option::as_mut) else {
            return completed;
        };
        let FilterKind::Section(sec) = &mut filter.kind else {
            return completed;
        };
        if is_start {
            let n = data.len().min(MAX_SECTION_SIZE);
            sec.buf[..n].copy_from_slice(&data[..n]);
            sec.section_index = n;
            sec.section_h_size = -1;
            sec.end_of_section_reached = false;
        } else {
            if sec.end_of_section_reached {
                return completed;
            }
            let len = (MAX_SECTION_SIZE - sec.section_index).min(data.len());
            sec.buf[sec.section_index..sec.section_index + len].copy_from_slice(&data[..len]);
            sec.section_index += len;
        }
        let mut offset = 0usize;
        while offset < MAX_SECTION_SIZE && sec.buf[offset] != STUFFING_BYTE {
            if sec.section_h_size == -1 && sec.section_index - offset >= 3 {
                let len = ((usize::from(sec.buf[offset + 1]) << 8 | usize::from(sec.buf[offset + 2]))
                    & 0x0fff)
                    + 3;
                if len > MAX_SECTION_SIZE {
                    return completed;
                }
                sec.section_h_size = len as i32;
            }
            let hsize = sec.section_h_size as usize;
            if sec.section_h_size != -1 && sec.section_index >= offset + hsize {
                sec.end_of_section_reached = true;
                let mut crc_valid = 1i32;
                if sec.check_crc {
                    let valid = section_crc_valid(&sec.buf[offset..offset + hsize]);
                    if hsize >= 4 {
                        sec.crc = u32::from_be_bytes([
                            sec.buf[offset + hsize - 4],
                            sec.buf[offset + hsize - 3],
                            sec.buf[offset + hsize - 2],
                            sec.buf[offset + hsize - 1],
                        ]);
                    }
                    if valid {
                        sec.crc_validity = 100;
                    } else if sec.crc_validity > -10 {
                        sec.crc_validity -= 1;
                    } else {
                        crc_valid = 2;
                    }
                    if !valid && crc_valid != 2 {
                        crc_valid = 0;
                    }
                }
                if crc_valid != 0 {
                    completed.push((
                        pid,
                        sec.callback,
                        sec.buf[offset..offset + hsize].to_vec(),
                    ));
                    if crc_valid != 1 {
                        sec.last_ver = -1;
                    }
                }
                offset += hsize;
                sec.section_h_size = -1;
            } else {
                sec.section_h_size = -1;
                sec.end_of_section_reached = false;
                break;
            }
        }
        completed
    }

    // ----- stream type mapping -----

    fn find_stream_type(ctx: &mut AVFormatContext, idx: usize, stream_type: u32, table: &[(u32, i32, i32)]) {
        for &(st, codec_type, codec_id) in table {
            if st == stream_type {
                ctx.streams[idx].codecpar.codec_type = codec_type;
                ctx.streams[idx].codecpar.codec_id = codec_id;
                return;
            }
        }
    }

    /// Port of `mpegts_set_stream_info`.
    fn set_stream_info(&mut self, ctx: &mut AVFormatContext, idx: usize, stream_type: u8, prog_reg_desc: u32) {
        {
            let st = &mut ctx.streams[idx];
            st.time_base = AVRational::new(1, 90000);
            st.codecpar.codec_type = AVMEDIA_TYPE_DATA;
            st.codecpar.codec_id = AV_CODEC_ID_NONE;
            st.codecpar.codec_tag = u32::from(stream_type);
        }
        Self::find_stream_type(ctx, idx, u32::from(stream_type), ISO_TYPES);
        if (prog_reg_desc == REL_WORD || prog_reg_desc == REG_WORD)
            && ctx.streams[idx].codecpar.codec_id == AV_CODEC_ID_NONE
        {
            Self::find_stream_type(ctx, idx, u32::from(stream_type), HDMV_TYPES);
        }
        if ctx.streams[idx].codecpar.codec_id == AV_CODEC_ID_NONE {
            Self::find_stream_type(ctx, idx, u32::from(stream_type), MISC_TYPES);
        }
        if ctx.streams[idx].codecpar.codec_id == AV_CODEC_ID_NONE {
            Self::find_stream_type(ctx, idx, u32::from(stream_type), HLS_SAMPLE_ENC_TYPES);
        }
        if ctx.streams[idx].codecpar.codec_id == AV_CODEC_ID_NONE {
            // Upstream restores the prior codec type/id (fresh AVStream
            // defaults to codec_type VIDEO=0 / codec_id NONE).
            ctx.streams[idx].codecpar.codec_id = AV_CODEC_ID_NONE;
            ctx.streams[idx].codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        }
        if ctx.streams[idx].codecpar.codec_id == AV_CODEC_ID_NONE
            && stream_type == STREAM_TYPE_PRIVATE_DATA
        {
            ctx.streams[idx].codecpar.codec_type = AVMEDIA_TYPE_DATA;
            ctx.streams[idx].codecpar.codec_id = AV_CODEC_ID_BIN_DATA;
        }
        let pid = ctx.streams[idx].id as u16;
        if let Some(Some(filter)) = self.pids.get_mut(pid as usize) {
            if let FilterKind::Pes(pes) = &mut filter.kind {
                pes.stream_type = stream_type;
            }
        }
    }

    // ----- section callbacks -----

    /// Port of `pat_cb`.
    fn pat_cb(&mut self, _ctx: &mut AVFormatContext, section: &[u8]) {
        let Some(h) = parse_section_header(section) else {
            return;
        };
        if h.tid != PAT_TID || !h.current_next {
            return;
        }
        let crc = section_trailing_crc(section);
        if self.skip_identical(PAT_PID, &h, crc) {
            return;
        }
        self.ts_id = u32::from(h.id);
        let end = section.len().saturating_sub(4);
        let mut pos = 8usize;
        while pos + 4 <= end {
            let sid = u16::from_be_bytes([section[pos], section[pos + 1]]);
            let pmt_pid = u16::from_be_bytes([section[pos + 2], section[pos + 3]]) & 0x1fff;
            pos += 4;
            if pmt_pid <= 0x000F || pmt_pid == 0x1FFF {
                continue;
            }
            if sid == 0x0000 {
                continue; // NIT info
            }
            let prg_idx = self.ensure_program(sid);
            self.programs[prg_idx].pmt_pid = pmt_pid;
            let need_pmt_filter = match self.pids.get(pmt_pid as usize).and_then(Option::as_ref) {
                Some(f) => !matches!(
                    &f.kind,
                    FilterKind::Section(s) if s.callback == SectionCb::Pmt
                ),
                None => true,
            };
            if need_pmt_filter {
                self.pids[pmt_pid as usize] = None;
                self.open_section_filter(pmt_pid, SectionCb::Pmt, true);
            }
            self.add_pid_to_program(prg_idx, pmt_pid);
        }
    }

    fn is_pes_stream(stream_type: u8, prog_reg_desc: u32) -> bool {
        match stream_type {
            STREAM_TYPE_PRIVATE_SECTION | STREAM_TYPE_ISO_IEC_14496_SECTION => false,
            STREAM_TYPE_SCTE_DATA_SCTE_35 => !(prog_reg_desc == CUEI_WORD),
            _ => true,
        }
    }

    /// Port of `pmt_cb`.
    fn pmt_cb(&mut self, ctx: &mut AVFormatContext, pid: u16, section: &[u8]) {
        let Some(h) = parse_section_header(section) else {
            return;
        };
        if h.tid != PMT_TID || !h.current_next {
            return;
        }
        let crc = section_trailing_crc(section);
        if self.skip_identical(pid, &h, crc) {
            return;
        }
        let end = section.len().saturating_sub(4);
        let mut pos = 8usize;
        if pos + 2 > end {
            return;
        }
        let pcr_pid = (u16::from_be_bytes([section[pos], section[pos + 1]]) & 0x1fff) as i32;
        pos += 2;
        if pos + 2 > end {
            return;
        }
        let program_info_length =
            (usize::from(section[pos]) << 8 | usize::from(section[pos + 1])) & 0xfff;
        pos += 2;
        if pos + program_info_length > end {
            return;
        }
        let mut prog_reg_desc = 0u32;
        {
            let mut dp = pos;
            let dend = pos + program_info_length;
            while dp + 2 <= dend {
                let tag = section[dp];
                let len = usize::from(section[dp + 1]);
                dp += 2;
                if dp + len > dend {
                    break;
                }
                if tag == REGISTRATION_DESCRIPTOR && len >= 4 {
                    prog_reg_desc =
                        u32::from_le_bytes([section[dp], section[dp + 1], section[dp + 2], section[dp + 3]]);
                }
                dp += len;
            }
        }
        pos += program_info_length;
        if pos >= end {
            return;
        }
        // stop parsing after pmt, we found header
        if !self.in_read_packet {
            self.stop_parse = 2;
        }
        let prg_idx = self.ensure_program(h.id);
        self.programs[prg_idx].pmt_found = true;
        self.programs[prg_idx].pcr_pid = pcr_pid;
        self.programs[prg_idx].pids.clear();
        self.add_pid_to_program(prg_idx, pid);
        if pcr_pid >= 0 {
            self.add_pid_to_program(prg_idx, pcr_pid as u16);
        }

        while pos < end {
            let stream_type = section[pos];
            pos += 1;
            if pos + 2 > end {
                break;
            }
            let es_pid = u16::from_be_bytes([section[pos], section[pos + 1]]) & 0x1fff;
            pos += 2;
            if es_pid == pid {
                break;
            }
            if pos + 2 > end {
                break;
            }
            let es_info_length =
                (usize::from(section[pos]) << 8 | usize::from(section[pos + 1])) & 0xfff;
            pos += 2;
            if pos + es_info_length > end {
                break;
            }
            let desc = &section[pos..pos + es_info_length];

            let existing_pes = matches!(
                self.pids.get(es_pid as usize).and_then(Option::as_ref),
                Some(f) if matches!(f.kind, FilterKind::Pes(_))
            );
            let st_idx: usize;
            if existing_pes {
                let pes_stream_idx = match self.pids[es_pid as usize].as_ref().map(|f| &f.kind) {
                    Some(FilterKind::Pes(p)) => p.stream_index,
                    _ => -1,
                };
                if pes_stream_idx >= 0 {
                    st_idx = pes_stream_idx as usize;
                } else {
                    st_idx = ctx.streams.len();
                    let st = ctx.new_stream();
                    st.id = i32::from(es_pid);
                    st.time_base = AVRational::new(1, 90000);
                    if let Some(Some(filter)) = self.pids.get_mut(es_pid as usize) {
                        if let FilterKind::Pes(pes) = &mut filter.kind {
                            pes.stream_index = st_idx as i32;
                        }
                    }
                    self.set_stream_info(ctx, st_idx, stream_type, prog_reg_desc);
                }
                let need_update = match self.pids.get(es_pid as usize).and_then(Option::as_ref).map(|f| &f.kind) {
                    Some(FilterKind::Pes(p)) => p.stream_type != stream_type,
                    _ => false,
                };
                if need_update {
                    self.set_stream_info(ctx, st_idx, stream_type, prog_reg_desc);
                }
            } else if Self::is_pes_stream(stream_type, prog_reg_desc) {
                st_idx = ctx.streams.len();
                let st = ctx.new_stream();
                st.id = i32::from(es_pid);
                st.time_base = AVRational::new(1, 90000);
                self.pids[es_pid as usize] = Some(PidFilter {
                    pid: es_pid,
                    last_cc: -1,
                    last_pcr: -1,
                    kind: FilterKind::Pes(PesCtx::new(st_idx as i32)),
                });
                self.set_stream_info(ctx, st_idx, stream_type, prog_reg_desc);
                let _ = pcr_pid;
            } else {
                // Non-PES stream (e.g. SCTE-35 section data): reuse by pid or create DATA stream.
                if let Some(found) = ctx
                    .streams
                    .iter()
                    .position(|s| s.id == i32::from(es_pid))
                {
                    st_idx = found;
                } else {
                    st_idx = ctx.streams.len();
                    let st = ctx.new_stream();
                    st.id = i32::from(es_pid);
                    st.time_base = AVRational::new(1, 90000);
                    st.codecpar.codec_type = AVMEDIA_TYPE_DATA;
                    if stream_type == STREAM_TYPE_SCTE_DATA_SCTE_35 && prog_reg_desc == CUEI_WORD {
                        Self::find_stream_type(ctx, st_idx, u32::from(stream_type), SCTE_TYPES);
                        self.open_section_filter(es_pid, SectionCb::Sdt, true);
                    }
                }
            }
            self.add_pid_to_program(prg_idx, es_pid);
            Self::parse_descriptors(ctx, st_idx, stream_type, desc, stream_type == STREAM_TYPE_PRIVATE_DATA);
            pos += es_info_length;
        }

        if pcr_pid >= 0 && self.pids.get(pcr_pid as usize).map_or(false, Option::is_none) {
            self.open_pcr_filter(pcr_pid as u16);
        }
    }

    /// Port of the common cases of `ff_parse_mpeg2_descriptor`.
    fn parse_descriptors(ctx: &mut AVFormatContext, st_idx: usize, stream_type: u8, desc: &[u8], _is_private: bool) {
        let mut pos = 0usize;
        while pos + 2 <= desc.len() {
            let tag = desc[pos];
            let len = usize::from(desc[pos + 1]);
            pos += 2;
            if pos + len > desc.len() {
                return;
            }
            let body = &desc[pos..pos + len];
            pos += len;

            if stream_type == STREAM_TYPE_PRIVATE_DATA
                && (ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_NONE
                    || ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_BIN_DATA)
            {
                Self::find_stream_type(ctx, st_idx, u32::from(tag), DESC_TYPES);
            }

            match tag {
                VIDEO_STREAM_DESCRIPTOR => {
                    if body.first().is_some_and(|b| b & 1 != 0) {
                        ctx.streams[st_idx].disposition |= disposition::STILL_IMAGE;
                    }
                }
                REGISTRATION_DESCRIPTOR => {
                    if body.len() >= 4 {
                        let fourcc = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
                        let st = &mut ctx.streams[st_idx];
                        st.codecpar.codec_tag = fourcc;
                        if st.codecpar.codec_id == AV_CODEC_ID_NONE
                            || st.codecpar.codec_id == AV_CODEC_ID_BIN_DATA
                        {
                            if let Some((ct, cid)) = REGD_TYPE_LOOKUP.iter().find(|(t, _, _)| *t == fourcc).map(|(_, ct, cid)| (*ct, *cid)) {
                                let st = &mut ctx.streams[st_idx];
                                st.codecpar.codec_type = ct;
                                st.codecpar.codec_id = cid;
                            } else if fourcc == BSSD_REG {
                                // S302M: mapped through REGD_types when compressed.
                                let st = &mut ctx.streams[st_idx];
                                st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                                st.codecpar.codec_id = AV_CODEC_ID_S302M;
                            }
                        }
                    }
                }
                ISO_639_LANGUAGE_DESCRIPTOR => {
                    let mut langs: Vec<String> = Vec::new();
                    let mut i = 0usize;
                    while i + 4 <= len {
                        let lang = String::from_utf8_lossy(&body[i..i + 3]).to_string();
                        match body[i + 3] {
                            0x01 => ctx.streams[st_idx].disposition |= disposition::CLEAN_EFFECTS,
                            0x02 => ctx.streams[st_idx].disposition |= disposition::HEARING_IMPAIRED,
                            0x03 => {
                                ctx.streams[st_idx].disposition |= disposition::VISUAL_IMPAIRED;
                                ctx.streams[st_idx].disposition |= disposition::DESCRIPTIONS;
                            }
                            _ => {}
                        }
                        langs.push(lang);
                        i += 4;
                    }
                    if !langs.is_empty() && !langs[0].is_empty() {
                        let joined = langs.join(",");
                        let meta = &mut ctx.streams[st_idx].metadata;
                        if !meta.iter().any(|(k, _)| k == "language") {
                            meta.push(("language".to_string(), joined));
                        }
                    }
                }
                TELETEXT_DESCRIPTOR => {
                    // 5 bytes per language entry; first 3 bytes language.
                    let mut langs: Vec<String> = Vec::new();
                    let mut i = 0usize;
                    while i + 5 <= len {
                        langs.push(String::from_utf8_lossy(&body[i..i + 3]).to_string());
                        i += 5;
                    }
                    if !langs.is_empty() && !langs[0].is_empty() {
                        let joined = langs.join(",");
                        let meta = &mut ctx.streams[st_idx].metadata;
                        if !meta.iter().any(|(k, _)| k == "language") {
                            meta.push(("language".to_string(), joined));
                        }
                    }
                }
                SUBTITLING_DESCRIPTOR => {
                    let lang_count = len / 8;
                    if lang_count > 0 && len % 8 == 0 {
                        let mut langs: Vec<String> = Vec::new();
                        let mut extra = Vec::with_capacity(lang_count * 5);
                        for i in 0..lang_count {
                            let e = &body[i * 8..i * 8 + 8];
                            langs.push(String::from_utf8_lossy(&e[0..3]).to_string());
                            if matches!(e[3], 0x20..=0x25) {
                                ctx.streams[st_idx].disposition |= disposition::HEARING_IMPAIRED;
                            }
                            extra.push(e[3]);
                            extra.extend_from_slice(&e[4..8]);
                        }
                        if ctx.streams[st_idx].codecpar.extradata.is_empty() {
                            ctx.streams[st_idx].codecpar.extradata = extra;
                        }
                        if !langs.is_empty() && !langs[0].is_empty() {
                            let joined = langs.join(",");
                            let meta = &mut ctx.streams[st_idx].metadata;
                            if !meta.iter().any(|(k, _)| k == "language") {
                                meta.push(("language".to_string(), joined));
                            }
                        }
                    }
                }
                AC3_DESCRIPTOR | ENHANCED_AC3_DESCRIPTOR => {
                    if let Some(&first) = body.first() {
                        if first & 0x80 != 0 {
                            if let Some(&comp) = body.get(1) {
                                let service_type = (comp & 0x38) >> 3;
                                if service_type == 0x02 {
                                    ctx.streams[st_idx].disposition |= disposition::DESCRIPTIONS;
                                }
                            }
                        }
                    }
                }
                METADATA_DESCRIPTOR => {
                    if body.len() >= 2 && u16::from_be_bytes([body[0], body[1]]) == 0xFFFF {
                        let rest = &body[4.min(body.len())..];
                        if rest.first() == Some(&0xFF) && rest.len() >= 5 {
                            let fourcc = u32::from_le_bytes([rest[1], rest[2], rest[3], rest[4]]);
                            ctx.streams[st_idx].codecpar.codec_tag = fourcc;
                            if ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_NONE {
                                if let Some((ct, cid)) = METADATA_TYPES.iter().find(|(t, _, _)| *t == fourcc).map(|(_, ct, cid)| (*ct, *cid)) {
                                    ctx.streams[st_idx].codecpar.codec_type = ct;
                                    ctx.streams[st_idx].codecpar.codec_id = cid;
                                }
                            }
                        }
                    }
                }
                DVB_EXTENSION_DESCRIPTOR => {
                    if body.first() == Some(&AC4_DESCRIPTOR_EXT) {
                        ctx.streams[st_idx].codecpar.codec_id = AV_CODEC_ID_AC4;
                        ctx.streams[st_idx].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                    }
                }
                STREAM_IDENTIFIER_DESCRIPTOR => {}
                _ => {}
            }
        }
    }

    // ----- PES assembly -----

    /// Port of `new_pes_packet`: move assembled payload into the pending
    /// packet queue and reset per-PES state.
    fn emit_pes(&mut self, _ctx: &mut AVFormatContext, pes: &mut PesCtx) {
        let size = pes.data_index.min(pes.buffer.len());
        let data = pes.buffer[..size].to_vec();
        let mut flags = pes.flags;
        if pes.pes_packet_length != 0
            && pes.pes_header_size + pes.data_index
                != usize::from(pes.pes_packet_length) + PES_START_SIZE
        {
            flags |= pkt_flag::CORRUPT;
        }
        let stream_index = pes.stream_index;
        let stream_id = pes.stream_id;
        let pts = pes.pts;
        let dts = pes.dts;
        let pos = pes.ts_packet_pos;
        pes.reset_packet_state();
        if stream_index < 0 {
            return;
        }
        let mut pkt = AVPacket::new(&data);
        pkt.stream_index = stream_index;
        pkt.pts = pts;
        pkt.dts = dts;
        pkt.pos = pos;
        pkt.flags = flags;
        pkt.time_base = AVRational::new(1, 90000);
        pkt.side_data
            .push((AV_PKT_DATA_MPEGTS_STREAM_ID, vec![stream_id]));
        self.raw_pending.push_back(pkt);
    }

    /// Port of `mpegts_push_data`.
    fn push_pes_data(&mut self, ctx: &mut AVFormatContext, filter: &mut PidFilter, buf: &[u8], is_start: bool, start_pos: i64) {
        let FilterKind::Pes(pes) = &mut filter.kind else {
            return;
        };
        let mut p = 0usize;
        let mut buf_size = buf.len();
        let pid = filter.pid;

        if is_start {
            if pes.state == PesState::Payload && pes.data_index > 0 {
                self.emit_pes(ctx, pes);
                self.stop_parse = 1;
            } else {
                pes.reset_packet_state();
            }
            pes.state = PesState::Header;
            pes.ts_packet_pos = start_pos;
        }

        while buf_size > 0 {
            match pes.state {
                PesState::Header => {
                    let len = (PES_START_SIZE - pes.data_index).min(buf_size);
                    pes.header[pes.data_index..pes.data_index + len]
                        .copy_from_slice(&buf[p..p + len]);
                    pes.data_index += len;
                    p += len;
                    buf_size -= len;
                    if pes.data_index == PES_START_SIZE {
                        if pes.header[0] == 0x00 && pes.header[1] == 0x00 && pes.header[2] == 0x01 {
                            pes.stream_id = pes.header[3];
                            if pes.stream_id == 0xbe {
                                // padding stream
                                pes.state = PesState::Skip;
                                continue;
                            }
                            if pes.stream_index < 0 {
                                // stream not present in PMT
                                let idx = ctx.streams.len();
                                let st = ctx.new_stream();
                                st.id = i32::from(pid);
                                st.time_base = AVRational::new(1, 90000);
                                pes.stream_index = idx as i32;
                                self.set_stream_info(ctx, idx, 0, 0);
                            }
                            pes.pes_packet_length = (u16::from(pes.header[4]) << 8) | u16::from(pes.header[5]);
                            let sid = pes.stream_id;
                            if !matches!(sid, 0xbc | 0xbf | 0xf0 | 0xf1 | 0xff | 0xf2 | 0xf8) {
                                pes.state = PesState::PesHeader;
                            } else {
                                pes.pes_header_size = 6;
                                pes.state = PesState::Payload;
                                pes.data_index = 0;
                            }
                        } else {
                            pes.state = PesState::Skip;
                            continue;
                        }
                    }
                }
                PesState::PesHeader => {
                    let len = (PES_HEADER_SIZE - pes.data_index).min(buf_size);
                    pes.header[pes.data_index..pes.data_index + len]
                        .copy_from_slice(&buf[p..p + len]);
                    pes.data_index += len;
                    p += len;
                    buf_size -= len;
                    if pes.data_index == PES_HEADER_SIZE {
                        pes.pes_header_size = usize::from(pes.header[8]) + 9;
                        if pes.pes_header_size > MAX_PES_HEADER_SIZE {
                            pes.state = PesState::Skip;
                            buf_size = 0;
                            continue;
                        }
                        pes.state = PesState::PesHeaderFill;
                    }
                }
                PesState::PesHeaderFill => {
                    let len = (pes.pes_header_size - pes.data_index).min(buf_size);
                    pes.header[pes.data_index..pes.data_index + len]
                        .copy_from_slice(&buf[p..p + len]);
                    pes.data_index += len;
                    p += len;
                    buf_size -= len;
                    if pes.data_index == pes.pes_header_size {
                        let flags = pes.header[7];
                        pes.pts = AV_NOPTS_VALUE;
                        pes.dts = AV_NOPTS_VALUE;
                        let mut r = 9usize;
                        if (flags & 0xc0) == 0x80 {
                            let v = parse_pes_pts(&pes.header[r..r + 5]);
                            pes.dts = v;
                            pes.pts = v;
                        } else if (flags & 0xc0) == 0xc0 {
                            pes.pts = parse_pes_pts(&pes.header[r..r + 5]);
                            r += 5;
                            pes.dts = parse_pes_pts(&pes.header[r..r + 5]);
                            r += 5;
                        }
                        pes.extended_stream_id = -1;
                        if flags & 0x01 != 0 {
                            let pes_ext = pes.header[r];
                            r += 1;
                            let mut skip = usize::from((pes_ext >> 4) & 0xb);
                            skip += skip & 0x9;
                            r += skip;
                            if (pes_ext & 0x41) == 0x01 && r + 2 <= pes.pes_header_size {
                                if (pes.header[r] & 0x7f) > 0 && (pes.header[r + 1] & 0x80) == 0 {
                                    pes.extended_stream_id = i32::from(pes.header[r + 1]);
                                }
                            }
                        }
                        pes.state = PesState::Payload;
                        pes.data_index = 0;
                        let _ = pes.stream_type;
                    }
                }
                PesState::Payload => {
                    let mut max_packet_size = self.max_packet_size;
                    if pes.pes_packet_length != 0
                        && i32::from(pes.pes_packet_length) + PES_START_SIZE as i32
                            > pes.pes_header_size as i32
                    {
                        let pes_payload_size = i32::from(pes.pes_packet_length) + PES_START_SIZE as i32
                            - pes.pes_header_size as i32;
                        if pes_payload_size > self.max_packet_size as i32 {
                            pes.pes_packet_length = 0;
                        } else {
                            max_packet_size = pes_payload_size as usize;
                        }
                    }
                    if pes.data_index > 0 && pes.data_index + buf_size > max_packet_size {
                        self.emit_pes(ctx, pes);
                        pes.pes_packet_length = 0;
                        max_packet_size = self.max_packet_size;
                        self.stop_parse = 1;
                    } else if pes.data_index == 0 && buf_size > max_packet_size {
                        buf_size = max_packet_size;
                    }
                    let _ = max_packet_size;
                    let end = pes.data_index + buf_size;
                    if pes.buffer.len() < end {
                        pes.buffer.resize(end, 0);
                    }
                    pes.buffer[pes.data_index..end].copy_from_slice(&buf[p..p + buf_size]);
                    pes.data_index += buf_size;
                    if self.stop_parse == 0
                        && pes.pes_packet_length != 0
                        && pes.pes_header_size + pes.data_index
                            == usize::from(pes.pes_packet_length) + PES_START_SIZE
                    {
                        self.stop_parse = 1;
                        self.emit_pes(ctx, pes);
                        pes.state = PesState::Skip;
                    }
                    buf_size = 0;
                }
                PesState::Skip => {
                    buf_size = 0;
                }
            }
        }
    }

    // ----- packet handling -----

    fn handle_packet(&mut self, ctx: &mut AVFormatContext, packet: &[u8; TS_PACKET_SIZE], start_pos: i64) -> i32 {
        let pid = ((u16::from(packet[1]) & 0x1f) << 8 | u16::from(packet[2])) & 0x1fff;
        let is_start = packet[1] & 0x40 != 0;
        if self.auto_guess && self.pids[pid as usize].is_none() && is_start {
            self.add_pes_stream(ctx, pid, -1);
        }
        if self.pids[pid as usize].is_none() {
            return 0;
        }
        self.current_pid = pid;
        let Some(filter) = self.pids[pid as usize].as_mut() else {
            return 0;
        };
        let afc = (packet[3] >> 4) & 3;
        if afc == 0 {
            return 0;
        }
        let has_adaptation = afc & 2 != 0;
        let has_payload = afc & 1 != 0;
        let is_discontinuity = has_adaptation && packet[4] != 0 && (packet[5] & 0x80) != 0;
        let cc = i32::from(packet[3] & 0x0f);
        let expected_cc = if has_payload {
            (filter.last_cc + 1) & 0x0f
        } else {
            filter.last_cc
        };
        let cc_ok = pid == NULL_PID || is_discontinuity || filter.last_cc < 0 || expected_cc == cc;
        filter.last_cc = cc;
        if !cc_ok || packet[1] & 0x80 != 0 {
            if let FilterKind::Pes(pes) = &mut filter.kind {
                pes.flags |= pkt_flag::CORRUPT;
            }
        }
        let mut p = 4usize;
        if has_adaptation {
            if let Some((pcr_h, pcr_l)) = parse_pcr_packet(packet) {
                filter.last_pcr = pcr_h * SYSTEM_CLOCK_FREQUENCY_DIVISOR + i64::from(pcr_l);
            }
            p += usize::from(packet[4]) + 1;
        }
        if p >= TS_PACKET_SIZE || !has_payload {
            return 0;
        }
        match &filter.kind {
            FilterKind::Pcr => {}
            FilterKind::Section(_) => {
                let mut completed = Vec::new();
                if is_start {
                    let pointer = usize::from(packet[p]);
                    p += 1;
                    if pointer > TS_PACKET_SIZE - p {
                        return 0;
                    }
                    if pointer > 0 && cc_ok {
                        completed.extend(self.write_section_data(pid, &packet[p..p + pointer], false));
                        if self.pids[pid as usize].is_none() {
                            return 0;
                        }
                    }
                    p += pointer;
                    if p < TS_PACKET_SIZE {
                        completed.extend(self.write_section_data(pid, &packet[p..TS_PACKET_SIZE], true));
                    }
                } else if cc_ok {
                    completed.extend(self.write_section_data(pid, &packet[p..TS_PACKET_SIZE], false));
                }
                for (spid, cb, sec) in completed {
                    match cb {
                        SectionCb::Pat => self.pat_cb(ctx, &sec),
                        SectionCb::Pmt => self.pmt_cb(ctx, spid, &sec),
                        SectionCb::Sdt | SectionCb::Eit => {}
                    }
                }
            }
            FilterKind::Pes(_) => {
                let Some(mut filter) = self.pids[pid as usize].take() else {
                    return 0;
                };
                let payload: Vec<u8> = packet[p..TS_PACKET_SIZE].to_vec();
                self.push_pes_data(ctx, &mut filter, &payload, is_start, start_pos);
                self.pids[pid as usize] = Some(filter);
            }
        }
        0
    }

    /// Read one raw TS packet (handling 192/204 raw packet sizes and resync).
    fn read_ts_packet(&mut self, io: &mut dyn rustmpeg_format_core::avio::AvioRead) -> Result<([u8; TS_PACKET_SIZE], i64), i32> {
        loop {
            let start_pos = io.avio_tell();
            if self.raw_packet_size == TS_DVHS_PACKET_SIZE {
                if io.avio_seek(4, 1).is_err() {
                    return Err(AVERROR_EOF);
                }
            }
            let mut pkt = [0u8; TS_PACKET_SIZE];
            let n = read_full(io, &mut pkt)?;
            if n != TS_PACKET_SIZE {
                return Err(AVERROR_EOF);
            }
            let pkt_start = start_pos + if self.raw_packet_size == TS_DVHS_PACKET_SIZE { 4 } else { 0 };
            if pkt[0] != SYNC_BYTE {
                // mpegts_resync
                let cur = io.avio_tell();
                if pkt[0] == 0x80 && pkt[12] == SYNC_BYTE && cur >= TS_PACKET_SIZE as i64 {
                    let _ = io.avio_seek(12 - TS_PACKET_SIZE as i64, 1);
                    continue;
                }
                let back = (self.raw_packet_size as i64).min(cur.max(0));
                if io.avio_seek(-back, 1).is_err() {
                    return Err(AVERROR_EOF);
                }
                let mut found = false;
                for _ in 0..self.resync_size {
                    let mut b = [0u8; 1];
                    let r = io.avio_read(&mut b)?;
                    if r == 0 {
                        return Err(AVERROR_EOF);
                    }
                    if b[0] == SYNC_BYTE {
                        if io.avio_seek(-1, 1).is_err() {
                            return Err(AVERROR_EOF);
                        }
                        found = true;
                        break;
                    }
                }
                if !found {
                    return Err(AVERROR_EOF);
                }
                continue;
            }
            if self.raw_packet_size == TS_FEC_PACKET_SIZE {
                let _ = io.avio_seek((TS_FEC_PACKET_SIZE - TS_PACKET_SIZE) as i64, 1);
            }
            return Ok((pkt, pkt_start));
        }
    }

    /// Port of `handle_packets` (returns 0 on stop_parse, negative error otherwise).
    fn handle_packets(&mut self, ctx: &mut AVFormatContext, io: &mut dyn rustmpeg_format_core::avio::AvioRead, nb_packets: i64) -> i32 {
        if io.avio_tell() != self.last_pos && self.last_pos != 0 {
            // Seek detected: flush per-PID state.
            for f in self.pids.iter_mut().flatten() {
                if let FilterKind::Pes(pes) = &mut f.kind {
                    pes.buffer.clear();
                    pes.data_index = 0;
                    pes.state = PesState::Skip;
                } else if let FilterKind::Section(sec) = &mut f.kind {
                    sec.last_ver = -1;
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
                ret = -11; // AVERROR(EAGAIN)
                break;
            }
            if self.stop_parse > 0 {
                break;
            }
            let (packet, start_pos) = match self.read_ts_packet(io) {
                Ok(v) => v,
                Err(e) => {
                    ret = e;
                    break;
                }
            };
            let r = self.handle_packet(ctx, &packet, start_pos);
            if r != 0 {
                ret = r;
                break;
            }
        }
        self.last_pos = io.avio_tell();
        ret
    }

    // ----- audio elementary frame splitting -----

    fn process_raw_packet(&mut self, ctx: &mut AVFormatContext, raw: AVPacket) {
        let si = raw.stream_index as usize;
        let (codec_id, is_audio, is_video) = match ctx.streams.get(si) {
            Some(st) => (
                st.codecpar.codec_id,
                st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO,
                st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO,
            ),
            None => (0, false, false),
        };
        if is_audio && audio_frames::is_parsed_audio_codec(codec_id) {
            let stream_id = raw
                .side_data
                .iter()
                .find(|(t, _)| *t == AV_PKT_DATA_MPEGTS_STREAM_ID)
                .and_then(|(_, d)| d.first().copied())
                .unwrap_or(0);
            self.split_audio(si, raw, codec_id, stream_id);
        } else {
            let mut raw = raw;
            if is_video && is_keyframe_video(codec_id, raw.data()) {
                raw.flags |= pkt_flag::KEY;
            }
            self.out_queue.push_back(raw);
        }
    }

    fn split_audio(&mut self, si: usize, raw: AVPacket, codec_id: i32, stream_id: u8) {
        if self.audio_split.len() <= si {
            self.audio_split.resize_with(si + 1, AudioSplit::new);
        }
        {
            let st = &mut self.audio_split[si];
            let data = raw.data();
            if !data.is_empty() {
                if st.pending.is_empty() {
                    if raw.pts != AV_NOPTS_VALUE {
                        st.next_pts = raw.pts;
                    }
                    st.next_pos = raw.pos;
                    st.next_flags = raw.flags | pkt_flag::KEY;
                } else if raw.pts != AV_NOPTS_VALUE && st.next_pts == AV_NOPTS_VALUE {
                    st.next_pts = raw.pts;
                }
                st.pending.extend_from_slice(data);
            }
        }
        self.extract_audio_frames(si, codec_id, stream_id);
    }

    fn extract_audio_frames(&mut self, si: usize, codec_id: i32, stream_id: u8) {
        let mut produced: Vec<AVPacket> = Vec::new();
        {
            let st = &mut self.audio_split[si];
            loop {
                if st.pending.is_empty() {
                    break;
                }
                let Some(info) = audio_frames::parse_audio_frame(codec_id, &st.pending) else {
                    if !looks_like_audio_sync(codec_id, &st.pending) {
                        let search_from = 1usize.min(st.pending.len());
                        if let Some(rel) = find_audio_sync(codec_id, &st.pending[search_from..]) {
                            st.pending.drain(..search_from + rel);
                            continue;
                        }
                        // Keep a short tail that might start a sync word.
                        if st.pending.len() > 3 {
                            let drain = st.pending.len() - 3;
                            st.pending.drain(..drain);
                        }
                    }
                    break;
                };
                if st.pending.len() < info.size {
                    break;
                }
                let frame: Vec<u8> = st.pending.drain(..info.size).collect();
                let mut pkt = AVPacket::new(&frame);
                pkt.stream_index = si as i32;
                pkt.pts = st.next_pts;
                pkt.dts = st.next_pts;
                pkt.duration = info.duration_90k;
                pkt.pos = st.next_pos;
                pkt.flags = st.next_flags;
                pkt.time_base = AVRational::new(1, 90000);
                pkt.side_data
                    .push((AV_PKT_DATA_MPEGTS_STREAM_ID, vec![stream_id]));
                if st.next_pts != AV_NOPTS_VALUE {
                    st.next_pts += info.duration_90k;
                }
                st.next_pos = -1;
                produced.push(pkt);
            }
        }
        for p in produced {
            self.out_queue.push_back(p);
        }
    }

    fn flush_one_audio_parser(&mut self) -> Option<AVPacket> {
        for si in 0..self.audio_split.len() {
            let st = &mut self.audio_split[si];
            if !st.pending.is_empty() {
                let data = std::mem::take(&mut st.pending);
                let stream_id = 0u8;
                let mut pkt = AVPacket::new(&data);
                pkt.stream_index = si as i32;
                pkt.pts = st.next_pts;
                pkt.dts = st.next_pts;
                pkt.pos = st.next_pos;
                pkt.flags = st.next_flags;
                pkt.time_base = AVRational::new(1, 90000);
                pkt.side_data
                    .push((AV_PKT_DATA_MPEGTS_STREAM_ID, vec![stream_id]));
                return Some(pkt);
            }
        }
        None
    }

    /// Flush any in-progress PES buffers at EOF (upstream `mpegts_read_packet`
    /// error path: emit `MPEGTS_PAYLOAD` data left in a PES filter).
    fn flush_pes_on_eof(&mut self, ctx: &mut AVFormatContext) {
        for pid in 0..NB_PID_MAX {
            let need = match self.pids[pid].as_ref().map(|f| &f.kind) {
                Some(FilterKind::Pes(pes)) => pes.state == PesState::Payload && pes.data_index > 0,
                _ => false,
            };
            if need {
                if let Some(mut filter) = self.pids[pid].take() {
                    if let FilterKind::Pes(pes) = &mut filter.kind {
                        self.emit_pes(ctx, pes);
                        pes.state = PesState::Skip;
                    }
                    self.pids[pid] = Some(filter);
                }
                break;
            }
        }
    }

    // ----- packet size detection -----

    fn detect_packet_size(&mut self, io: &mut dyn rustmpeg_format_core::avio::AvioRead) -> i32 {
        let mut buf = vec![0u8; PROBE_PACKET_MAX_BUF];
        let mut buf_size = 0usize;
        let mut max_iterations = 16;
        while buf_size < PROBE_PACKET_MAX_BUF && max_iterations > 0 {
            max_iterations -= 1;
            let n = match io.avio_read(&mut buf[buf_size..]) {
                Ok(n) => n,
                Err(_) => return AVERROR_INVALIDDATA,
            };
            if n == 0 {
                break;
            }
            buf_size += n;
            let score = analyze(&buf, 0, buf_size, TS_PACKET_SIZE, false);
            let dvhs_score = analyze(&buf, 0, buf_size, TS_DVHS_PACKET_SIZE, false);
            let fec_score = analyze(&buf, 0, buf_size, TS_FEC_PACKET_SIZE, false);
            let mut margin = mid_pred(score, fec_score, dvhs_score);
            if buf_size < PROBE_PACKET_MAX_BUF {
                margin += PROBE_PACKET_MARGIN;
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

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn rustmpeg_format_core::avio::AvioRead) -> Result<(), i32> {
        ctx.format_name = "mpegts".to_string();
        ctx.format_long_name = "MPEG-TS (MPEG-2 Transport Stream)".to_string();
        let pos = io.avio_tell();
        let detected = self.detect_packet_size(io);
        self.raw_packet_size = if detected > 0 {
            detected as usize
        } else {
            TS_PACKET_SIZE
        };
        let _ = io.avio_seek(pos, 0);
        // First scan: open SDT / PAT / EIT section filters.
        self.open_section_filter(SDT_PID, SectionCb::Sdt, true);
        self.open_section_filter(PAT_PID, SectionCb::Pat, true);
        self.open_section_filter(EIT_PID, SectionCb::Eit, true);
        self.in_read_packet = false;
        let probesize_packets = 5_000_000i64 / self.raw_packet_size as i64;
        let _ = self.handle_packets(ctx, io, probesize_packets);
        self.auto_guess = true;
        let _ = io.avio_seek(pos, 0);
        self.last_pos = io.avio_tell();
        self.stop_parse = 0;
        self.eof = false;
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn rustmpeg_format_core::avio::AvioRead) -> Result<AVPacket, i32> {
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
            let ret = self.handle_packets(ctx, io, 0);
            self.in_read_packet = false;
            if ret < 0 {
                self.eof = true;
                self.flush_pes_on_eof(ctx);
            }
        }
    }
}

// ----- free helpers -----

fn read_full(io: &mut dyn rustmpeg_format_core::avio::AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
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

/// Port of `analyze`: `offset` selects the start within `buf` (upstream
/// passes shifted pointers); `size` bytes starting at `offset` are scanned.
fn analyze(buf: &[u8], offset: usize, size: usize, packet_size: usize, probe: bool) -> i32 {
    let end = (offset + size).min(buf.len());
    if offset >= end || packet_size == 0 {
        return 0;
    }
    let mut stat = [0i32; TS_MAX_PACKET_SIZE];
    let mut stat_all = 0i32;
    let mut best_score = 0i32;
    let mut i = offset;
    while i + 3 < end {
        if buf[i] == SYNC_BYTE {
            let pid = u16::from_be_bytes([buf[i + 1], buf[i + 2]]) & 0x1fff;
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

fn parse_section_header(section: &[u8]) -> Option<SectionHeader> {
    if section.len() < 8 {
        return None;
    }
    let tid = section[0];
    let id = u16::from_be_bytes([section[3], section[4]]);
    let v = section[5];
    let version = (v >> 1) & 0x1f;
    let current_next = v & 0x01 != 0;
    Some(SectionHeader {
        tid,
        id,
        version,
        current_next,
    })
}

fn section_trailing_crc(section: &[u8]) -> u32 {
    if section.len() < 4 {
        return 0;
    }
    let n = section.len();
    u32::from_be_bytes([section[n - 4], section[n - 3], section[n - 2], section[n - 1]])
}

/// `ff_parse_pes_pts`.
#[must_use]
pub fn parse_pes_pts(buf: &[u8]) -> i64 {
    let b0 = i64::from(buf[0]);
    let b1 = i64::from(buf[1]);
    let b2 = i64::from(buf[2]);
    let b3 = i64::from(buf[3]);
    let b4 = i64::from(buf[4]);
    ((b0 & 0x0e) << 29) | (b1 << 22) | ((b2 & 0xfe) << 14) | (b3 << 7) | ((b4 & 0xfe) >> 1)
}

/// `parse_pcr` (mpegts.c): returns (pcr_high 90kHz base, pcr_low 27MHz ext).
#[must_use]
pub fn parse_pcr_packet(packet: &[u8]) -> Option<(i64, i32)> {
    if packet.len() < TS_PACKET_SIZE {
        return None;
    }
    let afc = (packet[3] >> 4) & 3;
    if afc <= 1 {
        return None;
    }
    let p = 4usize;
    let len = usize::from(packet[p]);
    if len == 0 {
        return None;
    }
    let flags = packet[p + 1];
    if flags & 0x10 == 0 {
        return None;
    }
    if len - 1 < 6 {
        return None;
    }
    let q = p + 2;
    let v = u32::from_be_bytes([packet[q], packet[q + 1], packet[q + 2], packet[q + 3]]);
    let pcr_high = (i64::from(v) << 1) | i64::from(packet[q + 4] >> 7);
    let pcr_low = (i32::from(packet[q + 4] & 1) << 8) | i32::from(packet[q + 5]);
    Some((pcr_high, pcr_low))
}

/// Lightweight keyframe detection mirroring what the default video parsers
/// (`mpegvideo_parser`, `h264_parser`, `hevc_parser`) mark as key frames.
fn is_keyframe_video(codec_id: i32, data: &[u8]) -> bool {
    match codec_id {
        AV_CODEC_ID_MPEG1VIDEO | AV_CODEC_ID_MPEG2VIDEO => {
            let mut i = 0usize;
            while i + 5 < data.len() {
                if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 && data[i + 3] == 0x00 {
                    let coding_type = (data[i + 5] >> 3) & 0x07;
                    return coding_type == 1;
                }
                i += 1;
            }
            false
        }
        AV_CODEC_ID_H264 => {
            let mut i = 0usize;
            while i + 3 < data.len() {
                if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                    let nal_type = data[i + 3] & 0x1f;
                    if nal_type == 5 {
                        return true;
                    }
                    if nal_type != 6 && nal_type != 7 && nal_type != 8 && nal_type != 9 {
                        return false;
                    }
                    i += 3;
                } else {
                    i += 1;
                }
            }
            false
        }
        AV_CODEC_ID_HEVC => {
            let mut i = 0usize;
            while i + 4 < data.len() {
                if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                    let nal_type = (data[i + 3] >> 1) & 0x3f;
                    if (16..=23).contains(&nal_type) {
                        return true;
                    }
                    if nal_type > 9 && nal_type < 32 {
                        return false;
                    }
                    i += 3;
                } else {
                    i += 1;
                }
            }
            false
        }
        _ => false,
    }
}

fn looks_like_audio_sync(codec_id: i32, buf: &[u8]) -> bool {
    let Some(&b0) = buf.first() else {
        return false;
    };
    match codec_id {
        AV_CODEC_ID_AC3 | AV_CODEC_ID_EAC3 => b0 == 0x0B && (buf.len() < 2 || buf[1] == 0x77),
        AV_CODEC_ID_AAC => b0 == 0xFF && (buf.len() < 2 || (buf[1] & 0xF6) == 0xF0),
        _ => b0 == 0xFF && (buf.len() < 2 || (buf[1] & 0xE0) == 0xE0),
    }
}

fn find_audio_sync(codec_id: i32, buf: &[u8]) -> Option<usize> {
    (0..buf.len()).find(|&i| looks_like_audio_sync(codec_id, &buf[i..]))
}

// ----- stream type tables (mpegts.c) -----

#[allow(clippy::type_complexity)]
const ISO_TYPES: &[(u32, i32, i32)] = &[
    (0x01, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO),
    (0x02, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO),
    (0x03, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3),
    (0x04, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3),
    (0x0f, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC),
    (0x10, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG4),
    (0x11, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC_LATM),
    (0x1b, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264),
    (0x1c, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC),
    (0x20, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264),
    (0x21, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEG2000),
    (0x24, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC),
    (0x32, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEGXS),
    (0x33, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VVC),
    (0x36, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_LCEVC),
    (0x42, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_CAVS),
    (0xd1, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC),
    (0xd2, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AVS2),
    (0xd4, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AVS3),
    (0xea, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VC1),
];

#[allow(clippy::type_complexity)]
const HDMV_TYPES: &[(u32, i32, i32)] = &[
    (0x80, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY),
    (0x81, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
    (0x82, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (0x83, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_TRUEHD),
    (0x84, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
    (0x85, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (0x86, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (0xa1, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
    (0xa2, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (0x90, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_HDMV_PGS_SUBTITLE),
    (0x92, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_HDMV_TEXT_SUBTITLE),
];

#[allow(clippy::type_complexity)]
const SCTE_TYPES: &[(u32, i32, i32)] = &[(0x86, AVMEDIA_TYPE_DATA, AV_CODEC_ID_SCTE_35)];

#[allow(clippy::type_complexity)]
const MISC_TYPES: &[(u32, i32, i32)] = &[
    (0x81, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
    (0x87, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
    (0x8a, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
];

#[allow(clippy::type_complexity)]
const HLS_SAMPLE_ENC_TYPES: &[(u32, i32, i32)] = &[
    (0xdb, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264),
    (0xcf, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC),
    (0xc1, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
    (0xc2, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
];

const REGD_TYPE_LOOKUP: &[(u32, i32, i32)] = &[
    (DRAC_REG, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC),
    (AC3_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
    (AC4_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC4),
    (BSSD_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_S302M),
    (DTS1_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (DTS2_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (DTS3_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (EAC3_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
    (HEVC_REG, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC),
    (VVC_REG, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VVC),
    (KLVA_REG, AVMEDIA_TYPE_DATA, AV_CODEC_ID_SMPTE_KLV),
    (VANC_REG, AVMEDIA_TYPE_DATA, AV_CODEC_ID_SMPTE_2038),
    (ID3_REG, AVMEDIA_TYPE_DATA, AV_CODEC_ID_TIMED_ID3),
    (VC1_REG, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VC1),
    (OPUS_REG, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_OPUS),
];

const METADATA_TYPES: &[(u32, i32, i32)] = &[
    (KLVA_REG, AVMEDIA_TYPE_DATA, AV_CODEC_ID_SMPTE_KLV),
    (ID3_REG, AVMEDIA_TYPE_DATA, AV_CODEC_ID_TIMED_ID3),
];

const DESC_TYPES: &[(u32, i32, i32)] = &[
    (AC3_DESCRIPTOR as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
    (ENHANCED_AC3_DESCRIPTOR as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
    (DTS_DESCRIPTOR as u32, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    (TELETEXT_DESCRIPTOR as u32, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_DVB_TELETEXT),
    (SUBTITLING_DESCRIPTOR as u32, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_DVB_SUBTITLE),
];

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AVERROR_EOF;

    fn build_pat_packet(program: u16, pmt_pid: u16, cc: u8) -> [u8; 188] {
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
        pkt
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
        // PTS = 0x1_0000_0000 (33-bit rollover boundary) encoded with prefix 0010.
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
        assert_eq!(d.programs[0].pmt_pid, 0x1000);
        assert!(matches!(
            d.pids[0x1000].as_ref().map(|f| &f.kind),
            Some(FilterKind::Section(s)) if s.callback == SectionCb::Pmt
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
    fn empty_stream_eof() {
        let mut d = MpegTsDemuxer::new();
        let mut ctx = AVFormatContext::new("empty.ts");
        let mut io = MemoryIo::from_slice(&[]);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }
}
