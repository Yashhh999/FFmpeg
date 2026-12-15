//! MPEG-TS muxer — port of `libavformat/mpegtsenc.c` (release/9.1).
//!
//! Implements the VBR (`muxrate=1`, upstream default) path:
//! - PAT / PMT / SDT sections with CRC-32/MPEG-2 (`mpegts_write_section1`)
//! - PES packetisation with PTS/DTS, optional omitted video PES length,
//!   random-access indicator on keyframes, PCR insertion on the video
//!   (or first) stream at the computed `pcr_period`, adaptation-field
//!   stuffing of the final TS packet of each PES
//! - continuity counters per PID (starting at 0 like upstream's 15 -> wrap)
//! - audio PES payload accumulation up to `pes_payload_size` / max audio
//!   delay, flushed in `write_trailer`
//! - Annex-B AUD insertion for H.264/HEVC, ADTS wrapping for raw AAC when
//!   extradata is present
//! - optional M2TS mode (4-byte TP_extra_header prefix + 192-byte packets)

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{disposition, OutputFormat, AVFormatContext};
use rustmpeg_util::{
    av_rescale, av_rescale_q, av_rescale_rnd, pkt_flag, AVPacket, AVRational, AvRounding,
    AV_NOPTS_VALUE, AVERROR_INVALIDDATA,
};

use crate::crc::crc32_mpeg2_bytes;
use crate::demux::{
    STREAM_TYPE_ATSC_AUDIO_AC3, STREAM_TYPE_ATSC_AUDIO_EAC3, STREAM_TYPE_AUDIO_AAC,
    STREAM_TYPE_AUDIO_AAC_LATM, STREAM_TYPE_AUDIO_MPEG1, STREAM_TYPE_AUDIO_MPEG2,
    STREAM_TYPE_BLURAY_AUDIO_AC3, STREAM_TYPE_BLURAY_AUDIO_DTS, STREAM_TYPE_BLURAY_AUDIO_DTS_HD,
    STREAM_TYPE_BLURAY_AUDIO_EAC3, STREAM_TYPE_BLURAY_AUDIO_PCM_BLURAY,
    STREAM_TYPE_BLURAY_AUDIO_TRUEHD, STREAM_TYPE_BLURAY_SUBTITLE_PGS,
    STREAM_TYPE_BLURAY_SUBTITLE_TEXT, STREAM_TYPE_METADATA, STREAM_TYPE_PRIVATE_DATA,
    STREAM_TYPE_VIDEO_CAVS, STREAM_TYPE_VIDEO_DIRAC, STREAM_TYPE_VIDEO_H264,
    STREAM_TYPE_VIDEO_HEVC, STREAM_TYPE_VIDEO_LCEVC, STREAM_TYPE_VIDEO_MPEG2,
    STREAM_TYPE_VIDEO_MPEG4, STREAM_TYPE_VIDEO_VC1, STREAM_TYPE_VIDEO_VVC,
    STREAM_TYPE_VIDEO_AVS2, STREAM_TYPE_VIDEO_AVS3, SYNC_BYTE, TS_PACKET_SIZE,
};

const PCR_TIME_BASE: i64 = 27_000_000;
const DEFAULT_PES_HEADER_FREQ: i64 = 16;
const DEFAULT_PES_PAYLOAD_SIZE: i64 = (DEFAULT_PES_HEADER_FREQ - 1) * 184 + 170;
const SECTION_LENGTH: usize = 1020;
const PAT_TID: u8 = 0x00;
const PMT_TID: u8 = 0x02;
const SDT_TID: u8 = 0x42;
const STUFFING_BYTE: u8 = 0xFF;

const DEFAULT_PROVIDER_NAME: &str = "FFmpeg";
const DEFAULT_SERVICE_NAME: &str = "Service";
const PAT_RETRANS_TIME_MS: i64 = 100;
const SDT_RETRANS_TIME_MS: i64 = 500;
const PCR_RETRANS_TIME_MS: i64 = 20;

const M2TS_PMT_PID: u16 = 0x0100;
const M2TS_VIDEO_PID: u16 = 0x1011;
const M2TS_AUDIO_START_PID: u16 = 0x1100;
const M2TS_PGSSUB_START_PID: u16 = 0x1200;
const M2TS_TEXTSUB_PID: u16 = 0x1800;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SecKind {
    Pat,
    Pmt,
    Sdt,
}

struct MpegTsStream {
    pid: u16,
    cc: u8,
    pcr_period: i64,
    last_pcr: i64,
    prev_payload_key: bool,
    payload: Vec<u8>,
    payload_pts: i64,
    payload_dts: i64,
    payload_flags: i32,
    first_timestamp_checked: bool,
    frames_written: u64,
}

impl MpegTsStream {
    fn new(pid: u16) -> Self {
        Self {
            pid,
            cc: 15,
            pcr_period: 0,
            last_pcr: 0,
            prev_payload_key: false,
            payload: Vec::new(),
            payload_pts: AV_NOPTS_VALUE,
            payload_dts: AV_NOPTS_VALUE,
            payload_flags: 0,
            first_timestamp_checked: false,
            frames_written: 0,
        }
    }
}

/// MPEG-TS muxer.
pub struct MpegTsMuxer {
    // options (upstream MpegTSWrite defaults)
    transport_stream_id: u16,
    original_network_id: u16,
    service_id: u16,
    service_type: u8,
    pmt_start_pid: u16,
    start_pid: u16,
    tables_version: u8,
    m2ts_mode: bool,
    mux_rate: i64,
    pes_payload_size: i64,
    omit_video_pes_length: bool,
    max_delay: i64,
    copyts: bool,
    pcr_period_ms: i64,
    max_delay_override: bool,

    // runtime state
    configured: bool,
    streams: Vec<MpegTsStream>,
    pmt_pid: u16,
    pat_cc: u8,
    pmt_cc: u8,
    sdt_cc: u8,
    total_size: u64,
    first_pcr: i64,
    first_dts_checked: bool,
    last_pat_ts: i64,
    last_sdt_ts: i64,
    pat_period: i64,
    sdt_period: i64,
    service_pcr_pid: i32,
    provider_name: Vec<u8>,
    service_name: Vec<u8>,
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
            service_type: 0x01,
            pmt_start_pid: 0x1000,
            start_pid: 0x0100,
            tables_version: 0,
            m2ts_mode: false,
            mux_rate: 1,
            pes_payload_size: DEFAULT_PES_PAYLOAD_SIZE,
            omit_video_pes_length: true,
            max_delay: 700_000,
            copyts: false,
            pcr_period_ms: -1,
            max_delay_override: false,
            configured: false,
            streams: Vec::new(),
            pmt_pid: 0x1000,
            pat_cc: 15,
            pmt_cc: 15,
            sdt_cc: 15,
            total_size: 0,
            first_pcr: 0,
            first_dts_checked: false,
            last_pat_ts: AV_NOPTS_VALUE,
            last_sdt_ts: AV_NOPTS_VALUE,
            pat_period: 0,
            sdt_period: 0,
            service_pcr_pid: 0x1fff,
            provider_name: Vec::new(),
            service_name: Vec::new(),
        }
    }

    /// Set mux delay in microseconds (upstream `AVFormatContext.max_delay`;
    /// ffmpeg CLI default is 700000). 0 disables timestamp shifting.
    pub fn set_max_delay(&mut self, delay_us: i64) {
        self.max_delay = delay_us;
        self.max_delay_override = true;
    }

    /// Enable M2TS mode (192-byte packets with 4-byte TP_extra_header).
    pub fn set_m2ts_mode(&mut self, enable: bool) {
        self.m2ts_mode = enable;
    }

    /// Select whether video PES packets omit their PES_packet_length
    /// (upstream `omit_video_pes_length`, default 1).
    pub fn set_omit_video_pes_length(&mut self, omit: bool) {
        self.omit_video_pes_length = omit;
    }

    /// Select PAT/PMT retransmission interval in microseconds.
    pub fn set_pat_period_us(&mut self, us: i64) {
        self.pat_period = av_rescale(us, PCR_TIME_BASE, 1_000_000);
    }

    fn encode_str8(s: &str) -> Vec<u8> {
        let bytes = s.as_bytes();
        let mut out = Vec::with_capacity(bytes.len() + 1);
        let len = bytes.len().min(255);
        out.push(len as u8);
        out.extend_from_slice(&bytes[..len]);
        out
    }

    fn get_pcr(&self) -> i64 {
        let rate = if self.mux_rate > 0 { self.mux_rate } else { 1 };
        av_rescale(self.total_size as i64 + 11, 8 * PCR_TIME_BASE, rate) + self.first_pcr
    }

    fn emit_packet(&mut self, io: &mut dyn AvioWrite, packet: &[u8; TS_PACKET_SIZE]) {
        if self.m2ts_mode {
            let pcr = self.get_pcr();
            let tp_extra = (pcr % 0x3fff_ffff) as u32;
            let _ = io.avio_write(&tp_extra.to_be_bytes());
        }
        let _ = io.avio_write(packet);
        self.total_size += TS_PACKET_SIZE as u64;
    }

    fn insert_null_packet(&mut self, io: &mut dyn AvioWrite) {
        let mut buf = [STUFFING_BYTE; TS_PACKET_SIZE];
        buf[0] = SYNC_BYTE;
        buf[1] = 0x1F;
        buf[2] = 0xFF;
        buf[3] = 0x10;
        self.emit_packet(io, &buf);
    }

    /// Port of `mpegts_write_section1` + `mpegts_write_section`.
    fn write_section1(&mut self, io: &mut dyn AvioWrite, kind: SecKind, tid: u8, id: u16, version: u8, data: &[u8]) {
        let flags: u16 = if tid == SDT_TID { 0xf000 } else { 0xb000 };
        let tot_len = 3 + 5 + data.len() + 4;
        if tot_len > 1024 {
            return;
        }
        let mut section = Vec::with_capacity(tot_len);
        section.push(tid);
        section.extend_from_slice(&(flags | (data.len() + 5 + 4) as u16).to_be_bytes());
        section.extend_from_slice(&id.to_be_bytes());
        section.push(0xc1 | ((version & 0x1f) << 1));
        section.push(0);
        section.push(0);
        section.extend_from_slice(data);
        let crc = crc32_mpeg2_bytes(&section);
        section.extend_from_slice(&crc);

        let pid = match kind {
            SecKind::Pat => 0x0000,
            SecKind::Sdt => 0x0011,
            SecKind::Pmt => self.pmt_pid,
        };
        let mut cc = match kind {
            SecKind::Pat => self.pat_cc,
            SecKind::Pmt => self.pmt_cc,
            SecKind::Sdt => self.sdt_cc,
        };
        let mut off = 0usize;
        while off < section.len() {
            let first = off == 0;
            let mut pkt = [STUFFING_BYTE; TS_PACKET_SIZE];
            pkt[0] = SYNC_BYTE;
            let mut b1 = (pid >> 8) as u8 & 0x1f;
            if first {
                b1 |= 0x40;
            }
            pkt[1] = b1;
            pkt[2] = pid as u8;
            cc = (cc + 1) & 0x0f;
            pkt[3] = 0x10 | cc;
            let mut q = 4usize;
            if first {
                pkt[q] = 0; // pointer field
                q += 1;
            }
            let len1 = (TS_PACKET_SIZE - q).min(section.len() - off);
            pkt[q..q + len1].copy_from_slice(&section[off..off + len1]);
            self.emit_packet(io, &pkt);
            off += len1;
        }
        match kind {
            SecKind::Pat => self.pat_cc = cc,
            SecKind::Pmt => self.pmt_cc = cc,
            SecKind::Sdt => self.sdt_cc = cc,
        }
    }

    fn write_pat(&mut self, io: &mut dyn AvioWrite) {
        let mut data = Vec::with_capacity(4);
        data.extend_from_slice(&self.service_id.to_be_bytes());
        data.extend_from_slice(&(0xe000 | self.pmt_pid).to_be_bytes());
        self.write_section1(io, SecKind::Pat, PAT_TID, self.transport_stream_id, self.tables_version, &data);
    }

    fn write_sdt(&mut self, io: &mut dyn AvioWrite) {
        let mut data = Vec::with_capacity(32);
        data.extend_from_slice(&self.original_network_id.to_be_bytes());
        data.push(0xff);
        data.extend_from_slice(&self.service_id.to_be_bytes());
        data.push(0xfc); // currently no EIT info
        let desc_list_len_ptr = data.len();
        data.extend_from_slice(&[0, 0]);
        let desc_start = data.len();
        data.push(0x48); // service_descriptor
        let desc_len_ptr = data.len();
        data.push(0);
        data.push(self.service_type);
        data.extend_from_slice(&self.provider_name);
        data.extend_from_slice(&self.service_name);
        data[desc_len_ptr] = (data.len() - desc_len_ptr - 1) as u8;
        let desc_list_len = data.len() - desc_start;
        let val: u16 = (4 << 13) | (0 << 12) | desc_list_len as u16; // running_status = 4 ("running")
        data[desc_list_len_ptr] = (val >> 8) as u8;
        data[desc_list_len_ptr + 1] = val as u8;
        self.write_section1(io, SecKind::Sdt, SDT_TID, self.transport_stream_id, self.tables_version, &data);
    }

    fn put_registration_descriptor(out: &mut Vec<u8>, tag: &[u8; 4]) {
        out.push(0x05);
        out.push(4);
        out.extend_from_slice(tag);
    }

    fn dvb_stream_type(codec_id: i32, sample_rate: i32) -> u8 {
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
            AV_CODEC_ID_AC3 => STREAM_TYPE_ATSC_AUDIO_AC3,
            AV_CODEC_ID_EAC3 => STREAM_TYPE_ATSC_AUDIO_EAC3,
            AV_CODEC_ID_DTS => STREAM_TYPE_BLURAY_AUDIO_DTS,
            AV_CODEC_ID_TRUEHD => STREAM_TYPE_BLURAY_AUDIO_TRUEHD,
            AV_CODEC_ID_TIMED_ID3 => STREAM_TYPE_METADATA,
            _ => STREAM_TYPE_PRIVATE_DATA,
        }
    }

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

    fn language_of(st: &rustmpeg_format_core::AVStream) -> String {
        st.metadata
            .iter()
            .find(|(k, _)| k == "language")
            .map(|(_, v)| v.clone())
            .filter(|v| v.len() >= 3)
            .unwrap_or_else(|| "und".to_string())
    }

    /// Port of `mpegts_write_pmt` (descriptor subset).
    fn write_pmt(&mut self, ctx: &AVFormatContext, io: &mut dyn AvioWrite) {
        let mut data: Vec<u8> = Vec::new();
        data.extend_from_slice(&(0xe000u16 | (self.service_pcr_pid as u16 & 0x1fff)).to_be_bytes());
        let prog_info_len_ptr = data.len();
        data.extend_from_slice(&[0, 0]);
        if self.m2ts_mode {
            Self::put_registration_descriptor(&mut data, b"HDMV");
            data.extend_from_slice(&[0x88, 0x04, 0x0f, 0xff, 0xfc, 0xfc]);
        }
        let val: u16 = 0xf000 | (data.len() - prog_info_len_ptr - 2) as u16;
        data[prog_info_len_ptr] = (val >> 8) as u8;
        data[prog_info_len_ptr + 1] = val as u8;

        for (i, st) in ctx.streams.iter().enumerate() {
            if i >= self.streams.len() {
                break;
            }
            if data.len() > SECTION_LENGTH - 32 {
                break;
            }
            let par = &st.codecpar;
            let codec_id = par.codec_id;
            let codec_type = par.codec_type;
            let stream_type = if self.m2ts_mode {
                Self::m2ts_stream_type(codec_id, par.ch_layout.nb_channels)
            } else {
                Self::dvb_stream_type(codec_id, par.sample_rate)
            };
            data.push(stream_type);
            data.extend_from_slice(&(0xe000 | self.streams[i].pid).to_be_bytes());
            let desc_len_ptr = data.len();
            data.extend_from_slice(&[0, 0]);

            match codec_type {
                AVMEDIA_TYPE_AUDIO => {
                    if codec_id == AV_CODEC_ID_AC3 {
                        Self::put_registration_descriptor(&mut data, b"AC-3");
                    }
                    if codec_id == AV_CODEC_ID_EAC3 {
                        Self::put_registration_descriptor(&mut data, b"EAC3");
                    }
                    if codec_id == AV_CODEC_ID_S302M {
                        Self::put_registration_descriptor(&mut data, b"BSSD");
                    }
                    if codec_id == AV_CODEC_ID_OPUS {
                        Self::put_registration_descriptor(&mut data, b"Opus");
                        data.push(0x7f);
                        data.push(2);
                        data.push(0x80);
                        let ch = par.ch_layout.nb_channels.clamp(1, 2);
                        data.push(ch as u8);
                    }
                    let language = Self::language_of(st);
                    if language != "und"
                        || st.disposition
                            & (disposition::CLEAN_EFFECTS
                                | disposition::HEARING_IMPAIRED
                                | disposition::VISUAL_IMPAIRED)
                            != 0
                    {
                        data.push(0x0a); // ISO 639 language descriptor
                        let len_ptr = data.len();
                        data.push(0);
                        for lang in language.split(',') {
                            if lang.len() != 3 || data.len() > SECTION_LENGTH - 4 {
                                continue;
                            }
                            data.extend_from_slice(lang.as_bytes());
                            if st.disposition & disposition::CLEAN_EFFECTS != 0 {
                                data.push(0x01);
                            } else if st.disposition & disposition::HEARING_IMPAIRED != 0 {
                                data.push(0x02);
                            } else if st.disposition & disposition::VISUAL_IMPAIRED != 0 {
                                data.push(0x03);
                            } else {
                                data.push(0x00);
                            }
                            data[len_ptr] += 4;
                        }
                        if data[len_ptr] == 0 {
                            data.truncate(len_ptr - 1);
                        }
                    }
                }
                AVMEDIA_TYPE_SUBTITLE => {
                    if codec_id == AV_CODEC_ID_DVB_SUBTITLE {
                        let language = Self::language_of(st);
                        data.push(0x59);
                        let len_ptr = data.len();
                        data.push(0);
                        let mut extra_copied = 0usize;
                        for lang in language.split(',') {
                            if lang.len() < 3 || data.len() + 8 > SECTION_LENGTH {
                                break;
                            }
                            data.extend_from_slice(&lang.as_bytes()[..3]);
                            if par.extradata.len().saturating_sub(extra_copied) >= 5 {
                                data.push(par.extradata[extra_copied + 4]);
                                data.extend_from_slice(&par.extradata[extra_copied..extra_copied + 4]);
                                extra_copied += 5;
                            } else {
                                data.push(if st.disposition & disposition::HEARING_IMPAIRED != 0 {
                                    0x20
                                } else {
                                    0x10
                                });
                                if par.extradata.len() == 4 && extra_copied == 0 {
                                    data.extend_from_slice(&par.extradata);
                                    extra_copied += 4;
                                } else {
                                    data.extend_from_slice(&[0x00, 0x01, 0x00, 0x01]);
                                }
                            }
                        }
                        data[len_ptr] = (data.len() - len_ptr - 1) as u8;
                    }
                }
                AVMEDIA_TYPE_VIDEO => {
                    if codec_id == AV_CODEC_ID_DIRAC {
                        Self::put_registration_descriptor(&mut data, b"drac");
                    } else if codec_id == AV_CODEC_ID_VC1 {
                        Self::put_registration_descriptor(&mut data, b"VC-1");
                    } else if codec_id == AV_CODEC_ID_HEVC {
                        Self::put_registration_descriptor(&mut data, b"HEVC");
                    } else if matches!(
                        codec_id,
                        AV_CODEC_ID_CAVS | AV_CODEC_ID_AVS2 | AV_CODEC_ID_AVS3
                    ) {
                        Self::put_registration_descriptor(&mut data, b"AVSV");
                    }
                }
                AVMEDIA_TYPE_DATA => {
                    if codec_id == AV_CODEC_ID_SMPTE_KLV {
                        Self::put_registration_descriptor(&mut data, b"KLVA");
                    } else if codec_id == AV_CODEC_ID_SMPTE_2038 {
                        Self::put_registration_descriptor(&mut data, b"VANC");
                    } else if codec_id == AV_CODEC_ID_TIMED_ID3 {
                        data.extend_from_slice(&[0x26, 13, 0xff, 0xff]);
                        data.extend_from_slice(b"ID3 ");
                        data.push(0xff);
                        data.extend_from_slice(b"ID3 ");
                        data.extend_from_slice(&[0, 0x0f]);
                    }
                }
                _ => {}
            }
            let val: u16 = 0xf000 | (data.len() - desc_len_ptr - 2) as u16;
            data[desc_len_ptr] = (val >> 8) as u8;
            data[desc_len_ptr + 1] = val as u8;
        }
        self.write_section1(io, SecKind::Pmt, PMT_TID, self.service_id, self.tables_version, &data);
    }

    fn retransmit_si_info(&mut self, ctx: &AVFormatContext, io: &mut dyn AvioWrite, pcr: i64, force_pat: bool) {
        if (pcr != AV_NOPTS_VALUE && self.last_sdt_ts == AV_NOPTS_VALUE)
            || (pcr != AV_NOPTS_VALUE && pcr - self.last_sdt_ts >= self.sdt_period)
            || force_pat && false
        {
            if pcr != AV_NOPTS_VALUE {
                self.last_sdt_ts = if self.last_sdt_ts == AV_NOPTS_VALUE {
                    pcr
                } else {
                    pcr.max(self.last_sdt_ts)
                };
            }
            self.write_sdt(io);
        }
        if (pcr != AV_NOPTS_VALUE && self.last_pat_ts == AV_NOPTS_VALUE)
            || (pcr != AV_NOPTS_VALUE && pcr - self.last_pat_ts >= self.pat_period)
            || force_pat
        {
            if pcr != AV_NOPTS_VALUE {
                self.last_pat_ts = if self.last_pat_ts == AV_NOPTS_VALUE {
                    pcr
                } else {
                    pcr.max(self.last_pat_ts)
                };
            }
            self.write_pat(io);
            self.write_pmt(ctx, io);
        }
    }

    fn compute_pcr_period(st: &rustmpeg_format_core::AVStream, pcr_period_ms: i64) -> i64 {
        if pcr_period_ms >= 0 {
            let ms = if pcr_period_ms == -1 {
                PCR_RETRANS_TIME_MS
            } else {
                pcr_period_ms
            };
            return av_rescale(ms, PCR_TIME_BASE, 1000);
        }
        let mut frame_period: i64 = 0;
        if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
            let frame_size = if st.codecpar.frame_size > 0 {
                i64::from(st.codecpar.frame_size)
            } else {
                512
            };
            if st.codecpar.sample_rate > 0 {
                frame_period = av_rescale_rnd(
                    frame_size,
                    PCR_TIME_BASE,
                    i64::from(st.codecpar.sample_rate),
                    AvRounding::Up,
                );
            }
        } else if st.avg_frame_rate.num != 0 && st.avg_frame_rate.den != 0 {
            frame_period = av_rescale_rnd(
                i64::from(st.avg_frame_rate.den),
                PCR_TIME_BASE,
                i64::from(st.avg_frame_rate.num),
                AvRounding::Up,
            );
        }
        if frame_period > 0 && frame_period <= PCR_TIME_BASE / 10 {
            frame_period * (PCR_TIME_BASE / 10 / frame_period)
        } else {
            1
        }
    }

    fn get_pes_stream_id(codec_type: i32, codec_id: i32, stream_id: i32, async_flag: &mut bool) -> i32 {
        *async_flag = false;
        if codec_type == AVMEDIA_TYPE_VIDEO {
            if codec_id == AV_CODEC_ID_DIRAC {
                0xfd
            } else {
                0xe0
            }
        } else if codec_type == AVMEDIA_TYPE_AUDIO
            && matches!(codec_id, AV_CODEC_ID_MP2 | AV_CODEC_ID_MP3 | AV_CODEC_ID_AAC)
        {
            0xc0
        } else if codec_type == AVMEDIA_TYPE_DATA && codec_id == AV_CODEC_ID_TIMED_ID3 {
            0xbd
        } else if codec_type == AVMEDIA_TYPE_DATA {
            if codec_id == AV_CODEC_ID_SMPTE_KLV && stream_id == 0xbd {
                *async_flag = true;
            }
            if stream_id != -1 {
                stream_id
            } else {
                0xfc
            }
        } else {
            0xbd
        }
    }

    fn set_af_flag(pkt: &mut [u8; TS_PACKET_SIZE], flag: u8) {
        if pkt[3] & 0x20 == 0 {
            pkt[3] |= 0x20;
            pkt[4] = 1;
            pkt[5] = 0;
        }
        pkt[5] |= flag;
    }

    fn write_pcr_bits(buf: &mut [u8], pcr: i64) -> usize {
        let pcr_low = pcr % 300;
        let pcr_high = pcr / 300;
        buf[0] = (pcr_high >> 25) as u8;
        buf[1] = (pcr_high >> 17) as u8;
        buf[2] = (pcr_high >> 9) as u8;
        buf[3] = (pcr_high >> 1) as u8;
        buf[4] = ((pcr_high << 7) as u8) | (((pcr_low >> 8) & 1) as u8) | 0x7e;
        buf[5] = pcr_low as u8;
        6
    }

    fn write_pts(q: &mut [u8], fourbits: u8, pts: i64) {
        q[0] = ((fourbits & 0x0f) << 4) | ((((pts >> 30) & 0x07) as u8) << 1) | 1;
        let v2 = ((((pts >> 15) & 0x7fff) as u16) << 1) | 1;
        q[1] = (v2 >> 8) as u8;
        q[2] = v2 as u8;
        let v3 = (((pts & 0x7fff) as u16) << 1) | 1;
        q[3] = (v3 >> 8) as u8;
        q[4] = v3 as u8;
    }

    /// Port of `mpegts_write_pes` for the VBR path.
    #[allow(clippy::too_many_arguments)]
    fn write_pes(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut dyn AvioWrite,
        si: usize,
        payload: &[u8],
        pts_in: i64,
        dts_in: i64,
        key: bool,
        stream_id_in: i32,
    ) -> Result<(), i32> {
        if si >= self.streams.len() || si >= ctx.streams.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let codec_id = ctx.streams[si].codecpar.codec_id;
        let codec_type = ctx.streams[si].codecpar.codec_type;
        let pid = self.streams[si].pid;
        let mut cc = self.streams[si].cc;
        let mut last_pcr = self.streams[si].last_pcr;
        let pcr_period = self.streams[si].pcr_period;
        let delay = av_rescale(self.max_delay, 90000, 1_000_000);
        let mut pts = pts_in;
        let mut dts = dts_in;
        let mut stream_id = stream_id_in;
        let mut force_pat =
            codec_type == AVMEDIA_TYPE_VIDEO && key && !self.streams[si].prev_payload_key;
        let is_dvb_teletext = codec_id == AV_CODEC_ID_DVB_TELETEXT;
        let mut payload_off = 0usize;
        let payload_total = payload.len();
        let mut is_start = true;

        while payload_off < payload_total {
            let pcr: i64 = if self.mux_rate > 1 {
                self.get_pcr()
            } else if dts != AV_NOPTS_VALUE {
                (dts - delay) * 300
            } else {
                AV_NOPTS_VALUE
            };
            self.retransmit_si_info(ctx, io, pcr, force_pat);
            force_pat = false;

            let mut write_pcr = false;
            if self.mux_rate > 1 {
                if pcr_period != 0 && pcr != AV_NOPTS_VALUE && pcr - last_pcr >= pcr_period {
                    last_pcr = (pcr - pcr_period).max(last_pcr + pcr_period);
                    write_pcr = true;
                }
            } else if pcr_period != 0 && pcr != AV_NOPTS_VALUE {
                if pcr - last_pcr >= pcr_period && is_start {
                    last_pcr = (pcr - pcr_period).max(last_pcr + pcr_period);
                    write_pcr = true;
                }
            }

            let mut buf = [STUFFING_BYTE; TS_PACKET_SIZE];
            buf[0] = SYNC_BYTE;
            let mut val = (pid >> 8) as u8 & 0x1f;
            if self.m2ts_mode && codec_id == AV_CODEC_ID_AC3 {
                val |= 0x20;
            }
            if is_start {
                val |= 0x40;
            }
            buf[1] = val;
            buf[2] = pid as u8;
            cc = (cc + 1) & 0x0f;
            buf[3] = 0x10 | cc;
            let mut q = 4usize;
            if key && is_start && pts != AV_NOPTS_VALUE && !is_dvb_teletext {
                if pcr_period != 0 {
                    write_pcr = true;
                }
                Self::set_af_flag(&mut buf, 0x40);
                q = 5 + usize::from(buf[4]);
            }
            if write_pcr {
                Self::set_af_flag(&mut buf, 0x10);
                q = 5 + usize::from(buf[4]);
                let n = Self::write_pcr_bits(&mut buf[q..], pcr);
                buf[4] += n as u8;
                q = 5 + usize::from(buf[4]);
            }
            if is_start {
                let mut async_flag = false;
                stream_id = Self::get_pes_stream_id(codec_type, codec_id, stream_id, &mut async_flag);
                if async_flag {
                    pts = AV_NOPTS_VALUE;
                    dts = AV_NOPTS_VALUE;
                }
                buf[q] = 0x00;
                buf[q + 1] = 0x00;
                buf[q + 2] = 0x01;
                buf[q + 3] = stream_id as u8;
                q += 4;
                let mut header_len = 0usize;
                if !matches!(stream_id, 0xbc | 0xbe | 0xbf | 0xf0 | 0xf1 | 0xff | 0xf2 | 0xf8) {
                    let mut flags = 0u8;
                    if pts != AV_NOPTS_VALUE {
                        header_len += 5;
                        flags |= 0x80;
                    }
                    if dts != AV_NOPTS_VALUE && pts != AV_NOPTS_VALUE && dts != pts {
                        header_len += 5;
                        flags |= 0x40;
                    }
                    let remaining = payload_total - payload_off;
                    let mut len = remaining + header_len + 3;
                    if len > 0xffff {
                        len = 0;
                    }
                    if self.omit_video_pes_length && codec_type == AVMEDIA_TYPE_VIDEO {
                        len = 0;
                    }
                    buf[q] = (len >> 8) as u8;
                    buf[q + 1] = len as u8;
                    q += 2;
                    let mut val = 0x80u8;
                    if codec_type == AVMEDIA_TYPE_SUBTITLE || codec_type == AVMEDIA_TYPE_DATA {
                        val |= 0x04;
                    }
                    buf[q] = val;
                    buf[q + 1] = flags;
                    buf[q + 2] = header_len as u8;
                    q += 3;
                    if pts != AV_NOPTS_VALUE {
                        Self::write_pts(&mut buf[q..], flags >> 6, pts);
                        q += 5;
                    }
                    if dts != AV_NOPTS_VALUE && pts != AV_NOPTS_VALUE && dts != pts {
                        Self::write_pts(&mut buf[q..], 1, dts);
                        q += 5;
                    }
                } else {
                    let remaining = payload_total - payload_off;
                    buf[q] = (remaining >> 8) as u8;
                    buf[q + 1] = remaining as u8;
                    q += 2;
                }
                is_start = false;
            }

            let header_len = q;
            let mut len = TS_PACKET_SIZE - header_len;
            if len > payload_total - payload_off {
                len = payload_total - payload_off;
            }
            let stuffing_len = TS_PACKET_SIZE - header_len - len;
            if stuffing_len > 0 {
                if buf[3] & 0x20 != 0 {
                    let afc_len = usize::from(buf[4]) + 1;
                    let src_start = 4 + afc_len;
                    buf.copy_within(src_start..header_len, src_start + stuffing_len);
                    buf[4] += stuffing_len as u8;
                    for b in &mut buf[src_start..src_start + stuffing_len] {
                        *b = STUFFING_BYTE;
                    }
                } else {
                    buf.copy_within(4..header_len, 4 + stuffing_len);
                    buf[3] |= 0x20;
                    buf[4] = (stuffing_len - 1) as u8;
                    if stuffing_len >= 2 {
                        buf[5] = 0x00;
                        for b in &mut buf[6..4 + stuffing_len] {
                            *b = STUFFING_BYTE;
                        }
                    }
                }
            }
            buf[TS_PACKET_SIZE - len..].copy_from_slice(&payload[payload_off..payload_off + len]);
            self.emit_packet(io, &buf);
            payload_off += len;
        }
        self.streams[si].cc = cc;
        self.streams[si].last_pcr = last_pcr;
        self.streams[si].prev_payload_key = key;
        Ok(())
    }

    fn write_packet_internal(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        let si = pkt.stream_index as usize;
        if si >= ctx.streams.len() || si >= self.streams.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let codec_id = ctx.streams[si].codecpar.codec_id;
        let codec_type = ctx.streams[si].codecpar.codec_type;
        let mut pts = pkt.pts;
        let mut dts = pkt.dts;
        if pkt.time_base.num != 0
            && pkt.time_base.den != 0
            && (pkt.time_base.num != 1 || pkt.time_base.den != 90000)
        {
            if pts != AV_NOPTS_VALUE {
                pts = av_rescale_q(pts, pkt.time_base, AVRational::new(1, 90000));
            }
            if dts != AV_NOPTS_VALUE {
                dts = av_rescale_q(dts, pkt.time_base, AVRational::new(1, 90000));
            }
        }
        let delay = av_rescale(self.max_delay, 90000, 1_000_000) * 2;
        let max_audio_delay = av_rescale(self.max_delay, 90000, 1_000_000) / 2;
        let stream_id: i32 = pkt
            .side_data
            .iter()
            .find(|(t, _)| *t == crate::demux::AV_PKT_DATA_MPEGTS_STREAM_ID)
            .and_then(|(_, d)| d.first().copied())
            .map(i32::from)
            .unwrap_or(-1);

        if !self.first_dts_checked && dts != AV_NOPTS_VALUE {
            self.first_pcr += dts * 300;
            self.first_dts_checked = true;
        }
        if !self.copyts {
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

        let mut buf: Vec<u8> = pkt.data().to_vec();
        let key = pkt.flags & pkt_flag::KEY != 0;
        match codec_id {
            AV_CODEC_ID_H264 => {
                if buf.len() < 5
                    || (u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) != 1
                        && u32::from_be_bytes([0, buf[0], buf[1], buf[2]]) != 1)
                {
                    if self.streams[si].frames_written == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                let has_aud = find_h264_nal(&buf, 9);
                if !has_aud {
                    let mut prefixed = vec![0x00, 0x00, 0x00, 0x01, 0x09, 0xf0];
                    if key && !ctx.streams[si].codecpar.extradata.is_empty() {
                        prefixed.extend_from_slice(&ctx.streams[si].codecpar.extradata);
                    }
                    prefixed.extend_from_slice(&buf);
                    buf = prefixed;
                }
            }
            AV_CODEC_ID_HEVC => {
                if buf.len() < 5
                    || (u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) != 1
                        && u32::from_be_bytes([0, buf[0], buf[1], buf[2]]) != 1)
                {
                    if self.streams[si].frames_written == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                let has_aud = find_hevc_nal(&buf, 35);
                if !has_aud {
                    let mut prefixed = vec![0x00, 0x00, 0x00, 0x01, 0x46, 0x01, 0x50];
                    if key && !ctx.streams[si].codecpar.extradata.is_empty() {
                        prefixed.extend_from_slice(&ctx.streams[si].codecpar.extradata);
                    }
                    prefixed.extend_from_slice(&buf);
                    buf = prefixed;
                }
            }
            AV_CODEC_ID_AAC => {
                if buf.len() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if (u16::from_be_bytes([buf[0], buf[1]]) & 0xfff0) != 0xfff0 {
                    if let Some(adts) = wrap_adts(&ctx.streams[si].codecpar.extradata, &buf) {
                        buf = adts;
                    } else {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
            _ => {}
        }

        let payload_len = self.streams[si].payload.len();
        if payload_len > 0
            && (payload_len + buf.len() > self.pes_payload_size as usize
                || (dts != AV_NOPTS_VALUE
                    && self.streams[si].payload_dts != AV_NOPTS_VALUE
                    && dts - self.streams[si].payload_dts >= max_audio_delay))
        {
            let mut payload = std::mem::take(&mut self.streams[si].payload);
            let ppts = self.streams[si].payload_pts;
            let pdts = self.streams[si].payload_dts;
            let pflags = self.streams[si].payload_flags;
            let r = self.write_pes(
                ctx,
                io,
                si,
                &payload,
                ppts,
                pdts,
                pflags & pkt_flag::KEY != 0,
                stream_id,
            );
            payload.clear();
            self.streams[si].payload = payload;
            r?;
        }

        if codec_type != AVMEDIA_TYPE_AUDIO || buf.len() > self.pes_payload_size as usize {
            let r = self.write_pes(ctx, io, si, &buf, pts, dts, key, stream_id);
            self.streams[si].frames_written += 1;
            return r;
        }

        if self.streams[si].payload.is_empty() {
            self.streams[si].payload_pts = pts;
            self.streams[si].payload_dts = dts;
            self.streams[si].payload_flags = pkt.flags;
        }
        self.streams[si].payload.extend_from_slice(&buf);
        self.streams[si].frames_written += 1;
        Ok(())
    }
}

impl OutputFormat for MpegTsMuxer {
    fn name(&self) -> &'static str {
        "mpegts"
    }

    fn long_name(&self) -> &'static str {
        "MPEG-TS (MPEG-2 Transport Stream)"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> Result<(), i32> {
        if !self.max_delay_override && self.max_delay == 700_000 {
            self.max_delay = 700_000;
        }
        if self.m2ts_mode {
            self.pmt_start_pid = M2TS_PMT_PID;
        }
        self.pmt_pid = self.pmt_start_pid;
        self.pes_payload_size = (self.pes_payload_size + 14 + 183) / 184 * 184 - 14;
        self.pat_cc = 15;
        self.sdt_cc = 15;
        self.pmt_cc = 15;
        self.total_size = 0;
        self.first_dts_checked = false;
        self.last_pat_ts = AV_NOPTS_VALUE;
        self.last_sdt_ts = AV_NOPTS_VALUE;
        self.pat_period = if self.pat_period > 0 {
            self.pat_period
        } else {
            av_rescale(PAT_RETRANS_TIME_MS * 1000, PCR_TIME_BASE, 1_000_000)
        };
        self.sdt_period = av_rescale(SDT_RETRANS_TIME_MS * 1000, PCR_TIME_BASE, 1_000_000);
        self.provider_name = Self::encode_str8(DEFAULT_PROVIDER_NAME);
        self.service_name = Self::encode_str8(&format!("{DEFAULT_SERVICE_NAME}01"));
        self.first_pcr = if self.copyts {
            0
        } else {
            av_rescale(self.max_delay, PCR_TIME_BASE, 1_000_000)
        };
        self.streams.clear();
        let mut m2ts_video_pid = M2TS_VIDEO_PID;
        let mut m2ts_audio_pid = M2TS_AUDIO_START_PID;
        let mut m2ts_pgs_pid = M2TS_PGSSUB_START_PID;
        let mut m2ts_text_pid = M2TS_TEXTSUB_PID;
        for (i, st) in ctx.streams.iter_mut().enumerate() {
            st.time_base = AVRational::new(1, 90000);
            let pid = if st.id < 16 {
                if self.m2ts_mode {
                    let pid = match st.codecpar.codec_type {
                        AVMEDIA_TYPE_VIDEO => {
                            let p = m2ts_video_pid;
                            m2ts_video_pid = m2ts_video_pid.wrapping_add(1);
                            p
                        }
                        AVMEDIA_TYPE_AUDIO => {
                            let p = m2ts_audio_pid;
                            m2ts_audio_pid = m2ts_audio_pid.wrapping_add(1);
                            p
                        }
                        AVMEDIA_TYPE_SUBTITLE => match st.codecpar.codec_id {
                            AV_CODEC_ID_HDMV_PGS_SUBTITLE => {
                                let p = m2ts_pgs_pid;
                                m2ts_pgs_pid = m2ts_pgs_pid.wrapping_add(1);
                                p
                            }
                            _ => {
                                let p = m2ts_text_pid;
                                m2ts_text_pid = m2ts_text_pid.wrapping_add(1);
                                p
                            }
                        },
                        _ => 0,
                    };
                    if pid < 16 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    pid
                } else {
                    self.start_pid + i as u16
                }
            } else {
                st.id as u16
            };
            if pid >= 0x1fff || pid == self.pmt_pid {
                return Err(AVERROR_INVALIDDATA);
            }
            self.streams.push(MpegTsStream::new(pid));
        }
        // select_pcr_streams: prefer the first video stream, else stream 0.
        if let Some(idx) = (!ctx.streams.is_empty()).then(|| {
            ctx.streams
                .iter()
                .position(|s| s.codecpar.codec_type == AVMEDIA_TYPE_VIDEO)
                .unwrap_or(0)
        }) {
            self.service_pcr_pid = i32::from(self.streams[idx].pid);
            let period = Self::compute_pcr_period(&ctx.streams[idx], self.pcr_period_ms);
            self.streams[idx].pcr_period = period;
            self.streams[idx].last_pcr = self.first_pcr - period;
        }
        self.configured = true;
        Ok(())
    }

    fn write_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        self.write_packet_internal(ctx, io, pkt)
    }

    fn write_trailer(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        for si in 0..self.streams.len().min(ctx.streams.len()) {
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
                    ppts,
                    pdts,
                    pflags & pkt_flag::KEY != 0,
                    -1,
                )?;
            }
        }
        if self.m2ts_mode {
            let mut packets = ((io.avio_tell() / 192) % 32) as i64;
            while packets < 32 {
                self.insert_null_packet(io);
                packets += 1;
            }
        }
        Ok(())
    }
}

// ----- helpers -----

/// Search Annex-B H.264 bytestream for a NAL unit of `nal_type` (7-bit type,
/// masked with 0x1f like upstream `H264_NAL_TYPE`).
fn find_h264_nal(buf: &[u8], want: u8) -> bool {
    let mut i = 0usize;
    while i + 3 < buf.len() {
        if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
            let nal_type = buf[i + 3] & 0x1f;
            if nal_type == want {
                return true;
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    false
}

/// Search Annex-B H.265 bytestream for NAL type ((byte >> 1) & 0x3f).
fn find_hevc_nal(buf: &[u8], want: u8) -> bool {
    let mut i = 0usize;
    while i + 4 < buf.len() {
        if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
            let nal_type = (buf[i + 3] >> 1) & 0x3f;
            if nal_type == want {
                return true;
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    false
}

/// Wrap a raw AAC access unit into a 7-byte-header ADTS frame using the
/// AudioSpecificConfig in `extradata` (upstream uses the `adts` muxer).
fn wrap_adts(extradata: &[u8], raw: &[u8]) -> Option<Vec<u8>> {
    if extradata.len() < 2 {
        return None;
    }
    let b0 = u32::from(extradata[0]);
    let b1 = u32::from(extradata[1]);
    let b2 = u32::from(extradata.get(2).copied().unwrap_or(0));
    let bits = (b0 << 16) | (b1 << 8) | b2;
    let object_type = (bits >> 19) & 0x1f;
    let sr_idx = ((bits >> 15) & 0x0f) as u8;
    let ch = ((bits >> 11) & 0x0f) as u8;
    if sr_idx >= 13 || ch == 0 {
        return None;
    }
    // ADTS profile = object_type - 1 (LC=2 -> profile 1).
    let profile: u8 = if (1..=4).contains(&object_type) {
        (object_type - 1) as u8
    } else {
        1
    };
    let frame_len = raw.len() + 7;
    if frame_len > 0x1fff {
        return None;
    }
    let mut out = Vec::with_capacity(frame_len);
    out.push(0xFF);
    out.push(0xF1); // MPEG-4, layer 0, protection absent
    out.push(((profile & 0x03) << 6) | ((sr_idx & 0x0f) << 2) | ((ch >> 2) & 0x01));
    out.push(((ch & 0x03) << 6) | (((frame_len >> 11) & 0x03) as u8));
    out.push(((frame_len >> 3) & 0xff) as u8);
    out.push((((frame_len & 0x07) << 5) | 0x1f) as u8);
    out.push(0xFC);
    out.extend_from_slice(raw);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::InputFormat;
    use crate::demux::MpegTsDemuxer;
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
        // Every packet must start with sync byte 0x47.
        for (i, chunk) in bytes.chunks(188).enumerate() {
            assert_eq!(chunk[0], 0x47, "packet {i} sync");
        }
        // First packet is SDT (pid 0x11), then PAT (pid 0), then PMT (pid 0x1000).
        let pid_of = |o: usize| ((u16::from(bytes[o + 1]) & 0x1f) << 8) | u16::from(bytes[o + 2]);
        assert_eq!(pid_of(0), 0x11);
        assert_eq!(pid_of(188), 0x00);
        assert_eq!(pid_of(376), 0x1000);

        // Demux what we muxed: should recover both streams and all packets.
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
        MpegTsMuxer::write_pts(&mut b, 3, pts);
        assert_eq!(crate::demux::parse_pes_pts(&b), pts);
    }

    #[test]
    fn wrap_adts_from_asc() {
        // ASC: AAC-LC (2), 48kHz (3), stereo (2): 00010 0011 0010 -> 0x11 0x90.
        let asc = [0x11, 0x90];
        let raw = [0x21u8; 100];
        let adts = wrap_adts(&asc, &raw).unwrap();
        assert_eq!(adts.len(), 107);
        assert_eq!(adts[0], 0xFF);
        assert_eq!(adts[1], 0xF1);
        let frame_len = ((usize::from(adts[3] & 3)) << 11) | (usize::from(adts[4]) << 3) | usize::from(adts[5] >> 5);
        assert_eq!(frame_len, 107);
        let info = crate::audio_frames::parse_audio_frame(AV_CODEC_ID_AAC, &adts).unwrap();
        assert_eq!(info.size, 107);
        assert_eq!(info.samples, 1024);
    }
}
