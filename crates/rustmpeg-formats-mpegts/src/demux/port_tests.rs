//! Literal-port unit tests with synthetic TS data: stream type matrix,
//! descriptor matrix, continuity/discontinuity, FEC/DVHS packet framing,
//! PES assembly edge cases and PAT/PMT section handling.

use super::*;
use rustmpeg_codec_core::codec_par::field_order;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{disposition, AVFormatContext, InputFormat};
use rustmpeg_util::{pkt_flag, AVRational, AVERROR_EOF};

// ---------------------------------------------------------------------------
// Synthetic TS builders
// ---------------------------------------------------------------------------

fn crc_section(mut sec: Vec<u8>) -> Vec<u8> {
    let crc = crate::crc::crc32_mpeg2_bytes(&sec);
    sec.extend_from_slice(&crc);
    sec
}

fn finish_section(mut sec: Vec<u8>) -> Vec<u8> {
    // section_length counts the bytes after the length field, including CRC.
    let body_len = sec.len() - 3 + 4;
    sec[1] = 0xB0 | (((body_len >> 8) as u8) & 0x0f);
    sec[2] = body_len as u8;
    crc_section(sec)
}

fn pat_section(tsid: u16, programs: &[(u16, u16)]) -> Vec<u8> {
    let mut sec = vec![PAT_TID, 0, 0, (tsid >> 8) as u8, tsid as u8, 0xC1, 0, 0];
    for (sid, pmt) in programs {
        sec.extend_from_slice(&sid.to_be_bytes());
        sec.extend_from_slice(&(0xE000 | pmt).to_be_bytes());
    }
    finish_section(sec)
}

fn pmt_section(
    program: u16,
    pcr_pid: u16,
    program_desc: &[u8],
    streams: &[(u8, u16, Vec<u8>)],
) -> Vec<u8> {
    let mut sec = vec![PMT_TID, 0, 0, (program >> 8) as u8, program as u8, 0xC1, 0, 0];
    sec.extend_from_slice(&(0xE000 | pcr_pid).to_be_bytes());
    sec.extend_from_slice(&(0xF000 | program_desc.len() as u16).to_be_bytes());
    sec.extend_from_slice(program_desc);
    for (stype, pid, desc) in streams {
        sec.push(*stype);
        sec.extend_from_slice(&(0xE000 | pid).to_be_bytes());
        sec.extend_from_slice(&(0xF000 | desc.len() as u16).to_be_bytes());
        sec.extend_from_slice(desc);
    }
    finish_section(sec)
}

fn sdt_section(tsid: u16, onid: u16, services: &[(u16, &str, &str)]) -> Vec<u8> {
    let mut sec = vec![SDT_TID, 0, 0, (tsid >> 8) as u8, tsid as u8, 0xC1, 0, 0];
    sec.extend_from_slice(&onid.to_be_bytes());
    sec.push(0xFF);
    for (sid, provider, name) in services {
        let mut body = vec![0x01u8]; // service_type digital TV
        body.push(provider.len() as u8);
        body.extend_from_slice(provider.as_bytes());
        body.push(name.len() as u8);
        body.extend_from_slice(name.as_bytes());
        let mut desc = vec![SERVICE_DESCRIPTOR, body.len() as u8];
        desc.extend_from_slice(&body);
        sec.extend_from_slice(&sid.to_be_bytes());
        sec.push(0xFC); // EIT schedule flags
        sec.extend_from_slice(&(0xF000 | desc.len() as u16).to_be_bytes());
        sec.extend_from_slice(&desc);
    }
    finish_section(sec)
}

fn write_pts(buf: &mut Vec<u8>, prefix: u8, ts: i64) {
    buf.push((prefix << 4) | (((ts >> 30) & 7) as u8) << 1 | 1);
    buf.push(((ts >> 22) & 0xff) as u8);
    buf.push((((ts >> 15) & 0x7f) as u8) << 1 | 1);
    buf.push(((ts >> 7) & 0xff) as u8);
    buf.push((((ts & 0x7f) as u8) << 1) | 1);
}

fn pes_bytes(stream_id: u8, pts: Option<i64>, dts: Option<i64>, payload: &[u8]) -> Vec<u8> {
    let mut opt = Vec::new();
    let mut flags = 0u8;
    if let Some(p) = pts {
        if let Some(d) = dts {
            flags = 0xC0;
            write_pts(&mut opt, 0x3, p);
            write_pts(&mut opt, 0x1, d);
        } else {
            flags = 0x80;
            write_pts(&mut opt, 0x2, p);
        }
    }
    let pes_len = if stream_id == 0xbe || stream_id == 0xbf {
        0
    } else {
        3 + opt.len() + payload.len()
    };
    let mut out = vec![
        0,
        0,
        1,
        stream_id,
        (pes_len >> 8) as u8,
        pes_len as u8,
        0x80,
        flags,
        opt.len() as u8,
    ];
    out.extend_from_slice(&opt);
    out.extend_from_slice(payload);
    out
}

#[derive(Default)]
struct TsBuilder {
    packets: Vec<Vec<u8>>,
    cc: std::collections::HashMap<u16, u8>,
}

impl TsBuilder {
    fn next_cc(&mut self, pid: u16) -> u8 {
        let e = self.cc.entry(pid).or_insert(0);
        let v = *e;
        *e = (v + 1) & 0x0f;
        v
    }

    fn packet(&mut self, pid: u16, pusi: bool, payload: &[u8]) -> usize {
        let cc = self.next_cc(pid);
        let mut pkt = vec![0xFFu8; 188];
        pkt[0] = SYNC_BYTE;
        pkt[1] = (u8::from(pusi) << 6) | ((pid >> 8) as u8 & 0x1f);
        pkt[2] = pid as u8;
        pkt[3] = 0x10 | cc;
        let n = payload.len().min(184);
        pkt[4..4 + n].copy_from_slice(&payload[..n]);
        self.packets.push(pkt);
        self.packets.len() - 1
    }

    fn packet_af_payload(
        &mut self,
        pid: u16,
        pusi: bool,
        cc_override: Option<u8>,
        af_flags: u8,
        payload: &[u8],
    ) -> usize {
        let take = payload.len().min(182);
        let cc = match cc_override {
            Some(c) => {
                self.cc.insert(pid, (c + 1) & 0x0f);
                c
            }
            None => self.next_cc(pid),
        };
        let mut pkt = vec![0xFFu8; 188];
        pkt[0] = SYNC_BYTE;
        pkt[1] = (u8::from(pusi) << 6) | ((pid >> 8) as u8 & 0x1f);
        pkt[2] = pid as u8;
        pkt[3] = 0x30 | cc;
        let af_len = 183 - take;
        pkt[4] = af_len as u8;
        if af_len > 0 {
            pkt[5] = af_flags;
        }
        let start = 5 + af_len;
        pkt[start..start + take].copy_from_slice(&payload[..take]);
        self.packets.push(pkt);
        self.packets.len() - 1
    }

    /// Adaptation-field-only packet carrying a PCR (no payload, CC unchanged).
    fn pcr_only(&mut self, pid: u16, pcr_base: i64) -> usize {
        let next = self.cc.get(&pid).copied().unwrap_or(0);
        let cc = next.wrapping_sub(1) & 0x0f;
        let mut pkt = vec![0xFFu8; 188];
        pkt[0] = SYNC_BYTE;
        pkt[1] = ((pid >> 8) as u8) & 0x1f;
        pkt[2] = pid as u8;
        pkt[3] = 0x20 | cc;
        pkt[4] = 183; // adaptation_field_length
        pkt[5] = 0x10; // PCR flag
        let v = (pcr_base >> 1) as u32;
        pkt[6..10].copy_from_slice(&v.to_be_bytes());
        pkt[10] = (((pcr_base & 1) as u8) << 7) | 0x7E;
        pkt[11] = 0;
        self.packets.push(pkt);
        self.packets.len() - 1
    }

    fn section(&mut self, pid: u16, section: &[u8]) {
        let mut off = 0usize;
        let mut first = true;
        while off < section.len() {
            let cap = if first { 183 } else { 184 };
            let take = (section.len() - off).min(cap);
            let mut payload = Vec::with_capacity(take + 1);
            if first {
                payload.push(0); // pointer field
            }
            payload.extend_from_slice(&section[off..off + take]);
            self.packet(pid, first, &payload);
            first = false;
            off += take;
        }
    }

    fn pes(&mut self, pid: u16, pes: &[u8]) {
        let mut off = 0usize;
        let mut first = true;
        while off < pes.len() {
            let take = (pes.len() - off).min(184);
            let last = off + take == pes.len();
            if last && take < 184 {
                // Real muxers stuff the last TS packet of a PES with an
                // adaptation field, so the payload length is exact.
                let cc = self.next_cc(pid);
                let af_len = 183 - take;
                let mut pkt = vec![0xFFu8; 188];
                pkt[0] = SYNC_BYTE;
                pkt[1] = (u8::from(first) << 6) | ((pid >> 8) as u8 & 0x1f);
                pkt[2] = pid as u8;
                pkt[3] = 0x30 | cc;
                pkt[4] = af_len as u8;
                if af_len > 0 {
                    pkt[5] = 0x00; // no flags
                    for b in &mut pkt[6..5 + af_len] {
                        *b = 0xFF;
                    }
                }
                let start = 5 + af_len;
                pkt[start..start + take].copy_from_slice(&pes[off..off + take]);
                self.packets.push(pkt);
            } else {
                self.packet(pid, first, &pes[off..off + take]);
            }
            first = false;
            off += take;
        }
    }

    fn bytes(&self) -> Vec<u8> {
        self.packets.iter().flatten().copied().collect()
    }

    /// Wrap every TS packet into `n` bytes (192 = 4-byte TP_extra_header,
    /// 204 = 16-byte FEC trailer).
    fn bytes_with_packet_size(&self, size: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for p in &self.packets {
            match size {
                192 => {
                    out.extend_from_slice(&[0u8; 4]);
                    out.extend_from_slice(p);
                }
                204 => {
                    out.extend_from_slice(p);
                    out.extend_from_slice(&[0u8; 16]);
                }
                _ => out.extend_from_slice(p),
            }
        }
        out
    }
}

/// Build a complete TS: SDT, PAT, PMT and optional extra packets.
fn build_ts(
    tsid: u16,
    program: u16,
    pmt_pid: u16,
    program_desc: &[u8],
    streams: &[(u8, u16, Vec<u8>)],
    extra: impl FnOnce(&mut TsBuilder),
) -> Vec<u8> {
    let mut b = TsBuilder::default();
    b.section(SDT_PID, &sdt_section(tsid, 1, &[(program, "Provider", "Service")]));
    b.section(PAT_PID, &pat_section(tsid, &[(program, pmt_pid)]));
    b.section(
        pmt_pid,
        &pmt_section(program, streams.first().map_or(0x1FFF, |s| s.1), program_desc, streams),
    );
    extra(&mut b);
    b.bytes()
}

fn demux_streams(data: &[u8]) -> (AVFormatContext, MpegTsDemuxer) {
    let mut d = MpegTsDemuxer::new();
    let mut ctx = AVFormatContext::new("test.ts");
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io).expect("read_header");
    (ctx, d)
}

fn demux_packets(data: &[u8]) -> (AVFormatContext, MpegTsDemuxer, Vec<AVPacket>) {
    let mut d = MpegTsDemuxer::new();
    let mut ctx = AVFormatContext::new("test.ts");
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io).expect("read_header");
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
    (ctx, d, pkts)
}

fn reg_desc(fourcc: &[u8; 4]) -> Vec<u8> {
    vec![
        REGISTRATION_DESCRIPTOR,
        4,
        fourcc[0],
        fourcc[1],
        fourcc[2],
        fourcc[3],
    ]
}

fn eit_section(service: u16, tsid: u16, onid: u16) -> Vec<u8> {
    let mut sec = vec![EIT_TID, 0, 0, (service >> 8) as u8, service as u8, 0xC1, 0, 0];
    sec.extend_from_slice(&tsid.to_be_bytes());
    sec.extend_from_slice(&onid.to_be_bytes());
    sec.push(0); // segment_last_section_number
    sec.push(0); // last_table_id
    finish_section(sec)
}

// ---------------------------------------------------------------------------
// Stream type matrix (ISO_types / MISC_types / HLS_SAMPLE_ENC_types)
// ---------------------------------------------------------------------------

#[test]
fn stream_type_mapping_matrix() {
    // (stream_type, codec_type, codec_id) - C tables without HDMV registration.
    let types: &[(u8, i32, i32)] = &[
        (STREAM_TYPE_VIDEO_MPEG1, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO),
        (STREAM_TYPE_VIDEO_MPEG2, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO),
        (STREAM_TYPE_AUDIO_MPEG1, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3),
        (STREAM_TYPE_AUDIO_MPEG2, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3),
        (STREAM_TYPE_AUDIO_AAC, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC),
        (STREAM_TYPE_VIDEO_MPEG4, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG4),
        (STREAM_TYPE_VIDEO_H264, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264),
        (STREAM_TYPE_AUDIO_MPEG4, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC),
        (STREAM_TYPE_VIDEO_MVC, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264),
        (STREAM_TYPE_VIDEO_JPEG2000, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEG2000),
        (STREAM_TYPE_VIDEO_HEVC, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_HEVC),
        (STREAM_TYPE_VIDEO_JPEGXS, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_JPEGXS),
        (STREAM_TYPE_VIDEO_LCEVC, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_LCEVC),
        (STREAM_TYPE_VIDEO_VVC, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VVC),
        (STREAM_TYPE_VIDEO_CAVS, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_CAVS),
        (STREAM_TYPE_VIDEO_DIRAC, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DIRAC),
        (STREAM_TYPE_VIDEO_AVS2, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AVS2),
        (STREAM_TYPE_VIDEO_AVS3, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AVS3),
        (STREAM_TYPE_VIDEO_VC1, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VC1),
        // MISC_types
        (STREAM_TYPE_ATSC_AUDIO_AC3, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
        (STREAM_TYPE_ATSC_AUDIO_EAC3, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
        (0x8a, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
        // HLS Sample Encryption types
        (STREAM_TYPE_HLS_SE_VIDEO_H264, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264),
        (STREAM_TYPE_HLS_SE_AUDIO_AAC, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC),
        (STREAM_TYPE_HLS_SE_AUDIO_AC3, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
        (STREAM_TYPE_HLS_SE_AUDIO_EAC3, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
    ];
    let streams: Vec<(u8, u16, Vec<u8>)> = types
        .iter()
        .enumerate()
        .map(|(i, (t, _, _))| (*t, 0x100 + i as u16, Vec::new()))
        .collect();
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    assert_eq!(ctx.streams.len(), types.len());
    for (i, (t, codec_type, codec_id)) in types.iter().enumerate() {
        let st = &ctx.streams[i];
        assert_eq!(st.id, 0x100 + i as i32);
        assert_eq!(st.codecpar.codec_id, *codec_id, "stream type 0x{t:02x} codec id");
        assert_eq!(st.codecpar.codec_type, *codec_type, "stream type 0x{t:02x} codec type");
        assert_eq!(st.codecpar.codec_tag, u32::from(*t), "stream type 0x{t:02x} codec tag");
        assert_eq!(st.time_base, AVRational::new(1, 90000));
        assert_eq!(st.metadata.iter().find(|(k, _)| k == "language").map(|(_, v)| v.as_str()), None);
    }
}

#[test]
fn stream_type_mapping_hdmv_matrix() {
    let types: &[(u8, i32, i32)] = &[
        (STREAM_TYPE_BLURAY_AUDIO_PCM_BLURAY, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY),
        (STREAM_TYPE_BLURAY_AUDIO_AC3, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
        (STREAM_TYPE_BLURAY_AUDIO_DTS, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
        (STREAM_TYPE_BLURAY_AUDIO_EAC3, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
        (STREAM_TYPE_BLURAY_AUDIO_DTS_HD, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
        (STREAM_TYPE_BLURAY_AUDIO_DTS_HD_MASTER, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
        (STREAM_TYPE_BLURAY_AUDIO_EAC3_SECONDARY, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3),
        (STREAM_TYPE_BLURAY_AUDIO_DTS_EXPRESS_SECONDARY, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
        (STREAM_TYPE_BLURAY_SUBTITLE_PGS, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_HDMV_PGS_SUBTITLE),
        (STREAM_TYPE_BLURAY_SUBTITLE_TEXT, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_HDMV_TEXT_SUBTITLE),
    ];
    let streams: Vec<(u8, u16, Vec<u8>)> = types
        .iter()
        .enumerate()
        .map(|(i, (t, _, _))| (*t, 0x100 + i as u16, Vec::new()))
        .collect();
    let data = build_ts(1, 1, 0x1000, &reg_desc(b"HDMV"), &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    assert_eq!(ctx.streams.len(), types.len());
    for (i, (t, codec_type, codec_id)) in types.iter().enumerate() {
        let st = &ctx.streams[i];
        assert_eq!(st.codecpar.codec_id, *codec_id, "HDMV stream type 0x{t:02x}");
        assert_eq!(st.codecpar.codec_type, *codec_type);
    }
}

#[test]
fn unmapped_and_non_pes_stream_types() {
    // 0x12 (ISO 14496 PES) is unmapped -> restored to UNKNOWN/NONE.
    // 0x05/0x13 are section streams -> DATA stream, codec NONE.
    // 0x06 private data -> BIN_DATA/DATA.
    let streams: Vec<(u8, u16, Vec<u8>)> = vec![
        (STREAM_TYPE_ISO_IEC_14496_PES, 0x100, Vec::new()),
        (STREAM_TYPE_PRIVATE_SECTION, 0x101, Vec::new()),
        (STREAM_TYPE_ISO_IEC_14496_SECTION, 0x102, Vec::new()),
        (STREAM_TYPE_PRIVATE_DATA, 0x103, Vec::new()),
    ];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    assert_eq!(ctx.streams.len(), 4);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_NONE);
    assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_UNKNOWN);
    assert_eq!(ctx.streams[1].codecpar.codec_type, AVMEDIA_TYPE_DATA);
    assert_eq!(ctx.streams[2].codecpar.codec_type, AVMEDIA_TYPE_DATA);
    assert_eq!(ctx.streams[3].codecpar.codec_id, AV_CODEC_ID_BIN_DATA);
    assert_eq!(ctx.streams[3].codecpar.codec_type, AVMEDIA_TYPE_DATA);
}

#[test]
fn truehd_adds_ac3_substream() {
    let streams = vec![(STREAM_TYPE_BLURAY_AUDIO_TRUEHD, 0x100u16, Vec::new())];
    let data = build_ts(1, 1, 0x1000, &reg_desc(b"HDMV"), &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    // Main TrueHD stream + the AC-3 substream.
    assert_eq!(ctx.streams.len(), 2);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_TRUEHD);
    assert_eq!(ctx.streams[1].codecpar.codec_id, AV_CODEC_ID_AC3);
    assert_eq!(ctx.streams[1].codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
    assert_eq!(ctx.streams[1].id, 0x100);
}

// ---------------------------------------------------------------------------
// Descriptor matrix
// ---------------------------------------------------------------------------

#[test]
fn language_descriptor() {
    // ISO 639: "eng" audio_type 2 (hearing impaired), "fra" type 0.
    let desc = vec![ISO_639_LANGUAGE_DESCRIPTOR, 8, b'e', b'n', b'g', 0x02, b'f', b'r', b'a', 0x00];
    let streams = vec![(STREAM_TYPE_VIDEO_MPEG2, 0x100u16, desc)];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    let st = &ctx.streams[0];
    assert_eq!(
        st.metadata.iter().find(|(k, _)| k == "language").map(|(_, v)| v.as_str()),
        Some("eng,fra")
    );
    assert_eq!(st.disposition & disposition::HEARING_IMPAIRED, disposition::HEARING_IMPAIRED);
}

#[test]
fn teletext_descriptor() {
    // Private data stream + teletext descriptor (tag 0x56): codec becomes DVB
    // teletext; language and 2 extradata bytes (magazine/page) are stored.
    let desc = vec![TELETEXT_DESCRIPTOR, 5, b'e', b'n', b'g', 0x01, 0x02];
    let streams = vec![(STREAM_TYPE_PRIVATE_DATA, 0x100u16, desc)];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_DVB_TELETEXT);
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE);
    assert_eq!(
        st.metadata.iter().find(|(k, _)| k == "language").map(|(_, v)| v.as_str()),
        Some("eng")
    );
    assert_eq!(st.codecpar.extradata, vec![0x01, 0x02]);
}

#[test]
fn subtitling_descriptor() {
    // Private data + subtitling descriptor: hearing impaired (type 0x20),
    // extradata = composition_page_id, ancillary_page_id, subtitling_type.
    let desc = vec![
        SUBTITLING_DESCRIPTOR, 8, b'e', b'n', b'g', 0x20, 0x00, 0x01, 0x00, 0x02,
    ];
    let streams = vec![(STREAM_TYPE_PRIVATE_DATA, 0x100u16, desc)];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_DVB_SUBTITLE);
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE);
    assert_eq!(st.codecpar.extradata, vec![0x00, 0x01, 0x00, 0x02, 0x20]);
    assert_eq!(st.disposition & disposition::HEARING_IMPAIRED, disposition::HEARING_IMPAIRED);
    assert_eq!(
        st.metadata.iter().find(|(k, _)| k == "language").map(|(_, v)| v.as_str()),
        Some("eng")
    );
}

#[test]
fn registration_descriptor_overrides_codec_and_tag() {
    // Stream type 0x06 + registration "AC-3" -> AC3 and codec_tag "AC-3".
    let streams = vec![(STREAM_TYPE_PRIVATE_DATA, 0x100u16, reg_desc(b"AC-3"))];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_AC3);
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
    assert_eq!(st.codecpar.codec_tag, u32::from_le_bytes(*b"AC-3"));
}

#[test]
fn metadata_descriptor() {
    // metadata descriptor: format 0xFFFF, then 0xFF + fourcc "KLVA".
    let mut body = vec![0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF];
    body.extend_from_slice(b"KLVA");
    let mut desc = vec![METADATA_DESCRIPTOR, body.len() as u8];
    desc.extend_from_slice(&body);
    let streams = vec![(STREAM_TYPE_METADATA, 0x100u16, desc)];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_SMPTE_KLV);
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_DATA);
    assert_eq!(st.codecpar.codec_tag, u32::from_le_bytes(*b"KLVA"));
}

#[test]
fn dvb_extension_supplementary_audio() {
    // ext tag 0x06, flags 0x05: mix_type 0 (dependent), editorial 1
    // (visual impaired + descriptions), language code present.
    let desc = vec![DVB_EXTENSION_DESCRIPTOR, 5, SUPPLEMENTARY_AUDIO_DESCRIPTOR, 0x05, b'e', b'n', b'g'];
    let streams = vec![(STREAM_TYPE_AUDIO_MPEG2, 0x100u16, desc)];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    let st = &ctx.streams[0];
    assert_eq!(st.disposition & disposition::DEPENDENT, disposition::DEPENDENT);
    assert_eq!(st.disposition & disposition::VISUAL_IMPAIRED, disposition::VISUAL_IMPAIRED);
    assert_eq!(st.disposition & disposition::DESCRIPTIONS, disposition::DESCRIPTIONS);
    assert_eq!(
        st.metadata.iter().find(|(k, _)| k == "language").map(|(_, v)| v.as_str()),
        Some("eng")
    );
}

#[test]
fn dvb_extension_ac4() {
    let desc = vec![DVB_EXTENSION_DESCRIPTOR, 2, 0x15, 0x00];
    let streams = vec![(STREAM_TYPE_PRIVATE_DATA, 0x100u16, desc)];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_AC4);
    assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
}

#[test]
fn dvb_extension_opus_reconstructs_extradata() {
    // Registration "Opus" sets codec OPUS; DVB extension 0x80 with channel
    // config 2 builds the OpusHead extradata (stereo).
    let mut desc = reg_desc(b"Opus");
    desc.extend_from_slice(&[DVB_EXTENSION_DESCRIPTOR, 2, 0x80, 0x02]);
    let streams = vec![(STREAM_TYPE_PRIVATE_DATA, 0x100u16, desc)];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_OPUS);
    assert_eq!(&st.codecpar.extradata[..8], b"OpusHead");
    assert_eq!(st.codecpar.extradata.len(), 19);
    assert_eq!(st.codecpar.extradata[9], 2); // channels
    assert_eq!(st.codecpar.extradata[18], 0); // mapping family
    assert_eq!(st.codecpar.extradata[19 - 19 + 12..12 + 4], 48000u32.to_le_bytes());
}

#[test]
fn ac3_descriptor_service_type() {
    // component_type_flag set, service type 2 -> descriptions.
    let desc = vec![AC3_DESCRIPTOR, 2, 0x80, 0x10];
    let streams = vec![(STREAM_TYPE_ATSC_AUDIO_AC3, 0x100u16, desc)];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    assert_eq!(
        ctx.streams[0].disposition & disposition::DESCRIPTIONS,
        disposition::DESCRIPTIONS
    );
}

#[test]
fn video_stream_descriptor_still_image() {
    let desc = vec![VIDEO_STREAM_DESCRIPTOR, 1, 0x01];
    let streams = vec![(STREAM_TYPE_VIDEO_MPEG2, 0x100u16, desc)];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    assert_eq!(
        ctx.streams[0].disposition & disposition::STILL_IMAGE,
        disposition::STILL_IMAGE
    );
}

#[test]
fn dovi_video_stream_descriptor() {
    // version 1.0, profile 8, level 10, bl_present=1, compatibility id 0.
    let v: u32 = (8 << 9) | (10 << 3) | 1;
    let desc = vec![
        DOVI_VIDEO_STREAM_DESCRIPTOR,
        4,
        0x01,
        0x00,
        (v >> 8) as u8,
        v as u8,
    ];
    let streams = vec![(STREAM_TYPE_VIDEO_HEVC, 0x100u16, desc)];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (_ctx, d) = demux_streams(&data);
    let dovi = d.dovi_config(0).expect("dovi config");
    assert_eq!(dovi.dv_version_major, 1);
    assert_eq!(dovi.dv_version_minor, 0);
    assert_eq!(dovi.dv_profile, 8);
    assert_eq!(dovi.dv_level, 10);
    assert_eq!(dovi.bl_present_flag, 1);
    assert_eq!(dovi.el_present_flag, 0);
    assert_eq!(dovi.dependency_pid, -1);
}

#[test]
fn jxs_video_extension_descriptor() {
    // EXTENSION_DESCRIPTOR -> JXS_VIDEO_DESCRIPTOR (0x14), 29 remaining bytes.
    let mut body: Vec<u8> = Vec::new();
    body.push(JXS_VIDEO_DESCRIPTOR);
    body.push(0); // descriptor_version
    body.extend_from_slice(&1920u16.to_be_bytes()); // horizontal_size
    body.extend_from_slice(&1080u16.to_be_bytes()); // vertical_size
    body.extend_from_slice(&[0, 0, 0, 0]); // brat
    // frat: denominator code 1 in bits 30..24, numerator 25 in low 16 bits
    let frat: u32 = (1 << 24) | 25;
    body.extend_from_slice(&frat.to_be_bytes());
    body.extend_from_slice(&1u16.to_be_bytes()); // schar -> 4:4:4 10-bit
    body.extend_from_slice(&[0, 0]); // Ppih
    body.extend_from_slice(&[0, 0]); // Plev
    body.extend_from_slice(&[0, 0, 0, 0]); // max_buffer_size
    body.push(0); // buffer_model_type
    body.extend_from_slice(&[1, 1, 1, 0x80]); // primaries, trc, matrix, full range
    body.push(0); // spare: the C bound is 29 bytes after the ext tag
    let mut desc = vec![EXTENSION_DESCRIPTOR, body.len() as u8];
    desc.extend_from_slice(&body);
    let streams = vec![(STREAM_TYPE_VIDEO_JPEGXS, 0x100u16, desc)];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.width, 1920);
    assert_eq!(st.codecpar.height, 1080);
    assert_eq!(st.codecpar.field_order, field_order::PROGRESSIVE);
    assert_eq!(st.codecpar.framerate, AVRational::new(25, 1));
    assert_eq!(st.codecpar.color_primaries, 1);
    assert_eq!(st.codecpar.color_trc, 1);
    assert_eq!(st.codecpar.color_space, 1);
}

#[test]
fn data_component_descriptor_arib() {
    // Stream identifier descriptor (component tag 0x31 -> actual tag 0x30)
    // then data component descriptor with id 0x0008 -> ARIB profile A.
    let mut desc = vec![STREAM_IDENTIFIER_DESCRIPTOR, 1, 0x31];
    desc.extend_from_slice(&[DATA_COMPONENT_DESCRIPTOR, 2, 0x00, 0x08]);
    let streams = vec![(STREAM_TYPE_PRIVATE_DATA, 0x100u16, desc)];
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, d) = demux_streams(&data);
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE);
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ARIB_CAPTION);
    assert_eq!(
        st.codecpar.profile,
        rustmpeg_codec_core::profiles::AV_PROFILE_ARIB_PROFILE_A
    );
    assert_eq!(d.stream_identifier(0), 1 + 0x31);
}

// ---------------------------------------------------------------------------
// PAT / PMT / SDT handling
// ---------------------------------------------------------------------------

#[test]
fn sdt_sets_program_metadata() {
    let mut b = TsBuilder::default();
    b.section(SDT_PID, &sdt_section(7, 0x1234, &[(3, "Prov", "Name")]));
    b.section(PAT_PID, &pat_section(7, &[(3, 0x1000)]));
    b.section(0x1000, &pmt_section(3, 0x101, &[], &[(STREAM_TYPE_VIDEO_MPEG2, 0x101, Vec::new())]));
    let (ctx, d) = demux_streams(&b.bytes());
    assert_eq!(d.ts_id(), 7);
    let progs = d.programs();
    assert_eq!(progs.len(), 1);
    assert_eq!(progs[0].id, 3);
    assert_eq!(progs[0].pmt_pid, 0x1000);
    assert_eq!(progs[0].pcr_pid, 0x101);
    assert!(progs[0].metadata.contains(&("service_name".to_string(), "Name".to_string())));
    assert!(progs[0].metadata.contains(&("service_provider".to_string(), "Prov".to_string())));
    assert_eq!(progs[0].stream_indexes, vec![0]);
    assert_eq!(ctx.streams.len(), 1);
}

#[test]
fn pat_multiple_programs_are_reordered() {
    // PAT lists program 2 first, then program 1 (the program_swap path).
    let mut b = TsBuilder::default();
    b.section(PAT_PID, &pat_section(1, &[(2, 0x1200), (1, 0x1100)]));
    b.section(0x1100, &pmt_section(1, 0x101, &[], &[(STREAM_TYPE_VIDEO_MPEG2, 0x101, Vec::new())]));
    b.section(0x1200, &pmt_section(2, 0x201, &[], &[(STREAM_TYPE_AUDIO_MPEG2, 0x201, Vec::new())]));
    let (ctx, d, _pkts) = demux_packets(&b.bytes());
    // AVProgram order follows the PAT entries (2 then 1).
    let ids: Vec<u32> = d.programs().iter().map(|p| p.id).collect();
    assert_eq!(ids, vec![2, 1]);
    assert_eq!(ctx.streams.len(), 2);
    // The header scan stops at the first PMT in packet order (program 1,
    // pid 0x1100); the second program's PMT is parsed while reading packets.
    assert_eq!(ctx.streams[0].id, 0x101);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_MPEG2VIDEO);
    assert_eq!(ctx.streams[1].id, 0x201);
    assert_eq!(ctx.streams[1].codecpar.codec_id, AV_CODEC_ID_MP3);
}

#[test]
fn two_sections_in_one_packet() {
    // Two PAT sections back to back in one TS packet (pointer field 0).
    let s1 = pat_section(1, &[(1, 0x1000)]);
    let s2 = pat_section(1, &[(1, 0x1000)]);
    let mut payload = vec![0u8; 1 + s1.len() + s2.len()];
    payload[0] = 0;
    payload[1..1 + s1.len()].copy_from_slice(&s1);
    payload[1 + s1.len()..].copy_from_slice(&s2);
    let mut b = TsBuilder::default();
    b.packet(PAT_PID, true, &payload);
    b.section(0x1000, &pmt_section(1, 0x101, &[], &[(STREAM_TYPE_VIDEO_MPEG2, 0x101, Vec::new())]));
    let (_ctx, d) = demux_streams(&b.bytes());
    assert_eq!(d.programs().len(), 1);
}

#[test]
fn pmt_spanning_multiple_packets() {
    // A PMT with 20 streams is > 183 bytes -> reassembled across packets.
    let streams: Vec<(u8, u16, Vec<u8>)> = (0..20)
        .map(|i| (STREAM_TYPE_VIDEO_H264, 0x100 + i as u16, Vec::new()))
        .collect();
    let data = build_ts(1, 1, 0x1000, &[], &streams, |_| {});
    let (ctx, _d) = demux_streams(&data);
    assert_eq!(ctx.streams.len(), 20);
    for (i, st) in ctx.streams.iter().enumerate() {
        assert_eq!(st.id, 0x100 + i as i32);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_H264);
    }
}

// ---------------------------------------------------------------------------
// Packet framing: FEC (204), M2TS (192)
// ---------------------------------------------------------------------------

#[test]
fn fec_204_packet_size_and_pes_pos() {
    let mut b = TsBuilder::default();
    b.section(PAT_PID, &pat_section(1, &[(1, 0x1000)]));
    b.section(0x1000, &pmt_section(1, 0x100, &[], &[(STREAM_TYPE_VIDEO_MPEG2, 0x100, Vec::new())]));
    let pes = pes_bytes(0xE0, Some(9000), None, &[0xAA; 100]);
    let pes_start_packet = b.packets.len();
    b.pes(0x100, &pes);
    // Enough packets for the packet-size probe (margin heuristic).
    for _ in 0..100 {
        b.packet(NULL_PID, false, &[0u8; 184]);
    }
    let data = b.bytes_with_packet_size(204);
    let (_ctx, d, pkts) = demux_packets(&data);
    assert_eq!(d.ts_packet_size(), 204);
    assert_eq!(pkts.len(), 1);
    assert_eq!(pkts[0].size(), 100);
    // Upstream quirk: pos = TS packet start - (raw_packet_size - 188).
    let expected_pos = pes_start_packet as i64 * 204 - 16;
    assert_eq!(pkts[0].pos, expected_pos);
}

#[test]
fn m2ts_192_pes_pos() {
    let mut b = TsBuilder::default();
    b.section(PAT_PID, &pat_section(1, &[(1, 0x1000)]));
    b.section(0x1000, &pmt_section(1, 0x100, &[], &[(STREAM_TYPE_VIDEO_MPEG2, 0x100, Vec::new())]));
    let pes = pes_bytes(0xE0, Some(9000), None, &[0xBB; 50]);
    let pes_start_packet = b.packets.len();
    b.pes(0x100, &pes);
    // Enough packets for the packet-size probe (margin heuristic).
    for _ in 0..100 {
        b.packet(NULL_PID, false, &[0u8; 184]);
    }
    let data = b.bytes_with_packet_size(192);
    let (_ctx, d, pkts) = demux_packets(&data);
    assert_eq!(d.ts_packet_size(), 192);
    assert_eq!(pkts.len(), 1);
    // pos is the start of the 192-byte packet (including TP_extra_header).
    assert_eq!(pkts[0].pos, pes_start_packet as i64 * 192);
}

// ---------------------------------------------------------------------------
// Continuity / discontinuity
// ---------------------------------------------------------------------------

fn cc_fixture(corrupt_cc: bool, discontinuity: bool) -> Vec<u8> {
    let mut b = TsBuilder::default();
    b.section(PAT_PID, &pat_section(1, &[(1, 0x1000)]));
    b.section(0x1000, &pmt_section(1, 0x100, &[], &[(STREAM_TYPE_VIDEO_MPEG2, 0x100, Vec::new())]));
    // One PES spanning three TS packets.
    let pes = pes_bytes(0xE0, Some(12345), Some(12000), &[0x55; 400]);
    let middle = if discontinuity { 182 } else { 184 };
    let p0 = &pes[..184];
    let p1 = &pes[184..184 + middle];
    let p2 = &pes[184 + middle..];
    b.packet(0x100, true, p0);
    if discontinuity {
        // Adaptation field with discontinuity_indicator and a wrong CC.
        let cc = *b.cc.get(&0x100).unwrap_or(&0);
        b.packet_af_payload(0x100, false, Some((cc + 5) & 0xf), 0x80, p1);
    } else {
        b.packet(0x100, false, p1);
    }
    // Adaptation-field stuffing on the last packet of the PES (as muxers do),
    // so the payload length is exact.
    b.packet_af_payload(0x100, false, None, 0x00, p2);
    if corrupt_cc {
        // Corrupt the continuity counter of the second PES packet
        // (SDT, PAT, PMT come first).
        let p = &mut b.packets[3 + 1];
        p[3] = (p[3] & 0xf0) | ((p[3] + 3) & 0x0f);
    }
    b.bytes()
}

#[test]
fn continuity_error_marks_pes_corrupt() {
    let (_ctx, _d, pkts) = demux_packets(&cc_fixture(true, false));
    assert_eq!(pkts.len(), 1);
    assert_eq!(pkts[0].size(), 400);
    assert!(pkts[0].flags & pkt_flag::CORRUPT != 0, "CC error must set CORRUPT");
}

#[test]
fn discontinuity_indicator_avoids_corrupt() {
    let (_ctx, _d, pkts) = demux_packets(&cc_fixture(false, true));
    assert_eq!(pkts.len(), 1);
    assert_eq!(pkts[0].size(), 400);
    assert_eq!(pkts[0].flags & pkt_flag::CORRUPT, 0);
}

// ---------------------------------------------------------------------------
// PES assembly
// ---------------------------------------------------------------------------

#[test]
fn pes_pts_dts_and_payload() {
    let mut b = TsBuilder::default();
    b.section(PAT_PID, &pat_section(1, &[(1, 0x1000)]));
    b.section(0x1000, &pmt_section(1, 0x100, &[], &[(STREAM_TYPE_VIDEO_MPEG2, 0x100, Vec::new())]));
    let payload: Vec<u8> = (0..2000u32).map(|i| (i * 7) as u8).collect();
    b.pes(0x100, &pes_bytes(0xE0, Some(123456), Some(120000), &payload));
    let (_ctx, _d, pkts) = demux_packets(&b.bytes());
    assert_eq!(pkts.len(), 1);
    assert_eq!(pkts[0].pts, 123456);
    assert_eq!(pkts[0].dts, 120000);
    assert_eq!(pkts[0].data(), &payload[..]);
    // MPEGTS stream id side data.
    let sd = pkts[0].side_data.iter().find(|(t, _)| *t == AV_PKT_DATA_MPEGTS_STREAM_ID).unwrap();
    assert_eq!(sd.1, vec![0xE0]);
}

#[test]
fn pts_33bit_wrap_values() {
    // PTS values around the 33-bit wrap parse as unsigned 33-bit numbers.
    for pts in [0x1_FFFF_FFFFi64, 0x1_FFFF_FF00, 0, 10] {
        let mut b = TsBuilder::default();
        b.section(PAT_PID, &pat_section(1, &[(1, 0x1000)]));
        b.section(0x1000, &pmt_section(1, 0x100, &[], &[(STREAM_TYPE_VIDEO_MPEG2, 0x100, Vec::new())]));
        b.pes(0x100, &pes_bytes(0xE0, Some(pts), None, &[0u8; 20]));
        let (_ctx, _d, pkts) = demux_packets(&b.bytes());
        assert_eq!(pkts[0].pts, pts, "pts {pts:#x}");
        assert_eq!(pkts[0].dts, pts);
    }
}

#[test]
fn padding_stream_is_skipped() {
    let mut b = TsBuilder::default();
    b.section(PAT_PID, &pat_section(1, &[(1, 0x1000)]));
    b.section(0x1000, &pmt_section(1, 0x100, &[], &[(STREAM_TYPE_VIDEO_MPEG2, 0x100, Vec::new())]));
    b.pes(0x100, &pes_bytes(0xBE, None, None, &[0u8; 100]));
    b.pes(0x100, &pes_bytes(0xE0, Some(1000), None, &[1u8; 30]));
    let (_ctx, _d, pkts) = demux_packets(&b.bytes());
    assert_eq!(pkts.len(), 1);
    assert_eq!(pkts[0].data(), &[1u8; 30]);
}

#[test]
fn pes_length_mismatch_sets_corrupt() {
    let mut b = TsBuilder::default();
    b.section(PAT_PID, &pat_section(1, &[(1, 0x1000)]));
    b.section(0x1000, &pmt_section(1, 0x100, &[], &[(STREAM_TYPE_VIDEO_MPEG2, 0x100, Vec::new())]));
    let mut pes = pes_bytes(0xE0, Some(1000), None, &[2u8; 50]);
    // Declare a longer PES packet than delivered.
    let declared = pes.len() - 9 + 100;
    pes[4] = (declared >> 8) as u8;
    pes[5] = declared as u8;
    b.pes(0x100, &pes);
    let (_ctx, _d, pkts) = demux_packets(&b.bytes());
    assert_eq!(pkts.len(), 1);
    assert!(pkts[0].flags & pkt_flag::CORRUPT != 0, "size mismatch must set CORRUPT");
}

#[test]
fn multiple_pes_in_one_ts_packet_keeps_first() {
    // Two small PES packets fit into one 188-byte TS payload: the first one is
    // completed by the PES length check (`stop_parse`), the state then becomes
    // MPEGTS_SKIP, so the second one is discarded (upstream behaviour).
    let mut b = TsBuilder::default();
    b.section(PAT_PID, &pat_section(1, &[(1, 0x1000)]));
    b.section(0x1000, &pmt_section(1, 0x100, &[], &[(STREAM_TYPE_VIDEO_MPEG2, 0x100, Vec::new())]));
    let p1 = pes_bytes(0xE0, Some(100), None, &[0x11; 10]);
    let p2 = pes_bytes(0xE0, Some(200), None, &[0x22; 10]);
    let mut both = p1.clone();
    both.extend_from_slice(&p2);
    b.packet(0x100, true, &both);
    let (_ctx, _d, pkts) = demux_packets(&b.bytes());
    assert_eq!(pkts.len(), 1);
    assert_eq!(pkts[0].pts, 100);
    assert_eq!(pkts[0].data(), &[0x11; 10]);
}

// ---------------------------------------------------------------------------
// Probe / packet size detection
// ---------------------------------------------------------------------------

#[test]
fn probe_scores() {
    // 10 KiB of well-formed TS packets -> high score.
    let mut b = TsBuilder::default();
    b.section(PAT_PID, &pat_section(1, &[(1, 0x1000)]));
    let mut payload = vec![0u8; 184];
    payload[0] = 0;
    for _ in 0..100 {
        b.packet(0x1FFF, false, &payload);
    }
    let data = b.bytes();
    let score = MpegTsDemuxer::probe_bytes(&data);
    assert!(score >= 50, "score {score}");
    // Garbage -> 0.
    assert_eq!(MpegTsDemuxer::probe_bytes(&[0u8; 4096]), 0);
}

#[test]
fn packet_size_detection_188_192_204() {
    let mut b = TsBuilder::default();
    for _ in 0..60 {
        b.packet(0x1FFF, false, &[0u8; 184]);
    }
    for size in [188usize, 192, 204] {
        let mut d = MpegTsDemuxer::new();
        let data = b.bytes_with_packet_size(size);
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(d.get_packet_size(&mut io), size as i32, "packet size {size}");
    }
}

// ---------------------------------------------------------------------------
// EIT / SCTE-35 section callbacks
// ---------------------------------------------------------------------------

#[test]
fn eit_creates_epg_stream_and_emits_section() {
    let mut b = TsBuilder::default();
    b.section(SDT_PID, &sdt_section(1, 1, &[(1, "P", "S")]));
    b.section(PAT_PID, &pat_section(1, &[(1, 0x1000)]));
    b.section(0x1000, &pmt_section(1, 0x100, &[], &[(STREAM_TYPE_VIDEO_MPEG2, 0x100, Vec::new())]));
    let eit = eit_section(1, 1, 1);
    b.section(EIT_PID, &eit);
    let (ctx, _d, pkts) = demux_packets(&b.bytes());
    // The EPG stream is created lazily by eit_cb (id EIT_PID, DATA/EPG).
    let epg = ctx
        .streams
        .iter()
        .position(|s| s.codecpar.codec_id == AV_CODEC_ID_EPG)
        .expect("epg stream");
    assert_eq!(ctx.streams[epg].id, i32::from(EIT_PID));
    assert_eq!(ctx.streams[epg].codecpar.codec_type, AVMEDIA_TYPE_DATA);
    let p = pkts.iter().find(|p| p.stream_index == epg as i32).expect("eit packet");
    assert_eq!(p.data(), &eit[..]);
}

#[test]
fn scte35_section_emits_data_packet_with_pcr_pts() {
    let mut b = TsBuilder::default();
    b.section(SDT_PID, &sdt_section(1, 1, &[(1, "P", "S")]));
    b.section(PAT_PID, &pat_section(1, &[(1, 0x1000)]));
    // CUEI registration -> stream type 0x86 is an SCTE-35 section stream.
    b.section(
        0x1000,
        &pmt_section(1, 0x1FF, &reg_desc(b"CUEI"), &[(STREAM_TYPE_SCTE_DATA_SCTE_35, 0x100, Vec::new())]),
    );
    b.pcr_only(0x1FF, 90_000);
    let mut splice = vec![0xFCu8, 0, 0, 0, 0, 0xC1, 0, 0];
    splice.extend_from_slice(&[0x00; 8]);
    let splice = finish_section(splice);
    b.section(0x100, &splice);
    let (ctx, _d, pkts) = demux_packets(&b.bytes());
    let st = &ctx.streams[0];
    assert_eq!(st.id, 0x100);
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_SCTE_35);
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_DATA);
    let p = pkts.iter().find(|p| p.stream_index == 0).expect("scte packet");
    assert_eq!(p.data(), &splice[..]);
    assert_eq!(p.pts, 90_000);
    assert_eq!(p.dts, 90_000);
}

// ---------------------------------------------------------------------------
// Robustness: no panics on malformed input
// ---------------------------------------------------------------------------

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

fn exercise(data: &[u8]) {
    let mut d = MpegTsDemuxer::new();
    let mut ctx = AVFormatContext::new("fuzz.ts");
    let mut io = MemoryIo::from_slice(data);
    // Ignore header/read errors: the point is that malformed data must never
    // panic (no slicing/index arithmetic may go out of bounds).
    if d.read_header(&mut ctx, &mut io).is_err() {
        return;
    }
    for _ in 0..40 {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(_) => {}
            Err(_) => break,
        }
    }
}

#[test]
fn fuzz_no_panic_on_random_input() {
    let mut rng = Lcg(0x5EED_1717);
    for _ in 0..40 {
        let len = 400 + (rng.next() as usize % 8000);
        let data: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        exercise(&data);
    }
}

#[test]
fn fuzz_no_panic_on_mutated_stream() {
    // Mutate a real transport stream: flip a few bytes per iteration.
    let base = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/demux/mpeg2_mp2.ts"),
    )
    .expect("fixture");
    let mut rng = Lcg(0x1717_5EED);
    for _ in 0..60 {
        let mut data = base.clone();
        for _ in 0..8 {
            let idx = rng.next() as usize % data.len();
            data[idx] ^= (rng.next() as u8) | 1;
        }
        exercise(&data);
    }
}
