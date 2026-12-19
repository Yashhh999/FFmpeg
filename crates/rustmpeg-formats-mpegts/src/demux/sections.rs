//! PSI section assembly and table/descriptor parsing: `write_section_data`,
//! `pat_cb`, `pmt_cb`, `sdt_cb`, `eit_cb`, `scte_data_cb`, `m4sl_cb`,
//! `ff_parse_mpeg2_descriptor`, MPEG-4 descriptors and the `ts->prg[]` /
//! `AVProgram` bookkeeping (mpegts.c, release/9.1).

use rustmpeg_codec_core::codec_par::{field_order, AV_PROFILE_UNKNOWN};
use rustmpeg_format_core::context::{disposition, AVFormatContext};
use rustmpeg_util::{AVPacket, AV_NOPTS_VALUE};

use super::pes::{
    DESC_TYPES, METADATA_TYPES, OPUS_CHANNEL_MAP, OPUS_COUPLED_STREAM_CNT, OPUS_DEFAULT_EXTRADATA,
    OPUS_STREAM_CNT, REGD_TYPES, SCTE_TYPES,
};
use super::*;

// ---------------------------------------------------------------------------
// Program / side data types
// ---------------------------------------------------------------------------

/// `AVProgram` analogue (fields of `AVProgram` used by `mpegts.c`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MpegTsProgram {
    pub id: u32,
    pub program_num: i32,
    pub pmt_pid: i32,
    pub pcr_pid: i32,
    /// `-1` when unset (as `av_new_program` leaves it).
    pub pmt_version: i32,
    /// `AVDiscard` (`AVDISCARD_NONE` = -16 by default).
    pub discard: i32,
    pub stream_indexes: Vec<i32>,
    /// Program metadata (`service_name`, `service_provider` from the SDT).
    pub metadata: Vec<(String, String)>,
    pub pts_wrap_reference: i64,
    pub pts_wrap_behavior: i32,
}

impl MpegTsProgram {
    fn new(id: u32) -> Self {
        Self {
            id,
            program_num: 0,
            pmt_pid: 0,
            pcr_pid: 0,
            pmt_version: -1,
            discard: AVDISCARD_NONE,
            stream_indexes: Vec::new(),
            metadata: Vec::new(),
            pts_wrap_reference: AV_NOPTS_VALUE,
            pts_wrap_behavior: AV_PTS_WRAP_IGNORE,
        }
    }
}

/// `AVDOVIDecoderConfigurationRecord` subset parsed from the Dolby Vision
/// video stream descriptor (0xb0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DoviConfig {
    pub dv_version_major: u8,
    pub dv_version_minor: u8,
    pub dv_profile: u8,
    pub dv_level: u8,
    pub rpu_present_flag: u8,
    pub el_present_flag: u8,
    pub bl_present_flag: u8,
    pub dv_bl_signal_compatibility_id: u8,
    pub dv_md_compression: u8,
    /// `dependency_pid` from the descriptor (-1 when not signalled).
    pub dependency_pid: i32,
}

// ---------------------------------------------------------------------------
// Section assembly
// ---------------------------------------------------------------------------

impl MpegTsDemuxer {
    /// `write_section_data`: feed payload bytes into a section filter and
    /// collect completed sections. Completion is deferred to the caller
    /// (the C version invokes the callback synchronously; the collected
    /// entries carry a snapshot of the full 4096-byte section buffer exactly
    /// as the C callback would see it).
    pub(super) fn write_section_data(
        &mut self,
        pid: u16,
        data: &[u8],
        is_start: bool,
        completed: &mut Vec<(u16, SectionCb, Vec<u8>, usize)>,
    ) {
        let pids = &mut self.pids;
        let crc_validity = &mut self.crc_validity;
        let Some(filter) = pids.get_mut(pid as usize).and_then(Option::as_mut) else {
            return;
        };
        let FilterKind::Section(tss) = &mut filter.kind else {
            return;
        };
        if is_start {
            let n = data.len().min(MAX_SECTION_SIZE);
            tss.section_buf[..n].copy_from_slice(&data[..n]);
            tss.section_index = n;
            tss.section_h_size = -1;
            tss.end_of_section_reached = false;
        } else {
            if tss.end_of_section_reached {
                return;
            }
            let mut len = MAX_SECTION_SIZE - tss.section_index;
            if data.len() < len {
                len = data.len();
            }
            tss.section_buf[tss.section_index..tss.section_index + len]
                .copy_from_slice(&data[..len]);
            tss.section_index += len;
        }


        let mut offset = 0usize;
        while offset < MAX_SECTION_SIZE && tss.section_buf[offset] != STUFFING_BYTE {
            // compute section length if possible
            if tss.section_h_size == -1 && tss.section_index >= offset + 3 {
                let len = ((usize::from(tss.section_buf[offset + 1]) << 8
                    | usize::from(tss.section_buf[offset + 2]))
                    & 0xfff)
                    + 3;
                if len > MAX_SECTION_SIZE {
                    return;
                }
                tss.section_h_size = len as i32;
            }

            if tss.section_h_size != -1
                && tss.section_index >= offset + tss.section_h_size as usize
            {
                let hsize = tss.section_h_size as usize;
                let mut crc_valid = 1i32;
                tss.end_of_section_reached = true;

                if tss.check_crc {
                    let valid = crate::crc::section_crc_valid(&tss.section_buf[offset..offset + hsize]);
                    crc_valid = i32::from(valid);
                    if hsize >= 4 {
                        tss.crc = u32::from_be_bytes([
                            tss.section_buf[offset + hsize - 4],
                            tss.section_buf[offset + hsize - 3],
                            tss.section_buf[offset + hsize - 2],
                            tss.section_buf[offset + hsize - 1],
                        ]);
                    }
                    if crc_valid != 0 {
                        crc_validity[pid as usize] = 100;
                    } else if crc_validity[pid as usize] > -10 {
                        crc_validity[pid as usize] -= 1;
                    } else {
                        crc_valid = 2;
                    }
                }
                if crc_valid != 0 {
                    completed.push((pid, tss.section_cb, tss.section_buf.clone(), hsize));
                    if crc_valid != 1 {
                        tss.last_ver = -1;
                    }
                }

                offset += hsize;
                tss.section_h_size = -1;
            } else {
                tss.section_h_size = -1;
                tss.end_of_section_reached = false;
                break;
            }
        }
    }

    /// `skip_identical` (uses the filter's stored CRC, as upstream).
    pub(super) fn skip_identical(&mut self, pid: u16, h: &SectionHeader) -> bool {
        let Some(filter) = self.pids.get_mut(pid as usize).and_then(Option::as_mut) else {
            return false;
        };
        let FilterKind::Section(tssf) = &mut filter.kind else {
            return false;
        };
        if i32::from(h.version) == tssf.last_ver && tssf.last_crc == tssf.crc {
            return true;
        }
        tssf.last_ver = i32::from(h.version);
        tssf.last_crc = tssf.crc;
        false
    }

    // ----- PAT -----

    /// `pat_cb`.
    pub(super) fn pat_cb(&mut self, _ctx: &mut AVFormatContext, section: &[u8], section_len: usize) {
        let p_end = section_len as i64 - 4;
        let mut p = 0i64;
        let mut h = SectionHeader::default();
        if parse_section_header(&mut h, section, &mut p, p_end) < 0 {
            return;
        }
        if h.tid != PAT_TID {
            return;
        }
        if h.current_next == 0 {
            return;
        }
        if self.skip_changes != 0 {
            return;
        }
        if self.skip_identical(PAT_PID, &h) {
            return;
        }
        self.id = i32::from(h.id);

        let mut nb_prg = 0usize;
        let mut sid: i32;
        loop {
            sid = get16(section, &mut p, p_end);
            if sid < 0 {
                break;
            }
            let mut pmt_pid = get16(section, &mut p, p_end);
            if pmt_pid < 0 {
                break;
            }
            pmt_pid &= 0x1fff;
            if pmt_pid <= 0x000F || pmt_pid == 0x1FFF {
                continue;
            }
            if sid == 0x0000 {
                // NIT info
            } else {
                let pmt_pid_u = pmt_pid as u16;
                let ai = self.av_new_program(sid as u32);
                self.av_programs[ai].program_num = sid;
                self.av_programs[ai].pmt_pid = pmt_pid;

                let close = match self
                    .pids
                    .get(pmt_pid_u as usize)
                    .and_then(Option::as_ref)
                {
                    Some(f) => {
                        !matches!(&f.kind, FilterKind::Section(s) if s.section_cb == SectionCb::Pmt)
                            || f.pid != pmt_pid
                    }
                    None => false,
                };
                if close {
                    self.pids[pmt_pid_u as usize] = None;
                }
                if self.pids[pmt_pid_u as usize].is_none() {
                    self.open_section_filter(pmt_pid_u, SectionCb::Pmt, true);
                }
                let prg_idx = self.add_program(sid as u32);
                if !self.programs[prg_idx].pids.is_empty()
                    && self.programs[prg_idx].pids[0] != pmt_pid as u32
                {
                    self.clear_program(prg_idx);
                }
                self.add_pid_to_program(prg_idx, pmt_pid as u32);
                if prg_idx > nb_prg {
                    self.programs.swap(nb_prg, prg_idx);
                }
                if prg_idx >= nb_prg {
                    nb_prg += 1;
                }
            }
        }
        self.nb_prg = nb_prg;

        if sid < 0 {
            for j in 0..self.av_programs.len() {
                let id = self.av_programs[j].id;
                if !self.programs[..self.nb_prg].iter().any(|p| p.id == id) && self.skip_clear == 0 {
                    self.clear_avprogram(id);
                }
            }
        }
    }

    // ----- PMT -----

    /// `parse_stream_identifier_desc`.
    pub(super) fn parse_stream_identifier_desc(buf: &[u8], mut p: i64, p_end: i64) -> i32 {
        let desc_list_len = get16(buf, &mut p, p_end);
        if desc_list_len < 0 {
            return -1;
        }
        let desc_list_len = desc_list_len & 0xfff;
        let desc_list_end = p + i64::from(desc_list_len);
        if desc_list_end > p_end {
            return -1;
        }
        loop {
            let desc_tag = get8(buf, &mut p, desc_list_end);
            if desc_tag < 0 {
                return -1;
            }
            let desc_len = get8(buf, &mut p, desc_list_end);
            if desc_len < 0 {
                return -1;
            }
            let desc_end = p + i64::from(desc_len);
            if desc_end > desc_list_end {
                return -1;
            }
            if desc_tag == i32::from(STREAM_IDENTIFIER_DESCRIPTOR) {
                return get8(buf, &mut p, desc_end);
            }
            p = desc_end;
        }
    }

    /// `pmt_cb`.
    pub(super) fn pmt_cb(&mut self, ctx: &mut AVFormatContext, filter_pid: u16, section: &[u8], section_len: usize) {
        let p_end = section_len as i64 - 4;
        let mut p = 0i64;
        let mut h = SectionHeader::default();
        if parse_section_header(&mut h, section, &mut p, p_end) < 0 {
            return;
        }
        if h.tid != PMT_TID {
            return;
        }
        if h.current_next == 0 {
            return;
        }
        if self.skip_identical(filter_pid, &h) {
            return;
        }
        if self.scan_all_pmts == 0 && self.skip_changes != 0 {
            return;
        }

        let prg = self.get_program(u32::from(h.id));
        if self.skip_unknown_pmt != 0 && prg.is_none() {
            return;
        }
        if let Some(pi) = prg {
            if !self.programs[pi].pids.is_empty()
                && self.programs[pi].pids[0] != u32::from(self.current_pid)
            {
                return;
            }
        }
        let old_streams: Vec<StreamEntry> = match prg {
            Some(pi) => self.programs[pi].streams.clone(),
            None => Vec::new(),
        };
        if self.skip_clear == 0 {
            self.clear_avprogram(u32::from(h.id));
        }
        if let Some(pi) = prg {
            self.clear_program(pi);
            self.add_pid_to_program(pi, u32::from(self.current_pid));
        }

        let mut pcr_pid = get16(section, &mut p, p_end);
        if pcr_pid < 0 {
            return;
        }
        pcr_pid &= 0x1fff;
        if let Some(pi) = prg {
            self.add_pid_to_program(pi, pcr_pid as u32);
        }
        self.update_av_program_info(u32::from(h.id), pcr_pid as u32, i32::from(h.version));

        let mut program_info_length = get16(section, &mut p, p_end);
        if program_info_length < 0 || i64::from(program_info_length & 0xFFF) > p_end - p {
            return;
        }
        program_info_length &= 0xfff;

        let mut mp4_descr: Vec<Mp4Descr> = Vec::new();
        let mut mp4_descr_count = 0usize;
        let mut prog_reg_desc = 0u32;

        while program_info_length >= 2 {
            let tag = get8(section, &mut p, p_end) as u8;
            let mut len = get8(section, &mut p, p_end) as u8;
            program_info_length -= 2;
            if i32::from(len) > program_info_length {
                // something else is broken, exit the program_descriptors_loop
                break;
            }
            program_info_length -= i32::from(len);
            if tag == IOD_DESCRIPTOR && len >= 2 {
                get8(section, &mut p, p_end); // scope
                get8(section, &mut p, p_end); // label
                len -= 2;
                let max_descr = MAX_MP4_DESCR_COUNT.saturating_sub(mp4_descr_count);
                mp4_read_iods(
                    section,
                    p,
                    i64::from(len),
                    &mut mp4_descr,
                    &mut mp4_descr_count,
                    max_descr,
                );
            } else if tag == REGISTRATION_DESCRIPTOR && len >= 4 {
                prog_reg_desc = get_le32(section, &mut p);
                len -= 4;
            }
            p += i64::from(len);
        }
        p += i64::from(program_info_length);
        if p >= p_end {
            return;
        }

        // stop parsing after pmt, we found header
        if !self.in_read_packet {
            self.stop_parse = 2;
        }

        if let Some(pi) = prg {
            self.programs[pi].pmt_found = true;
        }

        'streams: for i in 0..MAX_STREAMS_PER_PROGRAM {
            let stream_type = get8(section, &mut p, p_end);
            if stream_type < 0 {
                break;
            }
            let stream_type = stream_type as u8;
            let pidv = get16(section, &mut p, p_end);
            if pidv < 0 {
                break 'streams;
            }
            let es_pid = (pidv & 0x1fff) as u16;
            if u32::from(es_pid) == u32::from(self.current_pid) {
                break 'streams;
            }

            let stream_identifier = Self::parse_stream_identifier_desc(section, p, p_end) + 1;

            let mut st: i32 = -1;

            // now create stream
            let existing_pes = matches!(
                self.pids.get(es_pid as usize).and_then(Option::as_ref).map(|f| &f.kind),
                Some(FilterKind::Pes(_))
            );
            if existing_pes {
                let pes_st = self.pes_ref(es_pid).map_or(-1, |p| p.st);
                if self.merge_pmt_versions != 0 && pes_st < 0 {
                    let found = self.find_matching_stream(
                        es_pid,
                        u32::from(h.id),
                        stream_identifier,
                        i,
                        &old_streams,
                    );
                    if found >= 0 {
                        let pes = self.pes_mut(es_pid).unwrap();
                        pes.st = found;
                        pes.stream_type = i32::from(stream_type);
                        pes.merged_st = 1;
                    }
                }
                if self.pes_ref(es_pid).map_or(-1, |p| p.st) < 0 {
                    let idx = self.new_stream(ctx);
                    ctx.streams[idx as usize].id = i32::from(es_pid);
                    self.pes_mut(es_pid).unwrap().st = idx;
                }
                st = self.pes_ref(es_pid).map_or(-1, |p| p.st);
            } else if Self::is_pes_stream(stream_type, prog_reg_desc) {
                if self.pids[es_pid as usize].is_some() {
                    // wrongly added SDT filter, probably
                    self.pids[es_pid as usize] = None;
                }
                let created = self.add_pes_stream(es_pid, pcr_pid);
                if created && self.merge_pmt_versions != 0 {
                    let pes_st = self.pes_ref(es_pid).map_or(-1, |p| p.st);
                    if pes_st < 0 {
                        let found = self.find_matching_stream(
                            es_pid,
                            u32::from(h.id),
                            stream_identifier,
                            i,
                            &old_streams,
                        );
                        if found >= 0 {
                            let pes = self.pes_mut(es_pid).unwrap();
                            pes.st = found;
                            pes.stream_type = i32::from(stream_type);
                            pes.merged_st = 1;
                        }
                    }
                }
                if created && self.pes_ref(es_pid).map_or(-1, |p| p.st) < 0 {
                    let idx = self.new_stream(ctx);
                    ctx.streams[idx as usize].id = i32::from(es_pid);
                    st = idx;
                } else if created {
                    st = self.pes_ref(es_pid).map_or(-1, |p| p.st);
                }
            } else {
                let idx = ctx
                    .streams
                    .iter()
                    .position(|s| s.id == i32::from(es_pid));
                if let Some(idx) = idx {
                    st = idx as i32;
                }
                if self.merge_pmt_versions != 0 && st < 0 {
                    st = self.find_matching_stream(
                        es_pid,
                        u32::from(h.id),
                        stream_identifier,
                        i,
                        &old_streams,
                    );
                }
                if st < 0 {
                    let idx = self.new_stream(ctx);
                    ctx.streams[idx as usize].id = i32::from(es_pid);
                    ctx.streams[idx as usize].codecpar.codec_type = AVMEDIA_TYPE_DATA;
                    if stream_type == STREAM_TYPE_SCTE_DATA_SCTE_35 && prog_reg_desc == CUEI_WORD {
                        self.find_stream_type(ctx, idx, u32::from(stream_type), SCTE_TYPES);
                        self.open_section_filter(es_pid, SectionCb::ScteData, true);
                    }
                    st = idx;
                }
            }

            if st < 0 {
                break 'streams;
            }

            let pes_stream_type = self.pes_ref(es_pid).map(|p| p.stream_type);
            if pes_stream_type.is_some() && pes_stream_type != Some(i32::from(stream_type)) {
                if let Some(mut pes) = self.take_pes(es_pid) {
                    self.mpegts_set_stream_info(ctx, st, &mut pes, u32::from(stream_type), prog_reg_desc);
                    self.put_pes(es_pid, pes);
                }
            }

            if let Some(pi) = prg {
                self.add_pid_to_program(pi, u32::from(es_pid));
            }
            if let Some(pi) = prg {
                while self.programs[pi].streams.len() <= i {
                    self.programs[pi].streams.push(StreamEntry::default());
                }
                self.programs[pi].streams[i] = StreamEntry {
                    idx: st,
                    stream_identifier,
                };
                self.programs[pi].nb_streams += 1;
            }
            self.av_program_add_stream_index(u32::from(h.id), st);

            let desc_list_len = get16(section, &mut p, p_end);
            if desc_list_len < 0 {
                break 'streams;
            }
            let desc_list_len = desc_list_len & 0xfff;
            let desc_list_end = p + i64::from(desc_list_len);
            if desc_list_end > p_end {
                break 'streams;
            }
            loop {
                if self.parse_mpeg2_descriptor(
                    ctx,
                    st,
                    stream_type,
                    h.id,
                    section,
                    &mut p,
                    desc_list_end,
                    &mp4_descr,
                    mp4_descr_count,
                    es_pid,
                ) < 0
                {
                    break;
                }
                let pes_sub_st = self.pes_ref(es_pid).map_or(-1, |p| p.sub_st);
                if pes_stream_type.is_some()
                    && prog_reg_desc == HDMV_WORD
                    && stream_type == STREAM_TYPE_BLURAY_AUDIO_TRUEHD
                    && pes_sub_st >= 0
                {
                    self.av_program_add_stream_index(u32::from(h.id), pes_sub_st);
                    let tag = ctx.streams[st as usize].codecpar.codec_tag;
                    ctx.streams[pes_sub_st as usize].codecpar.codec_tag = tag;
                }
            }
            p = desc_list_end;
        }

        if self.pids.get(pcr_pid as usize).map_or(false, Option::is_none) {
            self.open_pcr_filter(pcr_pid as u16);
        }
    }

    /// `is_pes_stream`.
    pub(super) fn is_pes_stream(stream_type: u8, prog_reg_desc: u32) -> bool {
        match stream_type {
            STREAM_TYPE_PRIVATE_SECTION | STREAM_TYPE_ISO_IEC_14496_SECTION => false,
            STREAM_TYPE_SCTE_DATA_SCTE_35 => {
                // This User Private stream_type value is used by multiple
                // organizations for different things.
                prog_reg_desc != CUEI_WORD
            }
            _ => true,
        }
    }

    // ----- SDT / EIT / SCTE / M4SL -----

    /// `sdt_cb`.
    pub(super) fn sdt_cb(&mut self, _ctx: &mut AVFormatContext, section: &[u8], section_len: usize) {
        let p_end = section_len as i64 - 4;
        let mut p = 0i64;
        let mut h = SectionHeader::default();
        if parse_section_header(&mut h, section, &mut p, p_end) < 0 {
            return;
        }
        if h.tid != SDT_TID {
            return;
        }
        if h.current_next == 0 {
            return;
        }
        if self.skip_changes != 0 {
            return;
        }
        if self.skip_identical(SDT_PID, &h) {
            return;
        }
        let _onid = get16(section, &mut p, p_end);
        if _onid < 0 {
            return;
        }
        let val = get8(section, &mut p, p_end);
        if val < 0 {
            return;
        }
        loop {
            let sid = get16(section, &mut p, p_end);
            if sid < 0 {
                break;
            }
            let val = get8(section, &mut p, p_end);
            if val < 0 {
                break;
            }
            let desc_list_len = get16(section, &mut p, p_end);
            if desc_list_len < 0 {
                break;
            }
            let desc_list_len = desc_list_len & 0xfff;
            let desc_list_end = p + i64::from(desc_list_len);
            if desc_list_end > p_end {
                break;
            }
            loop {
                let desc_tag = get8(section, &mut p, desc_list_end);
                if desc_tag < 0 {
                    break;
                }
                let desc_len = get8(section, &mut p, desc_list_end);
                if desc_len < 0 {
                    break;
                }
                let desc_end = p + i64::from(desc_len);
                if desc_end > desc_list_end {
                    break;
                }
                if desc_tag == i32::from(SERVICE_DESCRIPTOR) {
                    let service_type = get8(section, &mut p, desc_end);
                    if service_type < 0 {
                        p = desc_end;
                        continue;
                    }
                    let provider_name = match getstr8(section, &mut p, desc_end) {
                        Some(s) => s,
                        None => {
                            p = desc_end;
                            continue;
                        }
                    };
                    if let Some(name) = getstr8(section, &mut p, desc_end) {
                        let pi = self.av_new_program(sid as u32);
                        set_metadata(&mut self.av_programs[pi].metadata, "service_name", &name);
                        set_metadata(
                            &mut self.av_programs[pi].metadata,
                            "service_provider",
                            &provider_name,
                        );
                    }
                }
                p = desc_end;
            }
            p = desc_list_end;
        }
    }

    /// `eit_cb`.
    pub(super) fn eit_cb(&mut self, ctx: &mut AVFormatContext, section: &[u8], section_len: usize) {
        if self.epg_stream < 0 {
            let idx = self.new_stream(ctx);
            ctx.streams[idx as usize].id = i32::from(EIT_PID);
            ctx.streams[idx as usize].codecpar.codec_type = AVMEDIA_TYPE_DATA;
            ctx.streams[idx as usize].codecpar.codec_id = AV_CODEC_ID_EPG;
            self.epg_stream = idx;
        }
        if self.stream_discard(self.epg_stream) == AVDISCARD_ALL {
            return;
        }

        let p_end = section_len as i64 - 4;
        let mut p = 0i64;
        let mut h = SectionHeader::default();
        if parse_section_header(&mut h, section, &mut p, p_end) < 0 {
            return;
        }
        if h.tid < EIT_TID || h.tid > OEITS_END_TID {
            return;
        }
        // Service_id 0xFFFF is reserved: the current EIT table is scrambled.
        if h.id == 0xFFFF {
            return;
        }
        // In case we receive an EPG packet before the mpegts context is
        // fully initialized.
        if !self.in_read_packet {
            return;
        }
        let data = section[..section_len].to_vec();
        let mut pkt = AVPacket::new(&data);
        pkt.stream_index = self.epg_stream;
        self.out_pkt = Some(pkt);
        self.stop_parse = 1;
    }

    /// `scte_data_cb`.
    pub(super) fn scte_data_cb(&mut self, ctx: &mut AVFormatContext, filter_pid: u16, section: &[u8], section_len: usize) {
        let idx = ctx
            .streams
            .iter()
            .position(|s| s.id == i32::from(filter_pid));
        let Some(idx) = idx else {
            return;
        };
        if !self.in_read_packet {
            return;
        }
        let data = section[..section_len].to_vec();
        let mut pkt = AVPacket::new(&data);
        pkt.stream_index = idx as i32;
        // av_find_program_from_stream(stream, NULL, idx)
        if let Some(pi) = self
            .av_programs
            .iter()
            .position(|pr| pr.stream_indexes.contains(&(idx as i32)))
        {
            let pcr_pid = self.av_programs[pi].pcr_pid;
            if pcr_pid != -1 && self.av_programs[pi].discard != AVDISCARD_ALL {
                if let Some(f) = self.pids.get(pcr_pid as usize).and_then(Option::as_ref) {
                    if f.last_pcr != -1 {
                        pkt.pts = f.last_pcr / SYSTEM_CLOCK_FREQUENCY_DIVISOR;
                        pkt.dts = pkt.pts;
                    }
                }
            }
        }
        self.out_pkt = Some(pkt);
        self.stop_parse = 1;
    }

    /// `m4sl_cb` (MPEG-4 SL/OD section filter). The decoder-config
    /// descriptor handling is a documented limit; the SL configuration is
    /// applied to the matching PES filters.
    pub(super) fn m4sl_cb(&mut self, _ctx: &mut AVFormatContext, filter_pid: u16, section: &[u8], section_len: usize) {
        let p_end = section_len as i64 - 4;
        let mut p = 0i64;
        let mut h = SectionHeader::default();
        if parse_section_header(&mut h, section, &mut p, p_end) < 0 {
            return;
        }
        if h.tid != M4OD_TID {
            return;
        }
        if self.skip_identical(filter_pid, &h) {
            return;
        }
        let mut mp4_descr: Vec<Mp4Descr> = Vec::new();
        let mut count = 0usize;
        mp4_read_od(
            section,
            p,
            p_end - p,
            &mut mp4_descr,
            &mut count,
            MAX_MP4_DESCR_COUNT,
        );

        for pid in 0..NB_PID_MAX {
            let (es_id, is_pes, st) = {
                let Some(filter) = self.pids.get(pid).and_then(Option::as_ref) else {
                    continue;
                };
                let st = match &filter.kind {
                    FilterKind::Pes(pes) => pes.st,
                    _ => -1,
                };
                (filter.es_id, matches!(filter.kind, FilterKind::Pes(_)), st)
            };
            for i in 0..count {
                if es_id != mp4_descr[i].es_id {
                    continue;
                }
                if !is_pes {
                    continue;
                }
                if st < 0 {
                    continue;
                }
                if let Some(FilterKind::Pes(pes)) = self.pids[pid].as_mut().map(|f| &mut f.kind) {
                    pes.sl = mp4_descr[i].sl;
                }
                // ff_mp4_read_dec_config_descr(st, dec_config_descr):
                // documented limit (isom.c / mpeg4audio.c).
            }
        }
    }

    // ----- program helpers -----

    /// `get_program` (only the active `[0, nb_prg)` range).
    pub(super) fn get_program(&self, programid: u32) -> Option<usize> {
        (0..self.nb_prg).find(|&i| self.programs[i].id == programid)
    }

    /// `add_program`.
    pub(super) fn add_program(&mut self, programid: u32) -> usize {
        if let Some(i) = self.get_program(programid) {
            return i;
        }
        self.programs.push(Program {
            id: programid,
            pids: Vec::new(),
            streams: Vec::new(),
            nb_streams: 0,
            pmt_found: false,
        });
        self.programs.len() - 1
    }

    /// `clear_program`.
    pub(super) fn clear_program(&mut self, idx: usize) {
        let p = &mut self.programs[idx];
        p.pids.clear();
        p.streams.clear();
        p.nb_streams = 0;
        p.pmt_found = false;
    }

    /// `add_pid_to_program`.
    pub(super) fn add_pid_to_program(&mut self, idx: usize, pid: u32) {
        let p = &mut self.programs[idx];
        if p.pids.len() >= MAX_PIDS_PER_PROGRAM {
            return;
        }
        if p.pids.contains(&pid) {
            return;
        }
        p.pids.push(pid);
    }

    /// `av_new_program`.
    pub(super) fn av_new_program(&mut self, id: u32) -> usize {
        if let Some(i) = self.av_programs.iter().position(|p| p.id == id) {
            return i;
        }
        self.av_programs.push(MpegTsProgram::new(id));
        self.av_programs.len() - 1
    }

    /// `clear_avprogram`: clear the stream index list.
    pub(super) fn clear_avprogram(&mut self, programid: u32) {
        if let Some(p) = self.av_programs.iter_mut().find(|p| p.id == programid) {
            p.stream_indexes.clear();
        }
    }

    /// `update_av_program_info`.
    pub(super) fn update_av_program_info(&mut self, programid: u32, pid: u32, version: i32) {
        if let Some(program) = self.av_programs.iter_mut().find(|p| p.id == programid) {
            program.pcr_pid = pid as i32;
            program.pmt_version = version;
        }
    }

    /// `av_program_add_stream_index`.
    pub(super) fn av_program_add_stream_index(&mut self, progid: u32, idx: i32) {
        if idx < 0 {
            return;
        }
        if let Some(program) = self.av_programs.iter_mut().find(|p| p.id == progid) {
            if !program.stream_indexes.contains(&idx) {
                program.stream_indexes.push(idx);
            }
        }
    }

    /// `discard_pid`.
    pub(super) fn discard_pid(&mut self, pid: u32) -> i32 {
        if pid == u32::from(PAT_PID) {
            return 0;
        }
        if !self.av_programs.iter().any(|p| p.discard == AVDISCARD_ALL) {
            return 0;
        }
        let mut used = 0;
        let mut discarded = 0;
        for p in &self.programs {
            if !p.pids.contains(&pid) {
                continue;
            }
            for pr in &self.av_programs {
                if pr.id == p.id {
                    if pr.discard == AVDISCARD_ALL {
                        discarded += 1;
                    } else {
                        used += 1;
                    }
                }
            }
        }
        i32::from(used == 0 && discarded != 0)
    }

    /// `find_matching_stream` (merge_pmt_versions).
    pub(super) fn find_matching_stream(
        &self,
        pid: u16,
        _programid: u32,
        stream_identifier: i32,
        pmt_stream_idx: usize,
        p: &[StreamEntry],
    ) -> i32 {
        let mut found: i32 = -1;
        if stream_identifier != 0 {
            // match based on "stream identifier descriptor" if present
            for (i, entry) in p.iter().enumerate() {
                if entry.stream_identifier == stream_identifier {
                    // fallback to idx based guess if multiple streams have
                    // the same identifier
                    if found < 0 || pmt_stream_idx == i {
                        found = entry.idx;
                    }
                }
            }
        } else if pmt_stream_idx < p.len() {
            // match based on position within the PMT
            found = p[pmt_stream_idx].idx;
        }
        let _ = pid;
        found
    }

    /// `AVStream.discard` for a stream index (default AVDISCARD_DEFAULT).
    pub(super) fn stream_discard(&self, idx: i32) -> i32 {
        self.stream_states
            .get(idx as usize)
            .map_or(AVDISCARD_DEFAULT, |s| s.discard)
    }
}

fn set_metadata(meta: &mut Vec<(String, String)>, key: &str, value: &str) {
    if let Some(e) = meta.iter_mut().find(|(k, _)| k == key) {
        e.1 = value.to_string();
    } else {
        meta.push((key.to_string(), value.to_string()));
    }
}

// ---------------------------------------------------------------------------
// MPEG-4 descriptors (IOD / OD / ES / SL)
// ---------------------------------------------------------------------------

struct Mp4DescrParseContext<'a> {
    buf: &'a [u8],
    /// `avio_tell(pb)`.
    pos: i64,
    descr: &'a mut Vec<Mp4Descr>,
    descr_count: usize,
    max_descr_count: usize,
    active_descr: i32,
    level: i32,
    predefined_sl_seen: bool,
}

impl<'a> Mp4DescrParseContext<'a> {
    /// `avio_r8`.
    fn r8(&mut self) -> u8 {
        let p = self.pos;
        self.pos += 1;
        if p < 0 || p as usize >= self.buf.len() {
            0
        } else {
            self.buf[p as usize]
        }
    }

    /// `avio_rb16`.
    fn rb16(&mut self) -> u16 {
        (u16::from(self.r8()) << 8) | u16::from(self.r8())
    }

    /// `avio_rb32`.
    fn rb32(&mut self) -> u32 {
        (u32::from(self.rb16()) << 16) | u32::from(self.rb16())
    }

    /// `ff_mp4_read_descr_len`.
    fn read_descr_len(&mut self) -> usize {
        let mut len = 0usize;
        for _ in 0..4 {
            let c = self.r8();
            len = (len << 7) | usize::from(c & 0x7f);
            if c & 0x80 == 0 {
                break;
            }
        }
        len
    }

    /// `ff_mp4_read_descr`: returns (tag, len).
    fn read_descr(&mut self) -> (u8, usize) {
        let tag = self.r8();
        let len = self.read_descr_len();
        (tag, len)
    }

    /// `ff_mp4_parse_es_descr`.
    fn parse_es_descr(&mut self) -> i32 {
        let es_id = self.rb16();
        let flags = self.r8();
        if flags & 0x80 != 0 {
            // streamDependenceFlag
            self.rb16();
        }
        if flags & 0x40 != 0 {
            // URL_Flag
            let len = self.r8();
            self.pos += i64::from(len);
        }
        if flags & 0x20 != 0 {
            // OCRstreamFlag
            self.rb16();
        }
        i32::from(es_id)
    }

    fn active(&mut self) -> &mut Mp4Descr {
        let idx = self.active_descr as usize;
        while self.descr.len() <= idx {
            self.descr.push(Mp4Descr::default());
        }
        &mut self.descr[idx]
    }
}

fn update_offsets(d: &mut Mp4DescrParseContext, off: &mut i64, len: &mut i64) {
    let new_off = d.pos;
    *len -= new_off - *off;
    *off = new_off;
}

/// `parse_mp4_descr_arr`.
fn parse_mp4_descr_arr(d: &mut Mp4DescrParseContext, mut off: i64, mut len: i64) {
    while len > 0 {
        let _ = parse_mp4_descr(d, off, len, 0);
        update_offsets(d, &mut off, &mut len);
    }
}

/// `parse_MP4IODescrTag`.
fn parse_mp4_io_descr_tag(d: &mut Mp4DescrParseContext, mut off: i64, mut len: i64) {
    d.rb16(); // ID
    d.r8();
    d.r8();
    d.r8();
    d.r8();
    d.r8();
    update_offsets(d, &mut off, &mut len);
    parse_mp4_descr_arr(d, off, len);
}

/// `parse_MP4ODescrTag`.
fn parse_mp4_o_descr_tag(d: &mut Mp4DescrParseContext, mut off: i64, mut len: i64) {
    if len < 2 {
        return;
    }
    let id_flags = d.rb16();
    if id_flags & 0x0020 == 0 {
        // URL_Flag not set
        update_offsets(d, &mut off, &mut len);
        parse_mp4_descr_arr(d, off, len); // ES_Descriptor[]
    }
}

/// `parse_MP4ESDescrTag`.
fn parse_mp4_es_descr_tag(d: &mut Mp4DescrParseContext, mut off: i64, mut len: i64) -> i32 {
    if d.descr_count >= d.max_descr_count {
        return AVERROR_INVALIDDATA;
    }
    let es_id = d.parse_es_descr();
    d.active_descr = d.descr_count as i32;
    d.descr_count += 1;
    d.active().es_id = es_id;
    update_offsets(d, &mut off, &mut len);
    let mut ret = parse_mp4_descr(d, off, len, MP4DecConfigDescrTag);
    if ret < 0 {
        return ret;
    }
    update_offsets(d, &mut off, &mut len);
    if len > 0 {
        ret = parse_mp4_descr(d, off, len, MP4SLDescrTag);
    }
    d.active_descr = -1;
    ret
}

/// `parse_MP4DecConfigDescrTag`.
fn parse_mp4_dec_config_descr_tag(d: &mut Mp4DescrParseContext, _off: i64, len: i64) -> i32 {
    if d.active_descr < 0 {
        return AVERROR_INVALIDDATA;
    }
    let mut data = Vec::with_capacity(len as usize);
    for _ in 0..len {
        data.push(d.r8());
    }
    let descr = d.active();
    descr.dec_config_descr = data;
    descr.dec_config_descr_len = len as usize;
    0
}

/// `parse_MP4SLDescrTag`.
fn parse_mp4_sl_descr_tag(d: &mut Mp4DescrParseContext, len: i64) -> i32 {
    if d.active_descr < 0 {
        return AVERROR_INVALIDDATA;
    }
    let predefined = d.r8();
    let mut sl = SLConfigDescr::default();
    if predefined == 0 {
        if len < 1 {
            return AVERROR_INVALIDDATA;
        }
        let flags = d.r8();
        sl.use_au_start = i32::from(flags & 0x80 != 0);
        sl.use_au_end = i32::from(flags & 0x40 != 0);
        sl.use_rand_acc_pt = i32::from(flags & 0x20 != 0);
        sl.use_padding = i32::from(flags & 0x08 != 0);
        sl.use_timestamps = i32::from(flags & 0x04 != 0);
        sl.use_idle = i32::from(flags & 0x02 != 0);
        sl.timestamp_res = d.rb32() as i32;
        d.rb32();
        macro_rules! r8_check_clip_max {
            ($dst:ident, $maxv:expr) => {{
                let v = d.r8();
                if i32::from(v) > $maxv {
                    sl.$dst = $maxv;
                    d.active().sl = sl;
                    return AVERROR_INVALIDDATA;
                }
                sl.$dst = i32::from(v);
            }};
        }
        r8_check_clip_max!(timestamp_len, 63);
        r8_check_clip_max!(ocr_len, 63);
        r8_check_clip_max!(au_len, 31);
        sl.inst_bitrate_len = i32::from(d.r8());
        let lengths = d.rb16();
        sl.degr_prior_len = i32::from(lengths >> 12);
        sl.au_seq_num_len = i32::from((lengths >> 7) & 0x1f);
        sl.packet_seq_num_len = i32::from((lengths >> 2) & 0x1f);
    } else if !d.predefined_sl_seen {
        d.predefined_sl_seen = true;
    }
    d.active().sl = sl;
    0
}

/// `parse_mp4_descr`.
#[allow(non_upper_case_globals)]
fn parse_mp4_descr(d: &mut Mp4DescrParseContext, mut off: i64, mut len: i64, target_tag: u8) -> i32 {
    let (tag, len1) = d.read_descr();
    let mut ret = 0;
    update_offsets(d, &mut off, &mut len);
    if len < 0 || len1 as i64 > len || len1 == 0 {
        return AVERROR_INVALIDDATA;
    }
    d.level += 1;
    if d.level > MAX_MP4_LEVEL {
        d.level -= 1;
        d.pos = off + len1 as i64;
        return AVERROR_INVALIDDATA;
    }
    if target_tag != 0 && tag != target_tag {
        d.level -= 1;
        d.pos = off + len1 as i64;
        return AVERROR_INVALIDDATA;
    }
    match tag {
        MP4IODescrTag => parse_mp4_io_descr_tag(d, off, len1 as i64),
        MP4ODescrTag => parse_mp4_o_descr_tag(d, off, len1 as i64),
        MP4ESDescrTag => {
            ret = parse_mp4_es_descr_tag(d, off, len1 as i64);
        }
        MP4DecConfigDescrTag => {
            ret = parse_mp4_dec_config_descr_tag(d, off, len1 as i64);
        }
        MP4SLDescrTag => {
            ret = parse_mp4_sl_descr_tag(d, len1 as i64);
        }
        _ => {}
    }
    d.level -= 1;
    // avio_seek(pb, off + len1, SEEK_SET)
    d.pos = off + len1 as i64;
    ret
}

const MAX_MP4_LEVEL: i32 = 4;

/// `mp4_read_iods`.
fn mp4_read_iods(
    buf: &[u8],
    start: i64,
    size: i64,
    descr: &mut Vec<Mp4Descr>,
    descr_count: &mut usize,
    max_descr_count: usize,
) {
    if size > (1 << 30) {
        return;
    }
    let mut d = Mp4DescrParseContext {
        buf,
        pos: start,
        descr,
        descr_count: 0,
        max_descr_count,
        active_descr: -1,
        level: 0,
        predefined_sl_seen: false,
    };
    let pos = d.pos;
    let _ = parse_mp4_descr(&mut d, pos, size, MP4IODescrTag);
    *descr_count += d.descr_count;
}

/// `mp4_read_od`.
fn mp4_read_od(
    buf: &[u8],
    start: i64,
    size: i64,
    descr: &mut Vec<Mp4Descr>,
    descr_count: &mut usize,
    max_descr_count: usize,
) {
    let mut d = Mp4DescrParseContext {
        buf,
        pos: start,
        descr,
        descr_count: 0,
        max_descr_count,
        active_descr: -1,
        level: 0,
        predefined_sl_seen: false,
    };
    let pos = d.pos;
    parse_mp4_descr_arr(&mut d, pos, size);
    *descr_count = d.descr_count;
}

// ---------------------------------------------------------------------------
// ff_parse_mpeg2_descriptor
// ---------------------------------------------------------------------------

impl MpegTsDemuxer {
    /// `ff_parse_mpeg2_descriptor`. `pp` is an offset into `buf` (the full
    /// section buffer, as in C).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn parse_mpeg2_descriptor(
        &mut self,
        ctx: &mut AVFormatContext,
        st: i32,
        stream_type: u8,
        prg_id: u16,
        buf: &[u8],
        pp: &mut i64,
        desc_list_end: i64,
        mp4_descr: &[Mp4Descr],
        mp4_descr_count: usize,
        pid: u16,
    ) -> i32 {
        let si = st as usize;
        let desc_tag = get8(buf, pp, desc_list_end);
        if desc_tag < 0 {
            return AVERROR_INVALIDDATA;
        }
        let desc_len = get8(buf, pp, desc_list_end);
        if desc_len < 0 {
            return AVERROR_INVALIDDATA;
        }
        let desc_end = *pp + i64::from(desc_len);
        if desc_end > desc_list_end {
            return AVERROR_INVALIDDATA;
        }

        if (ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_NONE
            || self.stream_states[si].request_probe > 0)
            && stream_type == STREAM_TYPE_PRIVATE_DATA
        {
            self.find_stream_type(ctx, st, desc_tag as u32, DESC_TYPES);
        }

        match desc_tag as u8 {
            VIDEO_STREAM_DESCRIPTOR => {
                if get8(buf, pp, desc_end) & 0x1 != 0 {
                    ctx.streams[si].disposition |= disposition::STILL_IMAGE;
                }
            }
            SL_DESCRIPTOR => {
                let desc_es_id = get16(buf, pp, desc_end);
                if desc_es_id >= 0 {
                    if let Some(f) = self.pids.get_mut(pid as usize).and_then(Option::as_mut) {
                        f.es_id = desc_es_id;
                    }
                    for i in 0..mp4_descr_count.min(mp4_descr.len()) {
                        if mp4_descr[i].dec_config_descr_len > 0
                            && mp4_descr[i].es_id == desc_es_id
                        {
                            // ff_mp4_read_dec_config_descr: documented limit.
                            if ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_MPEG4SYSTEMS
                                && !self.pids.get(pid as usize).map_or(true, Option::is_none)
                            {
                                self.open_section_filter(pid, SectionCb::M4sl, true);
                            }
                        }
                    }
                }
            }
            FMC_DESCRIPTOR => {
                if get16(buf, pp, desc_end) < 0 {
                    // break out of the descriptor switch
                } else if mp4_descr_count > 0
                    && (ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_AAC_LATM
                        || (self.stream_states[si].request_probe == 0
                            && ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_NONE)
                        || self.stream_states[si].request_probe > 0)
                    && !mp4_descr.is_empty()
                    && mp4_descr[0].dec_config_descr_len > 0
                    && mp4_descr[0].es_id == i32::from(pid)
                {
                    // ff_mp4_read_dec_config_descr: documented limit.
                }
            }
            TELETEXT_DESCRIPTOR => {
                let language_count = desc_len / 5;
                if desc_len > 0 && desc_len % 5 != 0 {
                    return AVERROR_INVALIDDATA;
                }
                if language_count > 0 {
                    let lc = language_count as usize;
                    if ctx.streams[si].codecpar.extradata.is_empty() {
                        ctx.streams[si].codecpar.extradata = vec![0u8; lc * 2];
                    }
                    if ctx.streams[si].codecpar.extradata.len() < lc * 2 {
                        return AVERROR_INVALIDDATA;
                    }
                    let mut language: Vec<u8> = Vec::with_capacity(lc * 4);
                    for _ in 0..lc {
                        language.push(get8(buf, pp, desc_end) as u8);
                        language.push(get8(buf, pp, desc_end) as u8);
                        language.push(get8(buf, pp, desc_end) as u8);
                        language.push(b',');
                        let src = *pp as usize;
                        let extra = &mut ctx.streams[si].codecpar.extradata;
                        let off = language.len() - 4;
                        let n = (off / 4) * 2;
                        if src + 1 < buf.len() && n + 1 < extra.len() {
                            extra[n] = buf[src];
                            extra[n + 1] = buf[src + 1];
                        }
                        *pp += 2;
                    }
                    if let Some(last) = language.last_mut() {
                        *last = 0;
                    }
                    let value = String::from_utf8_lossy(&language[..language.len().saturating_sub(1)])
                        .into_owned();
                    set_metadata(&mut ctx.streams[si].metadata, "language", &value);
                    self.stream_states[si].need_context_update = true;
                }
            }
            SUBTITLING_DESCRIPTOR => {
                let language_count = desc_len / 8;
                if desc_len > 0 && desc_len % 8 != 0 {
                    return AVERROR_INVALIDDATA;
                }
                // if language_count > 1: avpriv_request_sample (log only)
                if language_count > 0 {
                    let lc = language_count as usize;
                    if ctx.streams[si].codecpar.extradata.is_empty() {
                        ctx.streams[si].codecpar.extradata = vec![0u8; lc * 5];
                    }
                    if ctx.streams[si].codecpar.extradata.len() < lc * 5 {
                        return AVERROR_INVALIDDATA;
                    }
                    let mut language: Vec<u8> = Vec::with_capacity(lc * 4);
                    for _ in 0..lc {
                        language.push(get8(buf, pp, desc_end) as u8);
                        language.push(get8(buf, pp, desc_end) as u8);
                        language.push(get8(buf, pp, desc_end) as u8);
                        language.push(b',');
                        // hearing impaired subtitles detection using
                        // subtitling_type
                        if *pp >= 0 && (*pp as usize) < buf.len() {
                            match buf[*pp as usize] {
                                0x20..=0x25 => {
                                    ctx.streams[si].disposition |= disposition::HEARING_IMPAIRED;
                                }
                                _ => {}
                            }
                        }
                        let subtitling_type = get8(buf, pp, desc_end) as u8;
                        let src = *pp as usize;
                        let extra = &mut ctx.streams[si].codecpar.extradata;
                        let n = (language.len() - 4) / 4 * 5;
                        for k in 0..4 {
                            if src + k < buf.len() && n + k < extra.len() {
                                extra[n + k] = buf[src + k];
                            }
                        }
                        if n + 4 < extra.len() {
                            extra[n + 4] = subtitling_type;
                        }
                        *pp += 4;
                    }
                    if let Some(last) = language.last_mut() {
                        *last = 0;
                    }
                    let value = String::from_utf8_lossy(&language[..language.len().saturating_sub(1)])
                        .into_owned();
                    set_metadata(&mut ctx.streams[si].metadata, "language", &value);
                    self.stream_states[si].need_context_update = true;
                }
            }
            ISO_639_LANGUAGE_DESCRIPTOR => {
                let mut language: Vec<u8> = Vec::new();
                let mut i: i64 = 0;
                while i + 4 <= i64::from(desc_len) {
                    language.push(get8(buf, pp, desc_end) as u8);
                    language.push(get8(buf, pp, desc_end) as u8);
                    language.push(get8(buf, pp, desc_end) as u8);
                    language.push(b',');
                    match get8(buf, pp, desc_end) {
                        0x01 => ctx.streams[si].disposition |= disposition::CLEAN_EFFECTS,
                        0x02 => ctx.streams[si].disposition |= disposition::HEARING_IMPAIRED,
                        0x03 => {
                            ctx.streams[si].disposition |= disposition::VISUAL_IMPAIRED;
                            ctx.streams[si].disposition |= disposition::DESCRIPTIONS;
                        }
                        _ => {}
                    }
                    i += 4;
                }
                if i != 0 && language.first().is_some_and(|&b| b != 0) {
                    language.pop();
                    let value = String::from_utf8_lossy(&language).into_owned();
                    // don't overwrite language (AV_DICT_DONT_OVERWRITE)
                    if !ctx.streams[si].metadata.iter().any(|(k, _)| k == "language") {
                        ctx.streams[si].metadata.push(("language".to_string(), value));
                    }
                }
            }
            REGISTRATION_DESCRIPTOR => {
                ctx.streams[si].codecpar.codec_tag = get_le32(buf, pp);
                if ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_NONE
                    || self.stream_states[si].request_probe > 0
                {
                    let tag = ctx.streams[si].codecpar.codec_tag;
                    self.find_stream_type(ctx, st, tag, REGD_TYPES);
                    if tag == BSSD_REG {
                        self.stream_states[si].request_probe = 50;
                    }
                }
            }
            STREAM_IDENTIFIER_DESCRIPTOR => {
                self.stream_states[si].stream_identifier = 1 + get8(buf, pp, desc_end);
            }
            METADATA_DESCRIPTOR => {
                if get16(buf, pp, desc_end) == 0xFFFF {
                    *pp += 4;
                }
                if get8(buf, pp, desc_end) == 0xFF {
                    ctx.streams[si].codecpar.codec_tag = get_le32(buf, pp);
                    if ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_NONE {
                        let tag = ctx.streams[si].codecpar.codec_tag;
                        self.find_stream_type(ctx, st, tag, METADATA_TYPES);
                    }
                }
            }
            DVB_EXTENSION_DESCRIPTOR => {
                let ext_desc_tag = get8(buf, pp, desc_end);
                if ext_desc_tag < 0 {
                    return AVERROR_INVALIDDATA;
                }
                let ext_desc_tag = ext_desc_tag as u8;
                if ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_OPUS
                    && ext_desc_tag == 0x80
                {
                    // User defined (provisional Opus)
                    if ctx.streams[si].codecpar.extradata.is_empty() {
                        ctx.streams[si].codecpar.extradata = OPUS_DEFAULT_EXTRADATA.to_vec();
                        let channel_config_code = get8(buf, pp, desc_end);
                        if channel_config_code < 0 {
                            return AVERROR_INVALIDDATA;
                        }
                        if channel_config_code <= 0x8 {
                            let ccc = channel_config_code as usize;
                            let channels = if channel_config_code != 0 { channel_config_code as u8 } else { 2 };
                            let extra = &mut ctx.streams[si].codecpar.extradata;
                            extra[9] = channels;
                            extra[12..16].copy_from_slice(&48000u32.to_le_bytes());
                            extra[18] = if channel_config_code != 0 { u8::from(channels > 2) } else { 255 };
                            extra[19] = OPUS_STREAM_CNT[ccc];
                            extra[20] = OPUS_COUPLED_STREAM_CNT[ccc];
                            let map = OPUS_CHANNEL_MAP[(channels - 1) as usize];
                            extra[21..21 + channels as usize]
                                .copy_from_slice(&map[..channels as usize]);
                            let size = if extra[18] != 0 { 21 + channels as usize } else { 19 };
                            extra.truncate(size);
                        }
                    }
                    // break (skip the two blocks below regardless)
                } else {
                    if ext_desc_tag == SUPPLEMENTARY_AUDIO_DESCRIPTOR {
                        if desc_len < 1 {
                            return AVERROR_INVALIDDATA;
                        }
                        let flags = get8(buf, pp, desc_end);
                        if flags & 0x80 == 0 {
                            // mix_type
                            ctx.streams[si].disposition |= disposition::DEPENDENT;
                        }
                        match (flags >> 2) & 0x1F {
                            0x01 => {
                                ctx.streams[si].disposition |= disposition::VISUAL_IMPAIRED;
                                ctx.streams[si].disposition |= disposition::DESCRIPTIONS;
                            }
                            0x02 => {
                                ctx.streams[si].disposition |= disposition::HEARING_IMPAIRED;
                            }
                            0x03 => {
                                ctx.streams[si].disposition |= disposition::VISUAL_IMPAIRED;
                            }
                            _ => {}
                        }
                        if flags & 0x01 != 0 {
                            // language_code_present
                            if desc_len < 4 {
                                return AVERROR_INVALIDDATA;
                            }
                            let mut lang = [0u8; 4];
                            lang[0] = get8(buf, pp, desc_end) as u8;
                            lang[1] = get8(buf, pp, desc_end) as u8;
                            lang[2] = get8(buf, pp, desc_end) as u8;
                            let value = String::from_utf8_lossy(&lang[..3]).into_owned();
                            // This language always has to override a possible
                            // ISO 639 language descriptor language.
                            if lang[0] != 0 {
                                set_metadata(
                                    &mut ctx.streams[si].metadata,
                                    "language",
                                    &value,
                                );
                            }
                        }
                    }
                    if ext_desc_tag == AC4_DESCRIPTOR {
                        ctx.streams[si].codecpar.codec_id = AV_CODEC_ID_AC4;
                        ctx.streams[si].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                    }
                }
            }
            AC3_DESCRIPTOR | ENHANCED_AC3_DESCRIPTOR => {
                let component_type_flag = get8(buf, pp, desc_end) & (1 << 7);
                if component_type_flag != 0 {
                    let component_type = get8(buf, pp, desc_end);
                    let service_type_mask = 0x38;
                    let service_type = (component_type & service_type_mask) >> 3;
                    if service_type == 0x02 {
                        ctx.streams[si].disposition |= disposition::DESCRIPTIONS;
                    }
                }
            }
            DATA_COMPONENT_DESCRIPTOR => {
                // STD-B24, fascicle 3, chapter 4 defines private_stream_1
                // for captions
                if stream_type == STREAM_TYPE_PRIVATE_DATA {
                    let actual_component_tag = self.stream_states[si].stream_identifier - 1;
                    let mut picked_profile = AV_PROFILE_UNKNOWN;
                    let data_component_id = get16(buf, pp, desc_end);
                    if data_component_id < 0 {
                        return AVERROR_INVALIDDATA;
                    }
                    match data_component_id {
                        0x0008 => {
                            // [0x30..0x37] are component tags utilized for
                            // non-mobile captioning service ("profile A").
                            if (0x30..=0x37).contains(&actual_component_tag) {
                                picked_profile = rustmpeg_codec_core::profiles::AV_PROFILE_ARIB_PROFILE_A;
                            }
                        }
                        0x0012 => {
                            // component tag 0x87 signifies a mobile/partial
                            // reception (1seg) captioning service ("profile C").
                            if actual_component_tag == 0x87 {
                                picked_profile = rustmpeg_codec_core::profiles::AV_PROFILE_ARIB_PROFILE_C;
                            }
                        }
                        _ => {}
                    }
                    if picked_profile == AV_PROFILE_UNKNOWN {
                        // break switch
                    } else {
                        ctx.streams[si].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
                        ctx.streams[si].codecpar.codec_id = AV_CODEC_ID_ARIB_CAPTION;
                        if ctx.streams[si].codecpar.profile != picked_profile {
                            ctx.streams[si].codecpar.profile = picked_profile;
                            self.stream_states[si].need_context_update = true;
                        }
                        self.stream_states[si].request_probe = 0;
                        self.stream_states[si].need_parsing = AVSTREAM_PARSE_NONE;
                    }
                }
            }
            DOVI_VIDEO_STREAM_DESCRIPTOR => {
                if desc_end - *pp < 4 {
                    return AVERROR_INVALIDDATA;
                }
                let mut dovi = DoviConfig {
                    dependency_pid: -1,
                    ..DoviConfig::default()
                };
                dovi.dv_version_major = get8(buf, pp, desc_end) as u8;
                dovi.dv_version_minor = get8(buf, pp, desc_end) as u8;
                let mut v = get16(buf, pp, desc_end) as u32;
                dovi.dv_profile = ((v >> 9) & 0x7f) as u8;
                dovi.dv_level = ((v >> 3) & 0x3f) as u8;
                dovi.rpu_present_flag = ((v >> 2) & 0x01) as u8;
                dovi.el_present_flag = ((v >> 1) & 0x01) as u8;
                dovi.bl_present_flag = (v & 0x01) as u8;
                if dovi.bl_present_flag == 0 && desc_end - *pp >= 2 {
                    v = get16(buf, pp, desc_end) as u32;
                    dovi.dependency_pid = (v >> 3) as i32; // 13 bits
                }
                if desc_end - *pp >= 1 {
                    let b = get8(buf, pp, desc_end) as u32;
                    dovi.dv_bl_signal_compatibility_id = ((b >> 4) & 0x0f) as u8;
                    dovi.dv_md_compression = ((b >> 2) & 0x03) as u8;
                } else {
                    // 0 stands for None
                    dovi.dv_bl_signal_compatibility_id = 0;
                    dovi.dv_md_compression = 0;
                }
                self.stream_states[si].dovi = Some(dovi);
                // Stream-group bookkeeping for Dolby Vision profile 7 is a
                // documented limit (no AVStreamGroup in format-core).
            }
            EXTENSION_DESCRIPTOR => {
                let ret = self.parse_mpeg2_extension_descriptor(
                    ctx, st, prg_id, buf, pp, desc_end,
                );
                if ret < 0 {
                    return ret;
                }
            }
            _ => {}
        }
        *pp = desc_end;
        0
    }

    /// `parse_mpeg2_extension_descriptor`.
    pub(super) fn parse_mpeg2_extension_descriptor(
        &mut self,
        ctx: &mut AVFormatContext,
        st: i32,
        prg_id: u16,
        buf: &[u8],
        pp: &mut i64,
        desc_end: i64,
    ) -> i32 {
        let si = st as usize;
        let ext_tag = get8(buf, pp, desc_end);
        match ext_tag as u8 {
            JXS_VIDEO_DESCRIPTOR => {
                // JPEG-XS video descriptor
                if desc_end - *pp < 29 {
                    return AVERROR_INVALIDDATA;
                }
                let descriptor_version = get8(buf, pp, desc_end);
                if descriptor_version != 0 {
                    return AVERROR_INVALIDDATA;
                }
                let horizontal_size = get16(buf, pp, desc_end);
                let vertical_size = get16(buf, pp, desc_end);
                *pp += 4; // brat
                let frat = {
                    let p = *pp as usize;
                    *pp += 4;
                    u32::from_be_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]])
                };
                let schar = get16(buf, pp, desc_end);
                *pp += 2; // Ppih
                *pp += 2; // Plev
                *pp += 4; // max_buffer_size
                *pp += 1; // buffer_model_type
                let colour_primaries = get8(buf, pp, desc_end);
                let transfer_characteristics = get8(buf, pp, desc_end);
                let matrix_coefficients = get8(buf, pp, desc_end);
                let video_full_range_flag = (get8(buf, pp, desc_end) & 0x80) == 0x80;

                let interlace_mode = (frat >> 30) & 0x3;
                if interlace_mode == 3 {
                    return AVERROR_INVALIDDATA;
                }
                let cpar = &mut ctx.streams[si].codecpar;
                cpar.field_order = if interlace_mode == 0 {
                    field_order::PROGRESSIVE
                } else if interlace_mode == 1 {
                    field_order::TT
                } else {
                    field_order::BB
                };
                let n_fields = if cpar.field_order == field_order::PROGRESSIVE { 1 } else { 2 };
                cpar.width = horizontal_size;
                cpar.height = vertical_size * n_fields;

                if frat != 0 {
                    let mut framerate_num = (frat & 0x0000_FFFF) as i32;
                    let mut framerate_den = ((frat >> 24) & 0x0000_003F) as i32;
                    if framerate_den == 2 {
                        framerate_num *= 1000;
                        framerate_den = 1001;
                    } else if framerate_den != 1 {
                        return AVERROR_INVALIDDATA;
                    }
                    cpar.framerate.num = framerate_num;
                    cpar.framerate.den = framerate_den;
                }

                match schar & 0xf {
                    0 => cpar.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P10LE,
                    1 => cpar.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P10LE,
                    _ => {}
                }
                cpar.color_range = if video_full_range_flag {
                    rustmpeg_codec_core::codec_par::color::RANGE_JPEG
                } else {
                    rustmpeg_codec_core::codec_par::color::RANGE_MPEG
                };
                cpar.color_primaries = colour_primaries;
                cpar.color_trc = transfer_characteristics;
                cpar.color_space = matrix_coefficients;
            }
            LCEVC_VIDEO_DESCRIPTOR => {
                // LCEVC video descriptor
                let _lcevc_stream_tag = get8(buf, pp, desc_end);
                if self.get_program(u32::from(prg_id)).is_none() {
                    return 0;
                }
                if ctx.streams[si].codecpar.codec_id != AV_CODEC_ID_LCEVC {
                    return AVERROR_INVALIDDATA;
                }
                // Stream group creation is a documented limit (no
                // AVStreamGroup in format-core).
            }
            LCEVC_LINKAGE_DESCRIPTOR => {
                // LCEVC linkage descriptor
                let num_lcevc_stream_tags = get8(buf, pp, desc_end);
                if self.get_program(u32::from(prg_id)).is_none() {
                    return 0;
                }
                if ctx.streams[si].codecpar.codec_id == AV_CODEC_ID_LCEVC {
                    return AVERROR_INVALIDDATA;
                }
                for _ in 0..num_lcevc_stream_tags.max(0) {
                    let _tag = get8(buf, pp, desc_end);
                }
            }
            _ => {}
        }
        0
    }
}
