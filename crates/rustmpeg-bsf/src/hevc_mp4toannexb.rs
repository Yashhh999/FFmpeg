//! `hevc_mp4toannexb` bitstream filter
//! (`libavcodec/bsf/hevc_mp4toannexb.c`, release/9.1).
//!
//! Converts length-prefixed HEVC samples with `hvcC` extradata to Annex B.
//! Compared to the H.264 filter, this port tracks every parameter set from
//! the extradata as a descriptor (`HEVCNALUnit`) inside an FNV-1a hash table
//! so that in-band duplicates can be matched and omitted, and it decides
//! which extradata NAL units to inject based on the first NAL unit types
//! seen in the packet (`flush_extradata_before`).
//!
//! All the C constants and behaviours are preserved: `MIN_HEVCC_LENGTH=23`,
//! `MAX_EXTRADATA_NALS=2048`, `MAX_PS_CHAIN_DEPTH=16`,
//! `MAX_PS_CHECKS_PER_PACKET=128`, FNV-1a 32-bit hashing, the
//! `1 << av_ceil_log2(FFMAX(32, nb_ps * 2))` bucket count, and the exact
//! `AVERROR_INVALIDDATA` error paths.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HEVC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    error::{AVERROR_BUG, AVERROR_INVALIDDATA},
    AVPacket,
};

use crate::{av_ceil_log2, rb24, rb32, ByteReader, AV_PKT_DATA_NEW_EXTRADATA};

const MIN_HEVCC_LENGTH: usize = 23;
const MAX_EXTRADATA_NALS: i32 = 2048;
const MAX_PS_CHAIN_DEPTH: i32 = 16;
const MAX_PS_CHECKS_PER_PACKET: i32 = 128;

const FNV1A_32_OFFSET_BASIS: u32 = 2_166_136_261;
const FNV1A_32_PRIME: u32 = 16_777_619;

const HEVC_NAL_BLA_W_LP: i32 = 16;
const HEVC_NAL_RSV_IRAP_VCL23: i32 = 23;
const HEVC_NAL_VPS: i32 = 32;
const HEVC_NAL_SPS: i32 = 33;
const HEVC_NAL_PPS: i32 = 34;
const HEVC_NAL_AUD: i32 = 35;
const HEVC_NAL_SEI_PREFIX: i32 = 39;
const HEVC_NAL_SEI_SUFFIX: i32 = 40;
const HEVC_NAL_RSV_VCL31: i32 = 31;

fn hash_ps(data: &[u8]) -> u32 {
    let mut h = FNV1A_32_OFFSET_BASIS;
    for &b in data {
        h ^= u32::from(b);
        h = h.wrapping_mul(FNV1A_32_PRIME);
    }
    h
}

/// `HEVCNALUnit`.
#[derive(Debug, Clone, Default)]
struct HevcNalUnit {
    offset: usize,
    size: usize,
    typ: i32,
    hash: u32,
    matched: bool,
    emit: bool,
    next: i32,
}

/// The `hevc_mp4toannexb` bitstream filter.
#[derive(Debug, Default, Clone)]
pub struct HevcMp4ToAnnexBBsf {
    extradata: Vec<u8>,
    nals: Vec<HevcNalUnit>,
    nb_ps: i32,
    ps_buckets: Vec<i32>,
    ps_table_size: i32,
    length_size: u8,
    extradata_parsed: bool,
    dup_ps_logged: bool,
    emitted_types: u32,
    sps_seen: bool,
    extradata_out: Vec<u8>,
}

impl HevcMp4ToAnnexBBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `hevc_extradata_to_annexb`. `update_par_out` mirrors the C
    /// `out_extradata != NULL` argument.
    fn extradata_to_annexb(&mut self, extradata: &[u8], update_par_out: bool) -> Result<(), i32> {
        if extradata.len() > i32::MAX as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = ByteReader::new(extradata);
        gb.skip(21);
        let length_size = (gb.get_byte() & 3) + 1;
        let num_arrays = i32::from(gb.get_byte());

        // First pass: validate hvcC arrays, compute exact size and NAL count.
        let mut gb_scan = gb;
        let mut total_nals: i32 = 0;
        let mut total_size: usize = 0;
        for _ in 0..num_arrays {
            if gb_scan.bytes_left() < 3 {
                return Err(AVERROR_INVALIDDATA);
            }
            let typ = i32::from(gb_scan.get_byte() & 0x3f);
            let cnt = i32::from(gb_scan.get_be16());

            if !matches!(
                typ,
                HEVC_NAL_VPS | HEVC_NAL_SPS | HEVC_NAL_PPS | HEVC_NAL_SEI_PREFIX | HEVC_NAL_SEI_SUFFIX
            ) {
                return Err(AVERROR_INVALIDDATA);
            }
            if cnt > MAX_EXTRADATA_NALS - total_nals {
                return Err(AVERROR_INVALIDDATA);
            }
            for _ in 0..cnt {
                if gb_scan.bytes_left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let nalu_len = usize::from(gb_scan.get_be16());
                if nalu_len < 2
                    || nalu_len as i64 > gb_scan.bytes_left()
                    || 4 + crate::AV_INPUT_BUFFER_PADDING_SIZE + nalu_len > usize::MAX - total_size
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                if total_size > i32::MAX as usize - 4 - nalu_len {
                    return Err(AVERROR_INVALIDDATA);
                }
                total_size += 4 + nalu_len;
                total_nals += 1;
                gb_scan.skip(nalu_len);
            }
        }

        // Single allocation for the exact extradata buffer and descriptors.
        let mut new_extradata = vec![0u8; total_size + crate::AV_INPUT_BUFFER_PADDING_SIZE];
        let mut new_nals: Vec<HevcNalUnit> = Vec::with_capacity(total_nals as usize);
        let mut new_extradata_size: usize = 0;

        // Second pass: copy NAL units and fill the descriptor array.
        for _ in 0..num_arrays {
            let typ = i32::from(gb.get_byte() & 0x3f);
            let cnt = i32::from(gb.get_be16());
            for _ in 0..cnt {
                let nalu_len = usize::from(gb.get_be16());

                new_nals.push(HevcNalUnit {
                    offset: new_extradata_size,
                    size: 4 + nalu_len,
                    typ,
                    matched: false,
                    emit: true,
                    hash: 0,
                    next: -1,
                });

                new_extradata[new_extradata_size..new_extradata_size + 4]
                    .copy_from_slice(&[0, 0, 0, 1]); // start code
                let mut tmp = vec![0u8; nalu_len];
                gb.get_buffer(&mut tmp);
                new_extradata[new_extradata_size + 4..new_extradata_size + 4 + nalu_len]
                    .copy_from_slice(&tmp);
                new_extradata_size += 4 + nalu_len;
            }
        }

        // par_out extradata is replaced by the Annex B version (init only;
        // the side-data path passes NULL upstream).
        if update_par_out {
            self.extradata_out = new_extradata[..new_extradata_size].to_vec();
        }

        let mut nb_ps: i32 = 0;
        for nal in &new_nals {
            if (HEVC_NAL_VPS..=HEVC_NAL_PPS).contains(&nal.typ) {
                nb_ps += 1;
            }
        }

        let mut ps_buckets: Vec<i32> = Vec::new();
        let mut ps_table_size: i32 = 0;
        if nb_ps > 0 {
            ps_table_size = 1 << av_ceil_log2(32.max(nb_ps * 2));
            ps_buckets = vec![-1; ps_table_size as usize];
            for i in 0..new_nals.len() {
                let (typ, offset, size) = (new_nals[i].typ, new_nals[i].offset, new_nals[i].size);
                if (HEVC_NAL_VPS..=HEVC_NAL_PPS).contains(&typ) {
                    let hash = hash_ps(&new_extradata[offset + 4..offset + size]);
                    new_nals[i].hash = hash;
                    let bucket = (hash as usize) & (ps_table_size as usize - 1);
                    new_nals[i].next = ps_buckets[bucket];
                    ps_buckets[bucket] = i as i32;
                }
            }
        }

        self.extradata = new_extradata[..new_extradata_size].to_vec();
        self.nals = new_nals;
        self.nb_ps = nb_ps;
        self.ps_buckets = ps_buckets;
        self.ps_table_size = ps_table_size;
        self.length_size = length_size;
        self.extradata_parsed = true;
        self.dup_ps_logged = false;
        Ok(())
    }

    /// `emit_extradata_type`.
    fn emit_extradata_type(&mut self, dst: &mut [u8], out_offset: &mut usize, typ: i32) {
        let bit = 1u32 << (typ - HEVC_NAL_VPS);
        if self.emitted_types & bit != 0 {
            return;
        }
        self.emitted_types |= bit;

        for i in 0..self.nals.len() {
            if self.nals[i].emit && self.nals[i].typ == typ {
                let (offset, size) = (self.nals[i].offset, self.nals[i].size);
                dst[*out_offset..*out_offset + size]
                    .copy_from_slice(&self.extradata[offset..offset + size]);
                *out_offset += size;
                self.nals[i].emit = false;
                if typ == HEVC_NAL_SPS {
                    self.sps_seen = true;
                }
            }
        }
    }

    /// `flush_extradata_before`.
    fn flush_extradata_before(
        &mut self,
        dst: &mut [u8],
        out_offset: &mut usize,
        nalu_type: i32,
        has_irap: bool,
    ) {
        if !has_irap {
            return;
        }
        match nalu_type {
            HEVC_NAL_AUD => {}
            HEVC_NAL_VPS => {
                self.emit_extradata_type(dst, out_offset, HEVC_NAL_VPS);
            }
            HEVC_NAL_SPS => {
                self.emit_extradata_type(dst, out_offset, HEVC_NAL_VPS);
                self.emit_extradata_type(dst, out_offset, HEVC_NAL_SPS);
            }
            HEVC_NAL_PPS => {
                self.emit_extradata_type(dst, out_offset, HEVC_NAL_VPS);
                self.emit_extradata_type(dst, out_offset, HEVC_NAL_SPS);
                self.emit_extradata_type(dst, out_offset, HEVC_NAL_PPS);
            }
            HEVC_NAL_SEI_PREFIX => {
                self.emit_extradata_type(dst, out_offset, HEVC_NAL_VPS);
                self.emit_extradata_type(dst, out_offset, HEVC_NAL_SPS);
                if self.sps_seen {
                    self.emit_extradata_type(dst, out_offset, HEVC_NAL_PPS);
                }
            }
            HEVC_NAL_SEI_SUFFIX => {
                self.emit_extradata_type(dst, out_offset, HEVC_NAL_VPS);
                self.emit_extradata_type(dst, out_offset, HEVC_NAL_SPS);
                self.emit_extradata_type(dst, out_offset, HEVC_NAL_PPS);
                self.emit_extradata_type(dst, out_offset, HEVC_NAL_SEI_PREFIX);
                self.emit_extradata_type(dst, out_offset, HEVC_NAL_SEI_SUFFIX);
            }
            _ => {
                if nalu_type <= HEVC_NAL_RSV_VCL31 {
                    self.emit_extradata_type(dst, out_offset, HEVC_NAL_VPS);
                    self.emit_extradata_type(dst, out_offset, HEVC_NAL_SPS);
                    self.emit_extradata_type(dst, out_offset, HEVC_NAL_PPS);
                    self.emit_extradata_type(dst, out_offset, HEVC_NAL_SEI_PREFIX);
                }
            }
        }
    }
}

impl BitstreamFilter for HevcMp4ToAnnexBBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_HEVC {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }
        self.extradata_out = par.extradata.clone();
        let extra = &par.extradata;
        if extra.len() < MIN_HEVCC_LENGTH || rb24(extra) == 1 || rb32(extra) == 1 {
            // The input looks like it is Annex B already.
        } else {
            self.extradata_to_annexb(&par.extradata.clone(), true)?;
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut in_pkt = packet.clone();

        if let Some(extradata) = crate::get_side_data(&in_pkt, AV_PKT_DATA_NEW_EXTRADATA) {
            let extradata_size = extradata.len();
            if extradata_size >= MIN_HEVCC_LENGTH
                && (extradata[0] == 1
                    || (extradata[0] == 0 && (extradata[1] != 0 || extradata[2] > 1)))
            {
                let ext = extradata.to_vec();
                self.extradata_to_annexb(&ext, false)?;
                crate::remove_side_data(&mut in_pkt, AV_PKT_DATA_NEW_EXTRADATA);
            }
        }

        if !self.extradata_parsed {
            return Ok(Some(in_pkt));
        }

        let data = in_pkt.data().to_vec();
        let mut gb = ByteReader::new(&data);

        for nal in &mut self.nals {
            nal.matched = false;
        }

        let mut got_irap = false;
        let mut got_ps = false;
        let mut in_annexb_size: usize = 0;

        {
            let mut unmatched_ps = self.nb_ps;
            let mut ps_checks = 0;
            let mut max_inband_ps_level = 0;

            while gb.bytes_left() > 0 {
                if gb.bytes_left() < i64::from(self.length_size) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut nalu_size: u32 = 0;
                for _ in 0..self.length_size {
                    nalu_size = (nalu_size << 8) | u32::from(gb.get_byte());
                }

                if nalu_size < 2 || i64::from(nalu_size) > gb.bytes_left() {
                    return Err(AVERROR_INVALIDDATA);
                }

                let nalu_type = i32::from((gb.peek_byte() >> 1) & 0x3f);
                // Prefix SEI can flush dependent extradata before later VPS/SPS.
                if !got_irap && nalu_type == HEVC_NAL_SEI_PREFIX {
                    max_inband_ps_level = HEVC_NAL_PPS - HEVC_NAL_VPS;
                }
                if !got_irap && (HEVC_NAL_VPS..=HEVC_NAL_PPS).contains(&nalu_type) {
                    let inband_level = nalu_type - HEVC_NAL_VPS;
                    if inband_level >= max_inband_ps_level {
                        max_inband_ps_level = inband_level;
                        if unmatched_ps > 0
                            && !self.ps_buckets.is_empty()
                            && ps_checks < MAX_PS_CHECKS_PER_PACKET
                        {
                            ps_checks += 1;
                            let start = gb.tell();
                            let hash = hash_ps(&data[start..start + nalu_size as usize]);
                            let mut idx = self.ps_buckets
                                [(hash as usize) & (self.ps_table_size as usize - 1)];
                            let mut depth = 0;
                            while idx >= 0 && depth < MAX_PS_CHAIN_DEPTH {
                                depth += 1;
                                let nal = &mut self.nals[idx as usize];
                                if nal.typ == nalu_type
                                    && nal.size - 4 == nalu_size as usize
                                    && nal.hash == hash
                                    && self.extradata[nal.offset + 4..nal.offset + nal.size]
                                        == data[start..start + nalu_size as usize]
                                {
                                    if !nal.matched {
                                        nal.matched = true;
                                        unmatched_ps -= 1;
                                    }
                                }
                                idx = nal.next;
                            }
                        }
                    }
                }
                if 4u64 + u64::from(nalu_size) > i32::MAX as u64
                    || in_annexb_size > i32::MAX as usize - 4 - nalu_size as usize
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                in_annexb_size += 4 + nalu_size as usize;

                gb.skip(nalu_size as usize);
                got_ps |= !got_irap && (HEVC_NAL_VPS..=HEVC_NAL_PPS).contains(&nalu_type);
                got_irap |= (HEVC_NAL_BLA_W_LP..=HEVC_NAL_RSV_IRAP_VCL23).contains(&nalu_type);
            }
        }

        let seen_irap_ps = got_irap && got_ps;

        self.emitted_types = 0;
        self.sps_seen = false;

        let mut extra_insert_size: usize = 0;
        if got_irap {
            let mut omitted = 0;
            for nal in &mut self.nals {
                nal.emit = true;
                if seen_irap_ps
                    && nal.matched
                    && (HEVC_NAL_VPS..=HEVC_NAL_PPS).contains(&nal.typ)
                {
                    nal.emit = false;
                    omitted += 1;
                }
                if nal.emit {
                    extra_insert_size += nal.size;
                }
            }
            if omitted != 0 && !self.dup_ps_logged {
                self.dup_ps_logged = true;
            }
        } else {
            for nal in &mut self.nals {
                nal.emit = false;
            }
        }

        if extra_insert_size > i32::MAX as usize - in_annexb_size {
            return Err(AVERROR_INVALIDDATA);
        }
        let total_out_size = in_annexb_size + extra_insert_size;
        let mut out = vec![0u8; total_out_size];
        let mut out_offset = 0usize;

        let mut gb = ByteReader::new(&data);
        while gb.bytes_left() > 0 {
            let mut nalu_size: u32 = 0;
            for _ in 0..self.length_size {
                nalu_size = (nalu_size << 8) | u32::from(gb.get_byte());
            }
            let nalu_type = i32::from((gb.peek_byte() >> 1) & 0x3f);

            self.flush_extradata_before(&mut out, &mut out_offset, nalu_type, got_irap);

            if nalu_type == HEVC_NAL_SPS {
                self.sps_seen = true;
            }

            out[out_offset..out_offset + 4].copy_from_slice(&[0, 0, 0, 1]);
            out_offset += 4;
            let mut tmp = vec![0u8; nalu_size as usize];
            let n = gb.get_buffer(&mut tmp);
            out[out_offset..out_offset + n].copy_from_slice(&tmp[..n]);
            out_offset += nalu_size as usize;
        }

        if got_irap {
            self.emit_extradata_type(&mut out, &mut out_offset, HEVC_NAL_SEI_SUFFIX);
        }

        // av_assert1(out_offset == out->size)
        if out_offset != total_out_size {
            return Err(AVERROR_BUG);
        }

        Ok(Some(crate::packet_with_data(&in_pkt, out)))
    }

    fn name(&self) -> &'static str {
        "hevc_mp4toannexb"
    }
}
