//! `h264_mp4toannexb` bitstream filter
//! (`libavcodec/bsf/h264_mp4toannexb.c`, release/9.1).
//!
//! Converts length-prefixed AVCC/MP4 samples (with `avcC` extradata) into an
//! Annex B byte stream:
//!
//! * `avcC` parsing: `nal_length_size = (extradata[4] & 3) + 1`, SPS units
//!   (count `extradata[5] & 0x1f`), then PPS units. SPS/PPS are stored with
//!   four-byte start codes and become the output extradata.
//! * Before the main conversion the packet is scanned for in-band SPS/PPS,
//!   which replace the stored parameter sets (`h264_mp4toannexb_filter_ps`).
//! * The conversion runs twice: once counting, once copying (upstream's
//!   `for (j = 0; j < 2; j++)` loop). Start codes are 4 bytes for in-band
//!   NAL units (and for the first out-of-band unit) and 3 bytes otherwise.
//! * SPS/PPS are prepended before IDR slices (and buffering-period SEI) when
//!   they have not been seen in-band, exactly per the C state machine.
//! * `AV_PKT_DATA_NEW_EXTRADATA` side data whose first byte is 1 is parsed as
//!   a new `avcC` record and removed from the packet.
//!
//! release/9.1 has no `extradata` option and no dts/pts shift quirk (those
//! existed in older FFmpeg releases); packet properties are copied verbatim.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    error::{AVERROR_BUG, AVERROR_INVALIDDATA},
    AVPacket,
};

use crate::{rb24, rb32, ByteReader, AV_PKT_DATA_NEW_EXTRADATA};

const H264_NAL_SLICE: u8 = 1;
const H264_NAL_IDR_SLICE: u8 = 5;
const H264_NAL_SEI: u8 = 6;
const H264_NAL_SPS: u8 = 7;
const H264_NAL_PPS: u8 = 8;

const SEI_TYPE_BUFFERING_PERIOD: u8 = 0;

/// `AV_INPUT_BUFFER_PADDING_SIZE` used by the C code's size assertions.
const PADDING: usize = crate::AV_INPUT_BUFFER_PADDING_SIZE;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PsSource {
    OutOfBand,
    None,
    InBand,
}

/// `count_or_copy`.
fn count_or_copy(
    out: &mut Vec<u8>,
    out_size: &mut u64,
    data: &[u8],
    ps: PsSource,
    copy: bool,
) {
    let start_code_size: usize = if ps == PsSource::OutOfBand {
        // start code already present in out-of-band ps data
        0
    } else if ps == PsSource::InBand || *out_size == 0 {
        4
    } else {
        3
    };

    if copy {
        let base = out.len();
        out.resize(base + start_code_size + data.len(), 0);
        if start_code_size == 4 {
            out[base..base + 4].copy_from_slice(&[0, 0, 0, 1]);
        } else if start_code_size != 0 {
            out[base] = 0;
            out[base + 1] = 0;
            out[base + 2] = 1;
        }
        out[base + start_code_size..].copy_from_slice(data);
    }
    *out_size += start_code_size as u64 + data.len() as u64;
}

/// `h264_mp4toannexb_save_ps`.
fn save_ps(dst: &mut Vec<u8>, nal: &[u8], first: bool) {
    if first {
        dst.clear();
    }
    dst.extend_from_slice(&[0, 0, 0, 1]);
    dst.extend_from_slice(nal);
}

/// The `h264_mp4toannexb` bitstream filter.
#[derive(Debug, Default, Clone)]
pub struct H264Mp4ToAnnexBBsf {
    sps: Vec<u8>,
    pps: Vec<u8>,
    length_size: u8,
    new_idr: u8,
    idr_sps_seen: u8,
    idr_pps_seen: u8,
    extradata_parsed: bool,
    extradata_out: Vec<u8>,
}

impl H264Mp4ToAnnexBBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `AVBSFContext.par_out.extradata` after `init` (the Annex B SPS/PPS
    /// stream when the input had `avcC` extradata, the input extradata
    /// otherwise).
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }

    /// `h264_extradata_to_annexb`. `update_par_out` mirrors the C
    /// `out_extradata != NULL` argument: only `init` updates `par_out`;
    /// the side-data path passes NULL.
    fn extradata_to_annexb(&mut self, extradata: &[u8], update_par_out: bool) -> Result<(), i32> {
        if extradata.len() < 7 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = ByteReader::new(extradata);
        gb.skipu(4);

        // retrieve length coded size
        let length_size = (gb.get_byteu() & 0x3) + 1;

        // retrieve sps and pps unit(s)
        let mut unit_nb = gb.get_byteu() & 0x1f; // number of sps unit(s)

        let mut total_size: u32 = 0;
        let mut out: Vec<u8> = Vec::new();
        let mut sps_done: u8 = 0;
        let mut pps_offset: usize = 0;

        // Emulation of the C `goto pps` / `while (unit_nb--)` structure: the
        // `pps:` label is executed at the end of every loop iteration and once
        // directly when there are no SPS units.
        let mut first = true;
        loop {
            let mut ran_body = false;
            if first {
                first = false;
                if unit_nb == 0 {
                    // goto pps
                } else {
                    unit_nb -= 1;
                    ran_body = true;
                }
            } else if unit_nb == 0 {
                break;
            } else {
                unit_nb -= 1;
                ran_body = true;
            }

            if ran_body {
                let unit_size = u32::from(gb.get_be16u());
                total_size = total_size.wrapping_add(unit_size + 4);
                // av_assert1(total_size <= INT_MAX - padding): C aborts on
                // malformed input; we return an error instead of panicking.
                if total_size > i32::MAX as u32 - PADDING as u32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if gb.bytes_left() < i64::from(unit_size) + i64::from(u8::from(sps_done == 0)) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let total = total_size as usize;
                out.resize(total, 0);
                let base = total - unit_size as usize - 4;
                out[base..base + 4].copy_from_slice(&[0, 0, 0, 1]);
                let mut unit = vec![0u8; unit_size as usize];
                gb.get_bufferu(&mut unit);
                out[base + 4..base + 4 + unit_size as usize].copy_from_slice(&unit);
            }

            // pps: if (!unit_nb && !sps_done++)
            if unit_nb == 0 {
                let old = sps_done;
                sps_done = sps_done.wrapping_add(1);
                if old == 0 {
                    unit_nb = gb.get_byteu(); // number of pps unit(s)
                    pps_offset = total_size as usize;
                }
            }
        }

        if pps_offset != 0 {
            self.sps = out[..pps_offset].to_vec();
        }
        if pps_offset < total_size as usize {
            self.pps = out[pps_offset..total_size as usize].to_vec();
        }

        if update_par_out {
            self.extradata_out = out[..total_size as usize].to_vec();
        }
        self.length_size = length_size;
        self.new_idr = 1;
        self.idr_sps_seen = 0;
        self.idr_pps_seen = 0;
        self.extradata_parsed = true;
        Ok(())
    }

    /// `h264_mp4toannexb_filter_ps`: collect in-band SPS/PPS.
    fn filter_ps(&mut self, data: &[u8]) -> Result<(), i32> {
        let mut gb = ByteReader::new(data);
        let mut sps_count = 0u32;
        let mut pps_count = 0u32;
        loop {
            let mut nal_size: u32 = 0;
            for _ in 0..self.length_size {
                nal_size = (nal_size << 8) | u32::from(gb.get_byteu());
            }
            if i64::from(nal_size) > gb.bytes_left() {
                return Err(AVERROR_INVALIDDATA);
            }
            if nal_size != 0 {
                let start = gb.tell();
                let unit_type = data[start] & 0x1f;
                let nal = &data[start..start + nal_size as usize];
                if unit_type == H264_NAL_SPS {
                    save_ps(&mut self.sps, nal, sps_count == 0);
                    sps_count += 1;
                } else if unit_type == H264_NAL_PPS {
                    save_ps(&mut self.pps, nal, pps_count == 0);
                    pps_count += 1;
                }
                gb.skipu(nal_size as usize);
            }
            if !(gb.bytes_left() > 0) {
                break;
            }
        }
        Ok(())
    }
}

impl BitstreamFilter for H264Mp4ToAnnexBBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_H264 {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }
        // par_out starts as a copy of par_in (av_bsf_init).
        self.extradata_out = par.extradata.clone();
        let extra = &par.extradata;
        if extra.is_empty()
            || (extra.len() >= 3 && rb24(extra) == 1)
            || (extra.len() >= 4 && rb32(extra) == 1)
        {
            // The input looks like it is Annex B already.
            return Ok(());
        }
        self.extradata_to_annexb(&par.extradata.clone(), true)
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut in_pkt = packet.clone();

        if let Some(extradata) = crate::get_side_data(&in_pkt, AV_PKT_DATA_NEW_EXTRADATA) {
            if extradata.first() == Some(&1) {
                let ext = extradata.to_vec();
                self.extradata_to_annexb(&ext, false)?;
                crate::remove_side_data(&mut in_pkt, AV_PKT_DATA_NEW_EXTRADATA);
            }
        }

        // nothing to filter
        if !self.extradata_parsed {
            return Ok(Some(in_pkt));
        }

        let data = in_pkt.data().to_vec();
        self.filter_ps(&data)?;

        let mut out_size_alloc: u64 = 0;
        let mut out_final: Vec<u8> = Vec::new();
        // C keeps `new_idr/sps_seen/pps_seen` across the two passes and only
        // stores them back into the context after the loop.
        let mut new_idr_final = self.new_idr;
        let mut sps_seen_final = self.idr_sps_seen;
        let mut pps_seen_final = self.idr_pps_seen;

        for j in 0..2 {
            let mut new_idr = self.new_idr;
            let mut sps_seen = self.idr_sps_seen;
            let mut pps_seen = self.idr_pps_seen;
            let mut out_size: u64 = 0;
            let mut out: Vec<u8> = Vec::new();
            let mut gb = ByteReader::new(&data);

            loop {
                let mut nal_size: u32 = 0;
                for _ in 0..self.length_size {
                    nal_size = (nal_size << 8) | u32::from(gb.get_byteu());
                }
                if i64::from(nal_size) > gb.bytes_left() {
                    return Err(AVERROR_INVALIDDATA);
                }
                if nal_size != 0 {
                    let start = gb.tell();
                    let unit_type = data[start] & 0x1f;
                    let next_byte = data.get(start + 1).copied().unwrap_or(0);
                    let nal = &data[start..start + nal_size as usize];
                    let copy = j == 1;

                    if unit_type == H264_NAL_SPS {
                        sps_seen = 1;
                        new_idr = 1;
                    } else if unit_type == H264_NAL_PPS {
                        pps_seen = 1;
                        new_idr = 1;
                        // if SPS has not been seen yet, prepend the AVCC one
                        if sps_seen == 0 && !self.sps.is_empty() {
                            count_or_copy(&mut out, &mut out_size, &self.sps, PsSource::OutOfBand, copy);
                            sps_seen = 1;
                        }
                    }

                    // New IDR following an IDR: check first_mb_in_slice.
                    if new_idr == 0 && unit_type == H264_NAL_IDR_SLICE && (next_byte & 0x80) != 0
                    {
                        new_idr = 1;
                    }

                    // Buffering period SEI without corresponding sps/pps.
                    if unit_type == H264_NAL_SEI
                        && next_byte == SEI_TYPE_BUFFERING_PERIOD
                        && sps_seen == 0
                        && pps_seen == 0
                    {
                        if !self.sps.is_empty() {
                            count_or_copy(&mut out, &mut out_size, &self.sps, PsSource::OutOfBand, copy);
                            sps_seen = 1;
                        }
                        if !self.pps.is_empty() {
                            count_or_copy(&mut out, &mut out_size, &self.pps, PsSource::OutOfBand, copy);
                            pps_seen = 1;
                        }
                    }

                    if new_idr != 0 && unit_type == H264_NAL_IDR_SLICE && sps_seen == 0 && pps_seen == 0
                    {
                        if !self.sps.is_empty() {
                            count_or_copy(&mut out, &mut out_size, &self.sps, PsSource::OutOfBand, copy);
                        }
                        if !self.pps.is_empty() {
                            count_or_copy(&mut out, &mut out_size, &self.pps, PsSource::OutOfBand, copy);
                        }
                        new_idr = 0;
                    } else if new_idr != 0
                        && unit_type == H264_NAL_IDR_SLICE
                        && sps_seen != 0
                        && pps_seen == 0
                        && !self.pps.is_empty()
                    {
                        count_or_copy(&mut out, &mut out_size, &self.pps, PsSource::OutOfBand, copy);
                    }

                    let ps = if unit_type == H264_NAL_SPS || unit_type == H264_NAL_PPS {
                        PsSource::InBand
                    } else {
                        PsSource::None
                    };
                    count_or_copy(&mut out, &mut out_size, nal, ps, copy);
                    if unit_type == H264_NAL_SLICE {
                        new_idr = 1;
                        sps_seen = 0;
                        pps_seen = 0;
                    }
                    gb.skipu(nal_size as usize);
                }
                if !(gb.bytes_left() > 0) {
                    break;
                }
            }

            if j == 0 {
                if out_size > i32::MAX as u64 - PADDING as u64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                out_size_alloc = out_size;
                out_final = Vec::with_capacity(out_size as usize);
            } else {
                // av_assert1(out_size == opkt->size)
                if out_size != out_size_alloc {
                    return Err(AVERROR_BUG);
                }
                out_final = out;
            }

            new_idr_final = new_idr;
            sps_seen_final = sps_seen;
            pps_seen_final = pps_seen;
        }

        self.new_idr = new_idr_final;
        self.idr_sps_seen = sps_seen_final;
        self.idr_pps_seen = pps_seen_final;

        Ok(Some(crate::packet_with_data(&in_pkt, out_final)))
    }

    fn flush(&mut self) {
        // h264_mp4toannexb_flush
        self.idr_sps_seen = 0;
        self.idr_pps_seen = 0;
        self.new_idr = u8::from(self.extradata_parsed);
    }

    fn name(&self) -> &'static str {
        "h264_mp4toannexb"
    }
}
