//! `evc_frame_merge` bitstream filter
//! (`libavcodec/bsf/evc_frame_merge.c`, release/9.1).
//!
//! Merges length-prefixed EVC NAL units (4-byte prefixes) into access units.
//! The filter parses every NAL unit just far enough to decide whether it
//! starts a new picture (`parse_nal_unit` -> `end_of_access_unit_found`),
//! accumulates the raw NAL units (prefix included) in an access-unit buffer
//! and emits one packet per access unit.
//!
//! The output packet keeps the properties (pts/dts/flags/side data/...) of
//! the first buffered input packet with timestamps, exactly like the C
//! `buffer_pkt` logic.  Remaining bytes of an input packet are discarded when
//! an access unit completes, as upstream does with `av_packet_unref(in)`.
//!
//! The parameter-set / POC machinery is a literal port of
//! `libavcodec/evc_ps.c` and `libavcodec/evc_parse.c` (see
//! [`crate::evc_parser`]).
//!
//! Trait mapping: the C filter pulls input packets and returns
//! `AVERROR(EAGAIN)` when an access unit is not complete yet; here
//! [`BitstreamFilter::filter`] returns `Ok(None)` in that case.  At EOF C
//! flushes a pending access unit from the filter callback; since the trait
//! `flush` cannot return a packet, that final packet is exposed through
//! [`EvcFrameMergeBsf::flush_packet`].

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::AVPacket;
use rustmpeg_util::error::{AV_NOPTS_VALUE, AVERROR_INVALIDDATA};

use crate::evc_parser::{
    EvcParamSets, EvcParserPoc, EvcParserSliceHeader, evc_derive_poc, evc_parse_pps,
    evc_parse_slice_header, evc_parse_sps,
};

const EVC_NALU_LENGTH_PREFIX_SIZE: usize = 4;

// `enum EVCNALUnitType` values used here.
const EVC_NOIDR_NUT: i32 = 0;
const EVC_IDR_NUT: i32 = 1;
const EVC_SPS_NUT: i32 = 24;
const EVC_PPS_NUT: i32 = 25;

/// `evc_read_nal_unit_length` (evc_parse.h): big-endian 32-bit length.
fn evc_read_nal_unit_length(bits: &[u8]) -> u32 {
    crate::rb32(bits)
}

/// `end_of_access_unit_found` (evc_frame_merge.c).
fn end_of_access_unit_found(
    ps: &EvcParamSets,
    sh: &EvcParserSliceHeader,
    poc: &EvcParserPoc,
    nalu_type: i32,
) -> i32 {
    let Some(pps) = ps.pps(sh.slice_pic_parameter_set_id as usize) else {
        // C: av_assert0(sps && pps) - unreachable after a successful parse.
        return 0;
    };
    let Some(sps) = ps.sps(pps.pps_seq_parameter_set_id as usize) else {
        return 0;
    };

    if sps.profile_idc == 0 {
        // BASELINE profile
        if nalu_type == EVC_NOIDR_NUT || nalu_type == EVC_IDR_NUT {
            return 1;
        }
    } else {
        // MAIN profile
        if nalu_type == EVC_NOIDR_NUT {
            if poc.pic_order_cnt_val != poc.prev_pic_order_cnt_val {
                return 1;
            }
        } else if nalu_type == EVC_IDR_NUT {
            return 1;
        }
    }
    0
}

/// The `evc_frame_merge` bitstream filter.
#[derive(Clone, Debug)]
pub struct EvcFrameMergeBsf {
    /// Remaining bytes of the input packet currently being consumed
    /// (`in->data` / `in->size` in C).
    in_data: Vec<u8>,
    /// Properties of the packet `in_data` came from.
    in_props: Option<AVPacket>,
    /// Packets handed to `filter` while a previous packet still had
    /// unconsumed bytes (the C filter would not have fetched them yet).
    pending: std::collections::VecDeque<AVPacket>,
    /// Properties holder of the access unit being assembled.
    buffer_pkt: Option<AVPacket>,
    ps: EvcParamSets,
    poc: EvcParserPoc,
    au_buffer: Vec<u8>,
}

impl Default for EvcFrameMergeBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl EvcFrameMergeBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            in_data: Vec::new(),
            in_props: None,
            pending: std::collections::VecDeque::new(),
            buffer_pkt: None,
            ps: EvcParamSets::default(),
            poc: EvcParserPoc::default(),
            au_buffer: Vec::new(),
        }
    }

    /// `parse_nal_unit`: returns `au_end_found` (0/1) or an error.
    fn parse_nal_unit(&mut self, buf: &[u8]) -> Result<i32, i32> {
        let mut gb = GetBitContext::init_get_bits(buf);

        // forbidden_zero_bit
        if gb.get_bits1() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        // NAL unit header semantic (Table 4): 6-bit type, stored as type+1.
        let nalu_type = gb.get_bits(6) as i32 - 1;
        if !(EVC_NOIDR_NUT..=62).contains(&nalu_type) {
            return Err(AVERROR_INVALIDDATA);
        }

        let tid = gb.get_bits(3);
        gb.skip_bits(5); // nuh_reserved_zero_5bits
        gb.skip_bits(1); // nuh_extension_flag

        match nalu_type {
            EVC_SPS_NUT => {
                evc_parse_sps(&mut gb, &mut self.ps)?;
            }
            EVC_PPS_NUT => {
                evc_parse_pps(&mut gb, &mut self.ps)?;
            }
            EVC_IDR_NUT | EVC_NOIDR_NUT => {
                let mut sh = EvcParserSliceHeader::default();
                evc_parse_slice_header(&mut gb, &mut sh, &self.ps, nalu_type as u32)?;
                evc_derive_poc(&self.ps, &sh, &mut self.poc, nalu_type as u32, tid)?;
                return Ok(end_of_access_unit_found(
                    &self.ps, &sh, &self.poc, nalu_type,
                ));
            }
            // SEI, APS, filler data and everything else: nothing to parse.
            _ => {}
        }

        Ok(0)
    }

    /// Emits the buffered access unit (`av_packet_move_ref(out, buffer_pkt)`
    /// plus the AU payload copy).
    fn emit_access_unit(&mut self) -> AVPacket {
        let data = std::mem::take(&mut self.au_buffer);
        let mut out = self.buffer_pkt.take().unwrap_or_else(|| AVPacket::new(&[]));
        out.buf = Some(rustmpeg_util::AVBuffer::from_bytes(&data));
        out.offset = 0;
        out
    }

    /// Drops the state of a failed filter call (`goto end` with `err < 0`).
    fn drop_state(&mut self) {
        self.in_data.clear();
        self.in_props = None;
        self.buffer_pkt = None;
        self.au_buffer.clear();
    }

    /// Runs the C `while (!au_end_found)` loop, consuming queued packets.
    fn run(&mut self) -> Result<Option<AVPacket>, i32> {
        loop {
            if self.in_data.is_empty() {
                // av_packet_unref(in); ff_bsf_get_packet_ref(bsf, in);
                self.in_props = None;
                let Some(pkt) = self.pending.pop_front() else {
                    return Ok(None); // AVERROR(EAGAIN)
                };
                self.in_data = pkt.data().to_vec();
                self.in_props = Some(pkt.clone());

                // Buffer packets with timestamps (at most one per AU) or any
                // packet if buffer_pkt is empty.
                let in_pts = pkt.pts;
                let buffer_pts = self.buffer_pkt.as_ref().map(|b| b.pts);
                if self.buffer_pkt.is_none()
                    || (in_pts != AV_NOPTS_VALUE && buffer_pts == Some(AV_NOPTS_VALUE))
                {
                    let mut b = pkt;
                    b.buf = None;
                    b.offset = 0;
                    self.buffer_pkt = Some(b);
                }
            }

            // Buffer size is not enough to store the NAL unit 4-byte prefix.
            if self.in_data.len() < EVC_NALU_LENGTH_PREFIX_SIZE {
                return Err(AVERROR_INVALIDDATA);
            }

            let nalu_size = evc_read_nal_unit_length(&self.in_data);
            if nalu_size == 0 || nalu_size > i32::MAX as u32 {
                self.drop_state();
                return Err(AVERROR_INVALIDDATA);
            }

            let nalu_size = nalu_size as usize;
            if self.in_data.len() < nalu_size + EVC_NALU_LENGTH_PREFIX_SIZE {
                self.drop_state();
                return Err(AVERROR_INVALIDDATA);
            }

            let au_end_found = {
                // Copy out of `in_data` so the parameter-set state can be
                // borrowed mutably for the parse.
                let nal = self.in_data[EVC_NALU_LENGTH_PREFIX_SIZE..][..nalu_size].to_vec();
                match self.parse_nal_unit(&nal) {
                    Ok(v) => v,
                    Err(e) => {
                        self.drop_state();
                        return Err(e);
                    }
                }
            };

            let total = nalu_size + EVC_NALU_LENGTH_PREFIX_SIZE;
            self.au_buffer.extend_from_slice(&self.in_data[..total]);
            self.in_data.drain(..total);

            if au_end_found != 0 {
                // av_packet_unref(in): the rest of the input packet is dropped.
                self.in_data.clear();
                self.in_props = None;
                return Ok(Some(self.emit_access_unit()));
            }
        }
    }
}

impl BitstreamFilter for EvcFrameMergeBsf {
    fn init(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        // evc_frame_merge_init: allocates in/buffer_pkt (owned here from the
        // start).
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        self.pending.push_back(packet.clone());
        self.run()
    }

    fn flush(&mut self) {
        // evc_frame_merge_flush: free parameter sets, unref packets, reset
        // the AU buffer.
        self.ps.free();
        self.in_data.clear();
        self.in_props = None;
        self.pending.clear();
        self.buffer_pkt = None;
        self.au_buffer.clear();
        self.poc = EvcParserPoc::default();
    }

    fn name(&self) -> &'static str {
        "evc_frame_merge"
    }
}

impl EvcFrameMergeBsf {
    /// The access unit still buffered at EOF (C breaks out of the loop and
    /// emits it when `ff_bsf_get_packet_ref` returns `AVERROR_EOF` with a
    /// non-empty AU buffer).  Call after the last input packet; `None` when
    /// nothing is pending.
    pub fn flush_packet(&mut self) -> Option<AVPacket> {
        if self.au_buffer.is_empty() {
            return None;
        }
        Some(self.emit_access_unit())
    }
}
