//! `av1_frame_merge` bitstream filter
//! (`libavcodec/bsf/av1_frame_merge.c`, release/9.1).
//!
//! Merges consecutive AV1 packets into Temporal Units: OBUs of the input
//! packets are accumulated until a packet starting with a Temporal
//! Delimiter OBU closes the current unit, which is then emitted.  The
//! emitted packet takes its payload from the assembled Temporal Unit and its
//! properties (timestamps, flags, ...) from the buffered packet: the first
//! packet of the unit that carried a timestamp, or the first packet when
//! none did (so positions are preserved for the raw OBU demuxer).
//!
//! Errors reproduced from C: a packet without OBUs, more than `MAX_TU_OBUS`
//! OBUs in a packet or a Temporal Unit, a first packet that does not start
//! with a Temporal Delimiter (unless a unit is already buffered), and a
//! Temporal Delimiter in the middle of a packet are all
//! `AVERROR_INVALIDDATA`.
//!
//! The C `ff_cbs_write_packet` re-serialises every OBU of the Temporal Unit
//! (OBU header with a size field, payload via the CBS syntax writer).  Here
//! the units keep their raw payload: the CBS round trip is the identity for
//! valid streams (verified against the oracle), and only the OBU header is
//! re-emitted (always with a size field), exactly like the C writer.
//!
//! Documented limits: the output CBS context checks (e.g. "no sequence
//! header available" while writing a frame header that was never preceded by
//! one) are not reproduced because the writer keeps the payloads raw.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AV1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{BitstreamFilter, AVERROR_EAGAIN};
use rustmpeg_util::{error::AVERROR_INVALIDDATA, AVPacket, AVERROR_EOF};

use crate::av1_cbs::{split_fragment, write_unit, Av1Cbs, Av1Unit, AV1_OBU_TEMPORAL_DELIMITER};

/// `MAX_TU_OBUS` (`av1_frame_merge.c`).
const MAX_TU_OBUS: usize = 1 << 16;

/// One `CodedBitstreamFragment` (a list of units).
#[derive(Default)]
struct Fragment {
    units: Vec<Av1Unit>,
}

impl Fragment {
    fn reset(&mut self) {
        self.units.clear();
    }
}

/// The `av1_frame_merge` bitstream filter.
pub struct Av1FrameMergeBsf {
    frag: [Fragment; 2],
    idx: usize,
    /// `AV1FMergeContext.in` (only alive during one call).
    in_pkt: Option<AVPacket>,
    /// `AV1FMergeContext.pkt` (`buffer_pkt`).
    buffer_pkt: Option<AVPacket>,
    input_cbs: Av1Cbs,
}

impl Default for Av1FrameMergeBsf {
    fn default() -> Self {
        Self::new()
    }
}

/// `ff_cbs_write_packet` in raw-payload form: every OBU is re-emitted with
/// its header (size field forced) and its payload.
fn write_units(units: &[Av1Unit]) -> Result<Vec<u8>, i32> {
    let mut data = Vec::new();
    for unit in units {
        data.extend_from_slice(&write_unit(unit, None)?);
    }
    Ok(data)
}

impl Av1FrameMergeBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            frag: [Fragment::default(), Fragment::default()],
            idx: 0,
            in_pkt: None,
            buffer_pkt: None,
            input_cbs: Av1Cbs::default(),
        }
    }

    /// Pulls queued outputs after end of input (the C flush loop); returns
    /// `Ok(None)` once nothing is left.
    pub fn drain(&mut self) -> Result<Option<AVPacket>, i32> {
        match self.next_output(None) {
            Err(e) if e == AVERROR_EAGAIN || e == AVERROR_EOF => Ok(None),
            other => other,
        }
    }

    /// `av1_frame_merge_flush`.
    fn flush_state(&mut self) {
        self.frag[0].reset();
        self.frag[1].reset();
        self.in_pkt = None;
        self.buffer_pkt = None;
    }

    /// `ff_bsf_get_packet_ref` + `ff_cbs_write_packet` + the buffer swap at
    /// the `eof:` label.
    fn write_and_buffer(&mut self, in_pkt: Option<&AVPacket>) -> Result<Option<AVPacket>, i32> {
        let units = std::mem::take(&mut self.frag[self.idx ^ 1].units);
        let data = match write_units(&units) {
            Ok(d) => d,
            Err(e) => {
                // fail: err < 0 && err != AVERROR(EAGAIN) -> flush
                self.flush_state();
                return Err(e);
            }
        };
        let buffer = self.buffer_pkt.take().unwrap_or_else(|| AVPacket::new(&[]));
        let out = crate::packet_with_data(&buffer, data);
        // Swap fragment index.
        self.idx ^= 1;
        // !buffer_pkt->data (it was moved into out): buffer_pkt = in.
        self.buffer_pkt = in_pkt.cloned();
        self.frag[self.idx].reset();
        Ok(Some(out))
    }

    /// `if (!buffer_pkt->data || (in->pts != NOPTS && buffer_pkt->pts == NOPTS))`
    /// buffer the packet, else drop it.
    fn buffer_or_drop(&mut self, in_pkt: &AVPacket) {
        let replace = match &self.buffer_pkt {
            None => true,
            Some(b) => {
                in_pkt.pts != rustmpeg_util::error::AV_NOPTS_VALUE
                    && b.pts == rustmpeg_util::error::AV_NOPTS_VALUE
            }
        };
        if replace {
            self.buffer_pkt = Some(in_pkt.clone());
        }
    }

    /// One iteration of `av1_frame_merge_filter`.  `input` is the next packet
    /// or `None` at end of stream.
    fn next_output(&mut self, input: Option<AVPacket>) -> Result<Option<AVPacket>, i32> {
        if let Some(p) = input {
            self.in_pkt = Some(p);
        }
        let in_pkt = self.in_pkt.take();

        // err = ff_bsf_get_packet_ref(bsf, in);
        let Some(in_pkt) = in_pkt else {
            if self.frag[self.idx ^ 1].units.is_empty() {
                return Err(AVERROR_EOF);
            }
            // if (err == AVERROR_EOF && tu->nb_units > 0) goto eof;
            return self.write_and_buffer(None);
        };

        // err = ff_cbs_read_packet(ctx->input, frag, in);
        let units = match split_fragment(in_pkt.data(), false) {
            Ok(u) => u,
            Err(e) => {
                self.flush_state();
                return Err(e);
            }
        };
        for unit in &units {
            if let Err(e) = self.input_cbs.read_unit(unit) {
                self.flush_state();
                return Err(e);
            }
        }
        // The units live in frag[idx] (C keeps them there across calls).
        self.frag[self.idx].units = units;

        if self.frag[self.idx].units.is_empty() {
            self.flush_state();
            return Err(AVERROR_INVALIDDATA);
        }
        if self.frag[self.idx].units.len() > MAX_TU_OBUS {
            self.flush_state();
            return Err(AVERROR_INVALIDDATA);
        }
        if self.frag[self.idx ^ 1].units.is_empty()
            && self.frag[self.idx].units[0].type_ != AV1_OBU_TEMPORAL_DELIMITER
        {
            self.flush_state();
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 1..self.frag[self.idx].units.len() {
            if self.frag[self.idx].units[i].type_ == AV1_OBU_TEMPORAL_DELIMITER {
                self.flush_state();
                return Err(AVERROR_INVALIDDATA);
            }
        }

        if !self.frag[self.idx ^ 1].units.is_empty()
            && self.frag[self.idx].units[0].type_ == AV1_OBU_TEMPORAL_DELIMITER
        {
            // goto eof
            return self.write_and_buffer(Some(&in_pkt));
        }

        if self.frag[self.idx ^ 1].units.len() + self.frag[self.idx].units.len() > MAX_TU_OBUS {
            self.flush_state();
            return Err(AVERROR_INVALIDDATA);
        }
        let units = std::mem::take(&mut self.frag[self.idx].units);
        self.frag[self.idx ^ 1].units.extend(units);

        // err = AVERROR(EAGAIN); then the buffer code and fragment reset.
        self.buffer_or_drop(&in_pkt);
        self.frag[self.idx].reset();
        Err(AVERROR_EAGAIN)
    }
}

impl BitstreamFilter for Av1FrameMergeBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_AV1 {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        self.next_output(Some(packet.clone()))
    }

    fn flush(&mut self) {
        self.flush_state();
    }

    fn name(&self) -> &'static str {
        "av1_frame_merge"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;

    fn init(bsf: &mut Av1FrameMergeBsf) {
        bsf.init(&AVCodecParameters::new(0, AV_CODEC_ID_AV1))
            .unwrap();
    }

    #[test]
    fn first_packet_must_start_with_td() {
        let mut bsf = Av1FrameMergeBsf::new();
        init(&mut bsf);
        // A padding OBU is a valid OBU but not a Temporal Delimiter.
        let err = bsf
            .filter(&AVPacket::new(&[0x7A, 0x02, 0x01, 0x80]))
            .unwrap_err();
        assert_eq!(err, AVERROR_INVALIDDATA);
    }

    #[test]
    fn td_in_the_middle_is_rejected() {
        let mut bsf = Av1FrameMergeBsf::new();
        init(&mut bsf);
        // TD, TD in one packet.
        let err = bsf
            .filter(&AVPacket::new(&[0x12, 0x00, 0x12, 0x00]))
            .unwrap_err();
        assert_eq!(err, AVERROR_INVALIDDATA);
    }

    #[test]
    fn wrong_codec_is_rejected() {
        let mut bsf = Av1FrameMergeBsf::new();
        let p = AVCodecParameters::new(0, AV_CODEC_ID_H264);
        assert_eq!(bsf.init(&p), Err(rustmpeg_util::error::averror(22)));
    }
}
