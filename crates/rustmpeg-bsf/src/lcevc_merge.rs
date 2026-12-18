//! `lcevc_merge` bitstream filter
//! (`libavcodec/bsf/lcevc_merge.c`, release/9.1).
//!
//! Merges an LCEVC enhancement stream into its base stream: every output
//! packet is the base packet carrying the enhancement payload as
//! `AV_PKT_DATA_LCEVC` side data (`libavcodec/packet.h` value 37).
//!
//! * When the enhancement stream has no NAL-length-prefixed configuration
//!   (`nal_length_size == 0`, e.g. Annex B extradata starting with 0) or the
//!   packet is not longer than the length field, the enhancement payload is
//!   copied verbatim into the side data.
//! * Otherwise every length-prefixed NAL of the enhancement packet is
//!   rewritten as an Annex B NAL: 4-byte start code `00 00 00 01` followed by
//!   the NAL payload.  A malformed NAL size (zero, larger than the remaining
//!   bytes, truncated length field) leaves the base packet untouched, without
//!   side data, exactly like the C error paths.
//!
//! `nal_length_size` comes from the enhancement input parameters in
//! [`LcevcMergeBsf::config_enhancement`] (`(extradata[4] >> 6) + 1` when
//! `extradata_size > 4 && extradata[0]`), exactly like `config_enhancement`.
//!
//! This is a dual-input filter: the two input links are modelled by
//! [`LcevcMergeBsf::push_packet`] / [`LcevcMergeBsf::push_status`] on the
//! [`crate::packetsync::PacketSync`] state machine ported from
//! `libavcodec/bsf/packetsync.c`.  [`LcevcMergeBsf::configure`] is
//! `config_output` and returns the output time base, and
//! [`LcevcMergeBsf::activate`] runs one activation, returning the packet
//! emitted by the filter (if any).
//!
//! The single-input [`BitstreamFilter`] implementation treats its packets as
//! the base input and returns `AVERROR(EAGAIN)` unless an output packet is
//! ready; enhancement packets must be queued through the dual-input API.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, BitstreamFilter};
use rustmpeg_util::{AVPacket, AVRational};

use crate::packetsync::{self, PacketSync};
use crate::side_data::AV_PKT_DATA_LCEVC;

/// Input index of the base stream (`lcevc_merge_inputs[0]`).
pub const INPUT_BASE: usize = 0;
/// Input index of the enhancement stream (`lcevc_merge_inputs[1]`).
pub const INPUT_ENHANCEMENT: usize = 1;

/// `get_nalsize` (`libavcodec/h2645_parse.h`): reads a big-endian NAL length
/// at `buf[*buf_index..]`, advancing `buf_index` by `nal_length_size`.
/// Returns `AVERROR_INVALIDDATA` on a truncated length field or an invalid
/// size (the C code uses the same error for both paths).
// The casts mirror the C `int`/`unsigned` arithmetic of the original: the
// buffer size is an `int` and the size field wraps like `(unsigned)nalsize`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn get_nalsize(nal_length_size: usize, buf: &[u8], buf_size: i32, buf_index: &mut usize) -> i32 {
    if *buf_index as i64 >= i64::from(buf_size) - nal_length_size as i64 {
        // The end of the buffer is reached.
        return rustmpeg_util::error::AVERROR_INVALIDDATA;
    }
    let mut nalsize: u32 = 0;
    for _ in 0..nal_length_size {
        nalsize = (nalsize << 8) | u32::from(buf.get(*buf_index).copied().unwrap_or(0));
        *buf_index += 1;
    }
    let nalsize = nalsize as i32;
    if nalsize <= 0 || i64::from(nalsize) > i64::from(buf_size) - *buf_index as i64 {
        return rustmpeg_util::error::AVERROR_INVALIDDATA;
    }
    nalsize
}

/// `lcevc_merge_packets`: returns the base packet, with the enhancement
/// payload attached as `AV_PKT_DATA_LCEVC` side data when one is available.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn merge_packets(base: &mut AVPacket, enhancement: Option<&AVPacket>, nal_length_size: usize) {
    let Some(enhancement) = enhancement else {
        return;
    };
    let data = enhancement.data();

    if nal_length_size != 0 && data.len() > nal_length_size {
        // First pass: validate every NAL and compute the output size.
        let mut bc = 0usize;
        let mut size: usize = 0;
        loop {
            let mut i = 0usize;
            let nal_size = get_nalsize(
                nal_length_size,
                &data[bc..],
                (data.len() - bc) as i32,
                &mut i,
            );
            if nal_size < 0 {
                return;
            }
            if nal_size > i32::MAX - 4 {
                return;
            }
            size = size.wrapping_add(nal_size as usize + 4);
            let nal_size = nal_size as usize + i;
            if nal_size > data.len() - bc {
                return;
            }
            bc += nal_size;
            if data.len() - bc == 0 {
                break;
            }
        }

        // Second pass: write 4-byte start codes and the NAL payloads.
        let mut out = Vec::with_capacity(size);
        bc = 0;
        loop {
            let mut i = 0usize;
            let nal_size = get_nalsize(
                nal_length_size,
                &data[bc..],
                (data.len() - bc) as i32,
                &mut i,
            ) as usize;
            bc += i;
            out.extend_from_slice(&1u32.to_be_bytes()); // start code
            out.extend_from_slice(&data[bc..bc + nal_size]);
            bc += nal_size;
            if data.len() - bc == 0 {
                break;
            }
        }
        base.side_data.push((AV_PKT_DATA_LCEVC, out));
    } else {
        base.side_data.push((AV_PKT_DATA_LCEVC, data.to_vec()));
    }
}

/// The `lcevc_merge` bitstream filter.
#[derive(Debug, Clone)]
pub struct LcevcMergeBsf {
    ps: PacketSync,
    /// `LCEVCMergeContext.nal_length_size`.
    nal_length_size: usize,
    /// Time bases of the two inputs (`ff_packetsync_init_dualinput`).
    base_tb: AVRational,
    enhancement_tb: AVRational,
    configured: bool,
    /// `AVBSFContext.time_base_out` (`outlink->time_base = ps.time_base`).
    time_base_out: AVRational,
}

impl Default for LcevcMergeBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl LcevcMergeBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ps: PacketSync::new(2),
            nal_length_size: 0,
            base_tb: AVRational::new(0, 1),
            enhancement_tb: AVRational::new(0, 1),
            configured: false,
            time_base_out: AVRational::new(0, 1),
        }
    }

    /// `config_enhancement`: derive `nal_length_size` from the enhancement
    /// input codec parameters.
    pub fn config_enhancement(&mut self, par: &AVCodecParameters) {
        if par.extradata.len() > 4 && par.extradata[0] != 0 {
            self.nal_length_size = (usize::from(par.extradata[4]) >> 6) + 1;
        }
    }

    /// `eof_action` option (`endall` = 0, `pass` = 1; default `pass`).
    #[must_use]
    pub fn eof_action(mut self, value: i32) -> Self {
        self.ps.opt_eof_action = value;
        self
    }

    /// `ts_sync_mode` option (`default` = 0, `nearest` = 1; default
    /// `default`).
    #[must_use]
    pub fn ts_sync_mode(mut self, value: i32) -> Self {
        self.ps.ts_sync_mode = value;
        self
    }

    /// `config_output` + `ff_packetsync_init_dualinput` +
    /// `ff_packetsync_configure`.  Returns the output time base.
    ///
    /// # Errors
    /// `AVERROR(EINVAL)` when no input provides a usable time base
    /// (`ff_packetsync_configure`).
    pub fn configure(
        &mut self,
        base_tb: AVRational,
        enhancement_tb: AVRational,
    ) -> Result<AVRational, i32> {
        self.base_tb = base_tb;
        self.enhancement_tb = enhancement_tb;
        self.ps.init_dualinput(base_tb, enhancement_tb);
        let ret = self.ps.configure();
        // C sets outlink->time_base regardless of the configure result.
        self.time_base_out = self.ps.time_base;
        self.configured = true;
        ret?;
        Ok(self.time_base_out)
    }

    /// `AVBSFContext.time_base_out`.
    #[must_use]
    pub fn time_base_out(&self) -> AVRational {
        self.time_base_out
    }

    /// Queue a packet on one of the two input links.
    pub fn push_packet(&mut self, input: usize, pkt: AVPacket) {
        self.ps.push_packet(input, pkt);
    }

    /// Signal an end status on one of the two input links
    /// (`ff_bsf_inlink_acknowledge_status`).
    pub fn push_status(&mut self, input: usize, status: i32, pts: i64) {
        self.ps.push_status(input, status, pts);
    }

    /// One `ff_packetsync_activate` run: returns the packet emitted by the
    /// merge event, or `None` when the filter is waiting for input or at EOF.
    ///
    /// # Errors
    /// Errors from the packet sync state machine (`FFERROR_BSF_NOT_READY`
    /// when no output is wanted, or an error from the merge event).
    pub fn activate(&mut self) -> Result<Option<AVPacket>, i32> {
        let out_tb = self.time_base_out;
        let nal_length_size = self.nal_length_size;
        let mut produced = None;
        self.ps.activate(|fs| {
            let (mut base, enhancement) = fs.dualinput_get(out_tb)?;
            merge_packets(&mut base, enhancement.as_ref(), nal_length_size);
            produced = Some(base);
            Ok(())
        })?;
        Ok(produced)
    }

    /// Runs activations until the filter stops producing packets.
    ///
    /// # Errors
    /// See [`LcevcMergeBsf::activate`].
    pub fn drain(&mut self) -> Result<Vec<AVPacket>, i32> {
        let mut out = Vec::new();
        while let Some(pkt) = self.activate()? {
            out.push(pkt);
        }
        Ok(out)
    }

    /// `av_bsf_flush` for this filter: drops the queued packets and the sync
    /// state, keeping the input time bases and options.
    pub fn flush_state(&mut self) {
        let eof_action = self.ps.opt_eof_action;
        let ts_sync_mode = self.ps.ts_sync_mode;
        self.ps = PacketSync::new(2);
        self.ps.opt_eof_action = eof_action;
        self.ps.ts_sync_mode = ts_sync_mode;
        if self.configured {
            self.ps.init_dualinput(self.base_tb, self.enhancement_tb);
            let _ = self.ps.configure();
            self.time_base_out = self.ps.time_base;
        }
    }
}

impl BitstreamFilter for LcevcMergeBsf {
    fn init(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        // The base input pad has no codec constraints; the enhancement pad is
        // restricted to LCEVC by the C graph framework.
        self.flush_state();
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        self.push_packet(INPUT_BASE, packet.clone());
        match self.activate()? {
            Some(pkt) => Ok(Some(pkt)),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.flush_state();
    }

    fn name(&self) -> &'static str {
        "lcevc_merge"
    }
}

/// `eof_action` values (`packetsync.h`).
pub mod eof_action {
    pub use crate::packetsync::eof_action::{ENDALL, PASS};
}

/// `ts_sync_mode` values (`packetsync.h`).
pub mod ts_sync_mode {
    pub use crate::packetsync::ts_sync_mode::{DEFAULT, NEAREST};
}

/// `AV_PKT_DATA_LCEVC` side data type (re-export for callers).
pub const LCEVC_SIDE_DATA: i32 = AV_PKT_DATA_LCEVC;

/// `AVERROR_EOF` (re-export used by dual-input drivers).
pub const EOF_STATUS: i32 = rustmpeg_util::error::AVERROR_EOF;

/// `packetsync` state constants (re-export for drivers inspecting the state).
pub mod state {
    pub use crate::packetsync::sync_state::{BOF, EOF, RUN};
}

/// `FFERROR_BSF_NOT_READY` (returned by `activate` when no output is
/// wanted).
pub const FFERROR_BSF_NOT_READY: i32 = packetsync::FFERROR_BSF_NOT_READY;

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_LCEVC, AVMEDIA_TYPE_VIDEO};
    use rustmpeg_util::error::AV_NOPTS_VALUE;

    fn par(extradata: &[u8]) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_LCEVC);
        p.extradata = extradata.to_vec();
        p
    }

    fn pkt(data: &[u8], pts: i64) -> AVPacket {
        let mut p = AVPacket::new(data);
        p.pts = pts;
        p.dts = pts;
        p
    }

    fn run_pair(
        bsf: &mut LcevcMergeBsf,
        base: &[AVPacket],
        enh: &[AVPacket],
        tb: AVRational,
    ) -> Vec<AVPacket> {
        bsf.configure(tb, tb).unwrap();
        for (i, p) in base.iter().enumerate() {
            bsf.push_packet(INPUT_BASE, p.clone());
            if let Some(e) = enh.get(i) {
                bsf.push_packet(INPUT_ENHANCEMENT, e.clone());
            }
        }
        bsf.push_status(INPUT_BASE, EOF_STATUS, AV_NOPTS_VALUE);
        bsf.push_status(INPUT_ENHANCEMENT, EOF_STATUS, AV_NOPTS_VALUE);
        bsf.drain().unwrap()
    }

    #[test]
    fn raw_copy_without_nal_length_size() {
        let mut bsf = LcevcMergeBsf::new();
        // Annex B extradata: first byte 0 -> nal_length_size stays 0.
        bsf.config_enhancement(&par(&[0, 0, 0, 1, 0x78]));
        assert_eq!(bsf.nal_length_size, 0);
        let base = [pkt(b"BASEPKT", 10)];
        let enh = [pkt(&[0xAA, 0xBB], 10)];
        let out = run_pair(&mut bsf, &base, &enh, AVRational::new(1, 1000));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data(), b"BASEPKT");
        assert_eq!(
            out[0].side_data,
            vec![(AV_PKT_DATA_LCEVC, vec![0xAA, 0xBB])]
        );
        assert_eq!(out[0].pts, 10);
    }

    #[test]
    fn nal_length_prefixed_is_converted_to_annexb() {
        // LVCC extradata: version 1, byte 4 top bits 11 -> nal_length_size 4.
        let mut bsf = LcevcMergeBsf::new();
        bsf.config_enhancement(&par(&[1, 0, 0, 0, 0xC0, 0, 0, 0]));
        assert_eq!(bsf.nal_length_size, 4);
        // Two NALs: 00 00 00 02 AB CD and 00 00 00 01 EF.
        let enh_data = [0, 0, 0, 2, 0xAB, 0xCD, 0, 0, 0, 1, 0xEF];
        let base = [pkt(b"B", 0)];
        let enh = [pkt(&enh_data, 0)];
        let out = run_pair(&mut bsf, &base, &enh, AVRational::new(1, 1000));
        assert_eq!(
            out[0].side_data,
            vec![(
                AV_PKT_DATA_LCEVC,
                vec![0, 0, 0, 1, 0xAB, 0xCD, 0, 0, 0, 1, 0xEF]
            )]
        );
    }

    #[test]
    fn malformed_nal_size_leaves_base_untouched() {
        let mut bsf = LcevcMergeBsf::new();
        bsf.config_enhancement(&par(&[1, 0, 0, 0, 0xC0]));
        // Declared NAL size 5 with only 2 bytes left.
        let enh_data = [0, 0, 0, 5, 0xAB, 0xCD];
        let base = [pkt(b"B", 0)];
        let enh = [pkt(&enh_data, 0)];
        let out = run_pair(&mut bsf, &base, &enh, AVRational::new(1, 1000));
        assert_eq!(out[0].side_data, vec![]);
        assert_eq!(out[0].data(), b"B");
    }

    #[test]
    fn zero_nal_size_leaves_base_untouched() {
        let mut bsf = LcevcMergeBsf::new();
        bsf.config_enhancement(&par(&[1, 0, 0, 0, 0xC0]));
        let enh_data = [0, 0, 0, 0, 0xAB, 0xCD];
        let base = [pkt(b"B", 0)];
        let enh = [pkt(&enh_data, 0)];
        let out = run_pair(&mut bsf, &base, &enh, AVRational::new(1, 1000));
        assert_eq!(out[0].side_data, vec![]);
    }

    #[test]
    fn packet_not_longer_than_length_field_is_copied_raw() {
        let mut bsf = LcevcMergeBsf::new();
        bsf.config_enhancement(&par(&[1, 0, 0, 0, 0xC0]));
        let base = [pkt(b"B", 0)];
        let enh = [pkt(&[0, 0, 0, 1], 0)]; // size == nal_length_size
        let out = run_pair(&mut bsf, &base, &enh, AVRational::new(1, 1000));
        assert_eq!(
            out[0].side_data,
            vec![(AV_PKT_DATA_LCEVC, vec![0, 0, 0, 1])]
        );
    }

    #[test]
    fn base_without_enhancement_passes_through() {
        let mut bsf = LcevcMergeBsf::new();
        let base = [pkt(b"B0", 0), pkt(b"B1", 1)];
        let enh = [pkt(&[0xAA], 0)];
        let out = run_pair(&mut bsf, &base, &enh, AVRational::new(1, 1000));
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].side_data.len(), 1);
        assert_eq!(out[1].side_data.len(), 0);
    }

    #[test]
    fn wrong_codec_is_not_checked_on_the_base_input() {
        // The base pad has no codec constraints in C.
        let mut bsf = LcevcMergeBsf::new();
        bsf.init(&AVCodecParameters::new(
            AVMEDIA_TYPE_VIDEO,
            AV_CODEC_ID_H264,
        ))
        .unwrap();
    }
}
