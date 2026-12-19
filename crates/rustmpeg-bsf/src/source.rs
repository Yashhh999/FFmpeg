//! `source` bitstream filter (`libavcodec/bsf/source.c`, release/9.1).
//!
//! Packet source: the application-facing endpoint that feeds a bitstream
//! filter graph. Packets are added with [`SourceBsf::add_packet`], the stream
//! is closed with [`SourceBsf::close`], and downstream consumers pull the
//! queued packets. Heavily based on `libavfilter/buffersrc.c` upstream.
//!
//! # Mapping onto the local filter model
//!
//! The local crate has no `AVBitStreamFilterGraph`, so this port keeps the
//! state the filter itself owns:
//!
//! * [`SourceBsf::add_packet`] is `av_bsf_source_add_packet` (flags
//!   [`AV_BSF_SOURCE_FLAG_PUSH`] / [`AV_BSF_SOURCE_FLAG_KEEP_REF`] included),
//!   [`SourceBsf::close`] is `av_bsf_source_close`, [`SourceBsf::get_status`]
//!   is `av_bsf_source_get_status` and [`SourceBsf::activate`] is `activate`.
//! * The output link FIFO is the packet queue: packets are appended exactly
//!   like `ff_bsf_filter_packet()` does, and a downstream `av_bsf_receive_packet`
//!   is [`SourceBsf::receive_packet`].
//! * [`BitstreamFilter::filter`] is the downstream packet API: it feeds the
//!   packet through `add_packet` (an empty packet closes the source) and
//!   returns the next queued packet.
//! * `av_bsf_source_parameters_set` has no separate entry point here: the
//!   shared trait hands the stream parameters to `init`, which stores them
//!   (a later [`SourceBsf::parameters_set`] call still overrides them).
//! * `config_props` only copies the time base and parameters onto the output
//!   link; [`SourceBsf::output_time_base`] / [`SourceBsf::output_parameters`]
//!   expose the same values.
//!
//! Documented limits: the graph scheduler (`ff_bsf_graph_run_once`, used by
//! `push_packet` and `activate`) is not modelled - pushing is a no-op and a
//! failed request just counts up `nb_failed_requests`. `av_log` output is not
//! modelled either.

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, BitstreamFilter};
use rustmpeg_util::{
    AVPacket, AVRational,
    error::{AV_NOPTS_VALUE, AVERROR_EOF},
};

/// `AV_BSF_SOURCE_FLAG_PUSH`: immediately push the packet to the output.
pub const AV_BSF_SOURCE_FLAG_PUSH: i32 = 1 << 0;

/// `AV_BSF_SOURCE_FLAG_KEEP_REF`: keep a reference to the packet.
pub const AV_BSF_SOURCE_FLAG_KEEP_REF: i32 = 1 << 1;

/// `FFERROR_SOURCE_EMPTY` (`bsf/filters.h`, `FFERRTAG('M','P','T','Y')`).
pub const FFERROR_SOURCE_EMPTY: i32 = rustmpeg_util::error::fferrtag(b'M', b'P', b'T', b'Y');

/// `AVERROR(EOF)`: upstream's `av_bsf_source_get_status` returns this
/// positive sentinel (`EOF` is stdio's -1, so `AVERROR(EOF) == 1` on
/// platforms with positive errno values) rather than `AVERROR_EOF`.
pub const AVERROR_POSIX_EOF: i32 = 1;

/// The `source` bitstream filter.
#[derive(Debug, Clone)]
pub struct SourceBsf {
    /// `SourceContext.par`.
    par: AVCodecParameters,
    /// `SourceContext.time_base` option.
    time_base: AVRational,

    /// `SourceContext.nb_failed_requests`.
    nb_failed_requests: u32,
    /// `SourceContext.warning_limit`.
    warning_limit: u32,
    /// `SourceContext.eof`.
    eof: bool,
    /// `SourceContext.last_pts`.
    last_pts: i64,

    /// Output link FIFO.
    fifo: VecDeque<AVPacket>,
    /// `status_in` of the output link (`ff_bsf_link_set_in_status`).
    status_in: i32,
    /// Timestamp that came with the output link status.
    status_in_pts: i64,
    /// `packet_wanted_out` of the output link.
    packet_wanted_out: bool,
    /// Current pts of the link.
    current_pts: i64,
}

impl Default for SourceBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl SourceBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            par: AVCodecParameters::default(),
            time_base: AVRational::new(0, 1),
            nb_failed_requests: 0,
            warning_limit: 0,
            eof: false,
            last_pts: 0,
            fifo: VecDeque::new(),
            status_in: 0,
            status_in_pts: AV_NOPTS_VALUE,
            packet_wanted_out: false,
            current_pts: AV_NOPTS_VALUE,
        }
    }

    /// `time_base` option (default `0/1`, invalid until set).
    #[must_use]
    pub fn time_base(mut self, time_base: AVRational) -> Self {
        self.time_base = time_base;
        self
    }

    /// `av_bsf_source_parameters_set`: copy the stream parameters.
    ///
    /// # Errors
    ///
    /// Never fails in Rust (`avcodec_parameters_copy` only fails on
    /// allocation); the `Result` mirrors the C signature.
    pub fn parameters_set(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // avcodec_parameters_copy(): a deep copy that cannot fail in Rust.
        self.par = par.clone();
        Ok(())
    }

    /// Output link time base (`config_props`: `link->time_base = c->time_base`).
    #[must_use]
    pub fn output_time_base(&self) -> AVRational {
        self.time_base
    }

    /// Output link parameters (`config_props` copies `c->par` to the link).
    #[must_use]
    pub fn output_parameters(&self) -> &AVCodecParameters {
        &self.par
    }

    /// `ff_bsf_source_get_nb_failed_requests`.
    #[must_use]
    pub fn nb_failed_requests(&self) -> u32 {
        self.nb_failed_requests
    }

    /// `SourceContext.warning_limit` (multiplied by 10 whenever it is hit).
    #[must_use]
    pub fn warning_limit(&self) -> u32 {
        self.warning_limit
    }

    /// Number of queued output packets.
    #[must_use]
    pub fn queued_packets(&self) -> usize {
        self.fifo.len()
    }

    /// `ff_bsf_link_set_in_status` on the output link.
    fn set_in_status(&mut self, status: i32, pts: i64) {
        if self.status_in == status {
            return;
        }
        self.status_in = status;
        self.status_in_pts = pts;
        self.packet_wanted_out = false;
    }

    /// `av_bsf_source_close`: close the source after EOF.
    ///
    /// # Errors
    ///
    /// Never fails (the C function always returns 0); the `Result` mirrors
    /// the C signature.
    pub fn close(&mut self, pts: i64, _flags: i32) -> Result<(), i32> {
        self.eof = true;
        self.set_in_status(AVERROR_EOF, pts);
        Ok(())
    }

    /// `av_bsf_source_get_status`: `AVERROR(EOF)` (the positive 1 sentinel,
    /// see [`AVERROR_POSIX_EOF`]) once closed or when the downstream filter
    /// stopped accepting data.
    pub fn get_status(&mut self) -> i32 {
        if !self.eof && self.status_in != 0 {
            self.eof = true;
        }
        if self.eof { AVERROR_POSIX_EOF } else { 0 }
    }

    /// `push_packet`: run the graph until it would block. With no graph
    /// attached there is nothing to run.
    // The C function returns `int`; the port keeps the signature so the
    // call site stays literal even though no graph means no error path.
    #[allow(clippy::unnecessary_wraps)]
    fn run_graph_until_blocked() -> Result<(), i32> {
        Ok(())
    }

    /// `av_bsf_source_add_packet`: add a packet (or NULL to mark EOF).
    ///
    /// The packet is moved into the source unless
    /// [`AV_BSF_SOURCE_FLAG_KEEP_REF`] is set; on error it is not touched
    /// (the caller keeps ownership in the Rust signature).
    ///
    /// # Errors
    ///
    /// `AVERROR_EOF` when the source is already closed.
    pub fn add_packet(&mut self, pkt: Option<AVPacket>, flags: i32) -> Result<(), i32> {
        self.nb_failed_requests = 0;

        let pkt = match pkt {
            Some(pkt) if pkt.buf.is_some() || !pkt.side_data.is_empty() => pkt,
            // av_bsf_source_close(ctx, s->last_pts, flags)
            _ => return self.close(self.last_pts, flags),
        };

        if self.eof {
            return Err(AVERROR_EOF);
        }

        // s->last_pts = pkt->pts + pkt->duration; (C signed overflow is
        // undefined; wrapping matches the two's complement result.)
        self.last_pts = pkt.pts.wrapping_add(pkt.duration);

        let copy = if flags & AV_BSF_SOURCE_FLAG_KEEP_REF != 0 {
            pkt.clone()
        } else {
            pkt
        };

        // ff_bsf_filter_packet(ctx->outputs[0], copy): queue the packet on
        // the output link (the graph's max_buffered_packets limit has no
        // standalone equivalent here).
        self.fifo.push_back(copy);

        if flags & AV_BSF_SOURCE_FLAG_PUSH != 0 {
            Self::run_graph_until_blocked()?;
        }

        if self.warning_limit != 0 && self.fifo.len() >= self.warning_limit as usize {
            self.warning_limit *= 10;
        }

        Ok(())
    }

    /// Downstream receive: pop one output packet, `AVERROR(EAGAIN)` while the
    /// source is still open, `AVERROR_EOF` after [`SourceBsf::close`].
    ///
    /// # Errors
    ///
    /// `AVERROR(EAGAIN)` when the queue is empty and the source is open,
    /// `AVERROR_EOF` (the output link status) after it was closed.
    pub fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        if let Some(pkt) = self.fifo.pop_front() {
            if pkt.pts != AV_NOPTS_VALUE {
                self.current_pts = pkt.pts;
            }
            return Ok(pkt);
        }
        if self.status_in != 0 {
            return Err(self.status_in);
        }
        Err(AVERROR_EAGAIN)
    }

    /// `activate`: forward a closed output downstream, or report that the
    /// source has nothing to give (counting a failed request).
    pub fn activate(&mut self) -> i32 {
        if !self.eof && self.status_in != 0 {
            self.eof = true;
            return 0;
        }
        if self.eof {
            self.set_in_status(AVERROR_EOF, self.last_pts);
            return 0;
        }
        self.nb_failed_requests += 1;
        FFERROR_SOURCE_EMPTY
    }
}

impl BitstreamFilter for SourceBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // av_q2d(c->time_base) <= 0 -> AVERROR(EINVAL)
        if self.time_base.q2d() <= 0.0 {
            return Err(rustmpeg_util::error::averror(22));
        }
        self.par = par.clone();
        self.warning_limit = 100;
        Ok(())
    }

    /// Feed a packet through `add_packet` and return the next queued output
    /// (an empty packet closes the source).
    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        if packet.buf.is_none() && packet.side_data.is_empty() {
            self.add_packet(None, 0)?;
        } else {
            self.add_packet(Some(packet.clone()), 0)?;
        }
        match self.receive_packet() {
            Ok(pkt) => Ok(Some(pkt)),
            Err(e) if e == AVERROR_EAGAIN => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// `av_bsf_flush`: reset the link status, the queued packets and EOF.
    fn flush(&mut self) {
        self.fifo.clear();
        self.eof = false;
        self.status_in = 0;
        self.status_in_pts = AV_NOPTS_VALUE;
        self.packet_wanted_out = false;
        self.current_pts = AV_NOPTS_VALUE;
        self.nb_failed_requests = 0;
    }

    fn name(&self) -> &'static str {
        "source"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AAC, AVMEDIA_TYPE_AUDIO};
    use rustmpeg_util::error::averror;

    fn par() -> AVCodecParameters {
        let mut p = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
        p.sample_rate = 48000;
        p
    }

    fn pkt(pts: i64, data: &[u8]) -> AVPacket {
        let mut p = AVPacket::new(data);
        p.pts = pts;
        p.dts = pts;
        p.duration = 10;
        p
    }

    #[test]
    fn invalid_time_base_is_rejected() {
        let mut src = SourceBsf::new();
        assert_eq!(src.init(&par()).unwrap_err(), averror(22));
        let mut src = SourceBsf::new().time_base(AVRational::new(1, 48000));
        src.init(&par()).unwrap();
        assert_eq!(src.output_time_base(), AVRational::new(1, 48000));
        assert_eq!(src.output_parameters().codec_id, AV_CODEC_ID_AAC);
    }

    #[test]
    fn add_receive_close() {
        let mut src = SourceBsf::new().time_base(AVRational::new(1, 1000));
        src.init(&par()).unwrap();
        assert_eq!(src.warning_limit(), 100);
        assert_eq!(src.receive_packet().unwrap_err(), AVERROR_EAGAIN);

        src.add_packet(Some(pkt(0, b"a")), 0).unwrap();
        src.add_packet(Some(pkt(10, b"b")), AV_BSF_SOURCE_FLAG_KEEP_REF)
            .unwrap();
        assert_eq!(src.receive_packet().unwrap().data(), b"a");
        assert_eq!(src.receive_packet().unwrap().data(), b"b");
        assert_eq!(src.receive_packet().unwrap_err(), AVERROR_EAGAIN);

        src.close(20, 0).unwrap();
        assert_eq!(src.receive_packet().unwrap_err(), AVERROR_EOF);
        assert_eq!(
            src.add_packet(Some(pkt(30, b"c")), 0).unwrap_err(),
            AVERROR_EOF
        );
        assert_eq!(src.get_status(), AVERROR_POSIX_EOF);
    }

    #[test]
    fn activate_counts_failed_requests() {
        let mut src = SourceBsf::new().time_base(AVRational::new(1, 1000));
        src.init(&par()).unwrap();
        assert_eq!(src.activate(), FFERROR_SOURCE_EMPTY);
        assert_eq!(src.nb_failed_requests(), 1);
        src.add_packet(Some(pkt(0, b"a")), 0).unwrap();
        assert_eq!(src.nb_failed_requests(), 0);
        src.close(10, 0).unwrap();
        assert_eq!(src.activate(), 0);
    }

    #[test]
    fn filter_feeds_and_returns() {
        let mut src = SourceBsf::new().time_base(AVRational::new(1, 1000));
        src.init(&par()).unwrap();
        let out = src.filter(&pkt(0, b"a")).unwrap().unwrap();
        assert_eq!(out.data(), b"a");
        let empty = rustmpeg_codec_core::packet::av_packet_alloc();
        assert_eq!(src.filter(&empty).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn parameters_set_overrides() {
        let mut src = SourceBsf::new().time_base(AVRational::new(1, 1000));
        src.init(&par()).unwrap();
        let mut other = par();
        other.sample_rate = 44100;
        src.parameters_set(&other).unwrap();
        assert_eq!(src.output_parameters().sample_rate, 44100);
    }
}
