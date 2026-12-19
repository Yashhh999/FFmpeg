//! `sink` bitstream filter (`libavcodec/bsf/sink.c`, release/9.1).
//!
//! Packet sink: the application-facing endpoint of a bitstream filter graph.
//! Packets are queued on the single input link and pulled out with
//! [`SinkBsf::get_packet`], optionally peeking or without requesting more
//! input. Heavily based on `libavfilter/buffersink.c` upstream.
//!
//! # Mapping onto the local filter model
//!
//! The local crate has no `AVBitStreamFilterGraph` (links, activation and the
//! `ff_bsf_graph_run_once` scheduler live in `libavcodec/bsfgraph.c` +
//! `libavcodec/bitstreamfilter.c`). This port keeps everything the filter
//! itself owns:
//!
//! * [`BitstreamFilter::filter`] is `av_bsf_send_packet` on the input link:
//!   a non-empty packet is queued (the link FIFO), an empty one sets the
//!   upstream EOF status (`ff_bsf_link_set_in_status(inlink, AVERROR_EOF, pts)`).
//!   It returns `Ok(None)`: a sink produces no output through the filter path.
//! * [`SinkBsf::get_packet`] is `av_bsf_sink_get_packet`: consume from the
//!   FIFO, acknowledge the input status, honour `AV_BSF_SINK_FLAG_PEEK` and
//!   `AV_BSF_SINK_FLAG_NO_REQUEST`.
//! * [`SinkBsf::activate`] is `activate()`: the warning-limit bookkeeping
//!   (`av_log` is not modelled, but the limit still grows by 10x).
//! * [`SinkBsf::get_time_base`] / [`SinkBsf::get_parameters`] are the C
//!   accessors of the input link's `time_base` / `par`.
//!
//! Documented limit: with no graph attached there is no upstream filter to
//! run, so the request path (`ff_bsf_graph_run_once`, `packet_wanted_out`)
//! is modelled as one empty source round followed by `AVERROR(EAGAIN)`.

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, BitstreamFilter};
use rustmpeg_util::{AVPacket, AVRational, error::AV_NOPTS_VALUE};

/// `AV_BSF_SINK_FLAG_PEEK`: read without removing from the buffer.
pub const AV_BSF_SINK_FLAG_PEEK: i32 = 1 << 0;

/// `AV_BSF_SINK_FLAG_NO_REQUEST`: do not request a packet from the input.
pub const AV_BSF_SINK_FLAG_NO_REQUEST: i32 = 1 << 1;

/// `FFERROR_SOURCE_EMPTY` (`bsf/filters.h`, `FFERRTAG('M','P','T','Y')`).
pub const FFERROR_SOURCE_EMPTY: i32 = rustmpeg_util::error::fferrtag(b'M', b'P', b'T', b'Y');

/// The `sink` bitstream filter.
#[derive(Debug, Clone, Default)]
pub struct SinkBsf {
    /// `BufferSinkContext.warning_limit`.
    warning_limit: u32,
    /// `BufferSinkContext.peeked_pkt`.
    peeked_pkt: Option<AVPacket>,

    /// Input link FIFO (`BitStreamFilterLinkInternal.fifo`).
    fifo: VecDeque<AVPacket>,
    /// `status_in` of the input link.
    status_in: i32,
    /// Timestamp that came with the input status.
    status_in_pts: i64,
    /// `status_out` of the input link (acknowledged by this sink).
    status_out: i32,
    /// `packet_wanted_out` of the input link.
    packet_wanted_out: bool,
    /// Current pts of the link (`update_link_current_pts`).
    current_pts: i64,

    /// Input link time base (`AVBitStreamFilterLink.time_base`).
    time_base: AVRational,
    /// Input link parameters (`AVBitStreamFilterLink.par`).
    par: AVCodecParameters,
}

impl SinkBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            warning_limit: 0,
            peeked_pkt: None,
            fifo: VecDeque::new(),
            status_in: 0,
            status_in_pts: AV_NOPTS_VALUE,
            status_out: 0,
            packet_wanted_out: false,
            current_pts: AV_NOPTS_VALUE,
            time_base: AVRational::new(0, 1),
            par: AVCodecParameters::default(),
        }
    }

    /// Input link time base (`AVBSFContext.time_base_in` of the graph link).
    #[must_use]
    pub fn input_time_base(mut self, time_base: AVRational) -> Self {
        self.time_base = time_base;
        self
    }

    /// `av_bsf_sink_get_time_base`: asserts the activate callback, then
    /// returns the input link's time base.
    #[must_use]
    pub fn get_time_base(&self) -> AVRational {
        self.time_base
    }

    /// `av_bsf_sink_get_parameters`: the input link's codec parameters.
    #[must_use]
    pub fn get_parameters(&self) -> &AVCodecParameters {
        &self.par
    }

    /// Number of queued packets (`ff_bsf_inlink_queued_packets`).
    #[must_use]
    pub fn queued_packets(&self) -> usize {
        self.fifo.len()
    }

    /// Current `warning_limit` value (multiplied by 10 whenever it is hit).
    #[must_use]
    pub fn warning_limit(&self) -> u32 {
        self.warning_limit
    }

    /// `ff_bsf_link_set_in_status` on the input link (upstream status change;
    /// `AVERROR_EOF` from a finished input).
    pub fn set_input_status(&mut self, status: i32, pts: i64) {
        if self.status_in == status {
            return;
        }
        self.status_in = status;
        self.status_in_pts = pts;
        self.packet_wanted_out = false;
    }

    /// `activate()`: warn (and raise the limit) when too many packets queue up.
    /// The `av_log` warning itself is not modelled.
    pub fn activate(&mut self) {
        if self.warning_limit != 0 && self.fifo.len() >= self.warning_limit as usize {
            self.warning_limit *= 10;
        }
    }

    /// `return_or_keep_packet`.
    fn return_or_keep_packet(&mut self, pkt: AVPacket, flags: i32) -> AVPacket {
        if flags & AV_BSF_SINK_FLAG_PEEK != 0 {
            self.peeked_pkt = Some(pkt.clone());
            pkt
        } else {
            self.peeked_pkt = None;
            pkt
        }
    }

    /// `ff_bsf_inlink_acknowledge_status`: returns the acknowledged status
    /// (0 when there is nothing to acknowledge).
    fn acknowledge_status(&mut self) -> i32 {
        if !self.fifo.is_empty() {
            return 0;
        }
        if self.status_out != 0 {
            return self.status_out;
        }
        if self.status_in == 0 {
            return 0;
        }
        self.status_out = self.status_in;
        if self.status_in_pts != AV_NOPTS_VALUE {
            self.current_pts = self.status_in_pts;
        }
        self.status_out
    }

    /// `av_bsf_sink_get_packet`.
    ///
    /// # Errors
    ///
    /// `AVERROR(EAGAIN)` when no packet is queued (after the request path),
    /// or the acknowledged input status (normally `AVERROR_EOF`).
    pub fn get_packet(&mut self, flags: i32) -> Result<AVPacket, i32> {
        if let Some(pkt) = self.peeked_pkt.take() {
            return Ok(self.return_or_keep_packet(pkt, flags));
        }

        let mut buffersrc_empty = false;
        let mut graph_runs = 0u32;

        loop {
            // ff_bsf_inlink_consume_packet
            if let Some(pkt) = self.fifo.pop_front() {
                if pkt.pts != AV_NOPTS_VALUE {
                    self.current_pts = pkt.pts;
                }
                return Ok(self.return_or_keep_packet(pkt, flags));
            }

            // ff_bsf_inlink_acknowledge_status
            let status = self.acknowledge_status();
            if status != 0 {
                return Err(status);
            }

            if flags & AV_BSF_SINK_FLAG_NO_REQUEST != 0 {
                return Err(AVERROR_EAGAIN);
            }

            if self.packet_wanted_out {
                // ff_bsf_graph_run_once with no graph attached: the upstream
                // source has nothing to give, so the first run reports
                // FFERROR_SOURCE_EMPTY and the next one AVERROR(EAGAIN).
                let ret = if graph_runs == 0 {
                    FFERROR_SOURCE_EMPTY
                } else {
                    AVERROR_EAGAIN
                };
                graph_runs += 1;
                if ret == FFERROR_SOURCE_EMPTY {
                    buffersrc_empty = true;
                } else if ret == AVERROR_EAGAIN {
                    if buffersrc_empty {
                        return Err(ret);
                    }
                    // ff_bsf_inlink_request_packet
                    self.packet_wanted_out = true;
                } else {
                    return Err(ret);
                }
            } else {
                // ff_bsf_inlink_request_packet
                self.packet_wanted_out = true;
            }
        }
    }
}

impl BitstreamFilter for SinkBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = par.clone();
        // init(): s->warning_limit = 100.
        self.warning_limit = 100;
        Ok(())
    }

    /// `av_bsf_send_packet` on the sink input: queue a packet or record EOF.
    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        if packet.buf.is_none() && packet.side_data.is_empty() {
            self.set_input_status(rustmpeg_util::error::AVERROR_EOF, self.current_pts);
            return Ok(None);
        }
        self.fifo.push_back(packet.clone());
        self.activate();
        Ok(None)
    }

    /// `av_bsf_flush` on the sink: drop the queued packets, the peeked packet
    /// and the link status (`uninit` frees `peeked_pkt`).
    fn flush(&mut self) {
        self.fifo.clear();
        self.peeked_pkt = None;
        self.status_in = 0;
        self.status_out = 0;
        self.status_in_pts = AV_NOPTS_VALUE;
        self.packet_wanted_out = false;
        self.current_pts = AV_NOPTS_VALUE;
    }

    fn name(&self) -> &'static str {
        "sink"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AVMEDIA_TYPE_VIDEO};
    use rustmpeg_util::error::AVERROR_EOF;

    fn par() -> AVCodecParameters {
        AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264)
    }

    fn pkt(pts: i64, data: &[u8]) -> AVPacket {
        let mut p = AVPacket::new(data);
        p.pts = pts;
        p.dts = pts;
        p.duration = 10;
        p
    }

    #[test]
    fn get_packet_consumes_and_peeks() {
        let mut sink = SinkBsf::new().input_time_base(AVRational::new(1, 1000));
        sink.init(&par()).unwrap();
        assert_eq!(sink.warning_limit(), 100);
        assert_eq!(sink.get_time_base(), AVRational::new(1, 1000));
        assert_eq!(sink.get_parameters().codec_id, AV_CODEC_ID_H264);

        assert!(sink.filter(&pkt(0, b"a")).unwrap().is_none());
        assert!(sink.filter(&pkt(10, b"b")).unwrap().is_none());
        assert_eq!(sink.queued_packets(), 2);
        assert_eq!(sink.get_packet(0).unwrap().data(), b"a");
        // PEEK returns it and keeps it
        assert_eq!(sink.get_packet(AV_BSF_SINK_FLAG_PEEK).unwrap().data(), b"b");
        assert_eq!(sink.get_packet(0).unwrap().data(), b"b");
        assert_eq!(sink.get_packet(0).unwrap_err(), AVERROR_EAGAIN);

        // upstream EOF
        let empty = rustmpeg_codec_core::packet::av_packet_alloc();
        assert!(sink.filter(&empty).unwrap().is_none());
        assert_eq!(sink.get_packet(0).unwrap_err(), AVERROR_EOF);
        assert_eq!(sink.get_packet(0).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn no_request_returns_eagain() {
        let mut sink = SinkBsf::new();
        sink.init(&par()).unwrap();
        assert_eq!(
            sink.get_packet(AV_BSF_SINK_FLAG_NO_REQUEST).unwrap_err(),
            AVERROR_EAGAIN
        );
    }

    #[test]
    fn warning_limit_grows_by_ten() {
        let mut sink = SinkBsf::new();
        sink.init(&par()).unwrap();
        for i in 0..100 {
            sink.filter(&pkt(i, b"x")).unwrap();
        }
        // activate() runs on every queued packet: the 100th hit the limit.
        assert_eq!(sink.warning_limit(), 1000);
        sink.activate();
        assert_eq!(sink.warning_limit(), 1000);
    }

    #[test]
    fn flush_drops_queued_and_peeked() {
        let mut sink = SinkBsf::new();
        sink.init(&par()).unwrap();
        sink.filter(&pkt(0, b"a")).unwrap();
        assert_eq!(sink.get_packet(AV_BSF_SINK_FLAG_PEEK).unwrap().data(), b"a");
        sink.flush();
        assert_eq!(sink.queued_packets(), 0);
        assert_eq!(sink.get_packet(0).unwrap_err(), AVERROR_EAGAIN);
    }
}
