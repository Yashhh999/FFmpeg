//! `packetsync` packet synchronization helper
//! (`libavcodec/bsf/packetsync.c` + `packetsync.h`, release/9.1).
//!
//! In C this is not a registered bitstream filter: it is a helper API used by
//! multi-input bitstream filters (`lcevc_merge` is its only user in 9.1) to
//! align the packets of several inputs on a single timeline.  The C code
//! consumes packets from `AVBitStreamFilterLink`s; here the links are
//! modelled as FIFO queues plus an optional end status, so the state machine
//! can be driven directly.
//!
//! Ported: `ff_packetsync_init` / `_configure` / `_activate` /
//! `_get_packet` / `_uninit`, `ff_packetsync_init_dualinput` and
//! `ff_packetsync_dualinput_get[_writable]`, plus the static helpers
//! `packetsync_advance`, `packetsync_sync_level_update`, `packetsync_eof`,
//! `packetsync_inject_packet`, `packetsync_inject_status`,
//! `packetsync_pts_extrapolate` and `consume_from_fifos`.
//!
//! `ff_packetsync_preinit` (AVOption defaults) is folded into
//! [`PacketSync::new`]: `eof_action = pass`, `ts_sync_mode = default`.
//! The C `on_event` callback of `ff_packetsync_activate` is the closure passed
//! to [`PacketSync::activate`].

use std::collections::VecDeque;

use rustmpeg_util::{
    error::{AVERROR_EOF, AV_NOPTS_VALUE},
    mathematics::{av_rescale_q, av_rescale_rnd_raw, AvRounding},
    AVPacket, AVRational,
};

/// `EOFAction`.
pub mod eof_action {
    pub const ENDALL: i32 = 0;
    pub const PASS: i32 = 1;
}

/// `FFPacketTSSyncMode`.
pub mod ts_sync_mode {
    pub const DEFAULT: i32 = 0;
    pub const NEAREST: i32 = 1;
}

/// `FFPacketSyncExtMode`.
pub mod ext_mode {
    pub const STOP: i32 = 0;
    pub const NULL: i32 = 1;
}

/// The `STATE_*` values of `packetsync.c`.
pub mod sync_state {
    pub const BOF: u8 = 0;
    pub const RUN: u8 = 1;
    pub const EOF: u8 = 2;
}

/// `FFERROR_BSF_NOT_READY` (`libavcodec/bsf/filters.h`).
pub const FFERROR_BSF_NOT_READY: i32 = rustmpeg_util::fferrtag(b'N', b'R', b'D', b'Y');

/// `FFPacketSyncIn`.
#[derive(Clone, Debug)]
pub struct PacketSyncIn {
    /// Extrapolation mode for timestamps before the first packet.
    pub before: i32,
    /// Extrapolation mode for timestamps after the last packet.
    pub after: i32,
    /// Time base for the incoming packets.
    pub time_base: AVRational,
    /// Current packet, may be `None` before the first one or after EOF.
    pub pkt: Option<AVPacket>,
    /// Next packet, for internal use.
    pub pkt_next: Option<AVPacket>,
    /// PTS of the current packet.
    pub pts: i64,
    /// PTS of the next packet, for internal use.
    pub pts_next: i64,
    /// Boolean flagging the next packet, for internal use.
    pub have_next: u8,
    /// State: before first, in stream or after EOF, for internal use.
    pub state: u8,
    /// Synchronization level.
    pub sync: u32,
    /// Timestamp synchronization mode.
    pub ts_mode: i32,
}

impl Default for PacketSyncIn {
    fn default() -> Self {
        Self {
            before: 0,
            after: 0,
            time_base: AVRational::new(0, 1),
            pkt: None,
            pkt_next: None,
            pts: AV_NOPTS_VALUE,
            pts_next: AV_NOPTS_VALUE,
            have_next: 0,
            state: sync_state::BOF,
            sync: 0,
            ts_mode: ts_sync_mode::DEFAULT,
        }
    }
}

/// `FFPacketSync`.
#[derive(Clone, Debug)]
pub struct PacketSync {
    /// Number of input streams.
    pub nb_in: usize,
    /// Time base for the output events.
    pub time_base: AVRational,
    /// Timestamp of the current event.
    pub pts: i64,
    /// Synchronization level: only inputs with the same sync level are sync
    /// sources.
    pub sync_level: u32,
    /// Flag indicating that a packet event is ready.
    pub pkt_ready: bool,
    /// Flag indicating that output has reached EOF.
    pub eof: bool,
    /// Input stream structures.
    pub in_: Vec<PacketSyncIn>,
    /// `eof_action` option.
    pub opt_eof_action: i32,
    /// `ts_sync_mode` option.
    pub ts_sync_mode: i32,

    /// Input link packet FIFOs (`ff_bsf_inlink_consume_packet`).
    fifo: Vec<VecDeque<AVPacket>>,
    /// Input link statuses (`ff_bsf_inlink_acknowledge_status`).
    status: Vec<Option<(i32, i64)>>,
    /// Inputs requested to produce a packet (`ff_bsf_inlink_request_packet`).
    pub requested: Vec<bool>,
    /// Output link status (`ff_bsf_outlink_get_status` / set status).
    pub output_status: Option<(i32, i64)>,
    /// `ff_bsf_outlink_packet_wanted` for the single output.
    pub output_wanted: bool,
}

impl PacketSync {
    /// `ff_packetsync_init` (with the `ff_packetsync_preinit` defaults).
    #[must_use]
    pub fn new(nb_in: usize) -> Self {
        Self {
            nb_in,
            time_base: AVRational::new(0, 1),
            pts: AV_NOPTS_VALUE,
            sync_level: 0,
            pkt_ready: false,
            eof: false,
            in_: vec![PacketSyncIn::default(); nb_in],
            opt_eof_action: eof_action::PASS,
            ts_sync_mode: ts_sync_mode::DEFAULT,
            fifo: vec![VecDeque::new(); nb_in],
            status: vec![None; nb_in],
            requested: vec![false; nb_in],
            output_status: None,
            output_wanted: true,
        }
    }

    /// Queue a packet on an input link.
    pub fn push_packet(&mut self, input: usize, pkt: AVPacket) {
        self.fifo[input].push_back(pkt);
    }

    /// Signal an end status on an input link (`status` + timestamp).
    pub fn push_status(&mut self, input: usize, status: i32, pts: i64) {
        self.status[input] = Some((status, pts));
    }

    /// `packetsync_eof`.
    fn sync_eof(&mut self, pts: i64) {
        self.eof = true;
        self.pkt_ready = false;
        self.output_status = Some((AVERROR_EOF, pts));
    }

    /// `packetsync_sync_level_update`.
    fn sync_level_update(&mut self, eof_pts: i64) {
        let mut level = 0u32;

        for i in 0..self.nb_in {
            if self.in_[i].state != sync_state::EOF {
                level = level.max(self.in_[i].sync);
            }
        }
        // C asserts level <= sync_level; the initial sync_level is UINT_MAX.
        if level < self.sync_level {
            // "Sync level %u"
        }
        if self.ts_sync_mode > ts_sync_mode::DEFAULT {
            for i in 0..self.nb_in {
                self.in_[i].ts_mode = if self.in_[i].sync < level {
                    self.ts_sync_mode
                } else {
                    ts_sync_mode::DEFAULT
                };
            }
        }
        if level != 0 {
            self.sync_level = level;
        } else {
            self.sync_eof(eof_pts);
        }
    }

    /// `ff_packetsync_configure`.
    pub fn configure(&mut self) -> Result<(), i32> {
        for i in 1..self.nb_in {
            self.in_[i].after = ext_mode::NULL;
            self.in_[i].sync = 0;
        }
        if self.opt_eof_action == eof_action::ENDALL {
            for i in 0..self.nb_in {
                self.in_[i].after = ext_mode::STOP;
            }
        }

        if self.time_base.num == 0 {
            for i in 0..self.nb_in {
                if self.in_[i].sync != 0 {
                    if self.time_base.num != 0 {
                        self.time_base = rustmpeg_util::av_gcd_q(
                            self.time_base,
                            self.in_[i].time_base,
                            1_000_000 / 2,
                            AVRational::new(1, 1_000_000),
                        );
                    } else {
                        self.time_base = self.in_[i].time_base;
                    }
                }
            }
            if self.time_base.num == 0 {
                // "Impossible to set time base"
                return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
            }
        }

        for i in 0..self.nb_in {
            self.in_[i].pts = AV_NOPTS_VALUE;
            self.in_[i].pts_next = AV_NOPTS_VALUE;
        }
        self.sync_level = u32::MAX;
        self.sync_level_update(AV_NOPTS_VALUE);

        Ok(())
    }

    /// `packetsync_pts_extrapolate`: `pts + 1`.
    fn pts_extrapolate(&self, _input: usize, pts: i64) -> i64 {
        pts + 1
    }

    /// `packetsync_inject_packet`.
    fn inject_packet(&mut self, input: usize, mut pkt: AVPacket) {
        debug_assert!(self.in_[input].have_next == 0);
        let rnd = AvRounding::NearInf.as_i32() | AvRounding::PASS_MINMAX;
        let in_tb = self.in_[input].time_base;
        let out_tb = self.time_base;
        let pts = av_rescale_rnd_raw(
            pkt.pts,
            i64::from(in_tb.num) * i64::from(out_tb.den),
            i64::from(in_tb.den) * i64::from(out_tb.num),
            rnd,
        );
        pkt.pts = pts;
        self.in_[input].pkt_next = Some(pkt);
        self.in_[input].pts_next = pts;
        self.in_[input].have_next = 1;
    }

    /// `packetsync_inject_status`.
    fn inject_status(&mut self, input: usize, status: i32, eof_pts: i64) {
        debug_assert!(self.in_[input].have_next == 0);
        self.in_[input].sync = 0;
        self.sync_level_update(if status == AVERROR_EOF {
            eof_pts
        } else {
            AV_NOPTS_VALUE
        });
        self.in_[input].pkt_next = None;
        self.in_[input].pts_next = if self.in_[input].state != sync_state::RUN {
            i64::MAX
        } else {
            self.pts_extrapolate(input, self.in_[input].pts)
        };
        self.in_[input].have_next = 1;
    }

    /// `consume_from_fifos`: `Ok(true)` when every active input has a packet,
    /// `Ok(false)` when waiting for input, an error otherwise.
    fn consume_from_fifos(&mut self) -> Result<bool, i32> {
        let mut nb_active = 0usize;
        let mut nb_miss = 0usize;

        for i in 0..self.nb_in {
            if self.in_[i].have_next != 0 || self.in_[i].state == sync_state::EOF {
                continue;
            }
            nb_active += 1;
            if let Some(pkt) = self.fifo[i].pop_front() {
                self.inject_packet(i, pkt);
            } else if let Some((status, pts)) = self.status[i] {
                self.inject_status(i, status, pts);
            } else {
                nb_miss += 1;
            }
        }
        if nb_miss != 0 {
            if nb_miss == nb_active && !self.output_wanted {
                return Err(FFERROR_BSF_NOT_READY);
            }
            for i in 0..self.nb_in {
                if self.in_[i].have_next == 0 && self.in_[i].state != sync_state::EOF {
                    self.requested[i] = true;
                }
            }
            return Ok(false);
        }
        Ok(true)
    }

    /// `packetsync_advance`.
    fn advance(&mut self) -> Result<(), i32> {
        while !(self.pkt_ready || self.eof) {
            if !self.consume_from_fifos()? {
                return Ok(());
            }

            let mut pts = i64::MAX;
            for i in 0..self.nb_in {
                if self.in_[i].have_next != 0 && self.in_[i].pts_next < pts {
                    pts = self.in_[i].pts_next;
                }
            }
            if pts == i64::MAX {
                self.sync_eof(AV_NOPTS_VALUE);
                break;
            }
            for i in 0..self.nb_in {
                if self.in_[i].pts_next == pts
                    || (self.in_[i].ts_mode == ts_sync_mode::NEAREST
                        && self.in_[i].have_next != 0
                        && self.in_[i].pts_next != i64::MAX
                        && self.in_[i].pts != AV_NOPTS_VALUE
                        && self.in_[i].pts_next - pts < pts - self.in_[i].pts)
                {
                    self.in_[i].pkt = self.in_[i].pkt_next.take();
                    self.in_[i].pts = self.in_[i].pts_next;
                    self.in_[i].pts_next = AV_NOPTS_VALUE;
                    self.in_[i].have_next = 0;
                    self.in_[i].state = if self.in_[i].pkt.is_some() {
                        sync_state::RUN
                    } else {
                        sync_state::EOF
                    };
                    if self.in_[i].sync == self.sync_level && self.in_[i].pkt.is_some() {
                        self.pkt_ready = true;
                    }
                    if self.in_[i].state == sync_state::EOF && self.in_[i].after == ext_mode::STOP {
                        self.sync_eof(AV_NOPTS_VALUE);
                    }
                }
            }
            if self.pkt_ready {
                for i in 0..self.nb_in {
                    if self.in_[i].state == sync_state::BOF && self.in_[i].before == ext_mode::STOP
                    {
                        self.pkt_ready = false;
                    }
                }
            }
            self.pts = pts;
        }
        Ok(())
    }

    /// `ff_packetsync_activate`: runs `on_event` once when a packet event is
    /// ready.
    pub fn activate(
        &mut self,
        mut on_event: impl FnMut(&mut Self) -> Result<(), i32>,
    ) -> Result<(), i32> {
        if let Some((status, _)) = self.output_status {
            for i in 0..self.nb_in {
                self.status[i] = Some((status, AV_NOPTS_VALUE));
            }
            return Ok(());
        }

        self.advance()?;
        if self.eof || !self.pkt_ready {
            return Ok(());
        }
        on_event(self)?;
        self.pkt_ready = false;
        Ok(())
    }

    /// `ff_packetsync_get_packet`.
    pub fn get_packet(&mut self, input: usize, get: bool) -> Option<AVPacket> {
        let pkt = self.in_[input].pkt.clone()?;
        if get {
            // Find out if we need to copy the packet: is there another sync
            // stream, and do we know if its current packet will outlast this
            // one?
            let pts_next = if self.in_[input].have_next != 0 {
                self.in_[input].pts_next
            } else {
                i64::MAX
            };
            let mut need_copy = false;
            for i in 0..self.nb_in {
                if i != input
                    && self.in_[i].sync != 0
                    && (self.in_[i].have_next == 0 || self.in_[i].pts_next < pts_next)
                {
                    need_copy = true;
                    break;
                }
            }
            if !need_copy {
                self.in_[input].pkt = None;
            }
            self.pkt_ready = false;
        }
        Some(pkt)
    }

    /// `ff_packetsync_uninit`.
    pub fn uninit(&mut self) {
        for i in 0..self.nb_in {
            self.in_[i].pkt = None;
            self.in_[i].pkt_next = None;
        }
        self.in_.clear();
    }

    /// `ff_packetsync_init_dualinput` (the parent link time bases are passed
    /// explicitly).
    pub fn init_dualinput(&mut self, tb0: AVRational, tb1: AVRational) {
        debug_assert_eq!(self.nb_in, 2);
        self.in_[0].time_base = tb0;
        self.in_[1].time_base = tb1;
        self.in_[0].sync = 2;
        self.in_[0].before = ext_mode::STOP;
        self.in_[0].after = ext_mode::STOP;
        self.in_[1].sync = 1;
        self.in_[1].before = ext_mode::NULL;
        self.in_[1].after = ext_mode::NULL;
    }

    /// `ff_packetsync_dualinput_get`: the main packet is owned by the caller,
    /// the secondary one stays owned by the sync structure.
    pub fn dualinput_get(
        &mut self,
        output_time_base: AVRational,
    ) -> Result<(AVPacket, Option<AVPacket>), i32> {
        let mainpic = self.get_packet(0, true);
        let secondpic = self.get_packet(1, false);
        let mut mainpic = mainpic.ok_or(rustmpeg_util::error::averror(22))?;
        mainpic.pts = av_rescale_q(self.pts, self.time_base, output_time_base);
        Ok((mainpic, secondpic))
    }

    /// `ff_packetsync_dualinput_get_writable` (cloning always succeeds here).
    pub fn dualinput_get_writable(
        &mut self,
        output_time_base: AVRational,
    ) -> Result<(AVPacket, Option<AVPacket>), i32> {
        self.dualinput_get(output_time_base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pkt(pts: i64, payload: &[u8]) -> AVPacket {
        let mut p = AVPacket::new(payload);
        p.pts = pts;
        p
    }

    fn collect_dualinput(ps: &mut PacketSync, tb: AVRational) -> Vec<(Vec<u8>, Option<Vec<u8>>)> {
        let mut events = Vec::new();
        loop {
            let before = events.len();
            let mut got = Vec::new();
            ps.activate(|fs| {
                let (main, second) = fs.dualinput_get(tb)?;
                got.push((main.data().to_vec(), second.map(|s| s.data().to_vec())));
                Ok(())
            })
            .unwrap();
            events.extend(got);
            if events.len() == before {
                break;
            }
        }
        events
    }

    #[test]
    fn dualinput_pairs_packets_by_timestamp() {
        let tb = AVRational::new(1, 1000);
        let mut ps = PacketSync::new(2);
        ps.init_dualinput(tb, tb);
        ps.configure().unwrap();

        for i in 0..3 {
            ps.push_packet(0, pkt(i, &[0xA0 + i as u8]));
            ps.push_packet(1, pkt(i, &[0xB0 + i as u8]));
        }

        let events = collect_dualinput(&mut ps, tb);
        assert_eq!(
            events,
            vec![
                (vec![0xA0], Some(vec![0xB0])),
                (vec![0xA1], Some(vec![0xB1])),
                (vec![0xA2], Some(vec![0xB2])),
            ]
        );
    }

    #[test]
    fn dualinput_second_input_ends_early() {
        let tb = AVRational::new(1, 1000);
        let mut ps = PacketSync::new(2);
        ps.init_dualinput(tb, tb);
        ps.configure().unwrap();

        ps.push_packet(0, pkt(0, &[0xA0]));
        ps.push_packet(1, pkt(0, &[0xB0]));
        ps.push_packet(0, pkt(1, &[0xA1]));
        ps.push_status(1, AVERROR_EOF, 1);

        let events = collect_dualinput(&mut ps, tb);
        assert_eq!(events[0], (vec![0xA0], Some(vec![0xB0])));
        assert_eq!(events[1], (vec![0xA1], None));
    }

    #[test]
    fn dualinput_rescales_input_timestamps() {
        // Input 1 is in a different time base: 1/1000 vs 1/2000.
        let out_tb = AVRational::new(1, 1000);
        let mut ps = PacketSync::new(2);
        ps.init_dualinput(out_tb, AVRational::new(1, 2000));
        ps.configure().unwrap();

        ps.push_packet(0, pkt(5, &[0xA0]));
        ps.push_packet(1, pkt(10, &[0xB0])); // 10/2000 == 5/1000

        let events = collect_dualinput(&mut ps, out_tb);
        assert_eq!(events, vec![(vec![0xA0], Some(vec![0xB0]))]);
    }

    #[test]
    fn configure_requires_a_time_base() {
        let mut ps = PacketSync::new(2);
        ps.init_dualinput(AVRational::new(0, 1), AVRational::new(0, 1));
        // No input has a time base once configure resets input 1's sync and
        // there is no time base on input 0.
        assert_eq!(ps.configure(), Err(rustmpeg_util::error::averror(22)));
    }

    #[test]
    fn eof_with_no_packets_sets_output_status() {
        let tb = AVRational::new(1, 1000);
        let mut ps = PacketSync::new(2);
        ps.init_dualinput(tb, tb);
        ps.configure().unwrap();
        ps.push_status(0, AVERROR_EOF, AV_NOPTS_VALUE);
        ps.push_status(1, AVERROR_EOF, AV_NOPTS_VALUE);

        let events = collect_dualinput(&mut ps, tb);
        assert!(events.is_empty());
        assert!(ps.eof);
        assert_eq!(ps.output_status, Some((AVERROR_EOF, AV_NOPTS_VALUE)));
    }
}
