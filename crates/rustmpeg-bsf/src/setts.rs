//! `setts` bitstream filter (`libavcodec/bsf/setts.c`, release/9.1).
//!
//! Rewrites packet timestamps and duration from expressions evaluated by
//! `av_expr` (the local [`crate::expr`] port). Variables (`var_names` order):
//!
//! `N`, `TS`, `POS`, `PREV_INPTS`, `PREV_INDTS`, `PREV_INDURATION`,
//! `PREV_OUTPTS`, `PREV_OUTDTS`, `PREV_OUTDURATION`, `NEXT_PTS`, `NEXT_DTS`,
//! `NEXT_DURATION`, `PTS`, `DTS`, `DURATION`, `STARTPTS`, `STARTDTS`, `TB`,
//! `TB_OUT`, `SR`, `NOPTS`.
//!
//! Options (same defaults as upstream): `ts` = `"TS"`, `pts` / `dts` =
//! unset, `duration` = `"DURATION"`, `time_base` = `0/1` (meaning "same as
//! input"), `prescale` = 0.
//!
//! The filter is one-packet delayed, exactly like C: the first packet is
//! buffered and the call yields `AVERROR(EAGAIN)`; each later call outputs
//! the *previous* packet with new timestamps. At end of stream
//! [`SetTsBsf::drain`] outputs the last buffered packet (the C filter runs
//! once more at `AVERROR_EOF`).
//!
//! Limits: `AVBSFContext.time_base_in` is not part of the shared
//! [`BitstreamFilter`] trait, so it is supplied through
//! [`SetTsBsf::input_time_base`] before `init` (default `0/1`). `llrint` is
//! `round_ties_even` converted to `i64` (Rust saturates out-of-range values
//! where C is undefined).

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, BitstreamFilter};
use rustmpeg_util::{
    AVPacket, AVRational,
    error::AV_NOPTS_VALUE,
    mathematics::av_rescale_q,
};

use crate::expr::Expr;

const VAR_N: usize = 0;
const VAR_TS: usize = 1;
const VAR_POS: usize = 2;
const VAR_PREV_INPTS: usize = 3;
const VAR_PREV_INDTS: usize = 4;
const VAR_PREV_INDUR: usize = 5;
const VAR_PREV_OUTPTS: usize = 6;
const VAR_PREV_OUTDTS: usize = 7;
const VAR_PREV_OUTDUR: usize = 8;
const VAR_NEXT_PTS: usize = 9;
const VAR_NEXT_DTS: usize = 10;
const VAR_NEXT_DUR: usize = 11;
const VAR_PTS: usize = 12;
const VAR_DTS: usize = 13;
const VAR_DURATION: usize = 14;
const VAR_STARTPTS: usize = 15;
const VAR_STARTDTS: usize = 16;
const VAR_TB: usize = 17;
const VAR_TB_OUT: usize = 18;
const VAR_SR: usize = 19;
const VAR_NOPTS: usize = 20;
const VAR_VARS_NB: usize = 21;

/// `var_names` in declaration order.
const VAR_NAMES: [&str; VAR_VARS_NB] = [
    "N",
    "TS",
    "POS",
    "PREV_INPTS",
    "PREV_INDTS",
    "PREV_INDURATION",
    "PREV_OUTPTS",
    "PREV_OUTDTS",
    "PREV_OUTDURATION",
    "NEXT_PTS",
    "NEXT_DTS",
    "NEXT_DURATION",
    "PTS",
    "DTS",
    "DURATION",
    "STARTPTS",
    "STARTDTS",
    "TB",
    "TB_OUT",
    "SR",
    "NOPTS",
];

/// `AV_NOPTS_VALUE` as the double stored in `var_values`.
fn nopts_f64() -> f64 {
    AV_NOPTS_VALUE as f64
}

/// `llrint()`: round to nearest, ties to even.
fn llrint(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// An unref'd `AVPacket` (`av_packet_alloc` defaults).
fn empty_packet() -> AVPacket {
    let mut p = AVPacket::default();
    p.pts = AV_NOPTS_VALUE;
    p.dts = AV_NOPTS_VALUE;
    p.pos = -1;
    p
}

/// The `setts` bitstream filter.
pub struct SetTsBsf {
    ts_str: String,
    pts_str: Option<String>,
    dts_str: Option<String>,
    duration_str: String,

    /// `time_base` option (output time base when set).
    time_base: AVRational,
    /// `time_base_in` of the surrounding `AVBSFContext`.
    input_time_base: AVRational,
    /// `time_base_out` of the surrounding `AVBSFContext`.
    time_base_out: AVRational,
    prescale: bool,
    user_outtb: bool,

    frame_number: i64,
    var_values: [f64; VAR_VARS_NB],

    ts_expr: Option<Expr>,
    pts_expr: Option<Expr>,
    dts_expr: Option<Expr>,
    duration_expr: Option<Expr>,

    prev_inpkt: Option<AVPacket>,
    prev_outpkt: Option<AVPacket>,
    cur_pkt: Option<AVPacket>,
}

impl Default for SetTsBsf {
    fn default() -> Self {
        Self {
            ts_str: "TS".to_string(),
            pts_str: None,
            dts_str: None,
            duration_str: "DURATION".to_string(),
            time_base: AVRational::new(0, 1),
            input_time_base: AVRational::new(0, 1),
            time_base_out: AVRational::new(0, 1),
            prescale: false,
            user_outtb: false,
            frame_number: 0,
            var_values: [0.0; VAR_VARS_NB],
            ts_expr: None,
            pts_expr: None,
            dts_expr: None,
            duration_expr: None,
            prev_inpkt: None,
            prev_outpkt: None,
            cur_pkt: None,
        }
    }
}

impl SetTsBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the `ts` expression (default `"TS"`).
    #[must_use]
    pub fn ts(mut self, expr: &str) -> Self {
        self.ts_str = expr.to_string();
        self
    }

    /// Set the `pts` expression (default unset = `ts` result).
    #[must_use]
    pub fn pts(mut self, expr: &str) -> Self {
        self.pts_str = Some(expr.to_string());
        self
    }

    /// Set the `dts` expression (default unset = `ts` result).
    #[must_use]
    pub fn dts(mut self, expr: &str) -> Self {
        self.dts_str = Some(expr.to_string());
        self
    }

    /// Set the `duration` expression (default `"DURATION"`).
    #[must_use]
    pub fn duration(mut self, expr: &str) -> Self {
        self.duration_str = expr.to_string();
        self
    }

    /// Set the `time_base` option (default `0/1` = keep the input one).
    #[must_use]
    pub fn time_base(mut self, tb: AVRational) -> Self {
        self.time_base = tb;
        self
    }

    /// Set the `prescale` option (default false).
    #[must_use]
    pub fn prescale(mut self, prescale: bool) -> Self {
        self.prescale = prescale;
        self
    }

    /// `AVBSFContext.time_base_in` (not part of the shared trait).
    #[must_use]
    pub fn input_time_base(mut self, tb: AVRational) -> Self {
        self.input_time_base = tb;
        self
    }

    /// Output time base in effect after `init` (`AVBSFContext.time_base_out`).
    #[must_use]
    pub fn output_time_base(&self) -> AVRational {
        self.time_base_out
    }

    /// `PRESCALED(x)`: convert to the output time base before evaluation
    /// when the `prescale` option is active.
    fn prescaled(&self, x: i64) -> f64 {
        let v = if self.prescale {
            av_rescale_q(x, self.input_time_base, self.time_base_out)
        } else {
            x
        };
        v as f64
    }

    /// One iteration of `setts_filter`. `next` is the freshly received
    /// packet, or `None` at end of stream.
    fn process(&mut self, next: Option<&AVPacket>) -> Result<AVPacket, i32> {
        let cur = self.cur_pkt.clone().expect("buffered packet");
        let empty = empty_packet();
        let nextp = next.unwrap_or(&empty);
        let prev_in = self.prev_inpkt.clone().unwrap_or_else(empty_packet);
        let prev_out = self.prev_outpkt.clone().unwrap_or_else(empty_packet);

        if self.var_values[VAR_STARTPTS] == nopts_f64() {
            self.var_values[VAR_STARTPTS] = self.prescaled(cur.pts);
        }
        if self.var_values[VAR_STARTDTS] == nopts_f64() {
            self.var_values[VAR_STARTDTS] = self.prescaled(cur.dts);
        }

        let cur_pts = self.prescaled(cur.pts);
        let cur_dts = self.prescaled(cur.dts);

        self.var_values[VAR_N] = self.frame_number as f64;
        self.frame_number += 1;
        self.var_values[VAR_TS] = cur_dts;
        self.var_values[VAR_POS] = cur.pos as f64;
        self.var_values[VAR_PTS] = cur_pts;
        self.var_values[VAR_DTS] = cur_dts;
        self.var_values[VAR_DURATION] = self.prescaled(cur.duration);
        self.var_values[VAR_PREV_INPTS] = self.prescaled(prev_in.pts);
        self.var_values[VAR_PREV_INDTS] = self.prescaled(prev_in.dts);
        self.var_values[VAR_PREV_INDUR] = self.prescaled(prev_in.duration);
        self.var_values[VAR_PREV_OUTPTS] = prev_out.pts as f64;
        self.var_values[VAR_PREV_OUTDTS] = prev_out.dts as f64;
        self.var_values[VAR_PREV_OUTDUR] = prev_out.duration as f64;
        self.var_values[VAR_NEXT_PTS] = self.prescaled(nextp.pts);
        self.var_values[VAR_NEXT_DTS] = self.prescaled(nextp.dts);
        self.var_values[VAR_NEXT_DUR] = self.prescaled(nextp.duration);

        let has_pts_expr = self.pts_str.is_some();
        let has_dts_expr = self.dts_str.is_some();
        let v = &mut self.var_values;
        let new_ts = llrint(self.ts_expr.as_mut().expect("ts expression").eval(v));
        let mut new_duration =
            llrint(self.duration_expr.as_mut().expect("duration expression").eval(v));

        let mut new_pts;
        if has_pts_expr {
            v[VAR_TS] = cur_pts;
            new_pts = llrint(self.pts_expr.as_mut().expect("pts expression").eval(v));
        } else {
            new_pts = new_ts;
        }

        let mut new_dts;
        if has_dts_expr {
            v[VAR_TS] = cur_dts;
            new_dts = llrint(self.dts_expr.as_mut().expect("dts expression").eval(v));
        } else {
            new_dts = new_ts;
        }

        // av_packet_unref(prev_*); av_packet_move_ref(prev_inpkt, cur_pkt);
        // av_packet_move_ref(cur_pkt, pkt); av_packet_ref(pkt, prev_inpkt);
        self.prev_inpkt = Some(cur);
        self.prev_outpkt = None;
        self.cur_pkt = next.cloned();
        let mut out = self.prev_inpkt.clone().expect("previous input");

        if self.user_outtb && !self.prescale {
            new_pts = av_rescale_q(new_pts, self.input_time_base, self.time_base_out);
            new_dts = av_rescale_q(new_dts, self.input_time_base, self.time_base_out);
            new_duration = av_rescale_q(new_duration, self.input_time_base, self.time_base_out);
        }

        out.pts = new_pts;
        out.dts = new_dts;
        out.duration = new_duration;

        self.prev_outpkt = Some(out.clone());
        Ok(out)
    }

    /// Pull the delayed output at end of stream (the C filter's
    /// `AVERROR_EOF` iteration). Returns `Ok(None)` once drained.
    pub fn drain(&mut self) -> Result<Option<AVPacket>, i32> {
        if self.cur_pkt.is_none() {
            return Ok(None);
        }
        Ok(Some(self.process(None)?))
    }
}

impl BitstreamFilter for SetTsBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // av_bsf_init() sets time_base_out = time_base_in before init().
        self.time_base_out = self.input_time_base;

        self.ts_expr = Some(Expr::parse(&self.ts_str, &VAR_NAMES)?);
        self.duration_expr = Some(Expr::parse(&self.duration_str, &VAR_NAMES)?);
        if let Some(pts) = &self.pts_str {
            self.pts_expr = Some(Expr::parse(pts, &VAR_NAMES)?);
        }
        if let Some(dts) = &self.dts_str {
            self.dts_expr = Some(Expr::parse(dts, &VAR_NAMES)?);
        }

        if self.time_base.num > 0 && self.time_base.den > 0 {
            self.time_base_out = self.time_base;
            self.user_outtb = true;
        } else if self.time_base.num != 0 || self.time_base.den == 0 {
            // "Invalid value %d/%d specified for output timebase"
            return Err(rustmpeg_util::error::AVERROR_INVALIDDATA);
        } else {
            self.prescale = false;
        }

        self.frame_number = 0;
        self.var_values = [0.0; VAR_VARS_NB];
        self.var_values[VAR_STARTPTS] = AV_NOPTS_VALUE as f64;
        self.var_values[VAR_STARTDTS] = AV_NOPTS_VALUE as f64;
        self.var_values[VAR_NOPTS] = AV_NOPTS_VALUE as f64;
        self.var_values[VAR_TB_OUT] = if self.time_base_out.den != 0 {
            self.time_base_out.q2d()
        } else {
            0.0
        };
        self.var_values[VAR_SR] = par.sample_rate as f64;
        self.var_values[VAR_TB] = if self.user_outtb && self.prescale {
            self.time_base_out.q2d()
        } else if self.input_time_base.den != 0 {
            self.input_time_base.q2d()
        } else {
            0.0
        };

        // Fresh av_packet_alloc() state.
        self.prev_inpkt = None;
        self.prev_outpkt = None;
        self.cur_pkt = None;
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        if self.cur_pkt.is_none() {
            // av_packet_move_ref(cur_pkt, pkt); return AVERROR(EAGAIN);
            self.cur_pkt = Some(packet.clone());
            return Err(AVERROR_EAGAIN);
        }
        Ok(Some(self.process(Some(packet))?))
    }

    fn name(&self) -> &'static str {
        "setts"
    }
}
