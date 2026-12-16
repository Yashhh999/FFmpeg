//! `noise` bitstream filter (`libavcodec/bsf/noise.c`).
//!
//! Ported from release/9.1, where the filter is driven by an `AVExpr`
//! (`amount`, `drop`) plus a running 32-bit `state` accumulator; there is
//! **no `AVLFG` and no `seed` option** in this version (older FFmpeg
//! releases had one). The state evolves deterministically from the packet
//! bytes:
//!
//! ```c
//! for (i = 0; i < pkt->size; i++) {
//!     s->state += pkt->data[i] + 1;
//!     if (amount && s->state % amount == 0)
//!         pkt->data[i] = s->state;
//! }
//! ```
//!
//! Expressions are evaluated with the same variable table as upstream:
//! `n tb pts dts nopts startpts startdts duration d pos size key state`.
//! The expression engine is the local [`crate::expr`] port of
//! `libavutil/eval.c`.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WRAPPED_AVFRAME;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AV_NOPTS_VALUE},
    AVPacket, AVRational,
};

use crate::expr::Expr;

/// Expression variable names, in the exact upstream order.
const VAR_NAMES: [&str; 13] = [
    "n", "tb", "pts", "dts", "nopts", "startpts", "startdts", "duration", "d", "pos", "size",
    "key", "state",
];
const VAR_N: usize = 0;
const VAR_TB: usize = 1;
const VAR_PTS: usize = 2;
const VAR_DTS: usize = 3;
const VAR_NOPTS: usize = 4;
const VAR_STARTPTS: usize = 5;
const VAR_STARTDTS: usize = 6;
const VAR_DURATION: usize = 7;
const VAR_D: usize = 8;
const VAR_POS: usize = 9;
const VAR_SIZE: usize = 10;
const VAR_KEY: usize = 11;
const VAR_STATE: usize = 12;
const VAR_VARS_NB: usize = 13;

/// `av_q2d`: rational to double.
fn av_q2d(q: AVRational) -> f64 {
    q.num as f64 / q.den as f64
}

/// The `noise` bitstream filter.
pub struct NoiseBsf {
    amount_str: Option<String>,
    drop_str: Option<String>,
    dropamount: i32,
    amount_expr: Option<Expr>,
    drop_expr: Option<Expr>,
    var_values: [f64; VAR_VARS_NB],
    state: u32,
    pkt_idx: u32,
    /// `AVBSFContext.time_base_out` (defaults to 0/1 when unset).
    time_base: AVRational,
    initialized: bool,
}

impl Default for NoiseBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl NoiseBsf {
    /// Default options (amount unset, no drop, dropamount 0).
    #[must_use]
    pub fn new() -> Self {
        Self {
            amount_str: None,
            drop_str: None,
            dropamount: 0,
            amount_expr: None,
            drop_expr: None,
            var_values: [0.0; VAR_VARS_NB],
            state: 0,
            pkt_idx: 0,
            time_base: AVRational::new(0, 1),
            initialized: false,
        }
    }

    /// Set the three private options (`amount`, `drop`, `dropamount`).
    /// `dropamount` is clamped to the upstream option range [0, INT_MAX].
    #[must_use]
    pub fn with_options(mut self, amount: Option<&str>, drop: Option<&str>, dropamount: i32) -> Self {
        self.amount_str = amount.map(str::to_string);
        self.drop_str = drop.map(str::to_string);
        self.dropamount = dropamount.max(0);
        self
    }

    /// `amount` option (expression string).
    #[must_use]
    pub fn amount(mut self, amount: &str) -> Self {
        self.amount_str = Some(amount.to_string());
        self
    }

    /// `drop` option (expression string).
    #[must_use]
    pub fn drop(mut self, drop: &str) -> Self {
        self.drop_str = Some(drop.to_string());
        self
    }

    /// `dropamount` option.
    #[must_use]
    pub fn dropamount(mut self, dropamount: i32) -> Self {
        self.dropamount = dropamount.max(0);
        self
    }

    /// Provide the output time base (`AVBSFContext.time_base_out`), used by
    /// expressions referencing `tb`.
    pub fn set_time_base(&mut self, tb: AVRational) {
        self.time_base = tb;
    }

    /// Current 32-bit state accumulator (exposed for diagnostics).
    #[must_use]
    pub const fn state(&self) -> u32 {
        self.state
    }
}

impl BitstreamFilter for NoiseBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let amount_str: &str = match &self.amount_str {
            Some(s) => s,
            None => {
                if self.drop_str.is_none() && self.dropamount == 0 {
                    "-1"
                } else {
                    "0"
                }
            }
        };

        if par.codec_id == AV_CODEC_ID_WRAPPED_AVFRAME && amount_str != "0" {
            return Err(AVERROR_PATCHWELCOME);
        }

        self.amount_expr = Some(Expr::parse(amount_str, &VAR_NAMES).map_err(|_| {
            // av_expr_parse returns AVERROR(EINVAL) on syntax errors.
            rustmpeg_util::error::averror(22)
        })?);

        // Both drop and dropamount set: dropamount is ignored (upstream
        // logs a warning and zeroes it).
        if self.drop_str.is_some() && self.dropamount != 0 {
            self.dropamount = 0;
        }

        if let Some(drop_str) = &self.drop_str {
            self.drop_expr = Some(
                Expr::parse(drop_str, &VAR_NAMES)
                    .map_err(|_| rustmpeg_util::error::averror(22))?,
            );
        } else {
            self.drop_expr = None;
        }

        self.var_values[VAR_TB] = if self.time_base.den != 0 {
            av_q2d(self.time_base)
        } else {
            0.0
        };
        self.var_values[VAR_NOPTS] = AV_NOPTS_VALUE as f64;
        self.var_values[VAR_STARTPTS] = AV_NOPTS_VALUE as f64;
        self.var_values[VAR_STARTDTS] = AV_NOPTS_VALUE as f64;
        self.var_values[VAR_STATE] = 0.0;
        self.initialized = true;
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        if !self.initialized {
            return Err(AVERROR_INVALIDDATA);
        }
        let amount_expr = self.amount_expr.as_mut().ok_or(AVERROR_INVALIDDATA)?;

        self.var_values[VAR_N] = f64::from(self.pkt_idx);
        self.pkt_idx = self.pkt_idx.wrapping_add(1);
        self.var_values[VAR_PTS] = packet.pts as f64;
        self.var_values[VAR_DTS] = packet.dts as f64;
        self.var_values[VAR_DURATION] = packet.duration as f64;
        self.var_values[VAR_D] = packet.duration as f64;
        self.var_values[VAR_SIZE] = packet.size() as f64;
        self.var_values[VAR_KEY] =
            f64::from(u8::from(packet.flags & rustmpeg_util::pkt_flag::KEY != 0));
        self.var_values[VAR_POS] = packet.pos as f64;

        if self.var_values[VAR_STARTPTS] == AV_NOPTS_VALUE as f64 {
            self.var_values[VAR_STARTPTS] = packet.pts as f64;
        }
        if self.var_values[VAR_STARTDTS] == AV_NOPTS_VALUE as f64 {
            self.var_values[VAR_STARTDTS] = packet.dts as f64;
        }

        let mut res = amount_expr.eval(&self.var_values);
        let amount: i32 = if res.is_nan() {
            0
        } else if res < 0.0 {
            ((self.state % 10001) + 1) as i32
        } else {
            // C: (int)res (UB outside int range; Rust `as` saturates).
            res as i32
        };

        let mut drop = false;
        if let Some(drop_expr) = self.drop_expr.as_mut() {
            res = drop_expr.eval(&self.var_values);
            if res.is_nan() {
                drop = false;
            } else if res < 0.0 {
                let d = (res as i32).unsigned_abs();
                // C would divide by zero for -1 < res < 0 (UB, SIGFPE on
                // x86); we define it as "no drop" instead of panicking.
                drop = d != 0 && self.state % d == 0;
            } else {
                drop = res != 0.0;
            }
        }

        if self.dropamount != 0 {
            drop = self.state % self.dropamount as u32 == 0;
        }

        if drop {
            self.state = self.state.wrapping_add(1);
            self.var_values[VAR_STATE] = f64::from(self.state);
            // Upstream returns AVERROR(EAGAIN): packet consumed, no output.
            return Ok(None);
        }

        let mut out = packet.clone();
        if amount != 0 {
            let data = out.make_writable();
            let amount = amount as u32;
            for b in data.iter_mut() {
                self.state = self.state.wrapping_add(u32::from(*b) + 1);
                if self.state % amount == 0 {
                    *b = self.state as u8;
                }
            }
        } else {
            // Still update the state over the payload (C does this in the
            // same loop; with amount == 0 only the state advances).
            for &b in out.data() {
                self.state = self.state.wrapping_add(u32::from(b) + 1);
            }
        }
        self.var_values[VAR_STATE] = f64::from(self.state);
        Ok(Some(out))
    }

    fn name(&self) -> &'static str {
        "noise"
    }
}
