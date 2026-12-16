//! `showinfo` bitstream filter (`libavcodec/bsf/showinfo.c`, release/9.1).
//!
//! Log-only filter: every packet is passed through unchanged and an
//! informational line is logged:
//!
//! ```text
//! n:      0 size:   1234 pts:1536 pt:0.064000 dts:1024 dt:0.042667 ds:512 d:0.021333 adler32:0x12345678
//! ```
//!
//! The shared trait has no logging context, so the line is kept in
//! [`ShowInfoBsf::last_line`] (and the packet counter in
//! [`ShowInfoBsf::nb_packets`]) instead of being sent to `av_log`. The
//! formatting ports `av_ts_make_string` and `av_ts_make_time_string2`
//! (`libavutil/timestamp.c`) literally, including its buffer-size clamping
//! and trim quirks; non-finite timestamp seconds are printed as C's
//! `nan`/`inf`/`-inf` (documented limit: the C library output for those is
//! platform-dependent).

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    AVPacket, AVRational, av_adler32_update,
    error::AV_NOPTS_VALUE,
};

/// `AV_TS_MAX_STRING_SIZE` (`libavutil/timestamp.h`).
const AV_TS_MAX_STRING_SIZE: usize = 32;

/// `av_ts_make_string(buf, ts)`: "NOPTS" or the decimal timestamp.
fn ts_make_string(ts: i64) -> String {
    if ts == AV_NOPTS_VALUE {
        "NOPTS".to_string()
    } else {
        format!("{ts}")
    }
}

/// `av_ts_make_time_string2(buf, ts, tb)`: timestamp seconds with upstream's
/// `%f` precision choice and trailing-character trimming.
fn ts_make_time_string(ts: i64, tb: AVRational) -> String {
    if ts == AV_NOPTS_VALUE {
        return "NOPTS".to_string();
    }
    let val = tb.q2d() * ts as f64;
    // fpclassify(val) == FP_ZERO ? -INFINITY : floor(log10(fabs(val)))
    let log = if val == 0.0 {
        f64::NEG_INFINITY
    } else {
        val.abs().log10().floor()
    };
    let precision = if log.is_finite() && log < 0.0 {
        (-log + 5.0) as usize
    } else {
        6
    };
    let formatted = if val.is_nan() {
        "nan".to_string()
    } else if val.is_infinite() {
        if val < 0.0 { "-inf".to_string() } else { "inf".to_string() }
    } else {
        format!("{val:.precision$}")
    };

    // snprintf into a 32-byte buffer: keep up to 31 chars, `last` is the
    // clamped length-1 (the C code clamps the would-be length).
    let mut buf = [0u8; AV_TS_MAX_STRING_SIZE];
    let n = formatted.len().min(AV_TS_MAX_STRING_SIZE - 1);
    buf[..n].copy_from_slice(&formatted.as_bytes()[..n]);
    let mut last = n as isize - 1;
    // for (; last && buf[last] == '0'; last--);
    while last > 0 && buf[last as usize] == b'0' {
        last -= 1;
    }
    // for (; last && buf[last] != 'f' && (buf[last] < '0' || buf[0] > '9'); last--);
    while last > 0
        && buf[last as usize] != b'f'
        && (buf[last as usize] < b'0' || buf[0] > b'9')
    {
        last -= 1;
    }
    let end = (last + 1) as usize;
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// The `showinfo` bitstream filter.
#[derive(Debug, Default, Clone)]
pub struct ShowInfoBsf {
    nb_packets: u64,
    last_line: Option<String>,
}

impl ShowInfoBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of packets seen so far (`ShowinfoContext.nb_packets`).
    #[must_use]
    pub fn nb_packets(&self) -> u64 {
        self.nb_packets
    }

    /// The log line produced for the most recent packet.
    #[must_use]
    pub fn last_line(&self) -> Option<&str> {
        self.last_line.as_deref()
    }

    /// The `av_log(...)` format string of `showinfo_filter` for `pkt`.
    #[must_use]
    pub fn format_log(&self, pkt: &AVPacket, time_base: AVRational) -> String {
        let crc = av_adler32_update(0, pkt.data());
        format!(
            "n:{:7} size:{:7} pts:{} pt:{} dts:{} dt:{} ds:{} d:{} adler32:0x{:08x}\n",
            self.nb_packets,
            pkt.size(),
            ts_make_string(pkt.pts),
            ts_make_time_string(pkt.pts, time_base),
            ts_make_string(pkt.dts),
            ts_make_time_string(pkt.dts, time_base),
            pkt.duration,
            ts_make_time_string(pkt.duration, time_base),
            crc,
        )
    }
}

impl BitstreamFilter for ShowInfoBsf {
    fn init(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        // The packet's own time base is what the framework carries
        // (AVBSFContext.time_base_in in C).
        self.last_line = Some(self.format_log(packet, packet.time_base));
        self.nb_packets += 1;
        // ff_bsf_get_packet_ref: pass the packet through.
        Ok(Some(packet.clone()))
    }

    fn name(&self) -> &'static str {
        "showinfo"
    }
}
