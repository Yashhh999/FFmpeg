//! `dump_extradata` bitstream filter (`libavcodec/bsf/dump_extradata.c`).
//!
//! Registered upstream as `dump_extra`. Prepends the stream extradata to
//! packets, according to the `freq` option:
//!
//! * `DUMP_FREQ_KEYFRAME` (0, default): only keyframe packets.
//! * `DUMP_FREQ_ALL` (1): every packet.
//!
//! A packet that already begins with the extradata bytes is passed through
//! unchanged (`in->size < extradata_size || memcmp(...)` guard), as is every
//! packet when the extradata is empty. All packet properties are copied to
//! the new packet via `av_packet_copy_props`.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::AVPacket;

/// `DUMP_FREQ_KEYFRAME` (`freq` option value, also `k` / `keyframe`).
pub const DUMP_FREQ_KEYFRAME: i32 = 0;
/// `DUMP_FREQ_ALL` (`freq` option value, also `e` / `all`).
pub const DUMP_FREQ_ALL: i32 = 1;

/// The `dump_extra` bitstream filter.
#[derive(Debug, Clone)]
pub struct DumpExtradataBsf {
    freq: i32,
    extradata: Vec<u8>,
}

impl DumpExtradataBsf {
    /// `freq` is clamped to the upstream option range [KEYFRAME, ALL]
    /// (`av_opt_set_int` rejects out-of-range values; we saturate instead of
    /// panicking).
    #[must_use]
    pub fn new(freq: i32) -> Self {
        Self {
            freq: freq.clamp(DUMP_FREQ_KEYFRAME, DUMP_FREQ_ALL),
            extradata: Vec::new(),
        }
    }

    /// Default configuration (`freq=keyframe`).
    #[must_use]
    pub fn keyframe() -> Self {
        Self::new(DUMP_FREQ_KEYFRAME)
    }
}

impl BitstreamFilter for DumpExtradataBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.extradata = par.extradata.clone();
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let in_data = packet.data();
        let extra = &self.extradata;
        let want = !extra.is_empty()
            && (self.freq == DUMP_FREQ_ALL
                || (self.freq == DUMP_FREQ_KEYFRAME
                    && packet.flags & rustmpeg_util::pkt_flag::KEY != 0))
            && (in_data.len() < extra.len()
                || in_data[..extra.len()] != extra[..]);
        if !want {
            return Ok(Some(packet.clone()));
        }
        // if (in->size >= INT_MAX - extradata_size) -> AVERROR(ERANGE)
        if in_data.len() >= i32::MAX as usize - extra.len() {
            return Err(rustmpeg_util::error::averror(34)); // ERANGE
        }
        let mut data = Vec::with_capacity(extra.len() + in_data.len());
        data.extend_from_slice(extra);
        data.extend_from_slice(in_data);
        Ok(Some(crate::packet_with_data(packet, data)))
    }

    fn name(&self) -> &'static str {
        "dump_extra"
    }
}
