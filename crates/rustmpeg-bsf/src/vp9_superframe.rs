//! `vp9_superframe` bitstream filter
//! (`libavcodec/bsf/vp9_superframe.c`, release/9.1).
//!
//! Merges consecutive VP9 invisible (alt-ref) frames with the next visible
//! frame into a single superframe packet. The output is
//!
//! ```text
//! frame_0 || frame_1 || ... || marker || size_0 || size_1 || ... || marker
//! ```
//!
//! where each size is written little-endian with `mag + 1` bytes,
//! `mag = av_log2(max_frame_size) >> 3` and
//! `marker = 0xC0 + (mag << 3) + (nframes - 1)`.
//!
//! Input that already uses superframe syntax is passed through unchanged
//! when nothing is cached; mixing superframe syntax with cached naked frames
//! is rejected with `AVERROR(ENOSYS)` exactly like upstream. An invisible
//! frame is cached (the filter returns `AVERROR(EAGAIN)`); at most
//! `MAX_CACHE` packets may be cached.
//!
//! As in C, packets still cached at end of stream are discarded (the
//! framework's flush callback unrefs them).

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP9;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, BitstreamFilter};
use rustmpeg_util::{
    AVPacket,
    error::{AVERROR_INVALIDDATA, averror},
};

use crate::vp9::{MAX_INIT_BITS_SIZE, parse_frame_prefix};

/// `MAX_CACHE`.
const MAX_CACHE: usize = 8;

/// `av_log2` for a `u32` (floor(log2), 0 for values < 2).
fn av_log2(v: u32) -> u32 {
    if v < 2 { 0 } else { 31 - v.leading_zeros() }
}

/// `stats()`: maximum and sum of the cached packet sizes.
fn stats(in_cache: &[AVPacket]) -> (u32, u32) {
    let mut max = 0u32;
    let mut sum = 0u32;
    for pkt in in_cache {
        let sz = pkt.size() as u32;
        if sz > max {
            max = sz;
        }
        sum = sum.wrapping_add(sz);
    }
    (max, sum)
}

/// `merge_superframe()`: concatenates the cached packets and appends the
/// superframe index. Returns the merged payload.
fn merge_superframe(in_cache: &[AVPacket]) -> Result<Vec<u8>, i32> {
    let (max, sum) = stats(in_cache);
    let mag = av_log2(max) >> 3;
    let n_in = in_cache.len() as u32;
    let marker = 0xC0 + (mag << 3) + (n_in - 1);

    // The C switch only handles mag 0..3 (packet sizes are int, so
    // av_log2(max) <= 31 and mag <= 3); anything else would leave the size
    // fields unwritten and trip the final assert.
    if mag > 3 {
        return Err(AVERROR_INVALIDDATA);
    }

    // `sz = sum + 2 + (mag + 1) * n_in` in C is an unsigned int; keep the
    // same 32-bit wrap-around then the av_new_packet size is this value.
    let sz = sum
        .wrapping_add(2)
        .wrapping_add((mag + 1).wrapping_mul(n_in));
    let mut out = Vec::with_capacity(sz as usize);

    for pkt in in_cache {
        out.extend_from_slice(pkt.data());
    }

    // write superframe with marker 110[mag:2][nframes:3]
    out.push(marker as u8);
    for pkt in in_cache {
        let size = pkt.size() as u32;
        for k in 0..=mag {
            out.push((size >> (8 * k)) as u8);
        }
    }
    out.push(marker as u8);

    Ok(out)
}

/// The `vp9_superframe` bitstream filter.
#[derive(Debug, Default, Clone)]
pub struct Vp9SuperframeBsf {
    cache: Vec<AVPacket>,
    in_queue: VecDeque<AVPacket>,
}

impl Vp9SuperframeBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pulls queued outputs after end of input (`av_bsf_receive_packet`
    /// drain loop). Returns `Ok(None)` when nothing is left; frames still
    /// cached are dropped exactly like the C flush callback.
    pub fn drain(&mut self) -> Result<Option<AVPacket>, i32> {
        match self.next_output() {
            Err(e) if e == AVERROR_EAGAIN => Ok(None),
            other => other,
        }
    }

    fn next_output(&mut self) -> Result<Option<AVPacket>, i32> {
        loop {
            let Some(pkt) = self.in_queue.pop_front() else {
                return Ok(None);
            };

            if pkt.size() == 0 {
                // In case the cache is empty we can pass side-data-only
                // packets through unchanged. Otherwise, such a packet makes
                // no sense.
                if self.cache.is_empty() {
                    return Ok(Some(pkt));
                }
                return Err(AVERROR_INVALIDDATA);
            }

            let marker = pkt.data()[pkt.size() - 1];
            let mut uses_superframe_syntax = false;
            if (marker & 0xe0) == 0xc0 {
                let nbytes = 1 + ((marker >> 3) & 0x3) as usize;
                let n_frames = 1 + (marker & 0x7) as usize;
                let idx_sz = 2 + n_frames * nbytes;
                uses_superframe_syntax =
                    pkt.size() >= idx_sz && pkt.data()[pkt.size() - idx_sz] == marker;
            }

            if pkt.size() > MAX_INIT_BITS_SIZE {
                // init_get_bits8() failure (AVERROR(EINVAL)).
                return Err(averror(22));
            }
            let prefix = parse_frame_prefix(pkt.data());

            if uses_superframe_syntax && !self.cache.is_empty() {
                // "Mixing of superframe syntax and naked VP9 frames not
                // supported"
                return Err(averror(38)); // AVERROR(ENOSYS)
            } else if (!prefix.invisible || uses_superframe_syntax) && self.cache.is_empty() {
                // passthrough
                return Ok(Some(pkt));
            } else if self.cache.len() + 1 >= MAX_CACHE {
                // "Too many invisible frames"
                return Err(AVERROR_INVALIDDATA);
            }

            self.cache.push(pkt);

            if prefix.invisible {
                // C returns AVERROR(EAGAIN): the packet was consumed and
                // more input is needed before anything can be output.
                return Err(AVERROR_EAGAIN);
            }

            // build superframe
            let merged = merge_superframe(&self.cache)?;
            let last = self.cache.last().expect("cache non-empty");
            let out = crate::packet_with_data(last, merged);
            self.cache.clear();
            return Ok(Some(out));
        }
    }
}

impl BitstreamFilter for Vp9SuperframeBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_VP9 {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        self.in_queue.push_back(packet.clone());
        self.next_output()
    }

    fn flush(&mut self) {
        // vp9_superframe_flush: unref cached data.
        self.cache.clear();
        self.in_queue.clear();
    }

    fn name(&self) -> &'static str {
        "vp9_superframe"
    }
}
