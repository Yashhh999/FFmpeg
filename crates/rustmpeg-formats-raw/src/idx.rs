//! Shared `AVIndexEntry` helpers: literal ports of `ff_add_index_entry` and
//! `ff_index_search_timestamp` from `libavformat/seek.c` (FFmpeg release/9.1),
//! plus the `AVINDEX_*` flags from `libavformat/avformat.h`.
//!
//! Used by the MODS and RKA demuxers, whose streams carry an index the way
//! `AVStream.index_entries` does upstream.

use rustmpeg_format_core::avio::{AVSEEK_FLAG_ANY, AVSEEK_FLAG_BACKWARD};
use rustmpeg_util::AV_NOPTS_VALUE;

/// `AVINDEX_KEYFRAME` (avformat.h).
pub const AVINDEX_KEYFRAME: i32 = 0x0001;
/// `AVINDEX_DISCARD_FRAME` (avformat.h).
pub const AVINDEX_DISCARD_FRAME: i32 = 0x0002;

/// `RELATIVE_TS_BASE` (libavformat/avformat_internal.h).
const RELATIVE_TS_BASE: i64 = i64::MAX - (1i64 << 48);

/// `is_relative(ts)` (libavformat/avformat_internal.h).
fn is_relative(ts: i64) -> bool {
    ts > RELATIVE_TS_BASE - (1i64 << 48)
}

/// `AVIndexEntry`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct IndexEntry {
    pub pos: i64,
    pub timestamp: i64,
    pub flags: i32,
    pub size: i32,
    pub min_distance: i32,
}

impl IndexEntry {
    fn keyframe(&self) -> bool {
        self.flags & AVINDEX_KEYFRAME != 0
    }
}

/// Per-stream index mirroring `AVStream.index_entries` / `nb_index_entries`.
#[derive(Debug, Default)]
pub struct StreamIndex {
    entries: Vec<IndexEntry>,
}

impl StreamIndex {
    #[must_use]
    pub fn entries(&self) -> &[IndexEntry] {
        &self.entries
    }

    #[must_use]
    pub fn get(&self, idx: i32) -> Option<&IndexEntry> {
        if idx < 0 {
            return None;
        }
        self.entries.get(idx as usize)
    }

    /// `ff_add_index_entry()` (seek.c). Allocation failure is not modelled
    /// (`-1` is only returned where upstream returns `AVERROR(EINVAL)` or the
    /// "cannot insert" error).
    pub fn add(&mut self, pos: i64, timestamp: i64, size: i32, distance: i32, flags: i32) -> i32 {
        if timestamp == AV_NOPTS_VALUE {
            return -22; // AVERROR(EINVAL)
        }
        if size < 0 || size > 0x3FFF_FFFF {
            return -22;
        }
        let mut timestamp = timestamp;
        if is_relative(timestamp) {
            timestamp -= RELATIVE_TS_BASE;
        }

        let index = self.search(timestamp, AVSEEK_FLAG_ANY);
        let mut distance = distance;
        let ie_index;
        if index < 0 {
            ie_index = self.entries.len();
            self.entries.push(IndexEntry::default());
        } else {
            ie_index = index as usize;
            let ie = self.entries[ie_index];
            if ie.timestamp != timestamp {
                if ie.timestamp <= timestamp {
                    return -1;
                }
                self.entries.insert(ie_index, IndexEntry::default());
            } else if ie.pos == pos && distance < ie.min_distance {
                // do not reduce the distance
                distance = ie.min_distance;
            }
        }

        let ie = &mut self.entries[ie_index];
        ie.pos = pos;
        ie.timestamp = timestamp;
        ie.min_distance = distance;
        ie.size = size;
        ie.flags = flags;
        index
    }

    /// `ff_index_search_timestamp()` (seek.c), literal port.
    pub fn search(&self, wanted_timestamp: i64, flags: i32) -> i32 {
        let entries = &self.entries;
        let nb_entries = entries.len() as i64;
        let mut a: i64 = -1;
        let mut b: i64 = nb_entries;

        // Optimize appending index entries at the end.
        if b != 0 && entries[(b - 1) as usize].timestamp < wanted_timestamp {
            a = b - 1;
        }

        while b - a > 1 {
            let mut m = (a + b) >> 1;

            // Search for the next non-discarded packet.
            while entries[m as usize].flags & AVINDEX_DISCARD_FRAME != 0
                && m < b
                && m < nb_entries - 1
            {
                m += 1;
                if m == b && entries[m as usize].timestamp >= wanted_timestamp {
                    m = b - 1;
                    break;
                }
            }

            let timestamp = entries[m as usize].timestamp;
            if timestamp >= wanted_timestamp {
                b = m;
            }
            if timestamp <= wanted_timestamp {
                a = m;
            }
        }
        let mut m = if flags & AVSEEK_FLAG_BACKWARD != 0 {
            a
        } else {
            b
        };

        if flags & AVSEEK_FLAG_ANY == 0 {
            while m >= 0 && m < nb_entries && !entries[m as usize].keyframe() {
                m += if flags & AVSEEK_FLAG_BACKWARD != 0 {
                    -1
                } else {
                    1
                };
            }
        }

        if m == nb_entries {
            return -1;
        }
        m as i32
    }
}
