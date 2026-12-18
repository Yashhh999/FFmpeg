//! MJPEG encoder Huffman table generation — port of
//! `libavcodec/mjpegenc_huffman.c`.
//!
//! Computes optimal Huffman code lengths with the package-merge algorithm
//! (limited to `max_length = 16` bits for JPEG), then emits the JPEG
//! `bits[17]`/`val[]` table pair. The C code sorts the probability table with
//! `qsort` (unstable); this port uses a stable sort, so inputs with tied
//! probabilities can order `val[]` differently while the length counts stay
//! canonical.

use rustmpeg_util::error::AVERROR_INVALIDDATA;

/// `MJpegEncHuffmanContext`: occurrence counts per input value.
#[derive(Debug, Clone)]
pub struct MJpegEncHuffmanContext {
    /// `val_count[256]`.
    pub val_count: [i32; 256],
}

impl Default for MJpegEncHuffmanContext {
    fn default() -> Self {
        Self::new()
    }
}

impl MJpegEncHuffmanContext {
    #[must_use]
    pub fn new() -> Self {
        Self {
            val_count: [0; 256],
        }
    }

    /// `ff_mjpeg_encode_huffman_increment()`.
    pub fn increment(&mut self, val: u8) {
        self.val_count[val as usize] += 1;
    }

    /// `ff_mjpeg_encode_huffman_close()`.
    ///
    /// Fills `bits[0..=16]` (JPEG counts, `bits[0]` = number of unused
    /// symbols, as upstream) and `val[]` (symbols ordered by decreasing
    /// probability). Returns `AVERROR_INVALIDDATA` where upstream would trip
    /// `av_assert1` (no panics in this port).
    pub fn close(
        &self,
        bits: &mut [u8; 17],
        val: &mut [u8],
        max_nval: usize,
    ) -> Result<(), i32> {
        // av_assert1(max_nval <= FF_ARRAY_ELEMS(val_counts) - 1);
        if max_nval > 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut val_counts = [PTable::default(); 257];

        let mut nval = 0usize;
        for i in 0..256 {
            if self.val_count[i] != 0 {
                val_counts[nval] = PTable {
                    value: i as i32,
                    prob: self.val_count[i],
                };
                nval += 1;
                // av_assert2(nval <= max_nval);
                if nval > max_nval {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
        // Fake element with probability 0: prevents an all-ones encoding.
        val_counts[nval] = PTable {
            value: 256,
            prob: 0,
        };

        compute_bits(&mut val_counts, bits, nval + 1, 16);

        // The following loop puts the values with higher occurrence first,
        // ensuring that they get the shorter codes.
        for i in 0..nval {
            val[i] = val_counts[nval - i].value as u8;
        }
        Ok(())
    }
}

/// `PTable`: an input value with its occurrence count.
#[derive(Debug, Clone, Copy, Default)]
struct PTable {
    value: i32,
    prob: i32,
}

/// `PackageMergerList`: intermediate list of the package-merge algorithm.
struct PackageMergerList {
    /// Number of items in the list.
    nitems: usize,
    /// Index range for each item in `items`.
    item_idx: [i32; 515],
    /// Probability of each item.
    probability: [i32; 514],
    /// Chain of all individual values that make up the items.
    items: [i32; 257 * 16],
}

impl PackageMergerList {
    fn new() -> Self {
        Self {
            nitems: 0,
            item_idx: [0; 515],
            probability: [0; 514],
            items: [0; 257 * 16],
        }
    }
}

/// `mjpegenc_huffman_compute_bits()`.
fn compute_bits(prob_table: &mut [PTable], counts: &mut [u8; 17], size: usize, max_length: usize) {
    let mut list_a = PackageMergerList::new();
    let mut list_b = PackageMergerList::new();
    let mut to = &mut list_a;
    let mut from = &mut list_b;

    let mut nbits = [0i32; 257];

    // av_assert0(max_length > 0);
    if max_length == 0 {
        return;
    }

    to.nitems = 0;
    from.nitems = 0;
    to.item_idx[0] = 0;
    from.item_idx[0] = 0;
    // AV_QSORT(prob_table, size, PTable, compare_by_prob) - stable here (see
    // the module docs for the tie caveat).
    prob_table[..size].sort_by(|a, b| a.prob.cmp(&b.prob));

    let mut i = 0usize;
    for times in 0..=max_length {
        to.nitems = 0;
        to.item_idx[0] = 0;

        let mut j = 0usize;
        let mut k;

        if times < max_length {
            i = 0;
        }
        while i < size || j + 1 < from.nitems {
            to.nitems += 1;
            to.item_idx[to.nitems] = to.item_idx[to.nitems - 1];
            let take_prob = i < size
                && (j + 1 >= from.nitems
                    || prob_table[i].prob < from.probability[j] + from.probability[j + 1]);
            if take_prob {
                let idx = to.item_idx[to.nitems] as usize;
                to.items[idx] = prob_table[i].value;
                to.item_idx[to.nitems] += 1;
                to.probability[to.nitems - 1] = prob_table[i].prob;
                i += 1;
            } else {
                k = from.item_idx[j] as usize;
                while k < from.item_idx[j + 2] as usize {
                    let idx = to.item_idx[to.nitems] as usize;
                    to.items[idx] = from.items[k];
                    to.item_idx[to.nitems] += 1;
                    k += 1;
                }
                to.probability[to.nitems - 1] = from.probability[j] + from.probability[j + 1];
                j += 2;
            }
        }
        core::mem::swap(&mut to, &mut from);
    }

    let min = if size.saturating_sub(1) < from.nitems {
        size.saturating_sub(1)
    } else {
        from.nitems
    };
    for idx in 0..from.item_idx[min] as usize {
        nbits[from.items[idx] as usize] += 1;
    }
    // The 256 bit count was only there to prevent all-1s encoding.
    *counts = [0u8; 17];
    for &n in &nbits[..256] {
        // Upstream indexes counts[nbits] unchecked; max_length bounds it.
        if let Some(c) = counts.get_mut(n as usize) {
            *c += 1;
        }
    }
}
