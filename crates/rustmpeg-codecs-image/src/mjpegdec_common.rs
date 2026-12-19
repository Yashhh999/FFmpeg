//! MJPEG decoder VLC code - literal port of `libavcodec/mjpegdec_common.c`.
//!
//! `ff_mjpeg_build_vlc()` expands a JPEG Huffman table (`bits[17]` counts plus
//! values) into code lengths and builds the decoder VLC. AC tables offset the
//! symbols by 16 (`val + 16`) so that DC and AC share one symbol space, and
//! the AC zero-run symbol is remapped to `16 * 256` (the EOB/escape marker the
//! MJPEG decoder distinguishes). The generic VLC table builder lives in
//! `rustmpeg-bitstream` (`vlc.c`); this module is the MJPEG-specific mapping
//! on top of it.

// Literal C casts (uint8_t counts expanded to code lengths, uint16_t symbol
// storage); the values are bounded by the JPEG table format.
#![allow(clippy::cast_possible_truncation)]

use rustmpeg_bitstream::vlc::{ff_vlc_init_from_lengths_flags, VlcData, VlcTable};
use rustmpeg_util::AVERROR_INVALIDDATA;

/// First-level bits used by the MJPEG decoder's `get_vlc2(..., 9, 2)`.
pub const MJPEG_VLC_BITS: i32 = 9;

/// `build_huffman_codes()`: expands the `bits_table[1..=16]` counts into one
/// length per code. The C `av_assert1(nb_codes <= 256)` becomes an error.
fn build_huffman_codes(huff_size: &mut [i8; 256], bits_table: &[u8]) -> Result<usize, i32> {
    let mut nb_codes = 0usize;
    let mut j = 0usize;
    for i in 1..=16usize {
        nb_codes += usize::from(bits_table.get(i).copied().unwrap_or(0));
        if nb_codes > 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        while j < nb_codes {
            huff_size[j] = i as i8;
            j += 1;
        }
    }
    Ok(nb_codes)
}

/// `ff_mjpeg_build_vlc()`: build the decoder VLC for one JPEG Huffman table.
///
/// `bits_table` is the 17-entry JPEG count array (`bits[0]` unused) and
/// `val_table` the symbol values. `is_ac` selects the AC symbol mapping.
///
/// # Errors
///
/// Returns `AVERROR_INVALIDDATA` when the counts describe more than 256 codes,
/// when `val_table` is shorter than the code count, or when the lengths do not
/// form a valid VLC.
pub fn ff_mjpeg_build_vlc(
    bits_table: &[u8],
    val_table: &[u8],
    is_ac: bool,
) -> Result<VlcTable, i32> {
    let mut huff_size = [0i8; 256];
    let mut huff_sym = [0u16; 256];
    let nb_codes = build_huffman_codes(&mut huff_size, bits_table)?;

    for (i, slot) in huff_sym.iter_mut().take(nb_codes).enumerate() {
        let val = u32::from(*val_table.get(i).ok_or(AVERROR_INVALIDDATA)?);
        let mut sym = val.wrapping_add(16 * u32::from(is_ac));
        if is_ac && val == 0 {
            sym = 16 * 256;
        }
        *slot = sym as u16;
    }

    ff_vlc_init_from_lengths_flags(
        MJPEG_VLC_BITS,
        nb_codes,
        &huff_size[..nb_codes],
        1,
        Some(VlcData::U16(&huff_sym[..nb_codes])),
        1,
        0,
        0,
    )
}
