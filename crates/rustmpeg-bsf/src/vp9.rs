//! Shared VP9 helpers for the VP9 bitstream filters.
//!
//! The bitstream filters only need the beginning of the VP9 uncompressed
//! header (frame marker, profile, `show_existing_frame`, `show_frame`). The
//! full header parser used by `vp9_metadata` lives in
//! [`crate::vp9_metadata`]; this module holds the small prefix reader shared
//! with `vp9_superframe` and `vp9_superframe_split`.

use rustmpeg_bitstream::GetBitContext;

/// The subset of the VP9 uncompressed header read by the frame-merging
/// filters (mirrors the prefix parsing in `vp9_superframe.c` /
/// `vp9_superframe_split.c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Vp9FramePrefix {
    /// Effective profile: `(profile_high_bit << 1) | profile_low_bit`, plus
    /// the `reserved_zero` bit when the two low bits are both set (the C code
    /// does `if (profile == 3) profile += get_bits1(&gb);`).
    pub(crate) profile: u32,
    /// True when `show_frame == 0` (the frame is an invisible / alt-ref
    /// frame).
    pub(crate) invisible: bool,
}

/// `init_get_bits8()` failure threshold (`INT_MAX / 8`).
pub(crate) const MAX_INIT_BITS_SIZE: usize = (i32::MAX / 8) as usize;

/// Parses the VP9 frame prefix exactly like the C filters:
/// `frame_marker`, profile bits, `show_existing_frame`, `frame_type`,
/// `show_frame` and (when `show_frame == 0`) `intra_only` is skipped to
/// derive `invisible`.
///
/// Overreads behave like `GetBitContext` in checked mode (zero bits), so
/// short packets produce the same values as the C code reading padded input.
pub(crate) fn parse_frame_prefix(data: &[u8]) -> Vp9FramePrefix {
    let mut gb = GetBitContext::init_get_bits(data);

    gb.get_bits(2); // frame marker
    let mut profile = gb.get_bits1();
    profile |= gb.get_bits1() << 1;
    if profile == 3 {
        profile += gb.get_bits1();
    }

    let invisible = if gb.get_bits1() != 0 {
        // show_existing_frame
        false
    } else {
        gb.get_bits1(); // keyframe / frame_type
        gb.get_bits1() == 0 // show_frame
    };

    Vp9FramePrefix { profile, invisible }
}
